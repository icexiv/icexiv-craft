#![forbid(unsafe_code)]

//! Diagnostic probes and Monte Carlo acceptance tests for `model-v2` (`ICXV abi=2`) hot-update
//! candidates versus the live `craft-rl-v2.icxv` baseline using unmodified production `HybridMcts`.

use std::path::Path;
use std::time::Instant;

use craft_rl::features_v2::StaticFeatureContextV2;
use craft_rl::{
    AfterstateNnue, AfterstateSearchConfig, AfterstateSearchMode, AfterstateSolver,
    AfterstateStaticContext, AfterstateV2, AnyIcxvCheckpoint, HybridV2Model, ICXV_ABI_VERSION_V2,
    ICXV_MAGIC, IcxvCheckpointV2, NextOrbMode, PiTiny, apply_zero_step_free_action,
    encode_afterstate_dynamic_versioned, filter_legal_actions_into, is_zero_step_free_action,
};
use craft_session::recipe_db::RecipeDatabase;
use craft_sim::{
    CalibratedOrbModel, ConditionWeights, CrafterProfile, EXPERT_ACTION_COUNT, ExpertAction,
    ExpertRecipeSpec, ExpertSim, ExpertState, RecipeMatchSource, UtilityWeights,
    conditions_flag_for_rlvl, damaged_waterway_component_preset, unified_terminal_reward,
};

use crate::rng::FastRng;

fn load_icxv2_strict(path: &Path) -> Result<(IcxvCheckpointV2, usize, usize), String> {
    let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    if bytes.len() < 6 || bytes[0..4] != ICXV_MAGIC {
        return Err(format!("{}: invalid ICXV magic", path.display()));
    }
    let abi = u16::from_le_bytes([bytes[4], bytes[5]]);
    if abi != ICXV_ABI_VERSION_V2 {
        return Err(format!("{}: expected abi=2, got abi={abi}", path.display()));
    }
    let ckpt = IcxvCheckpointV2::from_bytes(&bytes).map_err(|e| e.to_string())?;
    let ram_fp32_bytes = ckpt.value_model.instance_fp32_weight_bytes()
        + ckpt
            .policy_model
            .as_ref()
            .map_or(0, |_| PiTiny::fp32_weight_bytes());
    // Exact same install validation path as `rl-models::validate_icxv_bytes_for_install`
    let ckpt_clone = IcxvCheckpointV2::from_bytes(&bytes).map_err(|e| e.to_string())?;
    let _hybrid = HybridV2Model::from_icxv_v2(ckpt_clone)?;
    // Also verify unified `AnyIcxvCheckpoint::from_bytes`
    let AnyIcxvCheckpoint::V2(_) =
        AnyIcxvCheckpoint::from_bytes(&bytes).map_err(|e| e.to_string())?
    else {
        return Err("AnyIcxvCheckpoint did not decode as V2".to_string());
    };
    Ok((ckpt, bytes.len(), ram_fp32_bytes))
}

fn oizys_profile() -> CrafterProfile {
    CrafterProfile {
        level: 100,
        craftsmanship: 5634,
        control: 5629,
        cp: 764,
        manipulation: true,
        heart_and_soul: true,
        quick_innovation: true,
        food: None,
        potion: None,
        splendorous_good_bonus: true,
    }
}

fn build_spec_from_db_id(
    recipe_id: u32,
    profile: &CrafterProfile,
) -> Result<ExpertRecipeSpec, String> {
    let db = RecipeDatabase::global();
    let r = db
        .recipe(recipe_id)
        .ok_or_else(|| format!("recipe_id={recipe_id} not found in RecipeDatabase"))?;
    let (craftsmanship, control, cp) = profile.effective_stats();
    let crafter_level = profile.level.max(1);
    let (effective_rlvl, base_dur) = if r.max_level_scaling != 0 {
        let synced_lv = crafter_level.min(r.max_level_scaling);
        let rlvl_id = db
            .level_adjust(synced_lv)
            .ok_or_else(|| format!("level_adjust({synced_lv}) missing"))?;
        (rlvl_id, 80u16)
    } else {
        let rlvl_rec = db
            .rlvl(r.recipe_level)
            .ok_or_else(|| format!("rlvl({}) missing", r.recipe_level))?;
        (r.recipe_level, rlvl_rec.max_durability)
    };
    let rlvl = db
        .rlvl(effective_rlvl)
        .ok_or_else(|| format!("rlvl({effective_rlvl}) missing"))?;
    let max_progress = rlvl.max_progress * u32::from(r.progress_factor) / 100;
    let max_quality = rlvl.max_quality * u32::from(r.quality_factor) / 100;
    let max_durability = (u32::from(base_dur) * u32::from(r.durability_factor) / 100) as u16;
    let (base_progress, base_quality) = ExpertRecipeSpec::compute_base_efficiency(
        craftsmanship,
        control,
        crafter_level,
        rlvl.job_level,
        rlvl.progress_div,
        rlvl.quality_div,
        rlvl.progress_mod,
        rlvl.quality_mod,
    );
    let name_cn = db.item_name(r.item_id).unwrap_or("实机配方").to_string();
    let is_collectable = db.is_item_collectable(r.item_id);
    let conditions_flag = (rlvl.conditions_flag != 0 && rlvl.conditions_flag != 15)
        .then_some(rlvl.conditions_flag)
        .or_else(|| conditions_flag_for_rlvl(effective_rlvl));
    let conditions = if let Some(flag) = conditions_flag {
        ConditionWeights::from_conditions_flag(flag)
    } else if r.is_expert {
        ConditionWeights::from_conditions_flag(483)
    } else {
        ConditionWeights::calibrated_standard_for_level(
            crafter_level,
            effective_rlvl,
            &CalibratedOrbModel::cn_live_755(),
        )
    };
    let target_quality = (r.required_quality > 0).then_some(r.required_quality);
    let (quality_tiers, utility_weights) = if max_quality == 0 {
        ([0, 0, 0], UtilityWeights::pure_completion())
    } else if let Some(req_q) = target_quality {
        ([req_q, req_q, req_q], UtilityWeights::hard_threshold())
    } else if r.is_cosmic || is_collectable {
        let q1 = (max_quality as f32 * 0.50).round() as u32;
        let q2 = (max_quality as f32 * 0.75).round() as u32;
        (
            [q1, q2, max_quality],
            UtilityWeights::multi_tier(0.20, 0.30, 0.50),
        )
    } else {
        (
            [max_quality, max_quality, max_quality],
            UtilityWeights::continuous_hq(),
        )
    };
    Ok(ExpertRecipeSpec {
        name_cn,
        recipe_level: effective_rlvl,
        max_progress,
        max_quality,
        max_durability,
        base_progress,
        base_quality,
        req_craftsmanship: r.req_craftsmanship,
        job_level: crafter_level,
        max_cp: cp,
        is_expert: r.is_expert,
        is_collectable,
        manipulation_unlocked: profile.manipulation,
        specialist: profile.heart_and_soul || profile.quick_innovation,
        conditions,
        recipe_id: Some(recipe_id),
        target_quality,
        recipe_job_level: rlvl.job_level,
        stellar_steady_hand_charges: r.stellar_steady_hand_charges,
        material_miracle_charges: r.material_miracle_charges,
        match_source: RecipeMatchSource::ManualPreset,
        splendorous_good_bonus: profile.splendorous_good_bonus,
        quality_tiers,
        utility_weights,
    })
}

fn build_oizys_37742_spec() -> Result<ExpertRecipeSpec, String> {
    let profile = oizys_profile();
    let mut spec = build_spec_from_db_id(37742, &profile)?;
    if spec.stellar_steady_hand_charges == 0 {
        spec.stellar_steady_hand_charges = 1;
    }
    Ok(spec)
}

fn build_lv100_750_hq_spec() -> ExpertRecipeSpec {
    let profile = oizys_profile();
    let db = RecipeDatabase::global();
    for target_rlvl in [750u16, 740, 745, 730, 710] {
        for r in db.recipes() {
            if r.is_expert || r.max_level_scaling != 0 || r.recipe_level != target_rlvl {
                continue;
            }
            if db.is_item_collectable(r.item_id) || r.required_quality > 0 {
                continue;
            }
            let Some(rlvl) = db.rlvl(r.recipe_level) else {
                continue;
            };
            let dur = u32::from(rlvl.max_durability) * u32::from(r.durability_factor) / 100;
            let qual = rlvl.max_quality * u32::from(r.quality_factor) / 100;
            if dur >= 70
                && qual > 0
                && let Ok(spec) = build_spec_from_db_id(r.id, &profile)
            {
                return spec;
            }
        }
    }
    damaged_waterway_component_preset(&profile)
}

fn build_hard_lowgear_expert_spec() -> ExpertRecipeSpec {
    let profile = CrafterProfile {
        level: 100,
        craftsmanship: 5050,
        control: 4950,
        cp: 650,
        manipulation: true,
        heart_and_soul: true,
        quick_innovation: true,
        food: None,
        potion: None,
        splendorous_good_bonus: false,
    };
    damaged_waterway_component_preset(&profile)
}

fn sample_env_step(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    action: ExpertAction,
    rng: &mut FastRng,
) -> Option<ExpertState> {
    if is_zero_step_free_action(action) {
        return apply_zero_step_free_action(state, spec, action);
    }
    let sr = f32::from(ExpertSim::success_rate(state, action)) / 100.0;
    let succ = sr >= 1.0 || rng.next_f32() < sr;
    let next_cond = spec
        .conditions
        .sample_next_for_action(state, action, rng.next_f32());
    ExpertSim::apply_step(state, spec, action, succ, next_cond).map(|o| o.next_state)
}

fn run_step1_prior_probe(label: &str, pi: &PiTiny, spec: &ExpertRecipeSpec, step_cost_u: f32) {
    let v_ctx = AfterstateStaticContext::from_spec(spec, step_cost_u, false);
    let pi_ctx = StaticFeatureContextV2::from_spec(spec, step_cost_u, false);
    let pi_acc = pi.prepare_static(&pi_ctx);
    let st = ExpertState::initial(spec);
    let mut actions = [ExpertAction::BasicSynthesis; EXPERT_ACTION_COUNT];
    let n = filter_legal_actions_into(&st, spec, &v_ctx, None, false, &mut actions);
    let dyn_sp = pi_ctx.encode_state_dynamic_sparse(&st, None);
    let mut probs = [0.0f32; EXPERT_ACTION_COUNT];
    pi.eval_sparse_action_priors(&pi_acc, &dyn_sp, &actions[..n], &mut probs);

    let prob_of = |target: ExpertAction| -> f32 {
        actions[..n]
            .iter()
            .zip(probs[..n].iter())
            .find(|&(&a, _)| a == target)
            .map(|(_, &p)| p)
            .unwrap_or(0.0)
    };
    let mut ranked: Vec<(ExpertAction, f32)> = actions[..n]
        .iter()
        .copied()
        .zip(probs[..n].iter().copied())
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));

    println!(
        "  [PiTiny Step-1 | {label} | u={step_cost_u:.2}] QI={:.2}% HS={:.2}% Reflect={:.2}% MM={:.2}% | Top5: {}",
        prob_of(ExpertAction::QuickInnovation) * 100.0,
        prob_of(ExpertAction::HeartAndSoul) * 100.0,
        prob_of(ExpertAction::Reflect) * 100.0,
        prob_of(ExpertAction::MuscleMemory) * 100.0,
        ranked
            .iter()
            .take(5)
            .map(|(a, p)| format!("{}={:.1}%", a.canonical_name(), p * 100.0))
            .collect::<Vec<_>>()
            .join(", "),
    );
}

fn run_vas_hs_bellman_probe(
    label: &str,
    v_model: &AfterstateNnue,
    pi_model: &PiTiny,
    spec: &ExpertRecipeSpec,
    step_cost_u: f32,
) {
    let v_ctx = AfterstateStaticContext::from_spec(spec, step_cost_u, false);
    let v_acc = v_model.prepare_static(&v_ctx);
    let pi_ctx = StaticFeatureContextV2::from_spec(spec, step_cost_u, false);
    let pi_acc = pi_model.prepare_static(&pi_ctx);

    // Collect realistic states at advancing steps 2, 6, 12, 18, 22 by playing a reference rollout
    // (without popping HS so states are physically clean) using HybridMcts.
    let mut solver = AfterstateSolver::new(AfterstateSearchConfig {
        mode: AfterstateSearchMode::HybridMcts,
        budget_ms: 10,
        deep_max_iters: Some(256),
        enable_adaptive_time: false,
        step_cost_u,
        ..AfterstateSearchConfig::default()
    });
    let mut rng = FastRng::new(2_027_010_237_742);
    let mut st = ExpertState::initial(spec);
    let targets = [2u16, 6, 12, 18, 22];
    let mut captured: Vec<(u16, ExpertState)> = Vec::new();
    let mut guard = 0usize;

    while !st.is_terminal(spec) && guard < 80 && captured.len() < targets.len() {
        if targets.contains(&st.step) && !captured.iter().any(|(s, _)| *s == st.step) {
            captured.push((st.step, st));
        }
        let out = solver.solve_hybrid(
            v_model, pi_model, &st, spec, &v_ctx, &v_acc, &pi_ctx, &pi_acc,
        );
        let act = if out.action == ExpertAction::HeartAndSoul {
            out.top_actions
                .iter()
                .find(|e| e.action != ExpertAction::HeartAndSoul)
                .map(|e| e.action)
                .unwrap_or(out.action)
        } else {
            out.action
        };
        let Some(ns) = sample_env_step(&st, spec, act, &mut rng) else {
            break;
        };
        st = ns;
        guard += 1;
    }

    println!(
        "  [V_as Bellman HS Probe | {label} | u={step_cost_u:.2}] (flipping feat[255] HS_avail vs feat[256] HS_active):"
    );
    println!(
        "    {:>4} | {:>16} | {:>16} | {:>16} | {:>16}",
        "Step", "avail=1,act=0", "avail=0,act=1", "avail=0,act=0", "dV / dS (act-av)"
    );
    for (step, base_st) in captured {
        let eval_flag = |avail: bool, active: bool| -> (f32, f32) {
            let mut s = base_st;
            s.condition = craft_sim::CraftCondition::Normal;
            s.buffs.heart_and_soul_available = avail;
            s.buffs.heart_and_soul_active = active;
            let af = AfterstateV2 {
                state: s,
                next_orb_mode: NextOrbMode::FreshStatic,
            };
            let dyn_f = encode_afterstate_dynamic_versioned(
                v_model.feature_version,
                &af,
                spec,
                &v_ctx,
                None,
                160,
            );
            let out = v_model.eval_sparse(&v_acc, &dyn_f);
            (out.v_craft, out.seconds)
        };
        let (v_av, s_av) = eval_flag(true, false);
        let (v_ac, s_ac) = eval_flag(false, true);
        let (v_00, s_00) = eval_flag(false, false);
        println!(
            "    {:>4} | V={:.4} S={:>5.1}s | V={:.4} S={:>5.1}s | V={:.4} S={:>5.1}s | dV={:+.4} dS={:+5.2}s",
            step,
            v_av,
            s_av,
            v_ac,
            s_ac,
            v_00,
            s_00,
            v_ac - v_av,
            s_ac - s_av,
        );
    }
}

struct McSummary {
    games: usize,
    completed: usize,
    full_goal: usize,
    mean_util: f64,
    mean_steps: f64,
    mean_secs: f64,
    mean_delins: f64,
    mean_qi: f64,
    mean_hs: f64,
    mean_cobs: f64,
    mean_hs_hang_turns: f64,
    _hs_popped_games: usize,
    hs_wasted_games: usize,
    step1_qi: usize,
    step1_hs: usize,
    step1_reflect: usize,
    step1_mm: usize,
    wall_secs: f64,
}

#[allow(clippy::too_many_arguments)]
fn run_mc_eval(
    label: &str,
    v_model: &AfterstateNnue,
    pi_model: &PiTiny,
    spec: &ExpertRecipeSpec,
    games: usize,
    budget_ms: u64,
    step_cost_u: f32,
    enable_jit_hs: bool,
    seed: u64,
) -> McSummary {
    let t0 = Instant::now();
    let v_ctx = AfterstateStaticContext::from_spec(spec, step_cost_u, false);
    let v_acc = v_model.prepare_static(&v_ctx);
    let pi_ctx = StaticFeatureContextV2::from_spec(spec, step_cost_u, false);
    let pi_acc = pi_model.prepare_static(&pi_ctx);
    let mut solver = AfterstateSolver::new(AfterstateSearchConfig::default());

    let mut completed = 0usize;
    let mut full_goal = 0usize;
    let mut util_sum = 0.0f64;
    let mut steps_sum = 0usize;
    let mut secs_sum = 0.0f64;
    let mut qi_sum = 0usize;
    let mut hs_sum = 0usize;
    let mut cobs_sum = 0usize;
    let mut hs_hang_sum = 0usize;
    let mut hs_popped_games = 0usize;
    let mut hs_wasted_games = 0usize;
    let mut step1_qi = 0usize;
    let mut step1_hs = 0usize;
    let mut step1_reflect = 0usize;
    let mut step1_mm = 0usize;

    let goal_q = spec
        .effective_utility_weights()
        .effective_max_quality_goal(spec, spec.effective_quality_tiers());

    for g in 0..games {
        let mut rng =
            FastRng::new(seed.wrapping_add((g as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
        let mut st = ExpertState::initial(spec);
        solver.reset_search_cache();

        let mut steps = 0usize;
        let mut anim_secs = 0.0f64;
        let mut hs_popped = false;
        let mut hs_consumed = false;
        let mut hs_hang = 0usize;

        while !st.is_terminal(spec) && steps < 160 {
            solver.config = AfterstateSearchConfig {
                mode: AfterstateSearchMode::HybridMcts,
                budget_ms,
                step_cost_u,
                enable_jit_hs,
                max_steps: 160,
                ..AfterstateSearchConfig::default()
            };
            let out = solver.solve_hybrid(
                v_model, pi_model, &st, spec, &v_ctx, &v_acc, &pi_ctx, &pi_acc,
            );
            let act = out.action;

            if steps == 0 {
                match act {
                    ExpertAction::QuickInnovation => step1_qi += 1,
                    ExpertAction::HeartAndSoul => step1_hs += 1,
                    ExpertAction::Reflect => step1_reflect += 1,
                    ExpertAction::MuscleMemory => step1_mm += 1,
                    _ => {}
                }
            }

            if st.buffs.heart_and_soul_active && act.advances_step() {
                let consumed_here = matches!(
                    act,
                    ExpertAction::IntensiveSynthesis
                        | ExpertAction::PreciseTouch
                        | ExpertAction::TricksOfTheTrade
                ) && !matches!(
                    st.condition,
                    craft_sim::CraftCondition::Good | craft_sim::CraftCondition::Excellent
                );
                if consumed_here {
                    hs_consumed = true;
                } else {
                    hs_hang += 1;
                }
            }

            match act {
                ExpertAction::QuickInnovation => qi_sum += 1,
                ExpertAction::HeartAndSoul => {
                    hs_sum += 1;
                    hs_popped = true;
                }
                ExpertAction::CarefulObservation => cobs_sum += 1,
                _ => {}
            }

            anim_secs += f64::from(act.animation_seconds());
            steps += 1;
            let Some(ns) = sample_env_step(&st, spec, act, &mut rng) else {
                break;
            };
            st = ns;
        }

        if hs_popped {
            hs_popped_games += 1;
            if !hs_consumed {
                hs_wasted_games += 1;
            }
        }
        hs_hang_sum += hs_hang;

        let comp = st.is_completed(spec);
        let u = if comp {
            unified_terminal_reward(
                &st,
                spec,
                spec.effective_quality_tiers(),
                spec.effective_utility_weights(),
            )
        } else {
            0.0
        };
        if comp {
            completed += 1;
        }
        if comp && st.quality >= goal_q {
            full_goal += 1;
        }
        util_sum += f64::from(u);
        steps_sum += steps;
        secs_sum += anim_secs;
    }

    let gf = games.max(1) as f64;
    let s = McSummary {
        games,
        completed,
        full_goal,
        mean_util: util_sum / gf,
        mean_steps: steps_sum as f64 / gf,
        mean_secs: secs_sum / gf,
        mean_delins: (qi_sum + hs_sum + cobs_sum) as f64 / gf,
        mean_qi: qi_sum as f64 / gf,
        mean_hs: hs_sum as f64 / gf,
        mean_cobs: cobs_sum as f64 / gf,
        mean_hs_hang_turns: hs_hang_sum as f64 / gf,
        _hs_popped_games: hs_popped_games,
        hs_wasted_games,
        step1_qi,
        step1_hs,
        step1_reflect,
        step1_mm,
        wall_secs: t0.elapsed().as_secs_f64(),
    };
    println!(
        "  [MC {label} | {games}g | 1T {budget_ms}ms u={step_cost_u:.2} jit_hs={enable_jit_hs}] comp={}/{} ({:.1}%) full={}/{} ({:.1}%) util={:.4} | steps={:.2} anim={:.1}s | delins={:.2} (QI={:.2} HS={:.2} CObs={:.2}) | HS_hang={:.2} turns | HS_waste={}/{} ({:.1}%) | Step1(QI={} HS={} Ref={} MM={}) | wall={:.1}s",
        s.completed,
        s.games,
        s.completed as f64 / gf * 100.0,
        s.full_goal,
        s.games,
        s.full_goal as f64 / gf * 100.0,
        s.mean_util,
        s.mean_steps,
        s.mean_secs,
        s.mean_delins,
        s.mean_qi,
        s.mean_hs,
        s.mean_cobs,
        s.mean_hs_hang_turns,
        s.hs_wasted_games,
        s.games,
        s.hs_wasted_games as f64 / gf * 100.0,
        s.step1_qi,
        s.step1_hs,
        s.step1_reflect,
        s.step1_mm,
        s.wall_secs,
    );
    s
}

pub fn run_probe_v2(
    model_path: &Path,
    games: usize,
    budget_ms: u64,
    step_cost_u: f32,
    enable_jit_hs: bool,
) -> Result<(), String> {
    let (ckpt, disk_bytes, ram_fp32_bytes) = load_icxv2_strict(model_path)?;
    let sha_hex: String = ckpt.sha256.iter().map(|b| format!("{b:02x}")).collect();
    println!("=== ICXV abi=2 Probe: {} ===", model_path.display());
    println!(
        "  COMPAT OK | abi={} | disk={} B ({:.2} KiB) | ram_fp32={} B ({:.2} KiB, <512 KiB={}) | sha256={} | fnv1a_64={:016x}",
        ckpt.header.abi_version,
        disk_bytes,
        disk_bytes as f64 / 1024.0,
        ram_fp32_bytes,
        ram_fp32_bytes as f64 / 1024.0,
        ram_fp32_bytes < 512 * 1024,
        sha_hex,
        ckpt.fnv1a_64,
    );

    let v_model = &ckpt.value_model;
    let pi_model = ckpt
        .policy_model
        .as_ref()
        .ok_or_else(|| "ICXV abi=2 checkpoint missing PiTiny policy model".to_string())?;

    let oizys = build_oizys_37742_spec()?;
    let lv100_750 = build_lv100_750_hq_spec();
    let hard_exp = build_hard_lowgear_expert_spec();

    println!(
        "  Oizys 37742 spec: name={} rlvl={} P={} Q={} D={} bp={} bq={} CP={} expert={} ssh={} 1.75x={} flag={:?} orbs={}",
        oizys.name_cn,
        oizys.recipe_level,
        oizys.max_progress,
        oizys.max_quality,
        oizys.max_durability,
        oizys.base_progress,
        oizys.base_quality,
        oizys.max_cp,
        oizys.is_expert,
        oizys.stellar_steady_hand_charges,
        oizys.splendorous_good_bonus,
        oizys.conditions.source_flag,
        oizys.conditions.entries.len(),
    );
    println!(
        "  Lv100 750 HQ spec: name={} rlvl={} P={} Q={} D={} bp={} bq={} CP={} expert={}",
        lv100_750.name_cn,
        lv100_750.recipe_level,
        lv100_750.max_progress,
        lv100_750.max_quality,
        lv100_750.max_durability,
        lv100_750.base_progress,
        lv100_750.base_quality,
        lv100_750.max_cp,
        lv100_750.is_expert,
    );
    println!(
        "  Hard low-gear expert spec: name={} rlvl={} P={} Q={} D={} bp={} bq={} CP={} expert={} ssh={} 1.75x={}",
        hard_exp.name_cn,
        hard_exp.recipe_level,
        hard_exp.max_progress,
        hard_exp.max_quality,
        hard_exp.max_durability,
        hard_exp.base_progress,
        hard_exp.base_quality,
        hard_exp.max_cp,
        hard_exp.is_expert,
        hard_exp.stellar_steady_hand_charges,
        hard_exp.splendorous_good_bonus,
    );

    // 1. PiTiny Step-1 prior probes
    run_step1_prior_probe("Oizys-37742", pi_model, &oizys, step_cost_u);
    run_step1_prior_probe("Lv100-750-HQ", pi_model, &lv100_750, step_cost_u);
    run_step1_prior_probe("Hard-LowGear-Exp", pi_model, &hard_exp, 0.0);

    // 2. V_as Bellman HS probes
    run_vas_hs_bellman_probe("Oizys-37742", v_model, pi_model, &oizys, step_cost_u);
    run_vas_hs_bellman_probe("Lv100-750-HQ", v_model, pi_model, &lv100_750, step_cost_u);

    // 3. Monte Carlo tests (1T, real production HybridMcts)
    if games > 0 {
        let _ = run_mc_eval(
            "Oizys-37742",
            v_model,
            pi_model,
            &oizys,
            games,
            budget_ms,
            step_cost_u,
            enable_jit_hs,
            0x0127_37742,
        );
        let _ = run_mc_eval(
            "Lv100-750-HQ",
            v_model,
            pi_model,
            &lv100_750,
            games,
            budget_ms,
            step_cost_u,
            enable_jit_hs,
            0x0127_75000,
        );
        let _ = run_mc_eval(
            "Hard-LowGear-Exp",
            v_model,
            pi_model,
            &hard_exp,
            games,
            budget_ms,
            0.0,
            enable_jit_hs,
            0x0127_77600,
        );
    }

    Ok(())
}
