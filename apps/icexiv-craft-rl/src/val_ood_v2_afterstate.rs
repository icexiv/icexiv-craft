#![forbid(unsafe_code)]

//! `val_ood_v1` evaluation entrypoint & microbenchmark for `v2-afterstate` & Route 4 `v2-hybrid`
//! search engines (**B-Expectimax**, **B-Deep**, **Hybrid**, and **HybridMcts**) sharing the exact
//! same NNUE value network (`V_as`) plus optional Pre-state `PiTiny` policy network (`π`).
//!
//! Produces standard [`ValOodReport`] tables and JSON reports (with sorted per-episode outcomes)
//! directly comparable side-by-side against `model-v1-1231`, `v2-mcts`, and `v2-afterstate`,
//! along with Route 4 20ms single-core throughput metrics (`sims/s`, `sims/step`,
//! `expanded_nodes/step`, `leaves/step`, and `Peak RSS`).

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use craft_rl::features_v2::StaticFeatureContextV2;
use craft_rl::simd_ops::detected_simd_isa;
use craft_rl::{
    AfterstateNnue, AfterstateSearchConfig, AfterstateSearchMode, AfterstateSolver,
    AfterstateStaticContext, AfterstateV2, AnyIcxvCheckpoint, ICXV_MAGIC, NextOrbMode,
    PI_TINY_H1_DIM, PI_TINY_H2_DIM, PI_TINY_IN_DIM, PI_TINY_OUT_DIM, PiTiny,
    apply_zero_step_free_action, encode_afterstate_dynamic_versioned, is_zero_step_free_action,
};
use craft_sim::{ExpertAction, ExpertSim, ExpertState};
use rayon::prelude::*;

use crate::curriculum_v1::UtilityCorner;
use crate::rng::FastRng;
use crate::val_ood_v1::{
    ValOodCase, ValOodEpisodeOutcome, ValOodReport, aggregate_val_ood_report,
    build_frozen_val_ood_v1, read_peak_rss_mib,
};

const DEFAULT_MAX_EVAL_STEPS: usize = 85;

/// Options for `val-ood-v2-afterstate` (supporting B-Expectimax, B-Deep, Hybrid, and HybridMcts).
#[derive(Debug, Clone)]
pub struct ValOodV2AfterstateConfig {
    pub search_mode: AfterstateSearchMode,
    /// Optional Pre-state `PiTiny` `.pxv2` checkpoint path (required when `search_mode == HybridMcts`).
    pub policy_path: Option<PathBuf>,
    pub budget_ms: u64,
    pub max_eval_steps: usize,
    pub width: usize,
    pub selective_top_k: usize,
    pub deep_interior_width: usize,
    pub deep_c_ucb: f32,
    pub hybrid_c_puct: f32,
    pub hybrid_fpu_reduction: f32,
    pub hybrid_root_1ply_blend: f32,
    pub hybrid_max_mix: f32,
    pub enable_tree_reuse: bool,
    pub enable_adaptive_time: bool,
    pub enable_adaptive_max_mix: bool,
    pub enable_closeout_cert: bool,
    pub enable_dag_tt: bool,
    pub enable_cond_duel: bool,
    pub enable_neyman_voi: bool,
    pub enable_jit_hs: bool,
    pub num_threads: usize,
    /// Optional cap on how many cases from the 530-episode suite to evaluate (`None` = all 530).
    pub max_episodes: Option<usize>,
    /// Optional comma-separated bucket label substrings to evaluate (e.g. `"4a,4c"`; `None` = all 11 buckets).
    pub bucket_filter: Option<String>,
}

impl Default for ValOodV2AfterstateConfig {
    fn default() -> Self {
        let def = AfterstateSearchConfig::default();
        Self {
            search_mode: AfterstateSearchMode::Expectimax,
            policy_path: None,
            budget_ms: def.budget_ms,
            max_eval_steps: DEFAULT_MAX_EVAL_STEPS,
            width: def.width,
            selective_top_k: def.selective_top_k,
            deep_interior_width: def.deep_interior_width,
            deep_c_ucb: def.deep_c_ucb,
            hybrid_c_puct: def.hybrid_c_puct,
            hybrid_fpu_reduction: def.hybrid_fpu_reduction,
            hybrid_root_1ply_blend: def.hybrid_root_1ply_blend,
            hybrid_max_mix: def.hybrid_max_mix,
            enable_tree_reuse: def.enable_tree_reuse,
            enable_adaptive_time: def.enable_adaptive_time,
            enable_adaptive_max_mix: def.enable_adaptive_max_mix,
            enable_closeout_cert: def.enable_closeout_cert,
            enable_dag_tt: def.enable_dag_tt,
            enable_cond_duel: def.enable_cond_duel,
            enable_neyman_voi: def.enable_neyman_voi,
            enable_jit_hs: def.enable_jit_hs,
            num_threads: 1,
            max_episodes: None,
            bucket_filter: None,
        }
    }
}

struct CaseEvalResult {
    outcome: ValOodEpisodeOutcome,
    search_steps: u64,
    sims_total: u64,
    expanded_nodes_total: u64,
    leaves_total: u64,
    search_elapsed_us: u64,
    tree_reuse_hits: u64,
    reused_visits_total: u64,
    dag_tt_probes_total: u64,
    dag_tt_hits_total: u64,
}

fn sample_env_step(
    state: &ExpertState,
    spec: &craft_sim::ExpertRecipeSpec,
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

fn eval_single_case(
    model: &AfterstateNnue,
    policy: Option<&PiTiny>,
    solver: &mut AfterstateSolver,
    case: &ValOodCase,
    cfg: &ValOodV2AfterstateConfig,
) -> CaseEvalResult {
    let task = &case.task;
    let mut spec = task.spec.clone();
    spec.quality_tiers = task.quality_tiers;
    spec.utility_weights = task.utility_weights;

    let ctx = AfterstateStaticContext::new(
        &spec,
        task.quality_tiers,
        task.utility_weights,
        task.step_cost_u,
        task.horizon_limit.is_some(),
    );
    let static_acc = model.prepare_static(&ctx);

    let pi_prepared = policy.map(|pi| {
        let pi_ctx = StaticFeatureContextV2::new(
            &spec,
            task.quality_tiers,
            task.utility_weights,
            task.step_cost_u,
            task.horizon_limit.is_some(),
        );
        let pi_acc = pi.prepare_static(&pi_ctx);
        (pi, pi_ctx, pi_acc)
    });

    let mut state = ExpertState::initial(&spec);
    let mut rng = FastRng::new(case.episode_seed);
    solver.reset_search_cache();

    let mut preds_u = Vec::with_capacity(40);
    let mut preds_s = Vec::with_capacity(40);
    let mut adv_before = Vec::with_capacity(40);
    let mut step50_preds_u = Vec::new();
    let req_q = if task.utility_corner == UtilityCorner::HardThreshold {
        task.quality_tiers[0]
    } else {
        0
    };
    let req_q_episode = req_q > 0;

    let mut steps = 0usize;
    let mut adv_steps = 0usize;
    let mut leaf_evals_total = 0u64;
    let mut sims_total = 0u64;
    let mut expanded_nodes_total = 0u64;
    let mut search_steps = 0u64;
    let mut search_elapsed_us = 0u64;
    let mut solve_elapsed_us = 0u64;
    let mut tree_reuse_hits = 0u64;
    let mut reused_visits_total = 0u64;
    let mut dag_tt_probes_total = 0u64;
    let mut dag_tt_hits_total = 0u64;
    let mut step50_steps = 0usize;
    let mut step50_observe_steps = 0usize;
    let mut step50_careful_obs_steps = 0usize;
    let mut premature_byregot = false;
    let mut truncated = false;
    let ep_t0 = Instant::now();

    while !state.is_terminal(&spec) {
        if let Some(h_lim) = task.horizon_limit
            && adv_steps >= usize::from(h_lim)
        {
            truncated = true;
            break;
        }
        let max_eval_steps = cfg.max_eval_steps.max(1);
        if steps >= max_eval_steps {
            truncated = true;
            break;
        }

        let rem_h = task
            .horizon_limit
            .map(|h| h.saturating_sub(adv_steps as u16));
        let rem_eval_steps = max_eval_steps.saturating_sub(steps) as u16;
        solver.config = AfterstateSearchConfig {
            mode: cfg.search_mode,
            budget_ms: cfg.budget_ms.max(1),
            width: cfg.width,
            selective_top_k: cfg.selective_top_k,
            deep_interior_width: cfg.deep_interior_width,
            deep_c_ucb: cfg.deep_c_ucb,
            deep_max_iters: None,
            hybrid_c_puct: cfg.hybrid_c_puct,
            hybrid_fpu_reduction: cfg.hybrid_fpu_reduction,
            hybrid_root_1ply_blend: cfg.hybrid_root_1ply_blend,
            hybrid_max_mix: cfg.hybrid_max_mix,
            enable_tree_reuse: cfg.enable_tree_reuse,
            enable_adaptive_time: cfg.enable_adaptive_time,
            enable_adaptive_max_mix: cfg.enable_adaptive_max_mix,
            enable_closeout_cert: cfg.enable_closeout_cert,
            enable_dag_tt: cfg.enable_dag_tt,
            enable_cond_duel: cfg.enable_cond_duel,
            enable_neyman_voi: cfg.enable_neyman_voi,
            enable_jit_hs: cfg.enable_jit_hs,
            hybrid_root_noise_eps: 0.0,
            hybrid_root_noise_seed: 0,
            step_cost_u: task.step_cost_u.clamp(0.0, 1.0),
            horizon_rem: rem_h,
            max_steps: state
                .step
                .saturating_add(rem_eval_steps)
                .min(max_eval_steps as u16),
        };

        let out = if cfg.search_mode == AfterstateSearchMode::HybridMcts
            && let Some((pi, pi_ctx, pi_acc)) = pi_prepared.as_ref()
        {
            solver.solve_hybrid(model, pi, &state, &spec, &ctx, &static_acc, pi_ctx, pi_acc)
        } else {
            solver.solve(model, &state, &spec, &ctx, &static_acc)
        };

        leaf_evals_total += out.leaf_evals;
        sims_total += out.sims;
        expanded_nodes_total += out.expanded_decision_nodes;
        solve_elapsed_us += out.elapsed_us;
        if !out.in_deterministic_kill_zone && out.sims > 1 {
            search_steps += 1;
            search_elapsed_us += out.elapsed_us;
            if out.tree_reused {
                tree_reuse_hits += 1;
                reused_visits_total += u64::from(out.reused_visits);
            }
            dag_tt_probes_total += out.dag_tt_probes;
            dag_tt_hits_total += out.dag_tt_hits;
        }
        let pred_u = if out.v_craft.is_finite() {
            out.v_craft.clamp(0.0, 1.0)
        } else {
            0.0
        };
        preds_u.push(pred_u);
        preds_s.push(
            out.expected_remaining_steps
                .is_finite()
                .then_some(out.expected_remaining_steps),
        );
        adv_before.push(adv_steps);

        let act = out.action;
        if steps >= 50 {
            step50_steps += 1;
            step50_preds_u.push(pred_u);
            if act == ExpertAction::Observe {
                step50_observe_steps += 1;
            } else if act == ExpertAction::CarefulObservation {
                step50_careful_obs_steps += 1;
            }
        }

        let pre_quality = state.quality;
        if act.advances_step() {
            adv_steps += 1;
        }
        steps += 1;

        let Some(next_st) = sample_env_step(&state, &spec, act, &mut rng) else {
            break;
        };
        if req_q_episode
            && pre_quality < req_q
            && act == ExpertAction::ByregotsBlessing
            && next_st.quality < req_q
        {
            premature_byregot = true;
        }
        state = next_st;
    }

    let broken = state.is_broken(&spec);
    let completed = state.is_completed(&spec) && !truncated;
    let utility = if completed {
        task.terminal_utility(&state)
    } else {
        0.0
    };
    let full_goal = completed && task.reached_full_goal(&state);

    let mut u_err_sum = 0.0f64;
    let mut s_err_sum = 0.0f64;
    let mut s_cal_samples = 0usize;
    for i in 0..preds_u.len() {
        u_err_sum += f64::from((preds_u[i] - utility).abs());
        if let Some(ps) = preds_s[i] {
            let true_rem = adv_steps.saturating_sub(adv_before[i]) as f32;
            s_err_sum += f64::from((ps - true_rem).abs());
            s_cal_samples += 1;
        }
    }
    let step50_u_signed_err_sum: f64 = step50_preds_u.iter().map(|&p| f64::from(p - utility)).sum();

    let report_sims = if cfg.search_mode == AfterstateSearchMode::HybridMcts {
        sims_total
    } else {
        leaf_evals_total
    };

    CaseEvalResult {
        outcome: ValOodEpisodeOutcome {
            case_index: case.case_index,
            bucket: case.bucket,
            completed,
            broken,
            truncated,
            full_goal,
            utility,
            steps,
            adv_steps,
            sims_total: report_sims,
            elapsed_us: ep_t0.elapsed().as_micros() as u64,
            solve_elapsed_us,
            u_raw_abs_err_sum: u_err_sum,
            e_steps_abs_err_sum: s_err_sum,
            cal_samples: preds_u.len(),
            e_steps_cal_samples: s_cal_samples,
            step50_steps,
            step50_u_signed_err_sum,
            step50_u_cal_samples: step50_preds_u.len(),
            step50_observe_steps,
            step50_careful_obs_steps,
            req_q_episode,
            premature_byregot,
        },
        search_steps,
        sims_total,
        expanded_nodes_total,
        leaves_total: leaf_evals_total,
        search_elapsed_us,
        tree_reuse_hits,
        reused_visits_total,
        dag_tt_probes_total,
        dag_tt_hits_total,
    }
}

/// Load `(AfterstateNnue, Option<PiTiny>)` transparently from either a unified `ICXV abi=2`
/// `.icxv` single file or an `.axv2` + optional `.pxv2` pair.
fn load_v2_weights_and_policy(
    weights_path: &Path,
    policy_override: Option<&Path>,
) -> Result<(AfterstateNnue, Option<PiTiny>, &'static str), String> {
    let raw =
        std::fs::read(weights_path).map_err(|e| format!("read {}: {e}", weights_path.display()))?;
    if raw.len() >= 4 && raw[0..4] == ICXV_MAGIC {
        let AnyIcxvCheckpoint::V2(ckpt) =
            AnyIcxvCheckpoint::from_bytes(&raw).map_err(|e| e.to_string())?
        else {
            return Err(format!(
                "{} is ICXV abi=1; val-ood-v2-afterstate requires ICXV abi=2 or .axv2",
                weights_path.display()
            ));
        };
        let policy = match policy_override {
            Some(pp) => Some(PiTiny::load_from_file(pp)?),
            None => ckpt.policy_model,
        };
        let tag = match ckpt.header.weight_dtype {
            craft_rl::WeightDtype::Fp16 => "ICXV-abi2-FP16->FP32",
            _ => "ICXV-abi2-FP32",
        };
        Ok((ckpt.value_model, policy, tag))
    } else {
        let model = AfterstateNnue::from_bytes(&raw)?;
        let policy = match policy_override {
            Some(pp) => Some(PiTiny::load_from_file(pp)?),
            None => None,
        };
        Ok((model, policy, "AXV2+PXV2-FP32"))
    }
}

/// Evaluate an `.axv2` (+ `.pxv2`) or unified `ICXV abi=2` `.icxv` checkpoint on the frozen
/// 530-episode `val_ood_v1` suite.
pub fn run_val_ood_v2_afterstate(
    weights_path: &Path,
    cfg: &ValOodV2AfterstateConfig,
) -> Result<ValOodReport, String> {
    let (raw_model, raw_policy, fmt_tag) =
        load_v2_weights_and_policy(weights_path, cfg.policy_path.as_deref())?;
    let model = Arc::new(raw_model);
    let policy = match raw_policy {
        Some(pi) => Some(Arc::new(pi)),
        None => {
            if cfg.search_mode == AfterstateSearchMode::HybridMcts {
                return Err(
                    "val-ood-v2-afterstate with --search hybrid-mcts requires ICXV abi=2 with policy or --policy <FILE.pxv2>"
                        .to_string(),
                );
            }
            None
        }
    };

    let v_arch_mid = if model.pairwise {
        "256->[PW128]"
    } else {
        "256"
    };
    let v_arch_out = if model.has_condition_dueling {
        "2+11D"
    } else {
        "2"
    };
    if let Some(_pi) = policy.as_deref() {
        let total_kib =
            (model.instance_fp32_weight_bytes() + PiTiny::fp32_weight_bytes()) as f64 / 1024.0;
        println!(
            "[val-ood-v2-afterstate] loaded ({fmt_tag}) V_as: feat={} ({}d) {}->{}->{}->32->{} ({:.2} KiB) act={} | PiTiny: {}->{}->{}->{} ({:.2} KiB) | total={:.2} KiB FP32 | reuse={} atm={} | SIMD={:?}",
            model.feature_version.name(),
            model.in_dim,
            model.in_dim,
            v_arch_mid,
            model.h2_dim,
            v_arch_out,
            model.instance_fp32_weight_bytes() as f64 / 1024.0,
            model.activation.name(),
            PI_TINY_IN_DIM,
            PI_TINY_H1_DIM,
            PI_TINY_H2_DIM,
            PI_TINY_OUT_DIM,
            PiTiny::fp32_weight_bytes() as f64 / 1024.0,
            total_kib,
            cfg.enable_tree_reuse,
            cfg.enable_adaptive_time,
            detected_simd_isa(),
        );
    } else {
        println!(
            "[val-ood-v2-afterstate] loaded ({fmt_tag}) model: feat={} ({}d) shape={}->{}->{}->32->{} ({} params, {:.2} KiB) act={} | SIMD={:?}",
            model.feature_version.name(),
            model.in_dim,
            model.in_dim,
            v_arch_mid,
            model.h2_dim,
            v_arch_out,
            model.instance_param_count(),
            model.instance_fp32_weight_bytes() as f64 / 1024.0,
            model.activation.name(),
            detected_simd_isa(),
        );
    }

    let mut suite = build_frozen_val_ood_v1();
    if let Some(filter) = cfg.bucket_filter.as_deref() {
        let needles: Vec<String> = filter
            .split(',')
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .collect();
        if !needles.is_empty() {
            suite.retain(|c| {
                let lbl = c.bucket.label().to_ascii_lowercase();
                needles.iter().any(|n| lbl.contains(n))
            });
        }
    }
    if let Some(limit) = cfg.max_episodes {
        suite.truncate(limit.min(suite.len()));
    }
    let t0 = Instant::now();
    let workers = cfg.num_threads.clamp(1, 64);

    let results: Vec<CaseEvalResult> = if workers == 1 {
        let mut solver = AfterstateSolver::new(AfterstateSearchConfig::default());
        suite
            .iter()
            .map(|c| eval_single_case(&model, policy.as_deref(), &mut solver, c, cfg))
            .collect()
    } else {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .map_err(|e| format!("build eval pool: {e}"))?;
        pool.install(|| {
            suite
                .par_iter()
                .map_init(
                    || AfterstateSolver::new(AfterstateSearchConfig::default()),
                    |solver, c| eval_single_case(&model, policy.as_deref(), solver, c, cfg),
                )
                .collect()
        })
    };

    let wall_secs = t0.elapsed().as_secs_f64();
    let total_search_steps: u64 = results.iter().map(|r| r.search_steps).sum();
    let total_sims: u64 = results.iter().map(|r| r.sims_total).sum();
    let total_expanded: u64 = results.iter().map(|r| r.expanded_nodes_total).sum();
    let total_leaves: u64 = results.iter().map(|r| r.leaves_total).sum();
    let total_search_us: u64 = results.iter().map(|r| r.search_elapsed_us).sum();
    let total_reuse_hits: u64 = results.iter().map(|r| r.tree_reuse_hits).sum();
    let total_reused_visits: u64 = results.iter().map(|r| r.reused_visits_total).sum();
    let total_dag_probes: u64 = results.iter().map(|r| r.dag_tt_probes_total).sum();
    let total_dag_hits: u64 = results.iter().map(|r| r.dag_tt_hits_total).sum();

    if total_search_steps > 0 {
        let search_s = (total_search_us as f64 / 1_000_000.0).max(1e-9);
        let sims_per_sec = total_sims as f64 / search_s;
        let sims_per_step = total_sims as f64 / total_search_steps as f64;
        let nodes_per_step = total_expanded as f64 / total_search_steps as f64;
        let leaves_per_step = total_leaves as f64 / total_search_steps as f64;
        let reuse_pct = (total_reuse_hits as f64 / total_search_steps as f64) * 100.0;
        let avg_reused_v = if total_reuse_hits > 0 {
            total_reused_visits as f64 / total_reuse_hits as f64
        } else {
            0.0
        };
        let dag_hit_pct = if total_dag_probes > 0 {
            (total_dag_hits as f64 / total_dag_probes as f64) * 100.0
        } else {
            0.0
        };
        println!(
            "[val-ood-v2-afterstate] search throughput ({}, {}ms budget, {} search steps): {:.0} sims/s | {:.1} sims/step | {:.1} expanded_nodes/step | {:.1} leaves/step | reuse={:.1}% (avg {:.0} warm visits) | dag_tt={:.1}% ({}/{}) | Peak RSS={:.2} MiB",
            cfg.search_mode.name(),
            cfg.budget_ms,
            total_search_steps,
            sims_per_sec,
            sims_per_step,
            nodes_per_step,
            leaves_per_step,
            reuse_pct,
            avg_reused_v,
            dag_hit_pct,
            total_dag_hits,
            total_dag_probes,
            read_peak_rss_mib(),
        );
    }

    let outcomes: Vec<ValOodEpisodeOutcome> = results.into_iter().map(|r| r.outcome).collect();
    Ok(aggregate_val_ood_report(&outcomes, wall_secs))
}

/// Lightweight microbenchmark measuring single-leaf NNUE (+ optional PiTiny) inference latency (μs),
/// parameter count, FP32 footprint, B-Expectimax vs B-Deep vs HybridMcts per-step throughput &
/// expanded decision nodes, and Peak RSS (MiB).
pub fn run_bench_v2_afterstate(
    weights_path: &Path,
    policy_path: Option<&Path>,
    budget_ms: u64,
    width: usize,
) -> Result<(), String> {
    let (model, policy, _fmt_tag) = load_v2_weights_and_policy(weights_path, policy_path)?;
    let suite = build_frozen_val_ood_v1();
    let expert_case = suite
        .iter()
        .find(|c| c.bucket == crate::val_ood_v1::ValOodBucket::B4RobustPlusSturdy)
        .unwrap_or(&suite[0]);
    let std_case = suite
        .iter()
        .find(|c| c.bucket == crate::val_ood_v1::ValOodBucket::UndergearedFourBallSpecial)
        .unwrap_or(&suite[0]);

    let spec = &expert_case.task.spec;
    let ctx = AfterstateStaticContext::new(
        spec,
        expert_case.task.quality_tiers,
        expert_case.task.utility_weights,
        expert_case.task.step_cost_u,
        false,
    );
    let static_acc = model.prepare_static(&ctx);
    let init_st = ExpertState::initial(spec);
    let afterstate = AfterstateV2 {
        state: init_st,
        next_orb_mode: NextOrbMode::FreshStatic,
    };
    let dyn_f = encode_afterstate_dynamic_versioned(
        model.feature_version,
        &afterstate,
        spec,
        &ctx,
        None,
        85,
    );

    let iters = 100_000usize;
    let mut acc_v = 0.0f32;
    for _ in 0..5_000 {
        acc_v += model.eval_sparse(&static_acc, &dyn_f).v_craft;
    }

    let t_eval = Instant::now();
    for _ in 0..iters {
        acc_v += std::hint::black_box(model.eval_sparse(&static_acc, &dyn_f).v_craft);
    }
    let eval_ns = t_eval.elapsed().as_nanos() as f64 / iters as f64;

    let t_enc_eval = Instant::now();
    for _ in 0..iters {
        let df = encode_afterstate_dynamic_versioned(
            model.feature_version,
            &afterstate,
            spec,
            &ctx,
            None,
            85,
        );
        acc_v += std::hint::black_box(model.eval_sparse(&static_acc, &df).v_craft);
    }
    let enc_eval_ns = t_enc_eval.elapsed().as_nanos() as f64 / iters as f64;
    let _ = std::hint::black_box(acc_v);

    let bench_solver = |label: &str, mode: AfterstateSearchMode, case: &ValOodCase| {
        let s = &case.task.spec;
        let c = AfterstateStaticContext::new(
            s,
            case.task.quality_tiers,
            case.task.utility_weights,
            case.task.step_cost_u,
            false,
        );
        let sa = model.prepare_static(&c);
        let st = ExpertState::initial(s);
        let mut solver = AfterstateSolver::new(AfterstateSearchConfig {
            mode,
            budget_ms,
            width,
            step_cost_u: case.task.step_cost_u,
            ..AfterstateSearchConfig::default()
        });
        let out = if mode == AfterstateSearchMode::HybridMcts
            && let Some(pi) = policy.as_ref()
        {
            let pi_ctx = StaticFeatureContextV2::new(
                s,
                case.task.quality_tiers,
                case.task.utility_weights,
                case.task.step_cost_u,
                false,
            );
            let pi_acc = pi.prepare_static(&pi_ctx);
            solver.solve_hybrid(&model, pi, &st, s, &c, &sa, &pi_ctx, &pi_acc)
        } else {
            solver.solve(&model, &st, s, &c, &sa)
        };
        println!(
            "  {:<32} | act={:<20} | v={:.4} sec={:.1}s | sims={:>6} nodes={:>5} leaves={:>6} | wall={:.2} ms",
            label,
            out.action.canonical_name(),
            out.v_craft,
            out.seconds,
            out.sims,
            out.expanded_decision_nodes,
            out.leaf_evals,
            out.elapsed_us as f64 / 1000.0,
        );
    };

    println!("=== v2-afterstate / v2-hybrid Microbenchmark ===");
    println!(
        "V_as: {} | feat={} ({}d) h2={} pairwise={} duel11={} act={} | params={} | FP32={:.2} KiB | SIMD={:?}",
        weights_path.display(),
        model.feature_version.name(),
        model.in_dim,
        model.h2_dim,
        model.pairwise,
        model.has_condition_dueling,
        model.activation.name(),
        model.instance_param_count(),
        model.instance_fp32_weight_bytes() as f64 / 1024.0,
        detected_simd_isa(),
    );
    println!(
        "Single-leaf V_as: eval_sparse = {:.3} us ({:.0} ns) | encode+eval_sparse = {:.3} us ({:.0} ns)",
        eval_ns / 1000.0,
        eval_ns,
        enc_eval_ns / 1000.0,
        enc_eval_ns,
    );
    if let Some(pi) = policy.as_ref() {
        let pi_ctx = StaticFeatureContextV2::new(
            spec,
            expert_case.task.quality_tiers,
            expert_case.task.utility_weights,
            expert_case.task.step_cost_u,
            false,
        );
        let pi_acc = pi.prepare_static(&pi_ctx);
        let dyn_pi = pi_ctx.encode_state_dynamic_sparse(&init_st, None);
        let mut acc_p = 0.0f32;
        for _ in 0..5_000 {
            acc_p += pi.eval_sparse_logits(&pi_acc, &dyn_pi)[0];
        }
        let t_pi = Instant::now();
        for _ in 0..iters {
            acc_p += std::hint::black_box(pi.eval_sparse_logits(&pi_acc, &dyn_pi)[0]);
        }
        let pi_ns = t_pi.elapsed().as_nanos() as f64 / iters as f64;
        let t_pi_enc = Instant::now();
        for _ in 0..iters {
            let dp = pi_ctx.encode_state_dynamic_sparse(&init_st, None);
            acc_p += std::hint::black_box(pi.eval_sparse_logits(&pi_acc, &dp)[0]);
        }
        let pi_enc_ns = t_pi_enc.elapsed().as_nanos() as f64 / iters as f64;
        let _ = std::hint::black_box(acc_p);
        println!(
            "Single-node PiTiny: eval_sparse = {:.3} us ({:.0} ns) | encode+eval_sparse = {:.3} us ({:.0} ns) | FP32={:.2} KiB (total={:.2} KiB)",
            pi_ns / 1000.0,
            pi_ns,
            pi_enc_ns / 1000.0,
            pi_enc_ns,
            PiTiny::fp32_weight_bytes() as f64 / 1024.0,
            (model.instance_fp32_weight_bytes() + PiTiny::fp32_weight_bytes()) as f64 / 1024.0,
        );
    }

    bench_solver(
        "B-Expectimax (Expert K>=5)",
        AfterstateSearchMode::Expectimax,
        expert_case,
    );
    bench_solver(
        "B-Deep       (Expert K>=5)",
        AfterstateSearchMode::AfterstateDeep,
        expert_case,
    );
    if policy.is_some() {
        bench_solver(
            "HybridMcts   (Expert K>=5)",
            AfterstateSearchMode::HybridMcts,
            expert_case,
        );
    }
    bench_solver(
        "B-Expectimax (4-ball K<=4)",
        AfterstateSearchMode::Expectimax,
        std_case,
    );
    bench_solver(
        "B-Deep       (4-ball K<=4)",
        AfterstateSearchMode::AfterstateDeep,
        std_case,
    );
    if policy.is_some() {
        bench_solver(
            "HybridMcts   (4-ball K<=4)",
            AfterstateSearchMode::HybridMcts,
            std_case,
        );
    }
    println!("Peak RSS (VmHWM): {:.2} MiB", read_peak_rss_mib());

    Ok(())
}
