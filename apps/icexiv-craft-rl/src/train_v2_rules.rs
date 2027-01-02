#![forbid(unsafe_code)]

//! Shared training helpers for `v2-afterstate` AVI, `PiTiny` distillation, and Stage 3 ExIt 2.1:
//!
//! 1. **Unified Just-in-Time `HeartAndSoul` (JIT-HS)**:
//!    - Delegates directly to [`craft_rl::JitHsFollowupConstraint`] and
//!      [`craft_rl::filter_legal_actions_with_hs_constraint_into`] so Stage 1 AVI, Stage 2
//!      distillation, Stage 3 ExIt 2.1 (`HybridMcts` 256-sim tree + root), and `RandomStarts`
//!      share 100% identical JIT-HS semantics.
//!    - Preserves base legal action masks (`enable_jit_hs = false`) for `PiTiny` supervision so
//!      JIT-masked actions receive explicit `0.0` target probability even on legacy `v0.2.1`
//!      clients without search-side JIT-HS pruning.
//!
//! 2. **Zero Artificial Delineation Cost (`c_delin = 0.0`)**:
//!    - Pure `v_craft - sec_cost * seconds` objective across all 3 stages; Crafter's Delineations
//!      are traded off naturally by their true `+2.0s` animation time alone.
//!
//! 3. **Non-`MaterialMiracle` `HS_avail -> HS_active` Counterfactual Symmetry (`feat[255] -> feat[256]`)**:
//!    - Under JIT-HS, non-`MaterialMiracle` trajectories never create Afterstates with
//!      `HS_active = 1` (`feat[256] = 1`), leaving `feat[256]` populated exclusively by
//!      `HS -> MaterialMiracle` cosmic burst states and risking OOD `-5s` time hallucinations on
//!      non-MM recipes over long 24k-round training.
//!    - On eligible non-MM Afterstates (`HS_avail = 1, HS_active = 0, mm_charges == 0, mm_left == 0`),
//!      emitting a counterfactual twin swapping ONLY `feat[255] -> feat[256]` with identical
//!      `(target_v, target_s)` anchors `ΔV ≈ 0, ΔS ≈ 0s` without touching the 296d feature schema
//!      while preserving genuine `HS_active × MM_left` synergy on `MaterialMiracle` crafts.

use craft_rl::features_v2_afterstate::OFF_V21_FLAGS;
use craft_rl::{
    AfterstateFeatureVersion, AfterstateNnue, AfterstateStaticContext, AfterstateV2,
    HybridRootActionStats, JitHsFollowupConstraint, NextOrbMode, SparseFeature, StaticHiddenAcc,
    ValuePair, apply_zero_step_free_action, encode_afterstate_dynamic_versioned,
    eval_action_1ply_with_jit_hs, eval_action_2ply_with_jit_hs, eval_state_1ply_best_with_jit_hs,
    filter_legal_actions_with_hs_constraint_into, is_zero_step_free_action,
};
use craft_sim::{EXPERT_ACTION_COUNT, ExpertAction, ExpertRecipeSpec, ExpertSim, ExpertState};

use crate::curriculum_v1::CurriculumTaskV1;
use crate::rng::FastRng;

const MAX_ZERO_STEP_STREAK: u8 = 2;

/// Round 2: artificial delineation penalty is strictly disabled (`0.0`).
pub const DEFAULT_DELINEATION_COST_MAX: f32 = 0.0;

/// Probability of emitting a counterfactual `(feat[255] HS_avail -> feat[256] HS_active)` twin
/// sample on eligible non-`MaterialMiracle` Afterstates during Stage 1 AVI & Stage 3 ExIt training.
pub const HS_ACTIVE_COUNTERFACTUAL_PROB: f32 = 0.25;

/// Returns `true` iff `afterstate` is a non-`MaterialMiracle` state with `HS_avail = 1` and
/// `HS_active = 0`, where flipping `HS_avail -> HS_active` is Bellman-invariant (`ΔV = 0`,
/// `ΔS ∈ [-2s, 0s]`).
#[inline]
pub const fn is_hs_cf_eligible(afterstate: &AfterstateV2) -> bool {
    let s = &afterstate.state;
    s.buffs.heart_and_soul_available
        && !s.buffs.heart_and_soul_active
        && s.material_miracle_left == 0
        && s.material_miracle_charges == 0
        && !matches!(afterstate.next_orb_mode, NextOrbMode::MaterialMiracle)
}

/// Construct the exact sparse feature vector corresponding to flipping
/// `(heart_and_soul_available = true, heart_and_soul_active = false)` to
/// `(heart_and_soul_available = false, heart_and_soul_active = true)` on a `V2_1` (296d)
/// non-`MaterialMiracle` Afterstate.
///
/// All derived `V2_1` upper-bound features already treat `HS_avail || HS_active` identically, so
/// swapping `OFF_V21_FLAGS + 4` (`255`) -> `OFF_V21_FLAGS + 5` (`256`) is bit-for-bit exact.
pub fn make_hs_active_counterfactual_twin(
    feature_version: AfterstateFeatureVersion,
    features: &[SparseFeature],
) -> Option<Vec<SparseFeature>> {
    if feature_version != AfterstateFeatureVersion::V2_1 {
        return None;
    }
    let idx_avail = (OFF_V21_FLAGS + 4) as u16;
    let idx_active = (OFF_V21_FLAGS + 5) as u16;
    let pos = features.iter().position(|f| f.idx == idx_avail)?;
    if features.iter().any(|f| f.idx == idx_active) {
        return None;
    }
    let mut twin = features.to_vec();
    twin[pos].idx = idx_active;
    Some(twin)
}

/// Returns the required JIT follow-up constraint immediately after playing `HeartAndSoul`,
/// delegating directly to [`craft_rl::JitHsFollowupConstraint`].
#[inline]
pub const fn is_jit_hs_followup(state: &ExpertState, action: ExpertAction) -> bool {
    match JitHsFollowupConstraint::after_expanding_heart_and_soul(state) {
        Some(c) => c.allows(action),
        None => false,
    }
}

/// Returns `true` iff popping `HeartAndSoul` at `state` is permitted under unified `craft_rl`
/// JIT-HS rules and has at least one legal JIT follow-up action.
pub fn has_valid_jit_hs_followup(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    ctx: &AfterstateStaticContext,
    horizon_rem: Option<u16>,
    apply_finish_safety: bool,
) -> bool {
    let Some(constraint) = JitHsFollowupConstraint::after_expanding_heart_and_soul(state) else {
        return false;
    };
    let Some(after_hs) = apply_zero_step_free_action(state, spec, ExpertAction::HeartAndSoul)
    else {
        return false;
    };
    if after_hs.is_terminal(spec) {
        return false;
    }
    let mut followups = [ExpertAction::BasicSynthesis; EXPERT_ACTION_COUNT];
    let n = filter_legal_actions_with_hs_constraint_into(
        &after_hs,
        spec,
        ctx,
        horizon_rem,
        apply_finish_safety,
        constraint,
        true,
        &mut followups,
    );
    n > 0
}

/// Filter legal actions for training using unified `craft_rl` JIT-HS rules and `zero_step_streak`.
///
/// Also writes the legacy (`enable_jit_hs = false`) legal action set into `base_out` so policy
/// distillation and ExIt place explicit `0.0` target probability on JIT-masked actions (teaching
/// `PiTiny` to suppress non-JIT `HeartAndSoul` transitions even on unmodified `v0.2.1` clients).
#[allow(clippy::too_many_arguments)]
pub fn filter_legal_actions_train_with_base(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    ctx: &AfterstateStaticContext,
    horizon_rem: Option<u16>,
    apply_finish_safety: bool,
    zero_step_streak: u8,
    just_used_hs: bool,
    out: &mut [ExpertAction; EXPERT_ACTION_COUNT],
    base_out: &mut [ExpertAction; EXPERT_ACTION_COUNT],
) -> (usize, usize) {
    let mut raw_base = [ExpertAction::BasicSynthesis; EXPERT_ACTION_COUNT];
    let raw_base_len = filter_legal_actions_with_hs_constraint_into(
        state,
        spec,
        ctx,
        horizon_rem,
        apply_finish_safety,
        JitHsFollowupConstraint::None,
        false,
        &mut raw_base,
    );
    let mut base_len = 0usize;
    for &a in &raw_base[..raw_base_len] {
        if zero_step_streak >= MAX_ZERO_STEP_STREAK && is_zero_step_free_action(a) {
            continue;
        }
        base_out[base_len] = a;
        base_len += 1;
    }

    let hs_constraint = if just_used_hs {
        JitHsFollowupConstraint::after_expanding_heart_and_soul(state)
            .unwrap_or(JitHsFollowupConstraint::None)
    } else {
        JitHsFollowupConstraint::None
    };
    let mut raw_jit = [ExpertAction::BasicSynthesis; EXPERT_ACTION_COUNT];
    let raw_jit_len = filter_legal_actions_with_hs_constraint_into(
        state,
        spec,
        ctx,
        horizon_rem,
        apply_finish_safety,
        hs_constraint,
        true,
        &mut raw_jit,
    );

    let mut len = 0usize;
    for &a in &raw_jit[..raw_jit_len] {
        if zero_step_streak >= MAX_ZERO_STEP_STREAK && is_zero_step_free_action(a) {
            continue;
        }
        if !just_used_hs
            && a == ExpertAction::HeartAndSoul
            && !has_valid_jit_hs_followup(state, spec, ctx, horizon_rem, apply_finish_safety)
        {
            continue;
        }
        out[len] = a;
        len += 1;
    }

    if len == 0 && base_len > 0 {
        out[..base_len].copy_from_slice(&base_out[..base_len]);
        len = base_len;
    }
    (len, base_len)
}

/// Convenience wrapper returning only the unified JIT-HS-filtered training actions.
#[allow(clippy::too_many_arguments)]
pub fn filter_legal_actions_train_into(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    ctx: &AfterstateStaticContext,
    horizon_rem: Option<u16>,
    apply_finish_safety: bool,
    zero_step_streak: u8,
    just_used_hs: bool,
    out: &mut [ExpertAction; EXPERT_ACTION_COUNT],
) -> usize {
    let mut base = [ExpertAction::BasicSynthesis; EXPERT_ACTION_COUNT];
    filter_legal_actions_train_with_base(
        state,
        spec,
        ctx,
        horizon_rem,
        apply_finish_safety,
        zero_step_streak,
        just_used_hs,
        out,
        &mut base,
    )
    .0
}

/// Exact 1-ply training evaluation delegating directly to `craft_rl` unified JIT-HS (`c_delin = 0`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn eval_action_1ply_train(
    model: &AfterstateNnue,
    static_acc: &StaticHiddenAcc,
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    ctx: &AfterstateStaticContext,
    action: ExpertAction,
    sec_cost: f32,
    horizon_rem: Option<u16>,
    zero_step_streak: u8,
    max_steps: u16,
    leaf_evals: &mut u64,
) -> ValuePair {
    eval_action_1ply_with_jit_hs(
        model,
        static_acc,
        state,
        spec,
        ctx,
        action,
        sec_cost,
        horizon_rem,
        zero_step_streak,
        max_steps,
        true,
        leaf_evals,
    )
}

/// Exact 1-ply training Bellman backup delegating directly to `craft_rl` unified JIT-HS (`c_delin = 0`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn eval_state_1ply_best_train(
    model: &AfterstateNnue,
    static_acc: &StaticHiddenAcc,
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    ctx: &AfterstateStaticContext,
    sec_cost: f32,
    horizon_rem: Option<u16>,
    zero_step_streak: u8,
    just_used_hs: bool,
    max_steps: u16,
    leaf_evals: &mut u64,
) -> (Option<ExpertAction>, ValuePair) {
    let hs_constraint = if just_used_hs {
        JitHsFollowupConstraint::after_expanding_heart_and_soul(state)
            .unwrap_or(JitHsFollowupConstraint::None)
    } else {
        JitHsFollowupConstraint::None
    };
    eval_state_1ply_best_with_jit_hs(
        model,
        static_acc,
        state,
        spec,
        ctx,
        sec_cost,
        horizon_rem,
        zero_step_streak,
        max_steps,
        hs_constraint,
        true,
        leaf_evals,
    )
}

/// Exact 2-ply training Expectimax evaluation delegating directly to `craft_rl` unified JIT-HS (`c_delin = 0`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn eval_action_2ply_train(
    model: &AfterstateNnue,
    static_acc: &StaticHiddenAcc,
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    ctx: &AfterstateStaticContext,
    action: ExpertAction,
    sec_cost: f32,
    horizon_rem: Option<u16>,
    zero_step_streak: u8,
    max_steps: u16,
    leaf_evals: &mut u64,
) -> ValuePair {
    eval_action_2ply_with_jit_hs(
        model,
        static_acc,
        state,
        spec,
        ctx,
        action,
        sec_cost,
        horizon_rem,
        zero_step_streak,
        max_steps,
        true,
        leaf_evals,
    )
}

/// Combine static and dynamic sparse afterstate features into one training sample vector.
#[inline]
pub fn combine_afterstate_sparse(
    feature_version: AfterstateFeatureVersion,
    ctx: &AfterstateStaticContext,
    afterstate: &AfterstateV2,
    spec: &ExpertRecipeSpec,
    horizon_rem: Option<u16>,
    max_steps: u16,
) -> Vec<SparseFeature> {
    let dyn_f = encode_afterstate_dynamic_versioned(
        feature_version,
        afterstate,
        spec,
        ctx,
        horizon_rem,
        max_steps,
    );
    let st_s = ctx.static_features.as_slice();
    let dy_s = dyn_f.as_slice();
    let mut out = Vec::with_capacity(st_s.len() + dy_s.len());
    out.extend_from_slice(st_s);
    out.extend_from_slice(dy_s);
    out
}

/// JIT-HS-clean `RandomStarts` generator shared across Stage 1 AVI, Stage 2 Distillation, and
/// Stage 3 ExIt: never leaves an unconsumed dangling `HS_active = 1` state on non-`MaterialMiracle`
/// crafts because whenever `HeartAndSoul` is sampled, its immediate JIT follow-up is executed
/// atomically in the same turn.
pub fn generate_random_start_state_train(
    task: &CurriculumTaskV1,
    ctx: &AfterstateStaticContext,
    rng: &mut FastRng,
) -> (ExpertState, Option<u16>) {
    let mut state = ExpertState::initial(&task.spec);
    let mut h_rem = task.horizon_limit;
    let target_k = rng.gen_range_i32(1, 16) as usize;
    let mut actions = [ExpertAction::BasicSynthesis; EXPERT_ACTION_COUNT];

    for _ in 0..target_k {
        if state.is_terminal(&task.spec) || h_rem == Some(0) {
            break;
        }
        let n = filter_legal_actions_train_into(
            &state,
            &task.spec,
            ctx,
            h_rem,
            false,
            0,
            false,
            &mut actions,
        );
        if n == 0 {
            break;
        }
        let act = actions[rng.gen_usize(n)];

        if act == ExpertAction::HeartAndSoul {
            // Execute HeartAndSoul + an immediate JIT follow-up atomically so RandomStarts never
            // manufactures an unnatural hanging `HS_active = 1` starting state.
            let Some(after_hs) = apply_zero_step_free_action(&state, &task.spec, act) else {
                break;
            };
            if after_hs.is_terminal(&task.spec) {
                break;
            }
            let mut followups = [ExpertAction::BasicSynthesis; EXPERT_ACTION_COUNT];
            let fn_len = filter_legal_actions_train_into(
                &after_hs,
                &task.spec,
                ctx,
                h_rem,
                false,
                1,
                true,
                &mut followups,
            );
            if fn_len == 0 {
                break;
            }
            let f_act = followups[rng.gen_usize(fn_len)];
            let sr = f32::from(ExpertSim::success_rate(&after_hs, f_act)) / 100.0;
            let succ = sr >= 1.0 || rng.next_f32() < sr;
            let next_cond =
                task.spec
                    .conditions
                    .sample_next_for_action(&after_hs, f_act, rng.next_f32());
            let Some(ns) = ExpertSim::apply_step(&after_hs, &task.spec, f_act, succ, next_cond)
                .map(|o| o.next_state)
            else {
                break;
            };
            if ns.is_terminal(&task.spec) {
                break;
            }
            if f_act.advances_step() {
                h_rem = h_rem.map(|h| h.saturating_sub(1));
            }
            state = ns;
            continue;
        }

        let next_st = if is_zero_step_free_action(act) {
            apply_zero_step_free_action(&state, &task.spec, act)
        } else {
            let sr = f32::from(ExpertSim::success_rate(&state, act)) / 100.0;
            let succ = sr >= 1.0 || rng.next_f32() < sr;
            let next_cond =
                task.spec
                    .conditions
                    .sample_next_for_action(&state, act, rng.next_f32());
            ExpertSim::apply_step(&state, &task.spec, act, succ, next_cond).map(|o| o.next_state)
        };
        let Some(ns) = next_st else {
            break;
        };
        if ns.is_terminal(&task.spec) {
            break;
        }
        if act.advances_step() {
            h_rem = h_rem.map(|h| h.saturating_sub(1));
        }
        state = ns;
    }

    (state, h_rem)
}

/// ExIt 2.1 root candidate view aligned 1-to-1 with `craft_rl` JIT-HS `HybridMcts` (`c_delin = 0`).
pub struct AdjustedExitRoot {
    /// Surviving JIT-HS-legal root candidates directly from `HybridMcts` (unmodified pure scores).
    pub stats: Vec<HybridRootActionStats>,
    /// Bitmask of ALL legacy-legal root actions (`enable_jit_hs = false`), so JIT-masked actions
    /// receive explicit `0.0` target probability in `PiTiny` for old `v0.2.1` clients.
    pub base_legal_bits: u64,
    /// Greedy best action under pure `v_craft - sec_cost * seconds`.
    pub best_action: ExpertAction,
    /// Root `(v_craft, seconds)` estimate of `best_action`.
    pub best_vp: ValuePair,
}

#[allow(clippy::too_many_arguments)]
pub fn adjust_exit_root_stats_for_train(
    raw_stats: &[HybridRootActionStats],
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    v_ctx: &AfterstateStaticContext,
    horizon_rem: Option<u16>,
    zero_step_streak: u8,
    just_used_hs: bool,
) -> Option<AdjustedExitRoot> {
    if raw_stats.is_empty() {
        return None;
    }

    // Include legacy-legal actions (`enable_jit_hs = false`) in `base_legal_bits` so PiTiny
    // explicitly learns 0.0 mass on Good/Exc HS and non-consumer follow-ups.
    let mut base_legal_bits = 0u64;
    let mut legacy_acts = [ExpertAction::BasicSynthesis; EXPERT_ACTION_COUNT];
    let legacy_n = filter_legal_actions_with_hs_constraint_into(
        state,
        spec,
        v_ctx,
        horizon_rem,
        true,
        JitHsFollowupConstraint::None,
        false,
        &mut legacy_acts,
    );
    for &a in &legacy_acts[..legacy_n] {
        if zero_step_streak >= MAX_ZERO_STEP_STREAK && is_zero_step_free_action(a) {
            continue;
        }
        base_legal_bits |= 1u64 << craft_rl::action_index(a);
    }

    let mut kept: Vec<HybridRootActionStats> = Vec::with_capacity(raw_stats.len());
    for &st in raw_stats {
        if zero_step_streak >= MAX_ZERO_STEP_STREAK && is_zero_step_free_action(st.action) {
            continue;
        }
        base_legal_bits |= 1u64 << craft_rl::action_index(st.action);

        let allowed = if just_used_hs {
            is_jit_hs_followup(state, st.action)
        } else if st.action == ExpertAction::HeartAndSoul {
            has_valid_jit_hs_followup(state, spec, v_ctx, horizon_rem, true)
        } else {
            true
        };
        if allowed {
            kept.push(st);
        }
    }
    if kept.is_empty() {
        for &st in raw_stats {
            if !(zero_step_streak >= MAX_ZERO_STEP_STREAK && is_zero_step_free_action(st.action)) {
                kept.push(st);
            }
        }
    }
    if kept.is_empty() {
        return None;
    }

    let mut best_i = 0usize;
    let mut best_score = f32::NEG_INFINITY;
    for (i, st) in kept.iter().enumerate() {
        if st.score > best_score {
            best_score = st.score;
            best_i = i;
        }
    }

    let best = kept[best_i];
    Some(AdjustedExitRoot {
        best_action: best.action,
        best_vp: ValuePair {
            v_craft: best.v_craft.clamp(0.0, 1.0),
            seconds: best.seconds.clamp(1.0, 180.0),
        },
        stats: kept,
        base_legal_bits,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::curriculum_v1::sample_curriculum_v1_task;
    use craft_sim::CraftCondition;

    #[test]
    fn default_delineation_cost_is_strictly_zero() {
        assert_eq!(DEFAULT_DELINEATION_COST_MAX, 0.0);
    }

    #[test]
    fn jit_hs_delegates_to_craft_rl_and_enforces_mm_exception() {
        let mut spec = craft_sim::damaged_waterway_component_preset(&craft_sim::CrafterProfile {
            heart_and_soul: true,
            quick_innovation: true,
            ..craft_sim::CrafterProfile::default()
        });
        spec.material_miracle_charges = 0;
        let mut st = ExpertState::initial(&spec);

        st.condition = CraftCondition::Normal;
        assert!(is_jit_hs_followup(&st, ExpertAction::IntensiveSynthesis));
        assert!(is_jit_hs_followup(&st, ExpertAction::PreciseTouch));
        assert!(is_jit_hs_followup(&st, ExpertAction::TricksOfTheTrade));
        assert!(!is_jit_hs_followup(&st, ExpertAction::MaterialMiracle));
        assert!(!is_jit_hs_followup(&st, ExpertAction::Reflect));
        assert!(!is_jit_hs_followup(&st, ExpertAction::MuscleMemory));

        st.condition = CraftCondition::Good;
        assert!(!is_jit_hs_followup(&st, ExpertAction::IntensiveSynthesis));
        assert!(!is_jit_hs_followup(&st, ExpertAction::PreciseTouch));
        assert!(!is_jit_hs_followup(&st, ExpertAction::TricksOfTheTrade));
        assert!(!is_jit_hs_followup(&st, ExpertAction::MaterialMiracle));

        st.material_miracle_charges = 1;
        st.material_miracle_left = 0;
        assert!(is_jit_hs_followup(&st, ExpertAction::MaterialMiracle));
        assert!(!is_jit_hs_followup(&st, ExpertAction::PreciseTouch));
    }

    #[test]
    fn hs_active_counterfactual_twin_matches_exact_v21_encoding_bit_for_bit() {
        let mut spec = craft_sim::damaged_waterway_component_preset(&craft_sim::CrafterProfile {
            heart_and_soul: true,
            quick_innovation: true,
            ..craft_sim::CrafterProfile::default()
        });
        spec.material_miracle_charges = 0;
        let ctx = AfterstateStaticContext::from_spec(&spec, 0.5, false);

        let mut st_avail = ExpertState::initial(&spec);
        st_avail.step = 6;
        st_avail.progress = 2000;
        st_avail.quality = 4000;
        st_avail.durability = 40;
        st_avail.cp = 500;
        st_avail.buffs.heart_and_soul_available = true;
        st_avail.buffs.heart_and_soul_active = false;

        let af_avail = AfterstateV2 {
            state: st_avail,
            next_orb_mode: NextOrbMode::FreshStatic,
        };
        assert!(is_hs_cf_eligible(&af_avail));

        let mut st_active = st_avail;
        st_active.buffs.heart_and_soul_available = false;
        st_active.buffs.heart_and_soul_active = true;
        let af_active = AfterstateV2 {
            state: st_active,
            next_orb_mode: NextOrbMode::FreshStatic,
        };
        assert!(!is_hs_cf_eligible(&af_active));

        let feats_avail = combine_afterstate_sparse(
            AfterstateFeatureVersion::V2_1,
            &ctx,
            &af_avail,
            &spec,
            None,
            160,
        );
        let feats_active = combine_afterstate_sparse(
            AfterstateFeatureVersion::V2_1,
            &ctx,
            &af_active,
            &spec,
            None,
            160,
        );
        let twin = make_hs_active_counterfactual_twin(AfterstateFeatureVersion::V2_1, &feats_avail)
            .expect("eligible V2_1 sample must produce twin");
        assert_eq!(twin.len(), feats_active.len());
        for (a, b) in twin.iter().zip(feats_active.iter()) {
            assert_eq!(a.idx, b.idx);
            assert!((a.val - b.val).abs() < 1e-7);
        }

        // Cosmic craft with MaterialMiracle charges must NOT be counterfactual-eligible
        let mut st_mm = st_avail;
        st_mm.material_miracle_charges = 1;
        let af_mm = AfterstateV2 {
            state: st_mm,
            next_orb_mode: NextOrbMode::FreshStatic,
        };
        assert!(!is_hs_cf_eligible(&af_mm));
    }

    #[test]
    fn random_starts_never_manufactures_dangling_hs_active_without_material_miracle() {
        let mut rng = FastRng::new(2027_0102);
        let mut checked_specialist = 0usize;
        for _ in 0..2_000 {
            let task = sample_curriculum_v1_task(&mut rng);
            if !task.spec.specialist {
                continue;
            }
            checked_specialist += 1;
            let ctx = AfterstateStaticContext::new(
                &task.spec,
                task.quality_tiers,
                task.utility_weights,
                task.step_cost_u,
                task.horizon_limit.is_some(),
            );
            let (st, _) = generate_random_start_state_train(&task, &ctx, &mut rng);
            if st.buffs.heart_and_soul_active {
                assert!(
                    st.material_miracle_left > 0 || task.spec.material_miracle_charges > 0,
                    "RandomStarts manufactured dangling HS_active=1 on non-MaterialMiracle craft!"
                );
            }
        }
        assert!(checked_specialist > 500);
    }
}
