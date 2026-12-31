#![forbid(unsafe_code)]

//! Dual online search engines sharing the exact same `v2-afterstate` NNUE pure-value network
//! and deterministic safety guardrails (`ProgressFinishOracle`, `TrainedEye` 1-step kill, and
//! `reqQ > 0` unmet hard-threshold premature-completion pruning aligned with `main @ 2af793e`):
//!
//! 1. **B-Expectimax** ([`AfterstateSearchMode::Expectimax`]):
//!    - Pure stack recursion (`0 B` persistent tree memory).
//!    - High-entropy (`K >= 5`): 2-ply exact enumeration of `(success/fail) × all orb conditions`
//!      with configurable `width` (`6..18`) + selective 3-ply deepening of Top-K contested root
//!      candidates within `budget_ms`.
//!    - Low-entropy (`K <= 4`): automatic 3-ply, escalating to 4-ply in narrow endgames.
//!
//! 2. **B-Deep** ([`AfterstateSearchMode::AfterstateDeep`]):
//!    - Top-level exact expansion of every root action's Afterstate orb outcomes (eliminating
//!      shallow sampling jitter), followed by asymmetric UCB / Best-First deep drilling down
//!      high-value lines within `budget_ms` using a bounded reusable arena (`< 2 MiB`).

use std::time::{Duration, Instant};

use craft_sim::{
    CraftCondition, EXPERT_ACTION_COUNT, ExpertAction, ExpertRecipeSpec, ExpertSim, ExpertState,
    UtilityWeights, unified_terminal_reward,
};
use serde::{Deserialize, Serialize};

use crate::afterstate_v2::{
    AfterstateBranch, AfterstateV2, apply_zero_step_free_action, count_active_orb_outcomes,
    expand_action_afterstates_into, is_zero_step_free_action,
};
use crate::features_v2_afterstate::{AfterstateStaticContext, encode_afterstate_dynamic_versioned};
use crate::finish_oracle::{
    UNLIMITED_FINISH_HORIZON, is_low_margin_for_finish, with_tls_finish_oracle,
};
use crate::neural::speed_pref_to_lambda;
use crate::nnue_v2::{AfterstateNnue, StaticHiddenAcc};

const MAX_ZERO_STEP_STREAK: u8 = 2;
const MAX_DEEP_NODES: usize = 12_288;
const MAX_DEEP_DEPTH: u8 = 10;

/// Broken / timed-out terminal penalty in seconds (equivalent to `v1`'s
/// `BROKEN_TERMINAL_PENALTY_STEPS = 64.0` × `2.5 s/step`), preventing `(v = 0, s = 0)`
/// from letting `-sec_cost * seconds` reward active suicide over continuing the craft.
pub const BROKEN_TERMINAL_PENALTY_SECONDS: f32 = 160.0;

/// Tiny completion tie-breaker for unmet `reqQ > 0` completed crafts (aligned 1-to-1 with
/// `solver.rs`'s `HARD_THRESHOLD_COMPLETION_EPS = 1e-4`): never overrides any quality-meeting
/// line, yet strictly prefers completing over breaking even when `sec_cost == 0`.
pub const HARD_THRESHOLD_COMPLETION_EPS: f32 = 1e-4;

/// Default hard advancing-step cap inside search trees (aligned with `val_ood_v1` `MAX_EVAL_STEPS`).
pub const DEFAULT_SEARCH_MAX_STEPS: u16 = 85;

const TIMEOUT_TERMINAL_VALUE: ValuePair = ValuePair {
    v_craft: 0.0,
    seconds: BROKEN_TERMINAL_PENALTY_SECONDS,
};

/// Selectable search engine sharing the exact same `v2-afterstate` NNUE value network.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum AfterstateSearchMode {
    /// B-Expectimax: adaptive 2/3-ply exact Expectimax with selective deepening (0 B tree RSS).
    #[default]
    Expectimax,
    /// B-Deep: top-level exact orb expansion + asymmetric UCB/Best-First deep drilling.
    AfterstateDeep,
    /// Zero-retrain regime-adaptive hybrid router: `K <= 4` uses `Expectimax` (exact 3/4-ply),
    /// `K >= 5` uses `AfterstateDeep` (exact top-level orb expansion + asymmetric deep drilling).
    Hybrid,
}

impl AfterstateSearchMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "expectimax" | "b-expectimax" => Ok(Self::Expectimax),
            "afterstate-deep" | "afterstate_deep" | "deep" | "b-deep" => Ok(Self::AfterstateDeep),
            "hybrid" | "b-hybrid" => Ok(Self::Hybrid),
            other => Err(format!(
                "unknown search mode `{other}` (expected `expectimax`, `afterstate-deep`, or `hybrid`)"
            )),
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Expectimax => "expectimax",
            Self::AfterstateDeep => "afterstate-deep",
            Self::Hybrid => "hybrid",
        }
    }

    /// Resolve concrete search engine for `spec`: `Hybrid` routes `K <= 4` to `Expectimax` and
    /// `K >= 5` to `AfterstateDeep` based on active fresh orb outcome count `K`.
    #[inline]
    pub fn resolve_for_spec(self, spec: &ExpertRecipeSpec) -> Self {
        match self {
            Self::Hybrid => {
                if count_active_orb_outcomes(spec) <= 4 {
                    Self::Expectimax
                } else {
                    Self::AfterstateDeep
                }
            }
            other => other,
        }
    }
}

/// Configuration for [`AfterstateSolver`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AfterstateSearchConfig {
    pub mode: AfterstateSearchMode,
    /// Per-step wall-clock time budget in milliseconds (default `20 ms`).
    pub budget_ms: u64,
    /// High-entropy (`K >= 5`) Expectimax candidate action width (recommended `6..=18`, default `12`).
    pub width: usize,
    /// Top-K contested root candidates eligible for selective 3-ply deepening in B-Expectimax.
    pub selective_top_k: usize,
    /// Interior candidate width for B-Deep (default `10`).
    pub deep_interior_width: usize,
    /// UCB exploration constant for B-Deep (default `0.35`).
    pub deep_c_ucb: f32,
    /// Optional deterministic cap on B-Deep iterations (useful in tests; `None` = wall-clock budget).
    pub deep_max_iters: Option<u32>,
    /// Speed preference `u ∈ [0, 1]` mapped via `speed_pref_to_lambda(u) / 2.5` per second.
    pub step_cost_u: f32,
    /// Optional remaining advancing-step horizon limit.
    pub horizon_rem: Option<u16>,
    /// Hard advancing-step cap inside search trees (default `85`); non-terminal states with
    /// `state.step >= max_steps` are truncated to `(v = 0.0, seconds = 160.0)` to prevent
    /// infinite `Observe ↔ TricksOfTheTrade` loops.
    pub max_steps: u16,
}

impl Default for AfterstateSearchConfig {
    fn default() -> Self {
        Self {
            mode: AfterstateSearchMode::Expectimax,
            budget_ms: 20,
            width: 12,
            selective_top_k: 4,
            deep_interior_width: 10,
            deep_c_ucb: 0.35,
            deep_max_iters: None,
            step_cost_u: 0.5,
            horizon_rem: None,
            max_steps: DEFAULT_SEARCH_MAX_STEPS,
        }
    }
}

/// Value pair `(v_craft, rem_seconds)` propagated through Bellman / Expectimax / Deep backups.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ValuePair {
    pub v_craft: f32,
    pub seconds: f32,
}

impl ValuePair {
    #[inline(always)]
    pub fn score(self, sec_cost: f32) -> f32 {
        self.v_craft - sec_cost * self.seconds
    }
}

/// Single candidate action evaluation returned by [`AfterstateSolver::solve`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AfterstateActionEval {
    pub action: ExpertAction,
    pub v_craft: f32,
    pub seconds: f32,
    pub score: f32,
    pub depth_reached: u8,
    pub visits: u32,
}

/// Complete decision output of [`AfterstateSolver::solve`].
#[derive(Debug, Clone)]
pub struct AfterstateSolveOutput {
    pub action: ExpertAction,
    pub v_craft: f32,
    pub seconds: f32,
    pub expected_remaining_steps: f32,
    pub leaf_evals: u64,
    pub elapsed_us: u64,
    pub in_deterministic_kill_zone: bool,
    pub mode_used: AfterstateSearchMode,
    pub top_actions: Vec<AfterstateActionEval>,
}

// ============================================================================
// Shared Deterministic Guardrails (aligned 1-to-1 with `main @ 2af793e`)
// ============================================================================

/// Returns `Some(req_q)` iff the recipe is a strict hard-threshold (`RequiredQuality > 0`) craft
/// where completing with `quality < req_q` yields strictly `0.0` utility (identical to breaking).
///
/// Always returns `None` for collectables (`is_collectable`), standard HQ (`w_hq > 0`),
/// pure-completion (`max_quality == 0`), and multi-tier crafts (`tiers[0] < tiers[2]`).
#[inline]
pub fn hard_threshold_required_quality(
    spec: &ExpertRecipeSpec,
    quality_tiers: [u32; 3],
    utility_weights: UtilityWeights,
) -> Option<u32> {
    if spec.is_collectable || spec.max_quality == 0 {
        return None;
    }
    if utility_weights.w_hq > 1e-5 {
        return None;
    }
    let positive_tiers = utility_weights
        .w_tiers
        .iter()
        .filter(|&&w| w > 1e-5)
        .count();
    if positive_tiers != 1 || quality_tiers[0] < quality_tiers[2] {
        return None;
    }
    let req_q = utility_weights.effective_max_quality_goal(spec, quality_tiers);
    (req_q > 0).then_some(req_q.min(spec.max_quality))
}

/// Returns `true` iff `action` would push progress to completion while `quality + q_gain < req_q`
/// on a strict `reqQ > 0` hard-threshold recipe (with `final_appraisal == 0`), guaranteeing `0.0`
/// terminal utility.
#[inline]
pub fn is_under_req_q_early_finish(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    action: ExpertAction,
    hard_req_q: Option<u32>,
) -> bool {
    let Some(req_q) = hard_req_q else {
        return false;
    };
    if state.quality >= req_q || state.buffs.final_appraisal > 0 {
        return false;
    }
    let p_gain = ExpertSim::progress_gain(state, spec, action);
    if p_gain == 0 || state.progress.saturating_add(p_gain) < spec.max_progress {
        return false;
    }
    let q_gain = ExpertSim::quality_gain(state, spec, action);
    state.quality.saturating_add(q_gain) < req_q
}

/// Returns `true` iff `action` deterministically breaks the craft on this turn
/// (`durability_cost >= durability` without completing progress, or with `final_appraisal > 0`).
#[inline]
pub fn is_instant_break(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    action: ExpertAction,
) -> bool {
    let d_cost = ExpertSim::durability_cost(state, action);
    if d_cost == 0 || d_cost < state.durability {
        return false;
    }
    let p_gain = ExpertSim::progress_gain(state, spec, action);
    state.buffs.final_appraisal > 0 || state.progress.saturating_add(p_gain) < spec.max_progress
}

/// Returns `true` iff `action` has `< 100%` success rate AND failing consumes `>= state.durability`
/// (lethal RNG gamble: a single miss immediately breaks the craft).
#[inline]
pub fn is_rng_lethal_gamble(state: &ExpertState, action: ExpertAction) -> bool {
    if ExpertSim::success_rate(state, action) >= 100 {
        return false;
    }
    let d_cost = ExpertSim::durability_cost(state, action);
    d_cost > 0 && d_cost >= state.durability
}

/// Returns `true` iff `state` currently has a safe durability recovery action available
/// (aligned 1-to-1 with `solver.rs::has_safe_durability_recovery`).
#[inline]
pub fn has_safe_durability_recovery(state: &ExpertState, spec: &ExpertRecipeSpec) -> bool {
    if state.durability >= spec.max_durability {
        return false;
    }
    if ExpertSim::is_legal(state, spec, ExpertAction::ImmaculateMend)
        || ExpertSim::is_legal(state, spec, ExpertAction::MasterMend)
    {
        return true;
    }
    if state.durability <= 15 && ExpertSim::is_legal(state, spec, ExpertAction::TrainedPerfection) {
        return true;
    }
    state.durability > 10
        && state.buffs.manipulation <= 1
        && ExpertSim::is_legal(state, spec, ExpertAction::Manipulation)
}

/// Returns `true` iff `action` is an unsafe low-durability (`<= 15`) `< 100%` RNG gamble when safe
/// durability recovery is available (aligned 1-to-1 with `solver.rs::is_unsafe_low_dur_gamble`).
/// On unmet strict `reqQ > 0` recipes, only lethal gambles (`is_rng_lethal_gamble`) are blocked.
#[inline]
pub fn is_unsafe_low_dur_gamble(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    action: ExpertAction,
    unmet_hard_req: bool,
) -> bool {
    if is_rng_lethal_gamble(state, action) {
        return true;
    }
    if unmet_hard_req {
        return false;
    }
    if ExpertSim::success_rate(state, action) >= 100 {
        return false;
    }
    let d_cost = ExpertSim::durability_cost(state, action);
    d_cost > 0 && state.durability <= 15 && has_safe_durability_recovery(state, spec)
}

/// Returns `true` iff `action` is physically strictly dominated / redundant:
/// - full-durability `ImmaculateMend` / `MasterMend`;
/// - redundant `FinalAppraisal` while already active;
/// - redundant `TrainedEye` when `max_quality == 0` or already at `max_quality`;
/// - condition-aware lossless redundant `WasteNot` / `WasteNot2`;
/// - full-stack redundant `Veneration` (`>= 4 + primed`), `Innovation` (`>= 4 + primed`),
///   or `GreatStrides` (`>= 3 + primed`).
#[inline]
pub fn is_dominated_rl_action(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    action: ExpertAction,
) -> bool {
    let primed_bonus: u8 = if state.condition == CraftCondition::Primed {
        2
    } else {
        0
    };
    let special_buff_window = matches!(
        state.condition,
        CraftCondition::Primed | CraftCondition::Pliant
    );
    match action {
        ExpertAction::ImmaculateMend | ExpertAction::MasterMend => {
            state.durability >= spec.max_durability
        }
        ExpertAction::FinalAppraisal => state.buffs.final_appraisal > 0,
        ExpertAction::TrainedEye => spec.max_quality == 0 || state.quality >= spec.max_quality,
        ExpertAction::WasteNot => state.buffs.waste_not >= 4 + primed_bonus,
        ExpertAction::WasteNot2 => {
            if state.condition == CraftCondition::Pliant {
                state.buffs.waste_not >= 7
            } else {
                state.buffs.waste_not >= 6 + primed_bonus
            }
        }
        ExpertAction::Veneration => {
            state.buffs.veneration >= 4 + primed_bonus
                || (state.buffs.veneration >= 2 && !special_buff_window)
        }
        ExpertAction::Innovation => {
            state.buffs.innovation >= 4 + primed_bonus
                || (state.buffs.innovation >= 2 && !special_buff_window)
        }
        ExpertAction::GreatStrides => state.buffs.great_strides >= 2,
        _ => false,
    }
}

/// Compute filtered legal actions for a state (used at both root and interior nodes), enforcing:
/// 1. Unconditional `is_instant_break` & `is_rng_lethal_gamble` hazard filtering (even on `reqQ > 0`);
/// 2. `reqQ > 0` unmet hard-threshold premature-completion pruning;
/// 3. `is_unsafe_low_dur_gamble` on non-`reqQ` crafts when safe recovery exists;
/// 4. `is_dominated_rl_action` (full-dur mend, full-stack buff refresh, redundant `FinalAppraisal`/`TrainedEye`);
/// 5. Optional `ProgressFinishOracle::safe_action_mask` when `apply_finish_safety` is true and
///    NOT in unmet hard `reqQ > 0` mode;
/// 6. Multi-tier graceful fallback (never looping on `[FinalAppraisal]` alone).
pub fn filter_legal_actions_into(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    ctx: &AfterstateStaticContext,
    horizon_rem: Option<u16>,
    apply_finish_safety: bool,
    out: &mut [ExpertAction; EXPERT_ACTION_COUNT],
) -> usize {
    let mut raw = [ExpertAction::BasicSynthesis; EXPERT_ACTION_COUNT];
    let mut raw_len = 0usize;
    for &a in ExpertAction::ALL {
        if ExpertSim::is_legal(state, spec, a) {
            raw[raw_len] = a;
            raw_len += 1;
        }
    }
    if raw_len == 0 {
        return 0;
    }

    let hard_req_q = hard_threshold_required_quality(spec, ctx.quality_tiers, ctx.utility_weights);
    let unmet_hard_req = hard_req_q.is_some_and(|rq| state.quality < rq);

    // Optional ProgressFinishOracle survival mask (strictly skipped on unmet hard reqQ > 0!)
    let mut safe_mask = [true; EXPERT_ACTION_COUNT];
    let mut use_safe_mask = false;
    let explicit_h_u8 = horizon_rem.map(|h| h.min(u16::from(UNLIMITED_FINISH_HORIZON)) as u8);
    if apply_finish_safety
        && !unmet_hard_req
        && is_low_margin_for_finish(state, spec, explicit_h_u8)
    {
        let oracle_h = explicit_h_u8.unwrap_or(UNLIMITED_FINISH_HORIZON);
        let (_, _, mask, has_safe) =
            with_tls_finish_oracle(|o| o.safe_action_mask_stack(state, spec, oracle_h));
        if has_safe {
            safe_mask = mask;
            use_safe_mask = true;
        }
    }

    let mut oracle_buf = [ExpertAction::BasicSynthesis; EXPERT_ACTION_COUNT];
    let mut oracle_len = 0usize;
    let mut safe_buf = [ExpertAction::BasicSynthesis; EXPERT_ACTION_COUNT];
    let mut safe_len = 0usize;
    let mut fallback_buf = [ExpertAction::BasicSynthesis; EXPERT_ACTION_COUNT];
    let mut fallback_len = 0usize;

    for &a in &raw[..raw_len] {
        let early_req_q = is_under_req_q_early_finish(state, spec, a, hard_req_q);
        if !early_req_q && a != ExpertAction::FinalAppraisal {
            fallback_buf[fallback_len] = a;
            fallback_len += 1;
        }
        let hazard = is_instant_break(state, spec, a)
            || early_req_q
            || is_unsafe_low_dur_gamble(state, spec, a, unmet_hard_req)
            || is_dominated_rl_action(state, spec, a);
        if !hazard {
            safe_buf[safe_len] = a;
            safe_len += 1;
            if use_safe_mask && safe_mask[a.bit_index() as usize] {
                oracle_buf[oracle_len] = a;
                oracle_len += 1;
            }
        }
    }

    // Never return `[FinalAppraisal]` alone when all step-advancing actions are already hazards
    let oracle_only_fa = oracle_len == 1 && oracle_buf[0] == ExpertAction::FinalAppraisal;
    let safe_only_fa = safe_len == 1 && safe_buf[0] == ExpertAction::FinalAppraisal;

    if use_safe_mask && oracle_len > 0 && !oracle_only_fa {
        out[..oracle_len].copy_from_slice(&oracle_buf[..oracle_len]);
        return oracle_len;
    }
    if safe_len > 0 && !safe_only_fa {
        out[..safe_len].copy_from_slice(&safe_buf[..safe_len]);
        return safe_len;
    }
    if fallback_len > 0 {
        out[..fallback_len].copy_from_slice(&fallback_buf[..fallback_len]);
        return fallback_len;
    }
    out[..raw_len].copy_from_slice(&raw[..raw_len]);
    raw_len
}

#[inline]
pub(crate) fn terminal_value_pair(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    ctx: &AfterstateStaticContext,
) -> ValuePair {
    if !state.is_completed(spec) {
        return ValuePair {
            v_craft: 0.0,
            seconds: BROKEN_TERMINAL_PENALTY_SECONDS,
        };
    }
    let mut v = unified_terminal_reward(state, spec, ctx.quality_tiers, ctx.utility_weights);
    if v <= 0.0
        && hard_threshold_required_quality(spec, ctx.quality_tiers, ctx.utility_weights).is_some()
    {
        v = HARD_THRESHOLD_COMPLETION_EPS;
    }
    ValuePair {
        v_craft: v,
        seconds: 0.0,
    }
}

/// Evaluate a single Afterstate via the pre-accumulated `1 KiB` static base + version-matched
/// dynamic sparse NNUE (`v2.0` 367d or `v2.1` 296d).
#[inline]
pub fn eval_afterstate_nnue(
    model: &AfterstateNnue,
    static_acc: &StaticHiddenAcc,
    afterstate: &AfterstateV2,
    spec: &ExpertRecipeSpec,
    ctx: &AfterstateStaticContext,
    horizon_rem: Option<u16>,
    leaf_evals: &mut u64,
) -> ValuePair {
    eval_afterstate_nnue_inner(
        model,
        static_acc,
        afterstate,
        spec,
        ctx,
        horizon_rem,
        DEFAULT_SEARCH_MAX_STEPS,
        leaf_evals,
    )
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_afterstate_nnue_inner(
    model: &AfterstateNnue,
    static_acc: &StaticHiddenAcc,
    afterstate: &AfterstateV2,
    spec: &ExpertRecipeSpec,
    ctx: &AfterstateStaticContext,
    horizon_rem: Option<u16>,
    max_steps: u16,
    leaf_evals: &mut u64,
) -> ValuePair {
    let dyn_f = encode_afterstate_dynamic_versioned(
        model.feature_version,
        afterstate,
        spec,
        ctx,
        horizon_rem,
        max_steps,
    );
    let out = model.eval_sparse(static_acc, &dyn_f);
    *leaf_evals += 1;
    ValuePair {
        v_craft: out.v_craft,
        seconds: out.seconds,
    }
}

#[inline]
fn dec_horizon(horizon_rem: Option<u16>, action: ExpertAction) -> Option<u16> {
    if action.advances_step() {
        horizon_rem.map(|h| h.saturating_sub(1))
    } else {
        horizon_rem
    }
}

/// Exact 1-ply Afterstate evaluation of a single legal action from `state`.
/// Handles 0-step free non-orb-rolling actions (`FinalAppraisal`, `HeartAndSoul`, `QuickInnovation`)
/// without consuming ply depth.
#[allow(clippy::too_many_arguments)]
pub fn eval_action_1ply(
    model: &AfterstateNnue,
    static_acc: &StaticHiddenAcc,
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    ctx: &AfterstateStaticContext,
    action: ExpertAction,
    sec_cost: f32,
    horizon_rem: Option<u16>,
    zero_step_streak: u8,
    leaf_evals: &mut u64,
) -> ValuePair {
    eval_action_1ply_inner(
        model,
        static_acc,
        state,
        spec,
        ctx,
        action,
        sec_cost,
        horizon_rem,
        zero_step_streak,
        DEFAULT_SEARCH_MAX_STEPS,
        leaf_evals,
    )
}

/// Exact 1-ply Afterstate evaluation with explicit `max_steps` truncation cap.
#[allow(clippy::too_many_arguments)]
pub fn eval_action_1ply_with_max_steps(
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
    eval_action_1ply_inner(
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
        leaf_evals,
    )
}

#[allow(clippy::too_many_arguments)]
fn eval_action_1ply_inner(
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
    let dt = f32::from(action.animation_seconds());
    if is_zero_step_free_action(action) {
        if zero_step_streak >= MAX_ZERO_STEP_STREAK {
            return TIMEOUT_TERMINAL_VALUE;
        }
        let Some(next_state) = apply_zero_step_free_action(state, spec, action) else {
            return TIMEOUT_TERMINAL_VALUE;
        };
        if next_state.is_terminal(spec) {
            let mut tv = terminal_value_pair(&next_state, spec, ctx);
            tv.seconds += dt;
            return tv;
        }
        if next_state.step.saturating_add(1) >= max_steps {
            return ValuePair {
                v_craft: 0.0,
                seconds: dt + BROKEN_TERMINAL_PENALTY_SECONDS,
            };
        }
        let (_, best_vp) = eval_state_1ply_best_inner(
            model,
            static_acc,
            &next_state,
            spec,
            ctx,
            sec_cost,
            horizon_rem,
            zero_step_streak + 1,
            max_steps,
            leaf_evals,
        );
        return ValuePair {
            v_craft: best_vp.v_craft,
            seconds: dt + best_vp.seconds,
        };
    }

    let next_h = dec_horizon(horizon_rem, action);
    let mut branches = [AfterstateBranch::Terminal {
        prob: 0.0,
        succeeded: false,
        state: *state,
    }; 2];
    let n = expand_action_afterstates_into(state, spec, action, &mut branches);
    if n == 0 {
        return TIMEOUT_TERMINAL_VALUE;
    }

    let mut ev = 0.0f32;
    let mut es = 0.0f32;
    for b in &branches[..n] {
        match b {
            AfterstateBranch::Terminal {
                prob, state: ts, ..
            } => {
                let tv = terminal_value_pair(ts, spec, ctx);
                ev += prob * tv.v_craft;
                es += prob * tv.seconds;
            }
            AfterstateBranch::NonTerminal {
                prob, afterstate, ..
            } => {
                let eff_next_step = if action.advances_step() {
                    afterstate.state.step
                } else {
                    afterstate.state.step.saturating_add(1)
                };
                let av = if next_h == Some(0) || eff_next_step >= max_steps {
                    TIMEOUT_TERMINAL_VALUE
                } else {
                    eval_afterstate_nnue_inner(
                        model, static_acc, afterstate, spec, ctx, next_h, max_steps, leaf_evals,
                    )
                };
                ev += prob * av.v_craft;
                es += prob * av.seconds;
            }
        }
    }
    ValuePair {
        v_craft: ev,
        seconds: dt + es,
    }
}

/// Exact 1-ply Bellman backup `max_a Q_1ply(s, a)` (0 orb sampling variance!).
/// Used by both search engines and the pure-CPU AVI trainer.
#[allow(clippy::too_many_arguments)]
pub fn eval_state_1ply_best(
    model: &AfterstateNnue,
    static_acc: &StaticHiddenAcc,
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    ctx: &AfterstateStaticContext,
    sec_cost: f32,
    horizon_rem: Option<u16>,
    zero_step_streak: u8,
    leaf_evals: &mut u64,
) -> (Option<ExpertAction>, ValuePair) {
    eval_state_1ply_best_inner(
        model,
        static_acc,
        state,
        spec,
        ctx,
        sec_cost,
        horizon_rem,
        zero_step_streak,
        DEFAULT_SEARCH_MAX_STEPS,
        leaf_evals,
    )
}

/// Exact 1-ply Bellman backup with explicit `max_steps` truncation cap.
#[allow(clippy::too_many_arguments)]
pub fn eval_state_1ply_best_with_max_steps(
    model: &AfterstateNnue,
    static_acc: &StaticHiddenAcc,
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    ctx: &AfterstateStaticContext,
    sec_cost: f32,
    horizon_rem: Option<u16>,
    zero_step_streak: u8,
    max_steps: u16,
    leaf_evals: &mut u64,
) -> (Option<ExpertAction>, ValuePair) {
    eval_state_1ply_best_inner(
        model,
        static_acc,
        state,
        spec,
        ctx,
        sec_cost,
        horizon_rem,
        zero_step_streak,
        max_steps,
        leaf_evals,
    )
}

#[allow(clippy::too_many_arguments)]
fn eval_state_1ply_best_inner(
    model: &AfterstateNnue,
    static_acc: &StaticHiddenAcc,
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    ctx: &AfterstateStaticContext,
    sec_cost: f32,
    horizon_rem: Option<u16>,
    zero_step_streak: u8,
    max_steps: u16,
    leaf_evals: &mut u64,
) -> (Option<ExpertAction>, ValuePair) {
    if state.is_terminal(spec) {
        return (None, terminal_value_pair(state, spec, ctx));
    }
    if horizon_rem == Some(0) || state.step >= max_steps {
        return (None, TIMEOUT_TERMINAL_VALUE);
    }

    let mut actions = [ExpertAction::BasicSynthesis; EXPERT_ACTION_COUNT];
    let n = filter_legal_actions_into(state, spec, ctx, horizon_rem, false, &mut actions);
    if n == 0 {
        return (None, TIMEOUT_TERMINAL_VALUE);
    }

    let mut best_act = actions[0];
    let mut best_vp = ValuePair {
        v_craft: -1.0,
        seconds: 1e6,
    };
    let mut best_score = f32::NEG_INFINITY;

    for &a in &actions[..n] {
        if zero_step_streak >= MAX_ZERO_STEP_STREAK && is_zero_step_free_action(a) {
            continue;
        }
        let vp = eval_action_1ply_inner(
            model,
            static_acc,
            state,
            spec,
            ctx,
            a,
            sec_cost,
            horizon_rem,
            zero_step_streak,
            max_steps,
            leaf_evals,
        );
        let sc = vp.score(sec_cost);
        if sc > best_score {
            best_score = sc;
            best_act = a;
            best_vp = vp;
        }
    }

    (Some(best_act), best_vp)
}

// ============================================================================
// Reusable Solver Holding NNUE + Bounded B-Deep Arena
// ============================================================================

/// Stateful solver wrapping a shared [`AfterstateNnue`] and reusable bounded arena for B-Deep.
/// In [`AfterstateSearchMode::Expectimax`], the arena stays completely empty (`0 B` search tree).
pub struct AfterstateSolver {
    pub config: AfterstateSearchConfig,
    deep_arena: DeepArena,
}

impl AfterstateSolver {
    pub fn new(config: AfterstateSearchConfig) -> Self {
        Self {
            config,
            deep_arena: DeepArena::default(),
        }
    }

    /// Solve a single decision state using either B-Expectimax or B-Deep on `model`.
    pub fn solve(
        &mut self,
        model: &AfterstateNnue,
        state: &ExpertState,
        spec: &ExpertRecipeSpec,
        ctx: &AfterstateStaticContext,
        static_acc: &StaticHiddenAcc,
    ) -> AfterstateSolveOutput {
        let t0 = Instant::now();
        let mut leaf_evals = 0u64;
        let sec_cost = speed_pref_to_lambda(self.config.step_cost_u) / 2.5;
        let horizon_rem = self.config.horizon_rem;
        let resolved_mode = self.config.mode.resolve_for_spec(spec);

        // ── Shared Guardrail 1 & 2: Quality-Met Oracle & TrainedEye 1-step Kill ──
        if let Some((kill_act, adv_steps, kill_u)) =
            check_deterministic_kill_fast_path(state, spec, ctx, horizon_rem)
        {
            let est_sec = (adv_steps as f32) * 2.5;
            return AfterstateSolveOutput {
                action: kill_act,
                v_craft: kill_u,
                seconds: est_sec,
                expected_remaining_steps: adv_steps as f32,
                leaf_evals: 0,
                elapsed_us: t0.elapsed().as_micros() as u64,
                in_deterministic_kill_zone: true,
                mode_used: resolved_mode,
                top_actions: vec![AfterstateActionEval {
                    action: kill_act,
                    v_craft: kill_u,
                    seconds: est_sec,
                    score: kill_u - sec_cost * est_sec,
                    depth_reached: 1,
                    visits: 1,
                }],
            };
        }

        // ── Filter root actions (reqQ > 0 premature-finish pruning + finish-oracle safety mask) ──
        let mut root_actions = [ExpertAction::BasicSynthesis; EXPERT_ACTION_COUNT];
        let root_n =
            filter_legal_actions_into(state, spec, ctx, horizon_rem, true, &mut root_actions);
        if root_n == 0 {
            return AfterstateSolveOutput {
                action: ExpertAction::BasicSynthesis,
                v_craft: 0.0,
                seconds: 0.0,
                expected_remaining_steps: 0.0,
                leaf_evals: 0,
                elapsed_us: t0.elapsed().as_micros() as u64,
                in_deterministic_kill_zone: false,
                mode_used: resolved_mode,
                top_actions: Vec::new(),
            };
        }
        if root_n == 1 {
            let a = root_actions[0];
            let max_steps = self.config.max_steps.max(1);
            let vp = eval_action_1ply_inner(
                model,
                static_acc,
                state,
                spec,
                ctx,
                a,
                sec_cost,
                horizon_rem,
                0,
                max_steps,
                &mut leaf_evals,
            );
            return AfterstateSolveOutput {
                action: a,
                v_craft: vp.v_craft,
                seconds: vp.seconds,
                expected_remaining_steps: (vp.seconds / 2.5).max(1.0),
                leaf_evals,
                elapsed_us: t0.elapsed().as_micros() as u64,
                in_deterministic_kill_zone: false,
                mode_used: resolved_mode,
                top_actions: vec![AfterstateActionEval {
                    action: a,
                    v_craft: vp.v_craft,
                    seconds: vp.seconds,
                    score: vp.score(sec_cost),
                    depth_reached: 1,
                    visits: 1,
                }],
            };
        }

        let deadline = t0 + Duration::from_millis(self.config.budget_ms.max(1));

        let mut ranked = match resolved_mode {
            AfterstateSearchMode::Expectimax | AfterstateSearchMode::Hybrid => solve_expectimax(
                model,
                static_acc,
                state,
                spec,
                ctx,
                &root_actions[..root_n],
                &self.config,
                sec_cost,
                deadline,
                &mut leaf_evals,
            ),
            AfterstateSearchMode::AfterstateDeep => solve_afterstate_deep(
                &mut self.deep_arena,
                model,
                static_acc,
                state,
                spec,
                ctx,
                &root_actions[..root_n],
                &self.config,
                sec_cost,
                deadline,
                &mut leaf_evals,
            ),
        };

        ranked.sort_by(|a, b| b.score.total_cmp(&a.score));
        let best = ranked[0];
        ranked.truncate(5);

        AfterstateSolveOutput {
            action: best.action,
            v_craft: best.v_craft,
            seconds: best.seconds,
            expected_remaining_steps: (best.seconds / 2.5).max(1.0),
            leaf_evals,
            elapsed_us: t0.elapsed().as_micros() as u64,
            in_deterministic_kill_zone: false,
            mode_used: resolved_mode,
            top_actions: ranked,
        }
    }
}

/// Shared deterministic fast paths:
/// 1. Quality already meets goal -> `ProgressFinishOracle::find_min_step_finish_sequence`.
/// 2. Step-1 `TrainedEye` 100%-deterministic kill (unless a 1-step direct full-goal finisher exists).
fn check_deterministic_kill_fast_path(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    ctx: &AfterstateStaticContext,
    horizon_rem: Option<u16>,
) -> Option<(ExpertAction, usize, f32)> {
    if state.is_terminal(spec) {
        return None;
    }
    let oracle_h = horizon_rem
        .map(|h| h.min(u16::from(UNLIMITED_FINISH_HORIZON)) as u8)
        .unwrap_or(UNLIMITED_FINISH_HORIZON);
    if oracle_h == 0 {
        return None;
    }

    // 1. Quality goal already satisfied: shortest deterministic pure-progress finish sequence
    if state.quality >= ctx.goal_quality {
        if let Some(seq) =
            with_tls_finish_oracle(|o| o.find_min_step_finish_sequence(state, spec, oracle_h))
            && let Some(&first_act) = seq.first()
        {
            let adv_steps = seq.iter().filter(|a| a.advances_step()).count().max(1);
            let mut end_st = *state;
            end_st.progress = spec.max_progress;
            let u = unified_terminal_reward(&end_st, spec, ctx.quality_tiers, ctx.utility_weights);
            return Some((first_act, adv_steps, u));
        }
        return None;
    }

    // 2. Step-1 TrainedEye kill (check if a 1-step direct full-goal finisher is even shorter)
    if state.step == 1
        && oracle_h >= 2
        && ExpertSim::is_legal(state, spec, ExpertAction::TrainedEye)
    {
        // Check 1-step direct kill (e.g. DelicateSynthesis on trivial low-level recipes)
        if state.buffs.final_appraisal == 0 {
            let rem_p = spec.max_progress.saturating_sub(state.progress);
            for &a in &[
                ExpertAction::DelicateSynthesis,
                ExpertAction::BasicSynthesis,
                ExpertAction::CarefulSynthesis,
                ExpertAction::Groundwork,
            ] {
                if ExpertSim::is_legal(state, spec, a)
                    && ExpertSim::success_rate(state, a) >= 100
                    && ExpertSim::progress_gain(state, spec, a) >= rem_p
                    && state
                        .quality
                        .saturating_add(ExpertSim::quality_gain(state, spec, a))
                        >= ctx.goal_quality
                {
                    return Some((a, 1, 1.0));
                }
            }
        }

        if let Some(out) = ExpertSim::apply_step(
            state,
            spec,
            ExpertAction::TrainedEye,
            true,
            CraftCondition::Normal,
        )
        .filter(|o| !o.next_state.is_broken(spec) && o.next_state.quality >= ctx.goal_quality)
            && let Some(seq) = with_tls_finish_oracle(|o| {
                o.find_min_step_finish_sequence(&out.next_state, spec, oracle_h.saturating_sub(1))
            })
        {
            let fin_adv = seq.iter().filter(|a| a.advances_step()).count().max(1);
            return Some((ExpertAction::TrainedEye, 1 + fin_adv, 1.0));
        }
    }

    None
}

// ============================================================================
// Engine 1: B-Expectimax (Adaptive 2/3-ply + Selective Deepening, 0 B Tree)
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn solve_expectimax(
    model: &AfterstateNnue,
    static_acc: &StaticHiddenAcc,
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    ctx: &AfterstateStaticContext,
    root_actions: &[ExpertAction],
    cfg: &AfterstateSearchConfig,
    sec_cost: f32,
    deadline: Instant,
    leaf_evals: &mut u64,
) -> Vec<AfterstateActionEval> {
    let k_orbs = count_active_orb_outcomes(spec);
    let width = cfg.width.clamp(4, EXPERT_ACTION_COUNT);
    let max_steps = cfg.max_steps.max(1);

    // Step 1: 1-ply ordering of all root legal actions (~10-20 us)
    let mut ordered: Vec<AfterstateActionEval> = root_actions
        .iter()
        .map(|&a| {
            let vp = eval_action_1ply_inner(
                model,
                static_acc,
                state,
                spec,
                ctx,
                a,
                sec_cost,
                cfg.horizon_rem,
                0,
                max_steps,
                leaf_evals,
            );
            AfterstateActionEval {
                action: a,
                v_craft: vp.v_craft,
                seconds: vp.seconds,
                score: vp.score(sec_cost),
                depth_reached: 1,
                visits: 1,
            }
        })
        .collect();
    ordered.sort_by(|a, b| b.score.total_cmp(&a.score));

    // Adaptive base depth:
    // - High-entropy (K >= 5): 2-ply with configurable width + selective 3-ply deepening
    // - Low-entropy (K <= 4): 3-ply, escalating to 4-ply in narrow endgame
    let (base_depth, allow_selective_3ply, interior_width) = if k_orbs >= 5 {
        (2u8, true, width.min(10))
    } else {
        let is_endgame = root_actions.len() <= 10 || state.durability <= 20 || state.cp <= 60;
        if is_endgame {
            (4u8, false, width.min(6))
        } else {
            (3u8, false, width.min(8))
        }
    };

    let eval_count = ordered.len().min(width);
    let mut timed_out = false;
    let mut next_deadline_check = *leaf_evals + 64;

    // Step 2: Base exact Expectimax pass over top `eval_count` candidates
    for cand in &mut ordered[..eval_count] {
        if let Some(vp) = expectimax_action(
            model,
            static_acc,
            state,
            spec,
            ctx,
            cand.action,
            base_depth,
            interior_width,
            sec_cost,
            cfg.horizon_rem,
            0,
            max_steps,
            deadline,
            &mut next_deadline_check,
            leaf_evals,
        ) {
            cand.v_craft = vp.v_craft;
            cand.seconds = vp.seconds;
            cand.score = vp.score(sec_cost);
            cand.depth_reached = base_depth;
            cand.visits += 1;
        } else {
            timed_out = true;
            break;
        }
    }

    // Step 3: Selective 3-ply deepening on Top-K contested candidates within remaining budget
    if allow_selective_3ply && !timed_out && Instant::now() < deadline {
        ordered.sort_by(|a, b| b.score.total_cmp(&a.score));
        let top_k = cfg.selective_top_k.clamp(2, 6).min(eval_count);
        let deep_interior_w = interior_width.min(6);
        let mut deepened_scores = Vec::with_capacity(top_k);
        let mut all_completed = true;
        for cand in &ordered[..top_k] {
            if let Some(vp) = expectimax_action(
                model,
                static_acc,
                state,
                spec,
                ctx,
                cand.action,
                3,
                deep_interior_w,
                sec_cost,
                cfg.horizon_rem,
                0,
                max_steps,
                deadline,
                &mut next_deadline_check,
                leaf_evals,
            ) {
                deepened_scores.push(vp);
            } else {
                all_completed = false;
                break;
            }
        }
        // Only apply selective 3-ply results if at least the top-2 completed cleanly (prevents
        // asymmetric depth bias between candidate 0 and candidate 1).
        if all_completed || deepened_scores.len() >= 2 {
            for (cand, vp) in ordered.iter_mut().zip(deepened_scores) {
                cand.v_craft = vp.v_craft;
                cand.seconds = vp.seconds;
                cand.score = vp.score(sec_cost);
                cand.depth_reached = 3;
                cand.visits += 1;
            }
        }
    }

    ordered
}

#[allow(clippy::too_many_arguments)]
fn expectimax_action(
    model: &AfterstateNnue,
    static_acc: &StaticHiddenAcc,
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    ctx: &AfterstateStaticContext,
    action: ExpertAction,
    ply_rem: u8,
    width: usize,
    sec_cost: f32,
    horizon_rem: Option<u16>,
    zero_step_streak: u8,
    max_steps: u16,
    deadline: Instant,
    next_deadline_check: &mut u64,
    leaf_evals: &mut u64,
) -> Option<ValuePair> {
    if *leaf_evals >= *next_deadline_check {
        *next_deadline_check = *leaf_evals + 64;
        if Instant::now() >= deadline {
            return None;
        }
    }

    let dt = f32::from(action.animation_seconds());
    // Zero-step free non-orb-rolling actions: do NOT enter Afterstate, do NOT decrement ply_rem!
    if is_zero_step_free_action(action) {
        if zero_step_streak >= MAX_ZERO_STEP_STREAK {
            return Some(TIMEOUT_TERMINAL_VALUE);
        }
        let next_state = apply_zero_step_free_action(state, spec, action)?;
        if next_state.is_terminal(spec) {
            let mut tv = terminal_value_pair(&next_state, spec, ctx);
            tv.seconds += dt;
            return Some(tv);
        }
        if next_state.step.saturating_add(1) >= max_steps {
            return Some(ValuePair {
                v_craft: 0.0,
                seconds: dt + BROKEN_TERMINAL_PENALTY_SECONDS,
            });
        }
        let child_vp = expectimax_state(
            model,
            static_acc,
            &next_state,
            spec,
            ctx,
            ply_rem,
            width,
            sec_cost,
            horizon_rem,
            zero_step_streak + 1,
            max_steps,
            deadline,
            next_deadline_check,
            leaf_evals,
        )?;
        return Some(ValuePair {
            v_craft: child_vp.v_craft,
            seconds: dt + child_vp.seconds,
        });
    }

    let next_h = dec_horizon(horizon_rem, action);
    let mut branches = [AfterstateBranch::Terminal {
        prob: 0.0,
        succeeded: false,
        state: *state,
    }; 2];
    let n = expand_action_afterstates_into(state, spec, action, &mut branches);
    if n == 0 {
        return Some(TIMEOUT_TERMINAL_VALUE);
    }

    let mut ev = 0.0f32;
    let mut es = 0.0f32;
    for b in &branches[..n] {
        match b {
            AfterstateBranch::Terminal {
                prob, state: ts, ..
            } => {
                let tv = terminal_value_pair(ts, spec, ctx);
                ev += prob * tv.v_craft;
                es += prob * tv.seconds;
            }
            AfterstateBranch::NonTerminal {
                prob, afterstate, ..
            } => {
                let eff_next_step = if action.advances_step() {
                    afterstate.state.step
                } else {
                    afterstate.state.step.saturating_add(1)
                };
                if next_h == Some(0) || eff_next_step >= max_steps {
                    es += prob * BROKEN_TERMINAL_PENALTY_SECONDS;
                    continue;
                }
                if ply_rem <= 1 {
                    let av = eval_afterstate_nnue_inner(
                        model, static_acc, afterstate, spec, ctx, next_h, max_steps, leaf_evals,
                    );
                    ev += prob * av.v_craft;
                    es += prob * av.seconds;
                } else {
                    // Exact enumeration over all next orb conditions
                    let mut orb_buf = [(CraftCondition::Normal, 0.0f32); 11];
                    let orb_len = afterstate.write_orb_distribution(spec, &mut orb_buf);
                    let mut orb_v = 0.0f32;
                    let mut orb_s = 0.0f32;
                    for &(cond, c_prob) in &orb_buf[..orb_len] {
                        if c_prob <= 1e-6 {
                            continue;
                        }
                        let child_state = afterstate.reveal_condition(cond);
                        let child_vp = expectimax_state(
                            model,
                            static_acc,
                            &child_state,
                            spec,
                            ctx,
                            ply_rem - 1,
                            width,
                            sec_cost,
                            next_h,
                            0,
                            max_steps,
                            deadline,
                            next_deadline_check,
                            leaf_evals,
                        )?;
                        orb_v += c_prob * child_vp.v_craft;
                        orb_s += c_prob * child_vp.seconds;
                    }
                    ev += prob * orb_v;
                    es += prob * orb_s;
                }
            }
        }
    }

    Some(ValuePair {
        v_craft: ev,
        seconds: dt + es,
    })
}

#[allow(clippy::too_many_arguments)]
fn expectimax_state(
    model: &AfterstateNnue,
    static_acc: &StaticHiddenAcc,
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    ctx: &AfterstateStaticContext,
    ply_rem: u8,
    width: usize,
    sec_cost: f32,
    horizon_rem: Option<u16>,
    zero_step_streak: u8,
    max_steps: u16,
    deadline: Instant,
    next_deadline_check: &mut u64,
    leaf_evals: &mut u64,
) -> Option<ValuePair> {
    if *leaf_evals >= *next_deadline_check {
        *next_deadline_check = *leaf_evals + 64;
        if Instant::now() >= deadline {
            return None;
        }
    }
    if state.is_terminal(spec) {
        return Some(terminal_value_pair(state, spec, ctx));
    }
    if horizon_rem == Some(0) || state.step >= max_steps {
        return Some(TIMEOUT_TERMINAL_VALUE);
    }
    if ply_rem <= 1 {
        let (_, vp) = eval_state_1ply_best_inner(
            model,
            static_acc,
            state,
            spec,
            ctx,
            sec_cost,
            horizon_rem,
            zero_step_streak,
            max_steps,
            leaf_evals,
        );
        return Some(vp);
    }

    let mut actions = [ExpertAction::BasicSynthesis; EXPERT_ACTION_COUNT];
    let n = filter_legal_actions_into(state, spec, ctx, horizon_rem, false, &mut actions);
    if n == 0 {
        return Some(TIMEOUT_TERMINAL_VALUE);
    }

    // Order actions by fast 1-ply Afterstate NNUE evaluation and recurse on top `width`
    let mut scored = [(ExpertAction::BasicSynthesis, f32::NEG_INFINITY); EXPERT_ACTION_COUNT];
    let mut m = 0usize;
    for &a in &actions[..n] {
        if zero_step_streak >= MAX_ZERO_STEP_STREAK && is_zero_step_free_action(a) {
            continue;
        }
        let vp = eval_action_1ply_inner(
            model,
            static_acc,
            state,
            spec,
            ctx,
            a,
            sec_cost,
            horizon_rem,
            zero_step_streak,
            max_steps,
            leaf_evals,
        );
        scored[m] = (a, vp.score(sec_cost));
        m += 1;
    }
    if m == 0 {
        return Some(TIMEOUT_TERMINAL_VALUE);
    }
    scored[..m].sort_by(|a, b| b.1.total_cmp(&a.1));

    let keep = m.min(width.max(2));
    let mut best_vp = ValuePair {
        v_craft: -1.0,
        seconds: 1e6,
    };
    let mut best_score = f32::NEG_INFINITY;
    for &(a, _) in &scored[..keep] {
        let vp = expectimax_action(
            model,
            static_acc,
            state,
            spec,
            ctx,
            a,
            ply_rem,
            width,
            sec_cost,
            horizon_rem,
            zero_step_streak,
            max_steps,
            deadline,
            next_deadline_check,
            leaf_evals,
        )?;
        let sc = vp.score(sec_cost);
        if sc > best_score {
            best_score = sc;
            best_vp = vp;
        }
    }
    Some(best_vp)
}

// ============================================================================
// Engine 2: B-Deep (Top-Level Exact Orb Expansion + Asymmetric Best-First Deep)
// ============================================================================

#[derive(Default)]
struct DeepArena {
    decisions: Vec<DeepDecisionNode>,
    actions: Vec<DeepActionEdge>,
    orbs: Vec<DeepOrbChild>,
}

impl DeepArena {
    fn clear(&mut self) {
        self.decisions.clear();
        self.actions.clear();
        self.orbs.clear();
    }
}

struct DeepDecisionNode {
    state: ExpertState,
    horizon_rem: Option<u16>,
    zero_step_streak: u8,
    visits: u32,
    val: ValuePair,
    edge_start: u32,
    edge_len: u16,
    expanded: bool,
}

struct DeepActionEdge {
    action: ExpertAction,
    dt: f32,
    visits: u32,
    val: ValuePair,
    /// Exact probability-weighted terminal contribution (when action terminates immediately or times out).
    terminal_prob: f32,
    terminal_v_sum: f32,
    /// Exact probability-weighted terminal time penalty sum (`prob * tv.seconds`), ensuring broken
    /// and timed-out terminals propagate `BROKEN_TERMINAL_PENALTY_SECONDS` cleanly into B-Deep backups.
    terminal_s_sum: f32,
    /// Slice of non-terminal revealed orb children (`prob` already includes `p_succ/p_fail * p_orb`).
    orb_start: u32,
    orb_len: u16,
    /// True for 0-step free non-orb-rolling actions (single deterministic child in `orbs`).
    is_zero_step: bool,
    children_built: bool,
}

struct DeepOrbChild {
    prob: f32,
    state: ExpertState,
    horizon_rem: Option<u16>,
    zero_step_streak: u8,
    visits: u32,
    val: ValuePair,
    /// Optional expanded decision node index (`u32::MAX` = unexpanded leaf).
    child_node: u32,
}

#[allow(clippy::too_many_arguments)]
fn solve_afterstate_deep(
    arena: &mut DeepArena,
    model: &AfterstateNnue,
    static_acc: &StaticHiddenAcc,
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    ctx: &AfterstateStaticContext,
    root_actions: &[ExpertAction],
    cfg: &AfterstateSearchConfig,
    sec_cost: f32,
    deadline: Instant,
    leaf_evals: &mut u64,
) -> Vec<AfterstateActionEval> {
    arena.clear();
    let max_steps = cfg.max_steps.max(1);

    // 1. Build root decision node with exact 1-ply Afterstate initialization for EVERY legal action
    let root_idx = push_decision_node(arena, *state, cfg.horizon_rem, 0, ValuePair::default());
    let edge_start = arena.actions.len() as u32;
    for &a in root_actions {
        let vp = eval_action_1ply_inner(
            model,
            static_acc,
            state,
            spec,
            ctx,
            a,
            sec_cost,
            cfg.horizon_rem,
            0,
            max_steps,
            leaf_evals,
        );
        arena.actions.push(DeepActionEdge {
            action: a,
            dt: f32::from(a.animation_seconds()),
            visits: 1,
            val: vp,
            terminal_prob: 0.0,
            terminal_v_sum: 0.0,
            terminal_s_sum: 0.0,
            orb_start: 0,
            orb_len: 0,
            is_zero_step: is_zero_step_free_action(a),
            children_built: false,
        });
    }
    let edge_len = root_actions.len() as u16;
    arena.decisions[root_idx].edge_start = edge_start;
    arena.decisions[root_idx].edge_len = edge_len;
    arena.decisions[root_idx].expanded = true;
    arena.decisions[root_idx].visits = u32::from(edge_len);

    // 2. Top-level exact orb expansion for every root action (eliminating shallow orb jitter!)
    let mut best_root_score = f32::NEG_INFINITY;
    let mut best_root_vp = ValuePair::default();
    for e_off in 0..usize::from(edge_len) {
        let e_idx = edge_start as usize + e_off;
        build_action_orb_children(
            arena, root_idx, e_idx, model, static_acc, spec, ctx, max_steps, leaf_evals,
        );
        let vp = arena.actions[e_idx].val;
        let sc = vp.score(sec_cost);
        if sc > best_root_score {
            best_root_score = sc;
            best_root_vp = vp;
        }
    }
    arena.decisions[root_idx].val = best_root_vp;

    // 3. Asymmetric deep drilling loop within wall-clock budget (or optional deterministic iter cap)
    let interior_w = cfg.deep_interior_width.clamp(4, 16);
    let c_ucb = cfg.deep_c_ucb.clamp(0.05, 2.0);
    let max_iters = cfg.deep_max_iters.unwrap_or(u32::MAX);
    let mut iter = 0u32;

    while iter < max_iters {
        if (iter & 7) == 0 && Instant::now() >= deadline {
            break;
        }
        if arena.decisions.len() >= MAX_DEEP_NODES {
            break;
        }
        deep_drill(
            arena, root_idx, 0, model, static_acc, spec, ctx, interior_w, c_ucb, sec_cost,
            max_steps, leaf_evals,
        );
        iter += 1;
    }

    // 4. Read exact root action evaluations after deep drilling
    let mut out = Vec::with_capacity(usize::from(edge_len));
    for e_off in 0..usize::from(edge_len) {
        let e = &arena.actions[edge_start as usize + e_off];
        out.push(AfterstateActionEval {
            action: e.action,
            v_craft: e.val.v_craft,
            seconds: e.val.seconds,
            score: e.val.score(sec_cost),
            depth_reached: 2,
            visits: e.visits,
        });
    }
    out
}

#[inline]
fn push_decision_node(
    arena: &mut DeepArena,
    state: ExpertState,
    horizon_rem: Option<u16>,
    zero_step_streak: u8,
    val: ValuePair,
) -> usize {
    let idx = arena.decisions.len();
    arena.decisions.push(DeepDecisionNode {
        state,
        horizon_rem,
        zero_step_streak,
        visits: 1,
        val,
        edge_start: 0,
        edge_len: 0,
        expanded: false,
    });
    idx
}

/// Materialize all exact `(success/fail) × orb` children of action edge `edge_idx` from `node_idx`.
#[allow(clippy::too_many_arguments)]
fn build_action_orb_children(
    arena: &mut DeepArena,
    node_idx: usize,
    edge_idx: usize,
    model: &AfterstateNnue,
    static_acc: &StaticHiddenAcc,
    spec: &ExpertRecipeSpec,
    ctx: &AfterstateStaticContext,
    max_steps: u16,
    leaf_evals: &mut u64,
) {
    if arena.actions[edge_idx].children_built {
        return;
    }
    let state = arena.decisions[node_idx].state;
    let horizon_rem = arena.decisions[node_idx].horizon_rem;
    let zero_step_streak = arena.decisions[node_idx].zero_step_streak;
    let action = arena.actions[edge_idx].action;
    let orb_start = arena.orbs.len() as u32;

    if is_zero_step_free_action(action) {
        if zero_step_streak < MAX_ZERO_STEP_STREAK
            && let Some(next_st) = apply_zero_step_free_action(&state, spec, action)
        {
            if next_st.is_terminal(spec) {
                let tv = terminal_value_pair(&next_st, spec, ctx);
                arena.actions[edge_idx].terminal_prob = 1.0;
                arena.actions[edge_idx].terminal_v_sum = tv.v_craft;
                arena.actions[edge_idx].terminal_s_sum = tv.seconds;
            } else if next_st.step.saturating_add(1) >= max_steps {
                arena.actions[edge_idx].terminal_prob = 1.0;
                arena.actions[edge_idx].terminal_v_sum = 0.0;
                arena.actions[edge_idx].terminal_s_sum = BROKEN_TERMINAL_PENALTY_SECONDS;
            } else {
                let init_val = arena.actions[edge_idx].val;
                arena.orbs.push(DeepOrbChild {
                    prob: 1.0,
                    state: next_st,
                    horizon_rem,
                    zero_step_streak: zero_step_streak + 1,
                    visits: 0,
                    val: ValuePair {
                        v_craft: init_val.v_craft,
                        seconds: (init_val.seconds - arena.actions[edge_idx].dt).max(0.0),
                    },
                    child_node: u32::MAX,
                });
            }
        } else {
            arena.actions[edge_idx].terminal_prob = 1.0;
            arena.actions[edge_idx].terminal_v_sum = 0.0;
            arena.actions[edge_idx].terminal_s_sum = BROKEN_TERMINAL_PENALTY_SECONDS;
        }
        arena.actions[edge_idx].orb_start = orb_start;
        arena.actions[edge_idx].orb_len = (arena.orbs.len() as u32 - orb_start) as u16;
        arena.actions[edge_idx].children_built = true;
        recompute_action_edge_val(arena, edge_idx);
        return;
    }

    let next_h = dec_horizon(horizon_rem, action);
    let mut branches = [AfterstateBranch::Terminal {
        prob: 0.0,
        succeeded: false,
        state,
    }; 2];
    let n = expand_action_afterstates_into(&state, spec, action, &mut branches);
    let mut term_p = 0.0f32;
    let mut term_v = 0.0f32;
    let mut term_s = 0.0f32;

    if n == 0 {
        term_p = 1.0;
        term_s = BROKEN_TERMINAL_PENALTY_SECONDS;
    }

    for b in &branches[..n] {
        match b {
            AfterstateBranch::Terminal {
                prob, state: ts, ..
            } => {
                let tv = terminal_value_pair(ts, spec, ctx);
                term_p += *prob;
                term_v += prob * tv.v_craft;
                term_s += prob * tv.seconds;
            }
            AfterstateBranch::NonTerminal {
                prob, afterstate, ..
            } => {
                let eff_next_step = if action.advances_step() {
                    afterstate.state.step
                } else {
                    afterstate.state.step.saturating_add(1)
                };
                if next_h == Some(0) || eff_next_step >= max_steps {
                    term_p += *prob;
                    term_s += prob * BROKEN_TERMINAL_PENALTY_SECONDS;
                    continue;
                }
                // Prior estimate for each unvisited orb child = NNUE value of this Afterstate
                let prior_vp = eval_afterstate_nnue_inner(
                    model, static_acc, afterstate, spec, ctx, next_h, max_steps, leaf_evals,
                );
                let mut orb_buf = [(CraftCondition::Normal, 0.0f32); 11];
                let orb_len = afterstate.write_orb_distribution(spec, &mut orb_buf);
                for &(cond, c_prob) in &orb_buf[..orb_len] {
                    let p = prob * c_prob;
                    if p <= 1e-6 {
                        continue;
                    }
                    arena.orbs.push(DeepOrbChild {
                        prob: p,
                        state: afterstate.reveal_condition(cond),
                        horizon_rem: next_h,
                        zero_step_streak: 0,
                        visits: 0,
                        val: prior_vp,
                        child_node: u32::MAX,
                    });
                }
            }
        }
    }

    arena.actions[edge_idx].terminal_prob = term_p;
    arena.actions[edge_idx].terminal_v_sum = term_v;
    arena.actions[edge_idx].terminal_s_sum = term_s;
    arena.actions[edge_idx].orb_start = orb_start;
    arena.actions[edge_idx].orb_len = (arena.orbs.len() as u32 - orb_start) as u16;
    arena.actions[edge_idx].children_built = true;
    recompute_action_edge_val(arena, edge_idx);
}

#[inline]
fn recompute_action_edge_val(arena: &mut DeepArena, edge_idx: usize) {
    let e = &arena.actions[edge_idx];
    let mut ev = e.terminal_v_sum;
    let mut es = e.terminal_s_sum;
    let start = e.orb_start as usize;
    let end = start + usize::from(e.orb_len);
    for o in &arena.orbs[start..end] {
        ev += o.prob * o.val.v_craft;
        es += o.prob * o.val.seconds;
    }
    let dt = e.dt;
    arena.actions[edge_idx].val = ValuePair {
        v_craft: ev,
        seconds: dt + es,
    };
}

/// Expand an interior decision node, keeping top `interior_w` actions ranked by 1-ply Afterstate NNUE.
#[allow(clippy::too_many_arguments)]
fn expand_interior_decision_node(
    arena: &mut DeepArena,
    node_idx: usize,
    model: &AfterstateNnue,
    static_acc: &StaticHiddenAcc,
    spec: &ExpertRecipeSpec,
    ctx: &AfterstateStaticContext,
    interior_w: usize,
    sec_cost: f32,
    max_steps: u16,
    leaf_evals: &mut u64,
) -> ValuePair {
    let state = arena.decisions[node_idx].state;
    let horizon_rem = arena.decisions[node_idx].horizon_rem;
    let zero_step_streak = arena.decisions[node_idx].zero_step_streak;

    if state.is_terminal(spec) {
        let tv = terminal_value_pair(&state, spec, ctx);
        arena.decisions[node_idx].val = tv;
        arena.decisions[node_idx].expanded = true;
        return tv;
    }
    if horizon_rem == Some(0) || state.step >= max_steps {
        arena.decisions[node_idx].val = TIMEOUT_TERMINAL_VALUE;
        arena.decisions[node_idx].expanded = true;
        return TIMEOUT_TERMINAL_VALUE;
    }

    let mut actions = [ExpertAction::BasicSynthesis; EXPERT_ACTION_COUNT];
    let n = filter_legal_actions_into(&state, spec, ctx, horizon_rem, false, &mut actions);
    if n == 0 {
        arena.decisions[node_idx].val = TIMEOUT_TERMINAL_VALUE;
        arena.decisions[node_idx].expanded = true;
        return TIMEOUT_TERMINAL_VALUE;
    }

    let mut scored = [(
        ExpertAction::BasicSynthesis,
        ValuePair::default(),
        f32::NEG_INFINITY,
    ); EXPERT_ACTION_COUNT];
    let mut m = 0usize;
    for &a in &actions[..n] {
        if zero_step_streak >= MAX_ZERO_STEP_STREAK && is_zero_step_free_action(a) {
            continue;
        }
        let vp = eval_action_1ply_inner(
            model,
            static_acc,
            &state,
            spec,
            ctx,
            a,
            sec_cost,
            horizon_rem,
            zero_step_streak,
            max_steps,
            leaf_evals,
        );
        scored[m] = (a, vp, vp.score(sec_cost));
        m += 1;
    }
    if m == 0 {
        arena.decisions[node_idx].val = TIMEOUT_TERMINAL_VALUE;
        arena.decisions[node_idx].expanded = true;
        return TIMEOUT_TERMINAL_VALUE;
    }
    scored[..m].sort_by(|a, b| b.2.total_cmp(&a.2));
    let keep = m.min(interior_w);

    let edge_start = arena.actions.len() as u32;
    for &(a, vp, _) in &scored[..keep] {
        arena.actions.push(DeepActionEdge {
            action: a,
            dt: f32::from(a.animation_seconds()),
            visits: 1,
            val: vp,
            terminal_prob: 0.0,
            terminal_v_sum: 0.0,
            terminal_s_sum: 0.0,
            orb_start: 0,
            orb_len: 0,
            is_zero_step: is_zero_step_free_action(a),
            children_built: false,
        });
    }
    let best_vp = scored[0].1;
    arena.decisions[node_idx].edge_start = edge_start;
    arena.decisions[node_idx].edge_len = keep as u16;
    arena.decisions[node_idx].expanded = true;
    arena.decisions[node_idx].val = best_vp;
    best_vp
}

/// One asymmetric Best-First / Afterstate-MCTS drill iteration from `node_idx`.
#[allow(clippy::too_many_arguments)]
fn deep_drill(
    arena: &mut DeepArena,
    node_idx: usize,
    depth: u8,
    model: &AfterstateNnue,
    static_acc: &StaticHiddenAcc,
    spec: &ExpertRecipeSpec,
    ctx: &AfterstateStaticContext,
    interior_w: usize,
    c_ucb: f32,
    sec_cost: f32,
    max_steps: u16,
    leaf_evals: &mut u64,
) -> ValuePair {
    if !arena.decisions[node_idx].expanded {
        return expand_interior_decision_node(
            arena, node_idx, model, static_acc, spec, ctx, interior_w, sec_cost, max_steps,
            leaf_evals,
        );
    }

    let edge_start = arena.decisions[node_idx].edge_start as usize;
    let edge_len = usize::from(arena.decisions[node_idx].edge_len);
    if edge_len == 0 || depth >= MAX_DEEP_DEPTH {
        return arena.decisions[node_idx].val;
    }

    // 1. Select action edge via UCB1 (Best-First with exploration bonus)
    let parent_ln = ((arena.decisions[node_idx].visits.max(1) as f32) + 1.0).ln();
    let mut best_e = edge_start;
    let mut best_ucb = f32::NEG_INFINITY;
    for e_idx in edge_start..edge_start + edge_len {
        let e = &arena.actions[e_idx];
        let bonus = c_ucb * (parent_ln / (e.visits as f32 + 1.0)).sqrt();
        let ucb = e.val.score(sec_cost) + bonus;
        if ucb > best_ucb {
            best_ucb = ucb;
            best_e = e_idx;
        }
    }

    // 2. Ensure orb children exist for selected action edge
    if !arena.actions[best_e].children_built {
        build_action_orb_children(
            arena, node_idx, best_e, model, static_acc, spec, ctx, max_steps, leaf_evals,
        );
    }
    let orb_start = arena.actions[best_e].orb_start as usize;
    let orb_len = usize::from(arena.actions[best_e].orb_len);
    if orb_len == 0 {
        arena.actions[best_e].visits = arena.actions[best_e].visits.saturating_add(1);
        arena.decisions[node_idx].visits = arena.decisions[node_idx].visits.saturating_add(1);
        return arena.decisions[node_idx].val;
    }

    // 3. Pick orb child with largest probability-weighted under-coverage `p_i / (1 + visits_i)`
    let mut chosen_orb = orb_start;
    let mut best_prio = f32::NEG_INFINITY;
    for o_idx in orb_start..orb_start + orb_len {
        let o = &arena.orbs[o_idx];
        let prio = o.prob / (o.visits as f32 + 1.0);
        if prio > best_prio {
            best_prio = prio;
            chosen_orb = o_idx;
        }
    }

    // 4. Descend into or materialize child decision node (0-step actions do not increment depth!)
    let next_depth = if arena.actions[best_e].is_zero_step {
        depth
    } else {
        depth + 1
    };
    let child_vp = if arena.orbs[chosen_orb].child_node == u32::MAX {
        if arena.decisions.len() < MAX_DEEP_NODES {
            let o_st = arena.orbs[chosen_orb].state;
            let o_h = arena.orbs[chosen_orb].horizon_rem;
            let o_z = arena.orbs[chosen_orb].zero_step_streak;
            let o_val = arena.orbs[chosen_orb].val;
            let child_id = push_decision_node(arena, o_st, o_h, o_z, o_val);
            arena.orbs[chosen_orb].child_node = child_id as u32;
            expand_interior_decision_node(
                arena, child_id, model, static_acc, spec, ctx, interior_w, sec_cost, max_steps,
                leaf_evals,
            )
        } else {
            let o_st = arena.orbs[chosen_orb].state;
            let o_h = arena.orbs[chosen_orb].horizon_rem;
            let o_z = arena.orbs[chosen_orb].zero_step_streak;
            let (_, vp) = eval_state_1ply_best_inner(
                model, static_acc, &o_st, spec, ctx, sec_cost, o_h, o_z, max_steps, leaf_evals,
            );
            vp
        }
    } else {
        let child_id = arena.orbs[chosen_orb].child_node as usize;
        deep_drill(
            arena, child_id, next_depth, model, static_acc, spec, ctx, interior_w, c_ucb, sec_cost,
            max_steps, leaf_evals,
        )
    };

    // 5. Exact probability-weighted backup at chance edge, and Best-First max backup at decision node
    arena.orbs[chosen_orb].visits = arena.orbs[chosen_orb].visits.saturating_add(1);
    arena.orbs[chosen_orb].val = child_vp;
    arena.actions[best_e].visits = arena.actions[best_e].visits.saturating_add(1);
    recompute_action_edge_val(arena, best_e);

    let mut best_node_vp = arena.actions[edge_start].val;
    let mut best_node_score = best_node_vp.score(sec_cost);
    for e_idx in edge_start + 1..edge_start + edge_len {
        let vp = arena.actions[e_idx].val;
        let sc = vp.score(sec_cost);
        if sc > best_node_score {
            best_node_score = sc;
            best_node_vp = vp;
        }
    }
    arena.decisions[node_idx].visits = arena.decisions[node_idx].visits.saturating_add(1);
    arena.decisions[node_idx].val = best_node_vp;
    best_node_vp
}
