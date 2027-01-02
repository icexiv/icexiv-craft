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

use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use craft_sim::{
    CraftCondition, EXPERT_ACTION_COUNT, ExpertAction, ExpertRecipeSpec, ExpertSim, ExpertState,
    UtilityWeights, unified_terminal_reward,
};
use serde::{Deserialize, Serialize};

use crate::afterstate_v2::{
    AfterstateBranch, AfterstateV2, NextOrbMode, apply_zero_step_free_action,
    count_active_orb_outcomes, expand_action_afterstates_into, is_zero_step_free_action,
};
use crate::features_v2::{StaticFeatureContextV2, condition_index_v2};
use crate::features_v2_afterstate::{AfterstateStaticContext, encode_afterstate_dynamic_versioned};
use crate::finish_oracle::{
    UNLIMITED_FINISH_HORIZON, is_low_margin_for_finish, with_tls_finish_oracle,
};
use crate::neural::speed_pref_to_lambda;
use crate::nnue_v2::{
    AfterstateNnue, NNUE_COND_DUEL_DIM, StaticHiddenAcc, center_condition_dueling,
};
use crate::policy_v2_tiny::{PiTiny, PiTinyStaticAcc};

/// Neyman VoI orb-child selection constants:
/// `prio_i = p_i * (VOI_SIGMA0 + VOI_ALPHA * |ΔV_i| + VOI_BETA * |V_curr - V_prior|) / (1 + N_i)`.
const HYBRID_VOI_SIGMA0: f32 = 0.05;
const HYBRID_VOI_ALPHA: f32 = 1.0;
const HYBRID_VOI_BETA: f32 = 1.5;

const MAX_ZERO_STEP_STREAK: u8 = 2;
const MAX_DEEP_NODES: usize = 12_288;
const MAX_DEEP_DEPTH: u8 = 10;
const MAX_HYBRID_NODES: usize = 10_240;
const MAX_HYBRID_EDGES: usize = 98_304;
const MAX_HYBRID_ORBS: usize = 45_056;
const MAX_INTERIOR_HYBRID_EDGES: usize = 16;
const HYBRID_EDGE_HEADROOM: usize = EXPERT_ACTION_COUNT;
const HYBRID_ORB_HEADROOM: usize = 24;
const MAX_HYBRID_DEPTH: u8 = 24;
const HYBRID_PRIOR_UNIFORM_EPS: f32 = 0.05;
/// Fixed-capacity Afterstate DAG transposition table (`32,768 * 16 B = 512 KiB`, O(1) gen clear).
const AFTERSTATE_TT_SLOTS: usize = 32_768;
const AFTERSTATE_TT_MASK: usize = AFTERSTATE_TT_SLOTS - 1;
const AFTERSTATE_TT_GEN_MASK: u32 = 0x00FF_FFFF;
const AFTERSTATE_TT_MODE_SHIFT: u32 = 24;

/// Broken / timed-out terminal penalty in seconds (equivalent to `v1`'s
/// `BROKEN_TERMINAL_PENALTY_STEPS = 64.0` × `2.5 s/step`), preventing `(v = 0, s = 0)`
/// from letting `-sec_cost * seconds` reward active suicide over continuing the craft.
pub const BROKEN_TERMINAL_PENALTY_SECONDS: f32 = 160.0;

/// Tiny completion tie-breaker for unmet `reqQ > 0` completed crafts (aligned 1-to-1 with
/// `solver.rs`'s `HARD_THRESHOLD_COMPLETION_EPS = 1e-4`): never overrides any quality-meeting
/// line, yet strictly prefers completing over breaking even when `sec_cost == 0`.
pub const HARD_THRESHOLD_COMPLETION_EPS: f32 = 1e-4;

/// Default hard advancing-step cap inside search trees (`160` steps, eliminating the legacy
/// 85-step truncation cliff on long-horizon unlimited expert recipes while still preventing
/// infinite `Observe ↔ TricksOfTheTrade` loops).
pub const DEFAULT_SEARCH_MAX_STEPS: u16 = 160;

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
    /// Route 4 Hybrid MCTS: Pre-state `PiTiny` PUCT + FPU pruning at Decision Nodes paired with
    /// lazy `V_as` exact K-ball expectation and deterministic `p_i / (1 + N_i)` deepening at
    /// Afterstate Chance Edges.
    HybridMcts,
}

impl AfterstateSearchMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "expectimax" | "b-expectimax" => Ok(Self::Expectimax),
            "afterstate-deep" | "afterstate_deep" | "deep" | "b-deep" => Ok(Self::AfterstateDeep),
            "hybrid" | "b-hybrid" => Ok(Self::Hybrid),
            "hybrid-mcts" | "hybrid_mcts" | "route4" | "route-4" => Ok(Self::HybridMcts),
            other => Err(format!(
                "unknown search mode `{other}` (expected `expectimax`, `afterstate-deep`, `hybrid`, or `hybrid-mcts`)"
            )),
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Expectimax => "expectimax",
            Self::AfterstateDeep => "afterstate-deep",
            Self::Hybrid => "hybrid",
            Self::HybridMcts => "hybrid-mcts",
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

fn default_hybrid_c_puct() -> f32 {
    1.05
}

fn default_hybrid_fpu_reduction() -> f32 {
    0.04
}

fn default_hybrid_root_1ply_blend() -> f32 {
    0.25
}

fn default_hybrid_max_mix() -> f32 {
    0.80
}

fn default_enable_tree_reuse() -> bool {
    true
}

fn default_enable_adaptive_time() -> bool {
    true
}

fn default_enable_adaptive_max_mix() -> bool {
    false
}

fn default_enable_closeout_cert() -> bool {
    true
}

fn default_enable_dag_tt() -> bool {
    false
}

fn default_enable_cond_duel() -> bool {
    false
}

fn default_enable_neyman_voi() -> bool {
    false
}

fn default_enable_jit_hs() -> bool {
    true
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
    /// Optional deterministic cap on B-Deep / HybridMcts iterations (useful in tests; `None` = wall-clock budget).
    pub deep_max_iters: Option<u32>,
    /// PUCT exploration constant `c_puct` for `HybridMcts` (default `1.05`).
    #[serde(default = "default_hybrid_c_puct")]
    pub hybrid_c_puct: f32,
    /// First-Play Urgency penalty `fpu_reduction` for unvisited interior edges in `HybridMcts` (default `0.04`).
    #[serde(default = "default_hybrid_fpu_reduction")]
    pub hybrid_fpu_reduction: f32,
    /// Optional root 1-ply `V_as` softmax prior blend weight in `[0, 1]` (default `0.25`; `0.0` = pure `PiTiny` prior).
    #[serde(default = "default_hybrid_root_1ply_blend")]
    pub hybrid_root_1ply_blend: f32,
    /// Decision-node backup mix weight `w ∈ [0, 1]` between visit-weighted mean `(1-w)` and best visited edge `w` (default `0.80`).
    #[serde(default = "default_hybrid_max_mix")]
    pub hybrid_max_mix: f32,
    /// Enable cross-step 2-hop Root Advancement tree reuse + single-pass BFS compaction in `HybridMcts` (default `true`).
    #[serde(default = "default_enable_tree_reuse")]
    pub enable_tree_reuse: bool,
    /// Enable Zero-Debt Proportional Adaptive Time Management (EARLY-C + CLOSE-N) in `HybridMcts` (default `true`).
    #[serde(default = "default_enable_adaptive_time")]
    pub enable_adaptive_time: bool,
    /// Enable visit-adaptive decision backup `max_mix(N) = 0.25 + 0.70 * N / (N + 16.0)` (default `true`;
    /// when `false`, uses fixed `hybrid_max_mix`).
    #[serde(default = "default_enable_adaptive_max_mix")]
    pub enable_adaptive_max_mix: bool,
    /// Enable 1–3 step deterministic Byregot closeout certificate (`[Inno/GS+]Byregot -> ProgressFinishOracle`)
    /// at root fast-path and interior AO* solved pruning (default `true`).
    #[serde(default = "default_enable_closeout_cert")]
    pub enable_closeout_cert: bool,
    /// Enable fixed-size (`32,768` slots, `512 KiB`) Afterstate-layer DAG transposition table (default `true`).
    #[serde(default = "default_enable_dag_tt")]
    pub enable_dag_tt: bool,
    /// Enable 11-condition Dueling `ΔV(c)` child orb prior initialization when supported by `V_as` (default `false`;
    /// when `false`, uses zero-NNUE algebraic reconstruction with zero orb offset).
    #[serde(default = "default_enable_cond_duel")]
    pub enable_cond_duel: bool,
    /// Enable Neyman VoI orb child selection `p_i * (sigma_0 + alpha*|ΔV_i| + beta*|V-V0|) / (1+N_i)` (default `false`;
    /// when `false`, uses pure `p_i / (1+N_i)`).
    #[serde(default = "default_enable_neyman_voi")]
    pub enable_neyman_voi: bool,
    /// Enable Just-in-Time `HeartAndSoul` weak-dominance pruning across root/interior search
    /// (default `true`; set `false` to simulate legacy `v0.2.1` clients without JIT-HS search pruning).
    #[serde(default = "default_enable_jit_hs")]
    pub enable_jit_hs: bool,
    /// Optional Dirichlet exploration noise weight injected into root priors during ExIt 2.0 full-search
    /// training steps (`0.0` = disabled for online inference; clean un-noised priors remain in root stats).
    #[serde(default)]
    pub hybrid_root_noise_eps: f32,
    /// Deterministic PRNG seed for `hybrid_root_noise_eps > 0.0`.
    #[serde(default)]
    pub hybrid_root_noise_seed: u64,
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
            hybrid_c_puct: default_hybrid_c_puct(),
            hybrid_fpu_reduction: default_hybrid_fpu_reduction(),
            hybrid_root_1ply_blend: default_hybrid_root_1ply_blend(),
            hybrid_max_mix: default_hybrid_max_mix(),
            enable_tree_reuse: default_enable_tree_reuse(),
            enable_adaptive_time: default_enable_adaptive_time(),
            enable_adaptive_max_mix: default_enable_adaptive_max_mix(),
            enable_closeout_cert: default_enable_closeout_cert(),
            enable_dag_tt: default_enable_dag_tt(),
            enable_cond_duel: default_enable_cond_duel(),
            enable_neyman_voi: default_enable_neyman_voi(),
            enable_jit_hs: default_enable_jit_hs(),
            hybrid_root_noise_eps: 0.0,
            hybrid_root_noise_seed: 0,
            step_cost_u: 0.5,
            horizon_rem: None,
            max_steps: DEFAULT_SEARCH_MAX_STEPS,
        }
    }
}

/// Actions that immediately consume a newly activated `HeartAndSoul` buff on non-Good/Excellent orbs.
#[inline]
pub const fn is_heart_and_soul_consumer_action(action: ExpertAction) -> bool {
    matches!(
        action,
        ExpertAction::PreciseTouch
            | ExpertAction::IntensiveSynthesis
            | ExpertAction::TricksOfTheTrade
    )
}

/// Physical exception to Just-in-Time `HeartAndSoul` dominance: when `MaterialMiracle` has charges
/// remaining and its 45s timer has not started yet, activating `HeartAndSoul` immediately before
/// `MaterialMiracle` saves 2s of the 45s `MaterialMiracle` window.
#[inline]
pub const fn allows_material_miracle_pre_hs(state: &ExpertState) -> bool {
    state.material_miracle_charges > 0 && state.material_miracle_left == 0
}

/// Search-only follow-up constraint immediately after expanding a `HeartAndSoul` edge from
/// `heart_and_soul_available == true`. Root states entering the solver with
/// `heart_and_soul_active == true` ALWAYS use `None`, so manually pre-activated buffs expand
/// all legal actions normally.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum JitHsFollowupConstraint {
    #[default]
    None,
    /// Only `{PreciseTouch, IntensiveSynthesis, TricksOfTheTrade}` (non-Good/Exc, no MM pre-hang).
    ConsumersOnly,
    /// `{PreciseTouch, IntensiveSynthesis, TricksOfTheTrade, MaterialMiracle}` (non-Good/Exc + MM).
    ConsumersOrMaterialMiracle,
    /// Only `{MaterialMiracle}` (Good/Exc + MM pre-hang).
    MaterialMiracleOnly,
}

impl JitHsFollowupConstraint {
    /// Returns the required immediate follow-up set after expanding `HeartAndSoul` from `pre_state`,
    /// or `None` if expanding `HeartAndSoul` on `pre_state` is strictly dominated (Good/Excellent
    /// without `MaterialMiracle` pre-hang eligibility).
    #[inline]
    pub const fn after_expanding_heart_and_soul(pre_state: &ExpertState) -> Option<Self> {
        let is_good_or_exc = matches!(
            pre_state.condition,
            CraftCondition::Good | CraftCondition::Excellent
        );
        let allow_mm = allows_material_miracle_pre_hs(pre_state);
        match (is_good_or_exc, allow_mm) {
            (false, false) => Some(Self::ConsumersOnly),
            (false, true) => Some(Self::ConsumersOrMaterialMiracle),
            (true, true) => Some(Self::MaterialMiracleOnly),
            (true, false) => None,
        }
    }

    #[inline]
    pub const fn allows(self, action: ExpertAction) -> bool {
        match self {
            Self::None => true,
            Self::ConsumersOnly => is_heart_and_soul_consumer_action(action),
            Self::ConsumersOrMaterialMiracle => {
                is_heart_and_soul_consumer_action(action)
                    || matches!(action, ExpertAction::MaterialMiracle)
            }
            Self::MaterialMiracleOnly => matches!(action, ExpertAction::MaterialMiracle),
        }
    }

    #[inline]
    pub const fn is_active(self) -> bool {
        !matches!(self, Self::None)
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

/// Full per-action root statistics returned by [`AfterstateSolver::solve_hybrid_with_root_stats`]
/// for Stage 3 ExIt policy improvement (Completed-Q / visit distribution).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HybridRootActionStats {
    pub action: ExpertAction,
    pub prior: f32,
    pub visits: u32,
    pub v_craft: f32,
    pub seconds: f32,
    pub score: f32,
    pub saturated: bool,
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

/// Complete decision output of [`AfterstateSolver::solve`] / [`AfterstateSolver::solve_hybrid`].
#[derive(Debug, Clone)]
pub struct AfterstateSolveOutput {
    pub action: ExpertAction,
    pub v_craft: f32,
    pub seconds: f32,
    pub expected_remaining_steps: f32,
    pub leaf_evals: u64,
    /// Number of tree search simulations executed (`B-Deep` / `HybridMcts`; `0` for `Expectimax`).
    pub sims: u64,
    /// Number of expanded decision nodes in the search tree (`B-Deep` / `HybridMcts`; `0` for `Expectimax`).
    pub expanded_decision_nodes: u64,
    pub elapsed_us: u64,
    pub in_deterministic_kill_zone: bool,
    /// True when `HybridMcts` advanced and reused a warm subtree from the previous step.
    pub tree_reused: bool,
    /// Warm visits carried over into the promoted root on a tree-reuse hit (`0` on cold start).
    pub reused_visits: u32,
    /// Total Afterstate DAG transposition table probes during this `HybridMcts` solve (`0` when disabled).
    pub dag_tt_probes: u64,
    /// Total Afterstate DAG transposition table exact hits during this `HybridMcts` solve (`0` when disabled).
    pub dag_tt_hits: u64,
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
///   or `GreatStrides` (`>= 3 + primed`);
/// - when `enable_jit_hs` is enabled, `HeartAndSoul` on `Good` / `Excellent` without
///   `MaterialMiracle` pre-hang eligibility.
#[inline]
pub fn is_dominated_rl_action_with_jit_hs(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    action: ExpertAction,
    enable_jit_hs: bool,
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
        ExpertAction::HeartAndSoul if enable_jit_hs => {
            matches!(
                state.condition,
                CraftCondition::Good | CraftCondition::Excellent
            ) && !allows_material_miracle_pre_hs(state)
        }
        _ => false,
    }
}

/// Default dominated-action predicate (with Just-in-Time `HeartAndSoul` enabled).
#[inline]
pub fn is_dominated_rl_action(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    action: ExpertAction,
) -> bool {
    is_dominated_rl_action_with_jit_hs(state, spec, action, true)
}

/// Compute filtered legal actions for a state (used at both root and interior nodes), enforcing:
/// 1. Unconditional `is_instant_break` & `is_rng_lethal_gamble` hazard filtering (even on `reqQ > 0`);
/// 2. `reqQ > 0` unmet hard-threshold premature-completion pruning;
/// 3. `is_unsafe_low_dur_gamble` on non-`reqQ` crafts when safe recovery exists;
/// 4. `is_dominated_rl_action` (full-dur mend, full-stack buff refresh, redundant `FinalAppraisal`/`TrainedEye`,
///    and JIT `HeartAndSoul` on `Good`/`Excellent`);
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
    filter_legal_actions_with_hs_constraint_into(
        state,
        spec,
        ctx,
        horizon_rem,
        apply_finish_safety,
        JitHsFollowupConstraint::None,
        true,
        out,
    )
}

/// Explicit JIT-HS-aware legal action filter shared by search engines and trainers.
#[allow(clippy::too_many_arguments)]
pub fn filter_legal_actions_with_hs_constraint_into(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    ctx: &AfterstateStaticContext,
    horizon_rem: Option<u16>,
    apply_finish_safety: bool,
    hs_constraint: JitHsFollowupConstraint,
    enable_jit_hs: bool,
    out: &mut [ExpertAction; EXPERT_ACTION_COUNT],
) -> usize {
    let eff_constraint = if enable_jit_hs {
        hs_constraint
    } else {
        JitHsFollowupConstraint::None
    };
    let mut raw = [ExpertAction::BasicSynthesis; EXPERT_ACTION_COUNT];
    let mut raw_len = 0usize;
    for &a in ExpertAction::ALL {
        if eff_constraint.allows(a) && ExpertSim::is_legal(state, spec, a) {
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
            || is_dominated_rl_action_with_jit_hs(state, spec, a, enable_jit_hs);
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
        true,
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
        true,
        leaf_evals,
    )
}

/// Exact 1-ply Afterstate evaluation with explicit `max_steps` and `enable_jit_hs` control.
#[allow(clippy::too_many_arguments)]
pub fn eval_action_1ply_with_jit_hs(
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
    enable_jit_hs: bool,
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
        enable_jit_hs,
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
    enable_jit_hs: bool,
    leaf_evals: &mut u64,
) -> ValuePair {
    let dt = f32::from(action.animation_seconds());
    if is_zero_step_free_action(action) {
        if zero_step_streak >= MAX_ZERO_STEP_STREAK {
            return TIMEOUT_TERMINAL_VALUE;
        }
        let next_hs_constraint = if enable_jit_hs && action == ExpertAction::HeartAndSoul {
            match JitHsFollowupConstraint::after_expanding_heart_and_soul(state) {
                Some(c) => c,
                None => return TIMEOUT_TERMINAL_VALUE,
            }
        } else {
            JitHsFollowupConstraint::None
        };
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
            next_hs_constraint,
            enable_jit_hs,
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
        JitHsFollowupConstraint::None,
        true,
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
        JitHsFollowupConstraint::None,
        true,
        leaf_evals,
    )
}

/// Exact 1-ply Bellman backup with explicit `max_steps`, `hs_constraint`, and `enable_jit_hs`.
#[allow(clippy::too_many_arguments)]
pub fn eval_state_1ply_best_with_jit_hs(
    model: &AfterstateNnue,
    static_acc: &StaticHiddenAcc,
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    ctx: &AfterstateStaticContext,
    sec_cost: f32,
    horizon_rem: Option<u16>,
    zero_step_streak: u8,
    max_steps: u16,
    hs_constraint: JitHsFollowupConstraint,
    enable_jit_hs: bool,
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
        hs_constraint,
        enable_jit_hs,
        leaf_evals,
    )
}

/// Exact 2-ply Afterstate Bellman evaluation of a single legal action from `state`:
/// enumerates exact `(success/fail) × all next orb conditions`, evaluating each revealed child
/// state via exact 1-ply `eval_state_1ply_best_inner` (0 orb sampling variance).
/// Used by Route 4 `distill-pi-v2` to give `PiTiny` 2-step tactical lookahead targets.
#[allow(clippy::too_many_arguments)]
pub fn eval_action_2ply_with_max_steps(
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

/// Exact 2-ply Afterstate Bellman evaluation with explicit `enable_jit_hs` control.
#[allow(clippy::too_many_arguments)]
pub fn eval_action_2ply_with_jit_hs(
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
    enable_jit_hs: bool,
    leaf_evals: &mut u64,
) -> ValuePair {
    let dt = f32::from(action.animation_seconds());
    if is_zero_step_free_action(action) {
        if zero_step_streak >= MAX_ZERO_STEP_STREAK {
            return TIMEOUT_TERMINAL_VALUE;
        }
        let next_hs_constraint = if enable_jit_hs && action == ExpertAction::HeartAndSoul {
            match JitHsFollowupConstraint::after_expanding_heart_and_soul(state) {
                Some(c) => c,
                None => return TIMEOUT_TERMINAL_VALUE,
            }
        } else {
            JitHsFollowupConstraint::None
        };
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
        // Keep exact 2-ply lookahead through a single 0-step action, then fall back to 1-ply
        // on a chained second 0-step action to bound cost.
        let mut actions = [ExpertAction::BasicSynthesis; EXPERT_ACTION_COUNT];
        let n = filter_legal_actions_with_hs_constraint_into(
            &next_state,
            spec,
            ctx,
            horizon_rem,
            false,
            next_hs_constraint,
            enable_jit_hs,
            &mut actions,
        );
        if n == 0 {
            return ValuePair {
                v_craft: 0.0,
                seconds: dt + BROKEN_TERMINAL_PENALTY_SECONDS,
            };
        }
        let mut best_vp = TIMEOUT_TERMINAL_VALUE;
        let mut best_sc = f32::NEG_INFINITY;
        for &a2 in &actions[..n] {
            if zero_step_streak + 1 >= MAX_ZERO_STEP_STREAK && is_zero_step_free_action(a2) {
                continue;
            }
            let vp = if zero_step_streak == 0 {
                eval_action_2ply_with_jit_hs(
                    model,
                    static_acc,
                    &next_state,
                    spec,
                    ctx,
                    a2,
                    sec_cost,
                    horizon_rem,
                    zero_step_streak + 1,
                    max_steps,
                    enable_jit_hs,
                    leaf_evals,
                )
            } else {
                eval_action_1ply_inner(
                    model,
                    static_acc,
                    &next_state,
                    spec,
                    ctx,
                    a2,
                    sec_cost,
                    horizon_rem,
                    zero_step_streak + 1,
                    max_steps,
                    enable_jit_hs,
                    leaf_evals,
                )
            };
            let sc = vp.score(sec_cost);
            if sc > best_sc {
                best_sc = sc;
                best_vp = vp;
            }
        }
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
                if next_h == Some(0) || eff_next_step >= max_steps {
                    es += prob * BROKEN_TERMINAL_PENALTY_SECONDS;
                    continue;
                }
                let mut orb_buf = [(CraftCondition::Normal, 0.0f32); 11];
                let orb_len = afterstate.write_orb_distribution(spec, &mut orb_buf);
                let mut orb_v = 0.0f32;
                let mut orb_s = 0.0f32;
                for &(cond, c_prob) in &orb_buf[..orb_len] {
                    if c_prob <= 1e-6 {
                        continue;
                    }
                    let child_state = afterstate.reveal_condition(cond);
                    let (_, child_vp) = eval_state_1ply_best_inner(
                        model,
                        static_acc,
                        &child_state,
                        spec,
                        ctx,
                        sec_cost,
                        next_h,
                        0,
                        max_steps,
                        JitHsFollowupConstraint::None,
                        enable_jit_hs,
                        leaf_evals,
                    );
                    orb_v += c_prob * child_vp.v_craft;
                    orb_s += c_prob * child_vp.seconds;
                }
                ev += prob * orb_v;
                es += prob * orb_s;
            }
        }
    }

    ValuePair {
        v_craft: ev,
        seconds: dt + es,
    }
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
    hs_constraint: JitHsFollowupConstraint,
    enable_jit_hs: bool,
    leaf_evals: &mut u64,
) -> (Option<ExpertAction>, ValuePair) {
    if state.is_terminal(spec) {
        return (None, terminal_value_pair(state, spec, ctx));
    }
    if horizon_rem == Some(0) || state.step >= max_steps {
        return (None, TIMEOUT_TERMINAL_VALUE);
    }

    let mut actions = [ExpertAction::BasicSynthesis; EXPERT_ACTION_COUNT];
    let n = filter_legal_actions_with_hs_constraint_into(
        state,
        spec,
        ctx,
        horizon_rem,
        false,
        hs_constraint,
        enable_jit_hs,
        &mut actions,
    );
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
            enable_jit_hs,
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

/// Cross-step cache metadata and Zero-Debt ATM time bank for [`AfterstateSolver`].
#[derive(Debug, Clone, Copy, Default)]
struct HybridTreeCacheHeader {
    spec_fp: u64,
    cached_u_eff: f32,
    cached_max_steps: u16,
    last_root_step: u16,
    has_tree: bool,
    time_bank_ms: f64,
}

/// Returns `true` iff `state` is a fresh step-1 craft start before any action (including 0-step
/// buffs/charges) has been executed, preventing cross-craft tree reuse when restarting a craft.
#[inline]
fn is_fresh_craft_start(state: &ExpertState, spec: &ExpertRecipeSpec) -> bool {
    if state.step > 1 {
        return false;
    }
    let init = ExpertState::initial(spec);
    state.progress == 0
        && state.durability == spec.max_durability
        && state.cp == spec.max_cp
        && state.buffs.innovation == 0
        && state.buffs.veneration == 0
        && state.buffs.great_strides == 0
        && state.buffs.manipulation == 0
        && state.buffs.waste_not == 0
        && state.buffs.muscle_memory == 0
        && state.buffs.inner_quiet == 0
        && state.buffs.final_appraisal == 0
        && !state.buffs.heart_and_soul_active
        && !state.buffs.trained_perfection_active
        && state.steady_hand_left == 0
        && state.material_miracle_left == 0
        && state.buffs.heart_and_soul_available == init.buffs.heart_and_soul_available
        && state.buffs.quick_innovation_available == init.buffs.quick_innovation_available
        && state.buffs.careful_observation_charges == init.buffs.careful_observation_charges
        && state.buffs.trained_perfection_available == init.buffs.trained_perfection_available
        && state.steady_hand_charges == init.steady_hand_charges
        && state.material_miracle_charges == init.material_miracle_charges
}

/// Returns `true` iff `state` is a valid same-craft progression from the cached root (including
/// step-1 0-step continuations such as `QuickInnovation` / `HeartAndSoul` / `FinalAppraisal` /
/// `CarefulObservation` / `MaterialMiracle`, while strictly rejecting fresh restarts).
#[inline]
fn is_same_craft_progression(
    cache: &HybridTreeCacheHeader,
    arena: &DeepArena,
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
) -> bool {
    if state.step > 1 {
        state.step >= cache.last_root_step
    } else {
        cache.last_root_step == 1
            && !is_fresh_craft_start(state, spec)
            && arena.decisions.first().is_some_and(|r| r.state != *state)
    }
}

/// Stateful solver wrapping a shared [`AfterstateNnue`] and reusable bounded arena for B-Deep / HybridMcts.
/// In [`AfterstateSearchMode::Expectimax`], the arena stays completely empty (`0 B` search tree).
pub struct AfterstateSolver {
    pub config: AfterstateSearchConfig,
    deep_arena: DeepArena,
    hybrid_cache: HybridTreeCacheHeader,
}

impl AfterstateSolver {
    pub fn new(config: AfterstateSearchConfig) -> Self {
        Self {
            config,
            deep_arena: DeepArena::default(),
            hybrid_cache: HybridTreeCacheHeader::default(),
        }
    }

    /// Reset persistent search tree and zero-debt ATM time bank (call at craft boundaries).
    pub fn reset_search_cache(&mut self) {
        self.deep_arena.clear();
        self.hybrid_cache = HybridTreeCacheHeader::default();
    }

    /// Current zero-debt ATM time bank balance in milliseconds.
    #[inline]
    pub fn time_bank_ms(&self) -> f64 {
        self.hybrid_cache.time_bank_ms
    }

    /// Override zero-debt ATM time bank balance (clamped `>= 0.0`, useful for DualBox split control & tests).
    #[inline]
    pub fn set_time_bank_ms(&mut self, bank_ms: f64) {
        self.hybrid_cache.time_bank_ms = if bank_ms.is_finite() {
            bank_ms.max(0.0)
        } else {
            0.0
        };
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
                sims: 0,
                expanded_decision_nodes: 0,
                elapsed_us: t0.elapsed().as_micros() as u64,
                in_deterministic_kill_zone: true,
                tree_reused: false,
                reused_visits: 0,
                dag_tt_probes: 0,
                dag_tt_hits: 0,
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
        let root_n = filter_legal_actions_with_hs_constraint_into(
            state,
            spec,
            ctx,
            horizon_rem,
            true,
            JitHsFollowupConstraint::None,
            self.config.enable_jit_hs,
            &mut root_actions,
        );
        if root_n == 0 {
            return AfterstateSolveOutput {
                action: ExpertAction::BasicSynthesis,
                v_craft: 0.0,
                seconds: 0.0,
                expected_remaining_steps: 0.0,
                leaf_evals: 0,
                sims: 0,
                expanded_decision_nodes: 0,
                elapsed_us: t0.elapsed().as_micros() as u64,
                in_deterministic_kill_zone: false,
                tree_reused: false,
                reused_visits: 0,
                dag_tt_probes: 0,
                dag_tt_hits: 0,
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
                self.config.enable_jit_hs,
                &mut leaf_evals,
            );
            return AfterstateSolveOutput {
                action: a,
                v_craft: vp.v_craft,
                seconds: vp.seconds,
                expected_remaining_steps: (vp.seconds / 2.5).max(1.0),
                leaf_evals,
                sims: 1,
                expanded_decision_nodes: 1,
                elapsed_us: t0.elapsed().as_micros() as u64,
                in_deterministic_kill_zone: false,
                tree_reused: false,
                reused_visits: 0,
                dag_tt_probes: 0,
                dag_tt_hits: 0,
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

        let (mut ranked, sims, expanded_decision_nodes) = match resolved_mode {
            AfterstateSearchMode::Expectimax | AfterstateSearchMode::Hybrid => (
                solve_expectimax(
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
                0u64,
                0u64,
            ),
            AfterstateSearchMode::AfterstateDeep | AfterstateSearchMode::HybridMcts => {
                let (r, sims) = solve_afterstate_deep(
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
                );
                let expanded = self
                    .deep_arena
                    .decisions
                    .iter()
                    .filter(|d| d.expanded)
                    .count() as u64;
                (r, sims, expanded)
            }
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
            sims,
            expanded_decision_nodes,
            elapsed_us: t0.elapsed().as_micros() as u64,
            in_deterministic_kill_zone: false,
            tree_reused: false,
            reused_visits: 0,
            dag_tt_probes: 0,
            dag_tt_hits: 0,
            mode_used: resolved_mode,
            top_actions: ranked,
        }
    }

    /// Solve a single decision state using Route 4 **Hybrid MCTS**
    /// (`Pre-state PiTiny` PUCT + FPU at Decision Nodes + lazy `AfterstateNnue` exact K-ball
    /// expectation & deterministic `p_i / (1 + N_i)` deepening at Chance Edges).
    #[allow(clippy::too_many_arguments)]
    pub fn solve_hybrid(
        &mut self,
        value_model: &AfterstateNnue,
        policy_model: &PiTiny,
        state: &ExpertState,
        spec: &ExpertRecipeSpec,
        v_ctx: &AfterstateStaticContext,
        v_acc: &StaticHiddenAcc,
        pi_ctx: &StaticFeatureContextV2,
        pi_acc: &PiTinyStaticAcc,
    ) -> AfterstateSolveOutput {
        self.solve_hybrid_with_root_stats(
            value_model,
            policy_model,
            state,
            spec,
            v_ctx,
            v_acc,
            pi_ctx,
            pi_acc,
        )
        .0
    }

    /// Solve a single decision state with Route 4 **Hybrid MCTS**, additionally returning full
    /// untruncated root action statistics `(action, prior, visits, v_craft, seconds, score, saturated)`
    /// for Stage 3 ExIt Completed-Q / visit policy improvement.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_hybrid_with_root_stats(
        &mut self,
        value_model: &AfterstateNnue,
        policy_model: &PiTiny,
        state: &ExpertState,
        spec: &ExpertRecipeSpec,
        v_ctx: &AfterstateStaticContext,
        v_acc: &StaticHiddenAcc,
        pi_ctx: &StaticFeatureContextV2,
        pi_acc: &PiTinyStaticAcc,
    ) -> (AfterstateSolveOutput, Vec<HybridRootActionStats>) {
        self.solve_hybrid_with_cancel_and_root_stats(
            value_model,
            policy_model,
            state,
            spec,
            v_ctx,
            v_acc,
            pi_ctx,
            pi_acc,
            None,
        )
    }

    /// Solve a single decision state with Route 4 **Hybrid MCTS**, cooperative `cancel_flag`
    /// cancellation, 2-hop Root Advancement tree reuse, and Zero-Debt Proportional ATM.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_hybrid_with_cancel_and_root_stats(
        &mut self,
        value_model: &AfterstateNnue,
        policy_model: &PiTiny,
        state: &ExpertState,
        spec: &ExpertRecipeSpec,
        v_ctx: &AfterstateStaticContext,
        v_acc: &StaticHiddenAcc,
        pi_ctx: &StaticFeatureContextV2,
        pi_acc: &PiTinyStaticAcc,
        cancel_flag: Option<&AtomicBool>,
    ) -> (AfterstateSolveOutput, Vec<HybridRootActionStats>) {
        let t0 = Instant::now();
        let mut leaf_evals = 0u64;
        let sec_cost = speed_pref_to_lambda(self.config.step_cost_u) / 2.5;
        let horizon_rem = self.config.horizon_rem;
        let spec_fp = compute_hybrid_spec_fp(
            spec,
            v_ctx,
            std::ptr::from_ref(value_model) as usize,
            std::ptr::from_ref(policy_model) as usize,
            self.config.enable_jit_hs,
        );
        let same_craft = self.hybrid_cache.spec_fp == spec_fp
            && self.hybrid_cache.spec_fp != 0
            && is_same_craft_progression(&self.hybrid_cache, &self.deep_arena, state, spec);
        if !same_craft {
            self.hybrid_cache.time_bank_ms = 0.0;
            self.hybrid_cache.has_tree = false;
            self.deep_arena.clear();
        }

        // ── Shared Guardrail 1 & 2: Quality-Met Oracle & TrainedEye 1-step Kill ──
        if let Some((kill_act, adv_steps, kill_u)) =
            check_deterministic_kill_fast_path(state, spec, v_ctx, horizon_rem)
        {
            self.hybrid_cache.spec_fp = spec_fp;
            self.hybrid_cache.cached_u_eff = self.config.step_cost_u;
            self.hybrid_cache.cached_max_steps = self.config.max_steps.max(1);
            self.hybrid_cache.last_root_step = state.step;
            self.hybrid_cache.has_tree = false;
            let elapsed_us = t0.elapsed().as_micros() as u64;
            if self.config.enable_adaptive_time && self.config.deep_max_iters.is_none() {
                let base_ms = self.config.budget_ms.max(1) as f64;
                let bank_cap = (base_ms * 3.0).max(60.0);
                self.hybrid_cache.time_bank_ms = (self.hybrid_cache.time_bank_ms
                    + (base_ms - elapsed_us as f64 / 1000.0))
                    .clamp(0.0, bank_cap);
            }
            let est_sec = (adv_steps as f32) * 2.5;
            let sc = kill_u - sec_cost * est_sec;
            let out = AfterstateSolveOutput {
                action: kill_act,
                v_craft: kill_u,
                seconds: est_sec,
                expected_remaining_steps: adv_steps as f32,
                leaf_evals: 0,
                sims: 0,
                expanded_decision_nodes: 0,
                elapsed_us,
                in_deterministic_kill_zone: true,
                tree_reused: false,
                reused_visits: 0,
                dag_tt_probes: 0,
                dag_tt_hits: 0,
                mode_used: AfterstateSearchMode::HybridMcts,
                top_actions: vec![AfterstateActionEval {
                    action: kill_act,
                    v_craft: kill_u,
                    seconds: est_sec,
                    score: sc,
                    depth_reached: 1,
                    visits: 1,
                }],
            };
            let stats = vec![HybridRootActionStats {
                action: kill_act,
                prior: 1.0,
                visits: 1,
                v_craft: kill_u,
                seconds: est_sec,
                score: sc,
                saturated: true,
            }];
            return (out, stats);
        }

        // ── Shared Guardrail 3: 1–3 Step Deterministic Byregot Closeout Certificate ──
        let max_steps = self.config.max_steps.max(1);
        if self.config.enable_closeout_cert
            && let Some(cert) = check_deterministic_byregot_closeout(
                state,
                spec,
                v_ctx,
                horizon_rem,
                max_steps,
                sec_cost,
                true,
            )
            && closeout_cert_dominates(&cert, v_ctx, sec_cost)
        {
            self.hybrid_cache.spec_fp = spec_fp;
            self.hybrid_cache.cached_u_eff = self.config.step_cost_u;
            self.hybrid_cache.cached_max_steps = max_steps;
            self.hybrid_cache.last_root_step = state.step;
            self.hybrid_cache.has_tree = false;
            let elapsed_us = t0.elapsed().as_micros() as u64;
            if self.config.enable_adaptive_time && self.config.deep_max_iters.is_none() {
                let base_ms = self.config.budget_ms.max(1) as f64;
                let bank_cap = (base_ms * 3.0).max(60.0);
                self.hybrid_cache.time_bank_ms = (self.hybrid_cache.time_bank_ms
                    + (base_ms - elapsed_us as f64 / 1000.0))
                    .clamp(0.0, bank_cap);
            }
            let sc = cert.utility - sec_cost * cert.total_seconds;
            let out = AfterstateSolveOutput {
                action: cert.first_action,
                v_craft: cert.utility,
                seconds: cert.total_seconds,
                expected_remaining_steps: cert.total_adv_steps as f32,
                leaf_evals: 0,
                sims: 0,
                expanded_decision_nodes: 0,
                elapsed_us,
                in_deterministic_kill_zone: true,
                tree_reused: false,
                reused_visits: 0,
                dag_tt_probes: 0,
                dag_tt_hits: 0,
                mode_used: AfterstateSearchMode::HybridMcts,
                top_actions: vec![AfterstateActionEval {
                    action: cert.first_action,
                    v_craft: cert.utility,
                    seconds: cert.total_seconds,
                    score: sc,
                    depth_reached: cert.seq_len,
                    visits: 1,
                }],
            };
            let stats = vec![HybridRootActionStats {
                action: cert.first_action,
                prior: 1.0,
                visits: 1,
                v_craft: cert.utility,
                seconds: cert.total_seconds,
                score: sc,
                saturated: true,
            }];
            return (out, stats);
        }

        // ── Filter root actions (P0/P1 hazard + reqQ + ProgressFinishOracle safe mask) ──
        let mut root_actions = [ExpertAction::BasicSynthesis; EXPERT_ACTION_COUNT];
        let root_n = filter_legal_actions_with_hs_constraint_into(
            state,
            spec,
            v_ctx,
            horizon_rem,
            true,
            JitHsFollowupConstraint::None,
            self.config.enable_jit_hs,
            &mut root_actions,
        );
        if root_n == 0 {
            self.hybrid_cache.has_tree = false;
            let out = AfterstateSolveOutput {
                action: ExpertAction::BasicSynthesis,
                v_craft: 0.0,
                seconds: 0.0,
                expected_remaining_steps: 0.0,
                leaf_evals: 0,
                sims: 0,
                expanded_decision_nodes: 0,
                elapsed_us: t0.elapsed().as_micros() as u64,
                in_deterministic_kill_zone: false,
                tree_reused: false,
                reused_visits: 0,
                dag_tt_probes: 0,
                dag_tt_hits: 0,
                mode_used: AfterstateSearchMode::HybridMcts,
                top_actions: Vec::new(),
            };
            return (out, Vec::new());
        }
        if root_n == 1 {
            self.hybrid_cache.spec_fp = spec_fp;
            self.hybrid_cache.cached_u_eff = self.config.step_cost_u;
            self.hybrid_cache.cached_max_steps = self.config.max_steps.max(1);
            self.hybrid_cache.last_root_step = state.step;
            self.hybrid_cache.has_tree = false;
            let a = root_actions[0];
            let max_steps = self.config.max_steps.max(1);
            let vp = eval_action_1ply_inner(
                value_model,
                v_acc,
                state,
                spec,
                v_ctx,
                a,
                sec_cost,
                horizon_rem,
                0,
                max_steps,
                self.config.enable_jit_hs,
                &mut leaf_evals,
            );
            let sc = vp.score(sec_cost);
            let elapsed_us = t0.elapsed().as_micros() as u64;
            if self.config.enable_adaptive_time && self.config.deep_max_iters.is_none() {
                let base_ms = self.config.budget_ms.max(1) as f64;
                let bank_cap = (base_ms * 3.0).max(60.0);
                self.hybrid_cache.time_bank_ms = (self.hybrid_cache.time_bank_ms
                    + (base_ms - elapsed_us as f64 / 1000.0))
                    .clamp(0.0, bank_cap);
            }
            let out = AfterstateSolveOutput {
                action: a,
                v_craft: vp.v_craft,
                seconds: vp.seconds,
                expected_remaining_steps: (vp.seconds / 2.5).max(1.0),
                leaf_evals,
                sims: 1,
                expanded_decision_nodes: 1,
                elapsed_us,
                in_deterministic_kill_zone: false,
                tree_reused: false,
                reused_visits: 0,
                dag_tt_probes: 0,
                dag_tt_hits: 0,
                mode_used: AfterstateSearchMode::HybridMcts,
                top_actions: vec![AfterstateActionEval {
                    action: a,
                    v_craft: vp.v_craft,
                    seconds: vp.seconds,
                    score: sc,
                    depth_reached: 1,
                    visits: 1,
                }],
            };
            let stats = vec![HybridRootActionStats {
                action: a,
                prior: 1.0,
                visits: 1,
                v_craft: vp.v_craft,
                seconds: vp.seconds,
                score: sc,
                saturated: true,
            }];
            return (out, stats);
        }

        let HybridMctsSolveResult {
            mut ranked_full,
            sims,
            tree_reused,
            reused_visits,
            dag_tt_probes,
            dag_tt_hits,
        } = solve_hybrid_mcts(
            &mut self.deep_arena,
            &mut self.hybrid_cache,
            spec_fp,
            value_model,
            policy_model,
            v_acc,
            pi_ctx,
            pi_acc,
            state,
            spec,
            v_ctx,
            &root_actions[..root_n],
            &self.config,
            sec_cost,
            t0,
            cancel_flag,
            &mut leaf_evals,
        );
        let expanded_decision_nodes = self
            .deep_arena
            .decisions
            .iter()
            .filter(|d| d.expanded)
            .count() as u64;

        // Visit-guarded LCB ranking prevents a 1-visit 1-ply optimistic outlier from beating a
        // deeply drilled principal variation, while exempting saturated/exact terminal edges.
        let max_v = ranked_full
            .iter()
            .map(|(e, _, _)| e.visits)
            .max()
            .unwrap_or(1);
        let lcb_c = if max_v >= 16 { 0.04f32 } else { 0.0 };
        ranked_full.sort_by(|(a, a_sat, _), (b, b_sat, _)| {
            let pen_a = if *a_sat {
                0.0
            } else {
                lcb_c / (a.visits.max(1) as f32).sqrt()
            };
            let pen_b = if *b_sat {
                0.0
            } else {
                lcb_c / (b.visits.max(1) as f32).sqrt()
            };
            let ka = a.score - pen_a;
            let kb = b.score - pen_b;
            kb.total_cmp(&ka)
        });
        let best = ranked_full[0].0;
        let root_stats: Vec<HybridRootActionStats> = ranked_full
            .iter()
            .map(|&(e, sat, prior)| HybridRootActionStats {
                action: e.action,
                prior,
                visits: e.visits,
                v_craft: e.v_craft,
                seconds: e.seconds,
                score: e.score,
                saturated: sat,
            })
            .collect();
        let ranked: Vec<AfterstateActionEval> =
            ranked_full.into_iter().take(5).map(|(e, _, _)| e).collect();

        let out = AfterstateSolveOutput {
            action: best.action,
            v_craft: best.v_craft,
            seconds: best.seconds,
            expected_remaining_steps: (best.seconds / 2.5).max(1.0),
            leaf_evals,
            sims,
            expanded_decision_nodes,
            elapsed_us: t0.elapsed().as_micros() as u64,
            in_deterministic_kill_zone: false,
            tree_reused,
            reused_visits,
            dag_tt_probes,
            dag_tt_hits,
            mode_used: AfterstateSearchMode::HybridMcts,
            top_actions: ranked,
        };
        (out, root_stats)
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

/// Exact 1–3 step deterministic Byregot closeout witness (`[Inno/GS+]Byregot -> ProgressFinishOracle`).
#[derive(Debug, Clone, Copy, PartialEq)]
struct DeterministicCloseoutCert {
    first_action: ExpertAction,
    seq_len: u8,
    total_adv_steps: usize,
    total_seconds: f32,
    utility: f32,
}

/// Returns `true` when `cert` (with `utility >= 1.0 - 1e-5`) strictly dominates continuing
/// stochastic search under `ctx` and `sec_cost` (prevents overriding high-speed-pref partial
/// exits on non-hard-threshold recipes such as `7d u=0.95`).
#[inline]
fn closeout_cert_dominates(
    cert: &DeterministicCloseoutCert,
    ctx: &AfterstateStaticContext,
    sec_cost: f32,
) -> bool {
    if cert.utility < 1.0 - 1e-5 {
        return false;
    }
    let w = ctx.utility_weights;
    let is_hard_step_goal =
        w.w_hq < 1e-5 && w.w_tiers[0] < 1e-5 && w.w_tiers[1] < 1e-5 && w.w_tiers[2] > 1e-5;
    if is_hard_step_goal {
        return true;
    }
    if cert.seq_len == 1 && sec_cost * cert.total_seconds < 0.35 {
        return true;
    }
    sec_cost < 0.015
}

/// Verify a deterministic candidate quality-setup sequence (`seq`, ending in `ByregotsBlessing`)
/// followed by `ProgressFinishOracle::find_min_step_finish_sequence`, strictly under worst-case
/// `Normal` future conditions (and verifying step-2 `Excellent -> [Byregot]` fallback for 3-step
/// sequences when the recipe can roll `Excellent`).
fn eval_closeout_candidate(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    ctx: &AfterstateStaticContext,
    oracle_h: u8,
    max_steps: u16,
    seq: &[ExpertAction],
) -> Option<DeterministicCloseoutCert> {
    if seq.is_empty() || seq.len() > usize::from(oracle_h) {
        return None;
    }
    let mut cur = *state;
    let mut setup_secs = 0.0f32;
    let mut adv_used = 0usize;

    for (idx, &a) in seq.iter().enumerate() {
        if !ExpertSim::is_legal(&cur, spec, a) || ExpertSim::success_rate(&cur, a) < 100 {
            return None;
        }
        setup_secs += f32::from(a.animation_seconds());
        let next_cond = if cur.condition == CraftCondition::Excellent {
            CraftCondition::Poor
        } else {
            CraftCondition::Normal
        };
        let out = ExpertSim::apply_step(&cur, spec, a, true, next_cond)?;
        cur = out.next_state;
        if a.advances_step() {
            adv_used += 1;
        }
        if cur.is_broken(spec) || cur.is_completed(spec) || cur.step >= max_steps {
            return None;
        }

        // For 3-step `[Inno, GS, Byregot]` on 4-ball recipes where step 1 (`GS`) could roll
        // `Excellent` (forcing step 2 `Byregot` onto `Poor` 0.5x!), prove that playing immediate
        // `Byregot` on step-1 `Excellent` ALSO reaches `goal_quality` and finishes deterministically.
        if seq.len() == 3 && idx == 0 && spec.conditions.prob_of(CraftCondition::Excellent) > 1e-6 {
            let mut exc_st = cur;
            exc_st.condition = CraftCondition::Excellent;
            if !ExpertSim::is_legal(&exc_st, spec, ExpertAction::ByregotsBlessing) {
                return None;
            }
            let exc_out = ExpertSim::apply_step(
                &exc_st,
                spec,
                ExpertAction::ByregotsBlessing,
                true,
                CraftCondition::Poor,
            )?;
            let exc_after = exc_out.next_state;
            if exc_after.is_broken(spec)
                || exc_after.quality < ctx.goal_quality
                || exc_after.step >= max_steps
            {
                return None;
            }
            let exc_rem_h = oracle_h.saturating_sub(2);
            let exc_rem_max = max_steps.saturating_sub(exc_after.step).min(255) as u8;
            let exc_cap = exc_rem_h.min(exc_rem_max);
            if exc_cap == 0 {
                return None;
            }
            let exc_ok = with_tls_finish_oracle(|o| {
                o.find_min_step_finish_sequence(&exc_after, spec, exc_cap)
                    .is_some()
            });
            if !exc_ok {
                return None;
            }
        }
    }

    if cur.quality < ctx.goal_quality {
        return None;
    }

    let rem_h = oracle_h.saturating_sub(adv_used as u8);
    let rem_max = max_steps.saturating_sub(cur.step).min(255) as u8;
    let finish_h = rem_h.min(rem_max);
    if finish_h == 0 {
        return None;
    }

    let fin_seq =
        with_tls_finish_oracle(|o| o.find_min_step_finish_sequence(&cur, spec, finish_h))?;
    if fin_seq.is_empty() {
        return None;
    }
    let fin_adv = fin_seq.iter().filter(|a| a.advances_step()).count();
    if fin_adv > usize::from(finish_h) || cur.step.saturating_add(fin_adv as u16) > max_steps {
        return None;
    }
    let fin_secs: f32 = fin_seq
        .iter()
        .map(|a| f32::from(a.animation_seconds()))
        .sum();

    let mut end_st = cur;
    end_st.progress = spec.max_progress;
    let u = unified_terminal_reward(&end_st, spec, ctx.quality_tiers, ctx.utility_weights);
    if u < 1.0 - 1e-5 {
        return None;
    }

    Some(DeterministicCloseoutCert {
        first_action: seq[0],
        seq_len: seq.len() as u8,
        total_adv_steps: adv_used + fin_adv.max(1),
        total_seconds: setup_secs + fin_secs,
        utility: u,
    })
}

/// 1–3 step deterministic near-endgame Byregot closeout certificate (`< 15 us` when triggered,
/// `< 5 ns` pre-filter reject on >95% of states):
/// - Root (`allow_multi_step == true`): enumerates `[Byregot]` (all conditions incl. Good/Excellent/Normal/Poor),
///   plus under safe non-Excellent conditions `[GS, Byregot]`, `[Inno, Byregot]`, and `[Inno, GS, Byregot]`.
/// - Interior tree (`allow_multi_step == false`): checks only 1-step `[Byregot]` (with tight 1-step
///   exact `quality_gain` pre-filter so interior AO* pruning incurs `< 1%` throughput overhead).
/// - Proves deterministic completion via `ProgressFinishOracle` within `horizon_rem` and `max_steps`.
fn check_deterministic_byregot_closeout(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    ctx: &AfterstateStaticContext,
    horizon_rem: Option<u16>,
    max_steps: u16,
    sec_cost: f32,
    allow_multi_step: bool,
) -> Option<DeterministicCloseoutCert> {
    if ctx.goal_quality == 0
        || state.quality >= ctx.goal_quality
        || state.is_terminal(spec)
        || state.buffs.inner_quiet < 5
        || state.cp < 24
        || state.step >= max_steps
    {
        return None;
    }

    let rem_q = ctx.goal_quality.saturating_sub(state.quality);
    if !allow_multi_step {
        // Ultra-fast exact 1-step Byregot pre-filter (< 5 ns) for hot interior tree expansion
        if !ExpertSim::is_legal(state, spec, ExpertAction::ByregotsBlessing)
            || ExpertSim::quality_gain(state, spec, ExpertAction::ByregotsBlessing) < rem_q
        {
            return None;
        }
    } else {
        // Ultra-fast upper bound (< 5 ns): skip whenever even `Inno + GS + Byregot` cannot bridge rem_q.
        let iq = u32::from(state.buffs.inner_quiet.min(10));
        let byr_pot = 100 + 20 * iq;
        let iq_mult = 1.0 + 0.1 * iq as f32;
        let cond_ub: f32 = match state.condition {
            CraftCondition::Excellent => 4.0,
            CraftCondition::Good => {
                if spec.splendorous_good_bonus {
                    1.75
                } else {
                    1.5
                }
            }
            _ => 1.0,
        };
        let max_q_ub =
            ((spec.base_quality as f32) * (byr_pot as f32 / 100.0) * iq_mult * 2.5 * cond_ub)
                as u32;
        if rem_q > max_q_ub.saturating_add(32) {
            return None;
        }
    }

    let oracle_h = horizon_rem
        .map(|h| h.min(u16::from(UNLIMITED_FINISH_HORIZON)) as u8)
        .unwrap_or(UNLIMITED_FINISH_HORIZON);
    if oracle_h < 2 {
        return None;
    }

    let mut best: Option<DeterministicCloseoutCert> = None;
    let mut best_score = f32::NEG_INFINITY;
    let mut try_seq = |seq: &[ExpertAction]| {
        if let Some(c) = eval_closeout_candidate(state, spec, ctx, oracle_h, max_steps, seq) {
            let sc = c.utility - sec_cost * c.total_seconds;
            if sc > best_score {
                best_score = sc;
                best = Some(c);
            }
        }
    };

    // 1. Immediate `[Byregot]` (valid on Normal, Good, Excellent, Poor — 100% deterministic!)
    try_seq(&[ExpertAction::ByregotsBlessing]);

    // 2. 2–3 step deterministic setups under worst-case `Normal` (root only; blocked when current
    //    condition is `Excellent` because next turn is deterministically `Poor` 0.5x).
    if allow_multi_step
        && state.condition != CraftCondition::Excellent
        && spec.conditions.prob_of(CraftCondition::Poor) <= 1e-6
    {
        if state.buffs.great_strides == 0 {
            try_seq(&[ExpertAction::GreatStrides, ExpertAction::ByregotsBlessing]);
        }
        if state.buffs.innovation == 0 {
            try_seq(&[ExpertAction::Innovation, ExpertAction::ByregotsBlessing]);
        }
        if state.buffs.innovation == 0 && state.buffs.great_strides == 0 {
            try_seq(&[
                ExpertAction::Innovation,
                ExpertAction::GreatStrides,
                ExpertAction::ByregotsBlessing,
            ]);
        }
    }

    best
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
    let enable_jit_hs = cfg.enable_jit_hs;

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
                enable_jit_hs,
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
            enable_jit_hs,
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
                enable_jit_hs,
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
    enable_jit_hs: bool,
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
        let next_hs_constraint = if enable_jit_hs && action == ExpertAction::HeartAndSoul {
            match JitHsFollowupConstraint::after_expanding_heart_and_soul(state) {
                Some(c) => c,
                None => return Some(TIMEOUT_TERMINAL_VALUE),
            }
        } else {
            JitHsFollowupConstraint::None
        };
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
            next_hs_constraint,
            enable_jit_hs,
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
                            JitHsFollowupConstraint::None,
                            enable_jit_hs,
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
    hs_constraint: JitHsFollowupConstraint,
    enable_jit_hs: bool,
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
            hs_constraint,
            enable_jit_hs,
            leaf_evals,
        );
        return Some(vp);
    }

    let mut actions = [ExpertAction::BasicSynthesis; EXPERT_ACTION_COUNT];
    let n = filter_legal_actions_with_hs_constraint_into(
        state,
        spec,
        ctx,
        horizon_rem,
        false,
        hs_constraint,
        enable_jit_hs,
        &mut actions,
    );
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
            enable_jit_hs,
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
            enable_jit_hs,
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

/// Compact 16-byte fixed-capacity Afterstate DAG transposition table slot (`32,768 * 16 B = 512 KiB`).
/// Verifies exact `(AfterstateV2, horizon_rem, zero_step_streak)` equality against the canonical
/// edge's materialized orb child (`0` hash-collision or GHI aliasing).
#[derive(Clone, Copy, Default)]
#[repr(C, align(16))]
struct AfterstateTtSlot {
    key_hash: u64,
    edge_idx: u32,
    gen_and_mode: u32,
}

const _: () = assert!(std::mem::size_of::<AfterstateTtSlot>() == 16);

impl AfterstateTtSlot {
    #[inline(always)]
    fn generation(self) -> u32 {
        self.gen_and_mode & AFTERSTATE_TT_GEN_MASK
    }

    #[inline(always)]
    fn mode_tag(self) -> u8 {
        (self.gen_and_mode >> AFTERSTATE_TT_MODE_SHIFT) as u8
    }

    #[inline(always)]
    fn pack(generation: u32, mode_tag: u8) -> u32 {
        (generation & AFTERSTATE_TT_GEN_MASK) | (u32::from(mode_tag) << AFTERSTATE_TT_MODE_SHIFT)
    }
}

#[inline(always)]
const fn next_orb_mode_tag(mode: NextOrbMode) -> u8 {
    match mode {
        NextOrbMode::FreshStatic => 0,
        NextOrbMode::ForcedSturdy => 1,
        NextOrbMode::ForcedGood => 2,
        NextOrbMode::ForcedPoor => 3,
        NextOrbMode::ForcedNormal => 4,
        NextOrbMode::MaterialMiracle => 5,
    }
}

struct Fnv1aHasher(u64);

impl Hasher for Fnv1aHasher {
    #[inline(always)]
    fn finish(&self) -> u64 {
        let mut h = self.0;
        h ^= h >> 33;
        h = h.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
        h ^= h >> 33;
        h
    }

    #[inline(always)]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01B3);
        }
        self.0 = h;
    }
}

#[inline]
fn hash_afterstate_tt_key(
    afterstate: &AfterstateV2,
    horizon_rem: Option<u16>,
    zero_step_streak: u8,
) -> u64 {
    let mut h = Fnv1aHasher(0xCBF2_9CE4_8422_2325);
    afterstate.hash(&mut h);
    horizon_rem.hash(&mut h);
    zero_step_streak.hash(&mut h);
    let out = h.finish();
    if out == 0 { 1 } else { out }
}

#[derive(Default)]
struct DeepArena {
    decisions: Vec<DeepDecisionNode>,
    actions: Vec<DeepActionEdge>,
    orbs: Vec<DeepOrbChild>,
    /// Fixed `32,768`-slot (`512 KiB`) Afterstate DAG TT; allocated lazily only when `enable_dag_tt`.
    dag_tt: Vec<AfterstateTtSlot>,
    tt_gen: u32,
}

impl DeepArena {
    fn clear(&mut self) {
        self.decisions.clear();
        self.actions.clear();
        self.orbs.clear();
        self.clear_dag_tt();
    }

    #[inline]
    fn ensure_dag_tt(&mut self) {
        if self.dag_tt.is_empty() {
            self.dag_tt = vec![AfterstateTtSlot::default(); AFTERSTATE_TT_SLOTS];
            self.tt_gen = 1;
        }
    }

    /// O(1) generation clear of the fixed-size Afterstate DAG transposition table.
    #[inline]
    fn clear_dag_tt(&mut self) {
        if self.dag_tt.is_empty() {
            return;
        }
        self.tt_gen = self.tt_gen.wrapping_add(1) & AFTERSTATE_TT_GEN_MASK;
        if self.tt_gen == 0 {
            self.dag_tt.fill(AfterstateTtSlot::default());
            self.tt_gen = 1;
        }
    }

    /// Probe the Afterstate DAG TT for an exact materialized Chance node matching
    /// `(afterstate, horizon_rem, zero_step_streak)`. Returns canonical `edge_idx` on exact match.
    #[inline]
    fn probe_dag_tt(
        &self,
        afterstate: &AfterstateV2,
        horizon_rem: Option<u16>,
        zero_step_streak: u8,
        key_hash: u64,
    ) -> Option<usize> {
        if self.dag_tt.is_empty() {
            return None;
        }
        let cur_gen = self.tt_gen;
        let mode_tag = next_orb_mode_tag(afterstate.next_orb_mode);
        let base = (key_hash as usize) & AFTERSTATE_TT_MASK;
        for probe in 0..2 {
            let slot = self.dag_tt[(base + probe) & AFTERSTATE_TT_MASK];
            if slot.generation() != cur_gen
                || slot.key_hash != key_hash
                || slot.mode_tag() != mode_tag
            {
                continue;
            }
            let e_idx = slot.edge_idx as usize;
            if e_idx >= self.actions.len() {
                continue;
            }
            let canon = &self.actions[e_idx];
            if !canon.children_built() || canon.orb_len == 0 {
                continue;
            }
            let o_idx = canon.orb_start as usize;
            if o_idx >= self.orbs.len() {
                continue;
            }
            let o0 = &self.orbs[o_idx];
            if o0.horizon_rem != horizon_rem || o0.zero_step_streak != zero_step_streak {
                continue;
            }
            let mut norm_st = o0.state;
            norm_st.condition = CraftCondition::Normal;
            if norm_st == afterstate.state {
                return Some(e_idx);
            }
        }
        None
    }

    /// Insert a newly materialized canonical single-afterstate Chance edge into the DAG TT.
    #[inline]
    fn insert_dag_tt(&mut self, afterstate: &AfterstateV2, key_hash: u64, edge_idx: usize) {
        if self.dag_tt.is_empty() {
            return;
        }
        let cur_gen = self.tt_gen;
        let mode_tag = next_orb_mode_tag(afterstate.next_orb_mode);
        let base = (key_hash as usize) & AFTERSTATE_TT_MASK;
        let s0 = base;
        let s1 = (base + 1) & AFTERSTATE_TT_MASK;
        let target = if self.dag_tt[s0].generation() != cur_gen
            || self.dag_tt[s0].key_hash == key_hash
        {
            s0
        } else if self.dag_tt[s1].generation() != cur_gen || self.dag_tt[s1].key_hash == key_hash {
            s1
        } else {
            s0
        };
        self.dag_tt[target] = AfterstateTtSlot {
            key_hash,
            edge_idx: edge_idx as u32,
            gen_and_mode: AfterstateTtSlot::pack(cur_gen, mode_tag),
        };
    }
}

/// Grows `v` geometrically while strictly clamping capacity at `hard_cap` via `reserve_exact`,
/// preventing Rust `Vec` doubling from overshooting fixed RSS budgets (e.g. `65536 -> 131072`).
#[inline]
fn ensure_cap_bounded<T>(v: &mut Vec<T>, additional: usize, hard_cap: usize) {
    let needed = v.len().saturating_add(additional);
    if needed > v.capacity() {
        let doubled = v.capacity().saturating_mul(2).max(1024);
        let target = doubled.max(needed).min(hard_cap.max(needed));
        v.reserve_exact(target.saturating_sub(v.len()));
    }
}

#[derive(Clone, Copy)]
struct DeepDecisionNode {
    state: ExpertState,
    horizon_rem: Option<u16>,
    zero_step_streak: u8,
    hs_constraint: JitHsFollowupConstraint,
    visits: u32,
    val: ValuePair,
    edge_start: u32,
    edge_len: u16,
    expanded: bool,
    /// True once terminal, depth-capped, or every child action edge is saturated (prevents empty-sim spinning).
    saturated: bool,
}

const EDGE_FLAG_CHILDREN_BUILT: u8 = 1 << 0;
const EDGE_FLAG_SATURATED: u8 = 1 << 1;

#[derive(Clone, Copy)]
struct DeepActionEdge {
    /// Policy prior `P(a | x, c)` populated by `PiTiny` in `HybridMcts` (`0.0` in `AfterstateDeep`).
    prior: f32,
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
    action: ExpertAction,
    flags: u8,
}

impl DeepActionEdge {
    #[inline]
    fn new(action: ExpertAction, prior: f32, visits: u32, val: ValuePair) -> Self {
        Self {
            prior,
            visits,
            val,
            terminal_prob: 0.0,
            terminal_v_sum: 0.0,
            terminal_s_sum: 0.0,
            orb_start: 0,
            orb_len: 0,
            action,
            flags: 0,
        }
    }

    #[inline]
    fn dt(&self) -> f32 {
        f32::from(self.action.animation_seconds())
    }

    #[inline]
    fn is_zero_step(&self) -> bool {
        is_zero_step_free_action(self.action)
    }

    #[inline]
    fn children_built(&self) -> bool {
        (self.flags & EDGE_FLAG_CHILDREN_BUILT) != 0
    }

    #[inline]
    fn set_children_built(&mut self, built: bool) {
        if built {
            self.flags |= EDGE_FLAG_CHILDREN_BUILT;
        } else {
            self.flags &= !EDGE_FLAG_CHILDREN_BUILT;
        }
    }

    #[inline]
    fn saturated(&self) -> bool {
        (self.flags & EDGE_FLAG_SATURATED) != 0
    }

    #[inline]
    fn set_saturated(&mut self, sat: bool) {
        if sat {
            self.flags |= EDGE_FLAG_SATURATED;
        } else {
            self.flags &= !EDGE_FLAG_SATURATED;
        }
    }
}

#[derive(Clone, Copy)]
struct DeepOrbChild {
    prob: f32,
    state: ExpertState,
    horizon_rem: Option<u16>,
    zero_step_streak: u8,
    hs_constraint: JitHsFollowupConstraint,
    visits: u32,
    val: ValuePair,
    /// Initial orb prior `clip(V_as + ΔV(c), 0, 1)` used for empirical surprise `|V_curr - V_prior|`.
    prior_v: f32,
    /// Magnitude `|ΔV(c)|` from Condition-Dueling head (`0.0` when disabled or deterministic).
    abs_dv: f32,
    /// Optional expanded decision node index (`u32::MAX` = unexpanded leaf).
    child_node: u32,
    /// True once its child decision node is saturated (terminal / depth-capped / fully solved).
    saturated: bool,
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
) -> (Vec<AfterstateActionEval>, u64) {
    arena.clear();
    let max_steps = cfg.max_steps.max(1);
    let enable_jit_hs = cfg.enable_jit_hs;

    // 1. Build root decision node with exact 1-ply Afterstate initialization for EVERY legal action
    let root_idx = push_decision_node(
        arena,
        *state,
        cfg.horizon_rem,
        0,
        JitHsFollowupConstraint::None,
        ValuePair::default(),
    );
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
            enable_jit_hs,
            leaf_evals,
        );
        arena.actions.push(DeepActionEdge::new(a, 0.0, 1, vp));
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
            arena,
            root_idx,
            e_idx,
            model,
            static_acc,
            spec,
            ctx,
            max_steps,
            enable_jit_hs,
            leaf_evals,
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
            arena,
            root_idx,
            0,
            model,
            static_acc,
            spec,
            ctx,
            interior_w,
            c_ucb,
            sec_cost,
            max_steps,
            enable_jit_hs,
            leaf_evals,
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
    (out, u64::from(iter))
}

#[inline]
fn push_decision_node(
    arena: &mut DeepArena,
    state: ExpertState,
    horizon_rem: Option<u16>,
    zero_step_streak: u8,
    hs_constraint: JitHsFollowupConstraint,
    val: ValuePair,
) -> usize {
    let idx = arena.decisions.len();
    ensure_cap_bounded(
        &mut arena.decisions,
        1,
        MAX_DEEP_NODES.max(MAX_HYBRID_NODES),
    );
    arena.decisions.push(DeepDecisionNode {
        state,
        horizon_rem,
        zero_step_streak,
        hs_constraint,
        visits: 1,
        val,
        edge_start: 0,
        edge_len: 0,
        expanded: false,
        saturated: false,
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
    enable_jit_hs: bool,
    leaf_evals: &mut u64,
) {
    if arena.actions[edge_idx].children_built() {
        return;
    }
    if arena.orbs.len().saturating_add(HYBRID_ORB_HEADROOM) > MAX_HYBRID_ORBS {
        arena.actions[edge_idx].orb_start = 0;
        arena.actions[edge_idx].orb_len = 0;
        arena.actions[edge_idx].set_children_built(true);
        arena.actions[edge_idx].set_saturated(true);
        return;
    }
    ensure_cap_bounded(&mut arena.orbs, HYBRID_ORB_HEADROOM, MAX_HYBRID_ORBS);
    let state = arena.decisions[node_idx].state;
    let horizon_rem = arena.decisions[node_idx].horizon_rem;
    let zero_step_streak = arena.decisions[node_idx].zero_step_streak;
    let action = arena.actions[edge_idx].action;
    let orb_start = arena.orbs.len() as u32;

    if is_zero_step_free_action(action) {
        let next_hs_constraint = if enable_jit_hs && action == ExpertAction::HeartAndSoul {
            JitHsFollowupConstraint::after_expanding_heart_and_soul(&state)
        } else {
            Some(JitHsFollowupConstraint::None)
        };
        if zero_step_streak < MAX_ZERO_STEP_STREAK
            && let Some(hs_c) = next_hs_constraint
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
                    hs_constraint: hs_c,
                    visits: 0,
                    val: ValuePair {
                        v_craft: init_val.v_craft,
                        seconds: (init_val.seconds - arena.actions[edge_idx].dt()).max(0.0),
                    },
                    prior_v: init_val.v_craft,
                    abs_dv: 0.0,
                    child_node: u32::MAX,
                    saturated: false,
                });
            }
        } else {
            arena.actions[edge_idx].terminal_prob = 1.0;
            arena.actions[edge_idx].terminal_v_sum = 0.0;
            arena.actions[edge_idx].terminal_s_sum = BROKEN_TERMINAL_PENALTY_SECONDS;
        }
        arena.actions[edge_idx].orb_start = orb_start;
        arena.actions[edge_idx].orb_len = (arena.orbs.len() as u32 - orb_start) as u16;
        arena.actions[edge_idx].set_children_built(true);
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
                        hs_constraint: JitHsFollowupConstraint::None,
                        visits: 0,
                        val: prior_vp,
                        prior_v: prior_vp.v_craft,
                        abs_dv: 0.0,
                        child_node: u32::MAX,
                        saturated: false,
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
    arena.actions[edge_idx].set_children_built(true);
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
    let dt = e.dt();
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
    enable_jit_hs: bool,
    leaf_evals: &mut u64,
) -> ValuePair {
    let state = arena.decisions[node_idx].state;
    let horizon_rem = arena.decisions[node_idx].horizon_rem;
    let zero_step_streak = arena.decisions[node_idx].zero_step_streak;
    let hs_constraint = arena.decisions[node_idx].hs_constraint;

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
    let n = filter_legal_actions_with_hs_constraint_into(
        &state,
        spec,
        ctx,
        horizon_rem,
        false,
        hs_constraint,
        enable_jit_hs,
        &mut actions,
    );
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
            enable_jit_hs,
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
        arena.actions.push(DeepActionEdge::new(a, 0.0, 1, vp));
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
    enable_jit_hs: bool,
    leaf_evals: &mut u64,
) -> ValuePair {
    if !arena.decisions[node_idx].expanded {
        return expand_interior_decision_node(
            arena,
            node_idx,
            model,
            static_acc,
            spec,
            ctx,
            interior_w,
            sec_cost,
            max_steps,
            enable_jit_hs,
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
    for (offset, e) in arena.actions[edge_start..edge_start + edge_len]
        .iter()
        .enumerate()
    {
        let e_idx = edge_start + offset;
        let bonus = c_ucb * (parent_ln / (e.visits as f32 + 1.0)).sqrt();
        let ucb = e.val.score(sec_cost) + bonus;
        if ucb > best_ucb {
            best_ucb = ucb;
            best_e = e_idx;
        }
    }

    // 2. Ensure orb children exist for selected action edge
    if !arena.actions[best_e].children_built() {
        build_action_orb_children(
            arena,
            node_idx,
            best_e,
            model,
            static_acc,
            spec,
            ctx,
            max_steps,
            enable_jit_hs,
            leaf_evals,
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
    for (offset, o) in arena.orbs[orb_start..orb_start + orb_len]
        .iter()
        .enumerate()
    {
        let o_idx = orb_start + offset;
        let prio = o.prob / (o.visits as f32 + 1.0);
        if prio > best_prio {
            best_prio = prio;
            chosen_orb = o_idx;
        }
    }

    // 4. Descend into or materialize child decision node (0-step actions do not increment depth!)
    let next_depth = if arena.actions[best_e].is_zero_step() {
        depth
    } else {
        depth + 1
    };
    let child_vp = if arena.orbs[chosen_orb].child_node == u32::MAX {
        if arena.decisions.len() < MAX_DEEP_NODES {
            let o_st = arena.orbs[chosen_orb].state;
            let o_h = arena.orbs[chosen_orb].horizon_rem;
            let o_z = arena.orbs[chosen_orb].zero_step_streak;
            let o_hc = arena.orbs[chosen_orb].hs_constraint;
            let o_val = arena.orbs[chosen_orb].val;
            let child_id = push_decision_node(arena, o_st, o_h, o_z, o_hc, o_val);
            arena.orbs[chosen_orb].child_node = child_id as u32;
            expand_interior_decision_node(
                arena,
                child_id,
                model,
                static_acc,
                spec,
                ctx,
                interior_w,
                sec_cost,
                max_steps,
                enable_jit_hs,
                leaf_evals,
            )
        } else {
            let o_st = arena.orbs[chosen_orb].state;
            let o_h = arena.orbs[chosen_orb].horizon_rem;
            let o_z = arena.orbs[chosen_orb].zero_step_streak;
            let o_hc = arena.orbs[chosen_orb].hs_constraint;
            let (_, vp) = eval_state_1ply_best_inner(
                model,
                static_acc,
                &o_st,
                spec,
                ctx,
                sec_cost,
                o_h,
                o_z,
                max_steps,
                o_hc,
                enable_jit_hs,
                leaf_evals,
            );
            vp
        }
    } else {
        let child_id = arena.orbs[chosen_orb].child_node as usize;
        deep_drill(
            arena,
            child_id,
            next_depth,
            model,
            static_acc,
            spec,
            ctx,
            interior_w,
            c_ucb,
            sec_cost,
            max_steps,
            enable_jit_hs,
            leaf_evals,
        )
    };

    // 5. Exact probability-weighted backup at chance edge, and Best-First max backup at decision node
    arena.orbs[chosen_orb].visits = arena.orbs[chosen_orb].visits.saturating_add(1);
    arena.orbs[chosen_orb].val = child_vp;
    arena.actions[best_e].visits = arena.actions[best_e].visits.saturating_add(1);
    recompute_action_edge_val(arena, best_e);

    let mut best_node_vp = arena.actions[edge_start].val;
    let mut best_node_score = best_node_vp.score(sec_cost);
    for edge in &arena.actions[edge_start + 1..edge_start + edge_len] {
        let vp = edge.val;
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

// ============================================================================
// Engine 3: Route 4 Hybrid MCTS (Pre-state PiTiny PUCT + Lazy Afterstate V_as)
// ============================================================================

#[inline]
fn refresh_decision_saturation(arena: &mut DeepArena, node_idx: usize) -> bool {
    let edge_start = arena.decisions[node_idx].edge_start as usize;
    let edge_len = usize::from(arena.decisions[node_idx].edge_len);
    let all_sat = arena.actions[edge_start..edge_start + edge_len]
        .iter()
        .all(|e| e.saturated());
    arena.decisions[node_idx].saturated = all_sat;
    all_sat
}

#[inline]
fn fnv1a_mix(mut h: u64, v: u64) -> u64 {
    h ^= v;
    h.wrapping_mul(0x0000_0100_0000_01B3)
}

/// Craft + model + condition fingerprint guarding cross-step HybridMcts tree reuse and ATM bank.
fn compute_hybrid_spec_fp(
    spec: &ExpertRecipeSpec,
    v_ctx: &AfterstateStaticContext,
    v_model_ptr: usize,
    pi_model_ptr: usize,
    enable_jit_hs: bool,
) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    h = fnv1a_mix(h, u64::from(spec.recipe_level));
    h = fnv1a_mix(h, u64::from(spec.max_progress));
    h = fnv1a_mix(h, u64::from(spec.max_quality));
    h = fnv1a_mix(h, u64::from(spec.max_durability));
    h = fnv1a_mix(h, u64::from(spec.base_progress));
    h = fnv1a_mix(h, u64::from(spec.base_quality));
    h = fnv1a_mix(h, u64::from(spec.max_cp));
    h = fnv1a_mix(h, u64::from(spec.job_level));
    h = fnv1a_mix(h, u64::from(spec.recipe_job_level));
    let flags = u64::from(spec.manipulation_unlocked)
        | (u64::from(spec.specialist) << 1)
        | (u64::from(spec.splendorous_good_bonus) << 2)
        | (u64::from(spec.is_expert) << 3)
        | (u64::from(spec.is_collectable) << 4)
        | (u64::from(enable_jit_hs) << 5)
        | (u64::from(spec.stellar_steady_hand_charges) << 8)
        | (u64::from(spec.material_miracle_charges) << 16);
    h = fnv1a_mix(h, flags);
    for &t in &v_ctx.quality_tiers {
        h = fnv1a_mix(h, u64::from(t));
    }
    for &w in &v_ctx.utility_weights.as_array() {
        h = fnv1a_mix(h, u64::from(w.to_bits()));
    }
    h = fnv1a_mix(h, u64::from(spec.conditions.source_flag.unwrap_or(0)));
    for &(c, p) in &spec.conditions.entries {
        h = fnv1a_mix(h, ((c as u64) << 32) | u64::from(p.to_bits()));
    }
    h = fnv1a_mix(h, v_model_ptr as u64);
    h = fnv1a_mix(h, pi_model_ptr as u64);
    if h == 0 { 1 } else { h }
}

/// 2-hop Root Advancement lookup (`< 2 us`): scans previous root's materialized orb children
/// (plus 1 extra hop through zero-step free actions) to locate the exact realized child subtree.
fn find_reusable_hybrid_root(
    arena: &DeepArena,
    target_state: &ExpertState,
    target_horizon: Option<u16>,
) -> Option<usize> {
    if arena.decisions.is_empty() {
        return None;
    }
    let root = &arena.decisions[0];
    if !root.expanded || root.edge_len == 0 {
        return None;
    }
    let e_start = root.edge_start as usize;
    let e_end = e_start + usize::from(root.edge_len);
    for edge in &arena.actions[e_start..e_end] {
        if !edge.children_built() || edge.orb_len == 0 {
            continue;
        }
        let o_start = edge.orb_start as usize;
        let o_end = o_start + usize::from(edge.orb_len);
        for orb in &arena.orbs[o_start..o_end] {
            if orb.child_node == u32::MAX {
                continue;
            }
            let c_idx = orb.child_node as usize;
            if c_idx >= arena.decisions.len() {
                continue;
            }
            if orb.state == *target_state && orb.horizon_rem == target_horizon {
                let cn = &arena.decisions[c_idx];
                if cn.expanded && cn.edge_len > 0 {
                    return Some(c_idx);
                }
            }
            // Hop 2 across zero-step free action (e.g. FinalAppraisal/HeartAndSoul/QuickInnovation)
            if edge.is_zero_step() {
                let mid = &arena.decisions[c_idx];
                if mid.expanded && mid.edge_len > 0 {
                    let me_s = mid.edge_start as usize;
                    let me_e = me_s + usize::from(mid.edge_len);
                    for m_edge in &arena.actions[me_s..me_e] {
                        if !m_edge.children_built() || m_edge.orb_len == 0 {
                            continue;
                        }
                        let mo_s = m_edge.orb_start as usize;
                        let mo_e = mo_s + usize::from(m_edge.orb_len);
                        for m_orb in &arena.orbs[mo_s..mo_e] {
                            if m_orb.child_node != u32::MAX
                                && m_orb.state == *target_state
                                && m_orb.horizon_rem == target_horizon
                            {
                                let c2 = m_orb.child_node as usize;
                                if c2 < arena.decisions.len() {
                                    let cn2 = &arena.decisions[c2];
                                    if cn2.expanded && cn2.edge_len > 0 {
                                        return Some(c2);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    None
}

/// In-place zero-double-buffer BFS subgraph compaction promoting `old_root` to index `0` and
/// reclaiming all unreachable sibling branches without allocating duplicate `DeepArena` arrays.
/// Temporary index scratch stays under ~350 KiB even at full arena capacity.
fn compact_deep_arena_from_root(arena: &mut DeepArena, old_root: usize) {
    let old_dec_len = arena.decisions.len();
    let mut node_remap = vec![u32::MAX; old_dec_len];
    let mut surv_nodes: Vec<u32> = Vec::with_capacity(512);

    // 1. BFS from `old_root` to collect all reachable unique decision nodes.
    node_remap[old_root] = 0;
    surv_nodes.push(old_root as u32);
    let mut q_head = 0usize;
    while q_head < surv_nodes.len() {
        let old_n = surv_nodes[q_head] as usize;
        q_head += 1;
        let e_start = arena.decisions[old_n].edge_start as usize;
        let e_len = usize::from(arena.decisions[old_n].edge_len);
        for e_off in 0..e_len {
            let edge = &arena.actions[e_start + e_off];
            let o_start = edge.orb_start as usize;
            let o_len = usize::from(edge.orb_len);
            for o_off in 0..o_len {
                let c = arena.orbs[o_start + o_off].child_node;
                if c != u32::MAX {
                    let c_idx = c as usize;
                    if c_idx < old_dec_len && node_remap[c_idx] == u32::MAX {
                        node_remap[c_idx] = 0;
                        surv_nodes.push(c);
                    }
                }
            }
        }
    }

    // 2. Compact `arena.decisions` in-place (ascending old index guarantees `new_idx <= old_idx`),
    //    then swap promoted `old_root` into slot `0`.
    surv_nodes.sort_unstable();
    for (new_idx, &old_idx) in surv_nodes.iter().enumerate() {
        let old_u = old_idx as usize;
        if new_idx != old_u {
            arena.decisions[new_idx] = arena.decisions[old_u];
        }
        node_remap[old_u] = new_idx as u32;
    }
    arena.decisions.truncate(surv_nodes.len());

    let root_pos = node_remap[old_root] as usize;
    if root_pos != 0 {
        let old_at_zero = surv_nodes[0] as usize;
        arena.decisions.swap(0, root_pos);
        node_remap[old_root] = 0;
        node_remap[old_at_zero] = root_pos as u32;
    }

    // 3. Compact `arena.actions` in-place by sorting surviving disjoint slices ascending.
    let mut edge_spans: Vec<(u32, u16, u32)> = Vec::with_capacity(arena.decisions.len());
    for (new_n, node) in arena.decisions.iter_mut().enumerate() {
        if node.edge_len > 0 {
            edge_spans.push((node.edge_start, node.edge_len, new_n as u32));
        } else {
            node.edge_start = 0;
        }
    }
    edge_spans.sort_unstable_by_key(|s| s.0);
    let mut write_e = 0usize;
    for (old_s, len, new_n) in edge_spans {
        let s = old_s as usize;
        let l = usize::from(len);
        debug_assert!(write_e <= s);
        if write_e != s {
            arena.actions.copy_within(s..s + l, write_e);
        }
        arena.decisions[new_n as usize].edge_start = write_e as u32;
        write_e += l;
    }
    arena.actions.truncate(write_e);

    // 4. Compact `arena.orbs` in-place (deduplicating DAG-shared orb spans so shared slices are
    //    moved and remapped strictly once) and remap `child_node` pointers via `node_remap`.
    let mut orb_spans: Vec<(u32, u16, u32)> = Vec::with_capacity(arena.actions.len() / 4);
    for (new_e, edge) in arena.actions.iter_mut().enumerate() {
        if edge.orb_len > 0 {
            orb_spans.push((edge.orb_start, edge.orb_len, new_e as u32));
        } else {
            edge.orb_start = 0;
        }
    }
    orb_spans.sort_unstable_by_key(|s| (s.0, s.1));
    let mut write_o = 0usize;
    let mut prev_old_span: Option<(u32, u16, u32)> = None;
    for (old_s, len, new_e) in orb_spans {
        if let Some((ps, plen, pnew)) = prev_old_span
            && ps == old_s
            && plen == len
        {
            arena.actions[new_e as usize].orb_start = pnew;
            continue;
        }
        let s = old_s as usize;
        let l = usize::from(len);
        debug_assert!(write_o <= s);
        if write_o != s {
            arena.orbs.copy_within(s..s + l, write_o);
        }
        for orb in &mut arena.orbs[write_o..write_o + l] {
            if orb.child_node != u32::MAX {
                let mapped = node_remap[orb.child_node as usize];
                debug_assert_ne!(mapped, u32::MAX);
                orb.child_node = mapped;
            }
        }
        let new_start = write_o as u32;
        arena.actions[new_e as usize].orb_start = new_start;
        prev_old_span = Some((old_s, len, new_start));
        write_o += l;
    }
    arena.orbs.truncate(write_o);
    arena.clear_dag_tt();
}

/// Zero-Debt Proportional ATM budget window (aligned with `solver.rs:6272`).
#[derive(Debug, Clone, Copy)]
struct HybridAtmBudget {
    base_ms: f64,
    max_ms: f64,
    bank_cap_ms: f64,
}

#[inline]
fn compute_hybrid_atm_budget(base_ms: f64, bank_ms: f64) -> HybridAtmBudget {
    let hard_cap_ms = (base_ms * 2.25).max(45.0);
    let bank_cap_ms = (base_ms * 3.0).max(60.0);
    let max_ms = (base_ms + bank_ms.max(0.0)).min(hard_cap_ms);
    HybridAtmBudget {
        base_ms,
        max_ms,
        bank_cap_ms,
    }
}

/// Zero-Debt Proportional Adaptive Time Management (Baier & Winands EARLY-C + CLOSE-N) for HybridMcts:
/// - Strictly checks `sims_done` (NEW simulations this step) and `extra_sum_n = sum_n - edge_len`
///   so root 1-ply init and reused visits cannot trigger premature noise stops.
/// - All early-stop triggers require `top_q_agrees` (best score among `visits >= 8` equals most-visited edge).
/// - Beyond `base_ms`, extends up to `max_ms <= min(hard_cap_ms, base_ms + bank_ms)` only on contested splits.
fn should_hybrid_atm_stop(
    arena: &DeepArena,
    root_idx: usize,
    sec_cost: f32,
    atm: HybridAtmBudget,
    elapsed_ms: f64,
    sims_done: u32,
) -> bool {
    if elapsed_ms >= atm.max_ms {
        return true;
    }
    if sims_done < 48 {
        return false;
    }

    let edge_start = arena.decisions[root_idx].edge_start as usize;
    let edge_len = usize::from(arena.decisions[root_idx].edge_len);
    if edge_len <= 1 {
        return elapsed_ms >= 1.0;
    }

    let mut sum_n = 0u32;
    let mut n1 = 0u32;
    let mut n2 = 0u32;
    let mut idx1 = 0usize;
    let mut q1 = f32::NEG_INFINITY;
    let mut q2 = f32::NEG_INFINITY;
    let mut v1 = 0.0f32;
    let mut v2 = 0.0f32;
    let mut p1 = 0.0f32;
    let mut has_best_q = false;
    let mut best_q_idx = 0usize;
    let mut best_q_val = f32::NEG_INFINITY;

    for offset in 0..edge_len {
        let e = &arena.actions[edge_start + offset];
        let ev = e.visits;
        sum_n = sum_n.saturating_add(ev);
        let obj = if ev > 0 {
            e.val.score(sec_cost)
        } else {
            f32::NEG_INFINITY
        };
        if ev >= 8 && obj > best_q_val {
            has_best_q = true;
            best_q_val = obj;
            best_q_idx = offset;
        }
        if ev > n1 {
            n2 = n1;
            q2 = q1;
            v2 = v1;
            n1 = ev;
            idx1 = offset;
            q1 = obj;
            v1 = e.val.v_craft;
            p1 = e.prior;
        } else if ev > n2 {
            n2 = ev;
            q2 = obj;
            v2 = e.val.v_craft;
        }
    }

    let extra_sum_n = sum_n.saturating_sub(edge_len as u32);
    if extra_sum_n == 0 || n1 == 0 {
        return false;
    }
    let share1 = n1 as f32 / sum_n.max(1) as f32;
    let q_gap = if n2 > 0 { q1 - q2 } else { 1.0 };
    let v_gap = if n2 > 0 { v1 - v2 } else { 1.0 };
    let top_q_agrees = !has_best_q || best_q_idx == idx1 || q1 >= best_q_val - 1e-4;

    if elapsed_ms < atm.base_ms {
        if !top_q_agrees {
            return false;
        }
        // 1) Forced step (high prior + overwhelming visit share)
        if elapsed_ms >= 2.0
            && sims_done >= 64
            && extra_sum_n >= 80
            && p1 >= 0.85
            && share1 >= 0.80
            && q_gap >= 0.0
        {
            return true;
        }
        // 2) Dominant step (EARLY-C)
        if elapsed_ms >= 2.5
            && sims_done >= 160
            && extra_sum_n >= 320
            && n1 >= 3 * n2.max(1)
            && share1 >= 0.72
            && q_gap >= 0.008
            && v_gap >= -0.002
        {
            return true;
        }
        // 3) Certain-win step
        if elapsed_ms >= 3.0
            && sims_done >= 96
            && extra_sum_n >= 160
            && v1 >= 0.988
            && n1 >= 2 * n2.max(1)
            && q_gap >= 0.0
        {
            return true;
        }
        return false;
    }

    // Past base_ms: extend only on contested top-2 forks while bank remains
    if atm.max_ms <= atm.base_ms + 0.5 {
        return true;
    }
    let contested = (n2 as f32 >= 0.30 * n1 as f32) || q_gap.abs() < 0.020 || !top_q_agrees;
    !contested
}

struct HybridMctsSolveResult {
    ranked_full: Vec<(AfterstateActionEval, bool, f32)>,
    sims: u64,
    tree_reused: bool,
    reused_visits: u32,
    dag_tt_probes: u64,
    dag_tt_hits: u64,
}

#[allow(clippy::too_many_arguments)]
fn solve_hybrid_mcts(
    arena: &mut DeepArena,
    cache: &mut HybridTreeCacheHeader,
    spec_fp: u64,
    value_model: &AfterstateNnue,
    policy_model: &PiTiny,
    v_acc: &StaticHiddenAcc,
    pi_ctx: &StaticFeatureContextV2,
    pi_acc: &PiTinyStaticAcc,
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    v_ctx: &AfterstateStaticContext,
    root_actions: &[ExpertAction],
    cfg: &AfterstateSearchConfig,
    sec_cost: f32,
    t0: Instant,
    cancel_flag: Option<&AtomicBool>,
    leaf_evals: &mut u64,
) -> HybridMctsSolveResult {
    let max_steps = cfg.max_steps.max(1);
    let c_puct = cfg.hybrid_c_puct.clamp(0.05, 4.0);
    let fpu_red = cfg.hybrid_fpu_reduction.clamp(0.0, 0.5);
    let root_blend = cfg.hybrid_root_1ply_blend.clamp(0.0, 1.0);
    let max_mix = cfg.hybrid_max_mix.clamp(0.0, 1.0);
    let adaptive_max_mix = cfg.enable_adaptive_max_mix;
    let enable_closeout_cert = cfg.enable_closeout_cert;
    let enable_dag_tt = cfg.enable_dag_tt;
    let enable_cond_duel = cfg.enable_cond_duel;
    let enable_neyman_voi = cfg.enable_neyman_voi;
    let enable_jit_hs = cfg.enable_jit_hs;
    let mut dag_tt_probes = 0u64;
    let mut dag_tt_hits = 0u64;

    if enable_dag_tt {
        arena.ensure_dag_tt();
    }

    // 1. Attempt 2-hop Root Advancement tree reuse + single-pass BFS compaction
    let cache_compatible = cfg.enable_tree_reuse
        && cache.has_tree
        && cache.spec_fp == spec_fp
        && is_same_craft_progression(cache, arena, state, spec)
        && (cache.cached_u_eff - cfg.step_cost_u).abs() <= 0.03
        && cache.cached_max_steps.abs_diff(max_steps) <= 2;

    let mut tree_reused = false;
    let mut reused_visits = 0u32;
    let root_idx: usize = 0;

    let dyn_root = pi_ctx.encode_state_dynamic_sparse(state, cfg.horizon_rem);
    let mut pi_priors = [0.0f32; EXPERT_ACTION_COUNT];
    policy_model.eval_sparse_action_priors(pi_acc, &dyn_root, root_actions, &mut pi_priors);
    let edge_len = root_actions.len();
    let mut root_q_scores = [0.0f32; EXPERT_ACTION_COUNT];
    let mut best_root_score = f32::NEG_INFINITY;
    let mut best_root_vp = ValuePair::default();
    let edge_start: u32;

    if cache_compatible
        && let Some(hit_idx) = find_reusable_hybrid_root(arena, state, cfg.horizon_rem)
    {
        compact_deep_arena_from_root(arena, hit_idx);
        tree_reused = true;
        arena.decisions[0].state = *state;
        arena.decisions[0].horizon_rem = cfg.horizon_rem;
        arena.decisions[0].zero_step_streak = 0;
        arena.decisions[0].hs_constraint = JitHsFollowupConstraint::None;

        // Preserve surviving root edges matching root_actions (root-level ProgressFinishOracle safe mask)
        let old_e_start = arena.decisions[0].edge_start as usize;
        let old_e_len = usize::from(arena.decisions[0].edge_len);
        let old_edges: Vec<DeepActionEdge> =
            arena.actions[old_e_start..old_e_start + old_e_len].to_vec();

        let reuse_in_place = edge_len <= old_e_len;
        if reuse_in_place {
            edge_start = old_e_start as u32;
        } else {
            ensure_cap_bounded(&mut arena.actions, edge_len, MAX_HYBRID_EDGES);
            edge_start = arena.actions.len() as u32;
        }
        let mut total_root_visits = 0u32;
        let mut preserved_edge_visits = 0u32;

        for (i, &a) in root_actions.iter().enumerate() {
            let edge_val = if let Some(existing) = old_edges.iter().find(|e| e.action == a) {
                preserved_edge_visits = preserved_edge_visits.saturating_add(existing.visits);
                *existing
            } else {
                DeepActionEdge::new(a, pi_priors[i], 0, ValuePair::default())
            };
            let e_idx = if reuse_in_place {
                let idx = edge_start as usize + i;
                arena.actions[idx] = edge_val;
                idx
            } else {
                let idx = arena.actions.len();
                arena.actions.push(edge_val);
                idx
            };
            if arena.actions[e_idx].visits == 0 {
                let _ = lazy_eval_hybrid_edge(
                    arena,
                    root_idx,
                    e_idx,
                    true,
                    value_model,
                    policy_model,
                    v_acc,
                    pi_ctx,
                    pi_acc,
                    spec,
                    v_ctx,
                    sec_cost,
                    max_steps,
                    enable_dag_tt,
                    enable_jit_hs,
                    &mut dag_tt_probes,
                    &mut dag_tt_hits,
                    leaf_evals,
                );
            }
            if !arena.actions[e_idx].children_built() {
                materialize_hybrid_orb_children_cached(
                    arena,
                    root_idx,
                    e_idx,
                    value_model,
                    v_acc,
                    spec,
                    v_ctx,
                    max_steps,
                    enable_dag_tt,
                    enable_cond_duel,
                    &mut dag_tt_probes,
                    &mut dag_tt_hits,
                    leaf_evals,
                );
            }
            let vp = arena.actions[e_idx].val;
            let sc = vp.score(sec_cost);
            root_q_scores[i] = sc;
            if sc > best_root_score {
                best_root_score = sc;
                best_root_vp = vp;
            }
            total_root_visits = total_root_visits.saturating_add(arena.actions[e_idx].visits);
        }
        reused_visits = preserved_edge_visits;
        arena.decisions[0].edge_start = edge_start;
        arena.decisions[0].edge_len = edge_len as u16;
        arena.decisions[0].expanded = true;
        arena.decisions[0].visits = total_root_visits.max(edge_len as u32);
    } else {
        // Cold-start root: 1 PiTiny call + exact 1-ply V_as + exact top-level orb expansion
        arena.clear();
        if enable_dag_tt {
            arena.ensure_dag_tt();
        }
        let pushed = push_decision_node(
            arena,
            *state,
            cfg.horizon_rem,
            0,
            JitHsFollowupConstraint::None,
            ValuePair::default(),
        );
        debug_assert_eq!(pushed, 0);

        ensure_cap_bounded(&mut arena.actions, edge_len, MAX_HYBRID_EDGES);
        edge_start = arena.actions.len() as u32;
        for (i, &a) in root_actions.iter().enumerate() {
            let e_idx = arena.actions.len();
            arena.actions.push(DeepActionEdge::new(
                a,
                pi_priors[i],
                0,
                ValuePair::default(),
            ));
            let vp = lazy_eval_hybrid_edge(
                arena,
                root_idx,
                e_idx,
                true,
                value_model,
                policy_model,
                v_acc,
                pi_ctx,
                pi_acc,
                spec,
                v_ctx,
                sec_cost,
                max_steps,
                enable_dag_tt,
                enable_jit_hs,
                &mut dag_tt_probes,
                &mut dag_tt_hits,
                leaf_evals,
            );
            if !arena.actions[e_idx].children_built() {
                materialize_hybrid_orb_children_cached(
                    arena,
                    root_idx,
                    e_idx,
                    value_model,
                    v_acc,
                    spec,
                    v_ctx,
                    max_steps,
                    enable_dag_tt,
                    enable_cond_duel,
                    &mut dag_tt_probes,
                    &mut dag_tt_hits,
                    leaf_evals,
                );
            }
            let sc = vp.score(sec_cost);
            root_q_scores[i] = sc;
            if sc > best_root_score {
                best_root_score = sc;
                best_root_vp = vp;
            }
        }
        arena.decisions[0].edge_start = edge_start;
        arena.decisions[0].edge_len = edge_len as u16;
        arena.decisions[0].expanded = true;
        arena.decisions[0].visits = edge_len as u32;
    }

    // Root prior safeguard: blend PiTiny prior with 1-ply/warm Q softmax + 5% uniform exploration floor
    let uni = 1.0 / edge_len.max(1) as f32;
    let mut q_probs = [uni; EXPERT_ACTION_COUNT];
    if root_blend > 1e-6 && edge_len > 1 {
        let temp = 0.04f32;
        let mut sum_e = 0.0f32;
        for i in 0..edge_len {
            let e = ((root_q_scores[i] - best_root_score) / temp)
                .clamp(-40.0, 0.0)
                .exp();
            q_probs[i] = e;
            sum_e += e;
        }
        let inv_sum = if sum_e > 1e-12 { 1.0 / sum_e } else { uni };
        for p in &mut q_probs[..edge_len] {
            *p *= inv_sum;
        }
    }
    let mut clean_root_priors = [0.0f32; EXPERT_ACTION_COUNT];
    for i in 0..edge_len {
        let blended = if root_blend > 1e-6 {
            (1.0 - root_blend) * pi_priors[i] + root_blend * q_probs[i]
        } else {
            pi_priors[i]
        };
        clean_root_priors[i] =
            (1.0 - HYBRID_PRIOR_UNIFORM_EPS) * blended + HYBRID_PRIOR_UNIFORM_EPS * uni;
    }

    let noise_eps = cfg.hybrid_root_noise_eps.clamp(0.0, 0.5);
    if noise_eps > 1e-6 && edge_len >= 2 {
        // Lightweight deterministic Dirichlet(alpha=0.35) root exploration noise for ExIt 2.0
        // full-search steps; `clean_root_priors` stays untouched for Completed-Q policy pruning.
        let mut rng_s = cfg.hybrid_root_noise_seed ^ spec_fp ^ (u64::from(state.step) << 32);
        if rng_s == 0 {
            rng_s = 0x9E37_79B9_7F4A_7C15;
        }
        let mut next_u = || -> f32 {
            rng_s = rng_s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = rng_s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            ((z >> 40) as f32 / ((1u32 << 24) as f32)).clamp(1e-7, 1.0 - 1e-7)
        };
        let mut dir_buf = [0.0f32; EXPERT_ACTION_COUNT];
        let mut dir_sum = 0.0f32;
        for d in &mut dir_buf[..edge_len] {
            let g = (-next_u().ln()).powf(1.0 / 0.35).max(1e-7);
            *d = g;
            dir_sum += g;
        }
        let inv_dir = if dir_sum > 1e-12 { 1.0 / dir_sum } else { uni };
        for i in 0..edge_len {
            let e_idx = edge_start as usize + i;
            arena.actions[e_idx].prior =
                (1.0 - noise_eps) * clean_root_priors[i] + noise_eps * (dir_buf[i] * inv_dir);
        }
    } else {
        for (i, &p) in clean_root_priors.iter().enumerate().take(edge_len) {
            let e_idx = edge_start as usize + i;
            arena.actions[e_idx].prior = p;
        }
    }

    arena.decisions[0].val = if tree_reused {
        recompute_hybrid_decision_val(arena, 0, max_mix, adaptive_max_mix, sec_cost)
    } else {
        best_root_vp
    };
    refresh_decision_saturation(arena, 0);

    // Update cache header
    cache.spec_fp = spec_fp;
    cache.cached_u_eff = cfg.step_cost_u;
    cache.cached_max_steps = max_steps;
    cache.last_root_step = state.step;
    cache.has_tree = true;

    // 2. Hybrid MCTS PUCT + Lazy-Afterstate drilling loop with Zero-Debt ATM & cancel support
    let use_atm = cfg.enable_adaptive_time && cfg.deep_max_iters.is_none();
    let base_ms = cfg.budget_ms.max(1) as f64;
    let atm = compute_hybrid_atm_budget(base_ms, cache.time_bank_ms);
    let fixed_deadline = t0 + Duration::from_millis(cfg.budget_ms.max(1));

    let max_iters = cfg.deep_max_iters.unwrap_or(u32::MAX);
    let max_attempts = max_iters.saturating_mul(2).max(256);
    let mut iter = 0u32;
    let mut attempts = 0u32;

    while iter < max_iters && attempts < max_attempts {
        if arena.decisions[root_idx].saturated {
            break;
        }
        if (attempts & 15) == 0 {
            if cancel_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
                break;
            }
            if use_atm {
                let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                if should_hybrid_atm_stop(arena, root_idx, sec_cost, atm, elapsed_ms, iter) {
                    break;
                }
            } else if Instant::now() >= fixed_deadline {
                break;
            }
        }
        if arena.decisions.len() >= MAX_HYBRID_NODES
            || arena.actions.len().saturating_add(HYBRID_EDGE_HEADROOM) > MAX_HYBRID_EDGES
            || arena.orbs.len().saturating_add(HYBRID_ORB_HEADROOM) > MAX_HYBRID_ORBS
        {
            break;
        }
        let (_, did_work) = hybrid_drill(
            arena,
            root_idx,
            0,
            value_model,
            policy_model,
            v_acc,
            pi_ctx,
            pi_acc,
            spec,
            v_ctx,
            c_puct,
            fpu_red,
            max_mix,
            adaptive_max_mix,
            enable_closeout_cert,
            enable_dag_tt,
            enable_cond_duel,
            enable_neyman_voi,
            enable_jit_hs,
            sec_cost,
            max_steps,
            &mut dag_tt_probes,
            &mut dag_tt_hits,
            leaf_evals,
        );
        attempts += 1;
        if did_work {
            iter += 1;
        }
    }

    if use_atm {
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        cache.time_bank_ms =
            (cache.time_bank_ms + (atm.base_ms - elapsed_ms)).clamp(0.0, atm.bank_cap_ms);
    }

    // Refresh root edges from any DAG-shared orb child updates before final LCB ranking
    if enable_dag_tt && dag_tt_hits > 0 {
        for i in 0..edge_len {
            let e_idx = edge_start as usize + i;
            if arena.actions[e_idx].children_built() && arena.actions[e_idx].orb_len > 0 {
                recompute_action_edge_val(arena, e_idx);
            }
        }
    }

    let mut out = Vec::with_capacity(edge_len);
    for (i, &clean_p) in clean_root_priors.iter().enumerate().take(edge_len) {
        let e = &arena.actions[edge_start as usize + i];
        out.push((
            AfterstateActionEval {
                action: e.action,
                v_craft: e.val.v_craft,
                seconds: e.val.seconds,
                score: e.val.score(sec_cost),
                depth_reached: if e.children_built() { 2 } else { 1 },
                visits: e.visits,
            },
            e.saturated(),
            clean_p,
        ));
    }
    HybridMctsSolveResult {
        ranked_full: out,
        sims: u64::from(iter),
        tree_reused,
        reused_visits,
        dag_tt_probes,
        dag_tt_hits,
    }
}

/// Expand an interior Decision Node with **strictly 1 `PiTiny` call** (0 `V_as` sweeps!).
#[allow(clippy::too_many_arguments)]
fn expand_hybrid_decision_node(
    arena: &mut DeepArena,
    node_idx: usize,
    policy_model: &PiTiny,
    pi_ctx: &StaticFeatureContextV2,
    pi_acc: &PiTinyStaticAcc,
    spec: &ExpertRecipeSpec,
    v_ctx: &AfterstateStaticContext,
    enable_closeout_cert: bool,
    enable_jit_hs: bool,
    sec_cost: f32,
    max_steps: u16,
) -> bool {
    let state = arena.decisions[node_idx].state;
    let horizon_rem = arena.decisions[node_idx].horizon_rem;
    let zero_step_streak = arena.decisions[node_idx].zero_step_streak;
    let hs_constraint = arena.decisions[node_idx].hs_constraint;

    if state.is_terminal(spec) {
        arena.decisions[node_idx].val = terminal_value_pair(&state, spec, v_ctx);
        arena.decisions[node_idx].expanded = true;
        arena.decisions[node_idx].saturated = true;
        return false;
    }
    if horizon_rem == Some(0) || state.step >= max_steps {
        arena.decisions[node_idx].val = TIMEOUT_TERMINAL_VALUE;
        arena.decisions[node_idx].expanded = true;
        arena.decisions[node_idx].saturated = true;
        return false;
    }

    // Interior tree expansion intentionally avoids calling `ProgressFinishOracle::find_min_step_finish_sequence`
    // (empirically -11% to -17% sims/s overhead in 20ms 1T search); full 1–3 step deterministic
    // Byregot closeout certification runs once per step at the root with zero throughput penalty.
    let _ = (enable_closeout_cert, sec_cost);

    let mut actions = [ExpertAction::BasicSynthesis; EXPERT_ACTION_COUNT];
    let n = filter_legal_actions_with_hs_constraint_into(
        &state,
        spec,
        v_ctx,
        horizon_rem,
        false,
        hs_constraint,
        enable_jit_hs,
        &mut actions,
    );
    if n == 0 {
        arena.decisions[node_idx].val = TIMEOUT_TERMINAL_VALUE;
        arena.decisions[node_idx].expanded = true;
        arena.decisions[node_idx].saturated = true;
        return false;
    }

    let mut valid = [ExpertAction::BasicSynthesis; EXPERT_ACTION_COUNT];
    let mut m = 0usize;
    for &a in &actions[..n] {
        if zero_step_streak >= MAX_ZERO_STEP_STREAK && is_zero_step_free_action(a) {
            continue;
        }
        valid[m] = a;
        m += 1;
    }
    if m == 0 {
        arena.decisions[node_idx].val = TIMEOUT_TERMINAL_VALUE;
        arena.decisions[node_idx].expanded = true;
        arena.decisions[node_idx].saturated = true;
        return false;
    }

    let dyn_sp = pi_ctx.encode_state_dynamic_sparse(&state, horizon_rem);
    let mut priors = [0.0f32; EXPERT_ACTION_COUNT];
    policy_model.eval_sparse_action_priors(pi_acc, &dyn_sp, &valid[..m], &mut priors);

    let mut ranked = [(ExpertAction::BasicSynthesis, 0.0f32); EXPERT_ACTION_COUNT];
    for i in 0..m {
        ranked[i] = (valid[i], priors[i]);
    }
    let keep = if m > MAX_INTERIOR_HYBRID_EDGES {
        ranked[..m].sort_by(|a, b| b.1.total_cmp(&a.1));
        MAX_INTERIOR_HYBRID_EDGES
    } else {
        m
    };
    if arena.actions.len().saturating_add(keep) > MAX_HYBRID_EDGES {
        arena.decisions[node_idx].expanded = true;
        arena.decisions[node_idx].saturated = true;
        return false;
    }
    let p_sum: f32 = ranked[..keep].iter().map(|x| x.1).sum();
    let inv_p_sum = if p_sum > 1e-8 { 1.0 / p_sum } else { 0.0 };
    let uni = 1.0 / keep as f32;

    ensure_cap_bounded(&mut arena.actions, keep, MAX_HYBRID_EDGES);
    let edge_start = arena.actions.len() as u32;
    for &(a, raw_p) in &ranked[..keep] {
        let norm_p = if inv_p_sum > 0.0 {
            raw_p * inv_p_sum
        } else {
            uni
        };
        let p = (1.0 - HYBRID_PRIOR_UNIFORM_EPS) * norm_p + HYBRID_PRIOR_UNIFORM_EPS * uni;
        arena
            .actions
            .push(DeepActionEdge::new(a, p, 0, ValuePair::default()));
    }
    arena.decisions[node_idx].edge_start = edge_start;
    arena.decisions[node_idx].edge_len = keep as u16;
    arena.decisions[node_idx].expanded = true;
    true
}

/// First-visit lazy evaluation of an action edge `(node_idx, edge_idx)`:
/// - Orb-rolling 100% action: **1 `V_as` call** (0 orb children allocated yet);
/// - Orb-rolling gamble action: **at most 2 `V_as` calls** (exact success/failure blend);
/// - Zero-step free action (`FinalAppraisal` / `HeartAndSoul` / `QuickInnovation`): at root uses
///   exact 1-ply `eval_state_1ply_best_inner` (preventing `HeartAndSoul` undervaluation); at
///   interior nodes uses fast 1-action `PiTiny` top-prior + 1 `V_as` probe.
#[allow(clippy::too_many_arguments)]
fn lazy_eval_hybrid_edge(
    arena: &mut DeepArena,
    node_idx: usize,
    edge_idx: usize,
    is_root: bool,
    value_model: &AfterstateNnue,
    policy_model: &PiTiny,
    v_acc: &StaticHiddenAcc,
    pi_ctx: &StaticFeatureContextV2,
    pi_acc: &PiTinyStaticAcc,
    spec: &ExpertRecipeSpec,
    v_ctx: &AfterstateStaticContext,
    sec_cost: f32,
    max_steps: u16,
    enable_dag_tt: bool,
    enable_jit_hs: bool,
    dag_tt_probes: &mut u64,
    dag_tt_hits: &mut u64,
    leaf_evals: &mut u64,
) -> ValuePair {
    let state = arena.decisions[node_idx].state;
    let horizon_rem = arena.decisions[node_idx].horizon_rem;
    let zero_step_streak = arena.decisions[node_idx].zero_step_streak;
    let action = arena.actions[edge_idx].action;
    let dt = arena.actions[edge_idx].dt();

    if is_zero_step_free_action(action) {
        if zero_step_streak >= MAX_ZERO_STEP_STREAK {
            arena.actions[edge_idx].terminal_prob = 1.0;
            arena.actions[edge_idx].terminal_v_sum = 0.0;
            arena.actions[edge_idx].terminal_s_sum = BROKEN_TERMINAL_PENALTY_SECONDS;
            arena.actions[edge_idx].set_children_built(true);
            arena.actions[edge_idx].set_saturated(true);
            arena.actions[edge_idx].visits = 1;
            arena.actions[edge_idx].val = ValuePair {
                v_craft: 0.0,
                seconds: dt + BROKEN_TERMINAL_PENALTY_SECONDS,
            };
            return arena.actions[edge_idx].val;
        }
        let next_hs_constraint = if enable_jit_hs && action == ExpertAction::HeartAndSoul {
            match JitHsFollowupConstraint::after_expanding_heart_and_soul(&state) {
                Some(c) => c,
                None => {
                    arena.actions[edge_idx].terminal_prob = 1.0;
                    arena.actions[edge_idx].terminal_v_sum = 0.0;
                    arena.actions[edge_idx].terminal_s_sum = BROKEN_TERMINAL_PENALTY_SECONDS;
                    arena.actions[edge_idx].set_children_built(true);
                    arena.actions[edge_idx].set_saturated(true);
                    arena.actions[edge_idx].visits = 1;
                    arena.actions[edge_idx].val = ValuePair {
                        v_craft: 0.0,
                        seconds: dt + BROKEN_TERMINAL_PENALTY_SECONDS,
                    };
                    return arena.actions[edge_idx].val;
                }
            }
        } else {
            JitHsFollowupConstraint::None
        };
        let Some(next_st) = apply_zero_step_free_action(&state, spec, action) else {
            arena.actions[edge_idx].terminal_prob = 1.0;
            arena.actions[edge_idx].terminal_v_sum = 0.0;
            arena.actions[edge_idx].terminal_s_sum = BROKEN_TERMINAL_PENALTY_SECONDS;
            arena.actions[edge_idx].set_children_built(true);
            arena.actions[edge_idx].set_saturated(true);
            arena.actions[edge_idx].visits = 1;
            arena.actions[edge_idx].val = ValuePair {
                v_craft: 0.0,
                seconds: dt + BROKEN_TERMINAL_PENALTY_SECONDS,
            };
            return arena.actions[edge_idx].val;
        };
        if next_st.is_terminal(spec) {
            let tv = terminal_value_pair(&next_st, spec, v_ctx);
            arena.actions[edge_idx].terminal_prob = 1.0;
            arena.actions[edge_idx].terminal_v_sum = tv.v_craft;
            arena.actions[edge_idx].terminal_s_sum = tv.seconds;
            arena.actions[edge_idx].set_children_built(true);
            arena.actions[edge_idx].set_saturated(true);
            arena.actions[edge_idx].visits = 1;
            arena.actions[edge_idx].val = ValuePair {
                v_craft: tv.v_craft,
                seconds: dt + tv.seconds,
            };
            return arena.actions[edge_idx].val;
        }
        if next_st.step.saturating_add(1) >= max_steps {
            arena.actions[edge_idx].terminal_prob = 1.0;
            arena.actions[edge_idx].terminal_v_sum = 0.0;
            arena.actions[edge_idx].terminal_s_sum = BROKEN_TERMINAL_PENALTY_SECONDS;
            arena.actions[edge_idx].set_children_built(true);
            arena.actions[edge_idx].set_saturated(true);
            arena.actions[edge_idx].visits = 1;
            arena.actions[edge_idx].val = ValuePair {
                v_craft: 0.0,
                seconds: dt + BROKEN_TERMINAL_PENALTY_SECONDS,
            };
            return arena.actions[edge_idx].val;
        }

        let child_vp = if is_root || next_hs_constraint.is_active() {
            // Exact 1-ply V_as over all allowed follow-ups (at root, or the 1..=4 JIT-HS follow-ups)
            eval_state_1ply_best_inner(
                value_model,
                v_acc,
                &next_st,
                spec,
                v_ctx,
                sec_cost,
                horizon_rem,
                zero_step_streak + 1,
                max_steps,
                next_hs_constraint,
                enable_jit_hs,
                leaf_evals,
            )
            .1
        } else {
            // Fast 1-step PiTiny top-prior probe from the zero-step successor state
            let mut next_actions = [ExpertAction::BasicSynthesis; EXPERT_ACTION_COUNT];
            let nn = filter_legal_actions_with_hs_constraint_into(
                &next_st,
                spec,
                v_ctx,
                horizon_rem,
                false,
                next_hs_constraint,
                enable_jit_hs,
                &mut next_actions,
            );
            let mut non_zero = [ExpertAction::BasicSynthesis; EXPERT_ACTION_COUNT];
            let mut nz_len = 0usize;
            for &a2 in &next_actions[..nn] {
                if !is_zero_step_free_action(a2) {
                    non_zero[nz_len] = a2;
                    nz_len += 1;
                }
            }
            if nz_len > 0 {
                let dyn_sp = pi_ctx.encode_state_dynamic_sparse(&next_st, horizon_rem);
                let mut probs = [0.0f32; EXPERT_ACTION_COUNT];
                policy_model.eval_sparse_action_priors(
                    pi_acc,
                    &dyn_sp,
                    &non_zero[..nz_len],
                    &mut probs,
                );
                let mut best1 = 0usize;
                let mut best2: Option<usize> = None;
                for i in 1..nz_len {
                    if probs[i] > probs[best1] {
                        best2 = Some(best1);
                        best1 = i;
                    } else if best2.is_none_or(|b2| probs[i] > probs[b2]) {
                        best2 = Some(i);
                    }
                }
                let vp1 = eval_action_1ply_inner(
                    value_model,
                    v_acc,
                    &next_st,
                    spec,
                    v_ctx,
                    non_zero[best1],
                    sec_cost,
                    horizon_rem,
                    zero_step_streak + 1,
                    max_steps,
                    enable_jit_hs,
                    leaf_evals,
                );
                if let Some(b2) = best2 {
                    let vp2 = eval_action_1ply_inner(
                        value_model,
                        v_acc,
                        &next_st,
                        spec,
                        v_ctx,
                        non_zero[b2],
                        sec_cost,
                        horizon_rem,
                        zero_step_streak + 1,
                        max_steps,
                        enable_jit_hs,
                        leaf_evals,
                    );
                    if vp2.score(sec_cost) > vp1.score(sec_cost) {
                        vp2
                    } else {
                        vp1
                    }
                } else {
                    vp1
                }
            } else {
                TIMEOUT_TERMINAL_VALUE
            }
        };

        if arena.orbs.len().saturating_add(1) <= MAX_HYBRID_ORBS {
            ensure_cap_bounded(&mut arena.orbs, 1, MAX_HYBRID_ORBS);
            let orb_start = arena.orbs.len() as u32;
            arena.orbs.push(DeepOrbChild {
                prob: 1.0,
                state: next_st,
                horizon_rem,
                zero_step_streak: zero_step_streak + 1,
                hs_constraint: next_hs_constraint,
                visits: 0,
                val: child_vp,
                prior_v: child_vp.v_craft,
                abs_dv: 0.0,
                child_node: u32::MAX,
                saturated: false,
            });
            arena.actions[edge_idx].orb_start = orb_start;
            arena.actions[edge_idx].orb_len = 1;
        } else {
            arena.actions[edge_idx].orb_start = 0;
            arena.actions[edge_idx].orb_len = 0;
            arena.actions[edge_idx].set_saturated(true);
        }
        arena.actions[edge_idx].set_children_built(true);
        arena.actions[edge_idx].visits = 1;
        arena.actions[edge_idx].val = ValuePair {
            v_craft: child_vp.v_craft,
            seconds: dt + child_vp.seconds,
        };
        return arena.actions[edge_idx].val;
    }

    let next_h = dec_horizon(horizon_rem, action);
    let mut branches = [AfterstateBranch::Terminal {
        prob: 0.0,
        succeeded: false,
        state,
    }; 2];
    let n = expand_action_afterstates_into(&state, spec, action, &mut branches);

    // Afterstate-layer DAG transposition probe on single non-terminal deterministic afterstate:
    // reuses already-materialized exact Bellman Chance node with 0 NNUE calls & 0 orb allocs.
    if enable_dag_tt
        && n == 1
        && let AfterstateBranch::NonTerminal {
            prob, afterstate, ..
        } = branches[0]
        && prob >= 1.0 - 1e-6
    {
        let eff_next_step = if action.advances_step() {
            afterstate.state.step
        } else {
            afterstate.state.step.saturating_add(1)
        };
        if next_h != Some(0) && eff_next_step < max_steps {
            *dag_tt_probes = dag_tt_probes.saturating_add(1);
            let tt_key = hash_afterstate_tt_key(&afterstate, next_h, 0);
            if let Some(canon_idx) = arena.probe_dag_tt(&afterstate, next_h, 0, tt_key) {
                *dag_tt_hits = dag_tt_hits.saturating_add(1);
                let canon_start = arena.actions[canon_idx].orb_start;
                let canon_len = arena.actions[canon_idx].orb_len;
                arena.actions[edge_idx].terminal_prob = 0.0;
                arena.actions[edge_idx].terminal_v_sum = 0.0;
                arena.actions[edge_idx].terminal_s_sum = 0.0;
                arena.actions[edge_idx].orb_start = canon_start;
                arena.actions[edge_idx].orb_len = canon_len;
                arena.actions[edge_idx].set_children_built(true);
                arena.actions[edge_idx].visits = 1;
                recompute_action_edge_val(arena, edge_idx);
                let s = canon_start as usize;
                let l = usize::from(canon_len);
                if arena.orbs[s..s + l].iter().all(|o| o.saturated) {
                    arena.actions[edge_idx].set_saturated(true);
                }
                return arena.actions[edge_idx].val;
            }
        }
    }

    let mut term_p = 0.0f32;
    let mut term_v = 0.0f32;
    let mut term_s = 0.0f32;
    let mut ev = 0.0f32;
    let mut es = 0.0f32;
    let mut has_non_terminal = false;

    if n == 0 {
        term_p = 1.0;
        term_s = BROKEN_TERMINAL_PENALTY_SECONDS;
        es = BROKEN_TERMINAL_PENALTY_SECONDS;
    }

    for b in &branches[..n] {
        match b {
            AfterstateBranch::Terminal {
                prob, state: ts, ..
            } => {
                let tv = terminal_value_pair(ts, spec, v_ctx);
                term_p += *prob;
                term_v += prob * tv.v_craft;
                term_s += prob * tv.seconds;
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
                    term_p += *prob;
                    term_s += prob * BROKEN_TERMINAL_PENALTY_SECONDS;
                    es += prob * BROKEN_TERMINAL_PENALTY_SECONDS;
                    continue;
                }
                has_non_terminal = true;
                let av = eval_afterstate_nnue_inner(
                    value_model,
                    v_acc,
                    afterstate,
                    spec,
                    v_ctx,
                    next_h,
                    max_steps,
                    leaf_evals,
                );
                ev += prob * av.v_craft;
                es += prob * av.seconds;
            }
        }
    }

    arena.actions[edge_idx].terminal_prob = term_p;
    arena.actions[edge_idx].terminal_v_sum = term_v;
    arena.actions[edge_idx].terminal_s_sum = term_s;
    if !has_non_terminal {
        arena.actions[edge_idx].set_children_built(true);
        arena.actions[edge_idx].set_saturated(true);
    }
    arena.actions[edge_idx].visits = 1;
    let vp = ValuePair {
        v_craft: ev,
        seconds: dt + es,
    };
    arena.actions[edge_idx].val = vp;
    vp
}

/// Materialize exact `(success/fail) × orb` children on the 2nd visit (or root init) of an
/// orb-rolling edge. Single-non-terminal edges (>95% of edges) reconstruct their exact afterstate
/// `ValuePair` algebraically with 0 NNUE calls; rare 2-non-terminal gamble edges evaluate both
/// branches cleanly without storing 16B `branch_vals` per edge across the entire arena.
#[allow(clippy::too_many_arguments)]
fn materialize_hybrid_orb_children_cached(
    arena: &mut DeepArena,
    node_idx: usize,
    edge_idx: usize,
    value_model: &AfterstateNnue,
    v_acc: &StaticHiddenAcc,
    spec: &ExpertRecipeSpec,
    v_ctx: &AfterstateStaticContext,
    max_steps: u16,
    enable_dag_tt: bool,
    enable_cond_duel: bool,
    dag_tt_probes: &mut u64,
    dag_tt_hits: &mut u64,
    leaf_evals: &mut u64,
) {
    if arena.actions[edge_idx].children_built() {
        return;
    }
    if arena.orbs.len().saturating_add(HYBRID_ORB_HEADROOM) > MAX_HYBRID_ORBS {
        arena.actions[edge_idx].orb_start = 0;
        arena.actions[edge_idx].orb_len = 0;
        arena.actions[edge_idx].set_children_built(true);
        arena.actions[edge_idx].set_saturated(true);
        return;
    }
    let state = arena.decisions[node_idx].state;
    let horizon_rem = arena.decisions[node_idx].horizon_rem;
    let e_copy = arena.actions[edge_idx];
    let action = e_copy.action;
    let dt = e_copy.dt();
    let next_h = dec_horizon(horizon_rem, action);

    let mut branches = [AfterstateBranch::Terminal {
        prob: 0.0,
        succeeded: false,
        state,
    }; 2];
    let n = expand_action_afterstates_into(&state, spec, action, &mut branches);

    // Check DAG TT once more before allocating orb children (in case another path materialized
    // the exact same AfterstateV2 between this edge's 1st and 2nd visit).
    let mut single_afterstate: Option<(AfterstateV2, u64)> = None;
    if enable_dag_tt
        && n == 1
        && e_copy.terminal_prob <= 1e-6
        && let AfterstateBranch::NonTerminal {
            prob, afterstate, ..
        } = branches[0]
        && prob >= 1.0 - 1e-6
    {
        let eff_next_step = if action.advances_step() {
            afterstate.state.step
        } else {
            afterstate.state.step.saturating_add(1)
        };
        if next_h != Some(0) && eff_next_step < max_steps {
            *dag_tt_probes = dag_tt_probes.saturating_add(1);
            let tt_key = hash_afterstate_tt_key(&afterstate, next_h, 0);
            if let Some(canon_idx) = arena.probe_dag_tt(&afterstate, next_h, 0, tt_key) {
                *dag_tt_hits = dag_tt_hits.saturating_add(1);
                let canon_start = arena.actions[canon_idx].orb_start;
                let canon_len = arena.actions[canon_idx].orb_len;
                arena.actions[edge_idx].orb_start = canon_start;
                arena.actions[edge_idx].orb_len = canon_len;
                arena.actions[edge_idx].set_children_built(true);
                recompute_action_edge_val(arena, edge_idx);
                let s = canon_start as usize;
                let l = usize::from(canon_len);
                if arena.orbs[s..s + l].iter().all(|o| o.saturated) {
                    arena.actions[edge_idx].set_saturated(true);
                }
                return;
            }
            single_afterstate = Some((afterstate, tt_key));
        }
    }

    ensure_cap_bounded(&mut arena.orbs, HYBRID_ORB_HEADROOM, MAX_HYBRID_ORBS);
    let orb_start = arena.orbs.len() as u32;

    let mut non_term_count = 0usize;
    for b in &branches[..n] {
        if let AfterstateBranch::NonTerminal { afterstate, .. } = b {
            let eff_next_step = if action.advances_step() {
                afterstate.state.step
            } else {
                afterstate.state.step.saturating_add(1)
            };
            if next_h != Some(0) && eff_next_step < max_steps {
                non_term_count += 1;
            }
        }
    }

    for b in &branches[..n] {
        if let AfterstateBranch::NonTerminal {
            prob, afterstate, ..
        } = b
        {
            let eff_next_step = if action.advances_step() {
                afterstate.state.step
            } else {
                afterstate.state.step.saturating_add(1)
            };
            if next_h == Some(0) || eff_next_step >= max_steps {
                continue;
            }
            let mut orb_buf = [(CraftCondition::Normal, 0.0f32); 11];
            let orb_len = afterstate.write_orb_distribution(spec, &mut orb_buf);

            let (prior_vp, centered_dv) =
                if enable_cond_duel && value_model.has_condition_dueling && orb_len >= 2 {
                    let dyn_f = encode_afterstate_dynamic_versioned(
                        value_model.feature_version,
                        afterstate,
                        spec,
                        v_ctx,
                        next_h,
                        max_steps,
                    );
                    let out_d = value_model.eval_sparse_with_dueling(v_acc, &dyn_f);
                    *leaf_evals = leaf_evals.saturating_add(1);
                    let mut orb_probs = [0.0f32; NNUE_COND_DUEL_DIM];
                    for &(cond, c_prob) in &orb_buf[..orb_len] {
                        orb_probs[condition_index_v2(cond)] += c_prob.max(0.0);
                    }
                    let dv = center_condition_dueling(&out_d.d_raw, &orb_probs);
                    (
                        ValuePair {
                            v_craft: out_d.value.v_craft,
                            seconds: out_d.value.seconds,
                        },
                        dv,
                    )
                } else {
                    let vp = if non_term_count <= 1 {
                        let denom = (1.0 - e_copy.terminal_prob).max(1e-6);
                        ValuePair {
                            v_craft: ((e_copy.val.v_craft - e_copy.terminal_v_sum) / denom)
                                .clamp(0.0, 1.0),
                            seconds: ((e_copy.val.seconds - dt - e_copy.terminal_s_sum) / denom)
                                .max(0.0),
                        }
                    } else {
                        eval_afterstate_nnue_inner(
                            value_model,
                            v_acc,
                            afterstate,
                            spec,
                            v_ctx,
                            next_h,
                            max_steps,
                            leaf_evals,
                        )
                    };
                    (vp, [0.0; NNUE_COND_DUEL_DIM])
                };

            for &(cond, c_prob) in &orb_buf[..orb_len] {
                let p = prob * c_prob;
                if p <= 1e-6 {
                    continue;
                }
                let dv = centered_dv[condition_index_v2(cond)];
                let init_v = (prior_vp.v_craft + dv).clamp(0.0, 1.0);
                arena.orbs.push(DeepOrbChild {
                    prob: p,
                    state: afterstate.reveal_condition(cond),
                    horizon_rem: next_h,
                    zero_step_streak: 0,
                    hs_constraint: JitHsFollowupConstraint::None,
                    visits: 0,
                    val: ValuePair {
                        v_craft: init_v,
                        seconds: prior_vp.seconds,
                    },
                    prior_v: init_v,
                    abs_dv: dv.abs().min(0.5),
                    child_node: u32::MAX,
                    saturated: false,
                });
            }
        }
    }
    let orb_len = (arena.orbs.len() as u32 - orb_start) as u16;
    arena.actions[edge_idx].orb_start = orb_start;
    arena.actions[edge_idx].orb_len = orb_len;
    arena.actions[edge_idx].set_children_built(true);
    if orb_len == 0 {
        arena.actions[edge_idx].set_saturated(true);
    } else if let Some((as_v2, tt_key)) = single_afterstate {
        arena.insert_dag_tt(&as_v2, tt_key, edge_idx);
    }
}

/// Compute effective decision-node max-mix weight:
/// - Adaptive (`enable_adaptive_max_mix == true`): `0.25 + 0.70 * N / (N + 16.0)`, damping
///   low-visit maximization bias while approaching pure Bellman optimality at high visits;
/// - Fixed (`enable_adaptive_max_mix == false`): constant `fixed_max_mix`.
#[inline]
fn effective_hybrid_max_mix(sum_visits: f32, fixed_max_mix: f32, adaptive: bool) -> f32 {
    if adaptive {
        0.25 + 0.70 * (sum_visits / (sum_visits + 16.0))
    } else {
        fixed_max_mix
    }
}

/// Update decision node value using controlled blend of visit-weighted mean `(1 - w)` and
/// best visited edge `w` (visit-adaptive or fixed `max_mix`).
#[inline]
fn recompute_hybrid_decision_val(
    arena: &mut DeepArena,
    node_idx: usize,
    max_mix: f32,
    adaptive_max_mix: bool,
    sec_cost: f32,
) -> ValuePair {
    let edge_start = arena.decisions[node_idx].edge_start as usize;
    let edge_len = usize::from(arena.decisions[node_idx].edge_len);
    let mut sum_w = 0.0f32;
    let mut sum_v = 0.0f32;
    let mut sum_s = 0.0f32;
    let mut best_vp = arena.decisions[node_idx].val;
    let mut best_sc = f32::NEG_INFINITY;

    for e in &arena.actions[edge_start..edge_start + edge_len] {
        if e.visits == 0 {
            continue;
        }
        let w = e.visits as f32;
        sum_w += w;
        sum_v += w * e.val.v_craft;
        sum_s += w * e.val.seconds;
        let sc = e.val.score(sec_cost);
        if sc > best_sc {
            best_sc = sc;
            best_vp = e.val;
        }
    }

    let vp = if sum_w > 0.0 {
        let eff_mix = effective_hybrid_max_mix(sum_w, max_mix, adaptive_max_mix);
        let inv_w = 1.0 / sum_w;
        let mean_v = sum_v * inv_w;
        let mean_s = sum_s * inv_w;
        ValuePair {
            v_craft: (1.0 - eff_mix) * mean_v + eff_mix * best_vp.v_craft,
            seconds: (1.0 - eff_mix) * mean_s + eff_mix * best_vp.seconds,
        }
    } else {
        best_vp
    };
    arena.decisions[node_idx].val = vp;
    vp
}

/// One Route 4 Hybrid MCTS simulation iteration from `node_idx`.
/// Returns `(backed_up_value, did_real_work)` so saturated/terminal branches never empty-spin
/// visits or starve unsaturated sibling lines.
#[allow(clippy::too_many_arguments)]
fn hybrid_drill(
    arena: &mut DeepArena,
    node_idx: usize,
    depth: u8,
    value_model: &AfterstateNnue,
    policy_model: &PiTiny,
    v_acc: &StaticHiddenAcc,
    pi_ctx: &StaticFeatureContextV2,
    pi_acc: &PiTinyStaticAcc,
    spec: &ExpertRecipeSpec,
    v_ctx: &AfterstateStaticContext,
    c_puct: f32,
    fpu_red: f32,
    max_mix: f32,
    adaptive_max_mix: bool,
    enable_closeout_cert: bool,
    enable_dag_tt: bool,
    enable_cond_duel: bool,
    enable_neyman_voi: bool,
    enable_jit_hs: bool,
    sec_cost: f32,
    max_steps: u16,
    dag_tt_probes: &mut u64,
    dag_tt_hits: &mut u64,
    leaf_evals: &mut u64,
) -> (ValuePair, bool) {
    if arena.decisions[node_idx].saturated {
        return (arena.decisions[node_idx].val, false);
    }

    if !arena.decisions[node_idx].expanded
        && !expand_hybrid_decision_node(
            arena,
            node_idx,
            policy_model,
            pi_ctx,
            pi_acc,
            spec,
            v_ctx,
            enable_closeout_cert,
            enable_jit_hs,
            sec_cost,
            max_steps,
        )
    {
        // Just evaluated a terminal/timeout/certified-closeout leaf for the first time (now marked saturated).
        return (arena.decisions[node_idx].val, true);
    }

    let edge_start = arena.decisions[node_idx].edge_start as usize;
    let edge_len = usize::from(arena.decisions[node_idx].edge_len);
    if edge_len == 0 || depth >= MAX_HYBRID_DEPTH {
        arena.decisions[node_idx].saturated = true;
        return (arena.decisions[node_idx].val, false);
    }

    // 1. Select unsaturated action edge via PUCT + FPU using PiTiny priors
    let parent_score = arena.decisions[node_idx].val.score(sec_cost);
    let fpu_score = parent_score - fpu_red;
    let sqrt_n = (arena.decisions[node_idx].visits.max(1) as f32).sqrt();

    let mut best_e: Option<usize> = None;
    let mut best_puct = f32::NEG_INFINITY;
    for (offset, e) in arena.actions[edge_start..edge_start + edge_len]
        .iter()
        .enumerate()
    {
        let e_idx = edge_start + offset;
        if e.saturated() {
            continue;
        }
        let q = if e.visits > 0 {
            e.val.score(sec_cost)
        } else {
            fpu_score
        };
        let u = c_puct * e.prior * sqrt_n / (1.0 + e.visits as f32);
        let score = q + u;
        if score > best_puct {
            best_puct = score;
            best_e = Some(e_idx);
        }
    }
    let Some(best_e) = best_e else {
        arena.decisions[node_idx].saturated = true;
        return (arena.decisions[node_idx].val, false);
    };

    // 2. First visit to this edge: lazy Afterstate V_as evaluation (1-2 leaves, 0 orb allocs)
    if arena.actions[best_e].visits == 0 {
        let _edge_vp = lazy_eval_hybrid_edge(
            arena,
            node_idx,
            best_e,
            false,
            value_model,
            policy_model,
            v_acc,
            pi_ctx,
            pi_acc,
            spec,
            v_ctx,
            sec_cost,
            max_steps,
            enable_dag_tt,
            enable_jit_hs,
            dag_tt_probes,
            dag_tt_hits,
            leaf_evals,
        );
        arena.decisions[node_idx].visits = arena.decisions[node_idx].visits.saturating_add(1);
        let vp =
            recompute_hybrid_decision_val(arena, node_idx, max_mix, adaptive_max_mix, sec_cost);
        refresh_decision_saturation(arena, node_idx);
        return (vp, true);
    }

    // 3. Subsequent visits (visits >= 1): materialize cached orb children if not yet built
    if !arena.actions[best_e].children_built() {
        materialize_hybrid_orb_children_cached(
            arena,
            node_idx,
            best_e,
            value_model,
            v_acc,
            spec,
            v_ctx,
            max_steps,
            enable_dag_tt,
            enable_cond_duel,
            dag_tt_probes,
            dag_tt_hits,
            leaf_evals,
        );
    }
    let orb_start = arena.actions[best_e].orb_start as usize;
    let orb_len = usize::from(arena.actions[best_e].orb_len);
    if orb_len == 0 {
        arena.actions[best_e].set_saturated(true);
        refresh_decision_saturation(arena, node_idx);
        return (arena.decisions[node_idx].val, false);
    }

    // 4. Deterministic Neyman VoI orb child selection strictly over unsaturated orb children:
    //    prio_i = p_i * (sigma_0 + alpha * |ΔV_i| + beta * |V_curr - V_prior|) / (1 + N_i)
    //    (or pure p_i / (1 + N_i) when `enable_neyman_voi == false`).
    let mut chosen_orb: Option<usize> = None;
    let mut best_prio = f32::NEG_INFINITY;
    for (offset, o) in arena.orbs[orb_start..orb_start + orb_len]
        .iter()
        .enumerate()
    {
        let o_idx = orb_start + offset;
        if o.saturated {
            continue;
        }
        let prio = if enable_neyman_voi {
            let voi_scale = HYBRID_VOI_SIGMA0
                + HYBRID_VOI_ALPHA * o.abs_dv
                + HYBRID_VOI_BETA * (o.val.v_craft - o.prior_v).abs();
            o.prob * voi_scale / (o.visits as f32 + 1.0)
        } else {
            o.prob / (o.visits as f32 + 1.0)
        };
        if prio > best_prio {
            best_prio = prio;
            chosen_orb = Some(o_idx);
        }
    }
    let Some(chosen_orb) = chosen_orb else {
        arena.actions[best_e].set_saturated(true);
        refresh_decision_saturation(arena, node_idx);
        return (arena.decisions[node_idx].val, false);
    };

    // 5. Descend into child Decision Node (0-step free actions do NOT increment depth!)
    let next_depth = if arena.actions[best_e].is_zero_step() {
        depth
    } else {
        depth + 1
    };

    let (child_vp, child_did_work, child_saturated) =
        if arena.orbs[chosen_orb].child_node == u32::MAX {
            let o_st = arena.orbs[chosen_orb].state;
            let o_h = arena.orbs[chosen_orb].horizon_rem;
            let o_z = arena.orbs[chosen_orb].zero_step_streak;
            let o_hc = arena.orbs[chosen_orb].hs_constraint;
            let o_val = arena.orbs[chosen_orb].val;
            if next_depth >= MAX_HYBRID_DEPTH {
                // Reached max search depth: keep cached V_as expectation and mark orb saturated
                (o_val, false, true)
            } else if arena.decisions.len() < MAX_HYBRID_NODES
                && arena.actions.len().saturating_add(HYBRID_EDGE_HEADROOM) <= MAX_HYBRID_EDGES
                && arena.orbs.len().saturating_add(HYBRID_ORB_HEADROOM) <= MAX_HYBRID_ORBS
            {
                let child_id = push_decision_node(arena, o_st, o_h, o_z, o_hc, o_val);
                arena.orbs[chosen_orb].child_node = child_id as u32;
                let (vp, worked) = hybrid_drill(
                    arena,
                    child_id,
                    next_depth,
                    value_model,
                    policy_model,
                    v_acc,
                    pi_ctx,
                    pi_acc,
                    spec,
                    v_ctx,
                    c_puct,
                    fpu_red,
                    max_mix,
                    adaptive_max_mix,
                    enable_closeout_cert,
                    enable_dag_tt,
                    enable_cond_duel,
                    enable_neyman_voi,
                    enable_jit_hs,
                    sec_cost,
                    max_steps,
                    dag_tt_probes,
                    dag_tt_hits,
                    leaf_evals,
                );
                (vp, worked, arena.decisions[child_id].saturated)
            } else {
                (o_val, false, true)
            }
        } else {
            let child_id = arena.orbs[chosen_orb].child_node as usize;
            let (vp, worked) = hybrid_drill(
                arena,
                child_id,
                next_depth,
                value_model,
                policy_model,
                v_acc,
                pi_ctx,
                pi_acc,
                spec,
                v_ctx,
                c_puct,
                fpu_red,
                max_mix,
                adaptive_max_mix,
                enable_closeout_cert,
                enable_dag_tt,
                enable_cond_duel,
                enable_neyman_voi,
                enable_jit_hs,
                sec_cost,
                max_steps,
                dag_tt_probes,
                dag_tt_hits,
                leaf_evals,
            );
            (vp, worked, arena.decisions[child_id].saturated)
        };

    // 6. Exact probability-weighted expectation backup at Chance Edge + saturation propagation
    arena.orbs[chosen_orb].val = child_vp;
    arena.orbs[chosen_orb].saturated = child_saturated;
    if child_did_work {
        arena.orbs[chosen_orb].visits = arena.orbs[chosen_orb].visits.saturating_add(1);
        arena.actions[best_e].visits = arena.actions[best_e].visits.saturating_add(1);
        arena.decisions[node_idx].visits = arena.decisions[node_idx].visits.saturating_add(1);
    }

    let edge_all_sat = arena.orbs[orb_start..orb_start + orb_len]
        .iter()
        .all(|o| o.saturated);
    if edge_all_sat {
        arena.actions[best_e].set_saturated(true);
    }

    recompute_action_edge_val(arena, best_e);
    let node_vp =
        recompute_hybrid_decision_val(arena, node_idx, max_mix, adaptive_max_mix, sec_cost);
    refresh_decision_saturation(arena, node_idx);
    (node_vp, child_did_work)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::features_v2_afterstate::AfterstateFeatureVersion;
    use crate::nnue_v2::{AfterstateActivation, NNUE_H2_DIM_V21};
    use craft_sim::{CrafterProfile, damaged_waterway_component_preset};

    #[test]
    fn hybrid_tree_reuse_advances_realized_orb_subtree_and_resets_on_new_craft() {
        let v_model = AfterstateNnue::new_random_with_config(
            AfterstateFeatureVersion::V2_1,
            NNUE_H2_DIM_V21,
            AfterstateActivation::LeakyRelu,
            1234,
        );
        let pi_model = PiTiny::new_random(5678);
        let spec = damaged_waterway_component_preset(&CrafterProfile::default());
        let tiers = spec.effective_quality_tiers();
        let weights = spec.effective_utility_weights();
        let v_ctx = AfterstateStaticContext::new(&spec, tiers, weights, 0.5, false);
        let v_acc = v_model.prepare_static(&v_ctx);
        let pi_ctx = StaticFeatureContextV2::new(&spec, tiers, weights, 0.5, false);
        let pi_acc = pi_model.prepare_static(&pi_ctx);

        let mut solver = AfterstateSolver::new(AfterstateSearchConfig {
            mode: AfterstateSearchMode::HybridMcts,
            budget_ms: 2_000,
            deep_max_iters: Some(128),
            enable_tree_reuse: true,
            enable_adaptive_time: false,
            step_cost_u: 0.5,
            ..AfterstateSearchConfig::default()
        });

        let st1 = ExpertState::initial(&spec);
        let out1 = solver.solve_hybrid(
            &v_model, &pi_model, &st1, &spec, &v_ctx, &v_acc, &pi_ctx, &pi_acc,
        );
        assert!(!out1.tree_reused);
        assert_eq!(out1.reused_visits, 0);

        let next_st = if is_zero_step_free_action(out1.action) {
            apply_zero_step_free_action(&st1, &spec, out1.action).expect("zero step")
        } else {
            ExpertSim::apply_step(&st1, &spec, out1.action, true, CraftCondition::Normal)
                .expect("step 1")
                .next_state
        };
        let out2 = solver.solve_hybrid(
            &v_model, &pi_model, &next_st, &spec, &v_ctx, &v_acc, &pi_ctx, &pi_acc,
        );
        assert!(
            out2.tree_reused,
            "expected root advancement hit on realized orb child of chosen action {:?}",
            out1.action
        );
        assert!(
            out2.reused_visits > 0,
            "promoted subtree should carry warm visits"
        );
        assert!(
            solver.deep_arena.decisions.len() < MAX_HYBRID_NODES,
            "compacted arena must stay bounded"
        );
        assert_eq!(std::mem::size_of::<DeepActionEdge>(), 36);
        assert!(
            solver.deep_arena.decisions.capacity() <= MAX_DEEP_NODES.max(MAX_HYBRID_NODES)
                && solver.deep_arena.actions.capacity() <= MAX_HYBRID_EDGES
                && solver.deep_arena.orbs.capacity() <= MAX_HYBRID_ORBS,
            "in-place compaction and bounded growth must never overshoot arena caps"
        );

        let out_new = solver.solve_hybrid(
            &v_model, &pi_model, &st1, &spec, &v_ctx, &v_acc, &pi_ctx, &pi_acc,
        );
        assert!(!out_new.tree_reused);
        assert_eq!(out_new.reused_visits, 0);
    }

    #[test]
    fn hybrid_zero_debt_atm_triggers_early_stop_and_blocks_high_q_third_candidate() {
        let spec = damaged_waterway_component_preset(&CrafterProfile::default());
        let st = ExpertState::initial(&spec);

        let build_root_arena = |edges: Vec<DeepActionEdge>| -> DeepArena {
            let mut arena = DeepArena::default();
            let sum_v: u32 = edges.iter().map(|e| e.visits).sum();
            let len = edges.len() as u16;
            arena.actions = edges;
            arena.decisions.push(DeepDecisionNode {
                state: st,
                horizon_rem: None,
                zero_step_streak: 0,
                hs_constraint: JitHsFollowupConstraint::None,
                visits: sum_v,
                val: ValuePair {
                    v_craft: 0.85,
                    seconds: 30.0,
                },
                edge_start: 0,
                edge_len: len,
                expanded: true,
                saturated: false,
            });
            arena
        };

        let make_edge = |action: ExpertAction, prior: f32, visits: u32, v: f32| {
            let mut e = DeepActionEdge::new(
                action,
                prior,
                visits,
                ValuePair {
                    v_craft: v,
                    seconds: 30.0,
                },
            );
            e.set_children_built(true);
            e
        };

        let arena_forced = build_root_arena(vec![
            make_edge(ExpertAction::MuscleMemory, 0.90, 120, 0.85),
            make_edge(ExpertAction::Reflect, 0.10, 12, 0.80),
        ]);
        let atm = compute_hybrid_atm_budget(20.0, 0.0);
        assert!((atm.max_ms - 20.0).abs() < 1e-9);
        assert!(should_hybrid_atm_stop(&arena_forced, 0, 0.0, atm, 3.0, 90));
        assert!(!should_hybrid_atm_stop(&arena_forced, 0, 0.0, atm, 3.0, 50));

        let arena_third_q = build_root_arena(vec![
            make_edge(ExpertAction::MuscleMemory, 0.55, 320, 0.85),
            make_edge(ExpertAction::Reflect, 0.25, 40, 0.80),
            make_edge(ExpertAction::BasicSynthesis, 0.20, 16, 0.90),
        ]);
        assert!(!should_hybrid_atm_stop(
            &arena_third_q,
            0,
            0.0,
            atm,
            5.0,
            220
        ));

        let arena_dom = build_root_arena(vec![
            make_edge(ExpertAction::MuscleMemory, 0.55, 320, 0.85),
            make_edge(ExpertAction::Reflect, 0.25, 40, 0.80),
            make_edge(ExpertAction::BasicSynthesis, 0.20, 16, 0.78),
        ]);
        assert!(should_hybrid_atm_stop(&arena_dom, 0, 0.0, atm, 5.0, 220));

        let atm_banked = compute_hybrid_atm_budget(20.0, 25.0);
        assert!((atm_banked.max_ms - 45.0).abs() < 1e-9);
        let arena_contested = build_root_arena(vec![
            make_edge(ExpertAction::MuscleMemory, 0.50, 200, 0.82),
            make_edge(ExpertAction::Reflect, 0.50, 160, 0.815),
        ]);
        assert!(!should_hybrid_atm_stop(
            &arena_contested,
            0,
            0.0,
            atm_banked,
            25.0,
            250
        ));
        assert!(should_hybrid_atm_stop(
            &arena_dom, 0, 0.0, atm_banked, 25.0, 250
        ));
    }

    #[test]
    fn deterministic_byregot_closeout_certifies_valid_1_to_3_step_kills_and_never_false_triggers() {
        let mut spec = damaged_waterway_component_preset(&CrafterProfile::default());
        spec.target_quality = Some(spec.max_quality);
        spec.quality_tiers = [spec.max_quality, spec.max_quality, spec.max_quality];
        spec.utility_weights = UtilityWeights::hard_threshold();
        let tiers = spec.effective_quality_tiers();
        let weights = spec.effective_utility_weights();
        let ctx = AfterstateStaticContext::new(&spec, tiers, weights, 0.35, false);

        let mut base = ExpertState::initial(&spec);
        base.step = 20;
        base.progress = spec.max_progress.saturating_sub(spec.base_progress);
        base.durability = 30;
        base.cp = 180;
        base.buffs.inner_quiet = 10;
        base.condition = CraftCondition::Normal;

        // 1. 1-step direct `[Byregot]` under Normal
        let byr_norm = ExpertSim::quality_gain(&base, &spec, ExpertAction::ByregotsBlessing);
        let mut st_1step = base;
        st_1step.quality = spec.max_quality.saturating_sub(byr_norm);
        let cert1 =
            check_deterministic_byregot_closeout(&st_1step, &spec, &ctx, None, 85, 0.0, true)
                .expect("1-step Byregot closeout must certify");
        assert_eq!(cert1.first_action, ExpertAction::ByregotsBlessing);
        assert_eq!(cert1.seq_len, 1);
        assert!((cert1.utility - 1.0).abs() < 1e-5);
        // Interior fast 1-step check also certifies `[Byregot]`
        assert!(
            check_deterministic_byregot_closeout(&st_1step, &spec, &ctx, None, 85, 0.0, false)
                .is_some()
        );

        // 2. 1-step `[Byregot]` under Good/Excellent when Normal alone falls short
        let mut st_good = base;
        st_good.condition = CraftCondition::Good;
        let byr_good = ExpertSim::quality_gain(&st_good, &spec, ExpertAction::ByregotsBlessing);
        assert!(byr_good > byr_norm);
        st_good.quality = spec.max_quality.saturating_sub(byr_good);
        let cert_good =
            check_deterministic_byregot_closeout(&st_good, &spec, &ctx, None, 85, 0.0, true)
                .expect("Good-orb immediate Byregot must certify");
        assert_eq!(cert_good.first_action, ExpertAction::ByregotsBlessing);
        assert_eq!(cert_good.seq_len, 1);

        // 3. 2-step `[GreatStrides, Byregot]` and 3-step `[Innovation, GreatStrides, Byregot]`
        let mut st_gs = base;
        st_gs.quality = spec.max_quality.saturating_sub(byr_norm + byr_norm / 2);
        let cert_gs =
            check_deterministic_byregot_closeout(&st_gs, &spec, &ctx, None, 85, 0.0, true)
                .expect("2-step [GS, Byregot] or [Inno, Byregot] must certify");
        assert_eq!(cert_gs.seq_len, 2);
        assert!(
            cert_gs.first_action == ExpertAction::GreatStrides
                || cert_gs.first_action == ExpertAction::Innovation
        );

        let mut st_3step = base;
        st_3step.quality = spec.max_quality.saturating_sub(byr_norm * 2 + byr_norm / 4);
        let cert_3 =
            check_deterministic_byregot_closeout(&st_3step, &spec, &ctx, None, 85, 0.0, true)
                .expect("3-step [Inno, GS, Byregot] must certify on 11-state expert");
        assert_eq!(cert_3.first_action, ExpertAction::Innovation);
        assert_eq!(cert_3.seq_len, 3);

        // 4. Negative safety boundaries: must NEVER false-trigger!
        // 4a. Quality gap too large even for Inno + GS + Byregot
        let mut st_short_q = base;
        st_short_q.quality = 0;
        assert!(
            check_deterministic_byregot_closeout(&st_short_q, &spec, &ctx, None, 85, 0.0, true)
                .is_none()
        );

        // 4b. Insufficient durability to survive Byregot + Progress finish
        let mut st_low_dur = st_1step;
        st_low_dur.durability = 10;
        st_low_dur.cp = 24;
        assert!(
            check_deterministic_byregot_closeout(&st_low_dur, &spec, &ctx, None, 85, 0.0, true)
                .is_none()
        );

        // 4c. Insufficient CP for Byregot
        let mut st_low_cp = st_1step;
        st_low_cp.cp = 18;
        assert!(
            check_deterministic_byregot_closeout(&st_low_cp, &spec, &ctx, None, 85, 0.0, true)
                .is_none()
        );

        // 4d. Excellent on step 0 MUST NOT approve 2-step [GS, Byregot] (next turn is forced Poor 0.5x!)
        let mut st_exc_trap = st_gs;
        st_exc_trap.condition = CraftCondition::Excellent;
        // Make quality just out of reach of immediate Excellent Byregot? No, Excellent is 4x (> 2x),
        // so immediate `[Byregot]` wins at seq_len == 1; verify it never picks GS!
        let cert_exc =
            check_deterministic_byregot_closeout(&st_exc_trap, &spec, &ctx, None, 85, 0.0, true)
                .expect("Excellent immediate Byregot wins");
        assert_eq!(cert_exc.first_action, ExpertAction::ByregotsBlessing);
        assert_eq!(cert_exc.seq_len, 1);

        // 4e. Tight horizon cap (`horizon_rem = Some(1)`) cannot fit Byregot + Progress finish
        assert!(
            check_deterministic_byregot_closeout(&st_1step, &spec, &ctx, Some(1), 85, 0.0, true)
                .is_none()
        );
    }

    #[test]
    fn adaptive_max_mix_formula_and_afterstate_dag_tt_exact_sharing_and_compaction() {
        assert_eq!(std::mem::size_of::<AfterstateTtSlot>(), 16);
        assert_eq!(
            AFTERSTATE_TT_SLOTS * std::mem::size_of::<AfterstateTtSlot>(),
            512 * 1024
        );

        // 1. Adaptive max_mix(N) = 0.25 + 0.70 * N / (N + 16.0)
        let w2 = effective_hybrid_max_mix(2.0, 0.80, true);
        let w16 = effective_hybrid_max_mix(16.0, 0.80, true);
        let w64 = effective_hybrid_max_mix(64.0, 0.80, true);
        let w200 = effective_hybrid_max_mix(200.0, 0.80, true);
        assert!((w2 - (0.25 + 0.70 * 2.0 / 18.0)).abs() < 1e-6);
        assert!((w16 - 0.60).abs() < 1e-6);
        assert!(w2 < w16 && w16 < w64 && w64 < w200 && w200 < 0.95);
        assert!((effective_hybrid_max_mix(2.0, 0.80, false) - 0.80).abs() < 1e-6);

        // 2. Exact Afterstate DAG TT sharing & zero GHI aliasing across horizon_rem / step
        let spec = damaged_waterway_component_preset(&CrafterProfile::default());
        let st = ExpertState::initial(&spec);
        let mut b1 = [AfterstateBranch::Terminal {
            prob: 0.0,
            succeeded: false,
            state: st,
        }; 2];
        let n1 = expand_action_afterstates_into(&st, &spec, ExpertAction::Veneration, &mut b1);
        assert_eq!(n1, 1);
        let AfterstateBranch::NonTerminal {
            afterstate: as_v2, ..
        } = b1[0]
        else {
            panic!("expected non-terminal afterstate");
        };

        let mut arena = DeepArena::default();
        arena.ensure_dag_tt();
        arena.decisions.push(DeepDecisionNode {
            state: st,
            horizon_rem: Some(20),
            zero_step_streak: 0,
            hs_constraint: JitHsFollowupConstraint::None,
            visits: 4,
            val: ValuePair {
                v_craft: 0.75,
                seconds: 25.0,
            },
            edge_start: 0,
            edge_len: 2,
            expanded: true,
            saturated: false,
        });
        let child_node_id = push_decision_node(
            &mut arena,
            as_v2.reveal_condition(CraftCondition::Normal),
            Some(19),
            0,
            JitHsFollowupConstraint::None,
            ValuePair {
                v_craft: 0.82,
                seconds: 22.0,
            },
        );
        arena.orbs.push(DeepOrbChild {
            prob: 1.0,
            state: as_v2.reveal_condition(CraftCondition::Normal),
            horizon_rem: Some(19),
            zero_step_streak: 0,
            hs_constraint: JitHsFollowupConstraint::None,
            visits: 3,
            val: ValuePair {
                v_craft: 0.82,
                seconds: 22.0,
            },
            prior_v: 0.82,
            abs_dv: 0.0,
            child_node: child_node_id as u32,
            saturated: false,
        });
        let mut e0 = DeepActionEdge::new(
            ExpertAction::Veneration,
            0.5,
            3,
            ValuePair {
                v_craft: 0.82,
                seconds: 24.0,
            },
        );
        e0.orb_start = 0;
        e0.orb_len = 1;
        e0.set_children_built(true);
        // Second edge intentionally shares the exact same orb span [0..1)
        let e1 = e0;
        arena.actions.push(e0);
        arena.actions.push(e1);

        let key_exact = hash_afterstate_tt_key(&as_v2, Some(19), 0);
        arena.insert_dag_tt(&as_v2, key_exact, 0);
        assert_eq!(arena.probe_dag_tt(&as_v2, Some(19), 0, key_exact), Some(0));
        // Different horizon_rem MUST NOT alias (anti-GHI)
        let key_diff_h = hash_afterstate_tt_key(&as_v2, Some(18), 0);
        assert_eq!(arena.probe_dag_tt(&as_v2, Some(18), 0, key_diff_h), None);
        // Different zero_step_streak MUST NOT alias (anti-GHI)
        let key_diff_z = hash_afterstate_tt_key(&as_v2, Some(19), 1);
        assert_eq!(arena.probe_dag_tt(&as_v2, Some(19), 1, key_diff_z), None);

        // In-place compaction with DAG-shared orb spans must deduplicate cleanly without panic
        compact_deep_arena_from_root(&mut arena, 0);
        assert_eq!(arena.decisions.len(), 2);
        assert_eq!(arena.actions.len(), 2);
        assert_eq!(arena.orbs.len(), 1);
        assert_eq!(arena.actions[0].orb_start, arena.actions[1].orb_start);
        assert_eq!(arena.orbs[0].child_node, 1);
        // O(1) generation clear invalidated old TT slots after compaction
        assert_eq!(arena.probe_dag_tt(&as_v2, Some(19), 0, key_exact), None);
    }

    #[test]
    fn condition_dueling_orb_init_and_neyman_voi_prioritizes_high_advantage_orbs() {
        let mut v_model = AfterstateNnue::new_random_with_config(
            AfterstateFeatureVersion::V2_1,
            NNUE_H2_DIM_V21,
            AfterstateActivation::LeakyRelu,
            6060,
        );
        // Set a strong positive advantage on Good (1) and negative on Normal (0)
        v_model.b_dv[condition_index_v2(CraftCondition::Good)] = 0.25;
        v_model.b_dv[condition_index_v2(CraftCondition::Normal)] = -0.05;
        let pi_model = PiTiny::new_random(6061);

        let spec = damaged_waterway_component_preset(&CrafterProfile::default());
        let v_ctx = AfterstateStaticContext::new(
            &spec,
            spec.effective_quality_tiers(),
            spec.effective_utility_weights(),
            0.5,
            false,
        );
        let v_acc = v_model.prepare_static(&v_ctx);
        let pi_ctx = StaticFeatureContextV2::from_spec(&spec, 0.5, false);
        let pi_acc = pi_model.prepare_static(&pi_ctx);

        let st = ExpertState::initial(&spec);
        let mut arena = DeepArena::default();
        let root_id = push_decision_node(
            &mut arena,
            st,
            None,
            0,
            JitHsFollowupConstraint::None,
            ValuePair::default(),
        );
        let e_idx = arena.actions.len();
        arena.actions.push(DeepActionEdge::new(
            ExpertAction::MuscleMemory,
            1.0,
            0,
            ValuePair::default(),
        ));
        let mut probes = 0u64;
        let mut hits = 0u64;
        let mut leaves = 0u64;
        let _ = lazy_eval_hybrid_edge(
            &mut arena,
            root_id,
            e_idx,
            true,
            &v_model,
            &pi_model,
            &v_acc,
            &pi_ctx,
            &pi_acc,
            &spec,
            &v_ctx,
            0.002,
            85,
            false,
            true,
            &mut probes,
            &mut hits,
            &mut leaves,
        );
        materialize_hybrid_orb_children_cached(
            &mut arena,
            root_id,
            e_idx,
            &v_model,
            &v_acc,
            &spec,
            &v_ctx,
            85,
            false,
            true,
            &mut probes,
            &mut hits,
            &mut leaves,
        );
        let o_start = arena.actions[e_idx].orb_start as usize;
        let o_len = usize::from(arena.actions[e_idx].orb_len);
        assert!(o_len >= 2);
        let orbs = &arena.orbs[o_start..o_start + o_len];
        let good_orb = orbs
            .iter()
            .find(|o| o.state.condition == CraftCondition::Good)
            .expect("Good orb present");
        let normal_orb = orbs
            .iter()
            .find(|o| o.state.condition == CraftCondition::Normal)
            .expect("Normal orb present");
        assert!(
            good_orb.val.v_craft > normal_orb.val.v_craft,
            "Condition-Dueling must initialize Good orb higher than Normal: {} vs {}",
            good_orb.val.v_craft,
            normal_orb.val.v_craft
        );
        assert!(good_orb.abs_dv > 0.10);
        assert_eq!(good_orb.prior_v, good_orb.val.v_craft);
        // Verify Neyman VoI boosts Good orb priority relative to pure probability p_i
        let good_ratio = (HYBRID_VOI_SIGMA0 + HYBRID_VOI_ALPHA * good_orb.abs_dv)
            / (HYBRID_VOI_SIGMA0 + HYBRID_VOI_ALPHA * normal_orb.abs_dv);
        assert!(good_ratio > 1.5);

        // Verify defaults keep Condition-Dueling and Neyman VoI disabled and `enable_cond_duel=false`
        // reconstructs uniform zero-offset orb priors with 0 extra leaf evals.
        let def_cfg = AfterstateSearchConfig::default();
        assert!(!def_cfg.enable_cond_duel);
        assert!(!def_cfg.enable_neyman_voi);

        let mut arena_off = DeepArena::default();
        let r_off = push_decision_node(
            &mut arena_off,
            st,
            None,
            0,
            JitHsFollowupConstraint::None,
            ValuePair::default(),
        );
        let e_off = arena_off.actions.len();
        arena_off.actions.push(DeepActionEdge::new(
            ExpertAction::MuscleMemory,
            1.0,
            0,
            ValuePair::default(),
        ));
        let mut leaves_off = 0u64;
        let _ = lazy_eval_hybrid_edge(
            &mut arena_off,
            r_off,
            e_off,
            true,
            &v_model,
            &pi_model,
            &v_acc,
            &pi_ctx,
            &pi_acc,
            &spec,
            &v_ctx,
            0.002,
            85,
            false,
            true,
            &mut probes,
            &mut hits,
            &mut leaves_off,
        );
        let before_mat = leaves_off;
        materialize_hybrid_orb_children_cached(
            &mut arena_off,
            r_off,
            e_off,
            &v_model,
            &v_acc,
            &spec,
            &v_ctx,
            85,
            false,
            false,
            &mut probes,
            &mut hits,
            &mut leaves_off,
        );
        assert_eq!(
            leaves_off, before_mat,
            "enable_cond_duel=false must use zero-NNUE algebraic reconstruction"
        );
        let os = arena_off.actions[e_off].orb_start as usize;
        let ol = usize::from(arena_off.actions[e_off].orb_len);
        assert!(ol >= 2);
        let orbs_off = &arena_off.orbs[os..os + ol];
        let g_off = orbs_off
            .iter()
            .find(|o| o.state.condition == CraftCondition::Good)
            .expect("Good orb present");
        let n_off = orbs_off
            .iter()
            .find(|o| o.state.condition == CraftCondition::Normal)
            .expect("Normal orb present");
        assert!((g_off.val.v_craft - n_off.val.v_craft).abs() < 1e-6);
        assert_eq!(g_off.abs_dv, 0.0);
    }

    #[test]
    fn jit_hs_pruning_constraints_and_toggle_work_in_hybrid_mcts() {
        let mut spec = damaged_waterway_component_preset(&CrafterProfile {
            heart_and_soul: true,
            quick_innovation: true,
            ..CrafterProfile::default()
        });
        spec.material_miracle_charges = 0;
        let mut st = ExpertState::initial(&spec);

        // Normal orb without MaterialMiracle: HS allows only the 3 immediate consumers
        st.condition = CraftCondition::Normal;
        assert!(!is_dominated_rl_action_with_jit_hs(
            &st,
            &spec,
            ExpertAction::HeartAndSoul,
            true
        ));
        let c_norm = JitHsFollowupConstraint::after_expanding_heart_and_soul(&st)
            .expect("normal orb allows consumers");
        assert_eq!(c_norm, JitHsFollowupConstraint::ConsumersOnly);
        assert!(c_norm.allows(ExpertAction::PreciseTouch));
        assert!(c_norm.allows(ExpertAction::IntensiveSynthesis));
        assert!(c_norm.allows(ExpertAction::TricksOfTheTrade));
        assert!(!c_norm.allows(ExpertAction::Reflect));
        assert!(!c_norm.allows(ExpertAction::MaterialMiracle));

        // Good / Excellent orb without MaterialMiracle: HS is strictly dominated when enabled,
        // and allowed when disabled (legacy v0.2.1 mode)
        st.condition = CraftCondition::Good;
        assert!(is_dominated_rl_action_with_jit_hs(
            &st,
            &spec,
            ExpertAction::HeartAndSoul,
            true
        ));
        assert!(!is_dominated_rl_action_with_jit_hs(
            &st,
            &spec,
            ExpertAction::HeartAndSoul,
            false
        ));
        assert!(JitHsFollowupConstraint::after_expanding_heart_and_soul(&st).is_none());

        // With MaterialMiracle charges before 45s timer starts: Good allows MaterialMiracleOnly
        st.material_miracle_charges = 1;
        st.material_miracle_left = 0;
        assert!(!is_dominated_rl_action_with_jit_hs(
            &st,
            &spec,
            ExpertAction::HeartAndSoul,
            true
        ));
        assert_eq!(
            JitHsFollowupConstraint::after_expanding_heart_and_soul(&st),
            Some(JitHsFollowupConstraint::MaterialMiracleOnly)
        );
        st.condition = CraftCondition::Normal;
        assert_eq!(
            JitHsFollowupConstraint::after_expanding_heart_and_soul(&st),
            Some(JitHsFollowupConstraint::ConsumersOrMaterialMiracle)
        );

        // Verify HybridMcts HS child node receives ConsumersOnly under enable_jit_hs=true
        // and expands Reflect under enable_jit_hs=false
        let v_model = AfterstateNnue::new_random_with_config(
            AfterstateFeatureVersion::V2_1,
            NNUE_H2_DIM_V21,
            AfterstateActivation::LeakyRelu,
            7777,
        );
        let pi_model = PiTiny::new_random(8888);
        let v_ctx = AfterstateStaticContext::from_spec(&spec, 0.5, false);
        let v_acc = v_model.prepare_static(&v_ctx);
        let pi_ctx = StaticFeatureContextV2::from_spec(&spec, 0.5, false);
        let pi_acc = pi_model.prepare_static(&pi_ctx);
        let st_init = ExpertState::initial(&spec);

        for enable_jit in [true, false] {
            let mut arena = DeepArena::default();
            let root_id = push_decision_node(
                &mut arena,
                st_init,
                None,
                0,
                JitHsFollowupConstraint::None,
                ValuePair::default(),
            );
            let e_idx = arena.actions.len();
            arena.actions.push(DeepActionEdge::new(
                ExpertAction::HeartAndSoul,
                1.0,
                0,
                ValuePair::default(),
            ));
            let mut probes = 0u64;
            let mut hits = 0u64;
            let mut leaves = 0u64;
            let _ = lazy_eval_hybrid_edge(
                &mut arena,
                root_id,
                e_idx,
                true,
                &v_model,
                &pi_model,
                &v_acc,
                &pi_ctx,
                &pi_acc,
                &spec,
                &v_ctx,
                0.002,
                160,
                false,
                enable_jit,
                &mut probes,
                &mut hits,
                &mut leaves,
            );
            let o_idx = arena.actions[e_idx].orb_start as usize;
            let expected_c = if enable_jit {
                JitHsFollowupConstraint::ConsumersOnly
            } else {
                JitHsFollowupConstraint::None
            };
            let orb = arena.orbs[o_idx];
            assert_eq!(orb.hs_constraint, expected_c);
            let child_id = push_decision_node(
                &mut arena,
                orb.state,
                orb.horizon_rem,
                orb.zero_step_streak,
                orb.hs_constraint,
                orb.val,
            );
            assert!(expand_hybrid_decision_node(
                &mut arena, child_id, &pi_model, &pi_ctx, &pi_acc, &spec, &v_ctx, true, enable_jit,
                0.002, 160,
            ));
            let ce_s = arena.decisions[child_id].edge_start as usize;
            let ce_l = usize::from(arena.decisions[child_id].edge_len);
            let child_acts: Vec<ExpertAction> = arena.actions[ce_s..ce_s + ce_l]
                .iter()
                .map(|e| e.action)
                .collect();
            if enable_jit {
                assert!(
                    child_acts
                        .iter()
                        .all(|&a| is_heart_and_soul_consumer_action(a)),
                    "JIT-HS child must only contain consumers, got {:?}",
                    child_acts
                );
            } else {
                assert!(
                    child_acts.contains(&ExpertAction::Reflect)
                        || child_acts.contains(&ExpertAction::MuscleMemory),
                    "legacy enable_jit_hs=false must allow non-consumer followups, got {:?}",
                    child_acts
                );
            }
        }
    }

    #[test]
    fn root_with_heart_and_soul_already_active_expands_all_legal_actions_cold_and_reused() {
        let v_model = AfterstateNnue::new_random_with_config(
            AfterstateFeatureVersion::V2_1,
            NNUE_H2_DIM_V21,
            AfterstateActivation::LeakyRelu,
            7201,
        );
        let pi_model = PiTiny::new_random(7202);
        let mut spec = damaged_waterway_component_preset(&CrafterProfile::default());
        spec.specialist = true;
        let tiers = spec.effective_quality_tiers();
        let weights = spec.effective_utility_weights();
        let v_ctx = AfterstateStaticContext::new(&spec, tiers, weights, 0.5, false);
        let v_acc = v_model.prepare_static(&v_ctx);
        let pi_ctx = StaticFeatureContextV2::new(&spec, tiers, weights, 0.5, false);
        let pi_acc = pi_model.prepare_static(&pi_ctx);

        let st1 = ExpertState::initial(&spec);
        let st_hs_active =
            apply_zero_step_free_action(&st1, &spec, ExpertAction::HeartAndSoul).expect("HS legal");
        assert!(st_hs_active.buffs.heart_and_soul_active);

        // 1. Cold-start with heart_and_soul_active == true must expand ALL legal actions (not only 3 consumers)
        let mut solver = AfterstateSolver::new(AfterstateSearchConfig {
            mode: AfterstateSearchMode::HybridMcts,
            budget_ms: 2_000,
            deep_max_iters: Some(128),
            enable_tree_reuse: true,
            enable_adaptive_time: false,
            step_cost_u: 0.5,
            ..AfterstateSearchConfig::default()
        });
        let (out_cold, stats_cold) = solver.solve_hybrid_with_root_stats(
            &v_model,
            &pi_model,
            &st_hs_active,
            &spec,
            &v_ctx,
            &v_acc,
            &pi_ctx,
            &pi_acc,
        );
        assert!(out_cold.v_craft.is_finite() && out_cold.seconds.is_finite());
        assert!(
            stats_cold.iter().any(|s| s.action == ExpertAction::Reflect)
                && stats_cold
                    .iter()
                    .any(|s| s.action == ExpertAction::Manipulation)
                && stats_cold
                    .iter()
                    .any(|s| s.action == ExpertAction::PreciseTouch),
            "cold-start root with HS_active=1 must expand all legal actions"
        );

        // 2. Tree-reuse promotion from a JIT HS edge must reset root hs_constraint to None and expand all legal actions
        solver.reset_search_cache();
        let _ = solver.solve_hybrid(
            &v_model, &pi_model, &st1, &spec, &v_ctx, &v_acc, &pi_ctx, &pi_acc,
        );
        let (out_reused, stats_reused) = solver.solve_hybrid_with_root_stats(
            &v_model,
            &pi_model,
            &st_hs_active,
            &spec,
            &v_ctx,
            &v_acc,
            &pi_ctx,
            &pi_acc,
        );
        assert!(out_reused.v_craft.is_finite() && out_reused.seconds.is_finite());
        assert_eq!(
            solver.deep_arena.decisions[0].hs_constraint,
            JitHsFollowupConstraint::None
        );
        assert!(
            stats_reused
                .iter()
                .any(|s| s.action == ExpertAction::Reflect)
                && stats_reused
                    .iter()
                    .any(|s| s.action == ExpertAction::Manipulation),
            "reused root with HS_active=1 must never remain stuck on 3 JIT consumer actions"
        );
    }

    #[test]
    fn step1_zero_step_tree_reuse_hits_and_fresh_craft_restart_never_reuses() {
        let v_model = AfterstateNnue::new_random_with_config(
            AfterstateFeatureVersion::V2_1,
            NNUE_H2_DIM_V21,
            AfterstateActivation::LeakyRelu,
            7401,
        );
        let pi_model = PiTiny::new_random(7402);
        let mut spec = damaged_waterway_component_preset(&CrafterProfile::default());
        spec.specialist = true;
        let tiers = spec.effective_quality_tiers();
        let weights = spec.effective_utility_weights();
        let v_ctx = AfterstateStaticContext::new(&spec, tiers, weights, 0.5, false);
        let v_acc = v_model.prepare_static(&v_ctx);
        let pi_ctx = StaticFeatureContextV2::new(&spec, tiers, weights, 0.5, false);
        let pi_acc = pi_model.prepare_static(&pi_ctx);

        let mut solver = AfterstateSolver::new(AfterstateSearchConfig {
            mode: AfterstateSearchMode::HybridMcts,
            budget_ms: 2_000,
            deep_max_iters: Some(256),
            enable_tree_reuse: true,
            enable_adaptive_time: false,
            step_cost_u: 0.5,
            ..AfterstateSearchConfig::default()
        });

        let st1 = ExpertState::initial(&spec);
        assert!(is_fresh_craft_start(&st1, &spec));

        // 1. Solve step 1 and ensure QuickInnovation subtree gets expanded
        let out1 = solver.solve_hybrid(
            &v_model, &pi_model, &st1, &spec, &v_ctx, &v_acc, &pi_ctx, &pi_acc,
        );
        assert!(!out1.tree_reused);
        // Ensure QuickInnovation orb child has an expanded decision node for deterministic hit testing
        let r_start = solver.deep_arena.decisions[0].edge_start as usize;
        let r_end = r_start + usize::from(solver.deep_arena.decisions[0].edge_len);
        let qi_e = (r_start..r_end)
            .find(|&i| solver.deep_arena.actions[i].action == ExpertAction::QuickInnovation)
            .expect("QI root edge");
        let qi_orb = solver.deep_arena.actions[qi_e].orb_start as usize;
        if solver.deep_arena.orbs[qi_orb].child_node == u32::MAX {
            let o = solver.deep_arena.orbs[qi_orb];
            let cid = push_decision_node(
                &mut solver.deep_arena,
                o.state,
                o.horizon_rem,
                o.zero_step_streak,
                o.hs_constraint,
                o.val,
            );
            solver.deep_arena.orbs[qi_orb].child_node = cid as u32;
            expand_hybrid_decision_node(
                &mut solver.deep_arena,
                cid,
                &pi_model,
                &pi_ctx,
                &pi_acc,
                &spec,
                &v_ctx,
                false,
                true,
                0.002,
                160,
            );
            let ce = solver.deep_arena.decisions[cid].edge_start as usize;
            solver.deep_arena.actions[ce].visits = 5;
        }

        // 2. Execute 0-step QuickInnovation (still step == 1!) -> MUST reuse tree!
        let st_qi = apply_zero_step_free_action(&st1, &spec, ExpertAction::QuickInnovation)
            .expect("QI legal on step 1");
        assert_eq!(st_qi.step, 1);
        assert!(!is_fresh_craft_start(&st_qi, &spec));
        solver.set_time_bank_ms(12.0);
        let out_qi = solver.solve_hybrid(
            &v_model, &pi_model, &st_qi, &spec, &v_ctx, &v_acc, &pi_ctx, &pi_acc,
        );
        assert!(
            out_qi.tree_reused,
            "step-1 continuation after 0-step QuickInnovation must reuse search tree"
        );
        assert!(out_qi.reused_visits > 0);
        assert!((solver.time_bank_ms() - 12.0).abs() < 1e-6);

        // 3. Restart a brand-new craft back at fresh st1 -> MUST NOT reuse tree & MUST clear ATM bank!
        let out_restart = solver.solve_hybrid(
            &v_model, &pi_model, &st1, &spec, &v_ctx, &v_acc, &pi_ctx, &pi_acc,
        );
        assert!(
            !out_restart.tree_reused,
            "fresh new craft at step 1 must NEVER reuse previous craft's tree"
        );
        assert_eq!(out_restart.reused_visits, 0);
        assert_eq!(solver.time_bank_ms(), 0.0);

        // 4. Calling st1 twice in a row (aborted before taking any step-1 action) must also never reuse
        solver.set_time_bank_ms(9.0);
        let out_dup = solver.solve_hybrid(
            &v_model, &pi_model, &st1, &spec, &v_ctx, &v_acc, &pi_ctx, &pi_acc,
        );
        assert!(!out_dup.tree_reused);
        assert_eq!(solver.time_bank_ms(), 0.0);
    }
}
