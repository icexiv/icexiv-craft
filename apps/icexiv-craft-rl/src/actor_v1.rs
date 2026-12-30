#![forbid(unsafe_code)]

//! Multi-thread KataGo Playout-Cap Self-Play, Reanalyze, Stage-0 BC Teacher, Stage-1 Masked PPO
//! Rollout, and `val_ood_v1` Evaluator (`actor_v1`).
//!
//! ## Key Architecture
//! - [`PolicyValueOracle`]: Clean model-agnostic inference trait supporting up to 38 actions and
//!   128-dim features. Integrating M1+M2 (`IcxvModel` + 38 actions) only requires implementing
//!   this trait and swapping one line at construction. [`ExpvV5Oracle`] wraps the current EXPV v5
//!   `ResMlp` so end-to-end `.azshard` generation, Reanalyze, and `val_ood_v1` evaluation work
//!   immediately.
//! - **Explicit Chance-Node + `ProgressFinishOracle` Search**: Reuses `crates/craft-rl`'s
//!   [`with_tls_finish_oracle`] (`ProgressFinishOracle::safe_action_mask` +
//!   [`is_low_margin_for_finish`]), [`compute_completed_q_and_policy`], and
//!   [`ExpertSim::expand_chance_branches`] inside a zero-reallocation thread-local arena.
//! - **KataGo Playout Cap Randomization**: Default 25% full search (`384` sims, `is_full_search=1`,
//!   root Dirichlet noise) and 75% fast search (`48` sims, `is_full_search=0`).
//! - **Reanalyze**: Full-search trajectory Reanalyze (`.aztraj` / `.jsonl` -> `.azshard`) re-runs
//!   explicit Chance-Node search with new weights to refresh `policy_target` and search-root
//!   `v_mix` while preserving true episode outcomes (`z_mc`, `steps_rem`, `p_comp`, `p_full`,
//!   `q_ratio`, `tiers_hit`). Bare `.azshard` files do not store game states and therefore only
//!   support explicit value-only refresh ([`run_refresh_shard_values_only`]), never overwriting
//!   `policy_target` or `is_full_search`.

use std::cell::RefCell;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use craft_rl::solver::{
    CollectibleGoalMode, ExpertOnlineSolver, ExpertSolverConfig, ExpertSolverEngine, ShDetConfig,
    SpeedPreferenceMode, is_dominated_waste_not,
};
use craft_rl::{
    FastSearchOutput, ICXV_MAGIC, IcxvModel, IcxvRootContext, MlpPolicyValueEvaluator,
    ProgressFinishOracle, SIM_ACTION_COUNT, StaticFeatureContextV1, UNLIMITED_FINISH_HORIZON,
    compute_completed_q_and_policy, encode_icxv_features_v1_state, is_low_margin_for_finish,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::azppo::{
    AZPPO_FLAG_BUSTED, AZPPO_FLAG_COMPLETED, AZPPO_FLAG_FULL_GOAL, AZPPO_FLAG_TRUNCATED,
    AzPpoHeader, AzPpoRecord, AzPpoWriter,
};
use crate::azshard::{
    AZSHARD_AUX_FLAG_TOP_Q, AZSHARD_EMPTY_ACTION_IDX, AZSHARD_FEATURE_DIM, AZSHARD_NUM_ACTIONS,
    AZSHARD_TOP_Q_K, AzShardHeader, AzShardReader, AzShardRecord, AzShardWriter,
};
use crate::curriculum_v1::{
    CurriculumTaskV1, LevelTier, MechanicTags, UtilityCorner,
    is_b3_tight_cp_four_ball_standard_hq_task, is_bucket4_hard_expert_task,
    is_normal_four_ball_top_tier_task, sample_curriculum_v1_task,
};
use crate::env::{MAX_EPISODE_STEPS, sample_next_state};
use crate::features::{
    EXPECTED_STEPS_SCALE, FEATURE_DIM_V5, NUM_ACTIONS, UtilityWeights, action_index,
    encode_features_v5, lambda_from_u, unified_terminal_reward,
};
use crate::nn::{MlpPolicyValue, ResMlp, masked_log_softmax};
use crate::puct::sample_gamma;
use crate::rng::FastRng;
use crate::sim::{ExpertAction, ExpertRecipeSpec, ExpertSim, ExpertState, StepBranch};
use crate::val_ood_v1::{
    ValOodCase, ValOodEpisodeOutcome, ValOodReport, aggregate_val_ood_report,
    build_frozen_val_ood_v1,
};

const FEAT_DIM: usize = AZSHARD_FEATURE_DIM as usize;
const ACT_DIM: usize = AZSHARD_NUM_ACTIONS as usize;
const NO_NODE: u32 = u32::MAX;

/// Artificial anti-infinite-loop caps for unlimited-horizon self-play episodes.
/// `val-ood-v1` keeps `MAX_EPISODE_STEPS = 85` for strict historical comparability.
const SELF_PLAY_MAX_ADV_STEPS: usize = 120;
const SELF_PLAY_MAX_TOTAL_STEPS: usize = 160;

/// Tree-internal step penalty for broken / finite-horizon-timed-out terminal nodes during
/// training search (strictly internal to search `q_score`; never alters `.azshard` `steps_rem`).
/// Placed at the center of the safe anti-suicide / anti-stalling window `(ΔS_max - 1, max_depth) = (30, 40)`.
const BROKEN_TERMINAL_PENALTY_STEPS: f32 = 32.0;

/// Default anti-stalling search-internal step-cost floor for self-play and Reanalyze.
/// Applied strictly to tree search `lambda_from_u(u_cond.max(u_search_min))`; feature encoding
/// `encode_features_128` always preserves the true `u_cond`, and `val-ood-v1` uses `0.0`.
pub const DEFAULT_U_SEARCH_MIN: f32 = 0.18;

/// Tree-internal completion tiebreaker bonus for pure hard-threshold / TopTier step tasks
/// (`w_hq == 0 && w_tiers[0] == 0 && w_tiers[1] == 0 && w_tiers[2] > 0`), applied strictly
/// via an independent `comp_sum` track in `q_score` so `u_sum`, `v_mix`, and `z_mc` stay
/// 100% unbiased.
const HARD_THRESHOLD_COMP_BONUS: f32 = 0.015;

/// Build a Rayon thread pool for actor / Reanalyze / BC / PPO / `val_ood_v1` (supports 28T+ cleanly).
pub fn build_actor_thread_pool(num_threads: usize) -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new()
        .num_threads(num_threads.clamp(1, 64))
        .thread_name(|i| format!("icexiv-actor-v1-{i}"))
        .build()
        .expect("failed to build actor-v1 rayon thread pool")
}

/// Unified inference output from any [`PolicyValueOracle`] (full 38-action ICXV v1 ready).
#[derive(Debug, Clone, Copy)]
pub struct OracleOutput {
    /// Raw policy logits (or shifted log-probs) over `38` actions (`NEG_INFINITY` for unused/unmapped slots).
    pub policy_logits: [f32; ACT_DIM],
    /// Undiscounted expected terminal utility `U_raw(s) ∈ [0, 1]`.
    pub u_raw: f32,
    /// Optional HL-Gauss predictive standard deviation of `U_raw(s)`.
    pub u_std: Option<f32>,
    /// Undiscounted completion probability `P_comp(s) ∈ [0, 1]`.
    pub p_comp: f32,
    /// Undiscounted full-goal probability `P_full(s) ∈ [0, 1]`.
    pub p_full: f32,
    /// Undiscounted expected remaining advancing steps `E_steps(s) >= 0`.
    pub expected_steps: f32,
    /// Optional expected terminal quality ratio `E[Q / Q_max]`.
    pub q_ratio: Option<f32>,
    /// Optional 3-tier hit probabilities `[P(Q >= Q_1), P(Q >= Q_2), P(Q >= Q_3)]`.
    pub p_tiers: Option<[f32; 3]>,
}

/// Model-agnostic inference trait for `actor_v1` self-play, Reanalyze, and `val_ood_v1`.
pub trait PolicyValueOracle: Send + Sync {
    /// Encode `(state, task)` into the 128-dim `.azshard` feature vector.
    ///
    /// `horizon_rem` supplies the remaining advancing-step cap (`None` = unlimited, `Some(h)` =
    /// finite step horizon) matching M2 `features_v1` Group 8 (`f[91]`) and Group 12 (`f[126]`).
    #[allow(clippy::too_many_arguments)]
    fn encode_features_128(
        &self,
        state: &ExpertState,
        spec: &ExpertRecipeSpec,
        quality_tiers: [u32; 3],
        weights: UtilityWeights,
        step_cost_u: f32,
        horizon_rem: Option<u16>,
        mechanics: &MechanicTags,
    ) -> [f32; FEAT_DIM];

    /// Optional per-episode / per-root static feature context (`StaticFeatureContextV1`)
    /// constructed once per recipe so leaf evaluations avoid recomputing static orb tables
    /// and analytic bounds on every node.
    fn prepare_feature_context(
        &self,
        _spec: &ExpertRecipeSpec,
        _quality_tiers: [u32; 3],
        _weights: UtilityWeights,
        _step_cost_u: f32,
        _horizon_active: bool,
    ) -> Option<StaticFeatureContextV1> {
        None
    }

    /// Encode `(state, task)` into 128-dim features reusing a prebuilt [`StaticFeatureContextV1`]
    /// when available (zero per-leaf static precomputation).
    #[allow(clippy::too_many_arguments)]
    fn encode_features_128_with_ctx(
        &self,
        state: &ExpertState,
        spec: &ExpertRecipeSpec,
        quality_tiers: [u32; 3],
        weights: UtilityWeights,
        step_cost_u: f32,
        horizon_rem: Option<u16>,
        mechanics: &MechanicTags,
        _feat_ctx: Option<&StaticFeatureContextV1>,
    ) -> [f32; FEAT_DIM] {
        self.encode_features_128(
            state,
            spec,
            quality_tiers,
            weights,
            step_cost_u,
            horizon_rem,
            mechanics,
        )
    }

    /// Optional per-search-root preparation (e.g. `IcxvModel::prepare_root_from_features`
    /// folding Bounded FiLM once at root so leaf evaluations incur 0 FiLM FLOPs).
    fn prepare_root(&self, _root_features_128: &[f32; FEAT_DIM]) -> Option<IcxvRootContext> {
        None
    }

    /// Evaluate directly from a pre-encoded 128-dim feature vector.
    fn evaluate_features(&self, features_128: &[f32; FEAT_DIM]) -> OracleOutput;

    /// Evaluate using an optional root-folded context prepared via [`Self::prepare_root`].
    fn evaluate_features_with_root(
        &self,
        features_128: &[f32; FEAT_DIM],
        _root_ctx: Option<&IcxvRootContext>,
    ) -> OracleOutput {
        self.evaluate_features(features_128)
    }

    /// Number of active simulator actions supported (`35` for EXPV v5, `38` for ICXV v1 / cold-start).
    fn num_actions(&self) -> usize {
        NUM_ACTIONS
    }

    /// Per-action support mask over `ExpertAction::ALL` (`0..38`).
    fn supported_action_mask(&self) -> [bool; NUM_ACTIONS] {
        let mut mask = [false; NUM_ACTIONS];
        let lim = self.num_actions().min(NUM_ACTIONS);
        mask[..lim].fill(true);
        mask
    }

    /// Returns the underlying `IcxvModel` when backed by `ICXV abi=1`, enabling the lossless
    /// `B=8` packed cross-episode multi-root FiLM lockstep engine.
    fn icxv_model(&self) -> Option<&IcxvModel> {
        None
    }
}

/// Native `ICXV abi=1` oracle backed by `craft_rl::IcxvModel` + M2 `features_v1`.
///
/// Supports both FP32 and FP16 `.icxv`/`.bin` checkpoints, full 38-action mapping via dynamic
/// `ACTION_TABLE`, Root-Folded Bounded FiLM (once per episode, 0 leaf FiLM FLOPs), shared
/// read-only packed `B=8` weights (desktop `ExpertOnlineSolver` never calls
/// `prepare_packed_weights()` so it stays 0 extra bytes), and dual 16-bin HL-Gauss + auxiliary
/// head decoding (`u_mean`, `u_std`, `steps_mean`, `p_comp`, `p_full`, `q_ratio`, `p_tiers`).
#[derive(Debug, Clone)]
pub struct IcxvPolicyValueOracle {
    model: IcxvModel,
    supported_mask: [bool; NUM_ACTIONS],
    mapped_action_count: usize,
}

impl IcxvPolicyValueOracle {
    pub fn new(model: IcxvModel) -> Self {
        // Materialize shared read-only packed `[out_tiles][padded_in_dim][16]` weights once
        // for all Rayon worker threads.
        model.prepare_packed_weights();
        let mut supported_mask = [false; NUM_ACTIONS];
        let mut mapped_action_count = 0usize;
        for (i, slot) in model.sim_to_model().iter().enumerate().take(NUM_ACTIONS) {
            if slot.is_some() {
                supported_mask[i] = true;
                mapped_action_count += 1;
            }
        }
        Self {
            model,
            supported_mask,
            mapped_action_count,
        }
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let model = IcxvModel::from_bytes(bytes)
            .map_err(|e| format!("failed to parse ICXV checkpoint: {e}"))?;
        Ok(Self::new(model))
    }

    pub fn load_from_file(path: &Path) -> Result<(Self, String), String> {
        let bytes = std::fs::read(path)
            .map_err(|e| format!("failed to read ICXV weights {}: {e}", path.display()))?;
        let oracle = Self::from_bytes(&bytes)
            .map_err(|e| format!("failed to load ICXV weights {}: {e}", path.display()))?;
        let h = oracle.model.header();
        let desc = format!(
            "ICXV abi={} ({:?}, {:?}, {}d/{}a[mapped={}]/v{}, H={}, ff={}, B={}, film={}) from {}",
            h.abi_version,
            h.backbone_id,
            h.weight_dtype,
            h.feature_dim,
            h.num_actions,
            oracle.mapped_action_count,
            h.num_value_logits,
            h.hidden_dim,
            h.ff_dim,
            h.num_blocks,
            h.has_film(),
            path.display(),
        );
        Ok((oracle, desc))
    }

    #[inline]
    pub fn model(&self) -> &IcxvModel {
        &self.model
    }

    #[inline]
    fn infer_with_ctx(
        &self,
        root_ctx: &IcxvRootContext,
        features_128: &[f32; FEAT_DIM],
    ) -> OracleOutput {
        const _: () = assert!(SIM_ACTION_COUNT == ACT_DIM);
        let out = self
            .model
            .infer(root_ctx, features_128, &self.supported_mask);
        OracleOutput {
            policy_logits: out.policy_log_probs,
            u_raw: out.u_mean.clamp(0.0, 1.0),
            u_std: out.u_std,
            p_comp: out.p_comp.clamp(0.0, 1.0),
            p_full: out.p_full.clamp(0.0, 1.0),
            expected_steps: out.steps_mean.max(0.0),
            q_ratio: out.q_ratio.map(|x| x.clamp(0.0, 1.0)),
            p_tiers: out.p_tiers.map(|t| {
                [
                    t[0].clamp(0.0, 1.0),
                    t[1].clamp(0.0, 1.0),
                    t[2].clamp(0.0, 1.0),
                ]
            }),
        }
    }
}

impl PolicyValueOracle for IcxvPolicyValueOracle {
    fn prepare_feature_context(
        &self,
        spec: &ExpertRecipeSpec,
        quality_tiers: [u32; 3],
        weights: UtilityWeights,
        step_cost_u: f32,
        horizon_active: bool,
    ) -> Option<StaticFeatureContextV1> {
        Some(StaticFeatureContextV1::new(
            spec,
            quality_tiers,
            weights,
            step_cost_u,
            horizon_active,
        ))
    }

    fn encode_features_128_with_ctx(
        &self,
        state: &ExpertState,
        spec: &ExpertRecipeSpec,
        quality_tiers: [u32; 3],
        weights: UtilityWeights,
        step_cost_u: f32,
        horizon_rem: Option<u16>,
        _mechanics: &MechanicTags,
        feat_ctx: Option<&StaticFeatureContextV1>,
    ) -> [f32; FEAT_DIM] {
        if let Some(ctx) = feat_ctx {
            ctx.encode_state(state, horizon_rem)
        } else {
            encode_icxv_features_v1_state(
                spec,
                state,
                quality_tiers,
                weights,
                step_cost_u,
                horizon_rem,
            )
        }
    }

    fn encode_features_128(
        &self,
        state: &ExpertState,
        spec: &ExpertRecipeSpec,
        quality_tiers: [u32; 3],
        weights: UtilityWeights,
        step_cost_u: f32,
        horizon_rem: Option<u16>,
        _mechanics: &MechanicTags,
    ) -> [f32; FEAT_DIM] {
        encode_icxv_features_v1_state(
            spec,
            state,
            quality_tiers,
            weights,
            step_cost_u,
            horizon_rem,
        )
    }

    fn prepare_root(&self, root_features_128: &[f32; FEAT_DIM]) -> Option<IcxvRootContext> {
        Some(self.model.prepare_root_from_features(root_features_128))
    }

    fn evaluate_features(&self, features_128: &[f32; FEAT_DIM]) -> OracleOutput {
        let ctx = self.model.prepare_root_from_features(features_128);
        self.infer_with_ctx(&ctx, features_128)
    }

    fn evaluate_features_with_root(
        &self,
        features_128: &[f32; FEAT_DIM],
        root_ctx: Option<&IcxvRootContext>,
    ) -> OracleOutput {
        if let Some(ctx) = root_ctx {
            self.infer_with_ctx(ctx, features_128)
        } else {
            self.evaluate_features(features_128)
        }
    }

    fn num_actions(&self) -> usize {
        NUM_ACTIONS
    }

    fn supported_action_mask(&self) -> [bool; NUM_ACTIONS] {
        self.supported_mask
    }

    fn icxv_model(&self) -> Option<&IcxvModel> {
        Some(&self.model)
    }
}

/// Zero-weight uniform-prior cold-start oracle for genuine 38-action + 128-dim M2 `features_v1`
/// self-play generation (`actor-v1 --cold-start`) and `val-ood-v1 --cold-start` baseline.
#[derive(Debug, Clone, Copy, Default)]
pub struct UniformV1ColdStartOracle;

impl PolicyValueOracle for UniformV1ColdStartOracle {
    fn prepare_feature_context(
        &self,
        spec: &ExpertRecipeSpec,
        quality_tiers: [u32; 3],
        weights: UtilityWeights,
        step_cost_u: f32,
        horizon_active: bool,
    ) -> Option<StaticFeatureContextV1> {
        Some(StaticFeatureContextV1::new(
            spec,
            quality_tiers,
            weights,
            step_cost_u,
            horizon_active,
        ))
    }

    fn encode_features_128_with_ctx(
        &self,
        state: &ExpertState,
        spec: &ExpertRecipeSpec,
        quality_tiers: [u32; 3],
        weights: UtilityWeights,
        step_cost_u: f32,
        horizon_rem: Option<u16>,
        _mechanics: &MechanicTags,
        feat_ctx: Option<&StaticFeatureContextV1>,
    ) -> [f32; FEAT_DIM] {
        if let Some(ctx) = feat_ctx {
            ctx.encode_state(state, horizon_rem)
        } else {
            encode_icxv_features_v1_state(
                spec,
                state,
                quality_tiers,
                weights,
                step_cost_u,
                horizon_rem,
            )
        }
    }

    fn encode_features_128(
        &self,
        state: &ExpertState,
        spec: &ExpertRecipeSpec,
        quality_tiers: [u32; 3],
        weights: UtilityWeights,
        step_cost_u: f32,
        horizon_rem: Option<u16>,
        _mechanics: &MechanicTags,
    ) -> [f32; FEAT_DIM] {
        encode_icxv_features_v1_state(
            spec,
            state,
            quality_tiers,
            weights,
            step_cost_u,
            horizon_rem,
        )
    }

    fn evaluate_features(&self, _features_128: &[f32; FEAT_DIM]) -> OracleOutput {
        OracleOutput {
            policy_logits: [0.0f32; ACT_DIM],
            u_raw: 0.5,
            u_std: None,
            p_comp: 0.5,
            p_full: 0.25,
            expected_steps: 20.0,
            q_ratio: None,
            p_tiers: None,
        }
    }

    fn num_actions(&self) -> usize {
        NUM_ACTIONS
    }
}

/// Auto-dispatched oracle supporting `ICXV abi=1` (FP32/FP16), legacy `EXPV v5`, and
/// 38-action 128-dim `--cold-start` uniform prior mode.
#[derive(Debug, Clone)]
pub enum ActorV1Oracle {
    Icxv(Box<IcxvPolicyValueOracle>),
    Expv(Box<ExpvV5Oracle>),
    UniformColdStart(UniformV1ColdStartOracle),
}

impl ActorV1Oracle {
    /// Load an oracle by inspecting the 4-byte file magic (`ICXV` vs `EXPV`), or construct
    /// [`UniformV1ColdStartOracle`] when `cold_start` is true or `weights_path` is `None`.
    pub fn load(
        weights_path: Option<&Path>,
        cold_start: bool,
        expv_hidden: usize,
        expv_blocks: usize,
        seed: u64,
    ) -> Result<(Self, String), String> {
        if cold_start && weights_path.is_some() {
            return Err(
                "conflicting options: --cold-start cannot be combined with --weights".to_string(),
            );
        }
        let Some(path) = weights_path else {
            return Ok((
                Self::UniformColdStart(UniformV1ColdStartOracle),
                "ICXV v1 cold-start uniform prior (128d features_v1 / 38 actions)".to_string(),
            ));
        };

        let mut magic = [0u8; 4];
        let mut f = File::open(path)
            .map_err(|e| format!("failed to open weights {}: {e}", path.display()))?;
        f.read_exact(&mut magic)
            .map_err(|e| format!("failed to read 4-byte magic from {}: {e}", path.display()))?;

        if magic == ICXV_MAGIC {
            let (oracle, desc) = IcxvPolicyValueOracle::load_from_file(path)?;
            Ok((Self::Icxv(Box::new(oracle)), desc))
        } else if &magic == b"EXPV" {
            let (oracle, desc) =
                ExpvV5Oracle::load_or_cold_start(Some(path), expv_hidden, expv_blocks, seed)?;
            Ok((Self::Expv(Box::new(oracle)), desc))
        } else {
            Err(format!(
                "unrecognized checkpoint magic {:?} in {} (expected b\"ICXV\" or b\"EXPV\")",
                magic,
                path.display()
            ))
        }
    }
}

impl PolicyValueOracle for ActorV1Oracle {
    fn prepare_feature_context(
        &self,
        spec: &ExpertRecipeSpec,
        quality_tiers: [u32; 3],
        weights: UtilityWeights,
        step_cost_u: f32,
        horizon_active: bool,
    ) -> Option<StaticFeatureContextV1> {
        match self {
            Self::Icxv(o) => {
                o.prepare_feature_context(spec, quality_tiers, weights, step_cost_u, horizon_active)
            }
            Self::Expv(o) => {
                o.prepare_feature_context(spec, quality_tiers, weights, step_cost_u, horizon_active)
            }
            Self::UniformColdStart(o) => {
                o.prepare_feature_context(spec, quality_tiers, weights, step_cost_u, horizon_active)
            }
        }
    }

    fn encode_features_128_with_ctx(
        &self,
        state: &ExpertState,
        spec: &ExpertRecipeSpec,
        quality_tiers: [u32; 3],
        weights: UtilityWeights,
        step_cost_u: f32,
        horizon_rem: Option<u16>,
        mechanics: &MechanicTags,
        feat_ctx: Option<&StaticFeatureContextV1>,
    ) -> [f32; FEAT_DIM] {
        match self {
            Self::Icxv(o) => o.encode_features_128_with_ctx(
                state,
                spec,
                quality_tiers,
                weights,
                step_cost_u,
                horizon_rem,
                mechanics,
                feat_ctx,
            ),
            Self::Expv(o) => o.encode_features_128_with_ctx(
                state,
                spec,
                quality_tiers,
                weights,
                step_cost_u,
                horizon_rem,
                mechanics,
                feat_ctx,
            ),
            Self::UniformColdStart(o) => o.encode_features_128_with_ctx(
                state,
                spec,
                quality_tiers,
                weights,
                step_cost_u,
                horizon_rem,
                mechanics,
                feat_ctx,
            ),
        }
    }

    fn encode_features_128(
        &self,
        state: &ExpertState,
        spec: &ExpertRecipeSpec,
        quality_tiers: [u32; 3],
        weights: UtilityWeights,
        step_cost_u: f32,
        horizon_rem: Option<u16>,
        mechanics: &MechanicTags,
    ) -> [f32; FEAT_DIM] {
        match self {
            Self::Icxv(o) => o.encode_features_128(
                state,
                spec,
                quality_tiers,
                weights,
                step_cost_u,
                horizon_rem,
                mechanics,
            ),
            Self::Expv(o) => o.encode_features_128(
                state,
                spec,
                quality_tiers,
                weights,
                step_cost_u,
                horizon_rem,
                mechanics,
            ),
            Self::UniformColdStart(o) => o.encode_features_128(
                state,
                spec,
                quality_tiers,
                weights,
                step_cost_u,
                horizon_rem,
                mechanics,
            ),
        }
    }

    fn prepare_root(&self, root_features_128: &[f32; FEAT_DIM]) -> Option<IcxvRootContext> {
        match self {
            Self::Icxv(o) => o.prepare_root(root_features_128),
            Self::Expv(o) => o.prepare_root(root_features_128),
            Self::UniformColdStart(o) => o.prepare_root(root_features_128),
        }
    }

    fn evaluate_features(&self, features_128: &[f32; FEAT_DIM]) -> OracleOutput {
        match self {
            Self::Icxv(o) => o.evaluate_features(features_128),
            Self::Expv(o) => o.evaluate_features(features_128),
            Self::UniformColdStart(o) => o.evaluate_features(features_128),
        }
    }

    fn evaluate_features_with_root(
        &self,
        features_128: &[f32; FEAT_DIM],
        root_ctx: Option<&IcxvRootContext>,
    ) -> OracleOutput {
        match self {
            Self::Icxv(o) => o.evaluate_features_with_root(features_128, root_ctx),
            Self::Expv(o) => o.evaluate_features_with_root(features_128, root_ctx),
            Self::UniformColdStart(o) => o.evaluate_features_with_root(features_128, root_ctx),
        }
    }

    fn num_actions(&self) -> usize {
        match self {
            Self::Icxv(o) => o.num_actions(),
            Self::Expv(o) => o.num_actions(),
            Self::UniformColdStart(o) => o.num_actions(),
        }
    }

    fn supported_action_mask(&self) -> [bool; NUM_ACTIONS] {
        match self {
            Self::Icxv(o) => o.supported_action_mask(),
            Self::Expv(o) => o.supported_action_mask(),
            Self::UniformColdStart(o) => o.supported_action_mask(),
        }
    }

    fn icxv_model(&self) -> Option<&IcxvModel> {
        match self {
            Self::Icxv(o) => o.icxv_model(),
            Self::Expv(_) | Self::UniformColdStart(_) => None,
        }
    }
}

/// Adapter wrapping an existing `EXPV v5` [`ResMlp`] checkpoint (or cold-start random `ResMlp`)
/// as a [`PolicyValueOracle`].
///
/// Places the 64-dim `EXPV v5` feature vector in `features_128[0..64]` and zero-pads `[64..128]`
/// until the M2 128-dim encoder is swapped in.
#[derive(Debug, Clone)]
pub struct ExpvV5Oracle {
    eval: MlpPolicyValue,
}

impl ExpvV5Oracle {
    pub fn new(model: ResMlp) -> Self {
        Self {
            eval: MlpPolicyValue::new(model),
        }
    }

    pub fn load_or_cold_start(
        weights_path: Option<&Path>,
        hidden: usize,
        blocks: usize,
        seed: u64,
    ) -> Result<(Self, String), String> {
        if let Some(p) = weights_path {
            let model = ResMlp::load_from_file(p)
                .map_err(|e| format!("failed to load EXPV weights {}: {e}", p.display()))?;
            let desc = format!(
                "EXPV ({}d/{}a/{}h, H={}, B={}) from {}",
                model.feature_dim,
                model.num_actions,
                model.num_value_heads,
                model.hidden_dim,
                model.blocks.len(),
                p.display()
            );
            Ok((Self::new(model), desc))
        } else {
            let model = ResMlp::new_random(hidden, blocks, seed);
            let desc = format!(
                "EXPV v5 cold-start random (64d/35a/4h, H={hidden}, B={blocks}, seed={seed})"
            );
            Ok((Self::new(model), desc))
        }
    }
}

impl PolicyValueOracle for ExpvV5Oracle {
    fn encode_features_128(
        &self,
        state: &ExpertState,
        spec: &ExpertRecipeSpec,
        quality_tiers: [u32; 3],
        weights: UtilityWeights,
        step_cost_u: f32,
        horizon_rem: Option<u16>,
        _mechanics: &MechanicTags,
    ) -> [f32; FEAT_DIM] {
        let mut out = [0.0f32; FEAT_DIM];
        let v5 = encode_features_v5(state, spec, quality_tiers, weights, step_cost_u);
        out[..FEATURE_DIM_V5].copy_from_slice(&v5);
        // Align horizon observability with M2 features_v1 Group 8 (f[91..93]) & Group 12 (f[126])
        // while keeping [0..64] untouched for EXPV v5 forward_infer.
        if let Some(h_rem) = horizon_rem {
            out[91] = 1.0;
            out[92] = (f32::from(h_rem) / MAX_EPISODE_STEPS as f32).clamp(0.0, 1.0);
            out[126] = 1.0;
        } else {
            out[91] = 0.0;
            out[92] = 1.0;
            out[126] = 0.0;
        }
        out
    }

    fn evaluate_features(&self, features_128: &[f32; FEAT_DIM]) -> OracleOutput {
        let mut feat64 = [0.0f32; FEATURE_DIM_V5];
        feat64.copy_from_slice(&features_128[..FEATURE_DIM_V5]);
        let (raw_logits, values) = self.eval.model.forward_infer(&feat64);
        let mut policy_logits = [f32::NEG_INFINITY; ACT_DIM];
        let lim = self.eval.model.num_actions.min(NUM_ACTIONS);
        policy_logits[..lim].copy_from_slice(&raw_logits[..lim]);
        let expected_steps = if self.eval.model.has_expected_steps_head() {
            values[3].clamp(0.0, 1.0) * EXPECTED_STEPS_SCALE
        } else {
            0.0
        };
        OracleOutput {
            policy_logits,
            u_raw: values[0].clamp(0.0, 1.0),
            u_std: None,
            p_comp: values[1].clamp(0.0, 1.0),
            p_full: values[2].clamp(0.0, 1.0),
            expected_steps,
            q_ratio: None,
            p_tiers: None,
        }
    }

    fn num_actions(&self) -> usize {
        self.eval.model.num_actions.min(NUM_ACTIONS)
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Explicit Chance-Node + ProgressFinishOracle Safe-Mask PUCT Search
// ═══════════════════════════════════════════════════════════════════════════

/// Search parameters for `actor_v1` explicit Chance-Node PUCT.
#[derive(Debug, Clone, Copy)]
pub struct ChancePuctConfig {
    pub sims: u32,
    pub c_puct: f32,
    pub fpu_reduction: f32,
    /// Action cap for **interior** decision nodes (root ALWAYS expands 100% of legal safe actions
    /// without raw-prior truncation so cold-start search never prunes critical actions).
    pub max_actions_per_node: usize,
    pub max_depth: usize,
    pub root_prior_temp: f32,
    pub root_dirichlet_alpha: f32,
    pub root_dirichlet_eps: f32,
    pub c_visit: f32,
    pub c_scale: f32,
    /// Tree-internal step penalty applied to broken / finite-horizon-failed terminal nodes
    /// during training search (`32.0` in self-play/Reanalyze, strictly `0.0` in `val-ood-v1`
    /// and `--on-policy-calib`). Never modifies `.azshard` `steps_rem`.
    pub broken_penalty_steps: f32,
    /// Tree-internal completion tiebreaker bonus (`0.015` on hard-step tasks during self-play
    /// and Reanalyze, strictly `0.0` in `val-ood-v1` and `--on-policy-calib`). Applied strictly
    /// via `comp_sum` in `q_score` (`q_u + comp_bonus * (1 - q_u) * q_comp - lambda * q_steps`)
    /// so `u_sum`, `v_mix`, and `z_mc` remain 100% unbiased.
    pub comp_bonus: f32,
    /// Search-internal minimum step-cost preference `u_search = u_cond.max(u_search_min)` used
    /// strictly for tree `lambda_from_u(u_search)` anti-stalling tax (never alters encoded features;
    /// strictly `0.0` during `val-ood-v1` and `--on-policy-calib`).
    pub u_search_min: f32,
    /// Remaining advancing-step cap (`None` = unlimited).
    pub horizon_rem: Option<u16>,
}

impl Default for ChancePuctConfig {
    fn default() -> Self {
        Self {
            sims: 384,
            c_puct: 1.35,
            fpu_reduction: 0.08,
            max_actions_per_node: ACT_DIM,
            max_depth: 40,
            root_prior_temp: 1.05,
            root_dirichlet_alpha: 0.35,
            root_dirichlet_eps: 0.25,
            c_visit: 50.0,
            c_scale: 0.30,
            broken_penalty_steps: 0.0,
            comp_bonus: 0.0,
            u_search_min: 0.0,
            horizon_rem: None,
        }
    }
}

/// Output of one explicit Chance-Node + `ProgressFinishOracle` search call.
#[derive(Debug, Clone)]
pub struct ChanceSearchOutput {
    pub best_action: ExpertAction,
    pub selected_action: ExpertAction,
    /// Improved normalized search policy over 38 action slots (0 on illegal/unused slots).
    pub policy_target: [f32; ACT_DIM],
    /// Simulator legal action bitmask (bits `0..num_actions`).
    pub legal_mask: u64,
    /// Root mixed value `v_mix ∈ [0, 1]` from Completed-Q computation.
    pub v_mix: f32,
    /// Raw oracle `U_raw` at root.
    pub root_nn_u_raw: f32,
    /// Raw oracle `E_steps` at root.
    pub root_nn_steps: f32,
    /// Pre-encoded 128-dim root feature vector (avoids redundant re-encoding by caller).
    pub root_features_128: [f32; FEAT_DIM],
    /// Simulations executed.
    pub simulations: u32,
    /// Root Top-10 visited action indices (`0..37`, or `255` for empty slot; strictly `visits >= 2`).
    pub top_act_idx: [u8; AZSHARD_TOP_Q_K],
    /// Root Top-10 action visit counts (`>= 2` for active slots, `0` for empty slots).
    pub top_visits: [u16; AZSHARD_TOP_Q_K],
    /// Root Top-10 action `Q_u(s, a)` in `[0.0, 1.0]` (never filled with `v_mix`).
    pub top_q_u: [f32; AZSHARD_TOP_Q_K],
}

#[derive(Debug, Clone, Copy)]
struct ChanceDecisionNode {
    state: ExpertState,
    visits: u32,
    u_sum: f32,
    comp_sum: f32,
    steps_sum: f32,
    nn_u: f32,
    nn_comp: f32,
    nn_steps: f32,
    edge_start: u32,
    edge_len: u8,
}

#[derive(Debug, Clone, Copy)]
struct ChanceActionEdge {
    action: ExpertAction,
    prior: f32,
    log_prob: f32,
    visits: u32,
    u_sum: f32,
    comp_sum: f32,
    steps_sum: f32,
    /// Cached explicit Chance-Node branch slice in `arena.branches`.
    branch_start: u32,
    branch_len: u8,
}

#[derive(Debug, Clone, Copy)]
struct ChanceOutcomeSlot {
    prob: f32,
    next_state: ExpertState,
    child_node: u32,
}

struct ChancePuctArena {
    nodes: Vec<ChanceDecisionNode>,
    edges: Vec<ChanceActionEdge>,
    branches: Vec<ChanceOutcomeSlot>,
    path: Vec<(usize, usize)>,
}

impl ChancePuctArena {
    fn new() -> Self {
        Self {
            nodes: Vec::with_capacity(512),
            edges: Vec::with_capacity(4096),
            branches: Vec::with_capacity(4096),
            path: Vec::with_capacity(64),
        }
    }

    fn reset(&mut self) {
        self.nodes.clear();
        self.edges.clear();
        self.branches.clear();
        self.path.clear();
    }
}

thread_local! {
    static TLS_CHANCE_ARENA: RefCell<ChancePuctArena> = RefCell::new(ChancePuctArena::new());
    static TLS_TRAINING_FINISH_ORACLE: RefCell<ProgressFinishOracle> =
        RefCell::new(ProgressFinishOracle::new_for_training());
}

#[inline]
fn with_training_finish_oracle<R>(f: impl FnOnce(&mut ProgressFinishOracle) -> R) -> R {
    TLS_TRAINING_FINISH_ORACLE.with(|cell| {
        if let Ok(mut oracle) = cell.try_borrow_mut() {
            f(&mut oracle)
        } else {
            let mut local = ProgressFinishOracle::new_for_training();
            f(&mut local)
        }
    })
}

#[inline]
fn mask_bool_to_u64(mask: &[bool; NUM_ACTIONS]) -> u64 {
    let mut bits = 0u64;
    for (i, &m) in mask.iter().enumerate() {
        if m {
            bits |= 1u64 << i;
        }
    }
    bits
}

#[inline]
fn filter_search_actions(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    legal: &[ExpertAction; NUM_ACTIONS],
    legal_len: usize,
    base_mask: [bool; NUM_ACTIONS],
    safe_mask_override: Option<&[bool; NUM_ACTIONS]>,
) -> ([ExpertAction; NUM_ACTIONS], usize, [bool; NUM_ACTIONS]) {
    let mut filtered_actions = [ExpertAction::BasicSynthesis; NUM_ACTIONS];
    let mut filtered_len = 0usize;
    let mut mask = base_mask;
    if let Some(safe) = safe_mask_override {
        let mut masked = [false; NUM_ACTIONS];
        for &act in &legal[..legal_len] {
            if is_dominated_search_action(state, spec, act) {
                continue;
            }
            let ai = action_index(act);
            if safe[ai] {
                masked[ai] = true;
                filtered_actions[filtered_len] = act;
                filtered_len += 1;
            }
        }
        if filtered_len > 0 {
            mask = masked;
        } else {
            let mut masked_no_dom = [false; NUM_ACTIONS];
            for &act in &legal[..legal_len] {
                if !is_dominated_search_action(state, spec, act) {
                    let ai = action_index(act);
                    masked_no_dom[ai] = true;
                    filtered_actions[filtered_len] = act;
                    filtered_len += 1;
                }
            }
            if filtered_len > 0 {
                mask = masked_no_dom;
            } else {
                filtered_actions[..legal_len].copy_from_slice(&legal[..legal_len]);
                filtered_len = legal_len;
            }
        }
    } else {
        let mut masked_no_dom = [false; NUM_ACTIONS];
        for &act in &legal[..legal_len] {
            if !is_dominated_search_action(state, spec, act) {
                let ai = action_index(act);
                masked_no_dom[ai] = true;
                filtered_actions[filtered_len] = act;
                filtered_len += 1;
            }
        }
        if filtered_len > 0 {
            mask = masked_no_dom;
        } else {
            filtered_actions[..legal_len].copy_from_slice(&legal[..legal_len]);
            filtered_len = legal_len;
        }
    }
    (filtered_actions, filtered_len, mask)
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn push_decision_node_from_eval(
    state: ExpertState,
    filtered_actions: &[ExpertAction; NUM_ACTIONS],
    filtered_len: usize,
    mask: &[bool; NUM_ACTIONS],
    policy_logits: &[f32; ACT_DIM],
    u_raw: f32,
    p_comp: f32,
    expected_steps: f32,
    max_actions: usize,
    prior_temp: f32,
    arena: &mut ChancePuctArena,
) -> usize {
    let mut logits = [f32::NEG_INFINITY; NUM_ACTIONS];
    let inv_t = if (prior_temp - 1.0).abs() > 1e-4 && prior_temp > 0.05 {
        1.0 / prior_temp
    } else {
        1.0
    };
    for i in 0..NUM_ACTIONS {
        if mask[i] {
            logits[i] = policy_logits[i] * inv_t;
        }
    }
    let (probs, log_probs) = masked_log_softmax(&logits, mask);

    let edge_start = arena.edges.len() as u32;
    let edge_len = if filtered_len > max_actions {
        let mut ranked = [(ExpertAction::BasicSynthesis, 0.0f32, f32::NEG_INFINITY); NUM_ACTIONS];
        for i in 0..filtered_len {
            let act = filtered_actions[i];
            let ai = action_index(act);
            ranked[i] = (act, probs[ai], log_probs[ai]);
        }
        ranked[..filtered_len].sort_by(|a, b| b.1.total_cmp(&a.1));
        let keep = max_actions;
        let mut sum_p = 0.0f32;
        for &(_, p, _) in &ranked[..keep] {
            sum_p += p;
        }
        let (inv_sum, log_norm) = if sum_p > 1e-6 {
            (1.0 / sum_p, sum_p.ln())
        } else {
            (1.0, 0.0)
        };
        for &(act, p, lp) in &ranked[..keep] {
            arena.edges.push(ChanceActionEdge {
                action: act,
                prior: p * inv_sum,
                log_prob: lp - log_norm,
                visits: 0,
                u_sum: 0.0,
                comp_sum: 0.0,
                steps_sum: 0.0,
                branch_start: 0,
                branch_len: 0,
            });
        }
        keep
    } else {
        for &act in &filtered_actions[..filtered_len] {
            let ai = action_index(act);
            arena.edges.push(ChanceActionEdge {
                action: act,
                prior: probs[ai],
                log_prob: log_probs[ai],
                visits: 0,
                u_sum: 0.0,
                comp_sum: 0.0,
                steps_sum: 0.0,
                branch_start: 0,
                branch_len: 0,
            });
        }
        filtered_len
    };

    let idx = arena.nodes.len();
    arena.nodes.push(ChanceDecisionNode {
        state,
        visits: 0,
        u_sum: 0.0,
        comp_sum: 0.0,
        steps_sum: 0.0,
        nn_u: u_raw,
        nn_comp: p_comp,
        nn_steps: expected_steps,
        edge_start,
        edge_len: edge_len as u8,
    });
    idx
}

#[inline]
fn backup_search_path(
    arena: &mut ChancePuctArena,
    root_idx: usize,
    leaf_u: f32,
    leaf_comp: f32,
    leaf_steps: f32,
) {
    let mut backed_steps = leaf_steps;
    for &(node_idx, edge_abs) in arena.path.iter().rev() {
        let edge = &mut arena.edges[edge_abs];
        if edge.action.advances_step() {
            backed_steps += 1.0;
        }
        edge.visits += 1;
        edge.u_sum += leaf_u;
        edge.comp_sum += leaf_comp;
        edge.steps_sum += backed_steps;
        if node_idx != root_idx {
            let node = &mut arena.nodes[node_idx];
            node.visits += 1;
            node.u_sum += leaf_u;
            node.comp_sum += leaf_comp;
            node.steps_sum += backed_steps;
        }
    }
    let root_node = &mut arena.nodes[root_idx];
    root_node.visits += 1;
    root_node.u_sum += leaf_u;
    root_node.comp_sum += leaf_comp;
    root_node.steps_sum += backed_steps;
}

#[allow(clippy::too_many_arguments)]
fn finalize_root_search(
    arena: &ChancePuctArena,
    root_idx: usize,
    clean_root_priors: &[f32; NUM_ACTIONS],
    clean_root_log_probs: &[f32; NUM_ACTIONS],
    root_nn_u: f32,
    root_nn_comp: f32,
    root_nn_steps: f32,
    root_feat128: [f32; FEAT_DIM],
    legal_mask: u64,
    cfg: &ChancePuctConfig,
    lambda: f32,
    select_temp: f32,
    sims: u32,
    rng: &mut FastRng,
) -> ChanceSearchOutput {
    let root_e_start = arena.nodes[root_idx].edge_start as usize;
    let root_e_len = usize::from(arena.nodes[root_idx].edge_len);
    let root_e_end = root_e_start + root_e_len;

    let mut visits = [0u32; NUM_ACTIONS];
    let mut q_u_vals = [0.0f32; NUM_ACTIONS];
    let mut q_score_vals = [0.0f32; NUM_ACTIONS];
    let mut completed_q = [0.0f32; NUM_ACTIONS];
    let mut sigma = [0.0f32; NUM_ACTIONS];
    let mut improved_probs = [0.0f32; NUM_ACTIONS];

    for (i, edge) in arena.edges[root_e_start..root_e_end].iter().enumerate() {
        visits[i] = edge.visits;
        if edge.visits > 0 {
            let vf = edge.visits as f32;
            let q_u = (edge.u_sum / vf).clamp(0.0, 1.0);
            let q_c = (edge.comp_sum / vf).clamp(0.0, 1.0);
            let q_s = edge.steps_sum / vf;
            q_u_vals[i] = q_u;
            q_score_vals[i] = tree_q_score(q_u, q_c, q_s, cfg.comp_bonus, lambda);
        }
    }

    let v_mix_raw = compute_completed_q_and_policy(
        &clean_root_log_probs[..root_e_len],
        &clean_root_priors[..root_e_len],
        &visits[..root_e_len],
        &q_u_vals[..root_e_len],
        root_nn_u,
        cfg.c_visit,
        cfg.c_scale,
        false,
        &mut completed_q[..root_e_len],
        &mut sigma[..root_e_len],
        &mut improved_probs[..root_e_len],
    );
    let root_nn_score = tree_q_score(
        root_nn_u,
        root_nn_comp,
        root_nn_steps,
        cfg.comp_bonus,
        lambda,
    );
    let _ = compute_completed_q_and_policy(
        &clean_root_log_probs[..root_e_len],
        &clean_root_priors[..root_e_len],
        &visits[..root_e_len],
        &q_score_vals[..root_e_len],
        root_nn_score,
        cfg.c_visit,
        cfg.c_scale,
        false,
        &mut completed_q[..root_e_len],
        &mut sigma[..root_e_len],
        &mut improved_probs[..root_e_len],
    );

    let mut policy_target = [0.0f32; ACT_DIM];
    let mut best_idx = 0usize;
    let mut best_val = -1.0f32;
    for (i, edge) in arena.edges[root_e_start..root_e_end].iter().enumerate() {
        let p = improved_probs[i];
        policy_target[action_index(edge.action)] = p;
        if p > best_val {
            best_val = p;
            best_idx = i;
        }
    }
    let best_action = arena.edges[root_e_start + best_idx].action;

    let selected_action = if select_temp <= 0.05 || root_e_len <= 1 {
        best_action
    } else {
        let inv_t = 1.0 / select_temp;
        let mut weights_sel = [0.0f32; NUM_ACTIONS];
        let mut sum_w = 0.0f32;
        for i in 0..root_e_len {
            let w = improved_probs[i].max(0.0).powf(inv_t);
            weights_sel[i] = w;
            sum_w += w;
        }
        if sum_w > 1e-8 {
            for w in &mut weights_sel[..root_e_len] {
                *w /= sum_w;
            }
            let pick = rng.sample_categorical(&weights_sel[..root_e_len]);
            arena.edges[root_e_start + pick].action
        } else {
            best_action
        }
    };

    let mut top_candidates: [(u8, u16, f32); NUM_ACTIONS] =
        [(AZSHARD_EMPTY_ACTION_IDX, 0, 0.0); NUM_ACTIONS];
    let mut top_len = 0usize;
    for edge in &arena.edges[root_e_start..root_e_end] {
        // Strictly require visits >= 2 and never back-fill unvisited actions with v_mix!
        if edge.visits >= 2 {
            let ai = action_index(edge.action);
            if ai < ACT_DIM && ((legal_mask >> ai) & 1) != 0 {
                let vf = edge.visits as f32;
                let q_u = (edge.u_sum / vf).clamp(0.0, 1.0);
                let vis_u16 = edge.visits.min(u32::from(u16::MAX)) as u16;
                top_candidates[top_len] = (ai as u8, vis_u16, q_u);
                top_len += 1;
            }
        }
    }
    top_candidates[..top_len].sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let mut top_act_idx = [AZSHARD_EMPTY_ACTION_IDX; AZSHARD_TOP_Q_K];
    let mut top_visits = [0u16; AZSHARD_TOP_Q_K];
    let mut top_q_u = [0.0f32; AZSHARD_TOP_Q_K];
    let keep = top_len.min(AZSHARD_TOP_Q_K);
    for j in 0..keep {
        top_act_idx[j] = top_candidates[j].0;
        top_visits[j] = top_candidates[j].1;
        top_q_u[j] = top_candidates[j].2;
    }

    ChanceSearchOutput {
        best_action,
        selected_action,
        policy_target,
        legal_mask,
        v_mix: v_mix_raw.clamp(0.0, 1.0),
        root_nn_u_raw: root_nn_u,
        root_nn_steps,
        root_features_128: root_feat128,
        simulations: sims,
        top_act_idx,
        top_visits,
        top_q_u,
    }
}

#[inline]
fn legal_actions_and_mask(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    supported_mask: &[bool; NUM_ACTIONS],
) -> ([ExpertAction; NUM_ACTIONS], usize, [bool; NUM_ACTIONS], u64) {
    let mut actions = [ExpertAction::BasicSynthesis; NUM_ACTIONS];
    let mut mask = [false; NUM_ACTIONS];
    let mut bits = 0u64;
    let mut len = 0usize;
    for (i, &act) in ExpertAction::ALL.iter().enumerate() {
        if supported_mask[i] && ExpertSim::is_legal(state, spec, act) {
            mask[i] = true;
            bits |= 1u64 << i;
            actions[len] = act;
            len += 1;
        }
    }
    (actions, len, mask, bits)
}

#[inline]
fn is_instant_break_action(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    act: ExpertAction,
) -> bool {
    let d_cost = ExpertSim::durability_cost(state, act);
    if d_cost == 0 || d_cost < state.durability {
        return false;
    }
    let p_gain = ExpertSim::progress_gain(state, spec, act);
    state.buffs.final_appraisal > 0 || state.progress.saturating_add(p_gain) < spec.max_progress
}

#[inline]
fn is_dominated_search_action(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    act: ExpertAction,
) -> bool {
    // Prune at all search depths (sims > 0):
    // 1. 100%-certain instant-break lethal actions (e.g. 20-dur Groundwork/PreparatoryTouch at dur <= 20)
    // 2. Redundant 0-step FinalAppraisal re-cast while already active
    // 3. Strictly dominated full-durability ImmaculateMend / MasterMend (pure CP burn)
    // 4. Condition-aware lossless dominated WasteNot / WasteNot2 refreshes
    is_instant_break_action(state, spec, act)
        || (act == ExpertAction::FinalAppraisal && state.buffs.final_appraisal > 0)
        || (matches!(act, ExpertAction::ImmaculateMend | ExpertAction::MasterMend)
            && state.durability >= spec.max_durability)
        || is_dominated_waste_not(state, act)
}

#[inline]
fn tree_q_score(q_u: f32, q_comp: f32, q_steps: f32, comp_bonus: f32, lambda: f32) -> f32 {
    q_u + comp_bonus * (1.0 - q_u) * q_comp - lambda * q_steps
}

#[allow(clippy::too_many_arguments)]
fn expand_chance_decision_node(
    state: ExpertState,
    spec: &ExpertRecipeSpec,
    quality_tiers: [u32; 3],
    weights: UtilityWeights,
    step_cost_u: f32,
    horizon_rem: Option<u16>,
    mechanics: &MechanicTags,
    oracle: &dyn PolicyValueOracle,
    supported_mask: &[bool; NUM_ACTIONS],
    feat_ctx: Option<&StaticFeatureContextV1>,
    root_ctx: Option<&IcxvRootContext>,
    pre_encoded_features: Option<&[f32; FEAT_DIM]>,
    max_actions: usize,
    prior_temp: f32,
    safe_mask_override: Option<&[bool; NUM_ACTIONS]>,
    arena: &mut ChancePuctArena,
) -> (usize, f32, f32, f32) {
    let (legal, legal_len, legal_mask_bool, _) =
        legal_actions_and_mask(&state, spec, supported_mask);
    if legal_len == 0 {
        let idx = arena.nodes.len();
        arena.nodes.push(ChanceDecisionNode {
            state,
            visits: 0,
            u_sum: 0.0,
            comp_sum: 0.0,
            steps_sum: 0.0,
            nn_u: 0.0,
            nn_comp: 0.0,
            nn_steps: 0.0,
            edge_start: arena.edges.len() as u32,
            edge_len: 0,
        });
        return (idx, 0.0, 0.0, 0.0);
    }

    let (filtered_actions, filtered_len, mask) = filter_search_actions(
        &state,
        spec,
        &legal,
        legal_len,
        legal_mask_bool,
        safe_mask_override,
    );

    let out = if let Some(feat128) = pre_encoded_features {
        oracle.evaluate_features_with_root(feat128, root_ctx)
    } else {
        let feat128 = oracle.encode_features_128_with_ctx(
            &state,
            spec,
            quality_tiers,
            weights,
            step_cost_u,
            horizon_rem,
            mechanics,
            feat_ctx,
        );
        oracle.evaluate_features_with_root(&feat128, root_ctx)
    };

    let idx = push_decision_node_from_eval(
        state,
        &filtered_actions,
        filtered_len,
        &mask,
        &out.policy_logits,
        out.u_raw,
        out.p_comp,
        out.expected_steps,
        max_actions,
        prior_temp,
        arena,
    );
    (idx, out.u_raw, out.p_comp, out.expected_steps)
}

/// Run explicit Chance-Node + `ProgressFinishOracle` safe-mask PUCT search from `root_state`.
///
/// Uses `select_temp <= 0.05` for greedy argmax selection, or `select_temp > 0.05` for
/// temperature-proportional sampling from the improved search policy (during self-play).
#[allow(clippy::too_many_arguments)]
pub fn chance_puct_search_v1(
    root_state: &ExpertState,
    task: &CurriculumTaskV1,
    oracle: &dyn PolicyValueOracle,
    cfg: &ChancePuctConfig,
    select_temp: f32,
    seed: u64,
) -> Option<ChanceSearchOutput> {
    chance_puct_search_v1_with_ctx(root_state, task, oracle, cfg, select_temp, seed, None, None)
}

#[allow(clippy::too_many_arguments)]
fn chance_puct_search_v1_with_ctx(
    root_state: &ExpertState,
    task: &CurriculumTaskV1,
    oracle: &dyn PolicyValueOracle,
    cfg: &ChancePuctConfig,
    select_temp: f32,
    seed: u64,
    precomputed_feat_ctx: Option<&StaticFeatureContextV1>,
    precomputed_root_ctx: Option<&IcxvRootContext>,
) -> Option<ChanceSearchOutput> {
    TLS_CHANCE_ARENA.with(|cell| {
        if let Ok(mut arena) = cell.try_borrow_mut() {
            chance_puct_search_with_arena(
                &mut arena,
                root_state,
                task,
                oracle,
                cfg,
                select_temp,
                seed,
                precomputed_feat_ctx,
                precomputed_root_ctx,
            )
        } else {
            let mut local = ChancePuctArena::new();
            chance_puct_search_with_arena(
                &mut local,
                root_state,
                task,
                oracle,
                cfg,
                select_temp,
                seed,
                precomputed_feat_ctx,
                precomputed_root_ctx,
            )
        }
    })
}

#[allow(clippy::too_many_arguments)]
fn chance_puct_search_with_arena(
    arena: &mut ChancePuctArena,
    root_state: &ExpertState,
    task: &CurriculumTaskV1,
    oracle: &dyn PolicyValueOracle,
    cfg: &ChancePuctConfig,
    select_temp: f32,
    seed: u64,
    precomputed_feat_ctx: Option<&StaticFeatureContextV1>,
    precomputed_root_ctx: Option<&IcxvRootContext>,
) -> Option<ChanceSearchOutput> {
    let spec = &task.spec;
    if root_state.is_terminal(spec) {
        return None;
    }

    let supported_mask = oracle.supported_action_mask();
    let (legal, legal_len, legal_bool_mask, legal_mask) =
        legal_actions_and_mask(root_state, spec, &supported_mask);
    if legal_len == 0 {
        return None;
    }

    let u_cond = task.step_cost_u.clamp(0.0, 1.0);
    let u_search = u_cond.max(cfg.u_search_min.clamp(0.0, 1.0));
    let lambda = lambda_from_u(u_search);
    let goal_q = task.quality_goal();
    let quality_met = root_state.quality >= goal_q;
    let oracle_horizon = cfg
        .horizon_rem
        .map(|h| h.min(u16::from(UNLIMITED_FINISH_HORIZON)) as u8)
        .unwrap_or(UNLIMITED_FINISH_HORIZON);

    // Reuse caller's per-episode StaticFeatureContextV1 or construct once per search root
    // so every leaf evaluation skips per-recipe static precomputation.
    let owned_feat_ctx = if precomputed_feat_ctx.is_none() {
        oracle.prepare_feature_context(
            spec,
            task.quality_tiers,
            task.utility_weights,
            u_cond,
            cfg.horizon_rem.is_some(),
        )
    } else {
        None
    };
    let feat_ctx_ref = precomputed_feat_ctx.or(owned_feat_ctx.as_ref());

    // Encode root features once and reuse episode-level FiLM context (0 per-step FiLM overhead!)
    let root_feat128 = oracle.encode_features_128_with_ctx(
        root_state,
        spec,
        task.quality_tiers,
        task.utility_weights,
        u_cond,
        cfg.horizon_rem,
        &task.mechanics,
        feat_ctx_ref,
    );
    let owned_root_ctx = if precomputed_root_ctx.is_none() {
        oracle.prepare_root(&root_feat128)
    } else {
        None
    };
    let root_ctx_ref = precomputed_root_ctx.or(owned_root_ctx.as_ref());

    // Root ProgressFinishOracle safe-action mask (zero-allocation stack variant):
    let use_root_oracle = quality_met
        || root_state.durability <= 10
        || cfg.horizon_rem.is_some_and(|r| r <= 8)
        || (cfg.sims > 0 && root_state.durability <= 20 && root_state.cp <= 160);
    let root_safe_stack = use_root_oracle.then(|| {
        with_training_finish_oracle(|o| {
            let (_, _, mask, has_safe) = o.safe_action_mask_stack(root_state, spec, oracle_horizon);
            (mask, has_safe)
        })
    });
    let root_safe_mask = root_safe_stack
        .as_ref()
        .filter(|(_, has_safe)| *has_safe)
        .map(|(mask, _)| mask);

    // Pure-oracle fast path (`sims == 0` or only 1 legal action)
    if cfg.sims == 0 || legal_len == 1 {
        let out = oracle.evaluate_features_with_root(&root_feat128, root_ctx_ref);
        let mut active_mask = legal_bool_mask;
        let fa_idx = action_index(ExpertAction::FinalAppraisal);
        if root_state.buffs.final_appraisal > 0
            && active_mask[fa_idx]
            && active_mask.iter().filter(|&&m| m).count() > 1
        {
            active_mask[fa_idx] = false;
        }
        if let Some(sm) = root_safe_mask {
            let mut any = false;
            let mut inter = [false; NUM_ACTIONS];
            for i in 0..NUM_ACTIONS {
                if active_mask[i] && sm[i] {
                    inter[i] = true;
                    any = true;
                }
            }
            if any {
                active_mask = inter;
            }
        }
        let mut logits = [f32::NEG_INFINITY; NUM_ACTIONS];
        for i in 0..NUM_ACTIONS {
            if active_mask[i] {
                logits[i] = out.policy_logits[i];
            }
        }
        let (probs, _) = masked_log_softmax(&logits, &active_mask);
        let mut best_act = legal[0];
        let mut best_p = -1.0f32;
        let mut policy_target = [0.0f32; ACT_DIM];
        for i in 0..NUM_ACTIONS {
            if active_mask[i] {
                policy_target[i] = probs[i];
                if probs[i] > best_p {
                    best_p = probs[i];
                    best_act = ExpertAction::ALL[i];
                }
            }
        }
        return Some(ChanceSearchOutput {
            best_action: best_act,
            selected_action: best_act,
            policy_target,
            legal_mask,
            v_mix: out.u_raw,
            root_nn_u_raw: out.u_raw,
            root_nn_steps: out.expected_steps,
            root_features_128: root_feat128,
            simulations: 0,
            top_act_idx: [AZSHARD_EMPTY_ACTION_IDX; AZSHARD_TOP_Q_K],
            top_visits: [0; AZSHARD_TOP_Q_K],
            top_q_u: [0.0; AZSHARD_TOP_Q_K],
        });
    }

    let mut rng = FastRng::new(seed);
    arena.reset();

    // Root ALWAYS expands 100% of legal safe actions (no raw-prior Top-K truncation!).
    let (root_idx, root_nn_u, root_nn_comp, root_nn_steps) = expand_chance_decision_node(
        *root_state,
        spec,
        task.quality_tiers,
        task.utility_weights,
        u_cond,
        cfg.horizon_rem,
        &task.mechanics,
        oracle,
        &supported_mask,
        feat_ctx_ref,
        root_ctx_ref,
        Some(&root_feat128),
        usize::MAX,
        cfg.root_prior_temp,
        root_safe_mask,
        arena,
    );
    arena.nodes[root_idx].visits = 1;
    arena.nodes[root_idx].u_sum = root_nn_u;
    arena.nodes[root_idx].comp_sum = root_nn_comp;
    arena.nodes[root_idx].steps_sum = root_nn_steps;

    let root_e_start = arena.nodes[root_idx].edge_start as usize;
    let root_e_len = usize::from(arena.nodes[root_idx].edge_len);
    let root_e_end = root_e_start + root_e_len;

    // Snapshot clean (un-noised) root priors/log-probs BEFORE mixing Dirichlet exploration noise
    // so `v_mix` and `pi_improved` never get polluted by root exploration noise.
    let mut clean_root_priors = [0.0f32; NUM_ACTIONS];
    let mut clean_root_log_probs = [0.0f32; NUM_ACTIONS];
    for (i, edge) in arena.edges[root_e_start..root_e_end].iter().enumerate() {
        clean_root_priors[i] = edge.prior;
        clean_root_log_probs[i] = edge.log_prob;
    }

    if root_e_len > 1 && cfg.root_dirichlet_alpha > 0.0 && cfg.root_dirichlet_eps > 0.0 {
        let eps = cfg.root_dirichlet_eps.clamp(0.0, 0.75);
        let mut noise = [0.0f32; NUM_ACTIONS];
        let mut sum_n = 0.0f32;
        for slot in &mut noise[..root_e_len] {
            let g = sample_gamma(cfg.root_dirichlet_alpha, &mut rng);
            *slot = g;
            sum_n += g;
        }
        if sum_n > 1e-8 {
            let inv_sum = 1.0 / sum_n;
            for (edge, &n) in arena.edges[root_e_start..root_e_end]
                .iter_mut()
                .zip(noise[..root_e_len].iter())
            {
                edge.prior = (1.0 - eps) * edge.prior + eps * (n * inv_sum);
            }
        }
    }

    let mut branch_buf = [StepBranch {
        prob: 0.0,
        succeeded: true,
        state: *root_state,
    }; 22];
    let mut sims = 0u32;
    while sims < cfg.sims && arena.nodes.len() < 16_384 {
        arena.path.clear();
        let mut cur_idx = root_idx;
        let mut adv_used_in_tree = 0u16;

        let (leaf_u, leaf_comp, leaf_steps) = loop {
            let cur_state = arena.nodes[cur_idx].state;
            if cur_state.is_terminal(spec) {
                let r = unified_terminal_reward(
                    &cur_state,
                    spec,
                    task.quality_tiers,
                    task.utility_weights,
                );
                let is_comp = cur_state.is_completed(spec);
                let c = if is_comp { 1.0 } else { 0.0 };
                let s_pen = if is_comp {
                    0.0
                } else {
                    cfg.broken_penalty_steps
                };
                break (r, c, s_pen);
            }
            if let Some(h_rem) = cfg.horizon_rem
                && adv_used_in_tree >= h_rem
            {
                break (0.0, 0.0, cfg.broken_penalty_steps);
            }
            if arena.path.len() >= cfg.max_depth {
                let n = &arena.nodes[cur_idx];
                break (n.nn_u, n.nn_comp, n.nn_steps);
            }

            let e_start = arena.nodes[cur_idx].edge_start as usize;
            let e_len = usize::from(arena.nodes[cur_idx].edge_len);
            if e_len == 0 {
                break (0.0, 0.0, cfg.broken_penalty_steps);
            }

            let cur_node = &arena.nodes[cur_idx];
            let parent_visits = cur_node.visits.max(1);
            let pv_f = parent_visits as f32;
            let parent_score = tree_q_score(
                cur_node.u_sum / pv_f,
                cur_node.comp_sum / pv_f,
                cur_node.steps_sum / pv_f,
                cfg.comp_bonus,
                lambda,
            );
            let fpu_q = parent_score - cfg.fpu_reduction;
            let c_sqrt_n = cfg.c_puct * pv_f.sqrt();

            let mut best_edge_abs = e_start;
            let mut best_puct = f32::NEG_INFINITY;
            for (ei, edge) in arena.edges[e_start..e_start + e_len].iter().enumerate() {
                let q = if edge.visits == 0 {
                    fpu_q
                } else {
                    let ev_f = edge.visits as f32;
                    tree_q_score(
                        edge.u_sum / ev_f,
                        edge.comp_sum / ev_f,
                        edge.steps_sum / ev_f,
                        cfg.comp_bonus,
                        lambda,
                    )
                };
                let score = q + c_sqrt_n * edge.prior / (1.0 + edge.visits as f32);
                if score > best_puct {
                    best_puct = score;
                    best_edge_abs = e_start + ei;
                }
            }

            arena.path.push((cur_idx, best_edge_abs));
            let action = arena.edges[best_edge_abs].action;
            if action.advances_step() {
                adv_used_in_tree = adv_used_in_tree.saturating_add(1);
            }

            // Lazily expand and cache explicit Chance-Node branches with zero heap allocation
            if arena.edges[best_edge_abs].branch_len == 0 {
                let b_len = ExpertSim::expand_chance_branches_into(
                    &cur_state,
                    spec,
                    action,
                    &mut branch_buf,
                );
                if b_len == 0 {
                    break (0.0, 0.0, cfg.broken_penalty_steps);
                }
                let b_start = arena.branches.len() as u32;
                let cap = b_len.min(u8::MAX as usize);
                for br in &branch_buf[..cap] {
                    arena.branches.push(ChanceOutcomeSlot {
                        prob: br.prob,
                        next_state: br.state,
                        child_node: NO_NODE,
                    });
                }
                arena.edges[best_edge_abs].branch_start = b_start;
                arena.edges[best_edge_abs].branch_len = cap as u8;
            }

            // Sample one explicit Chance-Node branch proportional to exact transition probability
            let b_start = arena.edges[best_edge_abs].branch_start as usize;
            let b_len = usize::from(arena.edges[best_edge_abs].branch_len);
            let picked_slot_idx = if b_len == 1 {
                b_start
            } else {
                let roll = rng.next_f32();
                let mut acc = 0.0f32;
                let mut chosen = b_start + b_len - 1;
                for i in 0..b_len {
                    acc += arena.branches[b_start + i].prob;
                    if roll < acc {
                        chosen = b_start + i;
                        break;
                    }
                }
                chosen
            };

            let next_state = arena.branches[picked_slot_idx].next_state;
            if next_state.is_terminal(spec) {
                let r = unified_terminal_reward(
                    &next_state,
                    spec,
                    task.quality_tiers,
                    task.utility_weights,
                );
                let is_comp = next_state.is_completed(spec);
                let c = if is_comp { 1.0 } else { 0.0 };
                let s_pen = if is_comp {
                    0.0
                } else {
                    cfg.broken_penalty_steps
                };
                break (r, c, s_pen);
            }
            // Horizon exhausted without completing -> immediate terminal failure (0.0),
            // never expand & back up an NN estimate past the finite horizon cap!
            if let Some(h_rem) = cfg.horizon_rem
                && adv_used_in_tree >= h_rem
            {
                break (0.0, 0.0, cfg.broken_penalty_steps);
            }

            let existing = arena.branches[picked_slot_idx].child_node;
            if existing != NO_NODE {
                cur_idx = existing as usize;
            } else {
                // Interior low-margin safety check via ProgressFinishOracle (zero-alloc stack)
                let rem_h_u16 = cfg.horizon_rem.map(|h| h.saturating_sub(adv_used_in_tree));
                let rem_h_u8 = rem_h_u16.map(|h| h.min(u16::from(UNLIMITED_FINISH_HORIZON)) as u8);
                let interior_safe =
                    is_low_margin_for_finish(&next_state, spec, rem_h_u8).then(|| {
                        with_training_finish_oracle(|o| {
                            let (_, _, mask, has_safe) = o.safe_action_mask_stack(
                                &next_state,
                                spec,
                                rem_h_u8.unwrap_or(UNLIMITED_FINISH_HORIZON),
                            );
                            (mask, has_safe)
                        })
                    });
                let interior_mask = interior_safe
                    .as_ref()
                    .filter(|(_, has_safe)| *has_safe)
                    .map(|(mask, _)| mask);

                let (child_idx, child_u, child_comp, child_steps) = expand_chance_decision_node(
                    next_state,
                    spec,
                    task.quality_tiers,
                    task.utility_weights,
                    u_cond,
                    rem_h_u16,
                    &task.mechanics,
                    oracle,
                    &supported_mask,
                    feat_ctx_ref,
                    root_ctx_ref,
                    None,
                    cfg.max_actions_per_node,
                    1.0,
                    interior_mask,
                    arena,
                );
                arena.branches[picked_slot_idx].child_node = child_idx as u32;
                arena.nodes[child_idx].visits = 1;
                arena.nodes[child_idx].u_sum = child_u;
                arena.nodes[child_idx].comp_sum = child_comp;
                arena.nodes[child_idx].steps_sum = child_steps;
                break (child_u, child_comp, child_steps);
            }
        };

        backup_search_path(arena, root_idx, leaf_u, leaf_comp, leaf_steps);
        sims += 1;
    }

    Some(finalize_root_search(
        arena,
        root_idx,
        &clean_root_priors,
        &clean_root_log_probs,
        root_nn_u,
        root_nn_comp,
        root_nn_steps,
        root_feat128,
        legal_mask,
        cfg,
        lambda,
        select_temp,
        sims,
        &mut rng,
    ))
}

// ═══════════════════════════════════════════════════════════════════════════
// Lossless B=8 Cross-Episode Multi-Root FiLM Lockstep Search Engine
// ═══════════════════════════════════════════════════════════════════════════

const MAX_LOCKSTEP_BATCH: usize = 8;

enum PendingEvalTarget {
    None,
    PureFastPath {
        active_mask: [bool; NUM_ACTIONS],
    },
    RootNode {
        filtered_actions: [ExpertAction; NUM_ACTIONS],
        filtered_len: usize,
        mask: [bool; NUM_ACTIONS],
    },
    InteriorLeaf {
        state: ExpertState,
        parent_branch_slot: usize,
        filtered_actions: [ExpertAction; NUM_ACTIONS],
        filtered_len: usize,
        mask: [bool; NUM_ACTIONS],
    },
}

#[allow(clippy::large_enum_variant)]
enum StepProgress {
    NeedsEval,
    Finished(ChanceSearchOutput),
}

/// Reusable per-slot search state machine with an isolated `ChancePuctArena` and dedicated
/// `ProgressFinishOracle::new_for_training()` (zero cross-episode oracle cache thrashing,
/// zero virtual loss, mathematically equivalent to `chance_puct_search_with_arena`).
struct StepSearchMachine {
    arena: ChancePuctArena,
    finish_oracle: ProgressFinishOracle,
    cfg: ChancePuctConfig,
    select_temp: f32,
    rng: FastRng,
    lambda: f32,
    legal_mask: u64,
    legal_first: ExpertAction,
    root_state: Option<ExpertState>,
    root_feat128: [f32; FEAT_DIM],
    root_idx: usize,
    root_nn_u: f32,
    root_nn_comp: f32,
    root_nn_steps: f32,
    clean_root_priors: [f32; NUM_ACTIONS],
    clean_root_log_probs: [f32; NUM_ACTIONS],
    sims_done: u32,
    pending_features: [f32; FEAT_DIM],
    pending_legal_mask_u64: u64,
    pending_target: PendingEvalTarget,
}

impl StepSearchMachine {
    fn new() -> Self {
        Self {
            arena: ChancePuctArena::new(),
            finish_oracle: ProgressFinishOracle::new_for_training(),
            cfg: ChancePuctConfig::default(),
            select_temp: 0.0,
            rng: FastRng::new(1),
            lambda: 0.0,
            legal_mask: 0,
            legal_first: ExpertAction::BasicSynthesis,
            root_state: None,
            root_feat128: [0.0; FEAT_DIM],
            root_idx: 0,
            root_nn_u: 0.0,
            root_nn_comp: 0.0,
            root_nn_steps: 0.0,
            clean_root_priors: [0.0; NUM_ACTIONS],
            clean_root_log_probs: [0.0; NUM_ACTIONS],
            sims_done: 0,
            pending_features: [0.0; FEAT_DIM],
            pending_legal_mask_u64: 0,
            pending_target: PendingEvalTarget::None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn start_step(
        &mut self,
        root_state: &ExpertState,
        task: &CurriculumTaskV1,
        feat_ctx: &StaticFeatureContextV1,
        supported_mask: &[bool; NUM_ACTIONS],
        cfg: &ChancePuctConfig,
        select_temp: f32,
        search_seed: u64,
    ) -> Option<StepProgress> {
        let spec = &task.spec;
        if root_state.is_terminal(spec) {
            return None;
        }
        let (legal, legal_len, legal_bool_mask, legal_mask) =
            legal_actions_and_mask(root_state, spec, supported_mask);
        if legal_len == 0 {
            return None;
        }

        let u_cond = task.step_cost_u.clamp(0.0, 1.0);
        let u_search = u_cond.max(cfg.u_search_min.clamp(0.0, 1.0));
        self.cfg = *cfg;
        self.select_temp = select_temp;
        self.lambda = lambda_from_u(u_search);
        self.legal_mask = legal_mask;
        self.legal_first = legal[0];
        self.root_state = Some(*root_state);
        self.root_feat128 = feat_ctx.encode_state(root_state, cfg.horizon_rem);

        let goal_q = task.quality_goal();
        let quality_met = root_state.quality >= goal_q;
        let oracle_horizon = cfg
            .horizon_rem
            .map(|h| h.min(u16::from(UNLIMITED_FINISH_HORIZON)) as u8)
            .unwrap_or(UNLIMITED_FINISH_HORIZON);
        let use_root_oracle = quality_met
            || root_state.durability <= 10
            || cfg.horizon_rem.is_some_and(|r| r <= 8)
            || (cfg.sims > 0 && root_state.durability <= 20 && root_state.cp <= 160);
        let root_safe_stack = use_root_oracle.then(|| {
            let (_, _, mask, has_safe) =
                self.finish_oracle
                    .safe_action_mask_stack(root_state, spec, oracle_horizon);
            (mask, has_safe)
        });
        let root_safe_mask = root_safe_stack
            .as_ref()
            .filter(|(_, has_safe)| *has_safe)
            .map(|(mask, _)| mask);

        if cfg.sims == 0 || legal_len == 1 {
            let mut active_mask = legal_bool_mask;
            let fa_idx = action_index(ExpertAction::FinalAppraisal);
            if root_state.buffs.final_appraisal > 0
                && active_mask[fa_idx]
                && active_mask.iter().filter(|&&m| m).count() > 1
            {
                active_mask[fa_idx] = false;
            }
            if let Some(sm) = root_safe_mask {
                let mut any = false;
                let mut inter = [false; NUM_ACTIONS];
                for i in 0..NUM_ACTIONS {
                    if active_mask[i] && sm[i] {
                        inter[i] = true;
                        any = true;
                    }
                }
                if any {
                    active_mask = inter;
                }
            }
            self.pending_features = self.root_feat128;
            self.pending_legal_mask_u64 = mask_bool_to_u64(&active_mask);
            self.pending_target = PendingEvalTarget::PureFastPath { active_mask };
            return Some(StepProgress::NeedsEval);
        }

        let (filtered_actions, filtered_len, mask) = filter_search_actions(
            root_state,
            spec,
            &legal,
            legal_len,
            legal_bool_mask,
            root_safe_mask,
        );
        self.rng = FastRng::new(search_seed);
        self.arena.reset();
        self.sims_done = 0;
        self.pending_features = self.root_feat128;
        self.pending_legal_mask_u64 = mask_bool_to_u64(&mask);
        self.pending_target = PendingEvalTarget::RootNode {
            filtered_actions,
            filtered_len,
            mask,
        };
        Some(StepProgress::NeedsEval)
    }

    fn receive_eval_and_advance(
        &mut self,
        eval: FastSearchOutput,
        task: &CurriculumTaskV1,
        feat_ctx: &StaticFeatureContextV1,
        supported_mask: &[bool; NUM_ACTIONS],
    ) -> StepProgress {
        let target = std::mem::replace(&mut self.pending_target, PendingEvalTarget::None);
        match target {
            PendingEvalTarget::None => {
                unreachable!("receive_eval_and_advance called without pending eval")
            }
            PendingEvalTarget::PureFastPath { active_mask } => {
                let mut logits = [f32::NEG_INFINITY; NUM_ACTIONS];
                for i in 0..NUM_ACTIONS {
                    if active_mask[i] {
                        logits[i] = eval.policy_logits[i];
                    }
                }
                let (probs, _) = masked_log_softmax(&logits, &active_mask);
                let mut best_act = self.legal_first;
                let mut best_p = -1.0f32;
                let mut policy_target = [0.0f32; ACT_DIM];
                for i in 0..NUM_ACTIONS {
                    if active_mask[i] {
                        policy_target[i] = probs[i];
                        if probs[i] > best_p {
                            best_p = probs[i];
                            best_act = ExpertAction::ALL[i];
                        }
                    }
                }
                StepProgress::Finished(ChanceSearchOutput {
                    best_action: best_act,
                    selected_action: best_act,
                    policy_target,
                    legal_mask: self.legal_mask,
                    v_mix: eval.u_mean,
                    root_nn_u_raw: eval.u_mean,
                    root_nn_steps: eval.steps_mean,
                    root_features_128: self.root_feat128,
                    simulations: 0,
                    top_act_idx: [AZSHARD_EMPTY_ACTION_IDX; AZSHARD_TOP_Q_K],
                    top_visits: [0; AZSHARD_TOP_Q_K],
                    top_q_u: [0.0; AZSHARD_TOP_Q_K],
                })
            }
            PendingEvalTarget::RootNode {
                filtered_actions,
                filtered_len,
                mask,
            } => {
                let root_state = self.root_state.expect("root_state set in start_step");
                let root_idx = push_decision_node_from_eval(
                    root_state,
                    &filtered_actions,
                    filtered_len,
                    &mask,
                    &eval.policy_logits,
                    eval.u_mean,
                    eval.p_comp,
                    eval.steps_mean,
                    usize::MAX,
                    self.cfg.root_prior_temp,
                    &mut self.arena,
                );
                self.root_idx = root_idx;
                self.root_nn_u = eval.u_mean;
                self.root_nn_comp = eval.p_comp;
                self.root_nn_steps = eval.steps_mean;
                self.arena.nodes[root_idx].visits = 1;
                self.arena.nodes[root_idx].u_sum = eval.u_mean;
                self.arena.nodes[root_idx].comp_sum = eval.p_comp;
                self.arena.nodes[root_idx].steps_sum = eval.steps_mean;

                let root_e_start = self.arena.nodes[root_idx].edge_start as usize;
                let root_e_len = usize::from(self.arena.nodes[root_idx].edge_len);
                let root_e_end = root_e_start + root_e_len;

                for (i, edge) in self.arena.edges[root_e_start..root_e_end]
                    .iter()
                    .enumerate()
                {
                    self.clean_root_priors[i] = edge.prior;
                    self.clean_root_log_probs[i] = edge.log_prob;
                }

                if root_e_len > 1
                    && self.cfg.root_dirichlet_alpha > 0.0
                    && self.cfg.root_dirichlet_eps > 0.0
                {
                    let eps = self.cfg.root_dirichlet_eps.clamp(0.0, 0.75);
                    let mut noise = [0.0f32; NUM_ACTIONS];
                    let mut sum_n = 0.0f32;
                    for slot in &mut noise[..root_e_len] {
                        let g = sample_gamma(self.cfg.root_dirichlet_alpha, &mut self.rng);
                        *slot = g;
                        sum_n += g;
                    }
                    if sum_n > 1e-8 {
                        let inv_sum = 1.0 / sum_n;
                        for (edge, &n) in self.arena.edges[root_e_start..root_e_end]
                            .iter_mut()
                            .zip(noise[..root_e_len].iter())
                        {
                            edge.prior = (1.0 - eps) * edge.prior + eps * (n * inv_sum);
                        }
                    }
                }
                self.run_simulations_until_leaf_or_done(task, feat_ctx, supported_mask)
            }
            PendingEvalTarget::InteriorLeaf {
                state,
                parent_branch_slot,
                filtered_actions,
                filtered_len,
                mask,
            } => {
                let child_idx = push_decision_node_from_eval(
                    state,
                    &filtered_actions,
                    filtered_len,
                    &mask,
                    &eval.policy_logits,
                    eval.u_mean,
                    eval.p_comp,
                    eval.steps_mean,
                    self.cfg.max_actions_per_node,
                    1.0,
                    &mut self.arena,
                );
                self.arena.branches[parent_branch_slot].child_node = child_idx as u32;
                self.arena.nodes[child_idx].visits = 1;
                self.arena.nodes[child_idx].u_sum = eval.u_mean;
                self.arena.nodes[child_idx].comp_sum = eval.p_comp;
                self.arena.nodes[child_idx].steps_sum = eval.steps_mean;
                backup_search_path(
                    &mut self.arena,
                    self.root_idx,
                    eval.u_mean,
                    eval.p_comp,
                    eval.steps_mean,
                );
                self.sims_done += 1;
                self.run_simulations_until_leaf_or_done(task, feat_ctx, supported_mask)
            }
        }
    }

    fn run_simulations_until_leaf_or_done(
        &mut self,
        task: &CurriculumTaskV1,
        feat_ctx: &StaticFeatureContextV1,
        supported_mask: &[bool; NUM_ACTIONS],
    ) -> StepProgress {
        let spec = &task.spec;
        let root_state = self.root_state.expect("root_state set in start_step");
        let mut branch_buf = [StepBranch {
            prob: 0.0,
            succeeded: true,
            state: root_state,
        }; 22];

        while self.sims_done < self.cfg.sims && self.arena.nodes.len() < 16_384 {
            self.arena.path.clear();
            let mut cur_idx = self.root_idx;
            let mut adv_used_in_tree = 0u16;

            let immediate_leaf: Option<(f32, f32, f32)> = loop {
                let cur_state = self.arena.nodes[cur_idx].state;
                if cur_state.is_terminal(spec) {
                    let r = unified_terminal_reward(
                        &cur_state,
                        spec,
                        task.quality_tiers,
                        task.utility_weights,
                    );
                    let is_comp = cur_state.is_completed(spec);
                    break Some((
                        r,
                        if is_comp { 1.0 } else { 0.0 },
                        if is_comp {
                            0.0
                        } else {
                            self.cfg.broken_penalty_steps
                        },
                    ));
                }
                if let Some(h_rem) = self.cfg.horizon_rem
                    && adv_used_in_tree >= h_rem
                {
                    break Some((0.0, 0.0, self.cfg.broken_penalty_steps));
                }
                if self.arena.path.len() >= self.cfg.max_depth {
                    let n = &self.arena.nodes[cur_idx];
                    break Some((n.nn_u, n.nn_comp, n.nn_steps));
                }

                let e_start = self.arena.nodes[cur_idx].edge_start as usize;
                let e_len = usize::from(self.arena.nodes[cur_idx].edge_len);
                if e_len == 0 {
                    break Some((0.0, 0.0, self.cfg.broken_penalty_steps));
                }

                let cur_node = &self.arena.nodes[cur_idx];
                let parent_visits = cur_node.visits.max(1);
                let pv_f = parent_visits as f32;
                let parent_score = tree_q_score(
                    cur_node.u_sum / pv_f,
                    cur_node.comp_sum / pv_f,
                    cur_node.steps_sum / pv_f,
                    self.cfg.comp_bonus,
                    self.lambda,
                );
                let fpu_q = parent_score - self.cfg.fpu_reduction;
                let c_sqrt_n = self.cfg.c_puct * pv_f.sqrt();

                let mut best_edge_abs = e_start;
                let mut best_puct = f32::NEG_INFINITY;
                for (ei, edge) in self.arena.edges[e_start..e_start + e_len]
                    .iter()
                    .enumerate()
                {
                    let q = if edge.visits == 0 {
                        fpu_q
                    } else {
                        let ev_f = edge.visits as f32;
                        tree_q_score(
                            edge.u_sum / ev_f,
                            edge.comp_sum / ev_f,
                            edge.steps_sum / ev_f,
                            self.cfg.comp_bonus,
                            self.lambda,
                        )
                    };
                    let score = q + c_sqrt_n * edge.prior / (1.0 + edge.visits as f32);
                    if score > best_puct {
                        best_puct = score;
                        best_edge_abs = e_start + ei;
                    }
                }

                self.arena.path.push((cur_idx, best_edge_abs));
                let action = self.arena.edges[best_edge_abs].action;
                if action.advances_step() {
                    adv_used_in_tree = adv_used_in_tree.saturating_add(1);
                }

                if self.arena.edges[best_edge_abs].branch_len == 0 {
                    let b_len = ExpertSim::expand_chance_branches_into(
                        &cur_state,
                        spec,
                        action,
                        &mut branch_buf,
                    );
                    if b_len == 0 {
                        break Some((0.0, 0.0, self.cfg.broken_penalty_steps));
                    }
                    let b_start = self.arena.branches.len() as u32;
                    let cap = b_len.min(u8::MAX as usize);
                    for br in &branch_buf[..cap] {
                        self.arena.branches.push(ChanceOutcomeSlot {
                            prob: br.prob,
                            next_state: br.state,
                            child_node: NO_NODE,
                        });
                    }
                    self.arena.edges[best_edge_abs].branch_start = b_start;
                    self.arena.edges[best_edge_abs].branch_len = cap as u8;
                }

                let b_start = self.arena.edges[best_edge_abs].branch_start as usize;
                let b_len = usize::from(self.arena.edges[best_edge_abs].branch_len);
                let picked_slot_idx = if b_len == 1 {
                    b_start
                } else {
                    let roll = self.rng.next_f32();
                    let mut acc = 0.0f32;
                    let mut chosen = b_start + b_len - 1;
                    for i in 0..b_len {
                        acc += self.arena.branches[b_start + i].prob;
                        if roll < acc {
                            chosen = b_start + i;
                            break;
                        }
                    }
                    chosen
                };

                let next_state = self.arena.branches[picked_slot_idx].next_state;
                if next_state.is_terminal(spec) {
                    let r = unified_terminal_reward(
                        &next_state,
                        spec,
                        task.quality_tiers,
                        task.utility_weights,
                    );
                    let is_comp = next_state.is_completed(spec);
                    break Some((
                        r,
                        if is_comp { 1.0 } else { 0.0 },
                        if is_comp {
                            0.0
                        } else {
                            self.cfg.broken_penalty_steps
                        },
                    ));
                }
                if let Some(h_rem) = self.cfg.horizon_rem
                    && adv_used_in_tree >= h_rem
                {
                    break Some((0.0, 0.0, self.cfg.broken_penalty_steps));
                }

                let existing = self.arena.branches[picked_slot_idx].child_node;
                if existing != NO_NODE {
                    cur_idx = existing as usize;
                } else {
                    let rem_h_u16 = self
                        .cfg
                        .horizon_rem
                        .map(|h| h.saturating_sub(adv_used_in_tree));
                    let rem_h_u8 =
                        rem_h_u16.map(|h| h.min(u16::from(UNLIMITED_FINISH_HORIZON)) as u8);
                    let interior_safe =
                        is_low_margin_for_finish(&next_state, spec, rem_h_u8).then(|| {
                            let (_, _, mask, has_safe) = self.finish_oracle.safe_action_mask_stack(
                                &next_state,
                                spec,
                                rem_h_u8.unwrap_or(UNLIMITED_FINISH_HORIZON),
                            );
                            (mask, has_safe)
                        });
                    let interior_mask = interior_safe
                        .as_ref()
                        .filter(|(_, has_safe)| *has_safe)
                        .map(|(mask, _)| mask);

                    let (legal, legal_len, legal_bool_mask, _) =
                        legal_actions_and_mask(&next_state, spec, supported_mask);
                    if legal_len == 0 {
                        let child_idx = self.arena.nodes.len();
                        self.arena.nodes.push(ChanceDecisionNode {
                            state: next_state,
                            visits: 1,
                            u_sum: 0.0,
                            comp_sum: 0.0,
                            steps_sum: 0.0,
                            nn_u: 0.0,
                            nn_comp: 0.0,
                            nn_steps: 0.0,
                            edge_start: self.arena.edges.len() as u32,
                            edge_len: 0,
                        });
                        self.arena.branches[picked_slot_idx].child_node = child_idx as u32;
                        break Some((0.0, 0.0, 0.0));
                    }

                    let (filtered_actions, filtered_len, mask) = filter_search_actions(
                        &next_state,
                        spec,
                        &legal,
                        legal_len,
                        legal_bool_mask,
                        interior_mask,
                    );
                    self.pending_features = feat_ctx.encode_state(&next_state, rem_h_u16);
                    self.pending_legal_mask_u64 = mask_bool_to_u64(&mask);
                    self.pending_target = PendingEvalTarget::InteriorLeaf {
                        state: next_state,
                        parent_branch_slot: picked_slot_idx,
                        filtered_actions,
                        filtered_len,
                        mask,
                    };
                    break None;
                }
            };

            if let Some((leaf_u, leaf_comp, leaf_steps)) = immediate_leaf {
                backup_search_path(
                    &mut self.arena,
                    self.root_idx,
                    leaf_u,
                    leaf_comp,
                    leaf_steps,
                );
                self.sims_done += 1;
            } else {
                return StepProgress::NeedsEval;
            }
        }

        StepProgress::Finished(finalize_root_search(
            &self.arena,
            self.root_idx,
            &self.clean_root_priors,
            &self.clean_root_log_probs,
            self.root_nn_u,
            self.root_nn_comp,
            self.root_nn_steps,
            self.root_feat128,
            self.legal_mask,
            &self.cfg,
            self.lambda,
            self.select_temp,
            self.sims_done,
            &mut self.rng,
        ))
    }
}

/// Dispatch `n ∈ 1..=8` pending evaluations across independent FiLM root contexts using
/// `IcxvModel::infer_batch_packed_fast_search` with graceful `8 -> 4 -> 1` tail backoff.
#[inline]
fn dispatch_packed_fast_search_batch(
    model: &IcxvModel,
    root_ctxs: &[&IcxvRootContext],
    features: &[&[f32]],
    legal_masks: &[u64],
    out: &mut [FastSearchOutput; MAX_LOCKSTEP_BATCH],
) {
    let n = root_ctxs.len();
    debug_assert!(n > 0 && n <= MAX_LOCKSTEP_BATCH);
    if n == 8 {
        let rc: [&IcxvRootContext; 8] = std::array::from_fn(|i| root_ctxs[i]);
        let ft: [&[f32]; 8] = std::array::from_fn(|i| features[i]);
        let lm: [u64; 8] = std::array::from_fn(|i| legal_masks[i]);
        let res = model.infer_batch_packed_fast_search::<8>(&rc, &ft, &lm);
        out.copy_from_slice(&res);
        return;
    }
    let mut off = 0usize;
    while n - off >= 4 {
        let rc: [&IcxvRootContext; 4] = std::array::from_fn(|i| root_ctxs[off + i]);
        let ft: [&[f32]; 4] = std::array::from_fn(|i| features[off + i]);
        let lm: [u64; 4] = std::array::from_fn(|i| legal_masks[off + i]);
        let res = model.infer_batch_packed_fast_search::<4>(&rc, &ft, &lm);
        out[off..off + 4].copy_from_slice(&res);
        off += 4;
    }
    while off < n {
        let res = model.infer_batch_packed_fast_search::<1>(
            &[root_ctxs[off]],
            &[features[off]],
            &[legal_masks[off]],
        );
        out[off] = res[0];
        off += 1;
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Multi-Thread Playout-Cap Self-Play Actor + Trajectory Storage + Reanalyze
// ═══════════════════════════════════════════════════════════════════════════

/// Configuration for multi-thread KataGo Playout-Cap self-play (`actor-v1`).
#[derive(Debug, Clone)]
pub struct ActorV1Config {
    pub episodes: usize,
    pub num_threads: usize,
    /// Probability of running a full-cap search on each turn (KataGo default: `0.25`).
    pub full_search_prob: f32,
    /// Simulations per step on full-cap turns (`is_full_search = 1`, default: `384`).
    pub full_sims: u32,
    /// Simulations per step on fast-cap turns (`is_full_search = 0`, default: `48`).
    pub fast_sims: u32,
    /// Completed-Q transformation scale (default: `0.30`).
    pub c_scale: f32,
    /// Search-internal anti-stalling step-cost floor `u_search = u_cond.max(u_search_min)` (default: `0.18`).
    pub u_search_min: f32,
    /// Sample weight for full-search records (default: `1.0`).
    pub full_sample_weight: f32,
    /// Sample weight for fast-search records (default: `1.0`; policy loss masked via `is_full_search`).
    pub fast_sample_weight: f32,
    /// Weight multiplier applied to non-completed (busted) self-play trajectories (default: `1.0`
    /// so value/steps/aux heads have ZERO Bayesian shift; policy-only downweighting of broken
    /// trajectories is performed in Python `compute_v1_loss` via `broken_policy_weight` on `p_comp`).
    pub busted_sample_weight: f32,
    /// When `true`, runs unbiased on-policy value-calibration rollouts (no Dirichlet noise,
    /// greedy `select_temp = 0.0`, `broken_penalty_steps = 0.0`, `comp_bonus = 0.0`, `u_search_min = 0.0`, `sample_weight = 1.0`).
    pub on_policy_calib: bool,
    /// Base seed for deterministic multi-episode self-play.
    pub seed: u64,
    /// Cross-episode multi-root FiLM lockstep micro-batch size for `ICXV` models (`1`, `4`, or `8`, default `8`).
    pub batch_size: usize,
}

impl Default for ActorV1Config {
    fn default() -> Self {
        Self {
            episodes: 64,
            num_threads: 28,
            full_search_prob: 0.25,
            full_sims: 384,
            fast_sims: 48,
            c_scale: ChancePuctConfig::default().c_scale,
            u_search_min: DEFAULT_U_SEARCH_MIN,
            full_sample_weight: 1.0,
            fast_sample_weight: 1.0,
            busted_sample_weight: 1.0,
            on_policy_calib: false,
            seed: 0xAC70_2026_0001,
            batch_size: MAX_LOCKSTEP_BATCH,
        }
    }
}

#[inline]
fn default_one_f32() -> f32 {
    1.0
}

/// Persisted self-play trajectory enabling exact full-search Reanalyze with new weights.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SavedTrajectory {
    pub episode_id: usize,
    pub task: CurriculumTaskV1,
    pub states: Vec<ExpertState>,
    pub adv_steps_before: Vec<usize>,
    pub is_full_search: Vec<u8>,
    pub total_adv_steps: usize,
    pub z_mc: f32,
    pub p_comp: f32,
    pub p_full: f32,
    pub q_ratio: f32,
    pub tiers_hit: [f32; 3],
    /// Episode outcome weight preserved across Reanalyze (`1.0` for all episodes including step-cap truncated).
    #[serde(default = "default_one_f32")]
    pub ep_sample_weight: f32,
    /// True when an unlimited-horizon episode hit the artificial step cap (`adv_steps >= 120 || total_steps >= 160`).
    /// Reanalyze enforces `sample_weight = 1.0`, `is_full_search = 0` (never imitate stalling loops),
    /// and `steps_rem = SELF_PLAY_MAX_ADV_STEPS as f32` (`120.0`).
    #[serde(default)]
    pub step_cap_truncated: bool,
}

#[inline]
fn attach_top_q_u_if_full(
    rec: &mut AzShardRecord,
    is_full: u8,
    top_act_idx: [u8; AZSHARD_TOP_Q_K],
    top_visits: [u16; AZSHARD_TOP_Q_K],
    top_q_u: [f32; AZSHARD_TOP_Q_K],
) {
    if is_full == 1 && top_visits[0] >= 2 {
        rec.train_aux_flags |= AZSHARD_AUX_FLAG_TOP_Q;
        rec.top_act_idx = top_act_idx;
        rec.top_visits = top_visits;
        rec.top_q_u = top_q_u;
    } else {
        rec.train_aux_flags &= !AZSHARD_AUX_FLAG_TOP_Q;
        rec.top_act_idx = [AZSHARD_EMPTY_ACTION_IDX; AZSHARD_TOP_Q_K];
        rec.top_visits = [0; AZSHARD_TOP_Q_K];
        rec.top_q_u = [0.0; AZSHARD_TOP_Q_K];
    }
}

/// Summary statistics returned by `run_actor_v1_self_play` or `run_reanalyze_*`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActorRunSummary {
    pub episodes: usize,
    pub records_written: u64,
    pub full_search_records: u64,
    pub fast_search_records: u64,
    pub total_sims: u64,
    pub wall_secs: f64,
    pub sims_per_sec: f64,
    pub records_per_sec: f64,
    pub completion_rate: f32,
    pub full_goal_rate: f32,
    pub mean_utility: f32,
    pub mean_steps: f32,
    pub shard_bytes: u64,
}

struct EpisodePlayOutput {
    records: Vec<AzShardRecord>,
    trajectory: Option<SavedTrajectory>,
    sims_total: u64,
    completed: bool,
    full_goal: bool,
    utility: f32,
    steps: usize,
}

#[inline]
fn episode_seed(base: u64, ep_idx: usize) -> u64 {
    let mut z = base
        ^ ((ep_idx as u64)
            .wrapping_add(1)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn play_single_self_play_episode(
    ep_idx: usize,
    oracle: &dyn PolicyValueOracle,
    cfg: &ActorV1Config,
    keep_trajectory: bool,
) -> EpisodePlayOutput {
    let seed = episode_seed(cfg.seed, ep_idx);
    let mut rng = FastRng::new(seed);
    let task = sample_curriculum_v1_task(&mut rng);
    let spec = &task.spec;
    let ep_feat_ctx = oracle.prepare_feature_context(
        spec,
        task.quality_tiers,
        task.utility_weights,
        task.step_cost_u.clamp(0.0, 1.0),
        task.horizon_limit.is_some(),
    );
    let ep_root_ctx = ep_feat_ctx
        .as_ref()
        .and_then(|fc| oracle.prepare_root(fc.root_template()));

    let mut state = ExpertState::initial(spec);

    let mut step_states = Vec::with_capacity(32);
    let mut step_features = Vec::with_capacity(32);
    let mut step_policies = Vec::with_capacity(32);
    let mut step_legal_masks = Vec::with_capacity(32);
    let mut step_v_mix = Vec::with_capacity(32);
    let mut step_is_full = Vec::with_capacity(32);
    let mut step_adv_before = Vec::with_capacity(32);
    let mut step_top_act = Vec::with_capacity(32);
    let mut step_top_vis = Vec::with_capacity(32);
    let mut step_top_qu = Vec::with_capacity(32);

    let mut adv_steps = 0usize;
    let mut total_steps = 0usize;
    let mut sims_total = 0u64;
    let mut horizon_timed_out = false;
    let mut step_cap_truncated = false;

    let broken_penalty_steps = if cfg.on_policy_calib {
        0.0
    } else {
        BROKEN_TERMINAL_PENALTY_STEPS
    };
    let comp_bonus = if !cfg.on_policy_calib && task.is_hard_step_quality() {
        HARD_THRESHOLD_COMP_BONUS
    } else {
        0.0
    };
    let goal_q = task.quality_goal();

    while !state.is_terminal(spec) {
        // Finite horizon is measured strictly in advancing steps (`adv_steps`), consistent with
        // PUCT and `ProgressFinishOracle`. Only unlimited-horizon episodes hitting the relaxed
        // artificial anti-infinite-loop cap (`adv_steps >= 120 || total_steps >= 160`) are marked
        // `step_cap_truncated` (`sample_weight = 0.0`); real `horizon_limit` timeouts stay `1.0`.
        if let Some(h_lim) = task.horizon_limit
            && adv_steps >= usize::from(h_lim)
        {
            horizon_timed_out = true;
            break;
        }
        if adv_steps >= SELF_PLAY_MAX_ADV_STEPS || total_steps >= SELF_PLAY_MAX_TOTAL_STEPS {
            step_cap_truncated = true;
            break;
        }
        let is_full = rng.next_f32() < cfg.full_search_prob;
        let sims = if is_full {
            cfg.full_sims
        } else {
            cfg.fast_sims
        };
        let horizon_rem = task
            .horizon_limit
            .map(|h| h.saturating_sub(adv_steps as u16));
        let use_dirichlet = !cfg.on_policy_calib && is_full;
        let search_cfg = ChancePuctConfig {
            sims,
            c_scale: cfg.c_scale,
            broken_penalty_steps,
            comp_bonus,
            u_search_min: if cfg.on_policy_calib {
                0.0
            } else {
                cfg.u_search_min
            },
            root_prior_temp: if cfg.on_policy_calib {
                1.0
            } else {
                ChancePuctConfig::default().root_prior_temp
            },
            root_dirichlet_alpha: if use_dirichlet { 0.35 } else { 0.0 },
            root_dirichlet_eps: if use_dirichlet { 0.25 } else { 0.0 },
            horizon_rem,
            ..ChancePuctConfig::default()
        };
        // Mid/endgame greedy execution (`adv_steps >= 12 || dur <= 20 || rem_p <= 5*bp ||
        // quality >= goal_q`) keeps Monte-Carlo `z_mc` targets clean; tighter opening temps
        // (`<6: 0.75`, `6..12: 0.30`) match smoother `c_scale=0.30` search policies.
        let rem_p = spec.max_progress.saturating_sub(state.progress);
        let in_endgame = adv_steps >= 12
            || state.durability <= 20
            || rem_p <= spec.base_progress.saturating_mul(5)
            || (goal_q > 0 && state.quality >= goal_q);
        let select_temp = if cfg.on_policy_calib || in_endgame {
            0.0
        } else if adv_steps < 6 {
            0.75
        } else {
            0.30
        };

        let search_seed = rng.next_u64();
        let Some(search_out) = chance_puct_search_v1_with_ctx(
            &state,
            &task,
            oracle,
            &search_cfg,
            select_temp,
            search_seed,
            ep_feat_ctx.as_ref(),
            ep_root_ctx.as_ref(),
        ) else {
            break;
        };

        step_states.push(state);
        step_features.push(search_out.root_features_128);
        step_policies.push(search_out.policy_target);
        step_legal_masks.push(search_out.legal_mask);
        step_v_mix.push(search_out.v_mix);
        step_is_full.push(u8::from(is_full));
        step_adv_before.push(adv_steps);
        step_top_act.push(search_out.top_act_idx);
        step_top_vis.push(search_out.top_visits);
        step_top_qu.push(search_out.top_q_u);
        sims_total += u64::from(search_out.simulations);

        let chosen = search_out.selected_action;
        if chosen.advances_step() {
            adv_steps += 1;
        }
        total_steps += 1;

        let Some(next_st) = sample_next_state(&state, spec, chosen, &mut rng) else {
            break;
        };
        state = next_st;
    }

    let completed = state.is_completed(spec) && !step_cap_truncated && !horizon_timed_out;
    // sealion T1/T2: step_cap_truncated episodes carry sample_weight = 1.0 (full negative value/steps/aux
    // feedback against stalling loops), is_full_search = 0 (never imitate dead-loop policy), and
    // steps_rem = SELF_PLAY_MAX_ADV_STEPS (120.0) to eliminate right-censoring label inversion.
    let ep_sample_weight = if step_cap_truncated || cfg.on_policy_calib || completed {
        1.0
    } else {
        cfg.busted_sample_weight
    };
    let z_mc = if completed {
        task.terminal_utility(&state)
    } else {
        0.0
    };
    let full_goal = completed && task.reached_full_goal(&state);
    let p_comp = if completed { 1.0 } else { 0.0 };
    let p_full = if full_goal { 1.0 } else { 0.0 };
    let q_ratio = if completed {
        if spec.max_quality == 0 {
            1.0
        } else {
            (state.quality as f32 / spec.max_quality as f32).clamp(0.0, 1.0)
        }
    } else {
        0.0
    };
    let tiers_hit = if completed {
        [
            if state.quality >= task.quality_tiers[0] {
                1.0
            } else {
                0.0
            },
            if state.quality >= task.quality_tiers[1] {
                1.0
            } else {
                0.0
            },
            if state.quality >= task.quality_tiers[2] {
                1.0
            } else {
                0.0
            },
        ]
    } else {
        [0.0; 3]
    };

    let n = step_features.len();
    let mut records = Vec::with_capacity(n);
    for i in 0..n {
        let is_full = if step_cap_truncated {
            0
        } else {
            step_is_full[i]
        };
        let steps_rem = if step_cap_truncated {
            SELF_PLAY_MAX_ADV_STEPS as f32
        } else {
            adv_steps.saturating_sub(step_adv_before[i]) as f32
        };
        let mut rec = AzShardRecord {
            features: step_features[i],
            policy_target: step_policies[i],
            legal_mask: step_legal_masks[i],
            z_mc,
            v_mix: step_v_mix[i],
            steps_rem,
            p_comp,
            p_full,
            q_ratio,
            tiers_hit,
            sample_weight: if step_cap_truncated {
                1.0
            } else {
                ep_sample_weight
                    * if is_full == 1 {
                        cfg.full_sample_weight
                    } else {
                        cfg.fast_sample_weight
                    }
            },
            is_full_search: is_full,
            ..AzShardRecord::default()
        };
        attach_top_q_u_if_full(
            &mut rec,
            is_full,
            step_top_act[i],
            step_top_vis[i],
            step_top_qu[i],
        );
        records.push(rec);
    }

    let trajectory = keep_trajectory.then_some(SavedTrajectory {
        episode_id: ep_idx,
        task,
        states: step_states,
        adv_steps_before: step_adv_before,
        is_full_search: if step_cap_truncated {
            vec![0u8; n]
        } else {
            step_is_full
        },
        total_adv_steps: adv_steps,
        z_mc,
        p_comp,
        p_full,
        q_ratio,
        tiers_hit,
        ep_sample_weight,
        step_cap_truncated,
    });

    EpisodePlayOutput {
        records,
        trajectory,
        sims_total,
        completed,
        full_goal,
        utility: z_mc,
        steps: total_steps,
    }
}

struct ActiveSelfPlayEpisode {
    ep_idx: usize,
    rng: FastRng,
    task: CurriculumTaskV1,
    feat_ctx: StaticFeatureContextV1,
    root_ctx: IcxvRootContext,
    state: ExpertState,
    step_states: Vec<ExpertState>,
    step_features: Vec<[f32; FEAT_DIM]>,
    step_policies: Vec<[f32; ACT_DIM]>,
    step_legal_masks: Vec<u64>,
    step_v_mix: Vec<f32>,
    step_is_full: Vec<u8>,
    step_adv_before: Vec<usize>,
    step_top_act: Vec<[u8; AZSHARD_TOP_Q_K]>,
    step_top_vis: Vec<[u16; AZSHARD_TOP_Q_K]>,
    step_top_qu: Vec<[f32; AZSHARD_TOP_Q_K]>,
    adv_steps: usize,
    total_steps: usize,
    sims_total: u64,
    horizon_timed_out: bool,
    step_cap_truncated: bool,
    broken_penalty_steps: f32,
    comp_bonus: f32,
    goal_q: u32,
    pending_is_full: bool,
}

impl ActiveSelfPlayEpisode {
    fn new(ep_idx: usize, model: &IcxvModel, cfg: &ActorV1Config) -> Self {
        let seed = episode_seed(cfg.seed, ep_idx);
        let mut rng = FastRng::new(seed);
        let task = sample_curriculum_v1_task(&mut rng);
        let feat_ctx = StaticFeatureContextV1::new(
            &task.spec,
            task.quality_tiers,
            task.utility_weights,
            task.step_cost_u.clamp(0.0, 1.0),
            task.horizon_limit.is_some(),
        );
        let root_ctx = model.prepare_root_from_features(feat_ctx.root_template());
        let state = ExpertState::initial(&task.spec);
        let broken_penalty_steps = if cfg.on_policy_calib {
            0.0
        } else {
            BROKEN_TERMINAL_PENALTY_STEPS
        };
        let comp_bonus = if !cfg.on_policy_calib && task.is_hard_step_quality() {
            HARD_THRESHOLD_COMP_BONUS
        } else {
            0.0
        };
        let goal_q = task.quality_goal();
        Self {
            ep_idx,
            rng,
            task,
            feat_ctx,
            root_ctx,
            state,
            step_states: Vec::with_capacity(32),
            step_features: Vec::with_capacity(32),
            step_policies: Vec::with_capacity(32),
            step_legal_masks: Vec::with_capacity(32),
            step_v_mix: Vec::with_capacity(32),
            step_is_full: Vec::with_capacity(32),
            step_adv_before: Vec::with_capacity(32),
            step_top_act: Vec::with_capacity(32),
            step_top_vis: Vec::with_capacity(32),
            step_top_qu: Vec::with_capacity(32),
            adv_steps: 0,
            total_steps: 0,
            sims_total: 0,
            horizon_timed_out: false,
            step_cap_truncated: false,
            broken_penalty_steps,
            comp_bonus,
            goal_q,
            pending_is_full: false,
        }
    }

    fn apply_search_output(&mut self, search_out: ChanceSearchOutput, is_full: bool) -> bool {
        self.step_states.push(self.state);
        self.step_features.push(search_out.root_features_128);
        self.step_policies.push(search_out.policy_target);
        self.step_legal_masks.push(search_out.legal_mask);
        self.step_v_mix.push(search_out.v_mix);
        self.step_is_full.push(u8::from(is_full));
        self.step_adv_before.push(self.adv_steps);
        self.step_top_act.push(search_out.top_act_idx);
        self.step_top_vis.push(search_out.top_visits);
        self.step_top_qu.push(search_out.top_q_u);
        self.sims_total += u64::from(search_out.simulations);

        let chosen = search_out.selected_action;
        if chosen.advances_step() {
            self.adv_steps += 1;
        }
        self.total_steps += 1;

        let Some(next_st) = sample_next_state(&self.state, &self.task.spec, chosen, &mut self.rng)
        else {
            return false;
        };
        self.state = next_st;
        true
    }

    fn finalize(self, cfg: &ActorV1Config, keep_trajectory: bool) -> EpisodePlayOutput {
        let spec = &self.task.spec;
        let completed =
            self.state.is_completed(spec) && !self.step_cap_truncated && !self.horizon_timed_out;
        let ep_sample_weight = if self.step_cap_truncated || cfg.on_policy_calib || completed {
            1.0
        } else {
            cfg.busted_sample_weight
        };
        let z_mc = if completed {
            self.task.terminal_utility(&self.state)
        } else {
            0.0
        };
        let full_goal = completed && self.task.reached_full_goal(&self.state);
        let p_comp = if completed { 1.0 } else { 0.0 };
        let p_full = if full_goal { 1.0 } else { 0.0 };
        let q_ratio = if completed {
            if spec.max_quality == 0 {
                1.0
            } else {
                (self.state.quality as f32 / spec.max_quality as f32).clamp(0.0, 1.0)
            }
        } else {
            0.0
        };
        let tiers_hit = if completed {
            [
                if self.state.quality >= self.task.quality_tiers[0] {
                    1.0
                } else {
                    0.0
                },
                if self.state.quality >= self.task.quality_tiers[1] {
                    1.0
                } else {
                    0.0
                },
                if self.state.quality >= self.task.quality_tiers[2] {
                    1.0
                } else {
                    0.0
                },
            ]
        } else {
            [0.0; 3]
        };

        let n = self.step_features.len();
        let mut records = Vec::with_capacity(n);
        for i in 0..n {
            let is_full = if self.step_cap_truncated {
                0
            } else {
                self.step_is_full[i]
            };
            let steps_rem = if self.step_cap_truncated {
                SELF_PLAY_MAX_ADV_STEPS as f32
            } else {
                self.adv_steps.saturating_sub(self.step_adv_before[i]) as f32
            };
            let mut rec = AzShardRecord {
                features: self.step_features[i],
                policy_target: self.step_policies[i],
                legal_mask: self.step_legal_masks[i],
                z_mc,
                v_mix: self.step_v_mix[i],
                steps_rem,
                p_comp,
                p_full,
                q_ratio,
                tiers_hit,
                sample_weight: if self.step_cap_truncated {
                    1.0
                } else {
                    ep_sample_weight
                        * if is_full == 1 {
                            cfg.full_sample_weight
                        } else {
                            cfg.fast_sample_weight
                        }
                },
                is_full_search: is_full,
                ..AzShardRecord::default()
            };
            attach_top_q_u_if_full(
                &mut rec,
                is_full,
                self.step_top_act[i],
                self.step_top_vis[i],
                self.step_top_qu[i],
            );
            records.push(rec);
        }

        let trajectory = keep_trajectory.then_some(SavedTrajectory {
            episode_id: self.ep_idx,
            task: self.task,
            states: self.step_states,
            adv_steps_before: self.step_adv_before,
            is_full_search: if self.step_cap_truncated {
                vec![0u8; n]
            } else {
                self.step_is_full
            },
            total_adv_steps: self.adv_steps,
            z_mc,
            p_comp,
            p_full,
            q_ratio,
            tiers_hit,
            ep_sample_weight,
            step_cap_truncated: self.step_cap_truncated,
        });

        EpisodePlayOutput {
            records,
            trajectory,
            sims_total: self.sims_total,
            completed,
            full_goal,
            utility: z_mc,
            steps: self.total_steps,
        }
    }
}

struct SelfPlayLockstepSlot {
    search: StepSearchMachine,
    active: Option<ActiveSelfPlayEpisode>,
}

impl SelfPlayLockstepSlot {
    fn new() -> Self {
        Self {
            search: StepSearchMachine::new(),
            active: None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn advance_until_eval_or_exhausted(
        &mut self,
        next_ep: &AtomicUsize,
        model: &IcxvModel,
        supported_mask: &[bool; NUM_ACTIONS],
        cfg: &ActorV1Config,
        keep_traj: bool,
        completed_out: &mut Vec<(usize, EpisodePlayOutput)>,
    ) -> bool {
        loop {
            if self.active.is_none() {
                let ep_idx = next_ep.fetch_add(1, Ordering::Relaxed);
                if ep_idx >= cfg.episodes {
                    return false;
                }
                self.active = Some(ActiveSelfPlayEpisode::new(ep_idx, model, cfg));
            }
            let ep = self.active.as_mut().expect("active episode present");
            while !ep.state.is_terminal(&ep.task.spec) {
                if let Some(h_lim) = ep.task.horizon_limit
                    && ep.adv_steps >= usize::from(h_lim)
                {
                    ep.horizon_timed_out = true;
                    break;
                }
                if ep.adv_steps >= SELF_PLAY_MAX_ADV_STEPS
                    || ep.total_steps >= SELF_PLAY_MAX_TOTAL_STEPS
                {
                    ep.step_cap_truncated = true;
                    break;
                }
                let is_full = ep.rng.next_f32() < cfg.full_search_prob;
                let sims = if is_full {
                    cfg.full_sims
                } else {
                    cfg.fast_sims
                };
                let horizon_rem = ep
                    .task
                    .horizon_limit
                    .map(|h| h.saturating_sub(ep.adv_steps as u16));
                let use_dirichlet = !cfg.on_policy_calib && is_full;
                let search_cfg = ChancePuctConfig {
                    sims,
                    c_scale: cfg.c_scale,
                    broken_penalty_steps: ep.broken_penalty_steps,
                    comp_bonus: ep.comp_bonus,
                    u_search_min: if cfg.on_policy_calib {
                        0.0
                    } else {
                        cfg.u_search_min
                    },
                    root_prior_temp: if cfg.on_policy_calib {
                        1.0
                    } else {
                        ChancePuctConfig::default().root_prior_temp
                    },
                    root_dirichlet_alpha: if use_dirichlet { 0.35 } else { 0.0 },
                    root_dirichlet_eps: if use_dirichlet { 0.25 } else { 0.0 },
                    horizon_rem,
                    ..ChancePuctConfig::default()
                };
                let rem_p = ep.task.spec.max_progress.saturating_sub(ep.state.progress);
                let in_endgame = ep.adv_steps >= 12
                    || ep.state.durability <= 20
                    || rem_p <= ep.task.spec.base_progress.saturating_mul(5)
                    || (ep.goal_q > 0 && ep.state.quality >= ep.goal_q);
                let select_temp = if cfg.on_policy_calib || in_endgame {
                    0.0
                } else if ep.adv_steps < 6 {
                    0.75
                } else {
                    0.30
                };
                let search_seed = ep.rng.next_u64();
                match self.search.start_step(
                    &ep.state,
                    &ep.task,
                    &ep.feat_ctx,
                    supported_mask,
                    &search_cfg,
                    select_temp,
                    search_seed,
                ) {
                    None => break,
                    Some(StepProgress::NeedsEval) => {
                        ep.pending_is_full = is_full;
                        return true;
                    }
                    Some(StepProgress::Finished(search_out)) => {
                        if !ep.apply_search_output(search_out, is_full) {
                            break;
                        }
                    }
                }
            }
            let done_ep = self.active.take().expect("active episode present");
            let idx = done_ep.ep_idx;
            completed_out.push((idx, done_ep.finalize(cfg, keep_traj)));
        }
    }
}

fn run_self_play_lockstep_icxv(
    model: &IcxvModel,
    supported_mask: &[bool; NUM_ACTIONS],
    cfg: &ActorV1Config,
    keep_traj: bool,
    pool: &rayon::ThreadPool,
) -> Vec<EpisodePlayOutput> {
    let batch_size = cfg.batch_size.clamp(1, MAX_LOCKSTEP_BATCH);
    let num_workers = cfg.num_threads.clamp(1, 64).min(cfg.episodes.max(1));
    let next_ep = AtomicUsize::new(0);

    let mut per_worker: Vec<Vec<(usize, EpisodePlayOutput)>> = pool.install(|| {
        (0..num_workers)
            .into_par_iter()
            .map(|_| {
                let mut slots: Vec<SelfPlayLockstepSlot> = (0..batch_size)
                    .map(|_| SelfPlayLockstepSlot::new())
                    .collect();
                let mut local_out: Vec<(usize, EpisodePlayOutput)> = Vec::new();
                let mut ready_flags = [false; MAX_LOCKSTEP_BATCH];

                for (s_idx, slot) in slots.iter_mut().enumerate() {
                    ready_flags[s_idx] = slot.advance_until_eval_or_exhausted(
                        &next_ep,
                        model,
                        supported_mask,
                        cfg,
                        keep_traj,
                        &mut local_out,
                    );
                }

                let mut eval_out = [FastSearchOutput {
                    policy_logits: [f32::NEG_INFINITY; SIM_ACTION_COUNT],
                    u_mean: 0.0,
                    steps_mean: 0.0,
                    p_comp: 0.0,
                    p_full: 0.0,
                }; MAX_LOCKSTEP_BATCH];

                loop {
                    let mut ready_ids = [0usize; MAX_LOCKSTEP_BATCH];
                    let mut ready_len = 0usize;
                    for (s_idx, &is_ready) in ready_flags.iter().enumerate().take(batch_size) {
                        if is_ready {
                            ready_ids[ready_len] = s_idx;
                            ready_len += 1;
                        }
                    }
                    if ready_len == 0 {
                        break;
                    }
                    {
                        let mut rcs: [&IcxvRootContext; MAX_LOCKSTEP_BATCH] =
                            [&slots[ready_ids[0]].active.as_ref().unwrap().root_ctx;
                                MAX_LOCKSTEP_BATCH];
                        let mut fts: [&[f32]; MAX_LOCKSTEP_BATCH] =
                            [&slots[ready_ids[0]].search.pending_features; MAX_LOCKSTEP_BATCH];
                        let mut lms = [0u64; MAX_LOCKSTEP_BATCH];
                        for k in 0..ready_len {
                            let sid = ready_ids[k];
                            rcs[k] = &slots[sid].active.as_ref().unwrap().root_ctx;
                            fts[k] = &slots[sid].search.pending_features;
                            lms[k] = slots[sid].search.pending_legal_mask_u64;
                        }
                        dispatch_packed_fast_search_batch(
                            model,
                            &rcs[..ready_len],
                            &fts[..ready_len],
                            &lms[..ready_len],
                            &mut eval_out,
                        );
                    }
                    for k in 0..ready_len {
                        let sid = ready_ids[k];
                        let slot = &mut slots[sid];
                        let progress = {
                            let ep = slot.active.as_ref().expect("ready slot has active episode");
                            slot.search.receive_eval_and_advance(
                                eval_out[k],
                                &ep.task,
                                &ep.feat_ctx,
                                supported_mask,
                            )
                        };
                        match progress {
                            StepProgress::NeedsEval => {
                                ready_flags[sid] = true;
                            }
                            StepProgress::Finished(search_out) => {
                                let stepped = {
                                    let ep = slot.active.as_mut().expect("active episode");
                                    let is_full = ep.pending_is_full;
                                    ep.apply_search_output(search_out, is_full)
                                };
                                if !stepped {
                                    let done_ep = slot.active.take().expect("active episode");
                                    let idx = done_ep.ep_idx;
                                    local_out.push((idx, done_ep.finalize(cfg, keep_traj)));
                                }
                                ready_flags[sid] = slot.advance_until_eval_or_exhausted(
                                    &next_ep,
                                    model,
                                    supported_mask,
                                    cfg,
                                    keep_traj,
                                    &mut local_out,
                                );
                            }
                        }
                    }
                }
                local_out
            })
            .collect()
    });

    let mut flat: Vec<(usize, EpisodePlayOutput)> = Vec::with_capacity(cfg.episodes);
    for mut chunk in per_worker.drain(..) {
        flat.append(&mut chunk);
    }
    flat.sort_by_key(|(idx, _)| *idx);
    flat.into_iter().map(|(_, o)| o).collect()
}

/// Run multi-threaded KataGo Playout-Cap self-play and stream all records into an `.azshard` file
/// (plus optional JSONL trajectory file for downstream full-search Reanalyze).
pub fn run_actor_v1_self_play(
    oracle: &dyn PolicyValueOracle,
    cfg: &ActorV1Config,
    out_shard: &Path,
    out_traj_jsonl: Option<&Path>,
) -> Result<(AzShardHeader, ActorRunSummary), String> {
    let t0 = Instant::now();
    let pool = build_actor_thread_pool(cfg.num_threads);
    let keep_traj = out_traj_jsonl.is_some();

    let outputs: Vec<EpisodePlayOutput> = if let Some(model) = oracle.icxv_model()
        && cfg.batch_size > 1
        && cfg.episodes > 0
    {
        let supported_mask = oracle.supported_action_mask();
        run_self_play_lockstep_icxv(model, &supported_mask, cfg, keep_traj, &pool)
    } else {
        pool.install(|| {
            (0..cfg.episodes)
                .into_par_iter()
                .map(|ep| play_single_self_play_episode(ep, oracle, cfg, keep_traj))
                .collect()
        })
    };

    let mut writer = AzShardWriter::create(out_shard)
        .map_err(|e| format!("failed to create shard {}: {e}", out_shard.display()))?;
    let mut traj_writer = if let Some(tp) = out_traj_jsonl {
        if let Some(parent) = tp.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        Some(BufWriter::new(File::create(tp).map_err(|e| {
            format!("failed to create traj {}: {e}", tp.display())
        })?))
    } else {
        None
    };

    let mut full_records = 0u64;
    let mut fast_records = 0u64;
    let mut total_sims = 0u64;
    let mut comp_cnt = 0usize;
    let mut full_goal_cnt = 0usize;
    let mut util_sum = 0.0f64;
    let mut steps_sum = 0usize;

    for ep in &outputs {
        for rec in &ep.records {
            writer
                .write_record(rec)
                .map_err(|e| format!("failed to write azshard record: {e}"))?;
            if rec.is_full_search == 1 {
                full_records += 1;
            } else {
                fast_records += 1;
            }
        }
        if let (Some(tw), Some(tr)) = (&mut traj_writer, &ep.trajectory) {
            serde_json::to_writer(&mut *tw, tr).map_err(|e| e.to_string())?;
            writeln!(tw).map_err(|e| e.to_string())?;
        }
        total_sims += ep.sims_total;
        if ep.completed {
            comp_cnt += 1;
        }
        if ep.full_goal {
            full_goal_cnt += 1;
        }
        util_sum += f64::from(ep.utility);
        steps_sum += ep.steps;
    }

    if let Some(mut tw) = traj_writer {
        tw.flush().map_err(|e| e.to_string())?;
    }
    let header = writer
        .finish()
        .map_err(|e| format!("failed to finalize azshard header: {e}"))?;
    let shard_bytes = std::fs::metadata(out_shard).map(|m| m.len()).unwrap_or(0);
    let wall_secs = t0.elapsed().as_secs_f64();
    let nf = cfg.episodes.max(1) as f64;
    let recs = header.num_records;

    let summary = ActorRunSummary {
        episodes: cfg.episodes,
        records_written: recs,
        full_search_records: full_records,
        fast_search_records: fast_records,
        total_sims,
        wall_secs,
        sims_per_sec: if wall_secs > 1e-6 {
            total_sims as f64 / wall_secs
        } else {
            0.0
        },
        records_per_sec: if wall_secs > 1e-6 {
            recs as f64 / wall_secs
        } else {
            0.0
        },
        completion_rate: (comp_cnt as f64 / nf) as f32,
        full_goal_rate: (full_goal_cnt as f64 / nf) as f32,
        mean_utility: (util_sum / nf) as f32,
        mean_steps: (steps_sum as f64 / nf) as f32,
        shard_bytes,
    };
    Ok((header, summary))
}

/// Reanalyze saved state trajectories (`.aztraj` / `.jsonl`) with updated oracle weights by
/// re-running explicit Chance-Node + `ProgressFinishOracle` search (`reanalyze_sims > 0`) on every
/// state to refresh `policy_target` and search-root `v_mix`, while strictly preserving original
/// episode outcomes (`z_mc`, `steps_rem`, `p_comp`, `p_full`, `q_ratio`, `tiers_hit`).
pub fn run_reanalyze_trajectories(
    oracle: &dyn PolicyValueOracle,
    in_traj_jsonl: &Path,
    out_shard: &Path,
    reanalyze_sims: u32,
    num_threads: usize,
    seed: u64,
) -> Result<(AzShardHeader, ActorRunSummary), String> {
    run_reanalyze_trajectories_with_c_scale(
        oracle,
        in_traj_jsonl,
        out_shard,
        reanalyze_sims,
        ChancePuctConfig::default().c_scale,
        num_threads,
        seed,
    )
}

struct ActiveReanalyzeTraj<'a> {
    traj_idx: usize,
    tr: &'a SavedTrajectory,
    feat_ctx: StaticFeatureContextV1,
    root_ctx: IcxvRootContext,
    comp_bonus: f32,
    state_cursor: usize,
    pending_adv_before: usize,
    recs: Vec<AzShardRecord>,
    ep_sims: u64,
}

impl<'a> ActiveReanalyzeTraj<'a> {
    fn new(traj_idx: usize, tr: &'a SavedTrajectory, model: &IcxvModel) -> Self {
        let feat_ctx = StaticFeatureContextV1::new(
            &tr.task.spec,
            tr.task.quality_tiers,
            tr.task.utility_weights,
            tr.task.step_cost_u.clamp(0.0, 1.0),
            tr.task.horizon_limit.is_some(),
        );
        let root_ctx = model.prepare_root_from_features(feat_ctx.root_template());
        let comp_bonus = if tr.task.is_hard_step_quality() {
            HARD_THRESHOLD_COMP_BONUS
        } else {
            0.0
        };
        Self {
            traj_idx,
            tr,
            feat_ctx,
            root_ctx,
            comp_bonus,
            state_cursor: 0,
            pending_adv_before: 0,
            recs: Vec::with_capacity(tr.states.len()),
            ep_sims: 0,
        }
    }

    fn record_step(&mut self, out: ChanceSearchOutput, adv_before: usize) {
        self.ep_sims += u64::from(out.simulations);
        let trunc = self.tr.step_cap_truncated;
        let steps_rem = if trunc {
            SELF_PLAY_MAX_ADV_STEPS as f32
        } else {
            self.tr.total_adv_steps.saturating_sub(adv_before) as f32
        };
        let sample_weight = if trunc { 1.0 } else { self.tr.ep_sample_weight };
        let is_full_search = if trunc { 0 } else { 1 };
        let mut rec = AzShardRecord {
            features: out.root_features_128,
            policy_target: out.policy_target,
            legal_mask: out.legal_mask,
            z_mc: self.tr.z_mc,
            v_mix: out.v_mix,
            steps_rem,
            p_comp: self.tr.p_comp,
            p_full: self.tr.p_full,
            q_ratio: self.tr.q_ratio,
            tiers_hit: self.tr.tiers_hit,
            sample_weight,
            is_full_search,
            ..AzShardRecord::default()
        };
        attach_top_q_u_if_full(
            &mut rec,
            is_full_search,
            out.top_act_idx,
            out.top_visits,
            out.top_q_u,
        );
        self.recs.push(rec);
    }
}

struct ReanalyzeLockstepSlot<'a> {
    search: StepSearchMachine,
    active: Option<ActiveReanalyzeTraj<'a>>,
}

impl<'a> ReanalyzeLockstepSlot<'a> {
    fn new() -> Self {
        Self {
            search: StepSearchMachine::new(),
            active: None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn advance_until_eval_or_exhausted(
        &mut self,
        next_traj: &AtomicUsize,
        trajs: &'a [SavedTrajectory],
        model: &IcxvModel,
        supported_mask: &[bool; NUM_ACTIONS],
        reanalyze_sims: u32,
        c_scale: f32,
        u_search_min: f32,
        seed: u64,
        completed_out: &mut Vec<(usize, Vec<AzShardRecord>, u64)>,
    ) -> bool {
        loop {
            if self.active.is_none() {
                let tidx = next_traj.fetch_add(1, Ordering::Relaxed);
                if tidx >= trajs.len() {
                    return false;
                }
                self.active = Some(ActiveReanalyzeTraj::new(tidx, &trajs[tidx], model));
            }
            let cur = self.active.as_mut().expect("active reanalyze traj");
            while cur.state_cursor < cur.tr.states.len() {
                let si = cur.state_cursor;
                cur.state_cursor += 1;
                let st = &cur.tr.states[si];
                let adv_before = cur.tr.adv_steps_before.get(si).copied().unwrap_or(si);
                let horizon_rem = cur
                    .tr
                    .task
                    .horizon_limit
                    .map(|h| h.saturating_sub(adv_before as u16));
                let search_cfg = ChancePuctConfig {
                    sims: reanalyze_sims,
                    c_scale,
                    broken_penalty_steps: BROKEN_TERMINAL_PENALTY_STEPS,
                    comp_bonus: cur.comp_bonus,
                    u_search_min,
                    root_dirichlet_alpha: 0.0,
                    root_dirichlet_eps: 0.0,
                    horizon_rem,
                    ..ChancePuctConfig::default()
                };
                let s_seed = episode_seed(seed ^ ((si as u64) << 16), cur.traj_idx);
                match self.search.start_step(
                    st,
                    &cur.tr.task,
                    &cur.feat_ctx,
                    supported_mask,
                    &search_cfg,
                    0.0,
                    s_seed,
                ) {
                    None => continue,
                    Some(StepProgress::NeedsEval) => {
                        cur.pending_adv_before = adv_before;
                        return true;
                    }
                    Some(StepProgress::Finished(out)) => {
                        cur.record_step(out, adv_before);
                    }
                }
            }
            let done = self.active.take().expect("active reanalyze traj");
            completed_out.push((done.traj_idx, done.recs, done.ep_sims));
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_reanalyze_lockstep_icxv(
    model: &IcxvModel,
    supported_mask: &[bool; NUM_ACTIONS],
    trajs: &[SavedTrajectory],
    reanalyze_sims: u32,
    c_scale: f32,
    u_search_min: f32,
    num_threads: usize,
    seed: u64,
    batch_size: usize,
    pool: &rayon::ThreadPool,
) -> Vec<(Vec<AzShardRecord>, u64)> {
    let bsz = batch_size.clamp(1, MAX_LOCKSTEP_BATCH);
    let num_workers = num_threads.clamp(1, 64).min(trajs.len().max(1));
    let next_traj = AtomicUsize::new(0);

    let mut per_worker: Vec<Vec<(usize, Vec<AzShardRecord>, u64)>> = pool.install(|| {
        (0..num_workers)
            .into_par_iter()
            .map(|_| {
                let mut slots: Vec<ReanalyzeLockstepSlot<'_>> =
                    (0..bsz).map(|_| ReanalyzeLockstepSlot::new()).collect();
                let mut local_out: Vec<(usize, Vec<AzShardRecord>, u64)> = Vec::new();
                let mut ready_flags = [false; MAX_LOCKSTEP_BATCH];

                for (s_idx, slot) in slots.iter_mut().enumerate() {
                    ready_flags[s_idx] = slot.advance_until_eval_or_exhausted(
                        &next_traj,
                        trajs,
                        model,
                        supported_mask,
                        reanalyze_sims,
                        c_scale,
                        u_search_min,
                        seed,
                        &mut local_out,
                    );
                }

                let mut eval_out = [FastSearchOutput {
                    policy_logits: [f32::NEG_INFINITY; SIM_ACTION_COUNT],
                    u_mean: 0.0,
                    steps_mean: 0.0,
                    p_comp: 0.0,
                    p_full: 0.0,
                }; MAX_LOCKSTEP_BATCH];

                loop {
                    let mut ready_ids = [0usize; MAX_LOCKSTEP_BATCH];
                    let mut ready_len = 0usize;
                    for (s_idx, &is_ready) in ready_flags.iter().enumerate().take(bsz) {
                        if is_ready {
                            ready_ids[ready_len] = s_idx;
                            ready_len += 1;
                        }
                    }
                    if ready_len == 0 {
                        break;
                    }
                    {
                        let mut rcs: [&IcxvRootContext; MAX_LOCKSTEP_BATCH] =
                            [&slots[ready_ids[0]].active.as_ref().unwrap().root_ctx;
                                MAX_LOCKSTEP_BATCH];
                        let mut fts: [&[f32]; MAX_LOCKSTEP_BATCH] =
                            [&slots[ready_ids[0]].search.pending_features; MAX_LOCKSTEP_BATCH];
                        let mut lms = [0u64; MAX_LOCKSTEP_BATCH];
                        for k in 0..ready_len {
                            let sid = ready_ids[k];
                            rcs[k] = &slots[sid].active.as_ref().unwrap().root_ctx;
                            fts[k] = &slots[sid].search.pending_features;
                            lms[k] = slots[sid].search.pending_legal_mask_u64;
                        }
                        dispatch_packed_fast_search_batch(
                            model,
                            &rcs[..ready_len],
                            &fts[..ready_len],
                            &lms[..ready_len],
                            &mut eval_out,
                        );
                    }
                    for k in 0..ready_len {
                        let sid = ready_ids[k];
                        let slot = &mut slots[sid];
                        let progress = {
                            let cur = slot.active.as_ref().expect("ready slot has active traj");
                            slot.search.receive_eval_and_advance(
                                eval_out[k],
                                &cur.tr.task,
                                &cur.feat_ctx,
                                supported_mask,
                            )
                        };
                        match progress {
                            StepProgress::NeedsEval => {
                                ready_flags[sid] = true;
                            }
                            StepProgress::Finished(out) => {
                                {
                                    let cur = slot.active.as_mut().expect("active traj");
                                    let adv_b = cur.pending_adv_before;
                                    cur.record_step(out, adv_b);
                                }
                                ready_flags[sid] = slot.advance_until_eval_or_exhausted(
                                    &next_traj,
                                    trajs,
                                    model,
                                    supported_mask,
                                    reanalyze_sims,
                                    c_scale,
                                    u_search_min,
                                    seed,
                                    &mut local_out,
                                );
                            }
                        }
                    }
                }
                local_out
            })
            .collect()
    });

    let mut flat: Vec<(usize, Vec<AzShardRecord>, u64)> = Vec::with_capacity(trajs.len());
    for mut chunk in per_worker.drain(..) {
        flat.append(&mut chunk);
    }
    flat.sort_by_key(|(idx, _, _)| *idx);
    flat.into_iter().map(|(_, r, s)| (r, s)).collect()
}

/// Reanalyze saved state trajectories with an explicit Completed-Q `c_scale`.
pub fn run_reanalyze_trajectories_with_c_scale(
    oracle: &dyn PolicyValueOracle,
    in_traj_jsonl: &Path,
    out_shard: &Path,
    reanalyze_sims: u32,
    c_scale: f32,
    num_threads: usize,
    seed: u64,
) -> Result<(AzShardHeader, ActorRunSummary), String> {
    run_reanalyze_trajectories_with_options(
        oracle,
        in_traj_jsonl,
        out_shard,
        reanalyze_sims,
        c_scale,
        num_threads,
        seed,
        MAX_LOCKSTEP_BATCH,
    )
}

/// Reanalyze saved state trajectories with explicit Completed-Q `c_scale` and lockstep `batch_size`
/// (using [`DEFAULT_U_SEARCH_MIN`]).
#[allow(clippy::too_many_arguments)]
pub fn run_reanalyze_trajectories_with_options(
    oracle: &dyn PolicyValueOracle,
    in_traj_jsonl: &Path,
    out_shard: &Path,
    reanalyze_sims: u32,
    c_scale: f32,
    num_threads: usize,
    seed: u64,
    batch_size: usize,
) -> Result<(AzShardHeader, ActorRunSummary), String> {
    run_reanalyze_trajectories_with_u_search_min(
        oracle,
        in_traj_jsonl,
        out_shard,
        reanalyze_sims,
        c_scale,
        DEFAULT_U_SEARCH_MIN,
        num_threads,
        seed,
        batch_size,
    )
}

/// Reanalyze saved state trajectories with explicit Completed-Q `c_scale`, `u_search_min`, and `batch_size`.
#[allow(clippy::too_many_arguments)]
pub fn run_reanalyze_trajectories_with_u_search_min(
    oracle: &dyn PolicyValueOracle,
    in_traj_jsonl: &Path,
    out_shard: &Path,
    reanalyze_sims: u32,
    c_scale: f32,
    u_search_min: f32,
    num_threads: usize,
    seed: u64,
    batch_size: usize,
) -> Result<(AzShardHeader, ActorRunSummary), String> {
    if reanalyze_sims == 0 {
        return Err(
            "reanalyze_sims must be > 0: 0-sim Reanalyze would degrade policy_target into raw prior"
                .to_string(),
        );
    }
    let t0 = Instant::now();
    let file = File::open(in_traj_jsonl).map_err(|e| {
        format!(
            "failed to open trajectory file {}: {e}",
            in_traj_jsonl.display()
        )
    })?;
    let reader = BufReader::new(file);
    let mut trajs = Vec::new();
    for line in reader.lines() {
        let line = line.map_err(|e| e.to_string())?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let tr: SavedTrajectory = serde_json::from_str(trimmed)
            .map_err(|e| format!("invalid trajectory JSON line: {e}"))?;
        trajs.push(tr);
    }

    let pool = build_actor_thread_pool(num_threads);
    let results: Vec<(Vec<AzShardRecord>, u64)> = if let Some(model) = oracle.icxv_model()
        && batch_size > 1
        && !trajs.is_empty()
    {
        let supported_mask = oracle.supported_action_mask();
        run_reanalyze_lockstep_icxv(
            model,
            &supported_mask,
            &trajs,
            reanalyze_sims,
            c_scale,
            u_search_min,
            num_threads,
            seed,
            batch_size,
            &pool,
        )
    } else {
        pool.install(|| {
            trajs
                .par_iter()
                .enumerate()
                .map(|(idx, tr)| {
                    let mut ep_recs = Vec::with_capacity(tr.states.len());
                    let mut ep_sims = 0u64;
                    let comp_bonus = if tr.task.is_hard_step_quality() {
                        HARD_THRESHOLD_COMP_BONUS
                    } else {
                        0.0
                    };
                    let ep_feat_ctx = oracle.prepare_feature_context(
                        &tr.task.spec,
                        tr.task.quality_tiers,
                        tr.task.utility_weights,
                        tr.task.step_cost_u.clamp(0.0, 1.0),
                        tr.task.horizon_limit.is_some(),
                    );
                    let ep_root_ctx = ep_feat_ctx
                        .as_ref()
                        .and_then(|fc| oracle.prepare_root(fc.root_template()));
                    for (si, st) in tr.states.iter().enumerate() {
                        let adv_before = tr.adv_steps_before.get(si).copied().unwrap_or(si);
                        let horizon_rem = tr
                            .task
                            .horizon_limit
                            .map(|h| h.saturating_sub(adv_before as u16));
                        let search_cfg = ChancePuctConfig {
                            sims: reanalyze_sims,
                            c_scale,
                            broken_penalty_steps: BROKEN_TERMINAL_PENALTY_STEPS,
                            comp_bonus,
                            u_search_min,
                            root_dirichlet_alpha: 0.0,
                            root_dirichlet_eps: 0.0,
                            horizon_rem,
                            ..ChancePuctConfig::default()
                        };
                        let s_seed = episode_seed(seed ^ ((si as u64) << 16), idx);
                        let Some(out) = chance_puct_search_v1_with_ctx(
                            st,
                            &tr.task,
                            oracle,
                            &search_cfg,
                            0.0,
                            s_seed,
                            ep_feat_ctx.as_ref(),
                            ep_root_ctx.as_ref(),
                        ) else {
                            continue;
                        };
                        ep_sims += u64::from(out.simulations);
                        let trunc = tr.step_cap_truncated;
                        let steps_rem = if trunc {
                            SELF_PLAY_MAX_ADV_STEPS as f32
                        } else {
                            tr.total_adv_steps.saturating_sub(adv_before) as f32
                        };
                        let is_full_search = if trunc { 0 } else { 1 };
                        let mut rec = AzShardRecord {
                            features: out.root_features_128,
                            policy_target: out.policy_target,
                            legal_mask: out.legal_mask,
                            z_mc: tr.z_mc,
                            v_mix: out.v_mix,
                            steps_rem,
                            p_comp: tr.p_comp,
                            p_full: tr.p_full,
                            q_ratio: tr.q_ratio,
                            tiers_hit: tr.tiers_hit,
                            sample_weight: if trunc { 1.0 } else { tr.ep_sample_weight },
                            is_full_search,
                            ..AzShardRecord::default()
                        };
                        attach_top_q_u_if_full(
                            &mut rec,
                            is_full_search,
                            out.top_act_idx,
                            out.top_visits,
                            out.top_q_u,
                        );
                        ep_recs.push(rec);
                    }
                    (ep_recs, ep_sims)
                })
                .collect()
        })
    };

    let mut writer = AzShardWriter::create(out_shard)
        .map_err(|e| format!("failed to create shard {}: {e}", out_shard.display()))?;
    let mut total_sims = 0u64;
    let mut full_records = 0u64;
    let mut fast_records = 0u64;
    for (recs, sims) in &results {
        total_sims += *sims;
        for rec in recs {
            writer.write_record(rec).map_err(|e| e.to_string())?;
            if rec.is_full_search == 1 {
                full_records += 1;
            } else {
                fast_records += 1;
            }
        }
    }
    let header = writer.finish().map_err(|e| e.to_string())?;
    let shard_bytes = std::fs::metadata(out_shard).map(|m| m.len()).unwrap_or(0);
    let wall_secs = t0.elapsed().as_secs_f64();
    let n_ep = trajs.len().max(1) as f64;
    let comp_rate = (trajs.iter().filter(|t| t.p_comp >= 0.5).count() as f64 / n_ep) as f32;
    let full_rate = (trajs.iter().filter(|t| t.p_full >= 0.5).count() as f64 / n_ep) as f32;
    let mean_util = (trajs.iter().map(|t| f64::from(t.z_mc)).sum::<f64>() / n_ep) as f32;
    let mean_steps = (trajs.iter().map(|t| t.states.len()).sum::<usize>() as f64 / n_ep) as f32;

    Ok((
        header,
        ActorRunSummary {
            episodes: trajs.len(),
            records_written: header.num_records,
            full_search_records: full_records,
            fast_search_records: fast_records,
            total_sims,
            wall_secs,
            sims_per_sec: if wall_secs > 1e-6 {
                total_sims as f64 / wall_secs
            } else {
                0.0
            },
            records_per_sec: if wall_secs > 1e-6 {
                header.num_records as f64 / wall_secs
            } else {
                0.0
            },
            completion_rate: comp_rate,
            full_goal_rate: full_rate,
            mean_utility: mean_util,
            mean_steps,
            shard_bytes,
        },
    ))
}

/// Explicit value-only refresh on a bare `.azshard` file (which stores 128-dim features without
/// full simulator states).
///
/// Strictly **NEVER overwrites `policy_target` or `is_full_search`** (preventing 0-sim policy
/// target contamination), and 100% preserves `z_mc`, `steps_rem`, `p_comp`, `p_full`, `q_ratio`,
/// `tiers_hit`, `legal_mask`, `features`, and `sample_weight`; only updates `v_mix` with the
/// updated oracle's `u_raw`. For full-search policy + value Reanalyze, use
/// [`run_reanalyze_trajectories`] on saved `.aztraj` / `.jsonl` trajectories.
pub fn run_refresh_shard_values_only(
    oracle: &dyn PolicyValueOracle,
    in_shard: &Path,
    out_shard: &Path,
    num_threads: usize,
) -> Result<(AzShardHeader, ActorRunSummary), String> {
    let t0 = Instant::now();
    let reader = AzShardReader::open(in_shard)
        .map_err(|e| format!("failed to open input shard {}: {e}", in_shard.display()))?;
    let records = reader
        .read_all_records()
        .map_err(|e| format!("failed to read records from {}: {e}", in_shard.display()))?;

    let pool = build_actor_thread_pool(num_threads);
    let refreshed: Vec<AzShardRecord> = pool.install(|| {
        records
            .par_iter()
            .map(|rec| {
                let out = oracle.evaluate_features(&rec.features);
                let mut updated = *rec;
                // Strictly preserve original search policy_target & is_full_search!
                updated.v_mix = out.u_raw.clamp(0.0, 1.0);
                updated
            })
            .collect()
    });

    let mut writer = AzShardWriter::create(out_shard)
        .map_err(|e| format!("failed to create output shard {}: {e}", out_shard.display()))?;
    writer
        .write_records(&refreshed)
        .map_err(|e| format!("failed to write refreshed records: {e}"))?;
    let header = writer.finish().map_err(|e| e.to_string())?;
    let shard_bytes = std::fs::metadata(out_shard).map(|m| m.len()).unwrap_or(0);
    let wall_secs = t0.elapsed().as_secs_f64();
    let n = refreshed.len() as u64;
    let full_records = refreshed.iter().filter(|r| r.is_full_search == 1).count() as u64;

    Ok((
        header,
        ActorRunSummary {
            episodes: 0,
            records_written: n,
            full_search_records: full_records,
            fast_search_records: n.saturating_sub(full_records),
            total_sims: 0,
            wall_secs,
            sims_per_sec: 0.0,
            records_per_sec: if wall_secs > 1e-6 {
                n as f64 / wall_secs
            } else {
                0.0
            },
            completion_rate: if n > 0 {
                (refreshed.iter().map(|r| f64::from(r.p_comp)).sum::<f64>() / n as f64) as f32
            } else {
                0.0
            },
            full_goal_rate: if n > 0 {
                (refreshed.iter().map(|r| f64::from(r.p_full)).sum::<f64>() / n as f64) as f32
            } else {
                0.0
            },
            mean_utility: if n > 0 {
                (refreshed.iter().map(|r| f64::from(r.z_mc)).sum::<f64>() / n as f64) as f32
            } else {
                0.0
            },
            mean_steps: 0.0,
            shard_bytes,
        },
    ))
}

// ═══════════════════════════════════════════════════════════════════════════
// Frozen 480-Episode `val_ood_v1` Parallel Evaluator
// ═══════════════════════════════════════════════════════════════════════════

fn eval_single_val_ood_case(
    case: &ValOodCase,
    oracle: &dyn PolicyValueOracle,
    sims_per_step: u32,
    c_scale: f32,
) -> ValOodEpisodeOutcome {
    let t0 = Instant::now();
    let task = &case.task;
    let spec = &task.spec;
    let ep_feat_ctx = oracle.prepare_feature_context(
        spec,
        task.quality_tiers,
        task.utility_weights,
        task.step_cost_u.clamp(0.0, 1.0),
        task.horizon_limit.is_some(),
    );
    let ep_root_ctx = ep_feat_ctx
        .as_ref()
        .and_then(|fc| oracle.prepare_root(fc.root_template()));
    let mut state = ExpertState::initial(spec);
    let mut rng = FastRng::new(case.episode_seed);

    let mut preds_u = Vec::with_capacity(32);
    let mut preds_s = Vec::with_capacity(32);
    let mut adv_before = Vec::with_capacity(32);
    let mut step50_preds_u = Vec::new();
    let req_q = if task.utility_corner == UtilityCorner::HardThreshold {
        task.quality_tiers[0]
    } else {
        0
    };
    let req_q_episode = req_q > 0;

    let mut steps = 0usize;
    let mut adv_steps = 0usize;
    let mut sims_total = 0u64;
    let mut solve_elapsed_us = 0u64;
    let mut step50_steps = 0usize;
    let mut step50_observe_steps = 0usize;
    let mut step50_careful_obs_steps = 0usize;
    let mut premature_byregot = false;
    let mut truncated = false;

    while !state.is_terminal(spec) {
        if let Some(h_lim) = task.horizon_limit
            && adv_steps >= usize::from(h_lim)
        {
            truncated = true;
            break;
        }
        if steps >= MAX_EPISODE_STEPS {
            truncated = true;
            break;
        }
        let horizon_rem = task
            .horizon_limit
            .map(|h| h.saturating_sub(adv_steps as u16));
        let search_cfg = ChancePuctConfig {
            sims: sims_per_step,
            c_scale,
            broken_penalty_steps: 0.0, // Strictly unbiased evaluation in val-ood-v1!
            comp_bonus: 0.0,
            root_prior_temp: 1.0,
            root_dirichlet_alpha: 0.0,
            root_dirichlet_eps: 0.0,
            horizon_rem,
            ..ChancePuctConfig::default()
        };
        let search_seed = rng.next_u64();
        let step_t0 = Instant::now();
        let Some(out) = chance_puct_search_v1_with_ctx(
            &state,
            task,
            oracle,
            &search_cfg,
            0.0,
            search_seed,
            ep_feat_ctx.as_ref(),
            ep_root_ctx.as_ref(),
        ) else {
            break;
        };
        solve_elapsed_us += step_t0.elapsed().as_micros() as u64;
        preds_u.push(out.root_nn_u_raw);
        preds_s.push(out.root_nn_steps);
        adv_before.push(adv_steps);
        sims_total += u64::from(out.simulations);

        let act = out.best_action;
        if steps >= 50 {
            step50_steps += 1;
            step50_preds_u.push(out.root_nn_u_raw);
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

        let Some(next_st) = sample_next_state(&state, spec, act, &mut rng) else {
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

    let broken = state.is_broken(spec);
    let completed = state.is_completed(spec) && !truncated;
    let utility = if completed {
        task.terminal_utility(&state)
    } else {
        0.0
    };
    let full_goal = completed && task.reached_full_goal(&state);

    let mut u_err_sum = 0.0f64;
    let mut s_err_sum = 0.0f64;
    for i in 0..preds_u.len() {
        u_err_sum += f64::from((preds_u[i] - utility).abs());
        let true_rem = adv_steps.saturating_sub(adv_before[i]) as f32;
        s_err_sum += f64::from((preds_s[i] - true_rem).abs());
    }
    let step50_u_signed_err_sum: f64 = step50_preds_u.iter().map(|&p| f64::from(p - utility)).sum();

    ValOodEpisodeOutcome {
        case_index: case.case_index,
        bucket: case.bucket,
        completed,
        broken,
        truncated,
        full_goal,
        utility,
        steps,
        adv_steps,
        sims_total,
        elapsed_us: t0.elapsed().as_micros() as u64,
        solve_elapsed_us,
        u_raw_abs_err_sum: u_err_sum,
        e_steps_abs_err_sum: s_err_sum,
        cal_samples: preds_u.len(),
        e_steps_cal_samples: preds_s.len(),
        step50_steps,
        step50_u_signed_err_sum,
        step50_u_cal_samples: step50_preds_u.len(),
        step50_observe_steps,
        step50_careful_obs_steps,
        req_q_episode,
        premature_byregot,
    }
}

/// Evaluate a [`PolicyValueOracle`] across the frozen 530-episode unseen OOD validation suite
/// (`val_ood_v1`) on a multi-threaded Rayon pool (`sims_per_step = 0` runs Pure Oracle +
/// `ProgressFinishOracle` safe mask; `sims_per_step > 0` runs explicit Chance-Node PUCT).
pub fn run_val_ood_v1_eval(
    oracle: &dyn PolicyValueOracle,
    sims_per_step: u32,
    num_threads: usize,
) -> ValOodReport {
    run_val_ood_v1_eval_with_c_scale(
        oracle,
        sims_per_step,
        ChancePuctConfig::default().c_scale,
        num_threads,
    )
}

struct ActiveValOodCase<'a> {
    case: &'a ValOodCase,
    t0: Instant,
    feat_ctx: StaticFeatureContextV1,
    root_ctx: IcxvRootContext,
    state: ExpertState,
    rng: FastRng,
    preds_u: Vec<f32>,
    preds_s: Vec<f32>,
    adv_before: Vec<usize>,
    step50_preds_u: Vec<f32>,
    steps: usize,
    adv_steps: usize,
    sims_total: u64,
    step50_steps: usize,
    step50_observe_steps: usize,
    step50_careful_obs_steps: usize,
    req_q: u32,
    premature_byregot: bool,
    truncated: bool,
}

impl<'a> ActiveValOodCase<'a> {
    fn new(case: &'a ValOodCase, model: &IcxvModel) -> Self {
        let task = &case.task;
        let feat_ctx = StaticFeatureContextV1::new(
            &task.spec,
            task.quality_tiers,
            task.utility_weights,
            task.step_cost_u.clamp(0.0, 1.0),
            task.horizon_limit.is_some(),
        );
        let root_ctx = model.prepare_root_from_features(feat_ctx.root_template());
        let req_q = if task.utility_corner == UtilityCorner::HardThreshold {
            task.quality_tiers[0]
        } else {
            0
        };
        Self {
            case,
            t0: Instant::now(),
            feat_ctx,
            root_ctx,
            state: ExpertState::initial(&task.spec),
            rng: FastRng::new(case.episode_seed),
            preds_u: Vec::with_capacity(32),
            preds_s: Vec::with_capacity(32),
            adv_before: Vec::with_capacity(32),
            step50_preds_u: Vec::new(),
            steps: 0,
            adv_steps: 0,
            sims_total: 0,
            step50_steps: 0,
            step50_observe_steps: 0,
            step50_careful_obs_steps: 0,
            req_q,
            premature_byregot: false,
            truncated: false,
        }
    }

    fn apply_search_output(&mut self, out: ChanceSearchOutput) -> bool {
        self.preds_u.push(out.root_nn_u_raw);
        self.preds_s.push(out.root_nn_steps);
        self.adv_before.push(self.adv_steps);
        self.sims_total += u64::from(out.simulations);

        let act = out.best_action;
        if self.steps >= 50 {
            self.step50_steps += 1;
            self.step50_preds_u.push(out.root_nn_u_raw);
            if act == ExpertAction::Observe {
                self.step50_observe_steps += 1;
            } else if act == ExpertAction::CarefulObservation {
                self.step50_careful_obs_steps += 1;
            }
        }
        let pre_quality = self.state.quality;
        if act.advances_step() {
            self.adv_steps += 1;
        }
        self.steps += 1;

        let Some(next_st) =
            sample_next_state(&self.state, &self.case.task.spec, act, &mut self.rng)
        else {
            return false;
        };
        if self.req_q > 0
            && pre_quality < self.req_q
            && act == ExpertAction::ByregotsBlessing
            && next_st.quality < self.req_q
        {
            self.premature_byregot = true;
        }
        self.state = next_st;
        true
    }

    fn finalize(self) -> ValOodEpisodeOutcome {
        let task = &self.case.task;
        let spec = &task.spec;
        let broken = self.state.is_broken(spec);
        let completed = self.state.is_completed(spec) && !self.truncated;
        let utility = if completed {
            task.terminal_utility(&self.state)
        } else {
            0.0
        };
        let full_goal = completed && task.reached_full_goal(&self.state);
        let mut u_err_sum = 0.0f64;
        let mut s_err_sum = 0.0f64;
        for i in 0..self.preds_u.len() {
            u_err_sum += f64::from((self.preds_u[i] - utility).abs());
            let true_rem = self.adv_steps.saturating_sub(self.adv_before[i]) as f32;
            s_err_sum += f64::from((self.preds_s[i] - true_rem).abs());
        }
        let step50_u_signed_err_sum: f64 = self
            .step50_preds_u
            .iter()
            .map(|&p| f64::from(p - utility))
            .sum();
        let elapsed_us = self.t0.elapsed().as_micros() as u64;
        ValOodEpisodeOutcome {
            case_index: self.case.case_index,
            bucket: self.case.bucket,
            completed,
            broken,
            truncated: self.truncated,
            full_goal,
            utility,
            steps: self.steps,
            adv_steps: self.adv_steps,
            sims_total: self.sims_total,
            elapsed_us,
            solve_elapsed_us: elapsed_us,
            u_raw_abs_err_sum: u_err_sum,
            e_steps_abs_err_sum: s_err_sum,
            cal_samples: self.preds_u.len(),
            e_steps_cal_samples: self.preds_s.len(),
            step50_steps: self.step50_steps,
            step50_u_signed_err_sum,
            step50_u_cal_samples: self.step50_preds_u.len(),
            step50_observe_steps: self.step50_observe_steps,
            step50_careful_obs_steps: self.step50_careful_obs_steps,
            req_q_episode: self.req_q > 0,
            premature_byregot: self.premature_byregot,
        }
    }
}

struct ValOodLockstepSlot<'a> {
    search: StepSearchMachine,
    active: Option<ActiveValOodCase<'a>>,
}

impl<'a> ValOodLockstepSlot<'a> {
    fn new() -> Self {
        Self {
            search: StepSearchMachine::new(),
            active: None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn advance_until_eval_or_exhausted(
        &mut self,
        next_case: &AtomicUsize,
        suite: &'a [ValOodCase],
        model: &IcxvModel,
        supported_mask: &[bool; NUM_ACTIONS],
        sims_per_step: u32,
        c_scale: f32,
        completed_out: &mut Vec<ValOodEpisodeOutcome>,
    ) -> bool {
        loop {
            if self.active.is_none() {
                let idx = next_case.fetch_add(1, Ordering::Relaxed);
                if idx >= suite.len() {
                    return false;
                }
                self.active = Some(ActiveValOodCase::new(&suite[idx], model));
            }
            let cur = self.active.as_mut().expect("active val_ood case");
            let task = &cur.case.task;
            let spec = &task.spec;
            while !cur.state.is_terminal(spec) {
                if let Some(h_lim) = task.horizon_limit
                    && cur.adv_steps >= usize::from(h_lim)
                {
                    cur.truncated = true;
                    break;
                }
                if cur.steps >= MAX_EPISODE_STEPS {
                    cur.truncated = true;
                    break;
                }
                let horizon_rem = task
                    .horizon_limit
                    .map(|h| h.saturating_sub(cur.adv_steps as u16));
                let search_cfg = ChancePuctConfig {
                    sims: sims_per_step,
                    c_scale,
                    broken_penalty_steps: 0.0,
                    comp_bonus: 0.0,
                    root_prior_temp: 1.0,
                    root_dirichlet_alpha: 0.0,
                    root_dirichlet_eps: 0.0,
                    horizon_rem,
                    ..ChancePuctConfig::default()
                };
                let search_seed = cur.rng.next_u64();
                match self.search.start_step(
                    &cur.state,
                    task,
                    &cur.feat_ctx,
                    supported_mask,
                    &search_cfg,
                    0.0,
                    search_seed,
                ) {
                    None => break,
                    Some(StepProgress::NeedsEval) => return true,
                    Some(StepProgress::Finished(out)) => {
                        if !cur.apply_search_output(out) {
                            break;
                        }
                    }
                }
            }
            let done = self.active.take().expect("active val_ood case");
            completed_out.push(done.finalize());
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_val_ood_cases_lockstep_icxv(
    model: &IcxvModel,
    supported_mask: &[bool; NUM_ACTIONS],
    suite: &[ValOodCase],
    sims_per_step: u32,
    c_scale: f32,
    num_threads: usize,
    batch_size: usize,
    pool: &rayon::ThreadPool,
) -> Vec<ValOodEpisodeOutcome> {
    let bsz = batch_size.clamp(1, MAX_LOCKSTEP_BATCH);
    let num_workers = num_threads.clamp(1, 64).min(suite.len().max(1));
    let next_case = AtomicUsize::new(0);

    let mut per_worker: Vec<Vec<ValOodEpisodeOutcome>> = pool.install(|| {
        (0..num_workers)
            .into_par_iter()
            .map(|_| {
                let mut slots: Vec<ValOodLockstepSlot<'_>> =
                    (0..bsz).map(|_| ValOodLockstepSlot::new()).collect();
                let mut local_out: Vec<ValOodEpisodeOutcome> = Vec::new();
                let mut ready_flags = [false; MAX_LOCKSTEP_BATCH];

                for (s_idx, slot) in slots.iter_mut().enumerate() {
                    ready_flags[s_idx] = slot.advance_until_eval_or_exhausted(
                        &next_case,
                        suite,
                        model,
                        supported_mask,
                        sims_per_step,
                        c_scale,
                        &mut local_out,
                    );
                }

                let mut eval_out = [FastSearchOutput {
                    policy_logits: [f32::NEG_INFINITY; SIM_ACTION_COUNT],
                    u_mean: 0.0,
                    steps_mean: 0.0,
                    p_comp: 0.0,
                    p_full: 0.0,
                }; MAX_LOCKSTEP_BATCH];

                loop {
                    let mut ready_ids = [0usize; MAX_LOCKSTEP_BATCH];
                    let mut ready_len = 0usize;
                    for (s_idx, &is_ready) in ready_flags.iter().enumerate().take(bsz) {
                        if is_ready {
                            ready_ids[ready_len] = s_idx;
                            ready_len += 1;
                        }
                    }
                    if ready_len == 0 {
                        break;
                    }
                    {
                        let mut rcs: [&IcxvRootContext; MAX_LOCKSTEP_BATCH] =
                            [&slots[ready_ids[0]].active.as_ref().unwrap().root_ctx;
                                MAX_LOCKSTEP_BATCH];
                        let mut fts: [&[f32]; MAX_LOCKSTEP_BATCH] =
                            [&slots[ready_ids[0]].search.pending_features; MAX_LOCKSTEP_BATCH];
                        let mut lms = [0u64; MAX_LOCKSTEP_BATCH];
                        for k in 0..ready_len {
                            let sid = ready_ids[k];
                            rcs[k] = &slots[sid].active.as_ref().unwrap().root_ctx;
                            fts[k] = &slots[sid].search.pending_features;
                            lms[k] = slots[sid].search.pending_legal_mask_u64;
                        }
                        dispatch_packed_fast_search_batch(
                            model,
                            &rcs[..ready_len],
                            &fts[..ready_len],
                            &lms[..ready_len],
                            &mut eval_out,
                        );
                    }
                    for k in 0..ready_len {
                        let sid = ready_ids[k];
                        let slot = &mut slots[sid];
                        let progress = {
                            let cur = slot.active.as_ref().expect("ready slot has active case");
                            slot.search.receive_eval_and_advance(
                                eval_out[k],
                                &cur.case.task,
                                &cur.feat_ctx,
                                supported_mask,
                            )
                        };
                        match progress {
                            StepProgress::NeedsEval => {
                                ready_flags[sid] = true;
                            }
                            StepProgress::Finished(out) => {
                                let stepped = {
                                    let cur = slot.active.as_mut().expect("active case");
                                    cur.apply_search_output(out)
                                };
                                if !stepped {
                                    let done = slot.active.take().expect("active case");
                                    local_out.push(done.finalize());
                                }
                                ready_flags[sid] = slot.advance_until_eval_or_exhausted(
                                    &next_case,
                                    suite,
                                    model,
                                    supported_mask,
                                    sims_per_step,
                                    c_scale,
                                    &mut local_out,
                                );
                            }
                        }
                    }
                }
                local_out
            })
            .collect()
    });

    let mut outcomes: Vec<ValOodEpisodeOutcome> = Vec::with_capacity(suite.len());
    for mut chunk in per_worker.drain(..) {
        outcomes.append(&mut chunk);
    }
    outcomes.sort_by_key(|o| o.case_index);
    outcomes
}

/// Evaluate a [`PolicyValueOracle`] across `val_ood_v1` with an explicit Completed-Q `c_scale`.
pub fn run_val_ood_v1_eval_with_c_scale(
    oracle: &dyn PolicyValueOracle,
    sims_per_step: u32,
    c_scale: f32,
    num_threads: usize,
) -> ValOodReport {
    run_val_ood_v1_eval_with_options(
        oracle,
        sims_per_step,
        c_scale,
        num_threads,
        MAX_LOCKSTEP_BATCH,
    )
}

/// Evaluate a [`PolicyValueOracle`] across `val_ood_v1` with explicit `c_scale` and lockstep `batch_size`.
pub fn run_val_ood_v1_eval_with_options(
    oracle: &dyn PolicyValueOracle,
    sims_per_step: u32,
    c_scale: f32,
    num_threads: usize,
    batch_size: usize,
) -> ValOodReport {
    let suite = build_frozen_val_ood_v1();
    let t0 = Instant::now();
    let pool = build_actor_thread_pool(num_threads);
    let outcomes: Vec<ValOodEpisodeOutcome> = if let Some(model) = oracle.icxv_model()
        && sims_per_step > 0
        && batch_size > 1
        && !suite.is_empty()
    {
        let supported_mask = oracle.supported_action_mask();
        run_val_ood_cases_lockstep_icxv(
            model,
            &supported_mask,
            &suite,
            sims_per_step,
            c_scale,
            num_threads,
            batch_size,
            &pool,
        )
    } else {
        pool.install(|| {
            suite
                .par_iter()
                .map(|c| eval_single_val_ood_case(c, oracle, sims_per_step, c_scale))
                .collect()
        })
    };
    let wall_secs = t0.elapsed().as_secs_f64();
    aggregate_val_ood_report(&outcomes, wall_secs)
}

/// Evaluate a production [`ExpertOnlineSolver`] (`PureRl` / `RlPuct` / `RlShDet`) with
/// wall-clock millisecond budgets across the frozen 530-episode 11-bucket `val_ood_v1` suite.
///
/// Uses the exact production `ExpertSolverConfig` defaults (tree reuse + adaptive time +
/// `ICXV` `c_scale = 0.30` via `effective_sh_det_config`), persistently reusing one
/// `ExpertOnlineSolver` instance per worker thread (`set_seed` + `reset_search_cache` per
/// episode) to avoid repeated search-pool teardown and arena jitter. Set `episode_workers = 1`
/// for strictly uncontended wall-clock and single-solver RSS measurements.
pub fn run_val_ood_v1_prod_eval(
    weights_path: &Path,
    engine: ExpertSolverEngine,
    budget_ms: u64,
    search_threads: usize,
    episode_workers: usize,
) -> Result<ValOodReport, String> {
    let eval = Arc::new(MlpPolicyValueEvaluator::load_from_file(weights_path)?);
    let suite = build_frozen_val_ood_v1();
    let t0 = Instant::now();
    let workers = episode_workers.clamp(1, 64);
    let s_threads = search_threads.clamp(1, 16);

    let make_solver = || -> ExpertOnlineSolver {
        let base_cfg = ExpertSolverConfig {
            budget_ms: budget_ms.max(1),
            num_threads: s_threads,
            top_k: 4,
            collectible_goal_mode: CollectibleGoalMode::MultiTier,
            ..ExpertSolverConfig::default()
        };
        ExpertOnlineSolver::with_engine(engine, Some(Arc::clone(&eval)), base_cfg)
    };

    let run_case_with_solver =
        |slot: &mut Option<ExpertOnlineSolver>, case: &ValOodCase| -> ValOodEpisodeOutcome {
            let task = &case.task;
            let mut spec = task.spec.clone();
            spec.quality_tiers = task.quality_tiers;
            spec.utility_weights = task.utility_weights;
            let mut solver = slot
                .take()
                .expect("persistent worker ExpertOnlineSolver")
                .with_speed_preference(SpeedPreferenceMode::Manual(
                    task.step_cost_u.clamp(0.0, 1.0),
                ))
                .with_max_steps_limit(task.horizon_limit);
            solver.set_seed(case.episode_seed ^ 0x9E37_79B9_7F4A_7C15);
            solver.reset_search_cache();

            let mut state = ExpertState::initial(&spec);
            let mut rng = FastRng::new(case.episode_seed);
            let mut preds_u = Vec::with_capacity(40);
            let mut preds_s: Vec<Option<f32>> = Vec::with_capacity(40);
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
            let mut sims_total = 0u64;
            let mut solve_elapsed_us = 0u64;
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
                if steps >= MAX_EPISODE_STEPS {
                    truncated = true;
                    break;
                }
                let out = solver.solve(&state, &spec);
                sims_total += out.simulations;
                solve_elapsed_us += out.elapsed_us;
                let pred_u = if out.win_prob.is_finite() {
                    out.win_prob
                } else {
                    0.0
                };
                preds_u.push(pred_u);
                preds_s.push(out.expected_remaining_steps.filter(|s| s.is_finite()));
                adv_before.push(adv_steps);

                let chosen = out.recommendations.first().map(|r| r.action).or_else(|| {
                    let (legal, legal_len, _, _) =
                        legal_actions_and_mask(&state, &spec, &[true; NUM_ACTIONS]);
                    (legal_len > 0).then_some(legal[0])
                });
                let Some(act) = chosen else {
                    break;
                };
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
                let Some(next_st) = sample_next_state(&state, &spec, act, &mut rng) else {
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

            *slot = Some(solver);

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
            let step50_u_signed_err_sum: f64 =
                step50_preds_u.iter().map(|&p| f64::from(p - utility)).sum();

            ValOodEpisodeOutcome {
                case_index: case.case_index,
                bucket: case.bucket,
                completed,
                broken,
                truncated,
                full_goal,
                utility,
                steps,
                adv_steps,
                sims_total,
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
            }
        };

    let outcomes: Vec<ValOodEpisodeOutcome> = if workers == 1 {
        let mut solver_slot = Some(make_solver());
        suite
            .iter()
            .map(|c| run_case_with_solver(&mut solver_slot, c))
            .collect()
    } else {
        let pool = build_actor_thread_pool(workers);
        pool.install(|| {
            suite
                .par_iter()
                .map_init(|| Some(make_solver()), run_case_with_solver)
                .collect()
        })
    };
    let wall_secs = t0.elapsed().as_secs_f64();
    Ok(aggregate_val_ood_report(&outcomes, wall_secs))
}

// ═══════════════════════════════════════════════════════════════════════════
// Stage 0: Zero-Leakage Safe BC Teacher Collector (`bc-teacher-v1`)
// ═══════════════════════════════════════════════════════════════════════════

/// Configuration for Stage 0 zero-leakage safe BC teacher collection (`bc-teacher-v1`).
/// Uses strictly the built-in weight-free [`ExpertOnlineSolver::heuristic`] +
/// [`ProgressFinishOracle`] — NEVER loads `craft-rl-v1.bin` or any external model weights.
#[derive(Debug, Clone)]
pub struct BcTeacherConfig {
    pub episodes: usize,
    pub num_threads: usize,
    pub seed: u64,
    /// Per-step budget in milliseconds (used when `sims` is `None`; default `6`).
    pub budget_ms: u64,
    /// Optional deterministic simulation cap per step for `HeuristicMcts` (default `Some(192)`).
    pub sims: Option<u32>,
    /// Hard episode step cap (default `85`).
    pub max_steps: usize,
}

impl Default for BcTeacherConfig {
    fn default() -> Self {
        Self {
            episodes: 256,
            num_threads: 28,
            seed: 0xBC7E_2026_0001,
            budget_ms: 6,
            sims: Some(192),
            max_steps: MAX_EPISODE_STEPS,
        }
    }
}

fn run_single_bc_teacher_episode(ep_idx: usize, cfg: &BcTeacherConfig) -> EpisodePlayOutput {
    let ep_seed = episode_seed(cfg.seed, ep_idx);
    let mut rng = FastRng::new(ep_seed);
    let task = sample_curriculum_v1_task(&mut rng);
    let spec = &task.spec;
    let u_cond = task.step_cost_u.clamp(0.0, 1.0);
    let feat_ctx = StaticFeatureContextV1::new(
        spec,
        task.quality_tiers,
        task.utility_weights,
        u_cond,
        task.horizon_limit.is_some(),
    );
    let mut finish_oracle = ProgressFinishOracle::new_for_training();
    let solver_cfg = ExpertSolverConfig {
        budget_ms: cfg.budget_ms.max(1),
        num_threads: 1,
        top_k: ACT_DIM,
        seed: ep_seed ^ 0x51A7_1234_ABCD_EF01,
        speed_preference: SpeedPreferenceMode::Manual(u_cond),
        max_steps_limit: task.horizon_limit,
        collectible_goal_mode: CollectibleGoalMode::MultiTier,
        enable_tree_reuse: false,
        enable_adaptive_time: false,
        ..ExpertSolverConfig::default()
    };
    let mut solver = ExpertOnlineSolver::heuristic(solver_cfg).with_sh_det_config(ShDetConfig {
        max_sims: cfg.sims,
        ..ShDetConfig::default()
    });

    let mut state = ExpertState::initial(spec);
    let all_supported = [true; NUM_ACTIONS];
    let mut step_features = Vec::with_capacity(36);
    let mut step_policies = Vec::with_capacity(36);
    let mut step_legal_masks = Vec::with_capacity(36);
    let mut step_v_mix = Vec::with_capacity(36);
    let mut step_adv_before = Vec::with_capacity(36);
    let mut adv_steps = 0usize;
    let mut total_steps = 0usize;
    let mut sims_total = 0u64;
    let mut horizon_timed_out = false;
    let mut step_cap_truncated = false;
    let goal_q = task.quality_goal();

    while !state.is_terminal(spec) {
        if let Some(h_lim) = task.horizon_limit
            && adv_steps >= usize::from(h_lim)
        {
            horizon_timed_out = true;
            break;
        }
        if total_steps >= cfg.max_steps || adv_steps >= SELF_PLAY_MAX_ADV_STEPS {
            step_cap_truncated = true;
            break;
        }
        let (legal, legal_len, _legal_bool, legal_mask) =
            legal_actions_and_mask(&state, spec, &all_supported);
        if legal_len == 0 {
            break;
        }

        let horizon_rem = task
            .horizon_limit
            .map(|h| h.saturating_sub(adv_steps as u16));
        let oracle_horizon = horizon_rem
            .map(|h| h.min(u16::from(UNLIMITED_FINISH_HORIZON)) as u8)
            .unwrap_or(UNLIMITED_FINISH_HORIZON);
        let quality_met = state.quality >= goal_q;

        // Always query fast per-thread ProgressFinishOracle (zero heap, <1us/step) so Stage-0 BC
        // never steps into an unfinishable durability/CP/horizon trap when a guaranteed safe move exists.
        let (_, _, safe_mask, has_safe) =
            finish_oracle.safe_action_mask_stack(&state, spec, oracle_horizon);

        let mut policy = [0.0f32; ACT_DIM];
        let mut chosen_opt: Option<ExpertAction> = None;
        let mut v_mix_step = 0.5f32;

        // Fast exact finish path: once quality goal is already met, execute guaranteed min-step finish.
        if quality_met
            && let Some(seq) =
                finish_oracle.find_min_step_finish_sequence(&state, spec, oracle_horizon)
            && let Some(&fin_act) = seq.first()
        {
            let ai = action_index(fin_act);
            if ((legal_mask >> ai) & 1) != 0 {
                chosen_opt = Some(fin_act);
                policy[ai] = 1.0;
                v_mix_step = 1.0;
            }
        }

        let mut solve_out_opt = None;
        if chosen_opt.is_none() {
            let step_seed = rng.next_u64();
            solver.set_seed(step_seed);
            let solve_out = solver.solve(&state, spec);
            sims_total += solve_out.simulations;
            v_mix_step = solve_out.win_prob.clamp(0.0, 1.0);

            // When ProgressFinishOracle proves safe finishable actions exist (`has_safe`), NEVER
            // downgrade to an unsafe recommendation — prefer safe recommendations first, else
            // fall through to the deterministic safe-mask finish fallback below.
            let valid_recs: Vec<_> = solve_out
                .recommendations
                .iter()
                .filter(|r| {
                    let ai = action_index(r.action);
                    if ((legal_mask >> ai) & 1) == 0 {
                        return false;
                    }
                    if is_dominated_search_action(&state, spec, r.action) {
                        return false;
                    }
                    if has_safe && !safe_mask[ai] {
                        return false;
                    }
                    true
                })
                .collect();

            if !valid_recs.is_empty() {
                chosen_opt = Some(valid_recs[0].action);
                if solve_out.in_deterministic_kill_zone {
                    let top_idx = action_index(valid_recs[0].action);
                    if valid_recs.len() == 1 {
                        policy[top_idx] = 1.0;
                    } else {
                        policy[top_idx] = 0.92;
                        let rest_w = 0.08 / (valid_recs.len() - 1) as f32;
                        for r in &valid_recs[1..] {
                            policy[action_index(r.action)] += rest_w;
                        }
                    }
                } else {
                    let mut sum_w = 0.0f32;
                    for r in &valid_recs {
                        let w = (r.visits.max(1) as f32).powf(1.15);
                        policy[action_index(r.action)] += w;
                        sum_w += w;
                    }
                    if sum_w > 0.0 {
                        for p in &mut policy {
                            *p /= sum_w;
                        }
                    } else {
                        policy[action_index(valid_recs[0].action)] = 1.0;
                    }
                }
            } else if has_safe {
                // Guaranteed safe fallback: follow min-step deterministic finish action if available,
                // otherwise pick highest-progress safe non-dominated action.
                if let Some(seq) =
                    finish_oracle.find_min_step_finish_sequence(&state, spec, oracle_horizon)
                    && let Some(&fin_act) = seq.first()
                {
                    let ai = action_index(fin_act);
                    if ((legal_mask >> ai) & 1) != 0 && safe_mask[ai] {
                        chosen_opt = Some(fin_act);
                        policy[ai] = 1.0;
                    }
                }
                if chosen_opt.is_none() {
                    let mut best_act = None;
                    let mut best_score = i64::MIN;
                    for &act in &legal[..legal_len] {
                        let ai = action_index(act);
                        if !safe_mask[ai] {
                            continue;
                        }
                        let p_gain = i64::from(ExpertSim::progress_gain(&state, spec, act));
                        let dom_pen = if is_dominated_search_action(&state, spec, act) {
                            -100_000
                        } else {
                            0
                        };
                        let sc = p_gain + dom_pen;
                        if sc > best_score {
                            best_score = sc;
                            best_act = Some(act);
                        }
                    }
                    if let Some(act) = best_act {
                        chosen_opt = Some(act);
                        policy[action_index(act)] = 1.0;
                    }
                }
            }
            solve_out_opt = Some(solve_out);
        }

        let chosen = chosen_opt.unwrap_or_else(|| {
            let fallback = solve_out_opt
                .as_ref()
                .and_then(|so| so.recommendations.first().map(|r| r.action))
                .filter(|&a| ((legal_mask >> action_index(a)) & 1) != 0)
                .unwrap_or(legal[0]);
            policy = [0.0f32; ACT_DIM];
            policy[action_index(fallback)] = 1.0;
            fallback
        });

        let feat128 = feat_ctx.encode_state(&state, horizon_rem);
        step_features.push(feat128);
        step_policies.push(policy);
        step_legal_masks.push(legal_mask);
        step_v_mix.push(v_mix_step);
        step_adv_before.push(adv_steps);

        if chosen.advances_step() {
            adv_steps += 1;
        }
        total_steps += 1;

        let Some(next_st) = sample_next_state(&state, spec, chosen, &mut rng) else {
            break;
        };
        state = next_st;
    }

    let completed = state.is_completed(spec) && !step_cap_truncated && !horizon_timed_out;
    let z_mc = if completed {
        task.terminal_utility(&state)
    } else {
        0.0
    };
    let full_goal = completed && task.reached_full_goal(&state);
    let p_comp = if completed { 1.0 } else { 0.0 };
    let p_full = if full_goal { 1.0 } else { 0.0 };
    let q_ratio = if completed {
        if spec.max_quality == 0 {
            1.0
        } else {
            (state.quality as f32 / spec.max_quality as f32).clamp(0.0, 1.0)
        }
    } else {
        0.0
    };
    let tiers_hit = if completed {
        [
            if state.quality >= task.quality_tiers[0] {
                1.0
            } else {
                0.0
            },
            if state.quality >= task.quality_tiers[1] {
                1.0
            } else {
                0.0
            },
            if state.quality >= task.quality_tiers[2] {
                1.0
            } else {
                0.0
            },
        ]
    } else {
        [0.0; 3]
    };

    let n = step_features.len();
    let mut records = Vec::with_capacity(n);
    for i in 0..n {
        let is_full = if step_cap_truncated { 0 } else { 1 };
        let steps_rem = if step_cap_truncated {
            SELF_PLAY_MAX_ADV_STEPS as f32
        } else {
            adv_steps.saturating_sub(step_adv_before[i]) as f32
        };
        records.push(AzShardRecord {
            features: step_features[i],
            policy_target: step_policies[i],
            legal_mask: step_legal_masks[i],
            z_mc,
            v_mix: step_v_mix[i],
            steps_rem,
            p_comp,
            p_full,
            q_ratio,
            tiers_hit,
            sample_weight: 1.0,
            is_full_search: is_full,
            ..AzShardRecord::default()
        });
    }

    EpisodePlayOutput {
        records,
        trajectory: None,
        sims_total,
        completed,
        full_goal,
        utility: z_mc,
        steps: total_steps,
    }
}

/// Run Stage 0 zero-leakage safe BC teacher collection over `curriculum_v1` using strictly the
/// built-in weight-free [`ExpertOnlineSolver::heuristic`] + [`ProgressFinishOracle`].
pub fn run_bc_teacher_v1(
    cfg: &BcTeacherConfig,
    out_shard: &Path,
) -> Result<(AzShardHeader, ActorRunSummary), String> {
    let t0 = Instant::now();
    let pool = build_actor_thread_pool(cfg.num_threads);
    let outputs: Vec<EpisodePlayOutput> = pool.install(|| {
        (0..cfg.episodes)
            .into_par_iter()
            .map(|ep_idx| run_single_bc_teacher_episode(ep_idx, cfg))
            .collect()
    });

    let mut writer = AzShardWriter::create(out_shard)
        .map_err(|e| format!("failed to create bc shard {}: {e}", out_shard.display()))?;
    let mut full_records = 0u64;
    let mut fast_records = 0u64;
    let mut total_sims = 0u64;
    let mut comp_cnt = 0usize;
    let mut full_cnt = 0usize;
    let mut util_sum = 0.0f64;
    let mut steps_sum = 0usize;

    for ep in &outputs {
        total_sims += ep.sims_total;
        if ep.completed {
            comp_cnt += 1;
        }
        if ep.full_goal {
            full_cnt += 1;
        }
        util_sum += f64::from(ep.utility);
        steps_sum += ep.steps;
        for rec in &ep.records {
            writer.write_record(rec).map_err(|e| e.to_string())?;
            if rec.is_full_search == 1 {
                full_records += 1;
            } else {
                fast_records += 1;
            }
        }
    }

    let hdr = writer.finish().map_err(|e| e.to_string())?;
    let wall_secs = t0.elapsed().as_secs_f64();
    let shard_bytes = std::fs::metadata(out_shard).map(|m| m.len()).unwrap_or(0);
    let n_eps = cfg.episodes.max(1) as f64;
    let summary = ActorRunSummary {
        episodes: cfg.episodes,
        records_written: hdr.num_records,
        full_search_records: full_records,
        fast_search_records: fast_records,
        total_sims,
        wall_secs,
        sims_per_sec: if wall_secs > 0.0 {
            total_sims as f64 / wall_secs
        } else {
            0.0
        },
        records_per_sec: if wall_secs > 0.0 {
            hdr.num_records as f64 / wall_secs
        } else {
            0.0
        },
        completion_rate: (comp_cnt as f64 / n_eps) as f32,
        full_goal_rate: (full_cnt as f64 / n_eps) as f32,
        mean_utility: (util_sum / n_eps) as f32,
        mean_steps: (steps_sum as f64 / n_eps) as f32,
        shard_bytes,
    };
    Ok((hdr, summary))
}

// ═══════════════════════════════════════════════════════════════════════════
// Stage 1: High-Throughput Masked PPO Rollout Collector (`ppo-rollout-v1`)
// ═══════════════════════════════════════════════════════════════════════════

/// Configuration for Stage 1 high-throughput 28T `B=8` lockstep Masked PPO rollout collection.
#[derive(Debug, Clone)]
pub struct PpoRolloutConfig {
    pub episodes: usize,
    pub num_threads: usize,
    pub batch_size: usize,
    pub seed: u64,
    /// Sampling softmax temperature (`> 0.0`, default `1.0`).
    pub temp: f32,
    /// Annealed dense quality-ratio shaping coefficient (`shaping_alpha * q_ratio^3`, default `0.0`).
    pub shaping_alpha: f32,
    /// Explicit negative terminal reward on durability-0 bust (default `-0.18`).
    pub bust_penalty: f32,
    /// Explicit negative terminal reward on step-cap / horizon truncation (default `-0.18`).
    pub trunc_penalty: f32,
    /// GAE smoothing factor (`lambda`, default `0.95`, undiscounted `gamma = 1.0`).
    pub gae_lambda: f32,
    /// Hard-threshold completion floor in PPO advantage shaping (default `0.02`; never affects `z_mc`).
    pub completion_floor: f32,
}

impl Default for PpoRolloutConfig {
    fn default() -> Self {
        Self {
            episodes: 4096,
            num_threads: 28,
            batch_size: MAX_LOCKSTEP_BATCH,
            seed: 0x0990_2026_0001,
            temp: 1.0,
            shaping_alpha: 0.0,
            bust_penalty: -0.18,
            trunc_penalty: -0.18,
            gae_lambda: 0.95,
            completion_floor: 0.02,
        }
    }
}

/// Summary statistics returned by [`run_ppo_rollout_v1`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PpoRolloutSummary {
    pub episodes: usize,
    pub records_written: u64,
    pub wall_secs: f64,
    pub episodes_per_sec: f64,
    pub records_per_sec: f64,
    pub completion_rate: f32,
    pub full_goal_rate: f32,
    pub mean_utility: f32,
    pub mean_steps: f32,
    pub breaks: usize,
    pub timeouts: usize,
    pub file_bytes: u64,
}

#[inline]
fn classify_ppo_bucket_id(task: &CurriculumTaskV1) -> u8 {
    match task.level_tier {
        LevelTier::Lv50To64 => 1,
        LevelTier::Lv65To79 | LevelTier::Lv80To90 => 2,
        LevelTier::Ext80Lv110 => 8,
        LevelTier::Lv91To100 => {
            if is_bucket4_hard_expert_task(task) {
                4
            } else if is_normal_four_ball_top_tier_task(task) {
                7
            } else if is_b3_tight_cp_four_ball_standard_hq_task(task) {
                3
            } else if task.mechanics.ssh_charges > 0 || task.mechanics.material_miracle_charges > 0
            {
                6
            } else if task.spec.max_durability <= 45 {
                5
            } else {
                3
            }
        }
    }
}

#[inline]
fn ppo_filtered_legal_mask(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    supported_mask: &[bool; NUM_ACTIONS],
) -> u64 {
    let (legal, legal_len, _bool_mask, raw_mask) =
        legal_actions_and_mask(state, spec, supported_mask);
    if legal_len == 0 {
        return 0;
    }
    let mut filtered = 0u64;
    for &act in &legal[..legal_len] {
        if !is_dominated_search_action(state, spec, act) {
            filtered |= 1u64 << action_index(act);
        }
    }
    if filtered != 0 { filtered } else { raw_mask }
}

/// Sample one action from masked policy logits at temperature `temp`, returning
/// `(action_idx, old_logp)` where `old_logp = log pi_old(action_idx | s)` strictly over `legal_mask`.
#[inline]
fn sample_masked_ppo_action(
    policy_logits: &[f32; ACT_DIM],
    legal_mask: u64,
    temp: f32,
    rng: &mut FastRng,
) -> (usize, f32) {
    let eff_temp = if temp.is_finite() && temp > 1e-3 {
        temp
    } else {
        1.0
    };
    let inv_t = 1.0 / eff_temp;

    let mut max_l = f32::NEG_INFINITY;
    let mut first_legal = 0usize;
    let mut found_any = false;
    let mut best_idx = 0usize;
    for (i, &l) in policy_logits.iter().enumerate() {
        if ((legal_mask >> i) & 1) == 0 {
            continue;
        }
        if !found_any {
            first_legal = i;
            best_idx = i;
            found_any = true;
        }
        let s = if l.is_finite() { l * inv_t } else { -1e9 };
        if s > max_l {
            max_l = s;
            best_idx = i;
        }
    }
    if !found_any {
        return (0, 0.0);
    }

    let mut probs = [0.0f32; ACT_DIM];
    let mut sum_exp = 0.0f64;
    for (i, &l) in policy_logits.iter().enumerate() {
        if ((legal_mask >> i) & 1) == 0 {
            continue;
        }
        let s = if l.is_finite() { l * inv_t } else { -1e9 };
        let e = f64::from(s - max_l).exp();
        probs[i] = e as f32;
        sum_exp += e;
    }

    if !(sum_exp > 0.0 && sum_exp.is_finite()) {
        return (first_legal, 0.0);
    }
    let log_z = f64::from(max_l) + sum_exp.ln();

    // Greedy argmax when temp <= 1e-3; categorical sampling otherwise
    let chosen = if !temp.is_finite() || temp <= 1e-3 {
        best_idx
    } else {
        let mut draw = rng.next_f32() as f64 * sum_exp;
        let mut sel = first_legal;
        for (i, &w) in probs.iter().enumerate() {
            if ((legal_mask >> i) & 1) == 0 {
                continue;
            }
            draw -= f64::from(w);
            if draw <= 0.0 {
                sel = i;
                break;
            }
            sel = i;
        }
        sel
    };

    let chosen_scaled = if policy_logits[chosen].is_finite() {
        f64::from(policy_logits[chosen] * inv_t)
    } else {
        -1e9
    };
    let old_logp = (chosen_scaled - log_z).min(0.0) as f32;
    (chosen, old_logp)
}

struct PpoEpisodeOutput {
    episode_id: usize,
    records: Vec<AzPpoRecord>,
    completed: bool,
    full_goal: bool,
    busted: bool,
    truncated: bool,
    utility: f32,
    steps: usize,
}

struct ActivePpoEpisode {
    ep_idx: usize,
    rng: FastRng,
    task: CurriculumTaskV1,
    feat_ctx: StaticFeatureContextV1,
    root_ctx: Option<IcxvRootContext>,
    state: ExpertState,
    pending_features: [f32; FEAT_DIM],
    pending_legal_mask: u64,
    step_features: Vec<[f32; FEAT_DIM]>,
    step_legal_masks: Vec<u64>,
    step_actions: Vec<u32>,
    step_old_logp: Vec<f32>,
    step_old_values: Vec<f32>,
    step_adv_deltas: Vec<f32>,
    step_adv_before: Vec<usize>,
    adv_steps: usize,
    total_steps: usize,
    horizon_timed_out: bool,
    step_cap_truncated: bool,
}

impl ActivePpoEpisode {
    fn new(ep_idx: usize, model: Option<&IcxvModel>, seed: u64) -> Self {
        let ep_seed = episode_seed(seed, ep_idx);
        let mut rng = FastRng::new(ep_seed);
        let task = sample_curriculum_v1_task(&mut rng);
        let feat_ctx = StaticFeatureContextV1::new(
            &task.spec,
            task.quality_tiers,
            task.utility_weights,
            task.step_cost_u.clamp(0.0, 1.0),
            task.horizon_limit.is_some(),
        );
        let root_ctx = model.map(|m| m.prepare_root_from_features(feat_ctx.root_template()));
        let state = ExpertState::initial(&task.spec);
        Self {
            ep_idx,
            rng,
            task,
            feat_ctx,
            root_ctx,
            state,
            pending_features: [0.0; FEAT_DIM],
            pending_legal_mask: 0,
            step_features: Vec::with_capacity(36),
            step_legal_masks: Vec::with_capacity(36),
            step_actions: Vec::with_capacity(36),
            step_old_logp: Vec::with_capacity(36),
            step_old_values: Vec::with_capacity(36),
            step_adv_deltas: Vec::with_capacity(36),
            step_adv_before: Vec::with_capacity(36),
            adv_steps: 0,
            total_steps: 0,
            horizon_timed_out: false,
            step_cap_truncated: false,
        }
    }

    /// Prepare the next step's features & legal mask. Returns `false` if episode terminated.
    fn prepare_next_step(&mut self, supported_mask: &[bool; NUM_ACTIONS]) -> bool {
        let spec = &self.task.spec;
        if self.state.is_terminal(spec) {
            return false;
        }
        if let Some(h_lim) = self.task.horizon_limit
            && self.adv_steps >= usize::from(h_lim)
        {
            self.horizon_timed_out = true;
            return false;
        }
        if self.adv_steps >= SELF_PLAY_MAX_ADV_STEPS
            || self.total_steps >= SELF_PLAY_MAX_TOTAL_STEPS
        {
            self.step_cap_truncated = true;
            return false;
        }
        let legal_mask = ppo_filtered_legal_mask(&self.state, spec, supported_mask);
        if legal_mask == 0 {
            return false;
        }
        let horizon_rem = self
            .task
            .horizon_limit
            .map(|h| h.saturating_sub(self.adv_steps as u16));
        self.pending_features = self.feat_ctx.encode_state(&self.state, horizon_rem);
        self.pending_legal_mask = legal_mask;
        true
    }

    /// Consume batched NN forward output, sample action, and step environment.
    fn apply_eval(&mut self, policy_logits: &[f32; ACT_DIM], u_mean: f32, temp: f32) -> bool {
        let (act_idx, old_logp) =
            sample_masked_ppo_action(policy_logits, self.pending_legal_mask, temp, &mut self.rng);
        let act = ExpertAction::ALL[act_idx];
        let adv_delta = if act.advances_step() { 1.0f32 } else { 0.0f32 };

        self.step_features.push(self.pending_features);
        self.step_legal_masks.push(self.pending_legal_mask);
        self.step_actions.push(act_idx as u32);
        self.step_old_logp.push(old_logp);
        self.step_old_values.push(u_mean.clamp(0.0, 1.0));
        self.step_adv_deltas.push(adv_delta);
        self.step_adv_before.push(self.adv_steps);

        if act.advances_step() {
            self.adv_steps += 1;
        }
        self.total_steps += 1;

        let Some(next_st) = sample_next_state(&self.state, &self.task.spec, act, &mut self.rng)
        else {
            return false;
        };
        self.state = next_st;
        true
    }

    fn finalize(self, cfg: &PpoRolloutConfig) -> PpoEpisodeOutput {
        let spec = &self.task.spec;
        let truncated = self.step_cap_truncated || self.horizon_timed_out;
        let completed = self.state.is_completed(spec) && !truncated;
        let busted = !completed && !truncated;
        let z_mc = if completed {
            self.task.terminal_utility(&self.state)
        } else {
            0.0
        };
        let full_goal = completed && self.task.reached_full_goal(&self.state);
        let p_comp = if completed { 1.0 } else { 0.0 };
        let p_full = if full_goal { 1.0 } else { 0.0 };
        let q_ratio = if completed {
            if spec.max_quality == 0 {
                1.0
            } else {
                (self.state.quality as f32 / spec.max_quality as f32).clamp(0.0, 1.0)
            }
        } else {
            0.0
        };
        let tiers_hit = if completed {
            [
                if self.state.quality >= self.task.quality_tiers[0] {
                    1.0
                } else {
                    0.0
                },
                if self.state.quality >= self.task.quality_tiers[1] {
                    1.0
                } else {
                    0.0
                },
                if self.state.quality >= self.task.quality_tiers[2] {
                    1.0
                } else {
                    0.0
                },
            ]
        } else {
            [0.0; 3]
        };
        let aux_targets = [
            p_comp,
            p_full,
            q_ratio,
            tiers_hit[0],
            tiers_hit[1],
            tiers_hit[2],
        ];
        let mut flags = 0u32;
        if busted {
            flags |= AZPPO_FLAG_BUSTED;
        }
        if truncated {
            flags |= AZPPO_FLAG_TRUNCATED;
        }
        if completed {
            flags |= AZPPO_FLAG_COMPLETED;
        }
        if full_goal {
            flags |= AZPPO_FLAG_FULL_GOAL;
        }
        let bucket_id = classify_ppo_bucket_id(&self.task);

        let n = self.step_features.len();
        let mut records = Vec::with_capacity(n);
        if n > 0 {
            let lambda_u = lambda_from_u(self.task.step_cost_u.clamp(0.0, 1.0));
            let mut rewards = vec![0.0f32; n];
            for (r, &delta) in rewards.iter_mut().zip(self.step_adv_deltas.iter()) {
                *r = -lambda_u * delta;
            }
            let terminal_r = if busted {
                cfg.bust_penalty
            } else if truncated {
                cfg.trunc_penalty
            } else {
                let safe_u = if self.task.is_hard_step_quality() {
                    cfg.completion_floor + (1.0 - cfg.completion_floor) * z_mc
                } else {
                    z_mc
                };
                let shaping = if cfg.shaping_alpha > 0.0 {
                    cfg.shaping_alpha * q_ratio * q_ratio * q_ratio
                } else {
                    0.0
                };
                safe_u + shaping
            };
            rewards[n - 1] += terminal_r;

            let mut advantages = vec![0.0f32; n];
            let mut gae = 0.0f32;
            let gae_lam = cfg.gae_lambda.clamp(0.0, 1.0);
            for t in (0..n).rev() {
                let v_next = if t + 1 < n {
                    self.step_old_values[t + 1]
                } else {
                    0.0
                };
                let delta = rewards[t] + v_next - self.step_old_values[t];
                gae = delta + gae_lam * gae;
                advantages[t] = gae;
            }

            for (t, &adv) in advantages.iter().enumerate() {
                let steps_rem = if self.step_cap_truncated {
                    SELF_PLAY_MAX_ADV_STEPS as f32
                } else {
                    self.adv_steps.saturating_sub(self.step_adv_before[t]) as f32
                };
                records.push(AzPpoRecord {
                    features: self.step_features[t],
                    legal_mask: self.step_legal_masks[t],
                    action_idx: self.step_actions[t],
                    flags,
                    old_logp: self.step_old_logp[t],
                    old_value: self.step_old_values[t],
                    advantage: adv,
                    z_mc,
                    steps_rem,
                    sample_weight: 1.0,
                    aux_targets,
                    episode_id: self.ep_idx as u32,
                    step_idx: t.min(u16::MAX as usize) as u16,
                    bucket_id,
                    reserved: [0u8; 25],
                });
            }
        }

        PpoEpisodeOutput {
            episode_id: self.ep_idx,
            records,
            completed,
            full_goal,
            busted,
            truncated,
            utility: z_mc,
            steps: self.total_steps,
        }
    }
}

fn run_ppo_rollout_lockstep_icxv(
    model: &IcxvModel,
    supported_mask: &[bool; NUM_ACTIONS],
    cfg: &PpoRolloutConfig,
    pool: &rayon::ThreadPool,
) -> Vec<PpoEpisodeOutput> {
    let bsz = cfg.batch_size.clamp(1, MAX_LOCKSTEP_BATCH);
    let num_workers = cfg.num_threads.clamp(1, 64).min(cfg.episodes.max(1));
    let next_ep = AtomicUsize::new(0);

    let mut per_worker: Vec<Vec<PpoEpisodeOutput>> = pool.install(|| {
        (0..num_workers)
            .into_par_iter()
            .map(|_| {
                let mut slots: Vec<Option<ActivePpoEpisode>> = (0..bsz).map(|_| None).collect();
                let mut local_out: Vec<PpoEpisodeOutput> = Vec::new();
                let mut eval_out = [FastSearchOutput {
                    policy_logits: [f32::NEG_INFINITY; SIM_ACTION_COUNT],
                    u_mean: 0.0,
                    steps_mean: 0.0,
                    p_comp: 0.0,
                    p_full: 0.0,
                }; MAX_LOCKSTEP_BATCH];

                let refill = |slot: &mut Option<ActivePpoEpisode>,
                              out: &mut Vec<PpoEpisodeOutput>|
                 -> bool {
                    loop {
                        if let Some(ep) = slot.as_mut() {
                            if ep.prepare_next_step(supported_mask) {
                                return true;
                            }
                            let done = slot.take().expect("active ppo ep");
                            out.push(done.finalize(cfg));
                        }
                        let ep_idx = next_ep.fetch_add(1, Ordering::Relaxed);
                        if ep_idx >= cfg.episodes {
                            return false;
                        }
                        *slot = Some(ActivePpoEpisode::new(ep_idx, Some(model), cfg.seed));
                    }
                };

                for slot in &mut slots {
                    refill(slot, &mut local_out);
                }

                loop {
                    let mut ready_ids = [0usize; MAX_LOCKSTEP_BATCH];
                    let mut ready_len = 0usize;
                    for (sid, slot) in slots.iter().enumerate() {
                        if slot.is_some() {
                            ready_ids[ready_len] = sid;
                            ready_len += 1;
                        }
                    }
                    if ready_len == 0 {
                        break;
                    }
                    {
                        let first = slots[ready_ids[0]].as_ref().unwrap();
                        let mut rcs: [&IcxvRootContext; MAX_LOCKSTEP_BATCH] =
                            [first.root_ctx.as_ref().unwrap(); MAX_LOCKSTEP_BATCH];
                        let mut fts: [&[f32]; MAX_LOCKSTEP_BATCH] =
                            [&first.pending_features; MAX_LOCKSTEP_BATCH];
                        let mut lms = [0u64; MAX_LOCKSTEP_BATCH];
                        for k in 0..ready_len {
                            let ep = slots[ready_ids[k]].as_ref().unwrap();
                            rcs[k] = ep.root_ctx.as_ref().unwrap();
                            fts[k] = &ep.pending_features;
                            lms[k] = ep.pending_legal_mask;
                        }
                        dispatch_packed_fast_search_batch(
                            model,
                            &rcs[..ready_len],
                            &fts[..ready_len],
                            &lms[..ready_len],
                            &mut eval_out,
                        );
                    }
                    for k in 0..ready_len {
                        let sid = ready_ids[k];
                        let stepped = slots[sid].as_mut().unwrap().apply_eval(
                            &eval_out[k].policy_logits,
                            eval_out[k].u_mean,
                            cfg.temp,
                        );
                        if !stepped {
                            let done = slots[sid].take().expect("active ppo ep");
                            local_out.push(done.finalize(cfg));
                        }
                        refill(&mut slots[sid], &mut local_out);
                    }
                }
                local_out
            })
            .collect()
    });

    let mut all = Vec::with_capacity(cfg.episodes);
    for mut chunk in per_worker.drain(..) {
        all.append(&mut chunk);
    }
    all.sort_by_key(|ep| ep.episode_id);
    all
}

/// Run Stage 1 high-throughput Masked PPO rollouts over 0-leakage `curriculum_v1`, streaming
/// exact 608-byte `AZP1` records into `out_ppo`.
pub fn run_ppo_rollout_v1(
    oracle: &dyn PolicyValueOracle,
    cfg: &PpoRolloutConfig,
    out_ppo: &Path,
) -> Result<(AzPpoHeader, PpoRolloutSummary), String> {
    let t0 = Instant::now();
    let pool = build_actor_thread_pool(cfg.num_threads);
    let supported_mask = oracle.supported_action_mask();

    let outputs: Vec<PpoEpisodeOutput> = if let Some(model) = oracle.icxv_model() {
        run_ppo_rollout_lockstep_icxv(model, &supported_mask, cfg, &pool)
    } else {
        pool.install(|| {
            (0..cfg.episodes)
                .into_par_iter()
                .map(|ep_idx| {
                    let mut ep = ActivePpoEpisode::new(ep_idx, None, cfg.seed);
                    while ep.prepare_next_step(&supported_mask) {
                        let out = oracle.evaluate_features(&ep.pending_features);
                        if !ep.apply_eval(&out.policy_logits, out.u_raw, cfg.temp) {
                            break;
                        }
                    }
                    ep.finalize(cfg)
                })
                .collect()
        })
    };

    let mut writer = AzPpoWriter::create(out_ppo)
        .map_err(|e| format!("failed to create azppo {}: {e}", out_ppo.display()))?;
    let mut comp_cnt = 0usize;
    let mut full_cnt = 0usize;
    let mut breaks = 0usize;
    let mut timeouts = 0usize;
    let mut util_sum = 0.0f64;
    let mut steps_sum = 0usize;

    for ep in &outputs {
        if ep.completed {
            comp_cnt += 1;
        }
        if ep.full_goal {
            full_cnt += 1;
        }
        if ep.busted {
            breaks += 1;
        }
        if ep.truncated {
            timeouts += 1;
        }
        util_sum += f64::from(ep.utility);
        steps_sum += ep.steps;
        for rec in &ep.records {
            writer.write_record(rec).map_err(|e| e.to_string())?;
        }
    }

    let hdr = writer.finish().map_err(|e| e.to_string())?;
    let wall_secs = t0.elapsed().as_secs_f64();
    let file_bytes = std::fs::metadata(out_ppo).map(|m| m.len()).unwrap_or(0);
    let n_eps = cfg.episodes.max(1) as f64;
    let summary = PpoRolloutSummary {
        episodes: cfg.episodes,
        records_written: hdr.record_count,
        wall_secs,
        episodes_per_sec: if wall_secs > 0.0 {
            cfg.episodes as f64 / wall_secs
        } else {
            0.0
        },
        records_per_sec: if wall_secs > 0.0 {
            hdr.record_count as f64 / wall_secs
        } else {
            0.0
        },
        completion_rate: (comp_cnt as f64 / n_eps) as f32,
        full_goal_rate: (full_cnt as f64 / n_eps) as f32,
        mean_utility: (util_sum / n_eps) as f32,
        mean_steps: (steps_sum as f64 / n_eps) as f32,
        breaks,
        timeouts,
        file_bytes,
    };
    Ok((hdr, summary))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::azshard::read_shard_file;
    use crate::curriculum_v1::{CurriculumWing, LevelTier, UtilityCorner};
    use crate::sim::{ConditionWeights, CraftCondition, RecipeMatchSource};
    use tempfile::tempdir;

    /// Constant uniform-prior oracle returning configurable `u_raw` for deterministic tree tests.
    struct UniformConstantOracle {
        u_raw: f32,
        expected_steps: f32,
    }

    impl PolicyValueOracle for UniformConstantOracle {
        fn encode_features_128(
            &self,
            state: &ExpertState,
            spec: &ExpertRecipeSpec,
            quality_tiers: [u32; 3],
            weights: UtilityWeights,
            step_cost_u: f32,
            horizon_rem: Option<u16>,
            _mechanics: &MechanicTags,
        ) -> [f32; FEAT_DIM] {
            let mut out = [0.0f32; FEAT_DIM];
            let v5 = encode_features_v5(state, spec, quality_tiers, weights, step_cost_u);
            out[..FEATURE_DIM_V5].copy_from_slice(&v5);
            if let Some(h) = horizon_rem {
                out[91] = 1.0;
                out[92] = (f32::from(h) / MAX_EPISODE_STEPS as f32).clamp(0.0, 1.0);
                out[126] = 1.0;
            } else {
                out[91] = 0.0;
                out[92] = 1.0;
                out[126] = 0.0;
            }
            out
        }

        fn evaluate_features(&self, _features_128: &[f32; FEAT_DIM]) -> OracleOutput {
            let mut logits = [f32::NEG_INFINITY; ACT_DIM];
            logits[..NUM_ACTIONS].fill(0.0);
            OracleOutput {
                policy_logits: logits,
                u_raw: self.u_raw,
                u_std: None,
                p_comp: self.u_raw,
                p_full: self.u_raw,
                expected_steps: self.expected_steps,
                q_ratio: None,
                p_tiers: None,
            }
        }
    }

    fn make_unit_task(
        max_progress: u32,
        max_quality: u32,
        max_durability: u16,
        base_progress: u32,
        horizon_limit: Option<u16>,
        specialist: bool,
        ssh_charges: u8,
    ) -> CurriculumTaskV1 {
        let tiers = if max_quality == 0 {
            [0, 0, 0]
        } else {
            [max_quality, max_quality, max_quality]
        };
        let weights = if max_quality == 0 {
            UtilityWeights::pure_completion()
        } else {
            UtilityWeights::hard_threshold()
        };
        let spec = ExpertRecipeSpec {
            name_cn: "UnitTest".to_string(),
            recipe_level: 770,
            max_progress,
            max_quality,
            max_durability,
            base_progress,
            base_quality: 300,
            req_craftsmanship: 0,
            job_level: 100,
            max_cp: 700,
            is_expert: true,
            is_collectable: false,
            manipulation_unlocked: true,
            specialist,
            conditions: ConditionWeights::from_entries(vec![(CraftCondition::Normal, 1.0)]),
            recipe_id: None,
            target_quality: if max_quality > 0 {
                Some(max_quality)
            } else {
                None
            },
            recipe_job_level: 100,
            stellar_steady_hand_charges: ssh_charges,
            material_miracle_charges: 0,
            match_source: RecipeMatchSource::ManualPreset,
            splendorous_good_bonus: false,
            quality_tiers: tiers,
            utility_weights: weights,
        };
        CurriculumTaskV1 {
            spec,
            quality_tiers: tiers,
            utility_weights: weights,
            step_cost_u: 0.35,
            horizon_limit,
            mechanics: MechanicTags {
                ssh_charges,
                specialist,
                ..MechanicTags::default()
            },
            wing: CurriculumWing::WingBSynthetic,
            level_tier: LevelTier::Lv91To100,
            utility_corner: if max_quality == 0 {
                UtilityCorner::PureCompletion
            } else {
                UtilityCorner::HardThreshold
            },
        }
    }

    #[test]
    fn actor_v1_self_play_trajectory_reanalyze_and_value_only_refresh_regression() {
        let dir = tempdir().expect("tempdir");
        let shard_path = dir.path().join("smoke.azshard");
        let traj_path = dir.path().join("smoke.aztraj");
        let rean_traj_shard = dir.path().join("reanalyzed_traj.azshard");
        let val_only_shard = dir.path().join("value_only.azshard");

        let (oracle1, _) = ExpvV5Oracle::load_or_cold_start(None, 64, 1, 101).unwrap();
        let (oracle2, _) = ExpvV5Oracle::load_or_cold_start(None, 64, 1, 202).unwrap();

        let cfg = ActorV1Config {
            episodes: 8,
            num_threads: 4,
            full_search_prob: 0.30,
            full_sims: 24,
            fast_sims: 8,
            full_sample_weight: 1.0,
            fast_sample_weight: 1.0,
            seed: 0xBEEF_1234,
            ..ActorV1Config::default()
        };

        let (hdr, summary) = run_actor_v1_self_play(&oracle1, &cfg, &shard_path, Some(&traj_path))
            .expect("self-play smoke must succeed");
        assert_eq!(summary.episodes, 8);
        assert!(hdr.num_records > 0);
        assert_eq!(hdr.num_records, summary.records_written);
        assert_eq!(
            summary.full_search_records + summary.fast_search_records,
            hdr.num_records
        );

        let (read_hdr, recs) = read_shard_file(&shard_path).expect("read back self-play shard");
        assert_eq!(read_hdr, hdr);
        assert_eq!(recs.len() as u64, hdr.num_records);
        for rec in &recs {
            rec.validate()
                .expect("generated azshard record must be valid");
            assert_ne!(rec.legal_mask, 0);
            assert!(rec.steps_rem >= 0.0);
        }

        // P0 guard: 0-sim trajectory Reanalyze must be rejected!
        assert!(
            run_reanalyze_trajectories(&oracle2, &traj_path, &rean_traj_shard, 0, 4, 1).is_err(),
            "0-sim Reanalyze must error instead of producing raw prior policy_target"
        );

        // Full-search trajectory Reanalyze must improve policy over 0-sim raw prior AND preserve
        // all true terminal fields 100%.
        let (rhdr1, rsum1) =
            run_reanalyze_trajectories(&oracle2, &traj_path, &rean_traj_shard, 32, 4, 0xCAFE_0001)
                .expect("trajectory reanalyze must succeed");
        assert_eq!(rhdr1.num_records, hdr.num_records);
        assert_eq!(rsum1.episodes, 8);
        let (_, rrecs1) = read_shard_file(&rean_traj_shard).expect("read reanalyzed traj shard");
        assert_eq!(rrecs1.len(), recs.len());

        let mut max_diff_from_raw_prior = 0.0f32;
        for (a, b) in recs.iter().zip(rrecs1.iter()) {
            b.validate().expect("reanalyzed traj record valid");
            assert_eq!(b.is_full_search, 1);
            assert!((a.z_mc - b.z_mc).abs() < 1e-6);
            assert!((a.steps_rem - b.steps_rem).abs() < 1e-6);
            assert!((a.p_comp - b.p_comp).abs() < 1e-6);
            assert!((a.p_full - b.p_full).abs() < 1e-6);
            assert!((a.q_ratio - b.q_ratio).abs() < 1e-6);
            assert_eq!(a.tiers_hit, b.tiers_hit);

            // Compare against 0-sim raw oracle2 softmax prior
            let raw_out = oracle2.evaluate_features(&b.features);
            let mut max_l = f32::NEG_INFINITY;
            for (i, &logit) in raw_out.policy_logits.iter().enumerate().take(NUM_ACTIONS) {
                if (b.legal_mask & (1u64 << i)) != 0 {
                    max_l = max_l.max(logit);
                }
            }
            let mut raw_pi = [0.0f32; ACT_DIM];
            let mut sum_e = 0.0f32;
            for (i, slot) in raw_pi.iter_mut().enumerate().take(NUM_ACTIONS) {
                if (b.legal_mask & (1u64 << i)) != 0 {
                    let e = (raw_out.policy_logits[i] - max_l).exp();
                    *slot = e;
                    sum_e += e;
                }
            }
            if sum_e > 1e-12 {
                for p in &mut raw_pi[..NUM_ACTIONS] {
                    *p /= sum_e;
                }
            }
            let l1: f32 = b
                .policy_target
                .iter()
                .zip(raw_pi.iter())
                .map(|(x, y)| (x - y).abs())
                .sum();
            max_diff_from_raw_prior = max_diff_from_raw_prior.max(l1);
        }
        assert!(
            max_diff_from_raw_prior > 1e-2,
            "trajectory Reanalyze policy_target must differ from 0-sim raw prior (max L1={max_diff_from_raw_prior})"
        );

        // P0 guard: value-only bare-shard refresh must NEVER alter policy_target, is_full_search,
        // or any true terminal field!
        let (rhdr2, _) = run_refresh_shard_values_only(&oracle2, &shard_path, &val_only_shard, 4)
            .expect("value-only shard refresh must succeed");
        assert_eq!(rhdr2.num_records, hdr.num_records);
        let (_, rrecs2) = read_shard_file(&val_only_shard).expect("read value-only shard");
        assert_eq!(rrecs2.len(), recs.len());
        for (a, b) in recs.iter().zip(rrecs2.iter()) {
            b.validate().expect("value-only refreshed record valid");
            assert_eq!(
                a.policy_target, b.policy_target,
                "value-only refresh MUST NOT overwrite policy_target"
            );
            assert_eq!(
                a.is_full_search, b.is_full_search,
                "value-only refresh MUST NOT fabricate is_full_search"
            );
            assert_eq!(a.features, b.features);
            assert_eq!(a.legal_mask, b.legal_mask);
            assert!((a.z_mc - b.z_mc).abs() < 1e-6);
            assert!((a.steps_rem - b.steps_rem).abs() < 1e-6);
            assert!((a.p_comp - b.p_comp).abs() < 1e-6);
            assert!((a.p_full - b.p_full).abs() < 1e-6);
            assert!((a.q_ratio - b.q_ratio).abs() < 1e-6);
            assert_eq!(a.tiers_hit, b.tiers_hit);
        }
    }

    #[test]
    fn root_search_never_truncates_legal_safe_actions_even_with_small_interior_cap() {
        // Mid-craft Lv100 specialist state with SSH charges has >20 legal actions (including
        // Manipulation, ByregotsBlessing, Groundwork, CarefulSynthesis, RapidSynthesis, SSH...).
        let task = make_unit_task(10_000, 20_000, 60, 300, None, true, 2);
        let mut st = ExpertState::initial(&task.spec);
        st.step = 5;
        st.buffs.inner_quiet = 5;
        st.durability = 50;
        st.cp = 500;

        let all_supported = [true; NUM_ACTIONS];
        let (_, legal_len, _, _) = legal_actions_and_mask(&st, &task.spec, &all_supported);
        assert!(
            legal_len > 20,
            "test fixture should have >20 legal actions, got {legal_len}"
        );

        let oracle = UniformConstantOracle {
            u_raw: 0.5,
            expected_steps: 20.0,
        };
        // Even if interior cap is tiny (e.g. 6), root MUST expand ALL legal safe actions!
        let cfg = ChancePuctConfig {
            sims: 64,
            max_actions_per_node: 6,
            root_dirichlet_alpha: 0.0,
            root_dirichlet_eps: 0.0,
            ..ChancePuctConfig::default()
        };
        let out = chance_puct_search_v1(&st, &task, &oracle, &cfg, 0.0, 42)
            .expect("search must return output");

        let support_count = out.policy_target.iter().filter(|&&p| p > 0.0).count();
        assert_eq!(
            support_count, legal_len,
            "root search truncated legal actions! expected all {legal_len}, got {support_count}"
        );
        // Critical actions must all be present in root policy support
        for critical in [
            ExpertAction::Manipulation,
            ExpertAction::ByregotsBlessing,
            ExpertAction::Groundwork,
            ExpertAction::CarefulSynthesis,
            ExpertAction::RapidSynthesis,
            ExpertAction::StellarSteadyHand,
        ] {
            assert!(
                out.policy_target[action_index(critical)] > 0.0,
                "critical legal action {:?} was pruned from root policy_target!",
                critical
            );
        }
    }

    #[test]
    fn finite_horizon_terminates_as_failure_inside_tree_without_nn_backup() {
        // Pure-completion craft requiring 10,000 progress (base_progress=300): impossible in 1
        // advancing step. An optimistic oracle returning u_raw=0.99 MUST NOT leak 0.99 past
        // horizon_rem=Some(1) — every advancing branch terminates at 0.0!
        let task = make_unit_task(10_000, 0, 60, 300, Some(1), false, 0);
        let mut st = ExpertState::initial(&task.spec);
        st.step = 2;

        let optimistic_oracle = UniformConstantOracle {
            u_raw: 0.99,
            expected_steps: 1.0,
        };
        let cfg = ChancePuctConfig {
            sims: 96,
            root_dirichlet_alpha: 0.0,
            root_dirichlet_eps: 0.0,
            horizon_rem: Some(1),
            ..ChancePuctConfig::default()
        };
        let out = chance_puct_search_v1(&st, &task, &optimistic_oracle, &cfg, 0.0, 99)
            .expect("search must return");
        assert!(
            out.v_mix < 0.15,
            "horizon exhaustion must back up terminal 0.0 instead of NN u_raw=0.99, got v_mix={}",
            out.v_mix
        );

        // Conversely, when 1 advancing step CAN finish (prog_rem=300 <= BasicSynthesis=360),
        // horizon_rem=Some(1) must recognize 1-step terminal reward 1.0!
        let finishable_task = make_unit_task(300, 0, 60, 300, Some(1), false, 0);
        let mut st2 = ExpertState::initial(&finishable_task.spec);
        st2.step = 2;
        let pessimistic_oracle = UniformConstantOracle {
            u_raw: 0.01,
            expected_steps: 10.0,
        };
        let out2 =
            chance_puct_search_v1(&st2, &finishable_task, &pessimistic_oracle, &cfg, 0.0, 99)
                .expect("search must return");
        assert!(
            out2.best_action.is_progress_action(),
            "with horizon_rem=1 and 1-step finish available, must pick a progress action, got {:?}",
            out2.best_action
        );
        assert!(
            out2.v_mix > 0.50,
            "1-step finish within horizon_rem=1 must achieve high v_mix, got {}",
            out2.v_mix
        );

        // Verify 0-step specialist action followed by 1 advancing step still succeeds within
        // horizon_limit=Some(1) (i.e. horizon counts adv_steps, not total_steps!).
        let spec_task = make_unit_task(300, 0, 60, 300, Some(1), true, 0);
        let case = ValOodCase {
            case_index: 0,
            bucket: crate::val_ood_v1::ValOodBucket::FragileDurability,
            index_in_bucket: 0,
            pair_id: None,
            episode_seed: 12345,
            task: spec_task,
        };
        // Custom oracle that strongly prefers HeartAndSoul (0-step) on step 1, then BasicSynthesis
        struct ZeroStepThenFinishOracle;
        impl PolicyValueOracle for ZeroStepThenFinishOracle {
            fn encode_features_128(
                &self,
                state: &ExpertState,
                _spec: &ExpertRecipeSpec,
                _quality_tiers: [u32; 3],
                _weights: UtilityWeights,
                _step_cost_u: f32,
                _horizon_rem: Option<u16>,
                _mechanics: &MechanicTags,
            ) -> [f32; FEAT_DIM] {
                let mut f = [0.0f32; FEAT_DIM];
                f[0] = if state.buffs.heart_and_soul_available {
                    1.0
                } else {
                    0.0
                };
                f
            }
            fn evaluate_features(&self, f: &[f32; FEAT_DIM]) -> OracleOutput {
                let mut logits = [-10.0f32; ACT_DIM];
                if f[0] > 0.5 {
                    logits[action_index(ExpertAction::HeartAndSoul)] = 10.0;
                } else {
                    logits[action_index(ExpertAction::BasicSynthesis)] = 10.0;
                }
                OracleOutput {
                    policy_logits: logits,
                    u_raw: 0.5,
                    u_std: None,
                    p_comp: 0.5,
                    p_full: 0.5,
                    expected_steps: 1.0,
                    q_ratio: None,
                    p_tiers: None,
                }
            }
        }
        let ep_out = eval_single_val_ood_case(&case, &ZeroStepThenFinishOracle, 0, 0.20);
        assert!(
            ep_out.completed,
            "HeartAndSoul (0-step) + BasicSynthesis (1 adv_step) must complete within horizon_limit=1"
        );
        assert_eq!(ep_out.steps, 2);
        assert_eq!(ep_out.adv_steps, 1);
    }

    #[test]
    fn encode_features_128_exposes_horizon_observability() {
        let (oracle, _) = ExpvV5Oracle::load_or_cold_start(None, 32, 1, 55).unwrap();
        let task = make_unit_task(5000, 10000, 60, 300, Some(12), false, 0);
        let st = ExpertState::initial(&task.spec);

        let f_unlim = oracle.encode_features_128(
            &st,
            &task.spec,
            task.quality_tiers,
            task.utility_weights,
            task.step_cost_u,
            None,
            &task.mechanics,
        );
        let f_lim = oracle.encode_features_128(
            &st,
            &task.spec,
            task.quality_tiers,
            task.utility_weights,
            task.step_cost_u,
            Some(12),
            &task.mechanics,
        );
        // [0..64] EXPV v5 features stay identical
        assert_eq!(&f_unlim[..FEATURE_DIM_V5], &f_lim[..FEATURE_DIM_V5]);
        // M2 Group 8 (f[91..93]) and Group 12 (f[126]) expose horizon observability
        assert_eq!(f_unlim[91], 0.0);
        assert_eq!(f_unlim[92], 1.0);
        assert_eq!(f_unlim[126], 0.0);
        assert_eq!(f_lim[91], 1.0);
        assert!((f_lim[92] - 12.0 / MAX_EPISODE_STEPS as f32).abs() < 1e-6);
        assert_eq!(f_lim[126], 1.0);
    }

    #[test]
    fn val_ood_v1_eval_runs_cleanly_on_tiny_oracle() {
        let (oracle, _) = ExpvV5Oracle::load_or_cold_start(None, 32, 1, 777).unwrap();
        let report = run_val_ood_v1_eval(&oracle, 0, 2);
        assert_eq!(report.overall.episodes, 530);
        assert_eq!(report.buckets.len(), 11);
        let sum_b: usize = report.buckets.iter().map(|b| b.episodes).sum();
        assert_eq!(sum_b, 530);
        assert!(report.overall.mean_steps > 0.0);
    }

    #[test]
    fn icxv_policy_value_oracle_and_magic_autodetect_38_actions() {
        use craft_rl::{
            BackboneId, BlockParams, FilmParams, ICXV_ABI_VERSION_V1, ICXV_DEFAULT_FEATURE_MASK_HI,
            ICXV_DEFAULT_FEATURE_MASK_LO, ICXV_FLAG_HAS_FILM, ICXV_FLAG_HAS_HEAD_ACT,
            ICXV_HEADER_SIZE, IcxvCheckpoint, IcxvHeader, IcxvWeights, LayerNormParams,
            LinearParams, WeightDtype, canonical_action_table_v1, canonical_feature_schema_v1,
            canonical_film_spec_v1, canonical_head_spec_v1,
        };

        let dir = tempdir().expect("tempdir");
        let icxv_path = dir.path().join("tiny_fp16.icxv");
        let expv_path = dir.path().join("tiny_expv.bin");

        // Build minimal valid FP16 ICXV abi=1 checkpoint (H=64, B=2, PreLnSilu + FiLM, 38 actions)
        let h = 64usize;
        let b = 2usize;
        let d = 128usize;
        let a = 38usize;
        let v = 38usize;
        let film_spec = canonical_film_spec_v1(b as u16);
        let n_film = film_spec.apply_mask.count_ones() as usize;
        let film_hidden = usize::from(film_spec.film_hidden);
        let cond_dim = usize::from(film_spec.cond_dim);

        let make_lin = |out_d: usize, in_d: usize, seed: u64| -> LinearParams {
            let mut rng = FastRng::new(seed);
            let scale = (1.0 / in_d as f32).sqrt() * 0.2;
            let weight = (0..out_d * in_d)
                .map(|_| (rng.next_f32() * 2.0 - 1.0) * scale)
                .collect();
            let bias = vec![0.0f32; out_d];
            LinearParams {
                out_dim: out_d,
                in_dim: in_d,
                weight,
                bias,
            }
        };
        let make_ln = || LayerNormParams {
            gamma: vec![1.0f32; h],
            beta: vec![0.0f32; h],
        };

        let ckpt = IcxvCheckpoint {
            header: IcxvHeader {
                abi_version: ICXV_ABI_VERSION_V1,
                header_size: ICXV_HEADER_SIZE as u16,
                tlv_count: 5,
                flags: ICXV_FLAG_HAS_FILM | ICXV_FLAG_HAS_HEAD_ACT,
                weight_dtype: WeightDtype::Fp16,
                backbone_id: BackboneId::PreLnSilu,
                reserved0: 0,
                feature_dim: d as u16,
                hidden_dim: h as u16,
                ff_dim: h as u16,
                num_blocks: b as u16,
                num_actions: a as u16,
                num_value_logits: v as u16,
                reserved1: 0,
                feature_mask_lo: ICXV_DEFAULT_FEATURE_MASK_LO,
                feature_mask_hi: ICXV_DEFAULT_FEATURE_MASK_HI,
                tensor_offset: 0,
                tensor_bytes: 0,
            },
            action_table: canonical_action_table_v1(),
            feature_schema: canonical_feature_schema_v1(),
            head_spec: canonical_head_spec_v1(),
            film_spec: Some(film_spec),
            metadata_json: Some("{\"test\":true}".to_string()),
            weights: IcxvWeights {
                stem: make_lin(h, d, 1),
                film: Some(FilmParams {
                    fc1: make_lin(film_hidden, cond_dim, 2),
                    fc2: make_lin(n_film * 2 * h, film_hidden, 3),
                }),
                blocks: (0..b)
                    .map(|i| BlockParams::PreLnSilu {
                        ln: make_ln(),
                        fc1: make_lin(h, h, 10 + i as u64),
                        fc2: make_lin(h, h, 20 + i as u64),
                    })
                    .collect(),
                head_ln: make_ln(),
                policy: make_lin(a, h, 30),
                value: make_lin(v, h, 31),
            },
            fnv1a_64: 0,
            sha256: [0u8; 32],
        };
        let bytes = ckpt.to_bytes().expect("serialize FP16 ICXV");
        std::fs::write(&icxv_path, &bytes).expect("write ICXV");

        // Also save a tiny EXPV v5 checkpoint for magic auto-detection test
        let expv_model = ResMlp::new_random(32, 1, 77);
        expv_model.save_to_file(&expv_path).expect("write EXPV");

        // 1. Auto-detect ICXV magic
        let (icxv_oracle, icxv_desc) =
            ActorV1Oracle::load(Some(&icxv_path), false, 32, 1, 1).expect("load ICXV");
        assert!(icxv_desc.contains("ICXV abi=1"));
        assert!(icxv_desc.contains("mapped=38"));
        assert_eq!(icxv_oracle.supported_action_mask(), [true; NUM_ACTIONS]);

        // 2. Auto-detect EXPV magic
        let (_, expv_desc) =
            ActorV1Oracle::load(Some(&expv_path), false, 32, 1, 1).expect("load EXPV");
        assert!(expv_desc.contains("EXPV"));

        // 3. Cold-start mode
        let (cold_oracle, cold_desc) =
            ActorV1Oracle::load(None, true, 32, 1, 1).expect("load cold-start");
        assert!(cold_desc.contains("cold-start"));
        assert!(ActorV1Oracle::load(Some(&icxv_path), true, 32, 1, 1).is_err());

        // 4. Verify 38-action search + Root-Folded FiLM + u_std/q_ratio/p_tiers passthrough
        let mut task = make_unit_task(4000, 12000, 60, 300, Some(25), true, 2);
        task.spec.is_expert = false;
        task.spec.recipe_job_level = 80;
        task.spec.material_miracle_charges = 2;
        task.mechanics.material_miracle_charges = 2;
        task.mechanics.trained_eye_eligible = true;

        let init = ExpertState::initial(&task.spec);
        let feat = icxv_oracle.encode_features_128(
            &init,
            &task.spec,
            task.quality_tiers,
            task.utility_weights,
            task.step_cost_u,
            task.horizon_limit,
            &task.mechanics,
        );
        assert!(feat[58] > 0.0, "MaterialMiracle charges encoded");
        assert_eq!(feat[59], 1.0, "TrainedEye legal encoded");
        assert_eq!(feat[126], 1.0, "horizon_active encoded");

        let root_ctx = icxv_oracle
            .prepare_root(&feat)
            .expect("ICXV prepares root FiLM");
        let out_folded = icxv_oracle.evaluate_features_with_root(&feat, Some(&root_ctx));
        let out_direct = icxv_oracle.evaluate_features(&feat);
        assert!((out_folded.u_raw - out_direct.u_raw).abs() < 1e-6);
        assert!(out_folded.u_std.is_some());
        assert!(out_folded.q_ratio.is_some());
        assert!(out_folded.p_tiers.is_some());

        let search_cfg = ChancePuctConfig {
            sims: 48,
            horizon_rem: task.horizon_limit,
            ..ChancePuctConfig::default()
        };
        let search_out = chance_puct_search_v1(&init, &task, &icxv_oracle, &search_cfg, 0.0, 555)
            .expect("38-action ICXV search must succeed");
        for new_act in [
            ExpertAction::FinalAppraisal,
            ExpertAction::TrainedEye,
            ExpertAction::MaterialMiracle,
        ] {
            let ai = action_index(new_act);
            assert_ne!(
                search_out.legal_mask & (1u64 << ai),
                0,
                "{new_act:?} must be set in 38-action legal_mask"
            );
            assert!(
                search_out.policy_target[ai] > 0.0,
                "{new_act:?} must receive positive support in 38-action policy_target"
            );
        }

        // 5. Cold-start self-play writes valid 38-action 128-dim features_v1 shards
        //    and never spams redundant 0-step FinalAppraisal when already active.
        let mut st_fa_active = init;
        st_fa_active.buffs.final_appraisal = 5;
        let out_fa_active =
            chance_puct_search_v1(&st_fa_active, &task, &cold_oracle, &search_cfg, 0.0, 777)
                .expect("search with active FinalAppraisal must succeed");
        assert_eq!(
            out_fa_active.policy_target[action_index(ExpertAction::FinalAppraisal)],
            0.0,
            "redundant 0-step FinalAppraisal re-cast while active must be masked from search"
        );
        assert_ne!(
            out_fa_active.best_action,
            ExpertAction::FinalAppraisal,
            "must not spam FinalAppraisal when already active"
        );

        let shard_path = dir.path().join("cold38.azshard");
        let sp_cfg = ActorV1Config {
            episodes: 4,
            num_threads: 2,
            full_search_prob: 0.5,
            full_sims: 16,
            fast_sims: 4,
            seed: 4242,
            ..ActorV1Config::default()
        };
        let (hdr, _) = run_actor_v1_self_play(&cold_oracle, &sp_cfg, &shard_path, None)
            .expect("cold self-play");
        assert!(hdr.num_records > 0);
        let (_, recs) = read_shard_file(&shard_path).expect("read cold shard");
        assert!(recs.iter().all(|r| r.validate().is_ok()));
    }

    #[test]
    fn m42_c_scale_full_dur_mend_pruning_completion_floor_and_low_margin_mask() {
        // 1. Default c_scale is aligned to 0.30 and default anti-suicide shaping is 0.0 (unbiased)
        let def_cfg = ChancePuctConfig::default();
        assert!((def_cfg.c_scale - 0.30).abs() < 1e-6);
        assert_eq!(def_cfg.broken_penalty_steps, 0.0);
        assert_eq!(def_cfg.comp_bonus, 0.0);
        assert_eq!(def_cfg.u_search_min, 0.0);
        assert!((ActorV1Config::default().u_search_min - 0.18).abs() < 1e-6);

        // 2. Full-durability ImmaculateMend / MasterMend MUST be pruned in sims>0 search even if
        //    an oracle puts huge prior logits on ImmaculateMend/MasterMend.
        struct MendObsessedOracle;
        impl PolicyValueOracle for MendObsessedOracle {
            fn encode_features_128(
                &self,
                _state: &ExpertState,
                _spec: &ExpertRecipeSpec,
                _quality_tiers: [u32; 3],
                _weights: UtilityWeights,
                _step_cost_u: f32,
                _horizon_rem: Option<u16>,
                _mechanics: &MechanicTags,
            ) -> [f32; FEAT_DIM] {
                [0.0; FEAT_DIM]
            }
            fn evaluate_features(&self, _f: &[f32; FEAT_DIM]) -> OracleOutput {
                let mut logits = [0.0f32; ACT_DIM];
                logits[action_index(ExpertAction::ImmaculateMend)] = 20.0;
                logits[action_index(ExpertAction::MasterMend)] = 19.0;
                OracleOutput {
                    policy_logits: logits,
                    u_raw: 0.05,
                    u_std: None,
                    p_comp: 0.05,
                    p_full: 0.0,
                    expected_steps: 20.0,
                    q_ratio: None,
                    p_tiers: None,
                }
            }
        }
        let task_full_dur = make_unit_task(10_000, 30_000, 60, 300, None, false, 0);
        let init_st = ExpertState::initial(&task_full_dur.spec);
        assert_eq!(init_st.durability, task_full_dur.spec.max_durability);
        let cfg_s = ChancePuctConfig {
            sims: 32,
            root_dirichlet_alpha: 0.0,
            root_dirichlet_eps: 0.0,
            ..ChancePuctConfig::default()
        };
        let out_full_dur = chance_puct_search_v1(
            &init_st,
            &task_full_dur,
            &MendObsessedOracle,
            &cfg_s,
            0.0,
            7,
        )
        .expect("search must succeed");
        assert_eq!(
            out_full_dur.policy_target[action_index(ExpertAction::ImmaculateMend)],
            0.0,
            "ImmaculateMend must be pruned at full durability"
        );
        assert_eq!(
            out_full_dur.policy_target[action_index(ExpertAction::MasterMend)],
            0.0,
            "MasterMend must be pruned at full durability"
        );
        assert_ne!(out_full_dur.best_action, ExpertAction::ImmaculateMend);
        assert_ne!(out_full_dur.best_action, ExpertAction::MasterMend);

        // When durability < max_durability, Mend actions remain legal and selectable
        let mut damaged_st = init_st;
        damaged_st.step = 2;
        damaged_st.durability = 30;
        let out_dmg = chance_puct_search_v1(
            &damaged_st,
            &task_full_dur,
            &MendObsessedOracle,
            &cfg_s,
            0.0,
            7,
        )
        .expect("damaged search must succeed");
        assert!(
            out_dmg.policy_target[action_index(ExpertAction::ImmaculateMend)] > 0.0,
            "ImmaculateMend must remain available when durability < max_durability"
        );

        // 3. P0-2: Independent comp_sum + BROKEN_TERMINAL_PENALTY_STEPS keeps v_mix 100% UNBIASED
        //    (0.0 on guaranteed non-full completion) while strictly preferring safe completion
        //    over bust even at u=1.0!
        let mut hard_task = make_unit_task(300, 30_000, 60, 300, None, false, 0);
        hard_task.step_cost_u = 1.0; // Highest step-cost regime where 0.025 floor alone failed
        assert!(hard_task.is_hard_step_quality());
        let mut low_st = ExpertState::initial(&hard_task.spec);
        low_st.step = 10;
        low_st.durability = 10;
        low_st.cp = 0;
        let zero_oracle = UniformConstantOracle {
            u_raw: 0.0,
            expected_steps: 5.0,
        };
        let cfg_anti_suicide = ChancePuctConfig {
            sims: 48,
            broken_penalty_steps: BROKEN_TERMINAL_PENALTY_STEPS,
            comp_bonus: HARD_THRESHOLD_COMP_BONUS,
            root_dirichlet_alpha: 0.0,
            root_dirichlet_eps: 0.0,
            ..ChancePuctConfig::default()
        };
        let out_anti = chance_puct_search_v1(
            &low_st,
            &hard_task,
            &zero_oracle,
            &cfg_anti_suicide,
            0.0,
            19,
        )
        .expect("anti-suicide search must succeed");
        assert_eq!(
            out_anti.v_mix, 0.0,
            "P0-2: v_mix MUST remain 100% unbiased (0.0) on non-full hard-threshold completion, got {}",
            out_anti.v_mix
        );
        assert_eq!(
            out_anti.best_action,
            ExpertAction::BasicSynthesis,
            "with broken_penalty_steps=64 + comp_bonus=0.015 even at u=1.0, safe BasicSynthesis must beat bust"
        );
        // Meanwhile val-ood-v1 evaluation on a 1-step-to-complete hard-threshold craft with 0 quality
        // MUST report strictly 0.0 unbiased utility (completion_floor NEVER leaks into val-ood-v1!).
        struct AlwaysBasicSynthOracle;
        impl PolicyValueOracle for AlwaysBasicSynthOracle {
            fn encode_features_128(
                &self,
                _s: &ExpertState,
                _sp: &ExpertRecipeSpec,
                _q: [u32; 3],
                _w: UtilityWeights,
                _u: f32,
                _h: Option<u16>,
                _m: &MechanicTags,
            ) -> [f32; FEAT_DIM] {
                [0.0; FEAT_DIM]
            }
            fn evaluate_features(&self, _f: &[f32; FEAT_DIM]) -> OracleOutput {
                let mut logits = [-10.0f32; ACT_DIM];
                logits[action_index(ExpertAction::BasicSynthesis)] = 10.0;
                OracleOutput {
                    policy_logits: logits,
                    u_raw: 0.0,
                    u_std: None,
                    p_comp: 1.0,
                    p_full: 0.0,
                    expected_steps: 1.0,
                    q_ratio: None,
                    p_tiers: None,
                }
            }
        }
        let val_case = ValOodCase {
            case_index: 0,
            bucket: crate::val_ood_v1::ValOodBucket::B4RobustPlusSturdy,
            index_in_bucket: 0,
            pair_id: None,
            episode_seed: 99,
            task: hard_task,
        };
        for sims in [0u32, 16u32] {
            let val_out = eval_single_val_ood_case(&val_case, &AlwaysBasicSynthOracle, sims, 0.20);
            assert!(val_out.completed);
            assert!(!val_out.full_goal);
            assert_eq!(
                val_out.utility, 0.0,
                "val-ood-v1 (sims={sims}) must stay strictly unbiased (0.0) without completion_floor"
            );
        }

        // 4. Instant-break pruning at all depths blocks 20-dur lethal PreparatoryTouch at dur=20
        //    EVEN when CP is high (> 160), while preserving Rapid/Hasty on step-1 D20 high-CP recipes!
        let lethal_task = make_unit_task(1000, 10_000, 60, 300, None, false, 0);
        let mut dur20_st = ExpertState::initial(&lethal_task.spec);
        dur20_st.step = 8;
        dur20_st.durability = 20;
        dur20_st.cp = 240; // High CP: root oracle not triggered, yet instant-break pruning blocks PrepTouch!
        struct PrepTouchOracle;
        impl PolicyValueOracle for PrepTouchOracle {
            fn encode_features_128(
                &self,
                _s: &ExpertState,
                _sp: &ExpertRecipeSpec,
                _q: [u32; 3],
                _w: UtilityWeights,
                _u: f32,
                _h: Option<u16>,
                _m: &MechanicTags,
            ) -> [f32; FEAT_DIM] {
                [0.0; FEAT_DIM]
            }
            fn evaluate_features(&self, _f: &[f32; FEAT_DIM]) -> OracleOutput {
                let mut logits = [0.0f32; ACT_DIM];
                logits[action_index(ExpertAction::PreparatoryTouch)] = 20.0;
                OracleOutput {
                    policy_logits: logits,
                    u_raw: 0.5,
                    u_std: None,
                    p_comp: 0.5,
                    p_full: 0.5,
                    expected_steps: 2.0,
                    q_ratio: None,
                    p_tiers: None,
                }
            }
        }
        let out_dur20 =
            chance_puct_search_v1(&dur20_st, &lethal_task, &PrepTouchOracle, &cfg_s, 0.0, 23)
                .expect("dur=20 search must succeed");
        assert_eq!(
            out_dur20.policy_target[action_index(ExpertAction::PreparatoryTouch)],
            0.0,
            "instant-break pruning must block 20-dur lethal PreparatoryTouch at dur=20"
        );
        assert_ne!(out_dur20.best_action, ExpertAction::PreparatoryTouch);

        // D20 step-1 high-CP recipe MUST NOT prematurely ban RapidSynthesis / HastyTouch
        let d20_task = make_unit_task(4000, 12_000, 20, 300, None, false, 0);
        let d20_init = ExpertState::initial(&d20_task.spec);
        let out_d20 = chance_puct_search_v1(&d20_init, &d20_task, &zero_oracle, &cfg_s, 0.0, 29)
            .expect("D20 step-1 search must succeed");
        assert!(
            out_d20.policy_target[action_index(ExpertAction::RapidSynthesis)] > 0.0,
            "D20 step-1 with high CP must keep RapidSynthesis available"
        );

        // 5. P0-1: Both normal self-play and on_policy_calib keep sample_weight == 1.0 for all
        //    non-artificially-truncated episodes (completed, busted, and finite-horizon timeout).
        let dir = tempdir().expect("tempdir");
        let sp_norm = dir.path().join("norm.azshard");
        let sp_cal = dir.path().join("cal.azshard");
        let cold = UniformV1ColdStartOracle;
        let cfg_norm = ActorV1Config {
            episodes: 24,
            num_threads: 4,
            full_search_prob: 0.25,
            full_sims: 16,
            fast_sims: 4,
            seed: 9001,
            ..ActorV1Config::default()
        };
        run_actor_v1_self_play(&cold, &cfg_norm, &sp_norm, None).expect("norm self-play");
        let (_, norm_recs) = read_shard_file(&sp_norm).expect("read norm shard");
        for r in &norm_recs {
            assert!(
                (r.sample_weight - 1.0).abs() < 1e-6 || r.sample_weight == 0.0,
                "P0-1: sample_weight must stay 1.0 (unbiased) or 0.0 (artificial cap), got {}",
                r.sample_weight
            );
        }
        let cfg_cal = ActorV1Config {
            episodes: 16,
            num_threads: 4,
            full_search_prob: 0.20,
            full_sims: 8,
            fast_sims: 0,
            on_policy_calib: true,
            seed: 9001,
            ..ActorV1Config::default()
        };
        run_actor_v1_self_play(&cold, &cfg_cal, &sp_cal, None).expect("calib self-play");
        let (_, cal_recs) = read_shard_file(&sp_cal).expect("read calib shard");
        assert!(!cal_recs.is_empty());
        for r in &cal_recs {
            assert!(
                (r.sample_weight - 1.0).abs() < 1e-6 || r.sample_weight == 0.0,
                "on_policy_calib must use unbiased weight 1.0 (or 0.0 if truncated), got {}",
                r.sample_weight
            );
        }
    }

    #[test]
    fn b8_lockstep_matches_b1_within_1e4_across_selfplay_reanalyze_and_val_ood() {
        use craft_rl::{
            BackboneId, BlockParams, FilmParams, ICXV_ABI_VERSION_V1, ICXV_DEFAULT_FEATURE_MASK_HI,
            ICXV_DEFAULT_FEATURE_MASK_LO, ICXV_FEATURE_DIM_V1, ICXV_FLAG_HAS_FILM,
            ICXV_FLAG_HAS_HEAD_ACT, ICXV_HEADER_SIZE, IcxvCheckpoint, IcxvHeader, IcxvWeights,
            LayerNormParams, LinearParams, WeightDtype, canonical_action_table_v1,
            canonical_feature_schema_v1, canonical_film_spec_v1, canonical_head_spec_v1,
        };

        let make_lin = |in_d: usize, out_d: usize, seed: u64| -> LinearParams {
            let mut s = seed;
            let mut next = || {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (((s >> 33) as f32) / (u32::MAX as f32) - 0.5) * 0.08
            };
            LinearParams {
                out_dim: out_d,
                in_dim: in_d,
                weight: (0..in_d * out_d).map(|_| next()).collect(),
                bias: (0..out_d).map(|_| next() * 0.1).collect(),
            }
        };
        let make_ln = |h: usize| LayerNormParams {
            gamma: vec![1.0; h],
            beta: vec![0.0; h],
        };

        let d = ICXV_FEATURE_DIM_V1;
        let h = 128usize;
        let num_blocks = 2usize;
        let action_table = canonical_action_table_v1();
        let head_spec = canonical_head_spec_v1();
        let num_actions = action_table.len();
        let num_value_logits: usize = head_spec.entries.iter().map(|e| usize::from(e.dim)).sum();
        let film_spec = canonical_film_spec_v1(num_blocks as u16);
        let film_out = (film_spec.apply_mask.count_ones() as usize) * 2 * h;

        let ckpt = IcxvCheckpoint {
            header: IcxvHeader {
                abi_version: ICXV_ABI_VERSION_V1,
                header_size: ICXV_HEADER_SIZE as u16,
                tlv_count: 0,
                flags: ICXV_FLAG_HAS_FILM | ICXV_FLAG_HAS_HEAD_ACT,
                weight_dtype: WeightDtype::Fp16,
                backbone_id: BackboneId::PreLnSilu,
                reserved0: 0,
                feature_dim: d as u16,
                hidden_dim: h as u16,
                ff_dim: h as u16,
                num_blocks: num_blocks as u16,
                num_actions: num_actions as u16,
                num_value_logits: num_value_logits as u16,
                reserved1: 0,
                feature_mask_lo: ICXV_DEFAULT_FEATURE_MASK_LO,
                feature_mask_hi: ICXV_DEFAULT_FEATURE_MASK_HI,
                tensor_offset: 0,
                tensor_bytes: 0,
            },
            action_table,
            feature_schema: canonical_feature_schema_v1(),
            head_spec,
            film_spec: Some(film_spec.clone()),
            metadata_json: None,
            weights: IcxvWeights {
                stem: make_lin(d, h, 701),
                film: Some(FilmParams {
                    fc1: make_lin(
                        usize::from(film_spec.cond_dim),
                        usize::from(film_spec.film_hidden),
                        702,
                    ),
                    fc2: make_lin(usize::from(film_spec.film_hidden), film_out, 703),
                }),
                blocks: (0..num_blocks)
                    .map(|i| BlockParams::PreLnSilu {
                        ln: make_ln(h),
                        fc1: make_lin(h, h, 800 + i as u64 * 10),
                        fc2: make_lin(h, h, 805 + i as u64 * 10),
                    })
                    .collect(),
                head_ln: make_ln(h),
                policy: make_lin(h, num_actions, 901),
                value: make_lin(h, num_value_logits, 902),
            },
            fnv1a_64: 0,
            sha256: [0u8; 32],
        };
        let bytes = ckpt.to_bytes().expect("serialize synthetic FP16 ICXV");
        let oracle = IcxvPolicyValueOracle::from_bytes(&bytes).expect("load ICXV oracle");
        let dir = tempdir().expect("tempdir");

        // 1. Self-Play: 16 episodes (mixed 25% 32-sim / 75% 8-sim) B=1 vs B=8 exact equivalence!
        let sp_b1 = dir.path().join("sp_b1.azshard");
        let sp_b8 = dir.path().join("sp_b8.azshard");
        let tr_b1 = dir.path().join("sp_b1.aztraj");
        let tr_b8 = dir.path().join("sp_b8.aztraj");
        let base_cfg = ActorV1Config {
            episodes: 16,
            num_threads: 2,
            full_search_prob: 0.25,
            full_sims: 32,
            fast_sims: 8,
            seed: 4242,
            ..ActorV1Config::default()
        };
        let (_, sum_b1) = run_actor_v1_self_play(
            &oracle,
            &ActorV1Config {
                batch_size: 1,
                ..base_cfg.clone()
            },
            &sp_b1,
            Some(&tr_b1),
        )
        .expect("B=1 self-play");
        let (_, sum_b8) = run_actor_v1_self_play(
            &oracle,
            &ActorV1Config {
                batch_size: 8,
                ..base_cfg.clone()
            },
            &sp_b8,
            Some(&tr_b8),
        )
        .expect("B=8 self-play");

        let (_, recs_b1) = read_shard_file(&sp_b1).expect("read B=1 shard");
        let (_, recs_b8) = read_shard_file(&sp_b8).expect("read B=8 shard");
        assert_eq!(recs_b1.len(), recs_b8.len(), "record count mismatch");
        assert_eq!(sum_b1.total_sims, sum_b8.total_sims, "sim count mismatch");
        let mut max_pol_diff = 0.0f32;
        let mut max_vmix_diff = 0.0f32;
        for (i, (r1, r8)) in recs_b1.iter().zip(recs_b8.iter()).enumerate() {
            assert_eq!(r1.legal_mask, r8.legal_mask, "legal_mask mismatch at {i}");
            assert_eq!(r1.is_full_search, r8.is_full_search, "full flag at {i}");
            assert_eq!(r1.z_mc, r8.z_mc, "z_mc mismatch at {i}");
            assert_eq!(r1.steps_rem, r8.steps_rem, "steps_rem mismatch at {i}");
            assert_eq!(r1.p_comp, r8.p_comp, "p_comp mismatch at {i}");
            assert_eq!(r1.p_full, r8.p_full, "p_full mismatch at {i}");
            assert!(r8.v_mix.is_finite(), "non-finite v_mix at {i}");
            max_vmix_diff = max_vmix_diff.max((r1.v_mix - r8.v_mix).abs());
            for a in 0..ACT_DIM {
                assert!(
                    r8.policy_target[a].is_finite(),
                    "non-finite policy at {i}/{a}"
                );
                max_pol_diff = max_pol_diff.max((r1.policy_target[a] - r8.policy_target[a]).abs());
            }
        }
        assert!(
            max_pol_diff < 1e-4,
            "self-play B=8 vs B=1 max policy diff {max_pol_diff} >= 1e-4"
        );
        assert!(
            max_vmix_diff < 1e-4,
            "self-play B=8 vs B=1 max v_mix diff {max_vmix_diff} >= 1e-4"
        );

        // 2. Reanalyze: B=1 vs B=8 on same trajectories
        let rean_b1 = dir.path().join("rean_b1.azshard");
        let rean_b8 = dir.path().join("rean_b8.azshard");
        run_reanalyze_trajectories_with_options(&oracle, &tr_b1, &rean_b1, 16, 0.20, 2, 7777, 1)
            .expect("B=1 reanalyze");
        run_reanalyze_trajectories_with_options(&oracle, &tr_b1, &rean_b8, 16, 0.20, 2, 7777, 8)
            .expect("B=8 reanalyze");
        let (_, rr1) = read_shard_file(&rean_b1).expect("read rean B=1");
        let (_, rr8) = read_shard_file(&rean_b8).expect("read rean B=8");
        assert_eq!(rr1.len(), rr8.len());
        let mut max_r_pol = 0.0f32;
        let mut max_r_vmix = 0.0f32;
        for (r1, r8) in rr1.iter().zip(rr8.iter()) {
            assert_eq!(r1.legal_mask, r8.legal_mask);
            max_r_vmix = max_r_vmix.max((r1.v_mix - r8.v_mix).abs());
            for a in 0..ACT_DIM {
                max_r_pol = max_r_pol.max((r1.policy_target[a] - r8.policy_target[a]).abs());
            }
        }
        assert!(
            max_r_pol < 1e-4 && max_r_vmix < 1e-4,
            "reanalyze B=8 vs B=1 diff pol={max_r_pol}, v_mix={max_r_vmix}"
        );

        // 3. val-ood-v1 lockstep (16 frozen cases across buckets, sims=16): B=1 vs B=8
        let full_suite = build_frozen_val_ood_v1();
        let sample_cases: Vec<ValOodCase> =
            full_suite.iter().step_by(30).take(16).cloned().collect();
        let pool = build_actor_thread_pool(2);
        let out_v1: Vec<ValOodEpisodeOutcome> = sample_cases
            .iter()
            .map(|c| eval_single_val_ood_case(c, &oracle, 16, 0.20))
            .collect();
        let out_v8 = run_val_ood_cases_lockstep_icxv(
            oracle.model(),
            &oracle.supported_action_mask(),
            &sample_cases,
            16,
            0.20,
            2,
            8,
            &pool,
        );
        assert_eq!(out_v1.len(), out_v8.len());
        for (o1, o8) in out_v1.iter().zip(out_v8.iter()) {
            assert_eq!(o1.case_index, o8.case_index);
            assert_eq!(
                o1.completed, o8.completed,
                "case {} completed",
                o1.case_index
            );
            assert_eq!(
                o1.full_goal, o8.full_goal,
                "case {} full_goal",
                o1.case_index
            );
            assert_eq!(o1.steps, o8.steps, "case {} steps", o1.case_index);
            assert_eq!(o1.sims_total, o8.sims_total, "case {} sims", o1.case_index);
            assert!((o1.utility - o8.utility).abs() < 1e-6);
            assert!(
                (o1.u_raw_abs_err_sum - o8.u_raw_abs_err_sum).abs() < 1e-3,
                "case {} u_err diff: {} vs {}",
                o1.case_index,
                o1.u_raw_abs_err_sum,
                o8.u_raw_abs_err_sum
            );
        }
    }

    fn make_synthetic_icxv_oracle(use_film: bool, scalar_value: bool) -> IcxvPolicyValueOracle {
        use craft_rl::{
            BackboneId, BlockParams, FilmParams, HeadKind, HeadTransform, ICXV_ABI_VERSION_V1,
            ICXV_DEFAULT_FEATURE_MASK_HI, ICXV_DEFAULT_FEATURE_MASK_LO, ICXV_FEATURE_DIM_V1,
            ICXV_FLAG_HAS_FILM, ICXV_FLAG_HAS_HEAD_ACT, ICXV_HEADER_SIZE, IcxvCheckpoint,
            IcxvHeader, IcxvWeights, LayerNormParams, LinearParams, WeightDtype,
            canonical_action_table_v1, canonical_feature_schema_v1, canonical_film_spec_v1,
            canonical_head_spec_v1,
        };

        let make_lin = |in_d: usize, out_d: usize, seed: u64| -> LinearParams {
            let mut s = seed;
            let mut next = || {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (((s >> 33) as f32) / (u32::MAX as f32) - 0.5) * 0.08
            };
            LinearParams {
                out_dim: out_d,
                in_dim: in_d,
                weight: (0..in_d * out_d).map(|_| next()).collect(),
                bias: (0..out_d).map(|_| next() * 0.1).collect(),
            }
        };
        let make_ln = |h: usize| LayerNormParams {
            gamma: vec![1.0; h],
            beta: vec![0.0; h],
        };

        let d = ICXV_FEATURE_DIM_V1;
        let h = 128usize;
        let num_blocks = 2usize;
        let action_table = canonical_action_table_v1();
        let mut head_spec = canonical_head_spec_v1();
        if scalar_value {
            let mut off = 0u16;
            for entry in &mut head_spec.entries {
                entry.offset = off;
                if matches!(entry.head_kind, HeadKind::URaw | HeadKind::ESteps) {
                    entry.dim = 1;
                    entry.transform = HeadTransform::Sigmoid;
                    if entry.head_kind == HeadKind::URaw {
                        entry.range_min = 0.0;
                        entry.range_max = 1.0;
                    }
                }
                off += entry.dim;
            }
        }
        let num_actions = action_table.len();
        let num_value_logits: usize = head_spec.entries.iter().map(|e| usize::from(e.dim)).sum();
        let (flags, film_spec, film_weights) = if use_film {
            let fs = canonical_film_spec_v1(num_blocks as u16);
            let film_out = (fs.apply_mask.count_ones() as usize) * 2 * h;
            let fw = FilmParams {
                fc1: make_lin(usize::from(fs.cond_dim), usize::from(fs.film_hidden), 702),
                fc2: make_lin(usize::from(fs.film_hidden), film_out, 703),
            };
            (
                ICXV_FLAG_HAS_FILM | ICXV_FLAG_HAS_HEAD_ACT,
                Some(fs),
                Some(fw),
            )
        } else {
            (ICXV_FLAG_HAS_HEAD_ACT, None, None)
        };

        let ckpt = IcxvCheckpoint {
            header: IcxvHeader {
                abi_version: ICXV_ABI_VERSION_V1,
                header_size: ICXV_HEADER_SIZE as u16,
                tlv_count: 0,
                flags,
                weight_dtype: WeightDtype::Fp16,
                backbone_id: BackboneId::PreLnSilu,
                reserved0: 0,
                feature_dim: d as u16,
                hidden_dim: h as u16,
                ff_dim: h as u16,
                num_blocks: num_blocks as u16,
                num_actions: num_actions as u16,
                num_value_logits: num_value_logits as u16,
                reserved1: 0,
                feature_mask_lo: ICXV_DEFAULT_FEATURE_MASK_LO,
                feature_mask_hi: ICXV_DEFAULT_FEATURE_MASK_HI,
                tensor_offset: 0,
                tensor_bytes: 0,
            },
            action_table,
            feature_schema: canonical_feature_schema_v1(),
            head_spec,
            film_spec,
            metadata_json: None,
            weights: IcxvWeights {
                stem: make_lin(d, h, 701),
                film: film_weights,
                blocks: (0..num_blocks)
                    .map(|i| BlockParams::PreLnSilu {
                        ln: make_ln(h),
                        fc1: make_lin(h, h, 800 + i as u64 * 10),
                        fc2: make_lin(h, h, 805 + i as u64 * 10),
                    })
                    .collect(),
                head_ln: make_ln(h),
                policy: make_lin(h, num_actions, 901),
                value: make_lin(h, num_value_logits, 902),
            },
            fnv1a_64: 0,
            sha256: [0u8; 32],
        };
        let bytes = ckpt.to_bytes().expect("serialize synthetic FP16 ICXV");
        IcxvPolicyValueOracle::from_bytes(&bytes).expect("load ICXV oracle")
    }

    #[test]
    fn sealion_p0_p1_anti_suicide_delta_s25_u1_waste_not_u_search_min_and_step_cap_truncation() {
        // 1. T3: BROKEN_TERMINAL_PENALTY_STEPS = 32.0 prevents early suicide at ΔS = 25, u = 1.0
        assert!((BROKEN_TERMINAL_PENALTY_STEPS - 32.0).abs() < 1e-6);
        let lam_u1 = lambda_from_u(1.0);
        // Safe completion in 27 steps (q_u=0, q_comp=1) vs intentional 2-step bust (ΔS = 25, +32 penalty)
        let safe_hard = tree_q_score(0.0, 1.0, 27.0, HARD_THRESHOLD_COMP_BONUS, lam_u1);
        let bust_hard = tree_q_score(
            0.0,
            0.0,
            2.0 + BROKEN_TERMINAL_PENALTY_STEPS,
            HARD_THRESHOLD_COMP_BONUS,
            lam_u1,
        );
        assert!(
            safe_hard > bust_hard,
            "HardThreshold ΔS=25 u=1.0: safe ({safe_hard}) must beat bust ({bust_hard})"
        );
        let safe_std = tree_q_score(0.01, 1.0, 27.0, 0.0, lam_u1);
        let bust_std = tree_q_score(0.0, 0.0, 2.0 + BROKEN_TERMINAL_PENALTY_STEPS, 0.0, lam_u1);
        assert!(
            safe_std > bust_std,
            "StandardHq ΔS=25 u=1.0: safe ({safe_std}) must beat bust ({bust_std})"
        );
        // Upper bound check: penalty (32.0) < max_depth (40) prevents stalling to depth cap from beating bust
        assert!(BROKEN_TERMINAL_PENALTY_STEPS < ChancePuctConfig::default().max_depth as f32);

        // 2. T6: WasteNot / WasteNot2 condition-aware lossless pruning inside actor_v1
        let task = make_unit_task(10_000, 30_000, 60, 300, None, false, 0);
        let mut st = ExpertState::initial(&task.spec);
        st.step = 3;
        st.durability = 50;
        st.condition = CraftCondition::Normal;
        st.buffs.waste_not = 4;
        assert!(is_dominated_search_action(
            &st,
            &task.spec,
            ExpertAction::WasteNot
        ));
        assert!(!is_dominated_search_action(
            &st,
            &task.spec,
            ExpertAction::WasteNot2
        ));
        st.buffs.waste_not = 6;
        assert!(is_dominated_search_action(
            &st,
            &task.spec,
            ExpertAction::WasteNot2
        ));
        st.condition = CraftCondition::Pliant;
        assert!(!is_dominated_search_action(
            &st,
            &task.spec,
            ExpertAction::WasteNot2
        ));
        st.buffs.waste_not = 7;
        assert!(is_dominated_search_action(
            &st,
            &task.spec,
            ExpertAction::WasteNot2
        ));
        st.condition = CraftCondition::Primed;
        st.buffs.waste_not = 5;
        assert!(!is_dominated_search_action(
            &st,
            &task.spec,
            ExpertAction::WasteNot
        ));
        st.buffs.waste_not = 6;
        assert!(is_dominated_search_action(
            &st,
            &task.spec,
            ExpertAction::WasteNot
        ));
        st.buffs.waste_not = 7;
        assert!(!is_dominated_search_action(
            &st,
            &task.spec,
            ExpertAction::WasteNot2
        ));
        st.buffs.waste_not = 8;
        assert!(is_dominated_search_action(
            &st,
            &task.spec,
            ExpertAction::WasteNot2
        ));

        // 3. u_search_min preserves true u_cond in encoded features while raising search lambda
        let mut task_u0 = make_unit_task(10_000, 30_000, 60, 300, None, false, 0);
        task_u0.step_cost_u = 0.0;
        let init_u0 = ExpertState::initial(&task_u0.spec);
        let oracle = UniformV1ColdStartOracle;
        let cfg_floor = ChancePuctConfig {
            sims: 8,
            u_search_min: DEFAULT_U_SEARCH_MIN,
            root_dirichlet_alpha: 0.0,
            root_dirichlet_eps: 0.0,
            ..ChancePuctConfig::default()
        };
        let cfg_no_floor = ChancePuctConfig {
            u_search_min: 0.0,
            ..cfg_floor
        };
        let out_floor =
            chance_puct_search_v1(&init_u0, &task_u0, &oracle, &cfg_floor, 0.0, 123).unwrap();
        let out_no_floor =
            chance_puct_search_v1(&init_u0, &task_u0, &oracle, &cfg_no_floor, 0.0, 123).unwrap();
        assert_eq!(
            out_floor.root_features_128, out_no_floor.root_features_128,
            "u_search_min must NEVER alter encoded 128d features"
        );

        // 4. T1/T2: Reanalyze (both scalar B=1 and lockstep B=8) on step_cap_truncated trajectories
        //    MUST write sample_weight=1.0, is_full_search=0, and steps_rem=120.0!
        let tmp = tempdir().expect("tempdir");
        let traj_path = tmp.path().join("trunc.aztraj");
        let out_b1 = tmp.path().join("rean_b1.azshard");
        let out_b8 = tmp.path().join("rean_b8.azshard");

        let tr_task = make_unit_task(10_000, 30_000, 60, 300, None, false, 0);
        let tr_st = ExpertState::initial(&tr_task.spec);
        let traj = SavedTrajectory {
            episode_id: 0,
            task: tr_task,
            states: vec![tr_st, tr_st],
            adv_steps_before: vec![0, 119],
            is_full_search: vec![1, 1],
            total_adv_steps: 120,
            z_mc: 0.0,
            p_comp: 0.0,
            p_full: 0.0,
            q_ratio: 0.0,
            tiers_hit: [0.0; 3],
            ep_sample_weight: 0.0, // even if legacy value was 0.0, trunc forces 1.0!
            step_cap_truncated: true,
        };
        std::fs::write(
            &traj_path,
            format!("{}\n", serde_json::to_string(&traj).unwrap()),
        )
        .expect("write traj");

        let icxv_oracle = make_synthetic_icxv_oracle(true, false);

        run_reanalyze_trajectories_with_options(
            &icxv_oracle,
            &traj_path,
            &out_b1,
            8,
            0.30,
            1,
            99,
            1,
        )
        .expect("scalar reanalyze");
        run_reanalyze_trajectories_with_options(
            &icxv_oracle,
            &traj_path,
            &out_b8,
            8,
            0.30,
            1,
            99,
            8,
        )
        .expect("lockstep reanalyze");
        for path in [&out_b1, &out_b8] {
            let (_, recs) = read_shard_file(path).expect("read shard");
            assert_eq!(recs.len(), 2);
            for rec in &recs {
                assert_eq!(rec.sample_weight, 1.0);
                assert_eq!(rec.is_full_search, 0);
                assert_eq!(rec.steps_rem, SELF_PLAY_MAX_ADV_STEPS as f32);
                assert_eq!(rec.z_mc, 0.0);
                rec.validate().expect("valid record");
            }
        }
    }

    #[test]
    fn bc_teacher_v1_zero_leakage_produces_valid_shard() {
        let tmp = tempdir().expect("tempdir");
        let out = tmp.path().join("stage0_bc.azshard");
        let cfg = BcTeacherConfig {
            episodes: 8,
            num_threads: 2,
            seed: 20260401,
            budget_ms: 5,
            sims: Some(48),
            max_steps: 85,
        };
        let (hdr, summary) = run_bc_teacher_v1(&cfg, &out).expect("bc teacher run");
        assert_eq!(summary.episodes, 8);
        assert!(hdr.num_records > 20);
        let (rhdr, recs) = read_shard_file(&out).expect("read bc shard");
        assert_eq!(rhdr, hdr);
        assert_eq!(recs.len() as u64, hdr.num_records);
        for rec in &recs {
            rec.validate().expect("valid bc record");
            assert_eq!(rec.sample_weight, 1.0);
        }
    }

    #[test]
    fn ppo_rollout_v1_lockstep_b8_gae_unbiased_zmc_and_azp1_roundtrip() {
        use crate::azppo::read_ppo_file;
        let tmp = tempdir().expect("tempdir");
        let out_a = tmp.path().join("ppo_model_a.azppo");
        let out_b = tmp.path().join("ppo_model_b.azppo");

        // Test both Model A (no FiLM + scalar value head, 8 logits) and Model B (FiLM + HL-Gauss, 38 logits)
        for (use_film, scalar_value, out_path) in [(false, true, &out_a), (true, false, &out_b)] {
            let oracle = make_synthetic_icxv_oracle(use_film, scalar_value);
            let cfg = PpoRolloutConfig {
                episodes: 16,
                num_threads: 2,
                batch_size: 8,
                seed: 20260501,
                temp: 1.0,
                shaping_alpha: 0.15,
                bust_penalty: -0.18,
                trunc_penalty: -0.18,
                gae_lambda: 0.95,
                completion_floor: 0.02,
            };
            let (hdr, summary) = run_ppo_rollout_v1(&oracle, &cfg, out_path).expect("ppo rollout");
            assert_eq!(summary.episodes, 16);
            assert!(hdr.record_count > 32);
            let (rhdr, recs) = read_ppo_file(out_path).expect("read azppo");
            assert_eq!(rhdr, hdr);
            assert_eq!(recs.len() as u64, hdr.record_count);
            for rec in &recs {
                rec.validate().expect("valid azppo record");
                assert_eq!(rec.sample_weight, 1.0);
                // Strictly unbiased z_mc: busted or truncated MUST have z_mc == 0.0
                if (rec.flags & (AZPPO_FLAG_BUSTED | AZPPO_FLAG_TRUNCATED)) != 0 {
                    assert_eq!(rec.z_mc, 0.0);
                }
                if (rec.flags & AZPPO_FLAG_COMPLETED) != 0 {
                    assert_eq!(rec.aux_targets[0], 1.0);
                } else {
                    assert_eq!(rec.aux_targets[0], 0.0);
                }
            }
        }
    }

    #[test]
    fn selfplay_reanalyze_and_bc_populate_pure_top10_q_u_v2_records() {
        let tmp = tempdir().expect("tempdir");
        let sp_shard = tmp.path().join("sp.azshard");
        let sp_traj = tmp.path().join("sp.aztraj");
        let rean_b1 = tmp.path().join("rean_b1.azshard");
        let rean_b8 = tmp.path().join("rean_b8.azshard");
        let bc_shard = tmp.path().join("bc.azshard");

        let oracle = make_synthetic_icxv_oracle(false, true);
        let sp_cfg = ActorV1Config {
            episodes: 6,
            num_threads: 2,
            full_search_prob: 0.5,
            full_sims: 24,
            fast_sims: 8,
            seed: 20261228,
            batch_size: 4,
            ..ActorV1Config::default()
        };
        let (sp_hdr, _) =
            run_actor_v1_self_play(&oracle, &sp_cfg, &sp_shard, Some(&sp_traj)).expect("sp");
        assert_eq!(sp_hdr.version, crate::azshard::AZSHARD_VERSION_V2);
        let (_, sp_recs) = read_shard_file(&sp_shard).expect("read sp");
        assert!(!sp_recs.is_empty());

        let mut saw_full_top_q = false;
        let mut saw_fast = false;
        for rec in &sp_recs {
            rec.validate().expect("valid sp v2 record");
            // KataGo 10d aux is strictly disabled (bit 1 clear, array zero)
            assert_eq!(
                rec.train_aux_flags & crate::azshard::AZSHARD_AUX_FLAG_KATAGO,
                0
            );
            assert!(rec.katago_aux.iter().all(|&v| v == 0.0));
            if rec.is_full_search == 0 {
                saw_fast = true;
                assert_eq!(rec.train_aux_flags & AZSHARD_AUX_FLAG_TOP_Q, 0);
                assert!(rec.top_visits.iter().all(|&v| v == 0));
                assert!(
                    rec.top_act_idx
                        .iter()
                        .all(|&a| a == AZSHARD_EMPTY_ACTION_IDX)
                );
            } else if (rec.train_aux_flags & AZSHARD_AUX_FLAG_TOP_Q) != 0 {
                saw_full_top_q = true;
                assert!(rec.top_visits[0] >= 2);
                for j in 1..AZSHARD_TOP_Q_K {
                    if rec.top_visits[j] > 0 {
                        assert!(rec.top_visits[j] >= 2);
                        assert!(rec.top_visits[j - 1] >= rec.top_visits[j]);
                    }
                }
            }
        }
        assert!(
            saw_full_top_q,
            "expected full-search records with Top-10 Q_u"
        );
        assert!(
            saw_fast,
            "expected fast-search records with empty Top-10 Q_u"
        );

        // Reanalyze in both B=1 and B=8 lockstep modes: must refresh Top-10 Q_u
        run_reanalyze_trajectories_with_options(&oracle, &sp_traj, &rean_b1, 20, 0.30, 2, 777, 1)
            .expect("reanalyze b1");
        run_reanalyze_trajectories_with_options(&oracle, &sp_traj, &rean_b8, 20, 0.30, 2, 777, 8)
            .expect("reanalyze b8");
        let (_, rb1) = read_shard_file(&rean_b1).expect("read rean b1");
        let (_, rb8) = read_shard_file(&rean_b8).expect("read rean b8");
        assert_eq!(rb1.len(), rb8.len());
        assert!(!rb1.is_empty());
        let mut rean_has_top_q = false;
        for (r1, r8) in rb1.iter().zip(rb8.iter()) {
            r1.validate().expect("valid rean b1");
            r8.validate().expect("valid rean b8");
            if (r8.train_aux_flags & AZSHARD_AUX_FLAG_TOP_Q) != 0 {
                rean_has_top_q = true;
            }
        }
        assert!(rean_has_top_q, "expected reanalyze to populate Top-10 Q_u");

        // Stage 0 BC Teacher: Top-10 Q_u strictly absent
        let bc_cfg = BcTeacherConfig {
            episodes: 2,
            num_threads: 2,
            seed: 99,
            sims: Some(16),
            ..BcTeacherConfig::default()
        };
        run_bc_teacher_v1(&bc_cfg, &bc_shard).expect("bc teacher");
        let (_, bc_recs) = read_shard_file(&bc_shard).expect("read bc");
        assert!(!bc_recs.is_empty());
        for rec in &bc_recs {
            rec.validate().expect("valid bc v2 record");
            assert_eq!(rec.train_aux_flags, 0);
            assert!(rec.top_visits.iter().all(|&v| v == 0));
        }
    }
}
