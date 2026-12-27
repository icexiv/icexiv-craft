#![forbid(unsafe_code)]

//! 24-thread KataGo Playout-Cap Self-Play, Reanalyze, and `val_ood_v1` Evaluator (`actor_v1`).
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
//! - **Reanalyze**: Supports both trajectory-based full-search Reanalyze (`.jsonl` -> `.azshard`)
//!   and direct `.azshard`-to-`.azshard` oracle re-evaluation.

use std::cell::RefCell;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;
use std::time::Instant;

use craft_rl::{
    UNLIMITED_FINISH_HORIZON, compute_completed_q_and_policy, is_low_margin_for_finish,
    with_tls_finish_oracle,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::azshard::{
    AZSHARD_FEATURE_DIM, AZSHARD_NUM_ACTIONS, AzShardHeader, AzShardReader, AzShardRecord,
    AzShardWriter,
};
use crate::curriculum_v1::{CurriculumTaskV1, MechanicTags, sample_curriculum_v1_task};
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

/// Build a Rayon thread pool for actor / Reanalyze / `val_ood_v1` (supports 24T+ cleanly).
pub fn build_actor_thread_pool(num_threads: usize) -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new()
        .num_threads(num_threads.clamp(1, 64))
        .thread_name(|i| format!("icexiv-actor-v1-{i}"))
        .build()
        .expect("failed to build actor-v1 rayon thread pool")
}

/// Unified inference output from any [`PolicyValueOracle`] (ready for 38-action M1/M2 models).
#[derive(Debug, Clone, Copy)]
pub struct OracleOutput {
    /// Raw policy logits over `38` actions (`NEG_INFINITY` for unused slots e.g. `35..38` in EXPV v5).
    pub policy_logits: [f32; ACT_DIM],
    /// Undiscounted expected terminal utility `U_raw(s) ∈ [0, 1]`.
    pub u_raw: f32,
    /// Undiscounted completion probability `P_comp(s) ∈ [0, 1]`.
    pub p_comp: f32,
    /// Undiscounted full-goal probability `P_full(s) ∈ [0, 1]`.
    pub p_full: f32,
    /// Undiscounted expected remaining advancing steps `E_steps(s) >= 0`.
    pub expected_steps: f32,
}

/// Model-agnostic inference trait for `actor_v1` self-play, Reanalyze, and `val_ood_v1`.
///
/// After M1+M2 land, implementing this trait for `IcxvModel` (128-dim features, 38 actions)
/// plugs into the entire 24T self-play / Reanalyze / OOD evaluation pipeline in one line.
pub trait PolicyValueOracle: Send + Sync {
    /// Encode `(state, task)` into the 128-dim `.azshard` feature vector.
    fn encode_features_128(
        &self,
        state: &ExpertState,
        spec: &ExpertRecipeSpec,
        quality_tiers: [u32; 3],
        weights: UtilityWeights,
        step_cost_u: f32,
        mechanics: &MechanicTags,
    ) -> [f32; FEAT_DIM];

    /// Evaluate directly from a pre-encoded 128-dim feature vector (used by tree search & direct shard Reanalyze).
    fn evaluate_features(&self, features_128: &[f32; FEAT_DIM]) -> OracleOutput;

    /// Number of active simulator actions supported (`35` for EXPV v5, `38` for M1/M2).
    fn num_actions(&self) -> usize {
        NUM_ACTIONS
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
        _mechanics: &MechanicTags,
    ) -> [f32; FEAT_DIM] {
        let mut out = [0.0f32; FEAT_DIM];
        let v5 = encode_features_v5(state, spec, quality_tiers, weights, step_cost_u);
        out[..FEATURE_DIM_V5].copy_from_slice(&v5);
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
            p_comp: values[1].clamp(0.0, 1.0),
            p_full: values[2].clamp(0.0, 1.0),
            expected_steps,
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
    pub max_actions_per_node: usize,
    pub max_depth: usize,
    pub root_prior_temp: f32,
    pub root_dirichlet_alpha: f32,
    pub root_dirichlet_eps: f32,
    pub c_visit: f32,
    pub c_scale: f32,
    pub horizon_rem: Option<u8>,
}

impl Default for ChancePuctConfig {
    fn default() -> Self {
        Self {
            sims: 384,
            c_puct: 1.35,
            fpu_reduction: 0.08,
            max_actions_per_node: 12,
            max_depth: 40,
            root_prior_temp: 1.05,
            root_dirichlet_alpha: 0.35,
            root_dirichlet_eps: 0.25,
            c_visit: 50.0,
            c_scale: 1.0,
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
    /// Simulations executed.
    pub simulations: u32,
}

#[derive(Debug, Clone, Copy)]
struct ChanceDecisionNode {
    state: ExpertState,
    visits: u32,
    u_sum: f32,
    steps_sum: f32,
    nn_u: f32,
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
}

#[inline]
fn legal_actions_and_mask(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    limit: usize,
) -> ([ExpertAction; NUM_ACTIONS], usize, [bool; NUM_ACTIONS], u64) {
    let mut actions = [ExpertAction::BasicSynthesis; NUM_ACTIONS];
    let mut mask = [false; NUM_ACTIONS];
    let mut bits = 0u64;
    let mut len = 0usize;
    let lim = limit.min(NUM_ACTIONS);
    for (i, &act) in ExpertAction::ALL[..lim].iter().enumerate() {
        if ExpertSim::is_legal(state, spec, act) {
            mask[i] = true;
            bits |= 1u64 << i;
            actions[len] = act;
            len += 1;
        }
    }
    (actions, len, mask, bits)
}

#[allow(clippy::too_many_arguments)]
fn expand_chance_decision_node(
    state: ExpertState,
    spec: &ExpertRecipeSpec,
    quality_tiers: [u32; 3],
    weights: UtilityWeights,
    step_cost_u: f32,
    mechanics: &MechanicTags,
    oracle: &dyn PolicyValueOracle,
    max_actions: usize,
    prior_temp: f32,
    safe_mask_override: Option<&[bool; NUM_ACTIONS]>,
    arena: &mut ChancePuctArena,
) -> (usize, f32, f32) {
    let limit = oracle.num_actions().min(NUM_ACTIONS);
    let (legal, legal_len, mut mask, _) = legal_actions_and_mask(&state, spec, limit);
    if legal_len == 0 {
        let idx = arena.nodes.len();
        arena.nodes.push(ChanceDecisionNode {
            state,
            visits: 0,
            u_sum: 0.0,
            steps_sum: 0.0,
            nn_u: 0.0,
            nn_steps: 0.0,
            edge_start: arena.edges.len() as u32,
            edge_len: 0,
        });
        return (idx, 0.0, 0.0);
    }

    // Apply ProgressFinishOracle safe mask when provided (only if non-empty intersection)
    let mut filtered_actions = [ExpertAction::BasicSynthesis; NUM_ACTIONS];
    let mut filtered_len = 0usize;
    if let Some(safe) = safe_mask_override {
        let mut masked = [false; NUM_ACTIONS];
        for &act in &legal[..legal_len] {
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
            filtered_actions[..legal_len].copy_from_slice(&legal[..legal_len]);
            filtered_len = legal_len;
        }
    } else {
        filtered_actions[..legal_len].copy_from_slice(&legal[..legal_len]);
        filtered_len = legal_len;
    }

    let feat128 =
        oracle.encode_features_128(&state, spec, quality_tiers, weights, step_cost_u, mechanics);
    let out = oracle.evaluate_features(&feat128);

    let mut logits35 = [f32::NEG_INFINITY; NUM_ACTIONS];
    let inv_t = if (prior_temp - 1.0).abs() > 1e-4 && prior_temp > 0.05 {
        1.0 / prior_temp
    } else {
        1.0
    };
    for i in 0..limit {
        if mask[i] {
            logits35[i] = out.policy_logits[i] * inv_t;
        }
    }
    let (probs, log_probs) = masked_log_softmax(&logits35, &mask);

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
        steps_sum: 0.0,
        nn_u: out.u_raw,
        nn_steps: out.expected_steps,
        edge_start,
        edge_len: edge_len as u8,
    });
    (idx, out.u_raw, out.expected_steps)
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
) -> Option<ChanceSearchOutput> {
    let spec = &task.spec;
    if root_state.is_terminal(spec) {
        return None;
    }

    let limit = oracle.num_actions().min(NUM_ACTIONS);
    let (legal, legal_len, legal_bool_mask, legal_mask) =
        legal_actions_and_mask(root_state, spec, limit);
    if legal_len == 0 {
        return None;
    }

    let u_cond = task.step_cost_u.clamp(0.0, 1.0);
    let lambda = lambda_from_u(u_cond);
    let goal_q = task.quality_goal();
    let quality_met = root_state.quality >= goal_q;
    let oracle_horizon = cfg.horizon_rem.unwrap_or(UNLIMITED_FINISH_HORIZON);

    // Root ProgressFinishOracle safe-action mask (identical trigger condition to craft-rl solver)
    let use_root_oracle =
        quality_met || root_state.durability <= 10 || cfg.horizon_rem.is_some_and(|r| r <= 8);
    let root_safe_res = use_root_oracle
        .then(|| with_tls_finish_oracle(|o| o.safe_action_mask(root_state, spec, oracle_horizon)));
    let root_safe_mask = root_safe_res
        .as_ref()
        .filter(|r| r.has_guaranteed_safe)
        .map(|r| &r.mask);

    // Pure-oracle fast path (`sims == 0` or only 1 legal action)
    if cfg.sims == 0 || legal_len == 1 {
        let feat128 = oracle.encode_features_128(
            root_state,
            spec,
            task.quality_tiers,
            task.utility_weights,
            u_cond,
            &task.mechanics,
        );
        let out = oracle.evaluate_features(&feat128);
        let mut active_mask = legal_bool_mask;
        if let Some(sm) = root_safe_mask {
            let mut any = false;
            let mut inter = [false; NUM_ACTIONS];
            for i in 0..limit {
                if legal_bool_mask[i] && sm[i] {
                    inter[i] = true;
                    any = true;
                }
            }
            if any {
                active_mask = inter;
            }
        }
        let mut logits35 = [f32::NEG_INFINITY; NUM_ACTIONS];
        for i in 0..limit {
            if active_mask[i] {
                logits35[i] = out.policy_logits[i];
            }
        }
        let (probs, _) = masked_log_softmax(&logits35, &active_mask);
        let mut best_act = legal[0];
        let mut best_p = -1.0f32;
        let mut policy_target = [0.0f32; ACT_DIM];
        for i in 0..limit {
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
            simulations: 0,
        });
    }

    let mut rng = FastRng::new(seed);
    arena.reset();

    let (root_idx, root_nn_u, root_nn_steps) = expand_chance_decision_node(
        *root_state,
        spec,
        task.quality_tiers,
        task.utility_weights,
        u_cond,
        &task.mechanics,
        oracle,
        cfg.max_actions_per_node,
        cfg.root_prior_temp,
        root_safe_mask,
        arena,
    );
    arena.nodes[root_idx].visits = 1;
    arena.nodes[root_idx].u_sum = root_nn_u;
    arena.nodes[root_idx].steps_sum = root_nn_steps;

    let root_e_start = arena.nodes[root_idx].edge_start as usize;
    let root_e_len = usize::from(arena.nodes[root_idx].edge_len);
    let root_e_end = root_e_start + root_e_len;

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

    let mut sims = 0u32;
    while sims < cfg.sims && arena.nodes.len() < 16_384 {
        arena.path.clear();
        let mut cur_idx = root_idx;
        let mut adv_used_in_tree = 0u8;

        let (leaf_u, leaf_steps) = loop {
            if let Some(h_rem) = cfg.horizon_rem
                && adv_used_in_tree >= h_rem
            {
                break (0.0, 0.0);
            }
            if arena.path.len() >= cfg.max_depth {
                let n = &arena.nodes[cur_idx];
                break (n.nn_u, n.nn_steps);
            }
            let cur_state = arena.nodes[cur_idx].state;
            if cur_state.is_terminal(spec) {
                let r = unified_terminal_reward(
                    &cur_state,
                    spec,
                    task.quality_tiers,
                    task.utility_weights,
                );
                break (r, 0.0);
            }

            let e_start = arena.nodes[cur_idx].edge_start as usize;
            let e_len = usize::from(arena.nodes[cur_idx].edge_len);
            if e_len == 0 {
                break (0.0, 0.0);
            }

            let cur_node = &arena.nodes[cur_idx];
            let parent_visits = cur_node.visits.max(1);
            let parent_score =
                (cur_node.u_sum - lambda * cur_node.steps_sum) / parent_visits as f32;
            let fpu_q = parent_score - cfg.fpu_reduction;
            let c_sqrt_n = cfg.c_puct * (parent_visits as f32).sqrt();

            let mut best_edge_abs = e_start;
            let mut best_puct = f32::NEG_INFINITY;
            for (ei, edge) in arena.edges[e_start..e_start + e_len].iter().enumerate() {
                let q = if edge.visits == 0 {
                    fpu_q
                } else {
                    (edge.u_sum - lambda * edge.steps_sum) / edge.visits as f32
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

            // Lazily expand and cache explicit Chance-Node branches for (cur_state, action)
            if arena.edges[best_edge_abs].branch_len == 0 {
                let branches: Vec<StepBranch> =
                    ExpertSim::expand_chance_branches(&cur_state, spec, action);
                if branches.is_empty() {
                    break (0.0, 0.0);
                }
                let b_start = arena.branches.len() as u32;
                let b_len = branches.len().min(u8::MAX as usize);
                for br in branches.into_iter().take(b_len) {
                    arena.branches.push(ChanceOutcomeSlot {
                        prob: br.prob,
                        next_state: br.state,
                        child_node: NO_NODE,
                    });
                }
                arena.edges[best_edge_abs].branch_start = b_start;
                arena.edges[best_edge_abs].branch_len = b_len as u8;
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
                break (r, 0.0);
            }

            let existing = arena.branches[picked_slot_idx].child_node;
            if existing != NO_NODE {
                cur_idx = existing as usize;
            } else {
                // Interior low-margin safety check via ProgressFinishOracle
                let rem_h = cfg.horizon_rem.map(|h| h.saturating_sub(adv_used_in_tree));
                let interior_safe = is_low_margin_for_finish(&next_state, spec, rem_h).then(|| {
                    with_tls_finish_oracle(|o| {
                        o.safe_action_mask(
                            &next_state,
                            spec,
                            rem_h.unwrap_or(UNLIMITED_FINISH_HORIZON),
                        )
                    })
                });
                let interior_mask = interior_safe
                    .as_ref()
                    .filter(|r| r.has_guaranteed_safe)
                    .map(|r| &r.mask);

                let (child_idx, child_u, child_steps) = expand_chance_decision_node(
                    next_state,
                    spec,
                    task.quality_tiers,
                    task.utility_weights,
                    u_cond,
                    &task.mechanics,
                    oracle,
                    cfg.max_actions_per_node,
                    1.0,
                    interior_mask,
                    arena,
                );
                arena.branches[picked_slot_idx].child_node = child_idx as u32;
                arena.nodes[child_idx].visits = 1;
                arena.nodes[child_idx].u_sum = child_u;
                arena.nodes[child_idx].steps_sum = child_steps;
                break (child_u, child_steps);
            }
        };

        // Undiscounted dual-track backup (`gamma = 1.0`)
        let backed_u = leaf_u;
        let mut backed_steps = leaf_steps;
        for &(node_idx, edge_abs) in arena.path.iter().rev() {
            let edge = &mut arena.edges[edge_abs];
            if edge.action.advances_step() {
                backed_steps += 1.0;
            }
            edge.visits += 1;
            edge.u_sum += backed_u;
            edge.steps_sum += backed_steps;
            if node_idx != root_idx {
                let node = &mut arena.nodes[node_idx];
                node.visits += 1;
                node.u_sum += backed_u;
                node.steps_sum += backed_steps;
            }
        }
        let root_node = &mut arena.nodes[root_idx];
        root_node.visits += 1;
        root_node.u_sum += backed_u;
        root_node.steps_sum += backed_steps;
        sims += 1;
    }

    // Compute exact Completed-Q v_mix & improved policy target via `craft-rl`
    let mut log_probs = [0.0f32; NUM_ACTIONS];
    let mut priors = [0.0f32; NUM_ACTIONS];
    let mut visits = [0u32; NUM_ACTIONS];
    let mut q_u_vals = [0.0f32; NUM_ACTIONS];
    let mut q_score_vals = [0.0f32; NUM_ACTIONS];
    let mut completed_q = [0.0f32; NUM_ACTIONS];
    let mut sigma = [0.0f32; NUM_ACTIONS];
    let mut improved_probs = [0.0f32; NUM_ACTIONS];

    for (i, edge) in arena.edges[root_e_start..root_e_end].iter().enumerate() {
        log_probs[i] = edge.log_prob;
        priors[i] = edge.prior;
        visits[i] = edge.visits;
        if edge.visits > 0 {
            let vf = edge.visits as f32;
            q_u_vals[i] = (edge.u_sum / vf).clamp(0.0, 1.0);
            q_score_vals[i] = (edge.u_sum - lambda * edge.steps_sum) / vf;
        }
    }

    let v_mix_raw = compute_completed_q_and_policy(
        &log_probs[..root_e_len],
        &priors[..root_e_len],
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
    // Re-compute improved policy using linearized score Q_u - lambda * Q_steps for step-cost alignment
    let root_nn_score = root_nn_u - lambda * root_nn_steps;
    let _ = compute_completed_q_and_policy(
        &log_probs[..root_e_len],
        &priors[..root_e_len],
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

    Some(ChanceSearchOutput {
        best_action,
        selected_action,
        policy_target,
        legal_mask,
        v_mix: v_mix_raw.clamp(0.0, 1.0),
        root_nn_u_raw: root_nn_u,
        root_nn_steps,
        simulations: sims,
    })
}

// ═══════════════════════════════════════════════════════════════════════════
// 24T Playout-Cap Self-Play Actor + Trajectory Storage + Reanalyze
// ═══════════════════════════════════════════════════════════════════════════

/// Configuration for 24T KataGo Playout-Cap self-play (`actor-v1`).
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
    /// Sample weight for full-search records (default: `1.0`).
    pub full_sample_weight: f32,
    /// Sample weight for fast-search records (default: `1.0`; policy loss masked via `is_full_search`).
    pub fast_sample_weight: f32,
    /// Base seed for deterministic multi-episode self-play.
    pub seed: u64,
}

impl Default for ActorV1Config {
    fn default() -> Self {
        Self {
            episodes: 64,
            num_threads: 24,
            full_search_prob: 0.25,
            full_sims: 384,
            fast_sims: 48,
            full_sample_weight: 1.0,
            fast_sample_weight: 1.0,
            seed: 0xAC70_2026_0001,
        }
    }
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

    let mut state = ExpertState::initial(spec);
    let max_steps = task
        .horizon_limit
        .map(|h| usize::from(h).min(MAX_EPISODE_STEPS))
        .unwrap_or(MAX_EPISODE_STEPS);

    let mut step_states = Vec::with_capacity(32);
    let mut step_features = Vec::with_capacity(32);
    let mut step_policies = Vec::with_capacity(32);
    let mut step_legal_masks = Vec::with_capacity(32);
    let mut step_v_mix = Vec::with_capacity(32);
    let mut step_is_full = Vec::with_capacity(32);
    let mut step_adv_before = Vec::with_capacity(32);

    let mut adv_steps = 0usize;
    let mut total_steps = 0usize;
    let mut sims_total = 0u64;
    let mut truncated = false;

    while !state.is_terminal(spec) {
        if total_steps >= max_steps {
            truncated = true;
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
            .map(|h| h.saturating_sub(adv_steps as u16).min(u16::from(u8::MAX)) as u8);
        let search_cfg = ChancePuctConfig {
            sims,
            root_dirichlet_alpha: if is_full { 0.35 } else { 0.0 },
            root_dirichlet_eps: if is_full { 0.25 } else { 0.0 },
            horizon_rem,
            ..ChancePuctConfig::default()
        };
        let select_temp = if total_steps < 8 {
            0.85
        } else if total_steps < 18 {
            0.35
        } else {
            0.05
        };

        let search_seed = rng.next_u64();
        let Some(search_out) =
            chance_puct_search_v1(&state, &task, oracle, &search_cfg, select_temp, search_seed)
        else {
            break;
        };

        let feat128 = oracle.encode_features_128(
            &state,
            spec,
            task.quality_tiers,
            task.utility_weights,
            task.step_cost_u,
            &task.mechanics,
        );

        step_states.push(state);
        step_features.push(feat128);
        step_policies.push(search_out.policy_target);
        step_legal_masks.push(search_out.legal_mask);
        step_v_mix.push(search_out.v_mix);
        step_is_full.push(u8::from(is_full));
        step_adv_before.push(adv_steps);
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

    let completed = state.is_completed(spec) && !truncated;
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
        let is_full = step_is_full[i];
        let steps_rem = adv_steps.saturating_sub(step_adv_before[i]) as f32;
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
            sample_weight: if is_full == 1 {
                cfg.full_sample_weight
            } else {
                cfg.fast_sample_weight
            },
            is_full_search: is_full,
            pad: [0; 3],
            pad2: 0,
        });
    }

    let trajectory = keep_trajectory.then_some(SavedTrajectory {
        episode_id: ep_idx,
        task,
        states: step_states,
        adv_steps_before: step_adv_before,
        is_full_search: step_is_full,
        total_adv_steps: adv_steps,
        z_mc,
        p_comp,
        p_full,
        q_ratio,
        tiers_hit,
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

    let outputs: Vec<EpisodePlayOutput> = pool.install(|| {
        (0..cfg.episodes)
            .into_par_iter()
            .map(|ep| play_single_self_play_episode(ep, oracle, cfg, keep_traj))
            .collect()
    });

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

/// Reanalyze saved state trajectories (`.jsonl`) with updated oracle weights by re-running
/// explicit Chance-Node + `ProgressFinishOracle` search on every state to refresh `policy_target`
/// and `v_mix`, streaming the refreshed records into a new `.azshard` file.
pub fn run_reanalyze_trajectories(
    oracle: &dyn PolicyValueOracle,
    in_traj_jsonl: &Path,
    out_shard: &Path,
    reanalyze_sims: u32,
    num_threads: usize,
    seed: u64,
) -> Result<(AzShardHeader, ActorRunSummary), String> {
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
    let results: Vec<(Vec<AzShardRecord>, u64)> = pool.install(|| {
        trajs
            .par_iter()
            .enumerate()
            .map(|(idx, tr)| {
                let mut ep_recs = Vec::with_capacity(tr.states.len());
                let mut ep_sims = 0u64;
                for (si, st) in tr.states.iter().enumerate() {
                    let adv_before = tr.adv_steps_before.get(si).copied().unwrap_or(si);
                    let horizon_rem = tr
                        .task
                        .horizon_limit
                        .map(|h| h.saturating_sub(adv_before as u16).min(u16::from(u8::MAX)) as u8);
                    let search_cfg = ChancePuctConfig {
                        sims: reanalyze_sims,
                        root_dirichlet_alpha: 0.0,
                        root_dirichlet_eps: 0.0,
                        horizon_rem,
                        ..ChancePuctConfig::default()
                    };
                    let s_seed = episode_seed(seed ^ ((si as u64) << 16), idx);
                    let Some(out) =
                        chance_puct_search_v1(st, &tr.task, oracle, &search_cfg, 0.0, s_seed)
                    else {
                        continue;
                    };
                    ep_sims += u64::from(out.simulations);
                    let feat128 = oracle.encode_features_128(
                        st,
                        &tr.task.spec,
                        tr.task.quality_tiers,
                        tr.task.utility_weights,
                        tr.task.step_cost_u,
                        &tr.task.mechanics,
                    );
                    let steps_rem = tr.total_adv_steps.saturating_sub(adv_before) as f32;
                    ep_recs.push(AzShardRecord {
                        features: feat128,
                        policy_target: out.policy_target,
                        legal_mask: out.legal_mask,
                        z_mc: tr.z_mc,
                        v_mix: out.v_mix,
                        steps_rem,
                        p_comp: tr.p_comp,
                        p_full: tr.p_full,
                        q_ratio: tr.q_ratio,
                        tiers_hit: tr.tiers_hit,
                        sample_weight: 1.0,
                        is_full_search: u8::from(reanalyze_sims > 0),
                        pad: [0; 3],
                        pad2: 0,
                    });
                }
                (ep_recs, ep_sims)
            })
            .collect()
    });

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

/// Direct `.azshard`-to-`.azshard` Reanalyze: reads an existing `.azshard` file, re-evaluates every
/// record's 128-dim feature vector through the updated [`PolicyValueOracle`] across Rayon threads,
/// refreshes `policy_target` (masked by `legal_mask`) and `v_mix` (blending oracle `u_raw` with
/// stored `z_mc`), and writes a new `.azshard` file.
pub fn run_reanalyze_shard(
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

    let limit = oracle.num_actions().min(ACT_DIM);
    let pool = build_actor_thread_pool(num_threads);
    let refreshed: Vec<AzShardRecord> = pool.install(|| {
        records
            .par_iter()
            .map(|rec| {
                let out = oracle.evaluate_features(&rec.features);
                let mut max_logit = f32::NEG_INFINITY;
                for i in 0..limit {
                    if (rec.legal_mask & (1u64 << i)) != 0 && out.policy_logits[i] > max_logit {
                        max_logit = out.policy_logits[i];
                    }
                }
                let mut new_pi = [0.0f32; ACT_DIM];
                let mut sum_e = 0.0f32;
                if max_logit.is_finite() {
                    for (i, slot) in new_pi.iter_mut().enumerate().take(limit) {
                        if (rec.legal_mask & (1u64 << i)) != 0 {
                            let e = (out.policy_logits[i] - max_logit).exp();
                            *slot = e;
                            sum_e += e;
                        }
                    }
                }
                if sum_e > 1e-12 {
                    let inv = 1.0 / sum_e;
                    for p in &mut new_pi[..limit] {
                        *p *= inv;
                    }
                } else {
                    new_pi = rec.policy_target;
                }

                let mut updated = *rec;
                updated.policy_target = new_pi;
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
            total_sims: n,
            wall_secs,
            sims_per_sec: if wall_secs > 1e-6 {
                n as f64 / wall_secs
            } else {
                0.0
            },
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
) -> ValOodEpisodeOutcome {
    let t0 = Instant::now();
    let task = &case.task;
    let spec = &task.spec;
    let mut state = ExpertState::initial(spec);
    let mut rng = FastRng::new(case.episode_seed);
    let max_steps = task
        .horizon_limit
        .map(|h| usize::from(h).min(MAX_EPISODE_STEPS))
        .unwrap_or(MAX_EPISODE_STEPS);

    let mut preds_u = Vec::with_capacity(32);
    let mut preds_s = Vec::with_capacity(32);
    let mut adv_before = Vec::with_capacity(32);

    let mut steps = 0usize;
    let mut adv_steps = 0usize;
    let mut sims_total = 0u64;
    let mut truncated = false;

    while !state.is_terminal(spec) {
        if steps >= max_steps {
            truncated = true;
            break;
        }
        let horizon_rem = task
            .horizon_limit
            .map(|h| h.saturating_sub(adv_steps as u16).min(u16::from(u8::MAX)) as u8);
        let search_cfg = ChancePuctConfig {
            sims: sims_per_step,
            root_prior_temp: 1.0,
            root_dirichlet_alpha: 0.0,
            root_dirichlet_eps: 0.0,
            horizon_rem,
            ..ChancePuctConfig::default()
        };
        let search_seed = rng.next_u64();
        let Some(out) = chance_puct_search_v1(&state, task, oracle, &search_cfg, 0.0, search_seed)
        else {
            break;
        };
        preds_u.push(out.root_nn_u_raw);
        preds_s.push(out.root_nn_steps);
        adv_before.push(adv_steps);
        sims_total += u64::from(out.simulations);

        let act = out.best_action;
        if act.advances_step() {
            adv_steps += 1;
        }
        steps += 1;

        let Some(next_st) = sample_next_state(&state, spec, act, &mut rng) else {
            break;
        };
        state = next_st;
    }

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

    ValOodEpisodeOutcome {
        case_index: case.case_index,
        bucket: case.bucket,
        completed,
        full_goal,
        utility,
        steps,
        adv_steps,
        sims_total,
        elapsed_us: t0.elapsed().as_micros() as u64,
        u_raw_abs_err_sum: u_err_sum,
        e_steps_abs_err_sum: s_err_sum,
        cal_samples: preds_u.len(),
    }
}

/// Evaluate a [`PolicyValueOracle`] across the frozen 480-episode unseen OOD validation suite
/// (`val_ood_v1`) on a multi-threaded Rayon pool (`sims_per_step = 0` runs Pure Oracle +
/// `ProgressFinishOracle` safe mask; `sims_per_step > 0` runs explicit Chance-Node PUCT).
pub fn run_val_ood_v1_eval(
    oracle: &dyn PolicyValueOracle,
    sims_per_step: u32,
    num_threads: usize,
) -> ValOodReport {
    let suite = build_frozen_val_ood_v1();
    let t0 = Instant::now();
    let pool = build_actor_thread_pool(num_threads);
    let outcomes: Vec<ValOodEpisodeOutcome> = pool.install(|| {
        suite
            .par_iter()
            .map(|c| eval_single_val_ood_case(c, oracle, sims_per_step))
            .collect()
    });
    let wall_secs = t0.elapsed().as_secs_f64();
    aggregate_val_ood_report(&outcomes, wall_secs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::azshard::read_shard_file;
    use tempfile::tempdir;

    #[test]
    fn actor_v1_self_play_and_both_reanalyze_modes_roundtrip() {
        let dir = tempdir().expect("tempdir");
        let shard_path = dir.path().join("smoke.azshard");
        let traj_path = dir.path().join("smoke.traj.jsonl");
        let rean_traj_shard = dir.path().join("reanalyzed_traj.azshard");
        let rean_direct_shard = dir.path().join("reanalyzed_direct.azshard");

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

        // Trajectory-based full-search Reanalyze
        let (rhdr1, rsum1) =
            run_reanalyze_trajectories(&oracle2, &traj_path, &rean_traj_shard, 12, 4, 0xCAFE_0001)
                .expect("trajectory reanalyze must succeed");
        assert_eq!(rhdr1.num_records, hdr.num_records);
        assert_eq!(rsum1.episodes, 8);
        let (_, rrecs1) = read_shard_file(&rean_traj_shard).expect("read reanalyzed traj shard");
        assert_eq!(rrecs1.len(), recs.len());
        for (a, b) in recs.iter().zip(rrecs1.iter()) {
            b.validate().expect("reanalyzed traj record valid");
            assert!((a.z_mc - b.z_mc).abs() < 1e-6);
            assert!((a.steps_rem - b.steps_rem).abs() < 1e-6);
        }

        // Direct .azshard Reanalyze
        let (rhdr2, _) = run_reanalyze_shard(&oracle2, &shard_path, &rean_direct_shard, 4)
            .expect("direct shard reanalyze must succeed");
        assert_eq!(rhdr2.num_records, hdr.num_records);
        let (_, rrecs2) =
            read_shard_file(&rean_direct_shard).expect("read reanalyzed direct shard");
        assert_eq!(rrecs2.len(), recs.len());
        for (a, b) in recs.iter().zip(rrecs2.iter()) {
            b.validate().expect("reanalyzed direct record valid");
            assert!((a.z_mc - b.z_mc).abs() < 1e-6);
            assert!((a.steps_rem - b.steps_rem).abs() < 1e-6);
            assert_eq!(a.legal_mask, b.legal_mask);
        }
    }

    #[test]
    fn val_ood_v1_eval_runs_cleanly_on_tiny_oracle() {
        let (oracle, _) = ExpvV5Oracle::load_or_cold_start(None, 32, 1, 777).unwrap();
        let report = run_val_ood_v1_eval(&oracle, 0, 4);
        assert_eq!(report.overall.episodes, 480);
        assert_eq!(report.buckets.len(), 8);
        let sum_b: usize = report.buckets.iter().map(|b| b.episodes).sum();
        assert_eq!(sum_b, 480);
        assert!(report.overall.mean_steps > 0.0);
    }
}
