#![forbid(unsafe_code)]

use std::cell::RefCell;
use std::time::{Duration, Instant};

use crate::sim::{
    ExpertAction, ExpertRecipeSpec, ExpertSim, ExpertState, StepBranch,
    detect_deterministic_kill_zone,
};

/// Expand calibrated Chance-Node transition branches `(prob, succeeded, next_state)` for `(state, action)`.
/// Uses `spec.conditions.next_distribution_with_streak(state.condition, state.sturdy_streak)` so that
/// `RobustHmm` 2-turn conditional probabilities `P(c_{t+1} | c_t, k_t)` and `StandardMarkov` (`Good/Poor -> Normal`)
/// are applied instead of flattened static i.i.d. weights whenever calibrated mode is enabled.
#[inline]
pub fn expand_chance_branches(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    action: ExpertAction,
) -> Vec<StepBranch> {
    ExpertSim::expand_chance_branches(state, spec, action)
}

use crate::env::{sample_next_state, terminal_reward_with_tiers};
use crate::features::{
    EXPECTED_STEPS_SCALE, NUM_ACTIONS, StaticFeatureContextV5, UtilityWeights, action_index,
    effective_target_quality, encode_features_v4, encode_features_with_tiers, lambda_from_u,
    mask_from_slice, unified_terminal_reward,
};
use crate::nn::{MlpPolicyValue, masked_log_softmax};
use crate::rng::FastRng;

/// Configuration for pure neural Chance-Node PUCT search.
#[derive(Debug, Clone)]
pub struct PuctConfig {
    /// Optional fixed simulation budget (e.g. `Some(500)` or `Some(1500)`).
    pub max_sims: Option<u32>,
    /// Optional wall-clock time budget in milliseconds (e.g. `Some(50)`).
    pub budget_ms: Option<u64>,
    /// PUCT exploration constant `c_puct`.
    pub c_puct: f32,
    /// First-Play Urgency (FPU) reduction relative to parent value.
    pub fpu_reduction: f32,
    /// Keep top-K legal actions by prior per node to focus tree search depth.
    pub max_actions_per_node: usize,
    /// Maximum depth per simulation (prevents infinite loops on cyclic buffs/Observe).
    pub max_depth: usize,
    /// Whether to allow exact deterministic kill-zone shortcut before tree search.
    pub use_kill_zone: bool,
    /// Bellman discount factor applied per tree edge during backpropagation (`1.0` = undiscounted).
    /// Must match the `gamma` used when training the value head for exact leaf-terminal alignment.
    pub gamma: f32,
    /// Root prior temperature (> 1.0 softens overly sharp priors so search verifies alternatives).
    pub root_prior_temp: f32,
    /// Small uniform floor mixed into root priors (`0.0` = off; e.g. `0.02` at inference).
    pub root_prior_floor: f32,
    /// Root Dirichlet noise concentration `alpha` (`0.0` = disabled; e.g. `0.3` during self-play).
    pub root_dirichlet_alpha: f32,
    /// Root Dirichlet mixing weight `eps` (`0.0` = disabled; e.g. `0.25` during self-play).
    pub root_dirichlet_eps: f32,
    /// Optional remaining-step horizon cap (used only in training self-play so PUCT sees 85-step truncation as 0.0).
    pub horizon_limit: Option<usize>,
    /// Optional tiny completion tiebreaker floor (default `0.0` for exact inference/benchmarking;
    /// e.g. `0.02` during self-play training so hopeless hard-threshold states prefer safe completion over breaking).
    pub completion_floor: f32,
}

impl Default for PuctConfig {
    fn default() -> Self {
        Self {
            max_sims: Some(500),
            budget_ms: None,
            c_puct: 1.25,
            fpu_reduction: 0.10,
            max_actions_per_node: 12,
            max_depth: 48,
            use_kill_zone: false,
            gamma: 1.0,
            root_prior_temp: 1.0,
            root_prior_floor: 0.0,
            root_dirichlet_alpha: 0.0,
            root_dirichlet_eps: 0.0,
            horizon_limit: None,
            completion_floor: 0.0,
        }
    }
}

impl PuctConfig {
    pub fn with_sims(sims: u32) -> Self {
        Self {
            max_sims: Some(sims),
            budget_ms: None,
            ..Self::default()
        }
    }

    pub fn with_budget_ms(ms: u64) -> Self {
        Self {
            max_sims: None,
            budget_ms: Some(ms),
            ..Self::default()
        }
    }

    /// Recommended v2 inference config: Bellman-consistent `gamma` + mild root prior softening.
    pub fn v2_with_sims(sims: u32, gamma: f32) -> Self {
        Self {
            max_sims: Some(sims),
            budget_ms: None,
            c_puct: 1.35,
            fpu_reduction: 0.08,
            max_actions_per_node: 12,
            max_depth: 48,
            use_kill_zone: false,
            gamma,
            root_prior_temp: 1.15,
            root_prior_floor: 0.02,
            root_dirichlet_alpha: 0.0,
            root_dirichlet_eps: 0.0,
            horizon_limit: None,
            completion_floor: 0.0,
        }
    }

    pub fn v2_with_budget_ms(ms: u64, gamma: f32) -> Self {
        Self {
            max_sims: None,
            budget_ms: Some(ms),
            c_puct: 1.35,
            fpu_reduction: 0.08,
            max_actions_per_node: 12,
            max_depth: 48,
            use_kill_zone: false,
            gamma,
            root_prior_temp: 1.15,
            root_prior_floor: 0.02,
            root_dirichlet_alpha: 0.0,
            root_dirichlet_eps: 0.0,
            horizon_limit: None,
            completion_floor: 0.0,
        }
    }

    /// AlphaZero self-play config with root Dirichlet exploration noise and consistent `gamma`.
    pub fn self_play(sims: u32, gamma: f32) -> Self {
        Self {
            max_sims: Some(sims),
            budget_ms: None,
            c_puct: 1.40,
            fpu_reduction: 0.08,
            max_actions_per_node: 12,
            max_depth: 40,
            use_kill_zone: false,
            gamma,
            root_prior_temp: 1.10,
            root_prior_floor: 0.0,
            root_dirichlet_alpha: 0.35,
            root_dirichlet_eps: 0.25,
            horizon_limit: None,
            completion_floor: 0.0,
        }
    }

    /// Recommended `EXPV v5` dual-track unbiased inference config (`gamma = 1.0`, linear `-lambda * steps`).
    pub fn v5_with_sims(sims: u32) -> Self {
        Self::v2_with_sims(sims, 1.0)
    }

    /// Recommended `EXPV v5` dual-track unbiased wall-clock budget inference config (`gamma = 1.0`).
    pub fn v5_with_budget_ms(ms: u64) -> Self {
        Self::v2_with_budget_ms(ms, 1.0)
    }

    /// Recommended `EXPV v5` dual-track unbiased self-play config (`gamma = 1.0`).
    pub fn v5_self_play(sims: u32) -> Self {
        Self::self_play(sims, 1.0)
    }
}

/// Output of a single Chance-Node PUCT search call.
#[derive(Debug, Clone)]
pub struct PuctResult {
    pub best_action: ExpertAction,
    /// Mean root value (`V(s)` for legacy v1..v4; strictly undiscounted `U_raw(s)` for `EXPV v5`).
    pub root_value: f32,
    /// Mean root expected remaining advancing steps `E_steps(s)` (populated by `puct_search_v5`; `0.0` for legacy).
    pub root_expected_steps: f32,
    /// Linearized root objective `U_raw - lambda * E_steps` (equals `root_value` for legacy).
    pub root_score: f32,
    /// Raw NN `head[0]` prediction at the root state.
    pub root_nn_u_raw: f32,
    /// Raw NN `head[3] * 80.0` expected steps prediction at the root state.
    pub root_nn_steps: f32,
    pub simulations: u32,
    pub elapsed_us: u64,
    pub action_stats: Vec<(ExpertAction, u32, f32)>,
}

impl PuctResult {
    /// Convert root visit counts into an AlphaZero policy target distribution `pi_PUCT`
    /// with temperature `temp` (`temp <= 0.05` yields argmax one-hot).
    pub fn visit_policy(&self, temp: f32) -> [f32; NUM_ACTIONS] {
        let mut pi = [0.0f32; NUM_ACTIONS];
        if self.action_stats.is_empty() {
            return pi;
        }
        if temp <= 0.05 {
            pi[action_index(self.best_action)] = 1.0;
            return pi;
        }
        let inv_t = 1.0 / temp;
        let max_v = self
            .action_stats
            .iter()
            .map(|&(_, v, _)| v)
            .max()
            .unwrap_or(1)
            .max(1) as f32;
        let mut sum = 0.0f32;
        for &(act, visits, _) in &self.action_stats {
            if visits > 0 {
                let w = (visits as f32 / max_v).powf(inv_t);
                pi[action_index(act)] = w;
                sum += w;
            }
        }
        if sum > 1e-8 {
            for p in &mut pi {
                *p /= sum;
            }
        } else {
            pi[action_index(self.best_action)] = 1.0;
        }
        pi
    }

    /// Q-advantage-weighted visit policy (prunes Dirichlet exploration noise visits that have
    /// inferior Q-values while promoting PUCT-discovered higher-Q actions):
    /// `w(a) = visits(a)^visit_power * exp((Q(a) - best_q) / q_beta)`.
    pub fn q_weighted_visit_policy(&self, q_beta: f32, visit_power: f32) -> [f32; NUM_ACTIONS] {
        let mut pi = [0.0f32; NUM_ACTIONS];
        if self.action_stats.is_empty() {
            return pi;
        }
        // Only consider actions with at least 2 visits (or >=1 if none have >=2) so Q is reliable
        let min_v = if self.action_stats.iter().any(|&(_, v, _)| v >= 2) {
            2
        } else {
            1
        };
        let best_q = self
            .action_stats
            .iter()
            .filter(|&&(_, v, _)| v >= min_v)
            .map(|&(_, _, q)| q)
            .fold(f32::NEG_INFINITY, f32::max);
        if !best_q.is_finite() {
            pi[action_index(self.best_action)] = 1.0;
            return pi;
        }
        let beta = q_beta.max(1e-3);
        let max_v = self
            .action_stats
            .iter()
            .map(|&(_, v, _)| v)
            .max()
            .unwrap_or(1)
            .max(1) as f32;
        let mut sum = 0.0f32;
        for &(act, visits, q) in &self.action_stats {
            if visits >= min_v {
                let q_factor = ((q - best_q) / beta).clamp(-20.0, 0.0).exp();
                let v_factor = (visits as f32 / max_v).powf(visit_power);
                let w = v_factor * q_factor;
                pi[action_index(act)] = w;
                sum += w;
            }
        }
        if sum > 1e-8 {
            for p in &mut pi {
                *p /= sum;
            }
        } else {
            pi[action_index(self.best_action)] = 1.0;
        }
        pi
    }
}

struct ActionEdge {
    action: ExpertAction,
    prior: f32,
    visits: u32,
    value_sum: f32,
    /// Chance-node outcomes: `(next_state, child_node_idx)`.
    children: Vec<(ExpertState, usize)>,
}

struct DecisionNode {
    state: ExpertState,
    visits: u32,
    value_sum: f32,
    nn_value: f32,
    edges: Vec<ActionEdge>,
}

/// Sample `Gamma(alpha, 1)` using Marsaglia & Tsang (2000) in pure safe Rust.
pub fn sample_gamma(alpha: f32, rng: &mut FastRng) -> f32 {
    if alpha < 1.0 {
        let u = rng.next_f32().max(1e-7);
        return sample_gamma(alpha + 1.0, rng) * u.powf(1.0 / alpha);
    }
    let d = alpha - 1.0 / 3.0;
    let c = (1.0 / (9.0 * d)).sqrt();
    loop {
        let x = rng.next_normal_f32();
        let v_root = 1.0 + c * x;
        if v_root <= 0.0 {
            continue;
        }
        let v = v_root * v_root * v_root;
        let u = rng.next_f32().max(1e-7);
        let x2 = x * x;
        if u < 1.0 - 0.0331 * x2 * x2 {
            return d * v;
        }
        if u.ln() < 0.5 * x2 + d * (1.0 - v + v.ln()) {
            return d * v;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn expand_node_universal(
    state: ExpertState,
    spec: &ExpertRecipeSpec,
    quality_tiers: [u32; 3],
    weights: UtilityWeights,
    evaluator: &MlpPolicyValue,
    max_actions: usize,
    prior_temp: f32,
    nodes: &mut Vec<DecisionNode>,
) -> (usize, f32) {
    let mut legal = ExpertSim::legal_actions(&state, spec);
    if evaluator.model.num_actions < NUM_ACTIONS
        && legal
            .iter()
            .any(|&a| action_index(a) < evaluator.model.num_actions)
    {
        legal.retain(|&a| action_index(a) < evaluator.model.num_actions);
    }
    if legal.is_empty() {
        let idx = nodes.len();
        nodes.push(DecisionNode {
            state,
            visits: 0,
            value_sum: 0.0,
            nn_value: 0.0,
            edges: Vec::new(),
        });
        return (idx, 0.0);
    }

    let features = encode_features_v4(&state, spec, quality_tiers, weights);
    let mask = mask_from_slice(&legal);
    let (mut logits, values) = evaluator.model.forward_infer(&features);
    if (prior_temp - 1.0).abs() > 1e-4 && prior_temp > 0.05 {
        let inv_t = 1.0 / prior_temp;
        for l in &mut logits {
            *l *= inv_t;
        }
    }
    let (probs, _) = masked_log_softmax(&logits, &mask);
    let nn_value = values[0].clamp(0.0, 1.0);

    let mut edges: Vec<ActionEdge> = legal
        .iter()
        .map(|&act| ActionEdge {
            action: act,
            prior: probs[action_index(act)],
            visits: 0,
            value_sum: 0.0,
            children: Vec::new(),
        })
        .collect();

    if edges.len() > max_actions {
        edges.sort_by(|a, b| b.prior.total_cmp(&a.prior));
        edges.truncate(max_actions);
        let sum_p: f32 = edges.iter().map(|e| e.prior).sum();
        if sum_p > 1e-6 {
            for e in &mut edges {
                e.prior /= sum_p;
            }
        }
    }

    let idx = nodes.len();
    nodes.push(DecisionNode {
        state,
        visits: 0,
        value_sum: 0.0,
        nn_value,
        edges,
    });
    (idx, nn_value)
}

/// Run single-threaded pure neural Chance-Node PUCT from `root_state` with unified utility
/// `(quality_tiers, weights)`. Works for both `EXPV v1` (56d) and `EXPV v2` (60d) models,
/// using exact `unified_terminal_reward` and exact `gamma^delta(a)` Bellman backpropagation.
#[allow(clippy::too_many_arguments)]
pub fn puct_search_universal(
    root_state: &ExpertState,
    spec: &ExpertRecipeSpec,
    quality_tiers: [u32; 3],
    weights: UtilityWeights,
    evaluator: &MlpPolicyValue,
    cfg: &PuctConfig,
    seed: u64,
) -> Option<PuctResult> {
    let start = Instant::now();
    if root_state.is_terminal(spec) {
        return None;
    }

    let legal = ExpertSim::legal_actions(root_state, spec);
    if legal.is_empty() {
        return None;
    }
    if legal.len() == 1 {
        return Some(PuctResult {
            best_action: legal[0],
            root_value: 0.5,
            root_expected_steps: 0.0,
            root_score: 0.5,
            root_nn_u_raw: 0.5,
            root_nn_steps: 0.0,
            simulations: 0,
            elapsed_us: start.elapsed().as_micros() as u64,
            action_stats: vec![(legal[0], 1, 0.5)],
        });
    }

    if cfg.use_kill_zone {
        let mut kz_spec = spec.clone();
        kz_spec.max_quality = weights.effective_max_quality_goal(spec, quality_tiers);
        if let Some((kill_act, _)) = detect_deterministic_kill_zone(root_state, &kz_spec) {
            return Some(PuctResult {
                best_action: kill_act,
                root_value: 1.0,
                root_expected_steps: 0.0,
                root_score: 1.0,
                root_nn_u_raw: 1.0,
                root_nn_steps: 0.0,
                simulations: 0,
                elapsed_us: start.elapsed().as_micros() as u64,
                action_stats: vec![(kill_act, 1, 1.0)],
            });
        }
    }

    let mut rng = FastRng::new(seed);
    let init_cap = cfg.max_sims.unwrap_or(2048).min(8192) as usize + 64;
    let mut nodes: Vec<DecisionNode> = Vec::with_capacity(init_cap);
    let (root_idx, root_nn_val) = expand_node_universal(
        *root_state,
        spec,
        quality_tiers,
        weights,
        evaluator,
        cfg.max_actions_per_node,
        cfg.root_prior_temp,
        &mut nodes,
    );
    nodes[root_idx].visits = 1;
    nodes[root_idx].value_sum = root_nn_val;

    let num_root_edges = nodes[root_idx].edges.len();
    if num_root_edges > 1 && cfg.root_prior_floor > 0.0 {
        let floor = cfg.root_prior_floor.clamp(0.0, 0.5);
        let unif = 1.0 / num_root_edges as f32;
        for edge in &mut nodes[root_idx].edges {
            edge.prior = (1.0 - floor) * edge.prior + floor * unif;
        }
    }

    if num_root_edges > 1 && cfg.root_dirichlet_alpha > 0.0 && cfg.root_dirichlet_eps > 0.0 {
        let eps = cfg.root_dirichlet_eps.clamp(0.0, 0.75);
        let mut noise = vec![0.0f32; num_root_edges];
        let mut sum_n = 0.0f32;
        for x in &mut noise {
            let g = sample_gamma(cfg.root_dirichlet_alpha, &mut rng);
            *x = g;
            sum_n += g;
        }
        if sum_n > 1e-8 {
            for (edge, n) in nodes[root_idx].edges.iter_mut().zip(noise.iter()) {
                edge.prior = (1.0 - eps) * edge.prior + eps * (*n / sum_n);
            }
        }
    }

    let deadline = cfg.budget_ms.map(|ms| start + Duration::from_millis(ms));
    let max_sims = cfg.max_sims.unwrap_or(u32::MAX);
    let gamma = cfg.gamma.clamp(0.5, 1.0);

    let mut sims = 0u32;
    let mut path: Vec<(usize, usize)> = Vec::with_capacity(cfg.max_depth + 2);

    while sims < max_sims {
        if let Some(dl) = deadline
            && sims >= 16
            && sims.is_multiple_of(16)
            && Instant::now() >= dl
        {
            break;
        }
        if nodes.len() >= 30_000 {
            break;
        }

        path.clear();
        let mut cur_idx = root_idx;
        let leaf_value = loop {
            if let Some(h_lim) = cfg.horizon_limit
                && path.len() >= h_lim
            {
                break 0.0;
            }
            if path.len() >= cfg.max_depth {
                break nodes[cur_idx].nn_value;
            }
            let cur_state = nodes[cur_idx].state;
            if cur_state.is_terminal(spec) {
                let u = unified_terminal_reward(&cur_state, spec, quality_tiers, weights);
                let r = if cfg.completion_floor > 0.0 && cur_state.is_completed(spec) {
                    (cfg.completion_floor + (1.0 - cfg.completion_floor) * u).min(1.0)
                } else {
                    u
                };
                break r;
            }
            if nodes[cur_idx].edges.is_empty() {
                break 0.0;
            }

            let parent_visits = nodes[cur_idx].visits.max(1);
            let parent_mean = nodes[cur_idx].value_sum / parent_visits as f32;
            let fpu_q = (parent_mean - cfg.fpu_reduction).clamp(0.0, 1.0);
            let sqrt_n = (parent_visits as f32).sqrt();

            let mut best_ei = 0usize;
            let mut best_score = f32::NEG_INFINITY;
            for (ei, edge) in nodes[cur_idx].edges.iter().enumerate() {
                let q = if edge.visits == 0 {
                    fpu_q
                } else {
                    edge.value_sum / edge.visits as f32
                };
                let u = cfg.c_puct * edge.prior * sqrt_n / (1.0 + edge.visits as f32);
                let score = q + u;
                if score > best_score {
                    best_score = score;
                    best_ei = ei;
                }
            }

            path.push((cur_idx, best_ei));
            let action = nodes[cur_idx].edges[best_ei].action;

            let Some(next_state) = sample_next_state(&cur_state, spec, action, &mut rng) else {
                break 0.0;
            };
            if next_state.is_terminal(spec) {
                let u = unified_terminal_reward(&next_state, spec, quality_tiers, weights);
                let r = if cfg.completion_floor > 0.0 && next_state.is_completed(spec) {
                    (cfg.completion_floor + (1.0 - cfg.completion_floor) * u).min(1.0)
                } else {
                    u
                };
                break r;
            }

            let existing = nodes[cur_idx].edges[best_ei]
                .children
                .iter()
                .find(|(st, _)| *st == next_state)
                .map(|(_, idx)| *idx);

            if let Some(child_idx) = existing {
                cur_idx = child_idx;
            } else {
                let (child_idx, child_val) = expand_node_universal(
                    next_state,
                    spec,
                    quality_tiers,
                    weights,
                    evaluator,
                    cfg.max_actions_per_node,
                    1.0,
                    &mut nodes,
                );
                nodes[cur_idx].edges[best_ei]
                    .children
                    .push((next_state, child_idx));
                nodes[child_idx].visits = 1;
                nodes[child_idx].value_sum = child_val;
                break child_val;
            }
        };

        // Backpropagate value along visited decision-action path with exact Bellman discount `gamma^delta(a)`
        let mut backed_v = leaf_value;
        for &(node_idx, edge_idx) in path.iter().rev() {
            let edge = &mut nodes[node_idx].edges[edge_idx];
            if edge.action.advances_step() {
                backed_v *= gamma;
            }
            edge.visits += 1;
            edge.value_sum += backed_v;
            if node_idx != root_idx {
                nodes[node_idx].visits += 1;
                nodes[node_idx].value_sum += backed_v;
            }
        }
        nodes[root_idx].visits += 1;
        nodes[root_idx].value_sum += backed_v;

        sims += 1;
    }

    let mut action_stats: Vec<(ExpertAction, u32, f32)> = nodes[root_idx]
        .edges
        .iter()
        .map(|e| {
            let mean_q = if e.visits > 0 {
                e.value_sum / e.visits as f32
            } else {
                0.0
            };
            (e.action, e.visits, mean_q)
        })
        .collect();
    action_stats.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| b.2.total_cmp(&a.2)));

    let best_action = action_stats[0].0;
    let root_value = nodes[root_idx].value_sum / nodes[root_idx].visits.max(1) as f32;

    Some(PuctResult {
        best_action,
        root_value,
        root_expected_steps: 0.0,
        root_score: root_value,
        root_nn_u_raw: root_nn_val,
        root_nn_steps: 0.0,
        simulations: sims,
        elapsed_us: start.elapsed().as_micros() as u64,
        action_stats,
    })
}

const NO_CHILD: u32 = u32::MAX;

struct DualActionEdge {
    action: ExpertAction,
    prior: f32,
    log_prob: f32,
    visits: u32,
    u_sum: f32,
    steps_sum: f32,
    first_child: u32,
}

struct ChildSlot {
    state: ExpertState,
    node_idx: u32,
    next_sibling: u32,
}

struct DualDecisionNode {
    state: ExpertState,
    visits: u32,
    u_sum: f32,
    steps_sum: f32,
    nn_u: f32,
    nn_steps: f32,
    edge_start: u32,
    edge_len: u8,
}

struct DualPuctArena {
    nodes: Vec<DualDecisionNode>,
    edges: Vec<DualActionEdge>,
    children: Vec<ChildSlot>,
    path: Vec<(usize, usize)>,
}

impl DualPuctArena {
    fn new() -> Self {
        Self {
            nodes: Vec::with_capacity(512),
            edges: Vec::with_capacity(4096),
            children: Vec::with_capacity(512),
            path: Vec::with_capacity(64),
        }
    }

    #[inline]
    fn reset(&mut self, init_cap: usize, max_depth: usize) {
        self.nodes.clear();
        self.edges.clear();
        self.children.clear();
        self.path.clear();
        if self.nodes.capacity() < init_cap {
            self.nodes.reserve(init_cap - self.nodes.capacity());
        }
        let edge_cap = init_cap.saturating_mul(8);
        if self.edges.capacity() < edge_cap {
            self.edges.reserve(edge_cap - self.edges.capacity());
        }
        if self.children.capacity() < init_cap {
            self.children.reserve(init_cap - self.children.capacity());
        }
        if self.path.capacity() < max_depth + 2 {
            self.path.reserve(max_depth + 2 - self.path.capacity());
        }
    }
}

thread_local! {
    static DUAL_PUCT_ARENA: RefCell<DualPuctArena> = RefCell::new(DualPuctArena::new());
}

/// Zero-allocation stack enumeration of legal actions and boolean mask.
#[inline]
fn legal_actions_stack(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    model_num_actions: usize,
) -> ([ExpertAction; NUM_ACTIONS], usize, [bool; NUM_ACTIONS]) {
    let mut actions = [ExpertAction::MuscleMemory; NUM_ACTIONS];
    let mut mask = [false; NUM_ACTIONS];
    let mut len = 0usize;
    let limit = model_num_actions.min(NUM_ACTIONS);

    for (m, &act) in mask[..limit]
        .iter_mut()
        .zip(ExpertAction::ALL[..limit].iter())
    {
        if ExpertSim::is_legal(state, spec, act) {
            *m = true;
            actions[len] = act;
            len += 1;
        }
    }
    if len == 0 && limit < NUM_ACTIONS {
        for (m, &act) in mask[limit..NUM_ACTIONS]
            .iter_mut()
            .zip(ExpertAction::ALL[limit..NUM_ACTIONS].iter())
        {
            if ExpertSim::is_legal(state, spec, act) {
                *m = true;
                actions[len] = act;
                len += 1;
            }
        }
    }
    (actions, len, mask)
}

#[allow(clippy::too_many_arguments)]
fn expand_node_v5(
    state: ExpertState,
    spec: &ExpertRecipeSpec,
    feat_ctx: &StaticFeatureContextV5,
    evaluator: &MlpPolicyValue,
    max_actions: usize,
    prior_temp: f32,
    arena: &mut DualPuctArena,
) -> (usize, f32, f32) {
    let (legal, legal_len, mask) = legal_actions_stack(&state, spec, evaluator.model.num_actions);
    if legal_len == 0 {
        let idx = arena.nodes.len();
        arena.nodes.push(DualDecisionNode {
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

    let features = feat_ctx.encode(&state);
    let (mut logits, values) = evaluator.model.forward_infer(&features);
    if (prior_temp - 1.0).abs() > 1e-4 && prior_temp > 0.05 {
        let inv_t = 1.0 / prior_temp;
        for l in &mut logits[..evaluator.model.num_actions] {
            *l *= inv_t;
        }
    }
    let (probs, log_probs) = masked_log_softmax(&logits, &mask);
    let nn_u = values[0].clamp(0.0, 1.0);
    let nn_steps = if evaluator.model.has_expected_steps_head() {
        values[3].clamp(0.0, 1.0) * EXPECTED_STEPS_SCALE
    } else {
        0.0
    };

    let edge_start = arena.edges.len() as u32;
    let edge_len = if legal_len > max_actions {
        let mut ranked = [(ExpertAction::MuscleMemory, 0.0f32, f32::NEG_INFINITY); NUM_ACTIONS];
        for i in 0..legal_len {
            let act = legal[i];
            let ai = action_index(act);
            ranked[i] = (act, probs[ai], log_probs[ai]);
        }
        ranked[..legal_len].sort_by(|a, b| b.1.total_cmp(&a.1));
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
            arena.edges.push(DualActionEdge {
                action: act,
                prior: p * inv_sum,
                log_prob: lp - log_norm,
                visits: 0,
                u_sum: 0.0,
                steps_sum: 0.0,
                first_child: NO_CHILD,
            });
        }
        keep
    } else {
        for &act in &legal[..legal_len] {
            let ai = action_index(act);
            arena.edges.push(DualActionEdge {
                action: act,
                prior: probs[ai],
                log_prob: log_probs[ai],
                visits: 0,
                u_sum: 0.0,
                steps_sum: 0.0,
                first_child: NO_CHILD,
            });
        }
        legal_len
    };

    let idx = arena.nodes.len();
    arena.nodes.push(DualDecisionNode {
        state,
        visits: 0,
        u_sum: 0.0,
        steps_sum: 0.0,
        nn_u,
        nn_steps,
        edge_start,
        edge_len: edge_len as u8,
    });
    (idx, nn_u, nn_steps)
}

/// Dual-track strictly UNDISCOUNTED Chance-Node PUCT for `EXPV v5` (64d / 35a / 4 value heads):
/// - Non-terminal leaf nodes evaluate `(u = head[0], steps = head[3] * 80.0)`
/// - Terminal nodes evaluate `(u = R_T, steps = 0.0)`
/// - Along each traversed edge `a`, `u` propagates UNDISCOUNTED (`gamma = 1.0`), while `steps`
///   accumulates `delta(a)` (`+1.0` if `a.advances_step()`, `+0.0` for 0-step specialist skills)
/// - Edge selection optimizes `Q_score = Q_u - lambda(step_cost_u) * Q_steps`
#[allow(clippy::too_many_arguments)]
pub fn puct_search_v5(
    root_state: &ExpertState,
    spec: &ExpertRecipeSpec,
    quality_tiers: [u32; 3],
    weights: UtilityWeights,
    step_cost_u: f32,
    evaluator: &MlpPolicyValue,
    cfg: &PuctConfig,
    seed: u64,
) -> Option<PuctResult> {
    DUAL_PUCT_ARENA.with(|cell| {
        if let Ok(mut arena) = cell.try_borrow_mut() {
            puct_search_v5_with_arena(
                &mut arena,
                root_state,
                spec,
                quality_tiers,
                weights,
                step_cost_u,
                evaluator,
                cfg,
                seed,
            )
        } else {
            let mut local = DualPuctArena::new();
            puct_search_v5_with_arena(
                &mut local,
                root_state,
                spec,
                quality_tiers,
                weights,
                step_cost_u,
                evaluator,
                cfg,
                seed,
            )
        }
    })
}

#[allow(clippy::too_many_arguments)]
fn puct_search_v5_with_arena(
    arena: &mut DualPuctArena,
    root_state: &ExpertState,
    spec: &ExpertRecipeSpec,
    quality_tiers: [u32; 3],
    weights: UtilityWeights,
    step_cost_u: f32,
    evaluator: &MlpPolicyValue,
    cfg: &PuctConfig,
    seed: u64,
) -> Option<PuctResult> {
    let start = Instant::now();
    if root_state.is_terminal(spec) {
        return None;
    }

    let u_cond = step_cost_u.clamp(0.0, 1.0);
    let lambda = lambda_from_u(u_cond);
    let feat_ctx = StaticFeatureContextV5::new(spec, quality_tiers, weights, u_cond);

    let (root_legal, root_legal_len, _) =
        legal_actions_stack(root_state, spec, evaluator.model.num_actions);
    if root_legal_len == 0 {
        return None;
    }
    if root_legal_len == 1 {
        let feat = feat_ctx.encode(root_state);
        let (_, vals) = evaluator.model.forward_infer(&feat);
        let nn_u = vals[0].clamp(0.0, 1.0);
        let nn_steps = if evaluator.model.has_expected_steps_head() {
            vals[3].clamp(0.0, 1.0) * EXPECTED_STEPS_SCALE
        } else {
            0.0
        };
        let score = nn_u - lambda * nn_steps;
        return Some(PuctResult {
            best_action: root_legal[0],
            root_value: nn_u,
            root_expected_steps: nn_steps,
            root_score: score,
            root_nn_u_raw: nn_u,
            root_nn_steps: nn_steps,
            simulations: 0,
            elapsed_us: start.elapsed().as_micros() as u64,
            action_stats: vec![(root_legal[0], 1, score)],
        });
    }

    if cfg.use_kill_zone {
        let mut kz_spec = spec.clone();
        kz_spec.max_quality = weights.effective_max_quality_goal(spec, quality_tiers);
        if let Some((kill_act, kz_steps)) = detect_deterministic_kill_zone(root_state, &kz_spec) {
            let rem_steps = kz_steps.max(1) as f32;
            let score = 1.0 - lambda * rem_steps;
            return Some(PuctResult {
                best_action: kill_act,
                root_value: 1.0,
                root_expected_steps: rem_steps,
                root_score: score,
                root_nn_u_raw: 1.0,
                root_nn_steps: rem_steps,
                simulations: 0,
                elapsed_us: start.elapsed().as_micros() as u64,
                action_stats: vec![(kill_act, 1, score)],
            });
        }
    }

    let mut rng = FastRng::new(seed);
    let init_cap = cfg.max_sims.unwrap_or(2048).min(8192) as usize + 64;
    arena.reset(init_cap, cfg.max_depth);

    let (root_idx, root_nn_u, root_nn_steps) = expand_node_v5(
        *root_state,
        spec,
        &feat_ctx,
        evaluator,
        cfg.max_actions_per_node,
        cfg.root_prior_temp,
        arena,
    );
    arena.nodes[root_idx].visits = 1;
    arena.nodes[root_idx].u_sum = root_nn_u;
    arena.nodes[root_idx].steps_sum = root_nn_steps;

    let root_edge_start = arena.nodes[root_idx].edge_start as usize;
    let num_root_edges = usize::from(arena.nodes[root_idx].edge_len);
    let root_edge_end = root_edge_start + num_root_edges;

    if num_root_edges > 1 && cfg.root_prior_floor > 0.0 {
        let floor = cfg.root_prior_floor.clamp(0.0, 0.5);
        let unif = 1.0 / num_root_edges as f32;
        for edge in &mut arena.edges[root_edge_start..root_edge_end] {
            edge.prior = (1.0 - floor) * edge.prior + floor * unif;
        }
    }

    if num_root_edges > 1 && cfg.root_dirichlet_alpha > 0.0 && cfg.root_dirichlet_eps > 0.0 {
        let eps = cfg.root_dirichlet_eps.clamp(0.0, 0.75);
        let mut noise = [0.0f32; NUM_ACTIONS];
        let mut sum_n = 0.0f32;
        for x in &mut noise[..num_root_edges] {
            let g = sample_gamma(cfg.root_dirichlet_alpha, &mut rng);
            *x = g;
            sum_n += g;
        }
        if sum_n > 1e-8 {
            let inv_sum_n = 1.0 / sum_n;
            for (edge, &n) in arena.edges[root_edge_start..root_edge_end]
                .iter_mut()
                .zip(noise[..num_root_edges].iter())
            {
                edge.prior = (1.0 - eps) * edge.prior + eps * (n * inv_sum_n);
            }
        }
    }

    let deadline = cfg.budget_ms.map(|ms| start + Duration::from_millis(ms));
    let max_sims = cfg.max_sims.unwrap_or(u32::MAX);

    let mut sims = 0u32;

    while sims < max_sims {
        if let Some(dl) = deadline
            && sims >= 16
            && sims.is_multiple_of(16)
            && Instant::now() >= dl
        {
            break;
        }
        if arena.nodes.len() >= 30_000 {
            break;
        }

        arena.path.clear();
        let mut cur_idx = root_idx;
        let (leaf_u, leaf_steps) = loop {
            if let Some(h_lim) = cfg.horizon_limit
                && arena.path.len() >= h_lim
            {
                break (0.0, 0.0);
            }
            if arena.path.len() >= cfg.max_depth {
                let n = &arena.nodes[cur_idx];
                break (n.nn_u, n.nn_steps);
            }
            let cur_state = arena.nodes[cur_idx].state;
            if cur_state.is_terminal(spec) {
                let u = unified_terminal_reward(&cur_state, spec, quality_tiers, weights);
                let r = if cfg.completion_floor > 0.0 && cur_state.is_completed(spec) {
                    (cfg.completion_floor + (1.0 - cfg.completion_floor) * u).min(1.0)
                } else {
                    u
                };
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
            let mut best_score = f32::NEG_INFINITY;
            for (ei, edge) in arena.edges[e_start..e_start + e_len].iter().enumerate() {
                let q = if edge.visits == 0 {
                    fpu_q
                } else {
                    (edge.u_sum - lambda * edge.steps_sum) / edge.visits as f32
                };
                let u_expl = c_sqrt_n * edge.prior / (1.0 + edge.visits as f32);
                let score = q + u_expl;
                if score > best_score {
                    best_score = score;
                    best_edge_abs = e_start + ei;
                }
            }

            arena.path.push((cur_idx, best_edge_abs));
            let action = arena.edges[best_edge_abs].action;

            let Some(next_state) = sample_next_state(&cur_state, spec, action, &mut rng) else {
                break (0.0, 0.0);
            };
            if next_state.is_terminal(spec) {
                let u = unified_terminal_reward(&next_state, spec, quality_tiers, weights);
                let r = if cfg.completion_floor > 0.0 && next_state.is_completed(spec) {
                    (cfg.completion_floor + (1.0 - cfg.completion_floor) * u).min(1.0)
                } else {
                    u
                };
                break (r, 0.0);
            }

            let mut child_slot = arena.edges[best_edge_abs].first_child;
            let mut existing = None;
            while child_slot != NO_CHILD {
                let slot = &arena.children[child_slot as usize];
                if slot.state == next_state {
                    existing = Some(slot.node_idx as usize);
                    break;
                }
                child_slot = slot.next_sibling;
            }

            if let Some(child_idx) = existing {
                cur_idx = child_idx;
            } else {
                let (child_idx, child_u, child_steps) = expand_node_v5(
                    next_state,
                    spec,
                    &feat_ctx,
                    evaluator,
                    cfg.max_actions_per_node,
                    1.0,
                    arena,
                );
                let new_slot = arena.children.len() as u32;
                let prev_head = arena.edges[best_edge_abs].first_child;
                arena.children.push(ChildSlot {
                    state: next_state,
                    node_idx: child_idx as u32,
                    next_sibling: prev_head,
                });
                arena.edges[best_edge_abs].first_child = new_slot;
                arena.nodes[child_idx].visits = 1;
                arena.nodes[child_idx].u_sum = child_u;
                arena.nodes[child_idx].steps_sum = child_steps;
                break (child_u, child_steps);
            }
        };

        // Dual-track unbiased backpropagation: U_raw propagates UNDISCOUNTED, steps += delta(a)
        let backed_u = leaf_u;
        let mut backed_steps = leaf_steps;
        for &(node_idx, edge_abs_idx) in arena.path.iter().rev() {
            let edge = &mut arena.edges[edge_abs_idx];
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

    let mut action_stats: Vec<(ExpertAction, u32, f32)> = arena.edges
        [root_edge_start..root_edge_end]
        .iter()
        .map(|e| {
            let mean_q = if e.visits > 0 {
                (e.u_sum - lambda * e.steps_sum) / e.visits as f32
            } else {
                f32::NEG_INFINITY
            };
            (e.action, e.visits, mean_q)
        })
        .collect();
    action_stats.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| b.2.total_cmp(&a.2)));

    let best_action = action_stats[0].0;
    let root_node = &arena.nodes[root_idx];
    let rv = root_node.visits.max(1) as f32;
    let root_u = root_node.u_sum / rv;
    let root_steps = root_node.steps_sum / rv;
    let root_score = root_u - lambda * root_steps;

    Some(PuctResult {
        best_action,
        root_value: root_u,
        root_expected_steps: root_steps,
        root_score,
        root_nn_u_raw: root_nn_u,
        root_nn_steps,
        simulations: sims,
        elapsed_us: start.elapsed().as_micros() as u64,
        action_stats,
    })
}

/// Sample a standard `Gumbel(0, 1)` variate `-ln(-ln(u))` in pure safe Rust.
#[inline]
pub fn sample_gumbel(rng: &mut FastRng) -> f32 {
    let u = rng.next_f32().clamp(1e-7, 1.0 - 1e-7);
    -(-u.ln()).ln()
}

pub use craft_rl::solver::{
    GumbelInteriorSelection, compute_completed_q_and_policy, compute_sequential_halving_schedule,
    min_sims_for_sequential_halving,
};

/// Configuration for Gumbel AlphaZero + Sequential Halving search (`EXPV v5` dual-track unbiased).
#[derive(Debug, Clone)]
pub struct GumbelConfig {
    /// Optional fixed simulation budget (e.g. `Some(16)`, `Some(64)`, `Some(128)`).
    pub max_sims: Option<u32>,
    /// Optional wall-clock time budget in milliseconds (e.g. `Some(50)`).
    pub budget_ms: Option<u64>,
    /// Maximum number of root candidate actions considered in Sequential Halving (`m`, e.g. `8` or `16`).
    pub max_considered_actions: usize,
    /// Whether to add `Gumbel(0, 1)` noise at the root (`true` for self-play; `false` for deterministic Top-m SH inference).
    pub use_gumbel_noise: bool,
    /// Multiplier for root Gumbel noise when `use_gumbel_noise` is `true` (standard = `1.0`).
    pub gumbel_scale: f32,
    /// Visit offset `c_visit` in `sigma(q) = (c_visit + max_b N(b)) * c_scale * q` (default `50.0`).
    pub c_visit: f32,
    /// Value scale `c_scale` in `sigma(q) = (c_visit + max_b N(b)) * c_scale * q` (default `0.1`).
    pub c_scale: f32,
    /// Optional min-max normalization of `completedQ` to `[0, 1]` before `sigma` (default `false`).
    pub rescale_q: bool,
    /// Interior (non-root) node action selection strategy.
    pub interior_selection: GumbelInteriorSelection,
    /// PUCT exploration constant `c_puct` (used when `interior_selection == DualPuct`).
    pub c_puct: f32,
    /// FPU reduction (used when `interior_selection == DualPuct`).
    pub fpu_reduction: f32,
    /// Keep top-K legal actions by prior at non-root nodes (`12` or `16`).
    pub max_actions_per_node: usize,
    /// Maximum simulation depth.
    pub max_depth: usize,
    /// Whether to allow exact deterministic kill-zone shortcut before tree search.
    pub use_kill_zone: bool,
    /// Optional remaining-step horizon cap (used in self-play training).
    pub horizon_limit: Option<usize>,
    /// Optional tiny completion tiebreaker floor (used in self-play on hard-threshold tasks).
    pub completion_floor: f32,
}

impl Default for GumbelConfig {
    fn default() -> Self {
        Self {
            max_sims: Some(64),
            budget_ms: None,
            max_considered_actions: 8,
            use_gumbel_noise: false,
            gumbel_scale: 1.0,
            c_visit: 50.0,
            c_scale: 0.1,
            rescale_q: false,
            interior_selection: GumbelInteriorSelection::CompletedQVisitMatch,
            c_puct: 1.35,
            fpu_reduction: 0.08,
            max_actions_per_node: 12,
            max_depth: 48,
            use_kill_zone: false,
            horizon_limit: None,
            completion_floor: 0.0,
        }
    }
}

impl GumbelConfig {
    /// Deterministic Sequential Halving inference with fixed simulation budget (`g(a) = 0`).
    pub fn v5_infer_with_sims(sims: u32, m: usize, c_scale: f32) -> Self {
        Self {
            max_sims: Some(sims),
            budget_ms: None,
            max_considered_actions: m,
            use_gumbel_noise: false,
            gumbel_scale: 1.0,
            c_visit: 50.0,
            c_scale,
            ..Self::default()
        }
    }

    /// Deterministic Sequential Halving inference with wall-clock millisecond budget (`g(a) = 0`).
    pub fn v5_infer_with_budget_ms(ms: u64, m: usize, c_scale: f32) -> Self {
        Self {
            max_sims: None,
            budget_ms: Some(ms),
            max_considered_actions: m,
            use_gumbel_noise: false,
            gumbel_scale: 1.0,
            c_visit: 50.0,
            c_scale,
            ..Self::default()
        }
    }

    /// Gumbel AlphaZero self-play config with root `Gumbel(0, 1)` exploration and Completed-Q target.
    pub fn v5_self_play(sims: u32, m: usize, c_scale: f32) -> Self {
        Self {
            max_sims: Some(sims),
            budget_ms: None,
            max_considered_actions: m,
            use_gumbel_noise: true,
            gumbel_scale: 1.0,
            c_visit: 50.0,
            c_scale,
            rescale_q: false,
            interior_selection: GumbelInteriorSelection::CompletedQVisitMatch,
            c_puct: 1.35,
            fpu_reduction: 0.08,
            max_actions_per_node: 12,
            max_depth: 44,
            use_kill_zone: false,
            horizon_limit: None,
            completion_floor: 0.0,
        }
    }
}

/// Output of a Gumbel AlphaZero + Sequential Halving search (`gumbel_puct_search_v5`).
#[derive(Debug, Clone)]
pub struct GumbelSearchResult {
    /// Standard search telemetry (`best_action`, root value/steps, sims, elapsed_us, action_stats).
    pub puct: PuctResult,
    /// Deterministic argmax of `improved_policy` (without Gumbel noise): `argmax_a [log_prob(a) + sigma(completedQ(a))]`.
    pub best_action_noiseless: ExpertAction,
    /// Strictly improved policy target `pi_improved(a) = softmax(logits(a) + sigma(completedQ(a)))`
    /// over all legal root actions (computed WITHOUT Gumbel noise per Danihelka et al., ICLR 2022).
    pub improved_policy: [f32; NUM_ACTIONS],
    /// Root mixed value `v_mix` used to complete unvisited actions' Q-values.
    pub root_v_mix: f32,
    /// Number of Sequential Halving phases executed.
    pub phases_run: usize,
    /// Number of root candidate actions `m` considered in Phase 0.
    pub considered_actions: usize,
}

/// Run a single Chance-Node simulation starting from a forced root edge `forced_root_edge_abs`
/// and backpropagate strictly undiscounted `(U_raw, steps)` along the traversed path.
#[allow(clippy::too_many_arguments)]
fn run_gumbel_simulation_from_root_edge(
    arena: &mut DualPuctArena,
    root_idx: usize,
    forced_root_edge_abs: usize,
    spec: &ExpertRecipeSpec,
    quality_tiers: [u32; 3],
    weights: UtilityWeights,
    lambda: f32,
    feat_ctx: &StaticFeatureContextV5,
    evaluator: &MlpPolicyValue,
    cfg: &GumbelConfig,
    rng: &mut FastRng,
) {
    arena.path.clear();
    let mut cur_idx = root_idx;
    let mut forced_edge = Some(forced_root_edge_abs);

    // Stack-only scratch buffers for interior Completed-Q selection (zero heap allocation).
    let mut int_log_probs = [0.0f32; NUM_ACTIONS];
    let mut int_priors = [0.0f32; NUM_ACTIONS];
    let mut int_visits = [0u32; NUM_ACTIONS];
    let mut int_q_vals = [0.0f32; NUM_ACTIONS];
    let mut int_completed_q = [0.0f32; NUM_ACTIONS];
    let mut int_sigma = [0.0f32; NUM_ACTIONS];
    let mut int_pi = [0.0f32; NUM_ACTIONS];

    let (leaf_u, leaf_steps) = loop {
        if let Some(h_lim) = cfg.horizon_limit
            && arena.path.len() >= h_lim
        {
            break (0.0, 0.0);
        }
        if arena.path.len() >= cfg.max_depth {
            let n = &arena.nodes[cur_idx];
            break (n.nn_u, n.nn_steps);
        }
        let cur_state = arena.nodes[cur_idx].state;
        if cur_state.is_terminal(spec) {
            let u = unified_terminal_reward(&cur_state, spec, quality_tiers, weights);
            let r = if cfg.completion_floor > 0.0 && cur_state.is_completed(spec) {
                (cfg.completion_floor + (1.0 - cfg.completion_floor) * u).min(1.0)
            } else {
                u
            };
            break (r, 0.0);
        }

        let best_edge_abs = if let Some(forced) = forced_edge.take() {
            forced
        } else {
            let e_start = arena.nodes[cur_idx].edge_start as usize;
            let e_len = usize::from(arena.nodes[cur_idx].edge_len);
            if e_len == 0 {
                break (0.0, 0.0);
            }
            match cfg.interior_selection {
                GumbelInteriorSelection::CompletedQVisitMatch => {
                    let cur_node = &arena.nodes[cur_idx];
                    let v_pi = cur_node.nn_u - lambda * cur_node.nn_steps;
                    let mut sum_visits = 0u32;
                    for (ei, edge) in arena.edges[e_start..e_start + e_len].iter().enumerate() {
                        int_log_probs[ei] = edge.log_prob;
                        int_priors[ei] = edge.prior;
                        int_visits[ei] = edge.visits;
                        sum_visits = sum_visits.saturating_add(edge.visits);
                        int_q_vals[ei] = if edge.visits > 0 {
                            (edge.u_sum - lambda * edge.steps_sum) / edge.visits as f32
                        } else {
                            0.0
                        };
                    }
                    compute_completed_q_and_policy(
                        &int_log_probs[..e_len],
                        &int_priors[..e_len],
                        &int_visits[..e_len],
                        &int_q_vals[..e_len],
                        v_pi,
                        cfg.c_visit,
                        cfg.c_scale,
                        cfg.rescale_q,
                        &mut int_completed_q[..e_len],
                        &mut int_sigma[..e_len],
                        &mut int_pi[..e_len],
                    );
                    let denom = 1.0 + sum_visits as f32;
                    let mut best_abs = e_start;
                    let mut best_gap = f32::NEG_INFINITY;
                    for ei in 0..e_len {
                        let gap = int_pi[ei] - (int_visits[ei] as f32) / denom;
                        if gap > best_gap {
                            best_gap = gap;
                            best_abs = e_start + ei;
                        }
                    }
                    best_abs
                }
                GumbelInteriorSelection::DualPuct => {
                    let cur_node = &arena.nodes[cur_idx];
                    let parent_visits = cur_node.visits.max(1);
                    let parent_score =
                        (cur_node.u_sum - lambda * cur_node.steps_sum) / parent_visits as f32;
                    let fpu_q = parent_score - cfg.fpu_reduction;
                    let c_sqrt_n = cfg.c_puct * (parent_visits as f32).sqrt();

                    let mut best_abs = e_start;
                    let mut best_score = f32::NEG_INFINITY;
                    for (ei, edge) in arena.edges[e_start..e_start + e_len].iter().enumerate() {
                        let q = if edge.visits == 0 {
                            fpu_q
                        } else {
                            (edge.u_sum - lambda * edge.steps_sum) / edge.visits as f32
                        };
                        let u_expl = c_sqrt_n * edge.prior / (1.0 + edge.visits as f32);
                        let score = q + u_expl;
                        if score > best_score {
                            best_score = score;
                            best_abs = e_start + ei;
                        }
                    }
                    best_abs
                }
            }
        };

        arena.path.push((cur_idx, best_edge_abs));
        let action = arena.edges[best_edge_abs].action;

        let Some(next_state) = sample_next_state(&cur_state, spec, action, rng) else {
            break (0.0, 0.0);
        };
        if next_state.is_terminal(spec) {
            let u = unified_terminal_reward(&next_state, spec, quality_tiers, weights);
            let r = if cfg.completion_floor > 0.0 && next_state.is_completed(spec) {
                (cfg.completion_floor + (1.0 - cfg.completion_floor) * u).min(1.0)
            } else {
                u
            };
            break (r, 0.0);
        }

        let mut child_slot = arena.edges[best_edge_abs].first_child;
        let mut existing = None;
        while child_slot != NO_CHILD {
            let slot = &arena.children[child_slot as usize];
            if slot.state == next_state {
                existing = Some(slot.node_idx as usize);
                break;
            }
            child_slot = slot.next_sibling;
        }

        if let Some(child_idx) = existing {
            cur_idx = child_idx;
        } else {
            let (child_idx, child_u, child_steps) = expand_node_v5(
                next_state,
                spec,
                feat_ctx,
                evaluator,
                cfg.max_actions_per_node,
                1.0,
                arena,
            );
            let new_slot = arena.children.len() as u32;
            let prev_head = arena.edges[best_edge_abs].first_child;
            arena.children.push(ChildSlot {
                state: next_state,
                node_idx: child_idx as u32,
                next_sibling: prev_head,
            });
            arena.edges[best_edge_abs].first_child = new_slot;
            arena.nodes[child_idx].visits = 1;
            arena.nodes[child_idx].u_sum = child_u;
            arena.nodes[child_idx].steps_sum = child_steps;
            break (child_u, child_steps);
        }
    };

    // Dual-track strictly undiscounted backpropagation (`gamma = 1.0`, additive `delta(a)` steps)
    let backed_u = leaf_u;
    let mut backed_steps = leaf_steps;
    for &(node_idx, edge_abs_idx) in arena.path.iter().rev() {
        let edge = &mut arena.edges[edge_abs_idx];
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
}

/// Gumbel AlphaZero + Sequential Halving search for `EXPV v5` (64d / 35a / 4 value heads)
/// built on the zero-heap-allocation flat `DualPuctArena` with full Chance-Node support.
#[allow(clippy::too_many_arguments)]
pub fn gumbel_puct_search_v5(
    root_state: &ExpertState,
    spec: &ExpertRecipeSpec,
    quality_tiers: [u32; 3],
    weights: UtilityWeights,
    step_cost_u: f32,
    evaluator: &MlpPolicyValue,
    cfg: &GumbelConfig,
    seed: u64,
) -> Option<GumbelSearchResult> {
    DUAL_PUCT_ARENA.with(|cell| {
        if let Ok(mut arena) = cell.try_borrow_mut() {
            gumbel_puct_search_v5_with_arena(
                &mut arena,
                root_state,
                spec,
                quality_tiers,
                weights,
                step_cost_u,
                evaluator,
                cfg,
                seed,
            )
        } else {
            let mut local = DualPuctArena::new();
            gumbel_puct_search_v5_with_arena(
                &mut local,
                root_state,
                spec,
                quality_tiers,
                weights,
                step_cost_u,
                evaluator,
                cfg,
                seed,
            )
        }
    })
}

#[allow(clippy::too_many_arguments)]
fn gumbel_puct_search_v5_with_arena(
    arena: &mut DualPuctArena,
    root_state: &ExpertState,
    spec: &ExpertRecipeSpec,
    quality_tiers: [u32; 3],
    weights: UtilityWeights,
    step_cost_u: f32,
    evaluator: &MlpPolicyValue,
    cfg: &GumbelConfig,
    seed: u64,
) -> Option<GumbelSearchResult> {
    let start = Instant::now();
    if root_state.is_terminal(spec) {
        return None;
    }

    let u_cond = step_cost_u.clamp(0.0, 1.0);
    let lambda = lambda_from_u(u_cond);
    let feat_ctx = StaticFeatureContextV5::new(spec, quality_tiers, weights, u_cond);

    let (root_legal, root_legal_len, _) =
        legal_actions_stack(root_state, spec, evaluator.model.num_actions);
    if root_legal_len == 0 {
        return None;
    }
    if root_legal_len == 1 {
        let feat = feat_ctx.encode(root_state);
        let (_, vals) = evaluator.model.forward_infer(&feat);
        let nn_u = vals[0].clamp(0.0, 1.0);
        let nn_steps = if evaluator.model.has_expected_steps_head() {
            vals[3].clamp(0.0, 1.0) * EXPECTED_STEPS_SCALE
        } else {
            0.0
        };
        let score = nn_u - lambda * nn_steps;
        let mut improved_policy = [0.0f32; NUM_ACTIONS];
        improved_policy[action_index(root_legal[0])] = 1.0;
        return Some(GumbelSearchResult {
            puct: PuctResult {
                best_action: root_legal[0],
                root_value: nn_u,
                root_expected_steps: nn_steps,
                root_score: score,
                root_nn_u_raw: nn_u,
                root_nn_steps: nn_steps,
                simulations: 0,
                elapsed_us: start.elapsed().as_micros() as u64,
                action_stats: vec![(root_legal[0], 1, score)],
            },
            best_action_noiseless: root_legal[0],
            improved_policy,
            root_v_mix: score,
            phases_run: 0,
            considered_actions: 1,
        });
    }

    if cfg.use_kill_zone {
        let mut kz_spec = spec.clone();
        kz_spec.max_quality = weights.effective_max_quality_goal(spec, quality_tiers);
        if let Some((kill_act, kz_steps)) = detect_deterministic_kill_zone(root_state, &kz_spec) {
            let rem_steps = kz_steps.max(1) as f32;
            let score = 1.0 - lambda * rem_steps;
            let mut improved_policy = [0.0f32; NUM_ACTIONS];
            improved_policy[action_index(kill_act)] = 1.0;
            return Some(GumbelSearchResult {
                puct: PuctResult {
                    best_action: kill_act,
                    root_value: 1.0,
                    root_expected_steps: rem_steps,
                    root_score: score,
                    root_nn_u_raw: 1.0,
                    root_nn_steps: rem_steps,
                    simulations: 0,
                    elapsed_us: start.elapsed().as_micros() as u64,
                    action_stats: vec![(kill_act, 1, score)],
                },
                best_action_noiseless: kill_act,
                improved_policy,
                root_v_mix: score,
                phases_run: 0,
                considered_actions: 1,
            });
        }
    }

    let mut rng = FastRng::new(seed);
    let init_cap = cfg.max_sims.unwrap_or(2048).min(8192) as usize + 64;
    arena.reset(init_cap, cfg.max_depth);

    // Expand root with ALL legal actions (`NUM_ACTIONS`) so Gumbel-Top-k and Completed-Q cover
    // the entire legal action space without prior truncation bias.
    let (root_idx, root_nn_u, root_nn_steps) = expand_node_v5(
        *root_state,
        spec,
        &feat_ctx,
        evaluator,
        NUM_ACTIONS,
        1.0,
        arena,
    );
    arena.nodes[root_idx].visits = 1;
    arena.nodes[root_idx].u_sum = root_nn_u;
    arena.nodes[root_idx].steps_sum = root_nn_steps;

    let root_edge_start = arena.nodes[root_idx].edge_start as usize;
    let num_root_edges = usize::from(arena.nodes[root_idx].edge_len);
    let root_v_pi = root_nn_u - lambda * root_nn_steps;

    // Sample Gumbel(0, 1) noise (or 0.0 for deterministic inference Sequential Halving)
    let mut gumbel_noise = [0.0f32; NUM_ACTIONS];
    let mut root_log_probs = [0.0f32; NUM_ACTIONS];
    let mut root_priors = [0.0f32; NUM_ACTIONS];
    let mut active = [0usize; NUM_ACTIONS];
    for i in 0..num_root_edges {
        let edge = &arena.edges[root_edge_start + i];
        root_log_probs[i] = edge.log_prob;
        root_priors[i] = edge.prior;
        gumbel_noise[i] = if cfg.use_gumbel_noise {
            cfg.gumbel_scale * sample_gumbel(&mut rng)
        } else {
            0.0
        };
        active[i] = i;
    }

    // Initial Gumbel-Top-k ranking by `g(a) + log_prob(a)`
    active[..num_root_edges].sort_by(|&a, &b| {
        let sa = gumbel_noise[a] + root_log_probs[a];
        let sb = gumbel_noise[b] + root_log_probs[b];
        sb.total_cmp(&sa)
    });

    // Helper closure-style buffers for Completed-Q scoring at phase boundaries
    let mut root_visits = [0u32; NUM_ACTIONS];
    let mut root_q_vals = [0.0f32; NUM_ACTIONS];
    let mut root_completed_q = [0.0f32; NUM_ACTIONS];
    let mut root_sigma = [0.0f32; NUM_ACTIONS];
    let mut root_improved = [0.0f32; NUM_ACTIONS];

    let rank_active_by_completed_q = |arena: &DualPuctArena,
                                      active_slice: &mut [usize],
                                      root_visits: &mut [u32; NUM_ACTIONS],
                                      root_q_vals: &mut [f32; NUM_ACTIONS],
                                      root_completed_q: &mut [f32; NUM_ACTIONS],
                                      root_sigma: &mut [f32; NUM_ACTIONS],
                                      root_improved: &mut [f32; NUM_ACTIONS]|
     -> f32 {
        for i in 0..num_root_edges {
            let e = &arena.edges[root_edge_start + i];
            root_visits[i] = e.visits;
            root_q_vals[i] = if e.visits > 0 {
                (e.u_sum - lambda * e.steps_sum) / e.visits as f32
            } else {
                0.0
            };
        }
        let v_mix = compute_completed_q_and_policy(
            &root_log_probs[..num_root_edges],
            &root_priors[..num_root_edges],
            &root_visits[..num_root_edges],
            &root_q_vals[..num_root_edges],
            root_v_pi,
            cfg.c_visit,
            cfg.c_scale,
            cfg.rescale_q,
            &mut root_completed_q[..num_root_edges],
            &mut root_sigma[..num_root_edges],
            &mut root_improved[..num_root_edges],
        );
        active_slice.sort_by(|&a, &b| {
            let sa = gumbel_noise[a] + root_log_probs[a] + root_sigma[a];
            let sb = gumbel_noise[b] + root_log_probs[b] + root_sigma[b];
            sb.total_cmp(&sa)
        });
        v_mix
    };

    let deadline = cfg.budget_ms.map(|ms| start + Duration::from_millis(ms));
    let mut sims = 0u32;
    let mut phases_run = 0usize;
    let mut considered_actions = 1usize;
    let mut final_active_k = 1usize;

    if let Some(total_sims) = cfg.max_sims {
        let schedule = compute_sequential_halving_schedule(
            num_root_edges,
            cfg.max_considered_actions,
            total_sims,
        );
        if let Some(&(m0, _)) = schedule.first() {
            considered_actions = m0;
            final_active_k = m0;
        }
        'sim_phases: for &(active_k, phase_sims) in &schedule {
            final_active_k = active_k;
            phases_run += 1;
            for s in 0..phase_sims {
                if let Some(dl) = deadline
                    && sims >= 16
                    && sims.is_multiple_of(16)
                    && Instant::now() >= dl
                {
                    break 'sim_phases;
                }
                if arena.nodes.len() >= 30_000 {
                    break 'sim_phases;
                }
                let local_edge_idx = active[(s as usize) % active_k];
                run_gumbel_simulation_from_root_edge(
                    arena,
                    root_idx,
                    root_edge_start + local_edge_idx,
                    spec,
                    quality_tiers,
                    weights,
                    lambda,
                    &feat_ctx,
                    evaluator,
                    cfg,
                    &mut rng,
                );
                sims += 1;
            }
            rank_active_by_completed_q(
                arena,
                &mut active[..active_k],
                &mut root_visits,
                &mut root_q_vals,
                &mut root_completed_q,
                &mut root_sigma,
                &mut root_improved,
            );
        }
    } else if let Some(dl) = deadline {
        // Time-budget Sequential Halving: divide remaining wall-clock budget evenly across
        // ceil(log2(m)) halving phases, executing balanced round-robin sweeps inside each phase.
        let m = num_root_edges.min(cfg.max_considered_actions.max(1));
        considered_actions = m;
        let mut ks = [0usize; 8];
        let mut num_phases = 0usize;
        if m <= 1 {
            ks[0] = 1;
            num_phases = 1;
        } else {
            let mut k = m;
            while k > 1 {
                ks[num_phases] = k;
                num_phases += 1;
                k = if k == 2 { 1 } else { k.div_ceil(2) };
            }
        }
        'time_phases: for (p_idx, &active_k) in ks[..num_phases].iter().enumerate() {
            final_active_k = active_k;
            phases_run += 1;
            let rem_phases = (num_phases - p_idx) as u32;
            let now = Instant::now();
            let rem_dur = dl.saturating_duration_since(now);
            let phase_dl = if rem_phases <= 1 {
                dl
            } else {
                now + rem_dur / rem_phases
            };

            let mut sweep_count = 0u32;
            loop {
                for &local_edge_idx in &active[..active_k] {
                    if arena.nodes.len() >= 30_000 {
                        break 'time_phases;
                    }
                    run_gumbel_simulation_from_root_edge(
                        arena,
                        root_idx,
                        root_edge_start + local_edge_idx,
                        spec,
                        quality_tiers,
                        weights,
                        lambda,
                        &feat_ctx,
                        evaluator,
                        cfg,
                        &mut rng,
                    );
                    sims += 1;
                }
                sweep_count += 1;
                if sweep_count >= 1 && Instant::now() >= phase_dl {
                    break;
                }
            }
            rank_active_by_completed_q(
                arena,
                &mut active[..active_k],
                &mut root_visits,
                &mut root_q_vals,
                &mut root_completed_q,
                &mut root_sigma,
                &mut root_improved,
            );
            if Instant::now() >= dl {
                break;
            }
        }
    }

    // Final Completed-Q evaluation over ALL legal root actions (also re-ranks final_active_k cleanly)
    let root_v_mix = rank_active_by_completed_q(
        arena,
        &mut active[..final_active_k.min(num_root_edges).max(1)],
        &mut root_visits,
        &mut root_q_vals,
        &mut root_completed_q,
        &mut root_sigma,
        &mut root_improved,
    );

    let best_local_idx = active[0];
    let best_action = arena.edges[root_edge_start + best_local_idx].action;

    let mut improved_policy = [0.0f32; NUM_ACTIONS];
    let mut best_noiseless_idx = 0usize;
    let mut best_noiseless_score = f32::NEG_INFINITY;
    for i in 0..num_root_edges {
        let act = arena.edges[root_edge_start + i].action;
        improved_policy[action_index(act)] = root_improved[i];
        let s = root_log_probs[i] + root_sigma[i];
        if s > best_noiseless_score {
            best_noiseless_score = s;
            best_noiseless_idx = i;
        }
    }
    let best_action_noiseless = arena.edges[root_edge_start + best_noiseless_idx].action;

    let mut action_stats: Vec<(ExpertAction, u32, f32)> = arena.edges
        [root_edge_start..root_edge_start + num_root_edges]
        .iter()
        .map(|e| {
            let mean_q = if e.visits > 0 {
                (e.u_sum - lambda * e.steps_sum) / e.visits as f32
            } else {
                f32::NEG_INFINITY
            };
            (e.action, e.visits, mean_q)
        })
        .collect();
    action_stats.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| b.2.total_cmp(&a.2)));

    let root_node = &arena.nodes[root_idx];
    let rv = root_node.visits.max(1) as f32;
    let root_u = root_node.u_sum / rv;
    let root_steps = root_node.steps_sum / rv;
    let root_score = root_u - lambda * root_steps;

    Some(GumbelSearchResult {
        puct: PuctResult {
            best_action,
            root_value: root_u,
            root_expected_steps: root_steps,
            root_score,
            root_nn_u_raw: root_nn_u,
            root_nn_steps,
            simulations: sims,
            elapsed_us: start.elapsed().as_micros() as u64,
            action_stats,
        },
        best_action_noiseless,
        improved_policy,
        root_v_mix,
        phases_run,
        considered_actions,
    })
}

fn expand_node(
    state: ExpertState,
    spec: &ExpertRecipeSpec,
    quality_tiers: [u32; 3],
    evaluator: &MlpPolicyValue,
    max_actions: usize,
    prior_temp: f32,
    nodes: &mut Vec<DecisionNode>,
) -> (usize, f32) {
    let mut legal = ExpertSim::legal_actions(&state, spec);
    if evaluator.model.num_actions < NUM_ACTIONS
        && legal
            .iter()
            .any(|&a| action_index(a) < evaluator.model.num_actions)
    {
        legal.retain(|&a| action_index(a) < evaluator.model.num_actions);
    }
    if legal.is_empty() {
        let idx = nodes.len();
        nodes.push(DecisionNode {
            state,
            visits: 0,
            value_sum: 0.0,
            nn_value: 0.0,
            edges: Vec::new(),
        });
        return (idx, 0.0);
    }

    let features = encode_features_with_tiers(&state, spec, quality_tiers);
    let mask = mask_from_slice(&legal);
    let (mut logits, values) = evaluator.model.forward_infer(&features);
    if (prior_temp - 1.0).abs() > 1e-4 && prior_temp > 0.05 {
        let inv_t = 1.0 / prior_temp;
        for l in &mut logits {
            *l *= inv_t;
        }
    }
    let (probs, _) = masked_log_softmax(&logits, &mask);
    let nn_value = values[0].clamp(0.0, 1.0);

    let mut edges: Vec<ActionEdge> = legal
        .iter()
        .map(|&act| ActionEdge {
            action: act,
            prior: probs[action_index(act)],
            visits: 0,
            value_sum: 0.0,
            children: Vec::new(),
        })
        .collect();

    if edges.len() > max_actions {
        edges.sort_by(|a, b| b.prior.total_cmp(&a.prior));
        edges.truncate(max_actions);
        let sum_p: f32 = edges.iter().map(|e| e.prior).sum();
        if sum_p > 1e-6 {
            for e in &mut edges {
                e.prior /= sum_p;
            }
        }
    }

    let idx = nodes.len();
    nodes.push(DecisionNode {
        state,
        visits: 0,
        value_sum: 0.0,
        nn_value,
        edges,
    });
    (idx, nn_value)
}

/// Run single-threaded pure neural Chance-Node PUCT from `root_state` (single-target recipe).
pub fn puct_search(
    root_state: &ExpertState,
    spec: &ExpertRecipeSpec,
    evaluator: &MlpPolicyValue,
    cfg: &PuctConfig,
    seed: u64,
) -> Option<PuctResult> {
    let qt = effective_target_quality(spec);
    puct_search_with_tiers(root_state, spec, [qt, qt, qt], evaluator, cfg, seed)
}

/// Run single-threaded pure neural Chance-Node PUCT from `root_state` with explicit 3-tier
/// quality thresholds `(Q_1, Q_2, Q_3)`.
/// Leaf nodes are evaluated strictly by `MlpPolicyValue` (`V_theta(s)` + `pi_theta(a|s)`),
/// with exact stochastic chance transitions from `ExpertSim` and optional Bellman `gamma`.
pub fn puct_search_with_tiers(
    root_state: &ExpertState,
    spec: &ExpertRecipeSpec,
    quality_tiers: [u32; 3],
    evaluator: &MlpPolicyValue,
    cfg: &PuctConfig,
    seed: u64,
) -> Option<PuctResult> {
    let start = Instant::now();
    if root_state.is_terminal(spec) {
        return None;
    }

    let legal = ExpertSim::legal_actions(root_state, spec);
    if legal.is_empty() {
        return None;
    }
    if legal.len() == 1 {
        return Some(PuctResult {
            best_action: legal[0],
            root_value: 0.5,
            root_expected_steps: 0.0,
            root_score: 0.5,
            root_nn_u_raw: 0.5,
            root_nn_steps: 0.0,
            simulations: 0,
            elapsed_us: start.elapsed().as_micros() as u64,
            action_stats: vec![(legal[0], 1, 0.5)],
        });
    }

    if cfg.use_kill_zone
        && let Some((kill_act, _)) = detect_deterministic_kill_zone(root_state, spec)
    {
        return Some(PuctResult {
            best_action: kill_act,
            root_value: 1.0,
            root_expected_steps: 0.0,
            root_score: 1.0,
            root_nn_u_raw: 1.0,
            root_nn_steps: 0.0,
            simulations: 0,
            elapsed_us: start.elapsed().as_micros() as u64,
            action_stats: vec![(kill_act, 1, 1.0)],
        });
    }

    let mut rng = FastRng::new(seed);
    let init_cap = cfg.max_sims.unwrap_or(2048).min(8192) as usize + 64;
    let mut nodes: Vec<DecisionNode> = Vec::with_capacity(init_cap);
    let (root_idx, root_nn_val) = expand_node(
        *root_state,
        spec,
        quality_tiers,
        evaluator,
        cfg.max_actions_per_node,
        cfg.root_prior_temp,
        &mut nodes,
    );
    nodes[root_idx].visits = 1;
    nodes[root_idx].value_sum = root_nn_val;

    // Optional root prior uniform floor (prevents collapsed policy from starving 2nd-best check)
    let num_root_edges = nodes[root_idx].edges.len();
    if num_root_edges > 1 && cfg.root_prior_floor > 0.0 {
        let floor = cfg.root_prior_floor.clamp(0.0, 0.5);
        let unif = 1.0 / num_root_edges as f32;
        for edge in &mut nodes[root_idx].edges {
            edge.prior = (1.0 - floor) * edge.prior + floor * unif;
        }
    }

    // Optional root Dirichlet exploration noise (AlphaZero self-play)
    if num_root_edges > 1 && cfg.root_dirichlet_alpha > 0.0 && cfg.root_dirichlet_eps > 0.0 {
        let eps = cfg.root_dirichlet_eps.clamp(0.0, 0.75);
        let mut noise = vec![0.0f32; num_root_edges];
        let mut sum_n = 0.0f32;
        for x in &mut noise {
            let g = sample_gamma(cfg.root_dirichlet_alpha, &mut rng);
            *x = g;
            sum_n += g;
        }
        if sum_n > 1e-8 {
            for (edge, n) in nodes[root_idx].edges.iter_mut().zip(noise.iter()) {
                edge.prior = (1.0 - eps) * edge.prior + eps * (*n / sum_n);
            }
        }
    }

    let deadline = cfg.budget_ms.map(|ms| start + Duration::from_millis(ms));
    let max_sims = cfg.max_sims.unwrap_or(u32::MAX);
    let gamma = cfg.gamma.clamp(0.5, 1.0);

    let mut sims = 0u32;
    let mut path: Vec<(usize, usize)> = Vec::with_capacity(cfg.max_depth + 2);

    while sims < max_sims {
        if let Some(dl) = deadline
            && sims >= 16
            && sims.is_multiple_of(16)
            && Instant::now() >= dl
        {
            break;
        }
        if nodes.len() >= 30_000 {
            break;
        }

        path.clear();
        let mut cur_idx = root_idx;
        let leaf_value = loop {
            if let Some(h_lim) = cfg.horizon_limit
                && path.len() >= h_lim
            {
                break 0.0;
            }
            if path.len() >= cfg.max_depth {
                break nodes[cur_idx].nn_value;
            }
            let cur_state = nodes[cur_idx].state;
            if cur_state.is_terminal(spec) {
                break terminal_reward_with_tiers(&cur_state, spec, quality_tiers);
            }
            if nodes[cur_idx].edges.is_empty() {
                break 0.0;
            }

            let parent_visits = nodes[cur_idx].visits.max(1);
            let parent_mean = nodes[cur_idx].value_sum / parent_visits as f32;
            let fpu_q = (parent_mean - cfg.fpu_reduction).clamp(0.0, 1.0);
            let sqrt_n = (parent_visits as f32).sqrt();

            let mut best_ei = 0usize;
            let mut best_score = f32::NEG_INFINITY;
            for (ei, edge) in nodes[cur_idx].edges.iter().enumerate() {
                let q = if edge.visits == 0 {
                    fpu_q
                } else {
                    edge.value_sum / edge.visits as f32
                };
                let u = cfg.c_puct * edge.prior * sqrt_n / (1.0 + edge.visits as f32);
                let score = q + u;
                if score > best_score {
                    best_score = score;
                    best_ei = ei;
                }
            }

            path.push((cur_idx, best_ei));
            let action = nodes[cur_idx].edges[best_ei].action;

            let Some(next_state) = sample_next_state(&cur_state, spec, action, &mut rng) else {
                break 0.0;
            };
            if next_state.is_terminal(spec) {
                break terminal_reward_with_tiers(&next_state, spec, quality_tiers);
            }

            let existing = nodes[cur_idx].edges[best_ei]
                .children
                .iter()
                .find(|(st, _)| *st == next_state)
                .map(|(_, idx)| *idx);

            if let Some(child_idx) = existing {
                cur_idx = child_idx;
            } else {
                let (child_idx, child_val) = expand_node(
                    next_state,
                    spec,
                    quality_tiers,
                    evaluator,
                    cfg.max_actions_per_node,
                    1.0,
                    &mut nodes,
                );
                nodes[cur_idx].edges[best_ei]
                    .children
                    .push((next_state, child_idx));
                nodes[child_idx].visits = 1;
                nodes[child_idx].value_sum = child_val;
                break child_val;
            }
        };

        // Backpropagate value along visited decision-action path with Bellman discount `gamma`
        let mut backed_v = leaf_value;
        for &(node_idx, edge_idx) in path.iter().rev() {
            backed_v *= gamma;
            let edge = &mut nodes[node_idx].edges[edge_idx];
            edge.visits += 1;
            edge.value_sum += backed_v;
            if node_idx != root_idx {
                nodes[node_idx].visits += 1;
                nodes[node_idx].value_sum += backed_v;
            }
        }
        nodes[root_idx].visits += 1;
        nodes[root_idx].value_sum += backed_v;

        sims += 1;
    }

    let mut action_stats: Vec<(ExpertAction, u32, f32)> = nodes[root_idx]
        .edges
        .iter()
        .map(|e| {
            let mean_q = if e.visits > 0 {
                e.value_sum / e.visits as f32
            } else {
                0.0
            };
            (e.action, e.visits, mean_q)
        })
        .collect();
    action_stats.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| b.2.total_cmp(&a.2)));

    let best_action = action_stats[0].0;
    let root_value = nodes[root_idx].value_sum / nodes[root_idx].visits.max(1) as f32;

    Some(PuctResult {
        best_action,
        root_value,
        root_expected_steps: 0.0,
        root_score: root_value,
        root_nn_u_raw: root_nn_val,
        root_nn_steps: 0.0,
        simulations: sims,
        elapsed_us: start.elapsed().as_micros() as u64,
        action_stats,
    })
}
