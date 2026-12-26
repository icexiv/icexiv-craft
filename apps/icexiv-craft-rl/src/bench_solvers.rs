#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::env::{MAX_EPISODE_STEPS, sample_next_state};
use crate::eval::{build_full_840_suite, build_thread_pool};
use crate::features::{
    NUM_ACTIONS, compute_auto_speed_pref, encode_features_v5, ff14_hq_prob, legal_action_mask,
};
use crate::metrics::StepCostMode;
use crate::nn::{MlpPolicyValue, ResMlp};
use crate::puct::{GumbelConfig, PuctConfig, gumbel_puct_search_v5, puct_search_v5};
use crate::rng::FastRng;
use crate::sim::{
    CalibratedOrbModel, CraftCondition, ExpertAction, ExpertOnlineSolver, ExpertRecipeSpec,
    ExpertSim, ExpertSolverConfig, ExpertState, HeuristicEvaluator,
};
use crate::universal::{
    BENCH_CORE_EP_SEED, BENCH_SPLEND_EP_SEED, BENCH_STEADY_HAND_EP_SEED, BenchmarkTrack,
    UniversalTask, calibrate_suite_orb_model,
};

/// Single-step decision returned by any unified [`Solver`] implementation.
#[derive(Debug, Clone, Copy)]
pub struct SolverDecision {
    pub action: ExpertAction,
    pub elapsed_us: u64,
    pub iterations: u64,
}

/// Unified solver trait enabling fair apples-to-apples benchmarking across
/// Pure RL, RL+SH-Det, RL+PUCT, Craftimizer-style deterministic MCTS replanning,
/// Heuristic Expecti-MCTS, and Raphaël-style deterministic static macros.
pub trait Solver: Send + Sync {
    fn name(&self) -> &str;
    fn category(&self) -> &str;
    fn budget_label(&self) -> &str;

    /// Whether this solver is applicable to the given task (e.g. Raphaël static macros only apply to T1).
    fn supports_task(&self, _task: &UniversalTask) -> bool {
        true
    }

    /// Optional step-0 planning hook (e.g. deterministic static macro solvers solve once before crafting).
    fn prepare_episode(
        &self,
        _task: &UniversalTask,
        _seed: u64,
    ) -> Option<(Vec<ExpertAction>, u64, u64)> {
        None
    }

    /// Choose the next legal action for `(state, task)` at `step`.
    fn choose_action(
        &self,
        state: &ExpertState,
        task: &UniversalTask,
        step: usize,
        episode_plan: Option<&[ExpertAction]>,
        seed: u64,
    ) -> Option<SolverDecision>;
}

// ============================================================================
// 1. Pure RL Solver (EXPV v5)
// ============================================================================

pub struct PureRlSolver {
    name: String,
    model: ResMlp,
    mode: StepCostMode,
}

impl PureRlSolver {
    pub fn new(name: impl Into<String>, model: ResMlp, mode: StepCostMode) -> Self {
        Self {
            name: name.into(),
            model,
            mode,
        }
    }
}

impl Solver for PureRlSolver {
    fn name(&self) -> &str {
        &self.name
    }

    fn category(&self) -> &str {
        "Neural Policy (0-search)"
    }

    fn budget_label(&self) -> &str {
        "<10 us"
    }

    fn choose_action(
        &self,
        state: &ExpertState,
        task: &UniversalTask,
        _step: usize,
        _episode_plan: Option<&[ExpertAction]>,
        _seed: u64,
    ) -> Option<SolverDecision> {
        let t0 = Instant::now();
        let mask = legal_action_mask(state, &task.spec);
        if !mask.iter().any(|&b| b) {
            return None;
        }
        let active_u = match self.mode {
            StepCostMode::Fixed(u) => u.clamp(0.0, 1.0),
            StepCostMode::Auto => {
                let f0 = encode_features_v5(
                    state,
                    &task.spec,
                    task.quality_tiers,
                    task.utility_weights,
                    0.0,
                );
                let (_, v0) = self.model.forward_infer(&f0);
                compute_auto_speed_pref(v0[0])
            }
        };
        let f = encode_features_v5(
            state,
            &task.spec,
            task.quality_tiers,
            task.utility_weights,
            active_u,
        );
        let (logits, _) = self.model.forward_infer(&f);
        let mut best_i = 0usize;
        let mut best_l = f32::NEG_INFINITY;
        for i in 0..NUM_ACTIONS {
            if mask[i] && logits[i] > best_l {
                best_l = logits[i];
                best_i = i;
            }
        }
        Some(SolverDecision {
            action: ExpertAction::ALL[best_i],
            elapsed_us: t0.elapsed().as_micros() as u64,
            iterations: 1,
        })
    }
}

// ============================================================================
// 2. RL + SH-Det Solver (Gumbel / Time-Adaptive Sequential Halving + Calibrated HMM)
// ============================================================================

pub struct RlShDetSolver {
    name: String,
    budget_label: String,
    eval: MlpPolicyValue,
    mode: StepCostMode,
    cfg: GumbelConfig,
}

impl RlShDetSolver {
    pub fn new(
        name: impl Into<String>,
        model: ResMlp,
        mode: StepCostMode,
        budget_ms: u64,
        max_considered: usize,
    ) -> Self {
        Self {
            name: name.into(),
            budget_label: format!("{budget_ms}ms"),
            eval: MlpPolicyValue::new(model),
            mode,
            cfg: GumbelConfig::v5_infer_with_budget_ms(budget_ms, max_considered, 0.10),
        }
    }
}

impl Solver for RlShDetSolver {
    fn name(&self) -> &str {
        &self.name
    }

    fn category(&self) -> &str {
        "RL + SH-Det (Chance-Node HMM)"
    }

    fn budget_label(&self) -> &str {
        &self.budget_label
    }

    fn choose_action(
        &self,
        state: &ExpertState,
        task: &UniversalTask,
        _step: usize,
        _episode_plan: Option<&[ExpertAction]>,
        seed: u64,
    ) -> Option<SolverDecision> {
        let active_u = match self.mode {
            StepCostMode::Fixed(u) => u.clamp(0.0, 1.0),
            StepCostMode::Auto => {
                let f0 = encode_features_v5(
                    state,
                    &task.spec,
                    task.quality_tiers,
                    task.utility_weights,
                    0.0,
                );
                let (_, v0) = self.eval.model.forward_infer(&f0);
                compute_auto_speed_pref(v0[0])
            }
        };
        let gres = gumbel_puct_search_v5(
            state,
            &task.spec,
            task.quality_tiers,
            task.utility_weights,
            active_u,
            &self.eval,
            &self.cfg,
            seed,
        )?;
        Some(SolverDecision {
            action: gres.puct.best_action,
            elapsed_us: gres.puct.elapsed_us,
            iterations: u64::from(gres.puct.simulations),
        })
    }
}

// ============================================================================
// 3. RL + PUCT Solver (Standard Dual-Track Chance-Node PUCT + Calibrated HMM)
// ============================================================================

pub struct RlPuctSolver {
    name: String,
    budget_label: String,
    eval: MlpPolicyValue,
    mode: StepCostMode,
    cfg: PuctConfig,
}

impl RlPuctSolver {
    pub fn new(name: impl Into<String>, model: ResMlp, mode: StepCostMode, budget_ms: u64) -> Self {
        Self {
            name: name.into(),
            budget_label: format!("{budget_ms}ms"),
            eval: MlpPolicyValue::new(model),
            mode,
            cfg: PuctConfig::v5_with_budget_ms(budget_ms),
        }
    }
}

impl Solver for RlPuctSolver {
    fn name(&self) -> &str {
        &self.name
    }

    fn category(&self) -> &str {
        "RL + PUCT (Chance-Node HMM)"
    }

    fn budget_label(&self) -> &str {
        &self.budget_label
    }

    fn choose_action(
        &self,
        state: &ExpertState,
        task: &UniversalTask,
        _step: usize,
        _episode_plan: Option<&[ExpertAction]>,
        seed: u64,
    ) -> Option<SolverDecision> {
        let active_u = match self.mode {
            StepCostMode::Fixed(u) => u.clamp(0.0, 1.0),
            StepCostMode::Auto => {
                let f0 = encode_features_v5(
                    state,
                    &task.spec,
                    task.quality_tiers,
                    task.utility_weights,
                    0.0,
                );
                let (_, v0) = self.eval.model.forward_infer(&f0);
                compute_auto_speed_pref(v0[0])
            }
        };
        let res = puct_search_v5(
            state,
            &task.spec,
            task.quality_tiers,
            task.utility_weights,
            active_u,
            &self.eval,
            &self.cfg,
            seed,
        )?;
        Some(SolverDecision {
            action: res.best_action,
            elapsed_us: res.elapsed_us,
            iterations: u64::from(res.simulations),
        })
    }
}

// ============================================================================
// 4. Craftimizer-style Deterministic MCTS Replanner (Pure Safe Rust)
//    - `SimulatorNoRandom` white-orb (Normal) future assumption after root
//    - Max/Mean hybrid UCT (`(1 - w) * mean + w * max + c * sqrt(ln(N) / n)`)
//    - Heuristic action pruning (`craftimizer_pruned_actions`)
//    - Fast random rollout to terminal state + anytime best sequence tracking
//    - Replans fresh at every step upon observing the real orb condition
// ============================================================================

#[derive(Debug, Clone)]
struct CraftimizerNode {
    state: ExpertState,
    parent: Option<usize>,
    action_from_parent: Option<ExpertAction>,
    untried: Vec<ExpertAction>,
    children: Vec<usize>,
    visits: u32,
    score_sum: f32,
    max_score: f32,
}

pub struct CraftimizerMctsSolver {
    name: String,
    budget_label: String,
    budget_ms: u64,
    max_score_weight: f32,
    exploration_c: f32,
}

impl CraftimizerMctsSolver {
    pub fn new(budget_ms: u64) -> Self {
        Self {
            name: format!("Craftimizer MCTS ({budget_ms}ms)"),
            budget_label: format!("{budget_ms}ms"),
            budget_ms,
            max_score_weight: 0.25,
            exploration_c: 0.70,
        }
    }
}

/// Craftimizer-style heuristic action pruning: strips redundant buff refreshes,
/// zero-value finishers, quality actions after goal, and dominated spam while keeping
/// the search space focused and fair across both standard and expert crafts.
fn craftimizer_pruned_actions(
    state: &ExpertState,
    task: &UniversalTask,
    allow_risky_expert: bool,
) -> Vec<ExpertAction> {
    let spec = &task.spec;
    let legal = ExpertSim::legal_actions(state, spec);
    let goal_q = task.quality_goal();
    let q_done = state.quality >= goal_q;
    let rem_p = spec.max_progress.saturating_sub(state.progress);

    let mut out = Vec::with_capacity(legal.len());
    for &act in &legal {
        let keep = match act {
            // Skip opener-only or zero-value buffs when already active
            ExpertAction::Veneration => state.buffs.veneration <= 1,
            ExpertAction::Innovation => !q_done && state.buffs.innovation <= 1,
            ExpertAction::QuickInnovation => !q_done && state.buffs.innovation == 0,
            ExpertAction::GreatStrides => {
                !q_done && state.buffs.great_strides == 0 && state.buffs.inner_quiet >= 3
            }
            ExpertAction::WasteNot => state.buffs.waste_not == 0 && state.durability <= 40,
            ExpertAction::WasteNot2 => state.buffs.waste_not == 0 && state.cp >= 150,
            ExpertAction::Manipulation => state.buffs.manipulation <= 1 && state.cp >= 120,
            ExpertAction::MasterMend => {
                state.durability + 20 <= spec.max_durability && state.durability <= 35
            }
            ExpertAction::ImmaculateMend => {
                state.durability + 35 <= spec.max_durability && state.durability <= 30
            }
            ExpertAction::TricksOfTheTrade => state.cp + 10 <= spec.max_cp,
            ExpertAction::Observe => false, // Deterministic Normal-future MCTS gains nothing from Observe
            ExpertAction::CarefulObservation => false,
            ExpertAction::TrainedPerfection => state.durability <= 45 || !q_done,
            ExpertAction::StellarSteadyHand => state.steady_hand_left == 0 && allow_risky_expert,
            ExpertAction::ByregotsBlessing => !q_done && state.buffs.inner_quiet >= 4,
            ExpertAction::BasicTouch
            | ExpertAction::StandardTouch
            | ExpertAction::AdvancedTouch
            | ExpertAction::PrudentTouch
            | ExpertAction::PreparatoryTouch
            | ExpertAction::RefinedTouch
            | ExpertAction::TrainedFinesse
            | ExpertAction::PreciseTouch => !q_done,
            ExpertAction::HastyTouch | ExpertAction::DaringTouch => {
                !q_done
                    && (ExpertSim::success_rate(state, act) >= 100
                        || (allow_risky_expert && state.cp < 160))
            }
            ExpertAction::RapidSynthesis => {
                ExpertSim::success_rate(state, act) >= 100
                    || (allow_risky_expert
                        && (state.condition == CraftCondition::Centered
                            || state.steady_hand_left > 0
                            || rem_p >= spec.base_progress * 6))
            }
            ExpertAction::IntensiveSynthesis => true,
            _ => true,
        };
        if keep {
            out.push(act);
        }
    }
    if out.is_empty() { legal } else { out }
}

/// Deterministic `SimulatorNoRandom` step transition used inside Craftimizer MCTS:
/// - Applies the action on `state`'s actual condition (so step 0 exploits the real observed orb)
/// - Always transitions the next condition to `CraftCondition::Normal` (no future random orbs!)
/// - For `<100%` actions (only enabled on expert crafts), draws Bernoulli success so it cannot hallucinate 100% RapidSynthesis.
#[inline]
fn craftimizer_sim_step(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    action: ExpertAction,
    rng: &mut FastRng,
) -> Option<ExpertState> {
    let succ_rate = ExpertSim::success_rate(state, action);
    let succeeded = succ_rate >= 100 || (rng.next_f32() * 100.0) < f32::from(succ_rate);
    let next_cond = if !action.advances_step() {
        state.condition
    } else {
        CraftCondition::Normal
    };
    ExpertSim::apply_step(state, spec, action, succeeded, next_cond).map(|o| o.next_state)
}

#[inline]
fn craftimizer_terminal_score(state: &ExpertState, task: &UniversalTask, steps_used: usize) -> f32 {
    if state.is_completed(&task.spec) {
        let q_frac = (state.quality as f32 / task.quality_goal().max(1) as f32).clamp(0.0, 1.0);
        let u = task.terminal_utility(state);
        // Craftimizer-faithful smooth completion + quality score (prevents 0-quality rush exploit!)
        (0.15 + 0.65 * q_frac + 0.20 * u - 0.0006 * steps_used as f32).clamp(0.0, 1.0)
    } else {
        // Dense progress/quality shaping for incomplete rollouts
        let p_frac = (state.progress as f32 / task.spec.max_progress.max(1) as f32).clamp(0.0, 1.0);
        let q_frac = (state.quality as f32 / task.quality_goal().max(1) as f32).clamp(0.0, 1.0);
        0.10 * p_frac + 0.03 * q_frac
    }
}

/// Craftimizer-style domain-guided fast rollout (strictly `SimulatorNoRandom` Normal future orbs):
/// mixes 75% structured FFXIV crafting cadence (opener -> Manipulation/Veneration -> Innovation+Touch
/// combos -> GreatStrides+Byregot -> finish) with 25% random pruned exploration so Max/Mean UCT
/// discovers strong deterministic plans within its 50ms wall-clock budget.
fn craftimizer_rollout(
    start_state: &ExpertState,
    task: &UniversalTask,
    rng: &mut FastRng,
    allow_risky: bool,
    max_rollout_steps: usize,
    seq_buf: &mut Vec<ExpertAction>,
) -> f32 {
    let mut state = *start_state;
    let mut steps = 0usize;
    let goal_q = task.quality_goal();
    let spec = &task.spec;
    while !state.is_terminal(spec) && steps < max_rollout_steps {
        let cands = craftimizer_pruned_actions(&state, task, allow_risky);
        if cands.is_empty() {
            break;
        }
        let rem_p = spec.max_progress.saturating_sub(state.progress);
        let q_done = state.quality >= goal_q;

        let act = if rng.next_f32() < 0.25 {
            cands[rng.gen_usize(cands.len())]
        } else if q_done || (state.cp < 32 && rem_p <= spec.base_progress * 5) {
            // Finish progress
            let mut best_a = cands[0];
            let mut best_p = 0u32;
            for &a in &cands {
                if let Some(o) =
                    ExpertSim::apply_step(&state, spec, a, true, CraftCondition::Normal)
                    && o.progress_gain > best_p
                {
                    best_p = o.progress_gain;
                    best_a = a;
                }
            }
            best_a
        } else if state.step == 0 && cands.contains(&ExpertAction::MuscleMemory) {
            ExpertAction::MuscleMemory
        } else if state.durability <= 15
            && state.cp >= 112
            && cands.contains(&ExpertAction::ImmaculateMend)
        {
            ExpertAction::ImmaculateMend
        } else if state.durability <= 15
            && state.cp >= 88
            && cands.contains(&ExpertAction::MasterMend)
        {
            ExpertAction::MasterMend
        } else if state.buffs.great_strides > 0
            && state.buffs.inner_quiet >= 6
            && cands.contains(&ExpertAction::ByregotsBlessing)
        {
            ExpertAction::ByregotsBlessing
        } else if state.buffs.inner_quiet >= 9
            && state.cp >= 56
            && state.cp <= 140
            && state.buffs.great_strides == 0
            && cands.contains(&ExpertAction::GreatStrides)
        {
            ExpertAction::GreatStrides
        } else if state.buffs.manipulation == 0
            && state.cp >= 220
            && state.durability <= spec.max_durability.saturating_sub(15)
            && cands.contains(&ExpertAction::Manipulation)
        {
            ExpertAction::Manipulation
        } else if state.buffs.muscle_memory > 0 && rem_p > spec.base_progress * 3 {
            // Spend Muscle Memory on progress (Veneration -> Groundwork / CarefulSynthesis)
            if state.buffs.veneration == 0 && cands.contains(&ExpertAction::Veneration) {
                ExpertAction::Veneration
            } else if cands.contains(&ExpertAction::Groundwork)
                && ExpertSim::apply_step(
                    &state,
                    spec,
                    ExpertAction::Groundwork,
                    true,
                    CraftCondition::Normal,
                )
                .is_some_and(|o| !o.next_state.is_completed(spec) && !o.next_state.is_failed(spec))
            {
                ExpertAction::Groundwork
            } else if cands.contains(&ExpertAction::CarefulSynthesis)
                && ExpertSim::apply_step(
                    &state,
                    spec,
                    ExpertAction::CarefulSynthesis,
                    true,
                    CraftCondition::Normal,
                )
                .is_some_and(|o| !o.next_state.is_completed(spec))
            {
                ExpertAction::CarefulSynthesis
            } else {
                cands[rng.gen_usize(cands.len())]
            }
        } else if state.buffs.innovation == 0
            && state.cp >= 100
            && cands.contains(&ExpertAction::Innovation)
        {
            ExpertAction::Innovation
        } else {
            // Prefer quality touch combos (Standard/Advanced combo, Preparatory, Prudent, Basic, TrainedFinesse)
            let pref = [
                ExpertAction::PreciseTouch,
                ExpertAction::AdvancedTouch,
                ExpertAction::StandardTouch,
                ExpertAction::TrainedFinesse,
                ExpertAction::PreparatoryTouch,
                ExpertAction::PrudentTouch,
                ExpertAction::BasicTouch,
                ExpertAction::DelicateSynthesis,
                ExpertAction::HastyTouch,
            ];
            let mut chosen = None;
            for &pa in &pref {
                if cands.contains(&pa)
                    && ExpertSim::apply_step(&state, spec, pa, true, CraftCondition::Normal)
                        .is_some_and(|o| {
                            !o.next_state.is_completed(spec) && !o.next_state.is_failed(spec)
                        })
                {
                    chosen = Some(pa);
                    break;
                }
            }
            chosen.unwrap_or_else(|| cands[rng.gen_usize(cands.len())])
        };

        seq_buf.push(act);
        let Some(next) = craftimizer_sim_step(&state, spec, act, rng) else {
            break;
        };
        state = next;
        steps += 1;
    }
    craftimizer_terminal_score(&state, task, steps)
}

impl Solver for CraftimizerMctsSolver {
    fn name(&self) -> &str {
        &self.name
    }

    fn category(&self) -> &str {
        "Deterministic MCTS Replanner"
    }

    fn budget_label(&self) -> &str {
        &self.budget_label
    }

    fn choose_action(
        &self,
        state: &ExpertState,
        task: &UniversalTask,
        step: usize,
        _episode_plan: Option<&[ExpertAction]>,
        seed: u64,
    ) -> Option<SolverDecision> {
        let t0 = Instant::now();
        let allow_risky = task.spec.is_expert;
        let root_cands = craftimizer_pruned_actions(state, task, allow_risky);
        if root_cands.is_empty() {
            return None;
        }
        if root_cands.len() == 1 {
            return Some(SolverDecision {
                action: root_cands[0],
                elapsed_us: t0.elapsed().as_micros() as u64,
                iterations: 1,
            });
        }

        let deadline = t0 + Duration::from_millis(self.budget_ms);
        let max_rem_steps = MAX_EPISODE_STEPS.saturating_sub(step).clamp(8, 56);
        let mut rng = FastRng::new(seed ^ 0xC4AF_7100_0001);

        let mut nodes: Vec<CraftimizerNode> = Vec::with_capacity(4096);
        nodes.push(CraftimizerNode {
            state: *state,
            parent: None,
            action_from_parent: None,
            untried: root_cands,
            children: Vec::new(),
            visits: 0,
            score_sum: 0.0,
            max_score: f32::NEG_INFINITY,
        });

        let mut best_anytime_action: Option<ExpertAction> = None;
        let mut best_anytime_score = f32::NEG_INFINITY;
        let mut rollout_seq: Vec<ExpertAction> = Vec::with_capacity(64);
        let mut iters = 0u64;
        const MAX_TREE_NODES: usize = 20_000;

        loop {
            if (iters & 15) == 0 && iters > 0 && Instant::now() >= deadline {
                break;
            }
            iters += 1;

            // 1. Selection (Craftimizer Max/Mean Hybrid UCT)
            let mut cur = 0usize;
            let mut depth = 0usize;
            while nodes[cur].untried.is_empty()
                && !nodes[cur].children.is_empty()
                && !nodes[cur].state.is_terminal(&task.spec)
                && depth < max_rem_steps
            {
                let parent_ln = (nodes[cur].visits.max(1) as f32).ln();
                let mut best_child = nodes[cur].children[0];
                let mut best_uct = f32::NEG_INFINITY;
                for &ch in &nodes[cur].children {
                    let cn = &nodes[ch];
                    let v = cn.visits.max(1) as f32;
                    let mean_s = cn.score_sum / v;
                    let max_s = if cn.max_score.is_finite() {
                        cn.max_score
                    } else {
                        mean_s
                    };
                    let exploit =
                        (1.0 - self.max_score_weight) * mean_s + self.max_score_weight * max_s;
                    let explore = self.exploration_c * (parent_ln / v).sqrt();
                    let uct = exploit + explore;
                    if uct > best_uct {
                        best_uct = uct;
                        best_child = ch;
                    }
                }
                cur = best_child;
                depth += 1;
            }

            // 2. Expansion
            if !nodes[cur].untried.is_empty()
                && !nodes[cur].state.is_terminal(&task.spec)
                && nodes.len() < MAX_TREE_NODES
                && depth < max_rem_steps
            {
                let pick = rng.gen_usize(nodes[cur].untried.len());
                let act = nodes[cur].untried.swap_remove(pick);
                let cur_state = nodes[cur].state;
                if let Some(next_state) =
                    craftimizer_sim_step(&cur_state, &task.spec, act, &mut rng)
                {
                    let untried = if next_state.is_terminal(&task.spec) {
                        Vec::new()
                    } else {
                        craftimizer_pruned_actions(&next_state, task, allow_risky)
                    };
                    let child_idx = nodes.len();
                    nodes.push(CraftimizerNode {
                        state: next_state,
                        parent: Some(cur),
                        action_from_parent: Some(act),
                        untried,
                        children: Vec::new(),
                        visits: 0,
                        score_sum: 0.0,
                        max_score: f32::NEG_INFINITY,
                    });
                    nodes[cur].children.push(child_idx);
                    cur = child_idx;
                    depth += 1;
                }
            }

            // 3. Rollout
            rollout_seq.clear();
            let leaf_state = nodes[cur].state;
            let score = if leaf_state.is_terminal(&task.spec) {
                craftimizer_terminal_score(&leaf_state, task, depth)
            } else {
                craftimizer_rollout(
                    &leaf_state,
                    task,
                    &mut rng,
                    allow_risky,
                    max_rem_steps.saturating_sub(depth),
                    &mut rollout_seq,
                )
            };

            // Track root first action for anytime best sequence
            if score > best_anytime_score {
                let mut root_child = cur;
                while let Some(p) = nodes[root_child].parent {
                    if p == 0 {
                        break;
                    }
                    root_child = p;
                }
                if let Some(a) = nodes[root_child].action_from_parent {
                    best_anytime_score = score;
                    best_anytime_action = Some(a);
                }
            }

            // 4. Backpropagation
            let mut walk = Some(cur);
            while let Some(idx) = walk {
                let n = &mut nodes[idx];
                n.visits += 1;
                n.score_sum += score;
                if score > n.max_score {
                    n.max_score = score;
                }
                walk = n.parent;
            }
        }

        // Choose best root action: combine anytime best sequence (for deterministic standard)
        // with Max/Mean robust root child selection (for expert stochastic crafts).
        let chosen = if !allow_risky
            && let Some(best_a) = best_anytime_action
            && best_anytime_score >= 0.15
        {
            best_a
        } else {
            let mut best_a = ExpertAction::BasicSynthesis;
            let mut best_val = f32::NEG_INFINITY;
            for &ch in &nodes[0].children {
                let cn = &nodes[ch];
                if cn.visits == 0 {
                    continue;
                }
                let mean_s = cn.score_sum / cn.visits as f32;
                let max_s = if cn.max_score.is_finite() {
                    cn.max_score
                } else {
                    mean_s
                };
                let val = (1.0 - self.max_score_weight) * mean_s + self.max_score_weight * max_s;
                if val > best_val
                    && let Some(a) = cn.action_from_parent
                {
                    best_val = val;
                    best_a = a;
                }
            }
            if best_val.is_finite() {
                best_a
            } else {
                best_anytime_action
                    .unwrap_or_else(|| ExpertSim::legal_actions(state, &task.spec)[0])
            }
        };

        Some(SolverDecision {
            action: chosen,
            elapsed_us: t0.elapsed().as_micros() as u64,
            iterations: iters,
        })
    }
}

// ============================================================================
// 5. Heuristic Expert Solver (Repository's built-in Handcrafted Expecti-MCTS)
// ============================================================================

pub struct HeuristicExpertSolver {
    name: String,
    budget_label: String,
    budget_ms: u64,
}

impl HeuristicExpertSolver {
    pub fn new(budget_ms: u64) -> Self {
        Self {
            name: format!("Heuristic Expert ({budget_ms}ms)"),
            budget_label: format!("{budget_ms}ms"),
            budget_ms,
        }
    }
}

impl Solver for HeuristicExpertSolver {
    fn name(&self) -> &str {
        &self.name
    }

    fn category(&self) -> &str {
        "Handcrafted Heuristic MCTS"
    }

    fn budget_label(&self) -> &str {
        &self.budget_label
    }

    fn choose_action(
        &self,
        state: &ExpertState,
        task: &UniversalTask,
        _step: usize,
        _episode_plan: Option<&[ExpertAction]>,
        seed: u64,
    ) -> Option<SolverDecision> {
        let cfg = ExpertSolverConfig {
            budget_ms: self.budget_ms,
            num_threads: 1,
            seed,
            ..ExpertSolverConfig::default()
        };
        let solver = ExpertOnlineSolver::new(Arc::new(HeuristicEvaluator), cfg);
        let out = solver.solve(state, &task.spec);
        let rec = out.recommendations.first()?;
        Some(SolverDecision {
            action: rec.action,
            elapsed_us: out.elapsed_us,
            iterations: out.simulations,
        })
    }
}

// ============================================================================
// 6. Raphaël-style Deterministic Static Macro Solver (Standard 4-ball T1 only)
//    - Computes the best 100%-reliable Normal-only macro ONCE at step 0 via
//      Pareto-pruned Beam-DP (zero reaction to Good/Excellent procs, N/A on Expert).
// ============================================================================

pub struct RaphaelDeterministicMacroSolver {
    name: String,
    beam_width: usize,
    max_macro_steps: usize,
}

impl RaphaelDeterministicMacroSolver {
    pub fn new(beam_width: usize) -> Self {
        Self {
            name: "Raphaël (Deterministic Macro)".to_string(),
            beam_width,
            max_macro_steps: 44,
        }
    }
}

/// Strictly 100%-reliable Normal-only action set used by Raphaël static macros.
const RAPHAEL_MACRO_ACTIONS: &[ExpertAction] = &[
    ExpertAction::MuscleMemory,
    ExpertAction::Reflect,
    ExpertAction::Veneration,
    ExpertAction::Innovation,
    ExpertAction::Manipulation,
    ExpertAction::WasteNot,
    ExpertAction::WasteNot2,
    ExpertAction::GreatStrides,
    ExpertAction::TrainedPerfection,
    ExpertAction::Groundwork,
    ExpertAction::CarefulSynthesis,
    ExpertAction::PrudentSynthesis,
    ExpertAction::BasicSynthesis,
    ExpertAction::DelicateSynthesis,
    ExpertAction::PreparatoryTouch,
    ExpertAction::BasicTouch,
    ExpertAction::StandardTouch,
    ExpertAction::AdvancedTouch,
    ExpertAction::RefinedTouch,
    ExpertAction::PrudentTouch,
    ExpertAction::TrainedFinesse,
    ExpertAction::ByregotsBlessing,
    ExpertAction::ImmaculateMend,
    ExpertAction::MasterMend,
];

#[derive(Clone)]
struct MacroNode {
    state: ExpertState,
    parent: Option<usize>,
    action: Option<ExpertAction>,
    heuristic: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct MacroStateKey {
    progress_bucket: u32,
    quality_bucket: u32,
    durability: u16,
    cp: u16,
    iq: u8,
    ven: u8,
    inno: u8,
    wn: u8,
    manip: u8,
    gs: u8,
    mm: u8,
    tp_flags: u8,
    combo: u8,
}

fn macro_state_key(s: &ExpertState, spec: &ExpertRecipeSpec) -> MacroStateKey {
    let p_step = (spec.base_progress / 2).max(1);
    let q_step = (spec.base_quality / 2).max(1);
    let tp_flags = (u8::from(s.buffs.trained_perfection_available) << 1)
        | u8::from(s.buffs.trained_perfection_active);
    let combo = match s.buffs.combo {
        crate::sim::ExpertCombo::None => 0,
        crate::sim::ExpertCombo::BasicTouch => 1,
        crate::sim::ExpertCombo::StandardTouch => 2,
    };
    MacroStateKey {
        progress_bucket: s.progress / p_step,
        quality_bucket: s.quality / q_step,
        durability: s.durability,
        cp: s.cp / 4,
        iq: s.buffs.inner_quiet,
        ven: s.buffs.veneration,
        inno: s.buffs.innovation,
        wn: s.buffs.waste_not,
        manip: s.buffs.manipulation,
        gs: s.buffs.great_strides,
        mm: s.buffs.muscle_memory,
        tp_flags,
        combo,
    }
}

/// Fast deterministic Normal-only greedy progress-finisher suffix used by Raphaël Beam-DP
/// to certify completion feasibility and extract a guaranteed 100%-reliable completion macro
/// from any intermediate state.
fn deterministic_finish_suffix(
    start: &ExpertState,
    spec: &ExpertRecipeSpec,
    max_rem: usize,
) -> Option<(Vec<ExpertAction>, ExpertState)> {
    const FINISH_ACTIONS: &[ExpertAction] = &[
        ExpertAction::Veneration,
        ExpertAction::Groundwork,
        ExpertAction::CarefulSynthesis,
        ExpertAction::PrudentSynthesis,
        ExpertAction::BasicSynthesis,
        ExpertAction::ImmaculateMend,
        ExpertAction::MasterMend,
    ];
    let mut cur = *start;
    let mut suffix = Vec::new();
    for _ in 0..max_rem {
        if cur.is_completed(spec) {
            return Some((suffix, cur));
        }
        if cur.is_failed(spec) {
            return None;
        }
        let rem_p = spec.max_progress.saturating_sub(cur.progress);
        // 1. Check for 1-step kill
        let mut kill_act = None;
        for &a in &[
            ExpertAction::BasicSynthesis,
            ExpertAction::CarefulSynthesis,
            ExpertAction::Groundwork,
            ExpertAction::PrudentSynthesis,
        ] {
            if ExpertSim::is_legal(&cur, spec, a)
                && let Some(o) = ExpertSim::apply_step(&cur, spec, a, true, CraftCondition::Normal)
                && o.next_state.is_completed(spec)
            {
                kill_act = Some((a, o.next_state));
                break;
            }
        }
        if let Some((a, ns)) = kill_act {
            suffix.push(a);
            return Some((suffix, ns));
        }
        // 2. Otherwise pick Veneration if remaining progress is large and CP allows, or repair if low dur, or highest safe progress
        let chosen = if cur.buffs.veneration == 0
            && rem_p > spec.base_progress * 3
            && cur.cp >= 54
            && ExpertSim::is_legal(&cur, spec, ExpertAction::Veneration)
        {
            ExpertAction::Veneration
        } else if cur.durability <= 10
            && cur.cp >= 88
            && ExpertSim::is_legal(&cur, spec, ExpertAction::MasterMend)
        {
            ExpertAction::MasterMend
        } else {
            let mut best = None;
            let mut best_p = 0u32;
            for &a in FINISH_ACTIONS {
                if a == ExpertAction::Veneration
                    || a == ExpertAction::ImmaculateMend
                    || a == ExpertAction::MasterMend
                {
                    continue;
                }
                if ExpertSim::is_legal(&cur, spec, a)
                    && let Some(o) =
                        ExpertSim::apply_step(&cur, spec, a, true, CraftCondition::Normal)
                    && !o.next_state.is_failed(spec)
                    && o.progress_gain > best_p
                {
                    best_p = o.progress_gain;
                    best = Some(a);
                }
            }
            best?
        };
        let o = ExpertSim::apply_step(&cur, spec, chosen, true, CraftCondition::Normal)?;
        suffix.push(chosen);
        cur = o.next_state;
    }
    if cur.is_completed(spec) {
        Some((suffix, cur))
    } else {
        None
    }
}

fn solve_deterministic_normal_macro(
    task: &UniversalTask,
    beam_width: usize,
    max_steps: usize,
) -> (Vec<ExpertAction>, u64) {
    let spec = &task.spec;
    let init = ExpertState::initial(spec);
    let goal_q = task.quality_goal();

    let mut all_nodes: Vec<MacroNode> = Vec::with_capacity(beam_width * 14);
    all_nodes.push(MacroNode {
        state: init,
        parent: None,
        action: None,
        heuristic: 0.0,
    });
    let mut frontier: Vec<usize> = vec![0];

    let mut best_done_plan: Vec<ExpertAction> = Vec::new();
    let mut best_done_score = f32::NEG_INFINITY;
    let mut best_done_steps = usize::MAX;
    let mut expanded = 0u64;

    let reconstruct = |nodes: &[MacroNode], mut walk: Option<usize>| -> Vec<ExpertAction> {
        let mut acts = Vec::new();
        while let Some(idx) = walk {
            if let Some(a) = nodes[idx].action {
                acts.push(a);
            }
            walk = nodes[idx].parent;
        }
        acts.reverse();
        acts
    };

    // Seed with immediate safe completion macro so Raphaël never fails a completable T1 recipe
    if let Some((suf, done_st)) = deterministic_finish_suffix(&init, spec, max_steps) {
        let u = task.terminal_utility(&done_st);
        best_done_score = u - 0.0005 * suf.len() as f32;
        best_done_steps = suf.len();
        best_done_plan = suf;
    }

    for step in 0..max_steps {
        if frontier.is_empty() {
            break;
        }
        if !best_done_plan.is_empty() && best_done_score >= 0.9999 && step >= best_done_steps {
            break;
        }

        let mut next_layer: HashMap<MacroStateKey, usize> =
            HashMap::with_capacity(beam_width.saturating_mul(3));

        for &node_idx in &frontier {
            let cur = all_nodes[node_idx].state;
            let q_done = cur.quality >= goal_q;

            // Probe Byregot combo finisher (Innovation? -> GreatStrides -> ByregotsBlessing -> Finish)
            // plus direct Finish from high-quality / low-CP states, mirroring Raphaël's exact Pareto DP.
            if cur.buffs.inner_quiet >= 5 && !q_done {
                let try_seq =
                    |prefix: &[ExpertAction]| -> Option<(Vec<ExpertAction>, ExpertState)> {
                        let mut st = cur;
                        let mut seq = Vec::new();
                        for &a in prefix {
                            if !ExpertSim::is_legal(&st, spec, a) {
                                return None;
                            }
                            let o =
                                ExpertSim::apply_step(&st, spec, a, true, CraftCondition::Normal)?;
                            if o.next_state.is_failed(spec) {
                                return None;
                            }
                            seq.push(a);
                            st = o.next_state;
                        }
                        let (suf, done) = deterministic_finish_suffix(
                            &st,
                            spec,
                            max_steps.saturating_sub(step + seq.len()),
                        )?;
                        seq.extend(suf);
                        Some((seq, done))
                    };
                let probes: &[&[ExpertAction]] = &[
                    &[ExpertAction::ByregotsBlessing],
                    &[ExpertAction::GreatStrides, ExpertAction::ByregotsBlessing],
                    &[
                        ExpertAction::Innovation,
                        ExpertAction::GreatStrides,
                        ExpertAction::ByregotsBlessing,
                    ],
                ];
                for p in probes {
                    if let Some((suf, done_st)) = try_seq(p) {
                        let total_st = step + suf.len();
                        let u = task.terminal_utility(&done_st);
                        let sc = u - 0.0005 * total_st as f32;
                        if sc > best_done_score {
                            best_done_score = sc;
                            best_done_steps = total_st;
                            let mut plan = reconstruct(&all_nodes, Some(node_idx));
                            plan.extend(suf);
                            best_done_plan = plan;
                        }
                    }
                }
            } else if (q_done || cur.cp <= 80 || cur.durability <= 20)
                && let Some((suf, done_st)) =
                    deterministic_finish_suffix(&cur, spec, max_steps.saturating_sub(step))
            {
                let total_st = step + suf.len();
                let u = task.terminal_utility(&done_st);
                let sc = u - 0.0005 * total_st as f32;
                if sc > best_done_score {
                    best_done_score = sc;
                    best_done_steps = total_st;
                    let mut plan = reconstruct(&all_nodes, Some(node_idx));
                    plan.extend(suf);
                    best_done_plan = plan;
                }
            }

            for &act in RAPHAEL_MACRO_ACTIONS {
                if !ExpertSim::is_legal(&cur, spec, act) {
                    continue;
                }
                if ExpertSim::success_rate(&cur, act) < 100 {
                    continue;
                }
                if q_done
                    && matches!(
                        act,
                        ExpertAction::Innovation
                            | ExpertAction::GreatStrides
                            | ExpertAction::PreparatoryTouch
                            | ExpertAction::BasicTouch
                            | ExpertAction::StandardTouch
                            | ExpertAction::AdvancedTouch
                            | ExpertAction::RefinedTouch
                            | ExpertAction::PrudentTouch
                            | ExpertAction::TrainedFinesse
                            | ExpertAction::ByregotsBlessing
                    )
                {
                    continue;
                }
                if matches!(act, ExpertAction::Veneration) && cur.buffs.veneration >= 2 {
                    continue;
                }
                if matches!(act, ExpertAction::Innovation) && cur.buffs.innovation >= 2 {
                    continue;
                }
                if matches!(act, ExpertAction::WasteNot | ExpertAction::WasteNot2)
                    && cur.buffs.waste_not > 0
                {
                    continue;
                }
                if matches!(act, ExpertAction::Manipulation) && cur.buffs.manipulation >= 2 {
                    continue;
                }
                if matches!(act, ExpertAction::GreatStrides)
                    && (cur.buffs.great_strides > 0 || cur.buffs.inner_quiet < 4)
                {
                    continue;
                }
                if matches!(act, ExpertAction::ByregotsBlessing) && cur.buffs.inner_quiet < 5 {
                    continue;
                }
                if matches!(act, ExpertAction::MasterMend)
                    && cur.durability + 25 > spec.max_durability
                {
                    continue;
                }
                if matches!(act, ExpertAction::ImmaculateMend)
                    && cur.durability + 40 > spec.max_durability
                {
                    continue;
                }

                let Some(out) =
                    ExpertSim::apply_step(&cur, spec, act, true, CraftCondition::Normal)
                else {
                    continue;
                };
                expanded += 1;
                let ns = out.next_state;

                if ns.is_completed(spec) {
                    let u = task.terminal_utility(&ns);
                    let sc = u - 0.0005 * (step + 1) as f32;
                    if sc > best_done_score {
                        best_done_score = sc;
                        best_done_steps = step + 1;
                        let mut plan = reconstruct(&all_nodes, Some(node_idx));
                        plan.push(act);
                        best_done_plan = plan;
                    }
                    continue;
                }
                if ns.is_failed(spec) {
                    continue;
                }

                let p_ratio = (ns.progress as f32 / spec.max_progress.max(1) as f32).min(1.0);
                let q_ratio = (ns.quality as f32 / goal_q.max(1) as f32).min(1.0);
                let cp_ratio = ns.cp as f32 / spec.max_cp.max(1) as f32;
                let eff_dur = (f32::from(ns.durability)
                    + 5.0 * f32::from(ns.buffs.manipulation)
                    + 5.0 * f32::from(ns.buffs.waste_not))
                    / spec.max_durability.max(1) as f32;
                let iq_bonus = 0.045 * f32::from(ns.buffs.inner_quiet);
                let buff_bonus = 0.030 * f32::from(ns.buffs.manipulation.min(8))
                    + 0.025 * f32::from(ns.buffs.waste_not.min(8))
                    + 0.020 * f32::from(ns.buffs.innovation.min(4))
                    + 0.015 * f32::from(ns.buffs.veneration.min(4))
                    + if ns.buffs.trained_perfection_active {
                        0.05
                    } else {
                        0.0
                    };
                let h = 0.65 * q_ratio
                    + 0.30 * p_ratio
                    + 0.10 * cp_ratio
                    + 0.22 * eff_dur.min(1.6)
                    + iq_bonus
                    + buff_bonus;

                let key = macro_state_key(&ns, spec);
                let replace = match next_layer.get(&key) {
                    Some(&existing_idx) => h > all_nodes[existing_idx].heuristic,
                    None => true,
                };
                if replace {
                    let new_idx = all_nodes.len();
                    all_nodes.push(MacroNode {
                        state: ns,
                        parent: Some(node_idx),
                        action: Some(act),
                        heuristic: h,
                    });
                    next_layer.insert(key, new_idx);
                }
            }
        }

        let mut next_frontier: Vec<usize> = next_layer.into_values().collect();
        if next_frontier.len() > beam_width {
            next_frontier.select_nth_unstable_by(beam_width, |&a, &b| {
                all_nodes[b].heuristic.total_cmp(&all_nodes[a].heuristic)
            });
            next_frontier.truncate(beam_width);
        }
        frontier = next_frontier;
    }

    (best_done_plan, expanded)
}

impl Solver for RaphaelDeterministicMacroSolver {
    fn name(&self) -> &str {
        &self.name
    }

    fn category(&self) -> &str {
        "Deterministic Static Macro"
    }

    fn budget_label(&self) -> &str {
        "Step-0 Static"
    }

    fn supports_task(&self, task: &UniversalTask) -> bool {
        !task.spec.is_expert && task.track.major_track() == 1
    }

    fn prepare_episode(
        &self,
        task: &UniversalTask,
        _seed: u64,
    ) -> Option<(Vec<ExpertAction>, u64, u64)> {
        if !self.supports_task(task) {
            return None;
        }
        let t0 = Instant::now();
        let (plan, expanded) =
            solve_deterministic_normal_macro(task, self.beam_width, self.max_macro_steps);
        Some((plan, t0.elapsed().as_micros() as u64, expanded))
    }

    fn choose_action(
        &self,
        state: &ExpertState,
        task: &UniversalTask,
        step: usize,
        episode_plan: Option<&[ExpertAction]>,
        _seed: u64,
    ) -> Option<SolverDecision> {
        let act = if let Some(plan) = episode_plan
            && let Some(&planned) = plan.get(step)
            && ExpertSim::is_legal(state, &task.spec, planned)
        {
            planned
        } else {
            // Fallback completion if macro ran out of steps
            let legal = ExpertSim::legal_actions(state, &task.spec);
            let mut best = *legal.first()?;
            let mut best_p = 0u32;
            for &a in &legal {
                if ExpertSim::success_rate(state, a) == 100
                    && let Some(o) =
                        ExpertSim::apply_step(state, &task.spec, a, true, CraftCondition::Normal)
                    && o.progress_gain > best_p
                {
                    best_p = o.progress_gain;
                    best = a;
                }
            }
            best
        };
        Some(SolverDecision {
            action: act,
            elapsed_us: 0,
            iterations: 0,
        })
    }
}

// ============================================================================
// Unified Multi-Solver Benchmark Runner & Structured Reporting
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrackScore {
    pub episodes: usize,
    pub applicable: bool,
    pub completion_rate: f32,
    pub full_goal_rate: f32,
    pub mean_utility: f32,
    pub mean_hq_prob: f32,
    pub mean_steps: f32,
    pub mean_adv_steps: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SolverBenchRow {
    pub solver_name: String,
    pub category: String,
    pub budget: String,
    pub episodes_evaluated: usize,
    pub total_episodes: usize,
    pub overall: TrackScore,
    pub t1_standard: TrackScore,
    pub t1b_pressed: TrackScore,
    pub t2_expert_150: TrackScore,
    pub t2b_664_nofood: TrackScore,
    pub t2d_expert_175: TrackScore,
    pub t2d_664_nofood: TrackScore,
    pub t3_collectables: TrackScore,
    pub t3b_steady_hand: TrackScore,
    pub t4_ood: TrackScore,
    pub mean_step_ms: f64,
    pub mean_step_iters: f64,
    pub mean_prepare_ms: f64,
    pub wall_secs: f64,
}

#[derive(Debug, Clone)]
struct EpRecord {
    track: BenchmarkTrack,
    completed: bool,
    full_goal: bool,
    utility: f32,
    hq_prob: f32,
    steps: usize,
    adv_steps: usize,
    step_us_sum: u64,
    step_iters_sum: u64,
    prepare_us: u64,
}

fn aggregate_ep_records(records: &[&EpRecord]) -> TrackScore {
    if records.is_empty() {
        return TrackScore {
            episodes: 0,
            applicable: false,
            completion_rate: 0.0,
            full_goal_rate: 0.0,
            mean_utility: 0.0,
            mean_hq_prob: 0.0,
            mean_steps: 0.0,
            mean_adv_steps: 0.0,
        };
    }
    let n = records.len() as f64;
    let comp = records.iter().filter(|r| r.completed).count() as f64;
    let full = records.iter().filter(|r| r.full_goal).count() as f64;
    let util: f64 = records.iter().map(|r| f64::from(r.utility)).sum();
    let hq: f64 = records.iter().map(|r| f64::from(r.hq_prob)).sum();
    let st: usize = records.iter().map(|r| r.steps).sum();
    let adv: usize = records.iter().map(|r| r.adv_steps).sum();
    TrackScore {
        episodes: records.len(),
        applicable: true,
        completion_rate: (comp / n) as f32,
        full_goal_rate: (full / n) as f32,
        mean_utility: (util / n) as f32,
        mean_hq_prob: (hq / n) as f32,
        mean_steps: (st as f64 / n) as f32,
        mean_adv_steps: (adv as f64 / n) as f32,
    }
}

pub fn evaluate_solver_on_suite(
    solver: &dyn Solver,
    tasks: &[UniversalTask],
    seed_base: u64,
) -> SolverBenchRow {
    let t_wall = Instant::now();
    let is_full_840 = tasks.len() == 840;
    let records: Vec<Option<EpRecord>> = tasks
        .par_iter()
        .enumerate()
        .map(|(idx, task)| {
            if !solver.supports_task(task) {
                return None;
            }
            let (blk_seed, local_idx) = if is_full_840 {
                if idx < 500 {
                    (BENCH_CORE_EP_SEED, idx)
                } else if idx < 740 {
                    (BENCH_SPLEND_EP_SEED, idx - 500)
                } else {
                    (BENCH_STEADY_HAND_EP_SEED, idx - 740)
                }
            } else {
                (seed_base, idx)
            };
            let ep_seed =
                blk_seed.wrapping_add((local_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let mut rng = FastRng::new(ep_seed);
            let (plan, prepare_us, prep_iters) = match solver.prepare_episode(task, ep_seed) {
                Some((p, us, it)) => (Some(p), us, it),
                None => (None, 0, 0),
            };

            let mut state = ExpertState::initial(&task.spec);
            let mut steps = 0usize;
            let mut adv_steps = 0usize;
            let mut step_us_sum = 0u64;
            let mut step_iters_sum = prep_iters;

            while !state.is_terminal(&task.spec) && steps < MAX_EPISODE_STEPS {
                let step_seed =
                    ep_seed.wrapping_add((steps as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
                let Some(dec) =
                    solver.choose_action(&state, task, steps, plan.as_deref(), step_seed)
                else {
                    break;
                };
                step_us_sum += dec.elapsed_us;
                step_iters_sum += dec.iterations;
                if dec.action.advances_step() {
                    adv_steps += 1;
                }
                let Some(next) = sample_next_state(&state, &task.spec, dec.action, &mut rng) else {
                    break;
                };
                state = next;
                steps += 1;
            }

            let truncated = !state.is_terminal(&task.spec) && steps >= MAX_EPISODE_STEPS;
            let completed = state.is_completed(&task.spec) && !truncated;
            let full_goal = completed && task.reached_full_goal(&state);
            let utility = if completed {
                task.terminal_utility(&state)
            } else {
                0.0
            };
            let hq_prob = if completed {
                ff14_hq_prob(state.quality, task.spec.max_quality)
            } else {
                0.0
            };

            Some(EpRecord {
                track: task.track,
                completed,
                full_goal,
                utility,
                hq_prob,
                steps,
                adv_steps,
                step_us_sum,
                step_iters_sum,
                prepare_us,
            })
        })
        .collect();

    let wall_secs = t_wall.elapsed().as_secs_f64();
    let valid: Vec<&EpRecord> = records.iter().filter_map(Option::as_ref).collect();
    let by_major = |maj: u8| -> TrackScore {
        let subset: Vec<&EpRecord> = valid
            .iter()
            .copied()
            .filter(|r| r.track.major_track() == maj)
            .collect();
        aggregate_ep_records(&subset)
    };
    let by_sub = |trk: BenchmarkTrack| -> TrackScore {
        let subset: Vec<&EpRecord> = valid.iter().copied().filter(|r| r.track == trk).collect();
        aggregate_ep_records(&subset)
    };

    let total_steps: usize = valid.iter().map(|r| r.steps).sum();
    let total_step_us: u64 = valid.iter().map(|r| r.step_us_sum).sum();
    let total_iters: u64 = valid.iter().map(|r| r.step_iters_sum).sum();
    let total_prep_us: u64 = valid.iter().map(|r| r.prepare_us).sum();

    SolverBenchRow {
        solver_name: solver.name().to_string(),
        category: solver.category().to_string(),
        budget: solver.budget_label().to_string(),
        episodes_evaluated: valid.len(),
        total_episodes: tasks.len(),
        overall: aggregate_ep_records(&valid),
        t1_standard: by_major(1),
        t1b_pressed: by_sub(BenchmarkTrack::Track1bStandardTight),
        t2_expert_150: by_major(2),
        t2b_664_nofood: by_sub(BenchmarkTrack::Track2bWaterway1523NonSpec664),
        t2d_expert_175: by_major(5),
        t2d_664_nofood: by_sub(BenchmarkTrack::Track2dWaterway1523SplendNonSpec664),
        t3_collectables: by_major(3),
        t3b_steady_hand: by_major(6),
        t4_ood: by_major(4),
        mean_step_ms: (total_step_us as f64 / total_steps.max(1) as f64) / 1000.0,
        mean_step_iters: total_iters as f64 / total_steps.max(1) as f64,
        mean_prepare_ms: (total_prep_us as f64 / valid.len().max(1) as f64) / 1000.0,
        wall_secs,
    }
}

/// Build a balanced stratified quick subset (120 episodes across all tracks) or the full 840-ep suite.
pub fn build_bench_solvers_suite(calibrated: bool, quick: bool) -> Vec<UniversalTask> {
    let full = build_full_840_suite();
    let base = if calibrated {
        let cal = CalibratedOrbModel::cn_live_755();
        calibrate_suite_orb_model(&full, &cal)
    } else {
        full
    };
    if !quick {
        return base;
    }
    // Stratified 1/7 sample (120 episodes) preserving every subtrack including T1b, 2b-664, 2d-664
    let mut counts: HashMap<BenchmarkTrack, usize> = HashMap::new();
    let mut sub = Vec::with_capacity(140);
    for task in base {
        let c = counts.entry(task.track).or_insert(0);
        if (*c).is_multiple_of(7) {
            sub.push(task);
        }
        *c += 1;
    }
    sub
}

fn fmt_u(ts: &TrackScore) -> String {
    if !ts.applicable {
        "N/A".to_string()
    } else {
        format!("{:.4}", ts.mean_utility)
    }
}

fn fmt_pct(ts: &TrackScore, full: bool) -> String {
    if !ts.applicable {
        "N/A".to_string()
    } else {
        let v = if full {
            ts.full_goal_rate
        } else {
            ts.completion_rate
        };
        format!("{:.1}%", v * 100.0)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn run_bench_solvers(
    v1_weights_path: &Path,
    calibrated: bool,
    quick: bool,
    mode: StepCostMode,
    fast_budget_ms: u64,
    main_budget_ms: u64,
    num_threads: usize,
    out_json: Option<&Path>,
    out_md: Option<&Path>,
) -> Result<Vec<SolverBenchRow>, String> {
    let v1 = ResMlp::load_from_file(v1_weights_path)?;
    let suite = build_bench_solvers_suite(calibrated, quick);
    let seed = BENCH_CORE_EP_SEED ^ BENCH_SPLEND_EP_SEED ^ BENCH_STEADY_HAND_EP_SEED;

    let solvers: Vec<Box<dyn Solver>> = vec![
        Box::new(PureRlSolver::new("Pure RL (v1)", v1.clone(), mode)),
        Box::new(RlShDetSolver::new(
            format!("RL + SH-Det (v1, {fast_budget_ms}ms)"),
            v1.clone(),
            mode,
            fast_budget_ms,
            8,
        )),
        Box::new(RlShDetSolver::new(
            format!("RL + SH-Det (v1, {main_budget_ms}ms)"),
            v1.clone(),
            mode,
            main_budget_ms,
            8,
        )),
        Box::new(RlPuctSolver::new(
            format!("RL + PUCT (v1, {main_budget_ms}ms)"),
            v1,
            mode,
            main_budget_ms,
        )),
        Box::new(CraftimizerMctsSolver::new(main_budget_ms)),
        Box::new(HeuristicExpertSolver::new(main_budget_ms)),
        Box::new(RaphaelDeterministicMacroSolver::new(2048)),
    ];

    let env_label = if calibrated {
        format!("CN-7.55-Calibrated-{}", suite.len())
    } else {
        format!("Original-Frozen-{}", suite.len())
    };
    println!(
        "=== Multi-Solver Unified Benchmark ({env_label}, mode={}, threads={num_threads}) ===",
        mode.label()
    );

    let pool = build_thread_pool(num_threads);
    let mut rows = Vec::with_capacity(solvers.len());

    pool.install(|| {
        for s in &solvers {
            let row = evaluate_solver_on_suite(s.as_ref(), &suite, seed);
            println!(
                "{:<28} ({:<13}) | eval={:>3}/{:>3} | U={:<6} Comp={:<6} Full={:<6} | T1={:<6} T1b={:<6} T2={:<6} 2b664={:<6} T2d={:<6} 2d664={:<6} T3={:<6} T3b={:<6} T4={:<6} | st={:.2} | {:.2}ms/st ({:.0} it) | {:.1}s",
                row.solver_name,
                row.budget,
                row.episodes_evaluated,
                row.total_episodes,
                fmt_u(&row.overall),
                fmt_pct(&row.overall, false),
                fmt_pct(&row.overall, true),
                fmt_u(&row.t1_standard),
                fmt_u(&row.t1b_pressed),
                fmt_u(&row.t2_expert_150),
                fmt_pct(&row.t2b_664_nofood, true),
                fmt_u(&row.t2d_expert_175),
                fmt_pct(&row.t2d_664_nofood, true),
                fmt_u(&row.t3_collectables),
                fmt_u(&row.t3b_steady_hand),
                fmt_u(&row.t4_ood),
                row.overall.mean_adv_steps,
                row.mean_step_ms,
                row.mean_step_iters,
                row.wall_secs,
            );
            rows.push(row);
        }
    });

    if let Some(jp) = out_json {
        if let Some(p) = jp.parent() {
            let _ = fs::create_dir_all(p);
        }
        let json = serde_json::to_string_pretty(&rows).map_err(|e| format!("{e}"))?;
        fs::write(jp, json).map_err(|e| format!("write {}: {e}", jp.display()))?;
    }

    if let Some(mp) = out_md {
        if let Some(p) = mp.parent() {
            let _ = fs::create_dir_all(p);
        }
        let md = render_bench_solvers_markdown(&env_label, &mode.label(), &rows);
        fs::write(mp, md).map_err(|e| format!("write {}: {e}", mp.display()))?;
    }

    Ok(rows)
}

pub fn render_bench_solvers_markdown(
    env_label: &str,
    mode_label: &str,
    rows: &[SolverBenchRow],
) -> String {
    let mut md = String::new();
    md.push_str(&format!(
        "# 多流派求解器统一基准评测（`{env_label}` · `{mode_label}`）\n\n"
    ));
    md.push_str(
        "同一批随机种子、同一实机校准物理（CN 7.55 Lv100 `86/12/2%` + `Flag=1523` 2-Turn `Robust` HMM）、同一单核时间预算下，横向评测 6 大主流流派：\n\n",
    );
    md.push_str(
        "| 求解器 | 流派 | 预算 | 覆盖局数 | `P_comp` | `P_full` | **均效用 `U_raw`** | T1 常规4球 | T1b 压装等 | T2 高难1.5× | `2b-664` | T2d 高难1.75× | `2d-664` | T3 收藏 | T3b 稳手 | T4 OOD | 均推进步 | 均步耗时 (ms) | 均步迭代 |\n",
    );
    md.push_str(
        "| --- | --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    for r in rows {
        let overall_u = if r.episodes_evaluated < r.total_episodes {
            format!("{} *(仅T1)*", fmt_u(&r.overall))
        } else {
            format!("**{}**", fmt_u(&r.overall))
        };
        md.push_str(&format!(
            "| {} | {} | {} | {}/{} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {:.2} | {:.3} | {:.0} |\n",
            r.solver_name,
            r.category,
            r.budget,
            r.episodes_evaluated,
            r.total_episodes,
            fmt_pct(&r.overall, false),
            fmt_pct(&r.overall, true),
            overall_u,
            fmt_u(&r.t1_standard),
            fmt_u(&r.t1b_pressed),
            fmt_u(&r.t2_expert_150),
            fmt_pct(&r.t2b_664_nofood, true),
            fmt_u(&r.t2d_expert_175),
            fmt_pct(&r.t2d_664_nofood, true),
            fmt_u(&r.t3_collectables),
            fmt_u(&r.t3b_steady_hand),
            fmt_u(&r.t4_ood),
            r.overall.mean_adv_steps,
            r.mean_step_ms,
            r.mean_step_iters,
        ));
    }
    md.push_str("\n> 注：`Raphaël (Deterministic Macro)` 为确定性白球静态宏路线（Step-0 离线解出固定 100% 成功宏后盲打执行，不响应状态球），因此在常规 4 球（`T1`）给出完整基线，高难与随机球轨道（`T2 / T2d / T3 / T3b / T4`）标注 `N/A`。\n");
    md
}
