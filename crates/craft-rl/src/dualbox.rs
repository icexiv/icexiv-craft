//! Timeless DualBox two-slot counterfactual Cosmic duty-action solver pool.
//!
//! Runs two persistent [`ExpertOnlineSolver`] slots (`slot 0 = b_low` save branch,
//! `slot 1 = b_high` spend branch) within the same single-step time budget (`35% / 65%`
//! split, e.g. `20ms -> 7ms + 13ms`), preserving each slot's persistent search tree and
//! deterministic seed across all steps of a craft.
//!
//! Automatically collapses to single-tree full-budget solving whenever `b_low == b_high`,
//! quality has already reached the craft's effective target (`quality >= goal_q`), or
//! mission-level scheduling is inactive.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use craft_sim::{ExpertAction, ExpertRecipeSpec, ExpertSim, ExpertState, UtilityWeights};

use crate::neural::MlpPolicyValueEvaluator;
use crate::solver::{
    CollectibleGoalMode, ExpertOnlineSolver, ExpertSolveOutput, ExpertSolverConfig,
    ExpertSolverEngine, SpeedPreferenceMode,
};

/// Default DualBox fraction of per-step `budget_ms` allocated to the `b_low` (save) slot.
/// Remainder (`65%`) goes to `b_high` (`20ms -> 7ms + 13ms`), keeping total latency unchanged.
pub const DEFAULT_DUALBOX_SAVE_RATIO: f32 = 0.35;

/// Default DualBox value-gain threshold `tau` on `V(b_high) - V(b_low)`.
pub const DEFAULT_DUALBOX_TAU: f32 = 0.12;

/// Multiplicative Bellman margin on chain intermediates (`P_inter(hi) * F_final(0) > P_inter(lo) * F_final(1) + eps`).
pub const CHAIN_BELLMAN_MARGIN: f32 = 0.01;

/// Cosmic duty action kind for DualBox charge injection.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum DualBoxDutyAction {
    StellarSteadyHand,
    MaterialMiracle,
    #[default]
    None,
}

impl DualBoxDutyAction {
    #[inline]
    pub const fn from_action(action: Option<ExpertAction>) -> Self {
        match action {
            Some(ExpertAction::StellarSteadyHand) => Self::StellarSteadyHand,
            Some(ExpertAction::MaterialMiracle) => Self::MaterialMiracle,
            _ => Self::None,
        }
    }

    #[inline]
    pub const fn from_spec(spec: &ExpertRecipeSpec) -> Self {
        if spec.stellar_steady_hand_charges > 0 {
            Self::StellarSteadyHand
        } else if spec.material_miracle_charges > 0 {
            Self::MaterialMiracle
        } else {
            Self::None
        }
    }

    #[inline]
    pub const fn to_action(self) -> Option<ExpertAction> {
        match self {
            Self::StellarSteadyHand => Some(ExpertAction::StellarSteadyHand),
            Self::MaterialMiracle => Some(ExpertAction::MaterialMiracle),
            Self::None => None,
        }
    }
}

/// Deterministic per-slot seed derived from `(craft_seed, slot_id)`.
/// Called only on craft start so each slot's persistent DAG transposition table stays warm.
#[inline]
pub const fn derive_dualbox_slot_seed(craft_seed: u64, slot_id: u8) -> u64 {
    let mut x = craft_seed ^ (slot_id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
pub fn set_spec_duty_charges(
    spec: &mut ExpertRecipeSpec,
    duty_action: DualBoxDutyAction,
    charges: u8,
) {
    match duty_action {
        DualBoxDutyAction::StellarSteadyHand => {
            spec.stellar_steady_hand_charges = charges;
            spec.material_miracle_charges = 0;
        }
        DualBoxDutyAction::MaterialMiracle => {
            spec.material_miracle_charges = charges;
            spec.stellar_steady_hand_charges = 0;
        }
        DualBoxDutyAction::None => {}
    }
}

#[inline]
pub fn clone_spec_with_duty_charges(
    spec: &ExpertRecipeSpec,
    duty_action: DualBoxDutyAction,
    charges: u8,
) -> ExpertRecipeSpec {
    let mut s = spec.clone();
    set_spec_duty_charges(&mut s, duty_action, charges);
    s
}

#[inline]
pub fn clone_state_with_duty_charges(
    state: &ExpertState,
    duty_action: DualBoxDutyAction,
    charges: u8,
) -> ExpertState {
    let mut st = *state;
    match duty_action {
        DualBoxDutyAction::StellarSteadyHand => {
            st.steady_hand_charges = charges;
            st.material_miracle_charges = 0;
        }
        DualBoxDutyAction::MaterialMiracle => {
            st.material_miracle_charges = charges;
            st.steady_hand_charges = 0;
        }
        DualBoxDutyAction::None => {}
    }
    st
}

/// Complete zero-shot NN calibration cache key preventing cross-profile (`1.75x`/specialist)
/// and cross-target (lowered collectable deficit tiers) cache collisions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DualBoxCalibKey {
    pub recipe_id: u32,
    pub duty_action: DualBoxDutyAction,
    pub base_progress: u32,
    pub base_quality: u32,
    pub max_cp: u16,
    pub specialist: bool,
    pub splendorous_good_bonus: bool,
    pub quality_tiers: [u32; 3],
    pub utility_w_hq_bits: u32,
    pub utility_w_tiers_bits: [u32; 3],
    pub charges: u8,
    pub model_ptr: usize,
}

impl DualBoxCalibKey {
    pub fn from_spec(
        spec: &ExpertRecipeSpec,
        duty_action: DualBoxDutyAction,
        charges: u8,
        model_ptr: usize,
    ) -> Self {
        let uw = spec.effective_utility_weights();
        Self {
            recipe_id: spec.recipe_id.unwrap_or(0),
            duty_action,
            base_progress: spec.base_progress,
            base_quality: spec.base_quality,
            max_cp: spec.max_cp,
            specialist: spec.specialist,
            splendorous_good_bonus: spec.splendorous_good_bonus,
            quality_tiers: spec.effective_quality_tiers(),
            utility_w_hq_bits: uw.w_hq.to_bits(),
            utility_w_tiers_bits: [
                uw.w_tiers[0].to_bits(),
                uw.w_tiers[1].to_bits(),
                uw.w_tiers[2].to_bits(),
            ],
            charges,
            model_ptr,
        }
    }
}

/// Run a single zero-shot NN leaf evaluation (`< 25 us`) at the opening state of `spec` with
/// `charges` of `duty_action`, returning `(max_quality_prob, expected_steps)`.
pub fn estimate_recipe_nn_zero_shot(
    base_spec: &ExpertRecipeSpec,
    duty_action: DualBoxDutyAction,
    charges: u8,
    neural: &MlpPolicyValueEvaluator,
) -> (f32, f32) {
    let spec_c = clone_spec_with_duty_charges(base_spec, duty_action, charges);
    let init_state = ExpertState::initial(&spec_c);
    let legal = ExpertSim::legal_actions(&init_state, &spec_c);
    let eval = neural.evaluate_detailed_with_speed(&init_state, &spec_c, &legal, 0.0);
    (
        eval.max_quality_prob.clamp(0.0, 1.0),
        eval.expected_steps.unwrap_or(30.0).clamp(8.0, 70.0),
    )
}

/// Evaluate whether `b_high` should be chosen over `b_low` from the two counterfactual search outputs.
///
/// - Chain intermediates (`chain_future_final_probs = Some((f_final_0, f_final_1))`):
///   multiplicative Bellman `P_inter(b_high) * F_final(0) > P_inter(b_low) * F_final(1) + 0.01`.
/// - All other archetypes: `V_high - V_low >= dualbox_tau`, where `V = max(max_quality_prob, win_prob)`.
#[inline]
pub fn decide_dual_slot_choice(
    out_low: &ExpertSolveOutput,
    out_high: &ExpertSolveOutput,
    dualbox_tau: f32,
    chain_future_final_probs: Option<(f32, f32)>,
) -> bool {
    if let Some((f_final_0, f_final_1)) = chain_future_final_probs {
        let p_low = out_low.predicted_max_quality_prob.clamp(0.0, 1.0);
        let p_high = out_high.predicted_max_quality_prob.clamp(0.0, 1.0);
        let lhs = p_high * f_final_0;
        let rhs = p_low * f_final_1;
        return lhs > rhs + CHAIN_BELLMAN_MARGIN;
    }

    let v_low = out_low.predicted_max_quality_prob.max(out_low.win_prob);
    let v_high = out_high.predicted_max_quality_prob.max(out_high.win_prob);
    (v_high - v_low) >= dualbox_tau
}

/// Compute timeless `(b_low, b_high, tau)` for a `Mastery3Stage` craft using cached zero-shot NN
/// estimates `(p1, p2)` at craft start — zero countdown, zero rough time estimation.
///
/// Key principles:
/// - Never hoard down to `0` charges when `pool_at_start >= 1`: every `Mastery3Stage` mission
///   provides roughly `>= 1` charge per craft across Stage 1/2/3 refunds (`U1395`: 6, `U1396`: 12,
///   `U1397`: 8), and spending 1 charge speeds up `U1395`/`U1396` crafts while `U1397` naturally
///   skips unhelpful uses inside the solver.
/// - High gear (`p(1) >= 0.91`): 1 charge already clears/maxes reliably, so use `(1, 1)` (full
///   single-tree budget, zero 7ms/13ms split overhead, zero 2nd-charge GCD waste).
/// - Mid/low gear (`p(1) < 0.91`): 1 charge risks failing a gate or missing max quality, so open
///   `(1, 2)` (or `(2, 3)` when `p(2) < 0.75` and pool allows), letting DualBox spend an extra
///   charge iff `V(b_high) - V(b_low) >= tau`.
pub fn refine_mastery3_bracket_from_probs(
    stage_idx: u8,
    pool_at_start: u8,
    p1: f32,
    p2: Option<f32>,
) -> (u8, u8, f32) {
    if pool_at_start == 0 {
        return (0, 0, DEFAULT_DUALBOX_TAU);
    }
    if pool_at_start == 1 {
        return (1, 1, DEFAULT_DUALBOX_TAU);
    }

    if p1 >= 0.91 {
        // High gear: 1 charge is already reliable -> single-tree full budget `(1, 1)`.
        return (1, 1, DEFAULT_DUALBOX_TAU);
    }

    if stage_idx < 2 {
        // Stage 1 (1.0x) & Stage 2 (1.5x) gate crafts on mid/low gear:
        if pool_at_start >= 3 && p2.is_some_and(|v| v < 0.75) {
            (2, 3, 0.08)
        } else {
            (1, 2, 0.08)
        }
    } else {
        // Stage 3 (2.0x harvest, no further charge refunds) on mid/low gear:
        if pool_at_start >= 5 && p2.is_some_and(|v| v < 0.75) {
            (2, 3, 0.08)
        } else {
            (1, 2, 0.10)
        }
    }
}

/// Output of one DualBox-managed solve step.
#[derive(Debug, Clone)]
pub struct DualBoxSolveOutput {
    pub output: ExpertSolveOutput,
    /// `true` iff both `b_low` and `b_high` slots were evaluated this step.
    pub used_dual_box: bool,
    /// Effective duty charge budget selected for this step (`rem_low` or `rem_high`).
    pub chosen_charges: u8,
    /// Counterfactual value of the `b_low` slot (populated when `used_dual_box == true`).
    pub v_low: Option<f32>,
    /// Counterfactual value of the `b_high` slot (populated when `used_dual_box == true`).
    pub v_high: Option<f32>,
}

struct CachedSlotSolver {
    engine: ExpertSolverEngine,
    model_ptr: usize,
    budget_ms: u64,
    num_threads: usize,
    top_k: usize,
    speed_sig: (bool, u32),
    collectible_goal_mode: CollectibleGoalMode,
    solver: ExpertOnlineSolver,
}

impl CachedSlotSolver {
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn matches(
        &self,
        engine: ExpertSolverEngine,
        model_ptr: usize,
        budget_ms: u64,
        num_threads: usize,
        top_k: usize,
        speed_sig: (bool, u32),
        collectible_goal_mode: CollectibleGoalMode,
    ) -> bool {
        self.engine == engine
            && self.model_ptr == model_ptr
            && self.budget_ms == budget_ms
            && self.num_threads == num_threads
            && self.top_k == top_k
            && self.speed_sig == speed_sig
            && self.collectible_goal_mode == collectible_goal_mode
    }
}

/// Persistent two-slot solver pool (`slot 0 = low/primary`, `slot 1 = high`) plus zero-shot NN
/// calibration cache.
///
/// Seeds are updated ONLY on [`Self::begin_craft`], never mid-craft, keeping `PersistentRlTree`
/// transposition table hits and zero-debt Adaptive Time Management (`time_bank_ms`) intact.
pub struct DualBoxSolverPool {
    craft_seed: u64,
    slots: [Option<CachedSlotSolver>; 2],
    calib_cache: HashMap<DualBoxCalibKey, (f32, f32)>,
}

impl DualBoxSolverPool {
    pub fn new(initial_seed: u64) -> Self {
        Self {
            craft_seed: initial_seed,
            slots: [None, None],
            calib_cache: HashMap::new(),
        }
    }

    /// Reset search caches of both slots at a craft boundary and rotate deterministic slot seeds.
    pub fn begin_craft(&mut self, craft_seed: u64) {
        self.craft_seed = craft_seed;
        for (idx, slot) in self.slots.iter_mut().enumerate() {
            if let Some(entry) = slot {
                entry.solver.reset_search_cache();
                entry
                    .solver
                    .set_seed(derive_dualbox_slot_seed(craft_seed, idx as u8));
            }
        }
    }

    /// Clear search trees of both slots without altering seeds or dropping allocated arenas.
    pub fn reset_search_cache(&self) {
        for entry in self.slots.iter().flatten() {
            entry.solver.reset_search_cache();
        }
    }

    /// Cached zero-shot NN calibration (`< 25 us` on miss, `0 us` on hit).
    pub fn estimate_recipe_nn(
        &mut self,
        base_spec: &ExpertRecipeSpec,
        duty_action: DualBoxDutyAction,
        charges: u8,
        neural: &Arc<MlpPolicyValueEvaluator>,
    ) -> (f32, f32) {
        let model_ptr = Arc::as_ptr(neural) as usize;
        let key = DualBoxCalibKey::from_spec(base_spec, duty_action, charges, model_ptr);
        if let Some(&cached) = self.calib_cache.get(&key) {
            return cached;
        }
        let res = estimate_recipe_nn_zero_shot(base_spec, duty_action, charges, neural);
        if self.calib_cache.len() >= 256 {
            self.calib_cache.clear();
        }
        self.calib_cache.insert(key, res);
        res
    }

    /// Compute cached chain Final probabilities `(F_final(0), F_final(1))` in `< 50 us`.
    pub fn calibrate_chain_final_probs(
        &mut self,
        final_spec: &ExpertRecipeSpec,
        duty_action: DualBoxDutyAction,
        is_normal_hq_final: bool,
        neural: &Arc<MlpPolicyValueEvaluator>,
    ) -> (f32, f32) {
        let mut eval_spec = final_spec.clone();
        if is_normal_hq_final {
            eval_spec.target_quality = None;
            eval_spec.quality_tiers = [eval_spec.max_quality; 3];
            eval_spec.utility_weights = UtilityWeights::hq_with_full_bonus(0.25);
        }
        let (f0, _) = self.estimate_recipe_nn(&eval_spec, duty_action, 0, neural);
        let (f1, _) = self.estimate_recipe_nn(&eval_spec, duty_action, 1, neural);
        let f0 = f0.max(0.01);
        let f1 = f1.max(f0);
        (f0, f1)
    }

    /// Refine a `Mastery3Stage` craft's `(b_low, b_high, tau)` using zero-shot NN calibration
    /// (falls back cleanly when `neural` is `None`).
    pub fn refine_mastery3_bracket(
        &mut self,
        stage_idx: u8,
        pool_at_start: u8,
        base_spec: &ExpertRecipeSpec,
        duty_action: DualBoxDutyAction,
        neural: Option<&Arc<MlpPolicyValueEvaluator>>,
    ) -> (u8, u8, f32) {
        if pool_at_start == 0 {
            return (0, 0, DEFAULT_DUALBOX_TAU);
        }
        if pool_at_start == 1 {
            return (1, 1, DEFAULT_DUALBOX_TAU);
        }
        let Some(net) = neural else {
            // Heuristic fallback without NN weights: `(1, 2)` on S1/S2 if pool >= 3, else `(1, 1)`.
            return if stage_idx < 2 && pool_at_start >= 3 {
                (1, 2, 0.08)
            } else {
                (1, 1, DEFAULT_DUALBOX_TAU)
            };
        };
        let (p1, _) = self.estimate_recipe_nn(base_spec, duty_action, 1, net);
        let p2 = if pool_at_start >= 3 && p1 < 0.91 {
            Some(self.estimate_recipe_nn(base_spec, duty_action, 2, net).0)
        } else {
            None
        };
        refine_mastery3_bracket_from_probs(stage_idx, pool_at_start, p1, p2)
    }

    /// Solve on a single slot (`0` or `1`) without mutating its seed mid-craft.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_slot(
        &mut self,
        slot_id: u8,
        engine: ExpertSolverEngine,
        neural: Option<Arc<MlpPolicyValueEvaluator>>,
        budget_ms: u64,
        num_threads: usize,
        top_k: usize,
        speed_preference: SpeedPreferenceMode,
        collectible_goal_mode: CollectibleGoalMode,
        state: &ExpertState,
        spec: &ExpertRecipeSpec,
        cancel_flag: Option<&AtomicBool>,
    ) -> ExpertSolveOutput {
        let idx = usize::from(slot_id.min(1));
        let model_ptr = neural.as_ref().map_or(0usize, |m| Arc::as_ptr(m) as usize);
        let norm_speed = speed_preference.normalized();
        let speed_sig = norm_speed.signature_bits();
        let threads = num_threads.max(1);
        let top_k = top_k.max(1);

        let need_build = !matches!(
            &self.slots[idx],
            Some(existing)
                if existing.matches(
                    engine,
                    model_ptr,
                    budget_ms,
                    threads,
                    top_k,
                    speed_sig,
                    collectible_goal_mode,
                )
        );
        if need_build {
            let seed = derive_dualbox_slot_seed(self.craft_seed, idx as u8);
            self.slots[idx] = Some(CachedSlotSolver {
                engine,
                model_ptr,
                budget_ms,
                num_threads: threads,
                top_k,
                speed_sig,
                collectible_goal_mode,
                solver: ExpertOnlineSolver::with_engine(
                    engine,
                    neural,
                    ExpertSolverConfig {
                        budget_ms,
                        num_threads: threads,
                        top_k,
                        seed,
                        speed_preference: norm_speed,
                        collectible_goal_mode,
                        ..ExpertSolverConfig::default()
                    },
                ),
            });
        }
        self.slots[idx]
            .as_ref()
            .expect("slot initialized")
            .solver
            .solve_with_cancel(state, spec, cancel_flag)
    }

    /// Execute one DualBox step comparing `rem_low` (`slot 0`) vs `rem_high` (`slot 1`).
    ///
    /// Automatically collapses to single-tree full `budget_ms` on `slot 0` when:
    /// - `rem_low >= rem_high`, OR
    /// - `duty_action == DualBoxDutyAction::None`, OR
    /// - quality has already met the craft's effective target (`goal_q == 0 || state.quality >= goal_q`), OR
    /// - `budget_ms <= 1`.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_dualbox_step(
        &mut self,
        state: &ExpertState,
        spec: &ExpertRecipeSpec,
        duty_action: DualBoxDutyAction,
        rem_low: u8,
        rem_high: u8,
        dualbox_tau: f32,
        chain_future_final_probs: Option<(f32, f32)>,
        engine: ExpertSolverEngine,
        neural: Option<Arc<MlpPolicyValueEvaluator>>,
        budget_ms: u64,
        num_threads: usize,
        top_k: usize,
        speed_preference: SpeedPreferenceMode,
        collectible_goal_mode: CollectibleGoalMode,
        cancel_flag: Option<&AtomicBool>,
    ) -> DualBoxSolveOutput {
        let lo = rem_low.min(rem_high);
        let hi = rem_high;

        let goal_q = spec
            .effective_utility_weights()
            .effective_max_quality_goal(spec, spec.effective_quality_tiers());
        let goal_already_met = goal_q == 0 || state.quality >= goal_q;

        if duty_action == DualBoxDutyAction::None || lo == hi || goal_already_met || budget_ms <= 1
        {
            let b = if goal_already_met { lo } else { hi };
            let st_b = clone_state_with_duty_charges(state, duty_action, b);
            let sp_b = clone_spec_with_duty_charges(spec, duty_action, b);
            let output = self.solve_slot(
                0,
                engine,
                neural,
                budget_ms,
                num_threads,
                top_k,
                speed_preference,
                collectible_goal_mode,
                &st_b,
                &sp_b,
                cancel_flag,
            );
            return DualBoxSolveOutput {
                output,
                used_dual_box: false,
                chosen_charges: b,
                v_low: None,
                v_high: None,
            };
        }

        // Strict budget split: `save_ms + spend_ms == budget_ms` (e.g. 20ms -> 7ms + 13ms).
        let save_ms = (((budget_ms as f32) * DEFAULT_DUALBOX_SAVE_RATIO).round() as u64)
            .clamp(1, budget_ms.saturating_sub(1).max(1));
        let spend_ms = budget_ms.saturating_sub(save_ms).max(1);

        let st_low = clone_state_with_duty_charges(state, duty_action, lo);
        let sp_low = clone_spec_with_duty_charges(spec, duty_action, lo);
        let out_low = self.solve_slot(
            0,
            engine,
            neural.clone(),
            save_ms,
            num_threads,
            top_k,
            speed_preference,
            collectible_goal_mode,
            &st_low,
            &sp_low,
            cancel_flag,
        );
        if cancel_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
            return DualBoxSolveOutput {
                output: out_low,
                used_dual_box: false,
                chosen_charges: lo,
                v_low: None,
                v_high: None,
            };
        }

        let st_high = clone_state_with_duty_charges(state, duty_action, hi);
        let sp_high = clone_spec_with_duty_charges(spec, duty_action, hi);
        let out_high = self.solve_slot(
            1,
            engine,
            neural,
            spend_ms,
            num_threads,
            top_k,
            speed_preference,
            collectible_goal_mode,
            &st_high,
            &sp_high,
            cancel_flag,
        );

        let v_low = out_low.predicted_max_quality_prob.max(out_low.win_prob);
        let v_high = out_high.predicted_max_quality_prob.max(out_high.win_prob);
        let total_sims = out_low.simulations.saturating_add(out_high.simulations);
        let total_ms = out_low.elapsed_ms.saturating_add(out_high.elapsed_ms);
        let total_us = out_low.elapsed_us.saturating_add(out_high.elapsed_us);

        let choose_high =
            decide_dual_slot_choice(&out_low, &out_high, dualbox_tau, chain_future_final_probs);
        let (mut chosen, chosen_charges) = if choose_high {
            (out_high, hi)
        } else {
            (out_low, lo)
        };
        chosen.simulations = total_sims;
        chosen.elapsed_ms = total_ms;
        chosen.elapsed_us = total_us;

        DualBoxSolveOutput {
            output: chosen,
            used_dual_box: true,
            chosen_charges,
            v_low: Some(v_low),
            v_high: Some(v_high),
        }
    }

    #[cfg(test)]
    pub fn slot_seed(&self, slot_id: u8) -> Option<u64> {
        self.slots[usize::from(slot_id.min(1))]
            .as_ref()
            .map(|e| e.solver.config().seed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use craft_sim::{CrafterProfile, damaged_waterway_component_preset};

    fn make_out(p_max: f32) -> ExpertSolveOutput {
        ExpertSolveOutput {
            recommendations: Vec::new(),
            simulations: 100,
            elapsed_ms: 10,
            in_deterministic_kill_zone: false,
            engine_used: ExpertSolverEngine::RlPuct,
            elapsed_us: 10_000,
            win_prob: p_max,
            predicted_completion_prob: p_max,
            predicted_max_quality_prob: p_max,
            expected_remaining_steps: Some(20.0),
            effective_speed_pref: 0.0,
            effective_lambda: 0.0005,
            auto_stance_label: String::new(),
        }
    }

    fn sample_spec() -> ExpertRecipeSpec {
        let prof = CrafterProfile {
            level: 100,
            craftsmanship: 5800,
            control: 5600,
            cp: 770,
            ..CrafterProfile::default()
        };
        let mut spec = damaged_waterway_component_preset(&prof);
        spec.stellar_steady_hand_charges = 2;
        spec.target_quality = Some(spec.max_quality);
        spec
    }

    #[test]
    fn decide_dual_slot_choice_supports_tau_and_chain_multiplicative_bellman() {
        // Standard tau threshold
        assert!(!decide_dual_slot_choice(
            &make_out(0.80),
            &make_out(0.90),
            0.12,
            None
        ));
        assert!(decide_dual_slot_choice(
            &make_out(0.75),
            &make_out(0.90),
            0.12,
            None
        ));

        // Chain multiplicative Bellman: P_inter(hi) * F_final(0) > P_inter(lo) * F_final(1) + 0.01
        // Safe intermediate (0.90 vs 0.98) with hard final (0.40 vs 0.85) -> SAVE!
        assert!(!decide_dual_slot_choice(
            &make_out(0.90),
            &make_out(0.98),
            0.10,
            Some((0.40, 0.85))
        ));
        // Endangered intermediate (0.30 vs 0.88) -> 0.88*0.40=0.352 > 0.30*0.85=0.255 -> SPEND!
        assert!(decide_dual_slot_choice(
            &make_out(0.30),
            &make_out(0.88),
            0.25,
            Some((0.40, 0.85))
        ));
    }

    #[test]
    fn refine_mastery3_bracket_adapts_timelessly_across_gear_tiers() {
        // High gear (p1 = 0.94 >= 0.91): single-tree full-budget (1, 1) across all stages (no hoarding or GCD waste)
        assert_eq!(
            refine_mastery3_bracket_from_probs(0, 4, 0.94, None),
            (1, 1, DEFAULT_DUALBOX_TAU)
        );
        assert_eq!(
            refine_mastery3_bracket_from_probs(1, 4, 0.94, None),
            (1, 1, DEFAULT_DUALBOX_TAU)
        );
        assert_eq!(
            refine_mastery3_bracket_from_probs(2, 4, 0.94, None),
            (1, 1, DEFAULT_DUALBOX_TAU)
        );
        assert_eq!(
            refine_mastery3_bracket_from_probs(2, 8, 0.94, None),
            (1, 1, DEFAULT_DUALBOX_TAU)
        );

        // Mid gear (p1 = 0.80, p2 = 0.90): opens (1, 2) without ever dropping b_low to 0
        assert_eq!(
            refine_mastery3_bracket_from_probs(0, 2, 0.80, Some(0.90)),
            (1, 2, 0.08)
        );
        assert_eq!(
            refine_mastery3_bracket_from_probs(2, 4, 0.80, Some(0.90)),
            (1, 2, 0.10)
        );
        // Low gear (p1 = 0.45, p2 = 0.65, rem = 4): Stage 1/2 opens (2, 3)
        assert_eq!(
            refine_mastery3_bracket_from_probs(0, 4, 0.45, Some(0.65)),
            (2, 3, 0.08)
        );
    }

    #[test]
    fn dualbox_pool_preserves_slot_seeds_and_collapses_when_goal_met_or_equal_bracket() {
        let spec = sample_spec();
        let state = ExpertState::initial(&spec);
        let mut pool = DualBoxSolverPool::new(12345);

        // DualBox active (0 vs 1): runs both slots with distinct stable seeds
        let res1 = pool.solve_dualbox_step(
            &state,
            &spec,
            DualBoxDutyAction::StellarSteadyHand,
            0,
            1,
            0.12,
            None,
            ExpertSolverEngine::HeuristicMcts,
            None,
            10,
            1,
            3,
            SpeedPreferenceMode::Auto,
            CollectibleGoalMode::MultiTier,
            None,
        );
        assert!(res1.used_dual_box);
        assert!(res1.v_low.is_some() && res1.v_high.is_some());
        let s0 = pool.slot_seed(0).expect("slot 0");
        let s1 = pool.slot_seed(1).expect("slot 1");
        assert_ne!(s0, s1);

        // Second step in same craft keeps exact same seeds
        let _ = pool.solve_dualbox_step(
            &state,
            &spec,
            DualBoxDutyAction::StellarSteadyHand,
            0,
            1,
            0.12,
            None,
            ExpertSolverEngine::HeuristicMcts,
            None,
            10,
            1,
            3,
            SpeedPreferenceMode::Auto,
            CollectibleGoalMode::MultiTier,
            None,
        );
        assert_eq!(pool.slot_seed(0), Some(s0));
        assert_eq!(pool.slot_seed(1), Some(s1));

        // Equal bracket (1, 1) collapses to single-tree fast path
        let res_eq = pool.solve_dualbox_step(
            &state,
            &spec,
            DualBoxDutyAction::StellarSteadyHand,
            1,
            1,
            0.12,
            None,
            ExpertSolverEngine::HeuristicMcts,
            None,
            10,
            1,
            3,
            SpeedPreferenceMode::Auto,
            CollectibleGoalMode::MultiTier,
            None,
        );
        assert!(!res_eq.used_dual_box);
        assert_eq!(res_eq.chosen_charges, 1);

        // Goal already met collapses to single-tree with b_low
        let mut met_state = state;
        met_state.quality = spec.max_quality;
        let res_met = pool.solve_dualbox_step(
            &met_state,
            &spec,
            DualBoxDutyAction::StellarSteadyHand,
            0,
            1,
            0.12,
            None,
            ExpertSolverEngine::HeuristicMcts,
            None,
            10,
            1,
            3,
            SpeedPreferenceMode::Auto,
            CollectibleGoalMode::MultiTier,
            None,
        );
        assert!(!res_met.used_dual_box);
        assert_eq!(res_met.chosen_charges, 0);

        // New craft rotates deterministic slot seeds
        pool.begin_craft(99999);
        assert_ne!(pool.slot_seed(0), Some(s0));
        assert_eq!(pool.slot_seed(0), Some(derive_dualbox_slot_seed(99999, 0)));
    }
}
