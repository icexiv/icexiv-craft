//! Exact worst-case robust macro state machine (`RobustState`) and orb capability analysis.
//!
//! Models every legal orb trajectory simultaneously with zero false positives:
//! - Standard 4-state (`Flag = 15`): exact 3-state `(q_n, q_e, q_p)` tracking with
//!   `StandardMarkov` vs `LegacyIid` transition semantics and 0-step non-orb-rolling invariance.
//! - Special-orb recipes (`Malleable`, `Primed`, `Sturdy`, `Robust`): full L1–L4 interval guards:
//!   - **L1**: `fa_min_turns` / `fa_max_turns` / `fa_for_prog_max_turns` split tracking so a
//!     `Malleable` clamp on the `prog_max` branch consumes `FinalAppraisal` without allowing a
//!     subsequent premature completion.
//!   - **L2**: `wn_max` / `inno_max` (`+2` under `Primed`) locking `PrudentSynthesis`,
//!     `PrudentTouch`, and `QuickInnovation` while any trajectory may still have the buff active.
//!   - **L3**: `ven_max` / `fa_max_turns` (`+2` under `Primed`) bounding max progress gain and
//!     forbidding ambiguous completion while any trajectory may still be clamped by `FinalAppraisal`.
//!   - **L4**: Full-potency `Groundwork` upper bound on non-finishing steps whenever `Sturdy`,
//!     `Robust`, or `Primed` may leave extra durability on an alternate trajectory.

use craft_sim::{
    CraftCondition, ExpertAction, ExpertBuffs, ExpertCombo, ExpertRecipeSpec, ExpertSim,
    ExpertState, OrbTransitionModel,
};

use super::export::macro_wait_seconds;

/// Sentinel quality value representing an unreachable orb branch (e.g., `Poor` on Step 2).
pub const ROBUST_INF_QUALITY: u32 = u32::MAX;

/// Candidate deterministic macro actions ordered for search expansion.
pub const MACRO_CANDIDATE_ACTIONS: [ExpertAction; 34] = [
    ExpertAction::TrainedEye,
    ExpertAction::MuscleMemory,
    ExpertAction::Reflect,
    ExpertAction::Veneration,
    ExpertAction::Innovation,
    ExpertAction::GreatStrides,
    ExpertAction::Manipulation,
    ExpertAction::WasteNot,
    ExpertAction::WasteNot2,
    ExpertAction::TrainedPerfection,
    ExpertAction::FinalAppraisal,
    ExpertAction::QuickInnovation,
    ExpertAction::HeartAndSoul,
    ExpertAction::StellarSteadyHand,
    ExpertAction::MasterMend,
    ExpertAction::ImmaculateMend,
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
    ExpertAction::Observe,
    // Conditionally 100% deterministic only under HeartAndSoul or StellarSteadyHand:
    ExpertAction::IntensiveSynthesis,
    ExpertAction::PreciseTouch,
    ExpertAction::RapidSynthesis,
    ExpertAction::HastyTouch,
];

/// Recipe orb capabilities extracted from [`ExpertRecipeSpec::conditions`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OrbCaps {
    /// Whether `Excellent` or `Poor` conditions can occur (e.g., Standard `Flag = 15`).
    pub has_excellent_poor: bool,
    /// Whether orb transitions follow `StandardMarkov` (Excellent only from Normal, Poor only after Excellent).
    pub is_standard_markov: bool,
    /// Whether `Malleable` (1.5x progress) can occur.
    pub has_malleable: bool,
    /// Whether `Primed` (+2 buff duration) can occur.
    pub has_primed: bool,
    /// Whether `Sturdy` or `Robust` (halved durability loss) can occur.
    pub has_sturdy_or_robust: bool,
}

impl OrbCaps {
    /// Extracts exact orb capabilities from a recipe specification.
    pub fn from_spec(spec: &ExpertRecipeSpec) -> Self {
        let flag = spec.conditions.source_flag.unwrap_or(0);
        let has_excellent_poor = (flag & ((1 << 2) | (1 << 3))) != 0
            || spec.conditions.prob_of(CraftCondition::Excellent) > 1e-6
            || spec.conditions.prob_of(CraftCondition::Poor) > 1e-6;
        let is_standard_markov = matches!(
            spec.conditions.transition_model,
            OrbTransitionModel::StandardMarkov { .. }
        );
        let has_malleable =
            (flag & (1 << 7)) != 0 || spec.conditions.prob_of(CraftCondition::Malleable) > 1e-6;
        let has_primed =
            (flag & (1 << 8)) != 0 || spec.conditions.prob_of(CraftCondition::Primed) > 1e-6;
        let has_sturdy_or_robust = (flag & ((1 << 5) | (1 << 10))) != 0
            || spec.conditions.prob_of(CraftCondition::Sturdy) > 1e-6
            || spec.conditions.prob_of(CraftCondition::Robust) > 1e-6;
        Self {
            has_excellent_poor,
            is_standard_markov,
            has_malleable,
            has_primed,
            has_sturdy_or_robust,
        }
    }
}

/// Exact worst-case & interval-bounded state across all legal orb trajectories.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RobustState {
    pub step: u16,
    pub dur_min: u16,
    pub cp_min: u16,
    pub prog_min: u32,
    pub prog_max: u32,
    /// Exact worst-case quality entering the current step conditioned on orb ∈ `{Normal, Excellent, Poor}`.
    /// For non-`Flag = 15` recipes (no Excellent/Poor), `q_e = q_p = ROBUST_INF_QUALITY` and `q_n` is exact min quality.
    pub q_n: u32,
    pub q_e: u32,
    pub q_p: u32,
    pub inner_quiet: u8,
    pub combo: ExpertCombo,
    pub expedience: bool,
    pub muscle_memory: u8,
    pub ven_min: u8,
    pub ven_max: u8,
    pub inno_min: u8,
    pub inno_max: u8,
    pub gs_min: u8,
    pub wn_min: u8,
    pub wn_max: u8,
    pub manip_min: u8,
    /// L1 & L3: `fa_min_turns` = min turns remaining on the `prog_min` path;
    /// `fa_max_turns` = max turns remaining on any path (must be `0` on guaranteed completion);
    /// `fa_for_prog_max_turns` = turns remaining on the `prog_max` path (clears on clamp).
    pub fa_min_turns: u8,
    pub fa_max_turns: u8,
    pub fa_for_prog_max_turns: u8,
    pub tp_avail: bool,
    pub tp_active: bool,
    pub hs_avail: bool,
    pub hs_active: bool,
    pub qi_avail: bool,
    pub ssh_left_min: u8,
    pub ssh_charges: u8,
    /// Accumulated real-game macro wait seconds (`macro_wait_seconds`).
    pub secs_used: u16,
    /// Consecutive 0-step action count (guards against infinite 0-step chains).
    pub zero_step_streak: u8,
    /// Whether this craft has guaranteed completion with `final_q_worst >= goal_q` across all trajectories.
    pub completed: bool,
    /// Exact worst-case final quality once `completed == true`.
    pub final_q_worst: u32,
}

impl RobustState {
    /// Creates the Step-1 initial [`RobustState`] for `spec` with optional `initial_quality`.
    pub fn initial(spec: &ExpertRecipeSpec, initial_quality: u32) -> Self {
        let init_q = initial_quality.min(spec.max_quality);
        Self {
            step: 1,
            dur_min: spec.max_durability,
            cp_min: spec.max_cp,
            prog_min: 0,
            prog_max: 0,
            q_n: init_q,
            q_e: ROBUST_INF_QUALITY,
            q_p: ROBUST_INF_QUALITY,
            inner_quiet: 0,
            combo: ExpertCombo::None,
            expedience: false,
            muscle_memory: 0,
            ven_min: 0,
            ven_max: 0,
            inno_min: 0,
            inno_max: 0,
            gs_min: 0,
            wn_min: 0,
            wn_max: 0,
            manip_min: 0,
            fa_min_turns: 0,
            fa_max_turns: 0,
            fa_for_prog_max_turns: 0,
            tp_avail: spec.job_level >= 100,
            tp_active: false,
            hs_avail: spec.specialist && spec.job_level >= 86,
            hs_active: false,
            qi_avail: spec.specialist && spec.job_level >= 96,
            ssh_left_min: 0,
            ssh_charges: spec.stellar_steady_hand_charges,
            secs_used: 0,
            zero_step_streak: 0,
            completed: false,
            final_q_worst: init_q,
        }
    }

    /// Returns the guaranteed worst-case quality across all reachable orb states.
    #[inline]
    pub fn q_worst(&self) -> u32 {
        if self.completed {
            self.final_q_worst
        } else {
            self.q_n.min(self.q_e).min(self.q_p)
        }
    }

    /// Constructs the worst-case [`ExpertState`] (fixed `Normal`, `prog_min`, `dur_min`, `cp_min`,
    /// `q_worst`) for `ProgressFinishOracle` and optional [`super::AfterstateScorer`] hooks.
    pub fn to_worst_expert_state(&self) -> ExpertState {
        ExpertState {
            step: self.step,
            durability: self.dur_min,
            progress: self.prog_min,
            quality: self.q_worst(),
            cp: self.cp_min,
            condition: CraftCondition::Normal,
            buffs: ExpertBuffs {
                inner_quiet: self.inner_quiet,
                waste_not: self.wn_min,
                innovation: self.inno_min,
                veneration: self.ven_min,
                great_strides: self.gs_min,
                muscle_memory: self.muscle_memory,
                manipulation: self.manip_min,
                final_appraisal: self.fa_max_turns,
                combo: self.combo,
                expedience: self.expedience,
                trained_perfection_available: self.tp_avail,
                trained_perfection_active: self.tp_active,
                heart_and_soul_available: self.hs_avail,
                heart_and_soul_active: self.hs_active,
                quick_innovation_available: self.qi_avail,
                careful_observation_charges: 0,
            },
            steady_hand_left: self.ssh_left_min,
            steady_hand_charges: self.ssh_charges,
            material_miracle_left: 0,
            material_miracle_charges: 0,
        }
    }

    /// Worst-case CP cost (ignores `Pliant`).
    #[inline]
    pub fn worst_cp_cost(&self, action: ExpertAction) -> u16 {
        let s = self.to_worst_expert_state();
        ExpertSim::cp_cost(&s, action)
    }

    /// Worst-case durability cost (ignores `Sturdy`/`Robust`, uses `wn_min`).
    #[inline]
    pub fn worst_dur_cost(&self, action: ExpertAction) -> u16 {
        let s = self.to_worst_expert_state();
        ExpertSim::durability_cost(&s, action)
    }

    /// Strict unconditional legality across ALL legal orb trajectories (enforces L2 `wn_max`/`inno_max`).
    pub fn is_strictly_legal(&self, spec: &ExpertRecipeSpec, action: ExpertAction) -> bool {
        if self.completed || self.dur_min == 0 {
            return false;
        }
        if spec.job_level < action.level_requirement() {
            return false;
        }
        if !action.advances_step() && self.zero_step_streak >= 2 {
            return false;
        }
        if self.worst_cp_cost(action) > self.cp_min {
            return false;
        }
        // Only 100%-success deterministic actions are allowed (SSH raises Rapid/Hasty/Daring to 100%).
        let sr = action.success_rate_with_steady_hand(CraftCondition::Normal, self.ssh_left_min);
        if sr < 100 {
            return false;
        }

        match action {
            ExpertAction::MuscleMemory | ExpertAction::Reflect => self.step == 1,
            ExpertAction::TrainedEye => {
                self.step == 1
                    && !spec.is_expert
                    && spec.recipe_job_level > 0
                    && spec.job_level >= spec.recipe_job_level.saturating_add(10)
            }
            ExpertAction::Manipulation => spec.manipulation_unlocked,
            // L2: must guarantee waste_not == 0 even if WasteNot landed on Primed (+2 turns).
            ExpertAction::PrudentSynthesis | ExpertAction::PrudentTouch => self.wn_max == 0,
            ExpertAction::RefinedTouch => self.combo == ExpertCombo::BasicTouch,
            ExpertAction::ByregotsBlessing => self.inner_quiet >= 1,
            ExpertAction::TrainedFinesse => self.inner_quiet >= 10,
            ExpertAction::HastyTouch => !self.expedience && self.ssh_left_min > 0,
            ExpertAction::DaringTouch => self.expedience && self.ssh_left_min > 0,
            ExpertAction::RapidSynthesis => self.ssh_left_min > 0,
            // Condition-gated skills are unconditionally legal only under HeartAndSoul.
            ExpertAction::IntensiveSynthesis | ExpertAction::PreciseTouch => self.hs_active,
            ExpertAction::TricksOfTheTrade => false,
            ExpertAction::HeartAndSoul => spec.specialist && self.hs_avail && !self.hs_active,
            ExpertAction::TrainedPerfection => self.tp_avail && !self.tp_active,
            // L2: must guarantee innovation == 0 even if Innovation landed on Primed (+2 turns).
            ExpertAction::QuickInnovation => spec.specialist && self.qi_avail && self.inno_max == 0,
            ExpertAction::StellarSteadyHand => self.ssh_charges > 0,
            ExpertAction::CarefulObservation | ExpertAction::MaterialMiracle => false,
            _ => true,
        }
    }

    /// Executes `action` under exact worst-case & L1–L4 safety bounds.
    ///
    /// Returns `None` if `action` is not unconditionally legal, can break durability on any
    /// trajectory, can finish prematurely below `goal_q` on any trajectory, or creates an
    /// unsafe ambiguous completion under `Primed` `FinalAppraisal`.
    pub fn apply_action(
        &self,
        spec: &ExpertRecipeSpec,
        caps: &OrbCaps,
        goal_q: u32,
        action: ExpertAction,
    ) -> Option<Self> {
        if !self.is_strictly_legal(spec, action) {
            return None;
        }

        let cp_cost = self.worst_cp_cost(action);
        let dur_cost = self.worst_dur_cost(action);
        let base_dur = ExpertSim::base_durability_cost(action);
        let worst_state = self.to_worst_expert_state();

        // 1. Exact min & max progress gain on this step (L3 ven_max, L4 Groundwork full-potency).
        let p_min = ExpertSim::progress_gain(&worst_state, spec, action);
        let p_max = if p_min == 0 && !action.is_progress_action() {
            0
        } else {
            let mut max_st = worst_state;
            max_st.buffs.veneration = self.ven_max;
            // L4: Sturdy/Robust or Primed-Manipulation/WasteNot may keep durability high enough
            // (or halve durability cost) for Groundwork to execute at FULL potency.
            if action == ExpertAction::Groundwork && (caps.has_sturdy_or_robust || caps.has_primed)
            {
                max_st.durability = spec.max_durability.max(20);
            }
            if caps.has_malleable && self.step > 1 {
                max_st.condition = CraftCondition::Malleable;
            } else {
                max_st.condition = CraftCondition::Normal;
            }
            ExpertSim::progress_gain(&max_st, spec, action)
        };

        // 2. Exact quality gains for Normal / Excellent / Poor (using worst-case inno_min, gs_min).
        let (dq_n, dq_e, dq_p) = if action == ExpertAction::TrainedEye {
            (spec.max_quality, spec.max_quality, spec.max_quality)
        } else if action.is_quality_action() {
            let mut s_n = worst_state;
            s_n.condition = CraftCondition::Normal;
            let qn = ExpertSim::quality_gain(&s_n, spec, action);
            if caps.has_excellent_poor {
                let mut s_e = worst_state;
                s_e.condition = CraftCondition::Excellent;
                let qe = ExpertSim::quality_gain(&s_e, spec, action);
                let mut s_p = worst_state;
                s_p.condition = CraftCondition::Poor;
                let qp = ExpertSim::quality_gain(&s_p, spec, action);
                (qn, qe, qp)
            } else {
                (qn, 0, 0)
            }
        } else {
            (0, 0, 0)
        };

        let qn1 = self.q_n.saturating_add(dq_n).min(spec.max_quality);
        let qe1 = if self.q_e == ROBUST_INF_QUALITY {
            ROBUST_INF_QUALITY
        } else {
            self.q_e.saturating_add(dq_e).min(spec.max_quality)
        };
        let qp1 = if self.q_p == ROBUST_INF_QUALITY {
            ROBUST_INF_QUALITY
        } else {
            self.q_p.saturating_add(dq_p).min(spec.max_quality)
        };
        let step_q_worst = qn1.min(qe1).min(qp1);

        let next_dur_pre_manip = if base_dur > 0 {
            self.dur_min.saturating_sub(dur_cost)
        } else {
            self.dur_min
        };
        let next_cp = self.cp_min.saturating_sub(cp_cost);

        // 3. Progress & FinalAppraisal L1/L3 settlement.
        let raw_p_min = self.prog_min.saturating_add(p_min);
        let raw_p_max = self.prog_max.saturating_add(p_max);

        // Guaranteed completion across ALL trajectories requires `raw_p_min >= max_progress`
        // AND `fa_max_turns == 0` (so no Primed trajectory is clamped).
        if p_min > 0 && raw_p_min >= spec.max_progress && self.fa_max_turns == 0 {
            if step_q_worst < goal_q {
                return None;
            }
            let mut done = *self;
            done.step = if action.advances_step() {
                self.step.saturating_add(1)
            } else {
                self.step
            };
            done.dur_min = next_dur_pre_manip;
            done.cp_min = next_cp;
            done.prog_min = spec.max_progress;
            done.prog_max = spec.max_progress;
            done.q_n = qn1;
            done.q_e = qe1;
            done.q_p = qp1;
            done.secs_used = self
                .secs_used
                .saturating_add(u16::from(macro_wait_seconds(action)));
            done.completed = true;
            done.final_q_worst = step_q_worst;
            return Some(done);
        }

        // (a) Check premature completion on `prog_max` path (L1):
        let mut next_p_max = raw_p_max;
        let mut next_fa_for_pmax = self.fa_for_prog_max_turns;
        let mut pmax_clamped = false;
        if p_max > 0 && raw_p_max >= spec.max_progress {
            if next_fa_for_pmax > 0 {
                // Clamped by FinalAppraisal on prog_max path, consuming FA immediately.
                next_p_max = spec.max_progress.saturating_sub(1);
                next_fa_for_pmax = 0;
                pmax_clamped = true;
            } else if step_q_worst < goal_q {
                // FORBIDDEN: `prog_max` completes early while quality goal is not guaranteed.
                return None;
            } else {
                // Early-completing branches already met `goal_q`; clamp `prog_max` to track
                // surviving non-finished branches cleanly.
                next_p_max = spec.max_progress.saturating_sub(1);
            }
        }

        // (b) Check `prog_min` path clamp & survival:
        let mut next_p_min = raw_p_min;
        let mut next_fa_min = self.fa_min_turns;
        let mut next_fa_max = self.fa_max_turns;
        let mut pmin_clamped = false;
        if p_min > 0 && raw_p_min >= spec.max_progress {
            if next_fa_min > 0 {
                // Guaranteed clamp on prog_min path; every trajectory that still had FA consumes it here.
                next_p_min = spec.max_progress.saturating_sub(1);
                next_fa_min = 0;
                next_fa_max = 0;
                next_fa_for_pmax = 0;
                pmin_clamped = true;
            } else {
                // `fa_min_turns == 0` but `fa_max_turns > 0`: a Primed FA trajectory clamps while a
                // non-Primed trajectory completes. Reject if quality is unmet or clamped branch breaks.
                if step_q_worst < goal_q || next_dur_pre_manip == 0 {
                    return None;
                }
                next_p_min = spec.max_progress.saturating_sub(1);
            }
        }

        // (c) Survival check: any surviving trajectory must keep `dur > 0` before Manipulation ticks.
        if next_dur_pre_manip == 0 {
            return None;
        }

        // 4. Advance non-terminal state.
        let mut next = *self;
        next.cp_min = next_cp;
        next.dur_min = next_dur_pre_manip;
        next.prog_min = next_p_min;
        next.prog_max = next_p_max.max(next_p_min);
        next.fa_min_turns = next_fa_min;
        next.fa_max_turns = next_fa_max;
        next.fa_for_prog_max_turns = next_fa_for_pmax;
        next.secs_used = self
            .secs_used
            .saturating_add(u16::from(macro_wait_seconds(action)));

        // Quality 3-state transition (exact StandardMarkov vs LegacyIid; unchanged if !rolls_condition).
        if !action.rolls_condition() {
            next.q_n = qn1;
            next.q_e = qe1;
            next.q_p = qp1;
        } else if caps.has_excellent_poor {
            let min_np = qn1.min(qp1);
            next.q_n = min_np;
            next.q_e = if caps.is_standard_markov { qn1 } else { min_np };
            next.q_p = qe1;
        } else {
            next.q_n = qn1;
            next.q_e = ROBUST_INF_QUALITY;
            next.q_p = ROBUST_INF_QUALITY;
        }

        // Inner Quiet update.
        if action.is_quality_action() && spec.job_level >= 11 {
            if action == ExpertAction::ByregotsBlessing {
                next.inner_quiet = 0;
            } else if action != ExpertAction::TrainedEye {
                let extra = matches!(
                    action,
                    ExpertAction::Reflect
                        | ExpertAction::PreparatoryTouch
                        | ExpertAction::PreciseTouch
                        | ExpertAction::RefinedTouch
                );
                next.inner_quiet = (next.inner_quiet + if extra { 2 } else { 1 }).min(10);
            }
        }

        // Consume one-shot buffs.
        if action.is_progress_action() {
            next.muscle_memory = 0;
        }
        if action.is_quality_action() {
            next.gs_min = 0;
        }
        if base_dur > 0 {
            next.tp_active = false;
        }
        if matches!(
            action,
            ExpertAction::IntensiveSynthesis | ExpertAction::PreciseTouch
        ) {
            next.hs_active = false;
        }

        // Combo update (exact sim.rs parity: 0-step actions clear combo).
        next.combo = if action.advances_step() {
            match action {
                ExpertAction::BasicTouch => ExpertCombo::BasicTouch,
                ExpertAction::StandardTouch if self.combo == ExpertCombo::BasicTouch => {
                    ExpertCombo::StandardTouch
                }
                ExpertAction::Observe => ExpertCombo::StandardTouch,
                _ => ExpertCombo::None,
            }
        } else {
            ExpertCombo::None
        };

        // Manipulation overwrite rule (recasting Manipulation clears old manip before +5 tick).
        if action == ExpertAction::Manipulation {
            next.manip_min = 0;
        }

        // Step advancement & buff ticks.
        if action.advances_step() {
            next.step = self.step.saturating_add(1);
            next.zero_step_streak = 0;
            if next.manip_min > 0 {
                next.dur_min = (next.dur_min + 5).min(spec.max_durability);
            }
            next.wn_min = next.wn_min.saturating_sub(1);
            next.wn_max = next.wn_max.saturating_sub(1);
            next.inno_min = next.inno_min.saturating_sub(1);
            next.inno_max = next.inno_max.saturating_sub(1);
            next.ven_min = next.ven_min.saturating_sub(1);
            next.ven_max = next.ven_max.saturating_sub(1);
            next.gs_min = next.gs_min.saturating_sub(1);
            next.muscle_memory = next.muscle_memory.saturating_sub(1);
            next.manip_min = next.manip_min.saturating_sub(1);
            if !pmin_clamped {
                next.fa_min_turns = next.fa_min_turns.saturating_sub(1);
                next.fa_max_turns = next.fa_max_turns.saturating_sub(1);
            }
            if !pmax_clamped {
                next.fa_for_prog_max_turns = next.fa_for_prog_max_turns.saturating_sub(1);
            }
            next.ssh_left_min = next.ssh_left_min.saturating_sub(1);
            next.expedience = false;
        } else {
            next.zero_step_streak = self.zero_step_streak.saturating_add(1);
        }

        // Apply new effects (with L2/L3 Primed +2 upper bounds when `caps.has_primed && self.step > 1`).
        let primed_ext: u8 = if caps.has_primed && self.step > 1 {
            2
        } else {
            0
        };
        match action {
            ExpertAction::MuscleMemory => {
                // Step 1 is always Normal, never Primed.
                next.muscle_memory = 5;
            }
            ExpertAction::Veneration => {
                next.ven_min = 4;
                next.ven_max = 4 + primed_ext;
            }
            ExpertAction::Innovation => {
                next.inno_min = 4;
                next.inno_max = 4 + primed_ext;
            }
            ExpertAction::GreatStrides => {
                next.gs_min = 3;
            }
            ExpertAction::Manipulation => {
                next.manip_min = 8;
            }
            ExpertAction::WasteNot => {
                next.wn_min = 4;
                next.wn_max = 4 + primed_ext;
            }
            ExpertAction::WasteNot2 => {
                next.wn_min = 8;
                next.wn_max = 8 + primed_ext;
            }
            ExpertAction::FinalAppraisal => {
                next.fa_min_turns = 5;
                next.fa_max_turns = 5 + primed_ext;
                next.fa_for_prog_max_turns = 5;
            }
            ExpertAction::MasterMend => {
                next.dur_min = (next.dur_min + 30).min(spec.max_durability);
            }
            ExpertAction::ImmaculateMend => {
                next.dur_min = spec.max_durability;
            }
            ExpertAction::HastyTouch if spec.job_level >= 96 => {
                next.expedience = true;
            }
            ExpertAction::HeartAndSoul => {
                next.hs_avail = false;
                next.hs_active = true;
            }
            ExpertAction::TrainedPerfection => {
                next.tp_avail = false;
                next.tp_active = true;
            }
            ExpertAction::QuickInnovation => {
                next.qi_avail = false;
                next.inno_min = 1;
                next.inno_max = 1 + primed_ext;
            }
            ExpertAction::StellarSteadyHand => {
                next.ssh_charges = next.ssh_charges.saturating_sub(1);
                next.ssh_left_min = 3;
            }
            _ => {}
        }

        // Exact mathematical canonicalization of `(q_n, q_e, q_p)` for Pareto deduplication:
        // 1. Any quality >= `goal_q` is equivalent to `goal_q` (for `q_p`, equivalent to `ROBUST_INF_QUALITY`).
        // 2. On the next step, `q_p` only matters via `min(q_n + dq_n, q_p + dq_p)`. If
        //    `q_p >= q_n + ceil(0.5 * max_dq_next) + 2`, Poor can never become the bottleneck,
        //    so `q_p` is strictly equivalent to `ROBUST_INF_QUALITY`.
        if goal_q > 0 {
            if next.q_n >= goal_q {
                next.q_n = goal_q;
            }
            if next.q_e < ROBUST_INF_QUALITY && next.q_e >= goal_q {
                next.q_e = goal_q;
            }
            if next.q_p < ROBUST_INF_QUALITY && next.q_p >= goal_q {
                next.q_p = ROBUST_INF_QUALITY;
            }
        }
        if next.q_p < ROBUST_INF_QUALITY {
            let max_pot = (100u64 + 20u64 * u64::from(next.inner_quiet)).max(200);
            let iq_m10 = 10u64 + u64::from(next.inner_quiet);
            let buff_m10 = 10u64
                + if next.inno_max > 0 || next.qi_avail {
                    5
                } else {
                    0
                }
                + if next.gs_min > 0 { 10 } else { 0 };
            let max_dq =
                (u64::from(spec.base_quality) * max_pot * iq_m10 * buff_m10).div_ceil(10_000);
            let poor_cap = (max_dq.div_ceil(2) + 2) as u32;
            if next.q_p >= next.q_n.saturating_add(poor_cap) {
                next.q_p = ROBUST_INF_QUALITY;
            }
        }

        Some(next)
    }

    /// Bucket key for same-layer Pareto dominance grouping (identical buffs & discrete control state).
    pub(crate) fn pareto_bucket_key(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mix = |h: &mut u64, v: u64| {
            *h ^= v;
            *h = h.wrapping_mul(0x0100_0000_01b3);
        };
        let buff_bits: u64 = u64::from(self.inner_quiet)
            | (u64::from(self.combo as u8) << 4)
            | (u64::from(self.expedience) << 6)
            | (u64::from(self.muscle_memory) << 7)
            | (u64::from(self.ven_min) << 11)
            | (u64::from(self.ven_max) << 15)
            | (u64::from(self.inno_min) << 19)
            | (u64::from(self.inno_max) << 23)
            | (u64::from(self.gs_min) << 27)
            | (u64::from(self.wn_min) << 30)
            | (u64::from(self.wn_max) << 34)
            | (u64::from(self.manip_min) << 38)
            | (u64::from(self.fa_min_turns) << 42)
            | (u64::from(self.fa_max_turns) << 46)
            | (u64::from(self.fa_for_prog_max_turns) << 50)
            | (u64::from(self.tp_avail) << 54)
            | (u64::from(self.tp_active) << 55)
            | (u64::from(self.hs_avail) << 56)
            | (u64::from(self.hs_active) << 57)
            | (u64::from(self.qi_avail) << 58)
            | (u64::from(self.ssh_left_min) << 59)
            | (u64::from(self.ssh_charges) << 62);
        mix(&mut h, buff_bits);
        mix(&mut h, u64::from(self.step));
        h
    }

    /// Returns `true` iff `self` weakly dominates `other` within the same `pareto_bucket_key`
    /// (including `secs_used` and `zero_step_streak`).
    #[inline]
    pub(crate) fn dominates(&self, other: &Self) -> bool {
        self.dur_min >= other.dur_min
            && self.cp_min >= other.cp_min
            && self.prog_min >= other.prog_min
            && self.prog_max <= other.prog_max
            && self.q_n >= other.q_n
            && self.q_e >= other.q_e
            && self.q_p >= other.q_p
            && self.secs_used <= other.secs_used
            && self.zero_step_streak <= other.zero_step_streak
    }

    /// Feasibility-only exact dominance (ignores `secs_used` before the first incumbent is found).
    #[inline]
    pub(crate) fn dominates_feasibility(&self, other: &Self) -> bool {
        self.dur_min >= other.dur_min
            && self.cp_min >= other.cp_min
            && self.prog_min >= other.prog_min
            && self.prog_max <= other.prog_max
            && self.q_n >= other.q_n
            && self.q_e >= other.q_e
            && self.q_p >= other.q_p
            && self.zero_step_streak <= other.zero_step_streak
    }
}

/// Fast domain-safe pruning of obviously dominated actions inside Beam expansion.
pub(crate) fn is_pruned_macro_action(
    st: &RobustState,
    spec: &ExpertRecipeSpec,
    caps: &OrbCaps,
    goal_q: u32,
    act: ExpertAction,
) -> bool {
    let q_met = st.q_worst() >= goal_q;
    match act {
        // On deterministic-progress recipes (no Malleable/Primed/Sturdy/Robust),
        // `prog_min == prog_max` always, so FinalAppraisal has zero robustness benefit.
        ExpertAction::FinalAppraisal
            if !caps.has_malleable && !caps.has_primed && !caps.has_sturdy_or_robust =>
        {
            true
        }
        // Never spend turns/CP on quality actions once worst-case quality already meets goal_q.
        ExpertAction::Reflect
        | ExpertAction::BasicTouch
        | ExpertAction::StandardTouch
        | ExpertAction::AdvancedTouch
        | ExpertAction::PrudentTouch
        | ExpertAction::PreparatoryTouch
        | ExpertAction::RefinedTouch
        | ExpertAction::ByregotsBlessing
        | ExpertAction::TrainedFinesse
        | ExpertAction::PreciseTouch
        | ExpertAction::HastyTouch
        | ExpertAction::DaringTouch
        | ExpertAction::Innovation
        | ExpertAction::GreatStrides
        | ExpertAction::QuickInnovation
        | ExpertAction::Observe
            if q_met =>
        {
            true
        }
        // Refreshing an active buff while it still has >= 2 turns left is wasteful.
        ExpertAction::Veneration if st.ven_min >= 2 => true,
        ExpertAction::Innovation if st.inno_min >= 2 => true,
        ExpertAction::GreatStrides if st.gs_min >= 1 => true,
        ExpertAction::WasteNot if st.wn_min >= 2 => true,
        ExpertAction::WasteNot2 if st.wn_min >= 3 => true,
        ExpertAction::Manipulation if st.manip_min >= 2 => true,
        ExpertAction::FinalAppraisal if st.fa_min_turns >= 1 => true,
        ExpertAction::MasterMend if st.dur_min + 10 >= spec.max_durability => true,
        // ImmaculateMend (112 CP) is strictly dominated by MasterMend (88 CP, +30 dur) whenever dur + 30 >= max_dur.
        ExpertAction::ImmaculateMend if st.dur_min + 30 >= spec.max_durability => true,
        // Skip non-combo Standard/AdvancedTouch when Basic/Standard combo is cheaper.
        ExpertAction::StandardTouch if st.combo != ExpertCombo::BasicTouch => true,
        ExpertAction::AdvancedTouch if st.combo != ExpertCombo::StandardTouch => true,
        // Skip Observe on step 1, when combo is already StandardTouch, or without Inno/GS.
        ExpertAction::Observe
            if st.step == 1
                || st.combo == ExpertCombo::StandardTouch
                || (st.inno_min == 0 && st.gs_min == 0) =>
        {
            true
        }
        // Skip FinalAppraisal on step 1 before any progress/MM buff exists.
        ExpertAction::FinalAppraisal if st.prog_max == 0 && st.muscle_memory == 0 => true,
        // Avoid dumping InnerQuiet mid-craft via Byregot when far short of goal_q with plenty of CP left.
        ExpertAction::ByregotsBlessing if goal_q > 0 && st.cp_min >= 48 => {
            let pot = 100u64 + 20 * u64::from(st.inner_quiet);
            let iq_m10 = 10u64 + u64::from(st.inner_quiet);
            let buff_m10 =
                10u64 + if st.inno_min > 0 { 5 } else { 0 } + if st.gs_min > 0 { 10 } else { 0 };
            let est_byr = (u64::from(spec.base_quality) * pot * iq_m10 * buff_m10 / 10_000) as u32;
            st.q_worst()
                .saturating_add(est_byr)
                .saturating_add(spec.base_quality * 2)
                < goal_q
        }
        _ => false,
    }
}
