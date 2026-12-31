#![forbid(unsafe_code)]

//! Afterstate physics semantics for `v2-afterstate`, built directly on [`craft_sim::ExpertSim`]
//! as the single source of truth (covering all 7.55 11 orb conditions, 38 actions, 5-turn
//! `StellarSteadyHand`, real `MaterialMiracle` probabilities & animation seconds, and
//! `CarefulObservation` fresh redraws).
//!
//! ## Afterstate Cut Point
//! - After an orb-rolling action (`action.rolls_condition() == true`) is executed and its
//!   success/failure branch is settled, **before** the next turn's orb condition is revealed.
//! - Zero-step free non-orb-rolling actions (`FinalAppraisal`, `HeartAndSoul`, `QuickInnovation`)
//!   do **not** cut into an Afterstate and do **not** consume ply depth; callers recurse directly
//!   on their deterministic successor decision state.

use craft_sim::{
    CraftCondition, ExpertAction, ExpertRecipeSpec, ExpertSim, ExpertState, OrbTransitionModel,
};

/// Deterministic or stochastic next-orb distribution regime at an Afterstate cut point.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NextOrbMode {
    /// Sample next orb from the craft's static 11-state fresh probability table.
    FreshStatic,
    /// Deterministic `Robust -> Sturdy` (100%).
    ForcedSturdy,
    /// Deterministic `GoodOmen -> Good` (100%).
    ForcedGood,
    /// Deterministic `Excellent -> Poor` (100%).
    ForcedPoor,
    /// Deterministic `Good / Poor -> Normal` (100%) under `StandardMarkov`.
    ForcedNormal,
    /// Cosmic `MaterialMiracle` 6-ball distribution (`MATERIAL_MIRACLE_DIST`).
    MaterialMiracle,
}

impl NextOrbMode {
    /// Resolve the exact next-orb regime produced by executing `action` from `prev_state`.
    ///
    /// Matches [`craft_sim::ConditionWeights::write_action_condition_distribution`] 1-to-1
    /// for every action with `action.rolls_condition() == true`.
    #[inline]
    pub fn from_action_transition(
        prev_state: &ExpertState,
        spec: &ExpertRecipeSpec,
        action: ExpertAction,
    ) -> Self {
        debug_assert!(action.rolls_condition());
        if action == ExpertAction::MaterialMiracle || prev_state.material_miracle_left > 0 {
            return Self::MaterialMiracle;
        }
        if action == ExpertAction::CarefulObservation {
            return Self::FreshStatic;
        }
        match prev_state.condition {
            CraftCondition::Robust => Self::ForcedSturdy,
            CraftCondition::GoodOmen => Self::ForcedGood,
            CraftCondition::Excellent => Self::ForcedPoor,
            CraftCondition::Good | CraftCondition::Poor
                if matches!(
                    spec.conditions.transition_model,
                    OrbTransitionModel::StandardMarkov { .. }
                ) =>
            {
                Self::ForcedNormal
            }
            _ => Self::FreshStatic,
        }
    }

    /// Returns the 4-dim deterministic sentinel index (`0..4`) or `None` for stochastic draws.
    /// - `0`: `Robust -> Sturdy`
    /// - `1`: `GoodOmen -> Good`
    /// - `2`: `Excellent -> Poor`
    /// - `3`: `Good/Poor -> Normal`
    #[inline]
    pub const fn deterministic_sentinel_index(self) -> Option<usize> {
        match self {
            Self::ForcedSturdy => Some(0),
            Self::ForcedGood => Some(1),
            Self::ForcedPoor => Some(2),
            Self::ForcedNormal => Some(3),
            Self::FreshStatic | Self::MaterialMiracle => None,
        }
    }

    /// Zero-allocation exact next-orb probability distribution matching `craft_sim`.
    #[inline]
    pub fn write_distribution(
        self,
        spec: &ExpertRecipeSpec,
        out: &mut [(CraftCondition, f32); 11],
    ) -> usize {
        match self {
            Self::FreshStatic => spec.conditions.write_fresh_distribution(out),
            Self::ForcedSturdy => {
                out[0] = (CraftCondition::Sturdy, 1.0);
                1
            }
            Self::ForcedGood => {
                out[0] = (CraftCondition::Good, 1.0);
                1
            }
            Self::ForcedPoor => {
                out[0] = (CraftCondition::Poor, 1.0);
                1
            }
            Self::ForcedNormal => {
                out[0] = (CraftCondition::Normal, 1.0);
                1
            }
            Self::MaterialMiracle => {
                craft_sim::ConditionWeights::write_material_miracle_distribution(out)
            }
        }
    }

    /// Sample one concrete next condition using uniform `u ∈ [0, 1)`.
    #[inline]
    pub fn sample_condition(self, spec: &ExpertRecipeSpec, u: f32) -> CraftCondition {
        match self {
            Self::FreshStatic => spec.conditions.sample_fresh(u),
            Self::ForcedSturdy => CraftCondition::Sturdy,
            Self::ForcedGood => CraftCondition::Good,
            Self::ForcedPoor => CraftCondition::Poor,
            Self::ForcedNormal => CraftCondition::Normal,
            Self::MaterialMiracle => craft_sim::ConditionWeights::sample_material_miracle(u),
        }
    }
}

/// Post-action, pre-orb-reveal crafting state.
///
/// `state.condition` is normalized to `CraftCondition::Normal` because the next orb has not been
/// revealed yet; the exact next-orb law is carried by `next_orb_mode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AfterstateV2 {
    pub state: ExpertState,
    pub next_orb_mode: NextOrbMode,
}

impl AfterstateV2 {
    /// Reveal a concrete next-turn orb condition to obtain the next decision state.
    #[inline]
    pub const fn reveal_condition(&self, cond: CraftCondition) -> ExpertState {
        let mut s = self.state;
        s.condition = cond;
        s
    }

    /// Write the exact probability distribution over next-turn orb conditions into `out`.
    #[inline]
    pub fn write_orb_distribution(
        &self,
        spec: &ExpertRecipeSpec,
        out: &mut [(CraftCondition, f32); 11],
    ) -> usize {
        self.next_orb_mode.write_distribution(spec, out)
    }

    /// Sample one concrete next decision state using uniform `u ∈ [0, 1)`.
    #[inline]
    pub fn sample_next_state(&self, spec: &ExpertRecipeSpec, u: f32) -> ExpertState {
        let cond = self.next_orb_mode.sample_condition(spec, u);
        self.reveal_condition(cond)
    }
}

/// Result branch of executing an orb-rolling action before revealing the next orb.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AfterstateBranch {
    /// Craft terminated immediately (completed or durability == 0); no orb is rolled.
    Terminal {
        prob: f32,
        succeeded: bool,
        state: ExpertState,
    },
    /// Craft continues into an unrevealed Afterstate.
    NonTerminal {
        prob: f32,
        succeeded: bool,
        afterstate: AfterstateV2,
    },
}

/// Returns `true` iff `action` is a 0-step free non-orb-rolling action
/// (`FinalAppraisal`, `HeartAndSoul`, `QuickInnovation`).
///
/// These actions do not cut into an Afterstate and do not consume ply depth.
#[inline]
pub const fn is_zero_step_free_action(action: ExpertAction) -> bool {
    !action.rolls_condition()
}

/// Apply a 0-step free non-orb-rolling action directly to obtain the deterministic successor
/// decision state (same orb condition, 100% success rate).
#[inline]
pub fn apply_zero_step_free_action(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    action: ExpertAction,
) -> Option<ExpertState> {
    debug_assert!(is_zero_step_free_action(action));
    ExpertSim::apply_step(state, spec, action, true, state.condition).map(|out| out.next_state)
}

/// Zero-allocation expansion of an orb-rolling action into at most 2 success/failure outcomes
/// (each either `Terminal` or `NonTerminal(AfterstateV2)`).
///
/// Returns the number of written branches (`0`, `1`, or `2`).
#[inline]
pub fn expand_action_afterstates_into(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    action: ExpertAction,
    out: &mut [AfterstateBranch; 2],
) -> usize {
    if !ExpertSim::is_legal(state, spec, action) || is_zero_step_free_action(action) {
        return 0;
    }

    let succ_rate = f32::from(ExpertSim::success_rate(state, action)) / 100.0;
    let next_orb_mode = NextOrbMode::from_action_transition(state, spec, action);
    let mut len = 0usize;

    for &(succeeded, prob) in &[(true, succ_rate), (false, 1.0 - succ_rate)] {
        if prob <= 1e-6 {
            continue;
        }
        if let Some(step_out) =
            ExpertSim::apply_step(state, spec, action, succeeded, CraftCondition::Normal)
        {
            if step_out.next_state.is_terminal(spec) {
                out[len] = AfterstateBranch::Terminal {
                    prob,
                    succeeded,
                    state: step_out.next_state,
                };
            } else {
                let mut canonical = step_out.next_state;
                canonical.condition = CraftCondition::Normal;
                out[len] = AfterstateBranch::NonTerminal {
                    prob,
                    succeeded,
                    afterstate: AfterstateV2 {
                        state: canonical,
                        next_orb_mode,
                    },
                };
            }
            len += 1;
        }
    }

    len
}

/// Count distinct non-zero fresh orb outcomes `K` for adaptive search depth selection.
#[inline]
pub fn count_active_orb_outcomes(spec: &ExpertRecipeSpec) -> usize {
    let mut buf = [(CraftCondition::Normal, 0.0f32); 11];
    let n = spec.conditions.write_fresh_distribution(&mut buf);
    buf[..n].iter().filter(|(_, p)| *p > 1e-6).count().max(1)
}
