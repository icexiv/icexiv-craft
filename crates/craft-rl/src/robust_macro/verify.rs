//! Lightweight exact adversarial verifier and randomized Monte Carlo stress verifier
//! for deterministic robust crafting macros.

use craft_sim::{CraftCondition, ExpertAction, ExpertRecipeSpec, ExpertSim, ExpertState};
use serde::{Deserialize, Serialize};

use super::export::macro_total_seconds;
use super::state::{OrbCaps, ROBUST_INF_QUALITY, RobustState};

/// Specific violation identified by [`verify_robust_macro_adversarial`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum AdversarialVerifyFailure {
    /// Macro action slice was empty.
    EmptyMacro,
    /// Exact [`RobustState`] interval/3-state replay rejected step `step_index`.
    StateMachineRejected {
        step_index: usize,
        action: ExpertAction,
    },
    /// Macro ended without guaranteeing completion across all trajectories.
    Incomplete,
    /// Exact 4-orb (`Normal`/`Good`/`Excellent`/`Poor`) graph DP found a trajectory below `goal_quality`.
    FourOrbDpFailed {
        worst_quality: u32,
        goal_quality: u32,
    },
    /// Targeted extended-orb adversary (`Normal` / `Malleable` / `Primed` / `Sturdy`) broke or failed.
    ExtendedOrbAdversaryFailed { mode: u8, step_index: usize },
}

/// Output of [`verify_robust_macro_adversarial`] and
/// [`verify_robust_macro_adversarial_with_initial_quality`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdversarialVerifyResult {
    /// `true` iff every exact adversarial check passed with zero violations.
    pub passed: bool,
    /// Exact worst-case final quality proven across all checked adversarial models.
    pub worst_case_quality: u32,
    /// Total real-game macro wait seconds (`macro_total_seconds`).
    pub total_seconds: u32,
    /// Number of actions in the macro.
    pub action_count: usize,
    /// Detailed failure reason when `passed == false`.
    pub failure: Option<AdversarialVerifyFailure>,
}

/// Verifies a deterministic macro under exact adversarial conditions with `initial_quality = 0`.
///
/// Runs in O(T) microseconds (zero RNG, zero heap allocation):
/// 1. Exact [`RobustState`] replay (enforcing 3-state anti-Poor + L1–L4 special-orb interval guards).
/// 2. Exact 4-orb graph DP over all $4^T$ legal `(Normal, Good, Excellent, Poor)` trajectories
///    when the recipe supports `Excellent`/`Poor`.
/// 3. Four targeted extended-orb adversaries (`All-Normal`, `Malleable/Primed-Ven/Sturdy-GW`,
///    `Primed-on-Buffs`, and `Sturdy/Robust + Malleable`).
pub fn verify_robust_macro_adversarial(
    spec: &ExpertRecipeSpec,
    actions: &[ExpertAction],
    goal_quality: u32,
) -> AdversarialVerifyResult {
    verify_robust_macro_adversarial_with_initial_quality(spec, actions, 0, goal_quality)
}

/// Verifies a deterministic macro under exact adversarial conditions with explicit `initial_quality`.
pub fn verify_robust_macro_adversarial_with_initial_quality(
    spec: &ExpertRecipeSpec,
    actions: &[ExpertAction],
    initial_quality: u32,
    goal_quality: u32,
) -> AdversarialVerifyResult {
    let total_seconds = macro_total_seconds(actions);
    let action_count = actions.len();
    let fail = |worst_q: u32, reason: AdversarialVerifyFailure| AdversarialVerifyResult {
        passed: false,
        worst_case_quality: worst_q,
        total_seconds,
        action_count,
        failure: Some(reason),
    };

    if actions.is_empty() {
        return fail(
            initial_quality.min(spec.max_quality),
            AdversarialVerifyFailure::EmptyMacro,
        );
    }

    let caps = OrbCaps::from_spec(spec);
    let goal_q = goal_quality.min(spec.max_quality);

    // 1. Exact RobustState replay (3-state + L1–L4 interval guards).
    let mut rs = RobustState::initial(spec, initial_quality);
    for (idx, &act) in actions.iter().enumerate() {
        if rs.completed {
            break;
        }
        let Some(next) = rs.apply_action(spec, &caps, goal_q, act) else {
            return fail(
                rs.q_worst(),
                AdversarialVerifyFailure::StateMachineRejected {
                    step_index: idx,
                    action: act,
                },
            );
        };
        rs = next;
    }
    if !rs.completed {
        return fail(rs.q_worst(), AdversarialVerifyFailure::Incomplete);
    }
    let mut worst_q = rs.final_q_worst;

    // 2. Exact 4-orb graph DP across ALL 4^T legal (N, G, E, P) trajectories.
    if caps.has_excellent_poor {
        let mut dp = [ROBUST_INF_QUALITY; 4]; // 0=N, 1=G, 2=E, 3=P
        dp[0] = initial_quality.min(spec.max_quality);
        let mut sim_st = ExpertState::initial(spec);
        sim_st.quality = initial_quality.min(spec.max_quality);

        for &act in actions {
            if sim_st.is_terminal(spec) {
                break;
            }
            if !ExpertSim::is_legal(&sim_st, spec, act)
                || ExpertSim::success_rate(&sim_st, act) < 100
            {
                return fail(
                    0,
                    AdversarialVerifyFailure::FourOrbDpFailed {
                        worst_quality: 0,
                        goal_quality: goal_q,
                    },
                );
            }
            let conds = [
                CraftCondition::Normal,
                CraftCondition::Good,
                CraftCondition::Excellent,
                CraftCondition::Poor,
            ];
            let mut after = [ROBUST_INF_QUALITY; 4];
            for (ci, &c) in conds.iter().enumerate() {
                if dp[ci] == ROBUST_INF_QUALITY {
                    continue;
                }
                let mut probe = sim_st;
                probe.condition = c;
                probe.quality = dp[ci];
                let dq = ExpertSim::quality_gain(&probe, spec, act);
                after[ci] = dp[ci].saturating_add(dq).min(spec.max_quality);
            }
            let Some(out) = ExpertSim::apply_step(&sim_st, spec, act, true, CraftCondition::Normal)
            else {
                return fail(
                    0,
                    AdversarialVerifyFailure::FourOrbDpFailed {
                        worst_quality: 0,
                        goal_quality: goal_q,
                    },
                );
            };
            sim_st = out.next_state;
            if sim_st.is_broken(spec) {
                return fail(
                    0,
                    AdversarialVerifyFailure::FourOrbDpFailed {
                        worst_quality: 0,
                        goal_quality: goal_q,
                    },
                );
            }
            if sim_st.is_completed(spec) {
                let worst_final = after.iter().copied().min().unwrap_or(0);
                worst_q = worst_q.min(worst_final);
                if worst_final < goal_q {
                    return fail(
                        worst_final,
                        AdversarialVerifyFailure::FourOrbDpFailed {
                            worst_quality: worst_final,
                            goal_quality: goal_q,
                        },
                    );
                }
                break;
            }
            if act.rolls_condition() {
                let mut next_dp = [ROBUST_INF_QUALITY; 4];
                if caps.is_standard_markov {
                    next_dp[0] = after[0].min(after[1]).min(after[3]);
                    next_dp[1] = after[0];
                    next_dp[2] = after[0];
                    next_dp[3] = after[2];
                } else {
                    let any_fresh = after[0].min(after[1]).min(after[3]);
                    next_dp[0] = any_fresh;
                    next_dp[1] = any_fresh;
                    next_dp[2] = any_fresh;
                    next_dp[3] = after[2];
                }
                dp = next_dp;
            } else {
                dp = after;
            }
        }
        if !sim_st.is_completed(spec) {
            return fail(
                dp.iter().copied().min().unwrap_or(0),
                AdversarialVerifyFailure::Incomplete,
            );
        }
    }

    // 3. Targeted Extended-Orb Adversaries (All-Normal, Malleable/Primed-Ven/Sturdy-GW,
    //    Primed-on-Buffs lockout & late-FA-clamp, Sturdy/Robust + Malleable).
    for mode in 0u8..4u8 {
        let mut st = ExpertState::initial(spec);
        st.quality = initial_quality.min(spec.max_quality);
        for (idx, &act) in actions.iter().enumerate() {
            if st.is_terminal(spec) {
                if !st.is_completed(spec) || st.quality < goal_q {
                    return fail(
                        st.quality,
                        AdversarialVerifyFailure::ExtendedOrbAdversaryFailed {
                            mode,
                            step_index: idx,
                        },
                    );
                }
                break;
            }
            if !ExpertSim::is_legal(&st, spec, act) || ExpertSim::success_rate(&st, act) < 100 {
                return fail(
                    st.quality,
                    AdversarialVerifyFailure::ExtendedOrbAdversaryFailed {
                        mode,
                        step_index: idx,
                    },
                );
            }
            let next_act = actions.get(idx + 1).copied();
            let forced_next = match mode {
                0 => CraftCondition::Normal,
                1 => match next_act {
                    Some(ExpertAction::Veneration) if caps.has_primed => CraftCondition::Primed,
                    Some(na) if caps.has_malleable && na.is_progress_action() => {
                        CraftCondition::Malleable
                    }
                    Some(ExpertAction::Groundwork) if caps.has_sturdy_or_robust => {
                        CraftCondition::Sturdy
                    }
                    _ => CraftCondition::Normal,
                },
                2 => {
                    if caps.has_primed
                        && next_act.is_some_and(|na| {
                            matches!(
                                na,
                                ExpertAction::WasteNot
                                    | ExpertAction::WasteNot2
                                    | ExpertAction::Innovation
                                    | ExpertAction::FinalAppraisal
                                    | ExpertAction::Veneration
                                    | ExpertAction::QuickInnovation
                            )
                        })
                    {
                        CraftCondition::Primed
                    } else {
                        CraftCondition::Normal
                    }
                }
                _ => {
                    if caps.has_sturdy_or_robust && next_act == Some(ExpertAction::Groundwork) {
                        CraftCondition::Sturdy
                    } else if caps.has_malleable
                        && next_act.is_some_and(ExpertAction::is_progress_action)
                    {
                        CraftCondition::Malleable
                    } else {
                        CraftCondition::Normal
                    }
                }
            };
            let eff_next = if act.rolls_condition() {
                forced_next
            } else {
                st.condition
            };
            let Some(out) = ExpertSim::apply_step(&st, spec, act, true, eff_next) else {
                return fail(
                    st.quality,
                    AdversarialVerifyFailure::ExtendedOrbAdversaryFailed {
                        mode,
                        step_index: idx,
                    },
                );
            };
            st = out.next_state;
            if st.is_broken(spec) {
                return fail(
                    st.quality,
                    AdversarialVerifyFailure::ExtendedOrbAdversaryFailed {
                        mode,
                        step_index: idx,
                    },
                );
            }
            if st.is_completed(spec) {
                worst_q = worst_q.min(st.quality);
                if st.quality < goal_q {
                    return fail(
                        st.quality,
                        AdversarialVerifyFailure::ExtendedOrbAdversaryFailed {
                            mode,
                            step_index: idx,
                        },
                    );
                }
                break;
            }
        }
        if !st.is_completed(spec) || st.quality < goal_q {
            return fail(
                st.quality,
                AdversarialVerifyFailure::ExtendedOrbAdversaryFailed {
                    mode,
                    step_index: actions.len(),
                },
            );
        }
    }

    AdversarialVerifyResult {
        passed: true,
        worst_case_quality: worst_q,
        total_seconds,
        action_count,
        failure: None,
    }
}

/// Summary of randomized Monte Carlo orb-trajectory verification.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RandomizedVerifyResult {
    pub episodes: usize,
    pub breaks: usize,
    pub premature_low_q: usize,
    pub illegal_skips: usize,
    pub sub_target_q: usize,
    pub min_observed_quality: u32,
}

impl RandomizedVerifyResult {
    /// Total violations across all simulated episodes (`0` means 100% clean).
    #[inline]
    pub const fn total_violations(&self) -> usize {
        self.breaks + self.premature_low_q + self.illegal_skips + self.sub_target_q
    }
}

#[derive(Debug, Clone, Copy)]
struct FastRng(u64);

impl FastRng {
    #[inline]
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    #[inline]
    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / ((1u64 << 24) as f32))
    }
}

/// Simulates `episodes` randomized orb trajectories under `spec.conditions` to stress-test `actions`.
pub fn verify_robust_macro_randomized(
    spec: &ExpertRecipeSpec,
    actions: &[ExpertAction],
    initial_quality: u32,
    goal_quality: u32,
    episodes: usize,
    seed: u64,
) -> RandomizedVerifyResult {
    let goal_q = goal_quality.min(spec.max_quality);
    let mut res = RandomizedVerifyResult {
        episodes,
        min_observed_quality: u32::MAX,
        ..Default::default()
    };

    for ep in 0..episodes {
        let mut rng = FastRng::new(seed ^ ((ep as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
        let mut st = ExpertState::initial(spec);
        st.quality = initial_quality.min(spec.max_quality);
        let mut violated = false;

        for &act in actions {
            if st.is_terminal(spec) {
                if st.is_completed(spec) {
                    if st.quality < goal_q {
                        res.premature_low_q += 1;
                        violated = true;
                    }
                    break;
                } else {
                    res.breaks += 1;
                    violated = true;
                    break;
                }
            }
            if !ExpertSim::is_legal(&st, spec, act) || ExpertSim::success_rate(&st, act) < 100 {
                res.illegal_skips += 1;
                violated = true;
                break;
            }
            let next_cond = spec
                .conditions
                .sample_next_for_action(&st, act, rng.next_f32());
            let Some(out) = ExpertSim::apply_step(&st, spec, act, true, next_cond) else {
                res.illegal_skips += 1;
                violated = true;
                break;
            };
            st = out.next_state;
            if st.is_broken(spec) {
                res.breaks += 1;
                violated = true;
                break;
            }
            if st.is_completed(spec) {
                if st.quality < goal_q {
                    res.premature_low_q += 1;
                    violated = true;
                }
                break;
            }
        }

        if !violated {
            if !st.is_completed(spec) {
                res.breaks += 1;
            } else {
                res.min_observed_quality = res.min_observed_quality.min(st.quality);
                if st.quality < goal_q {
                    res.sub_target_q += 1;
                }
            }
        }
    }

    if res.min_observed_quality == u32::MAX {
        res.min_observed_quality = 0;
    }
    res
}
