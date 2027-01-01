//! Multi-stage adaptive feasibility-first robust macro solver (`solve_robust_macro`).
//!
//! Architecture (`Adapt-JPQ` by default; upgrades to `Adapt-Hybrid` when an optional
//! [`AfterstateScorer`] is supplied):
//! 1. **Instant Step-0 / `TrainedEye` Fast Path** (< 0.1 ms)
//! 2. **Stage 1 (`FastHeurShort`, W=256, <= 60 ms)**: solves easy/medium recipes in 2–60 ms
//!    and exits early without allocating `JointPqDp`.
//! 3. **Optional Scorer Stage (`AfterstateScorer`, W=256, <= 250 ms)**: runs only when the
//!    caller attaches a learned evaluator (e.g., `model-v2` `V_as`) to form `Adapt-Hybrid`.
//! 4. **Stage 2A/2B/3 (`JointPqDp` Lazy 4D DP + 20-Strata Diverse Beam + `try_byregot_endgame_close`)**:
//!    lazily builds the 4D `(cp4, dur5, iq, p30)` admissible & tight DP tables once and escalates
//!    beam widths (`1024 -> 2048 -> 4096`) only while no incumbent exists.
//! 5. **Phase 2 Post-Incumbent Tightening**: once any 0-violation macro is found, runs a single
//!    short seconds-compression pass with hard incumbent-seconds pruning.
//! 6. **Final Exact Adversarial Gate**: validates the returned macro via
//!    [`verify_robust_macro_adversarial_with_initial_quality`] in microseconds.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use craft_sim::{
    ExpertAction, ExpertCombo, ExpertRecipeSpec, ExpertState, effective_target_quality,
};
use serde::{Deserialize, Serialize};

use crate::finish_oracle::{
    ProgressFinishOracle, UNLIMITED_FINISH_HORIZON, with_tls_finish_oracle,
};

use super::export::macro_total_seconds;
use super::jpq_dp::JointPqDp;
use super::state::{MACRO_CANDIDATE_ACTIONS, OrbCaps, RobustState, is_pruned_macro_action};
use super::verify::verify_robust_macro_adversarial_with_initial_quality;

/// Default total wall-clock budget in milliseconds (backs up high-pressure endgame recipes while
/// easy/medium recipes auto early-stop in 2–60 ms).
pub const DEFAULT_ROBUST_MACRO_BUDGET_MS: u64 = 1200;

/// Default maximum number of actions in a generated robust macro.
pub const DEFAULT_MAX_MACRO_ACTIONS: usize = 48;

/// Value prediction returned by an optional [`AfterstateScorer`] for a worst-case afterstate.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct AfterstateScore {
    /// Estimated craft/goal feasibility value (e.g., `v_craft` from `model-v2` `V_as`).
    pub value: f32,
    /// Estimated remaining macro wait seconds from this afterstate.
    pub est_remaining_seconds: f32,
}

/// Optional neural/learned afterstate evaluator hook for upgrading `Adapt-JPQ` to `Adapt-Hybrid`.
///
/// Any closure `Fn(&ExpertState, &ExpertRecipeSpec, u32) -> AfterstateScore` implements this trait
/// automatically.
pub trait AfterstateScorer {
    /// Evaluates the worst-case [`ExpertState`] (fixed `Normal` condition) for `spec` targeting `goal_quality`.
    fn score_afterstate(
        &self,
        worst_state: &ExpertState,
        spec: &ExpertRecipeSpec,
        goal_quality: u32,
    ) -> AfterstateScore;
}

impl<F> AfterstateScorer for F
where
    F: Fn(&ExpertState, &ExpertRecipeSpec, u32) -> AfterstateScore,
{
    #[inline]
    fn score_afterstate(
        &self,
        worst_state: &ExpertState,
        spec: &ExpertRecipeSpec,
        goal_quality: u32,
    ) -> AfterstateScore {
        self(worst_state, spec, goal_quality)
    }
}

/// Configuration for [`solve_robust_macro`] and [`solve_robust_macro_with_scorer`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RobustMacroConfig {
    /// Total wall-clock budget in milliseconds (default: `1200`).
    /// Easy/medium recipes automatically early-stop in ~2–60 ms.
    pub max_budget_ms: u64,
    /// Target worst-case quality (`None` uses [`effective_target_quality(spec)`];
    /// set `Some(tier_q)` for collectable thresholds or `Some(0)` for pure completion).
    pub goal_quality: Option<u32>,
    /// Starting quality from HQ materials (default: `0`).
    pub initial_quality: u32,
    /// Optional override for `spec.specialist` (`None` inherits `spec.specialist`).
    pub specialist: Option<bool>,
    /// Optional override for `spec.manipulation_unlocked` (`None` inherits `spec.manipulation_unlocked`).
    pub manipulation: Option<bool>,
    /// Maximum action count allowed in the macro (default: `48`, clamped to `1..=64`).
    pub max_actions: usize,
    /// Beam width for Phase 2 post-incumbent seconds tightening (`0` disables tightening; default: `256`).
    pub tighten_width: usize,
    /// Max budget in milliseconds for Phase 2 post-incumbent tightening (default: `60`).
    pub tighten_budget_ms: u64,
    /// Whether to run [`verify_robust_macro_adversarial_with_initial_quality`] as a final exit gate
    /// before returning a solved macro (default: `true`).
    pub verify_solution: bool,
}

impl Default for RobustMacroConfig {
    fn default() -> Self {
        Self {
            max_budget_ms: DEFAULT_ROBUST_MACRO_BUDGET_MS,
            goal_quality: None,
            initial_quality: 0,
            specialist: None,
            manipulation: None,
            max_actions: DEFAULT_MAX_MACRO_ACTIONS,
            tighten_width: 256,
            tighten_budget_ms: 60,
            verify_solution: true,
        }
    }
}

/// Terminal outcome status of [`solve_robust_macro`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RobustMacroStatus {
    /// Found a 0-violation robust deterministic macro meeting `goal_quality`.
    Solved,
    /// Exhaustively proved no deterministic robust macro exists under the current parameters.
    Infeasible,
    /// Time budget expired before a feasible robust macro was found.
    BudgetExhausted,
    /// Aborted early via external `cancel: Option<&AtomicBool>`.
    Cancelled,
}

/// Result returned by [`solve_robust_macro`] and [`solve_robust_macro_with_scorer`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RobustMacroSolveOutput {
    /// Outcome status (`Solved`, `Infeasible`, `BudgetExhausted`, or `Cancelled`).
    pub status: RobustMacroStatus,
    /// Solved deterministic action sequence (`Some` iff `status == RobustMacroStatus::Solved`).
    pub actions: Option<Vec<ExpertAction>>,
    /// Total real-game macro duration in seconds (`0` if unsolved).
    pub total_seconds: u32,
    /// Exact proven worst-case final quality (`0` if unsolved).
    pub worst_case_quality: u32,
    /// Effective quality target used during solving.
    pub goal_quality: u32,
    /// Total elapsed solve time in microseconds.
    pub elapsed_us: u64,
    /// Time-to-first-solution in microseconds (`None` if unsolved).
    pub ttfs_us: Option<u64>,
    /// Number of optional [`AfterstateScorer`] leaf evaluations performed (`0` in pure `Adapt-JPQ`).
    pub leaf_evals: u64,
    /// `true` if `cancel` was observed as set at any point during solving.
    pub cancelled: bool,
    /// `true` if the returned macro passed the final exact adversarial verification check.
    pub verified: bool,
}

#[inline]
fn is_cancelled(cancel: Option<&AtomicBool>) -> bool {
    cancel.is_some_and(|flag| flag.load(Ordering::Relaxed))
}

/// Tries closing a quality-met [`RobustState`] via [`ProgressFinishOracle`] (fixed `Normal`),
/// re-validating every returned suffix step through [`RobustState::apply_action`] (enforcing
/// `Primed` L2/L3 soundness).
fn try_oracle_close(
    st: &RobustState,
    spec: &ExpertRecipeSpec,
    caps: &OrbCaps,
    goal_q: u32,
    oracle: &mut ProgressFinishOracle,
    max_rem_actions: usize,
) -> Option<(Vec<ExpertAction>, RobustState)> {
    if st.completed {
        return Some((Vec::new(), *st));
    }
    if st.q_worst() < goal_q || st.fa_max_turns > 0 {
        return None;
    }
    let worst_es = st.to_worst_expert_state();
    let suffix =
        oracle.find_min_step_finish_sequence(&worst_es, spec, max_rem_actions.min(16) as u8)?;
    if suffix.len() > max_rem_actions {
        return None;
    }
    let mut cur = *st;
    let mut valid_suffix = Vec::with_capacity(suffix.len());
    for &act in &suffix {
        cur = cur.apply_action(spec, caps, goal_q, act)?;
        valid_suffix.push(act);
        if cur.completed {
            return Some((valid_suffix, cur));
        }
    }
    None
}

/// General FFXIV Endgame Quality + Progress Closure Oracle (`try_byregot_endgame_close`).
///
/// When `inner_quiet >= 7` and worst-case quality is within striking distance of `goal_q`,
/// evaluates canonical deterministic anti-Poor Byregot finisher templates (1–5 steps) followed
/// by `try_oracle_close`, verifying every step through exact [`RobustState::apply_action`].
pub(crate) fn try_byregot_endgame_close(
    st: &RobustState,
    spec: &ExpertRecipeSpec,
    caps: &OrbCaps,
    goal_q: u32,
    oracle: &mut ProgressFinishOracle,
    max_rem_actions: usize,
) -> Option<(Vec<ExpertAction>, RobustState)> {
    if st.completed || st.q_worst() >= goal_q || st.fa_max_turns > 0 || st.inner_quiet < 7 {
        return None;
    }
    if spec.job_level < 50 || max_rem_actions < 2 {
        return None;
    }
    // Fast O(1) trigger check: max 4-step burst under Innovation at IQ 10 is ~20.25 * base_quality.
    let bq = u64::from(spec.base_quality);
    let max_burst = (bq * 21).min(u64::from(u32::MAX)) as u32;
    if st.q_worst().saturating_add(max_burst) < goal_q {
        return None;
    }

    const TEMPLATES: &[&[ExpertAction]] = &[
        &[ExpertAction::ByregotsBlessing],
        &[ExpertAction::AdvancedTouch, ExpertAction::ByregotsBlessing],
        &[ExpertAction::StandardTouch, ExpertAction::ByregotsBlessing],
        &[
            ExpertAction::PreparatoryTouch,
            ExpertAction::ByregotsBlessing,
        ],
        &[ExpertAction::PrudentTouch, ExpertAction::ByregotsBlessing],
        &[ExpertAction::BasicTouch, ExpertAction::ByregotsBlessing],
        &[
            ExpertAction::StandardTouch,
            ExpertAction::AdvancedTouch,
            ExpertAction::ByregotsBlessing,
        ],
        &[
            ExpertAction::BasicTouch,
            ExpertAction::StandardTouch,
            ExpertAction::ByregotsBlessing,
        ],
        &[ExpertAction::TrainedFinesse, ExpertAction::ByregotsBlessing],
        &[ExpertAction::Innovation, ExpertAction::ByregotsBlessing],
        &[
            ExpertAction::Innovation,
            ExpertAction::PreparatoryTouch,
            ExpertAction::ByregotsBlessing,
        ],
        &[
            ExpertAction::BasicTouch,
            ExpertAction::StandardTouch,
            ExpertAction::AdvancedTouch,
            ExpertAction::ByregotsBlessing,
        ],
        &[
            ExpertAction::Innovation,
            ExpertAction::BasicTouch,
            ExpertAction::StandardTouch,
            ExpertAction::ByregotsBlessing,
        ],
        &[
            ExpertAction::Innovation,
            ExpertAction::StandardTouch,
            ExpertAction::AdvancedTouch,
            ExpertAction::ByregotsBlessing,
        ],
        &[
            ExpertAction::Innovation,
            ExpertAction::BasicTouch,
            ExpertAction::StandardTouch,
            ExpertAction::AdvancedTouch,
            ExpertAction::ByregotsBlessing,
        ],
        &[
            ExpertAction::Innovation,
            ExpertAction::PrudentTouch,
            ExpertAction::BasicTouch,
            ExpertAction::StandardTouch,
            ExpertAction::ByregotsBlessing,
        ],
        &[
            ExpertAction::Innovation,
            ExpertAction::PreparatoryTouch,
            ExpertAction::PreparatoryTouch,
            ExpertAction::ByregotsBlessing,
        ],
    ];

    let mut best: Option<(Vec<ExpertAction>, RobustState)> = None;
    for &tpl in TEMPLATES {
        if tpl.len() >= max_rem_actions {
            continue;
        }
        if tpl[0] == ExpertAction::Innovation && st.inno_min >= 3 {
            continue;
        }
        if tpl[0] == ExpertAction::AdvancedTouch && st.combo != ExpertCombo::StandardTouch {
            continue;
        }
        if tpl[0] == ExpertAction::StandardTouch && st.combo != ExpertCombo::BasicTouch {
            continue;
        }
        let mut cur = *st;
        let mut ok = true;
        for &a in tpl {
            let Some(ns) = cur.apply_action(spec, caps, goal_q, a) else {
                ok = false;
                break;
            };
            cur = ns;
            if cur.completed {
                break;
            }
        }
        if !ok {
            continue;
        }
        if cur.completed {
            let seq = tpl.to_vec();
            if best
                .as_ref()
                .is_none_or(|(_, b)| cur.secs_used < b.secs_used)
            {
                best = Some((seq, cur));
            }
            continue;
        }
        if cur.q_worst() >= goal_q {
            let rem = max_rem_actions.saturating_sub(tpl.len());
            let es = cur.to_worst_expert_state();
            let prem = spec.max_progress.saturating_sub(es.progress);
            let rem_u8 = rem.min(UNLIMITED_FINISH_HORIZON as usize) as u8;
            if oracle.upper_bound_progress_fast(&es, spec, rem_u8) < prem {
                continue;
            }
            if let Some((mut p_suf, done)) = try_oracle_close(&cur, spec, caps, goal_q, oracle, rem)
            {
                let mut full = Vec::with_capacity(tpl.len() + p_suf.len());
                full.extend_from_slice(tpl);
                full.append(&mut p_suf);
                if best
                    .as_ref()
                    .is_none_or(|(_, b)| done.secs_used < b.secs_used)
                {
                    best = Some((full, done));
                }
            }
        }
    }
    best
}

#[inline]
fn heuristic_score(st: &RobustState, spec: &ExpertRecipeSpec, goal_q: u32) -> f32 {
    if st.completed {
        return 1000.0 - f32::from(st.secs_used) * 0.5;
    }
    let q_ratio = if goal_q == 0 {
        1.0
    } else {
        (st.q_worst() as f32 / goal_q as f32).min(1.0)
    };
    let p_ratio = (st.prog_min as f32 / spec.max_progress.max(1) as f32).min(1.0);
    let dur_eff = f32::from(st.dur_min)
        + f32::from(st.manip_min) * 5.0
        + f32::from(st.wn_min) * 4.5
        + if st.tp_avail || st.tp_active {
            15.0
        } else {
            0.0
        };
    let cp_norm = f32::from(st.cp_min) / f32::from(spec.max_cp.max(1));
    let dur_norm = dur_eff / f32::from(spec.max_durability.max(1));
    let iq_bonus = if goal_q > 0 && st.q_worst() < goal_q {
        f32::from(st.inner_quiet) * 0.035
            + f32::from(st.inno_min.min(4)) * 0.015
            + f32::from(st.gs_min.min(3)) * 0.02
    } else {
        0.0
    };
    let byregot_potential =
        if goal_q > 0 && st.q_worst() < goal_q && st.inner_quiet >= 5 && st.cp_min >= 24 {
            let pot = 100.0 + 20.0 * f32::from(st.inner_quiet);
            let iq_mult = 1.0 + 0.1 * f32::from(st.inner_quiet);
            let buff_mult = 1.0
                + if st.inno_min > 0 { 0.5 } else { 0.0 }
                + if st.gs_min > 0 { 1.0 } else { 0.0 };
            let est =
                (spec.base_quality as f32 * pot * iq_mult * buff_mult / 100.0) / goal_q as f32;
            (q_ratio + est).min(1.05) - q_ratio
        } else {
            0.0
        };
    let goal_bonus = if goal_q > 0 && st.q_worst() >= goal_q {
        0.45
    } else {
        0.0
    };

    1.80 * q_ratio
        + 0.70 * byregot_potential
        + 0.55 * p_ratio
        + 0.45 * cp_norm
        + 0.25 * dur_norm
        + iq_bonus
        + goal_bonus
        - f32::from(st.secs_used) * 0.008
}

/// Physics-grounded CP-Equivalent Feasibility Surplus (`Margin = Fuel_CP - Cost_P - Cost_Q`),
/// used as the secondary diversity objective `score_b` alongside optional [`AfterstateScorer`] hooks.
#[inline]
fn heuristic_score_v2(
    st: &RobustState,
    spec: &ExpertRecipeSpec,
    goal_q: u32,
    tighten_mode: bool,
) -> (f32, f32) {
    if st.completed {
        let s = 100_000.0 - f32::from(st.secs_used) * 20.0;
        return (s, s);
    }

    let max_p = spec.max_progress.max(1) as f32;
    let base_p = spec.base_progress.max(1) as f32;
    let base_q = spec.base_quality.max(1) as f32;
    let prog_rem = spec.max_progress.saturating_sub(st.prog_min) as f32;
    let p_ratio = (st.prog_min as f32 / max_p).min(1.0);

    let (q_ratio, q_rem) = if goal_q == 0 {
        (1.0, 0.0)
    } else {
        (
            (st.q_worst() as f32 / goal_q as f32).min(1.0),
            goal_q.saturating_sub(st.q_worst()) as f32,
        )
    };

    let mut dur_cp: f32 = 88.0 / 30.0;
    if spec.manipulation_unlocked {
        dur_cp = dur_cp.min(96.0 / 40.0);
    }
    if spec.job_level >= 98 && spec.max_durability > 40 {
        let imm_gain = f32::from(spec.max_durability.saturating_sub(5)).max(30.0);
        dur_cp = dur_cp.min(112.0 / imm_gain);
    }
    dur_cp = dur_cp.clamp(1.60, 2.95);

    let tp_dur = if st.tp_active {
        20.0
    } else if st.tp_avail {
        17.0
    } else {
        0.0
    };
    let dur_eff =
        f32::from(st.dur_min) + f32::from(st.manip_min) * 5.0 + f32::from(st.wn_min) * 5.0 + tp_dur;

    let cp_per_p_unit = if spec.job_level >= 72 {
        (22.5 + 18.0 * dur_cp) / 5.2
    } else {
        (10.0 + 10.0 * dur_cp) / 1.8
    };
    let cp_per_q_unit_iq10 = (22.5 + 10.0 * dur_cp) / 3.45;

    let iq_mult = 1.0 + 0.1 * f32::from(st.inner_quiet);
    let ven_cp = if prog_rem > 0.0 && st.ven_min > 0 {
        let usable_p_units = (f32::from(st.ven_min) * 1.1).min(prog_rem / base_p);
        usable_p_units * cp_per_p_unit * 0.65
    } else {
        0.0
    };
    let mm_cp = if prog_rem > 0.0 && st.muscle_memory > 0 {
        let usable_p_units = 2.5f32.min(prog_rem / base_p);
        usable_p_units * cp_per_p_unit * 0.70
    } else {
        0.0
    };
    let inno_cp = if q_rem > 0.0 && st.inno_min > 0 {
        let usable_q_units = (f32::from(st.inno_min) * 0.75 * iq_mult).min(q_rem / base_q);
        usable_q_units * cp_per_q_unit_iq10 * 0.70
    } else {
        0.0
    };
    let gs_cp = if q_rem > 0.0 && st.gs_min > 0 {
        let usable_q_units = (1.5 * iq_mult).min(q_rem / base_q);
        usable_q_units * cp_per_q_unit_iq10 * 0.65
    } else {
        0.0
    };
    let combo_cp = if q_rem > 0.0 {
        match st.combo {
            ExpertCombo::BasicTouch => 14.0,
            ExpertCombo::StandardTouch => 24.0,
            ExpertCombo::None => 0.0,
        }
    } else {
        0.0
    };
    let dual_buff_cp = if prog_rem > 0.0 && q_rem > 0.0 && st.ven_min > 0 && st.inno_min > 0 {
        10.0 * f32::from(st.ven_min.min(st.inno_min))
    } else {
        0.0
    };

    let fuel_cp = f32::from(st.cp_min)
        + dur_eff * dur_cp
        + ven_cp
        + mm_cp
        + inno_cp
        + gs_cp
        + combo_cp
        + dual_buff_cp;

    let p_units_rem = prog_rem / base_p;
    let cost_p = p_units_rem * cp_per_p_unit;

    let q_units_rem = q_rem / base_q;
    let byregot_save_cp = if q_rem > 0.0 && spec.job_level >= 50 {
        let est_byr_units = (3.0 * 2.0 * 1.5f32).min(q_units_rem);
        let reg_cost = est_byr_units * cp_per_q_unit_iq10;
        let byr_cost = 24.0 + 4.5 + 10.0 * dur_cp;
        (reg_cost - byr_cost).max(0.0)
    } else {
        0.0
    };
    let ramp_scale = (q_units_rem / 12.0).clamp(0.0, 1.0);
    let missing_iq = f32::from(10u8.saturating_sub(st.inner_quiet));
    let avg_deficit = (1.0 - 0.035 * f32::from(st.inner_quiet)).max(0.65);
    let iq_ramp_cost = if q_rem > 0.0 && spec.job_level >= 11 {
        missing_iq * avg_deficit * 17.5 * ramp_scale
    } else {
        0.0
    };
    let cost_q = (q_units_rem * cp_per_q_unit_iq10 - byregot_save_cp).max(0.0) + iq_ramp_cost;

    let goal_bonus_cp = if goal_q > 0 && st.q_worst() >= goal_q {
        60.0
    } else {
        0.0
    };
    let sec_pen_cp = if tighten_mode {
        f32::from(st.secs_used) * 14.0
    } else {
        0.0
    };

    let margin_balanced =
        fuel_cp - cost_p - cost_q + goal_bonus_cp + 10.0 * (p_ratio + q_ratio) - sec_pen_cp;
    let margin_qual_lean =
        fuel_cp - 0.75 * cost_p - 1.25 * cost_q + goal_bonus_cp + 28.0 * q_ratio + 6.0 * p_ratio
            - sec_pen_cp;

    (margin_balanced, margin_qual_lean)
}

#[derive(Debug, Clone)]
struct StratifiedBeamNode {
    state: RobustState,
    actions: Vec<ExpertAction>,
    score_a: f32,
    score_b: f32,
}

/// 20-strata diverse beam selection across 5 progress regimes (`p==0`, `<20%`, `<45%`, `<75%`,
/// `>=75%`) × 4 Inner Quiet bands (`0..=2`, `3..=5`, `6..=8`, `9..=10`), plus global top quotas
/// under primary (`score_a`) and secondary (`score_b`) objectives.
fn select_stratified_beam(
    mut deduped: Vec<StratifiedBeamNode>,
    spec: &ExpertRecipeSpec,
    beam_width: usize,
    tighten_mode: bool,
) -> Vec<StratifiedBeamNode> {
    if deduped.len() <= beam_width {
        deduped.sort_by(|a, b| b.score_a.total_cmp(&a.score_a));
        return deduped;
    }

    let n = deduped.len();
    let mut chosen = vec![false; n];
    let mut selected_idx: Vec<usize> = Vec::with_capacity(beam_width);

    let (quota_a, quota_b) = if tighten_mode {
        ((beam_width * 75) / 100, (beam_width * 10) / 100)
    } else {
        ((beam_width * 45) / 100, (beam_width * 15) / 100)
    };

    // 1. Top by score_a.
    let mut order_a: Vec<usize> = (0..n).collect();
    if quota_a > 0 && quota_a < n {
        order_a.select_nth_unstable_by(quota_a, |&i, &j| {
            deduped[j].score_a.total_cmp(&deduped[i].score_a)
        });
        order_a[..quota_a].sort_by(|&i, &j| deduped[j].score_a.total_cmp(&deduped[i].score_a));
    } else {
        order_a.sort_by(|&i, &j| deduped[j].score_a.total_cmp(&deduped[i].score_a));
    }
    for &idx in order_a.iter().take(quota_a) {
        if !chosen[idx] {
            chosen[idx] = true;
            selected_idx.push(idx);
        }
    }

    // 2. Top by score_b.
    if quota_b > 0 && selected_idx.len() < beam_width {
        let mut order_b: Vec<usize> = (0..n).filter(|&i| !chosen[i]).collect();
        let take_b = quota_b
            .min(order_b.len())
            .min(beam_width - selected_idx.len());
        if take_b > 0 {
            if take_b < order_b.len() {
                order_b.select_nth_unstable_by(take_b, |&i, &j| {
                    deduped[j].score_b.total_cmp(&deduped[i].score_b)
                });
            }
            for &idx in order_b.iter().take(take_b) {
                chosen[idx] = true;
                selected_idx.push(idx);
            }
        }
    }

    // 3. Stratified round-robin across 20 (progress_regime × iq_band) strata.
    if selected_idx.len() < beam_width {
        let max_p = spec.max_progress.max(1);
        let mut strata: [Vec<usize>; 20] = std::array::from_fn(|_| Vec::new());
        for i in 0..n {
            if chosen[i] {
                continue;
            }
            let st = &deduped[i].state;
            let p_bin: usize = if st.prog_min == 0 {
                0
            } else {
                let pct = (u64::from(st.prog_min) * 100) / u64::from(max_p);
                if pct < 20 {
                    1
                } else if pct < 45 {
                    2
                } else if pct < 75 {
                    3
                } else {
                    4
                }
            };
            let iq_bin = match st.inner_quiet {
                0..=2 => 0,
                3..=5 => 1,
                6..=8 => 2,
                _ => 3,
            };
            strata[p_bin * 4 + iq_bin].push(i);
        }
        for (s_idx, bucket) in strata.iter_mut().enumerate() {
            if bucket.is_empty() {
                continue;
            }
            if (s_idx & 1) == 0 {
                bucket.sort_by(|&i, &j| deduped[j].score_a.total_cmp(&deduped[i].score_a));
            } else {
                bucket.sort_by(|&i, &j| deduped[j].score_b.total_cmp(&deduped[i].score_b));
            }
        }
        let mut cursors = [0usize; 20];
        loop {
            let mut progressed = false;
            for s in 0..20 {
                if selected_idx.len() >= beam_width {
                    break;
                }
                while cursors[s] < strata[s].len() {
                    let idx = strata[s][cursors[s]];
                    cursors[s] += 1;
                    if !chosen[idx] {
                        chosen[idx] = true;
                        selected_idx.push(idx);
                        progressed = true;
                        break;
                    }
                }
            }
            if !progressed || selected_idx.len() >= beam_width {
                break;
            }
        }
    }

    let mut out: Vec<StratifiedBeamNode> = Vec::with_capacity(selected_idx.len());
    let mut opt_nodes: Vec<Option<StratifiedBeamNode>> = deduped.into_iter().map(Some).collect();
    for idx in selected_idx {
        if let Some(node) = opt_nodes[idx].take() {
            out.push(node);
        }
    }
    out.sort_by(|a, b| b.score_a.total_cmp(&a.score_a));
    out
}

#[derive(Debug, Clone, Copy)]
enum AdaptiveStageKind {
    FastHeurShort,
    AfterstateScorerPass,
    JpqBeam { alpha_a: f32, alpha_b: f32 },
}

#[derive(Debug, Clone, Copy)]
struct AdaptiveStage {
    kind: AdaptiveStageKind,
    beam_width: usize,
    max_stage_ms: u64,
}

/// Solves a deterministic 0-violation robust crafting macro using the default `Adapt-JPQ`
/// multi-stage adaptive engine (zero model weights required).
///
/// Uses the thread-local [`ProgressFinishOracle`] for zero cold-start overhead.
pub fn solve_robust_macro(
    spec: &ExpertRecipeSpec,
    config: &RobustMacroConfig,
    cancel: Option<&AtomicBool>,
) -> RobustMacroSolveOutput {
    solve_robust_macro_with_scorer(spec, config, None, cancel)
}

/// Solves a deterministic 0-violation robust crafting macro with an optional [`AfterstateScorer`]
/// hook (`None` -> `Adapt-JPQ`, `Some(scorer)` -> `Adapt-Hybrid`).
pub fn solve_robust_macro_with_scorer(
    spec: &ExpertRecipeSpec,
    config: &RobustMacroConfig,
    scorer: Option<&dyn AfterstateScorer>,
    cancel: Option<&AtomicBool>,
) -> RobustMacroSolveOutput {
    with_tls_finish_oracle(|oracle| {
        solve_robust_macro_with_oracle(spec, config, scorer, cancel, oracle)
    })
}

/// Solves a deterministic 0-violation robust crafting macro reusing a caller-owned
/// [`ProgressFinishOracle`] instance.
pub fn solve_robust_macro_with_oracle(
    spec: &ExpertRecipeSpec,
    config: &RobustMacroConfig,
    scorer: Option<&dyn AfterstateScorer>,
    cancel: Option<&AtomicBool>,
    oracle: &mut ProgressFinishOracle,
) -> RobustMacroSolveOutput {
    let t0 = Instant::now();

    let mut eff_spec = spec.clone();
    if let Some(s) = config.specialist {
        eff_spec.specialist = s;
    }
    if let Some(m) = config.manipulation {
        eff_spec.manipulation_unlocked = m;
    }
    // Deterministic macros exclude MaterialMiracle.
    eff_spec.material_miracle_charges = 0;

    let goal_q = config
        .goal_quality
        .unwrap_or_else(|| effective_target_quality(&eff_spec))
        .min(eff_spec.max_quality);
    let max_actions = config.max_actions.clamp(1, 64);

    if is_cancelled(cancel) {
        return RobustMacroSolveOutput {
            status: RobustMacroStatus::Cancelled,
            actions: None,
            total_seconds: 0,
            worst_case_quality: 0,
            goal_quality: goal_q,
            elapsed_us: t0.elapsed().as_micros() as u64,
            ttfs_us: None,
            leaf_evals: 0,
            cancelled: true,
            verified: false,
        };
    }

    let caps = OrbCaps::from_spec(&eff_spec);
    let init = RobustState::initial(&eff_spec, config.initial_quality);

    let mut leaf_evals = 0u64;
    let mut best_sol: Option<Vec<ExpertAction>> = None;
    let mut best_secs: u32 = u32::MAX;
    let mut best_worst_q: u32 = 0;
    let mut ttfs_us: Option<u64> = None;

    let finalize = |sol_opt: Option<Vec<ExpertAction>>,
                    worst_q_est: u32,
                    proven_infeasible: bool,
                    was_cancelled: bool,
                    ttfs: Option<u64>,
                    leaves: u64|
     -> RobustMacroSolveOutput {
        let elapsed_us = t0.elapsed().as_micros() as u64;
        if let Some(seq) = sol_opt {
            if config.verify_solution {
                let vres = verify_robust_macro_adversarial_with_initial_quality(
                    &eff_spec,
                    &seq,
                    config.initial_quality,
                    goal_q,
                );
                debug_assert!(
                    vres.passed,
                    "robust macro solver emitted a macro that failed exact adversarial verification: {:?}",
                    vres.failure
                );
                if vres.passed {
                    return RobustMacroSolveOutput {
                        status: RobustMacroStatus::Solved,
                        total_seconds: vres.total_seconds,
                        worst_case_quality: vres.worst_case_quality,
                        actions: Some(seq),
                        goal_quality: goal_q,
                        elapsed_us,
                        ttfs_us: ttfs,
                        leaf_evals: leaves,
                        cancelled: was_cancelled,
                        verified: true,
                    };
                }
                return RobustMacroSolveOutput {
                    status: if was_cancelled {
                        RobustMacroStatus::Cancelled
                    } else {
                        RobustMacroStatus::BudgetExhausted
                    },
                    actions: None,
                    total_seconds: 0,
                    worst_case_quality: 0,
                    goal_quality: goal_q,
                    elapsed_us,
                    ttfs_us: None,
                    leaf_evals: leaves,
                    cancelled: was_cancelled,
                    verified: false,
                };
            }
            let total_seconds = macro_total_seconds(&seq);
            return RobustMacroSolveOutput {
                status: RobustMacroStatus::Solved,
                actions: Some(seq),
                total_seconds,
                worst_case_quality: worst_q_est,
                goal_quality: goal_q,
                elapsed_us,
                ttfs_us: ttfs,
                leaf_evals: leaves,
                cancelled: was_cancelled,
                verified: false,
            };
        }

        let status = if was_cancelled {
            RobustMacroStatus::Cancelled
        } else if proven_infeasible {
            RobustMacroStatus::Infeasible
        } else {
            RobustMacroStatus::BudgetExhausted
        };
        RobustMacroSolveOutput {
            status,
            actions: None,
            total_seconds: 0,
            worst_case_quality: 0,
            goal_quality: goal_q,
            elapsed_us,
            ttfs_us: ttfs,
            leaf_evals: leaves,
            cancelled: was_cancelled,
            verified: false,
        }
    };

    #[allow(clippy::too_many_arguments)]
    fn record_sol(
        t0: Instant,
        best_sol: &mut Option<Vec<ExpertAction>>,
        best_secs: &mut u32,
        best_worst_q: &mut u32,
        ttfs_us: &mut Option<u64>,
        sol: Vec<ExpertAction>,
        secs: u32,
        worst_q: u32,
    ) {
        if ttfs_us.is_none() {
            *ttfs_us = Some(t0.elapsed().as_micros() as u64);
        }
        if secs < *best_secs
            || (secs == *best_secs && best_sol.as_ref().is_some_and(|prev| sol.len() < prev.len()))
        {
            *best_secs = secs;
            *best_worst_q = worst_q;
            *best_sol = Some(sol);
        }
    }

    // Instant Step-0 closure check (e.g. pure-progress or pre-padded HQ materials).
    if init.q_worst() >= goal_q
        && let Some((suffix, done)) =
            try_oracle_close(&init, &eff_spec, &caps, goal_q, oracle, max_actions)
    {
        record_sol(
            t0,
            &mut best_sol,
            &mut best_secs,
            &mut best_worst_q,
            &mut ttfs_us,
            suffix,
            u32::from(done.secs_used),
            done.q_worst(),
        );
        return finalize(best_sol, best_worst_q, false, false, ttfs_us, leaf_evals);
    }

    // Instant TrainedEye check (optimal whenever legal and goal_q > 0).
    if goal_q > 0
        && init.q_worst() < goal_q
        && max_actions >= 2
        && let Some(after_te) =
            init.apply_action(&eff_spec, &caps, goal_q, ExpertAction::TrainedEye)
        && let Some((mut suffix, done)) =
            try_oracle_close(&after_te, &eff_spec, &caps, goal_q, oracle, max_actions - 1)
    {
        let mut full = Vec::with_capacity(1 + suffix.len());
        full.push(ExpertAction::TrainedEye);
        full.append(&mut suffix);
        record_sol(
            t0,
            &mut best_sol,
            &mut best_secs,
            &mut best_worst_q,
            &mut ttfs_us,
            full,
            u32::from(done.secs_used),
            done.q_worst(),
        );
        return finalize(best_sol, best_worst_q, false, false, ttfs_us, leaf_evals);
    }

    let mut was_cancelled = false;

    #[allow(clippy::too_many_arguments)]
    let run_one_pass = |kind: AdaptiveStageKind,
                        beam_width: usize,
                        stage_deadline: Instant,
                        tighten_mode: bool,
                        jpq_opt: Option<(&JointPqDp, &JointPqDp)>,
                        best_sol: &mut Option<Vec<ExpertAction>>,
                        best_secs: &mut u32,
                        best_worst_q: &mut u32,
                        ttfs_us: &mut Option<u64>,
                        leaf_evals: &mut u64,
                        was_cancelled: &mut bool,
                        oracle: &mut ProgressFinishOracle|
     -> bool {
        if matches!(kind, AdaptiveStageKind::AfterstateScorerPass) && scorer.is_none() {
            return false;
        }

        let mut pareto_groups: HashMap<u64, Vec<usize>> = HashMap::with_capacity(beam_width * 4);
        let mut next_candidates: Vec<StratifiedBeamNode> = Vec::with_capacity(beam_width * 12);
        let mut frontier: Vec<StratifiedBeamNode> = vec![StratifiedBeamNode {
            state: init,
            actions: Vec::new(),
            score_a: 0.0,
            score_b: 0.0,
        }];
        let mut any_truncated = false;
        let mut timed_out = false;

        for depth in 0..max_actions {
            if frontier.is_empty() {
                break;
            }
            if is_cancelled(cancel) {
                *was_cancelled = true;
                break;
            }
            if Instant::now() >= stage_deadline {
                timed_out = true;
                break;
            }
            if *best_secs < u32::MAX {
                let min_f = frontier
                    .iter()
                    .map(|n| u32::from(n.state.secs_used))
                    .min()
                    .unwrap_or(u32::MAX);
                if min_f + 3 >= *best_secs {
                    break;
                }
            }
            if !tighten_mode && best_sol.is_some() {
                break;
            }

            next_candidates.clear();
            let rem_actions = max_actions.saturating_sub(depth + 1);
            for (p_idx, node) in frontier.iter().enumerate() {
                if (p_idx & 15) == 0 {
                    if is_cancelled(cancel) {
                        *was_cancelled = true;
                        break;
                    }
                    if Instant::now() >= stage_deadline {
                        timed_out = true;
                        break;
                    }
                }
                let min_rem_secs = if node.state.q_worst() < goal_q { 6 } else { 3 };
                if u32::from(node.state.secs_used) + min_rem_secs >= *best_secs {
                    continue;
                }
                for &act in &MACRO_CANDIDATE_ACTIONS {
                    if !node.state.is_strictly_legal(&eff_spec, act)
                        || is_pruned_macro_action(&node.state, &eff_spec, &caps, goal_q, act)
                    {
                        continue;
                    }
                    let Some(ns) = node.state.apply_action(&eff_spec, &caps, goal_q, act) else {
                        continue;
                    };
                    if u32::from(ns.secs_used) >= *best_secs {
                        continue;
                    }
                    if ns.completed {
                        let mut full = node.actions.clone();
                        full.push(act);
                        record_sol(
                            t0,
                            best_sol,
                            best_secs,
                            best_worst_q,
                            ttfs_us,
                            full,
                            u32::from(ns.secs_used),
                            ns.q_worst(),
                        );
                        continue;
                    }
                    if rem_actions == 0 {
                        continue;
                    }
                    let min_after_secs = if ns.q_worst() < goal_q { 6 } else { 3 };
                    if u32::from(ns.secs_used) + min_after_secs >= *best_secs {
                        continue;
                    }
                    let mut acts = Vec::with_capacity(node.actions.len() + 1);
                    acts.extend_from_slice(&node.actions);
                    acts.push(act);
                    next_candidates.push(StratifiedBeamNode {
                        state: ns,
                        actions: acts,
                        score_a: 0.0,
                        score_b: 0.0,
                    });
                }
            }

            if *was_cancelled || next_candidates.is_empty() {
                break;
            }

            // 1. Exact same-layer Pareto dominance dedup.
            pareto_groups.clear();
            let mut alive = vec![true; next_candidates.len()];
            for i in 0..next_candidates.len() {
                if (i & 63) == 0 && is_cancelled(cancel) {
                    *was_cancelled = true;
                    break;
                }
                let key = next_candidates[i].state.pareto_bucket_key();
                let group = pareto_groups.entry(key).or_default();
                let mut dominated = false;
                for &j in group.iter() {
                    if !alive[j] {
                        continue;
                    }
                    let dom = if tighten_mode {
                        next_candidates[j]
                            .state
                            .dominates(&next_candidates[i].state)
                    } else {
                        next_candidates[j]
                            .state
                            .dominates_feasibility(&next_candidates[i].state)
                    };
                    if dom {
                        dominated = true;
                        break;
                    }
                }
                if dominated {
                    alive[i] = false;
                    continue;
                }
                for &j in group.iter() {
                    if !alive[j] {
                        continue;
                    }
                    let dom = if tighten_mode {
                        next_candidates[i]
                            .state
                            .dominates(&next_candidates[j].state)
                    } else {
                        next_candidates[i]
                            .state
                            .dominates_feasibility(&next_candidates[j].state)
                    };
                    if dom {
                        alive[j] = false;
                    }
                }
                group.push(i);
            }

            if *was_cancelled {
                break;
            }

            // 2. O(1) Lagrangian UB dead-end pruning + oracle/Byregot endgame closure + JointPqDp::adm prune.
            let rem_u8 = rem_actions.min(UNLIMITED_FINISH_HORIZON as usize) as u8;
            let mut deduped: Vec<StratifiedBeamNode> =
                Vec::with_capacity(next_candidates.len().min(beam_width * 4));
            for (i, node) in next_candidates.drain(..).enumerate() {
                if !alive[i] {
                    continue;
                }
                if (i & 31) == 0 {
                    if is_cancelled(cancel) {
                        *was_cancelled = true;
                        break;
                    }
                    if Instant::now() >= stage_deadline {
                        timed_out = true;
                        break;
                    }
                }
                let ns = node.state;
                let min_after_secs = if ns.q_worst() < goal_q { 6 } else { 3 };
                if u32::from(ns.secs_used) + min_after_secs >= *best_secs {
                    continue;
                }
                let worst_es = ns.to_worst_expert_state();
                let prog_rem = eff_spec.max_progress.saturating_sub(worst_es.progress);
                if oracle.upper_bound_progress_fast(&worst_es, &eff_spec, rem_u8) < prog_rem {
                    continue;
                }
                if ns.q_worst() >= goal_q && ns.fa_max_turns == 0 {
                    if let Some((mut suffix, done)) =
                        try_oracle_close(&ns, &eff_spec, &caps, goal_q, oracle, rem_actions)
                    {
                        let mut full = node.actions;
                        full.append(&mut suffix);
                        record_sol(
                            t0,
                            best_sol,
                            best_secs,
                            best_worst_q,
                            ttfs_us,
                            full,
                            u32::from(done.secs_used),
                            done.q_worst(),
                        );
                        continue;
                    }
                    if !caps.has_primed {
                        continue;
                    }
                } else if !tighten_mode
                    && ns.inner_quiet >= 7
                    && ns.fa_max_turns == 0
                    && let Some((mut suffix, done)) = try_byregot_endgame_close(
                        &ns,
                        &eff_spec,
                        &caps,
                        goal_q,
                        oracle,
                        rem_actions,
                    )
                {
                    let mut full = node.actions;
                    full.append(&mut suffix);
                    record_sol(
                        t0,
                        best_sol,
                        best_secs,
                        best_worst_q,
                        ttfs_us,
                        full,
                        u32::from(done.secs_used),
                        done.q_worst(),
                    );
                    continue;
                }
                if goal_q > 0
                    && let Some((jpq_adm, _)) = jpq_opt
                {
                    let Some(adm_f) = jpq_adm.eval_future_q(&ns, &eff_spec, true) else {
                        continue;
                    };
                    if ns.q_n.saturating_add(adm_f) < goal_q {
                        continue;
                    }
                }
                deduped.push(node);
            }

            if *was_cancelled || deduped.is_empty() || (!tighten_mode && best_sol.is_some()) {
                break;
            }

            // 3. Score surviving candidates.
            match kind {
                AdaptiveStageKind::FastHeurShort => {
                    for node in &mut deduped {
                        let base = heuristic_score(&node.state, &eff_spec, goal_q);
                        let s = if tighten_mode {
                            base - f32::from(node.state.secs_used) * 0.015
                        } else {
                            base
                        };
                        node.score_a = s;
                        node.score_b = s;
                    }
                }
                AdaptiveStageKind::JpqBeam { alpha_a, alpha_b } => {
                    let (jpq_adm, jpq_tight) = jpq_opt.expect("jpq tables for JpqBeam");
                    let max_p_f = eff_spec.max_progress.max(1) as f32;
                    let goal_q_f = goal_q as f32;
                    for node in &mut deduped {
                        let ns = node.state;
                        let qw = ns.q_worst();
                        let qw_f = qw as f32;
                        let p_frac = (ns.prog_min as f32 / max_p_f).min(1.0);
                        let poor_risk_pen: f32 =
                            if caps.has_excellent_poor && ns.q_p <= ns.q_n && qw < goal_q {
                                let iq_mult = 1.0 + 0.1 * f32::from(ns.inner_quiet);
                                let buff_mult = if ns.inno_min > 0 { 1.5 } else { 1.0 };
                                0.5 * (eff_spec.base_quality as f32) * iq_mult * buff_mult
                            } else {
                                0.0
                            };
                        let (sa, sb) = match jpq_tight.eval_future_q(&ns, &eff_spec, false) {
                            Some(tf) => (
                                qw_f + alpha_a * tf as f32 - poor_risk_pen
                                    + 0.02 * p_frac * goal_q_f,
                                qw_f + alpha_b * tf as f32 - poor_risk_pen
                                    + 0.02 * p_frac * goal_q_f,
                            ),
                            None => {
                                let adm_f =
                                    jpq_adm.eval_future_q(&ns, &eff_spec, true).unwrap_or(0);
                                (
                                    qw_f + 0.50 * adm_f as f32 - 40_000.0,
                                    qw_f + 0.50 * adm_f as f32 - 40_000.0,
                                )
                            }
                        };
                        node.score_a = sa;
                        node.score_b = sb;
                    }
                }
                AdaptiveStageKind::AfterstateScorerPass => {
                    let sc = scorer.expect("scorer present for AfterstateScorerPass");
                    let mut scored = 0usize;
                    for node in &mut deduped {
                        if (scored & 15) == 0 {
                            if is_cancelled(cancel) {
                                *was_cancelled = true;
                                break;
                            }
                            if Instant::now() >= stage_deadline {
                                timed_out = true;
                                break;
                            }
                        }
                        let worst_es = node.state.to_worst_expert_state();
                        let val = sc.score_afterstate(&worst_es, &eff_spec, goal_q);
                        *leaf_evals += 1;
                        let (_, sb_heur) =
                            heuristic_score_v2(&node.state, &eff_spec, goal_q, tighten_mode);
                        let q_tie = if goal_q > 0 {
                            (node.state.q_worst() as f32 / goal_q as f32).min(1.0) * 0.01
                        } else {
                            0.0
                        };
                        let sec_pen = if tighten_mode {
                            0.022 * (f32::from(node.state.secs_used) + val.est_remaining_seconds)
                        } else {
                            0.0
                        };
                        node.score_a = val.value + q_tie - sec_pen;
                        node.score_b = sb_heur;
                        scored += 1;
                    }
                    if *was_cancelled {
                        break;
                    }
                    if scored < deduped.len() {
                        any_truncated = true;
                    }
                    deduped.truncate(scored);
                }
            }

            if deduped.len() > beam_width {
                any_truncated = true;
            }
            frontier = select_stratified_beam(deduped, &eff_spec, beam_width, tighten_mode);
        }

        // Exhaustive infeasibility proof holds iff zero truncation, zero timeout, and not cancelled.
        !tighten_mode && best_sol.is_none() && !any_truncated && !timed_out && !*was_cancelled
    };

    let global_deadline = t0 + Duration::from_millis(config.max_budget_ms);

    // Default `Adapt-JPQ` schedule (inserts `AfterstateScorerPass` to form `Adapt-Hybrid` when hooked).
    let mut feas_stages: Vec<AdaptiveStage> = Vec::with_capacity(5);
    feas_stages.push(AdaptiveStage {
        kind: AdaptiveStageKind::FastHeurShort,
        beam_width: 256,
        max_stage_ms: 60,
    });
    if scorer.is_some() {
        feas_stages.push(AdaptiveStage {
            kind: AdaptiveStageKind::AfterstateScorerPass,
            beam_width: 256,
            max_stage_ms: 250,
        });
    }
    feas_stages.push(AdaptiveStage {
        kind: AdaptiveStageKind::JpqBeam {
            alpha_a: 0.90,
            alpha_b: 0.98,
        },
        beam_width: 1024,
        max_stage_ms: 450,
    });
    feas_stages.push(AdaptiveStage {
        kind: AdaptiveStageKind::JpqBeam {
            alpha_a: 0.84,
            alpha_b: 0.94,
        },
        beam_width: 2048,
        max_stage_ms: 1200,
    });
    feas_stages.push(AdaptiveStage {
        kind: AdaptiveStageKind::JpqBeam {
            alpha_a: 0.82,
            alpha_b: 0.92,
        },
        beam_width: 4096,
        max_stage_ms: 2500,
    });

    let mut jpq_cache: Option<(JointPqDp, JointPqDp)> = None;
    let mut proven_infeasible = false;

    // Phase 1: Feasibility-First Adaptive Escalation.
    for stage in &feas_stages {
        if best_sol.is_some() || Instant::now() >= global_deadline {
            break;
        }
        if is_cancelled(cancel) {
            was_cancelled = true;
            break;
        }
        let stage_deadline =
            (Instant::now() + Duration::from_millis(stage.max_stage_ms)).min(global_deadline);
        let jpq_ref = if matches!(stage.kind, AdaptiveStageKind::JpqBeam { .. }) {
            if jpq_cache.is_none() {
                let Some(adm) =
                    JointPqDp::build(&eff_spec, &caps, false, cancel, Some(global_deadline))
                else {
                    if is_cancelled(cancel) {
                        was_cancelled = true;
                    }
                    break;
                };
                let Some(tight) =
                    JointPqDp::build(&eff_spec, &caps, true, cancel, Some(global_deadline))
                else {
                    if is_cancelled(cancel) {
                        was_cancelled = true;
                    }
                    break;
                };
                jpq_cache = Some((adm, tight));
            }
            jpq_cache.as_ref().map(|(a, t)| (a, t))
        } else {
            None
        };

        let infeas = run_one_pass(
            stage.kind,
            stage.beam_width,
            stage_deadline,
            false,
            jpq_ref,
            &mut best_sol,
            &mut best_secs,
            &mut best_worst_q,
            &mut ttfs_us,
            &mut leaf_evals,
            &mut was_cancelled,
            oracle,
        );
        if infeas {
            proven_infeasible = true;
            break;
        }
        if was_cancelled {
            break;
        }
    }

    // Phase 2: Fast Post-Incumbent Tightening Pass (only if solved, >12s, budget & not cancelled).
    if best_sol.is_some()
        && best_secs > 12
        && config.tighten_width > 0
        && config.tighten_budget_ms > 0
        && !was_cancelled
        && !is_cancelled(cancel)
        && Instant::now() < global_deadline
    {
        let tight_w = if best_sol.as_ref().is_some_and(|s| s.len() <= 15) {
            config.tighten_width.min(256)
        } else {
            config.tighten_width
        };
        let stage_deadline =
            (Instant::now() + Duration::from_millis(config.tighten_budget_ms)).min(global_deadline);
        let _ = run_one_pass(
            AdaptiveStageKind::FastHeurShort,
            tight_w,
            stage_deadline,
            true,
            None,
            &mut best_sol,
            &mut best_secs,
            &mut best_worst_q,
            &mut ttfs_us,
            &mut leaf_evals,
            &mut was_cancelled,
            oracle,
        );
    }

    finalize(
        best_sol,
        best_worst_q,
        proven_infeasible,
        was_cancelled,
        ttfs_us,
        leaf_evals,
    )
}
