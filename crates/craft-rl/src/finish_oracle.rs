//! Independent MIT pure-progress deterministic completion oracle (`ProgressFinishOracle`).
//!
//! Provides zero-cold-start, sub-microsecond hot queries for:
//! - Deterministic completion feasibility within an optional step horizon (`can_finish`)
//! - Root & low-margin safety action masking with graceful fallback (`safe_action_mask`)
//! - Minimum-step deterministic progress finish sequence once target quality is met
//!   (`find_min_step_finish_sequence`)
//!
//! Uses only 100%-deterministic pure-progress & resource-recovery actions under worst-case
//! `Normal` future conditions (preserving exact step-0 condition and `GoodOmen -> Good`),
//! four strictly admissible Lagrangian upper bounds, an O(1) high-margin greedy fast path,
//! and a bounded dominance-pruned cache (8,192 slots, 128 KiB).

use std::cell::RefCell;

use craft_sim::{
    CraftCondition, EXPERT_ACTION_COUNT, ExpertAction, ExpertBuffs, ExpertCombo, ExpertRecipeSpec,
    ExpertSim, ExpertState,
};

/// Bounded cache capacity (power of two). `8192 * 16 bytes = 128 KiB` (zero cache-line splits, 4 entries/line).
pub const FINISH_CACHE_SLOTS: usize = 8192;
const FINISH_CACHE_MASK: usize = FINISH_CACHE_SLOTS - 1;
const FINISH_CACHE_GEN_MASK: u16 = 0x0FFF; // 12-bit generation (1..=4095) folded into key[52..64]
const FINISH_CACHE_GEN_SHIFT: u32 = 52;
#[cfg(test)]
const FINISH_CACHE_K52_MASK: u64 = (1u64 << FINISH_CACHE_GEN_SHIFT) - 1;
const FINISH_CACHE_OK_REM_MASK: u32 = 0x03FF_FFFF; // 26-bit prog_rem (up to 67M)
const FINISH_CACHE_ACTION_SHIFT: u32 = 26;

/// Effective pure-progress step horizon when no artificial `max_steps_limit` is active (`None`).
/// Fits cleanly into the 7-bit packed horizon field (`<= 127`) while far exceeding any feasible
/// pure-progress sequence in FFXIV crafting.
pub const UNLIMITED_FINISH_HORIZON: u8 = 120;

/// Pure-progress deterministic action set (ordered roughly from highest progress / utility first
/// for fast DFS witness discovery). `RapidSynthesis` is only considered when `steady_hand_left > 0`
/// (100% deterministic under `Normal`).
const PURE_PROGRESS_ACTIONS: [ExpertAction; 17] = [
    ExpertAction::RapidSynthesis,
    ExpertAction::IntensiveSynthesis,
    ExpertAction::Groundwork,
    ExpertAction::CarefulSynthesis,
    ExpertAction::PrudentSynthesis,
    ExpertAction::BasicSynthesis,
    ExpertAction::MuscleMemory,
    ExpertAction::Veneration,
    ExpertAction::StellarSteadyHand,
    ExpertAction::TrainedPerfection,
    ExpertAction::HeartAndSoul,
    ExpertAction::ImmaculateMend,
    ExpertAction::MasterMend,
    ExpertAction::Manipulation,
    ExpertAction::WasteNot,
    ExpertAction::WasteNot2,
    ExpertAction::TricksOfTheTrade,
];

/// Result of `ProgressFinishOracle::safe_action_mask`.
#[derive(Debug, Clone)]
pub struct SafeActionMaskResult {
    /// Allowed actions after applying the deterministic finish safety mask (or graceful fallback).
    pub actions: Vec<ExpertAction>,
    /// Bitmask indexed by `ExpertAction::bit_index()` (`0..EXPERT_ACTION_COUNT`).
    pub mask: [bool; EXPERT_ACTION_COUNT],
    /// `true` if at least one action guarantees 100% deterministic completion within the horizon.
    pub has_guaranteed_safe: bool,
}

#[derive(Debug, Clone, Copy, Default)]
#[repr(C, align(16))]
struct FinishCacheEntry {
    /// Lower 49 bits (`0..49`): packed progress-only state + `steps_rem`;
    /// bits `49..52` (3 bits): `final_appraisal` (`0..=7`), forming 52-bit `k52`;
    /// upper 12 bits (`52..64`): `generation` (`1..=4095`).
    /// `0` means unused.
    key: u64,
    /// Lower 26 bits: largest `prog_rem` proven REACHABLE; upper 6 bits: `best_action_plus1` (`0` = none).
    ok_and_action: u32,
    /// Smallest `prog_rem` proven UNREACHABLE from `(key, steps_rem)` (`u32::MAX` = unknown).
    proven_min_fail_rem: u32,
}

const _: () = assert!(std::mem::size_of::<FinishCacheEntry>() == 16);

impl FinishCacheEntry {
    #[inline(always)]
    fn proven_max_ok_rem(self) -> u32 {
        self.ok_and_action & FINISH_CACHE_OK_REM_MASK
    }

    #[inline(always)]
    fn best_action_plus1(self) -> u8 {
        (self.ok_and_action >> FINISH_CACHE_ACTION_SHIFT) as u8
    }

    #[inline(always)]
    fn pack_ok_and_action(ok_rem: u32, action_plus1: u8) -> u32 {
        (ok_rem & FINISH_CACHE_OK_REM_MASK) | (u32::from(action_plus1) << FINISH_CACHE_ACTION_SHIFT)
    }
}

/// Fast structural key capturing every `ExpertRecipeSpec` field used by `SpecProgressParams`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SpecQuickKey {
    bp: u32,
    max_progress: u32,
    max_durability: u16,
    max_cp: u16,
    job_level: u8,
    flags: u8,
}

impl SpecQuickKey {
    #[inline(always)]
    fn from_spec(spec: &ExpertRecipeSpec) -> Self {
        Self {
            bp: spec.base_progress,
            max_progress: spec.max_progress,
            max_durability: spec.max_durability,
            max_cp: spec.max_cp,
            job_level: spec.job_level,
            flags: u8::from(spec.manipulation_unlocked) | (u8::from(spec.specialist) << 1),
        }
    }
}

/// Precomputed per-recipe pure-progress constants & Lagrangian pricing parameters.
#[derive(Debug, Clone, Copy, Default)]
struct SpecProgressParams {
    max_progress: u32,
    job_level: u8,
    specialist: bool,
    p_basic: u32,
    p_careful: u32,
    p_ground: u32,
    p_rapid: u32,
    p_intensive: u32,
    p_mm: u32,
    /// Maximum base potency of repeatable deterministic actions (`Basic/Careful/Groundwork/Prudent`).
    max_std_pot_prog: u32,
    /// Best achievable durability per 1 CP across unlocked durability/WasteNot skills (non-Primed).
    best_dur_per_cp: f32,
    /// Minimum CP per 1 point of durability (`1.0 / best_dur_per_cp`).
    min_cp_per_dur: f32,
    /// Max raw progress per base durability point (repeatable actions, including Veneration 1.5x).
    max_raw_prog_per_dur: f32,
    /// Max extra progress per CP above 0-CP `BasicSynthesis` baseline (for Bound 3).
    max_extra_prog_per_cp: f32,
    /// Max progress per virtual CP (`cp + min_cp_per_dur * dur`) for repeatable actions (for Bound 4).
    max_prog_per_vcp: f32,
    /// Max durability saved per turn of `WasteNot` (10 if Groundwork unlocked else 5).
    wn_dur_per_turn: u32,
}

impl SpecProgressParams {
    fn from_spec(spec: &ExpertRecipeSpec) -> Self {
        let bp = spec.base_progress.max(1);
        let lv = spec.job_level;
        let p_basic = bp * (if lv < 31 { 100 } else { 120 }) / 100;
        let p_careful = if lv >= 62 {
            bp * (if lv < 82 { 150 } else { 180 }) / 100
        } else {
            0
        };
        let p_ground = if lv >= 72 {
            bp * (if lv < 86 { 300 } else { 360 }) / 100
        } else {
            0
        };
        let p_prudent = if lv >= 88 { bp * 180 / 100 } else { 0 };
        let p_rapid = if lv >= 9 {
            bp * (if lv < 63 { 250 } else { 500 }) / 100
        } else {
            0
        };
        let p_intensive = if lv >= 78 { bp * 400 / 100 } else { 0 };
        let p_mm = if lv >= 54 { bp * 300 / 100 } else { 0 };

        let max_std_pot_prog = p_basic.max(p_careful).max(p_ground).max(p_prudent);

        let wn_dur_per_turn: u32 = if lv >= 72 { 10 } else { 5 };
        let mut best_dur_per_cp = 0.0f32;
        if lv >= 7 {
            best_dur_per_cp = best_dur_per_cp.max(30.0 / 88.0);
        }
        if lv >= 15 {
            best_dur_per_cp = best_dur_per_cp.max((4 * wn_dur_per_turn) as f32 / 56.0);
        }
        if lv >= 47 {
            best_dur_per_cp = best_dur_per_cp.max((8 * wn_dur_per_turn) as f32 / 98.0);
        }
        if lv >= 65 && spec.manipulation_unlocked {
            best_dur_per_cp = best_dur_per_cp.max(40.0 / 96.0);
        }
        if lv >= 98 {
            let max_gain = spec.max_durability.saturating_sub(1).max(1) as f32;
            best_dur_per_cp = best_dur_per_cp.max(max_gain / 112.0);
        }
        if best_dur_per_cp < 1e-4 {
            best_dur_per_cp = 0.0;
        }
        let min_cp_per_dur = if best_dur_per_cp > 0.0 {
            1.0 / best_dur_per_cp
        } else {
            1e5
        };

        let ven_mult = if lv >= 15 { 1.5f32 } else { 1.0f32 };
        let mut max_raw_prog_per_dur = (p_basic as f32 * ven_mult) / 10.0;
        if p_careful > 0 {
            max_raw_prog_per_dur = max_raw_prog_per_dur.max((p_careful as f32 * ven_mult) / 10.0);
        }
        if p_ground > 0 {
            max_raw_prog_per_dur = max_raw_prog_per_dur.max((p_ground as f32 * ven_mult) / 20.0);
        }
        if p_prudent > 0 {
            max_raw_prog_per_dur = max_raw_prog_per_dur.max((p_prudent as f32 * ven_mult) / 5.0);
        }

        let mut max_extra_prog_per_cp = 0.0f32;
        if lv >= 15 {
            let ven_target = max_std_pot_prog.max(p_rapid).max(p_intensive) as f32;
            max_extra_prog_per_cp = max_extra_prog_per_cp.max((4.0 * 0.5 * ven_target) / 18.0);
        }
        if p_careful > p_basic {
            max_extra_prog_per_cp =
                max_extra_prog_per_cp.max(((p_careful - p_basic) as f32 * ven_mult) / 7.0);
        }
        if p_ground > p_basic {
            max_extra_prog_per_cp =
                max_extra_prog_per_cp.max(((p_ground - p_basic) as f32 * ven_mult) / 18.0);
        }
        if p_prudent > p_basic {
            max_extra_prog_per_cp =
                max_extra_prog_per_cp.max(((p_prudent - p_basic) as f32 * ven_mult) / 18.0);
        }

        let mut max_prog_per_vcp = 0.0f32;
        let repeatable: [(u32, f32, f32); 4] = [
            (p_basic, 0.0, 10.0),
            (p_careful, 7.0, 10.0),
            (p_ground, 18.0, 20.0),
            (p_prudent, 18.0, 5.0),
        ];
        for (prog, cp_c, dur_c) in repeatable {
            if prog == 0 {
                continue;
            }
            let vcost_no_ven = cp_c + min_cp_per_dur * dur_c;
            if vcost_no_ven > 1e-4 {
                max_prog_per_vcp = max_prog_per_vcp.max(prog as f32 / vcost_no_ven);
            }
            if lv >= 15 {
                let vcost_ven = cp_c + 4.5 + min_cp_per_dur * dur_c;
                if vcost_ven > 1e-4 {
                    max_prog_per_vcp = max_prog_per_vcp.max((prog as f32 * 1.5) / vcost_ven);
                }
            }
        }

        Self {
            max_progress: spec.max_progress,
            job_level: lv,
            specialist: spec.specialist,
            p_basic,
            p_careful,
            p_ground,
            p_rapid,
            p_intensive,
            p_mm,
            max_std_pot_prog,
            best_dur_per_cp,
            min_cp_per_dur,
            max_raw_prog_per_dur,
            max_extra_prog_per_cp,
            max_prog_per_vcp,
            wn_dur_per_turn,
        }
    }
}

/// Independent MIT pure-progress deterministic completion oracle.
///
/// Memory footprint: 128 KiB bounded cache (`8192 × 16 B`, zero cache-line splits), zero cold-start precomputation.
pub struct ProgressFinishOracle {
    cache: Vec<FinishCacheEntry>,
    generation: u16,
    cached_spec_key: Option<SpecQuickKey>,
    cached_params: SpecProgressParams,
}

impl Default for ProgressFinishOracle {
    fn default() -> Self {
        Self::new()
    }
}

impl ProgressFinishOracle {
    /// Creates a new oracle with an empty 8,192-slot dominance cache (128 KiB, 0 ms cold start).
    pub fn new() -> Self {
        Self {
            cache: vec![FinishCacheEntry::default(); FINISH_CACHE_SLOTS],
            generation: 1,
            cached_spec_key: None,
            cached_params: SpecProgressParams::default(),
        }
    }

    #[inline(always)]
    fn get_or_update_params(&mut self, spec: &ExpertRecipeSpec) -> SpecProgressParams {
        let qk = SpecQuickKey::from_spec(spec);
        if self.cached_spec_key == Some(qk) {
            return self.cached_params;
        }
        let params = SpecProgressParams::from_spec(spec);
        self.cached_spec_key = Some(qk);
        self.cached_params = params;
        self.generation = (self.generation.wrapping_add(1)) & FINISH_CACHE_GEN_MASK;
        if self.generation == 0 {
            for e in &mut self.cache {
                e.key = 0;
            }
            self.generation = 1;
        }
        params
    }

    #[inline(always)]
    fn pack_progress_key(state: &ExpertState, steps_rem: u8, generation: u16) -> u64 {
        let dur = u64::from(state.durability.min(127));
        let cp = u64::from(state.cp.min(1023));
        let ven = u64::from(state.buffs.veneration.min(7));
        let wn = u64::from(state.buffs.waste_not.min(15));
        let mm = u64::from(state.buffs.muscle_memory.min(7));
        let manip = u64::from(state.buffs.manipulation.min(15));
        let ssh_l = u64::from(state.steady_hand_left.min(7));
        let ssh_c = u64::from(state.steady_hand_charges.min(3));
        let tp = if state.buffs.trained_perfection_active {
            2u64
        } else if state.buffs.trained_perfection_available {
            1u64
        } else {
            0u64
        };
        let hs = if state.buffs.heart_and_soul_active {
            2u64
        } else if state.buffs.heart_and_soul_available {
            1u64
        } else {
            0u64
        };
        let step1 = u64::from(state.step == 1);
        let is_good = u64::from(state.condition == CraftCondition::Good);
        let sr = u64::from(steps_rem.min(127));
        let fa = u64::from(state.buffs.final_appraisal.min(7));

        let k49 = dur
            | (cp << 7)
            | (ven << 17)
            | (wn << 20)
            | (mm << 24)
            | (manip << 27)
            | (ssh_l << 31)
            | (ssh_c << 34)
            | (tp << 36)
            | (hs << 38)
            | (step1 << 40)
            | (is_good << 41)
            | (sr << 42);
        let k52 = k49 | (fa << 49);
        k52 | ((u64::from(generation) & u64::from(FINISH_CACHE_GEN_MASK)) << FINISH_CACHE_GEN_SHIFT)
    }

    #[inline]
    fn cache_slot(key: u64) -> usize {
        let z = key.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        ((z ^ (z >> 32)) as usize) & FINISH_CACHE_MASK
    }

    #[inline]
    fn strip_quality_state(state: &ExpertState) -> ExpertState {
        ExpertState {
            step: if state.step == 1 { 1 } else { 2 },
            durability: state.durability,
            progress: state.progress,
            quality: 0,
            cp: state.cp,
            condition: state.condition,
            buffs: ExpertBuffs {
                inner_quiet: 0,
                waste_not: state.buffs.waste_not,
                innovation: 0,
                veneration: state.buffs.veneration,
                great_strides: 0,
                muscle_memory: state.buffs.muscle_memory,
                manipulation: state.buffs.manipulation,
                final_appraisal: state.buffs.final_appraisal,
                combo: ExpertCombo::None,
                expedience: false,
                trained_perfection_available: state.buffs.trained_perfection_available,
                trained_perfection_active: state.buffs.trained_perfection_active,
                heart_and_soul_available: state.buffs.heart_and_soul_available,
                heart_and_soul_active: state.buffs.heart_and_soul_active,
                quick_innovation_available: false,
                careful_observation_charges: 0,
            },
            steady_hand_left: state.steady_hand_left,
            steady_hand_charges: state.steady_hand_charges,
            sturdy_streak: 0,
            material_miracle_left: 0,
            material_miracle_charges: 0,
        }
    }

    /// Four strictly admissible Lagrangian analytic upper bounds on deterministic progress
    /// achievable from `state` in at most `steps_rem` step-advancing actions.
    #[cfg(test)]
    pub(crate) fn upper_bound_progress(
        state: &ExpertState,
        spec: &ExpertRecipeSpec,
        steps_rem: u8,
    ) -> u32 {
        let params = SpecProgressParams::from_spec(spec);
        Self::upper_bound_progress_with_params(state, &params, steps_rem)
    }

    #[inline]
    fn upper_bound_progress_with_params(
        state: &ExpertState,
        p: &SpecProgressParams,
        steps_rem: u8,
    ) -> u32 {
        if steps_rem == 0 || state.durability == 0 {
            return 0;
        }
        let t = u32::from(steps_rem);
        let cond = state.condition;
        let step0_malleable = cond == CraftCondition::Malleable;
        let step0_pliant = cond == CraftCondition::Pliant;
        let step0_sturdy = cond == CraftCondition::Sturdy;
        let step0_primed = cond == CraftCondition::Primed;
        let ven_mult = if p.job_level >= 15 { 1.5f32 } else { 1.0f32 };

        let mm_avail = state.buffs.muscle_memory > 0 || (state.step == 1 && p.job_level >= 54);
        let ssh_per_charge = if step0_primed { 5u32 } else { 3u32 };
        let ssh_uses = (u32::from(state.steady_hand_left)
            + u32::from(state.steady_hand_charges) * ssh_per_charge)
            .min(t);
        let hs_count = u32::from(
            state.buffs.heart_and_soul_active
                || (state.buffs.heart_and_soul_available && p.specialist && p.job_level >= 86),
        );
        let cond_good_count = u32::from(matches!(
            cond,
            CraftCondition::Good | CraftCondition::Excellent | CraftCondition::GoodOmen
        ));
        let good_or_hs_uses = (hs_count + cond_good_count).min(t);

        let p_std = p
            .max_std_pot_prog
            .max(if state.step == 1 { p.p_mm } else { 0 });
        let p_rapid_eff = if ssh_uses > 0 {
            p.p_rapid.max(p_std)
        } else {
            p_std
        };
        let p_int_eff = if good_or_hs_uses > 0 && p.p_intensive > 0 {
            p.p_intensive.max(p_std)
        } else {
            p_std
        };
        let best_single_pot = p_std.max(p_rapid_eff).max(p_int_eff);

        let mm_bonus = if mm_avail {
            best_single_pot as f32 + 2.0
        } else {
            0.0
        };
        let malleable_bonus = if step0_malleable {
            let step0_max_pot = p_std
                .max(if state.steady_hand_left > 0 {
                    p.p_rapid
                } else {
                    0
                })
                .max(if state.buffs.heart_and_soul_active {
                    p.p_intensive
                } else {
                    0
                }) as f32;
            let mult = if mm_avail { ven_mult + 1.0 } else { ven_mult };
            0.5 * step0_max_pot * mult + 2.0
        } else {
            0.0
        };

        // Bound 1: Pure Step-Budget Bound
        let n_rapid = ssh_uses.min(t);
        let n_int = if p.p_intensive > p_std {
            good_or_hs_uses.min(t.saturating_sub(n_rapid))
        } else {
            0
        };
        let n_std = t.saturating_sub(n_rapid).saturating_sub(n_int);
        let b1 = (n_rapid as f32 * p_rapid_eff as f32
            + n_int as f32 * p_int_eff as f32
            + n_std as f32 * p_std as f32)
            * ven_mult
            + mm_bonus
            + malleable_bonus
            + t as f32;

        let eff_cp = f32::from(state.cp)
            + (20 * good_or_hs_uses) as f32
            + if step0_pliant { 56.0 } else { 0.0 };

        let manip_dur = (u32::from(state.buffs.manipulation).min(t) * 5) as f32;
        let wn_dur = (u32::from(state.buffs.waste_not).min(t) * p.wn_dur_per_turn) as f32;
        let tp_dur =
            if state.buffs.trained_perfection_active || state.buffs.trained_perfection_available {
                20.0
            } else {
                0.0
            };
        let primed_dur_bonus = if step0_primed {
            (2 * p.wn_dur_per_turn).max(10) as f32
        } else {
            0.0
        };
        let sturdy_dur_bonus = if step0_sturdy { 10.0 } else { 0.0 };
        let base_eff_dur = f32::from(state.durability)
            + manip_dur
            + wn_dur
            + tp_dur
            + primed_dur_bonus
            + sturdy_dur_bonus
            + 10.0;

        let rapid_extra_per_use =
            ((p_rapid_eff as f32 * ven_mult) - 10.0 * p.max_raw_prog_per_dur).max(0.0);
        let int_extra_per_use =
            ((p_int_eff as f32 * ven_mult) - 10.0 * p.max_raw_prog_per_dur).max(0.0);
        let limited_dur_extra =
            n_rapid as f32 * rapid_extra_per_use + n_int as f32 * int_extra_per_use;

        // Bound 2: Durability-Resource Bound
        let max_total_dur = base_eff_dur + eff_cp * p.best_dur_per_cp;
        let b2 = max_total_dur * p.max_raw_prog_per_dur
            + limited_dur_extra
            + mm_bonus
            + malleable_bonus
            + t as f32;

        // Bound 3: CP-Resource Bound
        let active_ven_turns = u32::from(state.buffs.veneration).min(t)
            + if step0_primed && p.job_level >= 15 {
                2
            } else {
                0
            };
        let active_ven_bonus = active_ven_turns.min(t) as f32 * 0.5 * best_single_pot as f32;
        let ssh_free_bonus =
            n_rapid as f32 * (p_rapid_eff.saturating_sub(p.p_basic)) as f32 * ven_mult;
        let int_free_bonus = n_int as f32 * (p_int_eff.saturating_sub(p.p_basic)) as f32 * ven_mult;
        let step1_mm_action_bonus = if state.step == 1 && p.p_mm > p.p_basic {
            (p.p_mm - p.p_basic) as f32 * ven_mult
        } else {
            0.0
        };
        let b3 = t as f32 * p.p_basic as f32
            + active_ven_bonus
            + ssh_free_bonus
            + int_free_bonus
            + step1_mm_action_bonus
            + eff_cp * p.max_extra_prog_per_cp
            + mm_bonus
            + malleable_bonus
            + t as f32;

        // Bound 4: Joint Durability + CP Lagrangian Dual Bound
        let b4 = if p.best_dur_per_cp > 0.0 {
            let v_budget = eff_cp + p.min_cp_per_dur * base_eff_dur;
            let rapid_v_extra = (p_rapid_eff as f32 * ven_mult
                - (p.min_cp_per_dur * 10.0) * p.max_prog_per_vcp)
                .max(0.0);
            let int_v_extra = (p_int_eff as f32 * ven_mult
                - (6.0 + p.min_cp_per_dur * 10.0) * p.max_prog_per_vcp)
                .max(0.0);
            let mm_step1_v_extra = if state.step == 1 && p.p_mm > 0 {
                (p.p_mm as f32 * ven_mult - (6.0 + p.min_cp_per_dur * 10.0) * p.max_prog_per_vcp)
                    .max(0.0)
            } else {
                0.0
            };
            v_budget * p.max_prog_per_vcp
                + active_ven_bonus
                + n_rapid as f32 * rapid_v_extra
                + n_int as f32 * int_v_extra
                + mm_step1_v_extra
                + mm_bonus
                + malleable_bonus
                + t as f32
        } else {
            b2
        };

        let mut ub = b1.min(b2).min(b3).min(b4).ceil().max(0.0) as u32;
        if steps_rem == 1 && state.buffs.final_appraisal > 0 {
            let cap = p
                .max_progress
                .saturating_sub(state.progress)
                .saturating_sub(1);
            ub = ub.min(cap);
        }
        ub
    }

    fn greedy_deterministic_finish_fast(
        state: &ExpertState,
        spec: &ExpertRecipeSpec,
        params: &SpecProgressParams,
        max_steps_rem: u8,
    ) -> Option<u8> {
        if state.is_completed(spec) {
            return Some(0);
        }
        if state.durability == 0 || max_steps_rem == 0 {
            return None;
        }
        let mut cur = *state;
        let mut steps_used = 0u8;
        let mut zero_step_guard = 0u8;

        while steps_used < max_steps_rem && zero_step_guard < 4 {
            let prog_rem = spec.max_progress.saturating_sub(cur.progress);
            if prog_rem == 0 {
                return Some(steps_used);
            }
            if cur.durability == 0 {
                return None;
            }

            if cur.buffs.final_appraisal == 0 {
                for act in [
                    ExpertAction::BasicSynthesis,
                    ExpertAction::RapidSynthesis,
                    ExpertAction::IntensiveSynthesis,
                    ExpertAction::CarefulSynthesis,
                    ExpertAction::PrudentSynthesis,
                    ExpertAction::Groundwork,
                ] {
                    if ExpertSim::is_legal(&cur, spec, act)
                        && ExpertSim::success_rate(&cur, act) >= 100
                        && ExpertSim::progress_gain(&cur, spec, act) >= prog_rem
                    {
                        return Some(steps_used + 1);
                    }
                }
            }

            let next_cond = if cur.condition == CraftCondition::GoodOmen {
                CraftCondition::Good
            } else {
                CraftCondition::Normal
            };

            let chosen = Self::pick_greedy_progress_action(&cur, spec, params, prog_rem)?;
            let out = ExpertSim::apply_step(&cur, spec, chosen, true, next_cond)?;
            cur = out.next_state;
            if chosen.advances_step() {
                steps_used += 1;
            } else {
                zero_step_guard += 1;
            }
            if cur.is_completed(spec) {
                return Some(steps_used);
            }
            if cur.is_broken(spec) {
                return None;
            }
        }
        None
    }

    #[inline]
    fn pick_greedy_progress_action(
        state: &ExpertState,
        spec: &ExpertRecipeSpec,
        p: &SpecProgressParams,
        prog_rem: u32,
    ) -> Option<ExpertAction> {
        let missing_dur = spec.max_durability.saturating_sub(state.durability);

        if state.step == 1
            && prog_rem > p.p_ground.max(p.p_careful).max(p.p_basic) * 2
            && ExpertSim::is_legal(state, spec, ExpertAction::MuscleMemory)
            && state.durability > ExpertSim::durability_cost(state, ExpertAction::MuscleMemory)
        {
            return Some(ExpertAction::MuscleMemory);
        }

        if state.steady_hand_left == 0
            && state.steady_hand_charges > 0
            && prog_rem > p.p_basic * 2
            && ExpertSim::is_legal(state, spec, ExpertAction::StellarSteadyHand)
        {
            return Some(ExpertAction::StellarSteadyHand);
        }

        let need_repair = state.durability <= 10
            || (state.durability <= 15
                && state.buffs.manipulation == 0
                && prog_rem > p.p_careful * 2);
        if need_repair {
            if missing_dur >= 25 && ExpertSim::is_legal(state, spec, ExpertAction::ImmaculateMend) {
                return Some(ExpertAction::ImmaculateMend);
            }
            if missing_dur >= 15 && ExpertSim::is_legal(state, spec, ExpertAction::MasterMend) {
                return Some(ExpertAction::MasterMend);
            }
            if state.durability > 10
                && state.buffs.manipulation == 0
                && ExpertSim::is_legal(state, spec, ExpertAction::Manipulation)
            {
                return Some(ExpertAction::Manipulation);
            }
            if ExpertSim::is_legal(state, spec, ExpertAction::TrainedPerfection) {
                return Some(ExpertAction::TrainedPerfection);
            }
        }

        if state.buffs.veneration == 0
            && prog_rem > p.p_ground.max(p.p_careful).max(p.p_basic)
            && state.durability > 10
            && state.cp >= 25
            && ExpertSim::is_legal(state, spec, ExpertAction::Veneration)
        {
            return Some(ExpertAction::Veneration);
        }

        if !state.buffs.trained_perfection_active
            && prog_rem > p.p_careful
            && p.p_ground > 0
            && ExpertSim::is_legal(state, spec, ExpertAction::TrainedPerfection)
        {
            return Some(ExpertAction::TrainedPerfection);
        }

        for act in [
            ExpertAction::RapidSynthesis,
            ExpertAction::IntensiveSynthesis,
            ExpertAction::Groundwork,
            ExpertAction::CarefulSynthesis,
            ExpertAction::PrudentSynthesis,
            ExpertAction::BasicSynthesis,
        ] {
            if !ExpertSim::is_legal(state, spec, act) || ExpertSim::success_rate(state, act) < 100 {
                continue;
            }
            let dc = ExpertSim::durability_cost(state, act);
            if act == ExpertAction::Groundwork && dc >= state.durability {
                continue;
            }
            if dc < state.durability {
                return Some(act);
            }
        }

        [
            ExpertAction::ImmaculateMend,
            ExpertAction::MasterMend,
            ExpertAction::TrainedPerfection,
            ExpertAction::WasteNot,
            ExpertAction::WasteNot2,
            ExpertAction::TricksOfTheTrade,
            ExpertAction::HeartAndSoul,
            ExpertAction::Manipulation,
        ]
        .into_iter()
        .find(|&act| ExpertSim::is_legal(state, spec, act))
    }

    /// Returns `true` iff `state` can deterministically reach `progress >= spec.max_progress`
    /// within at most `max_steps_rem` step-advancing actions under worst-case `Normal` future
    /// conditions. Pass `UNLIMITED_FINISH_HORIZON` when no artificial step cap is active.
    pub fn can_finish(
        &mut self,
        state: &ExpertState,
        spec: &ExpertRecipeSpec,
        max_steps_rem: u8,
    ) -> bool {
        let params = self.get_or_update_params(spec);
        self.can_finish_with_params(state, spec, &params, max_steps_rem)
    }

    #[inline]
    fn can_finish_with_params(
        &mut self,
        state: &ExpertState,
        spec: &ExpertRecipeSpec,
        params: &SpecProgressParams,
        max_steps_rem: u8,
    ) -> bool {
        if state.is_completed(spec) {
            return true;
        }
        if state.durability == 0 || max_steps_rem == 0 {
            return false;
        }
        let horizon = max_steps_rem.min(127);
        let prog_rem = spec.max_progress.saturating_sub(state.progress);

        // 1. Cache-First dominance probe (~5 ns on hit, before upper-bound / greedy / DFS).
        let cacheable = matches!(
            state.condition,
            CraftCondition::Normal | CraftCondition::Good
        );
        let (key, slot) = if cacheable {
            let k = Self::pack_progress_key(state, horizon, self.generation);
            let s = Self::cache_slot(k);
            let entry = self.cache[s];
            if entry.key == k {
                if prog_rem >= entry.proven_min_fail_rem {
                    return false;
                }
                if prog_rem <= entry.proven_max_ok_rem() {
                    return true;
                }
            }
            (k, s)
        } else {
            (0, 0)
        };

        // 2. O(1) Lagrangian upper-bound rejection.
        let ub = Self::upper_bound_progress_with_params(state, params, horizon);
        if ub < prog_rem {
            if cacheable {
                self.record_cache_fail(slot, key, ub.saturating_add(1).min(prog_rem));
            }
            return false;
        }

        // 3. O(1) high-margin greedy witness fast path (< 0.5 us), cached for future hits.
        if Self::greedy_deterministic_finish_fast(state, spec, params, horizon).is_some() {
            if cacheable {
                self.record_cache_ok_no_hint(slot, key, prog_rem);
            }
            return true;
        }

        // 4. Bounded branch-and-bound + dominance cache (exact in tight boundary zone).
        let canonical = Self::strip_quality_state(state);
        let mut node_budget: u32 = 384;
        self.dfs_can_finish(
            &canonical,
            spec,
            params,
            prog_rem,
            horizon,
            &mut node_budget,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn dfs_can_finish(
        &mut self,
        state: &ExpertState,
        spec: &ExpertRecipeSpec,
        params: &SpecProgressParams,
        prog_rem: u32,
        steps_rem: u8,
        node_budget: &mut u32,
        mut out_seq: Option<&mut Vec<ExpertAction>>,
    ) -> bool {
        if prog_rem == 0 {
            return true;
        }
        if state.durability == 0 || steps_rem == 0 {
            return false;
        }

        if state.buffs.final_appraisal == 0 {
            for act in [
                ExpertAction::BasicSynthesis,
                ExpertAction::RapidSynthesis,
                ExpertAction::IntensiveSynthesis,
                ExpertAction::CarefulSynthesis,
                ExpertAction::PrudentSynthesis,
                ExpertAction::Groundwork,
                ExpertAction::MuscleMemory,
            ] {
                if ExpertSim::is_legal(state, spec, act)
                    && ExpertSim::success_rate(state, act) >= 100
                    && ExpertSim::progress_gain(state, spec, act) >= prog_rem
                {
                    if let Some(seq) = out_seq {
                        seq.push(act);
                    }
                    return true;
                }
            }
        }
        if steps_rem == 1 {
            if state.buffs.final_appraisal > 0 {
                return false;
            }
            if ExpertSim::is_legal(state, spec, ExpertAction::HeartAndSoul)
                && let Some(hs_out) = ExpertSim::apply_step(
                    state,
                    spec,
                    ExpertAction::HeartAndSoul,
                    true,
                    state.condition,
                )
                && ExpertSim::is_legal(&hs_out.next_state, spec, ExpertAction::IntensiveSynthesis)
                && ExpertSim::progress_gain(
                    &hs_out.next_state,
                    spec,
                    ExpertAction::IntensiveSynthesis,
                ) >= prog_rem
            {
                if let Some(seq) = out_seq {
                    seq.push(ExpertAction::HeartAndSoul);
                    seq.push(ExpertAction::IntensiveSynthesis);
                }
                return true;
            }
            return false;
        }

        let ub = Self::upper_bound_progress_with_params(state, params, steps_rem);
        if ub < prog_rem {
            return false;
        }

        let cacheable = matches!(
            state.condition,
            CraftCondition::Normal | CraftCondition::Good
        );
        let (key, slot) = if cacheable {
            let k = Self::pack_progress_key(state, steps_rem, self.generation);
            let s = Self::cache_slot(k);
            let entry = self.cache[s];
            if entry.key == k {
                if prog_rem >= entry.proven_min_fail_rem {
                    return false;
                }
                if out_seq.is_none() && prog_rem <= entry.proven_max_ok_rem() {
                    return true;
                }
            }
            (k, s)
        } else {
            (0, 0)
        };

        if *node_budget == 0 {
            return false;
        }
        *node_budget -= 1;

        let next_cond = if state.condition == CraftCondition::GoodOmen {
            CraftCondition::Good
        } else {
            CraftCondition::Normal
        };

        let hint_act = if cacheable {
            let e = self.cache[slot];
            let hint_p1 = e.best_action_plus1();
            if e.key == key && hint_p1 > 0 {
                ExpertAction::ALL.get((hint_p1 - 1) as usize).copied()
            } else {
                None
            }
        } else {
            None
        };

        let mut try_order = [ExpertAction::BasicSynthesis; 18];
        let mut try_len = 0usize;
        if let Some(ha) = hint_act {
            try_order[try_len] = ha;
            try_len += 1;
        }
        for &act in &PURE_PROGRESS_ACTIONS {
            if Some(act) == hint_act {
                continue;
            }
            try_order[try_len] = act;
            try_len += 1;
        }

        let mut fully_explored = true;
        for &act in &try_order[..try_len] {
            if !ExpertSim::is_legal(state, spec, act) {
                continue;
            }
            if ExpertSim::success_rate(state, act) < 100 {
                continue;
            }
            match act {
                ExpertAction::Veneration if state.buffs.veneration >= 2 => continue,
                ExpertAction::WasteNot if state.buffs.waste_not >= 2 => continue,
                ExpertAction::WasteNot2 if state.buffs.waste_not >= 3 => continue,
                ExpertAction::Manipulation if state.buffs.manipulation >= 2 => continue,
                ExpertAction::MasterMend | ExpertAction::ImmaculateMend
                    if state.durability >= spec.max_durability =>
                {
                    continue;
                }
                ExpertAction::TricksOfTheTrade if state.cp >= spec.max_cp => continue,
                ExpertAction::StellarSteadyHand if state.steady_hand_left >= 2 => continue,
                _ => {}
            }

            let step_next_cond = if act.advances_step() {
                next_cond
            } else {
                state.condition
            };
            let Some(out) = ExpertSim::apply_step(state, spec, act, true, step_next_cond) else {
                continue;
            };
            let ns = out.next_state;
            if ns.is_completed(spec) {
                if let Some(seq) = out_seq {
                    seq.push(act);
                }
                if cacheable {
                    self.record_cache_ok(slot, key, prog_rem, act);
                }
                return true;
            }
            if ns.is_broken(spec) {
                continue;
            }

            let next_steps = if act.advances_step() {
                steps_rem.saturating_sub(1)
            } else {
                steps_rem
            };
            let next_prog_rem = spec.max_progress.saturating_sub(ns.progress);
            let before_budget = *node_budget;
            let seq_len_before = out_seq.as_ref().map(|v| v.len()).unwrap_or(0);
            if let Some(ref mut seq) = out_seq {
                seq.push(act);
            }
            let ok = self.dfs_can_finish(
                &ns,
                spec,
                params,
                next_prog_rem,
                next_steps,
                node_budget,
                out_seq.as_deref_mut(),
            );
            if ok {
                if cacheable {
                    self.record_cache_ok(slot, key, prog_rem, act);
                }
                return true;
            }
            if let Some(ref mut seq) = out_seq {
                seq.truncate(seq_len_before);
            }
            if *node_budget == 0 && before_budget > 0 {
                fully_explored = false;
                break;
            }
        }

        if cacheable && fully_explored {
            self.record_cache_fail(slot, key, prog_rem);
        }
        false
    }

    #[inline]
    fn record_cache_ok(&mut self, slot: usize, key: u64, prog_rem: u32, act: ExpertAction) {
        if prog_rem > FINISH_CACHE_OK_REM_MASK {
            return;
        }
        let act_p1 = (act.bit_index() as u8) + 1;
        let entry = &mut self.cache[slot];
        if entry.key != key {
            *entry = FinishCacheEntry {
                key,
                ok_and_action: FinishCacheEntry::pack_ok_and_action(prog_rem, act_p1),
                proven_min_fail_rem: u32::MAX,
            };
        } else if prog_rem >= entry.proven_max_ok_rem() {
            entry.ok_and_action = FinishCacheEntry::pack_ok_and_action(prog_rem, act_p1);
        }
    }

    #[inline]
    fn record_cache_ok_no_hint(&mut self, slot: usize, key: u64, prog_rem: u32) {
        if prog_rem > FINISH_CACHE_OK_REM_MASK {
            return;
        }
        let entry = &mut self.cache[slot];
        if entry.key != key {
            *entry = FinishCacheEntry {
                key,
                ok_and_action: FinishCacheEntry::pack_ok_and_action(prog_rem, 0),
                proven_min_fail_rem: u32::MAX,
            };
        } else if prog_rem > entry.proven_max_ok_rem() {
            let hint = entry.best_action_plus1();
            entry.ok_and_action = FinishCacheEntry::pack_ok_and_action(prog_rem, hint);
        }
    }

    #[inline]
    fn record_cache_fail(&mut self, slot: usize, key: u64, prog_rem: u32) {
        let entry = &mut self.cache[slot];
        if entry.key != key {
            *entry = FinishCacheEntry {
                key,
                ok_and_action: 0,
                proven_min_fail_rem: prog_rem,
            };
        } else if prog_rem < entry.proven_min_fail_rem {
            entry.proven_min_fail_rem = prog_rem;
        }
    }

    /// Finds a minimum-step 100%-deterministic progress finish sequence from `state` within at most
    /// `max_steps_rem` step-advancing actions (iterative deepening from `d = 1..=limit`).
    pub fn find_min_step_finish_sequence(
        &mut self,
        state: &ExpertState,
        spec: &ExpertRecipeSpec,
        max_steps_rem: u8,
    ) -> Option<Vec<ExpertAction>> {
        if state.is_completed(spec) {
            return Some(Vec::new());
        }
        if state.durability == 0 || max_steps_rem == 0 {
            return None;
        }
        let horizon = max_steps_rem.min(127);
        let prog_rem = spec.max_progress.saturating_sub(state.progress);
        let params = self.get_or_update_params(spec);
        if Self::upper_bound_progress_with_params(state, &params, horizon) < prog_rem {
            return None;
        }

        let canonical = Self::strip_quality_state(state);

        let iddfs_max = horizon.min(14);
        let mut seq = Vec::with_capacity(16);
        let mut total_budget: u32 = 2048;

        for depth in 1..=iddfs_max {
            if Self::upper_bound_progress_with_params(&canonical, &params, depth) < prog_rem {
                continue;
            }
            seq.clear();
            let mut layer_budget = total_budget.min(512);
            let before = layer_budget;
            let found = self.dfs_can_finish(
                &canonical,
                spec,
                &params,
                prog_rem,
                depth,
                &mut layer_budget,
                Some(&mut seq),
            );
            total_budget = total_budget.saturating_sub(before - layer_budget);
            if found && !seq.is_empty() {
                return Some(seq);
            }
            if total_budget == 0 {
                break;
            }
        }

        Self::build_greedy_finish_sequence(state, spec, &params, horizon)
    }

    fn build_greedy_finish_sequence(
        state: &ExpertState,
        spec: &ExpertRecipeSpec,
        params: &SpecProgressParams,
        max_steps_rem: u8,
    ) -> Option<Vec<ExpertAction>> {
        let mut cur = *state;
        let mut steps_used = 0u8;
        let mut zero_step_guard = 0u8;
        let mut seq = Vec::new();

        while steps_used < max_steps_rem && zero_step_guard < 4 {
            let prog_rem = spec.max_progress.saturating_sub(cur.progress);
            if prog_rem == 0 {
                return Some(seq);
            }
            if cur.durability == 0 {
                return None;
            }
            if cur.buffs.final_appraisal == 0 {
                for act in [
                    ExpertAction::BasicSynthesis,
                    ExpertAction::RapidSynthesis,
                    ExpertAction::IntensiveSynthesis,
                    ExpertAction::CarefulSynthesis,
                    ExpertAction::PrudentSynthesis,
                    ExpertAction::Groundwork,
                ] {
                    if ExpertSim::is_legal(&cur, spec, act)
                        && ExpertSim::success_rate(&cur, act) >= 100
                        && ExpertSim::progress_gain(&cur, spec, act) >= prog_rem
                    {
                        seq.push(act);
                        return Some(seq);
                    }
                }
            }
            let next_cond = if cur.condition == CraftCondition::GoodOmen {
                CraftCondition::Good
            } else {
                CraftCondition::Normal
            };
            let chosen = Self::pick_greedy_progress_action(&cur, spec, params, prog_rem)?;
            let out = ExpertSim::apply_step(&cur, spec, chosen, true, next_cond)?;
            seq.push(chosen);
            cur = out.next_state;
            if chosen.advances_step() {
                steps_used += 1;
            } else {
                zero_step_guard += 1;
            }
            if cur.is_completed(spec) {
                return Some(seq);
            }
            if cur.is_broken(spec) {
                return None;
            }
        }
        None
    }

    /// Zero-allocation stack variant of `safe_action_mask`, hoisting `SpecProgressParams` outside
    /// the 38-action loop and avoiding all heap `Vec` allocations.
    ///
    /// Returns `(actions_buf, len, mask, has_guaranteed_safe)`.
    pub fn safe_action_mask_stack(
        &mut self,
        state: &ExpertState,
        spec: &ExpertRecipeSpec,
        max_steps_rem: u8,
    ) -> (
        [ExpertAction; EXPERT_ACTION_COUNT],
        usize,
        [bool; EXPERT_ACTION_COUNT],
        bool,
    ) {
        let horizon = max_steps_rem.min(127);
        let params = self.get_or_update_params(spec);

        let mut guaranteed = [ExpertAction::MuscleMemory; EXPERT_ACTION_COUNT];
        let mut guaranteed_len = 0usize;
        let mut success_finishable = [(0u8, ExpertAction::MuscleMemory); EXPERT_ACTION_COUNT];
        let mut success_len = 0usize;
        let mut non_instant_break = [ExpertAction::MuscleMemory; EXPERT_ACTION_COUNT];
        let mut non_break_len = 0usize;
        let mut all_legal = [ExpertAction::MuscleMemory; EXPERT_ACTION_COUNT];
        let mut all_len = 0usize;

        let worst_next_cond = if state.condition == CraftCondition::GoodOmen {
            CraftCondition::Good
        } else {
            CraftCondition::Normal
        };

        for &act in ExpertAction::ALL {
            if !ExpertSim::is_legal(state, spec, act) {
                continue;
            }
            all_legal[all_len] = act;
            all_len += 1;

            let rate = ExpertSim::success_rate(state, act);
            let next_cond = if matches!(
                act,
                ExpertAction::CarefulObservation | ExpertAction::MaterialMiracle
            ) {
                CraftCondition::Normal
            } else if act.advances_step() {
                worst_next_cond
            } else {
                state.condition
            };
            let steps_after = if act.advances_step() {
                horizon.saturating_sub(1)
            } else {
                horizon
            };

            let Some(ok_out) = ExpertSim::apply_step(state, spec, act, true, next_cond) else {
                continue;
            };
            let ok_ns = ok_out.next_state;
            if ok_ns.is_broken(spec) {
                continue;
            }
            non_instant_break[non_break_len] = act;
            non_break_len += 1;

            let ok_finishable = ok_ns.is_completed(spec)
                || self.can_finish_with_params(&ok_ns, spec, &params, steps_after);
            if !ok_finishable {
                continue;
            }

            if rate >= 100 {
                guaranteed[guaranteed_len] = act;
                guaranteed_len += 1;
            } else {
                let fail_ok = ExpertSim::apply_step(state, spec, act, false, next_cond)
                    .is_some_and(|fo| {
                        !fo.next_state.is_broken(spec)
                            && self.can_finish_with_params(
                                &fo.next_state,
                                spec,
                                &params,
                                steps_after,
                            )
                    });
                if fail_ok {
                    guaranteed[guaranteed_len] = act;
                    guaranteed_len += 1;
                } else {
                    success_finishable[success_len] = (rate, act);
                    success_len += 1;
                }
            }
        }

        let mut chosen = [ExpertAction::MuscleMemory; EXPERT_ACTION_COUNT];
        let (chosen_len, has_guaranteed_safe) = if guaranteed_len > 0 {
            chosen[..guaranteed_len].copy_from_slice(&guaranteed[..guaranteed_len]);
            (guaranteed_len, true)
        } else if success_len > 0 {
            let mut max_rate = 0u8;
            for &(r, _) in &success_finishable[..success_len] {
                if r > max_rate {
                    max_rate = r;
                }
            }
            let mut kept_len = 0usize;
            for &(r, a) in &success_finishable[..success_len] {
                if r + 25 >= max_rate {
                    chosen[kept_len] = a;
                    kept_len += 1;
                }
            }
            (kept_len, false)
        } else if non_break_len > 0 {
            chosen[..non_break_len].copy_from_slice(&non_instant_break[..non_break_len]);
            (non_break_len, false)
        } else {
            chosen[..all_len].copy_from_slice(&all_legal[..all_len]);
            (all_len, false)
        };

        let mut mask = [false; EXPERT_ACTION_COUNT];
        for &act in &chosen[..chosen_len] {
            mask[act.bit_index() as usize] = true;
        }
        (chosen, chosen_len, mask, has_guaranteed_safe)
    }

    /// Computes the deterministic-completion safety action mask at `state` within `max_steps_rem`.
    ///
    /// Never returns an empty mask when at least one legal action exists (graceful 3-tier fallback).
    pub fn safe_action_mask(
        &mut self,
        state: &ExpertState,
        spec: &ExpertRecipeSpec,
        max_steps_rem: u8,
    ) -> SafeActionMaskResult {
        let (chosen, chosen_len, mask, has_guaranteed_safe) =
            self.safe_action_mask_stack(state, spec, max_steps_rem);
        SafeActionMaskResult {
            actions: chosen[..chosen_len].to_vec(),
            mask,
            has_guaranteed_safe,
        }
    }
}

thread_local! {
    static TLS_FINISH_ORACLE: RefCell<ProgressFinishOracle> =
        RefCell::new(ProgressFinishOracle::new());
}

/// Run a closure with the thread-local bounded `ProgressFinishOracle` (0 ms cold start, ~192 KiB/thread).
#[inline]
pub fn with_tls_finish_oracle<R>(f: impl FnOnce(&mut ProgressFinishOracle) -> R) -> R {
    TLS_FINISH_ORACLE.with(|cell| {
        if let Ok(mut oracle) = cell.try_borrow_mut() {
            f(&mut oracle)
        } else {
            let mut local = ProgressFinishOracle::new();
            f(&mut local)
        }
    })
}

/// Returns `true` if `state` is in the tight low-margin zone where interior-node `safe_action_mask`
/// checks prevent multi-step unfinishable traps while adding zero overhead in high-margin states.
#[inline]
pub fn is_low_margin_for_finish(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    explicit_steps_rem: Option<u8>,
) -> bool {
    state.durability <= 20
        || (state.durability <= 30 && state.cp <= 160)
        || explicit_steps_rem.is_some_and(|r| r <= 12)
        || spec.max_durability <= 25
}

#[cfg(test)]
mod tests {
    use super::*;
    use craft_sim::{
        ConditionWeights, CrafterProfile, RecipeMatchSource, UtilityWeights,
        damaged_waterway_component_preset,
    };

    fn make_spec(
        job_level: u8,
        max_progress: u32,
        max_durability: u16,
        max_cp: u16,
        base_progress: u32,
        specialist: bool,
        ssh_charges: u8,
    ) -> ExpertRecipeSpec {
        ExpertRecipeSpec {
            name_cn: "OracleUnitTest".to_string(),
            recipe_level: 700,
            max_progress,
            max_quality: 10000,
            max_durability,
            base_progress,
            base_quality: 200,
            req_craftsmanship: 0,
            job_level,
            max_cp,
            is_expert: true,
            manipulation_unlocked: job_level >= 65,
            specialist,
            conditions: ConditionWeights::from_entries(vec![(CraftCondition::Normal, 1.0)]),
            recipe_id: None,
            target_quality: Some(10000),
            recipe_job_level: job_level,
            stellar_steady_hand_charges: ssh_charges,
            material_miracle_charges: 0,
            match_source: RecipeMatchSource::ManualPreset,
            splendorous_good_bonus: false,
            quality_tiers: [10000, 10000, 10000],
            utility_weights: UtilityWeights::hard_threshold(),
        }
    }

    #[test]
    fn oracle_cache_size_within_512kib_and_zero_cold_start() {
        let entry_bytes = std::mem::size_of::<FinishCacheEntry>();
        assert_eq!(entry_bytes, 16, "FinishCacheEntry must be compact 16 B");
        let total_bytes = entry_bytes * FINISH_CACHE_SLOTS;
        assert_eq!(total_bytes, 128 * 1024);
        assert!(
            total_bytes <= 512 * 1024,
            "cache must be <= 512 KiB, got {total_bytes} bytes"
        );
        let mut oracle = ProgressFinishOracle::new();
        let prof = CrafterProfile::default();
        let spec = damaged_waterway_component_preset(&prof);
        let init = ExpertState::initial(&spec);
        assert!(oracle.can_finish(&init, &spec, UNLIMITED_FINISH_HORIZON));
        // Second call must hit cache-first path consistently
        assert!(oracle.can_finish(&init, &spec, UNLIMITED_FINISH_HORIZON));
    }

    #[test]
    fn oracle_cache_first_spec_invalidation_and_stack_mask_consistency() {
        let mut oracle = ProgressFinishOracle::new();
        let spec_a = make_spec(100, 2000, 60, 400, 300, false, 0);
        let spec_b = make_spec(100, 2000, 60, 400, 100, false, 0);

        let mut st = ExpertState::initial(&spec_a);
        st.step = 20;
        st.progress = 1100; // prog_rem = 900
        st.durability = 20;
        st.cp = 24;
        st.buffs.trained_perfection_available = false;

        // Finish feasible under bp=300 (Groundwork = 1080 >= 900)
        assert!(oracle.can_finish(&st, &spec_a, UNLIMITED_FINISH_HORIZON));
        // Dominance hit: smaller prog_rem (progress=1500 -> rem=500 <= 900) also succeeds via cache
        let mut st_easier = st;
        st_easier.progress = 1500;
        assert!(oracle.can_finish(&st_easier, &spec_a, UNLIMITED_FINISH_HORIZON));

        // Switching to harder spec_b (bp=100 -> Groundwork = 360 < 900) must invalidate cache cleanly
        assert!(!oracle.can_finish(&st, &spec_b, UNLIMITED_FINISH_HORIZON));
        // Repeat query hits fail cache entry
        assert!(!oracle.can_finish(&st, &spec_b, UNLIMITED_FINISH_HORIZON));

        // Stack mask and Vec mask must match identically
        let res_vec = oracle.safe_action_mask(&st, &spec_a, UNLIMITED_FINISH_HORIZON);
        let (buf, len, mask, guaranteed) =
            oracle.safe_action_mask_stack(&st, &spec_a, UNLIMITED_FINISH_HORIZON);
        assert_eq!(guaranteed, res_vec.has_guaranteed_safe);
        assert_eq!(mask, res_vec.mask);
        assert_eq!(&buf[..len], res_vec.actions.as_slice());
    }

    #[test]
    fn safe_action_mask_blocks_unfinishable_traps_and_rng_booms() {
        let mut oracle = ProgressFinishOracle::new();
        // base_progress = 300 -> Basic=360, Careful=540, Prudent=540 (5 dur, 18 CP), Groundwork=1080 (20 dur, 18 CP)
        // prog_rem = 950, dur = 20, cp = 24:
        // - Groundwork (18 CP, 20 dur -> 1080 >= 950) finishes in 1 step!
        // - Careful(7 CP, 10 dur -> 540) + Careful(7 CP, 10 dur -> 540) = 1080 >= 950!
        // - RapidSynthesis fail -> dur = 10, cp = 24 -> best is Prudent(540) + Basic(360) = 900 < 950 -> UNFINISHABLE!
        // - BasicTouch -> dur = 10, cp = 6 -> best is Basic(360) < 950 -> UNFINISHABLE!
        let spec = make_spec(100, 2000, 60, 400, 300, false, 0);
        let mut st = ExpertState::initial(&spec);
        st.step = 20;
        st.progress = 1050;
        st.durability = 20;
        st.cp = 24;
        st.buffs.trained_perfection_available = false;

        let res = oracle.safe_action_mask(&st, &spec, UNLIMITED_FINISH_HORIZON);
        assert!(res.has_guaranteed_safe);
        assert!(
            !res.mask[ExpertAction::BasicTouch.bit_index() as usize],
            "BasicTouch leads to unfinishable state and must be masked out"
        );
        assert!(
            !res.mask[ExpertAction::RapidSynthesis.bit_index() as usize],
            "RapidSynthesis failure branch is unfinishable and must be masked out"
        );
        assert!(res.mask[ExpertAction::Groundwork.bit_index() as usize]);
        assert!(res.mask[ExpertAction::CarefulSynthesis.bit_index() as usize]);
    }

    #[test]
    fn safe_action_mask_graceful_fallback_never_empty() {
        let mut oracle = ProgressFinishOracle::new();
        let spec = make_spec(100, 5000, 40, 200, 200, false, 0);
        let mut st = ExpertState::initial(&spec);
        st.step = 30;
        st.progress = 4100;
        st.durability = 10;
        st.cp = 0;
        st.buffs.trained_perfection_available = false;

        let res = oracle.safe_action_mask(&st, &spec, UNLIMITED_FINISH_HORIZON);
        assert!(!res.has_guaranteed_safe);
        assert!(!res.actions.is_empty());
        assert!(res.mask[ExpertAction::RapidSynthesis.bit_index() as usize]);
    }

    #[test]
    fn find_min_step_finish_sequence_finds_shortest_deterministic_path() {
        let mut oracle = ProgressFinishOracle::new();
        let spec = make_spec(100, 3000, 60, 200, 300, false, 0);
        let mut st = ExpertState::initial(&spec);
        st.step = 20;
        st.progress = 1950;
        st.durability = 20;
        st.cp = 50;
        st.buffs.trained_perfection_available = false;

        let seq = oracle
            .find_min_step_finish_sequence(&st, &spec, UNLIMITED_FINISH_HORIZON)
            .expect("must find 1-step finish");
        assert_eq!(seq.len(), 1);
        assert_eq!(seq[0], ExpertAction::Groundwork);

        st.progress = 1400;
        st.durability = 30;
        let seq2 = oracle
            .find_min_step_finish_sequence(&st, &spec, UNLIMITED_FINISH_HORIZON)
            .expect("must find 2-step finish");
        assert_eq!(seq2.len(), 2);
        let mut sim_st = st;
        for &act in &seq2 {
            assert_eq!(ExpertSim::success_rate(&sim_st, act), 100);
            let out = ExpertSim::apply_step(&sim_st, &spec, act, true, CraftCondition::Normal)
                .expect("legal step");
            sim_st = out.next_state;
        }
        assert!(sim_st.is_completed(&spec));
    }

    #[test]
    fn final_appraisal_caps_single_step_bound_and_keys_distinct_buff_turns() {
        let mut oracle = ProgressFinishOracle::new();
        let spec = make_spec(100, 1000, 60, 200, 600, false, 0);
        let mut st = ExpertState::initial(&spec);
        st.step = 5;
        st.progress = 500;
        st.durability = 30;
        st.cp = 100;
        st.buffs.trained_perfection_available = false;
        st.buffs.final_appraisal = 3;

        // With FinalAppraisal active, 1 step cannot finish (clamped to max_progress - 1 = 999)
        let ub1 = ProgressFinishOracle::upper_bound_progress(&st, &spec, 1);
        assert!(
            ub1 <= 499,
            "steps_rem==1 with final_appraisal>0 must cap UB at prog_rem-1 (<=499), got {ub1}"
        );
        assert!(!oracle.can_finish(&st, &spec, 1));
        assert!(oracle.can_finish(&st, &spec, 2));

        let seq = oracle
            .find_min_step_finish_sequence(&st, &spec, 4)
            .expect("2-step finish must exist when FA triggers on step 1");
        assert_eq!(seq.len(), 2);

        // Key packing: k49 in bits 0..49, final_appraisal (0..=7) in bits 49..52 (k52),
        // and 12-bit generation (1..=4095) in bits 52..64 with zero bit overlap.
        let mut k52_seen = [0u64; 8];
        for fa in 0u8..=7u8 {
            let mut s = st;
            s.buffs.final_appraisal = fa;
            let key_g1 = ProgressFinishOracle::pack_progress_key(&s, 4, 1);
            let key_gmax = ProgressFinishOracle::pack_progress_key(&s, 4, FINISH_CACHE_GEN_MASK);
            assert_eq!(key_g1 >> FINISH_CACHE_GEN_SHIFT, 1);
            assert_eq!(
                key_gmax >> FINISH_CACHE_GEN_SHIFT,
                u64::from(FINISH_CACHE_GEN_MASK)
            );
            let k52_a = key_g1 & FINISH_CACHE_K52_MASK;
            let k52_b = key_gmax & FINISH_CACHE_K52_MASK;
            assert_eq!(k52_a, k52_b, "generation bits must not overlap k52");
            assert_eq!((k52_a >> 49) & 0x7, u64::from(fa));
            k52_seen[fa as usize] = k52_a;
        }
        for i in 0..8 {
            for j in (i + 1)..8 {
                assert_ne!(
                    k52_seen[i], k52_seen[j],
                    "final_appraisal={i} and {j} must map to distinct k52 keys"
                );
            }
        }

        // Verify 12-bit generation wraparound (4095 -> 0 -> clear table & reset to 1)
        let mut wrap_oracle = ProgressFinishOracle::new();
        let spec_a = make_spec(100, 1000, 60, 200, 600, false, 0);
        let spec_b = make_spec(100, 1000, 60, 200, 500, false, 0);
        assert!(wrap_oracle.can_finish(&st, &spec_a, 4));
        wrap_oracle.generation = FINISH_CACHE_GEN_MASK; // 4095
        // Populate a non-zero cache entry under generation 4095
        let sentinel_slot = 0usize;
        wrap_oracle.cache[sentinel_slot].key =
            ProgressFinishOracle::pack_progress_key(&st, 4, FINISH_CACHE_GEN_MASK);
        // Switching spec triggers wraparound: 4095 + 1 -> 0 -> full table clear & reset to 1
        let _ = wrap_oracle.get_or_update_params(&spec_b);
        assert_eq!(wrap_oracle.generation, 1);
        assert!(
            wrap_oracle.cache.iter().all(|e| e.key == 0),
            "generation wraparound must zero every cache slot"
        );
    }

    #[test]
    fn upper_bounds_are_strictly_admissible_across_levels_and_conditions() {
        let levels = [50u8, 60, 70, 80, 90, 100];
        let conds = [
            CraftCondition::Normal,
            CraftCondition::Good,
            CraftCondition::Malleable,
            CraftCondition::Pliant,
            CraftCondition::Sturdy,
            CraftCondition::Primed,
            CraftCondition::GoodOmen,
        ];
        let mut rng: u64 = 0x1234_5678_9ABC_DEF0;
        let mut next_u64 = || {
            rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = rng;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };

        for trial in 0..300 {
            let lv = levels[trial % levels.len()];
            let max_dur = [20u16, 40, 60, 80][(next_u64() as usize) % 4];
            let max_cp = 250 + (next_u64() % 500) as u16;
            let bp = 80 + (next_u64() % 300) as u32;
            let ssh = if lv >= 90 && (next_u64() % 3 == 0) {
                2
            } else {
                0
            };
            let spec = make_spec(lv, 100_000, max_dur, max_cp, bp, lv >= 55, ssh);
            let mut st = ExpertState::initial(&spec);
            st.step = if next_u64() % 5 == 0 { 1 } else { 5 };
            st.durability = (5 + (next_u64() % u64::from(max_dur - 4)) as u16).min(max_dur);
            st.cp = (next_u64() % u64::from(max_cp + 1)) as u16;
            st.condition = conds[(next_u64() as usize) % conds.len()];
            st.buffs.veneration = (next_u64() % 4) as u8;
            st.buffs.waste_not = (next_u64() % 5) as u8;
            st.buffs.manipulation = if spec.manipulation_unlocked {
                (next_u64() % 6) as u8
            } else {
                0
            };
            st.buffs.muscle_memory = if st.step > 1 && lv >= 54 {
                (next_u64() % 2) as u8
            } else {
                0
            };
            st.steady_hand_left = if ssh > 0 { (next_u64() % 3) as u8 } else { 0 };

            let steps_rem = (1 + (next_u64() % 12)) as u8;
            let ub = ProgressFinishOracle::upper_bound_progress(&st, &spec, steps_rem);

            for _ in 0..10 {
                let mut cur = st;
                let mut used = 0u8;
                let mut zero_cnt = 0u8;
                while used < steps_rem && cur.durability > 0 && zero_cnt < 3 {
                    let legal: Vec<ExpertAction> = PURE_PROGRESS_ACTIONS
                        .iter()
                        .copied()
                        .filter(|&a| {
                            ExpertSim::is_legal(&cur, &spec, a)
                                && ExpertSim::success_rate(&cur, a) >= 100
                        })
                        .collect();
                    if legal.is_empty() {
                        break;
                    }
                    let act = legal[(next_u64() as usize) % legal.len()];
                    let nc = if act.advances_step() {
                        if cur.condition == CraftCondition::GoodOmen {
                            CraftCondition::Good
                        } else {
                            CraftCondition::Normal
                        }
                    } else {
                        cur.condition
                    };
                    let Some(out) = ExpertSim::apply_step(&cur, &spec, act, true, nc) else {
                        break;
                    };
                    cur = out.next_state;
                    if act.advances_step() {
                        used += 1;
                    } else {
                        zero_cnt += 1;
                    }
                }
                assert!(
                    cur.progress <= ub,
                    "upper_bound violated on trial {trial}: achieved {} > ub {ub} (lv={lv}, dur={}, cp={}, steps_rem={steps_rem}, cond={:?})",
                    cur.progress,
                    st.durability,
                    st.cp,
                    st.condition
                );
            }
        }
    }

    #[test]
    fn spec_quick_key_distinguishes_zero_and_one_base_progress() {
        let s0 = make_spec(100, 1000, 60, 500, 0, true, 0);
        let s1 = make_spec(100, 1000, 60, 500, 1, true, 0);
        let k0 = SpecQuickKey::from_spec(&s0);
        let k1 = SpecQuickKey::from_spec(&s1);
        assert_ne!(k0, k1);
        assert_eq!(k0.bp, 0);
        assert_eq!(k1.bp, 1);
        assert_eq!(std::mem::size_of::<FinishCacheEntry>(), 16);
    }
}
