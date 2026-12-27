#![forbid(unsafe_code)]

//! 128-dimensional saturation-free physics-invariant feature encoder (`ICXV v1`).
//!
//! Strictly no global ObsNorm / RSNorm. Organized into 12 permanent logical groups
//! (`group_id 1..=12`, total 128 dims = `8 * f32x16`) matching `TLV_TAG_FEATURE_SCHEMA`:
//! 1. `[0..14)`   Progress & 3-tier quality dual encoding (ratio + saturation-free log work)
//! 2. `[14..26)`  Resource ratio & log dual encoding (`dur / 40`, `cp / 400` for 8.0 headroom)
//! 3. `[26..44)`  8 timed buffs log encoding (incl. `FinalAppraisal` & `SSH` for Primed +2) + `MaterialMiracle` (`left / 45`)
//! 4. `[44..60)`  Combo / one-shot / charge logs (fixes `SSH / 3` truncation)
//! 5. `[60..70)`  Current observed orb condition one-hot (10d)
//! 6. `[70..80)`  Next-step exact conditional orb transition distribution (10d)
//! 7. `[80..90)`  Static stationary marginal orb table (10d)
//! 8. `[90..97)`  Log step / horizon / job_level / recipe_level / `is_expert` / `robust_b_k` / `can_hq` (7d)
//! 9. `[97..103)` O(1) lightweight progress finish oracle features (Lagrangian bounds + bounded greedy fast path, no DFS)
//! 10. `[103..109)` O(1) analytic white-orb quality upper bound `q_ub_white` (~100 ns closed form)
//! 11. `[109..121)` 12-dim 1-step core skill gain preview
//! 12. `[121..128)` Conditioning vector `[w_hq, w_1, w_2, w_3, u, horizon_active, is_multi_tier]`

use std::sync::OnceLock;

use craft_sim::{
    CraftCondition, ExpertAction, ExpertCombo, ExpertRecipeSpec, ExpertSim, ExpertState,
    UtilityWeights, ff14_hq_prob, unified_quality_utility,
};

use crate::neural::{CONDITION_ORDER, condition_index, encode_condition_probs};

/// Total ICXV v1 feature dimension (`8 * f32x16`).
pub const ICXV_FEATURE_DIM_V1: usize = 128;

/// All 27 root-invariant static feature indices populated in [`StaticFeatureContextV1::root_template`].
pub const ICXV_STATIC_FEATURE_INDICES_V1: [usize; 27] = [
    2, 11, 17, 21, 56, 57, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 92, 93, 94, 96, 121, 122, 123,
    124, 125, 126, 127,
];

/// Bit-exact small-integer `log1p(n / scale)` lookup tables initialized once per process.
struct Log1pIntLuts {
    scale3: [f32; 16],
    scale4: [f32; 16],
    scale5: [f32; 16],
    scale8: [f32; 16],
    scale10: [f32; 32],
    scale20: [f32; 129],
    scale40: [f32; 121],
}

static LOG1P_INT_LUTS: OnceLock<Log1pIntLuts> = OnceLock::new();

#[inline(always)]
fn log1p_int_luts() -> &'static Log1pIntLuts {
    LOG1P_INT_LUTS.get_or_init(|| Log1pIntLuts {
        scale3: std::array::from_fn(|i| (i as f32 / 3.0).ln_1p()),
        scale4: std::array::from_fn(|i| (i as f32 / 4.0).ln_1p()),
        scale5: std::array::from_fn(|i| (i as f32 / 5.0).ln_1p()),
        scale8: std::array::from_fn(|i| (i as f32 / 8.0).ln_1p()),
        scale10: std::array::from_fn(|i| (i as f32 / 10.0).ln_1p()),
        scale20: std::array::from_fn(|i| (i as f32 / 20.0).ln_1p()),
        scale40: std::array::from_fn(|i| (i as f32 / 40.0).ln_1p()),
    })
}

#[inline(always)]
fn log1p_u8_lut(n: u8, lut: &[f32], scale: f32) -> f32 {
    let idx = usize::from(n);
    if idx < lut.len() {
        lut[idx]
    } else {
        log1p_scale(f32::from(n), scale)
    }
}

#[inline(always)]
fn log1p_u16_lut(n: u16, lut: &[f32], scale: f32) -> f32 {
    let idx = usize::from(n);
    if idx < lut.len() {
        lut[idx]
    } else {
        log1p_scale(f32::from(n), scale)
    }
}

#[inline]
fn compute_normalized_next_dist(
    spec: &ExpertRecipeSpec,
    cond: CraftCondition,
    sturdy_streak: u8,
    miracle_active: bool,
) -> [f32; 10] {
    let mut out = [0.0f32; 10];
    let mut next_buf = [(CraftCondition::Normal, 0.0f32); 10];
    let next_len = spec
        .conditions
        .write_next_distribution_with_streak_and_miracle(
            cond,
            sturdy_streak,
            miracle_active,
            &mut next_buf,
        );
    let mut next_sum = 0.0f32;
    for &(c, prob) in &next_buf[..next_len] {
        let clamped = prob.max(0.0);
        out[condition_index(c)] += clamped;
        next_sum += clamped;
    }
    if next_sum > 1e-6 {
        let inv = 1.0 / next_sum;
        for slot in &mut out {
            *slot *= inv;
        }
    } else {
        out[condition_index(CraftCondition::Normal)] = 1.0;
    }
    out
}

/// Index slice of Group 12 conditioning vector `[w_hq, w_1, w_2, w_3, u, horizon_active, is_multi_tier]`.
pub const ICXV_COND_GROUP_OFFSET: usize = 121;
pub const ICXV_COND_GROUP_DIM: usize = 7;

/// Maximum bounded steps for the O(1) lightweight greedy finish check (strictly no DFS).
const LIGHTWEIGHT_GREEDY_MAX_STEPS: u8 = 12;

/// Clean extension input view over `&ExpertState` directly reading M1 fields
/// (`state.buffs.final_appraisal`, `state.material_miracle_left`, `state.material_miracle_charges`)
/// and exposing optional overrides + search horizon.
#[derive(Debug, Clone, Copy)]
pub struct CraftStateExtView<'a> {
    pub state: &'a ExpertState,
    /// Remaining turns of `FinalAppraisal` (0 if inactive; up to 5 or 7 with Primed).
    pub final_appraisal: u8,
    /// Remaining seconds of `MaterialMiracle` (0 if inactive; up to 45).
    pub material_miracle_left: u8,
    /// Remaining `MaterialMiracle` charges (`0..=4`; read directly from `state.material_miracle_charges`).
    pub material_miracle_charges: u8,
    /// Whether `MaterialMiracle` is available to cast in this craft.
    pub material_miracle_available: bool,
    /// Optional explicit override for `TrainedEye` eligibility (`None` auto-checks
    /// `ExpertSim::is_legal(state, spec, ExpertAction::TrainedEye)`).
    pub trained_eye_available: Option<bool>,
    /// Remaining step horizon (`None` = unlimited horizon).
    pub max_steps_remaining: Option<u16>,
    /// Optional explicit `can_hq` override (`None` infers `spec.max_quality > 0`).
    pub can_hq: Option<bool>,
}

impl<'a> CraftStateExtView<'a> {
    #[inline]
    pub const fn from_state(state: &'a ExpertState) -> Self {
        Self {
            state,
            final_appraisal: state.buffs.final_appraisal,
            material_miracle_left: state.material_miracle_left,
            material_miracle_charges: state.material_miracle_charges,
            material_miracle_available: state.material_miracle_charges > 0,
            trained_eye_available: None,
            max_steps_remaining: None,
            can_hq: None,
        }
    }

    /// Construct a view directly from `(&ExpertState, &ExpertRecipeSpec)`, resolving
    /// `FinalAppraisal`, `MaterialMiracle`, and `TrainedEye` legality against M1 physics.
    #[inline]
    pub fn from_state_and_spec(state: &'a ExpertState, spec: &ExpertRecipeSpec) -> Self {
        let te = ExpertSim::is_legal(state, spec, ExpertAction::TrainedEye);
        Self {
            state,
            final_appraisal: state.buffs.final_appraisal,
            material_miracle_left: state.material_miracle_left,
            material_miracle_charges: state.material_miracle_charges,
            material_miracle_available: state.material_miracle_charges > 0,
            trained_eye_available: Some(te),
            max_steps_remaining: None,
            can_hq: None,
        }
    }

    #[inline]
    pub const fn with_final_appraisal(mut self, turns: u8) -> Self {
        self.final_appraisal = turns;
        self
    }

    #[inline]
    pub const fn with_material_miracle(mut self, left: u8, available: bool) -> Self {
        self.material_miracle_left = left;
        self.material_miracle_available = available;
        if !available {
            self.material_miracle_charges = 0;
        }
        self
    }

    #[inline]
    pub const fn with_material_miracle_charges(mut self, charges: u8) -> Self {
        self.material_miracle_charges = charges;
        self.material_miracle_available = charges > 0;
        self
    }

    #[inline]
    pub const fn with_trained_eye(mut self, available: bool) -> Self {
        self.trained_eye_available = Some(available);
        self
    }

    #[inline]
    pub const fn with_horizon(mut self, max_steps_remaining: Option<u16>) -> Self {
        self.max_steps_remaining = max_steps_remaining;
        self
    }

    #[inline]
    pub const fn with_can_hq(mut self, can_hq: bool) -> Self {
        self.can_hq = Some(can_hq);
        self
    }
}

impl<'a> From<&'a ExpertState> for CraftStateExtView<'a> {
    #[inline]
    fn from(state: &'a ExpertState) -> Self {
        Self::from_state(state)
    }
}

/// Precomputed per-recipe pure-progress and white-orb quality analytic parameters.
#[derive(Debug, Clone, Copy)]
struct FastAnalyticParams {
    job_level: u8,
    specialist: bool,
    bp: f32,
    bq: f32,
    p_basic: u32,
    p_careful: u32,
    p_ground: u32,
    p_rapid: u32,
    p_intensive: u32,
    p_mm: u32,
    max_std_pot_prog: u32,
    best_dur_per_cp: f32,
    min_cp_per_dur: f32,
    max_raw_prog_per_dur: f32,
    max_extra_prog_per_cp: f32,
    max_prog_per_vcp: f32,
    wn_dur_per_turn: u32,
    /// Best repeatable quality potency per virtual CP under Innovation (`1.5x`) at IQ=0 baseline.
    best_q_pot_per_vcp: f32,
}

impl FastAnalyticParams {
    fn from_spec(spec: &ExpertRecipeSpec) -> Self {
        let bp_u = spec.base_progress.max(1);
        let bq_u = spec.base_quality.max(1);
        let lv = spec.job_level;

        let p_basic = bp_u * (if lv < 31 { 100 } else { 120 }) / 100;
        let p_careful = if lv >= 62 {
            bp_u * (if lv < 82 { 150 } else { 180 }) / 100
        } else {
            0
        };
        let p_ground = if lv >= 72 {
            bp_u * (if lv < 86 { 300 } else { 360 }) / 100
        } else {
            0
        };
        let p_prudent = if lv >= 88 { bp_u * 180 / 100 } else { 0 };
        let p_rapid = if lv >= 9 {
            bp_u * (if lv < 63 { 250 } else { 500 }) / 100
        } else {
            0
        };
        let p_intensive = if lv >= 78 { bp_u * 400 / 100 } else { 0 };
        let p_mm = if lv >= 54 { bp_u * 300 / 100 } else { 0 };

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
            // Lv1..6 (before MasterMend unlocks at Lv7): use a finite equivalent CP/dur valuation
            // for vcp_slack & quality buildup while keeping Lagrangian Bound 4 falling back to Bound 2.
            3.0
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
        let repeatable_prog: [(u32, f32, f32); 4] = [
            (p_basic, 0.0, 10.0),
            (p_careful, 7.0, 10.0),
            (p_ground, 18.0, 20.0),
            (p_prudent, 18.0, 5.0),
        ];
        for (prog, cp_c, dur_c) in repeatable_prog {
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

        // Best white-orb quality potency per virtual CP across standard touches under Innovation.
        let inno_mult = if lv >= 26 { 1.5f32 } else { 1.0f32 };
        let inno_amort = if lv >= 26 { 4.5f32 } else { 0.0f32 };
        let mut best_q_pot_per_vcp = 0.0f32;
        let touch_candidates: [(u8, f32, f32, f32); 6] = [
            // (min_lv, potency_frac, cp_cost, dur_cost)
            (5, 1.00, 18.0, 10.0),  // BasicTouch
            (18, 1.25, 18.0, 10.0), // StandardTouch (combo)
            (66, 1.00, 25.0, 5.0),  // PrudentTouch
            (68, 1.50, 18.0, 10.0), // AdvancedTouch (combo)
            (71, 2.00, 40.0, 20.0), // PreparatoryTouch
            (90, 1.00, 32.0, 0.0),  // TrainedFinesse (at IQ10, 0 dur)
        ];
        for (min_lv, pot, cp_c, dur_c) in touch_candidates {
            if lv < min_lv {
                continue;
            }
            let vcost = cp_c + inno_amort + min_cp_per_dur * dur_c;
            if vcost > 1e-4 {
                best_q_pot_per_vcp = best_q_pot_per_vcp.max((pot * inno_mult) / vcost);
            }
        }
        // Account for average IQ ramp (up to 2.0x) conservatively bounded inside the formula below.

        Self {
            job_level: lv,
            specialist: spec.specialist,
            bp: bp_u as f32,
            bq: bq_u as f32,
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
            best_q_pot_per_vcp,
        }
    }
}

/// Root-precomputed context for ultra-fast 128-dim leaf encoding.
#[derive(Debug, Clone)]
pub struct StaticFeatureContextV1 {
    template: [f32; ICXV_FEATURE_DIM_V1],
    spec: ExpertRecipeSpec,
    quality_tiers: [u32; 3],
    weights: UtilityWeights,
    goal_q: u32,
    q_ref: f32,
    inv_max_p: f32,
    inv_bp: f32,
    inv_bq: f32,
    inv_tier_q: [f32; 3],
    inv_q_ref: f32,
    inv_max_dur: f32,
    inv_max_cp: f32,
    next_dist_miracle: [f32; 10],
    next_dist_by_cond: [[f32; 10]; 10],
    next_dist_sturdy: [[f32; 10]; 17],
    robust_belief_sturdy: [f32; 17],
    params: FastAnalyticParams,
    is_multi_tier: bool,
    horizon_active_default: bool,
}

impl StaticFeatureContextV1 {
    pub fn new(
        spec: &ExpertRecipeSpec,
        quality_tiers: [u32; 3],
        weights: UtilityWeights,
        speed_pref_u: f32,
        horizon_active: bool,
    ) -> Self {
        let params = FastAnalyticParams::from_spec(spec);
        let u = sanitize_unit(speed_pref_u);
        let clean_weights = UtilityWeights {
            w_hq: sanitize_unit(weights.w_hq),
            w_tiers: [
                sanitize_unit(weights.w_tiers[0]),
                sanitize_unit(weights.w_tiers[1]),
                sanitize_unit(weights.w_tiers[2]),
            ],
        };
        let tier_max = quality_tiers[0].max(quality_tiers[1]).max(quality_tiers[2]);
        let q_ref_u32 = if clean_weights.w_hq > 1e-6 {
            spec.max_quality.max(tier_max)
        } else {
            tier_max
        };
        let goal_q = clean_weights.effective_max_quality_goal(spec, quality_tiers);
        let is_multi_tier = quality_tiers[0] < quality_tiers[2]
            || clean_weights.w_tiers.iter().filter(|&&w| w > 1e-5).count() >= 2;

        let max_dur_f = f32::from(spec.max_durability.max(1));
        let max_cp_f = f32::from(spec.max_cp.max(1));

        let mut template = [0.0f32; ICXV_FEATURE_DIM_V1];

        // Group 1 static entries
        template[2] = log1p_scale(spec.max_progress as f32 / params.bp, 10.0);
        template[11] = log1p_scale(q_ref_u32 as f32 / params.bq, 20.0);

        // Group 2 static entries (base recipe max_dur & max_cp)
        template[17] = log1p_scale(max_dur_f, 40.0);
        template[21] = log1p_scale(max_cp_f, 400.0);

        // Group 4 static flags
        template[56] = if spec.specialist { 1.0 } else { 0.0 };
        template[57] = if spec.splendorous_good_bonus {
            1.0
        } else {
            0.0
        };

        // Group 7 static marginal orb table (10d)
        let marginal = encode_condition_probs(spec);
        template[80..90].copy_from_slice(&marginal);

        // Group 8 static entries
        template[92] = log1p_scale(f32::from(spec.job_level), 100.0);
        template[93] = log1p_scale(f32::from(spec.recipe_level), 700.0);
        template[94] = if spec.is_expert { 1.0 } else { 0.0 };
        template[96] = if spec.max_quality > 0 { 1.0 } else { 0.0 };

        // Group 12 conditioning vector [w_hq, w_1, w_2, w_3, u, horizon_active, is_multi_tier]
        template[121] = clean_weights.w_hq;
        template[122] = clean_weights.w_tiers[0];
        template[123] = clean_weights.w_tiers[1];
        template[124] = clean_weights.w_tiers[2];
        template[125] = u;
        template[126] = if horizon_active { 1.0 } else { 0.0 };
        template[127] = if is_multi_tier { 1.0 } else { 0.0 };

        let next_dist_miracle = compute_normalized_next_dist(spec, CraftCondition::Normal, 0, true);
        let mut next_dist_by_cond = [[0.0f32; 10]; 10];
        for &cond in &CONDITION_ORDER {
            let idx = condition_index(cond);
            next_dist_by_cond[idx] = compute_normalized_next_dist(spec, cond, 0, false);
        }
        let next_dist_sturdy: [[f32; 10]; 17] = std::array::from_fn(|streak| {
            compute_normalized_next_dist(spec, CraftCondition::Sturdy, streak as u8, false)
        });
        let robust_belief_sturdy: [f32; 17] = std::array::from_fn(|streak| {
            spec.conditions
                .robust_belief_given_streak(CraftCondition::Sturdy, streak as u8)
                .clamp(0.0, 1.0)
        });

        let q_ref = q_ref_u32 as f32;
        Self {
            template,
            spec: spec.clone(),
            quality_tiers,
            weights: clean_weights,
            goal_q,
            q_ref,
            inv_max_p: 1.0 / (spec.max_progress.max(1) as f32),
            inv_bp: 1.0 / params.bp,
            inv_bq: 1.0 / params.bq,
            inv_tier_q: [
                if quality_tiers[0] > 0 {
                    1.0 / (quality_tiers[0] as f32)
                } else {
                    0.0
                },
                if quality_tiers[1] > 0 {
                    1.0 / (quality_tiers[1] as f32)
                } else {
                    0.0
                },
                if quality_tiers[2] > 0 {
                    1.0 / (quality_tiers[2] as f32)
                } else {
                    0.0
                },
            ],
            inv_q_ref: if q_ref > 1e-3 { 1.0 / q_ref } else { 0.0 },
            inv_max_dur: 1.0 / max_dur_f,
            inv_max_cp: 1.0 / max_cp_f,
            next_dist_miracle,
            next_dist_by_cond,
            next_dist_sturdy,
            robust_belief_sturdy,
            params,
            is_multi_tier,
            horizon_active_default: horizon_active,
        }
    }

    pub fn from_spec(spec: &ExpertRecipeSpec, speed_pref_u: f32, horizon_active: bool) -> Self {
        Self::new(
            spec,
            spec.effective_quality_tiers(),
            spec.effective_utility_weights(),
            speed_pref_u,
            horizon_active,
        )
    }

    /// Root template slice containing all root-invariant features (including Group 12 `[121..128)`).
    #[inline]
    pub fn root_template(&self) -> &[f32; ICXV_FEATURE_DIM_V1] {
        &self.template
    }

    /// Directly encode `(&ExpertState, max_steps_remaining)` using real M1 state & spec fields.
    #[inline]
    pub fn encode_state(
        &self,
        state: &ExpertState,
        max_steps_remaining: Option<u16>,
    ) -> [f32; ICXV_FEATURE_DIM_V1] {
        let view = CraftStateExtView::from_state_and_spec(state, &self.spec)
            .with_horizon(max_steps_remaining);
        self.encode(view)
    }

    /// Encode a dynamic state view into the 128-dim saturation-free feature vector.
    pub fn encode(&self, view: CraftStateExtView<'_>) -> [f32; ICXV_FEATURE_DIM_V1] {
        let mut f = self.template;
        let state = view.state;
        let spec = &self.spec;
        let p = &self.params;
        let tiers = self.quality_tiers;
        let weights = self.weights;
        let luts = log1p_int_luts();

        // ---- Group 1 [0..14): Progress & 3-tier quality dual encoding ----
        let rem_p = spec.max_progress.saturating_sub(state.progress);
        f[0] = (state.progress as f32 * self.inv_max_p).clamp(0.0, 1.0);
        f[1] = if rem_p > 0 {
            (rem_p as f32 * self.inv_bp * 0.1).ln_1p()
        } else {
            0.0
        };
        // f[2] already in template

        let state_q_f = state.quality as f32;
        let inv_bq_20 = self.inv_bq * 0.05;
        for (k, &tier_q) in tiers.iter().enumerate() {
            let base = 3 + 2 * k;
            f[base] = if tier_q == 0 {
                1.0
            } else {
                (state_q_f * self.inv_tier_q[k]).clamp(0.0, 1.0)
            };
            let rem_q = tier_q.saturating_sub(state.quality);
            f[base + 1] = if rem_q > 0 {
                (rem_q as f32 * inv_bq_20).ln_1p()
            } else {
                0.0
            };
        }
        f[9] = if spec.max_quality > 0 {
            ff14_hq_prob(state.quality, spec.max_quality)
        } else {
            0.0
        };
        f[10] = unified_quality_utility(state.quality, spec.max_quality, tiers, weights);
        // f[11] already in template
        f[12] = if state.progress >= spec.max_progress {
            1.0
        } else {
            0.0
        };
        f[13] = if self.goal_q == 0 || state.quality >= self.goal_q {
            1.0
        } else {
            0.0
        };

        // ---- Group 2 [14..26): Resources ratio & saturation-free log ----
        let base_max_dur = spec.max_durability.max(1);
        let base_max_cp = spec.max_cp.max(1);
        let (eff_max_dur_u16, inv_eff_dur) = if state.durability <= base_max_dur {
            (base_max_dur, self.inv_max_dur)
        } else {
            let d = f32::from(state.durability);
            f[17] = log1p_u16_lut(state.durability, &luts.scale40, 40.0);
            (state.durability, 1.0 / d)
        };
        let (eff_max_cp_u16, inv_eff_cp) = if state.cp <= base_max_cp {
            (base_max_cp, self.inv_max_cp)
        } else {
            let c = f32::from(state.cp);
            f[21] = log1p_scale(c, 400.0);
            (state.cp, 1.0 / c)
        };
        let cur_dur = f32::from(state.durability);
        let cur_cp = f32::from(state.cp);
        let rem_work_units = (rem_p as f32 * self.inv_bp)
            + (self.goal_q.saturating_sub(state.quality) as f32 * self.inv_bq);

        f[14] = (cur_dur * inv_eff_dur).clamp(0.0, 1.0);
        f[15] = log1p_u16_lut(state.durability, &luts.scale40, 40.0);
        f[16] = log1p_u16_lut(
            eff_max_dur_u16.saturating_sub(state.durability),
            &luts.scale40,
            40.0,
        );
        // f[17] already in template (unless state.durability > base_max_dur)
        f[18] = (cur_cp * inv_eff_cp).clamp(0.0, 1.0);
        f[19] = if state.cp > 0 {
            (cur_cp * 0.0025).ln_1p()
        } else {
            0.0
        };
        let missing_cp = eff_max_cp_u16.saturating_sub(state.cp);
        f[20] = if missing_cp > 0 {
            (f32::from(missing_cp) * 0.0025).ln_1p()
        } else {
            0.0
        };
        // f[21] already in template (unless state.cp > base_max_cp)
        f[22] = f32::from(state.buffs.inner_quiet) * 0.1;
        f[23] = if state.buffs.inner_quiet >= 10 {
            1.0
        } else {
            0.0
        };
        f[24] = if state.durability <= 10 { 1.0 } else { 0.0 };
        f[25] = log1p_scale(cur_cp, rem_work_units * 18.0 + 18.0);

        // ---- Group 3 [26..44): 8 timed buffs log (Primed-safe) + MaterialMiracle left/45 ----
        let b = &state.buffs;
        if b.muscle_memory > 0 {
            f[26] = 1.0;
            f[27] = log1p_u8_lut(b.muscle_memory, &luts.scale5, 5.0);
        }
        if b.veneration > 0 {
            f[28] = 1.0;
            f[29] = log1p_u8_lut(b.veneration, &luts.scale4, 4.0);
        }
        if b.innovation > 0 {
            f[30] = 1.0;
            f[31] = log1p_u8_lut(b.innovation, &luts.scale4, 4.0);
        }
        if b.great_strides > 0 {
            f[32] = 1.0;
            f[33] = log1p_u8_lut(b.great_strides, &luts.scale3, 3.0);
        }
        if b.waste_not > 0 {
            f[34] = 1.0;
            f[35] = log1p_u8_lut(b.waste_not, &luts.scale8, 8.0);
        }
        if b.manipulation > 0 {
            f[36] = 1.0;
            f[37] = log1p_u8_lut(b.manipulation, &luts.scale8, 8.0);
        }
        if view.final_appraisal > 0 {
            f[38] = 1.0;
            f[39] = log1p_u8_lut(view.final_appraisal, &luts.scale5, 5.0);
        }
        if state.steady_hand_left > 0 {
            f[40] = 1.0;
            f[41] = log1p_u8_lut(state.steady_hand_left, &luts.scale3, 3.0);
        }
        if view.material_miracle_left > 0 {
            f[42] = 1.0;
            f[43] = f32::from(view.material_miracle_left) * (1.0 / 45.0);
        }

        // ---- Group 4 [44..60): Combo / one-shot / charge logs ----
        f[44] = if state.step == 1 { 1.0 } else { 0.0 };
        match b.combo {
            ExpertCombo::BasicTouch => f[45] = 1.0,
            ExpertCombo::StandardTouch => f[46] = 1.0,
            ExpertCombo::None => {}
        }
        f[47] = if b.expedience { 1.0 } else { 0.0 };
        f[48] = if b.trained_perfection_active {
            1.0
        } else {
            0.0
        };
        f[49] = if b.trained_perfection_available {
            1.0
        } else {
            0.0
        };
        f[50] = if b.heart_and_soul_active { 1.0 } else { 0.0 };
        f[51] = if b.heart_and_soul_available { 1.0 } else { 0.0 };
        f[52] = if b.quick_innovation_available {
            1.0
        } else {
            0.0
        };
        f[53] = log1p_u8_lut(b.careful_observation_charges, &luts.scale3, 3.0);
        f[54] = log1p_u8_lut(state.steady_hand_charges, &luts.scale3, 3.0);
        f[55] = if state.steady_hand_charges > 0 {
            1.0
        } else {
            0.0
        };
        // f[56], f[57] already in template
        f[58] = if view.material_miracle_available {
            log1p_u8_lut(view.material_miracle_charges.max(1), &luts.scale3, 3.0)
        } else {
            0.0
        };
        let trained_eye_legal = view
            .trained_eye_available
            .unwrap_or_else(|| ExpertSim::is_legal(state, spec, ExpertAction::TrainedEye));
        f[59] = if trained_eye_legal { 1.0 } else { 0.0 };

        // ---- Group 5 [60..70): Current observed condition one-hot (10d) ----
        let cond_idx = condition_index(state.condition);
        f[60 + cond_idx] = 1.0;

        // ---- Group 6 [70..80): Next-step exact conditional transition distribution (10d) ----
        let streak_idx = usize::from(state.sturdy_streak.min(16));
        let next_dist = if view.material_miracle_left > 0 {
            &self.next_dist_miracle
        } else if state.condition == CraftCondition::Sturdy {
            &self.next_dist_sturdy[streak_idx]
        } else {
            &self.next_dist_by_cond[cond_idx]
        };
        f[70..80].copy_from_slice(next_dist);

        // ---- Group 7 [80..90): Static marginal orb table (already in template) ----

        // ---- Group 8 [90..97): Log step / horizon / levels / expert / robust_b_k / can_hq ----
        f[90] = log1p_u16_lut(state.step, &luts.scale20, 20.0);
        f[91] = match view.max_steps_remaining {
            Some(rem) => log1p_u16_lut(rem, &luts.scale20, 20.0),
            None => 0.0,
        };
        // f[92], f[93], f[94] already in template
        f[95] = if view.material_miracle_left > 0 || state.condition != CraftCondition::Sturdy {
            0.0
        } else {
            self.robust_belief_sturdy[streak_idx]
        };
        if let Some(can_hq) = view.can_hq {
            f[96] = if can_hq { 1.0 } else { 0.0 };
        }

        // ---- Group 9 [97..103): O(1) lightweight finish oracle features ----
        let horizon_steps: u8 = view
            .max_steps_remaining
            .map(|h| h.min(120) as u8)
            .unwrap_or(120);
        let finish_info = compute_lightweight_finish_features(
            state,
            spec,
            p,
            horizon_steps,
            view.final_appraisal,
        );
        f[97] = if finish_info.can_finish_lb { 1.0 } else { 0.0 };
        f[98] = if finish_info.can_finish_ub { 1.0 } else { 0.0 };
        f[99] = finish_info.slack_log_ratio;
        f[100] = if finish_info.est_steps >= 0.0
            && finish_info.est_steps <= 31.0
            && finish_info.est_steps.fract() == 0.0
        {
            luts.scale10[finish_info.est_steps as usize]
        } else {
            log1p_scale(finish_info.est_steps, 10.0)
        };
        f[101] = if finish_info.can_1step_finish {
            1.0
        } else {
            0.0
        };
        f[102] = if finish_info.vcp_slack > 0.0 {
            (finish_info.vcp_slack * 0.005).ln_1p()
        } else {
            0.0
        };

        // ---- Group 10 [103..109): O(1) analytic white-orb quality upper bound ----
        let q_info = compute_white_orb_quality_ub(
            state,
            spec,
            p,
            finish_info.vcp_slack,
            horizon_steps,
            trained_eye_legal,
        );
        let q_ub_clamped = q_info.q_ub_white.min(spec.max_quality);
        f[103] = if self.q_ref > 1e-3 {
            (q_info.q_ub_white as f32 * self.inv_q_ref).clamp(0.0, 2.0)
        } else {
            1.0
        };
        f[104] = if q_info.q_gain_ub > 0.0 {
            (q_info.q_gain_ub * inv_bq_20).ln_1p()
        } else {
            0.0
        };
        f[105] = if self.goal_q == 0 || q_info.q_ub_white >= self.goal_q {
            1.0
        } else {
            0.0
        };
        if q_ub_clamped == state.quality {
            f[106] = f[9];
            f[107] = f[10];
        } else {
            f[106] = if spec.max_quality > 0 {
                ff14_hq_prob(q_ub_clamped, spec.max_quality)
            } else {
                0.0
            };
            f[107] = unified_quality_utility(q_ub_clamped, spec.max_quality, tiers, weights);
        }
        f[108] = if q_info.byregot_now > 0 {
            (q_info.byregot_now as f32 * self.inv_bq * 0.1).ln_1p()
        } else {
            0.0
        };

        // ---- Group 11 [109..121): 12-dim 1-step core skill gain preview ----
        f[109] = preview_prog_inv(state, spec, self.inv_bp, ExpertAction::BasicSynthesis);
        f[110] = preview_prog_inv(state, spec, self.inv_bp, ExpertAction::CarefulSynthesis);
        f[111] = preview_prog_inv(state, spec, self.inv_bp, ExpertAction::Groundwork);
        f[112] = preview_prog_inv(state, spec, self.inv_bp, ExpertAction::IntensiveSynthesis);
        f[113] = if ExpertSim::is_legal(state, spec, ExpertAction::RapidSynthesis) {
            let sr = f32::from(ExpertSim::success_rate(state, ExpertAction::RapidSynthesis)) * 0.01;
            let gain = ExpertSim::progress_gain(state, spec, ExpertAction::RapidSynthesis) as f32;
            let scaled = gain * sr * self.inv_bp;
            if scaled > 0.0 { scaled.ln_1p() } else { 0.0 }
        } else {
            0.0
        };
        f[114] = preview_qual_inv(state, spec, self.inv_bq, ExpertAction::BasicTouch);
        f[115] = preview_qual_inv(state, spec, self.inv_bq, ExpertAction::StandardTouch);
        f[116] = preview_qual_inv(state, spec, self.inv_bq, ExpertAction::AdvancedTouch);
        f[117] = preview_qual_inv(state, spec, self.inv_bq, ExpertAction::PreparatoryTouch);
        f[118] = preview_qual_inv(state, spec, self.inv_bq, ExpertAction::PreciseTouch);
        f[119] = if q_info.byregot_now > 0 {
            (q_info.byregot_now as f32 * self.inv_bq).ln_1p()
        } else {
            0.0
        };
        let missing_dur = spec.max_durability.saturating_sub(state.durability);
        let best_repair = if ExpertSim::is_legal(state, spec, ExpertAction::ImmaculateMend) {
            missing_dur
        } else if ExpertSim::is_legal(state, spec, ExpertAction::MasterMend) {
            missing_dur.min(30)
        } else {
            0
        };
        f[120] = log1p_u16_lut(best_repair, &luts.scale40, 40.0);

        // ---- Group 12 [121..128): Conditioning vector ----
        if view.max_steps_remaining.is_some() != self.horizon_active_default {
            f[126] = if view.max_steps_remaining.is_some() {
                1.0
            } else {
                0.0
            };
        }
        f[127] = if self.is_multi_tier { 1.0 } else { 0.0 };

        f
    }
}

/// Standalone 128-dim saturation-free feature encoding entry point directly from
/// `(&ExpertRecipeSpec, &ExpertState, ...)` using real M1 state & spec fields.
pub fn encode_features_v1_state(
    spec: &ExpertRecipeSpec,
    state: &ExpertState,
    quality_tiers: [u32; 3],
    weights: UtilityWeights,
    speed_pref_u: f32,
    max_steps_remaining: Option<u16>,
) -> [f32; ICXV_FEATURE_DIM_V1] {
    let view =
        CraftStateExtView::from_state_and_spec(state, spec).with_horizon(max_steps_remaining);
    encode_features_v1(view, spec, quality_tiers, weights, speed_pref_u)
}

/// Standalone 128-dim saturation-free feature encoding entry point.
pub fn encode_features_v1(
    view: CraftStateExtView<'_>,
    spec: &ExpertRecipeSpec,
    quality_tiers: [u32; 3],
    weights: UtilityWeights,
    speed_pref_u: f32,
) -> [f32; ICXV_FEATURE_DIM_V1] {
    let ctx = StaticFeatureContextV1::new(
        spec,
        quality_tiers,
        weights,
        speed_pref_u,
        view.max_steps_remaining.is_some(),
    );
    ctx.encode(view)
}

/// Convenience wrapper using `spec.effective_quality_tiers()` and `spec.effective_utility_weights()`.
pub fn encode_features_v1_from_spec(
    view: CraftStateExtView<'_>,
    spec: &ExpertRecipeSpec,
    speed_pref_u: f32,
) -> [f32; ICXV_FEATURE_DIM_V1] {
    encode_features_v1(
        view,
        spec,
        spec.effective_quality_tiers(),
        spec.effective_utility_weights(),
        speed_pref_u,
    )
}

#[inline]
fn sanitize_unit(x: f32) -> f32 {
    if x.is_finite() {
        x.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

#[inline]
fn log1p_scale(val: f32, scale: f32) -> f32 {
    if !val.is_finite() || !scale.is_finite() || scale <= 0.0 || val <= 0.0 {
        return 0.0;
    }
    (val / scale).ln_1p()
}

#[inline]
fn preview_prog_inv(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    inv_bp: f32,
    action: ExpertAction,
) -> f32 {
    if !ExpertSim::is_legal(state, spec, action) {
        return 0.0;
    }
    let gain = ExpertSim::progress_gain(state, spec, action);
    if gain == 0 {
        return 0.0;
    }
    (gain as f32 * inv_bp).ln_1p()
}

#[inline]
fn preview_qual_inv(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    inv_bq: f32,
    action: ExpertAction,
) -> f32 {
    if !ExpertSim::is_legal(state, spec, action) {
        return 0.0;
    }
    let gain = ExpertSim::quality_gain(state, spec, action);
    if gain == 0 {
        return 0.0;
    }
    (gain as f32 * inv_bq).ln_1p()
}

#[derive(Debug, Clone, Copy)]
struct LightweightFinishInfo {
    can_finish_lb: bool,
    can_finish_ub: bool,
    can_1step_finish: bool,
    slack_log_ratio: f32,
    est_steps: f32,
    vcp_slack: f32,
}

/// Strictly O(1) lightweight progress finish estimator:
/// 4 closed-form Lagrangian upper bounds + bounded <=12-step deterministic greedy fast path.
/// Never invokes DFS or heap allocation.
fn compute_lightweight_finish_features(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    p: &FastAnalyticParams,
    steps_rem: u8,
    final_appraisal: u8,
) -> LightweightFinishInfo {
    let prog_rem = spec.max_progress.saturating_sub(state.progress);
    if prog_rem == 0 {
        return LightweightFinishInfo {
            can_finish_lb: true,
            can_finish_ub: true,
            can_1step_finish: true,
            slack_log_ratio: 10.0f32.ln_1p(),
            est_steps: 0.0,
            vcp_slack: f32::from(state.cp)
                + p.min_cp_per_dur.min(10.0) * f32::from(state.durability),
        };
    }
    if state.durability == 0 || steps_rem == 0 {
        return LightweightFinishInfo {
            can_finish_lb: false,
            can_finish_ub: false,
            can_1step_finish: false,
            slack_log_ratio: 0.0,
            est_steps: f32::from(steps_rem),
            vcp_slack: 0.0,
        };
    }

    let (raw_ub_prog, v_budget) = lagrangian_progress_ub(state, p, steps_rem);
    // 1-step FinalAppraisal truncation guard: when only 1 advancing step remains and FinalAppraisal
    // is active, any finishing progress action clamps to `max_progress - 1` and cannot complete.
    let ub_prog = if final_appraisal > 0 && steps_rem == 1 {
        raw_ub_prog.min(prog_rem.saturating_sub(1))
    } else {
        raw_ub_prog
    };
    let can_finish_ub = ub_prog >= prog_rem;
    let slack_log_ratio = log1p_scale(ub_prog as f32, prog_rem.max(1) as f32);

    let vcp_needed = if p.max_prog_per_vcp > 1e-4 {
        prog_rem as f32 / p.max_prog_per_vcp
    } else {
        0.0
    };
    let vcp_slack = (v_budget - vcp_needed).max(0.0);

    // 1-step deterministic finish check (guarded: active FinalAppraisal clamps progress to max_progress - 1)
    let mut can_1step_finish = false;
    if final_appraisal == 0 {
        for act in [
            ExpertAction::BasicSynthesis,
            ExpertAction::CarefulSynthesis,
            ExpertAction::PrudentSynthesis,
            ExpertAction::Groundwork,
            ExpertAction::IntensiveSynthesis,
            ExpertAction::RapidSynthesis,
            ExpertAction::MuscleMemory,
            ExpertAction::DelicateSynthesis,
        ] {
            if ExpertSim::is_legal(state, spec, act)
                && ExpertSim::success_rate(state, act) >= 100
                && ExpertSim::progress_gain(state, spec, act) >= prog_rem
            {
                can_1step_finish = true;
                break;
            }
        }
    }

    if can_1step_finish {
        return LightweightFinishInfo {
            can_finish_lb: true,
            can_finish_ub: true,
            can_1step_finish: true,
            slack_log_ratio,
            est_steps: 1.0,
            vcp_slack,
        };
    }

    let mut greedy_state = *state;
    greedy_state.buffs.final_appraisal = final_appraisal;
    let greedy_steps = if can_finish_ub {
        bounded_greedy_finish_steps(
            &greedy_state,
            spec,
            p,
            steps_rem.min(LIGHTWEIGHT_GREEDY_MAX_STEPS),
        )
    } else {
        None
    };

    let max_step_prog =
        (p.max_std_pot_prog.max(1) as f32) * if p.job_level >= 15 { 1.5 } else { 1.0 };
    let est_steps = match greedy_steps {
        Some(s) => f32::from(s),
        None => (prog_rem as f32 / max_step_prog).ceil().max(1.0),
    };

    LightweightFinishInfo {
        can_finish_lb: greedy_steps.is_some(),
        can_finish_ub,
        can_1step_finish: false,
        slack_log_ratio,
        est_steps,
        vcp_slack,
    }
}

/// Four closed-form admissible Lagrangian upper bounds on deterministic progress
/// plus total virtual CP budget `v_budget`.
#[inline]
fn lagrangian_progress_ub(
    state: &ExpertState,
    p: &FastAnalyticParams,
    steps_rem: u8,
) -> (u32, f32) {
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

    // Bound 1: Step budget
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

    let eff_cp =
        f32::from(state.cp) + (20 * good_or_hs_uses) as f32 + if step0_pliant { 56.0 } else { 0.0 };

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
    let limited_dur_extra = n_rapid as f32 * rapid_extra_per_use + n_int as f32 * int_extra_per_use;

    // Bound 2: Durability
    let max_total_dur = base_eff_dur + eff_cp * p.best_dur_per_cp;
    let b2 = max_total_dur * p.max_raw_prog_per_dur
        + limited_dur_extra
        + mm_bonus
        + malleable_bonus
        + t as f32;

    // Bound 3: CP
    let active_ven_turns = u32::from(state.buffs.veneration).min(t)
        + if step0_primed && p.job_level >= 15 {
            2
        } else {
            0
        };
    let active_ven_bonus = active_ven_turns.min(t) as f32 * 0.5 * best_single_pot as f32;
    let ssh_free_bonus = n_rapid as f32 * (p_rapid_eff.saturating_sub(p.p_basic)) as f32 * ven_mult;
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

    // Bound 4: Joint virtual CP (also carries durable slack for Lv1..6 via finite min_cp_per_dur)
    let v_budget = eff_cp + p.min_cp_per_dur * base_eff_dur;
    let b4 = if p.best_dur_per_cp > 0.0 {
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

    let ub = b1.min(b2).min(b3).min(b4).ceil().max(0.0) as u32;
    (ub, v_budget)
}

/// Strictly bounded (<= 12 step) greedy pure-progress check. O(1) worst-case runtime.
fn bounded_greedy_finish_steps(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    p: &FastAnalyticParams,
    max_steps: u8,
) -> Option<u8> {
    let mut cur = *state;
    let mut steps = 0u8;
    let mut zero_step_guard = 0u8;

    while steps < max_steps && zero_step_guard < 3 {
        let prog_rem = spec.max_progress.saturating_sub(cur.progress);
        if prog_rem == 0 {
            return Some(steps);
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
                ExpertAction::MuscleMemory,
                ExpertAction::DelicateSynthesis,
            ] {
                if ExpertSim::is_legal(&cur, spec, act)
                    && ExpertSim::success_rate(&cur, act) >= 100
                    && ExpertSim::progress_gain(&cur, spec, act) >= prog_rem
                {
                    return Some(steps + 1);
                }
            }
        }
        let next_cond = if cur.condition == CraftCondition::GoodOmen {
            CraftCondition::Good
        } else {
            CraftCondition::Normal
        };
        let chosen = pick_lightweight_progress_action(&cur, spec, p, prog_rem)?;
        let out = ExpertSim::apply_step(&cur, spec, chosen, true, next_cond)?;
        cur = out.next_state;
        if chosen.advances_step() {
            steps += 1;
        } else {
            zero_step_guard += 1;
        }
        if cur.is_completed(spec) {
            return Some(steps);
        }
        if cur.is_broken(spec) {
            return None;
        }
    }
    None
}

#[inline]
fn pick_lightweight_progress_action(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    p: &FastAnalyticParams,
    prog_rem: u32,
) -> Option<ExpertAction> {
    let missing_dur = spec.max_durability.saturating_sub(state.durability);
    if state.durability <= 10 {
        if missing_dur >= 25 && ExpertSim::is_legal(state, spec, ExpertAction::ImmaculateMend) {
            return Some(ExpertAction::ImmaculateMend);
        }
        if missing_dur >= 15 && ExpertSim::is_legal(state, spec, ExpertAction::MasterMend) {
            return Some(ExpertAction::MasterMend);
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
    [
        ExpertAction::RapidSynthesis,
        ExpertAction::IntensiveSynthesis,
        ExpertAction::MuscleMemory,
        ExpertAction::Groundwork,
        ExpertAction::CarefulSynthesis,
        ExpertAction::PrudentSynthesis,
        ExpertAction::DelicateSynthesis,
        ExpertAction::BasicSynthesis,
    ]
    .into_iter()
    .find(|&act| {
        ExpertSim::is_legal(state, spec, act) && ExpertSim::success_rate(state, act) >= 100
    })
}

#[derive(Debug, Clone, Copy)]
struct WhiteOrbQualityUbInfo {
    q_ub_white: u32,
    q_gain_ub: f32,
    byregot_now: u32,
}

/// O(1) closed-form white-orb quality upper bound (~50-120 ns).
///
/// Estimates maximum achievable quality under worst-case `Normal` future orbs from the
/// remaining virtual-CP slack after reserving progress completion cost, accounting for
/// current Inner Quiet, Reflect/Innovation/GreatStrides multipliers, and a Byregot's Blessing finisher.
#[inline]
fn compute_white_orb_quality_ub(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    p: &FastAnalyticParams,
    vcp_slack: f32,
    steps_rem: u8,
    trained_eye_legal: bool,
) -> WhiteOrbQualityUbInfo {
    let byregot_now = if ExpertSim::is_legal(state, spec, ExpertAction::ByregotsBlessing) {
        ExpertSim::quality_gain(state, spec, ExpertAction::ByregotsBlessing)
    } else {
        0
    };

    if spec.max_quality == 0 || state.durability == 0 || steps_rem == 0 {
        return WhiteOrbQualityUbInfo {
            q_ub_white: state.quality,
            q_gain_ub: 0.0,
            byregot_now,
        };
    }

    if trained_eye_legal && state.cp >= ExpertSim::cp_cost(state, ExpertAction::TrainedEye) {
        let q_gain = spec.max_quality.saturating_sub(state.quality);
        return WhiteOrbQualityUbInfo {
            q_ub_white: spec.max_quality.max(state.quality),
            q_gain_ub: q_gain as f32,
            byregot_now,
        };
    }

    let iq_cur = f32::from(state.buffs.inner_quiet);
    let can_byregot = p.job_level >= 50;
    let gs_mult = if p.job_level >= 21 { 2.0f32 } else { 1.0f32 };
    let inno_mult = if p.job_level >= 26 { 1.5f32 } else { 1.0f32 };

    // Virtual CP cost of a Byregot finisher (GreatStrides + Byregot + amortized Innovation)
    let byregot_vcp = if can_byregot {
        let gs_cp = if state.buffs.great_strides > 0 {
            0.0
        } else if p.job_level >= 21 {
            32.0
        } else {
            0.0
        };
        let inno_cp = if state.buffs.innovation > 0 {
            0.0
        } else if p.job_level >= 26 {
            18.0
        } else {
            0.0
        };
        24.0 + gs_cp + inno_cp + p.min_cp_per_dur.min(4.0) * 10.0
    } else {
        0.0
    };

    // Reserve budget for Byregot if affordable; spend rest on repeatable touch buildup.
    let (buildup_vcp, run_byregot) = if can_byregot && vcp_slack >= byregot_vcp * 0.6 {
        ((vcp_slack - byregot_vcp).max(0.0), true)
    } else {
        (vcp_slack.max(0.0), false)
    };

    // Estimate IQ gain from buildup steps (each ~30 vcp gives ~1.5 IQ on average, Reflect at step 1 gives +2)
    let est_touches = (buildup_vcp / 28.0).min(f32::from(steps_rem.saturating_sub(1)));
    let reflect_iq = if state.step == 1 && p.job_level >= 69 {
        2.0
    } else {
        0.0
    };
    let iq_final = (iq_cur + reflect_iq + est_touches * 1.4).min(10.0);
    let iq_avg_mult = 1.0 + 0.1 * (0.5 * (iq_cur + iq_final));

    // Step-0 orb quality bonus if currently Good / Excellent
    let step0_q_bonus = match state.condition {
        CraftCondition::Excellent => p.bq * 6.0 * (1.0 + 0.1 * iq_cur),
        CraftCondition::Good => {
            let m = if spec.splendorous_good_bonus {
                1.75
            } else {
                1.5
            };
            p.bq * 1.5 * m * (1.0 + 0.1 * iq_cur)
        }
        _ => 0.0,
    };

    let buildup_q = buildup_vcp * p.best_q_pot_per_vcp * p.bq * iq_avg_mult;
    let byregot_q = if run_byregot && iq_final >= 1.0 {
        let pot = 1.0 + 0.2 * iq_final;
        let iq_mult = 1.0 + 0.1 * iq_final;
        // GS + Innovation additive: 100% + 100% + 50% = 2.5x
        let buff_mult = 1.0 + (gs_mult - 1.0) + (inno_mult - 1.0);
        p.bq * pot * iq_mult * buff_mult
    } else {
        0.0
    };

    // Cap by step budget too (at most ~steps_rem * 3.0 * bq * 2.0)
    let step_cap = f32::from(steps_rem) * p.bq * 6.0 + byregot_q;
    let q_gain_ub = (buildup_q + byregot_q + step0_q_bonus)
        .max(byregot_now as f32)
        .min(step_cap)
        .max(0.0);
    let q_ub_white = state
        .quality
        .saturating_add(q_gain_ub.ceil() as u32)
        .min(spec.max_quality.saturating_mul(2).max(1));

    WhiteOrbQualityUbInfo {
        q_ub_white,
        q_gain_ub,
        byregot_now,
    }
}
