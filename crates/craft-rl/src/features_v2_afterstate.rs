#![forbid(unsafe_code)]

//! Sparse Afterstate feature encoder (`features_v2_afterstate`) for the `v2-afterstate` NNUE.
//!
//! Strictly leaves `features_v1` and `ICXV abi=1` untouched.
//!
//! ## Feature Layout (`367` total dimensions = `75` static + `292` dynamic)
//! ### Static 4 Blocks `[0..75)` (pre-accumulated once per craft into `1 KiB` = `256 × f32`)
//! 1. `[0..14)` Max durability Tent knots (`20..100`)
//! 2. `[14..26)` Native 11-dim static fresh orb probability table (`CraftCondition::ALL`,
//!    explicitly splitting `Sturdy` and `Robust`) + `is_standard_markov` flag
//! 3. `[26..40)` 1.75× `Good` bonus (`splendorous_good_bonus`), specialist, expert, collectable,
//!    `can_hq`, 4-dim utility weights, 3-dim tier ratios, `step_cost_u`, `has_horizon`
//! 4. `[40..75)` `UnlockLevels` 35-step level thermometer (Lv65 Manipulation gated by
//!    `spec.manipulation_unlocked`)
//!
//! ### Dynamic Sparse Features `[75..367)` (typically ~16–28 non-zeros active per leaf)
//! - Non-uniform Tent piecewise-linear encodings (at most 2 adjacent active bins each):
//!   - `[75..107)`  Remaining progress `/ base_progress` (32 knots)
//!   - `[107..143)` Remaining quality-to-goal `/ base_quality` (36 knots)
//!   - `[143..153)` Multi-tier remaining quality to tier 1 `/ base_quality` (10 knots)
//!   - `[153..163)` Multi-tier remaining quality to tier 2 `/ base_quality` (10 knots)
//!   - `[163..174)` Quality progress ratio `quality / max_quality` (11 knots)
//!   - `[174..194)` Durability (20 knots)
//!   - `[194..222)` CP (28 knots, headroom to 1200 for 8.0)
//!   - `[222..232)` `MaterialMiracle` remaining seconds (10 knots, emitted only when > 0)
//!   - `[232..238)` Finite remaining step horizon (6 knots, emitted only when finite)
//! - `[238..280)` `GreatStrides (0..=5) × Innovation (0..=6)` joint one-hot (42 dims, 1 active)
//! - `[280..363)` Discrete Buffs / IQ stacks / Cosmic charges / Combo / Binary & 1-step finish flags (83 dims)
//! - `[363..367)` 4-dim deterministic next-orb sentinels:
//!   `[ForcedSturdy (Robust->Sturdy), ForcedGood (GoodOmen->Good), ForcedPoor (Excellent->Poor), ForcedNormal (Good/Poor->Normal)]`
//!   (all 0 means stochastic draw from the static 11-dim table or MaterialMiracle 6-ball table)

use craft_sim::{
    CraftCondition, ExpertAction, ExpertCombo, ExpertRecipeSpec, ExpertSim, ExpertState,
    OrbTransitionModel, UtilityWeights, ff14_hq_prob, unified_quality_utility,
};
use serde::{Deserialize, Serialize};

use crate::afterstate_v2::{AfterstateV2, NextOrbMode};

/// Selectable `v2-afterstate` feature layout version:
/// - [`AfterstateFeatureVersion::V2_0`]: original `367`-dim layout (preserved verbatim for
///   loading & evaluating existing `exp_b1_relu_8000r.axv2` / `exp_b2_screlu_2000r.axv2`).
/// - [`AfterstateFeatureVersion::V2_1`]: P1 compacted `296`-dim layout (removes cold tail bins &
///   splits `gs_x_inno(42)` while adding step clock, HQ S-curve, `cp_per_rem_work`, `missing_dur`,
///   `G9` finish oracle, `G10` white-orb quality UB / `byregot_now`, and `G11` 10-dim white-orb
///   1-step skill previews).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum AfterstateFeatureVersion {
    /// Original v2.0 `367`-dim layout.
    V2_0,
    /// P1 compacted + high-leverage `296`-dim layout.
    #[default]
    V2_1,
}

impl AfterstateFeatureVersion {
    #[inline]
    pub const fn feature_dim(self) -> usize {
        match self {
            Self::V2_0 => AFTERSTATE_FEATURE_DIM,
            Self::V2_1 => AFTERSTATE_FEATURE_DIM_V21,
        }
    }

    #[inline]
    pub const fn id(self) -> u32 {
        match self {
            Self::V2_0 => 0,
            Self::V2_1 => 1,
        }
    }

    #[inline]
    pub const fn from_id(id: u32) -> Option<Self> {
        match id {
            0 => Some(Self::V2_0),
            1 => Some(Self::V2_1),
            _ => None,
        }
    }

    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::V2_0 => "v2.0",
            Self::V2_1 => "v2.1",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "v2.0" | "v20" | "2.0" | "367" => Ok(Self::V2_0),
            "v2.1" | "v21" | "2.1" | "296" => Ok(Self::V2_1),
            other => Err(format!(
                "unknown feature version `{other}` (expected `v2.0` or `v2.1`)"
            )),
        }
    }
}

/// Total feature dimension of `features_v2_afterstate` v2.0 (preserved for legacy `.axv2` compat).
pub const AFTERSTATE_FEATURE_DIM: usize = 367;

/// Total feature dimension of `features_v2_afterstate` v2.1 (P1 compacted + high-leverage features).
pub const AFTERSTATE_FEATURE_DIM_V21: usize = 296;

/// Maximum feature dimension across all supported `v2-afterstate` versions.
pub const MAX_AFTERSTATE_FEATURE_DIM: usize = AFTERSTATE_FEATURE_DIM;

/// Number of static features in `[0..AFTERSTATE_STATIC_DIM)` (shared identically by v2.0 & v2.1).
pub const AFTERSTATE_STATIC_DIM: usize = 75;

/// Number of dynamic features in v2.0 `[AFTERSTATE_STATIC_DIM..AFTERSTATE_FEATURE_DIM)`.
pub const AFTERSTATE_DYNAMIC_DIM: usize = AFTERSTATE_FEATURE_DIM - AFTERSTATE_STATIC_DIM;

/// Number of dynamic features in v2.1 `[AFTERSTATE_STATIC_DIM..AFTERSTATE_FEATURE_DIM_V21)`.
pub const AFTERSTATE_DYNAMIC_DIM_V21: usize = AFTERSTATE_FEATURE_DIM_V21 - AFTERSTATE_STATIC_DIM;

/// Maximum sparse non-zero entries emitted for a static context.
pub const MAX_STATIC_NONZEROS: usize = AFTERSTATE_STATIC_DIM;

/// Maximum sparse non-zero entries emitted for a single dynamic Afterstate (covers both v2.0 & v2.1).
pub const MAX_DYNAMIC_NONZEROS: usize = 72;

/// Maximum total sparse non-zero entries (static + dynamic) for training records.
pub const MAX_TOTAL_NONZEROS: usize = MAX_STATIC_NONZEROS + MAX_DYNAMIC_NONZEROS;

// ── Static Offsets ──
pub const OFF_STATIC_MAX_DUR: usize = 0; // 14
pub const OFF_STATIC_ORB_TABLE: usize = 14; // 11 (native 11-state fresh table)
pub const OFF_STATIC_STD_MARKOV: usize = 25; // 1
pub const OFF_STATIC_CONTEXT: usize = 26; // 14
pub const OFF_STATIC_UNLOCK_LEVELS: usize = 40; // 35

// ── Dynamic Offsets ──
pub const OFF_DYN_REM_PROG: usize = 75; // 32
pub const OFF_DYN_REM_QUAL: usize = 107; // 36
pub const OFF_DYN_REM_Q_T1: usize = 143; // 10
pub const OFF_DYN_REM_Q_T2: usize = 153; // 10
pub const OFF_DYN_QUAL_RATIO: usize = 163; // 11
pub const OFF_DYN_DURABILITY: usize = 174; // 20
pub const OFF_DYN_CP: usize = 194; // 28
pub const OFF_DYN_MIRACLE_LEFT: usize = 222; // 10
pub const OFF_DYN_HORIZON_REM: usize = 232; // 6
pub const OFF_DYN_GS_X_INNO: usize = 238; // 42 (6 x 7)
pub const OFF_DYN_INNER_QUIET: usize = 280; // 11 (0..=10)
pub const OFF_DYN_VENERATION: usize = 291; // 6 (1..=6)
pub const OFF_DYN_WASTE_NOT: usize = 297; // 10 (1..=10)
pub const OFF_DYN_MANIPULATION: usize = 307; // 10 (1..=10)
pub const OFF_DYN_MUSCLE_MEM: usize = 317; // 7 (1..=7)
pub const OFF_DYN_FINAL_APPRAISAL: usize = 324; // 7 (1..=7)
pub const OFF_DYN_SSH_LEFT: usize = 331; // 5 (1..=5)
pub const OFF_DYN_SSH_CHARGES: usize = 336; // 4 (1..=4)
pub const OFF_DYN_MM_CHARGES: usize = 340; // 4 (1..=4)
pub const OFF_DYN_COBS_CHARGES: usize = 344; // 3 (1..=3)
pub const OFF_DYN_COMBO: usize = 347; // 2
pub const OFF_DYN_FLAGS: usize = 349; // 9
pub const OFF_DYN_FINISH_FLAGS: usize = 358; // 5
pub const OFF_DYN_SENTINELS: usize = 363; // 4

const _: () = assert!(OFF_DYN_SENTINELS + 4 == AFTERSTATE_FEATURE_DIM);

// ── Dynamic Offsets (v2.1 P1 compacted + high-leverage, 296 total dims) ──
pub const OFF_V21_REM_PROG: usize = 75; // 24
pub const OFF_V21_REM_QUAL: usize = 99; // 24
pub const OFF_V21_REM_Q_T1: usize = 123; // 8
pub const OFF_V21_REM_Q_T2: usize = 131; // 8
pub const OFF_V21_QUAL_RATIO: usize = 139; // 11
pub const OFF_V21_DURABILITY: usize = 150; // 18
pub const OFF_V21_CP: usize = 168; // 20
pub const OFF_V21_MIRACLE_LEFT: usize = 188; // 5
pub const OFF_V21_HORIZON_REM: usize = 193; // 5
pub const OFF_V21_GS_SPLIT: usize = 198; // 5 (great_strides 1..=5)
pub const OFF_V21_INNO_SPLIT: usize = 203; // 6 (innovation 1..=6)
pub const OFF_V21_GS_INNO_BOTH: usize = 209; // 1 (both GS > 0 && Inno > 0)
pub const OFF_V21_INNER_QUIET: usize = 210; // 11 (0..=10)
pub const OFF_V21_VENERATION: usize = 221; // 4 (1, 2, 3, >=4)
pub const OFF_V21_WASTE_NOT: usize = 225; // 6 (1, 2, 3, 4, 5..6, >=7)
pub const OFF_V21_MANIPULATION: usize = 231; // 6 (1, 2, 3, 4..5, 6..7, >=8)
pub const OFF_V21_MUSCLE_MEM: usize = 237; // 3 (1, 2..3, >=4)
pub const OFF_V21_FINAL_APPRAISAL: usize = 240; // 2 (1, >=2)
pub const OFF_V21_SSH_LEFT: usize = 242; // 3 (1, 2, >=3)
pub const OFF_V21_CHARGES_SCALAR: usize = 245; // 4 (ssh/4, mm/4, cobs/3, any_cosmic)
pub const OFF_V21_COMBO: usize = 249; // 2
pub const OFF_V21_FLAGS: usize = 251; // 9
pub const OFF_V21_FINISH_FLAGS: usize = 260; // 5
pub const OFF_V21_SENTINELS: usize = 265; // 4
pub const OFF_V21_STEP_CLOCK: usize = 269; // 2 (step/max_steps [default 160], rem_steps/25)
/// Default step-clock normalization cap for `OFF_V21_STEP_CLOCK` (aligned with
/// `DEFAULT_SEARCH_MAX_STEPS = 160`).
pub const DEFAULT_V21_STEP_CLOCK_MAX_STEPS: u16 = 160;
pub const OFF_V21_HQ_ECONOMY: usize = 271; // 4 (hq_prob, q_util, cp_per_rem_work, missing_dur)
pub const OFF_V21_G9_FINISH: usize = 275; // 5 (ub, lb, slack_log, est_steps_log, vcp_slack_log)
pub const OFF_V21_G10_QUALITY_UB: usize = 280; // 6 (q_ub_ratio, q_gain_log, can_goal, hq_ub, util_ub, byregot_now)
pub const OFF_V21_G11_PREVIEWS: usize = 286; // 10 (10-dim white-orb 1-step core skill previews)

const _: () = assert!(OFF_V21_G11_PREVIEWS + 10 == AFTERSTATE_FEATURE_DIM_V21);

const V21_REM_PROG_KNOTS: [f32; 24] = [
    0.0, 0.8, 1.2, 1.8, 2.5, 3.3, 4.3, 5.5, 7.0, 9.0, 11.5, 14.5, 18.0, 22.0, 27.0, 33.0, 40.0,
    48.0, 58.0, 70.0, 85.0, 105.0, 130.0, 165.0,
];

const V21_REM_QUAL_KNOTS: [f32; 24] = [
    0.0, 1.0, 2.5, 4.5, 7.0, 10.0, 14.0, 18.5, 24.0, 30.0, 37.0, 45.0, 54.0, 64.0, 75.0, 88.0,
    102.0, 118.0, 136.0, 156.0, 180.0, 210.0, 245.0, 290.0,
];

const V21_REM_Q_TIER_KNOTS: [f32; 8] = [0.0, 3.0, 8.0, 16.0, 28.0, 48.0, 80.0, 130.0];

const V21_DURABILITY_KNOTS: [f32; 18] = [
    1.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0, 55.0, 60.0, 65.0, 70.0, 80.0,
    90.0, 100.0,
];

const V21_CP_KNOTS: [f32; 20] = [
    0.0, 7.0, 18.0, 32.0, 50.0, 72.0, 96.0, 128.0, 165.0, 210.0, 260.0, 320.0, 385.0, 455.0, 530.0,
    610.0, 700.0, 800.0, 920.0, 1100.0,
];

const V21_MIRACLE_LEFT_KNOTS: [f32; 5] = [0.0, 6.0, 15.0, 27.0, 45.0];

const V21_HORIZON_KNOTS: [f32; 5] = [1.0, 4.0, 10.0, 22.0, 48.0];

/// 35 FFXIV DoH unlock / potency milestone levels.
/// Index 17 (`65`) corresponds to `Manipulation` and is explicitly gated on `spec.manipulation_unlocked`.
pub const UNLOCK_LEVELS_35: [u8; 35] = [
    7, 9, 11, 13, 15, 18, 21, 26, 31, 42, 47, 50, 53, 54, 55, 62, 63, 65, 66, 68, 69, 71, 72, 76,
    78, 80, 82, 86, 88, 90, 92, 94, 96, 98, 100,
];
pub const UNLOCK_LEVEL_MANIP_INDEX: usize = 17;

const MAX_DUR_KNOTS: [f32; 14] = [
    20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0, 55.0, 60.0, 65.0, 70.0, 80.0, 90.0, 100.0,
];

const REM_PROG_KNOTS: [f32; 32] = [
    0.0, 0.5, 1.0, 1.2, 1.5, 1.8, 2.2, 2.6, 3.0, 3.6, 4.2, 5.0, 6.0, 7.2, 8.5, 10.0, 12.0, 14.5,
    17.5, 21.0, 25.0, 30.0, 36.0, 43.0, 51.0, 60.0, 72.0, 85.0, 100.0, 120.0, 150.0, 200.0,
];

const REM_QUAL_KNOTS: [f32; 36] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.5, 8.0, 10.0, 12.0, 14.5, 17.0, 20.0, 23.5, 27.5,
    32.0, 37.0, 42.5, 48.5, 55.0, 62.0, 70.0, 79.0, 89.0, 100.0, 112.0, 125.0, 140.0, 158.0, 180.0,
    205.0, 235.0, 270.0, 320.0,
];

const REM_Q_TIER_KNOTS: [f32; 10] = [0.0, 2.0, 5.0, 10.0, 18.0, 30.0, 45.0, 65.0, 95.0, 140.0];

const QUAL_RATIO_KNOTS: [f32; 11] = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0];

const DURABILITY_KNOTS: [f32; 20] = [
    1.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0, 55.0, 60.0, 65.0, 70.0, 75.0,
    80.0, 85.0, 90.0, 100.0,
];

const CP_KNOTS: [f32; 28] = [
    0.0, 6.0, 12.0, 18.0, 25.0, 32.0, 40.0, 56.0, 72.0, 88.0, 104.0, 124.0, 148.0, 176.0, 210.0,
    250.0, 300.0, 360.0, 420.0, 490.0, 560.0, 630.0, 700.0, 780.0, 860.0, 950.0, 1050.0, 1200.0,
];

const MIRACLE_LEFT_KNOTS: [f32; 10] = [0.0, 3.0, 6.0, 10.0, 15.0, 20.0, 26.0, 32.0, 39.0, 45.0];

const HORIZON_KNOTS: [f32; 6] = [1.0, 3.0, 6.0, 12.0, 24.0, 48.0];

/// Native 11-state condition index (`CraftCondition::ALL` order, splitting `Sturdy` and `Robust`).
#[inline]
pub const fn condition_index_11(cond: CraftCondition) -> usize {
    match cond {
        CraftCondition::Normal => 0,
        CraftCondition::Good => 1,
        CraftCondition::Excellent => 2,
        CraftCondition::Poor => 3,
        CraftCondition::Centered => 4,
        CraftCondition::Sturdy => 5,
        CraftCondition::Pliant => 6,
        CraftCondition::Malleable => 7,
        CraftCondition::Primed => 8,
        CraftCondition::GoodOmen => 9,
        CraftCondition::Robust => 10,
    }
}

/// Zero-allocation stack-resident sparse feature entry `(feature_index, value)`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SparseFeature {
    pub idx: u16,
    pub val: f32,
}

/// Zero-allocation fixed-capacity sparse vector for dynamic Afterstate encoding.
#[derive(Debug, Clone, Copy)]
pub struct DynamicSparseFeatures {
    pub entries: [SparseFeature; MAX_DYNAMIC_NONZEROS],
    pub len: usize,
}

impl Default for DynamicSparseFeatures {
    fn default() -> Self {
        Self::new()
    }
}

impl DynamicSparseFeatures {
    #[inline]
    pub const fn new() -> Self {
        Self {
            entries: [SparseFeature { idx: 0, val: 0.0 }; MAX_DYNAMIC_NONZEROS],
            len: 0,
        }
    }

    #[inline(always)]
    pub fn push(&mut self, idx: usize, val: f32) {
        if val.abs() <= 1e-7 {
            return;
        }
        debug_assert!(idx < AFTERSTATE_FEATURE_DIM);
        debug_assert!(self.len < MAX_DYNAMIC_NONZEROS);
        if self.len < MAX_DYNAMIC_NONZEROS {
            self.entries[self.len] = SparseFeature {
                idx: idx as u16,
                val,
            };
            self.len += 1;
        }
    }

    #[inline]
    pub fn as_slice(&self) -> &[SparseFeature] {
        &self.entries[..self.len]
    }
}

/// Zero-allocation fixed-capacity sparse vector for static craft encoding.
#[derive(Debug, Clone, Copy)]
pub struct StaticSparseFeatures {
    pub entries: [SparseFeature; MAX_STATIC_NONZEROS],
    pub len: usize,
}

impl Default for StaticSparseFeatures {
    fn default() -> Self {
        Self::new()
    }
}

impl StaticSparseFeatures {
    #[inline]
    pub const fn new() -> Self {
        Self {
            entries: [SparseFeature { idx: 0, val: 0.0 }; MAX_STATIC_NONZEROS],
            len: 0,
        }
    }

    #[inline(always)]
    pub fn push(&mut self, idx: usize, val: f32) {
        if val.abs() <= 1e-7 {
            return;
        }
        debug_assert!(idx < AFTERSTATE_STATIC_DIM);
        debug_assert!(self.len < MAX_STATIC_NONZEROS);
        if self.len < MAX_STATIC_NONZEROS {
            self.entries[self.len] = SparseFeature {
                idx: idx as u16,
                val,
            };
            self.len += 1;
        }
    }

    #[inline]
    pub fn as_slice(&self) -> &[SparseFeature] {
        &self.entries[..self.len]
    }
}

/// Precomputed per-craft static metadata (computed once per craft, zero heap allocation).
#[derive(Debug, Clone, Copy)]
pub struct AfterstateStaticContext {
    pub static_features: StaticSparseFeatures,
    pub quality_tiers: [u32; 3],
    pub utility_weights: UtilityWeights,
    pub goal_quality: u32,
    pub is_multi_tier: bool,
    pub inv_base_progress: f32,
    pub inv_base_quality: f32,
    pub inv_max_quality: f32,
    pub step_cost_u: f32,
    pub has_horizon: bool,
    // Precomputed single-step deterministic progress thresholds (Normal orb, no buffs)
    pub p_basic_100: u32,
    pub p_careful_100: u32,
    pub p_prudent_100: u32,
    pub p_ground_full_100: u32,
    pub p_ground_half_100: u32,
    pub has_careful: bool,
    pub has_prudent: bool,
    pub has_groundwork: bool,
    // Precomputed O(1) analytic parameters for v2.1 G9 finish oracle & G10 white-orb quality UB
    pub max_std_pot_prog: u32,
    pub p_rapid_100: u32,
    pub p_intensive_100: u32,
    pub best_dur_per_cp: f32,
    pub min_cp_per_dur: f32,
    pub max_prog_per_vcp: f32,
    pub max_raw_prog_per_dur: f32,
    pub q_per_vcp_white: f32,
    pub q_ref: f32,
    pub inv_q_ref: f32,
}

impl AfterstateStaticContext {
    /// Build static craft context from `spec`, explicit `(quality_tiers, utility_weights)`,
    /// `step_cost_u ∈ [0, 1]`, and optional finite step horizon flag.
    pub fn new(
        spec: &ExpertRecipeSpec,
        quality_tiers: [u32; 3],
        utility_weights: UtilityWeights,
        step_cost_u: f32,
        has_horizon: bool,
    ) -> Self {
        let mut sf = StaticSparseFeatures::new();

        // Block S1: Max durability Tent knots [0..14)
        push_tent_static(
            &mut sf,
            OFF_STATIC_MAX_DUR,
            &MAX_DUR_KNOTS,
            f32::from(spec.max_durability),
        );

        // Block S2: Native 11-dim static fresh orb probability table [14..25) + StandardMarkov [25]
        let mut orb_buf = [(CraftCondition::Normal, 0.0f32); 11];
        let orb_len = spec.conditions.write_fresh_distribution(&mut orb_buf);
        let mut orb_probs = [0.0f32; 11];
        let mut orb_sum = 0.0f32;
        for &(c, p) in &orb_buf[..orb_len] {
            let clamped = p.max(0.0);
            orb_probs[condition_index_11(c)] += clamped;
            orb_sum += clamped;
        }
        if orb_sum > 1e-6 {
            let inv = 1.0 / orb_sum;
            for (i, &p) in orb_probs.iter().enumerate() {
                if p > 1e-7 {
                    sf.push(OFF_STATIC_ORB_TABLE + i, p * inv);
                }
            }
        } else {
            sf.push(OFF_STATIC_ORB_TABLE, 1.0);
        }
        if matches!(
            spec.conditions.transition_model,
            OrbTransitionModel::StandardMarkov { .. }
        ) {
            sf.push(OFF_STATIC_STD_MARKOV, 1.0);
        }

        // Block S3: 1.75x Good bonus + recipe & utility static context [26..40)
        if spec.splendorous_good_bonus {
            sf.push(OFF_STATIC_CONTEXT, 1.0);
        }
        if spec.specialist {
            sf.push(OFF_STATIC_CONTEXT + 1, 1.0);
        }
        if spec.is_expert {
            sf.push(OFF_STATIC_CONTEXT + 2, 1.0);
        }
        if spec.is_collectable {
            sf.push(OFF_STATIC_CONTEXT + 3, 1.0);
        }
        if spec.max_quality > 0 {
            sf.push(OFF_STATIC_CONTEXT + 4, 1.0);
        }
        let w_arr = utility_weights.as_array();
        for (k, &w) in w_arr.iter().enumerate() {
            if w > 1e-6 {
                sf.push(OFF_STATIC_CONTEXT + 5 + k, w);
            }
        }
        let inv_max_q = if spec.max_quality > 0 {
            1.0 / spec.max_quality as f32
        } else {
            0.0
        };
        if spec.max_quality > 0 {
            for (k, &tq) in quality_tiers.iter().enumerate() {
                let ratio = (tq as f32 * inv_max_q).clamp(0.0, 1.0);
                if ratio > 1e-6 {
                    sf.push(OFF_STATIC_CONTEXT + 9 + k, ratio);
                }
            }
        }
        let clamped_u = if step_cost_u.is_finite() {
            step_cost_u.clamp(0.0, 1.0)
        } else {
            0.5
        };
        if clamped_u > 1e-6 {
            sf.push(OFF_STATIC_CONTEXT + 12, clamped_u);
        }
        if has_horizon {
            sf.push(OFF_STATIC_CONTEXT + 13, 1.0);
        }

        // Block S4: UnlockLevels 35-step thermometer [40..75), skipping Lv65 if !manipulation_unlocked
        for (i, &req_lv) in UNLOCK_LEVELS_35.iter().enumerate() {
            let unlocked = if i == UNLOCK_LEVEL_MANIP_INDEX {
                spec.job_level >= req_lv && spec.manipulation_unlocked
            } else {
                spec.job_level >= req_lv
            };
            if unlocked {
                sf.push(OFF_STATIC_UNLOCK_LEVELS + i, 1.0);
            }
        }

        let goal_quality = utility_weights.effective_max_quality_goal(spec, quality_tiers);
        let is_multi_tier = utility_weights.w_hq <= 1e-5
            && quality_tiers[2] > 0
            && quality_tiers[0] < quality_tiers[2];

        let bp = spec.base_progress.max(1);
        let bq = spec.base_quality.max(1);
        let lv = spec.job_level;
        let p_basic_100 = bp * (if lv < 31 { 100 } else { 120 }) / 100;
        let has_careful = lv >= ExpertAction::CarefulSynthesis.level_requirement();
        let p_careful_100 = if has_careful {
            bp * (if lv < 82 { 150 } else { 180 }) / 100
        } else {
            0
        };
        let has_prudent = lv >= ExpertAction::PrudentSynthesis.level_requirement();
        let p_prudent_100 = if has_prudent { bp * 180 / 100 } else { 0 };
        let has_groundwork = lv >= ExpertAction::Groundwork.level_requirement();
        let p_ground_full_100 = if has_groundwork {
            bp * (if lv < 86 { 300 } else { 360 }) / 100
        } else {
            0
        };
        let p_ground_half_100 = p_ground_full_100 / 2;
        let p_rapid_100 = if lv >= ExpertAction::RapidSynthesis.level_requirement() {
            bp * (if lv < 63 { 250 } else { 500 }) / 100
        } else {
            0
        };
        let p_intensive_100 = if lv >= ExpertAction::IntensiveSynthesis.level_requirement() {
            bp * 400 / 100
        } else {
            0
        };
        let max_std_pot_prog = p_basic_100
            .max(p_careful_100)
            .max(p_prudent_100)
            .max(p_ground_full_100);

        // Best durability recovery efficiency (dur/CP) & minimum virtual CP cost per durability
        let mut best_dur_per_cp = 0.0f32;
        if lv >= 7 {
            best_dur_per_cp = best_dur_per_cp.max(30.0 / 88.0); // MasterMend
        }
        if lv >= 65 && spec.manipulation_unlocked {
            best_dur_per_cp = best_dur_per_cp.max(40.0 / 96.0); // Manipulation
        }
        if lv >= 98 {
            let imm_gain = f32::from(spec.max_durability.saturating_sub(5)).max(30.0);
            best_dur_per_cp = best_dur_per_cp.max(imm_gain / 112.0); // ImmaculateMend
        }
        if lv >= 15 {
            best_dur_per_cp = best_dur_per_cp.max(20.0 / 56.0); // WasteNot
        }
        if lv >= 47 {
            best_dur_per_cp = best_dur_per_cp.max(40.0 / 98.0); // WasteNot2
        }
        let min_cp_per_dur = if best_dur_per_cp > 1e-6 {
            (1.0 / best_dur_per_cp).min(4.0)
        } else {
            3.5
        };

        let ven_mult = if lv >= 15 { 1.5f32 } else { 1.0f32 };
        let mut max_raw_prog_per_dur = (p_basic_100 as f32 * ven_mult) / 10.0;
        if has_careful {
            max_raw_prog_per_dur =
                max_raw_prog_per_dur.max((p_careful_100 as f32 * ven_mult) / 10.0);
        }
        if has_prudent {
            max_raw_prog_per_dur =
                max_raw_prog_per_dur.max((p_prudent_100 as f32 * ven_mult) / 5.0);
        }
        if has_groundwork {
            max_raw_prog_per_dur =
                max_raw_prog_per_dur.max((p_ground_full_100 as f32 * ven_mult) / 20.0);
        }

        let mut max_prog_per_vcp = (p_basic_100 as f32 * ven_mult) / (10.0 * min_cp_per_dur);
        if has_careful {
            max_prog_per_vcp = max_prog_per_vcp
                .max((p_careful_100 as f32 * ven_mult) / (7.0 + 10.0 * min_cp_per_dur));
        }
        if has_prudent {
            max_prog_per_vcp = max_prog_per_vcp
                .max((p_prudent_100 as f32 * ven_mult) / (18.0 + 5.0 * min_cp_per_dur));
        }
        if has_groundwork {
            max_prog_per_vcp = max_prog_per_vcp
                .max((p_ground_full_100 as f32 * ven_mult) / (18.0 + 20.0 * min_cp_per_dur));
        }

        // White-orb quality gain per virtual CP (for O(1) G10 quality upper bound)
        let inno_mult = if lv >= 26 { 1.5f32 } else { 1.0f32 };
        let bq_f = bq as f32;
        let mut q_per_vcp_white = (bq_f * inno_mult) / (18.0 + 10.0 * min_cp_per_dur); // BasicTouch
        if lv >= 66 {
            q_per_vcp_white =
                q_per_vcp_white.max((bq_f * inno_mult) / (25.0 + 5.0 * min_cp_per_dur));
        }
        if lv >= 71 {
            q_per_vcp_white =
                q_per_vcp_white.max((2.0 * bq_f * inno_mult) / (40.0 + 20.0 * min_cp_per_dur));
        }
        if lv >= 84 {
            // Combo Basic -> Standard -> Advanced (18+18+18 = 54 CP, 30 dur, 3.75x potency)
            q_per_vcp_white =
                q_per_vcp_white.max((3.75 * bq_f * inno_mult) / (54.0 + 30.0 * min_cp_per_dur));
        }
        if lv >= 90 {
            q_per_vcp_white = q_per_vcp_white.max((bq_f * inno_mult) / 32.0); // TrainedFinesse (0 dur)
        }
        let q_ref = goal_quality.max(spec.max_quality) as f32;
        let inv_q_ref = if q_ref > 1e-3 { 1.0 / q_ref } else { 0.0 };

        Self {
            static_features: sf,
            quality_tiers,
            utility_weights,
            goal_quality,
            is_multi_tier,
            inv_base_progress: 1.0 / bp as f32,
            inv_base_quality: 1.0 / bq as f32,
            inv_max_quality: inv_max_q,
            step_cost_u: clamped_u,
            has_horizon,
            p_basic_100,
            p_careful_100,
            p_prudent_100,
            p_ground_full_100,
            p_ground_half_100,
            has_careful,
            has_prudent,
            has_groundwork,
            max_std_pot_prog,
            p_rapid_100,
            p_intensive_100,
            best_dur_per_cp,
            min_cp_per_dur,
            max_prog_per_vcp,
            max_raw_prog_per_dur,
            q_per_vcp_white,
            q_ref,
            inv_q_ref,
        }
    }

    /// Convenience constructor reading `effective_quality_tiers` & `effective_utility_weights` from `spec`.
    #[inline]
    pub fn from_spec(spec: &ExpertRecipeSpec, step_cost_u: f32, has_horizon: bool) -> Self {
        Self::new(
            spec,
            spec.effective_quality_tiers(),
            spec.effective_utility_weights(),
            step_cost_u,
            has_horizon,
        )
    }
}

/// Piecewise-linear Tent interpolation on monotonically increasing `knots`.
/// Emits at most 2 adjacent entries whose weights sum to `1.0`.
#[inline(always)]
fn tent_interp(knots: &[f32], x: f32) -> (usize, f32, usize, f32) {
    let n = knots.len();
    debug_assert!(n >= 2);
    if x <= knots[0] {
        return (0, 1.0, 0, 0.0);
    }
    let last = n - 1;
    if x >= knots[last] {
        return (last, 1.0, last, 0.0);
    }
    // Binary search for largest lo such that knots[lo] <= x < knots[lo + 1]
    let mut lo = 0usize;
    let mut hi = last;
    while lo + 1 < hi {
        let mid = (lo + hi) >> 1;
        if knots[mid] <= x {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let span = (knots[lo + 1] - knots[lo]).max(1e-7);
    let w_hi = ((x - knots[lo]) / span).clamp(0.0, 1.0);
    let w_lo = 1.0 - w_hi;
    (lo, w_lo, lo + 1, w_hi)
}

#[inline(always)]
fn push_tent_static(sf: &mut StaticSparseFeatures, offset: usize, knots: &[f32], x: f32) {
    let (i0, w0, i1, w1) = tent_interp(knots, x);
    sf.push(offset + i0, w0);
    if w1 > 1e-7 {
        sf.push(offset + i1, w1);
    }
}

#[inline(always)]
fn push_tent_dyn(df: &mut DynamicSparseFeatures, offset: usize, knots: &[f32], x: f32) {
    let (i0, w0, i1, w1) = tent_interp(knots, x);
    df.push(offset + i0, w0);
    if w1 > 1e-7 {
        df.push(offset + i1, w1);
    }
}

/// Encode dynamic sparse features of an [`AfterstateV2`] into a stack-resident [`DynamicSparseFeatures`].
#[inline]
pub fn encode_afterstate_dynamic(
    afterstate: &AfterstateV2,
    spec: &ExpertRecipeSpec,
    ctx: &AfterstateStaticContext,
    horizon_rem: Option<u16>,
) -> DynamicSparseFeatures {
    let s: &ExpertState = &afterstate.state;
    let b = &s.buffs;
    let mut df = DynamicSparseFeatures::new();

    // 1. Non-uniform Tent encodings
    let rem_p = spec.max_progress.saturating_sub(s.progress) as f32 * ctx.inv_base_progress;
    push_tent_dyn(&mut df, OFF_DYN_REM_PROG, &REM_PROG_KNOTS, rem_p);

    let rem_q = ctx.goal_quality.saturating_sub(s.quality) as f32 * ctx.inv_base_quality;
    push_tent_dyn(&mut df, OFF_DYN_REM_QUAL, &REM_QUAL_KNOTS, rem_q);

    if ctx.is_multi_tier {
        let rem_q1 = ctx.quality_tiers[0].saturating_sub(s.quality) as f32 * ctx.inv_base_quality;
        push_tent_dyn(&mut df, OFF_DYN_REM_Q_T1, &REM_Q_TIER_KNOTS, rem_q1);
        let rem_q2 = ctx.quality_tiers[1].saturating_sub(s.quality) as f32 * ctx.inv_base_quality;
        push_tent_dyn(&mut df, OFF_DYN_REM_Q_T2, &REM_Q_TIER_KNOTS, rem_q2);
    }

    if spec.max_quality > 0 {
        let q_ratio = (s.quality as f32 * ctx.inv_max_quality).clamp(0.0, 1.0);
        push_tent_dyn(&mut df, OFF_DYN_QUAL_RATIO, &QUAL_RATIO_KNOTS, q_ratio);
    }

    push_tent_dyn(
        &mut df,
        OFF_DYN_DURABILITY,
        &DURABILITY_KNOTS,
        f32::from(s.durability),
    );
    push_tent_dyn(&mut df, OFF_DYN_CP, &CP_KNOTS, f32::from(s.cp));

    if s.material_miracle_left > 0 {
        push_tent_dyn(
            &mut df,
            OFF_DYN_MIRACLE_LEFT,
            &MIRACLE_LEFT_KNOTS,
            f32::from(s.material_miracle_left),
        );
    }
    if let Some(h) = horizon_rem {
        push_tent_dyn(&mut df, OFF_DYN_HORIZON_REM, &HORIZON_KNOTS, f32::from(h));
    }

    // 2. GreatStrides (0..=5) x Innovation (0..=6) joint one-hot
    let gs_bin = usize::from(b.great_strides.min(5));
    let inno_bin = usize::from(b.innovation.min(6));
    df.push(OFF_DYN_GS_X_INNO + gs_bin * 7 + inno_bin, 1.0);

    // 3. Discrete Buffs / IQ stacks / Cosmic charges / Combo
    df.push(
        OFF_DYN_INNER_QUIET + usize::from(b.inner_quiet.min(10)),
        1.0,
    );
    if b.veneration > 0 {
        df.push(
            OFF_DYN_VENERATION + usize::from(b.veneration.min(6) - 1),
            1.0,
        );
    }
    if b.waste_not > 0 {
        df.push(
            OFF_DYN_WASTE_NOT + usize::from(b.waste_not.min(10) - 1),
            1.0,
        );
    }
    if b.manipulation > 0 {
        df.push(
            OFF_DYN_MANIPULATION + usize::from(b.manipulation.min(10) - 1),
            1.0,
        );
    }
    if b.muscle_memory > 0 {
        df.push(
            OFF_DYN_MUSCLE_MEM + usize::from(b.muscle_memory.min(7) - 1),
            1.0,
        );
    }
    if b.final_appraisal > 0 {
        df.push(
            OFF_DYN_FINAL_APPRAISAL + usize::from(b.final_appraisal.min(7) - 1),
            1.0,
        );
    }
    if s.steady_hand_left > 0 {
        df.push(
            OFF_DYN_SSH_LEFT + usize::from(s.steady_hand_left.min(5) - 1),
            1.0,
        );
    }
    if s.steady_hand_charges > 0 {
        df.push(
            OFF_DYN_SSH_CHARGES + usize::from(s.steady_hand_charges.min(4) - 1),
            1.0,
        );
    }
    if s.material_miracle_charges > 0 {
        df.push(
            OFF_DYN_MM_CHARGES + usize::from(s.material_miracle_charges.min(4) - 1),
            1.0,
        );
    }
    if b.careful_observation_charges > 0 {
        df.push(
            OFF_DYN_COBS_CHARGES + usize::from(b.careful_observation_charges.min(3) - 1),
            1.0,
        );
    }
    match b.combo {
        ExpertCombo::BasicTouch => df.push(OFF_DYN_COMBO, 1.0),
        ExpertCombo::StandardTouch => df.push(OFF_DYN_COMBO + 1, 1.0),
        ExpertCombo::None => {}
    }

    // 4. Binary flags [349..358)
    if s.step == 1 {
        df.push(OFF_DYN_FLAGS, 1.0);
    }
    if b.expedience {
        df.push(OFF_DYN_FLAGS + 1, 1.0);
    }
    if b.trained_perfection_available {
        df.push(OFF_DYN_FLAGS + 2, 1.0);
    }
    if b.trained_perfection_active {
        df.push(OFF_DYN_FLAGS + 3, 1.0);
    }
    if b.heart_and_soul_available {
        df.push(OFF_DYN_FLAGS + 4, 1.0);
    }
    if b.heart_and_soul_active {
        df.push(OFF_DYN_FLAGS + 5, 1.0);
    }
    if b.quick_innovation_available {
        df.push(OFF_DYN_FLAGS + 6, 1.0);
    }
    if afterstate.next_orb_mode == NextOrbMode::MaterialMiracle {
        df.push(OFF_DYN_FLAGS + 7, 1.0);
    }
    if s.quality >= ctx.goal_quality {
        df.push(OFF_DYN_FLAGS + 8, 1.0);
    }

    // 5. One-step deterministic finish & low-durability flags [358..363)
    if b.final_appraisal == 0 && s.durability > 0 {
        let prog_rem = spec.max_progress.saturating_sub(s.progress);
        let eff_pct: u32 =
            100 + if b.muscle_memory > 0 { 100 } else { 0 } + if b.veneration > 0 { 50 } else { 0 };
        let scale_prog =
            |base_100: u32| -> u32 { (u64::from(base_100) * u64::from(eff_pct) / 100) as u32 };

        let basic_fin = scale_prog(ctx.p_basic_100) >= prog_rem;
        let careful_fin =
            (ctx.has_careful && s.cp >= 7 && scale_prog(ctx.p_careful_100) >= prog_rem)
                || (ctx.has_prudent
                    && b.waste_not == 0
                    && s.cp >= 18
                    && scale_prog(ctx.p_prudent_100) >= prog_rem);
        let ground_fin = if ctx.has_groundwork && s.cp >= 18 {
            let gw_dur = ExpertSim::durability_cost(s, ExpertAction::Groundwork);
            let gw_base = if gw_dur > s.durability {
                ctx.p_ground_half_100
            } else {
                ctx.p_ground_full_100
            };
            scale_prog(gw_base) >= prog_rem
        } else {
            false
        };
        let any_fin = basic_fin
            || careful_fin
            || ground_fin
            || (s.steady_hand_left > 0
                && ExpertSim::is_legal(s, spec, ExpertAction::RapidSynthesis)
                && ExpertSim::progress_gain(s, spec, ExpertAction::RapidSynthesis) >= prog_rem);

        if basic_fin {
            df.push(OFF_DYN_FINISH_FLAGS, 1.0);
        }
        if careful_fin {
            df.push(OFF_DYN_FINISH_FLAGS + 1, 1.0);
        }
        if ground_fin {
            df.push(OFF_DYN_FINISH_FLAGS + 2, 1.0);
        }
        if any_fin {
            df.push(OFF_DYN_FINISH_FLAGS + 3, 1.0);
        }
    }
    if s.durability <= 10 && b.manipulation == 0 {
        df.push(OFF_DYN_FINISH_FLAGS + 4, 1.0);
    }

    // 6. 4-dim deterministic next-orb sentinels [363..367)
    if let Some(sentinel_idx) = afterstate.next_orb_mode.deterministic_sentinel_index() {
        df.push(OFF_DYN_SENTINELS + sentinel_idx, 1.0);
    }

    df
}

/// Materialize the full v2.0 `367`-dim dense feature vector (for testing parity with sparse +
/// static pre-accumulation).
pub fn encode_afterstate_dense(
    afterstate: &AfterstateV2,
    spec: &ExpertRecipeSpec,
    ctx: &AfterstateStaticContext,
    horizon_rem: Option<u16>,
) -> [f32; AFTERSTATE_FEATURE_DIM] {
    let mut dense = [0.0f32; AFTERSTATE_FEATURE_DIM];
    for e in ctx.static_features.as_slice() {
        dense[usize::from(e.idx)] += e.val;
    }
    let dyn_f = encode_afterstate_dynamic(afterstate, spec, ctx, horizon_rem);
    for e in dyn_f.as_slice() {
        dense[usize::from(e.idx)] += e.val;
    }
    dense
}

/// Encode dynamic sparse features for the P1 `v2.1` (`296`-dim) layout.
///
/// Cuts ~41% cold tail / `gs_x_inno(42)` bins while adding:
/// - Step clock (`step / max_steps` [default `160`], `rem_steps / 25`);
/// - Non-linear FF14 HQ S-curve & utility + `cp_per_rem_work` & `missing_dur`;
/// - O(1) `G9` lightweight finish oracle (`ub`, `lb`, `slack_log`, `est_steps_log`, `vcp_slack_log`);
/// - O(1) `G10` white-orb quality UB & `byregot_now`;
/// - 10-dim Afterstate-compatible `G11` white-orb 1-step core skill gain previews.
#[inline]
pub fn encode_afterstate_dynamic_v21(
    afterstate: &AfterstateV2,
    spec: &ExpertRecipeSpec,
    ctx: &AfterstateStaticContext,
    horizon_rem: Option<u16>,
    max_steps: u16,
) -> DynamicSparseFeatures {
    let s: &ExpertState = &afterstate.state;
    let b = &s.buffs;
    let mut df = DynamicSparseFeatures::new();

    // 1. Compacted Tent encodings
    let prog_rem_u32 = spec.max_progress.saturating_sub(s.progress);
    let rem_p = prog_rem_u32 as f32 * ctx.inv_base_progress;
    push_tent_dyn(&mut df, OFF_V21_REM_PROG, &V21_REM_PROG_KNOTS, rem_p);

    let qual_rem_u32 = ctx.goal_quality.saturating_sub(s.quality);
    let rem_q = qual_rem_u32 as f32 * ctx.inv_base_quality;
    push_tent_dyn(&mut df, OFF_V21_REM_QUAL, &V21_REM_QUAL_KNOTS, rem_q);

    if ctx.is_multi_tier {
        let rem_q1 = ctx.quality_tiers[0].saturating_sub(s.quality) as f32 * ctx.inv_base_quality;
        push_tent_dyn(&mut df, OFF_V21_REM_Q_T1, &V21_REM_Q_TIER_KNOTS, rem_q1);
        let rem_q2 = ctx.quality_tiers[1].saturating_sub(s.quality) as f32 * ctx.inv_base_quality;
        push_tent_dyn(&mut df, OFF_V21_REM_Q_T2, &V21_REM_Q_TIER_KNOTS, rem_q2);
    }

    if spec.max_quality > 0 {
        let q_ratio = (s.quality as f32 * ctx.inv_max_quality).clamp(0.0, 1.0);
        push_tent_dyn(&mut df, OFF_V21_QUAL_RATIO, &QUAL_RATIO_KNOTS, q_ratio);
    }

    push_tent_dyn(
        &mut df,
        OFF_V21_DURABILITY,
        &V21_DURABILITY_KNOTS,
        f32::from(s.durability),
    );
    push_tent_dyn(&mut df, OFF_V21_CP, &V21_CP_KNOTS, f32::from(s.cp));

    if s.material_miracle_left > 0 {
        push_tent_dyn(
            &mut df,
            OFF_V21_MIRACLE_LEFT,
            &V21_MIRACLE_LEFT_KNOTS,
            f32::from(s.material_miracle_left),
        );
    }
    if let Some(h) = horizon_rem {
        push_tent_dyn(
            &mut df,
            OFF_V21_HORIZON_REM,
            &V21_HORIZON_KNOTS,
            f32::from(h),
        );
    }

    // 2. Split GreatStrides (5) + Innovation (6) + both_active (1) = 12 dims (replaces 42-dim outer product)
    if b.great_strides > 0 {
        df.push(
            OFF_V21_GS_SPLIT + usize::from(b.great_strides.min(5) - 1),
            1.0,
        );
    }
    if b.innovation > 0 {
        df.push(
            OFF_V21_INNO_SPLIT + usize::from(b.innovation.min(6) - 1),
            1.0,
        );
    }
    if b.great_strides > 0 && b.innovation > 0 {
        df.push(OFF_V21_GS_INNO_BOTH, 1.0);
    }

    // 3. InnerQuiet (11) + Compacted Buffs & Charges (30)
    df.push(
        OFF_V21_INNER_QUIET + usize::from(b.inner_quiet.min(10)),
        1.0,
    );
    if b.veneration > 0 {
        df.push(
            OFF_V21_VENERATION + usize::from(b.veneration.min(4) - 1),
            1.0,
        );
    }
    if b.waste_not > 0 {
        let bin = match b.waste_not {
            1 => 0,
            2 => 1,
            3 => 2,
            4 => 3,
            5 | 6 => 4,
            _ => 5,
        };
        df.push(OFF_V21_WASTE_NOT + bin, 1.0);
    }
    if b.manipulation > 0 {
        let bin = match b.manipulation {
            1 => 0,
            2 => 1,
            3 => 2,
            4 | 5 => 3,
            6 | 7 => 4,
            _ => 5,
        };
        df.push(OFF_V21_MANIPULATION + bin, 1.0);
    }
    if b.muscle_memory > 0 {
        let bin = match b.muscle_memory {
            1 => 0,
            2 | 3 => 1,
            _ => 2,
        };
        df.push(OFF_V21_MUSCLE_MEM + bin, 1.0);
    }
    if b.final_appraisal > 0 {
        let bin = if b.final_appraisal == 1 { 0 } else { 1 };
        df.push(OFF_V21_FINAL_APPRAISAL + bin, 1.0);
    }
    if s.steady_hand_left > 0 {
        df.push(
            OFF_V21_SSH_LEFT + usize::from(s.steady_hand_left.min(3) - 1),
            1.0,
        );
    }
    if s.steady_hand_charges > 0 {
        df.push(
            OFF_V21_CHARGES_SCALAR,
            f32::from(s.steady_hand_charges.min(4)) * 0.25,
        );
    }
    if s.material_miracle_charges > 0 {
        df.push(
            OFF_V21_CHARGES_SCALAR + 1,
            f32::from(s.material_miracle_charges.min(4)) * 0.25,
        );
    }
    if b.careful_observation_charges > 0 {
        df.push(
            OFF_V21_CHARGES_SCALAR + 2,
            f32::from(b.careful_observation_charges.min(3)) * (1.0 / 3.0),
        );
    }
    if s.steady_hand_charges > 0 || s.material_miracle_charges > 0 {
        df.push(OFF_V21_CHARGES_SCALAR + 3, 1.0);
    }
    match b.combo {
        ExpertCombo::BasicTouch => df.push(OFF_V21_COMBO, 1.0),
        ExpertCombo::StandardTouch => df.push(OFF_V21_COMBO + 1, 1.0),
        ExpertCombo::None => {}
    }

    // 4. Binary flags [251..260)
    if s.step == 1 {
        df.push(OFF_V21_FLAGS, 1.0);
    }
    if b.expedience {
        df.push(OFF_V21_FLAGS + 1, 1.0);
    }
    if b.trained_perfection_available {
        df.push(OFF_V21_FLAGS + 2, 1.0);
    }
    if b.trained_perfection_active {
        df.push(OFF_V21_FLAGS + 3, 1.0);
    }
    if b.heart_and_soul_available {
        df.push(OFF_V21_FLAGS + 4, 1.0);
    }
    if b.heart_and_soul_active {
        df.push(OFF_V21_FLAGS + 5, 1.0);
    }
    if b.quick_innovation_available {
        df.push(OFF_V21_FLAGS + 6, 1.0);
    }
    if afterstate.next_orb_mode == NextOrbMode::MaterialMiracle {
        df.push(OFF_V21_FLAGS + 7, 1.0);
    }
    if s.quality >= ctx.goal_quality {
        df.push(OFF_V21_FLAGS + 8, 1.0);
    }

    // 5. One-step deterministic finish & low-durability flags [260..265)
    let mut can_1step_finish = false;
    if b.final_appraisal == 0 && s.durability > 0 {
        let eff_pct: u32 =
            100 + if b.muscle_memory > 0 { 100 } else { 0 } + if b.veneration > 0 { 50 } else { 0 };
        let scale_prog =
            |base_100: u32| -> u32 { (u64::from(base_100) * u64::from(eff_pct) / 100) as u32 };

        let basic_fin = scale_prog(ctx.p_basic_100) >= prog_rem_u32;
        let careful_fin =
            (ctx.has_careful && s.cp >= 7 && scale_prog(ctx.p_careful_100) >= prog_rem_u32)
                || (ctx.has_prudent
                    && b.waste_not == 0
                    && s.cp >= 18
                    && scale_prog(ctx.p_prudent_100) >= prog_rem_u32);
        let ground_fin = if ctx.has_groundwork && s.cp >= 18 {
            let gw_dur = ExpertSim::durability_cost(s, ExpertAction::Groundwork);
            let gw_base = if gw_dur > s.durability {
                ctx.p_ground_half_100
            } else {
                ctx.p_ground_full_100
            };
            scale_prog(gw_base) >= prog_rem_u32
        } else {
            false
        };
        can_1step_finish = basic_fin
            || careful_fin
            || ground_fin
            || (s.steady_hand_left > 0
                && ExpertSim::is_legal(s, spec, ExpertAction::RapidSynthesis)
                && ExpertSim::progress_gain(s, spec, ExpertAction::RapidSynthesis) >= prog_rem_u32);

        if basic_fin {
            df.push(OFF_V21_FINISH_FLAGS, 1.0);
        }
        if careful_fin {
            df.push(OFF_V21_FINISH_FLAGS + 1, 1.0);
        }
        if ground_fin {
            df.push(OFF_V21_FINISH_FLAGS + 2, 1.0);
        }
        if can_1step_finish {
            df.push(OFF_V21_FINISH_FLAGS + 3, 1.0);
        }
    }
    if s.durability <= 10 && b.manipulation == 0 {
        df.push(OFF_V21_FINISH_FLAGS + 4, 1.0);
    }

    // 6. 4-dim deterministic next-orb sentinels [265..269)
    if let Some(sentinel_idx) = afterstate.next_orb_mode.deterministic_sentinel_index() {
        df.push(OFF_V21_SENTINELS + sentinel_idx, 1.0);
    }

    // 7. Step clock [269..271): explicit awareness of MaxSteps cliff
    let cap_steps = max_steps.max(1);
    let step_frac = (f32::from(s.step) / f32::from(cap_steps)).clamp(0.0, 1.5);
    let rem_to_cap = cap_steps.saturating_sub(s.step);
    let rem_eff_steps = match horizon_rem {
        Some(h) => h.min(rem_to_cap),
        None => rem_to_cap,
    };
    let rem_steps_norm = (f32::from(rem_eff_steps) / 25.0).clamp(0.0, 1.0);
    df.push(OFF_V21_STEP_CLOCK, step_frac);
    df.push(OFF_V21_STEP_CLOCK + 1, rem_steps_norm);

    // 8. Non-linear HQ S-curve & Utility + CP/durability economy [271..275)
    let cur_hq = if spec.max_quality > 0 {
        ff14_hq_prob(s.quality, spec.max_quality)
    } else {
        0.0
    };
    let cur_util = if spec.max_quality > 0 {
        unified_quality_utility(
            s.quality,
            spec.max_quality,
            ctx.quality_tiers,
            ctx.utility_weights,
        )
    } else {
        1.0
    };
    df.push(OFF_V21_HQ_ECONOMY, cur_hq);
    df.push(OFF_V21_HQ_ECONOMY + 1, cur_util);

    let rem_work = rem_p + rem_q;
    let cp_per_rem_work = (f32::from(s.cp) / (rem_work * 18.0 + 18.0)).ln_1p() * 0.5;
    let missing_dur_u16 = spec.max_durability.saturating_sub(s.durability);
    let missing_dur = f32::from(missing_dur_u16) / f32::from(spec.max_durability.max(1));
    df.push(OFF_V21_HQ_ECONOMY + 2, cp_per_rem_work);
    df.push(OFF_V21_HQ_ECONOMY + 3, missing_dur);

    // 9. O(1) Lightweight Finish Oracle (G9) [275..280)
    // Pure Afterstate probe: use deterministic next orb when known, else neutral Normal
    let probe_cond = match afterstate.next_orb_mode {
        NextOrbMode::ForcedSturdy => CraftCondition::Sturdy,
        NextOrbMode::ForcedGood => CraftCondition::Good,
        NextOrbMode::ForcedPoor => CraftCondition::Poor,
        _ => CraftCondition::Normal,
    };
    let mut probe = *s;
    probe.condition = probe_cond;

    let t_steps = u32::from(rem_eff_steps.min(120));
    let ven_mult = if spec.job_level >= 15 { 1.5f32 } else { 1.0f32 };
    let manip_dur = (u32::from(b.manipulation).min(t_steps) * 5) as f32;
    let wn_dur = (u32::from(b.waste_not).min(t_steps) * 5) as f32;
    let tp_dur = if b.trained_perfection_active || b.trained_perfection_available {
        20.0
    } else {
        0.0
    };
    let sturdy_bonus = if probe_cond == CraftCondition::Sturdy {
        5.0
    } else {
        0.0
    };
    let base_eff_dur = f32::from(s.durability) + manip_dur + wn_dur + tp_dur + sturdy_bonus + 10.0;
    let hs_count = u32::from(
        b.heart_and_soul_active
            || (b.heart_and_soul_available && spec.specialist && spec.job_level >= 86),
    );
    let good_bonus = u32::from(probe_cond == CraftCondition::Good);
    let eff_cp = f32::from(s.cp) + 20.0 * (hs_count + good_bonus) as f32;
    let v_budget = eff_cp + ctx.min_cp_per_dur * base_eff_dur;

    let mm_bonus = if b.muscle_memory > 0 {
        ctx.max_std_pot_prog as f32
    } else {
        0.0
    };
    let ssh_uses =
        (u32::from(s.steady_hand_left) + u32::from(s.steady_hand_charges) * 3).min(t_steps);
    let rapid_extra = ((ctx.p_rapid_100 as f32 * ven_mult)
        - (ctx.min_cp_per_dur * 10.0) * ctx.max_prog_per_vcp)
        .max(0.0);

    let ub_step = (t_steps as f32) * (ctx.max_std_pot_prog.max(1) as f32) * ven_mult + mm_bonus;
    let ub_dur =
        (base_eff_dur + eff_cp * ctx.best_dur_per_cp) * ctx.max_raw_prog_per_dur + mm_bonus;
    let ub_vcp = v_budget * ctx.max_prog_per_vcp + ssh_uses as f32 * rapid_extra + mm_bonus;
    let raw_ub_prog = if s.durability == 0 || t_steps == 0 {
        0.0
    } else {
        ub_step.min(ub_dur).min(ub_vcp).max(0.0)
    };
    let ub_prog = if b.final_appraisal > 0 && t_steps == 1 {
        raw_ub_prog.min(prog_rem_u32.saturating_sub(1) as f32)
    } else {
        raw_ub_prog
    };

    let can_finish_ub = prog_rem_u32 == 0 || ub_prog >= prog_rem_u32 as f32;
    let slack_log_ratio = if prog_rem_u32 == 0 {
        (10.0f32).ln_1p() * 0.5
    } else {
        (ub_prog / prog_rem_u32 as f32).ln_1p() * 0.5
    };
    let vcp_needed = if ctx.max_prog_per_vcp > 1e-4 {
        prog_rem_u32 as f32 / ctx.max_prog_per_vcp
    } else {
        0.0
    };
    let vcp_slack = (v_budget - vcp_needed).max(0.0);
    let max_step_prog = (ctx.max_std_pot_prog.max(1) as f32) * ven_mult;
    let est_steps = if prog_rem_u32 == 0 {
        0.0
    } else if can_1step_finish {
        1.0
    } else {
        (prog_rem_u32 as f32 / max_step_prog).ceil().max(1.0)
    };
    // Conservative LB: 1-step finish, or comfortable pure-BasicSynth/CarefulSynth durability+step margin
    let safe_step_prog = (ctx
        .p_basic_100
        .max(ctx.p_careful_100.min(if s.cp >= 7 { u32::MAX } else { 0 }))
        .max(1)) as f32;
    let safe_steps_needed = (prog_rem_u32 as f32 / safe_step_prog).ceil();
    let max_safe_dur_steps =
        ((f32::from(s.durability) + manip_dur + if s.cp >= 88 { 30.0 } else { 0.0 }) / 10.0).ceil();
    let can_finish_lb = prog_rem_u32 == 0
        || can_1step_finish
        || (b.final_appraisal == 0
            && safe_steps_needed <= t_steps as f32
            && safe_steps_needed <= max_safe_dur_steps);

    if can_finish_ub {
        df.push(OFF_V21_G9_FINISH, 1.0);
    }
    if can_finish_lb {
        df.push(OFF_V21_G9_FINISH + 1, 1.0);
    }
    df.push(OFF_V21_G9_FINISH + 2, slack_log_ratio);
    df.push(OFF_V21_G9_FINISH + 3, (est_steps * 0.1).ln_1p());
    df.push(OFF_V21_G9_FINISH + 4, (vcp_slack * 0.005).ln_1p());

    // 10. O(1) White-Orb Quality UB & Byregot Now (G10) [280..286)
    let byregot_now = if ExpertSim::is_legal(&probe, spec, ExpertAction::ByregotsBlessing) {
        ExpertSim::quality_gain(&probe, spec, ExpertAction::ByregotsBlessing)
    } else {
        0
    };
    let (q_ub_white, q_gain_ub) = if spec.max_quality == 0 || s.durability == 0 || t_steps == 0 {
        (s.quality, 0.0f32)
    } else if s.step == 1 && ExpertSim::is_legal(&probe, spec, ExpertAction::TrainedEye) {
        (
            spec.max_quality.max(s.quality),
            spec.max_quality.saturating_sub(s.quality) as f32,
        )
    } else {
        let iq_cur = f32::from(b.inner_quiet);
        let can_byregot = spec.job_level >= 50;
        let gs_cp = if b.great_strides > 0 || spec.job_level < 21 {
            0.0
        } else {
            32.0
        };
        let inno_cp = if b.innovation > 0 || spec.job_level < 26 {
            0.0
        } else {
            18.0
        };
        let byregot_vcp = if can_byregot {
            24.0 + gs_cp + inno_cp + ctx.min_cp_per_dur.min(4.0) * 10.0
        } else {
            0.0
        };
        let (buildup_vcp, run_byregot) = if can_byregot && vcp_slack >= byregot_vcp * 0.6 {
            ((vcp_slack - byregot_vcp).max(0.0), true)
        } else {
            (vcp_slack.max(0.0), false)
        };
        let est_touches = (buildup_vcp / 28.0).min(t_steps.saturating_sub(1) as f32);
        let iq_final = (iq_cur + est_touches * 1.4).min(10.0);
        let iq_avg_mult = 1.0 + 0.1 * (0.5 * (iq_cur + iq_final));
        let buildup_q = buildup_vcp * ctx.q_per_vcp_white * iq_avg_mult;
        let byregot_q = if run_byregot {
            let gs_m = if spec.job_level >= 21 { 2.0f32 } else { 1.0f32 };
            let inno_m = if spec.job_level >= 26 { 1.5f32 } else { 1.0f32 };
            let bq_f = spec.base_quality.max(1) as f32;
            bq_f * (1.0 + 0.2 * iq_final) * (1.0 + 0.1 * iq_final) * gs_m * inno_m
        } else {
            byregot_now as f32
        };
        let good_q_bonus = if probe_cond == CraftCondition::Good {
            let mult = if spec.splendorous_good_bonus {
                0.75
            } else {
                0.5
            };
            (spec.base_quality.max(1) as f32) * mult * (1.0 + 0.1 * iq_cur)
        } else {
            0.0
        };
        let total_gain = (buildup_q + byregot_q + good_q_bonus).max(byregot_now as f32);
        let q_ub = s.quality.saturating_add(total_gain.ceil() as u32);
        (q_ub, total_gain)
    };
    let q_ub_clamped = q_ub_white.min(spec.max_quality);
    let q_ub_ratio = if ctx.q_ref > 1e-3 {
        (q_ub_white as f32 * ctx.inv_q_ref).clamp(0.0, 2.0)
    } else {
        1.0
    };
    df.push(OFF_V21_G10_QUALITY_UB, q_ub_ratio);
    df.push(
        OFF_V21_G10_QUALITY_UB + 1,
        (q_gain_ub * ctx.inv_base_quality * 0.05).ln_1p(),
    );
    if ctx.goal_quality == 0 || q_ub_white >= ctx.goal_quality {
        df.push(OFF_V21_G10_QUALITY_UB + 2, 1.0);
    }
    let hq_ub = if q_ub_clamped == s.quality {
        cur_hq
    } else if spec.max_quality > 0 {
        ff14_hq_prob(q_ub_clamped, spec.max_quality)
    } else {
        0.0
    };
    let util_ub = if q_ub_clamped == s.quality {
        cur_util
    } else if spec.max_quality > 0 {
        unified_quality_utility(
            q_ub_clamped,
            spec.max_quality,
            ctx.quality_tiers,
            ctx.utility_weights,
        )
    } else {
        1.0
    };
    df.push(OFF_V21_G10_QUALITY_UB + 3, hq_ub);
    df.push(OFF_V21_G10_QUALITY_UB + 4, util_ub);
    if byregot_now > 0 {
        df.push(
            OFF_V21_G10_QUALITY_UB + 5,
            (byregot_now as f32 * ctx.inv_base_quality * 0.1).ln_1p(),
        );
    }

    // 11. Afterstate-compatible 10-dim white-orb 1-step core skill gain preview (G11) [286..296)
    let prog_preview = |act: ExpertAction| -> f32 {
        if ExpertSim::is_legal(&probe, spec, act) {
            let g = ExpertSim::progress_gain(&probe, spec, act) as f32 * ctx.inv_base_progress;
            if g > 0.0 { g.ln_1p() * 0.5 } else { 0.0 }
        } else {
            0.0
        }
    };
    let qual_preview = |act: ExpertAction| -> f32 {
        if ExpertSim::is_legal(&probe, spec, act) {
            let g = ExpertSim::quality_gain(&probe, spec, act) as f32 * ctx.inv_base_quality;
            if g > 0.0 { g.ln_1p() * 0.5 } else { 0.0 }
        } else {
            0.0
        }
    };

    df.push(
        OFF_V21_G11_PREVIEWS,
        prog_preview(ExpertAction::BasicSynthesis),
    );
    let careful_or_prudent = prog_preview(ExpertAction::CarefulSynthesis)
        .max(prog_preview(ExpertAction::PrudentSynthesis));
    df.push(OFF_V21_G11_PREVIEWS + 1, careful_or_prudent);
    df.push(
        OFF_V21_G11_PREVIEWS + 2,
        prog_preview(ExpertAction::Groundwork),
    );
    if ExpertSim::is_legal(&probe, spec, ExpertAction::RapidSynthesis) {
        let sr = f32::from(ExpertSim::success_rate(
            &probe,
            ExpertAction::RapidSynthesis,
        )) * 0.01;
        let g = ExpertSim::progress_gain(&probe, spec, ExpertAction::RapidSynthesis) as f32
            * sr
            * ctx.inv_base_progress;
        if g > 0.0 {
            df.push(OFF_V21_G11_PREVIEWS + 3, g.ln_1p() * 0.5);
        }
    }
    df.push(
        OFF_V21_G11_PREVIEWS + 4,
        qual_preview(ExpertAction::BasicTouch),
    );
    df.push(
        OFF_V21_G11_PREVIEWS + 5,
        qual_preview(ExpertAction::PrudentTouch),
    );
    df.push(
        OFF_V21_G11_PREVIEWS + 6,
        qual_preview(ExpertAction::PreparatoryTouch),
    );
    let best_combo_or_fin = qual_preview(ExpertAction::StandardTouch)
        .max(qual_preview(ExpertAction::AdvancedTouch))
        .max(qual_preview(ExpertAction::RefinedTouch))
        .max(qual_preview(ExpertAction::TrainedFinesse));
    df.push(OFF_V21_G11_PREVIEWS + 7, best_combo_or_fin);
    if byregot_now > 0 {
        let denom = qual_rem_u32.max(spec.base_quality.max(1)) as f32;
        df.push(
            OFF_V21_G11_PREVIEWS + 8,
            (byregot_now as f32 / denom).clamp(0.0, 2.0),
        );
    }
    let best_repair = if ExpertSim::is_legal(&probe, spec, ExpertAction::ImmaculateMend) {
        missing_dur_u16
    } else if ExpertSim::is_legal(&probe, spec, ExpertAction::MasterMend) {
        missing_dur_u16.min(30)
    } else {
        0
    };
    if best_repair > 0 {
        df.push(
            OFF_V21_G11_PREVIEWS + 9,
            f32::from(best_repair) / f32::from(spec.max_durability.max(1)),
        );
    }

    df
}

/// Version-dispatched dynamic Afterstate sparse encoder (`V2_0` 367d vs `V2_1` 296d).
#[inline]
pub fn encode_afterstate_dynamic_versioned(
    version: AfterstateFeatureVersion,
    afterstate: &AfterstateV2,
    spec: &ExpertRecipeSpec,
    ctx: &AfterstateStaticContext,
    horizon_rem: Option<u16>,
    max_steps: u16,
) -> DynamicSparseFeatures {
    match version {
        AfterstateFeatureVersion::V2_0 => {
            encode_afterstate_dynamic(afterstate, spec, ctx, horizon_rem)
        }
        AfterstateFeatureVersion::V2_1 => {
            encode_afterstate_dynamic_v21(afterstate, spec, ctx, horizon_rem, max_steps)
        }
    }
}

/// Materialize the full `v2.1` `296`-dim dense feature vector (for sparse vs dense parity tests).
pub fn encode_afterstate_dense_v21(
    afterstate: &AfterstateV2,
    spec: &ExpertRecipeSpec,
    ctx: &AfterstateStaticContext,
    horizon_rem: Option<u16>,
    max_steps: u16,
) -> [f32; AFTERSTATE_FEATURE_DIM_V21] {
    let mut dense = [0.0f32; AFTERSTATE_FEATURE_DIM_V21];
    for e in ctx.static_features.as_slice() {
        dense[usize::from(e.idx)] += e.val;
    }
    let dyn_f = encode_afterstate_dynamic_v21(afterstate, spec, ctx, horizon_rem, max_steps);
    for e in dyn_f.as_slice() {
        dense[usize::from(e.idx)] += e.val;
    }
    dense
}
