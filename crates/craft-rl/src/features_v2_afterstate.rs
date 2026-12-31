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
    OrbTransitionModel, UtilityWeights,
};

use crate::afterstate_v2::{AfterstateV2, NextOrbMode};

/// Total feature dimension of `features_v2_afterstate`.
pub const AFTERSTATE_FEATURE_DIM: usize = 367;

/// Number of static features in `[0..AFTERSTATE_STATIC_DIM)`.
pub const AFTERSTATE_STATIC_DIM: usize = 75;

/// Number of dynamic features in `[AFTERSTATE_STATIC_DIM..AFTERSTATE_FEATURE_DIM)`.
pub const AFTERSTATE_DYNAMIC_DIM: usize = AFTERSTATE_FEATURE_DIM - AFTERSTATE_STATIC_DIM;

/// Maximum sparse non-zero entries emitted for a static context.
pub const MAX_STATIC_NONZEROS: usize = AFTERSTATE_STATIC_DIM;

/// Maximum sparse non-zero entries emitted for a single dynamic Afterstate.
pub const MAX_DYNAMIC_NONZEROS: usize = 64;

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

/// Materialize the full 367-dim dense feature vector (for testing parity with sparse + static
/// pre-accumulation).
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
