#![forbid(unsafe_code)]

//! 256-dimensional compact Pre-state sparse feature encoder (`features_v2`, v2.1) for `v2-mcts`.
//!
//! Designed for column-major Sparse Stem accumulation in inference (`16 * 16 = 256`, strictly
//! 16-lane SIMD aligned) with zero dead/ultra-cold Cartesian bins, root-folded static features
//! (`0` MACs/leaf), and full `features_v1` physics priors restored (`G6` native 11-state next-orb
//! transition, `G9`/`G10` closed-form endgame bounds, `G11` 12d 1-step skill gain previews,
//! `cp_per_rem_work`, `missing_dur`, `missing_cp`):
//!
//! | Group | Name | Range | Dim | Notes |
//! |---:|---|---|---:|---|
//! | 1 | `tent_rem_quality` | `[0..32)` | 32 | `rem_goal_q / bq`: `0..12:1`, `14..26:2`, `30..54:4`, `62..86:8`, `110` |
//! | 2 | `tent_rem_progress` | `[32..54)` | 22 | `rem_p / bp`: `0..6:0.6`, `7.2..12:1.2`, `14.4..21.6:2.4`, `30, 44` |
//! | 3 | `tent_durability` | `[54..70)` | 16 | `dur`: `5..80` step 5 (clamps `<=5` to knot 0; drops dead `0` bin) |
//! | 4 | `tent_cp` | `[70..95)` | 25 | `cp`: `0..100:10`, `125..275:25`, `325..525:50`, `640, 800` |
//! | 5 | `tent_material_miracle` | `[95..101)` | 6 | `mm_left` in `1..=45` (active only when `mm_left > 0`) |
//! | 6 | `unlock_levels_17` | `[101..118)` | 17 | 17 key FF14 Lv7..100 milestones (skips Lv65 if `!manipulation_unlocked`), root-static |
//! | 7 | `orb_current_11` | `[118..129)` | 11 | Native 11-state current orb one-hot (`Sturdy=5`, `Robust=10`) |
//! | 8 | `orb_next_11` | `[129..140)` | 11 | Native 11-state next-step conditional orb transition (`GoodOmen`/`Excellent`/`Robust`/`MM`) |
//! | 9 | `orb_static_10` | `[140..150)` | 10 | Native stationary orb distribution dropping dead `Poor` (`Sturdy=4`, `Robust=9`), root-static |
//! | 10 | `gs_and_inno_14` | `[150..164)` | 14 | `GS(0..=5)` (6) + `Inno(0..=6)` (7) + `gs>0 && inno>0` (1) |
//! | 11 | `buffs_and_combo_17` | `[164..181)` | 17 | `IQ(3) + 6 timed buffs(active+log, 12) + Combo(2)` (no cold Primed tail slots) |
//! | 12 | `charges_and_flags_19` | `[181..200)` | 19 | `charges(4) + 3 static flags (incl. 1.75x Good) + 12 dynamic flags` |
//! | 13 | `endgame_g9_finish` | `[200..206)` | 6 | O(1) closed-form progress finish oracle (parity with `features_v1` G9) |
//! | 14 | `endgame_g10_qub` | `[206..212)` | 6 | O(1) closed-form white-orb quality UB (parity with `features_v1` G10) |
//! | 15 | `skill_preview_g11` | `[212..224)` | 12 | 1-step core skill gain preview (parity with `features_v1` G11) |
//! | 16 | `dense_context_25` | `[224..249)` | 25 | 6 static logs + 19 dynamic ratios/tiers/logs (incl. `missing_dur`/`missing_cp`/`cp_per_rem_work`) |
//! | 17 | `conditioning` | `[249..256)` | 7 | `[w_hq, w_1, w_2, w_3, u, horizon_active, is_multi_tier]` |

use std::sync::OnceLock;

use craft_sim::{
    CraftCondition, ExpertAction, ExpertCombo, ExpertRecipeSpec, ExpertSim, ExpertState,
    UtilityWeights, ff14_hq_prob, unified_quality_utility,
};

use crate::features_v1::CraftStateExtView;
use crate::icxv::{FeatureGroupEntry, FeatureSchema};

/// Total `features_v2` dimension (`17 * 16 = 272`, strictly 16-lane SIMD aligned).
pub const ICXV_FEATURE_DIM_V2: usize = 272;

/// Native 11-state condition count (`Sturdy` and `Robust` separated).
pub const RL_NUM_CONDITIONS_V2: usize = 11;

/// Stationary orb feature count (`10`, omitting dead `Poor`).
pub const RL_NUM_STATIC_ORB_V2: usize = 10;

/// Stack capacity for [`SparseFeatureVecV2`] (comfortably exceeds max possible nonzeros <= 136).
pub const SPARSE_V2_MAX_ENTRIES: usize = 168;

/// Group offsets & dimensions for compact 272-dim `features_v2` (256d base + 16d MultiTier Tents).
pub const V2_OFF_TENT_REM_QUALITY: usize = 0;
pub const V2_DIM_TENT_REM_QUALITY: usize = 32;
pub const V2_OFF_TENT_REM_PROGRESS: usize = 32;
pub const V2_DIM_TENT_REM_PROGRESS: usize = 22;
pub const V2_OFF_TENT_DURABILITY: usize = 54;
pub const V2_DIM_TENT_DURABILITY: usize = 16;
pub const V2_OFF_TENT_CP: usize = 70;
pub const V2_DIM_TENT_CP: usize = 25;
pub const V2_OFF_TENT_MM: usize = 95;
pub const V2_DIM_TENT_MM: usize = 6;
pub const V2_OFF_UNLOCK_LEVELS: usize = 101;
pub const V2_DIM_UNLOCK_LEVELS: usize = 17;
pub const V2_OFF_ORB_CURRENT: usize = 118;
pub const V2_DIM_ORB_CURRENT: usize = 11;
pub const V2_OFF_ORB_NEXT: usize = 129;
pub const V2_DIM_ORB_NEXT: usize = 11;
pub const V2_OFF_ORB_STATIC: usize = 140;
pub const V2_DIM_ORB_STATIC: usize = 10;
pub const V2_OFF_GS_AND_INNO: usize = 150;
pub const V2_DIM_GS_AND_INNO: usize = 14;
pub const V2_OFF_BUFFS_COMBO: usize = 164;
pub const V2_DIM_BUFFS_COMBO: usize = 17;
pub const V2_OFF_CHARGES_FLAGS: usize = 181;
pub const V2_DIM_CHARGES_FLAGS: usize = 19;
pub const V2_OFF_ENDGAME_G9: usize = 200;
pub const V2_DIM_ENDGAME_G9: usize = 6;
pub const V2_OFF_ENDGAME_G10: usize = 206;
pub const V2_DIM_ENDGAME_G10: usize = 6;
pub const V2_OFF_SKILL_PREVIEW_G11: usize = 212;
pub const V2_DIM_SKILL_PREVIEW_G11: usize = 12;
pub const V2_OFF_DENSE_CONTEXT: usize = 224;
pub const V2_DIM_DENSE_CONTEXT: usize = 25;
pub const V2_OFF_CONDITIONING: usize = 249;
pub const V2_DIM_CONDITIONING: usize = 7;
pub const V2_OFF_TENT_REM_Q_T1: usize = 256;
pub const V2_DIM_TENT_REM_Q_T1: usize = 8;
pub const V2_OFF_TENT_REM_Q_T2: usize = 264;
pub const V2_DIM_TENT_REM_Q_T2: usize = 8;

const _: () = assert!(V2_OFF_TENT_REM_Q_T2 + V2_DIM_TENT_REM_Q_T2 == ICXV_FEATURE_DIM_V2);
const _: () = assert!(ICXV_FEATURE_DIM_V2.is_multiple_of(16));

/// Index of `splendorous_good_bonus` (`1.75x` Good bonus flag) in `features_v2`.
pub const V2_IDX_SPLENDOROUS_GOOD_BONUS: usize = V2_OFF_CHARGES_FLAGS + 6;

/// Index of Lv65 (`Manipulation`) inside [`UNLOCK_LEVEL_MILESTONES_V2`].
pub const UNLOCK_MANIPULATION_INDEX_V2: usize = 7;

/// 17 key FF14 Lv7..Lv100 strategic crafter skill/trait milestones.
///
/// Covers every macro strategy shift (incl. Lv65 Manipulation individually gated by
/// `spec.manipulation_unlocked`, plus Lv90/92/96/98/100 Dawntrail milestones).
pub const UNLOCK_LEVEL_MILESTONES_V2: [u8; V2_DIM_UNLOCK_LEVELS] = [
    7, 15, 26, 47, 50, 54, 62, 65, 71, 72, 78, 80, 90, 92, 96, 98, 100,
];

const _: () = assert!(UNLOCK_LEVEL_MILESTONES_V2[UNLOCK_MANIPULATION_INDEX_V2] == 65);

/// Non-uniform tent knots for `remaining_quality / base_quality` (32 knots, `0..110`):
/// `0..12` step 1 (13), `14..26` step 2 (7), `30..54` step 4 (7), `62..86` step 8 (4), `110` (1).
pub const TENT_REM_QUALITY_KNOTS: [f32; V2_DIM_TENT_REM_QUALITY] = [
    0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 14.0, 16.0, 18.0, 20.0,
    22.0, 24.0, 26.0, 30.0, 34.0, 38.0, 42.0, 46.0, 50.0, 54.0, 62.0, 70.0, 78.0, 86.0, 110.0,
];

/// Non-uniform tent knots for `remaining_progress / base_progress` (22 knots, `0..44`):
/// `0..6` step 0.6 (11), `7.2..12` step 1.2 (5), `14.4..21.6` step 2.4 (4), `30, 44` (2).
pub const TENT_REM_PROGRESS_KNOTS: [f32; V2_DIM_TENT_REM_PROGRESS] = [
    0.0, 0.6, 1.2, 1.8, 2.4, 3.0, 3.6, 4.2, 4.8, 5.4, 6.0, 7.2, 8.4, 9.6, 10.8, 12.0, 14.4, 16.8,
    19.2, 21.6, 30.0, 44.0,
];

/// Uniform tent knots for `durability`: `5..80` step 5 (16 knots; clamps `<=5` to knot 0).
pub const TENT_DURABILITY_KNOTS: [f32; V2_DIM_TENT_DURABILITY] = [
    5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0, 55.0, 60.0, 65.0, 70.0, 75.0, 80.0,
];

/// Non-uniform tent knots for `cp` (25 knots, `0..800`):
/// `0..100` step 10 (11), `125..275` step 25 (7), `325..525` step 50 (5), `640, 800` (2).
pub const TENT_CP_KNOTS: [f32; V2_DIM_TENT_CP] = [
    0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0, 125.0, 150.0, 175.0, 200.0,
    225.0, 250.0, 275.0, 325.0, 375.0, 425.0, 475.0, 525.0, 640.0, 800.0,
];

/// Compact tent knots for active `MaterialMiracle` remaining seconds (`1..=45`, 6 knots).
pub const TENT_MATERIAL_MIRACLE_KNOTS: [f32; V2_DIM_TENT_MM] = [1.0, 6.0, 12.0, 20.0, 32.0, 45.0];

/// Non-uniform tent knots for MultiTier `remaining_quality_to_tier_k / base_quality` (8 knots,
/// matching `features_v2_afterstate` v2.1 `V21_REM_Q_TIER_KNOTS`).
pub const TENT_REM_Q_TIER_KNOTS: [f32; V2_DIM_TENT_REM_Q_T1] =
    [0.0, 3.0, 8.0, 16.0, 28.0, 48.0, 80.0, 130.0];

/// Canonical default `feature_mask_lo` for the 19-group 272-dim `features_v2` schema (bits `0..19` = `0x7_FFFF`).
pub const ICXV_V2_DEFAULT_FEATURE_MASK_LO: u64 = 0x7_FFFF;

/// Canonical 19-group 272-dim `FeatureSchema` for `features_v2`.
pub fn canonical_feature_schema_v2() -> FeatureSchema {
    FeatureSchema {
        schema_ver: 2,
        entries: vec![
            FeatureGroupEntry {
                group_id: 1,
                offset: V2_OFF_TENT_REM_QUALITY as u16,
                dim: V2_DIM_TENT_REM_QUALITY as u16,
                flags: 1,
            },
            FeatureGroupEntry {
                group_id: 2,
                offset: V2_OFF_TENT_REM_PROGRESS as u16,
                dim: V2_DIM_TENT_REM_PROGRESS as u16,
                flags: 1,
            },
            FeatureGroupEntry {
                group_id: 3,
                offset: V2_OFF_TENT_DURABILITY as u16,
                dim: V2_DIM_TENT_DURABILITY as u16,
                flags: 1,
            },
            FeatureGroupEntry {
                group_id: 4,
                offset: V2_OFF_TENT_CP as u16,
                dim: V2_DIM_TENT_CP as u16,
                flags: 1,
            },
            FeatureGroupEntry {
                group_id: 5,
                offset: V2_OFF_TENT_MM as u16,
                dim: V2_DIM_TENT_MM as u16,
                flags: 1,
            },
            FeatureGroupEntry {
                group_id: 6,
                offset: V2_OFF_UNLOCK_LEVELS as u16,
                dim: V2_DIM_UNLOCK_LEVELS as u16,
                flags: 1,
            },
            FeatureGroupEntry {
                group_id: 7,
                offset: V2_OFF_ORB_CURRENT as u16,
                dim: V2_DIM_ORB_CURRENT as u16,
                flags: 1,
            },
            FeatureGroupEntry {
                group_id: 8,
                offset: V2_OFF_ORB_NEXT as u16,
                dim: V2_DIM_ORB_NEXT as u16,
                flags: 1,
            },
            FeatureGroupEntry {
                group_id: 9,
                offset: V2_OFF_ORB_STATIC as u16,
                dim: V2_DIM_ORB_STATIC as u16,
                flags: 1,
            },
            FeatureGroupEntry {
                group_id: 10,
                offset: V2_OFF_GS_AND_INNO as u16,
                dim: V2_DIM_GS_AND_INNO as u16,
                flags: 1,
            },
            FeatureGroupEntry {
                group_id: 11,
                offset: V2_OFF_BUFFS_COMBO as u16,
                dim: V2_DIM_BUFFS_COMBO as u16,
                flags: 1,
            },
            FeatureGroupEntry {
                group_id: 12,
                offset: V2_OFF_CHARGES_FLAGS as u16,
                dim: V2_DIM_CHARGES_FLAGS as u16,
                flags: 1,
            },
            FeatureGroupEntry {
                group_id: 13,
                offset: V2_OFF_ENDGAME_G9 as u16,
                dim: V2_DIM_ENDGAME_G9 as u16,
                flags: 1,
            },
            FeatureGroupEntry {
                group_id: 14,
                offset: V2_OFF_ENDGAME_G10 as u16,
                dim: V2_DIM_ENDGAME_G10 as u16,
                flags: 1,
            },
            FeatureGroupEntry {
                group_id: 15,
                offset: V2_OFF_SKILL_PREVIEW_G11 as u16,
                dim: V2_DIM_SKILL_PREVIEW_G11 as u16,
                flags: 1,
            },
            FeatureGroupEntry {
                group_id: 16,
                offset: V2_OFF_DENSE_CONTEXT as u16,
                dim: V2_DIM_DENSE_CONTEXT as u16,
                flags: 1,
            },
            FeatureGroupEntry {
                group_id: 17,
                offset: V2_OFF_CONDITIONING as u16,
                dim: V2_DIM_CONDITIONING as u16,
                flags: 1,
            },
            FeatureGroupEntry {
                group_id: 18,
                offset: V2_OFF_TENT_REM_Q_T1 as u16,
                dim: V2_DIM_TENT_REM_Q_T1 as u16,
                flags: 1,
            },
            FeatureGroupEntry {
                group_id: 19,
                offset: V2_OFF_TENT_REM_Q_T2 as u16,
                dim: V2_DIM_TENT_REM_Q_T2 as u16,
                flags: 1,
            },
        ],
    }
}

/// Native 11-state condition index (`0..11`), keeping `Sturdy` (5) and `Robust` (10) completely separate.
#[inline]
pub const fn condition_index_v2(cond: CraftCondition) -> usize {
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

/// Compact 10-state stationary orb index omitting dead `Poor` (`Sturdy=4`, `Robust=9`).
#[inline]
pub const fn orb_static_index_v2(cond: CraftCondition) -> Option<usize> {
    match cond {
        CraftCondition::Normal => Some(0),
        CraftCondition::Good => Some(1),
        CraftCondition::Excellent => Some(2),
        CraftCondition::Poor => None,
        CraftCondition::Centered => Some(3),
        CraftCondition::Sturdy => Some(4),
        CraftCondition::Pliant => Some(5),
        CraftCondition::Malleable => Some(6),
        CraftCondition::Primed => Some(7),
        CraftCondition::GoodOmen => Some(8),
        CraftCondition::Robust => Some(9),
    }
}

/// Native 11-state stationary orb probability vector (`Sturdy` at 5 and `Robust` at 10 separated).
#[inline]
pub fn encode_condition_probs_v2(spec: &ExpertRecipeSpec) -> [f32; RL_NUM_CONDITIONS_V2] {
    let mut probs = [0.0f32; RL_NUM_CONDITIONS_V2];
    let mut stat_buf = [(CraftCondition::Normal, 0.0f32); 11];
    let stat_len = spec.conditions.write_stationary_distribution(&mut stat_buf);
    let mut sum = 0.0f32;
    for &(cond, w) in &stat_buf[..stat_len] {
        let clamped = w.max(0.0);
        probs[condition_index_v2(cond)] += clamped;
        sum += clamped;
    }
    if sum > 1e-6 {
        let inv = 1.0 / sum;
        for p in &mut probs {
            *p *= inv;
        }
    } else {
        probs[condition_index_v2(CraftCondition::Normal)] = 1.0;
    }
    probs
}

/// Compact 10-state stationary orb probability vector omitting dead `Poor` (`Sturdy=4`, `Robust=9`).
#[inline]
pub fn encode_static_orb_probs_v2(spec: &ExpertRecipeSpec) -> [f32; RL_NUM_STATIC_ORB_V2] {
    let p11 = encode_condition_probs_v2(spec);
    let mut out = [0.0f32; RL_NUM_STATIC_ORB_V2];
    for cond in CraftCondition::ALL {
        if let Some(slot) = orb_static_index_v2(cond) {
            out[slot] = p11[condition_index_v2(cond)];
        }
    }
    let sum: f32 = out.iter().sum();
    if sum > 1e-6 {
        let inv = 1.0 / sum;
        for p in &mut out {
            *p *= inv;
        }
    } else {
        out[0] = 1.0;
    }
    out
}

/// Native 11-state next-step conditional orb transition distribution (`GoodOmen`/`Excellent`/`Robust`/`MaterialMiracle`).
#[inline]
pub fn compute_normalized_next_dist_v2(
    spec: &ExpertRecipeSpec,
    cond: CraftCondition,
    miracle_active: bool,
) -> [f32; RL_NUM_CONDITIONS_V2] {
    let mut out = [0.0f32; RL_NUM_CONDITIONS_V2];
    let mut next_buf = [(CraftCondition::Normal, 0.0f32); 11];
    let next_len =
        spec.conditions
            .write_next_distribution_with_miracle(cond, miracle_active, &mut next_buf);
    let mut next_sum = 0.0f32;
    for &(c, prob) in &next_buf[..next_len] {
        let clamped = prob.max(0.0);
        out[condition_index_v2(c)] += clamped;
        next_sum += clamped;
    }
    if next_sum > 1e-6 {
        let inv = 1.0 / next_sum;
        for slot in &mut out {
            *slot *= inv;
        }
    } else {
        out[condition_index_v2(CraftCondition::Normal)] = 1.0;
    }
    out
}

/// Zero-heap-allocation sparse `(index, weight)` representation of a `features_v2` vector.
#[derive(Debug, Clone, Copy)]
pub struct SparseFeatureVecV2 {
    pub indices: [u16; SPARSE_V2_MAX_ENTRIES],
    pub weights: [f32; SPARSE_V2_MAX_ENTRIES],
    pub len: usize,
}

impl Default for SparseFeatureVecV2 {
    fn default() -> Self {
        Self::new()
    }
}

impl SparseFeatureVecV2 {
    #[inline]
    pub const fn new() -> Self {
        Self {
            indices: [0; SPARSE_V2_MAX_ENTRIES],
            weights: [0.0; SPARSE_V2_MAX_ENTRIES],
            len: 0,
        }
    }

    #[inline]
    pub fn push(&mut self, idx: usize, weight: f32) {
        if weight != 0.0 && weight.is_finite() {
            debug_assert!(idx < ICXV_FEATURE_DIM_V2);
            debug_assert!(self.len < SPARSE_V2_MAX_ENTRIES);
            if self.len < SPARSE_V2_MAX_ENTRIES {
                self.indices[self.len] = idx as u16;
                self.weights[self.len] = weight;
                self.len += 1;
            }
        }
    }

    #[inline]
    pub fn indices(&self) -> &[u16] {
        &self.indices[..self.len]
    }

    #[inline]
    pub fn weights(&self) -> &[f32] {
        &self.weights[..self.len]
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Scatter sparse entries into a dense 256-dim `[f32; ICXV_FEATURE_DIM_V2]` vector.
    pub fn to_dense(&self) -> [f32; ICXV_FEATURE_DIM_V2] {
        let mut out = [0.0f32; ICXV_FEATURE_DIM_V2];
        for k in 0..self.len {
            out[usize::from(self.indices[k])] += self.weights[k];
        }
        out
    }

    /// Build a sparse feature list from a dense 256-dim slice by extracting all nonzero entries.
    pub fn from_dense(dense: &[f32]) -> Self {
        let mut out = Self::new();
        let n = dense.len().min(ICXV_FEATURE_DIM_V2);
        for (i, &w) in dense.iter().enumerate().take(n) {
            out.push(i, w);
        }
        out
    }
}

/// Evaluate non-uniform piecewise-linear tent basis on a strictly ascending knot grid.
///
/// Always activates 1 or 2 adjacent entries whose weights are non-negative and sum strictly to `1.0`.
#[inline]
pub fn push_tent_basis(out: &mut SparseFeatureVecV2, offset: usize, knots: &[f32], raw_val: f32) {
    debug_assert!(knots.len() >= 2);
    let x = if raw_val.is_finite() { raw_val } else { 0.0 };
    if x <= knots[0] {
        out.push(offset, 1.0);
        return;
    }
    let last = knots.len() - 1;
    if x >= knots[last] {
        out.push(offset + last, 1.0);
        return;
    }
    // Binary search for the unique interval `knots[lo] <= x < knots[lo + 1]`.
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
    let k0 = knots[lo];
    let k1 = knots[lo + 1];
    let t = ((x - k0) / (k1 - k0)).clamp(0.0, 1.0);
    let w0 = 1.0 - t;
    if w0 > 0.0 {
        out.push(offset + lo, w0);
    }
    if t > 0.0 {
        out.push(offset + lo + 1, t);
    }
}

struct Log1pIntLutsV2 {
    scale3: [f32; 16],
    scale4: [f32; 16],
    scale5: [f32; 16],
    scale8: [f32; 16],
    scale10: [f32; 32],
    scale20: [f32; 129],
    scale40: [f32; 121],
}

static LOG1P_INT_LUTS_V2: OnceLock<Log1pIntLutsV2> = OnceLock::new();

#[inline(always)]
fn log1p_int_luts_v2() -> &'static Log1pIntLutsV2 {
    LOG1P_INT_LUTS_V2.get_or_init(|| Log1pIntLutsV2 {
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
fn preview_prog_inv_v2(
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
fn preview_qual_inv_v2(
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

/// Maximum bounded steps for the O(1) lightweight greedy finish check (strictly no DFS).
const LIGHTWEIGHT_GREEDY_MAX_STEPS: u8 = 12;

/// Precomputed per-recipe pure-progress and white-orb quality analytic parameters
/// (exact parity with `features_v1` Group 9 & Group 10 closed-form endgame features).
#[derive(Debug, Clone, Copy)]
struct FastAnalyticParamsV2 {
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
    best_q_pot_per_vcp: f32,
}

impl FastAnalyticParamsV2 {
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

        let inno_mult = if lv >= 26 { 1.5f32 } else { 1.0f32 };
        let inno_amort = if lv >= 26 { 4.5f32 } else { 0.0f32 };
        let mut best_q_pot_per_vcp = 0.0f32;
        let touch_candidates: [(u8, f32, f32, f32); 6] = [
            (5, 1.00, 18.0, 10.0),
            (18, 1.25, 18.0, 10.0),
            (66, 1.00, 25.0, 5.0),
            (68, 1.50, 18.0, 10.0),
            (71, 2.00, 40.0, 20.0),
            (90, 1.00, 32.0, 0.0),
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

/// Root-precomputed context for ultra-fast compact 256-dim `features_v2` sparse & dense encoding.
///
/// Precomputes all root-static features (`unlock_levels_17`, `orb_static_10`, 3 static flags,
/// 6 static recipe logs, and conditioning weights `[w_hq, w_1, w_2, w_3, u, is_multi_tier]`) into
/// `static_sparse` so tree search can fold them into the Stem bias once per root (`0` MACs/leaf),
/// plus exact 11-state next-step conditional orb transition tables (`next_dist_by_cond` / `next_dist_miracle`).
#[derive(Debug, Clone)]
pub struct StaticFeatureContextV2 {
    static_sparse: SparseFeatureVecV2,
    root_template: [f32; ICXV_FEATURE_DIM_V2],
    spec: ExpertRecipeSpec,
    quality_tiers: [u32; 3],
    weights: UtilityWeights,
    goal_q: u32,
    is_multi_tier: bool,
    q_ref: f32,
    inv_max_p: f32,
    inv_bp: f32,
    inv_bq: f32,
    inv_tier_q: [f32; 3],
    inv_q_ref: f32,
    inv_max_dur: f32,
    inv_max_cp: f32,
    next_dist_miracle: [f32; RL_NUM_CONDITIONS_V2],
    next_dist_by_cond: [[f32; RL_NUM_CONDITIONS_V2]; 11],
    params: FastAnalyticParamsV2,
}

impl StaticFeatureContextV2 {
    pub fn new(
        spec: &ExpertRecipeSpec,
        quality_tiers: [u32; 3],
        weights: UtilityWeights,
        speed_pref_u: f32,
        horizon_active: bool,
    ) -> Self {
        let params = FastAnalyticParamsV2::from_spec(spec);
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

        let mut static_sparse = SparseFeatureVecV2::new();

        // Group 6 [101..118): 17-milestone UnlockLevels thermometer (skips Lv65 when !manipulation_unlocked)
        for (k, &milestone) in UNLOCK_LEVEL_MILESTONES_V2.iter().enumerate() {
            let unlocked = if k == UNLOCK_MANIPULATION_INDEX_V2 {
                spec.job_level >= milestone && spec.manipulation_unlocked
            } else {
                spec.job_level >= milestone
            };
            if unlocked {
                static_sparse.push(V2_OFF_UNLOCK_LEVELS + k, 1.0);
            }
        }

        // Group 9 [140..150): Native 10-state stationary orb distribution (Poor omitted; Sturdy=4, Robust=9)
        let orb_static = encode_static_orb_probs_v2(spec);
        for (k, &prob) in orb_static.iter().enumerate() {
            if prob > 0.0 {
                static_sparse.push(V2_OFF_ORB_STATIC + k, prob);
            }
        }

        // Group 12 static flags [185..188): specialist, is_expert, splendorous_good_bonus (1.75x)
        let flag_base = V2_OFF_CHARGES_FLAGS + 4;
        if spec.specialist {
            static_sparse.push(flag_base, 1.0);
        }
        if spec.is_expert {
            static_sparse.push(flag_base + 1, 1.0);
        }
        if spec.splendorous_good_bonus {
            static_sparse.push(flag_base + 2, 1.0);
        }

        // Group 16 static recipe logs [224..230)
        static_sparse.push(
            V2_OFF_DENSE_CONTEXT,
            log1p_scale(spec.max_progress as f32 / params.bp, 10.0),
        );
        static_sparse.push(
            V2_OFF_DENSE_CONTEXT + 1,
            log1p_scale(q_ref_u32 as f32 / params.bq, 20.0),
        );
        static_sparse.push(
            V2_OFF_DENSE_CONTEXT + 2,
            log1p_scale(f32::from(spec.job_level), 100.0),
        );
        static_sparse.push(
            V2_OFF_DENSE_CONTEXT + 3,
            log1p_scale(f32::from(spec.recipe_level), 700.0),
        );
        static_sparse.push(V2_OFF_DENSE_CONTEXT + 4, log1p_scale(max_dur_f, 40.0));
        static_sparse.push(V2_OFF_DENSE_CONTEXT + 5, log1p_scale(max_cp_f, 400.0));

        // Group 17 static conditioning weights [249..254) + is_multi_tier [255]
        static_sparse.push(V2_OFF_CONDITIONING, clean_weights.w_hq);
        static_sparse.push(V2_OFF_CONDITIONING + 1, clean_weights.w_tiers[0]);
        static_sparse.push(V2_OFF_CONDITIONING + 2, clean_weights.w_tiers[1]);
        static_sparse.push(V2_OFF_CONDITIONING + 3, clean_weights.w_tiers[2]);
        static_sparse.push(V2_OFF_CONDITIONING + 4, u);
        if is_multi_tier {
            static_sparse.push(V2_OFF_CONDITIONING + 6, 1.0);
        }

        let mut root_template = static_sparse.to_dense();
        if horizon_active {
            root_template[V2_OFF_CONDITIONING + 5] = 1.0;
        }

        let next_dist_miracle = compute_normalized_next_dist_v2(spec, CraftCondition::Normal, true);
        let mut next_dist_by_cond = [[0.0f32; RL_NUM_CONDITIONS_V2]; 11];
        for cond in CraftCondition::ALL {
            next_dist_by_cond[cond as usize] = compute_normalized_next_dist_v2(spec, cond, false);
        }

        let q_ref = q_ref_u32 as f32;
        Self {
            static_sparse,
            root_template,
            spec: spec.clone(),
            quality_tiers,
            weights: clean_weights,
            goal_q,
            is_multi_tier,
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
            params,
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

    /// Root-static sparse entries (folded once into Stem bias at search root).
    #[inline]
    pub fn static_sparse(&self) -> &SparseFeatureVecV2 {
        &self.static_sparse
    }

    /// Dense template containing all root-static features (plus conditioning slice `[249..256)`).
    #[inline]
    pub fn root_template(&self) -> &[f32; ICXV_FEATURE_DIM_V2] {
        &self.root_template
    }

    /// Encode ONLY the dynamic nonzero `(idx, weight)` entries (strictly disjoint from [`Self::static_sparse`]).
    ///
    /// Used in hot tree-search leaf evaluation paired with root-folded Stem bias.
    pub fn encode_dynamic_sparse(&self, view: CraftStateExtView<'_>) -> SparseFeatureVecV2 {
        let mut out = SparseFeatureVecV2::new();
        self.write_dynamic_entries(view, &mut out);
        out
    }

    /// Encode ALL nonzero `(idx, weight)` entries (static + dynamic, no duplicate indices).
    pub fn encode_sparse(&self, view: CraftStateExtView<'_>) -> SparseFeatureVecV2 {
        let mut out = self.static_sparse;
        self.write_dynamic_entries(view, &mut out);
        out
    }

    /// Encode into a dense 256-dim `[f32; ICXV_FEATURE_DIM_V2]` vector (exact parity with `encode_sparse(view).to_dense()`).
    #[inline]
    pub fn encode_dense(&self, view: CraftStateExtView<'_>) -> [f32; ICXV_FEATURE_DIM_V2] {
        self.encode_sparse(view).to_dense()
    }

    /// Directly encode `(&ExpertState, max_steps_remaining)` into dynamic sparse entries.
    #[inline]
    pub fn encode_state_dynamic_sparse(
        &self,
        state: &ExpertState,
        max_steps_remaining: Option<u16>,
    ) -> SparseFeatureVecV2 {
        let view = CraftStateExtView::from_state_and_spec(state, &self.spec)
            .with_horizon(max_steps_remaining);
        self.encode_dynamic_sparse(view)
    }

    /// Directly encode `(&ExpertState, max_steps_remaining)` into full sparse entries.
    #[inline]
    pub fn encode_state_sparse(
        &self,
        state: &ExpertState,
        max_steps_remaining: Option<u16>,
    ) -> SparseFeatureVecV2 {
        let view = CraftStateExtView::from_state_and_spec(state, &self.spec)
            .with_horizon(max_steps_remaining);
        self.encode_sparse(view)
    }

    /// Directly encode `(&ExpertState, max_steps_remaining)` into dense 256-dim vector.
    #[inline]
    pub fn encode_state_dense(
        &self,
        state: &ExpertState,
        max_steps_remaining: Option<u16>,
    ) -> [f32; ICXV_FEATURE_DIM_V2] {
        self.encode_state_sparse(state, max_steps_remaining)
            .to_dense()
    }

    fn write_dynamic_entries(&self, view: CraftStateExtView<'_>, out: &mut SparseFeatureVecV2) {
        let state = view.state;
        let spec = &self.spec;
        let p = &self.params;
        let tiers = self.quality_tiers;
        let weights = self.weights;
        let luts = log1p_int_luts_v2();

        // ---- Group 1 [0..32): Non-uniform tent basis for remaining_quality / base_quality ----
        let rem_goal_q = self.goal_q.saturating_sub(state.quality);
        push_tent_basis(
            out,
            V2_OFF_TENT_REM_QUALITY,
            &TENT_REM_QUALITY_KNOTS,
            rem_goal_q as f32 * self.inv_bq,
        );

        // ---- Group 2 [32..54): Non-uniform tent basis for remaining_progress / base_progress ----
        let rem_p = spec.max_progress.saturating_sub(state.progress);
        push_tent_basis(
            out,
            V2_OFF_TENT_REM_PROGRESS,
            &TENT_REM_PROGRESS_KNOTS,
            rem_p as f32 * self.inv_bp,
        );

        // ---- Group 3 [54..70): Tent basis for durability (5..80 step 5) ----
        push_tent_basis(
            out,
            V2_OFF_TENT_DURABILITY,
            &TENT_DURABILITY_KNOTS,
            f32::from(state.durability),
        );

        // ---- Group 4 [70..95): Non-uniform tent basis for CP ----
        push_tent_basis(out, V2_OFF_TENT_CP, &TENT_CP_KNOTS, f32::from(state.cp));

        // ---- Group 5 [95..101): Compact tent basis for MaterialMiracle remaining (when active) ----
        if view.material_miracle_left > 0 {
            push_tent_basis(
                out,
                V2_OFF_TENT_MM,
                &TENT_MATERIAL_MIRACLE_KNOTS,
                f32::from(view.material_miracle_left),
            );
        }

        // ---- Group 7 [118..129): Native 11-state current orb one-hot ----
        out.push(
            V2_OFF_ORB_CURRENT + condition_index_v2(state.condition),
            1.0,
        );

        // ---- Group 8 [129..140): Native 11-state next-step exact conditional orb transition ----
        let next_dist = if view.material_miracle_left > 0 {
            &self.next_dist_miracle
        } else {
            &self.next_dist_by_cond[state.condition as usize]
        };
        for (k, &prob) in next_dist.iter().enumerate() {
            if prob > 0.0 {
                out.push(V2_OFF_ORB_NEXT + k, prob);
            }
        }

        // ---- Group 10 [150..164): Factored GS(6) + Inno(7) + both_active(1) ----
        let b = &state.buffs;
        let gs = usize::from(b.great_strides.min(5));
        let inno = usize::from(b.innovation.min(6));
        out.push(V2_OFF_GS_AND_INNO + gs, 1.0);
        out.push(V2_OFF_GS_AND_INNO + 6 + inno, 1.0);
        if b.great_strides > 0 && b.innovation > 0 {
            out.push(V2_OFF_GS_AND_INNO + 13, 1.0);
        }

        // ---- Group 11 [164..181): Compact buffs (IQ + 6 active/log timed buffs + combo) ----
        let bc = V2_OFF_BUFFS_COMBO;
        if b.inner_quiet > 0 {
            out.push(bc, f32::from(b.inner_quiet) * 0.1);
            out.push(bc + 1, 1.0);
        }
        if b.inner_quiet >= 10 {
            out.push(bc + 2, 1.0);
        }
        if b.muscle_memory > 0 {
            out.push(bc + 3, 1.0);
            out.push(bc + 4, log1p_u8_lut(b.muscle_memory, &luts.scale5, 5.0));
        }
        if b.veneration > 0 {
            out.push(bc + 5, 1.0);
            out.push(bc + 6, log1p_u8_lut(b.veneration, &luts.scale4, 4.0));
        }
        if b.waste_not > 0 {
            out.push(bc + 7, 1.0);
            out.push(bc + 8, log1p_u8_lut(b.waste_not, &luts.scale8, 8.0));
        }
        if b.manipulation > 0 {
            out.push(bc + 9, 1.0);
            out.push(bc + 10, log1p_u8_lut(b.manipulation, &luts.scale8, 8.0));
        }
        if view.final_appraisal > 0 {
            out.push(bc + 11, 1.0);
            out.push(
                bc + 12,
                log1p_u8_lut(view.final_appraisal, &luts.scale5, 5.0),
            );
        }
        if state.steady_hand_left > 0 {
            out.push(bc + 13, 1.0);
            out.push(
                bc + 14,
                log1p_u8_lut(state.steady_hand_left, &luts.scale3, 3.0),
            );
        }
        match b.combo {
            ExpertCombo::BasicTouch => out.push(bc + 15, 1.0),
            ExpertCombo::StandardTouch => out.push(bc + 16, 1.0),
            ExpertCombo::None => {}
        }

        // ---- Group 12 [181..200): Charges(4) + [static flags 185..188] + Dynamic flags(12) ----
        let cf = V2_OFF_CHARGES_FLAGS;
        if b.careful_observation_charges > 0 {
            out.push(
                cf,
                log1p_u8_lut(b.careful_observation_charges, &luts.scale3, 3.0),
            );
        }
        if state.steady_hand_charges > 0 {
            out.push(
                cf + 1,
                log1p_u8_lut(state.steady_hand_charges, &luts.scale3, 3.0),
            );
            out.push(cf + 2, 1.0);
        }
        if view.material_miracle_available {
            out.push(
                cf + 3,
                log1p_u8_lut(view.material_miracle_charges.max(1), &luts.scale3, 3.0),
            );
        }

        // Endgame G9/G10 closed-form computation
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
        let trained_eye_legal = view
            .trained_eye_available
            .unwrap_or_else(|| ExpertSim::is_legal(state, spec, ExpertAction::TrainedEye));

        // Dynamic flags: [188..200) (indices 185..188 are root-static!)
        let dflag = cf + 7;
        if state.step == 1 {
            out.push(dflag, 1.0);
        }
        if b.expedience {
            out.push(dflag + 1, 1.0);
        }
        if b.trained_perfection_active {
            out.push(dflag + 2, 1.0);
        }
        if b.trained_perfection_available {
            out.push(dflag + 3, 1.0);
        }
        if b.heart_and_soul_active {
            out.push(dflag + 4, 1.0);
        }
        if b.heart_and_soul_available {
            out.push(dflag + 5, 1.0);
        }
        if b.quick_innovation_available {
            out.push(dflag + 6, 1.0);
        }
        if trained_eye_legal {
            out.push(dflag + 7, 1.0);
        }
        if view.material_miracle_left > 0 {
            out.push(dflag + 8, 1.0);
        }
        let can_hq = view.can_hq.unwrap_or(spec.max_quality > 0);
        if can_hq {
            out.push(dflag + 9, 1.0);
        }
        if self.goal_q == 0 || state.quality >= self.goal_q {
            out.push(dflag + 10, 1.0);
        }
        if state.durability <= 10 {
            out.push(dflag + 11, 1.0);
        }

        // ---- Group 13 [200..206): O(1) closed-form progress finish oracle (G9 parity) ----
        let g9 = V2_OFF_ENDGAME_G9;
        if finish_info.can_finish_lb {
            out.push(g9, 1.0);
        }
        if finish_info.can_finish_ub {
            out.push(g9 + 1, 1.0);
        }
        out.push(g9 + 2, finish_info.slack_log_ratio);
        let est_steps_log = if finish_info.est_steps >= 0.0
            && finish_info.est_steps <= 31.0
            && finish_info.est_steps.fract() == 0.0
        {
            luts.scale10[finish_info.est_steps as usize]
        } else {
            log1p_scale(finish_info.est_steps, 10.0)
        };
        out.push(g9 + 3, est_steps_log);
        if finish_info.can_1step_finish {
            out.push(g9 + 4, 1.0);
        }
        if finish_info.vcp_slack > 0.0 {
            out.push(g9 + 5, (finish_info.vcp_slack * 0.005).ln_1p());
        }

        // ---- Group 14 [206..212): O(1) white-orb quality upper bound (G10 parity) ----
        let q_info = compute_white_orb_quality_ub(
            state,
            spec,
            p,
            finish_info.vcp_slack,
            horizon_steps,
            trained_eye_legal,
        );
        let hq_now = if spec.max_quality > 0 {
            ff14_hq_prob(state.quality, spec.max_quality)
        } else {
            0.0
        };
        let util_now = unified_quality_utility(state.quality, spec.max_quality, tiers, weights);
        let inv_bq_20 = self.inv_bq * 0.05;
        let q_ub_clamped = q_info.q_ub_white.min(spec.max_quality);
        let g10 = V2_OFF_ENDGAME_G10;
        let q_ub_ratio = if self.q_ref > 1e-3 {
            (q_info.q_ub_white as f32 * self.inv_q_ref).clamp(0.0, 2.0)
        } else {
            1.0
        };
        out.push(g10, q_ub_ratio);
        if q_info.q_gain_ub > 0.0 {
            out.push(g10 + 1, (q_info.q_gain_ub * inv_bq_20).ln_1p());
        }
        if self.goal_q == 0 || q_info.q_ub_white >= self.goal_q {
            out.push(g10 + 2, 1.0);
        }
        if q_ub_clamped == state.quality {
            out.push(g10 + 3, hq_now);
            out.push(g10 + 4, util_now);
        } else {
            let hq_ub = if spec.max_quality > 0 {
                ff14_hq_prob(q_ub_clamped, spec.max_quality)
            } else {
                0.0
            };
            let util_ub = unified_quality_utility(q_ub_clamped, spec.max_quality, tiers, weights);
            out.push(g10 + 3, hq_ub);
            out.push(g10 + 4, util_ub);
        }
        if q_info.byregot_now > 0 {
            out.push(
                g10 + 5,
                (q_info.byregot_now as f32 * self.inv_bq * 0.1).ln_1p(),
            );
        }

        // ---- Group 15 [212..224): 12-dim 1-step core skill gain preview (G11 parity) ----
        let g11 = V2_OFF_SKILL_PREVIEW_G11;
        out.push(
            g11,
            preview_prog_inv_v2(state, spec, self.inv_bp, ExpertAction::BasicSynthesis),
        );
        out.push(
            g11 + 1,
            preview_prog_inv_v2(state, spec, self.inv_bp, ExpertAction::CarefulSynthesis),
        );
        out.push(
            g11 + 2,
            preview_prog_inv_v2(state, spec, self.inv_bp, ExpertAction::Groundwork),
        );
        out.push(
            g11 + 3,
            preview_prog_inv_v2(state, spec, self.inv_bp, ExpertAction::IntensiveSynthesis),
        );
        if ExpertSim::is_legal(state, spec, ExpertAction::RapidSynthesis) {
            let sr = f32::from(ExpertSim::success_rate(state, ExpertAction::RapidSynthesis)) * 0.01;
            let gain = ExpertSim::progress_gain(state, spec, ExpertAction::RapidSynthesis) as f32;
            let scaled = gain * sr * self.inv_bp;
            if scaled > 0.0 {
                out.push(g11 + 4, scaled.ln_1p());
            }
        }
        out.push(
            g11 + 5,
            preview_qual_inv_v2(state, spec, self.inv_bq, ExpertAction::BasicTouch),
        );
        out.push(
            g11 + 6,
            preview_qual_inv_v2(state, spec, self.inv_bq, ExpertAction::StandardTouch),
        );
        out.push(
            g11 + 7,
            preview_qual_inv_v2(state, spec, self.inv_bq, ExpertAction::AdvancedTouch),
        );
        out.push(
            g11 + 8,
            preview_qual_inv_v2(state, spec, self.inv_bq, ExpertAction::PreparatoryTouch),
        );
        out.push(
            g11 + 9,
            preview_qual_inv_v2(state, spec, self.inv_bq, ExpertAction::PreciseTouch),
        );
        if q_info.byregot_now > 0 {
            out.push(g11 + 10, (q_info.byregot_now as f32 * self.inv_bq).ln_1p());
        }
        let missing_dur = spec.max_durability.saturating_sub(state.durability);
        let best_repair = if ExpertSim::is_legal(state, spec, ExpertAction::ImmaculateMend) {
            missing_dur
        } else if ExpertSim::is_legal(state, spec, ExpertAction::MasterMend) {
            missing_dur.min(30)
        } else {
            0
        };
        if best_repair > 0 {
            out.push(g11 + 11, log1p_u16_lut(best_repair, &luts.scale40, 40.0));
        }

        // ---- Group 16 dynamic tail [230..249): saturation-free ratios/tiers/logs ----
        let dc = V2_OFF_DENSE_CONTEXT + 6;
        let prog_ratio = (state.progress as f32 * self.inv_max_p).clamp(0.0, 1.0);
        out.push(dc, prog_ratio);
        if rem_p > 0 {
            out.push(dc + 1, (rem_p as f32 * self.inv_bp * 0.1).ln_1p());
        }
        let state_q_f = state.quality as f32;
        for (k, &tier_q) in tiers.iter().enumerate() {
            let tr = if tier_q == 0 {
                1.0
            } else {
                (state_q_f * self.inv_tier_q[k]).clamp(0.0, 1.0)
            };
            out.push(dc + 2 + k, tr);
            let rem_t = tier_q.saturating_sub(state.quality);
            if rem_t > 0 {
                out.push(dc + 5 + k, (rem_t as f32 * inv_bq_20).ln_1p());
            }
        }
        out.push(dc + 8, hq_now);
        out.push(dc + 9, util_now);

        let base_max_dur = spec.max_durability.max(1);
        let base_max_cp = spec.max_cp.max(1);
        let (eff_max_dur, inv_eff_dur) = if state.durability <= base_max_dur {
            (base_max_dur, self.inv_max_dur)
        } else {
            (state.durability, 1.0 / f32::from(state.durability))
        };
        let (eff_max_cp, inv_eff_cp) = if state.cp <= base_max_cp {
            (base_max_cp, self.inv_max_cp)
        } else {
            (state.cp, 1.0 / f32::from(state.cp))
        };
        out.push(
            dc + 10,
            (f32::from(state.durability) * inv_eff_dur).clamp(0.0, 1.0),
        );
        out.push(
            dc + 11,
            log1p_u16_lut(state.durability, &luts.scale40, 40.0),
        );
        let eff_missing_dur = eff_max_dur.saturating_sub(state.durability);
        if eff_missing_dur > 0 {
            out.push(dc + 12, log1p_u16_lut(eff_missing_dur, &luts.scale40, 40.0));
        }
        out.push(dc + 13, (f32::from(state.cp) * inv_eff_cp).clamp(0.0, 1.0));
        if state.cp > 0 {
            out.push(dc + 14, (f32::from(state.cp) * 0.0025).ln_1p());
        }
        let eff_missing_cp = eff_max_cp.saturating_sub(state.cp);
        if eff_missing_cp > 0 {
            out.push(dc + 15, (f32::from(eff_missing_cp) * 0.0025).ln_1p());
        }
        let rem_work_units = (rem_p as f32 * self.inv_bp) + (rem_goal_q as f32 * self.inv_bq);
        if state.cp > 0 {
            out.push(
                dc + 16,
                log1p_scale(f32::from(state.cp), rem_work_units * 18.0 + 18.0),
            );
        }
        out.push(dc + 17, log1p_u16_lut(state.step, &luts.scale20, 20.0));
        if let Some(rem) = view.max_steps_remaining {
            out.push(dc + 18, log1p_u16_lut(rem, &luts.scale20, 20.0));
        }

        // ---- Group 17 dynamic horizon_active mirror [254] ----
        if view.max_steps_remaining.is_some() {
            out.push(V2_OFF_CONDITIONING + 5, 1.0);
        }

        // ---- Groups 18 & 19 [256..272): MultiTier remaining quality to Tier 1 & Tier 2 Tents ----
        if self.is_multi_tier {
            let rem_q1 = tiers[0].saturating_sub(state.quality) as f32 * self.inv_bq;
            push_tent_basis(out, V2_OFF_TENT_REM_Q_T1, &TENT_REM_Q_TIER_KNOTS, rem_q1);
            let rem_q2 = tiers[1].saturating_sub(state.quality) as f32 * self.inv_bq;
            push_tent_basis(out, V2_OFF_TENT_REM_Q_T2, &TENT_REM_Q_TIER_KNOTS, rem_q2);
        }
    }
}

/// Standalone `features_v2` dense encoding entry point directly from `(&ExpertRecipeSpec, &ExpertState, ...)`.
pub fn encode_features_v2_state(
    spec: &ExpertRecipeSpec,
    state: &ExpertState,
    quality_tiers: [u32; 3],
    weights: UtilityWeights,
    speed_pref_u: f32,
    max_steps_remaining: Option<u16>,
) -> [f32; ICXV_FEATURE_DIM_V2] {
    let ctx = StaticFeatureContextV2::new(
        spec,
        quality_tiers,
        weights,
        speed_pref_u,
        max_steps_remaining.is_some(),
    );
    ctx.encode_state_dense(state, max_steps_remaining)
}

/// Standalone `features_v2` sparse encoding entry point.
pub fn encode_features_v2_sparse(
    view: CraftStateExtView<'_>,
    spec: &ExpertRecipeSpec,
    quality_tiers: [u32; 3],
    weights: UtilityWeights,
    speed_pref_u: f32,
) -> SparseFeatureVecV2 {
    let ctx = StaticFeatureContextV2::new(
        spec,
        quality_tiers,
        weights,
        speed_pref_u,
        view.max_steps_remaining.is_some(),
    );
    ctx.encode_sparse(view)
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

fn compute_lightweight_finish_features(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    p: &FastAnalyticParamsV2,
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

#[inline]
fn lagrangian_progress_ub(
    state: &ExpertState,
    p: &FastAnalyticParamsV2,
    steps_rem: u8,
) -> (u32, f32) {
    let t = u32::from(steps_rem);
    let cond = state.condition;
    let step0_malleable = cond == CraftCondition::Malleable;
    let step0_pliant = cond == CraftCondition::Pliant;
    let step0_sturdy = matches!(cond, CraftCondition::Sturdy | CraftCondition::Robust);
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

    let max_total_dur = base_eff_dur + eff_cp * p.best_dur_per_cp;
    let b2 = max_total_dur * p.max_raw_prog_per_dur
        + limited_dur_extra
        + mm_bonus
        + malleable_bonus
        + t as f32;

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

fn bounded_greedy_finish_steps(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    p: &FastAnalyticParamsV2,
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
        let next_cond = match cur.condition {
            CraftCondition::GoodOmen => CraftCondition::Good,
            CraftCondition::Robust => CraftCondition::Sturdy,
            _ => CraftCondition::Normal,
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
    p: &FastAnalyticParamsV2,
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

#[inline]
fn compute_white_orb_quality_ub(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    p: &FastAnalyticParamsV2,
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

    let (buildup_vcp, run_byregot) = if can_byregot && vcp_slack >= byregot_vcp * 0.6 {
        ((vcp_slack - byregot_vcp).max(0.0), true)
    } else {
        (vcp_slack.max(0.0), false)
    };

    let est_touches = (buildup_vcp / 28.0).min(f32::from(steps_rem.saturating_sub(1)));
    let reflect_iq = if state.step == 1 && p.job_level >= 69 {
        2.0
    } else {
        0.0
    };
    let iq_final = (iq_cur + reflect_iq + est_touches * 1.4).min(10.0);
    let iq_avg_mult = 1.0 + 0.1 * (0.5 * (iq_cur + iq_final));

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
        let buff_mult = 1.0 + (gs_mult - 1.0) + (inno_mult - 1.0);
        p.bq * pot * iq_mult * buff_mult
    } else {
        0.0
    };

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

#[cfg(test)]
mod multitier_v2_tests {
    use super::*;
    use craft_sim::{CrafterProfile, damaged_waterway_component_preset};

    #[test]
    fn features_v2_272d_multitier_tents_activate_only_on_multitier_and_sum_to_one() {
        assert_eq!(ICXV_FEATURE_DIM_V2, 272);
        let schema = canonical_feature_schema_v2();
        let total_dim: usize = schema.entries.iter().map(|e| usize::from(e.dim)).sum();
        assert_eq!(total_dim, 272);

        let spec = damaged_waterway_component_preset(&CrafterProfile::default());
        let st = ExpertState::initial(&spec);

        // Single-tier recipe: MultiTier Tents [256..272) must stay strictly zero
        let single_ctx = StaticFeatureContextV2::new(
            &spec,
            [spec.max_quality, spec.max_quality, spec.max_quality],
            UtilityWeights::continuous_hq(),
            0.5,
            false,
        );
        let single_dense = single_ctx.encode_state_dense(&st, None);
        assert!(
            single_dense[V2_OFF_TENT_REM_Q_T1..ICXV_FEATURE_DIM_V2]
                .iter()
                .all(|&v| v == 0.0)
        );

        // MultiTier recipe: both rem_q_t1 and rem_q_t2 tents activate and each sums to 1.0
        let multi_ctx = StaticFeatureContextV2::new(
            &spec,
            [
                spec.max_quality / 3,
                spec.max_quality * 2 / 3,
                spec.max_quality,
            ],
            UtilityWeights {
                w_hq: 0.0,
                w_tiers: [0.3, 0.3, 0.4],
            },
            0.5,
            false,
        );
        let multi_dense = multi_ctx.encode_state_dense(&st, None);
        let sum_t1: f32 = multi_dense[V2_OFF_TENT_REM_Q_T1..V2_OFF_TENT_REM_Q_T2]
            .iter()
            .sum();
        let sum_t2: f32 = multi_dense[V2_OFF_TENT_REM_Q_T2..ICXV_FEATURE_DIM_V2]
            .iter()
            .sum();
        assert!((sum_t1 - 1.0).abs() < 1e-6, "sum_t1={sum_t1}");
        assert!((sum_t2 - 1.0).abs() < 1e-6, "sum_t2={sum_t2}");
        // Verify sparse vs dense exact parity
        let multi_sp = multi_ctx.encode_state_sparse(&st, None);
        assert_eq!(multi_sp.to_dense(), multi_dense);
    }
}
