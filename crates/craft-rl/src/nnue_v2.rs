#![forbid(unsafe_code)]

//! Wide-shallow pure-value NNUE (`367 → 256 → 32 → 32 → 2`) for `v2-afterstate`.
//!
//! ## Architecture
//! - No ResBlocks, no `LayerNorm`, no `fast_exp`, no Policy head.
//! - Input: `367`-dim sparse Afterstate features (`75` static pre-accumulated into `1 KiB` =
//!   `256 × f32` once per craft, plus `~16–28` dynamic non-zeros per leaf).
//! - Layers: `367 → 256 → 32 → 32 → 2` (`103,554` FP32 params ≈ `404.5 KiB`, fits inside
//!   mainstream `512 KiB` L2 cache).
//! - Activation: single-variable switchable [`AfterstateActivation::Relu`] (Exp B1) vs
//!   [`AfterstateActivation::Screlu`] (`clamp(x, 0, 1)^2`, Exp B2).
//! - Outputs: `V_craft = sigmoid(o1)` (`∈ (0, 1)`), `Seconds = max(1.0, o2 * 75.0)`.
//! - Pessimistic initialization: `b4[0] = -5.0` (`sigmoid(-5) ≈ 0.0067`), `b4[1] = 0.5` (`37.5 s`).
//! - Runtime multi-ISA SIMD dispatch (`pulp` AVX-512 / AVX2+FMA / NEON + `wide::f32x4` SSE2/scalar,
//!   100% `#![forbid(unsafe_code)]`, 0 external BLAS).
//! - Experimental checkpoint format `AXV2` (completely isolated from `ICXV abi=1`).

use std::fs;
use std::io::Write;
use std::path::Path;

use pulp::Simd;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use wide::f32x4;

use crate::features_v2_afterstate::{
    AFTERSTATE_FEATURE_DIM, AFTERSTATE_FEATURE_DIM_V21, AfterstateFeatureVersion,
    AfterstateStaticContext, DynamicSparseFeatures, OFF_DYN_COBS_CHARGES, OFF_DYN_COMBO,
    OFF_DYN_CP, OFF_DYN_DURABILITY, OFF_DYN_FINAL_APPRAISAL, OFF_DYN_FINISH_FLAGS, OFF_DYN_FLAGS,
    OFF_DYN_GS_X_INNO, OFF_DYN_HORIZON_REM, OFF_DYN_INNER_QUIET, OFF_DYN_MANIPULATION,
    OFF_DYN_MIRACLE_LEFT, OFF_DYN_MM_CHARGES, OFF_DYN_MUSCLE_MEM, OFF_DYN_QUAL_RATIO,
    OFF_DYN_REM_PROG, OFF_DYN_REM_Q_T1, OFF_DYN_REM_Q_T2, OFF_DYN_REM_QUAL, OFF_DYN_SENTINELS,
    OFF_DYN_SSH_CHARGES, OFF_DYN_SSH_LEFT, OFF_DYN_VENERATION, OFF_DYN_WASTE_NOT,
    OFF_STATIC_CONTEXT, OFF_STATIC_MAX_DUR, OFF_STATIC_ORB_TABLE, OFF_STATIC_STD_MARKOV,
    OFF_STATIC_UNLOCK_LEVELS, OFF_V21_CHARGES_SCALAR, OFF_V21_COMBO, OFF_V21_CP,
    OFF_V21_DURABILITY, OFF_V21_FINAL_APPRAISAL, OFF_V21_FINISH_FLAGS, OFF_V21_FLAGS,
    OFF_V21_G9_FINISH, OFF_V21_G10_QUALITY_UB, OFF_V21_G11_PREVIEWS, OFF_V21_GS_INNO_BOTH,
    OFF_V21_GS_SPLIT, OFF_V21_HORIZON_REM, OFF_V21_HQ_ECONOMY, OFF_V21_INNER_QUIET,
    OFF_V21_INNO_SPLIT, OFF_V21_MANIPULATION, OFF_V21_MIRACLE_LEFT, OFF_V21_MUSCLE_MEM,
    OFF_V21_QUAL_RATIO, OFF_V21_REM_PROG, OFF_V21_REM_Q_T1, OFF_V21_REM_Q_T2, OFF_V21_REM_QUAL,
    OFF_V21_SENTINELS, OFF_V21_SSH_LEFT, OFF_V21_STEP_CLOCK, OFF_V21_VENERATION, OFF_V21_WASTE_NOT,
    SparseFeature,
};
use crate::simd_ops::{SimdDispatchOp, dispatch_simd, sigmoid_scalar};

pub const NNUE_IN_DIM: usize = AFTERSTATE_FEATURE_DIM; // 367 (v2.0)
pub const NNUE_IN_DIM_V21: usize = AFTERSTATE_FEATURE_DIM_V21; // 296 (v2.1)
pub const NNUE_H1_DIM: usize = 256;
pub const NNUE_H2_DIM: usize = 32;
pub const NNUE_H2_DIM_V21: usize = 64;
pub const NNUE_MAX_H2_DIM: usize = 128;
pub const NNUE_H3_DIM: usize = 32;
pub const NNUE_OUT_DIM: usize = 2;

/// Negative-slope leak factor for [`AfterstateActivation::LeakyRelu`].
pub const LEAKY_RELU_ALPHA: f32 = 0.01;

/// Normalization scale converting raw `o2` output logit to seconds (`Seconds = max(1.0, o2 * 75.0)`).
pub const NNUE_SECONDS_SCALE: f32 = 75.0;

/// Minimum clamped predicted remaining seconds.
pub const NNUE_MIN_SECONDS: f32 = 1.0;

/// Pessimistic initial bias on value output logit (`sigmoid(-5.0) ≈ 0.006693`).
pub const PESSIMISTIC_VALUE_BIAS: f32 = -5.0;

/// Initial bias on seconds output logit (`0.5 * 75.0 = 37.5 s`).
pub const INITIAL_SECONDS_BIAS: f32 = 0.5;

/// Compute total FP32 parameter count for an `(in_dim → 256 → h2_dim → 32 → 2)` NNUE.
#[inline]
pub const fn nnue_param_count(in_dim: usize, h2_dim: usize) -> usize {
    in_dim * NNUE_H1_DIM
        + NNUE_H1_DIM
        + NNUE_H1_DIM * h2_dim
        + h2_dim
        + h2_dim * NNUE_H3_DIM
        + NNUE_H3_DIM
        + NNUE_H3_DIM * NNUE_OUT_DIM
        + NNUE_OUT_DIM
}

/// Total FP32 parameter count of the v2.0 `367 → 256 → 32 → 32 → 2` NNUE (`103,554`).
pub const NNUE_PARAM_COUNT: usize = nnue_param_count(NNUE_IN_DIM, NNUE_H2_DIM);

/// Total FP32 parameter count of the v2.1 `296 → 256 → 64 → 32 → 2` NNUE (`94,626`, `~369.6 KiB`).
pub const NNUE_PARAM_COUNT_V21: usize = nnue_param_count(NNUE_IN_DIM_V21, NNUE_H2_DIM_V21);

/// Total FP32 weight size in bytes for v2.0 (`~404.5 KiB`, comfortably inside `512 KiB` L2).
pub const NNUE_FP32_BYTES: usize = NNUE_PARAM_COUNT * std::mem::size_of::<f32>();

/// Total FP32 weight size in bytes for v2.1 (`~369.6 KiB`, comfortably inside `512 KiB` L2).
pub const NNUE_FP32_BYTES_V21: usize = NNUE_PARAM_COUNT_V21 * std::mem::size_of::<f32>();

/// Magic bytes for the independent experimental `v2-afterstate` checkpoint format.
pub const AXV2_MAGIC: [u8; 4] = *b"AXV2";
pub const AXV2_FORMAT_VERSION: u32 = 1;
pub const AXV2_FORMAT_VERSION_V21: u32 = 2;

/// Single-variable switchable hidden activation (`Relu`, `Screlu`, or `LeakyRelu(0.01)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum AfterstateActivation {
    /// Experiment B1 baseline: `max(0, x)`
    #[default]
    Relu,
    /// Experiment B2 ablation: `clamp(x, 0, 1)^2`
    Screlu,
    /// P1 dead-neuron fix: `x` if `x > 0` else `0.01 * x`
    LeakyRelu,
}

impl AfterstateActivation {
    #[inline]
    pub const fn id(self) -> u32 {
        match self {
            Self::Relu => 0,
            Self::Screlu => 1,
            Self::LeakyRelu => 2,
        }
    }

    #[inline]
    pub const fn from_id(id: u32) -> Option<Self> {
        match id {
            0 => Some(Self::Relu),
            1 => Some(Self::Screlu),
            2 => Some(Self::LeakyRelu),
            _ => None,
        }
    }

    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Relu => "relu",
            Self::Screlu => "screlu",
            Self::LeakyRelu => "leaky-relu",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "relu" => Ok(Self::Relu),
            "screlu" => Ok(Self::Screlu),
            "leaky-relu" | "leaky_relu" | "leakyrelu" | "lrelu" => Ok(Self::LeakyRelu),
            other => Err(format!(
                "unknown activation `{other}` (expected `relu`, `screlu`, or `leaky-relu`)"
            )),
        }
    }

    #[inline(always)]
    pub fn eval_scalar(self, x: f32) -> f32 {
        match self {
            Self::Relu => x.max(0.0),
            Self::Screlu => {
                let c = x.clamp(0.0, 1.0);
                c * c
            }
            Self::LeakyRelu => {
                if x > 0.0 {
                    x
                } else {
                    LEAKY_RELU_ALPHA * x
                }
            }
        }
    }

    #[inline(always)]
    pub fn deriv_scalar(self, x: f32) -> f32 {
        match self {
            Self::Relu => {
                if x > 0.0 {
                    1.0
                } else {
                    0.0
                }
            }
            Self::Screlu => {
                if x > 0.0 && x < 1.0 {
                    2.0 * x
                } else {
                    0.0
                }
            }
            Self::LeakyRelu => {
                if x > 0.0 {
                    1.0
                } else {
                    LEAKY_RELU_ALPHA
                }
            }
        }
    }
}

/// Decoded pure-value NNUE output for an Afterstate.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct AfterstateValue {
    /// Predicted craft success / expected terminal utility `V_craft = sigmoid(o1) ∈ (0, 1)`.
    pub v_craft: f32,
    /// Predicted remaining crafting duration `Seconds = max(1.0, o2 * 75.0)`.
    pub seconds: f32,
    /// Raw value logit `o1` before sigmoid.
    pub raw_v_logit: f32,
    /// Raw normalized seconds output `o2` before `* 75.0` and `max(1.0)`.
    pub raw_s_norm: f32,
}

/// `1 KiB` (`256 × f32`) per-craft pre-accumulated static first-layer hidden vector.
#[derive(Debug, Clone, Copy)]
#[repr(align(64))]
pub struct StaticHiddenAcc {
    pub h1: [f32; NNUE_H1_DIM],
}

const _: () = assert!(std::mem::size_of::<StaticHiddenAcc>() == 1024);

/// Named feature block descriptor stored in `.axv2` / `.pxv2` JSON metadata headers.
///
/// Carries zero runtime inference overhead while enabling automatic name-aligned weight
/// transfer and zero-initialization of newly added feature blocks across schema revisions.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FeatureBlockDesc {
    pub name: String,
    pub offset: usize,
    pub dim: usize,
}

impl FeatureBlockDesc {
    #[inline]
    pub fn new(name: impl Into<String>, offset: usize, dim: usize) -> Self {
        Self {
            name: name.into(),
            offset,
            dim,
        }
    }
}

/// Audit report returned by named-block warm-start weight migration.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WarmStartReport {
    pub copied_blocks: Vec<String>,
    pub partial_blocks: Vec<(String, usize, usize)>,
    pub zero_init_blocks: Vec<String>,
    pub skipped_source_blocks: Vec<String>,
    pub copied_dims: usize,
    pub zero_init_dims: usize,
    pub downstream_copied: bool,
}

/// Canonical named feature block layout for `v2-afterstate` (`v2.0` 367d or `v2.1` 296d).
///
/// Semantically identical blocks (static blocks, quality ratio, Inner Quiet, combo, flags,
/// finish flags, next-orb sentinels) share exact names across `v2.0` and `v2.1` so warm-start
/// transfers them cleanly, while reshaped tent/bucket blocks carry explicit knot-count suffixes
/// so mismatched knot grids are never misaligned silently.
pub fn afterstate_feature_blocks(version: AfterstateFeatureVersion) -> Vec<FeatureBlockDesc> {
    let mut blocks = vec![
        FeatureBlockDesc::new("static_max_dur", OFF_STATIC_MAX_DUR, 14),
        FeatureBlockDesc::new("static_orb_table", OFF_STATIC_ORB_TABLE, 11),
        FeatureBlockDesc::new("static_std_markov", OFF_STATIC_STD_MARKOV, 1),
        FeatureBlockDesc::new("static_context", OFF_STATIC_CONTEXT, 14),
        FeatureBlockDesc::new("static_unlock_levels", OFF_STATIC_UNLOCK_LEVELS, 35),
    ];
    match version {
        AfterstateFeatureVersion::V2_0 => {
            blocks.extend([
                FeatureBlockDesc::new("dyn_rem_prog_k32", OFF_DYN_REM_PROG, 32),
                FeatureBlockDesc::new("dyn_rem_qual_k36", OFF_DYN_REM_QUAL, 36),
                FeatureBlockDesc::new("dyn_rem_q_t1_k10", OFF_DYN_REM_Q_T1, 10),
                FeatureBlockDesc::new("dyn_rem_q_t2_k10", OFF_DYN_REM_Q_T2, 10),
                FeatureBlockDesc::new("dyn_qual_ratio", OFF_DYN_QUAL_RATIO, 11),
                FeatureBlockDesc::new("dyn_durability_k20", OFF_DYN_DURABILITY, 20),
                FeatureBlockDesc::new("dyn_cp_k28", OFF_DYN_CP, 28),
                FeatureBlockDesc::new("dyn_miracle_left_k10", OFF_DYN_MIRACLE_LEFT, 10),
                FeatureBlockDesc::new("dyn_horizon_rem_k6", OFF_DYN_HORIZON_REM, 6),
                FeatureBlockDesc::new("dyn_gs_x_inno_42", OFF_DYN_GS_X_INNO, 42),
                FeatureBlockDesc::new("dyn_inner_quiet", OFF_DYN_INNER_QUIET, 11),
                FeatureBlockDesc::new("dyn_veneration_6", OFF_DYN_VENERATION, 6),
                FeatureBlockDesc::new("dyn_waste_not_10", OFF_DYN_WASTE_NOT, 10),
                FeatureBlockDesc::new("dyn_manipulation_10", OFF_DYN_MANIPULATION, 10),
                FeatureBlockDesc::new("dyn_muscle_mem_7", OFF_DYN_MUSCLE_MEM, 7),
                FeatureBlockDesc::new("dyn_final_appraisal_7", OFF_DYN_FINAL_APPRAISAL, 7),
                FeatureBlockDesc::new("dyn_ssh_left_5", OFF_DYN_SSH_LEFT, 5),
                FeatureBlockDesc::new("dyn_ssh_charges_4", OFF_DYN_SSH_CHARGES, 4),
                FeatureBlockDesc::new("dyn_mm_charges_4", OFF_DYN_MM_CHARGES, 4),
                FeatureBlockDesc::new("dyn_cobs_charges_3", OFF_DYN_COBS_CHARGES, 3),
                FeatureBlockDesc::new("dyn_combo", OFF_DYN_COMBO, 2),
                FeatureBlockDesc::new("dyn_flags", OFF_DYN_FLAGS, 9),
                FeatureBlockDesc::new("dyn_finish_flags", OFF_DYN_FINISH_FLAGS, 5),
                FeatureBlockDesc::new("dyn_sentinels", OFF_DYN_SENTINELS, 4),
            ]);
        }
        AfterstateFeatureVersion::V2_1 => {
            blocks.extend([
                FeatureBlockDesc::new("dyn_rem_prog_k24", OFF_V21_REM_PROG, 24),
                FeatureBlockDesc::new("dyn_rem_qual_k24", OFF_V21_REM_QUAL, 24),
                FeatureBlockDesc::new("dyn_rem_q_t1_k8", OFF_V21_REM_Q_T1, 8),
                FeatureBlockDesc::new("dyn_rem_q_t2_k8", OFF_V21_REM_Q_T2, 8),
                FeatureBlockDesc::new("dyn_qual_ratio", OFF_V21_QUAL_RATIO, 11),
                FeatureBlockDesc::new("dyn_durability_k18", OFF_V21_DURABILITY, 18),
                FeatureBlockDesc::new("dyn_cp_k20", OFF_V21_CP, 20),
                FeatureBlockDesc::new("dyn_miracle_left_k5", OFF_V21_MIRACLE_LEFT, 5),
                FeatureBlockDesc::new("dyn_horizon_rem_k5", OFF_V21_HORIZON_REM, 5),
                FeatureBlockDesc::new("dyn_gs_split_5", OFF_V21_GS_SPLIT, 5),
                FeatureBlockDesc::new("dyn_inno_split_6", OFF_V21_INNO_SPLIT, 6),
                FeatureBlockDesc::new("dyn_gs_inno_both", OFF_V21_GS_INNO_BOTH, 1),
                FeatureBlockDesc::new("dyn_inner_quiet", OFF_V21_INNER_QUIET, 11),
                FeatureBlockDesc::new("dyn_veneration_4", OFF_V21_VENERATION, 4),
                FeatureBlockDesc::new("dyn_waste_not_6", OFF_V21_WASTE_NOT, 6),
                FeatureBlockDesc::new("dyn_manipulation_6", OFF_V21_MANIPULATION, 6),
                FeatureBlockDesc::new("dyn_muscle_mem_3", OFF_V21_MUSCLE_MEM, 3),
                FeatureBlockDesc::new("dyn_final_appraisal_2", OFF_V21_FINAL_APPRAISAL, 2),
                FeatureBlockDesc::new("dyn_ssh_left_3", OFF_V21_SSH_LEFT, 3),
                FeatureBlockDesc::new("dyn_charges_scalar", OFF_V21_CHARGES_SCALAR, 4),
                FeatureBlockDesc::new("dyn_combo", OFF_V21_COMBO, 2),
                FeatureBlockDesc::new("dyn_flags", OFF_V21_FLAGS, 9),
                FeatureBlockDesc::new("dyn_finish_flags", OFF_V21_FINISH_FLAGS, 5),
                FeatureBlockDesc::new("dyn_sentinels", OFF_V21_SENTINELS, 4),
                FeatureBlockDesc::new("dyn_step_clock", OFF_V21_STEP_CLOCK, 2),
                FeatureBlockDesc::new("dyn_hq_economy", OFF_V21_HQ_ECONOMY, 4),
                FeatureBlockDesc::new("dyn_g9_finish", OFF_V21_G9_FINISH, 5),
                FeatureBlockDesc::new("dyn_g10_quality_ub", OFF_V21_G10_QUALITY_UB, 6),
                FeatureBlockDesc::new("dyn_g11_previews", OFF_V21_G11_PREVIEWS, 10),
            ]);
        }
    }
    blocks
}

/// Align column-major input weights `w1` (`[in_dim][h1_dim]`) from `src_blocks` to `dst_blocks`
/// by block name: matching rows are copied verbatim, and newly added / unmatched rows are
/// zero-initialized so the warm-started model preserves the source function on step 0.
pub fn warm_start_w1_by_named_blocks(
    dst_w1: &mut [f32],
    dst_blocks: &[FeatureBlockDesc],
    src_w1: &[f32],
    src_blocks: &[FeatureBlockDesc],
    h1_dim: usize,
) -> WarmStartReport {
    let mut report = WarmStartReport::default();
    dst_w1.fill(0.0);

    let dst_rows = dst_w1.len() / h1_dim.max(1);
    let src_rows = src_w1.len() / h1_dim.max(1);
    let mut used_src = vec![false; src_blocks.len()];

    for db in dst_blocks {
        let mut matched_idx = None;
        for (si, sb) in src_blocks.iter().enumerate() {
            if sb.name == db.name {
                matched_idx = Some(si);
                break;
            }
        }
        if let Some(si) = matched_idx {
            used_src[si] = true;
            let sb = &src_blocks[si];
            let copy_d = db
                .dim
                .min(sb.dim)
                .min(dst_rows.saturating_sub(db.offset))
                .min(src_rows.saturating_sub(sb.offset));
            for k in 0..copy_d {
                let src_off = (sb.offset + k) * h1_dim;
                let dst_off = (db.offset + k) * h1_dim;
                dst_w1[dst_off..dst_off + h1_dim]
                    .copy_from_slice(&src_w1[src_off..src_off + h1_dim]);
            }
            report.copied_dims += copy_d;
            let zero_d = db.dim.saturating_sub(copy_d);
            report.zero_init_dims += zero_d;
            if copy_d == db.dim && sb.dim == db.dim {
                report.copied_blocks.push(db.name.clone());
            } else {
                report
                    .partial_blocks
                    .push((db.name.clone(), copy_d, db.dim));
            }
        } else {
            report.zero_init_dims += db.dim;
            report.zero_init_blocks.push(db.name.clone());
        }
    }

    for (si, sb) in src_blocks.iter().enumerate() {
        if !used_src[si] {
            report.skipped_source_blocks.push(sb.name.clone());
        }
    }
    report
}

/// Optional JSON metadata embedded in `.axv2` experimental checkpoints.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct Axv2Metadata {
    pub activation: String,
    pub feature_dim: usize,
    #[serde(default)]
    pub feature_version: String,
    #[serde(default)]
    pub h2_dim: usize,
    #[serde(default)]
    pub feature_blocks: Vec<FeatureBlockDesc>,
    pub train_rounds: usize,
    pub train_steps: u64,
    pub episodes_seen: u64,
    pub seed: u64,
    pub note: String,
}

/// Pure-value NNUE (`in_dim → 256 → h2_dim → 32 → 2`), supporting both:
/// - `v2.0` (`367 → 256 → 32 → 32 → 2`, backwards-compatible with `exp_b1_relu_8000r.axv2`), and
/// - `v2.1` (`296 → 256 → 64 → 32 → 2`, P1 compacted features + anti-dead-neuron capacity).
///
/// Weight layouts are chosen for zero-horizontal-reduction SIMD execution:
/// - `w1`: `[in_dim][256]` (column-major: each active input feature adds a contiguous 256-f32 slice)
/// - `w2`: `[256][h2_dim]` (input-outer: skips dead `a1[i] == 0.0` neurons & accumulates `h2_dim` outputs in registers)
/// - `w3`: `[h2_dim][32]` (input-outer: skips dead `a2[i] == 0.0` neurons & accumulates 32 outputs in registers)
/// - `w4`: `[32][2]` (`2` scalar outputs)
#[derive(Debug, Clone)]
pub struct AfterstateNnue {
    pub feature_version: AfterstateFeatureVersion,
    pub in_dim: usize,
    pub h2_dim: usize,
    pub activation: AfterstateActivation,
    /// `[in_dim * NNUE_H1_DIM]`
    pub w1: Vec<f32>,
    /// `[NNUE_H1_DIM]`
    pub b1: [f32; NNUE_H1_DIM],
    /// `[NNUE_H1_DIM * h2_dim]`
    pub w2: Vec<f32>,
    /// `[h2_dim]`
    pub b2: Vec<f32>,
    /// `[h2_dim * NNUE_H3_DIM]`
    pub w3: Vec<f32>,
    /// `[NNUE_H3_DIM]`
    pub b3: [f32; NNUE_H3_DIM],
    /// `[NNUE_H3_DIM * NNUE_OUT_DIM]`
    pub w4: [f32; NNUE_H3_DIM * NNUE_OUT_DIM],
    /// `[NNUE_OUT_DIM]`
    pub b4: [f32; NNUE_OUT_DIM],
    pub metadata: Axv2Metadata,
}

/// Gradient accumulator matching [`AfterstateNnue`] parameter layout.
#[derive(Debug, Clone)]
pub struct AfterstateNnueGrads {
    pub in_dim: usize,
    pub h2_dim: usize,
    pub w1: Vec<f32>,
    pub b1: [f32; NNUE_H1_DIM],
    pub w2: Vec<f32>,
    pub b2: Vec<f32>,
    pub w3: Vec<f32>,
    pub b3: [f32; NNUE_H3_DIM],
    pub w4: [f32; NNUE_H3_DIM * NNUE_OUT_DIM],
    pub b4: [f32; NNUE_OUT_DIM],
}

impl AfterstateNnueGrads {
    pub fn zeros() -> Self {
        Self::zeros_for_shape(NNUE_IN_DIM, NNUE_H2_DIM)
    }

    pub fn zeros_for_shape(in_dim: usize, h2_dim: usize) -> Self {
        Self {
            in_dim,
            h2_dim,
            w1: vec![0.0; in_dim * NNUE_H1_DIM],
            b1: [0.0; NNUE_H1_DIM],
            w2: vec![0.0; NNUE_H1_DIM * h2_dim],
            b2: vec![0.0; h2_dim],
            w3: vec![0.0; h2_dim * NNUE_H3_DIM],
            b3: [0.0; NNUE_H3_DIM],
            w4: [0.0; NNUE_H3_DIM * NNUE_OUT_DIM],
            b4: [0.0; NNUE_OUT_DIM],
        }
    }

    pub fn zeros_for_model(model: &AfterstateNnue) -> Self {
        Self::zeros_for_shape(model.in_dim, model.h2_dim)
    }

    pub fn zero_out(&mut self) {
        self.w1.fill(0.0);
        self.b1.fill(0.0);
        self.w2.fill(0.0);
        self.b2.fill(0.0);
        self.w3.fill(0.0);
        self.b3.fill(0.0);
        self.w4.fill(0.0);
        self.b4.fill(0.0);
    }

    pub fn add_assign(&mut self, other: &Self) {
        for (d, &s) in self.w1.iter_mut().zip(other.w1.iter()) {
            *d += s;
        }
        for (d, &s) in self.b1.iter_mut().zip(other.b1.iter()) {
            *d += s;
        }
        for (d, &s) in self.w2.iter_mut().zip(other.w2.iter()) {
            *d += s;
        }
        for (d, &s) in self.b2.iter_mut().zip(other.b2.iter()) {
            *d += s;
        }
        for (d, &s) in self.w3.iter_mut().zip(other.w3.iter()) {
            *d += s;
        }
        for (d, &s) in self.b3.iter_mut().zip(other.b3.iter()) {
            *d += s;
        }
        for (d, &s) in self.w4.iter_mut().zip(other.w4.iter()) {
            *d += s;
        }
        for (d, &s) in self.b4.iter_mut().zip(other.b4.iter()) {
            *d += s;
        }
    }

    pub fn scale(&mut self, factor: f32) {
        for v in &mut self.w1 {
            *v *= factor;
        }
        for v in &mut self.b1 {
            *v *= factor;
        }
        for v in &mut self.w2 {
            *v *= factor;
        }
        for v in &mut self.b2 {
            *v *= factor;
        }
        for v in &mut self.w3 {
            *v *= factor;
        }
        for v in &mut self.b3 {
            *v *= factor;
        }
        for v in &mut self.w4 {
            *v *= factor;
        }
        for v in &mut self.b4 {
            *v *= factor;
        }
    }

    pub fn l2_norm(&self) -> f32 {
        let mut s = 0.0f64;
        for &v in &self.w1 {
            s += f64::from(v) * f64::from(v);
        }
        for &v in &self.b1 {
            s += f64::from(v) * f64::from(v);
        }
        for &v in &self.w2 {
            s += f64::from(v) * f64::from(v);
        }
        for &v in &self.b2 {
            s += f64::from(v) * f64::from(v);
        }
        for &v in &self.w3 {
            s += f64::from(v) * f64::from(v);
        }
        for &v in &self.b3 {
            s += f64::from(v) * f64::from(v);
        }
        for &v in &self.w4 {
            s += f64::from(v) * f64::from(v);
        }
        for &v in &self.b4 {
            s += f64::from(v) * f64::from(v);
        }
        s.sqrt() as f32
    }
}

/// Forward pass intermediate activations cached for backpropagation.
#[derive(Debug, Clone, Copy)]
pub struct ForwardCache {
    pub h2_dim: usize,
    pub z1: [f32; NNUE_H1_DIM],
    pub a1: [f32; NNUE_H1_DIM],
    pub z2: [f32; NNUE_MAX_H2_DIM],
    pub a2: [f32; NNUE_MAX_H2_DIM],
    pub z3: [f32; NNUE_H3_DIM],
    pub a3: [f32; NNUE_H3_DIM],
    pub out: AfterstateValue,
}

// Local deterministic PRNG for reproducible weight initialization (zero extra crate deps).
struct InitRng(u64);

impl InitRng {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }

    fn next_u64(&mut self) -> u64 {
        let mut z = self.0;
        self.0 = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / 16_777_216.0)
    }

    fn next_normal(&mut self) -> f32 {
        let u1 = self.next_f32().max(1e-7);
        let u2 = self.next_f32();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }
}

impl AfterstateNnue {
    /// Construct a freshly initialized v2.0 (`367 → 256 → 32 → 32 → 2`) NNUE with pessimistic
    /// value output bias (`-5.0`) and `0.5` seconds bias (`37.5 s`).
    pub fn new_random(activation: AfterstateActivation, seed: u64) -> Self {
        Self::new_random_with_config(
            AfterstateFeatureVersion::V2_0,
            NNUE_H2_DIM,
            activation,
            seed,
        )
    }

    /// Construct a freshly initialized v2.1 (`296 → 256 → h2_dim → 32 → 2`) NNUE.
    pub fn new_random_v21(h2_dim: usize, activation: AfterstateActivation, seed: u64) -> Self {
        Self::new_random_with_config(AfterstateFeatureVersion::V2_1, h2_dim, activation, seed)
    }

    /// Construct a freshly initialized NNUE with explicit `(feature_version, h2_dim, activation)`.
    /// `h2_dim` must be a multiple of 8 in `16..=NNUE_MAX_H2_DIM` (e.g. `32` or `64`).
    pub fn new_random_with_config(
        feature_version: AfterstateFeatureVersion,
        h2_dim: usize,
        activation: AfterstateActivation,
        seed: u64,
    ) -> Self {
        assert!(
            (16..=NNUE_MAX_H2_DIM).contains(&h2_dim) && h2_dim.is_multiple_of(8),
            "h2_dim must be a multiple of 8 in 16..={NNUE_MAX_H2_DIM}, got {h2_dim}"
        );
        let in_dim = feature_version.feature_dim();
        let mut rng = InitRng::new(seed);
        // Active sparse fan-in at L1 is ~45-65 features; scale He/Kaiming accordingly.
        let std1 = (2.0f32 / 48.0).sqrt() * 0.5;
        let std2 = (2.0f32 / NNUE_H1_DIM as f32).sqrt();
        let std3 = (2.0f32 / h2_dim as f32).sqrt();
        let std4 = (1.0f32 / NNUE_H3_DIM as f32).sqrt() * 0.25;

        let w1: Vec<f32> = (0..in_dim * NNUE_H1_DIM)
            .map(|_| rng.next_normal() * std1)
            .collect();
        let w2: Vec<f32> = (0..NNUE_H1_DIM * h2_dim)
            .map(|_| rng.next_normal() * std2)
            .collect();
        let w3: Vec<f32> = (0..h2_dim * NNUE_H3_DIM)
            .map(|_| rng.next_normal() * std3)
            .collect();
        let mut w4 = [0.0f32; NNUE_H3_DIM * NNUE_OUT_DIM];
        for v in &mut w4 {
            *v = rng.next_normal() * std4;
        }

        Self {
            feature_version,
            in_dim,
            h2_dim,
            activation,
            w1,
            b1: [0.0; NNUE_H1_DIM],
            w2,
            b2: vec![0.0; h2_dim],
            w3,
            b3: [0.0; NNUE_H3_DIM],
            w4,
            b4: [PESSIMISTIC_VALUE_BIAS, INITIAL_SECONDS_BIAS],
            metadata: Axv2Metadata {
                activation: activation.name().to_string(),
                feature_dim: in_dim,
                feature_version: feature_version.name().to_string(),
                h2_dim,
                feature_blocks: afterstate_feature_blocks(feature_version),
                train_rounds: 0,
                train_steps: 0,
                episodes_seen: 0,
                seed,
                note: String::new(),
            },
        }
    }

    /// Return the checkpoint's explicit named feature blocks, falling back to canonical blocks
    /// for legacy `.axv2` files serialized before `feature_blocks` metadata was introduced.
    pub fn effective_feature_blocks(&self) -> Vec<FeatureBlockDesc> {
        if self.metadata.feature_blocks.is_empty() {
            afterstate_feature_blocks(self.feature_version)
        } else {
            self.metadata.feature_blocks.clone()
        }
    }

    /// Warm-start this model from `src` by aligning input columns (`w1`) via named
    /// `feature_blocks`, zero-initializing newly added blocks, and copying matching downstream
    /// layers (`b1`, plus `w2/b2/w3/b3/w4/b4` when `h2_dim` matches).
    pub fn warm_start_from_named_blocks(&mut self, src: &Self) -> WarmStartReport {
        let dst_blocks = self.effective_feature_blocks();
        let src_blocks = src.effective_feature_blocks();
        let mut report = warm_start_w1_by_named_blocks(
            &mut self.w1,
            &dst_blocks,
            &src.w1,
            &src_blocks,
            NNUE_H1_DIM,
        );
        self.b1 = src.b1;
        if self.h2_dim == src.h2_dim {
            self.w2.copy_from_slice(&src.w2);
            self.b2.copy_from_slice(&src.b2);
            self.w3.copy_from_slice(&src.w3);
            self.b3 = src.b3;
            self.w4 = src.w4;
            self.b4 = src.b4;
            report.downstream_copied = true;
        } else {
            report.downstream_copied = false;
        }
        report
    }

    /// Total FP32 parameter count of legacy v2.0 shape (`103,554`).
    #[inline]
    pub const fn param_count() -> usize {
        NNUE_PARAM_COUNT
    }

    /// Total FP32 parameter count of this model instance.
    #[inline]
    pub const fn instance_param_count(&self) -> usize {
        nnue_param_count(self.in_dim, self.h2_dim)
    }

    /// Total FP32 weights size in bytes of legacy v2.0 shape (`~404.5 KiB`).
    #[inline]
    pub const fn fp32_weight_bytes() -> usize {
        NNUE_FP32_BYTES
    }

    /// Total FP32 weights size in bytes of this model instance.
    #[inline]
    pub const fn instance_fp32_weight_bytes(&self) -> usize {
        self.instance_param_count() * std::mem::size_of::<f32>()
    }

    /// Pre-accumulate the static 4 blocks once per craft into a `1 KiB` (`256 × f32`) hidden base.
    #[inline]
    pub fn prepare_static(&self, ctx: &AfterstateStaticContext) -> StaticHiddenAcc {
        let mut acc = StaticHiddenAcc { h1: self.b1 };
        dispatch_simd(SparseAcc256Op {
            w1: &self.w1,
            entries: ctx.static_features.as_slice(),
            h1: &mut acc.h1,
        });
        acc
    }

    /// Fast single-leaf SIMD evaluation from pre-accumulated `1 KiB` static base + dynamic sparse
    /// features (single runtime ISA dispatch per leaf, zero heap allocations).
    #[inline]
    pub fn eval_sparse(
        &self,
        static_acc: &StaticHiddenAcc,
        dyn_features: &DynamicSparseFeatures,
    ) -> AfterstateValue {
        dispatch_simd(EvalSparseOp {
            model: self,
            static_acc,
            dyn_entries: dyn_features.as_slice(),
        })
    }

    /// Reference dense forward pass over all `self.in_dim` features (for exact numerical parity tests).
    pub fn eval_dense(&self, features: &[f32]) -> AfterstateValue {
        debug_assert_eq!(features.len(), self.in_dim);
        let h2_dim = self.h2_dim;
        let mut h1 = self.b1;
        for (i, &x) in features.iter().take(self.in_dim).enumerate() {
            if x != 0.0 {
                let row = &self.w1[i * NNUE_H1_DIM..(i + 1) * NNUE_H1_DIM];
                for j in 0..NNUE_H1_DIM {
                    h1[j] += x * row[j];
                }
            }
        }

        let mut h2_buf = [0.0f32; NNUE_MAX_H2_DIM];
        let h2 = &mut h2_buf[..h2_dim];
        h2.copy_from_slice(&self.b2);
        for (i, &z) in h1.iter().enumerate() {
            let a = self.activation.eval_scalar(z);
            if a != 0.0 {
                let row = &self.w2[i * h2_dim..(i + 1) * h2_dim];
                for j in 0..h2_dim {
                    h2[j] += a * row[j];
                }
            }
        }

        let mut h3 = self.b3;
        for (i, &z) in h2.iter().enumerate() {
            let a = self.activation.eval_scalar(z);
            if a != 0.0 {
                let row = &self.w3[i * NNUE_H3_DIM..(i + 1) * NNUE_H3_DIM];
                for j in 0..NNUE_H3_DIM {
                    h3[j] += a * row[j];
                }
            }
        }

        let mut o0 = self.b4[0];
        let mut o1 = self.b4[1];
        for (i, &z) in h3.iter().enumerate() {
            let a = self.activation.eval_scalar(z);
            if a != 0.0 {
                o0 += a * self.w4[i * NNUE_OUT_DIM];
                o1 += a * self.w4[i * NNUE_OUT_DIM + 1];
            }
        }

        decode_outputs(o0, o1)
    }

    /// Training forward pass from a combined sparse feature slice `(static + dynamic)`,
    /// returning cached pre-activations and activations for backpropagation.
    pub fn forward_train_sparse(&self, features: &[SparseFeature]) -> ForwardCache {
        let h2_dim = self.h2_dim;
        let mut z1 = self.b1;
        for e in features {
            let row =
                &self.w1[usize::from(e.idx) * NNUE_H1_DIM..(usize::from(e.idx) + 1) * NNUE_H1_DIM];
            let v = e.val;
            for j in 0..NNUE_H1_DIM {
                z1[j] += v * row[j];
            }
        }

        let mut a1 = [0.0f32; NNUE_H1_DIM];
        let mut z2 = [0.0f32; NNUE_MAX_H2_DIM];
        z2[..h2_dim].copy_from_slice(&self.b2);
        for i in 0..NNUE_H1_DIM {
            let a = self.activation.eval_scalar(z1[i]);
            a1[i] = a;
            if a != 0.0 {
                let row = &self.w2[i * h2_dim..(i + 1) * h2_dim];
                for j in 0..h2_dim {
                    z2[j] += a * row[j];
                }
            }
        }

        let mut a2 = [0.0f32; NNUE_MAX_H2_DIM];
        let mut z3 = self.b3;
        for i in 0..h2_dim {
            let a = self.activation.eval_scalar(z2[i]);
            a2[i] = a;
            if a != 0.0 {
                let row = &self.w3[i * NNUE_H3_DIM..(i + 1) * NNUE_H3_DIM];
                for j in 0..NNUE_H3_DIM {
                    z3[j] += a * row[j];
                }
            }
        }

        let mut a3 = [0.0f32; NNUE_H3_DIM];
        let mut o0 = self.b4[0];
        let mut o1 = self.b4[1];
        for i in 0..NNUE_H3_DIM {
            let a = self.activation.eval_scalar(z3[i]);
            a3[i] = a;
            if a != 0.0 {
                o0 += a * self.w4[i * NNUE_OUT_DIM];
                o1 += a * self.w4[i * NNUE_OUT_DIM + 1];
            }
        }

        ForwardCache {
            h2_dim,
            z1,
            a1,
            z2,
            a2,
            z3,
            a3,
            out: decode_outputs(o0, o1),
        }
    }

    /// Backpropagate loss gradients `(d_o0, d_o1)` with respect to raw logits `(o1, o2)` and
    /// accumulate into `grads` using sparse input indices.
    pub fn backward_accumulate_sparse(
        &self,
        features: &[SparseFeature],
        cache: &ForwardCache,
        d_o0: f32,
        d_o1: f32,
        grads: &mut AfterstateNnueGrads,
    ) {
        let h2_dim = self.h2_dim;
        debug_assert_eq!(grads.in_dim, self.in_dim);
        debug_assert_eq!(grads.h2_dim, h2_dim);

        // Layer 4: [32 -> 2]
        grads.b4[0] += d_o0;
        grads.b4[1] += d_o1;
        let mut d_z3 = [0.0f32; NNUE_H3_DIM];
        for (i, dz3_slot) in d_z3.iter_mut().enumerate() {
            let a = cache.a3[i];
            if a != 0.0 {
                grads.w4[i * NNUE_OUT_DIM] += a * d_o0;
                grads.w4[i * NNUE_OUT_DIM + 1] += a * d_o1;
            }
            let d_a3 = self.w4[i * NNUE_OUT_DIM] * d_o0 + self.w4[i * NNUE_OUT_DIM + 1] * d_o1;
            *dz3_slot = d_a3 * self.activation.deriv_scalar(cache.z3[i]);
        }

        // Layer 3: [h2_dim -> 32]
        for (gb, &dz) in grads.b3.iter_mut().zip(d_z3.iter()) {
            *gb += dz;
        }
        let mut d_z2_buf = [0.0f32; NNUE_MAX_H2_DIM];
        let d_z2 = &mut d_z2_buf[..h2_dim];
        for (i, dz2_slot) in d_z2.iter_mut().enumerate() {
            let a = cache.a2[i];
            let w_row = &self.w3[i * NNUE_H3_DIM..(i + 1) * NNUE_H3_DIM];
            let g_row = &mut grads.w3[i * NNUE_H3_DIM..(i + 1) * NNUE_H3_DIM];
            let mut d_a2 = 0.0f32;
            for j in 0..NNUE_H3_DIM {
                let dz = d_z3[j];
                d_a2 += w_row[j] * dz;
                if a != 0.0 {
                    g_row[j] += a * dz;
                }
            }
            *dz2_slot = d_a2 * self.activation.deriv_scalar(cache.z2[i]);
        }

        // Layer 2: [256 -> h2_dim]
        for (gb, &dz) in grads.b2.iter_mut().zip(d_z2.iter()) {
            *gb += dz;
        }
        let mut d_z1 = [0.0f32; NNUE_H1_DIM];
        for (i, dz1_slot) in d_z1.iter_mut().enumerate() {
            let a = cache.a1[i];
            let deriv = self.activation.deriv_scalar(cache.z1[i]);
            let w_row = &self.w2[i * h2_dim..(i + 1) * h2_dim];
            let g_row = &mut grads.w2[i * h2_dim..(i + 1) * h2_dim];
            if a != 0.0 || deriv != 0.0 {
                let mut d_a1 = 0.0f32;
                for j in 0..h2_dim {
                    let dz = d_z2[j];
                    d_a1 += w_row[j] * dz;
                    if a != 0.0 {
                        g_row[j] += a * dz;
                    }
                }
                *dz1_slot = d_a1 * deriv;
            }
        }

        // Layer 1: sparse [in_dim -> 256]
        for (gb, &dz) in grads.b1.iter_mut().zip(d_z1.iter()) {
            *gb += dz;
        }
        for e in features {
            let v = e.val;
            let g_row = &mut grads.w1
                [usize::from(e.idx) * NNUE_H1_DIM..(usize::from(e.idx) + 1) * NNUE_H1_DIM];
            for (gw, &dz) in g_row.iter_mut().zip(d_z1.iter()) {
                *gw += v * dz;
            }
        }
    }

    /// Compute exact AVI loss `BCE(V_craft, target_v) + 0.05 * MSE(Seconds / 75, target_s / 75)`
    /// and its analytical gradients `(loss_total, loss_v, loss_s, d_o0, d_o1)`.
    #[inline]
    pub fn compute_avi_loss_and_grad(
        out: AfterstateValue,
        target_v: f32,
        target_seconds: f32,
    ) -> (f32, f32, f32, f32, f32) {
        let y = target_v.clamp(0.0, 1.0);
        // Numerically stable BCE with logits: max(o, 0) - o*y + ln(1 + exp(-|o|))
        let o0 = out.raw_v_logit;
        let loss_v = o0.max(0.0) - o0 * y + (-o0.abs()).exp().ln_1p();
        let d_o0 = out.v_craft - y;

        let target_s_norm = (target_seconds / NNUE_SECONDS_SCALE).clamp(0.0, 2.5);
        let diff_s = out.raw_s_norm - target_s_norm;
        let loss_s = diff_s * diff_s;
        let d_o1 = 0.05 * 2.0 * diff_s;

        let total = loss_v + 0.05 * loss_s;
        (total, loss_v, loss_s, d_o0, d_o1)
    }

    /// Serialize to independent experimental `AXV2` binary format with SHA-256 integrity trailer.
    /// Legacy `v2.0` (`367d / h2=32 / Relu|Screlu`) writes `version=1` for full backwards compat;
    /// `v2.1` or non-legacy shapes/activations write `version=2` with explicit `feature_version` in `reserved0`.
    pub fn to_bytes(&self) -> Result<Vec<u8>, String> {
        let mut meta = self.metadata.clone();
        meta.activation = self.activation.name().to_string();
        meta.feature_dim = self.in_dim;
        meta.feature_version = self.feature_version.name().to_string();
        meta.h2_dim = self.h2_dim;
        if meta.feature_blocks.is_empty() {
            meta.feature_blocks = afterstate_feature_blocks(self.feature_version);
        }
        let meta_bytes =
            serde_json::to_vec(&meta).map_err(|e| format!("serialize axv2 metadata: {e}"))?;

        let is_legacy_v1 = self.feature_version == AfterstateFeatureVersion::V2_0
            && self.in_dim == NNUE_IN_DIM
            && self.h2_dim == NNUE_H2_DIM
            && matches!(
                self.activation,
                AfterstateActivation::Relu | AfterstateActivation::Screlu
            );
        let fmt_version = if is_legacy_v1 {
            AXV2_FORMAT_VERSION
        } else {
            AXV2_FORMAT_VERSION_V21
        };
        let feat_ver_field = if is_legacy_v1 {
            0u32
        } else {
            self.feature_version.id()
        };
        let fp32_bytes = self.instance_fp32_weight_bytes();

        let total_cap = 44 + meta_bytes.len() + fp32_bytes + 32;
        let mut buf = Vec::with_capacity(total_cap);
        buf.extend_from_slice(&AXV2_MAGIC);
        buf.extend_from_slice(&fmt_version.to_le_bytes());
        buf.extend_from_slice(&(self.in_dim as u32).to_le_bytes());
        buf.extend_from_slice(&(NNUE_H1_DIM as u32).to_le_bytes());
        buf.extend_from_slice(&(self.h2_dim as u32).to_le_bytes());
        buf.extend_from_slice(&(NNUE_H3_DIM as u32).to_le_bytes());
        buf.extend_from_slice(&(NNUE_OUT_DIM as u32).to_le_bytes());
        buf.extend_from_slice(&self.activation.id().to_le_bytes());
        buf.extend_from_slice(&feat_ver_field.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&(meta_bytes.len() as u32).to_le_bytes());
        buf.extend_from_slice(&meta_bytes);

        let write_slice = |dst: &mut Vec<u8>, src: &[f32]| {
            for &v in src {
                dst.extend_from_slice(&v.to_le_bytes());
            }
        };
        write_slice(&mut buf, &self.w1);
        write_slice(&mut buf, &self.b1);
        write_slice(&mut buf, &self.w2);
        write_slice(&mut buf, &self.b2);
        write_slice(&mut buf, &self.w3);
        write_slice(&mut buf, &self.b3);
        write_slice(&mut buf, &self.w4);
        write_slice(&mut buf, &self.b4);

        let digest = Sha256::digest(&buf);
        buf.extend_from_slice(&digest);
        Ok(buf)
    }

    /// Deserialize and verify an `AXV2` checkpoint buffer (supports both legacy `v2.0` `version=1`
    /// checkpoints such as `exp_b1_relu_8000r.axv2` AND `v2.1` `version=2` checkpoints with
    /// `h2=64` and `LeakyRelu`).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 44 + 32 {
            return Err("AXV2 checkpoint truncated".to_string());
        }
        if bytes[0..4] != AXV2_MAGIC {
            return Err(format!("invalid AXV2 magic: {:?}", &bytes[0..4]));
        }

        let payload_end = bytes.len() - 32;
        let expected_sha = &bytes[payload_end..];
        let actual_sha = Sha256::digest(&bytes[..payload_end]);
        if actual_sha.as_slice() != expected_sha {
            return Err("AXV2 SHA-256 checksum mismatch".to_string());
        }

        let read_u32 = |off: usize| -> u32 {
            u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
        };
        let version = read_u32(4);
        if version != AXV2_FORMAT_VERSION && version != AXV2_FORMAT_VERSION_V21 {
            return Err(format!("unsupported AXV2 version: {version}"));
        }
        let in_dim = read_u32(8) as usize;
        let h1_dim = read_u32(12) as usize;
        let h2_dim = read_u32(16) as usize;
        let h3_dim = read_u32(20) as usize;
        let out_dim = read_u32(24) as usize;
        let act_id = read_u32(28);
        let feat_ver_id = read_u32(32);
        let meta_len = read_u32(40) as usize;

        if h1_dim != NNUE_H1_DIM || h3_dim != NNUE_H3_DIM || out_dim != NNUE_OUT_DIM {
            return Err(format!(
                "AXV2 unsupported layer dims: h1={h1_dim} h3={h3_dim} out={out_dim} (expected 256/32/2)"
            ));
        }
        if !(16..=NNUE_MAX_H2_DIM).contains(&h2_dim) || !h2_dim.is_multiple_of(8) {
            return Err(format!(
                "AXV2 unsupported h2_dim={h2_dim} (expected multiple of 8 in 16..={NNUE_MAX_H2_DIM})"
            ));
        }
        let feature_version = if version == AXV2_FORMAT_VERSION {
            if in_dim != NNUE_IN_DIM {
                return Err(format!(
                    "AXV2 v1 expects in_dim={NNUE_IN_DIM}, got {in_dim}"
                ));
            }
            AfterstateFeatureVersion::V2_0
        } else {
            let fv = AfterstateFeatureVersion::from_id(feat_ver_id)
                .ok_or_else(|| format!("unknown AXV2 feature_version id: {feat_ver_id}"))?;
            if in_dim != fv.feature_dim() {
                return Err(format!(
                    "AXV2 v2 feature_version {} expects in_dim={}, got {in_dim}",
                    fv.name(),
                    fv.feature_dim()
                ));
            }
            fv
        };
        let activation = AfterstateActivation::from_id(act_id)
            .ok_or_else(|| format!("unknown AXV2 activation id: {act_id}"))?;

        let expected_fp32_bytes = nnue_param_count(in_dim, h2_dim) * std::mem::size_of::<f32>();
        let weights_start = 44usize
            .checked_add(meta_len)
            .ok_or_else(|| "AXV2 metadata length overflow".to_string())?;
        if weights_start + expected_fp32_bytes != payload_end {
            return Err(format!(
                "AXV2 payload size mismatch: expected {} bytes of weights, got {}",
                expected_fp32_bytes,
                payload_end.saturating_sub(weights_start)
            ));
        }

        let mut metadata: Axv2Metadata = if meta_len > 0 {
            serde_json::from_slice(&bytes[44..weights_start])
                .map_err(|e| format!("parse AXV2 metadata: {e}"))?
        } else {
            Axv2Metadata::default()
        };
        if metadata.feature_version.is_empty() {
            metadata.feature_version = feature_version.name().to_string();
        }
        if metadata.h2_dim == 0 {
            metadata.h2_dim = h2_dim;
        }
        if metadata.feature_blocks.is_empty() {
            metadata.feature_blocks = afterstate_feature_blocks(feature_version);
        }

        let mut cursor = weights_start;
        let mut read_f32s = |count: usize| -> Result<Vec<f32>, String> {
            let mut out = Vec::with_capacity(count);
            for _ in 0..count {
                let v = f32::from_le_bytes([
                    bytes[cursor],
                    bytes[cursor + 1],
                    bytes[cursor + 2],
                    bytes[cursor + 3],
                ]);
                if !v.is_finite() {
                    return Err("AXV2 contains non-finite weight".to_string());
                }
                out.push(v);
                cursor += 4;
            }
            Ok(out)
        };

        let w1 = read_f32s(in_dim * NNUE_H1_DIM)?;
        let b1_vec = read_f32s(NNUE_H1_DIM)?;
        let w2 = read_f32s(NNUE_H1_DIM * h2_dim)?;
        let b2 = read_f32s(h2_dim)?;
        let w3 = read_f32s(h2_dim * NNUE_H3_DIM)?;
        let b3_vec = read_f32s(NNUE_H3_DIM)?;
        let w4_vec = read_f32s(NNUE_H3_DIM * NNUE_OUT_DIM)?;
        let b4_vec = read_f32s(NNUE_OUT_DIM)?;

        let mut b1 = [0.0f32; NNUE_H1_DIM];
        b1.copy_from_slice(&b1_vec);
        let mut b3 = [0.0f32; NNUE_H3_DIM];
        b3.copy_from_slice(&b3_vec);
        let mut w4 = [0.0f32; NNUE_H3_DIM * NNUE_OUT_DIM];
        w4.copy_from_slice(&w4_vec);
        let mut b4 = [0.0f32; NNUE_OUT_DIM];
        b4.copy_from_slice(&b4_vec);

        Ok(Self {
            feature_version,
            in_dim,
            h2_dim,
            activation,
            w1,
            b1,
            w2,
            b2,
            w3,
            b3,
            w4,
            b4,
            metadata,
        })
    }

    pub fn save_to_file(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .map_err(|e| format!("create dir {}: {e}", parent.display()))?;
        }
        let bytes = self.to_bytes()?;
        let mut f =
            fs::File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
        f.write_all(&bytes)
            .map_err(|e| format!("write {}: {e}", path.display()))?;
        Ok(())
    }

    pub fn load_from_file(path: &Path) -> Result<Self, String> {
        let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        Self::from_bytes(&bytes)
    }
}

#[inline(always)]
fn decode_outputs(o0: f32, o1: f32) -> AfterstateValue {
    AfterstateValue {
        v_craft: sigmoid_scalar(o0),
        seconds: (o1 * NNUE_SECONDS_SCALE).max(NNUE_MIN_SECONDS),
        raw_v_logit: o0,
        raw_s_norm: o1,
    }
}

// ============================================================================
// Runtime Multi-ISA SIMD Kernels (`pulp` AVX-512 / AVX2+FMA / NEON + `wide` SSE2)
// ============================================================================

struct SparseAcc256Op<'a> {
    w1: &'a [f32],
    entries: &'a [SparseFeature],
    h1: &'a mut [f32; NNUE_H1_DIM],
}

impl SimdDispatchOp for SparseAcc256Op<'_> {
    type Output = ();

    #[inline(always)]
    fn run_simd<S: Simd>(self, simd: S) {
        let (dst, _) = S::as_mut_simd_f32s(self.h1.as_mut_slice());
        for e in self.entries {
            let row =
                &self.w1[usize::from(e.idx) * NNUE_H1_DIM..(usize::from(e.idx) + 1) * NNUE_H1_DIM];
            let (src, _) = S::as_simd_f32s(row);
            if (e.val - 1.0).abs() <= 1e-7 {
                for (d, &s) in dst.iter_mut().zip(src.iter()) {
                    *d = simd.add_f32s(*d, s);
                }
            } else {
                let v = simd.splat_f32s(e.val);
                for (d, &s) in dst.iter_mut().zip(src.iter()) {
                    *d = simd.mul_add_e_f32s(s, v, *d);
                }
            }
        }
    }

    #[inline(always)]
    fn run_sse2(self) {
        for e in self.entries {
            let row =
                &self.w1[usize::from(e.idx) * NNUE_H1_DIM..(usize::from(e.idx) + 1) * NNUE_H1_DIM];
            let v = f32x4::splat(e.val);
            let mut j = 0usize;
            while j < NNUE_H1_DIM {
                let d = f32x4::from([self.h1[j], self.h1[j + 1], self.h1[j + 2], self.h1[j + 3]]);
                let s = f32x4::from([row[j], row[j + 1], row[j + 2], row[j + 3]]);
                let out: [f32; 4] = s.mul_add(v, d).into();
                self.h1[j..j + 4].copy_from_slice(&out);
                j += 4;
            }
        }
    }
}

struct EvalSparseOp<'a> {
    model: &'a AfterstateNnue,
    static_acc: &'a StaticHiddenAcc,
    dyn_entries: &'a [SparseFeature],
}

#[inline(always)]
fn eval_act_simd<S: Simd>(simd: S, act: AfterstateActivation, x: S::f32s) -> S::f32s {
    let zero = simd.splat_f32s(0.0);
    match act {
        AfterstateActivation::Relu => simd.max_f32s(x, zero),
        AfterstateActivation::Screlu => {
            let clamped = simd.min_f32s(simd.max_f32s(x, zero), simd.splat_f32s(1.0));
            simd.mul_f32s(clamped, clamped)
        }
        AfterstateActivation::LeakyRelu => {
            let alpha = simd.splat_f32s(LEAKY_RELU_ALPHA);
            let pos = simd.max_f32s(x, zero);
            let neg = simd.min_f32s(x, zero);
            simd.mul_add_e_f32s(neg, alpha, pos)
        }
    }
}

impl SimdDispatchOp for EvalSparseOp<'_> {
    type Output = AfterstateValue;

    #[inline(always)]
    fn run_simd<S: Simd>(self, simd: S) -> AfterstateValue {
        let m = self.model;
        let act = m.activation;
        let h2_dim = m.h2_dim;

        // 1. Copy 1 KiB static base + sparse dynamic accumulation (L1: ~20-45 active features -> 256)
        let mut h1 = self.static_acc.h1;
        {
            let (dst, _) = S::as_mut_simd_f32s(h1.as_mut_slice());
            for e in self.dyn_entries {
                let row =
                    &m.w1[usize::from(e.idx) * NNUE_H1_DIM..(usize::from(e.idx) + 1) * NNUE_H1_DIM];
                let (src, _) = S::as_simd_f32s(row);
                if (e.val - 1.0).abs() <= 1e-7 {
                    for (d, &s) in dst.iter_mut().zip(src.iter()) {
                        *d = simd.add_f32s(*d, s);
                    }
                } else {
                    let v = simd.splat_f32s(e.val);
                    for (d, &s) in dst.iter_mut().zip(src.iter()) {
                        *d = simd.mul_add_e_f32s(s, v, *d);
                    }
                }
            }
            // In-place activation on h1 (no exp, no LayerNorm)
            for d in dst.iter_mut() {
                *d = eval_act_simd(simd, act, *d);
            }
        }

        // 2. Layer 2: [256 -> h2_dim] with zero-skipping & zero horizontal reduction
        let mut h2_buf = [0.0f32; NNUE_MAX_H2_DIM];
        let h2 = &mut h2_buf[..h2_dim];
        h2.copy_from_slice(&m.b2);
        {
            let (dst2, dst2_tail) = S::as_mut_simd_f32s(h2);
            for (i, &a) in h1.iter().enumerate() {
                if a != 0.0 {
                    let av = simd.splat_f32s(a);
                    let row = &m.w2[i * h2_dim..(i + 1) * h2_dim];
                    let (src, src_tail) = S::as_simd_f32s(row);
                    for (d, &s) in dst2.iter_mut().zip(src.iter()) {
                        *d = simd.mul_add_e_f32s(s, av, *d);
                    }
                    for (d, &s) in dst2_tail.iter_mut().zip(src_tail.iter()) {
                        *d += a * s;
                    }
                }
            }
            for d in dst2.iter_mut() {
                *d = eval_act_simd(simd, act, *d);
            }
            for d in dst2_tail.iter_mut() {
                *d = act.eval_scalar(*d);
            }
        }

        // 3. Layer 3: [h2_dim -> 32] with zero-skipping & zero horizontal reduction
        let mut h3 = m.b3;
        {
            let (dst3, _) = S::as_mut_simd_f32s(h3.as_mut_slice());
            for (i, &a) in h2.iter().enumerate() {
                if a != 0.0 {
                    let av = simd.splat_f32s(a);
                    let row = &m.w3[i * NNUE_H3_DIM..(i + 1) * NNUE_H3_DIM];
                    let (src, _) = S::as_simd_f32s(row);
                    for (d, &s) in dst3.iter_mut().zip(src.iter()) {
                        *d = simd.mul_add_e_f32s(s, av, *d);
                    }
                }
            }
            for d in dst3.iter_mut() {
                *d = eval_act_simd(simd, act, *d);
            }
        }

        // 4. Layer 4: [32 -> 2]
        let mut o0 = m.b4[0];
        let mut o1 = m.b4[1];
        for (i, &a) in h3.iter().enumerate() {
            if a != 0.0 {
                o0 += a * m.w4[i * NNUE_OUT_DIM];
                o1 += a * m.w4[i * NNUE_OUT_DIM + 1];
            }
        }

        decode_outputs(o0, o1)
    }

    #[inline(always)]
    fn run_sse2(self) -> AfterstateValue {
        let m = self.model;
        let act = m.activation;
        let h2_dim = m.h2_dim;

        let mut h1 = self.static_acc.h1;
        for e in self.dyn_entries {
            let row =
                &m.w1[usize::from(e.idx) * NNUE_H1_DIM..(usize::from(e.idx) + 1) * NNUE_H1_DIM];
            let v = f32x4::splat(e.val);
            let mut j = 0usize;
            while j < NNUE_H1_DIM {
                let d = f32x4::from([h1[j], h1[j + 1], h1[j + 2], h1[j + 3]]);
                let s = f32x4::from([row[j], row[j + 1], row[j + 2], row[j + 3]]);
                let out: [f32; 4] = s.mul_add(v, d).into();
                h1[j..j + 4].copy_from_slice(&out);
                j += 4;
            }
        }

        let mut h2_buf = [0.0f32; NNUE_MAX_H2_DIM];
        let h2 = &mut h2_buf[..h2_dim];
        h2.copy_from_slice(&m.b2);
        for (i, &z) in h1.iter().enumerate() {
            let a = act.eval_scalar(z);
            if a != 0.0 {
                let av = f32x4::splat(a);
                let row = &m.w2[i * h2_dim..(i + 1) * h2_dim];
                let mut j = 0usize;
                while j < h2_dim {
                    let d = f32x4::from([h2[j], h2[j + 1], h2[j + 2], h2[j + 3]]);
                    let s = f32x4::from([row[j], row[j + 1], row[j + 2], row[j + 3]]);
                    let out: [f32; 4] = s.mul_add(av, d).into();
                    h2[j..j + 4].copy_from_slice(&out);
                    j += 4;
                }
            }
        }

        let mut h3 = m.b3;
        for (i, &z) in h2.iter().enumerate() {
            let a = act.eval_scalar(z);
            if a != 0.0 {
                let av = f32x4::splat(a);
                let row = &m.w3[i * NNUE_H3_DIM..(i + 1) * NNUE_H3_DIM];
                let mut j = 0usize;
                while j < NNUE_H3_DIM {
                    let d = f32x4::from([h3[j], h3[j + 1], h3[j + 2], h3[j + 3]]);
                    let s = f32x4::from([row[j], row[j + 1], row[j + 2], row[j + 3]]);
                    let out: [f32; 4] = s.mul_add(av, d).into();
                    h3[j..j + 4].copy_from_slice(&out);
                    j += 4;
                }
            }
        }

        let mut o0 = m.b4[0];
        let mut o1 = m.b4[1];
        for (i, &z) in h3.iter().enumerate() {
            let a = act.eval_scalar(z);
            if a != 0.0 {
                o0 += a * m.w4[i * NNUE_OUT_DIM];
                o1 += a * m.w4[i * NNUE_OUT_DIM + 1];
            }
        }

        decode_outputs(o0, o1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_afterstate_feature_blocks_cover_exact_dimensions() {
        for ver in [
            AfterstateFeatureVersion::V2_0,
            AfterstateFeatureVersion::V2_1,
        ] {
            let blocks = afterstate_feature_blocks(ver);
            let mut cursor = 0usize;
            for b in &blocks {
                assert_eq!(
                    b.offset, cursor,
                    "block {} offset mismatch in {:?}",
                    b.name, ver
                );
                assert!(b.dim > 0, "block {} has zero dim", b.name);
                cursor += b.dim;
            }
            assert_eq!(cursor, ver.feature_dim());
        }
    }

    #[test]
    fn axv2_backwards_compat_loads_legacy_metadata_without_feature_blocks() {
        let model =
            AfterstateNnue::new_random_v21(NNUE_H2_DIM_V21, AfterstateActivation::LeakyRelu, 101);
        // Simulate an older .axv2 checkpoint whose JSON header omits `feature_blocks`.
        let mut bytes = model.to_bytes().expect("serialize");
        let meta_len = u32::from_le_bytes([bytes[40], bytes[41], bytes[42], bytes[43]]) as usize;
        let mut meta_val: serde_json::Value =
            serde_json::from_slice(&bytes[44..44 + meta_len]).expect("parse json");
        meta_val.as_object_mut().unwrap().remove("feature_blocks");
        let stripped_meta = serde_json::to_vec(&meta_val).expect("re-serialize");
        let payload_end = bytes.len() - 32;
        let weights = bytes[44 + meta_len..payload_end].to_vec();
        let mut legacy = Vec::new();
        legacy.extend_from_slice(&bytes[..40]);
        legacy.extend_from_slice(&(stripped_meta.len() as u32).to_le_bytes());
        legacy.extend_from_slice(&stripped_meta);
        legacy.extend_from_slice(&weights);
        let digest = Sha256::digest(&legacy);
        legacy.extend_from_slice(&digest);
        bytes = legacy;

        let loaded = AfterstateNnue::from_bytes(&bytes).expect("load legacy axv2");
        assert_eq!(
            loaded.metadata.feature_blocks,
            afterstate_feature_blocks(AfterstateFeatureVersion::V2_1)
        );
        assert_eq!(loaded.w1, model.w1);
    }

    #[test]
    fn axv2_named_block_warm_start_migrates_cross_dim_and_zero_inits_new_blocks() {
        let src = AfterstateNnue::new_random_with_config(
            AfterstateFeatureVersion::V2_0,
            NNUE_H2_DIM_V21,
            AfterstateActivation::LeakyRelu,
            2027,
        );
        let mut dst = AfterstateNnue::new_random_with_config(
            AfterstateFeatureVersion::V2_1,
            NNUE_H2_DIM_V21,
            AfterstateActivation::LeakyRelu,
            9999,
        );
        let rep = dst.warm_start_from_named_blocks(&src);
        assert!(rep.downstream_copied);
        // Shared static [0..75) + qual_ratio(11) + inner_quiet(11) + combo(2) + flags(9) + finish_flags(5) + sentinels(4) = 117 dims
        assert_eq!(rep.copied_dims, 117);
        assert_eq!(rep.zero_init_dims, 296 - 117);
        assert!(rep.copied_blocks.contains(&"static_orb_table".to_string()));
        assert!(rep.copied_blocks.contains(&"dyn_sentinels".to_string()));
        assert!(
            rep.zero_init_blocks
                .contains(&"dyn_g11_previews".to_string())
        );

        // Verify exact row copy on a shifted shared block (dyn_sentinels: 363 -> 265)
        for k in 0..4 {
            let s_row = &src.w1
                [(OFF_DYN_SENTINELS + k) * NNUE_H1_DIM..(OFF_DYN_SENTINELS + k + 1) * NNUE_H1_DIM];
            let d_row = &dst.w1
                [(OFF_V21_SENTINELS + k) * NNUE_H1_DIM..(OFF_V21_SENTINELS + k + 1) * NNUE_H1_DIM];
            assert_eq!(d_row, s_row);
        }
        // Verify newly introduced block (dyn_g11_previews) is strictly zero-initialized
        for k in 0..10 {
            let d_row = &dst.w1[(OFF_V21_G11_PREVIEWS + k) * NNUE_H1_DIM
                ..(OFF_V21_G11_PREVIEWS + k + 1) * NNUE_H1_DIM];
            assert!(d_row.iter().all(|&v| v == 0.0));
        }

        // Also test custom wider schema migration (e.g. appending a brand-new block onto existing schema)
        let src_blocks = vec![
            FeatureBlockDesc::new("blk_a", 0, 2),
            FeatureBlockDesc::new("blk_b", 2, 3),
        ];
        let dst_blocks = vec![
            FeatureBlockDesc::new("blk_b", 0, 3),
            FeatureBlockDesc::new("blk_new", 3, 2),
            FeatureBlockDesc::new("blk_a", 5, 2),
        ];
        let h1 = 4usize;
        let src_w1: Vec<f32> = (1..=5 * h1).map(|i| i as f32).collect();
        let mut dst_w1 = vec![99.0f32; 7 * h1];
        let rep2 =
            warm_start_w1_by_named_blocks(&mut dst_w1, &dst_blocks, &src_w1, &src_blocks, h1);
        assert_eq!(rep2.copied_dims, 5);
        assert_eq!(rep2.zero_init_dims, 2);
        assert_eq!(&dst_w1[0..3 * h1], &src_w1[2 * h1..5 * h1]);
        assert!(dst_w1[3 * h1..5 * h1].iter().all(|&v| v == 0.0));
        assert_eq!(&dst_w1[5 * h1..7 * h1], &src_w1[0..2 * h1]);
    }
}
