#![forbid(unsafe_code)]

//! Lightweight Pre-state Policy Network (`PiTiny`: `256 → 96 → 48 → 38`, `LeakyReLU(0.01)`)
//! for Route 4 Hybrid MCTS (`Pre-state π(a|x,c) + Afterstate V_as(x',τ)`).
//!
//! ## Architecture & Cache Budget
//! - Input: `256`-dim compact Pre-state `features_v2` (`61` root-static dims folded once per craft
//!   into `384 B` = `96 × f32` L1D-resident accumulator; `~40–55` dynamic nonzeros per decision node).
//! - Layers: `256 → 96 → 48 → 38` (`31,190` FP32 params ≈ `121.84 KiB`).
//!   Combined with `AfterstateNnue` v2.1 (`369.6 KiB` FP32), both models total **`491.4 KiB`**,
//!   fitting strictly inside mainstream `512 KiB` L2 cache in pure FP32 with zero FP16 unpack cost.
//! - Activation: `LeakyReLU(0.01)` on hidden layers `H1` and `H2`; raw action logits on `H3`.
//! - Execution: 100% `#![forbid(unsafe_code)]` runtime multi-ISA SIMD dispatch via `pulp`
//!   (`AVX-512` / `AVX2+FMA` / `ARM64 NEON`) + `wide::f32x4` SSE2/scalar fallback.
//! - Checkpoint format: `.pxv2` (`PXV2` magic + JSON metadata + LE FP32 weights + SHA-256 trailer).

use std::fs;
use std::io::Write;
use std::path::Path;

use craft_sim::{EXPERT_ACTION_COUNT, ExpertAction};
use pulp::Simd;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use wide::f32x4;

use crate::features_v2::{
    ICXV_FEATURE_DIM_V2, SparseFeatureVecV2, StaticFeatureContextV2, V2_DIM_BUFFS_COMBO,
    V2_DIM_CHARGES_FLAGS, V2_DIM_CONDITIONING, V2_DIM_DENSE_CONTEXT, V2_DIM_ENDGAME_G9,
    V2_DIM_ENDGAME_G10, V2_DIM_GS_AND_INNO, V2_DIM_ORB_CURRENT, V2_DIM_ORB_NEXT, V2_DIM_ORB_STATIC,
    V2_DIM_SKILL_PREVIEW_G11, V2_DIM_TENT_CP, V2_DIM_TENT_DURABILITY, V2_DIM_TENT_MM,
    V2_DIM_TENT_REM_PROGRESS, V2_DIM_TENT_REM_Q_T1, V2_DIM_TENT_REM_Q_T2, V2_DIM_TENT_REM_QUALITY,
    V2_DIM_UNLOCK_LEVELS, V2_OFF_BUFFS_COMBO, V2_OFF_CHARGES_FLAGS, V2_OFF_CONDITIONING,
    V2_OFF_DENSE_CONTEXT, V2_OFF_ENDGAME_G9, V2_OFF_ENDGAME_G10, V2_OFF_GS_AND_INNO,
    V2_OFF_ORB_CURRENT, V2_OFF_ORB_NEXT, V2_OFF_ORB_STATIC, V2_OFF_SKILL_PREVIEW_G11,
    V2_OFF_TENT_CP, V2_OFF_TENT_DURABILITY, V2_OFF_TENT_MM, V2_OFF_TENT_REM_PROGRESS,
    V2_OFF_TENT_REM_Q_T1, V2_OFF_TENT_REM_Q_T2, V2_OFF_TENT_REM_QUALITY, V2_OFF_UNLOCK_LEVELS,
};
use crate::neural::action_index;
use crate::nnue_v2::{FeatureBlockDesc, WarmStartReport, warm_start_w1_by_named_blocks};
use crate::simd_ops::{SimdDispatchOp, SimdIsa, dispatch_simd, dispatch_simd_with_isa};

pub const PI_TINY_IN_DIM: usize = ICXV_FEATURE_DIM_V2; // 272 (256 + 16d MultiTier Tent)
pub const PI_TINY_H1_DIM: usize = 112;
pub const PI_TINY_H2_DIM: usize = 56;
pub const PI_TINY_OUT_DIM: usize = EXPERT_ACTION_COUNT; // 38

/// Negative-slope leak factor for `LeakyReLU(0.01)`.
pub const PI_TINY_LEAKY_ALPHA: f32 = 0.01;

/// Exact FP32 parameter count of `PiTiny` (`272 → 112 → 56 → 38`): `39,070`.
pub const PI_TINY_PARAM_COUNT: usize = PI_TINY_IN_DIM * PI_TINY_H1_DIM
    + PI_TINY_H1_DIM
    + PI_TINY_H1_DIM * PI_TINY_H2_DIM
    + PI_TINY_H2_DIM
    + PI_TINY_H2_DIM * PI_TINY_OUT_DIM
    + PI_TINY_OUT_DIM;

/// Exact FP32 weight size in bytes (`156,280 B` ≈ `152.62 KiB`).
pub const PI_TINY_FP32_BYTES: usize = PI_TINY_PARAM_COUNT * std::mem::size_of::<f32>();

/// Magic bytes for the Route 4 `PiTiny` checkpoint format.
pub const PXV2_MAGIC: [u8; 4] = *b"PXV2";
pub const PXV2_FORMAT_VERSION: u32 = 1;
const PXV2_HEADER_BYTES: usize = 40;
const PXV2_ACT_ID_LEAKY_RELU: u32 = 2;
const PXV2_FEAT_VER_V2: u32 = 2;

const _: () = assert!(PI_TINY_PARAM_COUNT == 39_070);
const _: () = assert!(PI_TINY_IN_DIM.is_multiple_of(16));
const _: () = assert!(PI_TINY_H1_DIM.is_multiple_of(16));
const _: () = assert!(PI_TINY_H2_DIM.is_multiple_of(8));

/// `448 B` (`112 × f32`) per-craft pre-accumulated static first-layer hidden vector for `PiTiny`.
#[derive(Debug, Clone, Copy)]
#[repr(align(64))]
pub struct PiTinyStaticAcc {
    pub h1: [f32; PI_TINY_H1_DIM],
}

const _: () = assert!(std::mem::size_of::<PiTinyStaticAcc>() == 448);

/// Canonical 19-block named descriptor for the 272-dim Pre-state `features_v2` encoder.
pub fn features_v2_blocks() -> Vec<FeatureBlockDesc> {
    vec![
        FeatureBlockDesc::new(
            "tent_rem_quality",
            V2_OFF_TENT_REM_QUALITY,
            V2_DIM_TENT_REM_QUALITY,
        ),
        FeatureBlockDesc::new(
            "tent_rem_progress",
            V2_OFF_TENT_REM_PROGRESS,
            V2_DIM_TENT_REM_PROGRESS,
        ),
        FeatureBlockDesc::new(
            "tent_durability",
            V2_OFF_TENT_DURABILITY,
            V2_DIM_TENT_DURABILITY,
        ),
        FeatureBlockDesc::new("tent_cp", V2_OFF_TENT_CP, V2_DIM_TENT_CP),
        FeatureBlockDesc::new("tent_material_miracle", V2_OFF_TENT_MM, V2_DIM_TENT_MM),
        FeatureBlockDesc::new(
            "unlock_levels_17",
            V2_OFF_UNLOCK_LEVELS,
            V2_DIM_UNLOCK_LEVELS,
        ),
        FeatureBlockDesc::new("orb_current_11", V2_OFF_ORB_CURRENT, V2_DIM_ORB_CURRENT),
        FeatureBlockDesc::new("orb_next_11", V2_OFF_ORB_NEXT, V2_DIM_ORB_NEXT),
        FeatureBlockDesc::new("orb_static_10", V2_OFF_ORB_STATIC, V2_DIM_ORB_STATIC),
        FeatureBlockDesc::new("gs_and_inno_14", V2_OFF_GS_AND_INNO, V2_DIM_GS_AND_INNO),
        FeatureBlockDesc::new("buffs_and_combo_17", V2_OFF_BUFFS_COMBO, V2_DIM_BUFFS_COMBO),
        FeatureBlockDesc::new(
            "charges_and_flags_19",
            V2_OFF_CHARGES_FLAGS,
            V2_DIM_CHARGES_FLAGS,
        ),
        FeatureBlockDesc::new("endgame_g9_finish", V2_OFF_ENDGAME_G9, V2_DIM_ENDGAME_G9),
        FeatureBlockDesc::new("endgame_g10_qub", V2_OFF_ENDGAME_G10, V2_DIM_ENDGAME_G10),
        FeatureBlockDesc::new(
            "skill_preview_g11",
            V2_OFF_SKILL_PREVIEW_G11,
            V2_DIM_SKILL_PREVIEW_G11,
        ),
        FeatureBlockDesc::new(
            "dense_context_25",
            V2_OFF_DENSE_CONTEXT,
            V2_DIM_DENSE_CONTEXT,
        ),
        FeatureBlockDesc::new("conditioning", V2_OFF_CONDITIONING, V2_DIM_CONDITIONING),
        FeatureBlockDesc::new("tent_rem_q_t1", V2_OFF_TENT_REM_Q_T1, V2_DIM_TENT_REM_Q_T1),
        FeatureBlockDesc::new("tent_rem_q_t2", V2_OFF_TENT_REM_Q_T2, V2_DIM_TENT_REM_Q_T2),
    ]
}

/// Optional JSON metadata embedded in `.pxv2` checkpoints.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct Pxv2Metadata {
    pub activation: String,
    pub feature_dim: usize,
    pub feature_version: String,
    #[serde(default)]
    pub feature_blocks: Vec<FeatureBlockDesc>,
    pub games_sampled: usize,
    pub samples_collected: usize,
    pub epochs: usize,
    pub temperature: f32,
    pub two_ply_prob: f32,
    pub final_kl: f32,
    pub seed: u64,
    pub value_teacher: String,
    pub note: String,
}

/// Lightweight Pre-state Policy Network (`256 → 96 → 48 → 38`, `LeakyReLU(0.01)`).
///
/// Weight layouts are chosen for zero-horizontal-reduction SIMD execution:
/// - `w1`: `[256][96]` (column-major: each active sparse feature adds a contiguous 96-f32 slice)
/// - `w2`: `[96][48]` (input-outer: each active neuron broadcasts & FMAs 48 contiguous outputs)
/// - `w3`: `[48][38]` (input-outer: each active neuron broadcasts & FMAs 38 action logits)
#[derive(Debug, Clone)]
pub struct PiTiny {
    /// `[PI_TINY_IN_DIM * PI_TINY_H1_DIM]`
    pub w1: Vec<f32>,
    /// `[PI_TINY_H1_DIM]`
    pub b1: [f32; PI_TINY_H1_DIM],
    /// `[PI_TINY_H1_DIM * PI_TINY_H2_DIM]`
    pub w2: Vec<f32>,
    /// `[PI_TINY_H2_DIM]`
    pub b2: [f32; PI_TINY_H2_DIM],
    /// `[PI_TINY_H2_DIM * PI_TINY_OUT_DIM]`
    pub w3: Vec<f32>,
    /// `[PI_TINY_OUT_DIM]`
    pub b3: [f32; PI_TINY_OUT_DIM],
    pub metadata: Pxv2Metadata,
}

/// Gradient accumulator matching [`PiTiny`] parameter layout.
#[derive(Debug, Clone)]
pub struct PiTinyGrads {
    pub w1: Vec<f32>,
    pub b1: [f32; PI_TINY_H1_DIM],
    pub w2: Vec<f32>,
    pub b2: [f32; PI_TINY_H2_DIM],
    pub w3: Vec<f32>,
    pub b3: [f32; PI_TINY_OUT_DIM],
}

impl PiTinyGrads {
    pub fn zeros() -> Self {
        Self {
            w1: vec![0.0; PI_TINY_IN_DIM * PI_TINY_H1_DIM],
            b1: [0.0; PI_TINY_H1_DIM],
            w2: vec![0.0; PI_TINY_H1_DIM * PI_TINY_H2_DIM],
            b2: [0.0; PI_TINY_H2_DIM],
            w3: vec![0.0; PI_TINY_H2_DIM * PI_TINY_OUT_DIM],
            b3: [0.0; PI_TINY_OUT_DIM],
        }
    }

    pub fn zero_out(&mut self) {
        self.w1.fill(0.0);
        self.b1.fill(0.0);
        self.w2.fill(0.0);
        self.b2.fill(0.0);
        self.w3.fill(0.0);
        self.b3.fill(0.0);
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
        s.sqrt() as f32
    }
}

/// Forward pass cached activations for backpropagation.
#[derive(Debug, Clone, Copy)]
pub struct PiTinyForwardCache {
    pub z1: [f32; PI_TINY_H1_DIM],
    pub a1: [f32; PI_TINY_H1_DIM],
    pub z2: [f32; PI_TINY_H2_DIM],
    pub a2: [f32; PI_TINY_H2_DIM],
    pub logits: [f32; PI_TINY_OUT_DIM],
}

#[inline(always)]
fn leaky_relu_scalar(x: f32) -> f32 {
    if x > 0.0 { x } else { PI_TINY_LEAKY_ALPHA * x }
}

#[inline(always)]
fn leaky_relu_deriv_scalar(x: f32) -> f32 {
    if x > 0.0 { 1.0 } else { PI_TINY_LEAKY_ALPHA }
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

impl PiTiny {
    /// Construct a freshly initialized `PiTiny` (`256 → 96 → 48 → 38`, `LeakyReLU(0.01)`).
    pub fn new_random(seed: u64) -> Self {
        let mut rng = InitRng::new(seed);
        // Sparse fan-in on features_v2 is ~70-95 active features; scale Kaiming accordingly.
        let std1 = (2.0f32 / 80.0).sqrt() * 0.5;
        let std2 = (2.0f32 / PI_TINY_H1_DIM as f32).sqrt();
        // Small output init keeps initial policy near-uniform across legal actions.
        let std3 = (1.0f32 / PI_TINY_H2_DIM as f32).sqrt() * 0.1;

        let w1: Vec<f32> = (0..PI_TINY_IN_DIM * PI_TINY_H1_DIM)
            .map(|_| rng.next_normal() * std1)
            .collect();
        let w2: Vec<f32> = (0..PI_TINY_H1_DIM * PI_TINY_H2_DIM)
            .map(|_| rng.next_normal() * std2)
            .collect();
        let w3: Vec<f32> = (0..PI_TINY_H2_DIM * PI_TINY_OUT_DIM)
            .map(|_| rng.next_normal() * std3)
            .collect();

        Self {
            w1,
            b1: [0.0; PI_TINY_H1_DIM],
            w2,
            b2: [0.0; PI_TINY_H2_DIM],
            w3,
            b3: [0.0; PI_TINY_OUT_DIM],
            metadata: Pxv2Metadata {
                activation: "leaky-relu".to_string(),
                feature_dim: PI_TINY_IN_DIM,
                feature_version: "features_v2".to_string(),
                feature_blocks: features_v2_blocks(),
                seed,
                ..Pxv2Metadata::default()
            },
        }
    }

    /// Return the checkpoint's explicit named feature blocks, falling back to canonical
    /// `features_v2` blocks for legacy `.pxv2` checkpoints without `feature_blocks`.
    pub fn effective_feature_blocks(&self) -> Vec<FeatureBlockDesc> {
        if self.metadata.feature_blocks.is_empty() {
            features_v2_blocks()
        } else {
            self.metadata.feature_blocks.clone()
        }
    }

    /// Warm-start this `PiTiny` model from `src` by aligning `w1` columns via named
    /// `feature_blocks`, zero-initializing newly added blocks, and copying `b1/w2/b2/w3/b3`.
    pub fn warm_start_from_named_blocks(&mut self, src: &Self) -> WarmStartReport {
        let dst_blocks = self.effective_feature_blocks();
        let src_blocks = src.effective_feature_blocks();
        let mut report = warm_start_w1_by_named_blocks(
            &mut self.w1,
            &dst_blocks,
            &src.w1,
            &src_blocks,
            PI_TINY_H1_DIM,
        );
        self.b1 = src.b1;
        self.w2.copy_from_slice(&src.w2);
        self.b2 = src.b2;
        self.w3.copy_from_slice(&src.w3);
        self.b3 = src.b3;
        report.downstream_copied = true;
        report
    }

    #[inline]
    pub const fn param_count() -> usize {
        PI_TINY_PARAM_COUNT
    }

    #[inline]
    pub const fn fp32_weight_bytes() -> usize {
        PI_TINY_FP32_BYTES
    }

    /// Pre-accumulate root-static `features_v2` entries once per craft into `384 B` (`96 × f32`).
    #[inline]
    pub fn prepare_static(&self, ctx: &StaticFeatureContextV2) -> PiTinyStaticAcc {
        let mut acc = PiTinyStaticAcc { h1: self.b1 };
        let sp = ctx.static_sparse();
        dispatch_simd(SparseAcc96Op {
            w1: &self.w1,
            indices: sp.indices(),
            weights: sp.weights(),
            h1: &mut acc.h1,
        });
        acc
    }

    /// Fast single-node SIMD policy logit evaluation from root-folded `384 B` static base
    /// + dynamic sparse `features_v2` vector (zero heap allocation).
    #[inline]
    pub fn eval_sparse_logits(
        &self,
        static_acc: &PiTinyStaticAcc,
        dyn_sparse: &SparseFeatureVecV2,
    ) -> [f32; PI_TINY_OUT_DIM] {
        dispatch_simd(EvalPiTinySparseOp {
            model: self,
            static_acc,
            indices: dyn_sparse.indices(),
            weights: dyn_sparse.weights(),
        })
    }

    /// Deterministic ISA-specific sparse evaluation for cross-ISA parity tests.
    #[inline]
    pub fn eval_sparse_logits_with_isa(
        &self,
        isa: SimdIsa,
        static_acc: &PiTinyStaticAcc,
        dyn_sparse: &SparseFeatureVecV2,
    ) -> Option<[f32; PI_TINY_OUT_DIM]> {
        dispatch_simd_with_isa(
            isa,
            EvalPiTinySparseOp {
                model: self,
                static_acc,
                indices: dyn_sparse.indices(),
                weights: dyn_sparse.weights(),
            },
        )
    }

    /// Evaluate masked softmax policy priors over `actions` into `out_probs[..actions.len()]`.
    #[inline]
    pub fn eval_sparse_action_priors(
        &self,
        static_acc: &PiTinyStaticAcc,
        dyn_sparse: &SparseFeatureVecV2,
        actions: &[ExpertAction],
        out_probs: &mut [f32],
    ) {
        debug_assert!(out_probs.len() >= actions.len());
        let n = actions.len();
        if n == 0 {
            return;
        }
        if n == 1 {
            out_probs[0] = 1.0;
            return;
        }
        let logits = self.eval_sparse_logits(static_acc, dyn_sparse);
        let mut max_l = f32::NEG_INFINITY;
        for &a in actions {
            let l = logits[action_index(a)];
            if l > max_l {
                max_l = l;
            }
        }
        let mut sum = 0.0f32;
        for (i, &a) in actions.iter().enumerate() {
            let e = (logits[action_index(a)] - max_l).exp();
            out_probs[i] = e;
            sum += e;
        }
        if sum > 1e-12 && sum.is_finite() {
            let inv = 1.0 / sum;
            for p in &mut out_probs[..n] {
                *p *= inv;
            }
        } else {
            let uni = 1.0 / n as f32;
            for p in &mut out_probs[..n] {
                *p = uni;
            }
        }
    }

    /// Reference scalar dense forward pass over all 256 features (for SIMD parity verification).
    pub fn eval_dense_logits(&self, features: &[f32; PI_TINY_IN_DIM]) -> [f32; PI_TINY_OUT_DIM] {
        let mut h1 = self.b1;
        for (i, &x) in features.iter().enumerate() {
            if x != 0.0 {
                let row = &self.w1[i * PI_TINY_H1_DIM..(i + 1) * PI_TINY_H1_DIM];
                for j in 0..PI_TINY_H1_DIM {
                    h1[j] += x * row[j];
                }
            }
        }

        let mut h2 = self.b2;
        for (i, &z) in h1.iter().enumerate() {
            let a = leaky_relu_scalar(z);
            let row = &self.w2[i * PI_TINY_H2_DIM..(i + 1) * PI_TINY_H2_DIM];
            for j in 0..PI_TINY_H2_DIM {
                h2[j] += a * row[j];
            }
        }

        let mut out = self.b3;
        for (i, &z) in h2.iter().enumerate() {
            let a = leaky_relu_scalar(z);
            let row = &self.w3[i * PI_TINY_OUT_DIM..(i + 1) * PI_TINY_OUT_DIM];
            for j in 0..PI_TINY_OUT_DIM {
                out[j] += a * row[j];
            }
        }
        out
    }

    /// Training forward pass from full sparse `(indices, weights)` slices, caching pre-activations.
    pub fn forward_train_sparse(&self, indices: &[u16], weights: &[f32]) -> PiTinyForwardCache {
        debug_assert_eq!(indices.len(), weights.len());
        let mut z1 = self.b1;
        for (&idx, &val) in indices.iter().zip(weights.iter()) {
            let row = &self.w1
                [usize::from(idx) * PI_TINY_H1_DIM..(usize::from(idx) + 1) * PI_TINY_H1_DIM];
            for j in 0..PI_TINY_H1_DIM {
                z1[j] += val * row[j];
            }
        }

        let mut a1 = [0.0f32; PI_TINY_H1_DIM];
        let mut z2 = self.b2;
        for i in 0..PI_TINY_H1_DIM {
            let a = leaky_relu_scalar(z1[i]);
            a1[i] = a;
            let row = &self.w2[i * PI_TINY_H2_DIM..(i + 1) * PI_TINY_H2_DIM];
            for j in 0..PI_TINY_H2_DIM {
                z2[j] += a * row[j];
            }
        }

        let mut a2 = [0.0f32; PI_TINY_H2_DIM];
        let mut logits = self.b3;
        for i in 0..PI_TINY_H2_DIM {
            let a = leaky_relu_scalar(z2[i]);
            a2[i] = a;
            let row = &self.w3[i * PI_TINY_OUT_DIM..(i + 1) * PI_TINY_OUT_DIM];
            for j in 0..PI_TINY_OUT_DIM {
                logits[j] += a * row[j];
            }
        }

        PiTinyForwardCache {
            z1,
            a1,
            z2,
            a2,
            logits,
        }
    }

    /// Backpropagate logit gradients `d_logits[38]` and accumulate into `grads`.
    pub fn backward_accumulate_sparse(
        &self,
        indices: &[u16],
        weights: &[f32],
        cache: &PiTinyForwardCache,
        d_logits: &[f32; PI_TINY_OUT_DIM],
        grads: &mut PiTinyGrads,
    ) {
        debug_assert_eq!(indices.len(), weights.len());

        // Layer 3: [48 -> 38]
        for (gb, &dl) in grads.b3.iter_mut().zip(d_logits.iter()) {
            *gb += dl;
        }
        let mut d_z2 = [0.0f32; PI_TINY_H2_DIM];
        for (i, dz2_slot) in d_z2.iter_mut().enumerate() {
            let a = cache.a2[i];
            let w_row = &self.w3[i * PI_TINY_OUT_DIM..(i + 1) * PI_TINY_OUT_DIM];
            let g_row = &mut grads.w3[i * PI_TINY_OUT_DIM..(i + 1) * PI_TINY_OUT_DIM];
            let mut d_a2 = 0.0f32;
            for j in 0..PI_TINY_OUT_DIM {
                let dl = d_logits[j];
                d_a2 += w_row[j] * dl;
                g_row[j] += a * dl;
            }
            *dz2_slot = d_a2 * leaky_relu_deriv_scalar(cache.z2[i]);
        }

        // Layer 2: [96 -> 48]
        for (gb, &dz) in grads.b2.iter_mut().zip(d_z2.iter()) {
            *gb += dz;
        }
        let mut d_z1 = [0.0f32; PI_TINY_H1_DIM];
        for (i, dz1_slot) in d_z1.iter_mut().enumerate() {
            let a = cache.a1[i];
            let w_row = &self.w2[i * PI_TINY_H2_DIM..(i + 1) * PI_TINY_H2_DIM];
            let g_row = &mut grads.w2[i * PI_TINY_H2_DIM..(i + 1) * PI_TINY_H2_DIM];
            let mut d_a1 = 0.0f32;
            for j in 0..PI_TINY_H2_DIM {
                let dz = d_z2[j];
                d_a1 += w_row[j] * dz;
                g_row[j] += a * dz;
            }
            *dz1_slot = d_a1 * leaky_relu_deriv_scalar(cache.z1[i]);
        }

        // Layer 1: sparse [256 -> 96]
        for (gb, &dz) in grads.b1.iter_mut().zip(d_z1.iter()) {
            *gb += dz;
        }
        for (&idx, &val) in indices.iter().zip(weights.iter()) {
            let g_row = &mut grads.w1
                [usize::from(idx) * PI_TINY_H1_DIM..(usize::from(idx) + 1) * PI_TINY_H1_DIM];
            for (gw, &dz) in g_row.iter_mut().zip(d_z1.iter()) {
                *gw += val * dz;
            }
        }
    }

    /// Compute masked KL divergence `KL(target || softmax_masked(logits))` and exact logit gradient
    /// `dL/d(logit_i) = pred_i - target_i` (zero for illegal actions).
    pub fn compute_masked_kl_loss_and_grad(
        logits: &[f32; PI_TINY_OUT_DIM],
        legal_mask: &[bool; PI_TINY_OUT_DIM],
        target_probs: &[f32; PI_TINY_OUT_DIM],
    ) -> (f32, [f32; PI_TINY_OUT_DIM]) {
        let mut d_logits = [0.0f32; PI_TINY_OUT_DIM];
        let mut max_l = f32::NEG_INFINITY;
        let mut legal_cnt = 0usize;
        for i in 0..PI_TINY_OUT_DIM {
            if legal_mask[i] {
                legal_cnt += 1;
                if logits[i] > max_l {
                    max_l = logits[i];
                }
            }
        }
        if legal_cnt <= 1 {
            return (0.0, d_logits);
        }

        let mut exp_vals = [0.0f32; PI_TINY_OUT_DIM];
        let mut sum_exp = 0.0f32;
        for i in 0..PI_TINY_OUT_DIM {
            if legal_mask[i] {
                let e = (logits[i] - max_l).exp();
                exp_vals[i] = e;
                sum_exp += e;
            }
        }
        let log_z = max_l + sum_exp.max(1e-30).ln();
        let inv_sum = 1.0 / sum_exp.max(1e-30);

        let mut kl = 0.0f32;
        for i in 0..PI_TINY_OUT_DIM {
            if legal_mask[i] {
                let p = exp_vals[i] * inv_sum;
                let t = target_probs[i].max(0.0);
                if t > 1e-12 {
                    let log_p = logits[i] - log_z;
                    kl += t * (t.ln() - log_p);
                }
                d_logits[i] = p - t;
            }
        }
        (kl.max(0.0), d_logits)
    }

    /// Serialize to independent `.pxv2` binary format with SHA-256 integrity trailer.
    pub fn to_bytes(&self) -> Result<Vec<u8>, String> {
        let mut meta = self.metadata.clone();
        meta.activation = "leaky-relu".to_string();
        meta.feature_dim = PI_TINY_IN_DIM;
        meta.feature_version = "features_v2".to_string();
        if meta.feature_blocks.is_empty() {
            meta.feature_blocks = features_v2_blocks();
        }
        let meta_bytes =
            serde_json::to_vec(&meta).map_err(|e| format!("serialize pxv2 metadata: {e}"))?;

        let total_cap = PXV2_HEADER_BYTES + meta_bytes.len() + PI_TINY_FP32_BYTES + 32;
        let mut buf = Vec::with_capacity(total_cap);
        buf.extend_from_slice(&PXV2_MAGIC);
        buf.extend_from_slice(&PXV2_FORMAT_VERSION.to_le_bytes());
        buf.extend_from_slice(&(PI_TINY_IN_DIM as u32).to_le_bytes());
        buf.extend_from_slice(&(PI_TINY_H1_DIM as u32).to_le_bytes());
        buf.extend_from_slice(&(PI_TINY_H2_DIM as u32).to_le_bytes());
        buf.extend_from_slice(&(PI_TINY_OUT_DIM as u32).to_le_bytes());
        buf.extend_from_slice(&PXV2_ACT_ID_LEAKY_RELU.to_le_bytes());
        buf.extend_from_slice(&PXV2_FEAT_VER_V2.to_le_bytes());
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

        let digest = Sha256::digest(&buf);
        buf.extend_from_slice(&digest);
        Ok(buf)
    }

    /// Deserialize and strictly verify a `.pxv2` checkpoint buffer.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < PXV2_HEADER_BYTES + 32 {
            return Err("PXV2 checkpoint truncated".to_string());
        }
        if bytes[0..4] != PXV2_MAGIC {
            return Err(format!("invalid PXV2 magic: {:?}", &bytes[0..4]));
        }

        let payload_end = bytes.len() - 32;
        let expected_sha = &bytes[payload_end..];
        let actual_sha = Sha256::digest(&bytes[..payload_end]);
        if actual_sha.as_slice() != expected_sha {
            return Err("PXV2 SHA-256 checksum mismatch".to_string());
        }

        let read_u32 = |off: usize| -> u32 {
            u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
        };
        let version = read_u32(4);
        if version != PXV2_FORMAT_VERSION {
            return Err(format!("unsupported PXV2 version: {version}"));
        }
        let in_dim = read_u32(8) as usize;
        let h1_dim = read_u32(12) as usize;
        let h2_dim = read_u32(16) as usize;
        let out_dim = read_u32(20) as usize;
        let act_id = read_u32(24);
        let feat_ver = read_u32(28);
        let meta_len = read_u32(36) as usize;

        if in_dim != PI_TINY_IN_DIM
            || h1_dim != PI_TINY_H1_DIM
            || h2_dim != PI_TINY_H2_DIM
            || out_dim != PI_TINY_OUT_DIM
        {
            return Err(format!(
                "PXV2 unsupported shape: {in_dim}->{h1_dim}->{h2_dim}->{out_dim} (expected {PI_TINY_IN_DIM}->{PI_TINY_H1_DIM}->{PI_TINY_H2_DIM}->{PI_TINY_OUT_DIM})"
            ));
        }
        if act_id != PXV2_ACT_ID_LEAKY_RELU {
            return Err(format!("PXV2 unsupported activation id: {act_id}"));
        }
        if feat_ver != PXV2_FEAT_VER_V2 {
            return Err(format!("PXV2 unsupported feature version: {feat_ver}"));
        }

        let weights_start = PXV2_HEADER_BYTES
            .checked_add(meta_len)
            .ok_or_else(|| "PXV2 metadata length overflow".to_string())?;
        if weights_start + PI_TINY_FP32_BYTES != payload_end {
            return Err(format!(
                "PXV2 payload size mismatch: expected {PI_TINY_FP32_BYTES} bytes of weights, got {}",
                payload_end.saturating_sub(weights_start)
            ));
        }

        let mut metadata: Pxv2Metadata = if meta_len > 0 {
            serde_json::from_slice(&bytes[PXV2_HEADER_BYTES..weights_start])
                .map_err(|e| format!("parse PXV2 metadata: {e}"))?
        } else {
            Pxv2Metadata::default()
        };
        if metadata.feature_blocks.is_empty() {
            metadata.feature_blocks = features_v2_blocks();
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
                    return Err("PXV2 contains non-finite weight".to_string());
                }
                out.push(v);
                cursor += 4;
            }
            Ok(out)
        };

        let w1 = read_f32s(PI_TINY_IN_DIM * PI_TINY_H1_DIM)?;
        let b1_vec = read_f32s(PI_TINY_H1_DIM)?;
        let w2 = read_f32s(PI_TINY_H1_DIM * PI_TINY_H2_DIM)?;
        let b2_vec = read_f32s(PI_TINY_H2_DIM)?;
        let w3 = read_f32s(PI_TINY_H2_DIM * PI_TINY_OUT_DIM)?;
        let b3_vec = read_f32s(PI_TINY_OUT_DIM)?;

        let mut b1 = [0.0f32; PI_TINY_H1_DIM];
        b1.copy_from_slice(&b1_vec);
        let mut b2 = [0.0f32; PI_TINY_H2_DIM];
        b2.copy_from_slice(&b2_vec);
        let mut b3 = [0.0f32; PI_TINY_OUT_DIM];
        b3.copy_from_slice(&b3_vec);

        Ok(Self {
            w1,
            b1,
            w2,
            b2,
            w3,
            b3,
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

// ============================================================================
// Runtime Multi-ISA SIMD Kernels (`pulp` AVX-512 / AVX2+FMA / NEON + `wide` SSE2)
// ============================================================================

#[inline(always)]
fn leaky_relu_simd<S: Simd>(simd: S, x: S::f32s) -> S::f32s {
    let zero = simd.splat_f32s(0.0);
    let alpha = simd.splat_f32s(PI_TINY_LEAKY_ALPHA);
    let pos = simd.max_f32s(x, zero);
    let neg = simd.min_f32s(x, zero);
    simd.mul_add_e_f32s(neg, alpha, pos)
}

struct SparseAcc96Op<'a> {
    w1: &'a [f32],
    indices: &'a [u16],
    weights: &'a [f32],
    h1: &'a mut [f32; PI_TINY_H1_DIM],
}

impl SimdDispatchOp for SparseAcc96Op<'_> {
    type Output = ();

    #[inline(always)]
    fn run_simd<S: Simd>(self, simd: S) {
        let (dst, _) = S::as_mut_simd_f32s(self.h1.as_mut_slice());
        for (&idx, &val) in self.indices.iter().zip(self.weights.iter()) {
            let row = &self.w1
                [usize::from(idx) * PI_TINY_H1_DIM..(usize::from(idx) + 1) * PI_TINY_H1_DIM];
            let (src, _) = S::as_simd_f32s(row);
            if (val - 1.0).abs() <= 1e-7 {
                for (d, &s) in dst.iter_mut().zip(src.iter()) {
                    *d = simd.add_f32s(*d, s);
                }
            } else {
                let v = simd.splat_f32s(val);
                for (d, &s) in dst.iter_mut().zip(src.iter()) {
                    *d = simd.mul_add_e_f32s(s, v, *d);
                }
            }
        }
    }

    #[inline(always)]
    fn run_sse2(self) {
        for (&idx, &val) in self.indices.iter().zip(self.weights.iter()) {
            let row = &self.w1
                [usize::from(idx) * PI_TINY_H1_DIM..(usize::from(idx) + 1) * PI_TINY_H1_DIM];
            let v = f32x4::splat(val);
            let mut j = 0usize;
            while j < PI_TINY_H1_DIM {
                let d = f32x4::from([self.h1[j], self.h1[j + 1], self.h1[j + 2], self.h1[j + 3]]);
                let s = f32x4::from([row[j], row[j + 1], row[j + 2], row[j + 3]]);
                let out: [f32; 4] = s.mul_add(v, d).into();
                self.h1[j..j + 4].copy_from_slice(&out);
                j += 4;
            }
        }
    }
}

struct EvalPiTinySparseOp<'a> {
    model: &'a PiTiny,
    static_acc: &'a PiTinyStaticAcc,
    indices: &'a [u16],
    weights: &'a [f32],
}

impl SimdDispatchOp for EvalPiTinySparseOp<'_> {
    type Output = [f32; PI_TINY_OUT_DIM];

    #[inline(always)]
    fn run_simd<S: Simd>(self, simd: S) -> [f32; PI_TINY_OUT_DIM] {
        let m = self.model;

        // 1. Copy 384 B static base + sparse dynamic accumulation + LeakyReLU(0.01) [256 -> 96]
        let mut h1 = self.static_acc.h1;
        {
            let (dst, _) = S::as_mut_simd_f32s(h1.as_mut_slice());
            for (&idx, &val) in self.indices.iter().zip(self.weights.iter()) {
                let row = &m.w1
                    [usize::from(idx) * PI_TINY_H1_DIM..(usize::from(idx) + 1) * PI_TINY_H1_DIM];
                let (src, _) = S::as_simd_f32s(row);
                if (val - 1.0).abs() <= 1e-7 {
                    for (d, &s) in dst.iter_mut().zip(src.iter()) {
                        *d = simd.add_f32s(*d, s);
                    }
                } else {
                    let v = simd.splat_f32s(val);
                    for (d, &s) in dst.iter_mut().zip(src.iter()) {
                        *d = simd.mul_add_e_f32s(s, v, *d);
                    }
                }
            }
            for d in dst.iter_mut() {
                *d = leaky_relu_simd(simd, *d);
            }
        }

        // 2. Layer 2: [112 -> 56] + LeakyReLU(0.01) (SIMD head + scalar tail for 16-lane AVX-512)
        let mut h2 = m.b2;
        {
            let (dst2, dst2_tail) = S::as_mut_simd_f32s(h2.as_mut_slice());
            for (i, &a) in h1.iter().enumerate() {
                let av = simd.splat_f32s(a);
                let row = &m.w2[i * PI_TINY_H2_DIM..(i + 1) * PI_TINY_H2_DIM];
                let (src, src_tail) = S::as_simd_f32s(row);
                for (d, &s) in dst2.iter_mut().zip(src.iter()) {
                    *d = simd.mul_add_e_f32s(s, av, *d);
                }
                for (d, &s) in dst2_tail.iter_mut().zip(src_tail.iter()) {
                    *d += a * s;
                }
            }
            for d in dst2.iter_mut() {
                *d = leaky_relu_simd(simd, *d);
            }
            for d in dst2_tail.iter_mut() {
                *d = leaky_relu_scalar(*d);
            }
        }

        // 3. Layer 3: [48 -> 38] raw policy logits (SIMD head + scalar tail)
        let mut out = m.b3;
        {
            let (dst3, dst3_tail) = S::as_mut_simd_f32s(out.as_mut_slice());
            for (i, &a) in h2.iter().enumerate() {
                let av = simd.splat_f32s(a);
                let row = &m.w3[i * PI_TINY_OUT_DIM..(i + 1) * PI_TINY_OUT_DIM];
                let (src, src_tail) = S::as_simd_f32s(row);
                for (d, &s) in dst3.iter_mut().zip(src.iter()) {
                    *d = simd.mul_add_e_f32s(s, av, *d);
                }
                for (d, &s) in dst3_tail.iter_mut().zip(src_tail.iter()) {
                    *d += a * s;
                }
            }
        }

        out
    }

    #[inline(always)]
    fn run_sse2(self) -> [f32; PI_TINY_OUT_DIM] {
        let m = self.model;

        let mut h1 = self.static_acc.h1;
        for (&idx, &val) in self.indices.iter().zip(self.weights.iter()) {
            let row =
                &m.w1[usize::from(idx) * PI_TINY_H1_DIM..(usize::from(idx) + 1) * PI_TINY_H1_DIM];
            let v = f32x4::splat(val);
            let mut j = 0usize;
            while j < PI_TINY_H1_DIM {
                let d = f32x4::from([h1[j], h1[j + 1], h1[j + 2], h1[j + 3]]);
                let s = f32x4::from([row[j], row[j + 1], row[j + 2], row[j + 3]]);
                let out: [f32; 4] = s.mul_add(v, d).into();
                h1[j..j + 4].copy_from_slice(&out);
                j += 4;
            }
        }

        let mut h2 = m.b2;
        for (i, &z) in h1.iter().enumerate() {
            let a = leaky_relu_scalar(z);
            let av = f32x4::splat(a);
            let row = &m.w2[i * PI_TINY_H2_DIM..(i + 1) * PI_TINY_H2_DIM];
            let mut j = 0usize;
            while j < PI_TINY_H2_DIM {
                let d = f32x4::from([h2[j], h2[j + 1], h2[j + 2], h2[j + 3]]);
                let s = f32x4::from([row[j], row[j + 1], row[j + 2], row[j + 3]]);
                let out: [f32; 4] = s.mul_add(av, d).into();
                h2[j..j + 4].copy_from_slice(&out);
                j += 4;
            }
        }

        let mut out = m.b3;
        for (i, &z) in h2.iter().enumerate() {
            let a = leaky_relu_scalar(z);
            let av = f32x4::splat(a);
            let row = &m.w3[i * PI_TINY_OUT_DIM..(i + 1) * PI_TINY_OUT_DIM];
            let mut j = 0usize;
            while j + 4 <= PI_TINY_OUT_DIM {
                let d = f32x4::from([out[j], out[j + 1], out[j + 2], out[j + 3]]);
                let s = f32x4::from([row[j], row[j + 1], row[j + 2], row[j + 3]]);
                let res: [f32; 4] = s.mul_add(av, d).into();
                out[j..j + 4].copy_from_slice(&res);
                j += 4;
            }
            while j < PI_TINY_OUT_DIM {
                out[j] += a * row[j];
                j += 1;
            }
        }

        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nnue_v2::NNUE_FP32_BYTES_V22;
    use craft_sim::{CrafterProfile, ExpertState, damaged_waterway_component_preset};

    #[test]
    fn pi_tiny_l2_budget_and_action_index_alignment() {
        assert_eq!(PiTiny::param_count(), 39_070);
        assert_eq!(PiTiny::fp32_weight_bytes(), 156_280);
        // Combined FP32 weights of V_as v2.2 Pairwise+CondDuel (339.05 KiB) + PiTiny 272->112->56->38 (152.62 KiB) = 491.67 KiB <= 505 KiB (< 512 KiB L2)!
        assert!(NNUE_FP32_BYTES_V22 + PiTiny::fp32_weight_bytes() <= 505 * 1024);
        assert!(NNUE_FP32_BYTES_V22 + PiTiny::fp32_weight_bytes() < 512 * 1024);
        for &a in ExpertAction::ALL {
            assert_eq!(action_index(a), a.bit_index() as usize);
        }
    }

    #[test]
    fn pi_tiny_simd_vs_scalar_parity_across_all_supported_isas() {
        let model = PiTiny::new_random(2027_0101);
        let spec = damaged_waterway_component_preset(&CrafterProfile::default());
        let ctx = StaticFeatureContextV2::from_spec(&spec, 0.4, false);
        let static_acc = model.prepare_static(&ctx);

        let mut st = ExpertState::initial(&spec);
        st.progress = 3200;
        st.quality = 11500;
        st.durability = 35;
        st.cp = 280;
        st.buffs.inner_quiet = 6;
        st.buffs.innovation = 3;
        st.buffs.great_strides = 2;

        let dyn_sp = ctx.encode_state_dynamic_sparse(&st, Some(30));
        let full_sp = ctx.encode_state_sparse(&st, Some(30));
        let dense = ctx.encode_state_dense(&st, Some(30));

        let ref_dense = model.eval_dense_logits(&dense);
        let train_cache = model.forward_train_sparse(full_sp.indices(), full_sp.weights());
        let simd_default = model.eval_sparse_logits(&static_acc, &dyn_sp);

        for i in 0..PI_TINY_OUT_DIM {
            assert!(
                (ref_dense[i] - train_cache.logits[i]).abs() < 1e-5,
                "dense vs forward_train_sparse mismatch at {i}: {} vs {}",
                ref_dense[i],
                train_cache.logits[i]
            );
            assert!(
                (ref_dense[i] - simd_default[i]).abs() < 1e-5,
                "dense vs simd_default mismatch at {i}: {} vs {}",
                ref_dense[i],
                simd_default[i]
            );
        }

        for isa in [
            SimdIsa::Avx512,
            SimdIsa::Avx2,
            SimdIsa::Sse2,
            SimdIsa::Neon,
            SimdIsa::Scalar,
        ] {
            if let Some(got) = model.eval_sparse_logits_with_isa(isa, &static_acc, &dyn_sp) {
                for i in 0..PI_TINY_OUT_DIM {
                    assert!(
                        (ref_dense[i] - got[i]).abs() < 1e-5,
                        "ISA {isa:?} mismatch at {i}: {} vs {}",
                        ref_dense[i],
                        got[i]
                    );
                }
            }
        }
    }

    #[test]
    fn pi_tiny_pxv2_round_trip_and_corruption_detection() {
        let mut model = PiTiny::new_random(777);
        model.metadata.games_sampled = 500;
        model.metadata.epochs = 2;
        model.metadata.temperature = 0.03;
        model.metadata.final_kl = 0.1234;
        model.metadata.note = "roundtrip-test".to_string();

        let bytes = model.to_bytes().expect("serialize pxv2");
        let loaded = PiTiny::from_bytes(&bytes).expect("deserialize pxv2");
        assert_eq!(loaded.w1, model.w1);
        assert_eq!(loaded.b1, model.b1);
        assert_eq!(loaded.w2, model.w2);
        assert_eq!(loaded.b2, model.b2);
        assert_eq!(loaded.w3, model.w3);
        assert_eq!(loaded.b3, model.b3);
        assert_eq!(loaded.metadata, model.metadata);

        // Corrupt 1 weight byte -> SHA-256 check must fail
        let mut bad = bytes.clone();
        let mid = bad.len() / 2;
        bad[mid] ^= 0xFF;
        assert!(PiTiny::from_bytes(&bad).is_err());
    }

    #[test]
    fn pi_tiny_feature_blocks_legacy_compat_and_warm_start() {
        let blocks = features_v2_blocks();
        let mut cursor = 0usize;
        for b in &blocks {
            assert_eq!(b.offset, cursor);
            assert!(b.dim > 0);
            cursor += b.dim;
        }
        assert_eq!(cursor, PI_TINY_IN_DIM);

        // Legacy .pxv2 without `feature_blocks` in JSON header loads cleanly and backfills canonical blocks
        let src = PiTiny::new_random(555);
        let bytes = src.to_bytes().expect("serialize");
        let meta_len = u32::from_le_bytes([bytes[36], bytes[37], bytes[38], bytes[39]]) as usize;
        let mut meta_val: serde_json::Value =
            serde_json::from_slice(&bytes[PXV2_HEADER_BYTES..PXV2_HEADER_BYTES + meta_len])
                .expect("parse");
        meta_val.as_object_mut().unwrap().remove("feature_blocks");
        let stripped = serde_json::to_vec(&meta_val).expect("re-serialize");
        let payload_end = bytes.len() - 32;
        let weights = &bytes[PXV2_HEADER_BYTES + meta_len..payload_end];
        let mut legacy = Vec::new();
        legacy.extend_from_slice(&bytes[..36]);
        legacy.extend_from_slice(&(stripped.len() as u32).to_le_bytes());
        legacy.extend_from_slice(&stripped);
        legacy.extend_from_slice(weights);
        let digest = Sha256::digest(&legacy);
        legacy.extend_from_slice(&digest);

        let loaded = PiTiny::from_bytes(&legacy).expect("load legacy pxv2");
        assert_eq!(loaded.metadata.feature_blocks, blocks);
        assert_eq!(loaded.w1, src.w1);

        // Named-block warm-start with one renamed/new block zero-initializes the new block & copies the rest
        let mut dst = PiTiny::new_random(888);
        dst.metadata.feature_blocks[18].name = "tent_rem_q_t2_new".to_string();
        let rep = dst.warm_start_from_named_blocks(&src);
        assert!(rep.downstream_copied);
        assert_eq!(rep.copied_dims, PI_TINY_IN_DIM - V2_DIM_TENT_REM_Q_T2);
        assert_eq!(rep.zero_init_dims, V2_DIM_TENT_REM_Q_T2);
        assert_eq!(rep.zero_init_blocks, vec!["tent_rem_q_t2_new".to_string()]);
        assert_eq!(
            &dst.w1[0..V2_OFF_TENT_REM_Q_T2 * PI_TINY_H1_DIM],
            &src.w1[0..V2_OFF_TENT_REM_Q_T2 * PI_TINY_H1_DIM]
        );
        assert!(
            dst.w1[V2_OFF_TENT_REM_Q_T2 * PI_TINY_H1_DIM..]
                .iter()
                .all(|&v| v == 0.0)
        );
    }

    #[test]
    fn pi_tiny_backward_matches_finite_difference() {
        let mut model = PiTiny::new_random(999);
        let spec = damaged_waterway_component_preset(&CrafterProfile::default());
        let ctx = StaticFeatureContextV2::from_spec(&spec, 0.5, false);
        let st = ExpertState::initial(&spec);
        let full_sp = ctx.encode_state_sparse(&st, None);

        let mut legal_mask = [false; PI_TINY_OUT_DIM];
        let mut target = [0.0f32; PI_TINY_OUT_DIM];
        let active_idxs = [0usize, 1, 2, 8, 15];
        for (k, &idx) in active_idxs.iter().enumerate() {
            legal_mask[idx] = true;
            target[idx] = [0.5, 0.25, 0.15, 0.07, 0.03][k];
        }

        let cache = model.forward_train_sparse(full_sp.indices(), full_sp.weights());
        let (loss0, d_logits) =
            PiTiny::compute_masked_kl_loss_and_grad(&cache.logits, &legal_mask, &target);
        assert!(loss0.is_finite() && loss0 >= 0.0);

        let mut grads = PiTinyGrads::zeros();
        model.backward_accumulate_sparse(
            full_sp.indices(),
            full_sp.weights(),
            &cache,
            &d_logits,
            &mut grads,
        );

        let eps = 1e-3f32;
        let eval_loss = |m: &PiTiny| -> f32 {
            let c = m.forward_train_sparse(full_sp.indices(), full_sp.weights());
            PiTiny::compute_masked_kl_loss_and_grad(&c.logits, &legal_mask, &target).0
        };

        // Check a representative parameter in each layer (w3, w2, w1)
        let checks: Vec<(&str, usize, f32)> = vec![
            ("w3[0]", 0, grads.w3[0]),
            ("w2[7]", 7, grads.w2[7]),
            (
                "w1[active]",
                usize::from(full_sp.indices()[0]) * PI_TINY_H1_DIM + 3,
                grads.w1[usize::from(full_sp.indices()[0]) * PI_TINY_H1_DIM + 3],
            ),
        ];

        for (label, idx, analytic) in checks {
            let orig = match label {
                "w3[0]" => model.w3[idx],
                "w2[7]" => model.w2[idx],
                _ => model.w1[idx],
            };
            match label {
                "w3[0]" => model.w3[idx] = orig + eps,
                "w2[7]" => model.w2[idx] = orig + eps,
                _ => model.w1[idx] = orig + eps,
            }
            let lp = eval_loss(&model);
            match label {
                "w3[0]" => model.w3[idx] = orig - eps,
                "w2[7]" => model.w2[idx] = orig - eps,
                _ => model.w1[idx] = orig - eps,
            }
            let lm = eval_loss(&model);
            match label {
                "w3[0]" => model.w3[idx] = orig,
                "w2[7]" => model.w2[idx] = orig,
                _ => model.w1[idx] = orig,
            }
            let num = (lp - lm) / (2.0 * eps);
            assert!(
                (analytic - num).abs() < 1e-3,
                "grad mismatch for {label}: analytic={analytic} numeric={num}"
            );
        }
    }
}
