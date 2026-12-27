#![forbid(unsafe_code)]

//! Unified `ICXV v1` neural inference with:
//! - Runtime multi-ISA SIMD dispatch (`AVX-512` / `AVX2+FMA` / `SSE2` / `NEON`, `#![forbid(unsafe_code)]`)
//! - Native single-copy packed `[out_tiles][in_dim][16]` weight layout (zero duplicate RSS between
//!   `B=1` desktop search and `B=4/8` batch actors, zero horizontal reductions, identical `k`-order
//!   across all ISAs)
//! - Root-Folded Bounded FiLM (`prepare_root` folds `scale_bound * tanh(fc2(SiLU(fc1(cond))))`
//!   algebraically into every selected LayerNorm's `(eff_gamma, eff_beta)` — strictly 0 extra
//!   FiLM FLOPs per leaf evaluation!)
//! - Root-Folded 27-dim Static Stem Bias (`768 B` for `H=192`, `0 B` per tree node, exact fallback
//!   when any static input differs from root template)
//! - Production `infer_for_search` fast path (skips 4 search-unused aux heads) and single-pass
//!   SIMD HL-Gauss `(mean, std)` decoding
//! - Stack-allocated (`<= 512` floats, zero heap allocation) `PreLnSilu` and `PreLnSwiGlu` backbones
//! - Dynamic `ACTION_TABLE` bidirectional mapping (`sim_to_model: [Option<u16>; SIM_ACTION_COUNT]`)

use craft_sim::{EXPERT_ACTION_COUNT, ExpertAction, ExpertRecipeSpec, UtilityWeights};
use pulp::Simd;

use crate::features_v1::{
    ICXV_FEATURE_DIM_V1, ICXV_STATIC_FEATURE_INDICES_V1, StaticFeatureContextV1,
};
use crate::icxv::{
    BackboneId, BlockParams, FEATURE_GROUP_FLAG_REQUIRED, FeatureSchema, FilmSpec, HeadKind,
    HeadSpec, HeadTransform, ICXV_MAX_KNOWN_FEATURE_GROUP_ID, IcxvCheckpoint, IcxvError,
    IcxvHeader, LayerNormParams, LinearParams, TLV_TAG_FEATURE_SCHEMA,
};
use crate::neural::action_canonical_name;
use crate::simd_ops::{
    SimdDispatchOp, SimdIsa, add_assign_slice_simd, apply_silu_simd, apply_silu_simd_with,
    apply_silu_sse2, apply_swiglu_simd_with, apply_swiglu_sse2, decode_hl_gauss_16_simd,
    decode_hl_gauss_16_sse2, dispatch_simd, dispatch_simd_with_isa, layer_norm_forward_infer_simd,
    linear_forward_vec, linear_packed_b1_o16_preln_indexed_simd,
    linear_packed_b1_o16_preln_indexed_sse2, linear_packed_b1_o16_preln_simd,
    linear_packed_b1_o16_preln_sse2, linear_packed_b1_o16_simd, linear_packed_b1_o16_sse2,
    linear_packed_batch_o16_impl_simd, linear_packed_batch_o16_impl_sse2,
    linear_packed_batch_o16_preln_impl_simd, linear_packed_batch_o16_preln_impl_sse2,
    pack_weight_o16, pack_weight_o16_reordered, sigmoid_scalar,
};

/// Number of simulator actions in `craft_sim::ExpertAction::ALL`.
pub const SIM_ACTION_COUNT: usize = EXPERT_ACTION_COUNT;

/// Stack buffer capacity for compact models (`H <= 256`, e.g., Model A 192/3B & Model B 192/4B).
const ICXV_COMPACT_STACK_BUF: usize = 256;

/// Stack buffer capacity for zero-heap-allocation inference (covers H<=512 and 2*ff_dim<=512).
pub const ICXV_MAX_STACK_BUF: usize = 512;

/// 101 dynamic feature indices in `[0..128)` complementary to [`ICXV_STATIC_FEATURE_INDICES_V1`].
const STEM_DYN_INDICES_V1: [usize; 101] = {
    let mut is_static = [false; ICXV_FEATURE_DIM_V1];
    let mut i = 0;
    while i < ICXV_STATIC_FEATURE_INDICES_V1.len() {
        is_static[ICXV_STATIC_FEATURE_INDICES_V1[i]] = true;
        i += 1;
    }
    let mut dyn_idx = [0usize; 101];
    let mut k = 0;
    let mut d = 0;
    while k < ICXV_FEATURE_DIM_V1 {
        if !is_static[k] {
            dyn_idx[d] = k;
            d += 1;
        }
        k += 1;
    }
    dyn_idx
};

/// Reordered 128-dim Stem column permutation: `[101 dynamic cols..., 27 static cols...]`.
const STEM_COL_ORDER_V1: [usize; ICXV_FEATURE_DIM_V1] = {
    let mut order = [0usize; ICXV_FEATURE_DIM_V1];
    let mut i = 0;
    while i < 101 {
        order[i] = STEM_DYN_INDICES_V1[i];
        i += 1;
    }
    let mut j = 0;
    while j < 27 {
        order[101 + j] = ICXV_STATIC_FEATURE_INDICES_V1[j];
        j += 1;
    }
    order
};

/// Unified decoded output of an `ICXV v1` model.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelOutput {
    pub policy_log_probs: [f32; SIM_ACTION_COUNT],
    pub u_mean: f32,
    pub u_std: Option<f32>,
    pub steps_mean: f32,
    pub p_comp: f32,
    pub p_full: f32,
    pub q_ratio: Option<f32>,
    pub p_tiers: Option<[f32; 3]>,
}

/// Fast search-specialized decoded output of an `ICXV v1` model.
///
/// Outputs simulator-mapped raw policy logits (with illegal or unmapped actions masked to
/// `f32::NEG_INFINITY`, avoiding redundant double-softmax before actor masking), plus
/// SIMD-decoded `u_mean` (clamped to `[0.0, 1.0]` for expanded HL-Gauss support compatibility),
/// `steps_mean`, `p_comp`, and `p_full`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FastSearchOutput {
    pub policy_logits: [f32; SIM_ACTION_COUNT],
    pub u_mean: f32,
    pub steps_mean: f32,
    pub p_comp: f32,
    pub p_full: f32,
}

/// Root-prepared LayerNorm parameters with Bounded FiLM algebraically folded in, plus
/// root-folded 27-dim static Stem bias (`768 B` for `H=192`, `0 B` per tree node).
///
/// Built once per search root via [`IcxvModel::prepare_root`]. During leaf inference,
/// reading `(eff_gamma, eff_beta)` incurs strictly zero FiLM FLOPs.
#[derive(Debug, Clone)]
pub struct IcxvRootContext {
    hidden_dim: usize,
    num_blocks: usize,
    /// Flat `(num_blocks + 1) * hidden_dim` effective gammas (`0..num_blocks` = blocks, `num_blocks` = `head_ln`).
    /// `None` when the model has no FiLM (leaf inference reads base LN params directly with zero copy).
    folded_gamma: Option<Vec<f32>>,
    /// Flat `(num_blocks + 1) * hidden_dim` effective betas.
    folded_beta: Option<Vec<f32>>,
    /// Pre-folded stem bias (`stem.bias + W_stem[:, static_27] @ root_static_27`, `4*H` bytes = `768 B` for `H=192`).
    folded_stem_bias: Option<Vec<f32>>,
    /// Exact root values of the 27 static features used to validate folded stem bias soundness.
    root_static_27: Option<[f32; 27]>,
}

impl IcxvRootContext {
    #[inline]
    pub fn has_folded_film(&self) -> bool {
        self.folded_gamma.is_some()
    }

    #[inline]
    pub fn has_folded_stem_bias(&self) -> bool {
        self.folded_stem_bias.is_some()
    }

    #[inline(always)]
    fn stem_static_matches(&self, features: &[f32]) -> Option<&[f32]> {
        let folded = self.folded_stem_bias.as_deref()?;
        let root_s = self.root_static_27.as_ref()?;
        if features.len() < ICXV_FEATURE_DIM_V1 {
            return None;
        }
        for (j, &idx) in ICXV_STATIC_FEATURE_INDICES_V1.iter().enumerate() {
            if features[idx].to_bits() != root_s[j].to_bits() {
                return None;
            }
        }
        Some(folded)
    }

    #[inline]
    pub fn block_ln<'a>(
        &'a self,
        model: &'a IcxvModel,
        block_idx: usize,
    ) -> (&'a [f32], &'a [f32]) {
        if let (Some(g), Some(b)) = (&self.folded_gamma, &self.folded_beta) {
            let start = block_idx * self.hidden_dim;
            let end = start + self.hidden_dim;
            (&g[start..end], &b[start..end])
        } else {
            model.base_block_ln(block_idx)
        }
    }

    #[inline]
    pub fn head_ln<'a>(&'a self, model: &'a IcxvModel) -> (&'a [f32], &'a [f32]) {
        if let (Some(g), Some(b)) = (&self.folded_gamma, &self.folded_beta) {
            let start = self.num_blocks * self.hidden_dim;
            let end = start + self.hidden_dim;
            (&g[start..end], &b[start..end])
        } else {
            (&model.head_ln.gamma, &model.head_ln.beta)
        }
    }
}

#[derive(Debug, Clone)]
struct PackedLinear {
    in_dim: usize,
    out_dim: usize,
    /// Native `[out_tiles][in_dim][16]` packed weight layout shared by both `B=1` and `B=4/8`.
    weight_o16: Vec<f32>,
    bias: Vec<f32>,
}

impl PackedLinear {
    fn from_params(p: LinearParams) -> Self {
        let weight_o16 = pack_weight_o16(&p.weight, p.out_dim, p.in_dim);
        Self {
            in_dim: p.in_dim,
            out_dim: p.out_dim,
            weight_o16,
            bias: p.bias,
        }
    }

    fn from_params_reordered(p: LinearParams, col_order: &[usize]) -> Self {
        let weight_o16 = pack_weight_o16_reordered(&p.weight, p.out_dim, p.in_dim, col_order);
        Self {
            in_dim: p.in_dim,
            out_dim: p.out_dim,
            weight_o16,
            bias: p.bias,
        }
    }

    #[inline]
    fn forward(&self, input: &[f32], output: &mut [f32]) {
        let out_dim = output.len();
        struct Op<'a> {
            lin: &'a PackedLinear,
            input: &'a [f32],
            output: &'a mut [f32],
            out_dim: usize,
        }
        impl SimdDispatchOp for Op<'_> {
            type Output = ();
            #[inline(always)]
            fn run_simd<S: Simd>(self, simd: S) {
                linear_packed_b1_o16_simd::<S, false>(
                    simd,
                    &self.lin.weight_o16,
                    &self.lin.bias,
                    self.input,
                    self.output,
                    self.lin.in_dim,
                    self.lin.in_dim,
                    self.out_dim,
                );
            }
            #[inline(always)]
            fn run_sse2(self) {
                linear_packed_b1_o16_sse2::<false>(
                    &self.lin.weight_o16,
                    &self.lin.bias,
                    self.input,
                    self.output,
                    self.lin.in_dim,
                    self.lin.in_dim,
                    self.out_dim,
                );
            }
        }
        dispatch_simd(Op {
            lin: self,
            input,
            output,
            out_dim,
        });
    }

    #[inline]
    fn forward_silu(&self, input: &[f32], output: &mut [f32]) {
        let out_dim = output.len();
        struct Op<'a> {
            lin: &'a PackedLinear,
            input: &'a [f32],
            output: &'a mut [f32],
            out_dim: usize,
        }
        impl SimdDispatchOp for Op<'_> {
            type Output = ();
            #[inline(always)]
            fn run_simd<S: Simd>(self, simd: S) {
                linear_packed_b1_o16_simd::<S, true>(
                    simd,
                    &self.lin.weight_o16,
                    &self.lin.bias,
                    self.input,
                    self.output,
                    self.lin.in_dim,
                    self.lin.in_dim,
                    self.out_dim,
                );
            }
            #[inline(always)]
            fn run_sse2(self) {
                linear_packed_b1_o16_sse2::<true>(
                    &self.lin.weight_o16,
                    &self.lin.bias,
                    self.input,
                    self.output,
                    self.lin.in_dim,
                    self.lin.in_dim,
                    self.out_dim,
                );
            }
        }
        dispatch_simd(Op {
            lin: self,
            input,
            output,
            out_dim,
        });
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn forward_preln(
        &self,
        input: &[f32],
        hidden_out: &mut [f32],
        gamma: &[f32],
        beta: &[f32],
        norm_out: &mut [f32],
    ) {
        let out_dim = self.out_dim;
        struct Op<'a> {
            lin: &'a PackedLinear,
            input: &'a [f32],
            hidden_out: &'a mut [f32],
            gamma: &'a [f32],
            beta: &'a [f32],
            norm_out: &'a mut [f32],
            out_dim: usize,
        }
        impl SimdDispatchOp for Op<'_> {
            type Output = ();
            #[inline(always)]
            fn run_simd<S: Simd>(self, simd: S) {
                linear_packed_b1_o16_preln_simd::<S, false, false>(
                    simd,
                    &self.lin.weight_o16,
                    &self.lin.bias,
                    self.input,
                    self.hidden_out,
                    self.gamma,
                    self.beta,
                    self.norm_out,
                    self.lin.in_dim,
                    self.lin.in_dim,
                    self.out_dim,
                );
            }
            #[inline(always)]
            fn run_sse2(self) {
                linear_packed_b1_o16_preln_sse2::<false, false>(
                    &self.lin.weight_o16,
                    &self.lin.bias,
                    self.input,
                    self.hidden_out,
                    self.gamma,
                    self.beta,
                    self.norm_out,
                    self.lin.in_dim,
                    self.lin.in_dim,
                    self.out_dim,
                );
            }
        }
        dispatch_simd(Op {
            lin: self,
            input,
            hidden_out,
            gamma,
            beta,
            norm_out,
            out_dim,
        });
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn forward_resadd_preln(
        &self,
        input: &[f32],
        residual: &mut [f32],
        next_gamma: &[f32],
        next_beta: &[f32],
        norm_out: &mut [f32],
    ) {
        let out_dim = self.out_dim;
        struct Op<'a> {
            lin: &'a PackedLinear,
            input: &'a [f32],
            residual: &'a mut [f32],
            next_gamma: &'a [f32],
            next_beta: &'a [f32],
            norm_out: &'a mut [f32],
            out_dim: usize,
        }
        impl SimdDispatchOp for Op<'_> {
            type Output = ();
            #[inline(always)]
            fn run_simd<S: Simd>(self, simd: S) {
                linear_packed_b1_o16_preln_simd::<S, true, false>(
                    simd,
                    &self.lin.weight_o16,
                    &self.lin.bias,
                    self.input,
                    self.residual,
                    self.next_gamma,
                    self.next_beta,
                    self.norm_out,
                    self.lin.in_dim,
                    self.lin.in_dim,
                    self.out_dim,
                );
            }
            #[inline(always)]
            fn run_sse2(self) {
                linear_packed_b1_o16_preln_sse2::<true, false>(
                    &self.lin.weight_o16,
                    &self.lin.bias,
                    self.input,
                    self.residual,
                    self.next_gamma,
                    self.next_beta,
                    self.norm_out,
                    self.lin.in_dim,
                    self.lin.in_dim,
                    self.out_dim,
                );
            }
        }
        dispatch_simd(Op {
            lin: self,
            input,
            residual,
            next_gamma,
            next_beta,
            norm_out,
            out_dim,
        });
    }
}

#[derive(Debug, Clone)]
enum RuntimeBlock {
    PreLnSilu {
        ln: LayerNormParams,
        fc1: PackedLinear,
        fc2: PackedLinear,
    },
    PreLnSwiGlu {
        ln: LayerNormParams,
        gate_up: PackedLinear,
        down: PackedLinear,
    },
}

#[derive(Debug, Clone)]
struct RuntimeFilm {
    spec: FilmSpec,
    fc1_weight: Vec<f32>,
    fc1_bias: Vec<f32>,
    fc2_weight: Vec<f32>,
    fc2_bias: Vec<f32>,
}

/// Ready-to-infer `ICXV v1` model with native single-copy `o16` packed weights, runtime multi-ISA
/// SIMD dispatch (`AVX-512` / `AVX2+FMA` / `SSE2` / `NEON`), Root-Folded FiLM + Root-Folded 27-dim
/// static Stem bias, dynamic `ACTION_TABLE` mapping, and unified `HEAD_SPEC` decoding.
#[derive(Debug, Clone)]
pub struct IcxvModel {
    header: IcxvHeader,
    action_table: Vec<String>,
    feature_schema: FeatureSchema,
    head_spec: HeadSpec,
    metadata_json: Option<String>,
    sim_to_model: [Option<u16>; SIM_ACTION_COUNT],
    stem: PackedLinear,
    /// `true` when `stem.in_dim == 128` and `stem.weight_o16` uses [`STEM_COL_ORDER_V1`].
    stem_reordered_v1: bool,
    film: Option<RuntimeFilm>,
    blocks: Vec<RuntimeBlock>,
    head_ln: LayerNormParams,
    policy: PackedLinear,
    value: PackedLinear,
    /// Minimum prefix of `value` rows required to cover all search-consumed heads
    /// (`URaw`, `ESteps`, `PComp`, `PFull`), allowing `infer_for_search` to skip trailing aux heads.
    search_value_out_dim: usize,
}

impl IcxvModel {
    /// Load and verify an `ICXV v1` model directly from serialized bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, IcxvError> {
        let ckpt = IcxvCheckpoint::from_bytes(bytes)?;
        Self::try_from_checkpoint(ckpt)
    }

    /// Fallibly build a runtime inference model from a parsed [`IcxvCheckpoint`],
    /// rejecting any checkpoint that declares an unknown REQUIRED feature group.
    pub fn try_from_checkpoint(ckpt: IcxvCheckpoint) -> Result<Self, IcxvError> {
        for g in &ckpt.feature_schema.entries {
            if (g.flags & FEATURE_GROUP_FLAG_REQUIRED) != 0 {
                if g.group_id == 0 || g.group_id > ICXV_MAX_KNOWN_FEATURE_GROUP_ID {
                    return Err(IcxvError::MalformedTlv {
                        tag: TLV_TAG_FEATURE_SCHEMA,
                        reason: format!(
                            "unknown REQUIRED feature group_id {} (client supports 1..={ICXV_MAX_KNOWN_FEATURE_GROUP_ID})",
                            g.group_id
                        ),
                    });
                }
                let end = usize::from(g.offset) + usize::from(g.dim);
                if end > ICXV_FEATURE_DIM_V1 {
                    return Err(IcxvError::MalformedTlv {
                        tag: TLV_TAG_FEATURE_SCHEMA,
                        reason: format!(
                            "REQUIRED feature group {} range [{}..{end}) exceeds client feature dim {ICXV_FEATURE_DIM_V1}",
                            g.group_id, g.offset
                        ),
                    });
                }
            }
        }

        let sim_to_model = build_sim_to_model_map(&ckpt.action_table);
        let stem_reordered_v1 = ckpt.weights.stem.in_dim == ICXV_FEATURE_DIM_V1;
        let stem = if stem_reordered_v1 {
            PackedLinear::from_params_reordered(ckpt.weights.stem, &STEM_COL_ORDER_V1)
        } else {
            PackedLinear::from_params(ckpt.weights.stem)
        };
        let film = match (ckpt.film_spec, ckpt.weights.film) {
            (Some(spec), Some(fp)) => Some(RuntimeFilm {
                spec,
                fc1_weight: fp.fc1.weight,
                fc1_bias: fp.fc1.bias,
                fc2_weight: fp.fc2.weight,
                fc2_bias: fp.fc2.bias,
            }),
            _ => None,
        };
        let blocks = ckpt
            .weights
            .blocks
            .into_iter()
            .map(|b| match b {
                BlockParams::PreLnSilu { ln, fc1, fc2 } => RuntimeBlock::PreLnSilu {
                    ln,
                    fc1: PackedLinear::from_params(fc1),
                    fc2: PackedLinear::from_params(fc2),
                },
                BlockParams::PreLnSwiGlu { ln, gate_up, down } => RuntimeBlock::PreLnSwiGlu {
                    ln,
                    gate_up: PackedLinear::from_params(gate_up),
                    down: PackedLinear::from_params(down),
                },
            })
            .collect();
        let policy = PackedLinear::from_params(ckpt.weights.policy);
        let value = PackedLinear::from_params(ckpt.weights.value);
        let mut search_value_out_dim = 0usize;
        for entry in &ckpt.head_spec.entries {
            if matches!(
                entry.head_kind,
                HeadKind::URaw | HeadKind::ESteps | HeadKind::PComp | HeadKind::PFull
            ) {
                let end = usize::from(entry.offset) + usize::from(entry.dim);
                search_value_out_dim = search_value_out_dim.max(end);
            }
        }
        let search_value_out_dim = search_value_out_dim.min(value.out_dim);

        Ok(Self {
            header: ckpt.header,
            action_table: ckpt.action_table,
            feature_schema: ckpt.feature_schema,
            head_spec: ckpt.head_spec,
            metadata_json: ckpt.metadata_json,
            sim_to_model,
            stem,
            stem_reordered_v1,
            film,
            blocks,
            head_ln: ckpt.weights.head_ln,
            policy,
            value,
            search_value_out_dim,
        })
    }

    /// Build a runtime inference model from a validated [`IcxvCheckpoint`].
    /// Panics if the checkpoint declares an unknown REQUIRED feature group; prefer [`Self::try_from_checkpoint`].
    pub fn from_checkpoint(ckpt: IcxvCheckpoint) -> Self {
        Self::try_from_checkpoint(ckpt).expect("valid ICXV v1 checkpoint")
    }

    /// No-op compatibility hook: weights are already stored natively in single-copy `o16` packed
    /// format at load time (zero duplicate memory for both `B=1` desktop solvers and `B=8` actors).
    #[inline]
    pub fn prepare_packed_weights(&self) {}

    /// Always `true`: weights are stored natively in single-copy `o16` packed layout.
    #[inline]
    pub fn has_packed_weights(&self) -> bool {
        true
    }

    #[inline]
    pub const fn header(&self) -> &IcxvHeader {
        &self.header
    }

    #[inline]
    pub fn action_table(&self) -> &[String] {
        &self.action_table
    }

    #[inline]
    pub fn feature_schema(&self) -> &FeatureSchema {
        &self.feature_schema
    }

    #[inline]
    pub fn head_spec(&self) -> &HeadSpec {
        &self.head_spec
    }

    #[inline]
    pub fn film_spec(&self) -> Option<&FilmSpec> {
        self.film.as_ref().map(|f| &f.spec)
    }

    #[inline]
    pub fn metadata_json(&self) -> Option<&str> {
        self.metadata_json.as_deref()
    }

    #[inline]
    pub const fn sim_to_model(&self) -> &[Option<u16>; SIM_ACTION_COUNT] {
        &self.sim_to_model
    }

    /// Exact trainable parameter count (excluding alignment padding).
    pub fn num_params(&self) -> usize {
        let mut n = self.stem.in_dim * self.stem.out_dim + self.stem.out_dim;
        if let Some(ref f) = self.film {
            n += f.fc1_weight.len() + f.fc1_bias.len() + f.fc2_weight.len() + f.fc2_bias.len();
        }
        for blk in &self.blocks {
            match blk {
                RuntimeBlock::PreLnSilu { ln, fc1, fc2 } => {
                    n += ln.gamma.len()
                        + ln.beta.len()
                        + fc1.in_dim * fc1.out_dim
                        + fc1.out_dim
                        + fc2.in_dim * fc2.out_dim
                        + fc2.out_dim;
                }
                RuntimeBlock::PreLnSwiGlu { ln, gate_up, down } => {
                    n += ln.gamma.len()
                        + ln.beta.len()
                        + gate_up.in_dim * gate_up.out_dim
                        + gate_up.out_dim
                        + down.in_dim * down.out_dim
                        + down.out_dim;
                }
            }
        }
        n += self.head_ln.gamma.len()
            + self.head_ln.beta.len()
            + self.policy.in_dim * self.policy.out_dim
            + self.policy.out_dim
            + self.value.in_dim * self.value.out_dim
            + self.value.out_dim;
        n
    }

    /// Map an arbitrary slice of canonical PascalCase action names to model policy indices.
    pub fn map_action_names(&self, names: &[&str]) -> Vec<Option<u16>> {
        names
            .iter()
            .map(|&name| {
                self.action_table
                    .iter()
                    .position(|a| a == name)
                    .map(|idx| idx as u16)
            })
            .collect()
    }

    #[inline]
    fn base_block_ln(&self, block_idx: usize) -> (&[f32], &[f32]) {
        match &self.blocks[block_idx] {
            RuntimeBlock::PreLnSilu { ln, .. } | RuntimeBlock::PreLnSwiGlu { ln, .. } => {
                (&ln.gamma, &ln.beta)
            }
        }
    }

    /// Precompute Root-Folded Bounded FiLM LayerNorm parameters and 27-dim static Stem bias once
    /// at the search root.
    pub fn prepare_root(
        &self,
        spec: &ExpertRecipeSpec,
        weights: &UtilityWeights,
        u: f32,
        horizon_active: bool,
    ) -> IcxvRootContext {
        let feat_ctx = StaticFeatureContextV1::new(
            spec,
            spec.effective_quality_tiers(),
            *weights,
            u,
            horizon_active,
        );
        self.prepare_root_from_features(feat_ctx.root_template())
    }

    /// Precompute Root-Folded Bounded FiLM LayerNorm parameters and 27-dim static Stem bias
    /// (`768 B` for `H=192`) from an arbitrary feature vector.
    pub fn prepare_root_from_features(&self, root_features: &[f32]) -> IcxvRootContext {
        let h = usize::from(self.header.hidden_dim);
        let b = usize::from(self.header.num_blocks);

        // Pre-fold the 27 root-invariant static Stem features into `folded_stem_bias` (4*H bytes).
        let (folded_stem_bias, root_static_27) =
            if self.stem_reordered_v1 && root_features.len() >= ICXV_FEATURE_DIM_V1 {
                let mut s27 = [0.0f32; 27];
                for (j, &idx) in ICXV_STATIC_FEATURE_INDICES_V1.iter().enumerate() {
                    s27[j] = root_features[idx];
                }
                let mut fb = self.stem.bias.clone();
                let out_tiles = h.div_ceil(16);
                let tile_stride = ICXV_FEATURE_DIM_V1 * 16;
                for t in 0..out_tiles {
                    let o_base = t * 16;
                    let valid = (h - o_base).min(16);
                    let w_tile = &self.stem.weight_o16[t * tile_stride..(t + 1) * tile_stride];
                    for (j, &val) in s27.iter().enumerate() {
                        if val == 0.0 {
                            continue;
                        }
                        let w_col = &w_tile[(101 + j) * 16..(101 + j + 1) * 16];
                        for lane in 0..valid {
                            fb[o_base + lane] = w_col[lane].mul_add(val, fb[o_base + lane]);
                        }
                    }
                }
                (Some(fb), Some(s27))
            } else {
                (None, None)
            };

        let Some(ref film) = self.film else {
            return IcxvRootContext {
                hidden_dim: h,
                num_blocks: b,
                folded_gamma: None,
                folded_beta: None,
                folded_stem_bias,
                root_static_27,
            };
        };

        let delta = self.eval_film_deltas(film, root_features);
        let total_layers = b + 1;
        let mut folded_gamma = vec![0.0f32; total_layers * h];
        let mut folded_beta = vec![0.0f32; total_layers * h];

        let mut film_slot = 0usize;
        for layer_idx in 0..total_layers {
            let (base_g, base_b) = if layer_idx < b {
                self.base_block_ln(layer_idx)
            } else {
                (&self.head_ln.gamma[..], &self.head_ln.beta[..])
            };
            let dst_g = &mut folded_gamma[layer_idx * h..(layer_idx + 1) * h];
            let dst_b = &mut folded_beta[layer_idx * h..(layer_idx + 1) * h];

            if layer_idx < 32 && (film.spec.apply_mask & (1u32 << layer_idx)) != 0 {
                let dg = &delta[film_slot * 2 * h..film_slot * 2 * h + h];
                let db = &delta[film_slot * 2 * h + h..(film_slot + 1) * 2 * h];
                for i in 0..h {
                    let scale = 1.0 + dg[i];
                    dst_g[i] = scale * base_g[i];
                    dst_b[i] = scale * base_b[i] + db[i];
                }
                film_slot += 1;
            } else {
                dst_g.copy_from_slice(base_g);
                dst_b.copy_from_slice(base_b);
            }
        }

        IcxvRootContext {
            hidden_dim: h,
            num_blocks: b,
            folded_gamma: Some(folded_gamma),
            folded_beta: Some(folded_beta),
            folded_stem_bias,
            root_static_27,
        }
    }

    fn eval_film_deltas(&self, film: &RuntimeFilm, features: &[f32]) -> Vec<f32> {
        let c = usize::from(film.spec.cond_dim);
        let f_hid = usize::from(film.spec.film_hidden);
        let out_dim = film.fc2_bias.len();
        let bound = film.spec.scale_bound;

        if c <= 64 && f_hid <= 256 {
            let mut cond = [0.0f32; 64];
            for (dst, &idx) in cond[..c].iter_mut().zip(film.spec.cond_indices.iter()) {
                let i = usize::from(idx);
                *dst = if i < features.len() { features[i] } else { 0.0 };
            }
            let mut h1 = [0.0f32; 256];
            let mut h1_act = [0.0f32; 256];
            linear_forward_vec(
                &film.fc1_weight,
                &film.fc1_bias,
                &cond[..c],
                &mut h1[..f_hid],
                c,
                f_hid,
            );
            apply_silu_simd(&h1[..f_hid], &mut h1_act[..f_hid]);

            let mut raw = vec![0.0f32; out_dim];
            linear_forward_vec(
                &film.fc2_weight,
                &film.fc2_bias,
                &h1_act[..f_hid],
                &mut raw,
                f_hid,
                out_dim,
            );
            for x in &mut raw {
                *x = bound * x.tanh();
            }
            return raw;
        }

        let mut cond = vec![0.0f32; c];
        for (dst, &idx) in cond.iter_mut().zip(film.spec.cond_indices.iter()) {
            let i = usize::from(idx);
            *dst = if i < features.len() { features[i] } else { 0.0 };
        }
        let mut h1 = vec![0.0f32; f_hid];
        linear_forward_vec(&film.fc1_weight, &film.fc1_bias, &cond, &mut h1, c, f_hid);
        let mut h1_act = vec![0.0f32; f_hid];
        apply_silu_simd(&h1, &mut h1_act);

        let mut raw = vec![0.0f32; out_dim];
        linear_forward_vec(
            &film.fc2_weight,
            &film.fc2_bias,
            &h1_act,
            &mut raw,
            f_hid,
            out_dim,
        );
        for x in &mut raw {
            *x = bound * x.tanh();
        }
        raw
    }

    /// Single-sample zero-heap-allocation forward pass (when dims fit in `ICXV_MAX_STACK_BUF = 512`).
    ///
    /// Dispatches once across runtime SIMD ISA (`AVX-512` / `AVX2+FMA` / `SSE2` / `NEON`).
    pub fn infer(
        &self,
        root_ctx: &IcxvRootContext,
        features: &[f32],
        legal_mask: &[bool; SIM_ACTION_COUNT],
    ) -> ModelOutput {
        self.infer_internal(root_ctx, features, legal_mask, false, None)
            .expect("auto ISA dispatch always succeeds")
    }

    /// Production search fast-path single-leaf inference.
    ///
    /// Skips projecting and decoding the 4 auxiliary heads (`EQualityRatio`, `PTier1`, `PTier2`,
    /// `PTier3`) that online search never consumes, returning `q_ratio: None, p_tiers: None`,
    /// while remaining mathematically equivalent (`< 1e-5`) to [`Self::infer`] on `policy_log_probs`,
    /// `u_mean`, `u_std`, `steps_mean`, `p_comp`, and `p_full`.
    pub fn infer_for_search(
        &self,
        root_ctx: &IcxvRootContext,
        features: &[f32],
        legal_mask: &[bool; SIM_ACTION_COUNT],
    ) -> ModelOutput {
        self.infer_internal(root_ctx, features, legal_mask, true, None)
            .expect("auto ISA dispatch always succeeds")
    }

    /// Run [`Self::infer`] explicitly on the requested [`SimdIsa`] (returns `None` if unsupported
    /// on the current CPU). Used for deterministic cross-ISA parity tests and benchmarks.
    pub fn infer_with_isa(
        &self,
        isa: SimdIsa,
        root_ctx: &IcxvRootContext,
        features: &[f32],
        legal_mask: &[bool; SIM_ACTION_COUNT],
    ) -> Option<ModelOutput> {
        self.infer_internal(root_ctx, features, legal_mask, false, Some(isa))
    }

    /// Run [`Self::infer_for_search`] explicitly on the requested [`SimdIsa`] (returns `None` if
    /// unsupported on the current CPU).
    pub fn infer_for_search_with_isa(
        &self,
        isa: SimdIsa,
        root_ctx: &IcxvRootContext,
        features: &[f32],
        legal_mask: &[bool; SIM_ACTION_COUNT],
    ) -> Option<ModelOutput> {
        self.infer_internal(root_ctx, features, legal_mask, true, Some(isa))
    }

    #[inline]
    fn infer_internal(
        &self,
        root_ctx: &IcxvRootContext,
        features: &[f32],
        legal_mask: &[bool; SIM_ACTION_COUNT],
        search_only: bool,
        forced_isa: Option<SimdIsa>,
    ) -> Option<ModelOutput> {
        let a = usize::from(self.header.num_actions);
        let v_out = if search_only {
            self.search_value_out_dim
        } else {
            usize::from(self.header.num_value_logits)
        };
        let h = usize::from(self.header.hidden_dim);
        let ff = usize::from(self.header.ff_dim);

        let fits_compact = h <= ICXV_COMPACT_STACK_BUF
            && (self.header.backbone_id == BackboneId::PreLnSilu
                || 2 * ff <= ICXV_COMPACT_STACK_BUF)
            && a <= ICXV_COMPACT_STACK_BUF
            && v_out <= ICXV_COMPACT_STACK_BUF;

        let fits_stack = fits_compact
            || (h <= ICXV_MAX_STACK_BUF
                && (self.header.backbone_id == BackboneId::PreLnSilu
                    || 2 * ff <= ICXV_MAX_STACK_BUF)
                && a <= ICXV_MAX_STACK_BUF
                && v_out <= ICXV_MAX_STACK_BUF);

        if fits_stack {
            struct Op<'a> {
                model: &'a IcxvModel,
                root_ctx: &'a IcxvRootContext,
                features: &'a [f32],
                legal_mask: &'a [bool; SIM_ACTION_COUNT],
                a: usize,
                v_out: usize,
                search_only: bool,
                fits_compact: bool,
            }
            impl SimdDispatchOp for Op<'_> {
                type Output = ModelOutput;
                #[inline(always)]
                fn run_simd<S: Simd>(self, simd: S) -> ModelOutput {
                    if self.fits_compact {
                        let mut pol_buf = [0.0f32; ICXV_COMPACT_STACK_BUF];
                        let mut val_buf = [0.0f32; ICXV_COMPACT_STACK_BUF];
                        self.model
                            .forward_raw_stack_simd::<S, ICXV_COMPACT_STACK_BUF>(
                                simd,
                                self.root_ctx,
                                self.features,
                                &mut pol_buf[..self.a],
                                &mut val_buf[..self.v_out],
                            );
                        self.model.decode_output_simd(
                            simd,
                            &pol_buf[..self.a],
                            &val_buf[..self.v_out],
                            self.legal_mask,
                            self.search_only,
                        )
                    } else {
                        let mut pol_buf = [0.0f32; ICXV_MAX_STACK_BUF];
                        let mut val_buf = [0.0f32; ICXV_MAX_STACK_BUF];
                        self.model.forward_raw_stack_simd::<S, ICXV_MAX_STACK_BUF>(
                            simd,
                            self.root_ctx,
                            self.features,
                            &mut pol_buf[..self.a],
                            &mut val_buf[..self.v_out],
                        );
                        self.model.decode_output_simd(
                            simd,
                            &pol_buf[..self.a],
                            &val_buf[..self.v_out],
                            self.legal_mask,
                            self.search_only,
                        )
                    }
                }
                #[inline(always)]
                fn run_sse2(self) -> ModelOutput {
                    if self.fits_compact {
                        let mut pol_buf = [0.0f32; ICXV_COMPACT_STACK_BUF];
                        let mut val_buf = [0.0f32; ICXV_COMPACT_STACK_BUF];
                        self.model.forward_raw_stack_sse2::<ICXV_COMPACT_STACK_BUF>(
                            self.root_ctx,
                            self.features,
                            &mut pol_buf[..self.a],
                            &mut val_buf[..self.v_out],
                        );
                        self.model.decode_output_sse2(
                            &pol_buf[..self.a],
                            &val_buf[..self.v_out],
                            self.legal_mask,
                            self.search_only,
                        )
                    } else {
                        let mut pol_buf = [0.0f32; ICXV_MAX_STACK_BUF];
                        let mut val_buf = [0.0f32; ICXV_MAX_STACK_BUF];
                        self.model.forward_raw_stack_sse2::<ICXV_MAX_STACK_BUF>(
                            self.root_ctx,
                            self.features,
                            &mut pol_buf[..self.a],
                            &mut val_buf[..self.v_out],
                        );
                        self.model.decode_output_sse2(
                            &pol_buf[..self.a],
                            &val_buf[..self.v_out],
                            self.legal_mask,
                            self.search_only,
                        )
                    }
                }
            }
            let op = Op {
                model: self,
                root_ctx,
                features,
                legal_mask,
                a,
                v_out,
                search_only,
                fits_compact,
            };
            match forced_isa {
                Some(isa) => dispatch_simd_with_isa(isa, op),
                None => Some(dispatch_simd(op)),
            }
        } else {
            let mut pol_buf = vec![0.0f32; a];
            let mut val_buf = vec![0.0f32; v_out];
            self.forward_raw_heap(root_ctx, features, &mut pol_buf, &mut val_buf);
            Some(self.decode_output_dispatch(&pol_buf, &val_buf, legal_mask, search_only))
        }
    }

    /// Run single-sample inference and return custom action-table masked log-probabilities for an
    /// arbitrary action view (e.g. 38 or 41 actions).
    pub fn infer_for_action_view(
        &self,
        root_ctx: &IcxvRootContext,
        features: &[f32],
        action_map: &[Option<u16>],
        legal_mask: &[bool],
    ) -> (Vec<f32>, ModelOutput) {
        debug_assert_eq!(action_map.len(), legal_mask.len());
        let a = usize::from(self.header.num_actions);
        let v = usize::from(self.header.num_value_logits);
        let mut pol_buf = vec![0.0f32; a];
        let mut val_buf = vec![0.0f32; v];
        let h = usize::from(self.header.hidden_dim);
        let ff = usize::from(self.header.ff_dim);
        let fits_stack = h <= ICXV_MAX_STACK_BUF
            && (self.header.backbone_id == BackboneId::PreLnSilu || 2 * ff <= ICXV_MAX_STACK_BUF);
        if fits_stack {
            self.forward_raw_stack(root_ctx, features, &mut pol_buf, &mut val_buf);
        } else {
            self.forward_raw_heap(root_ctx, features, &mut pol_buf, &mut val_buf);
        }

        let custom_log_probs = decode_mapped_log_softmax(&pol_buf, action_map, legal_mask);
        let default_mask = [true; SIM_ACTION_COUNT];
        let out = self.decode_output_dispatch(&pol_buf, &val_buf, &default_mask, false);
        (custom_log_probs, out)
    }

    /// Unfolded reference forward pass (explicitly computes FiLM and applies `(1 + dg)*LN(x) + db`
    /// without algebraic folding) for verifying Root-Folded FiLM bit-tight equivalence.
    pub fn infer_unfolded_film(
        &self,
        features: &[f32],
        legal_mask: &[bool; SIM_ACTION_COUNT],
    ) -> ModelOutput {
        let d = usize::from(self.header.feature_dim);
        let h = usize::from(self.header.hidden_dim);
        let ff = usize::from(self.header.ff_dim);
        let b = usize::from(self.header.num_blocks);
        let a = usize::from(self.header.num_actions);
        let v = usize::from(self.header.num_value_logits);

        let film_deltas = self
            .film
            .as_ref()
            .map(|f| (f.spec.apply_mask, self.eval_film_deltas(f, features)));

        let mut x = vec![0.0f32; h];
        let stem_in = self.prepare_stem_input_vec(features, d);
        self.stem.forward(&stem_in, &mut x);

        let mut norm_buf = vec![0.0f32; h];
        let mut delta_buf = vec![0.0f32; h];
        let mut film_slot = 0usize;

        for (blk_idx, blk) in self.blocks.iter().enumerate() {
            let (base_g, base_b) = self.base_block_ln(blk_idx);
            layer_norm_forward_infer_simd(&x, base_g, base_b, &mut norm_buf);
            if let Some((mask, ref deltas)) = film_deltas
                && blk_idx < 32
                && (mask & (1u32 << blk_idx)) != 0
            {
                let dg = &deltas[film_slot * 2 * h..film_slot * 2 * h + h];
                let db = &deltas[film_slot * 2 * h + h..(film_slot + 1) * 2 * h];
                for i in 0..h {
                    norm_buf[i] = (1.0 + dg[i]) * norm_buf[i] + db[i];
                }
                film_slot += 1;
            }

            match blk {
                RuntimeBlock::PreLnSilu { fc1, fc2, .. } => {
                    let mut act = vec![0.0f32; h];
                    fc1.forward_silu(&norm_buf, &mut act);
                    fc2.forward(&act, &mut delta_buf);
                }
                RuntimeBlock::PreLnSwiGlu { gate_up, down, .. } => {
                    let mut gu = vec![0.0f32; 2 * ff];
                    let mut swiglu = vec![0.0f32; ff];
                    gate_up.forward(&norm_buf, &mut gu);
                    apply_swiglu_simd(&gu[..ff], &gu[ff..2 * ff], &mut swiglu);
                    down.forward(&swiglu, &mut delta_buf);
                }
            }
            add_assign_slice_simd(&mut x, &delta_buf);
        }

        layer_norm_forward_infer_simd(&x, &self.head_ln.gamma, &self.head_ln.beta, &mut norm_buf);
        if let Some((mask, ref deltas)) = film_deltas
            && b < 32
            && (mask & (1u32 << b)) != 0
        {
            let dg = &deltas[film_slot * 2 * h..film_slot * 2 * h + h];
            let db = &deltas[film_slot * 2 * h + h..(film_slot + 1) * 2 * h];
            for i in 0..h {
                norm_buf[i] = (1.0 + dg[i]) * norm_buf[i] + db[i];
            }
        }

        let head_in = if self.header.has_head_act() {
            let mut act = vec![0.0f32; h];
            apply_silu_simd(&norm_buf, &mut act);
            act
        } else {
            norm_buf
        };

        let mut pol_buf = vec![0.0f32; a];
        let mut val_buf = vec![0.0f32; v];
        self.policy.forward(&head_in, &mut pol_buf);
        self.value.forward(&head_in, &mut val_buf);
        self.decode_output_dispatch(&pol_buf, &val_buf, legal_mask, false)
    }

    /// 4-sample micro-batch inference sharing weight loads across all 4 samples.
    pub fn infer_batch4(
        &self,
        root_ctx: &IcxvRootContext,
        features_batch: &[&[f32]; 4],
        legal_masks: &[[bool; SIM_ACTION_COUNT]; 4],
    ) -> [ModelOutput; 4] {
        self.infer_batch_packed::<4>(&[root_ctx; 4], features_batch, legal_masks)
    }

    /// Single-sample fast search inference (tail-batch `B=1` companion to
    /// [`Self::infer_batch_packed_fast_search`]).
    pub fn infer_single_fast_search(
        &self,
        root_ctx: &IcxvRootContext,
        features: &[f32],
        legal_mask: u64,
    ) -> FastSearchOutput {
        let a = usize::from(self.header.num_actions);
        let v_out = self.search_value_out_dim;
        let h = usize::from(self.header.hidden_dim);
        let ff = usize::from(self.header.ff_dim);

        let fits_compact = h <= ICXV_COMPACT_STACK_BUF
            && (self.header.backbone_id == BackboneId::PreLnSilu
                || 2 * ff <= ICXV_COMPACT_STACK_BUF)
            && a <= ICXV_COMPACT_STACK_BUF
            && v_out <= ICXV_COMPACT_STACK_BUF;

        let fits_stack = fits_compact
            || (h <= ICXV_MAX_STACK_BUF
                && (self.header.backbone_id == BackboneId::PreLnSilu
                    || 2 * ff <= ICXV_MAX_STACK_BUF)
                && a <= ICXV_MAX_STACK_BUF
                && v_out <= ICXV_MAX_STACK_BUF);

        if fits_stack {
            struct Op<'a> {
                model: &'a IcxvModel,
                root_ctx: &'a IcxvRootContext,
                features: &'a [f32],
                legal_mask: u64,
                a: usize,
                v_out: usize,
                fits_compact: bool,
            }
            impl SimdDispatchOp for Op<'_> {
                type Output = FastSearchOutput;
                #[inline(always)]
                fn run_simd<S: Simd>(self, simd: S) -> FastSearchOutput {
                    if self.fits_compact {
                        let mut pol_buf = [0.0f32; ICXV_COMPACT_STACK_BUF];
                        let mut val_buf = [0.0f32; ICXV_COMPACT_STACK_BUF];
                        self.model
                            .forward_raw_stack_simd::<S, ICXV_COMPACT_STACK_BUF>(
                                simd,
                                self.root_ctx,
                                self.features,
                                &mut pol_buf[..self.a],
                                &mut val_buf[..self.v_out],
                            );
                        self.model.decode_fast_search_simd(
                            simd,
                            &pol_buf[..self.a],
                            &val_buf[..self.v_out],
                            self.legal_mask,
                        )
                    } else {
                        let mut pol_buf = [0.0f32; ICXV_MAX_STACK_BUF];
                        let mut val_buf = [0.0f32; ICXV_MAX_STACK_BUF];
                        self.model.forward_raw_stack_simd::<S, ICXV_MAX_STACK_BUF>(
                            simd,
                            self.root_ctx,
                            self.features,
                            &mut pol_buf[..self.a],
                            &mut val_buf[..self.v_out],
                        );
                        self.model.decode_fast_search_simd(
                            simd,
                            &pol_buf[..self.a],
                            &val_buf[..self.v_out],
                            self.legal_mask,
                        )
                    }
                }
                #[inline(always)]
                fn run_sse2(self) -> FastSearchOutput {
                    if self.fits_compact {
                        let mut pol_buf = [0.0f32; ICXV_COMPACT_STACK_BUF];
                        let mut val_buf = [0.0f32; ICXV_COMPACT_STACK_BUF];
                        self.model.forward_raw_stack_sse2::<ICXV_COMPACT_STACK_BUF>(
                            self.root_ctx,
                            self.features,
                            &mut pol_buf[..self.a],
                            &mut val_buf[..self.v_out],
                        );
                        self.model.decode_fast_search_sse2(
                            &pol_buf[..self.a],
                            &val_buf[..self.v_out],
                            self.legal_mask,
                        )
                    } else {
                        let mut pol_buf = [0.0f32; ICXV_MAX_STACK_BUF];
                        let mut val_buf = [0.0f32; ICXV_MAX_STACK_BUF];
                        self.model.forward_raw_stack_sse2::<ICXV_MAX_STACK_BUF>(
                            self.root_ctx,
                            self.features,
                            &mut pol_buf[..self.a],
                            &mut val_buf[..self.v_out],
                        );
                        self.model.decode_fast_search_sse2(
                            &pol_buf[..self.a],
                            &val_buf[..self.v_out],
                            self.legal_mask,
                        )
                    }
                }
            }
            dispatch_simd(Op {
                model: self,
                root_ctx,
                features,
                legal_mask,
                a,
                v_out,
                fits_compact,
            })
        } else {
            let mut pol_buf = vec![0.0f32; a];
            let mut val_buf = vec![0.0f32; v_out];
            self.forward_raw_heap(root_ctx, features, &mut pol_buf, &mut val_buf);
            self.decode_fast_search(&pol_buf, &val_buf, legal_mask)
        }
    }

    /// Packed `[out_tiles][in_dim][16]` multi-root micro-batch inference returning full
    /// [`ModelOutput`] for arbitrary `const B: usize` (`B=4`, `B=8`, etc.).
    pub fn infer_batch_packed<const B: usize>(
        &self,
        root_ctxs: &[&IcxvRootContext; B],
        features: &[&[f32]; B],
        legal_masks: &[[bool; SIM_ACTION_COUNT]; B],
    ) -> [ModelOutput; B] {
        let a = usize::from(self.header.num_actions);
        let v = usize::from(self.header.num_value_logits);
        let h = usize::from(self.header.hidden_dim);
        let ff = usize::from(self.header.ff_dim);

        let fits_stack = h <= ICXV_MAX_STACK_BUF
            && (self.header.backbone_id == BackboneId::PreLnSilu || 2 * ff <= ICXV_MAX_STACK_BUF)
            && a <= ICXV_MAX_STACK_BUF
            && v <= ICXV_MAX_STACK_BUF;

        if !fits_stack {
            return std::array::from_fn(|b| self.infer(root_ctxs[b], features[b], &legal_masks[b]));
        }

        let (pol_buf, val_buf) = self.forward_raw_batch_packed_stack(root_ctxs, features);
        std::array::from_fn(|b| {
            self.decode_output_dispatch(&pol_buf[b][..a], &val_buf[b][..v], &legal_masks[b], false)
        })
    }

    /// High-throughput packed `[out_tiles][in_dim][16]` multi-root search inference
    /// (`B=8`, `B=4`, etc.) supporting independent cross-episode FiLM contexts (`root_ctxs`).
    pub fn infer_batch_packed_fast_search<const B: usize>(
        &self,
        root_ctxs: &[&IcxvRootContext; B],
        features: &[&[f32]; B],
        legal_masks: &[u64; B],
    ) -> [FastSearchOutput; B] {
        let a = usize::from(self.header.num_actions);
        let v = usize::from(self.header.num_value_logits);
        let h = usize::from(self.header.hidden_dim);
        let ff = usize::from(self.header.ff_dim);

        let fits_stack = h <= ICXV_MAX_STACK_BUF
            && (self.header.backbone_id == BackboneId::PreLnSilu || 2 * ff <= ICXV_MAX_STACK_BUF)
            && a <= ICXV_MAX_STACK_BUF
            && v <= ICXV_MAX_STACK_BUF;

        if !fits_stack {
            return std::array::from_fn(|b| {
                self.infer_single_fast_search(root_ctxs[b], features[b], legal_masks[b])
            });
        }

        let (pol_buf, val_buf) = self.forward_raw_batch_packed_stack(root_ctxs, features);
        std::array::from_fn(|b| {
            self.decode_fast_search(&pol_buf[b][..a], &val_buf[b][..v], legal_masks[b])
        })
    }

    #[inline]
    fn prepare_stem_input_vec(&self, features: &[f32], d: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; d];
        if self.stem_reordered_v1 {
            for (k_dst, &k_src) in STEM_COL_ORDER_V1.iter().enumerate() {
                if k_src < features.len() {
                    out[k_dst] = features[k_src];
                }
            }
        } else {
            let n = features.len().min(d);
            out[..n].copy_from_slice(&features[..n]);
        }
        out
    }

    #[inline]
    fn forward_raw_batch_packed_stack<const B: usize>(
        &self,
        root_ctxs: &[&IcxvRootContext; B],
        features: &[&[f32]; B],
    ) -> (
        [[f32; ICXV_MAX_STACK_BUF]; B],
        [[f32; ICXV_MAX_STACK_BUF]; B],
    ) {
        struct Op<'a, const B: usize> {
            model: &'a IcxvModel,
            root_ctxs: &'a [&'a IcxvRootContext; B],
            features: &'a [&'a [f32]; B],
        }
        impl<const B: usize> SimdDispatchOp for Op<'_, B> {
            type Output = (
                [[f32; ICXV_MAX_STACK_BUF]; B],
                [[f32; ICXV_MAX_STACK_BUF]; B],
            );
            #[inline(always)]
            fn run_simd<S: Simd>(self, simd: S) -> Self::Output {
                self.model
                    .forward_raw_batch_packed_stack_simd(simd, self.root_ctxs, self.features)
            }
            #[inline(always)]
            fn run_sse2(self) -> Self::Output {
                self.model
                    .forward_raw_batch_packed_stack_sse2(self.root_ctxs, self.features)
            }
        }
        dispatch_simd(Op {
            model: self,
            root_ctxs,
            features,
        })
    }

    #[inline(always)]
    fn forward_raw_batch_packed_stack_simd<S: Simd, const B: usize>(
        &self,
        simd: S,
        root_ctxs: &[&IcxvRootContext; B],
        features: &[&[f32]; B],
    ) -> (
        [[f32; ICXV_MAX_STACK_BUF]; B],
        [[f32; ICXV_MAX_STACK_BUF]; B],
    ) {
        let d = usize::from(self.header.feature_dim);
        let h = usize::from(self.header.hidden_dim);
        let a = usize::from(self.header.num_actions);
        let v = usize::from(self.header.num_value_logits);
        let num_blocks = self.blocks.len();

        let mut x = [[0.0f32; ICXV_MAX_STACK_BUF]; B];
        let mut u = [[0.0f32; ICXV_MAX_STACK_BUF]; B];
        let mut z = [[0.0f32; ICXV_MAX_STACK_BUF]; B];

        let mut first_g = [&self.head_ln.gamma[..]; B];
        let mut first_b = [&self.head_ln.beta[..]; B];
        for b in 0..B {
            let (g, bt) = if num_blocks > 0 {
                root_ctxs[b].block_ln(self, 0)
            } else {
                root_ctxs[b].head_ln(self)
            };
            first_g[b] = g;
            first_b[b] = bt;
        }

        if self.stem_reordered_v1 {
            let mut reordered = [[0.0f32; ICXV_FEATURE_DIM_V1]; B];
            for b in 0..B {
                let f = features[b];
                if f.len() >= ICXV_FEATURE_DIM_V1 {
                    for (k_dst, &k_src) in STEM_COL_ORDER_V1.iter().enumerate() {
                        reordered[b][k_dst] = f[k_src];
                    }
                } else {
                    for (k_dst, &k_src) in STEM_COL_ORDER_V1.iter().enumerate() {
                        if k_src < f.len() {
                            reordered[b][k_dst] = f[k_src];
                        }
                    }
                }
            }
            let in_refs: [&[f32]; B] = std::array::from_fn(|b| &reordered[b][..]);
            let mut x_mut: [&mut [f32]; B] = x.each_mut().map(|row| &mut row[..h]);
            let mut u_mut: [&mut [f32]; B] = u.each_mut().map(|row| &mut row[..h]);
            linear_packed_batch_o16_preln_impl_simd::<S, B, false>(
                simd,
                &self.stem.weight_o16,
                &self.stem.bias,
                &in_refs,
                &mut x_mut,
                &first_g,
                &first_b,
                &mut u_mut,
                self.stem.in_dim,
                h,
            );
        } else {
            let in_refs: [&[f32]; B] = std::array::from_fn(|b| {
                let f = features[b];
                &f[..f.len().min(d)]
            });
            let mut x_mut: [&mut [f32]; B] = x.each_mut().map(|row| &mut row[..h]);
            let mut u_mut: [&mut [f32]; B] = u.each_mut().map(|row| &mut row[..h]);
            linear_packed_batch_o16_preln_impl_simd::<S, B, false>(
                simd,
                &self.stem.weight_o16,
                &self.stem.bias,
                &in_refs,
                &mut x_mut,
                &first_g,
                &first_b,
                &mut u_mut,
                self.stem.in_dim,
                h,
            );
        }

        for (blk_idx, blk) in self.blocks.iter().enumerate() {
            let mut next_g = [&self.head_ln.gamma[..]; B];
            let mut next_b = [&self.head_ln.beta[..]; B];
            for b in 0..B {
                let (g, bt) = if blk_idx + 1 < num_blocks {
                    root_ctxs[b].block_ln(self, blk_idx + 1)
                } else {
                    root_ctxs[b].head_ln(self)
                };
                next_g[b] = g;
                next_b[b] = bt;
            }

            match blk {
                RuntimeBlock::PreLnSilu { fc1, fc2, .. } => {
                    {
                        let u_refs: [&[f32]; B] = std::array::from_fn(|b| &u[b][..h]);
                        let mut z_mut: [&mut [f32]; B] = z.each_mut().map(|row| &mut row[..h]);
                        linear_packed_batch_o16_impl_simd::<S, B, true>(
                            simd,
                            &fc1.weight_o16,
                            &fc1.bias,
                            &u_refs,
                            &mut z_mut,
                            fc1.in_dim,
                            h,
                        );
                    }
                    {
                        let z_refs: [&[f32]; B] = std::array::from_fn(|b| &z[b][..h]);
                        let mut x_mut: [&mut [f32]; B] = x.each_mut().map(|row| &mut row[..h]);
                        let mut u_mut: [&mut [f32]; B] = u.each_mut().map(|row| &mut row[..h]);
                        linear_packed_batch_o16_preln_impl_simd::<S, B, true>(
                            simd,
                            &fc2.weight_o16,
                            &fc2.bias,
                            &z_refs,
                            &mut x_mut,
                            &next_g,
                            &next_b,
                            &mut u_mut,
                            fc2.in_dim,
                            h,
                        );
                    }
                }
                RuntimeBlock::PreLnSwiGlu { gate_up, down, .. } => {
                    let ff = usize::from(self.header.ff_dim);
                    let gu_dim = 2 * ff;
                    {
                        let u_refs: [&[f32]; B] = std::array::from_fn(|b| &u[b][..h]);
                        let mut z_mut: [&mut [f32]; B] = z.each_mut().map(|row| &mut row[..gu_dim]);
                        linear_packed_batch_o16_impl_simd::<S, B, false>(
                            simd,
                            &gate_up.weight_o16,
                            &gate_up.bias,
                            &u_refs,
                            &mut z_mut,
                            gate_up.in_dim,
                            gu_dim,
                        );
                    }
                    let mut act = [[0.0f32; ICXV_MAX_STACK_BUF]; B];
                    for b in 0..B {
                        apply_swiglu_simd_with(
                            simd,
                            &z[b][..ff],
                            &z[b][ff..gu_dim],
                            &mut act[b][..ff],
                        );
                    }
                    {
                        let act_refs: [&[f32]; B] = std::array::from_fn(|b| &act[b][..ff]);
                        let mut x_mut: [&mut [f32]; B] = x.each_mut().map(|row| &mut row[..h]);
                        let mut u_mut: [&mut [f32]; B] = u.each_mut().map(|row| &mut row[..h]);
                        linear_packed_batch_o16_preln_impl_simd::<S, B, true>(
                            simd,
                            &down.weight_o16,
                            &down.bias,
                            &act_refs,
                            &mut x_mut,
                            &next_g,
                            &next_b,
                            &mut u_mut,
                            down.in_dim,
                            h,
                        );
                    }
                }
            }
        }

        if self.header.has_head_act() {
            for b in 0..B {
                apply_silu_simd_with(simd, &u[b][..h], &mut z[b][..h]);
            }
            let head_refs: [&[f32]; B] = std::array::from_fn(|b| &z[b][..h]);
            {
                let mut pol_mut: [&mut [f32]; B] = x.each_mut().map(|row| &mut row[..a]);
                linear_packed_batch_o16_impl_simd::<S, B, false>(
                    simd,
                    &self.policy.weight_o16,
                    &self.policy.bias,
                    &head_refs,
                    &mut pol_mut,
                    self.policy.in_dim,
                    a,
                );
            }
            {
                let mut val_mut: [&mut [f32]; B] = u.each_mut().map(|row| &mut row[..v]);
                linear_packed_batch_o16_impl_simd::<S, B, false>(
                    simd,
                    &self.value.weight_o16,
                    &self.value.bias,
                    &head_refs,
                    &mut val_mut,
                    self.value.in_dim,
                    v,
                );
            }
            (x, u)
        } else {
            let head_refs: [&[f32]; B] = std::array::from_fn(|b| &u[b][..h]);
            {
                let mut pol_mut: [&mut [f32]; B] = x.each_mut().map(|row| &mut row[..a]);
                linear_packed_batch_o16_impl_simd::<S, B, false>(
                    simd,
                    &self.policy.weight_o16,
                    &self.policy.bias,
                    &head_refs,
                    &mut pol_mut,
                    self.policy.in_dim,
                    a,
                );
            }
            {
                let mut val_mut: [&mut [f32]; B] = z.each_mut().map(|row| &mut row[..v]);
                linear_packed_batch_o16_impl_simd::<S, B, false>(
                    simd,
                    &self.value.weight_o16,
                    &self.value.bias,
                    &head_refs,
                    &mut val_mut,
                    self.value.in_dim,
                    v,
                );
            }
            (x, z)
        }
    }

    #[inline(always)]
    fn forward_raw_batch_packed_stack_sse2<const B: usize>(
        &self,
        root_ctxs: &[&IcxvRootContext; B],
        features: &[&[f32]; B],
    ) -> (
        [[f32; ICXV_MAX_STACK_BUF]; B],
        [[f32; ICXV_MAX_STACK_BUF]; B],
    ) {
        let d = usize::from(self.header.feature_dim);
        let h = usize::from(self.header.hidden_dim);
        let a = usize::from(self.header.num_actions);
        let v = usize::from(self.header.num_value_logits);
        let num_blocks = self.blocks.len();

        let mut x = [[0.0f32; ICXV_MAX_STACK_BUF]; B];
        let mut u = [[0.0f32; ICXV_MAX_STACK_BUF]; B];
        let mut z = [[0.0f32; ICXV_MAX_STACK_BUF]; B];

        let mut first_g = [&self.head_ln.gamma[..]; B];
        let mut first_b = [&self.head_ln.beta[..]; B];
        for b in 0..B {
            let (g, bt) = if num_blocks > 0 {
                root_ctxs[b].block_ln(self, 0)
            } else {
                root_ctxs[b].head_ln(self)
            };
            first_g[b] = g;
            first_b[b] = bt;
        }

        if self.stem_reordered_v1 {
            let mut reordered = [[0.0f32; ICXV_FEATURE_DIM_V1]; B];
            for b in 0..B {
                let f = features[b];
                if f.len() >= ICXV_FEATURE_DIM_V1 {
                    for (k_dst, &k_src) in STEM_COL_ORDER_V1.iter().enumerate() {
                        reordered[b][k_dst] = f[k_src];
                    }
                } else {
                    for (k_dst, &k_src) in STEM_COL_ORDER_V1.iter().enumerate() {
                        if k_src < f.len() {
                            reordered[b][k_dst] = f[k_src];
                        }
                    }
                }
            }
            let in_refs: [&[f32]; B] = std::array::from_fn(|b| &reordered[b][..]);
            let mut x_mut: [&mut [f32]; B] = x.each_mut().map(|row| &mut row[..h]);
            let mut u_mut: [&mut [f32]; B] = u.each_mut().map(|row| &mut row[..h]);
            linear_packed_batch_o16_preln_impl_sse2::<B, false>(
                &self.stem.weight_o16,
                &self.stem.bias,
                &in_refs,
                &mut x_mut,
                &first_g,
                &first_b,
                &mut u_mut,
                self.stem.in_dim,
                h,
            );
        } else {
            let in_refs: [&[f32]; B] = std::array::from_fn(|b| {
                let f = features[b];
                &f[..f.len().min(d)]
            });
            let mut x_mut: [&mut [f32]; B] = x.each_mut().map(|row| &mut row[..h]);
            let mut u_mut: [&mut [f32]; B] = u.each_mut().map(|row| &mut row[..h]);
            linear_packed_batch_o16_preln_impl_sse2::<B, false>(
                &self.stem.weight_o16,
                &self.stem.bias,
                &in_refs,
                &mut x_mut,
                &first_g,
                &first_b,
                &mut u_mut,
                self.stem.in_dim,
                h,
            );
        }

        for (blk_idx, blk) in self.blocks.iter().enumerate() {
            let mut next_g = [&self.head_ln.gamma[..]; B];
            let mut next_b = [&self.head_ln.beta[..]; B];
            for b in 0..B {
                let (g, bt) = if blk_idx + 1 < num_blocks {
                    root_ctxs[b].block_ln(self, blk_idx + 1)
                } else {
                    root_ctxs[b].head_ln(self)
                };
                next_g[b] = g;
                next_b[b] = bt;
            }

            match blk {
                RuntimeBlock::PreLnSilu { fc1, fc2, .. } => {
                    {
                        let u_refs: [&[f32]; B] = std::array::from_fn(|b| &u[b][..h]);
                        let mut z_mut: [&mut [f32]; B] = z.each_mut().map(|row| &mut row[..h]);
                        linear_packed_batch_o16_impl_sse2::<B, true>(
                            &fc1.weight_o16,
                            &fc1.bias,
                            &u_refs,
                            &mut z_mut,
                            fc1.in_dim,
                            h,
                        );
                    }
                    {
                        let z_refs: [&[f32]; B] = std::array::from_fn(|b| &z[b][..h]);
                        let mut x_mut: [&mut [f32]; B] = x.each_mut().map(|row| &mut row[..h]);
                        let mut u_mut: [&mut [f32]; B] = u.each_mut().map(|row| &mut row[..h]);
                        linear_packed_batch_o16_preln_impl_sse2::<B, true>(
                            &fc2.weight_o16,
                            &fc2.bias,
                            &z_refs,
                            &mut x_mut,
                            &next_g,
                            &next_b,
                            &mut u_mut,
                            fc2.in_dim,
                            h,
                        );
                    }
                }
                RuntimeBlock::PreLnSwiGlu { gate_up, down, .. } => {
                    let ff = usize::from(self.header.ff_dim);
                    let gu_dim = 2 * ff;
                    {
                        let u_refs: [&[f32]; B] = std::array::from_fn(|b| &u[b][..h]);
                        let mut z_mut: [&mut [f32]; B] = z.each_mut().map(|row| &mut row[..gu_dim]);
                        linear_packed_batch_o16_impl_sse2::<B, false>(
                            &gate_up.weight_o16,
                            &gate_up.bias,
                            &u_refs,
                            &mut z_mut,
                            gate_up.in_dim,
                            gu_dim,
                        );
                    }
                    let mut act = [[0.0f32; ICXV_MAX_STACK_BUF]; B];
                    for b in 0..B {
                        apply_swiglu_sse2(&z[b][..ff], &z[b][ff..gu_dim], &mut act[b][..ff]);
                    }
                    {
                        let act_refs: [&[f32]; B] = std::array::from_fn(|b| &act[b][..ff]);
                        let mut x_mut: [&mut [f32]; B] = x.each_mut().map(|row| &mut row[..h]);
                        let mut u_mut: [&mut [f32]; B] = u.each_mut().map(|row| &mut row[..h]);
                        linear_packed_batch_o16_preln_impl_sse2::<B, true>(
                            &down.weight_o16,
                            &down.bias,
                            &act_refs,
                            &mut x_mut,
                            &next_g,
                            &next_b,
                            &mut u_mut,
                            down.in_dim,
                            h,
                        );
                    }
                }
            }
        }

        if self.header.has_head_act() {
            for b in 0..B {
                apply_silu_sse2(&u[b][..h], &mut z[b][..h]);
            }
            let head_refs: [&[f32]; B] = std::array::from_fn(|b| &z[b][..h]);
            {
                let mut pol_mut: [&mut [f32]; B] = x.each_mut().map(|row| &mut row[..a]);
                linear_packed_batch_o16_impl_sse2::<B, false>(
                    &self.policy.weight_o16,
                    &self.policy.bias,
                    &head_refs,
                    &mut pol_mut,
                    self.policy.in_dim,
                    a,
                );
            }
            {
                let mut val_mut: [&mut [f32]; B] = u.each_mut().map(|row| &mut row[..v]);
                linear_packed_batch_o16_impl_sse2::<B, false>(
                    &self.value.weight_o16,
                    &self.value.bias,
                    &head_refs,
                    &mut val_mut,
                    self.value.in_dim,
                    v,
                );
            }
            (x, u)
        } else {
            let head_refs: [&[f32]; B] = std::array::from_fn(|b| &u[b][..h]);
            {
                let mut pol_mut: [&mut [f32]; B] = x.each_mut().map(|row| &mut row[..a]);
                linear_packed_batch_o16_impl_sse2::<B, false>(
                    &self.policy.weight_o16,
                    &self.policy.bias,
                    &head_refs,
                    &mut pol_mut,
                    self.policy.in_dim,
                    a,
                );
            }
            {
                let mut val_mut: [&mut [f32]; B] = z.each_mut().map(|row| &mut row[..v]);
                linear_packed_batch_o16_impl_sse2::<B, false>(
                    &self.value.weight_o16,
                    &self.value.bias,
                    &head_refs,
                    &mut val_mut,
                    self.value.in_dim,
                    v,
                );
            }
            (x, z)
        }
    }

    #[inline(always)]
    fn forward_raw_stack_simd<S: Simd, const BUF: usize>(
        &self,
        simd: S,
        root_ctx: &IcxvRootContext,
        features: &[f32],
        policy_out: &mut [f32],
        value_out: &mut [f32],
    ) {
        let d = usize::from(self.header.feature_dim);
        let h = usize::from(self.header.hidden_dim);
        let ff = usize::from(self.header.ff_dim);
        let num_blocks = self.blocks.len();
        let has_head_act = self.header.has_head_act();

        let mut x = [0.0f32; BUF];
        let mut u = [0.0f32; BUF];
        let mut z = [0.0f32; BUF];

        let (first_g, first_b) = if num_blocks > 0 {
            root_ctx.block_ln(self, 0)
        } else {
            root_ctx.head_ln(self)
        };

        let stem_fuse_silu = num_blocks == 0 && has_head_act;
        if self.stem_reordered_v1 && features.len() >= ICXV_FEATURE_DIM_V1 {
            let (stem_bias, col_idx): (&[f32], &[usize]) =
                if let Some(fb) = root_ctx.stem_static_matches(features) {
                    (fb, &STEM_DYN_INDICES_V1)
                } else {
                    (&self.stem.bias, &STEM_COL_ORDER_V1)
                };
            if stem_fuse_silu {
                linear_packed_b1_o16_preln_indexed_simd::<S, true>(
                    simd,
                    &self.stem.weight_o16,
                    stem_bias,
                    features,
                    col_idx,
                    &mut x[..h],
                    first_g,
                    first_b,
                    &mut u[..h],
                    self.stem.in_dim,
                    h,
                );
            } else {
                linear_packed_b1_o16_preln_indexed_simd::<S, false>(
                    simd,
                    &self.stem.weight_o16,
                    stem_bias,
                    features,
                    col_idx,
                    &mut x[..h],
                    first_g,
                    first_b,
                    &mut u[..h],
                    self.stem.in_dim,
                    h,
                );
            }
        } else if self.stem_reordered_v1 {
            let mut f_pad = [0.0f32; ICXV_FEATURE_DIM_V1];
            f_pad[..features.len()].copy_from_slice(features);
            if stem_fuse_silu {
                linear_packed_b1_o16_preln_indexed_simd::<S, true>(
                    simd,
                    &self.stem.weight_o16,
                    &self.stem.bias,
                    &f_pad,
                    &STEM_COL_ORDER_V1,
                    &mut x[..h],
                    first_g,
                    first_b,
                    &mut u[..h],
                    self.stem.in_dim,
                    h,
                );
            } else {
                linear_packed_b1_o16_preln_indexed_simd::<S, false>(
                    simd,
                    &self.stem.weight_o16,
                    &self.stem.bias,
                    &f_pad,
                    &STEM_COL_ORDER_V1,
                    &mut x[..h],
                    first_g,
                    first_b,
                    &mut u[..h],
                    self.stem.in_dim,
                    h,
                );
            }
        } else if features.len() >= d {
            if stem_fuse_silu {
                linear_packed_b1_o16_preln_simd::<S, false, true>(
                    simd,
                    &self.stem.weight_o16,
                    &self.stem.bias,
                    &features[..d],
                    &mut x[..h],
                    first_g,
                    first_b,
                    &mut u[..h],
                    self.stem.in_dim,
                    d,
                    h,
                );
            } else {
                linear_packed_b1_o16_preln_simd::<S, false, false>(
                    simd,
                    &self.stem.weight_o16,
                    &self.stem.bias,
                    &features[..d],
                    &mut x[..h],
                    first_g,
                    first_b,
                    &mut u[..h],
                    self.stem.in_dim,
                    d,
                    h,
                );
            }
        } else {
            let mut f_pad = vec![0.0f32; d];
            f_pad[..features.len()].copy_from_slice(features);
            if stem_fuse_silu {
                linear_packed_b1_o16_preln_simd::<S, false, true>(
                    simd,
                    &self.stem.weight_o16,
                    &self.stem.bias,
                    &f_pad,
                    &mut x[..h],
                    first_g,
                    first_b,
                    &mut u[..h],
                    self.stem.in_dim,
                    d,
                    h,
                );
            } else {
                linear_packed_b1_o16_preln_simd::<S, false, false>(
                    simd,
                    &self.stem.weight_o16,
                    &self.stem.bias,
                    &f_pad,
                    &mut x[..h],
                    first_g,
                    first_b,
                    &mut u[..h],
                    self.stem.in_dim,
                    d,
                    h,
                );
            }
        }

        for (blk_idx, blk) in self.blocks.iter().enumerate() {
            let is_last = blk_idx + 1 == num_blocks;
            let (next_g, next_b) = if !is_last {
                root_ctx.block_ln(self, blk_idx + 1)
            } else {
                root_ctx.head_ln(self)
            };
            let fuse_head_silu = is_last && has_head_act;

            match blk {
                RuntimeBlock::PreLnSilu { fc1, fc2, .. } => {
                    linear_packed_b1_o16_simd::<S, true>(
                        simd,
                        &fc1.weight_o16,
                        &fc1.bias,
                        &u[..h],
                        &mut z[..h],
                        fc1.in_dim,
                        h,
                        h,
                    );
                    if fuse_head_silu {
                        linear_packed_b1_o16_preln_simd::<S, true, true>(
                            simd,
                            &fc2.weight_o16,
                            &fc2.bias,
                            &z[..h],
                            &mut x[..h],
                            next_g,
                            next_b,
                            &mut u[..h],
                            fc2.in_dim,
                            h,
                            h,
                        );
                    } else {
                        linear_packed_b1_o16_preln_simd::<S, true, false>(
                            simd,
                            &fc2.weight_o16,
                            &fc2.bias,
                            &z[..h],
                            &mut x[..h],
                            next_g,
                            next_b,
                            &mut u[..h],
                            fc2.in_dim,
                            h,
                            h,
                        );
                    }
                }
                RuntimeBlock::PreLnSwiGlu { gate_up, down, .. } => {
                    let gu_dim = 2 * ff;
                    let mut act = [0.0f32; BUF];
                    linear_packed_b1_o16_simd::<S, false>(
                        simd,
                        &gate_up.weight_o16,
                        &gate_up.bias,
                        &u[..h],
                        &mut z[..gu_dim],
                        gate_up.in_dim,
                        h,
                        gu_dim,
                    );
                    apply_swiglu_simd_with(simd, &z[..ff], &z[ff..gu_dim], &mut act[..ff]);
                    if fuse_head_silu {
                        linear_packed_b1_o16_preln_simd::<S, true, true>(
                            simd,
                            &down.weight_o16,
                            &down.bias,
                            &act[..ff],
                            &mut x[..h],
                            next_g,
                            next_b,
                            &mut u[..h],
                            down.in_dim,
                            ff,
                            h,
                        );
                    } else {
                        linear_packed_b1_o16_preln_simd::<S, true, false>(
                            simd,
                            &down.weight_o16,
                            &down.bias,
                            &act[..ff],
                            &mut x[..h],
                            next_g,
                            next_b,
                            &mut u[..h],
                            down.in_dim,
                            ff,
                            h,
                        );
                    }
                }
            }
        }

        linear_packed_b1_o16_simd::<S, false>(
            simd,
            &self.policy.weight_o16,
            &self.policy.bias,
            &u[..h],
            policy_out,
            self.policy.in_dim,
            h,
            policy_out.len(),
        );
        linear_packed_b1_o16_simd::<S, false>(
            simd,
            &self.value.weight_o16,
            &self.value.bias,
            &u[..h],
            value_out,
            self.value.in_dim,
            h,
            value_out.len(),
        );
    }

    #[inline(always)]
    fn forward_raw_stack_sse2<const BUF: usize>(
        &self,
        root_ctx: &IcxvRootContext,
        features: &[f32],
        policy_out: &mut [f32],
        value_out: &mut [f32],
    ) {
        let d = usize::from(self.header.feature_dim);
        let h = usize::from(self.header.hidden_dim);
        let ff = usize::from(self.header.ff_dim);
        let num_blocks = self.blocks.len();
        let has_head_act = self.header.has_head_act();

        let mut x = [0.0f32; BUF];
        let mut u = [0.0f32; BUF];
        let mut z = [0.0f32; BUF];

        let (first_g, first_b) = if num_blocks > 0 {
            root_ctx.block_ln(self, 0)
        } else {
            root_ctx.head_ln(self)
        };

        let stem_fuse_silu = num_blocks == 0 && has_head_act;
        if self.stem_reordered_v1 && features.len() >= ICXV_FEATURE_DIM_V1 {
            let (stem_bias, col_idx): (&[f32], &[usize]) =
                if let Some(fb) = root_ctx.stem_static_matches(features) {
                    (fb, &STEM_DYN_INDICES_V1)
                } else {
                    (&self.stem.bias, &STEM_COL_ORDER_V1)
                };
            if stem_fuse_silu {
                linear_packed_b1_o16_preln_indexed_sse2::<true>(
                    &self.stem.weight_o16,
                    stem_bias,
                    features,
                    col_idx,
                    &mut x[..h],
                    first_g,
                    first_b,
                    &mut u[..h],
                    self.stem.in_dim,
                    h,
                );
            } else {
                linear_packed_b1_o16_preln_indexed_sse2::<false>(
                    &self.stem.weight_o16,
                    stem_bias,
                    features,
                    col_idx,
                    &mut x[..h],
                    first_g,
                    first_b,
                    &mut u[..h],
                    self.stem.in_dim,
                    h,
                );
            }
        } else if self.stem_reordered_v1 {
            let mut f_pad = [0.0f32; ICXV_FEATURE_DIM_V1];
            f_pad[..features.len()].copy_from_slice(features);
            if stem_fuse_silu {
                linear_packed_b1_o16_preln_indexed_sse2::<true>(
                    &self.stem.weight_o16,
                    &self.stem.bias,
                    &f_pad,
                    &STEM_COL_ORDER_V1,
                    &mut x[..h],
                    first_g,
                    first_b,
                    &mut u[..h],
                    self.stem.in_dim,
                    h,
                );
            } else {
                linear_packed_b1_o16_preln_indexed_sse2::<false>(
                    &self.stem.weight_o16,
                    &self.stem.bias,
                    &f_pad,
                    &STEM_COL_ORDER_V1,
                    &mut x[..h],
                    first_g,
                    first_b,
                    &mut u[..h],
                    self.stem.in_dim,
                    h,
                );
            }
        } else if features.len() >= d {
            if stem_fuse_silu {
                linear_packed_b1_o16_preln_sse2::<false, true>(
                    &self.stem.weight_o16,
                    &self.stem.bias,
                    &features[..d],
                    &mut x[..h],
                    first_g,
                    first_b,
                    &mut u[..h],
                    self.stem.in_dim,
                    d,
                    h,
                );
            } else {
                linear_packed_b1_o16_preln_sse2::<false, false>(
                    &self.stem.weight_o16,
                    &self.stem.bias,
                    &features[..d],
                    &mut x[..h],
                    first_g,
                    first_b,
                    &mut u[..h],
                    self.stem.in_dim,
                    d,
                    h,
                );
            }
        } else {
            let mut f_pad = vec![0.0f32; d];
            f_pad[..features.len()].copy_from_slice(features);
            if stem_fuse_silu {
                linear_packed_b1_o16_preln_sse2::<false, true>(
                    &self.stem.weight_o16,
                    &self.stem.bias,
                    &f_pad,
                    &mut x[..h],
                    first_g,
                    first_b,
                    &mut u[..h],
                    self.stem.in_dim,
                    d,
                    h,
                );
            } else {
                linear_packed_b1_o16_preln_sse2::<false, false>(
                    &self.stem.weight_o16,
                    &self.stem.bias,
                    &f_pad,
                    &mut x[..h],
                    first_g,
                    first_b,
                    &mut u[..h],
                    self.stem.in_dim,
                    d,
                    h,
                );
            }
        }

        for (blk_idx, blk) in self.blocks.iter().enumerate() {
            let is_last = blk_idx + 1 == num_blocks;
            let (next_g, next_b) = if !is_last {
                root_ctx.block_ln(self, blk_idx + 1)
            } else {
                root_ctx.head_ln(self)
            };
            let fuse_head_silu = is_last && has_head_act;

            match blk {
                RuntimeBlock::PreLnSilu { fc1, fc2, .. } => {
                    linear_packed_b1_o16_sse2::<true>(
                        &fc1.weight_o16,
                        &fc1.bias,
                        &u[..h],
                        &mut z[..h],
                        fc1.in_dim,
                        h,
                        h,
                    );
                    if fuse_head_silu {
                        linear_packed_b1_o16_preln_sse2::<true, true>(
                            &fc2.weight_o16,
                            &fc2.bias,
                            &z[..h],
                            &mut x[..h],
                            next_g,
                            next_b,
                            &mut u[..h],
                            fc2.in_dim,
                            h,
                            h,
                        );
                    } else {
                        linear_packed_b1_o16_preln_sse2::<true, false>(
                            &fc2.weight_o16,
                            &fc2.bias,
                            &z[..h],
                            &mut x[..h],
                            next_g,
                            next_b,
                            &mut u[..h],
                            fc2.in_dim,
                            h,
                            h,
                        );
                    }
                }
                RuntimeBlock::PreLnSwiGlu { gate_up, down, .. } => {
                    let gu_dim = 2 * ff;
                    let mut act = [0.0f32; BUF];
                    linear_packed_b1_o16_sse2::<false>(
                        &gate_up.weight_o16,
                        &gate_up.bias,
                        &u[..h],
                        &mut z[..gu_dim],
                        gate_up.in_dim,
                        h,
                        gu_dim,
                    );
                    apply_swiglu_sse2(&z[..ff], &z[ff..gu_dim], &mut act[..ff]);
                    if fuse_head_silu {
                        linear_packed_b1_o16_preln_sse2::<true, true>(
                            &down.weight_o16,
                            &down.bias,
                            &act[..ff],
                            &mut x[..h],
                            next_g,
                            next_b,
                            &mut u[..h],
                            down.in_dim,
                            ff,
                            h,
                        );
                    } else {
                        linear_packed_b1_o16_preln_sse2::<true, false>(
                            &down.weight_o16,
                            &down.bias,
                            &act[..ff],
                            &mut x[..h],
                            next_g,
                            next_b,
                            &mut u[..h],
                            down.in_dim,
                            ff,
                            h,
                        );
                    }
                }
            }
        }

        linear_packed_b1_o16_sse2::<false>(
            &self.policy.weight_o16,
            &self.policy.bias,
            &u[..h],
            policy_out,
            self.policy.in_dim,
            h,
            policy_out.len(),
        );
        linear_packed_b1_o16_sse2::<false>(
            &self.value.weight_o16,
            &self.value.bias,
            &u[..h],
            value_out,
            self.value.in_dim,
            h,
            value_out.len(),
        );
    }

    fn forward_raw_stack(
        &self,
        root_ctx: &IcxvRootContext,
        features: &[f32],
        policy_out: &mut [f32],
        value_out: &mut [f32],
    ) {
        struct Op<'a> {
            model: &'a IcxvModel,
            root_ctx: &'a IcxvRootContext,
            features: &'a [f32],
            policy_out: &'a mut [f32],
            value_out: &'a mut [f32],
        }
        impl SimdDispatchOp for Op<'_> {
            type Output = ();
            #[inline(always)]
            fn run_simd<S: Simd>(self, simd: S) {
                self.model.forward_raw_stack_simd::<S, ICXV_MAX_STACK_BUF>(
                    simd,
                    self.root_ctx,
                    self.features,
                    self.policy_out,
                    self.value_out,
                );
            }
            #[inline(always)]
            fn run_sse2(self) {
                self.model.forward_raw_stack_sse2::<ICXV_MAX_STACK_BUF>(
                    self.root_ctx,
                    self.features,
                    self.policy_out,
                    self.value_out,
                );
            }
        }
        dispatch_simd(Op {
            model: self,
            root_ctx,
            features,
            policy_out,
            value_out,
        });
    }

    fn forward_raw_heap(
        &self,
        root_ctx: &IcxvRootContext,
        features: &[f32],
        policy_out: &mut [f32],
        value_out: &mut [f32],
    ) {
        let d = usize::from(self.header.feature_dim);
        let h = usize::from(self.header.hidden_dim);
        let ff = usize::from(self.header.ff_dim);
        let num_blocks = self.blocks.len();

        let mut x = vec![0.0f32; h];
        let mut u = vec![0.0f32; h];

        let (first_g, first_b) = if num_blocks > 0 {
            root_ctx.block_ln(self, 0)
        } else {
            root_ctx.head_ln(self)
        };

        let stem_in = self.prepare_stem_input_vec(features, d);
        self.stem
            .forward_preln(&stem_in, &mut x, first_g, first_b, &mut u);

        for (blk_idx, blk) in self.blocks.iter().enumerate() {
            let (next_g, next_b) = if blk_idx + 1 < num_blocks {
                root_ctx.block_ln(self, blk_idx + 1)
            } else {
                root_ctx.head_ln(self)
            };

            match blk {
                RuntimeBlock::PreLnSilu { fc1, fc2, .. } => {
                    let mut act = vec![0.0f32; h];
                    fc1.forward_silu(&u, &mut act);
                    fc2.forward_resadd_preln(&act, &mut x, next_g, next_b, &mut u);
                }
                RuntimeBlock::PreLnSwiGlu { gate_up, down, .. } => {
                    let mut gu = vec![0.0f32; 2 * ff];
                    let mut swiglu = vec![0.0f32; ff];
                    gate_up.forward(&u, &mut gu);
                    apply_swiglu_simd(&gu[..ff], &gu[ff..2 * ff], &mut swiglu);
                    down.forward_resadd_preln(&swiglu, &mut x, next_g, next_b, &mut u);
                }
            }
        }

        let head_in = if self.header.has_head_act() {
            let mut z = vec![0.0f32; h];
            apply_silu_simd(&u, &mut z);
            z
        } else {
            u
        };
        self.policy.forward(&head_in, policy_out);
        self.value.forward(&head_in, value_out);
    }

    #[inline(always)]
    fn decode_fast_search_simd<S: Simd>(
        &self,
        simd: S,
        policy_logits: &[f32],
        value_logits: &[f32],
        legal_mask: u64,
    ) -> FastSearchOutput {
        let mut pol = [f32::NEG_INFINITY; SIM_ACTION_COUNT];
        for (i, dst) in pol.iter_mut().enumerate() {
            if ((legal_mask >> i) & 1) != 0
                && let Some(m_idx) = self.sim_to_model[i]
            {
                *dst = policy_logits[usize::from(m_idx)];
            }
        }

        let mut u_mean = 0.0f32;
        let mut steps_mean = 0.0f32;
        let mut p_comp = 0.0f32;
        let mut p_full = 0.0f32;

        for entry in &self.head_spec.entries {
            let off = usize::from(entry.offset);
            let dim = usize::from(entry.dim);
            match entry.head_kind {
                HeadKind::URaw => {
                    u_mean = decode_head_mean_fast_simd(
                        simd,
                        &value_logits[off..off + dim],
                        entry.transform,
                        entry.range_min,
                        entry.range_max,
                    )
                    .clamp(0.0, 1.0);
                }
                HeadKind::ESteps => {
                    steps_mean = decode_head_mean_fast_simd(
                        simd,
                        &value_logits[off..off + dim],
                        entry.transform,
                        entry.range_min,
                        entry.range_max,
                    )
                    .max(0.0);
                }
                HeadKind::PComp => {
                    p_comp = decode_head_mean_fast_simd(
                        simd,
                        &value_logits[off..off + dim],
                        entry.transform,
                        entry.range_min,
                        entry.range_max,
                    )
                    .clamp(0.0, 1.0);
                }
                HeadKind::PFull => {
                    p_full = decode_head_mean_fast_simd(
                        simd,
                        &value_logits[off..off + dim],
                        entry.transform,
                        entry.range_min,
                        entry.range_max,
                    )
                    .clamp(0.0, 1.0);
                }
                _ => {}
            }
        }

        FastSearchOutput {
            policy_logits: pol,
            u_mean,
            steps_mean,
            p_comp,
            p_full,
        }
    }

    #[inline(always)]
    fn decode_fast_search_sse2(
        &self,
        policy_logits: &[f32],
        value_logits: &[f32],
        legal_mask: u64,
    ) -> FastSearchOutput {
        let mut pol = [f32::NEG_INFINITY; SIM_ACTION_COUNT];
        for (i, dst) in pol.iter_mut().enumerate() {
            if ((legal_mask >> i) & 1) != 0
                && let Some(m_idx) = self.sim_to_model[i]
            {
                *dst = policy_logits[usize::from(m_idx)];
            }
        }

        let mut u_mean = 0.0f32;
        let mut steps_mean = 0.0f32;
        let mut p_comp = 0.0f32;
        let mut p_full = 0.0f32;

        for entry in &self.head_spec.entries {
            let off = usize::from(entry.offset);
            let dim = usize::from(entry.dim);
            match entry.head_kind {
                HeadKind::URaw => {
                    u_mean = decode_head_mean_fast_sse2(
                        &value_logits[off..off + dim],
                        entry.transform,
                        entry.range_min,
                        entry.range_max,
                    )
                    .clamp(0.0, 1.0);
                }
                HeadKind::ESteps => {
                    steps_mean = decode_head_mean_fast_sse2(
                        &value_logits[off..off + dim],
                        entry.transform,
                        entry.range_min,
                        entry.range_max,
                    )
                    .max(0.0);
                }
                HeadKind::PComp => {
                    p_comp = decode_head_mean_fast_sse2(
                        &value_logits[off..off + dim],
                        entry.transform,
                        entry.range_min,
                        entry.range_max,
                    )
                    .clamp(0.0, 1.0);
                }
                HeadKind::PFull => {
                    p_full = decode_head_mean_fast_sse2(
                        &value_logits[off..off + dim],
                        entry.transform,
                        entry.range_min,
                        entry.range_max,
                    )
                    .clamp(0.0, 1.0);
                }
                _ => {}
            }
        }

        FastSearchOutput {
            policy_logits: pol,
            u_mean,
            steps_mean,
            p_comp,
            p_full,
        }
    }

    #[inline]
    fn decode_fast_search(
        &self,
        policy_logits: &[f32],
        value_logits: &[f32],
        legal_mask: u64,
    ) -> FastSearchOutput {
        struct Op<'a> {
            model: &'a IcxvModel,
            policy_logits: &'a [f32],
            value_logits: &'a [f32],
            legal_mask: u64,
        }
        impl SimdDispatchOp for Op<'_> {
            type Output = FastSearchOutput;
            #[inline(always)]
            fn run_simd<S: Simd>(self, simd: S) -> FastSearchOutput {
                self.model.decode_fast_search_simd(
                    simd,
                    self.policy_logits,
                    self.value_logits,
                    self.legal_mask,
                )
            }
            #[inline(always)]
            fn run_sse2(self) -> FastSearchOutput {
                self.model.decode_fast_search_sse2(
                    self.policy_logits,
                    self.value_logits,
                    self.legal_mask,
                )
            }
        }
        dispatch_simd(Op {
            model: self,
            policy_logits,
            value_logits,
            legal_mask,
        })
    }

    #[inline(always)]
    fn decode_output_simd<S: Simd>(
        &self,
        simd: S,
        policy_logits: &[f32],
        value_logits: &[f32],
        legal_mask: &[bool; SIM_ACTION_COUNT],
        search_only: bool,
    ) -> ModelOutput {
        let policy_log_probs =
            decode_sim_log_softmax(policy_logits, &self.sim_to_model, legal_mask);

        let mut u_mean = 0.0f32;
        let mut u_std: Option<f32> = None;
        let mut steps_mean = 0.0f32;
        let mut p_comp = 0.0f32;
        let mut p_full = 0.0f32;
        let mut q_ratio: Option<f32> = None;
        let mut tiers = [0.0f32; 3];
        let mut has_tiers = false;

        for entry in &self.head_spec.entries {
            let off = usize::from(entry.offset);
            let dim = usize::from(entry.dim);
            match entry.head_kind {
                HeadKind::URaw => {
                    let (mean, std_opt) = decode_head_slice_simd::<S, true>(
                        simd,
                        &value_logits[off..off + dim],
                        entry.transform,
                        entry.range_min,
                        entry.range_max,
                    );
                    u_mean = mean.clamp(0.0, 1.0);
                    u_std = std_opt;
                }
                HeadKind::PComp => {
                    p_comp = decode_head_mean_fast_simd(
                        simd,
                        &value_logits[off..off + dim],
                        entry.transform,
                        entry.range_min,
                        entry.range_max,
                    );
                }
                HeadKind::PFull => {
                    p_full = decode_head_mean_fast_simd(
                        simd,
                        &value_logits[off..off + dim],
                        entry.transform,
                        entry.range_min,
                        entry.range_max,
                    );
                }
                HeadKind::ESteps => {
                    steps_mean = decode_head_mean_fast_simd(
                        simd,
                        &value_logits[off..off + dim],
                        entry.transform,
                        entry.range_min,
                        entry.range_max,
                    );
                }
                HeadKind::EQualityRatio if !search_only => {
                    q_ratio = Some(decode_head_mean_fast_simd(
                        simd,
                        &value_logits[off..off + dim],
                        entry.transform,
                        entry.range_min,
                        entry.range_max,
                    ));
                }
                HeadKind::PTier1 if !search_only => {
                    tiers[0] = decode_head_mean_fast_simd(
                        simd,
                        &value_logits[off..off + dim],
                        entry.transform,
                        entry.range_min,
                        entry.range_max,
                    );
                    has_tiers = true;
                }
                HeadKind::PTier2 if !search_only => {
                    tiers[1] = decode_head_mean_fast_simd(
                        simd,
                        &value_logits[off..off + dim],
                        entry.transform,
                        entry.range_min,
                        entry.range_max,
                    );
                    has_tiers = true;
                }
                HeadKind::PTier3 if !search_only => {
                    tiers[2] = decode_head_mean_fast_simd(
                        simd,
                        &value_logits[off..off + dim],
                        entry.transform,
                        entry.range_min,
                        entry.range_max,
                    );
                    has_tiers = true;
                }
                _ => {}
            }
        }

        ModelOutput {
            policy_log_probs,
            u_mean,
            u_std,
            steps_mean,
            p_comp,
            p_full,
            q_ratio,
            p_tiers: if has_tiers { Some(tiers) } else { None },
        }
    }

    #[inline(always)]
    fn decode_output_sse2(
        &self,
        policy_logits: &[f32],
        value_logits: &[f32],
        legal_mask: &[bool; SIM_ACTION_COUNT],
        search_only: bool,
    ) -> ModelOutput {
        let policy_log_probs =
            decode_sim_log_softmax(policy_logits, &self.sim_to_model, legal_mask);

        let mut u_mean = 0.0f32;
        let mut u_std: Option<f32> = None;
        let mut steps_mean = 0.0f32;
        let mut p_comp = 0.0f32;
        let mut p_full = 0.0f32;
        let mut q_ratio: Option<f32> = None;
        let mut tiers = [0.0f32; 3];
        let mut has_tiers = false;

        for entry in &self.head_spec.entries {
            let off = usize::from(entry.offset);
            let dim = usize::from(entry.dim);
            match entry.head_kind {
                HeadKind::URaw => {
                    let (mean, std_opt) = decode_head_slice_sse2::<true>(
                        &value_logits[off..off + dim],
                        entry.transform,
                        entry.range_min,
                        entry.range_max,
                    );
                    u_mean = mean.clamp(0.0, 1.0);
                    u_std = std_opt;
                }
                HeadKind::PComp => {
                    p_comp = decode_head_mean_fast_sse2(
                        &value_logits[off..off + dim],
                        entry.transform,
                        entry.range_min,
                        entry.range_max,
                    );
                }
                HeadKind::PFull => {
                    p_full = decode_head_mean_fast_sse2(
                        &value_logits[off..off + dim],
                        entry.transform,
                        entry.range_min,
                        entry.range_max,
                    );
                }
                HeadKind::ESteps => {
                    steps_mean = decode_head_mean_fast_sse2(
                        &value_logits[off..off + dim],
                        entry.transform,
                        entry.range_min,
                        entry.range_max,
                    );
                }
                HeadKind::EQualityRatio if !search_only => {
                    q_ratio = Some(decode_head_mean_fast_sse2(
                        &value_logits[off..off + dim],
                        entry.transform,
                        entry.range_min,
                        entry.range_max,
                    ));
                }
                HeadKind::PTier1 if !search_only => {
                    tiers[0] = decode_head_mean_fast_sse2(
                        &value_logits[off..off + dim],
                        entry.transform,
                        entry.range_min,
                        entry.range_max,
                    );
                    has_tiers = true;
                }
                HeadKind::PTier2 if !search_only => {
                    tiers[1] = decode_head_mean_fast_sse2(
                        &value_logits[off..off + dim],
                        entry.transform,
                        entry.range_min,
                        entry.range_max,
                    );
                    has_tiers = true;
                }
                HeadKind::PTier3 if !search_only => {
                    tiers[2] = decode_head_mean_fast_sse2(
                        &value_logits[off..off + dim],
                        entry.transform,
                        entry.range_min,
                        entry.range_max,
                    );
                    has_tiers = true;
                }
                _ => {}
            }
        }

        ModelOutput {
            policy_log_probs,
            u_mean,
            u_std,
            steps_mean,
            p_comp,
            p_full,
            q_ratio,
            p_tiers: if has_tiers { Some(tiers) } else { None },
        }
    }

    fn decode_output_dispatch(
        &self,
        policy_logits: &[f32],
        value_logits: &[f32],
        legal_mask: &[bool; SIM_ACTION_COUNT],
        search_only: bool,
    ) -> ModelOutput {
        struct Op<'a> {
            model: &'a IcxvModel,
            policy_logits: &'a [f32],
            value_logits: &'a [f32],
            legal_mask: &'a [bool; SIM_ACTION_COUNT],
            search_only: bool,
        }
        impl SimdDispatchOp for Op<'_> {
            type Output = ModelOutput;
            #[inline(always)]
            fn run_simd<S: Simd>(self, simd: S) -> ModelOutput {
                self.model.decode_output_simd(
                    simd,
                    self.policy_logits,
                    self.value_logits,
                    self.legal_mask,
                    self.search_only,
                )
            }
            #[inline(always)]
            fn run_sse2(self) -> ModelOutput {
                self.model.decode_output_sse2(
                    self.policy_logits,
                    self.value_logits,
                    self.legal_mask,
                    self.search_only,
                )
            }
        }
        dispatch_simd(Op {
            model: self,
            policy_logits,
            value_logits,
            legal_mask,
            search_only,
        })
    }
}

fn build_sim_to_model_map(action_table: &[String]) -> [Option<u16>; SIM_ACTION_COUNT] {
    let mut map = [None; SIM_ACTION_COUNT];
    for (sim_idx, &act) in ExpertAction::ALL.iter().enumerate() {
        let canon = action_canonical_name(act);
        if let Some(model_idx) = action_table.iter().position(|name| name == canon) {
            map[sim_idx] = Some(model_idx as u16);
        }
    }
    map
}

#[inline(always)]
fn decode_head_slice_simd<S: Simd, const NEED_STD: bool>(
    simd: S,
    logits: &[f32],
    transform: HeadTransform,
    range_min: f32,
    range_max: f32,
) -> (f32, Option<f32>) {
    match transform {
        HeadTransform::Identity => (logits.first().copied().unwrap_or(0.0), None),
        HeadTransform::Sigmoid => {
            let s = sigmoid_scalar(logits.first().copied().unwrap_or(0.0));
            let val = range_min + (range_max - range_min) * s;
            (val, None)
        }
        HeadTransform::HLGaussUniform => {
            let (mean, std) =
                decode_hl_gauss_uniform_simd::<S, NEED_STD>(simd, logits, range_min, range_max);
            (mean, if NEED_STD { Some(std) } else { None })
        }
        HeadTransform::Unknown(_) => (0.0, None),
    }
}

#[inline(always)]
fn decode_head_slice_sse2<const NEED_STD: bool>(
    logits: &[f32],
    transform: HeadTransform,
    range_min: f32,
    range_max: f32,
) -> (f32, Option<f32>) {
    match transform {
        HeadTransform::Identity => (logits.first().copied().unwrap_or(0.0), None),
        HeadTransform::Sigmoid => {
            let s = sigmoid_scalar(logits.first().copied().unwrap_or(0.0));
            let val = range_min + (range_max - range_min) * s;
            (val, None)
        }
        HeadTransform::HLGaussUniform => {
            let (mean, std) =
                decode_hl_gauss_uniform_sse2::<NEED_STD>(logits, range_min, range_max);
            (mean, if NEED_STD { Some(std) } else { None })
        }
        HeadTransform::Unknown(_) => (0.0, None),
    }
}

#[inline(always)]
fn decode_head_mean_fast_simd<S: Simd>(
    simd: S,
    logits: &[f32],
    transform: HeadTransform,
    range_min: f32,
    range_max: f32,
) -> f32 {
    decode_head_slice_simd::<S, false>(simd, logits, transform, range_min, range_max).0
}

#[inline(always)]
fn decode_head_mean_fast_sse2(
    logits: &[f32],
    transform: HeadTransform,
    range_min: f32,
    range_max: f32,
) -> f32 {
    decode_head_slice_sse2::<false>(logits, transform, range_min, range_max).0
}

/// Decode a single head slice according to its `HeadTransform`.
/// Returns `(mean, Option<std>)` (`Some(std)` for `HLGaussUniform`, `None` for scalar transforms).
#[inline]
pub fn decode_head_slice(
    logits: &[f32],
    transform: HeadTransform,
    range_min: f32,
    range_max: f32,
) -> (f32, Option<f32>) {
    match transform {
        HeadTransform::Identity => (logits.first().copied().unwrap_or(0.0), None),
        HeadTransform::Sigmoid => {
            let s = sigmoid_scalar(logits.first().copied().unwrap_or(0.0));
            let val = range_min + (range_max - range_min) * s;
            (val, None)
        }
        HeadTransform::HLGaussUniform => {
            let (mean, std) = decode_hl_gauss_uniform(logits, range_min, range_max);
            (mean, Some(std))
        }
        HeadTransform::Unknown(_) => (0.0, None),
    }
}

#[inline]
fn decode_hl_gauss_generic_single_pass(
    logits: &[f32],
    max_l: f32,
    range_min: f32,
    range_max: f32,
    need_std: bool,
) -> (f32, f32) {
    let k = logits.len();
    let step = (range_max - range_min) / (k - 1) as f32;
    let mut exp_stack = [0.0f32; 64];
    let mut sum_e = 0.0f32;
    let mut w_sum = 0.0f32;

    if k <= exp_stack.len() {
        for (i, &x) in logits.iter().enumerate() {
            if x.is_finite() {
                let e = (x - max_l).exp();
                exp_stack[i] = e;
                sum_e += e;
                w_sum += e * (i as f32);
            }
        }
        if sum_e <= 0.0 || !sum_e.is_finite() {
            return (0.5 * (range_min + range_max), 0.0);
        }
        let inv = 1.0 / sum_e;
        let mean_idx = w_sum * inv;
        let mean = (range_min + mean_idx * step).clamp(range_min, range_max);
        if !need_std {
            return (mean, 0.0);
        }
        let mut var_idx = 0.0f32;
        for (i, &e) in exp_stack[..k].iter().enumerate() {
            if e > 0.0 {
                let d = (i as f32) - mean_idx;
                var_idx += e * d * d;
            }
        }
        return (mean, (var_idx * inv).max(0.0).sqrt() * step);
    }

    let mut exps = vec![0.0f32; k];
    for (i, &x) in logits.iter().enumerate() {
        if x.is_finite() {
            let e = (x - max_l).exp();
            exps[i] = e;
            sum_e += e;
            w_sum += e * (i as f32);
        }
    }
    if sum_e <= 0.0 || !sum_e.is_finite() {
        return (0.5 * (range_min + range_max), 0.0);
    }
    let inv = 1.0 / sum_e;
    let mean_idx = w_sum * inv;
    let mean = (range_min + mean_idx * step).clamp(range_min, range_max);
    if !need_std {
        return (mean, 0.0);
    }
    let mut var_idx = 0.0f32;
    for (i, &e) in exps.iter().enumerate() {
        if e > 0.0 {
            let d = (i as f32) - mean_idx;
            var_idx += e * d * d;
        }
    }
    (mean, (var_idx * inv).max(0.0).sqrt() * step)
}

#[inline(always)]
fn decode_hl_gauss_uniform_simd<S: Simd, const NEED_STD: bool>(
    simd: S,
    logits: &[f32],
    range_min: f32,
    range_max: f32,
) -> (f32, f32) {
    let k = logits.len();
    if k <= 1 {
        return (range_min, 0.0);
    }
    let mut max_l = f32::NEG_INFINITY;
    let mut all_finite = true;
    for &x in logits {
        if x.is_finite() {
            if x > max_l {
                max_l = x;
            }
        } else {
            all_finite = false;
        }
    }
    if !max_l.is_finite() {
        return (0.5 * (range_min + range_max), 0.0);
    }
    if k == 16 && all_finite {
        let arr: &[f32; 16] = logits[..16].try_into().unwrap();
        return decode_hl_gauss_16_simd::<S, NEED_STD>(simd, arr, max_l, range_min, range_max);
    }
    decode_hl_gauss_generic_single_pass(logits, max_l, range_min, range_max, NEED_STD)
}

#[inline(always)]
fn decode_hl_gauss_uniform_sse2<const NEED_STD: bool>(
    logits: &[f32],
    range_min: f32,
    range_max: f32,
) -> (f32, f32) {
    let k = logits.len();
    if k <= 1 {
        return (range_min, 0.0);
    }
    let mut max_l = f32::NEG_INFINITY;
    let mut all_finite = true;
    for &x in logits {
        if x.is_finite() {
            if x > max_l {
                max_l = x;
            }
        } else {
            all_finite = false;
        }
    }
    if !max_l.is_finite() {
        return (0.5 * (range_min + range_max), 0.0);
    }
    if k == 16 && all_finite {
        let arr: &[f32; 16] = logits[..16].try_into().unwrap();
        return decode_hl_gauss_16_sse2::<NEED_STD>(arr, max_l, range_min, range_max);
    }
    decode_hl_gauss_generic_single_pass(logits, max_l, range_min, range_max, NEED_STD)
}

/// Decode uniform HL-Gauss bin logits over linear bin centers inclusive of endpoints
/// `[range_min, range_max]` into `(mean, std)` using single-pass SIMD `fast_exp`
/// (within `< 1e-5` of exact `f64` two-pass decoding).
#[inline]
pub fn decode_hl_gauss_uniform(logits: &[f32], range_min: f32, range_max: f32) -> (f32, f32) {
    struct Op<'a>(&'a [f32], f32, f32);
    impl SimdDispatchOp for Op<'_> {
        type Output = (f32, f32);
        #[inline(always)]
        fn run_simd<S: Simd>(self, simd: S) -> (f32, f32) {
            decode_hl_gauss_uniform_simd::<S, true>(simd, self.0, self.1, self.2)
        }
        #[inline(always)]
        fn run_sse2(self) -> (f32, f32) {
            decode_hl_gauss_uniform_sse2::<true>(self.0, self.1, self.2)
        }
    }
    dispatch_simd(Op(logits, range_min, range_max))
}

/// Fast single-pass SIMD HL-Gauss expected-value decoder (no variance pass).
#[inline]
pub fn decode_hl_gauss_mean_fast(logits: &[f32], range_min: f32, range_max: f32) -> f32 {
    struct Op<'a>(&'a [f32], f32, f32);
    impl SimdDispatchOp for Op<'_> {
        type Output = f32;
        #[inline(always)]
        fn run_simd<S: Simd>(self, simd: S) -> f32 {
            decode_hl_gauss_uniform_simd::<S, false>(simd, self.0, self.1, self.2).0
        }
        #[inline(always)]
        fn run_sse2(self) -> f32 {
            decode_hl_gauss_uniform_sse2::<false>(self.0, self.1, self.2).0
        }
    }
    dispatch_simd(Op(logits, range_min, range_max))
}

#[inline]
fn decode_sim_log_softmax(
    model_logits: &[f32],
    sim_to_model: &[Option<u16>; SIM_ACTION_COUNT],
    legal_mask: &[bool; SIM_ACTION_COUNT],
) -> [f32; SIM_ACTION_COUNT] {
    let mut max_l = f32::NEG_INFINITY;
    for i in 0..SIM_ACTION_COUNT {
        if legal_mask[i]
            && let Some(m_idx) = sim_to_model[i]
        {
            let l = model_logits[usize::from(m_idx)];
            if l.is_finite() && l > max_l {
                max_l = l;
            }
        }
    }

    let mut log_probs = [f32::NEG_INFINITY; SIM_ACTION_COUNT];
    if !max_l.is_finite() {
        let legal_cnt = legal_mask.iter().filter(|&&m| m).count();
        if legal_cnt > 0 {
            let lu = (1.0 / legal_cnt as f32).ln();
            for i in 0..SIM_ACTION_COUNT {
                if legal_mask[i] {
                    log_probs[i] = lu;
                }
            }
        }
        return log_probs;
    }

    let mut sum_exp = 0.0f32;
    for i in 0..SIM_ACTION_COUNT {
        if legal_mask[i]
            && let Some(m_idx) = sim_to_model[i]
        {
            let l = model_logits[usize::from(m_idx)];
            if l.is_finite() {
                sum_exp += (l - max_l).exp();
            }
        }
    }

    if sum_exp > 0.0 {
        let log_z = max_l + sum_exp.ln();
        for i in 0..SIM_ACTION_COUNT {
            if legal_mask[i]
                && let Some(m_idx) = sim_to_model[i]
            {
                let l = model_logits[usize::from(m_idx)];
                if l.is_finite() {
                    log_probs[i] = l - log_z;
                }
            }
        }
    }
    log_probs
}

fn decode_mapped_log_softmax(
    model_logits: &[f32],
    action_map: &[Option<u16>],
    legal_mask: &[bool],
) -> Vec<f32> {
    let n = action_map.len();
    let mut max_l = f32::NEG_INFINITY;
    for i in 0..n {
        if legal_mask[i]
            && let Some(m_idx) = action_map[i]
        {
            let l = model_logits[usize::from(m_idx)];
            if l.is_finite() && l > max_l {
                max_l = l;
            }
        }
    }

    let mut log_probs = vec![f32::NEG_INFINITY; n];
    if !max_l.is_finite() {
        let legal_cnt = legal_mask.iter().filter(|&&m| m).count();
        if legal_cnt > 0 {
            let lu = (1.0 / legal_cnt as f32).ln();
            for i in 0..n {
                if legal_mask[i] {
                    log_probs[i] = lu;
                }
            }
        }
        return log_probs;
    }

    let mut sum_exp = 0.0f32;
    for i in 0..n {
        if legal_mask[i]
            && let Some(m_idx) = action_map[i]
        {
            let l = model_logits[usize::from(m_idx)];
            if l.is_finite() {
                sum_exp += (l - max_l).exp();
            }
        }
    }

    if sum_exp > 0.0 {
        let log_z = max_l + sum_exp.ln();
        for i in 0..n {
            if legal_mask[i]
                && let Some(m_idx) = action_map[i]
            {
                let l = model_logits[usize::from(m_idx)];
                if l.is_finite() {
                    log_probs[i] = l - log_z;
                }
            }
        }
    }
    log_probs
}

/// Runtime-dispatched vectorized SwiGLU activation: `out[i] = SiLU(gate[i]) * up[i]`.
#[inline]
fn apply_swiglu_simd(gate: &[f32], up: &[f32], out: &mut [f32]) {
    debug_assert_eq!(gate.len(), up.len());
    debug_assert_eq!(gate.len(), out.len());
    struct Op<'a>(&'a [f32], &'a [f32], &'a mut [f32]);
    impl SimdDispatchOp for Op<'_> {
        type Output = ();
        #[inline(always)]
        fn run_simd<S: Simd>(self, simd: S) {
            apply_swiglu_simd_with(simd, self.0, self.1, self.2);
        }
        #[inline(always)]
        fn run_sse2(self) {
            apply_swiglu_sse2(self.0, self.1, self.2);
        }
    }
    dispatch_simd(Op(gate, up, out));
}
