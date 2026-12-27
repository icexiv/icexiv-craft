#![forbid(unsafe_code)]

//! Unified `ICXV v1` neural inference with:
//! - Root-Folded Bounded FiLM (`prepare_root` folds `scale_bound * tanh(fc2(SiLU(fc1(cond))))`
//!   algebraically into every selected LayerNorm's `(eff_gamma, eff_beta)` — strictly 0 extra
//!   FiLM FLOPs per leaf evaluation!)
//! - Stack-allocated (`<= 512` floats, zero heap allocation) `PreLnSilu` and `PreLnSwiGlu` backbones
//! - Dynamic `ACTION_TABLE` bidirectional mapping (`sim_to_model: [Option<u16>; SIM_ACTION_COUNT]`)
//! - Unified `HEAD_SPEC` decoding including dual 16-bin HL-Gauss (exact mean & std)
//! - Weight-reusing 4-wide SIMD micro-batch inference (`infer_batch4`)

use craft_sim::{EXPERT_ACTION_COUNT, ExpertAction, ExpertRecipeSpec, UtilityWeights};
use wide::f32x4;
#[cfg(any(target_feature = "avx512f", target_feature = "avx2"))]
use wide::f32x8;
#[cfg(target_feature = "avx512f")]
use wide::f32x16;

use crate::features_v1::{ICXV_FEATURE_DIM_V1, StaticFeatureContextV1};
use crate::icxv::{
    BackboneId, BlockParams, FEATURE_GROUP_FLAG_REQUIRED, FeatureSchema, FilmSpec, HeadKind,
    HeadSpec, HeadTransform, ICXV_MAX_KNOWN_FEATURE_GROUP_ID, IcxvCheckpoint, IcxvError,
    IcxvHeader, LayerNormParams, LinearParams, TLV_TAG_FEATURE_SCHEMA,
};
use crate::neural::action_canonical_name;
#[cfg(any(target_feature = "avx512f", target_feature = "avx2"))]
use crate::simd_ops::fast_exp_f32x8;
#[cfg(target_feature = "avx512f")]
use crate::simd_ops::fast_exp_f32x16;
use crate::simd_ops::{
    add_assign_slice_simd, apply_silu_simd, fast_exp_f32x4, layer_norm_forward_infer_simd,
    layer_norm_silu_infer_simd, linear_forward_batch4_aligned, linear_forward_vec,
    linear_forward_vec_aligned, linear_preln_fused_aligned, linear_resadd_preln_fused_aligned,
    linear_silu_fused_aligned, sigmoid_scalar,
};

/// Number of simulator actions in `craft_sim::ExpertAction::ALL`.
pub const SIM_ACTION_COUNT: usize = EXPERT_ACTION_COUNT;

/// Stack buffer capacity for zero-heap-allocation inference (covers H<=512 and 2*ff_dim<=512).
pub const ICXV_MAX_STACK_BUF: usize = 512;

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

/// Root-prepared LayerNorm parameters with Bounded FiLM algebraically folded in.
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
}

impl IcxvRootContext {
    #[inline]
    pub fn has_folded_film(&self) -> bool {
        self.folded_gamma.is_some()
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
struct AlignedLinear {
    in_dim: usize,
    padded_in_dim: usize,
    out_dim: usize,
    weight_aligned: Vec<f32>,
    bias: Vec<f32>,
}

impl AlignedLinear {
    fn from_params(p: LinearParams) -> Self {
        let padded_in_dim = p.in_dim.div_ceil(16) * 16;
        let weight_aligned = if padded_in_dim == p.in_dim {
            p.weight
        } else {
            let mut w = vec![0.0f32; p.out_dim * padded_in_dim];
            for o in 0..p.out_dim {
                let src = &p.weight[o * p.in_dim..(o + 1) * p.in_dim];
                let dst = &mut w[o * padded_in_dim..o * padded_in_dim + p.in_dim];
                dst.copy_from_slice(src);
            }
            w
        };
        Self {
            in_dim: p.in_dim,
            padded_in_dim,
            out_dim: p.out_dim,
            weight_aligned,
            bias: p.bias,
        }
    }

    #[inline]
    fn forward(&self, input: &[f32], output: &mut [f32]) {
        debug_assert_eq!(input.len(), self.in_dim);
        debug_assert_eq!(output.len(), self.out_dim);
        if self.padded_in_dim == self.in_dim {
            linear_forward_vec_aligned(
                &self.weight_aligned,
                &self.bias,
                input,
                output,
                self.in_dim,
                self.out_dim,
            );
        } else if self.padded_in_dim <= ICXV_MAX_STACK_BUF {
            let mut x_pad = [0.0f32; ICXV_MAX_STACK_BUF];
            x_pad[..self.in_dim].copy_from_slice(input);
            linear_forward_vec_aligned(
                &self.weight_aligned,
                &self.bias,
                &x_pad[..self.padded_in_dim],
                output,
                self.padded_in_dim,
                self.out_dim,
            );
        } else {
            let mut x_pad = vec![0.0f32; self.padded_in_dim];
            x_pad[..self.in_dim].copy_from_slice(input);
            linear_forward_vec_aligned(
                &self.weight_aligned,
                &self.bias,
                &x_pad,
                output,
                self.padded_in_dim,
                self.out_dim,
            );
        }
    }

    #[inline]
    fn forward_silu(&self, input: &[f32], output: &mut [f32]) {
        debug_assert_eq!(input.len(), self.in_dim);
        debug_assert_eq!(output.len(), self.out_dim);
        if self.padded_in_dim == self.in_dim {
            linear_silu_fused_aligned(
                &self.weight_aligned,
                &self.bias,
                input,
                output,
                self.in_dim,
                self.out_dim,
            );
        } else if self.padded_in_dim <= ICXV_MAX_STACK_BUF {
            let mut x_pad = [0.0f32; ICXV_MAX_STACK_BUF];
            x_pad[..self.in_dim].copy_from_slice(input);
            linear_silu_fused_aligned(
                &self.weight_aligned,
                &self.bias,
                &x_pad[..self.padded_in_dim],
                output,
                self.padded_in_dim,
                self.out_dim,
            );
        } else {
            let mut x_pad = vec![0.0f32; self.padded_in_dim];
            x_pad[..self.in_dim].copy_from_slice(input);
            linear_silu_fused_aligned(
                &self.weight_aligned,
                &self.bias,
                &x_pad,
                output,
                self.padded_in_dim,
                self.out_dim,
            );
        }
    }

    #[inline]
    fn forward_preln(
        &self,
        input: &[f32],
        hidden_out: &mut [f32],
        gamma: &[f32],
        beta: &[f32],
        norm_out: &mut [f32],
    ) {
        debug_assert_eq!(input.len(), self.in_dim);
        debug_assert_eq!(hidden_out.len(), self.out_dim);
        debug_assert_eq!(norm_out.len(), self.out_dim);
        if self.padded_in_dim == self.in_dim {
            linear_preln_fused_aligned(
                &self.weight_aligned,
                &self.bias,
                input,
                hidden_out,
                gamma,
                beta,
                norm_out,
                self.in_dim,
                self.out_dim,
            );
        } else if self.padded_in_dim <= ICXV_MAX_STACK_BUF {
            let mut x_pad = [0.0f32; ICXV_MAX_STACK_BUF];
            x_pad[..self.in_dim].copy_from_slice(input);
            linear_preln_fused_aligned(
                &self.weight_aligned,
                &self.bias,
                &x_pad[..self.padded_in_dim],
                hidden_out,
                gamma,
                beta,
                norm_out,
                self.padded_in_dim,
                self.out_dim,
            );
        } else {
            let mut x_pad = vec![0.0f32; self.padded_in_dim];
            x_pad[..self.in_dim].copy_from_slice(input);
            linear_preln_fused_aligned(
                &self.weight_aligned,
                &self.bias,
                &x_pad,
                hidden_out,
                gamma,
                beta,
                norm_out,
                self.padded_in_dim,
                self.out_dim,
            );
        }
    }

    #[inline]
    fn forward_resadd_preln(
        &self,
        input: &[f32],
        residual: &mut [f32],
        next_gamma: &[f32],
        next_beta: &[f32],
        norm_out: &mut [f32],
    ) {
        debug_assert_eq!(input.len(), self.in_dim);
        debug_assert_eq!(residual.len(), self.out_dim);
        debug_assert_eq!(norm_out.len(), self.out_dim);
        if self.padded_in_dim == self.in_dim {
            linear_resadd_preln_fused_aligned(
                &self.weight_aligned,
                &self.bias,
                input,
                residual,
                next_gamma,
                next_beta,
                norm_out,
                self.in_dim,
                self.out_dim,
            );
        } else if self.padded_in_dim <= ICXV_MAX_STACK_BUF {
            let mut x_pad = [0.0f32; ICXV_MAX_STACK_BUF];
            x_pad[..self.in_dim].copy_from_slice(input);
            linear_resadd_preln_fused_aligned(
                &self.weight_aligned,
                &self.bias,
                &x_pad[..self.padded_in_dim],
                residual,
                next_gamma,
                next_beta,
                norm_out,
                self.padded_in_dim,
                self.out_dim,
            );
        } else {
            let mut x_pad = vec![0.0f32; self.padded_in_dim];
            x_pad[..self.in_dim].copy_from_slice(input);
            linear_resadd_preln_fused_aligned(
                &self.weight_aligned,
                &self.bias,
                &x_pad,
                residual,
                next_gamma,
                next_beta,
                norm_out,
                self.padded_in_dim,
                self.out_dim,
            );
        }
    }

    #[inline]
    fn forward_batch4(&self, inputs: [&[f32]; 4], outputs: [&mut [f32]; 4]) {
        if self.padded_in_dim == self.in_dim {
            linear_forward_batch4_aligned(
                &self.weight_aligned,
                &self.bias,
                inputs,
                outputs,
                self.in_dim,
                self.out_dim,
            );
        } else if self.padded_in_dim <= ICXV_MAX_STACK_BUF {
            let mut x_pad = [[0.0f32; ICXV_MAX_STACK_BUF]; 4];
            for b in 0..4 {
                x_pad[b][..self.in_dim].copy_from_slice(inputs[b]);
            }
            let p_refs = [
                &x_pad[0][..self.padded_in_dim],
                &x_pad[1][..self.padded_in_dim],
                &x_pad[2][..self.padded_in_dim],
                &x_pad[3][..self.padded_in_dim],
            ];
            linear_forward_batch4_aligned(
                &self.weight_aligned,
                &self.bias,
                p_refs,
                outputs,
                self.padded_in_dim,
                self.out_dim,
            );
        } else {
            for (inp, out) in inputs.into_iter().zip(outputs) {
                self.forward(inp, out);
            }
        }
    }
}

#[derive(Debug, Clone)]
enum RuntimeBlock {
    PreLnSilu {
        ln: LayerNormParams,
        fc1: AlignedLinear,
        fc2: AlignedLinear,
    },
    PreLnSwiGlu {
        ln: LayerNormParams,
        gate_up: AlignedLinear,
        down: AlignedLinear,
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

/// Ready-to-infer `ICXV v1` model with SIMD-aligned weights, dynamic `ACTION_TABLE` mapping,
/// Root-Folded FiLM support, and unified `HEAD_SPEC` decoding.
#[derive(Debug, Clone)]
pub struct IcxvModel {
    header: IcxvHeader,
    action_table: Vec<String>,
    feature_schema: FeatureSchema,
    head_spec: HeadSpec,
    metadata_json: Option<String>,
    sim_to_model: [Option<u16>; SIM_ACTION_COUNT],
    stem: AlignedLinear,
    film: Option<RuntimeFilm>,
    blocks: Vec<RuntimeBlock>,
    head_ln: LayerNormParams,
    policy: AlignedLinear,
    value: AlignedLinear,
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
        let stem = AlignedLinear::from_params(ckpt.weights.stem);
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
                    fc1: AlignedLinear::from_params(fc1),
                    fc2: AlignedLinear::from_params(fc2),
                },
                BlockParams::PreLnSwiGlu { ln, gate_up, down } => RuntimeBlock::PreLnSwiGlu {
                    ln,
                    gate_up: AlignedLinear::from_params(gate_up),
                    down: AlignedLinear::from_params(down),
                },
            })
            .collect();
        let policy = AlignedLinear::from_params(ckpt.weights.policy);
        let value = AlignedLinear::from_params(ckpt.weights.value);

        Ok(Self {
            header: ckpt.header,
            action_table: ckpt.action_table,
            feature_schema: ckpt.feature_schema,
            head_spec: ckpt.head_spec,
            metadata_json: ckpt.metadata_json,
            sim_to_model,
            stem,
            film,
            blocks,
            head_ln: ckpt.weights.head_ln,
            policy,
            value,
        })
    }

    /// Build a runtime inference model from a validated [`IcxvCheckpoint`].
    /// Panics if the checkpoint declares an unknown REQUIRED feature group; prefer [`Self::try_from_checkpoint`].
    pub fn from_checkpoint(ckpt: IcxvCheckpoint) -> Self {
        Self::try_from_checkpoint(ckpt).expect("valid ICXV v1 checkpoint")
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
    /// Useful for forward/backward compatibility across action sets (e.g., 35, 38, or 41 actions).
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

    /// Precompute Root-Folded Bounded FiLM LayerNorm parameters once at the search root.
    ///
    /// Evaluates `delta = scale_bound * tanh(fc2(SiLU(fc1(cond))))` and algebraically folds
    /// `(1 + delta_gamma) * LN(x) + delta_beta` into `(eff_gamma, eff_beta)` for every
    /// selected layer in `apply_mask` (bits `0..B` = block Pre-LNs, bit `B` = `head_ln`).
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

    /// Precompute Root-Folded Bounded FiLM LayerNorm parameters from an arbitrary feature vector.
    pub fn prepare_root_from_features(&self, root_features: &[f32]) -> IcxvRootContext {
        let h = usize::from(self.header.hidden_dim);
        let b = usize::from(self.header.num_blocks);

        let Some(ref film) = self.film else {
            return IcxvRootContext {
                hidden_dim: h,
                num_blocks: b,
                folded_gamma: None,
                folded_beta: None,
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
        }
    }

    fn eval_film_deltas(&self, film: &RuntimeFilm, features: &[f32]) -> Vec<f32> {
        let c = usize::from(film.spec.cond_dim);
        let f_hid = usize::from(film.spec.film_hidden);
        let out_dim = film.fc2_bias.len();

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

        let bound = film.spec.scale_bound;
        for x in &mut raw {
            *x = bound * x.tanh();
        }
        raw
    }

    /// Single-sample zero-heap-allocation forward pass (when dims fit in `ICXV_MAX_STACK_BUF = 512`).
    ///
    /// Leaf inference performs strictly zero FiLM FLOPs because FiLM is pre-folded into `root_ctx`.
    pub fn infer(
        &self,
        root_ctx: &IcxvRootContext,
        features: &[f32],
        legal_mask: &[bool; SIM_ACTION_COUNT],
    ) -> ModelOutput {
        let a = usize::from(self.header.num_actions);
        let v = usize::from(self.header.num_value_logits);
        let h = usize::from(self.header.hidden_dim);
        let ff = usize::from(self.header.ff_dim);

        let fits_stack = h <= ICXV_MAX_STACK_BUF
            && (self.header.backbone_id == BackboneId::PreLnSilu || 2 * ff <= ICXV_MAX_STACK_BUF)
            && a <= ICXV_MAX_STACK_BUF
            && v <= ICXV_MAX_STACK_BUF;

        if fits_stack {
            let mut pol_buf = [0.0f32; ICXV_MAX_STACK_BUF];
            let mut val_buf = [0.0f32; ICXV_MAX_STACK_BUF];
            self.forward_raw_stack(root_ctx, features, &mut pol_buf[..a], &mut val_buf[..v]);
            self.decode_output(&pol_buf[..a], &val_buf[..v], legal_mask)
        } else {
            let mut pol_buf = vec![0.0f32; a];
            let mut val_buf = vec![0.0f32; v];
            self.forward_raw_heap(root_ctx, features, &mut pol_buf, &mut val_buf);
            self.decode_output(&pol_buf, &val_buf, legal_mask)
        }
    }

    /// Run single-sample inference and return raw `(policy_logits, value_logits)` plus custom
    /// action-table masked log-probabilities for an arbitrary action view (e.g. 38 or 41 actions).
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
        let out = self.decode_output(&pol_buf, &val_buf, &default_mask);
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
        if features.len() >= d {
            self.stem.forward(&features[..d], &mut x);
        } else {
            let mut f_pad = vec![0.0f32; d];
            f_pad[..features.len()].copy_from_slice(features);
            self.stem.forward(&f_pad, &mut x);
        }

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
                    let mut mid = vec![0.0f32; h];
                    let mut act = vec![0.0f32; h];
                    fc1.forward(&norm_buf, &mut mid);
                    apply_silu_simd(&mid, &mut act);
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
        self.decode_output(&pol_buf, &val_buf, legal_mask)
    }

    /// 4-sample micro-batch inference sharing weight loads across all 4 samples.
    pub fn infer_batch4(
        &self,
        root_ctx: &IcxvRootContext,
        features_batch: &[&[f32]; 4],
        legal_masks: &[[bool; SIM_ACTION_COUNT]; 4],
    ) -> [ModelOutput; 4] {
        let d = usize::from(self.header.feature_dim);
        let h = usize::from(self.header.hidden_dim);
        let ff = usize::from(self.header.ff_dim);
        let a = usize::from(self.header.num_actions);
        let v = usize::from(self.header.num_value_logits);

        let fits_stack = h <= ICXV_MAX_STACK_BUF
            && (self.header.backbone_id == BackboneId::PreLnSilu || 2 * ff <= ICXV_MAX_STACK_BUF)
            && a <= ICXV_MAX_STACK_BUF
            && v <= ICXV_MAX_STACK_BUF;

        if !fits_stack {
            return std::array::from_fn(|i| {
                self.infer(root_ctx, features_batch[i], &legal_masks[i])
            });
        }

        let mut x = [[0.0f32; ICXV_MAX_STACK_BUF]; 4];
        let mut u = [[0.0f32; ICXV_MAX_STACK_BUF]; 4];
        let mut z = [[0.0f32; ICXV_MAX_STACK_BUF]; 4];
        let mut delta = [[0.0f32; ICXV_MAX_STACK_BUF]; 4];

        // Stem (zero-pads trailing optional feature dims if features_batch[i].len() < d)
        {
            let [x0, x1, x2, x3] = &mut x;
            if features_batch.iter().all(|f| f.len() >= d) {
                self.stem.forward_batch4(
                    [
                        &features_batch[0][..d],
                        &features_batch[1][..d],
                        &features_batch[2][..d],
                        &features_batch[3][..d],
                    ],
                    [&mut x0[..h], &mut x1[..h], &mut x2[..h], &mut x3[..h]],
                );
            } else if d <= ICXV_MAX_STACK_BUF {
                let mut f_pad = [[0.0f32; ICXV_MAX_STACK_BUF]; 4];
                for i in 0..4 {
                    let n = features_batch[i].len().min(d);
                    f_pad[i][..n].copy_from_slice(&features_batch[i][..n]);
                }
                self.stem.forward_batch4(
                    [
                        &f_pad[0][..d],
                        &f_pad[1][..d],
                        &f_pad[2][..d],
                        &f_pad[3][..d],
                    ],
                    [&mut x0[..h], &mut x1[..h], &mut x2[..h], &mut x3[..h]],
                );
            } else {
                let f_pad: [Vec<f32>; 4] = std::array::from_fn(|i| {
                    let mut v = vec![0.0f32; d];
                    let n = features_batch[i].len().min(d);
                    v[..n].copy_from_slice(&features_batch[i][..n]);
                    v
                });
                self.stem.forward_batch4(
                    [&f_pad[0], &f_pad[1], &f_pad[2], &f_pad[3]],
                    [&mut x0[..h], &mut x1[..h], &mut x2[..h], &mut x3[..h]],
                );
            }
        }

        // Residual blocks
        for (blk_idx, blk) in self.blocks.iter().enumerate() {
            let (eff_g, eff_b) = root_ctx.block_ln(self, blk_idx);
            for b in 0..4 {
                layer_norm_forward_infer_simd(&x[b][..h], eff_g, eff_b, &mut u[b][..h]);
            }
            match blk {
                RuntimeBlock::PreLnSilu { fc1, fc2, .. } => {
                    {
                        let [z0, z1, z2, z3] = &mut z;
                        fc1.forward_batch4(
                            [&u[0][..h], &u[1][..h], &u[2][..h], &u[3][..h]],
                            [&mut z0[..h], &mut z1[..h], &mut z2[..h], &mut z3[..h]],
                        );
                    }
                    for b in 0..4 {
                        apply_silu_simd(&z[b][..h], &mut u[b][..h]);
                    }
                    {
                        let [d0, d1, d2, d3] = &mut delta;
                        fc2.forward_batch4(
                            [&u[0][..h], &u[1][..h], &u[2][..h], &u[3][..h]],
                            [&mut d0[..h], &mut d1[..h], &mut d2[..h], &mut d3[..h]],
                        );
                    }
                }
                RuntimeBlock::PreLnSwiGlu { gate_up, down, .. } => {
                    let gu_dim = 2 * ff;
                    {
                        let [z0, z1, z2, z3] = &mut z;
                        gate_up.forward_batch4(
                            [&u[0][..h], &u[1][..h], &u[2][..h], &u[3][..h]],
                            [
                                &mut z0[..gu_dim],
                                &mut z1[..gu_dim],
                                &mut z2[..gu_dim],
                                &mut z3[..gu_dim],
                            ],
                        );
                    }
                    for b in 0..4 {
                        apply_swiglu_simd(&z[b][..ff], &z[b][ff..gu_dim], &mut u[b][..ff]);
                    }
                    {
                        let [d0, d1, d2, d3] = &mut delta;
                        down.forward_batch4(
                            [&u[0][..ff], &u[1][..ff], &u[2][..ff], &u[3][..ff]],
                            [&mut d0[..h], &mut d1[..h], &mut d2[..h], &mut d3[..h]],
                        );
                    }
                }
            }
            for b in 0..4 {
                add_assign_slice_simd(&mut x[b][..h], &delta[b][..h]);
            }
        }

        // Head LN (+ optional head SiLU)
        let (head_g, head_b) = root_ctx.head_ln(self);
        if self.header.has_head_act() {
            for b in 0..4 {
                layer_norm_silu_infer_simd(&x[b][..h], head_g, head_b, &mut u[b][..h]);
            }
        } else {
            for b in 0..4 {
                layer_norm_forward_infer_simd(&x[b][..h], head_g, head_b, &mut u[b][..h]);
            }
        }

        // Policy & Value heads (reuse z for policy, delta for value)
        {
            let [p0, p1, p2, p3] = &mut z;
            self.policy.forward_batch4(
                [&u[0][..h], &u[1][..h], &u[2][..h], &u[3][..h]],
                [&mut p0[..a], &mut p1[..a], &mut p2[..a], &mut p3[..a]],
            );
        }
        {
            let [v0, v1, v2, v3] = &mut delta;
            self.value.forward_batch4(
                [&u[0][..h], &u[1][..h], &u[2][..h], &u[3][..h]],
                [&mut v0[..v], &mut v1[..v], &mut v2[..v], &mut v3[..v]],
            );
        }

        std::array::from_fn(|b| self.decode_output(&z[b][..a], &delta[b][..v], &legal_masks[b]))
    }

    fn forward_raw_stack(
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

        let mut x = [0.0f32; ICXV_MAX_STACK_BUF];
        let mut u = [0.0f32; ICXV_MAX_STACK_BUF];
        let mut z = [0.0f32; ICXV_MAX_STACK_BUF];

        let (first_g, first_b) = if num_blocks > 0 {
            root_ctx.block_ln(self, 0)
        } else {
            root_ctx.head_ln(self)
        };

        if features.len() >= d {
            self.stem
                .forward_preln(&features[..d], &mut x[..h], first_g, first_b, &mut u[..h]);
        } else if d <= ICXV_MAX_STACK_BUF {
            let mut f_pad = [0.0f32; ICXV_MAX_STACK_BUF];
            f_pad[..features.len()].copy_from_slice(features);
            self.stem
                .forward_preln(&f_pad[..d], &mut x[..h], first_g, first_b, &mut u[..h]);
        } else {
            let mut f_pad = vec![0.0f32; d];
            f_pad[..features.len()].copy_from_slice(features);
            self.stem
                .forward_preln(&f_pad, &mut x[..h], first_g, first_b, &mut u[..h]);
        }

        for (blk_idx, blk) in self.blocks.iter().enumerate() {
            let (next_g, next_b) = if blk_idx + 1 < num_blocks {
                root_ctx.block_ln(self, blk_idx + 1)
            } else {
                root_ctx.head_ln(self)
            };

            match blk {
                RuntimeBlock::PreLnSilu { fc1, fc2, .. } => {
                    fc1.forward_silu(&u[..h], &mut z[..h]);
                    fc2.forward_resadd_preln(&z[..h], &mut x[..h], next_g, next_b, &mut u[..h]);
                }
                RuntimeBlock::PreLnSwiGlu { gate_up, down, .. } => {
                    let gu_dim = 2 * ff;
                    let mut act = [0.0f32; ICXV_MAX_STACK_BUF];
                    gate_up.forward(&u[..h], &mut z[..gu_dim]);
                    apply_swiglu_simd(&z[..ff], &z[ff..gu_dim], &mut act[..ff]);
                    down.forward_resadd_preln(&act[..ff], &mut x[..h], next_g, next_b, &mut u[..h]);
                }
            }
        }

        if self.header.has_head_act() {
            apply_silu_simd(&u[..h], &mut z[..h]);
            self.policy.forward(&z[..h], policy_out);
            self.value.forward(&z[..h], value_out);
        } else {
            self.policy.forward(&u[..h], policy_out);
            self.value.forward(&u[..h], value_out);
        }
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

        if features.len() >= d {
            self.stem
                .forward_preln(&features[..d], &mut x, first_g, first_b, &mut u);
        } else {
            let mut f_pad = vec![0.0f32; d];
            f_pad[..features.len()].copy_from_slice(features);
            self.stem
                .forward_preln(&f_pad, &mut x, first_g, first_b, &mut u);
        }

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

        if self.header.has_head_act() {
            let mut z = vec![0.0f32; h];
            apply_silu_simd(&u, &mut z);
            self.policy.forward(&z, policy_out);
            self.value.forward(&z, value_out);
        } else {
            self.policy.forward(&u, policy_out);
            self.value.forward(&u, value_out);
        }
    }

    fn decode_output(
        &self,
        policy_logits: &[f32],
        value_logits: &[f32],
        legal_mask: &[bool; SIM_ACTION_COUNT],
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
            let slice = &value_logits[off..off + dim];
            let (mean, std_opt) =
                decode_head_slice(slice, entry.transform, entry.range_min, entry.range_max);
            match entry.head_kind {
                HeadKind::URaw => {
                    u_mean = mean;
                    u_std = std_opt;
                }
                HeadKind::PComp => p_comp = mean,
                HeadKind::PFull => p_full = mean,
                HeadKind::ESteps => steps_mean = mean,
                HeadKind::EQualityRatio => q_ratio = Some(mean),
                HeadKind::PTier1 => {
                    tiers[0] = mean;
                    has_tiers = true;
                }
                HeadKind::PTier2 => {
                    tiers[1] = mean;
                    has_tiers = true;
                }
                HeadKind::PTier3 => {
                    tiers[2] = mean;
                    has_tiers = true;
                }
                HeadKind::Unknown(_) => {}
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

/// Decode uniform HL-Gauss bin logits over linear bin centers inclusive of endpoints
/// `[range_min, range_max]` into exact `(mean, std)` using `f64` two-pass variance accumulation.
#[inline]
pub fn decode_hl_gauss_uniform(logits: &[f32], range_min: f32, range_max: f32) -> (f32, f32) {
    let k = logits.len();
    if k == 0 || k == 1 {
        return (range_min, 0.0);
    }

    let mut max_l = f32::NEG_INFINITY;
    for &x in logits {
        if x.is_finite() && x > max_l {
            max_l = x;
        }
    }
    if !max_l.is_finite() {
        let mid = 0.5 * (range_min + range_max);
        return (mid, 0.0);
    }

    let r_min = f64::from(range_min);
    let r_max = f64::from(range_max);
    let step = (r_max - r_min) / (k - 1) as f64;
    let max_l64 = f64::from(max_l);

    let mut sum_exp = 0.0f64;
    let mut weighted_sum = 0.0f64;
    for (i, &x) in logits.iter().enumerate() {
        if x.is_finite() {
            let e = (f64::from(x) - max_l64).exp();
            let center = r_min + (i as f64) * step;
            sum_exp += e;
            weighted_sum += e * center;
        }
    }

    if sum_exp <= 0.0 || !sum_exp.is_finite() {
        let mid = 0.5 * (range_min + range_max);
        return (mid, 0.0);
    }

    let inv = 1.0 / sum_exp;
    let mean64 = (weighted_sum * inv).clamp(r_min, r_max);
    let mut var64 = 0.0f64;
    for (i, &x) in logits.iter().enumerate() {
        if x.is_finite() {
            let p = (f64::from(x) - max_l64).exp() * inv;
            let diff = (r_min + (i as f64) * step) - mean64;
            var64 += p * diff * diff;
        }
    }

    let mean = (mean64 as f32).clamp(range_min, range_max);
    let std = var64.max(0.0).sqrt() as f32;
    (mean, std)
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

/// Target-adaptive zero-spill vectorized SwiGLU activation: `out[i] = SiLU(gate[i]) * up[i]`
/// using 4th-order Remez minimax `fast_exp`.
#[inline]
fn apply_swiglu_simd(gate: &[f32], up: &[f32], out: &mut [f32]) {
    debug_assert_eq!(gate.len(), up.len());
    debug_assert_eq!(gate.len(), out.len());
    let n = gate.len();
    let mut i = 0usize;
    #[cfg(target_feature = "avx512f")]
    while i + 16 <= n {
        let g = f32x16::from_array(gate[i..i + 16].try_into().unwrap());
        let u = f32x16::from_array(up[i..i + 16].try_into().unwrap());
        let y = (g / (f32x16::ONE + fast_exp_f32x16(-g))) * u;
        out[i..i + 16].copy_from_slice(&y.to_array());
        i += 16;
    }
    #[cfg(any(target_feature = "avx512f", target_feature = "avx2"))]
    while i + 8 <= n {
        let g = f32x8::from_array(gate[i..i + 8].try_into().unwrap());
        let u = f32x8::from_array(up[i..i + 8].try_into().unwrap());
        let y = (g / (f32x8::ONE + fast_exp_f32x8(-g))) * u;
        out[i..i + 8].copy_from_slice(&y.to_array());
        i += 8;
    }
    while i + 4 <= n {
        let g = f32x4::from_array(gate[i..i + 4].try_into().unwrap());
        let u = f32x4::from_array(up[i..i + 4].try_into().unwrap());
        let y = (g / (f32x4::ONE + fast_exp_f32x4(-g))) * u;
        out[i..i + 4].copy_from_slice(&y.to_array());
        i += 4;
    }
    while i < n {
        let g = gate[i];
        out[i] = (g * sigmoid_scalar(g)) * up[i];
        i += 1;
    }
}
