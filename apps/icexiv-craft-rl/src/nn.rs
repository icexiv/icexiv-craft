#![forbid(unsafe_code)]

use std::fs;
use std::io;
use std::path::Path;

use crate::sim::{ExpertAction, ExpertRecipeSpec, ExpertState, PolicyValue, PolicyValueEvaluator};

use crate::features::{
    DEFAULT_STEP_COST_U, FEATURE_DIM, FEATURE_DIM_V1, FEATURE_DIM_V2, FEATURE_DIM_V3,
    FEATURE_DIM_V4, FEATURE_DIM_V5, NUM_ACTIONS, NUM_ACTIONS_LEGACY, NUM_ACTIONS_V4,
    UtilityWeights, action_index, effective_target_quality, encode_features, encode_features_v5,
    encode_features_with_tiers, mask_from_slice,
};
use crate::rng::FastRng;
use crate::simd_ops::{
    add_assign_slice_simd, add_slices_simd, apply_silu_backward_simd, apply_silu_simd,
    gemm_linear_backward_dw, gemm_linear_backward_dx, gemm_linear_forward,
    layer_norm_add_infer_simd, layer_norm_backward_simd, layer_norm_forward_infer_simd,
    layer_norm_forward_train_simd, layer_norm_silu_infer_simd, linear_forward_vec,
};

/// Legacy value head count (`EXPV v1..v4`): `[V(s), P(complete), P(full_quality)]`.
pub const NUM_VALUE_HEADS_LEGACY: usize = 3;

/// `EXPV v5` value head count:
/// `[0] = U_raw(s)` (undiscounted expected terminal utility),
/// `[1] = P_comp(s)` (undiscounted completion probability),
/// `[2] = P_full(s)` (undiscounted top-tier/full-goal probability),
/// `[3] = E_steps_norm(s)` (undiscounted expected remaining advancing steps / 80.0).
pub const NUM_VALUE_HEADS_V5: usize = 4;

/// Default number of sigmoid outputs in the value head (`EXPV v5`: 4).
pub const NUM_VALUE_HEADS: usize = NUM_VALUE_HEADS_V5;

pub use craft_rl::neural::{fnv1a_64, masked_log_softmax};
pub use craft_rl::simd_ops::sigmoid_scalar as sigmoid;

pub const MAX_STACK_HIDDEN: usize = 512;
pub const WEIGHTS_FORMAT_VERSION_V1: u32 = 1;
pub const WEIGHTS_FORMAT_VERSION_V2: u32 = 2;
pub const WEIGHTS_FORMAT_VERSION_V3: u32 = 3;
pub const WEIGHTS_FORMAT_VERSION_V4: u32 = 4;
pub const WEIGHTS_FORMAT_VERSION_V5: u32 = 5;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpvMetadata {
    pub abi_version: u32,
    pub feature_dim: usize,
    pub hidden_dim: usize,
    pub num_res_blocks: usize,
    pub num_actions: usize,
    pub num_value_heads: usize,
    pub param_count: usize,
    pub size_bytes: u64,
    pub fnv1a_64: u64,
}

pub fn canonical_action_list_csv(num_actions: usize) -> String {
    ExpertAction::ALL[..num_actions]
        .iter()
        .map(|&a| crate::features::action_canonical_name(a))
        .collect::<Vec<_>>()
        .join(",")
}

const LAYER_NORM_EPS: f32 = 1e-5;
const WEIGHTS_MAGIC: [u8; 4] = *b"EXPV";

#[inline]
pub fn logit_clamped(p: f32) -> f32 {
    let pc = p.clamp(1e-5, 1.0 - 1e-5);
    (pc / (1.0 - pc)).ln()
}

#[inline]
pub fn bce_with_logits_loss_and_grad(logit: f32, target: f32) -> (f32, f32) {
    let loss = logit.max(0.0) - logit * target + ((-logit.abs()).exp()).ln_1p();
    let grad = sigmoid(logit) - target;
    (loss, grad)
}

/// Huber (Smooth L1) loss and exact pre-sigmoid logit gradient `dL/dz` for `p = sigmoid(z)` vs `target in [0, 1]`.
#[inline]
pub fn huber_sigmoid_loss_and_grad(logit: f32, target: f32, delta: f32) -> (f32, f32) {
    let p = sigmoid(logit);
    let err = p - target;
    let abs_e = err.abs();
    let (loss, d_p) = if abs_e <= delta {
        (0.5 * err * err, err)
    } else {
        (delta * (abs_e - 0.5 * delta), delta * err.signum())
    };
    let grad = d_p * p * (1.0 - p);
    (loss, grad)
}

#[derive(Debug, Clone)]
pub struct LinearLayer {
    pub in_dim: usize,
    pub out_dim: usize,
    /// Row-major `[out_dim][in_dim]`.
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

impl LinearLayer {
    pub fn new_random(in_dim: usize, out_dim: usize, std: f32, rng: &mut FastRng) -> Self {
        let mut weight = Vec::with_capacity(in_dim * out_dim);
        for _ in 0..(in_dim * out_dim) {
            weight.push(rng.next_normal_f32() * std);
        }
        Self {
            in_dim,
            out_dim,
            weight,
            bias: vec![0.0; out_dim],
        }
    }

    pub fn zeros(in_dim: usize, out_dim: usize) -> Self {
        Self {
            in_dim,
            out_dim,
            weight: vec![0.0; in_dim * out_dim],
            bias: vec![0.0; out_dim],
        }
    }

    pub fn num_params(&self) -> usize {
        self.weight.len() + self.bias.len()
    }

    #[inline]
    pub fn forward(&self, input: &[f32], output: &mut [f32]) {
        linear_forward_vec(
            &self.weight,
            &self.bias,
            input,
            output,
            self.in_dim,
            self.out_dim,
        );
    }

    /// Reference scalar forward (for numerical equivalence tests).
    #[inline]
    pub fn forward_scalar_ref(&self, input: &[f32], output: &mut [f32]) {
        debug_assert_eq!(input.len(), self.in_dim);
        debug_assert_eq!(output.len(), self.out_dim);
        for (o, out_val) in output.iter_mut().enumerate() {
            let row = &self.weight[o * self.in_dim..(o + 1) * self.in_dim];
            let mut acc = self.bias[o];
            for (w, x) in row.iter().zip(input.iter()) {
                acc += w * x;
            }
            *out_val = acc;
        }
    }

    #[inline]
    pub fn forward_batch(&self, x: &[f32], y: &mut [f32], batch: usize) {
        gemm_linear_forward(
            x,
            &self.weight,
            &self.bias,
            y,
            batch,
            self.in_dim,
            self.out_dim,
        );
    }

    #[inline]
    pub fn backward_batch(
        &self,
        x: &[f32],
        dy: &[f32],
        dx: &mut [f32],
        grad: &mut LinearLayer,
        batch: usize,
        accum_dx: bool,
    ) {
        gemm_linear_backward_dx(
            dy,
            &self.weight,
            dx,
            batch,
            self.in_dim,
            self.out_dim,
            accum_dx,
        );
        gemm_linear_backward_dw(
            dy,
            x,
            &mut grad.weight,
            &mut grad.bias,
            batch,
            self.in_dim,
            self.out_dim,
        );
    }

    #[inline]
    pub fn backward_batch_dw_only(
        &self,
        x: &[f32],
        dy: &[f32],
        grad: &mut LinearLayer,
        batch: usize,
    ) {
        gemm_linear_backward_dw(
            dy,
            x,
            &mut grad.weight,
            &mut grad.bias,
            batch,
            self.in_dim,
            self.out_dim,
        );
    }

    #[inline]
    pub fn backward(&self, input: &[f32], dy: &[f32], dx: &mut [f32], grad: &mut LinearLayer) {
        debug_assert_eq!(input.len(), self.in_dim);
        debug_assert_eq!(dy.len(), self.out_dim);
        debug_assert_eq!(dx.len(), self.in_dim);
        dx.fill(0.0);
        for (o, &g) in dy.iter().enumerate() {
            grad.bias[o] += g;
            let w_row = &self.weight[o * self.in_dim..(o + 1) * self.in_dim];
            let gw_row = &mut grad.weight[o * self.in_dim..(o + 1) * self.in_dim];
            for i in 0..self.in_dim {
                gw_row[i] += g * input[i];
                dx[i] += w_row[i] * g;
            }
        }
    }

    pub fn add_assign(&mut self, other: &Self) {
        add_assign_slice_simd(&mut self.weight, &other.weight);
        add_assign_slice_simd(&mut self.bias, &other.bias);
    }

    pub fn zero_fill(&mut self) {
        self.weight.fill(0.0);
        self.bias.fill(0.0);
    }
}

#[derive(Debug, Clone)]
pub struct LayerNorm {
    pub dim: usize,
    pub gamma: Vec<f32>,
    pub beta: Vec<f32>,
}

impl LayerNorm {
    pub fn new(dim: usize, init_gamma: f32) -> Self {
        Self {
            dim,
            gamma: vec![init_gamma; dim],
            beta: vec![0.0; dim],
        }
    }

    pub fn zeros(dim: usize) -> Self {
        Self {
            dim,
            gamma: vec![0.0; dim],
            beta: vec![0.0; dim],
        }
    }

    pub fn num_params(&self) -> usize {
        self.gamma.len() + self.beta.len()
    }

    #[inline]
    pub fn forward_infer(&self, input: &[f32], output: &mut [f32]) {
        layer_norm_forward_infer_simd(input, &self.gamma, &self.beta, output);
    }

    #[inline]
    pub fn forward_infer_scalar_ref(&self, input: &[f32], output: &mut [f32]) {
        debug_assert_eq!(input.len(), self.dim);
        debug_assert_eq!(output.len(), self.dim);
        let inv_n = 1.0 / self.dim as f32;
        let mut mean = 0.0f32;
        for &x in input {
            mean += x;
        }
        mean *= inv_n;
        let mut var = 0.0f32;
        for &x in input {
            let d = x - mean;
            var += d * d;
        }
        var *= inv_n;
        let inv_std = (var + LAYER_NORM_EPS).sqrt().recip();
        for i in 0..self.dim {
            let x_hat = (input[i] - mean) * inv_std;
            output[i] = self.gamma[i] * x_hat + self.beta[i];
        }
    }

    #[inline]
    pub fn forward_silu_infer(&self, input: &[f32], output: &mut [f32]) {
        layer_norm_silu_infer_simd(input, &self.gamma, &self.beta, output);
    }

    #[inline]
    pub fn forward_add_infer(&self, input: &[f32], accum: &mut [f32]) {
        layer_norm_add_infer_simd(input, &self.gamma, &self.beta, accum);
    }

    #[inline]
    pub fn forward_train(&self, input: &[f32], x_hat_out: &mut [f32], output: &mut [f32]) -> f32 {
        layer_norm_forward_train_simd(input, &self.gamma, &self.beta, x_hat_out, output)
    }

    #[inline]
    pub fn backward(
        &self,
        x_hat: &[f32],
        inv_std: f32,
        dy: &[f32],
        dx: &mut [f32],
        grad: &mut LayerNorm,
    ) {
        layer_norm_backward_simd(
            &self.gamma,
            x_hat,
            inv_std,
            dy,
            dx,
            &mut grad.gamma,
            &mut grad.beta,
        );
    }

    pub fn add_assign(&mut self, other: &Self) {
        add_assign_slice_simd(&mut self.gamma, &other.gamma);
        add_assign_slice_simd(&mut self.beta, &other.beta);
    }

    pub fn zero_fill(&mut self) {
        self.gamma.fill(0.0);
        self.beta.fill(0.0);
    }
}

#[derive(Debug, Clone)]
pub struct ResBlock {
    pub linear1: LinearLayer,
    pub ln1: LayerNorm,
    pub linear2: LinearLayer,
    pub ln2: LayerNorm,
}

impl ResBlock {
    pub fn new_random(hidden_dim: usize, rng: &mut FastRng) -> Self {
        let std1 = (2.0 / hidden_dim as f32).sqrt();
        let std2 = (1.0 / hidden_dim as f32).sqrt();
        Self {
            linear1: LinearLayer::new_random(hidden_dim, hidden_dim, std1, rng),
            ln1: LayerNorm::new(hidden_dim, 1.0),
            linear2: LinearLayer::new_random(hidden_dim, hidden_dim, std2, rng),
            ln2: LayerNorm::new(hidden_dim, 0.5),
        }
    }

    pub fn zeros(hidden_dim: usize) -> Self {
        Self {
            linear1: LinearLayer::zeros(hidden_dim, hidden_dim),
            ln1: LayerNorm::zeros(hidden_dim),
            linear2: LinearLayer::zeros(hidden_dim, hidden_dim),
            ln2: LayerNorm::zeros(hidden_dim),
        }
    }

    pub fn num_params(&self) -> usize {
        self.linear1.num_params()
            + self.ln1.num_params()
            + self.linear2.num_params()
            + self.ln2.num_params()
    }

    pub fn add_assign(&mut self, other: &Self) {
        self.linear1.add_assign(&other.linear1);
        self.ln1.add_assign(&other.ln1);
        self.linear2.add_assign(&other.linear2);
        self.ln2.add_assign(&other.ln2);
    }

    pub fn zero_fill(&mut self) {
        self.linear1.zero_fill();
        self.ln1.zero_fill();
        self.linear2.zero_fill();
        self.ln2.zero_fill();
    }
}

/// Residual MLP policy-value network (`#![forbid(unsafe_code)]`, pure CPU Rust):
///
/// `Input(D) -> Linear(D, H) + LN + SiLU`
/// (`D=56/60/62, A=34, VH=3` for v1/v2/v3; `D=63, A=35, VH=3` for v4; `D=64, A=35, VH=4` for v5)
/// `-> N x ResBlock(Linear(H,H) + LN + SiLU -> Linear(H,H) + LN -> + skip)`
/// `-> LN_head + SiLU`
/// `-> PolicyHead(H -> A) & ValueHead(H -> VH, sigmoid)`
#[derive(Debug, Clone)]
pub struct ResMlp {
    pub feature_dim: usize,
    pub num_actions: usize,
    pub num_value_heads: usize,
    pub hidden_dim: usize,
    pub stem_linear: LinearLayer,
    pub stem_ln: LayerNorm,
    pub blocks: Vec<ResBlock>,
    pub head_ln: LayerNorm,
    pub policy_head: LinearLayer,
    pub value_head: LinearLayer,
}

/// Cached activations from a forward pass for analytical backpropagation.
#[derive(Debug, Clone)]
pub struct ForwardCache {
    pub x: [f32; FEATURE_DIM],
    pub stem_x_hat: Vec<f32>,
    pub stem_inv_std: f32,
    pub stem_ln_out: Vec<f32>,
    pub block_inputs: Vec<Vec<f32>>,
    pub block_ln1_x_hat: Vec<Vec<f32>>,
    pub block_ln1_inv_std: Vec<f32>,
    pub block_ln1_out: Vec<Vec<f32>>,
    pub block_a1: Vec<Vec<f32>>,
    pub block_ln2_x_hat: Vec<Vec<f32>>,
    pub block_ln2_inv_std: Vec<f32>,
    pub head_ln_x_hat: Vec<f32>,
    pub head_ln_inv_std: f32,
    pub head_ln_out: Vec<f32>,
    pub head_act: Vec<f32>,
    pub policy_logits: [f32; NUM_ACTIONS],
    pub value_logits: [f32; NUM_VALUE_HEADS],
}

impl ForwardCache {
    pub fn new(hidden_dim: usize, num_blocks: usize) -> Self {
        Self {
            x: [0.0; FEATURE_DIM],
            stem_x_hat: vec![0.0; hidden_dim],
            stem_inv_std: 1.0,
            stem_ln_out: vec![0.0; hidden_dim],
            block_inputs: vec![vec![0.0; hidden_dim]; num_blocks],
            block_ln1_x_hat: vec![vec![0.0; hidden_dim]; num_blocks],
            block_ln1_inv_std: vec![1.0; num_blocks],
            block_ln1_out: vec![vec![0.0; hidden_dim]; num_blocks],
            block_a1: vec![vec![0.0; hidden_dim]; num_blocks],
            block_ln2_x_hat: vec![vec![0.0; hidden_dim]; num_blocks],
            block_ln2_inv_std: vec![1.0; num_blocks],
            head_ln_x_hat: vec![0.0; hidden_dim],
            head_ln_inv_std: 1.0,
            head_ln_out: vec![0.0; hidden_dim],
            head_act: vec![0.0; hidden_dim],
            policy_logits: [f32::NEG_INFINITY; NUM_ACTIONS],
            value_logits: [0.0; NUM_VALUE_HEADS],
        }
    }
}

/// Reusable scratch buffers for backpropagation (zero per-sample allocations).
#[derive(Debug, Clone)]
pub struct BackwardScratch {
    pub z_tmp: Vec<f32>,
    pub dh: Vec<f32>,
    pub dh_next: Vec<f32>,
    pub d_tmp: Vec<f32>,
    pub d_tmp2: Vec<f32>,
    pub dx_in: [f32; FEATURE_DIM],
}

impl BackwardScratch {
    pub fn new(hidden_dim: usize) -> Self {
        Self {
            z_tmp: vec![0.0; hidden_dim],
            dh: vec![0.0; hidden_dim],
            dh_next: vec![0.0; hidden_dim],
            d_tmp: vec![0.0; hidden_dim],
            d_tmp2: vec![0.0; hidden_dim],
            dx_in: [0.0; FEATURE_DIM],
        }
    }
}

#[inline]
fn apply_silu(input: &[f32], output: &mut [f32]) {
    apply_silu_simd(input, output);
}

#[inline]
fn apply_silu_scalar_ref(input: &[f32], output: &mut [f32]) {
    for (o, &x) in output.iter_mut().zip(input.iter()) {
        *o = x * sigmoid(x);
    }
}

#[inline]
fn apply_silu_backward(pre_act: &[f32], dy: &[f32], dx: &mut [f32]) {
    apply_silu_backward_simd(pre_act, dy, dx);
}

/// Reusable contiguous batch activation cache for GEMM-accelerated forward + backward.
#[derive(Debug, Clone, Default)]
pub struct BatchForwardCache {
    pub batch_size: usize,
    pub feature_dim: usize,
    pub hidden_dim: usize,
    pub num_blocks: usize,
    pub num_actions: usize,
    pub num_value_heads: usize,
    pub x: Vec<f32>,
    pub stem_x_hat: Vec<f32>,
    pub stem_inv_std: Vec<f32>,
    pub stem_ln_out: Vec<f32>,
    pub block_inputs: Vec<Vec<f32>>,
    pub block_ln1_x_hat: Vec<Vec<f32>>,
    pub block_ln1_inv_std: Vec<Vec<f32>>,
    pub block_ln1_out: Vec<Vec<f32>>,
    pub block_a1: Vec<Vec<f32>>,
    pub block_ln2_x_hat: Vec<Vec<f32>>,
    pub block_ln2_inv_std: Vec<Vec<f32>>,
    pub head_ln_x_hat: Vec<f32>,
    pub head_ln_inv_std: Vec<f32>,
    pub head_ln_out: Vec<f32>,
    pub head_act: Vec<f32>,
    pub policy_logits: Vec<f32>,
    pub value_logits: Vec<f32>,
}

impl BatchForwardCache {
    pub fn ensure_shape(
        &mut self,
        batch_size: usize,
        feature_dim: usize,
        hidden_dim: usize,
        num_blocks: usize,
        num_actions: usize,
        num_value_heads: usize,
    ) {
        self.batch_size = batch_size;
        self.feature_dim = feature_dim;
        self.hidden_dim = hidden_dim;
        self.num_blocks = num_blocks;
        self.num_actions = num_actions;
        self.num_value_heads = num_value_heads;

        let bd = batch_size * feature_dim;
        let bh = batch_size * hidden_dim;
        let ba = batch_size * num_actions;
        let bv = batch_size * num_value_heads;

        self.x.resize(bd, 0.0);
        self.stem_x_hat.resize(bh, 0.0);
        self.stem_inv_std.resize(batch_size, 1.0);
        self.stem_ln_out.resize(bh, 0.0);

        self.block_inputs.resize_with(num_blocks, Vec::new);
        self.block_ln1_x_hat.resize_with(num_blocks, Vec::new);
        self.block_ln1_inv_std.resize_with(num_blocks, Vec::new);
        self.block_ln1_out.resize_with(num_blocks, Vec::new);
        self.block_a1.resize_with(num_blocks, Vec::new);
        self.block_ln2_x_hat.resize_with(num_blocks, Vec::new);
        self.block_ln2_inv_std.resize_with(num_blocks, Vec::new);
        for b in 0..num_blocks {
            self.block_inputs[b].resize(bh, 0.0);
            self.block_ln1_x_hat[b].resize(bh, 0.0);
            self.block_ln1_inv_std[b].resize(batch_size, 1.0);
            self.block_ln1_out[b].resize(bh, 0.0);
            self.block_a1[b].resize(bh, 0.0);
            self.block_ln2_x_hat[b].resize(bh, 0.0);
            self.block_ln2_inv_std[b].resize(batch_size, 1.0);
        }

        self.head_ln_x_hat.resize(bh, 0.0);
        self.head_ln_inv_std.resize(batch_size, 1.0);
        self.head_ln_out.resize(bh, 0.0);
        self.head_act.resize(bh, 0.0);
        self.policy_logits.resize(ba, 0.0);
        self.value_logits.resize(bv, 0.0);
    }
}

/// Reusable contiguous scratch buffers for GEMM-accelerated batch forward & backward.
#[derive(Debug, Clone, Default)]
pub struct BatchBackwardScratch {
    pub z_tmp: Vec<f32>,
    pub dh: Vec<f32>,
    pub dh_next: Vec<f32>,
    pub d_tmp: Vec<f32>,
    pub d_tmp2: Vec<f32>,
}

impl BatchBackwardScratch {
    pub fn ensure_shape(&mut self, batch_size: usize, hidden_dim: usize) {
        let bh = batch_size * hidden_dim;
        self.z_tmp.resize(bh, 0.0);
        self.dh.resize(bh, 0.0);
        self.dh_next.resize(bh, 0.0);
        self.d_tmp.resize(bh, 0.0);
        self.d_tmp2.resize(bh, 0.0);
    }
}

/// Reusable scratch buffers for GEMM-accelerated batch inference (e.g. anchor KL evaluation).
#[derive(Debug, Clone, Default)]
pub struct BatchInferScratch {
    pub cur: Vec<f32>,
    pub buf1: Vec<f32>,
    pub buf2: Vec<f32>,
}

impl BatchInferScratch {
    pub fn ensure_shape(&mut self, batch_size: usize, hidden_dim: usize) {
        let bh = batch_size * hidden_dim;
        self.cur.resize(bh, 0.0);
        self.buf1.resize(bh, 0.0);
        self.buf2.resize(bh, 0.0);
    }
}

impl ResMlp {
    pub fn new_random(hidden_dim: usize, num_blocks: usize, seed: u64) -> Self {
        Self::new_random_with_feature_dim(FEATURE_DIM, hidden_dim, num_blocks, seed)
    }

    pub fn new_random_with_feature_dim(
        feature_dim: usize,
        hidden_dim: usize,
        num_blocks: usize,
        seed: u64,
    ) -> Self {
        let (num_actions, num_value_heads) = match feature_dim {
            FEATURE_DIM_V1 | FEATURE_DIM_V2 | FEATURE_DIM_V3 => {
                (NUM_ACTIONS_LEGACY, NUM_VALUE_HEADS_LEGACY)
            }
            FEATURE_DIM_V4 => (NUM_ACTIONS_V4, NUM_VALUE_HEADS_LEGACY),
            FEATURE_DIM_V5 => (NUM_ACTIONS_V4, NUM_VALUE_HEADS_V5),
            d => panic!("unsupported feature_dim {d}"),
        };
        assert!(hidden_dim > 0 && hidden_dim <= MAX_STACK_HIDDEN);
        let mut rng = FastRng::new(seed);
        let stem_std = (2.0 / feature_dim as f32).sqrt();
        let stem_linear = LinearLayer::new_random(feature_dim, hidden_dim, stem_std, &mut rng);
        let stem_ln = LayerNorm::new(hidden_dim, 1.0);
        let blocks = (0..num_blocks)
            .map(|_| ResBlock::new_random(hidden_dim, &mut rng))
            .collect();
        let head_ln = LayerNorm::new(hidden_dim, 1.0);
        let policy_head = LinearLayer::new_random(hidden_dim, num_actions, 0.01, &mut rng);
        let value_head = LinearLayer::new_random(hidden_dim, num_value_heads, 0.05, &mut rng);
        Self {
            feature_dim,
            num_actions,
            num_value_heads,
            hidden_dim,
            stem_linear,
            stem_ln,
            blocks,
            head_ln,
            policy_head,
            value_head,
        }
    }

    #[inline]
    pub fn has_expected_steps_head(&self) -> bool {
        self.feature_dim >= FEATURE_DIM_V5 && self.num_value_heads >= NUM_VALUE_HEADS_V5
    }

    /// Lift a legacy 56-dim `EXPV v1` model into a 60-dim `EXPV v2` model by copying `[0..56]`
    /// stem columns and initializing the 4 new utility-weight columns `[56..60]` with tiny noise.
    pub fn lift_v1_to_v2(&self, seed: u64) -> Self {
        if self.feature_dim == FEATURE_DIM_V2 {
            return self.clone();
        }
        assert_eq!(self.feature_dim, FEATURE_DIM_V1);
        let mut rng = FastRng::new(seed);
        let h = self.hidden_dim;
        let mut new_w = vec![0.0f32; h * FEATURE_DIM_V2];
        for o in 0..h {
            let src_row = &self.stem_linear.weight[o * FEATURE_DIM_V1..(o + 1) * FEATURE_DIM_V1];
            let dst_row = &mut new_w[o * FEATURE_DIM_V2..(o + 1) * FEATURE_DIM_V2];
            dst_row[..FEATURE_DIM_V1].copy_from_slice(src_row);
            for slot in &mut dst_row[FEATURE_DIM_V1..FEATURE_DIM_V2] {
                *slot = rng.next_normal_f32() * 0.02;
            }
        }
        let mut out = self.clone();
        out.feature_dim = FEATURE_DIM_V2;
        out.stem_linear = LinearLayer {
            in_dim: FEATURE_DIM_V2,
            out_dim: h,
            weight: new_w,
            bias: self.stem_linear.bias.clone(),
        };
        out
    }

    /// Lift an `EXPV v1` (56d) or `EXPV v2` (60d) model into `EXPV v3` (62d).
    /// When `zero_init_new_cols` is `true`, newly appended input columns are strictly zeroed,
    /// guaranteeing exact function preservation on step 0 (ideal for warm-starting from v3 60d!).
    pub fn lift_to_v3(&self, zero_init_new_cols: bool, seed: u64) -> Self {
        if self.feature_dim == FEATURE_DIM_V3 {
            return self.clone();
        }
        assert!(self.feature_dim == FEATURE_DIM_V1 || self.feature_dim == FEATURE_DIM_V2);
        let old_d = self.feature_dim;
        let mut rng = FastRng::new(seed);
        let h = self.hidden_dim;
        let mut new_w = vec![0.0f32; h * FEATURE_DIM_V3];
        for o in 0..h {
            let src_row = &self.stem_linear.weight[o * old_d..(o + 1) * old_d];
            let dst_row = &mut new_w[o * FEATURE_DIM_V3..(o + 1) * FEATURE_DIM_V3];
            dst_row[..old_d].copy_from_slice(src_row);
            if !zero_init_new_cols {
                for slot in &mut dst_row[old_d..FEATURE_DIM_V3] {
                    *slot = rng.next_normal_f32() * 0.01;
                }
            }
        }
        let mut out = self.clone();
        out.feature_dim = FEATURE_DIM_V3;
        out.stem_linear = LinearLayer {
            in_dim: FEATURE_DIM_V3,
            out_dim: h,
            weight: new_w,
            bias: self.stem_linear.bias.clone(),
        };
        out
    }

    /// Function-preserving lift + deepening to `EXPV v3` (62d) with `target_blocks >= self.blocks.len()`.
    /// Appended ResBlocks initialize `ln2.gamma = 0.01` so at step 0 the deepened model closely matches
    /// the warm-start policy/value while unlocking extra residual depth immediately.
    pub fn lift_and_deepen_to_v3(&self, target_blocks: usize, seed: u64) -> Self {
        assert!(target_blocks >= self.blocks.len());
        let mut out = self.lift_to_v3(true, seed);
        let mut rng = FastRng::new(seed ^ 0xDEE9_B10C);
        while out.blocks.len() < target_blocks {
            let mut blk = ResBlock::new_random(out.hidden_dim, &mut rng);
            blk.ln2.gamma.fill(0.01);
            blk.ln2.beta.fill(0.0);
            out.blocks.push(blk);
        }
        out
    }

    /// Exact function-preserving lift from `EXPV v3` (`62d / 34a`) into `EXPV v4` (`63d / 35a`):
    /// - Preserves all `[0..62]` stem columns, all `ResBlock`s, `head_ln`, `value_head`, and rows `0..34` of `policy_head`.
    /// - Zero-initializes column `62` (`f[62] = steady_hand_left / 3.0`), guaranteeing bit-exact equivalence
    ///   to v4 whenever `steady_hand_left == 0` (and on all non-Steady-Hand states).
    /// - Appends action row `34` (`StellarSteadyHand`) with zero weights and configurable exploration bias
    ///   `ssh_init_bias` (strictly masked to 0 probability on `charges == 0` recipes, immediately explorable on `charges > 0`).
    pub fn lift_v3_to_v4(&self, ssh_init_bias: f32) -> Self {
        if self.feature_dim == FEATURE_DIM_V4 && self.num_actions == NUM_ACTIONS_V4 {
            return self.clone();
        }
        assert!(
            self.feature_dim == FEATURE_DIM_V3 && self.num_actions == NUM_ACTIONS_LEGACY,
            "lift_v3_to_v4 requires EXPV v3 (62d/34a), got ({}d/{}a)",
            self.feature_dim,
            self.num_actions
        );
        let h = self.hidden_dim;

        // Extend stem_linear: [H x 62] -> [H x 63] with column 62 strictly zero
        let mut new_stem_w = vec![0.0f32; h * FEATURE_DIM_V4];
        for o in 0..h {
            let src_row = &self.stem_linear.weight[o * FEATURE_DIM_V3..(o + 1) * FEATURE_DIM_V3];
            let dst_row = &mut new_stem_w[o * FEATURE_DIM_V4..(o + 1) * FEATURE_DIM_V4];
            dst_row[..FEATURE_DIM_V3].copy_from_slice(src_row);
            dst_row[FEATURE_DIM_V3] = 0.0;
        }

        // Extend policy_head: [34 x H] -> [35 x H] with row 34 zero weights + ssh_init_bias
        let mut new_pol_w = vec![0.0f32; NUM_ACTIONS_V4 * h];
        new_pol_w[..NUM_ACTIONS_LEGACY * h].copy_from_slice(&self.policy_head.weight);
        let mut new_pol_b = vec![0.0f32; NUM_ACTIONS_V4];
        new_pol_b[..NUM_ACTIONS_LEGACY].copy_from_slice(&self.policy_head.bias);
        new_pol_b[NUM_ACTIONS_LEGACY] = ssh_init_bias;

        let mut out = self.clone();
        out.feature_dim = FEATURE_DIM_V4;
        out.num_actions = NUM_ACTIONS_V4;
        out.stem_linear = LinearLayer {
            in_dim: FEATURE_DIM_V4,
            out_dim: h,
            weight: new_stem_w,
            bias: self.stem_linear.bias.clone(),
        };
        out.policy_head = LinearLayer {
            in_dim: h,
            out_dim: NUM_ACTIONS_V4,
            weight: new_pol_w,
            bias: new_pol_b,
        };
        out
    }

    /// Exact function-preserving lift from `EXPV v4` (`63d / 35a / 3h`) into `EXPV v5` (`64d / 35a / 4h`):
    /// - Preserves all `[0..63]` stem columns, all `ResBlock`s, `head_ln`, `policy_head(128->35)`, and `value_head[0..3]`.
    /// - Zero-initializes column `63` (`f[63] = step_cost_u`), guaranteeing bit-exact policy and
    ///   `value_head[0..3]` equivalence to v5 at step 0 for any `u in [0, 1]`.
    /// - Appends `value_head[3]` (`E_steps_norm`) with zero weights and prior bias `logit(e_steps_init_prior)`
    ///   (e.g. `0.40` -> 32.0 expected remaining steps).
    pub fn lift_v4_to_v5(&self, e_steps_init_prior: f32) -> Self {
        if self.feature_dim == FEATURE_DIM_V5
            && self.num_actions == NUM_ACTIONS_V4
            && self.num_value_heads == NUM_VALUE_HEADS_V5
        {
            return self.clone();
        }
        assert!(
            self.feature_dim == FEATURE_DIM_V4
                && self.num_actions == NUM_ACTIONS_V4
                && self.num_value_heads == NUM_VALUE_HEADS_LEGACY,
            "lift_v4_to_v5 requires EXPV v4 (63d/35a/3h), got ({}d/{}a/{}h)",
            self.feature_dim,
            self.num_actions,
            self.num_value_heads,
        );
        let h = self.hidden_dim;

        // Extend stem_linear: [H x 63] -> [H x 64] with column 63 strictly zero
        let mut new_stem_w = vec![0.0f32; h * FEATURE_DIM_V5];
        for o in 0..h {
            let src_row = &self.stem_linear.weight[o * FEATURE_DIM_V4..(o + 1) * FEATURE_DIM_V4];
            let dst_row = &mut new_stem_w[o * FEATURE_DIM_V5..(o + 1) * FEATURE_DIM_V5];
            dst_row[..FEATURE_DIM_V4].copy_from_slice(src_row);
            dst_row[FEATURE_DIM_V4] = 0.0;
        }

        // Extend value_head: [3 x H] -> [4 x H] with row 3 zero weights + logit(prior) bias
        let mut new_val_w = vec![0.0f32; NUM_VALUE_HEADS_V5 * h];
        new_val_w[..NUM_VALUE_HEADS_LEGACY * h].copy_from_slice(&self.value_head.weight);
        let mut new_val_b = vec![0.0f32; NUM_VALUE_HEADS_V5];
        new_val_b[..NUM_VALUE_HEADS_LEGACY].copy_from_slice(&self.value_head.bias);
        new_val_b[NUM_VALUE_HEADS_LEGACY] = logit_clamped(e_steps_init_prior);

        let mut out = self.clone();
        out.feature_dim = FEATURE_DIM_V5;
        out.num_value_heads = NUM_VALUE_HEADS_V5;
        out.stem_linear = LinearLayer {
            in_dim: FEATURE_DIM_V5,
            out_dim: h,
            weight: new_stem_w,
            bias: self.stem_linear.bias.clone(),
        };
        out.value_head = LinearLayer {
            in_dim: h,
            out_dim: NUM_VALUE_HEADS_V5,
            weight: new_val_w,
            bias: new_val_b,
        };
        out
    }

    /// Net2WiderNet channel-replication width expansion and optional residual-block resize.
    ///
    /// - Maps each new hidden channel `j_new in 0..target_hidden` to `src = j_new % old_h`,
    ///   replicating output rows and LayerNorm `(gamma, beta)` while dividing incoming linear
    ///   columns by the replication multiplicity `mult[src]`.
    /// - When `target_hidden % self.hidden_dim == 0`, `target_blocks == self.blocks.len()`,
    ///   and `symmetry_noise == 0.0`, every LayerNorm sees exact duplicate channel distributions
    ///   and every Linear layer computes the exact same dot product, guaranteeing bit-near
    ///   function preservation (`max_diff < 1e-4`).
    /// - When `target_hidden` is a non-integer multiple (e.g. `128 -> 192`), strided channel
    ///   replication closely preserves LayerNorm statistics with minimal step-0 perturbation.
    /// - When `target_blocks < self.blocks.len()` (e.g. `3 -> 2` for `H=256/2B`), retains the
    ///   first `target_blocks` widened blocks; when `target_blocks > self.blocks.len()`, appends
    ///   near-identity residual blocks (`ln2.gamma = 0.01`).
    /// - `symmetry_noise > 0.0` injects tiny Gaussian noise only into newly added replica rows
    ///   (`o >= old_h`) so duplicate neurons break symmetry cleanly during SGD.
    pub fn widen_and_resize(
        &self,
        target_hidden: usize,
        target_blocks: usize,
        symmetry_noise: f32,
        seed: u64,
    ) -> Self {
        let old_h = self.hidden_dim;
        assert!(
            target_hidden >= old_h && target_hidden <= MAX_STACK_HIDDEN,
            "target_hidden {target_hidden} must be in {old_h}..={MAX_STACK_HIDDEN}"
        );
        assert!(target_blocks >= 1, "target_blocks must be >= 1");

        let src_map: Vec<usize> = (0..target_hidden).map(|j| j % old_h).collect();
        let mut mult = vec![0usize; old_h];
        for &s in &src_map {
            mult[s] += 1;
        }
        let inv_mult: Vec<f32> = mult.iter().map(|&m| 1.0 / m as f32).collect();
        let mut rng = FastRng::new(seed ^ 0x91DE_BEEF_2026);

        let widen_ln = |ln: &LayerNorm| -> LayerNorm {
            let mut gamma = Vec::with_capacity(target_hidden);
            let mut beta = Vec::with_capacity(target_hidden);
            for &s in &src_map {
                gamma.push(ln.gamma[s]);
                beta.push(ln.beta[s]);
            }
            LayerNorm {
                dim: target_hidden,
                gamma,
                beta,
            }
        };

        let widen_out_linear = |lin: &LinearLayer, rng: &mut FastRng| -> LinearLayer {
            let in_d = lin.in_dim;
            let mut weight = vec![0.0f32; target_hidden * in_d];
            let mut bias = vec![0.0f32; target_hidden];
            for (o_new, &o_old) in src_map.iter().enumerate() {
                let src_row = &lin.weight[o_old * in_d..(o_old + 1) * in_d];
                let dst_row = &mut weight[o_new * in_d..(o_new + 1) * in_d];
                dst_row.copy_from_slice(src_row);
                if o_new >= old_h && symmetry_noise > 0.0 {
                    for w in dst_row.iter_mut() {
                        *w += rng.next_normal_f32() * symmetry_noise;
                    }
                }
                bias[o_new] = lin.bias[o_old];
            }
            LinearLayer {
                in_dim: in_d,
                out_dim: target_hidden,
                weight,
                bias,
            }
        };

        let widen_square_linear = |lin: &LinearLayer, rng: &mut FastRng| -> LinearLayer {
            let mut weight = vec![0.0f32; target_hidden * target_hidden];
            let mut bias = vec![0.0f32; target_hidden];
            for (o_new, &o_old) in src_map.iter().enumerate() {
                let dst_row = &mut weight[o_new * target_hidden..(o_new + 1) * target_hidden];
                let src_row = &lin.weight[o_old * old_h..(o_old + 1) * old_h];
                for (i_new, &i_old) in src_map.iter().enumerate() {
                    let mut val = src_row[i_old] * inv_mult[i_old];
                    if o_new >= old_h && symmetry_noise > 0.0 {
                        val += rng.next_normal_f32() * symmetry_noise;
                    }
                    dst_row[i_new] = val;
                }
                bias[o_new] = lin.bias[o_old];
            }
            LinearLayer {
                in_dim: target_hidden,
                out_dim: target_hidden,
                weight,
                bias,
            }
        };

        let widen_in_linear = |lin: &LinearLayer| -> LinearLayer {
            let out_d = lin.out_dim;
            let mut weight = vec![0.0f32; out_d * target_hidden];
            for o in 0..out_d {
                let src_row = &lin.weight[o * old_h..(o + 1) * old_h];
                let dst_row = &mut weight[o * target_hidden..(o + 1) * target_hidden];
                for (i_new, &i_old) in src_map.iter().enumerate() {
                    dst_row[i_new] = src_row[i_old] * inv_mult[i_old];
                }
            }
            LinearLayer {
                in_dim: target_hidden,
                out_dim: out_d,
                weight,
                bias: lin.bias.clone(),
            }
        };

        let stem_linear = widen_out_linear(&self.stem_linear, &mut rng);
        let stem_ln = widen_ln(&self.stem_ln);
        let copy_blocks = target_blocks.min(self.blocks.len());
        let mut blocks = Vec::with_capacity(target_blocks);
        for blk in &self.blocks[..copy_blocks] {
            blocks.push(ResBlock {
                linear1: widen_square_linear(&blk.linear1, &mut rng),
                ln1: widen_ln(&blk.ln1),
                linear2: widen_square_linear(&blk.linear2, &mut rng),
                ln2: widen_ln(&blk.ln2),
            });
        }
        while blocks.len() < target_blocks {
            let mut blk = ResBlock::new_random(target_hidden, &mut rng);
            blk.ln2.gamma.fill(0.01);
            blk.ln2.beta.fill(0.0);
            blocks.push(blk);
        }

        let head_ln = widen_ln(&self.head_ln);
        let policy_head = widen_in_linear(&self.policy_head);
        let value_head = widen_in_linear(&self.value_head);

        Self {
            feature_dim: self.feature_dim,
            num_actions: self.num_actions,
            num_value_heads: self.num_value_heads,
            hidden_dim: target_hidden,
            stem_linear,
            stem_ln,
            blocks,
            head_ln,
            policy_head,
            value_head,
        }
    }

    pub fn zeros_like(&self) -> Self {
        Self {
            feature_dim: self.feature_dim,
            num_actions: self.num_actions,
            num_value_heads: self.num_value_heads,
            hidden_dim: self.hidden_dim,
            stem_linear: LinearLayer::zeros(self.feature_dim, self.hidden_dim),
            stem_ln: LayerNorm::zeros(self.hidden_dim),
            blocks: (0..self.blocks.len())
                .map(|_| ResBlock::zeros(self.hidden_dim))
                .collect(),
            head_ln: LayerNorm::zeros(self.hidden_dim),
            policy_head: LinearLayer::zeros(self.hidden_dim, self.num_actions),
            value_head: LinearLayer::zeros(self.hidden_dim, self.num_value_heads),
        }
    }

    pub fn num_params(&self) -> usize {
        self.stem_linear.num_params()
            + self.stem_ln.num_params()
            + self.blocks.iter().map(ResBlock::num_params).sum::<usize>()
            + self.head_ln.num_params()
            + self.policy_head.num_params()
            + self.value_head.num_params()
    }

    pub fn zero_fill(&mut self) {
        self.stem_linear.zero_fill();
        self.stem_ln.zero_fill();
        for b in &mut self.blocks {
            b.zero_fill();
        }
        self.head_ln.zero_fill();
        self.policy_head.zero_fill();
        self.value_head.zero_fill();
    }

    pub fn add_assign(&mut self, other: &Self) {
        self.stem_linear.add_assign(&other.stem_linear);
        self.stem_ln.add_assign(&other.stem_ln);
        for (a, b) in self.blocks.iter_mut().zip(other.blocks.iter()) {
            a.add_assign(b);
        }
        self.head_ln.add_assign(&other.head_ln);
        self.policy_head.add_assign(&other.policy_head);
        self.value_head.add_assign(&other.value_head);
    }

    /// Exponential moving average update: `self = decay * self + (1 - decay) * other`.
    pub fn ema_update(&mut self, other: &Self, decay: f32) {
        let one_minus = 1.0 - decay;
        let mut flat_other = Vec::with_capacity(self.num_params());
        other.visit_params(|s, _| flat_other.extend_from_slice(s));
        let mut off = 0usize;
        self.visit_params_mut(|s, _| {
            for p in s.iter_mut() {
                *p = decay * (*p) + one_minus * flat_other[off];
                off += 1;
            }
        });
    }

    /// Zero-allocation SIMD inference forward pass returning `(policy_logits, value_sigmoids)`.
    /// Accepts any slice with `features.len() >= self.feature_dim` so all `EXPV v1..v5` models
    /// work seamlessly on `[f32; FEATURE_DIM]`.
    #[inline]
    pub fn forward_infer(&self, features: &[f32]) -> ([f32; NUM_ACTIONS], [f32; NUM_VALUE_HEADS]) {
        debug_assert!(features.len() >= self.feature_dim);
        let feat = &features[..self.feature_dim];
        let h = self.hidden_dim;
        let mut cur = [0.0f32; MAX_STACK_HIDDEN];
        let mut buf1 = [0.0f32; MAX_STACK_HIDDEN];
        let mut buf2 = [0.0f32; MAX_STACK_HIDDEN];

        // Stem: Linear -> fused (LN + SiLU)
        self.stem_linear.forward(feat, &mut buf1[..h]);
        self.stem_ln.forward_silu_infer(&buf1[..h], &mut cur[..h]);

        // Residual blocks: Linear1 -> fused (LN1 + SiLU) -> Linear2 -> fused (LN2 + skip add)
        for block in &self.blocks {
            block.linear1.forward(&cur[..h], &mut buf1[..h]);
            block.ln1.forward_silu_infer(&buf1[..h], &mut buf2[..h]);
            block.linear2.forward(&buf2[..h], &mut buf1[..h]);
            block.ln2.forward_add_infer(&buf1[..h], &mut cur[..h]);
        }

        // Head fused (LN + SiLU)
        self.head_ln.forward_silu_infer(&cur[..h], &mut buf2[..h]);

        let mut policy_logits = [f32::NEG_INFINITY; NUM_ACTIONS];
        let mut value_logits = [0.0f32; NUM_VALUE_HEADS];
        self.policy_head
            .forward(&buf2[..h], &mut policy_logits[..self.num_actions]);
        self.value_head
            .forward(&buf2[..h], &mut value_logits[..self.num_value_heads]);

        let mut values = [0.0f32; NUM_VALUE_HEADS];
        for i in 0..self.num_value_heads {
            values[i] = sigmoid(value_logits[i]);
        }
        (policy_logits, values)
    }

    /// Original scalar reference forward pass (strictly for numerical equivalence verification).
    pub fn forward_infer_scalar_ref(
        &self,
        features: &[f32],
    ) -> ([f32; NUM_ACTIONS], [f32; NUM_VALUE_HEADS]) {
        debug_assert!(features.len() >= self.feature_dim);
        let feat = &features[..self.feature_dim];
        let h = self.hidden_dim;
        let mut cur = [0.0f32; MAX_STACK_HIDDEN];
        let mut buf1 = [0.0f32; MAX_STACK_HIDDEN];
        let mut buf2 = [0.0f32; MAX_STACK_HIDDEN];

        self.stem_linear.forward_scalar_ref(feat, &mut buf1[..h]);
        self.stem_ln
            .forward_infer_scalar_ref(&buf1[..h], &mut buf2[..h]);
        apply_silu_scalar_ref(&buf2[..h], &mut cur[..h]);

        for block in &self.blocks {
            block.linear1.forward_scalar_ref(&cur[..h], &mut buf1[..h]);
            block
                .ln1
                .forward_infer_scalar_ref(&buf1[..h], &mut buf2[..h]);
            apply_silu_scalar_ref(&buf2[..h], &mut buf1[..h]);
            block.linear2.forward_scalar_ref(&buf1[..h], &mut buf2[..h]);
            block
                .ln2
                .forward_infer_scalar_ref(&buf2[..h], &mut buf1[..h]);
            for i in 0..h {
                cur[i] += buf1[i];
            }
        }

        self.head_ln
            .forward_infer_scalar_ref(&cur[..h], &mut buf1[..h]);
        apply_silu_scalar_ref(&buf1[..h], &mut buf2[..h]);

        let mut policy_logits = [f32::NEG_INFINITY; NUM_ACTIONS];
        let mut value_logits = [0.0f32; NUM_VALUE_HEADS];
        self.policy_head
            .forward_scalar_ref(&buf2[..h], &mut policy_logits[..self.num_actions]);
        self.value_head
            .forward_scalar_ref(&buf2[..h], &mut value_logits[..self.num_value_heads]);

        let mut values = [0.0f32; NUM_VALUE_HEADS];
        for i in 0..self.num_value_heads {
            values[i] = sigmoid(value_logits[i]);
        }
        (policy_logits, values)
    }

    /// GEMM-accelerated batch inference forward pass (strictly single-threaded `Par::Seq`).
    /// `x_batch` has layout `[batch, self.feature_dim]`; writes raw logits into
    /// `policy_logits_out` (`[batch, self.num_actions]`) and `value_sigmoids_out` (`[batch, self.num_value_heads]`).
    pub fn forward_infer_batch(
        &self,
        x_batch: &[f32],
        batch_size: usize,
        policy_logits_out: &mut [f32],
        value_sigmoids_out: &mut [f32],
        scratch: &mut BatchInferScratch,
    ) {
        if batch_size == 0 {
            return;
        }
        let h = self.hidden_dim;
        let d = self.feature_dim;
        debug_assert_eq!(x_batch.len(), batch_size * d);
        debug_assert_eq!(policy_logits_out.len(), batch_size * self.num_actions);
        debug_assert_eq!(value_sigmoids_out.len(), batch_size * self.num_value_heads);
        scratch.ensure_shape(batch_size, h);

        self.stem_linear
            .forward_batch(x_batch, &mut scratch.buf1, batch_size);
        for b in 0..batch_size {
            let off = b * h;
            self.stem_ln
                .forward_silu_infer(&scratch.buf1[off..off + h], &mut scratch.cur[off..off + h]);
        }

        for block in &self.blocks {
            block
                .linear1
                .forward_batch(&scratch.cur, &mut scratch.buf1, batch_size);
            for b in 0..batch_size {
                let off = b * h;
                block.ln1.forward_silu_infer(
                    &scratch.buf1[off..off + h],
                    &mut scratch.buf2[off..off + h],
                );
            }
            block
                .linear2
                .forward_batch(&scratch.buf2, &mut scratch.buf1, batch_size);
            for b in 0..batch_size {
                let off = b * h;
                block
                    .ln2
                    .forward_add_infer(&scratch.buf1[off..off + h], &mut scratch.cur[off..off + h]);
            }
        }

        for b in 0..batch_size {
            let off = b * h;
            self.head_ln
                .forward_silu_infer(&scratch.cur[off..off + h], &mut scratch.buf2[off..off + h]);
        }

        self.policy_head
            .forward_batch(&scratch.buf2, policy_logits_out, batch_size);
        self.value_head
            .forward_batch(&scratch.buf2, value_sigmoids_out, batch_size);
        for v in value_sigmoids_out.iter_mut() {
            *v = sigmoid(*v);
        }
    }

    /// GEMM-accelerated batch forward pass for training (`cache.x` must already be populated with
    /// `[batch_size * self.feature_dim]` after calling `cache.ensure_shape(...)`).
    pub fn forward_train_batch(
        &self,
        cache: &mut BatchForwardCache,
        scratch: &mut BatchBackwardScratch,
    ) {
        let bs = cache.batch_size;
        if bs == 0 {
            return;
        }
        let h = self.hidden_dim;
        scratch.ensure_shape(bs, h);

        // Stem: Linear -> LN -> SiLU
        self.stem_linear
            .forward_batch(&cache.x, &mut scratch.z_tmp, bs);
        for b in 0..bs {
            let off = b * h;
            cache.stem_inv_std[b] = self.stem_ln.forward_train(
                &scratch.z_tmp[off..off + h],
                &mut cache.stem_x_hat[off..off + h],
                &mut cache.stem_ln_out[off..off + h],
            );
        }
        apply_silu(&cache.stem_ln_out, &mut scratch.dh);

        // Residual blocks (`scratch.dh` holds current hidden state `h_b`)
        for (b_idx, block) in self.blocks.iter().enumerate() {
            cache.block_inputs[b_idx].copy_from_slice(&scratch.dh);

            block
                .linear1
                .forward_batch(&cache.block_inputs[b_idx], &mut scratch.z_tmp, bs);
            for b in 0..bs {
                let off = b * h;
                cache.block_ln1_inv_std[b_idx][b] = block.ln1.forward_train(
                    &scratch.z_tmp[off..off + h],
                    &mut cache.block_ln1_x_hat[b_idx][off..off + h],
                    &mut cache.block_ln1_out[b_idx][off..off + h],
                );
            }
            apply_silu(&cache.block_ln1_out[b_idx], &mut cache.block_a1[b_idx]);

            block
                .linear2
                .forward_batch(&cache.block_a1[b_idx], &mut scratch.z_tmp, bs);
            for b in 0..bs {
                let off = b * h;
                cache.block_ln2_inv_std[b_idx][b] = block.ln2.forward_train(
                    &scratch.z_tmp[off..off + h],
                    &mut cache.block_ln2_x_hat[b_idx][off..off + h],
                    &mut scratch.d_tmp[off..off + h],
                );
            }
            add_slices_simd(&cache.block_inputs[b_idx], &scratch.d_tmp, &mut scratch.dh);
        }

        // Final head LN + SiLU
        for b in 0..bs {
            let off = b * h;
            cache.head_ln_inv_std[b] = self.head_ln.forward_train(
                &scratch.dh[off..off + h],
                &mut cache.head_ln_x_hat[off..off + h],
                &mut cache.head_ln_out[off..off + h],
            );
        }
        apply_silu(&cache.head_ln_out, &mut cache.head_act);

        // Policy & Value heads
        self.policy_head
            .forward_batch(&cache.head_act, &mut cache.policy_logits, bs);
        self.value_head
            .forward_batch(&cache.head_act, &mut cache.value_logits, bs);
    }

    /// GEMM-accelerated exact analytical batch backward pass accumulating gradients into `grads`.
    /// `d_policy_logits`: `[batch_size * self.num_actions]`
    /// `d_value_logits`: `[batch_size * self.num_value_heads]`
    pub fn backward_batch(
        &self,
        cache: &BatchForwardCache,
        d_policy_logits: &[f32],
        d_value_logits: &[f32],
        grads: &mut ResMlp,
        scratch: &mut BatchBackwardScratch,
    ) {
        let bs = cache.batch_size;
        if bs == 0 {
            return;
        }
        let h = self.hidden_dim;
        debug_assert_eq!(d_policy_logits.len(), bs * self.num_actions);
        debug_assert_eq!(d_value_logits.len(), bs * self.num_value_heads);
        scratch.ensure_shape(bs, h);

        // Heads -> d_head_act (`scratch.dh`)
        self.policy_head.backward_batch(
            &cache.head_act,
            d_policy_logits,
            &mut scratch.dh,
            &mut grads.policy_head,
            bs,
            false,
        );
        self.value_head.backward_batch(
            &cache.head_act,
            d_value_logits,
            &mut scratch.dh,
            &mut grads.value_head,
            bs,
            true,
        );

        // Head SiLU -> Head LN
        apply_silu_backward(&cache.head_ln_out, &scratch.dh, &mut scratch.d_tmp);
        for b in 0..bs {
            let off = b * h;
            self.head_ln.backward(
                &cache.head_ln_x_hat[off..off + h],
                cache.head_ln_inv_std[b],
                &scratch.d_tmp[off..off + h],
                &mut scratch.dh[off..off + h],
                &mut grads.head_ln,
            );
        }

        // Residual blocks in reverse order (`scratch.dh` holds dL / d(h_{b+1}))
        for b_idx in (0..self.blocks.len()).rev() {
            let block = &self.blocks[b_idx];
            let g_block = &mut grads.blocks[b_idx];

            // Skip branch: d(h_b) starts with d(h_{b+1})
            scratch.dh_next.copy_from_slice(&scratch.dh);

            // Residual branch: LN2 -> Linear2 -> SiLU -> LN1 -> Linear1
            for b in 0..bs {
                let off = b * h;
                block.ln2.backward(
                    &cache.block_ln2_x_hat[b_idx][off..off + h],
                    cache.block_ln2_inv_std[b_idx][b],
                    &scratch.dh[off..off + h],
                    &mut scratch.d_tmp[off..off + h],
                    &mut g_block.ln2,
                );
            }
            block.linear2.backward_batch(
                &cache.block_a1[b_idx],
                &scratch.d_tmp,
                &mut scratch.d_tmp2,
                &mut g_block.linear2,
                bs,
                false,
            );
            apply_silu_backward(
                &cache.block_ln1_out[b_idx],
                &scratch.d_tmp2,
                &mut scratch.d_tmp,
            );
            for b in 0..bs {
                let off = b * h;
                block.ln1.backward(
                    &cache.block_ln1_x_hat[b_idx][off..off + h],
                    cache.block_ln1_inv_std[b_idx][b],
                    &scratch.d_tmp[off..off + h],
                    &mut scratch.d_tmp2[off..off + h],
                    &mut g_block.ln1,
                );
            }
            block.linear1.backward_batch(
                &cache.block_inputs[b_idx],
                &scratch.d_tmp2,
                &mut scratch.d_tmp,
                &mut g_block.linear1,
                bs,
                false,
            );
            add_slices_simd(&scratch.dh_next, &scratch.d_tmp, &mut scratch.dh);
        }

        // Stem: SiLU -> LN -> Linear (no dx_in needed for stem weights)
        apply_silu_backward(&cache.stem_ln_out, &scratch.dh, &mut scratch.d_tmp);
        for b in 0..bs {
            let off = b * h;
            self.stem_ln.backward(
                &cache.stem_x_hat[off..off + h],
                cache.stem_inv_std[b],
                &scratch.d_tmp[off..off + h],
                &mut scratch.d_tmp2[off..off + h],
                &mut grads.stem_ln,
            );
        }
        self.stem_linear.backward_batch_dw_only(
            &cache.x,
            &scratch.d_tmp2,
            &mut grads.stem_linear,
            bs,
        );
    }

    /// Forward pass populating `ForwardCache` for exact analytical backpropagation.
    pub fn forward_train(
        &self,
        features: &[f32],
        cache: &mut ForwardCache,
        scratch: &mut BackwardScratch,
    ) {
        debug_assert!(features.len() >= self.feature_dim);
        let d = self.feature_dim;
        let h = self.hidden_dim;
        cache.x[..d].copy_from_slice(&features[..d]);

        // Stem
        self.stem_linear
            .forward(&cache.x[..d], &mut scratch.z_tmp[..h]);
        cache.stem_inv_std = self.stem_ln.forward_train(
            &scratch.z_tmp[..h],
            &mut cache.stem_x_hat[..h],
            &mut cache.stem_ln_out[..h],
        );
        apply_silu(&cache.stem_ln_out[..h], &mut scratch.dh[..h]);

        // Residual blocks (`scratch.dh` holds current hidden state `h_b`)
        for (b_idx, block) in self.blocks.iter().enumerate() {
            cache.block_inputs[b_idx].copy_from_slice(&scratch.dh[..h]);

            block
                .linear1
                .forward(&cache.block_inputs[b_idx], &mut scratch.z_tmp[..h]);
            cache.block_ln1_inv_std[b_idx] = block.ln1.forward_train(
                &scratch.z_tmp[..h],
                &mut cache.block_ln1_x_hat[b_idx],
                &mut cache.block_ln1_out[b_idx],
            );
            apply_silu(&cache.block_ln1_out[b_idx], &mut cache.block_a1[b_idx]);

            block
                .linear2
                .forward(&cache.block_a1[b_idx], &mut scratch.z_tmp[..h]);
            cache.block_ln2_inv_std[b_idx] = block.ln2.forward_train(
                &scratch.z_tmp[..h],
                &mut cache.block_ln2_x_hat[b_idx],
                &mut scratch.d_tmp[..h],
            );
            for i in 0..h {
                scratch.dh[i] = cache.block_inputs[b_idx][i] + scratch.d_tmp[i];
            }
        }

        // Final head LN + SiLU
        cache.head_ln_inv_std = self.head_ln.forward_train(
            &scratch.dh[..h],
            &mut cache.head_ln_x_hat[..h],
            &mut cache.head_ln_out[..h],
        );
        apply_silu(&cache.head_ln_out[..h], &mut cache.head_act[..h]);

        cache.policy_logits.fill(f32::NEG_INFINITY);
        self.policy_head.forward(
            &cache.head_act[..h],
            &mut cache.policy_logits[..self.num_actions],
        );
        cache.value_logits.fill(0.0);
        self.value_head.forward(
            &cache.head_act[..h],
            &mut cache.value_logits[..self.num_value_heads],
        );
    }

    /// Exact analytical backward pass accumulating gradients into `grads`.
    /// Takes `d_policy_logits` and `d_value_logits` (pre-sigmoid gradients; slice length must be `>= self.num_value_heads`).
    pub fn backward(
        &self,
        cache: &ForwardCache,
        d_policy_logits: &[f32; NUM_ACTIONS],
        d_value_logits: &[f32],
        grads: &mut ResMlp,
        scratch: &mut BackwardScratch,
    ) {
        let h = self.hidden_dim;
        debug_assert!(d_value_logits.len() >= self.num_value_heads);

        // Heads -> d_head_act
        self.policy_head.backward(
            &cache.head_act[..h],
            &d_policy_logits[..self.num_actions],
            &mut scratch.dh[..h],
            &mut grads.policy_head,
        );
        self.value_head.backward(
            &cache.head_act[..h],
            &d_value_logits[..self.num_value_heads],
            &mut scratch.d_tmp[..h],
            &mut grads.value_head,
        );
        for i in 0..h {
            scratch.dh[i] += scratch.d_tmp[i];
        }

        // Head SiLU -> Head LN
        apply_silu_backward(
            &cache.head_ln_out[..h],
            &scratch.dh[..h],
            &mut scratch.d_tmp[..h],
        );
        self.head_ln.backward(
            &cache.head_ln_x_hat[..h],
            cache.head_ln_inv_std,
            &scratch.d_tmp[..h],
            &mut scratch.dh[..h],
            &mut grads.head_ln,
        );

        // Residual blocks in reverse order (`scratch.dh` holds dL / d(h_{b+1}))
        for b_idx in (0..self.blocks.len()).rev() {
            let block = &self.blocks[b_idx];
            let g_block = &mut grads.blocks[b_idx];

            // Skip branch: d(h_b) starts with d(h_{b+1})
            scratch.dh_next[..h].copy_from_slice(&scratch.dh[..h]);

            // Residual branch: LN2 -> Linear2 -> SiLU -> LN1 -> Linear1
            block.ln2.backward(
                &cache.block_ln2_x_hat[b_idx],
                cache.block_ln2_inv_std[b_idx],
                &scratch.dh[..h],
                &mut scratch.d_tmp[..h],
                &mut g_block.ln2,
            );
            block.linear2.backward(
                &cache.block_a1[b_idx],
                &scratch.d_tmp[..h],
                &mut scratch.d_tmp2[..h],
                &mut g_block.linear2,
            );
            apply_silu_backward(
                &cache.block_ln1_out[b_idx],
                &scratch.d_tmp2[..h],
                &mut scratch.d_tmp[..h],
            );
            block.ln1.backward(
                &cache.block_ln1_x_hat[b_idx],
                cache.block_ln1_inv_std[b_idx],
                &scratch.d_tmp[..h],
                &mut scratch.d_tmp2[..h],
                &mut g_block.ln1,
            );
            block.linear1.backward(
                &cache.block_inputs[b_idx],
                &scratch.d_tmp2[..h],
                &mut scratch.d_tmp[..h],
                &mut g_block.linear1,
            );

            for i in 0..h {
                scratch.dh[i] = scratch.dh_next[i] + scratch.d_tmp[i];
            }
        }

        // Stem: SiLU -> LN -> Linear
        apply_silu_backward(
            &cache.stem_ln_out[..h],
            &scratch.dh[..h],
            &mut scratch.d_tmp[..h],
        );
        self.stem_ln.backward(
            &cache.stem_x_hat[..h],
            cache.stem_inv_std,
            &scratch.d_tmp[..h],
            &mut scratch.d_tmp2[..h],
            &mut grads.stem_ln,
        );
        self.stem_linear.backward(
            &cache.x[..self.feature_dim],
            &scratch.d_tmp2[..h],
            &mut scratch.dx_in[..self.feature_dim],
            &mut grads.stem_linear,
        );
    }

    /// Iterate over all mutable parameter slices paired with a `decay_eligible` flag
    /// (true for 2D weight matrices, false for biases and LayerNorm affine params).
    pub fn visit_params_mut<F>(&mut self, mut f: F)
    where
        F: FnMut(&mut [f32], bool),
    {
        f(&mut self.stem_linear.weight, true);
        f(&mut self.stem_linear.bias, false);
        f(&mut self.stem_ln.gamma, false);
        f(&mut self.stem_ln.beta, false);
        for b in &mut self.blocks {
            f(&mut b.linear1.weight, true);
            f(&mut b.linear1.bias, false);
            f(&mut b.ln1.gamma, false);
            f(&mut b.ln1.beta, false);
            f(&mut b.linear2.weight, true);
            f(&mut b.linear2.bias, false);
            f(&mut b.ln2.gamma, false);
            f(&mut b.ln2.beta, false);
        }
        f(&mut self.head_ln.gamma, false);
        f(&mut self.head_ln.beta, false);
        f(&mut self.policy_head.weight, true);
        f(&mut self.policy_head.bias, false);
        f(&mut self.value_head.weight, true);
        f(&mut self.value_head.bias, false);
    }

    pub fn visit_params<F>(&self, mut f: F)
    where
        F: FnMut(&[f32], bool),
    {
        f(&self.stem_linear.weight, true);
        f(&self.stem_linear.bias, false);
        f(&self.stem_ln.gamma, false);
        f(&self.stem_ln.beta, false);
        for b in &self.blocks {
            f(&b.linear1.weight, true);
            f(&b.linear1.bias, false);
            f(&b.ln1.gamma, false);
            f(&b.ln1.beta, false);
            f(&b.linear2.weight, true);
            f(&b.linear2.bias, false);
            f(&b.ln2.gamma, false);
            f(&b.ln2.beta, false);
        }
        f(&self.head_ln.gamma, false);
        f(&self.head_ln.beta, false);
        f(&self.policy_head.weight, true);
        f(&self.policy_head.bias, false);
        f(&self.value_head.weight, true);
        f(&self.value_head.bias, false);
    }

    /// Serialize weights to a self-describing binary format
    /// (`EXPV v1` 56d/34a/3h, `v2` 60d/34a/3h, `v3` 62d/34a/3h, `v4` 63d/35a/3h, `v5` 64d/35a/4h)
    /// with header, action-list check, and trailing FNV-1a 64-bit checksum.
    pub fn to_bytes(&self) -> Vec<u8> {
        let version = match (self.feature_dim, self.num_actions, self.num_value_heads) {
            (FEATURE_DIM_V1, NUM_ACTIONS_LEGACY, NUM_VALUE_HEADS_LEGACY) => {
                WEIGHTS_FORMAT_VERSION_V1
            }
            (FEATURE_DIM_V2, NUM_ACTIONS_LEGACY, NUM_VALUE_HEADS_LEGACY) => {
                WEIGHTS_FORMAT_VERSION_V2
            }
            (FEATURE_DIM_V3, NUM_ACTIONS_LEGACY, NUM_VALUE_HEADS_LEGACY) => {
                WEIGHTS_FORMAT_VERSION_V3
            }
            (FEATURE_DIM_V4, NUM_ACTIONS_V4, NUM_VALUE_HEADS_LEGACY) => WEIGHTS_FORMAT_VERSION_V4,
            (FEATURE_DIM_V5, NUM_ACTIONS_V4, NUM_VALUE_HEADS_V5) => WEIGHTS_FORMAT_VERSION_V5,
            (d, a, vh) => panic!(
                "unsupported (feature_dim={d}, num_actions={a}, num_value_heads={vh}) for EXPV serialization"
            ),
        };
        let mut out = Vec::with_capacity(self.num_params() * 4 + 1024);
        out.extend_from_slice(&WEIGHTS_MAGIC);
        out.extend_from_slice(&version.to_le_bytes());
        out.extend_from_slice(&(self.feature_dim as u32).to_le_bytes());
        out.extend_from_slice(&(self.hidden_dim as u32).to_le_bytes());
        out.extend_from_slice(&(self.blocks.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.num_actions as u32).to_le_bytes());
        out.extend_from_slice(&(self.num_value_heads as u32).to_le_bytes());

        // Action list header (exact ordering check against ExpertAction::ALL[..self.num_actions])
        let action_csv = canonical_action_list_csv(self.num_actions);
        out.extend_from_slice(&(action_csv.len() as u32).to_le_bytes());
        out.extend_from_slice(action_csv.as_bytes());

        // Parameter payload
        self.visit_params(|slice, _| {
            for &v in slice {
                out.extend_from_slice(&v.to_le_bytes());
            }
        });

        let checksum = fnv1a_64(&out);
        out.extend_from_slice(&checksum.to_le_bytes());
        out
    }

    /// Deserialize weights from bytes with strict header, action-list, and checksum validation.
    /// Supports `EXPV v1` (56d/34a), `v2` (60d/34a), `v3` (62d/34a), and `v4` (63d/35a).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 40 {
            return Err("checkpoint truncated: shorter than header + checksum".to_string());
        }
        let payload = &bytes[..bytes.len() - 8];
        let expected_crc = u64::from_le_bytes(
            bytes[bytes.len() - 8..]
                .try_into()
                .map_err(|_| "checksum slice error".to_string())?,
        );
        let actual_crc = fnv1a_64(payload);
        if expected_crc != actual_crc {
            return Err(format!(
                "checkpoint checksum mismatch: expected {expected_crc:#x}, got {actual_crc:#x}"
            ));
        }

        let mut cur = 0usize;
        let read_u32 = |pos: &mut usize| -> Result<u32, String> {
            if *pos + 4 > payload.len() {
                return Err("unexpected EOF while reading u32".to_string());
            }
            let v = u32::from_le_bytes(payload[*pos..*pos + 4].try_into().unwrap());
            *pos += 4;
            Ok(v)
        };

        if payload[0..4] != WEIGHTS_MAGIC {
            return Err("invalid checkpoint magic bytes (expected EXPV)".to_string());
        }
        cur += 4;
        let version = read_u32(&mut cur)?;
        let feature_dim = read_u32(&mut cur)? as usize;
        let hidden_dim = read_u32(&mut cur)? as usize;
        let num_blocks = read_u32(&mut cur)? as usize;
        let num_actions = read_u32(&mut cur)? as usize;
        let num_value_heads = read_u32(&mut cur)? as usize;

        match (version, feature_dim, num_actions, num_value_heads) {
            (
                WEIGHTS_FORMAT_VERSION_V1,
                FEATURE_DIM_V1,
                NUM_ACTIONS_LEGACY,
                NUM_VALUE_HEADS_LEGACY,
            )
            | (
                WEIGHTS_FORMAT_VERSION_V2,
                FEATURE_DIM_V2,
                NUM_ACTIONS_LEGACY,
                NUM_VALUE_HEADS_LEGACY,
            )
            | (
                WEIGHTS_FORMAT_VERSION_V3,
                FEATURE_DIM_V3,
                NUM_ACTIONS_LEGACY,
                NUM_VALUE_HEADS_LEGACY,
            )
            | (WEIGHTS_FORMAT_VERSION_V4, FEATURE_DIM_V4, NUM_ACTIONS_V4, NUM_VALUE_HEADS_LEGACY)
            | (WEIGHTS_FORMAT_VERSION_V5, FEATURE_DIM_V5, NUM_ACTIONS_V4, NUM_VALUE_HEADS_V5) => {}
            _ => {
                return Err(format!(
                    "unsupported checkpoint (version={version}, feature_dim={feature_dim}, num_actions={num_actions}, num_value_heads={num_value_heads}); expected (v1,56,34,3), (v2,60,34,3), (v3,62,34,3), (v4,63,35,3), or (v5,64,35,4)"
                ));
            }
        }
        if hidden_dim == 0 || hidden_dim > MAX_STACK_HIDDEN {
            return Err(format!(
                "unsupported hidden_dim {hidden_dim} (max {MAX_STACK_HIDDEN})"
            ));
        }

        let csv_len = read_u32(&mut cur)? as usize;
        if cur + csv_len > payload.len() {
            return Err("unexpected EOF while reading action list header".to_string());
        }
        let file_csv = std::str::from_utf8(&payload[cur..cur + csv_len])
            .map_err(|e| format!("invalid UTF-8 in action list header: {e}"))?;
        cur += csv_len;
        let expected_csv = canonical_action_list_csv(num_actions);
        if file_csv != expected_csv {
            return Err(
                "action list mismatch between checkpoint and ExpertAction::ALL".to_string(),
            );
        }

        let mut model = Self {
            feature_dim,
            num_actions,
            num_value_heads,
            hidden_dim,
            stem_linear: LinearLayer::zeros(feature_dim, hidden_dim),
            stem_ln: LayerNorm::zeros(hidden_dim),
            blocks: (0..num_blocks)
                .map(|_| ResBlock::zeros(hidden_dim))
                .collect(),
            head_ln: LayerNorm::zeros(hidden_dim),
            policy_head: LinearLayer::zeros(hidden_dim, num_actions),
            value_head: LinearLayer::zeros(hidden_dim, num_value_heads),
        };

        let expected_payload_bytes = model.num_params() * 4;
        if payload.len() - cur != expected_payload_bytes {
            return Err(format!(
                "parameter byte count mismatch: got {}, expected {expected_payload_bytes}",
                payload.len() - cur
            ));
        }

        model.visit_params_mut(|slice, _| {
            for v in slice.iter_mut() {
                *v = f32::from_le_bytes(payload[cur..cur + 4].try_into().unwrap());
                cur += 4;
            }
        });

        Ok(model)
    }

    pub fn save_to_file(&self, path: &Path) -> io::Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let bytes = self.to_bytes();
        // Atomic write via temporary sibling file
        let tmp = path.with_extension("bin.tmp");
        fs::write(&tmp, &bytes)?;
        fs::rename(&tmp, path)?;
        Ok(())
    }

    pub fn load_from_file(path: &Path) -> Result<Self, String> {
        let bytes =
            fs::read(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        Self::from_bytes(&bytes)
    }
}

impl ResMlp {
    /// Parse and strictly validate an `EXPV` binary buffer, returning its verified header,
    /// parameter count, exact byte size, and trailing FNV-1a 64-bit checksum.
    pub fn inspect_bytes(bytes: &[u8]) -> Result<ExpvMetadata, String> {
        let model = Self::from_bytes(bytes)?;
        let mut non_finite = 0usize;
        model.visit_params(|slice, _| {
            for &v in slice {
                if !v.is_finite() {
                    non_finite += 1;
                }
            }
        });
        if non_finite > 0 {
            return Err(format!(
                "checkpoint contains {non_finite} non-finite f32 parameters"
            ));
        }
        let abi_version = u32::from_le_bytes(
            bytes[4..8]
                .try_into()
                .map_err(|_| "header version slice error".to_string())?,
        );
        let fnv1a_64 = u64::from_le_bytes(
            bytes[bytes.len() - 8..]
                .try_into()
                .map_err(|_| "checksum slice error".to_string())?,
        );
        Ok(ExpvMetadata {
            abi_version,
            feature_dim: model.feature_dim,
            hidden_dim: model.hidden_dim,
            num_res_blocks: model.blocks.len(),
            num_actions: model.num_actions,
            num_value_heads: model.num_value_heads,
            param_count: model.num_params(),
            size_bytes: bytes.len() as u64,
            fnv1a_64,
        })
    }

    pub fn inspect_file(path: &Path) -> Result<ExpvMetadata, String> {
        let bytes =
            fs::read(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        Self::inspect_bytes(&bytes)
    }
}

/// Decoupled AdamW optimizer with global gradient L2 norm clipping.
#[derive(Debug, Clone)]
pub struct AdamW {
    pub m: Vec<f32>,
    pub v: Vec<f32>,
    pub step: u64,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    pub max_grad_norm: f32,
}

impl AdamW {
    pub fn new(num_params: usize, weight_decay: f32, max_grad_norm: f32) -> Self {
        Self {
            m: vec![0.0; num_params],
            v: vec![0.0; num_params],
            step: 0,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay,
            max_grad_norm,
        }
    }

    /// Apply one AdamW update step using gradients accumulated in `grads` divided by `grad_scale`.
    /// Returns the pre-clipping global gradient L2 norm.
    pub fn step(&mut self, model: &mut ResMlp, grads: &ResMlp, lr: f32, grad_scale: f32) -> f32 {
        self.step_with_scales(model, grads, lr, grad_scale, None)
    }

    /// Apply one AdamW update step with optional per-parameter LR multipliers (e.g. for fast
    /// warm-start adaptation of newly added input columns / action rows while keeping the
    /// pretrained trunk at a gentle learning rate).
    pub fn step_with_scales(
        &mut self,
        model: &mut ResMlp,
        grads: &ResMlp,
        lr: f32,
        grad_scale: f32,
        param_lr_scales: Option<&[f32]>,
    ) -> f32 {
        self.step += 1;
        let inv_scale = 1.0 / grad_scale.max(1e-8);

        // 1. Compute global L2 norm over active (unfrozen) parameters without heap allocation
        let mut norm_sq = 0.0f64;
        let mut norm_off = 0usize;
        grads.visit_params(|g_slice, _| {
            if let Some(scales) = param_lr_scales {
                for &g in g_slice {
                    if scales[norm_off] != 0.0 {
                        let gs = f64::from(g * inv_scale);
                        norm_sq += gs * gs;
                    }
                    norm_off += 1;
                }
            } else {
                for &g in g_slice {
                    let gs = f64::from(g * inv_scale);
                    norm_sq += gs * gs;
                }
                norm_off += g_slice.len();
            }
        });
        let grad_norm = norm_sq.sqrt() as f32;
        let clip_coef = if self.max_grad_norm > 0.0 && grad_norm > self.max_grad_norm {
            self.max_grad_norm / (grad_norm + 1e-8)
        } else {
            1.0
        };
        let eff_scale = inv_scale * clip_coef;

        let bias_corr1 = 1.0 - self.beta1.powi(self.step.min(i32::MAX as u64) as i32);
        let bias_corr2 = 1.0 - self.beta2.powi(self.step.min(i32::MAX as u64) as i32);
        let base_step_size = lr / bias_corr1;
        let inv_sqrt_bc2 = bias_corr2.sqrt().recip();

        let mut offset = 0usize;
        let b1 = self.beta1;
        let b2 = self.beta2;
        let eps = self.eps;
        let wd = self.weight_decay;

        let mut update_slice = |p_slice: &mut [f32], g_slice: &[f32], decay_eligible: bool| {
            let decay_active = decay_eligible && wd > 0.0;
            for (p, &raw_g) in p_slice.iter_mut().zip(g_slice.iter()) {
                let lr_mult = param_lr_scales.map(|s| s[offset]).unwrap_or(1.0);
                if lr_mult == 0.0 {
                    offset += 1;
                    continue;
                }
                let g = raw_g * eff_scale;
                let m = b1 * self.m[offset] + (1.0 - b1) * g;
                let v = b2 * self.v[offset] + (1.0 - b2) * g * g;
                self.m[offset] = m;
                self.v[offset] = v;
                if decay_active {
                    *p *= 1.0 - (lr * lr_mult) * wd;
                }
                let denom = v.sqrt() * inv_sqrt_bc2 + eps;
                *p -= (base_step_size * lr_mult) * (m / denom);
                offset += 1;
            }
        };

        update_slice(
            &mut model.stem_linear.weight,
            &grads.stem_linear.weight,
            true,
        );
        update_slice(&mut model.stem_linear.bias, &grads.stem_linear.bias, false);
        update_slice(&mut model.stem_ln.gamma, &grads.stem_ln.gamma, false);
        update_slice(&mut model.stem_ln.beta, &grads.stem_ln.beta, false);
        for (mb, gb) in model.blocks.iter_mut().zip(grads.blocks.iter()) {
            update_slice(&mut mb.linear1.weight, &gb.linear1.weight, true);
            update_slice(&mut mb.linear1.bias, &gb.linear1.bias, false);
            update_slice(&mut mb.ln1.gamma, &gb.ln1.gamma, false);
            update_slice(&mut mb.ln1.beta, &gb.ln1.beta, false);
            update_slice(&mut mb.linear2.weight, &gb.linear2.weight, true);
            update_slice(&mut mb.linear2.bias, &gb.linear2.bias, false);
            update_slice(&mut mb.ln2.gamma, &gb.ln2.gamma, false);
            update_slice(&mut mb.ln2.beta, &gb.ln2.beta, false);
        }
        update_slice(&mut model.head_ln.gamma, &grads.head_ln.gamma, false);
        update_slice(&mut model.head_ln.beta, &grads.head_ln.beta, false);
        update_slice(
            &mut model.policy_head.weight,
            &grads.policy_head.weight,
            true,
        );
        update_slice(&mut model.policy_head.bias, &grads.policy_head.bias, false);
        update_slice(&mut model.value_head.weight, &grads.value_head.weight, true);
        update_slice(&mut model.value_head.bias, &grads.value_head.bias, false);

        grad_norm
    }
}

/// `PolicyValueEvaluator` backed by `ResMlp`.
/// Can be dropped directly into `craft_solver::expert::ExpertOnlineSolver::new(Arc::new(mlp), cfg)`
/// or into our pure neural Chance-Node PUCT searcher.
#[derive(Debug, Clone)]
pub struct MlpPolicyValue {
    pub model: ResMlp,
}

impl MlpPolicyValue {
    pub fn new(model: ResMlp) -> Self {
        Self { model }
    }

    pub fn load_from_file(path: &Path) -> Result<Self, String> {
        Ok(Self {
            model: ResMlp::load_from_file(path)?,
        })
    }

    /// Fast raw evaluation returning `(masked_probs, [value, p_complete, p_full_quality])`.
    #[inline]
    pub fn evaluate_raw(
        &self,
        features: &[f32],
        mask: &[bool; NUM_ACTIONS],
    ) -> ([f32; NUM_ACTIONS], [f32; NUM_VALUE_HEADS]) {
        let (logits, values) = self.model.forward_infer(features);
        let (probs, _) = masked_log_softmax(&logits, mask);
        (probs, values)
    }

    /// Deterministic argmax action selection (zero search, `< 20 us`).
    #[inline]
    pub fn select_argmax(
        &self,
        state: &ExpertState,
        spec: &ExpertRecipeSpec,
    ) -> Option<(ExpertAction, f32)> {
        let weights = UtilityWeights::default_for_spec(spec);
        let tiers = if spec.max_quality == 0 {
            [0, 0, 0]
        } else {
            let qt = effective_target_quality(spec);
            [qt, qt, qt]
        };
        self.select_argmax_universal(state, spec, tiers, weights)
    }

    /// Deterministic argmax action selection with explicit 3-tier quality thresholds.
    #[inline]
    pub fn select_argmax_with_tiers(
        &self,
        state: &ExpertState,
        spec: &ExpertRecipeSpec,
        quality_tiers: [u32; 3],
    ) -> Option<(ExpertAction, f32)> {
        let legal = crate::sim::ExpertSim::legal_actions(state, spec);
        if legal.is_empty() {
            return None;
        }
        let features = encode_features_with_tiers(state, spec, quality_tiers);
        let (logits, values) = self.model.forward_infer(&features);

        let mut best_act = legal[0];
        let mut best_logit = f32::NEG_INFINITY;
        for &act in &legal {
            let l = logits[action_index(act)];
            if l > best_logit {
                best_logit = l;
                best_act = act;
            }
        }
        Some((best_act, values[0]))
    }

    /// Deterministic argmax action selection with explicit `(quality_tiers, utility_weights)`.
    /// Works identically for `EXPV v1..v5` checkpoints (using default `step_cost_u = 0.5` for `EXPV v5`).
    #[inline]
    pub fn select_argmax_universal(
        &self,
        state: &ExpertState,
        spec: &ExpertRecipeSpec,
        quality_tiers: [u32; 3],
        weights: UtilityWeights,
    ) -> Option<(ExpertAction, f32)> {
        self.select_argmax_v5(state, spec, quality_tiers, weights, DEFAULT_STEP_COST_U)
            .map(|(act, vals)| (act, vals[0]))
    }

    /// Deterministic argmax action selection with explicit `(quality_tiers, utility_weights, step_cost_u)`,
    /// returning `(best_action, [U_raw, P_comp, P_full, E_steps_norm])`.
    #[inline]
    pub fn select_argmax_v5(
        &self,
        state: &ExpertState,
        spec: &ExpertRecipeSpec,
        quality_tiers: [u32; 3],
        weights: UtilityWeights,
        step_cost_u: f32,
    ) -> Option<(ExpertAction, [f32; NUM_VALUE_HEADS])> {
        let legal = crate::sim::ExpertSim::legal_actions(state, spec);
        if legal.is_empty() {
            return None;
        }
        let features = encode_features_v5(state, spec, quality_tiers, weights, step_cost_u);
        let (logits, values) = self.model.forward_infer(&features);

        let mut best_act = legal[0];
        let mut best_logit = f32::NEG_INFINITY;
        for &act in &legal {
            let l = logits[action_index(act)];
            if l > best_logit {
                best_logit = l;
                best_act = act;
            }
        }
        Some((best_act, values))
    }
}

impl PolicyValueEvaluator for MlpPolicyValue {
    fn evaluate(
        &self,
        state: &ExpertState,
        spec: &ExpertRecipeSpec,
        legal_actions: &[ExpertAction],
    ) -> PolicyValue {
        if legal_actions.is_empty() {
            return PolicyValue {
                value: 0.0,
                priors: Vec::new(),
            };
        }
        let features = encode_features(state, spec);
        let mask = mask_from_slice(legal_actions);
        let (probs, values) = self.evaluate_raw(&features, &mask);
        let priors = legal_actions
            .iter()
            .map(|&act| (act, probs[action_index(act)]))
            .collect();
        PolicyValue {
            value: values[0].clamp(0.0, 1.0),
            priors,
        }
    }
}
