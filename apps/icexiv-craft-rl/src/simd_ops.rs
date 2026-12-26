#![forbid(unsafe_code)]

//! Training SIMD backward kernels and `faer` batch GEMM operators.
//!
//! Pure inference SIMD operators are re-exported directly from [`craft_rl::simd_ops`].

use faer::linalg::matmul::matmul as faer_matmul;
use faer::mat::{MatMut, MatRef};
use faer::{Accum, Par};
use wide::f32x16;

pub use craft_rl::simd_ops::{
    add_assign_slice_simd, add_slices_simd, apply_silu_simd, layer_norm_add_infer_simd,
    layer_norm_forward_infer_simd, layer_norm_silu_infer_simd, linear_forward_vec,
    linear_forward_vec_aligned, sigmoid_scalar,
};
use craft_rl::simd_ops::{layer_norm_stats_simd, sigmoid_f32x16};

/// Vectorized SiLU backward: `dx = dy * s * (1 + x * (1 - s))`.
#[inline]
pub fn apply_silu_backward_simd(pre_act: &[f32], dy: &[f32], dx: &mut [f32]) {
    debug_assert_eq!(pre_act.len(), dy.len());
    debug_assert_eq!(pre_act.len(), dx.len());
    let n = pre_act.len();
    let full_16 = (n / 16) * 16;
    let one = f32x16::ONE;
    let mut i = 0usize;
    while i < full_16 {
        let x = f32x16::from_array(pre_act[i..i + 16].try_into().unwrap());
        let g = f32x16::from_array(dy[i..i + 16].try_into().unwrap());
        let s = sigmoid_f32x16(x);
        let grad = g * (s * (one + x * (one - s)));
        dx[i..i + 16].copy_from_slice(&grad.to_array());
        i += 16;
    }
    while i < n {
        let x = pre_act[i];
        let s = sigmoid_scalar(x);
        dx[i] = dy[i] * (s * (1.0 + x * (1.0 - s)));
        i += 1;
    }
}

/// Vectorized LayerNorm forward for training (saves `x_hat` and returns `inv_std`).
#[inline]
pub fn layer_norm_forward_train_simd(
    input: &[f32],
    gamma: &[f32],
    beta: &[f32],
    x_hat_out: &mut [f32],
    output: &mut [f32],
) -> f32 {
    let n = input.len();
    let (mean, inv_std) = layer_norm_stats_simd(input);
    let mean_v = f32x16::splat(mean);
    let inv_v = f32x16::splat(inv_std);
    let full_16 = (n / 16) * 16;
    let mut i = 0usize;
    while i < full_16 {
        let x = f32x16::from_array(input[i..i + 16].try_into().unwrap());
        let g = f32x16::from_array(gamma[i..i + 16].try_into().unwrap());
        let b = f32x16::from_array(beta[i..i + 16].try_into().unwrap());
        let xh = (x - mean_v) * inv_v;
        let y = g.mul_add(xh, b);
        x_hat_out[i..i + 16].copy_from_slice(&xh.to_array());
        output[i..i + 16].copy_from_slice(&y.to_array());
        i += 16;
    }
    while i < n {
        let xh = (input[i] - mean) * inv_std;
        x_hat_out[i] = xh;
        output[i] = gamma[i] * xh + beta[i];
        i += 1;
    }
    inv_std
}

/// Vectorized LayerNorm backward for a single row, accumulating into `grad_gamma` and `grad_beta`.
#[inline]
pub fn layer_norm_backward_simd(
    gamma: &[f32],
    x_hat: &[f32],
    inv_std: f32,
    dy: &[f32],
    dx: &mut [f32],
    grad_gamma: &mut [f32],
    grad_beta: &mut [f32],
) {
    let n = gamma.len();
    let inv_n = 1.0 / n as f32;
    let full_16 = (n / 16) * 16;

    let mut m1_v = f32x16::ZERO;
    let mut m2_v = f32x16::ZERO;
    let mut i = 0usize;
    while i < full_16 {
        let g_v = f32x16::from_array(gamma[i..i + 16].try_into().unwrap());
        let xh_v = f32x16::from_array(x_hat[i..i + 16].try_into().unwrap());
        let dy_v = f32x16::from_array(dy[i..i + 16].try_into().unwrap());

        let gg_v = f32x16::from_array(grad_gamma[i..i + 16].try_into().unwrap());
        let gb_v = f32x16::from_array(grad_beta[i..i + 16].try_into().unwrap());
        grad_gamma[i..i + 16].copy_from_slice(&dy_v.mul_add(xh_v, gg_v).to_array());
        grad_beta[i..i + 16].copy_from_slice(&(gb_v + dy_v).to_array());

        let dxh = dy_v * g_v;
        dx[i..i + 16].copy_from_slice(&dxh.to_array());
        m1_v += dxh;
        m2_v = dxh.mul_add(xh_v, m2_v);
        i += 16;
    }
    let mut m1 = m1_v.reduce_add();
    let mut m2 = m2_v.reduce_add();
    while i < n {
        grad_gamma[i] += dy[i] * x_hat[i];
        grad_beta[i] += dy[i];
        let dxh = dy[i] * gamma[i];
        dx[i] = dxh;
        m1 += dxh;
        m2 += dxh * x_hat[i];
        i += 1;
    }
    m1 *= inv_n;
    m2 *= inv_n;

    let m1_s = f32x16::splat(m1);
    let m2_s = f32x16::splat(m2);
    let inv_s = f32x16::splat(inv_std);
    i = 0;
    while i < full_16 {
        let dxh = f32x16::from_array(dx[i..i + 16].try_into().unwrap());
        let xh_v = f32x16::from_array(x_hat[i..i + 16].try_into().unwrap());
        let out = inv_s * (dxh - m1_s - xh_v * m2_s);
        dx[i..i + 16].copy_from_slice(&out.to_array());
        i += 16;
    }
    while i < n {
        dx[i] = inv_std * (dx[i] - m1 - x_hat[i] * m2);
        i += 1;
    }
}

/// Add row-wise bias `b[0..cols]` to every row of `y[0..rows * cols]` using SIMD.
#[inline]
pub fn add_bias_rows_simd(y: &mut [f32], bias: &[f32], rows: usize, cols: usize) {
    let full_16 = (cols / 16) * 16;
    for r in 0..rows {
        let row = &mut y[r * cols..(r + 1) * cols];
        let mut c = 0usize;
        while c < full_16 {
            let rv = f32x16::from_array(row[c..c + 16].try_into().unwrap());
            let bv = f32x16::from_array(bias[c..c + 16].try_into().unwrap());
            row[c..c + 16].copy_from_slice(&(rv + bv).to_array());
            c += 16;
        }
        while c < cols {
            row[c] += bias[c];
            c += 1;
        }
    }
}

/// Accumulate column sums of `dy[rows, cols]` into `grad_bias[0..cols]` using SIMD.
#[inline]
pub fn accum_bias_grad_simd(dy: &[f32], grad_bias: &mut [f32], rows: usize, cols: usize) {
    let full_16 = (cols / 16) * 16;
    for r in 0..rows {
        let row = &dy[r * cols..(r + 1) * cols];
        let mut c = 0usize;
        while c < full_16 {
            let gb = f32x16::from_array(grad_bias[c..c + 16].try_into().unwrap());
            let gv = f32x16::from_array(row[c..c + 16].try_into().unwrap());
            grad_bias[c..c + 16].copy_from_slice(&(gb + gv).to_array());
            c += 16;
        }
        while c < cols {
            grad_bias[c] += row[c];
            c += 1;
        }
    }
}

// =============================================================================
// Safe Single-Threaded GEMM via `faer` (`Par::Seq` — zero nested threading)
// =============================================================================

/// Batch Linear Forward via `faer` (`Par::Seq`):
/// `Y[B, O] = X[B, I] @ W[O, I]^T + bias[O]`.
#[inline]
pub fn gemm_linear_forward(
    x: &[f32],
    w: &[f32],
    bias: &[f32],
    y: &mut [f32],
    batch: usize,
    in_dim: usize,
    out_dim: usize,
) {
    let x_mat = MatRef::from_row_major_slice(x, batch, in_dim);
    let w_mat = MatRef::from_row_major_slice(w, out_dim, in_dim);
    let y_mat = MatMut::from_row_major_slice_mut(y, batch, out_dim);
    faer_matmul(
        y_mat,
        Accum::Replace,
        x_mat,
        w_mat.transpose(),
        1.0f32,
        Par::Seq,
    );
    add_bias_rows_simd(y, bias, batch, out_dim);
}

/// Batch Linear Backward Input Gradient via `faer` (`Par::Seq`):
/// `dX[B, I] = (accum ? dX + : ) dY[B, O] @ W[O, I]`.
#[inline]
pub fn gemm_linear_backward_dx(
    dy: &[f32],
    w: &[f32],
    dx: &mut [f32],
    batch: usize,
    in_dim: usize,
    out_dim: usize,
    accum: bool,
) {
    let dy_mat = MatRef::from_row_major_slice(dy, batch, out_dim);
    let w_mat = MatRef::from_row_major_slice(w, out_dim, in_dim);
    let dx_mat = MatMut::from_row_major_slice_mut(dx, batch, in_dim);
    let acc = if accum { Accum::Add } else { Accum::Replace };
    faer_matmul(dx_mat, acc, dy_mat, w_mat, 1.0f32, Par::Seq);
}

/// Batch Linear Backward Weight + Bias Gradient via `faer` (`Par::Seq`):
/// `dW[O, I] += dY[B, O]^T @ X[B, I]`, `db[O] += sum_b dY[b, O]`.
#[inline]
pub fn gemm_linear_backward_dw(
    dy: &[f32],
    x: &[f32],
    grad_w: &mut [f32],
    grad_b: &mut [f32],
    batch: usize,
    in_dim: usize,
    out_dim: usize,
) {
    let dy_mat = MatRef::from_row_major_slice(dy, batch, out_dim);
    let x_mat = MatRef::from_row_major_slice(x, batch, in_dim);
    let gw_mat = MatMut::from_row_major_slice_mut(grad_w, out_dim, in_dim);
    faer_matmul(
        gw_mat,
        Accum::Add,
        dy_mat.transpose(),
        x_mat,
        1.0f32,
        Par::Seq,
    );
    accum_bias_grad_simd(dy, grad_b, batch, out_dim);
}
