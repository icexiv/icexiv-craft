#![forbid(unsafe_code)]

use wide::f32x16;

const LAYER_NORM_EPS: f32 = 1e-5;

/// 纯安全可移植 SIMD 矩阵向量乘加（输入维度与权重行宽均已按 16 宽对齐零填充）：
/// `output[o] = bias[o] + dot(weight[o], input)`，其中 `weight` 为行主序 `[out_dim][padded_in_dim]`。
///
/// 采用 8 行 × `f32x16` 寄存器分块：每次加载输入向量复用 8 行权重，8 条独立 FMA 累加链满载
/// AVX-512（及 AVX2 / SSE2 降级）双 FMA 流水线，零堆分配、零 `unsafe`、内层循环零尾部判断。
#[inline]
pub fn linear_forward_vec_aligned(
    weight: &[f32],
    bias: &[f32],
    input: &[f32],
    output: &mut [f32],
    padded_in_dim: usize,
    out_dim: usize,
) {
    debug_assert_eq!(padded_in_dim % 16, 0);
    debug_assert_eq!(weight.len(), out_dim * padded_in_dim);
    debug_assert_eq!(bias.len(), out_dim);
    debug_assert_eq!(input.len(), padded_in_dim);
    debug_assert_eq!(output.len(), out_dim);

    let mut o = 0usize;

    // 8 行分块主循环（复用输入寄存器 8×，8 条独立 FMA 链）
    while o + 8 <= out_dim {
        let r0 = &weight[o * padded_in_dim..(o + 1) * padded_in_dim];
        let r1 = &weight[(o + 1) * padded_in_dim..(o + 2) * padded_in_dim];
        let r2 = &weight[(o + 2) * padded_in_dim..(o + 3) * padded_in_dim];
        let r3 = &weight[(o + 3) * padded_in_dim..(o + 4) * padded_in_dim];
        let r4 = &weight[(o + 4) * padded_in_dim..(o + 5) * padded_in_dim];
        let r5 = &weight[(o + 5) * padded_in_dim..(o + 6) * padded_in_dim];
        let r6 = &weight[(o + 6) * padded_in_dim..(o + 7) * padded_in_dim];
        let r7 = &weight[(o + 7) * padded_in_dim..(o + 8) * padded_in_dim];

        let mut a0 = f32x16::ZERO;
        let mut a1 = f32x16::ZERO;
        let mut a2 = f32x16::ZERO;
        let mut a3 = f32x16::ZERO;
        let mut a4 = f32x16::ZERO;
        let mut a5 = f32x16::ZERO;
        let mut a6 = f32x16::ZERO;
        let mut a7 = f32x16::ZERO;

        let mut k = 0usize;
        while k < padded_in_dim {
            let x = f32x16::from_array(input[k..k + 16].try_into().unwrap());
            a0 = f32x16::from_array(r0[k..k + 16].try_into().unwrap()).mul_add(x, a0);
            a1 = f32x16::from_array(r1[k..k + 16].try_into().unwrap()).mul_add(x, a1);
            a2 = f32x16::from_array(r2[k..k + 16].try_into().unwrap()).mul_add(x, a2);
            a3 = f32x16::from_array(r3[k..k + 16].try_into().unwrap()).mul_add(x, a3);
            a4 = f32x16::from_array(r4[k..k + 16].try_into().unwrap()).mul_add(x, a4);
            a5 = f32x16::from_array(r5[k..k + 16].try_into().unwrap()).mul_add(x, a5);
            a6 = f32x16::from_array(r6[k..k + 16].try_into().unwrap()).mul_add(x, a6);
            a7 = f32x16::from_array(r7[k..k + 16].try_into().unwrap()).mul_add(x, a7);
            k += 16;
        }

        output[o] = bias[o] + a0.reduce_add();
        output[o + 1] = bias[o + 1] + a1.reduce_add();
        output[o + 2] = bias[o + 2] + a2.reduce_add();
        output[o + 3] = bias[o + 3] + a3.reduce_add();
        output[o + 4] = bias[o + 4] + a4.reduce_add();
        output[o + 5] = bias[o + 5] + a5.reduce_add();
        output[o + 6] = bias[o + 6] + a6.reduce_add();
        output[o + 7] = bias[o + 7] + a7.reduce_add();
        o += 8;
    }

    // 4 行尾块（如 value_head 的 4 价值头）
    while o + 4 <= out_dim {
        let r0 = &weight[o * padded_in_dim..(o + 1) * padded_in_dim];
        let r1 = &weight[(o + 1) * padded_in_dim..(o + 2) * padded_in_dim];
        let r2 = &weight[(o + 2) * padded_in_dim..(o + 3) * padded_in_dim];
        let r3 = &weight[(o + 3) * padded_in_dim..(o + 4) * padded_in_dim];

        let mut a0 = f32x16::ZERO;
        let mut a1 = f32x16::ZERO;
        let mut a2 = f32x16::ZERO;
        let mut a3 = f32x16::ZERO;

        let mut k = 0usize;
        while k < padded_in_dim {
            let x = f32x16::from_array(input[k..k + 16].try_into().unwrap());
            a0 = f32x16::from_array(r0[k..k + 16].try_into().unwrap()).mul_add(x, a0);
            a1 = f32x16::from_array(r1[k..k + 16].try_into().unwrap()).mul_add(x, a1);
            a2 = f32x16::from_array(r2[k..k + 16].try_into().unwrap()).mul_add(x, a2);
            a3 = f32x16::from_array(r3[k..k + 16].try_into().unwrap()).mul_add(x, a3);
            k += 16;
        }

        output[o] = bias[o] + a0.reduce_add();
        output[o + 1] = bias[o + 1] + a1.reduce_add();
        output[o + 2] = bias[o + 2] + a2.reduce_add();
        output[o + 3] = bias[o + 3] + a3.reduce_add();
        o += 4;
    }

    // 剩余 1..3 行（如 policy_head 35 = 4*8 + 3 或 34 = 4*8 + 2 或 3 价值头）
    while o < out_dim {
        let r0 = &weight[o * padded_in_dim..(o + 1) * padded_in_dim];
        let mut a0 = f32x16::ZERO;
        let mut a1 = f32x16::ZERO;
        let mut k = 0usize;
        while k + 32 <= padded_in_dim {
            let x0 = f32x16::from_array(input[k..k + 16].try_into().unwrap());
            let x1 = f32x16::from_array(input[k + 16..k + 32].try_into().unwrap());
            a0 = f32x16::from_array(r0[k..k + 16].try_into().unwrap()).mul_add(x0, a0);
            a1 = f32x16::from_array(r0[k + 16..k + 32].try_into().unwrap()).mul_add(x1, a1);
            k += 32;
        }
        while k < padded_in_dim {
            let x0 = f32x16::from_array(input[k..k + 16].try_into().unwrap());
            a0 = f32x16::from_array(r0[k..k + 16].try_into().unwrap()).mul_add(x0, a0);
            k += 16;
        }
        output[o] = bias[o] + (a0 + a1).reduce_add();
        o += 1;
    }
}

/// 通用安全 SIMD 矩阵向量乘加（支持任意未对齐输入维数，含零填充 16 宽尾部 FMA）。
#[inline]
pub fn linear_forward_vec(
    weight: &[f32],
    bias: &[f32],
    input: &[f32],
    output: &mut [f32],
    in_dim: usize,
    out_dim: usize,
) {
    debug_assert_eq!(weight.len(), out_dim * in_dim);
    debug_assert_eq!(bias.len(), out_dim);
    debug_assert_eq!(input.len(), in_dim);
    debug_assert_eq!(output.len(), out_dim);

    let full_16 = (in_dim / 16) * 16;
    let rem = in_dim - full_16;
    let x_tail = if rem > 0 {
        let mut xt = [0.0f32; 16];
        xt[..rem].copy_from_slice(&input[full_16..in_dim]);
        f32x16::from_array(xt)
    } else {
        f32x16::ZERO
    };

    #[inline(always)]
    fn load_tail_16(row: &[f32], full_16: usize, rem: usize) -> f32x16 {
        let mut wt = [0.0f32; 16];
        wt[..rem].copy_from_slice(&row[full_16..full_16 + rem]);
        f32x16::from_array(wt)
    }

    let mut o = 0usize;
    while o + 8 <= out_dim {
        let r0 = &weight[o * in_dim..(o + 1) * in_dim];
        let r1 = &weight[(o + 1) * in_dim..(o + 2) * in_dim];
        let r2 = &weight[(o + 2) * in_dim..(o + 3) * in_dim];
        let r3 = &weight[(o + 3) * in_dim..(o + 4) * in_dim];
        let r4 = &weight[(o + 4) * in_dim..(o + 5) * in_dim];
        let r5 = &weight[(o + 5) * in_dim..(o + 6) * in_dim];
        let r6 = &weight[(o + 6) * in_dim..(o + 7) * in_dim];
        let r7 = &weight[(o + 7) * in_dim..(o + 8) * in_dim];

        let mut a0 = f32x16::ZERO;
        let mut a1 = f32x16::ZERO;
        let mut a2 = f32x16::ZERO;
        let mut a3 = f32x16::ZERO;
        let mut a4 = f32x16::ZERO;
        let mut a5 = f32x16::ZERO;
        let mut a6 = f32x16::ZERO;
        let mut a7 = f32x16::ZERO;

        let mut k = 0usize;
        while k < full_16 {
            let x = f32x16::from_array(input[k..k + 16].try_into().unwrap());
            a0 = f32x16::from_array(r0[k..k + 16].try_into().unwrap()).mul_add(x, a0);
            a1 = f32x16::from_array(r1[k..k + 16].try_into().unwrap()).mul_add(x, a1);
            a2 = f32x16::from_array(r2[k..k + 16].try_into().unwrap()).mul_add(x, a2);
            a3 = f32x16::from_array(r3[k..k + 16].try_into().unwrap()).mul_add(x, a3);
            a4 = f32x16::from_array(r4[k..k + 16].try_into().unwrap()).mul_add(x, a4);
            a5 = f32x16::from_array(r5[k..k + 16].try_into().unwrap()).mul_add(x, a5);
            a6 = f32x16::from_array(r6[k..k + 16].try_into().unwrap()).mul_add(x, a6);
            a7 = f32x16::from_array(r7[k..k + 16].try_into().unwrap()).mul_add(x, a7);
            k += 16;
        }
        if rem > 0 {
            a0 = load_tail_16(r0, full_16, rem).mul_add(x_tail, a0);
            a1 = load_tail_16(r1, full_16, rem).mul_add(x_tail, a1);
            a2 = load_tail_16(r2, full_16, rem).mul_add(x_tail, a2);
            a3 = load_tail_16(r3, full_16, rem).mul_add(x_tail, a3);
            a4 = load_tail_16(r4, full_16, rem).mul_add(x_tail, a4);
            a5 = load_tail_16(r5, full_16, rem).mul_add(x_tail, a5);
            a6 = load_tail_16(r6, full_16, rem).mul_add(x_tail, a6);
            a7 = load_tail_16(r7, full_16, rem).mul_add(x_tail, a7);
        }

        output[o] = bias[o] + a0.reduce_add();
        output[o + 1] = bias[o + 1] + a1.reduce_add();
        output[o + 2] = bias[o + 2] + a2.reduce_add();
        output[o + 3] = bias[o + 3] + a3.reduce_add();
        output[o + 4] = bias[o + 4] + a4.reduce_add();
        output[o + 5] = bias[o + 5] + a5.reduce_add();
        output[o + 6] = bias[o + 6] + a6.reduce_add();
        output[o + 7] = bias[o + 7] + a7.reduce_add();
        o += 8;
    }

    while o + 4 <= out_dim {
        let r0 = &weight[o * in_dim..(o + 1) * in_dim];
        let r1 = &weight[(o + 1) * in_dim..(o + 2) * in_dim];
        let r2 = &weight[(o + 2) * in_dim..(o + 3) * in_dim];
        let r3 = &weight[(o + 3) * in_dim..(o + 4) * in_dim];

        let mut a0 = f32x16::ZERO;
        let mut a1 = f32x16::ZERO;
        let mut a2 = f32x16::ZERO;
        let mut a3 = f32x16::ZERO;

        let mut k = 0usize;
        while k < full_16 {
            let x = f32x16::from_array(input[k..k + 16].try_into().unwrap());
            a0 = f32x16::from_array(r0[k..k + 16].try_into().unwrap()).mul_add(x, a0);
            a1 = f32x16::from_array(r1[k..k + 16].try_into().unwrap()).mul_add(x, a1);
            a2 = f32x16::from_array(r2[k..k + 16].try_into().unwrap()).mul_add(x, a2);
            a3 = f32x16::from_array(r3[k..k + 16].try_into().unwrap()).mul_add(x, a3);
            k += 16;
        }
        if rem > 0 {
            a0 = load_tail_16(r0, full_16, rem).mul_add(x_tail, a0);
            a1 = load_tail_16(r1, full_16, rem).mul_add(x_tail, a1);
            a2 = load_tail_16(r2, full_16, rem).mul_add(x_tail, a2);
            a3 = load_tail_16(r3, full_16, rem).mul_add(x_tail, a3);
        }

        output[o] = bias[o] + a0.reduce_add();
        output[o + 1] = bias[o + 1] + a1.reduce_add();
        output[o + 2] = bias[o + 2] + a2.reduce_add();
        output[o + 3] = bias[o + 3] + a3.reduce_add();
        o += 4;
    }

    while o < out_dim {
        let r0 = &weight[o * in_dim..(o + 1) * in_dim];
        let mut a0 = f32x16::ZERO;
        let mut a1 = f32x16::ZERO;
        let mut k = 0usize;
        while k + 32 <= full_16 {
            let x0 = f32x16::from_array(input[k..k + 16].try_into().unwrap());
            let x1 = f32x16::from_array(input[k + 16..k + 32].try_into().unwrap());
            a0 = f32x16::from_array(r0[k..k + 16].try_into().unwrap()).mul_add(x0, a0);
            a1 = f32x16::from_array(r0[k + 16..k + 32].try_into().unwrap()).mul_add(x1, a1);
            k += 32;
        }
        while k < full_16 {
            let x0 = f32x16::from_array(input[k..k + 16].try_into().unwrap());
            a0 = f32x16::from_array(r0[k..k + 16].try_into().unwrap()).mul_add(x0, a0);
            k += 16;
        }
        if rem > 0 {
            a0 = load_tail_16(r0, full_16, rem).mul_add(x_tail, a0);
        }
        output[o] = bias[o] + (a0 + a1).reduce_add();
        o += 1;
    }
}

/// 无分支对称 SIMD `sigmoid(x)`：`e = exp(-|x|) ∈ (0, 1]`，`sigmoid(x) = (x >= 0 ? 1 : e) / (1 + e)`。
#[inline]
pub fn sigmoid_f32x16(x: f32x16) -> f32x16 {
    let e = (-x.abs()).clamp(f32x16::splat(-80.0), f32x16::ZERO).exp();
    let num = x.is_sign_negative().select(e, f32x16::ONE);
    num / (f32x16::ONE + e)
}

#[inline]
fn silu_f32x16(x: f32x16) -> f32x16 {
    x * sigmoid_f32x16(x)
}

#[inline]
pub fn sigmoid_scalar(x: f32) -> f32 {
    if x >= 0.0 {
        let e = (-x).exp();
        1.0 / (1.0 + e)
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Vectorized SiLU forward (`y = x * sigmoid(x)`).
#[inline]
pub fn apply_silu_simd(input: &[f32], output: &mut [f32]) {
    debug_assert_eq!(input.len(), output.len());
    let n = input.len();
    let full_16 = (n / 16) * 16;
    let mut i = 0usize;
    while i < full_16 {
        let x = f32x16::from_array(input[i..i + 16].try_into().unwrap());
        output[i..i + 16].copy_from_slice(&silu_f32x16(x).to_array());
        i += 16;
    }
    while i < n {
        let x = input[i];
        output[i] = x * sigmoid_scalar(x);
        i += 1;
    }
}

#[inline]
pub fn layer_norm_stats_simd(input: &[f32]) -> (f32, f32) {
    let n = input.len();
    let inv_n = 1.0 / n as f32;
    let full_16 = (n / 16) * 16;

    let mut sum_v = f32x16::ZERO;
    let mut i = 0usize;
    while i < full_16 {
        sum_v += f32x16::from_array(input[i..i + 16].try_into().unwrap());
        i += 16;
    }
    let mut mean = sum_v.reduce_add();
    while i < n {
        mean += input[i];
        i += 1;
    }
    mean *= inv_n;

    let mean_v = f32x16::splat(mean);
    let mut var_v = f32x16::ZERO;
    i = 0;
    while i < full_16 {
        let d = f32x16::from_array(input[i..i + 16].try_into().unwrap()) - mean_v;
        var_v = d.mul_add(d, var_v);
        i += 16;
    }
    let mut var = var_v.reduce_add();
    while i < n {
        let d = input[i] - mean;
        var += d * d;
        i += 1;
    }
    var *= inv_n;
    let inv_std = (var + LAYER_NORM_EPS).sqrt().recip();
    (mean, inv_std)
}

/// Vectorized LayerNorm inference: `output = gamma * (input - mean) * inv_std + beta`.
#[inline]
pub fn layer_norm_forward_infer_simd(
    input: &[f32],
    gamma: &[f32],
    beta: &[f32],
    output: &mut [f32],
) {
    debug_assert_eq!(input.len(), gamma.len());
    debug_assert_eq!(input.len(), beta.len());
    debug_assert_eq!(input.len(), output.len());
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
        let x_hat = (x - mean_v) * inv_v;
        let y = g.mul_add(x_hat, b);
        output[i..i + 16].copy_from_slice(&y.to_array());
        i += 16;
    }
    while i < n {
        let x_hat = (input[i] - mean) * inv_std;
        output[i] = gamma[i] * x_hat + beta[i];
        i += 1;
    }
}

/// 融合 `LayerNorm + SiLU` 推理：`output = SiLU(gamma * (input - mean) * inv_std + beta)`。
#[inline]
pub fn layer_norm_silu_infer_simd(input: &[f32], gamma: &[f32], beta: &[f32], output: &mut [f32]) {
    debug_assert_eq!(input.len(), gamma.len());
    debug_assert_eq!(input.len(), beta.len());
    debug_assert_eq!(input.len(), output.len());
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
        let ln = g.mul_add((x - mean_v) * inv_v, b);
        output[i..i + 16].copy_from_slice(&silu_f32x16(ln).to_array());
        i += 16;
    }
    while i < n {
        let ln = gamma[i] * ((input[i] - mean) * inv_std) + beta[i];
        output[i] = ln * sigmoid_scalar(ln);
        i += 1;
    }
}

/// 融合 `LayerNorm + 残差相加` 推理：`accum += gamma * (input - mean) * inv_std + beta`。
#[inline]
pub fn layer_norm_add_infer_simd(input: &[f32], gamma: &[f32], beta: &[f32], accum: &mut [f32]) {
    debug_assert_eq!(input.len(), gamma.len());
    debug_assert_eq!(input.len(), beta.len());
    debug_assert_eq!(input.len(), accum.len());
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
        let c = f32x16::from_array(accum[i..i + 16].try_into().unwrap());
        let y = c + g.mul_add((x - mean_v) * inv_v, b);
        accum[i..i + 16].copy_from_slice(&y.to_array());
        i += 16;
    }
    while i < n {
        let ln = gamma[i] * ((input[i] - mean) * inv_std) + beta[i];
        accum[i] += ln;
        i += 1;
    }
}

/// Vectorized elementwise `dst[i] += src[i]`.
#[inline]
pub fn add_assign_slice_simd(dst: &mut [f32], src: &[f32]) {
    debug_assert_eq!(dst.len(), src.len());
    let n = dst.len();
    let full_16 = (n / 16) * 16;
    let mut i = 0usize;
    while i < full_16 {
        let a = f32x16::from_array(dst[i..i + 16].try_into().unwrap());
        let b = f32x16::from_array(src[i..i + 16].try_into().unwrap());
        dst[i..i + 16].copy_from_slice(&(a + b).to_array());
        i += 16;
    }
    while i < n {
        dst[i] += src[i];
        i += 1;
    }
}

/// Vectorized elementwise `dst[i] = a[i] + b[i]`.
#[inline]
pub fn add_slices_simd(a: &[f32], b: &[f32], dst: &mut [f32]) {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), dst.len());
    let n = a.len();
    let full_16 = (n / 16) * 16;
    let mut i = 0usize;
    while i < full_16 {
        let av = f32x16::from_array(a[i..i + 16].try_into().unwrap());
        let bv = f32x16::from_array(b[i..i + 16].try_into().unwrap());
        dst[i..i + 16].copy_from_slice(&(av + bv).to_array());
        i += 16;
    }
    while i < n {
        dst[i] = a[i] + b[i];
        i += 1;
    }
}
