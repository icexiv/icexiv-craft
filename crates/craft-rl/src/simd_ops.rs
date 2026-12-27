#![forbid(unsafe_code)]

use wide::{f32x4, f32x8, f32x16, i32x4, i32x8, i32x16};

const LAYER_NORM_EPS: f32 = 1e-5;

// 4th-order Remez minimax coefficients for exp(r) on [-ln(2)/2, ln(2)/2].
// Max relative error on exp(r): 2.59e-6; max absolute SiLU error on [-20, 20]: ~2.2e-6.
const EXP_MINIMAX_C0: f32 = 0.999_999_3;
const EXP_MINIMAX_C1: f32 = 0.999_963_4;
const EXP_MINIMAX_C2: f32 = 0.500_043_6;
const EXP_MINIMAX_C3: f32 = 0.167_909_07;
const EXP_MINIMAX_C4: f32 = 0.041_458_61;

/// 纯安全 4 阶 Remez minimax `fast_exp`（钳位至 `[-16, 16]`，`f32x16` 宽）。
#[inline(always)]
pub fn fast_exp_f32x16(x: f32x16) -> f32x16 {
    let xc = x.fast_clamp(f32x16::splat(-16.0), f32x16::splat(16.0));
    let k = (xc * f32x16::splat(std::f32::consts::LOG2_E)).fast_round_int();
    let r = k
        .round_float()
        .mul_neg_add(f32x16::splat(std::f32::consts::LN_2), xc);
    let p = f32x16::splat(EXP_MINIMAX_C4).mul_add(r, f32x16::splat(EXP_MINIMAX_C3));
    let p = p.mul_add(r, f32x16::splat(EXP_MINIMAX_C2));
    let p = p.mul_add(r, f32x16::splat(EXP_MINIMAX_C1));
    let p = p.mul_add(r, f32x16::splat(EXP_MINIMAX_C0));
    let shifted: i32x16 = (k + i32x16::splat(127)) << 23i32;
    f32x16::from_bits(shifted.cast_unsigned()) * p
}

/// 纯安全 4 阶 Remez minimax `fast_exp`（钳位至 `[-16, 16]`，`f32x8` 宽）。
#[inline(always)]
pub fn fast_exp_f32x8(x: f32x8) -> f32x8 {
    let xc = x.fast_clamp(f32x8::splat(-16.0), f32x8::splat(16.0));
    let k = (xc * f32x8::splat(std::f32::consts::LOG2_E)).fast_round_int();
    let r = k
        .round_float()
        .mul_neg_add(f32x8::splat(std::f32::consts::LN_2), xc);
    let p = f32x8::splat(EXP_MINIMAX_C4).mul_add(r, f32x8::splat(EXP_MINIMAX_C3));
    let p = p.mul_add(r, f32x8::splat(EXP_MINIMAX_C2));
    let p = p.mul_add(r, f32x8::splat(EXP_MINIMAX_C1));
    let p = p.mul_add(r, f32x8::splat(EXP_MINIMAX_C0));
    let shifted: i32x8 = (k + i32x8::splat(127)) << 23i32;
    f32x8::from_bits(shifted.cast_unsigned()) * p
}

/// 纯安全 4 阶 Remez minimax `fast_exp`（钳位至 `[-16, 16]`，`f32x4` 宽）。
#[inline(always)]
pub fn fast_exp_f32x4(x: f32x4) -> f32x4 {
    let xc = x.fast_clamp(f32x4::splat(-16.0), f32x4::splat(16.0));
    let k = (xc * f32x4::splat(std::f32::consts::LOG2_E)).fast_round_int();
    let r = k
        .round_float()
        .mul_neg_add(f32x4::splat(std::f32::consts::LN_2), xc);
    let p = f32x4::splat(EXP_MINIMAX_C4).mul_add(r, f32x4::splat(EXP_MINIMAX_C3));
    let p = p.mul_add(r, f32x4::splat(EXP_MINIMAX_C2));
    let p = p.mul_add(r, f32x4::splat(EXP_MINIMAX_C1));
    let p = p.mul_add(r, f32x4::splat(EXP_MINIMAX_C0));
    let shifted: i32x4 = (k + i32x4::splat(127)) << 23i32;
    f32x4::from_bits(shifted.cast_unsigned()) * p
}

/// 目标自适应零溢出 8 行对齐点积核（严格在 `k` 循环外提升行切片消除越界检查）。
#[inline(always)]
fn dot8_aligned(
    weight: &[f32],
    bias: &[f32],
    input: &[f32],
    padded_in_dim: usize,
    o: usize,
) -> [f32; 8] {
    let r0 = &weight[o * padded_in_dim..(o + 1) * padded_in_dim];
    let r1 = &weight[(o + 1) * padded_in_dim..(o + 2) * padded_in_dim];
    let r2 = &weight[(o + 2) * padded_in_dim..(o + 3) * padded_in_dim];
    let r3 = &weight[(o + 3) * padded_in_dim..(o + 4) * padded_in_dim];
    let r4 = &weight[(o + 4) * padded_in_dim..(o + 5) * padded_in_dim];
    let r5 = &weight[(o + 5) * padded_in_dim..(o + 6) * padded_in_dim];
    let r6 = &weight[(o + 6) * padded_in_dim..(o + 7) * padded_in_dim];
    let r7 = &weight[(o + 7) * padded_in_dim..(o + 8) * padded_in_dim];

    #[cfg(target_feature = "avx512f")]
    {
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

        [
            bias[o] + a0.reduce_add(),
            bias[o + 1] + a1.reduce_add(),
            bias[o + 2] + a2.reduce_add(),
            bias[o + 3] + a3.reduce_add(),
            bias[o + 4] + a4.reduce_add(),
            bias[o + 5] + a5.reduce_add(),
            bias[o + 6] + a6.reduce_add(),
            bias[o + 7] + a7.reduce_add(),
        ]
    }

    #[cfg(all(not(target_feature = "avx512f"), target_feature = "avx2"))]
    {
        let mut a0 = f32x8::ZERO;
        let mut a1 = f32x8::ZERO;
        let mut a2 = f32x8::ZERO;
        let mut a3 = f32x8::ZERO;
        let mut a4 = f32x8::ZERO;
        let mut a5 = f32x8::ZERO;
        let mut a6 = f32x8::ZERO;
        let mut a7 = f32x8::ZERO;

        let mut k = 0usize;
        while k < padded_in_dim {
            let x = f32x8::from_array(input[k..k + 8].try_into().unwrap());
            a0 = f32x8::from_array(r0[k..k + 8].try_into().unwrap()).mul_add(x, a0);
            a1 = f32x8::from_array(r1[k..k + 8].try_into().unwrap()).mul_add(x, a1);
            a2 = f32x8::from_array(r2[k..k + 8].try_into().unwrap()).mul_add(x, a2);
            a3 = f32x8::from_array(r3[k..k + 8].try_into().unwrap()).mul_add(x, a3);
            a4 = f32x8::from_array(r4[k..k + 8].try_into().unwrap()).mul_add(x, a4);
            a5 = f32x8::from_array(r5[k..k + 8].try_into().unwrap()).mul_add(x, a5);
            a6 = f32x8::from_array(r6[k..k + 8].try_into().unwrap()).mul_add(x, a6);
            a7 = f32x8::from_array(r7[k..k + 8].try_into().unwrap()).mul_add(x, a7);
            k += 8;
        }

        [
            bias[o] + a0.reduce_add(),
            bias[o + 1] + a1.reduce_add(),
            bias[o + 2] + a2.reduce_add(),
            bias[o + 3] + a3.reduce_add(),
            bias[o + 4] + a4.reduce_add(),
            bias[o + 5] + a5.reduce_add(),
            bias[o + 6] + a6.reduce_add(),
            bias[o + 7] + a7.reduce_add(),
        ]
    }

    #[cfg(not(any(target_feature = "avx512f", target_feature = "avx2")))]
    {
        let mut a0 = f32x4::ZERO;
        let mut a1 = f32x4::ZERO;
        let mut a2 = f32x4::ZERO;
        let mut a3 = f32x4::ZERO;
        let mut a4 = f32x4::ZERO;
        let mut a5 = f32x4::ZERO;
        let mut a6 = f32x4::ZERO;
        let mut a7 = f32x4::ZERO;

        let mut k = 0usize;
        while k < padded_in_dim {
            let x = f32x4::from_array(input[k..k + 4].try_into().unwrap());
            a0 = f32x4::from_array(r0[k..k + 4].try_into().unwrap()).mul_add(x, a0);
            a1 = f32x4::from_array(r1[k..k + 4].try_into().unwrap()).mul_add(x, a1);
            a2 = f32x4::from_array(r2[k..k + 4].try_into().unwrap()).mul_add(x, a2);
            a3 = f32x4::from_array(r3[k..k + 4].try_into().unwrap()).mul_add(x, a3);
            a4 = f32x4::from_array(r4[k..k + 4].try_into().unwrap()).mul_add(x, a4);
            a5 = f32x4::from_array(r5[k..k + 4].try_into().unwrap()).mul_add(x, a5);
            a6 = f32x4::from_array(r6[k..k + 4].try_into().unwrap()).mul_add(x, a6);
            a7 = f32x4::from_array(r7[k..k + 4].try_into().unwrap()).mul_add(x, a7);
            k += 4;
        }

        [
            bias[o] + a0.reduce_add(),
            bias[o + 1] + a1.reduce_add(),
            bias[o + 2] + a2.reduce_add(),
            bias[o + 3] + a3.reduce_add(),
            bias[o + 4] + a4.reduce_add(),
            bias[o + 5] + a5.reduce_add(),
            bias[o + 6] + a6.reduce_add(),
            bias[o + 7] + a7.reduce_add(),
        ]
    }
}

/// AVX-512 大宽度 12 行对齐点积核（12 ZMM 累加器，零溢出）。
#[cfg(target_feature = "avx512f")]
#[inline(always)]
fn dot12_aligned_avx512(
    weight: &[f32],
    bias: &[f32],
    input: &[f32],
    padded_in_dim: usize,
    o: usize,
) -> [f32; 12] {
    let r0 = &weight[o * padded_in_dim..(o + 1) * padded_in_dim];
    let r1 = &weight[(o + 1) * padded_in_dim..(o + 2) * padded_in_dim];
    let r2 = &weight[(o + 2) * padded_in_dim..(o + 3) * padded_in_dim];
    let r3 = &weight[(o + 3) * padded_in_dim..(o + 4) * padded_in_dim];
    let r4 = &weight[(o + 4) * padded_in_dim..(o + 5) * padded_in_dim];
    let r5 = &weight[(o + 5) * padded_in_dim..(o + 6) * padded_in_dim];
    let r6 = &weight[(o + 6) * padded_in_dim..(o + 7) * padded_in_dim];
    let r7 = &weight[(o + 7) * padded_in_dim..(o + 8) * padded_in_dim];
    let r8 = &weight[(o + 8) * padded_in_dim..(o + 9) * padded_in_dim];
    let r9 = &weight[(o + 9) * padded_in_dim..(o + 10) * padded_in_dim];
    let r10 = &weight[(o + 10) * padded_in_dim..(o + 11) * padded_in_dim];
    let r11 = &weight[(o + 11) * padded_in_dim..(o + 12) * padded_in_dim];

    let (mut a0, mut a1, mut a2, mut a3) = (f32x16::ZERO, f32x16::ZERO, f32x16::ZERO, f32x16::ZERO);
    let (mut a4, mut a5, mut a6, mut a7) = (f32x16::ZERO, f32x16::ZERO, f32x16::ZERO, f32x16::ZERO);
    let (mut a8, mut a9, mut a10, mut a11) =
        (f32x16::ZERO, f32x16::ZERO, f32x16::ZERO, f32x16::ZERO);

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
        a8 = f32x16::from_array(r8[k..k + 16].try_into().unwrap()).mul_add(x, a8);
        a9 = f32x16::from_array(r9[k..k + 16].try_into().unwrap()).mul_add(x, a9);
        a10 = f32x16::from_array(r10[k..k + 16].try_into().unwrap()).mul_add(x, a10);
        a11 = f32x16::from_array(r11[k..k + 16].try_into().unwrap()).mul_add(x, a11);
        k += 16;
    }

    [
        bias[o] + a0.reduce_add(),
        bias[o + 1] + a1.reduce_add(),
        bias[o + 2] + a2.reduce_add(),
        bias[o + 3] + a3.reduce_add(),
        bias[o + 4] + a4.reduce_add(),
        bias[o + 5] + a5.reduce_add(),
        bias[o + 6] + a6.reduce_add(),
        bias[o + 7] + a7.reduce_add(),
        bias[o + 8] + a8.reduce_add(),
        bias[o + 9] + a9.reduce_add(),
        bias[o + 10] + a10.reduce_add(),
        bias[o + 11] + a11.reduce_add(),
    ]
}

/// 目标自适应零溢出 4 行对齐点积核。
#[inline(always)]
fn dot4_aligned(
    weight: &[f32],
    bias: &[f32],
    input: &[f32],
    padded_in_dim: usize,
    o: usize,
) -> [f32; 4] {
    let r0 = &weight[o * padded_in_dim..(o + 1) * padded_in_dim];
    let r1 = &weight[(o + 1) * padded_in_dim..(o + 2) * padded_in_dim];
    let r2 = &weight[(o + 2) * padded_in_dim..(o + 3) * padded_in_dim];
    let r3 = &weight[(o + 3) * padded_in_dim..(o + 4) * padded_in_dim];

    #[cfg(target_feature = "avx512f")]
    {
        let (mut a0, mut a1, mut a2, mut a3) =
            (f32x16::ZERO, f32x16::ZERO, f32x16::ZERO, f32x16::ZERO);
        let mut k = 0usize;
        while k < padded_in_dim {
            let x = f32x16::from_array(input[k..k + 16].try_into().unwrap());
            a0 = f32x16::from_array(r0[k..k + 16].try_into().unwrap()).mul_add(x, a0);
            a1 = f32x16::from_array(r1[k..k + 16].try_into().unwrap()).mul_add(x, a1);
            a2 = f32x16::from_array(r2[k..k + 16].try_into().unwrap()).mul_add(x, a2);
            a3 = f32x16::from_array(r3[k..k + 16].try_into().unwrap()).mul_add(x, a3);
            k += 16;
        }
        [
            bias[o] + a0.reduce_add(),
            bias[o + 1] + a1.reduce_add(),
            bias[o + 2] + a2.reduce_add(),
            bias[o + 3] + a3.reduce_add(),
        ]
    }

    #[cfg(all(not(target_feature = "avx512f"), target_feature = "avx2"))]
    {
        let (mut a0, mut a1, mut a2, mut a3) = (f32x8::ZERO, f32x8::ZERO, f32x8::ZERO, f32x8::ZERO);
        let mut k = 0usize;
        while k < padded_in_dim {
            let x = f32x8::from_array(input[k..k + 8].try_into().unwrap());
            a0 = f32x8::from_array(r0[k..k + 8].try_into().unwrap()).mul_add(x, a0);
            a1 = f32x8::from_array(r1[k..k + 8].try_into().unwrap()).mul_add(x, a1);
            a2 = f32x8::from_array(r2[k..k + 8].try_into().unwrap()).mul_add(x, a2);
            a3 = f32x8::from_array(r3[k..k + 8].try_into().unwrap()).mul_add(x, a3);
            k += 8;
        }
        [
            bias[o] + a0.reduce_add(),
            bias[o + 1] + a1.reduce_add(),
            bias[o + 2] + a2.reduce_add(),
            bias[o + 3] + a3.reduce_add(),
        ]
    }

    #[cfg(not(any(target_feature = "avx512f", target_feature = "avx2")))]
    {
        let (mut a0, mut a1, mut a2, mut a3) = (f32x4::ZERO, f32x4::ZERO, f32x4::ZERO, f32x4::ZERO);
        let mut k = 0usize;
        while k < padded_in_dim {
            let x = f32x4::from_array(input[k..k + 4].try_into().unwrap());
            a0 = f32x4::from_array(r0[k..k + 4].try_into().unwrap()).mul_add(x, a0);
            a1 = f32x4::from_array(r1[k..k + 4].try_into().unwrap()).mul_add(x, a1);
            a2 = f32x4::from_array(r2[k..k + 4].try_into().unwrap()).mul_add(x, a2);
            a3 = f32x4::from_array(r3[k..k + 4].try_into().unwrap()).mul_add(x, a3);
            k += 4;
        }
        [
            bias[o] + a0.reduce_add(),
            bias[o + 1] + a1.reduce_add(),
            bias[o + 2] + a2.reduce_add(),
            bias[o + 3] + a3.reduce_add(),
        ]
    }
}

/// 目标自适应零溢出单行对齐点积核。
#[inline(always)]
fn dot1_aligned(
    weight: &[f32],
    bias: &[f32],
    input: &[f32],
    padded_in_dim: usize,
    o: usize,
) -> f32 {
    let r0 = &weight[o * padded_in_dim..(o + 1) * padded_in_dim];

    #[cfg(target_feature = "avx512f")]
    {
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
        bias[o] + (a0 + a1).reduce_add()
    }

    #[cfg(all(not(target_feature = "avx512f"), target_feature = "avx2"))]
    {
        let mut a0 = f32x8::ZERO;
        let mut a1 = f32x8::ZERO;
        let mut k = 0usize;
        while k + 16 <= padded_in_dim {
            let x0 = f32x8::from_array(input[k..k + 8].try_into().unwrap());
            let x1 = f32x8::from_array(input[k + 8..k + 16].try_into().unwrap());
            a0 = f32x8::from_array(r0[k..k + 8].try_into().unwrap()).mul_add(x0, a0);
            a1 = f32x8::from_array(r0[k + 8..k + 16].try_into().unwrap()).mul_add(x1, a1);
            k += 16;
        }
        while k < padded_in_dim {
            let x0 = f32x8::from_array(input[k..k + 8].try_into().unwrap());
            a0 = f32x8::from_array(r0[k..k + 8].try_into().unwrap()).mul_add(x0, a0);
            k += 8;
        }
        bias[o] + (a0 + a1).reduce_add()
    }

    #[cfg(not(any(target_feature = "avx512f", target_feature = "avx2")))]
    {
        let mut a0 = f32x4::ZERO;
        let mut a1 = f32x4::ZERO;
        let mut k = 0usize;
        while k + 8 <= padded_in_dim {
            let x0 = f32x4::from_array(input[k..k + 4].try_into().unwrap());
            let x1 = f32x4::from_array(input[k + 4..k + 8].try_into().unwrap());
            a0 = f32x4::from_array(r0[k..k + 4].try_into().unwrap()).mul_add(x0, a0);
            a1 = f32x4::from_array(r0[k + 4..k + 8].try_into().unwrap()).mul_add(x1, a1);
            k += 8;
        }
        while k < padded_in_dim {
            let x0 = f32x4::from_array(input[k..k + 4].try_into().unwrap());
            a0 = f32x4::from_array(r0[k..k + 4].try_into().unwrap()).mul_add(x0, a0);
            k += 4;
        }
        bias[o] + (a0 + a1).reduce_add()
    }
}

/// 纯安全目标自适应零溢出 SIMD 矩阵向量乘加（输入维度与权重行宽均已按 16 宽对齐零填充）：
/// `output[o] = bias[o] + dot(weight[o], input)`，其中 `weight` 为行主序 `[out_dim][padded_in_dim]`。
///
/// 目标自适应寄存器分块（零栈溢出、零 `unsafe`、行切片循环外提升）：
/// - `avx512f`：`f32x16 × 8`（`padded_in_dim >= 384` 时使用 `f32x16 × 12`）
/// - `avx2`：`f32x8 × 8`（消去 16-YMM 平台上的 12 次 YMM 栈溢出）
/// - 其余（SSE2 / NEON）：`f32x4 × 8`（消去 16-XMM 平台上的 104 次 XMM 栈溢出）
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

    #[cfg(target_feature = "avx512f")]
    if padded_in_dim >= 384 {
        while o + 12 <= out_dim {
            let v = dot12_aligned_avx512(weight, bias, input, padded_in_dim, o);
            output[o..o + 12].copy_from_slice(&v);
            o += 12;
        }
    }

    while o + 8 <= out_dim {
        let v = dot8_aligned(weight, bias, input, padded_in_dim, o);
        output[o..o + 8].copy_from_slice(&v);
        o += 8;
    }

    while o + 4 <= out_dim {
        let v = dot4_aligned(weight, bias, input, padded_in_dim, o);
        output[o..o + 4].copy_from_slice(&v);
        o += 4;
    }

    while o < out_dim {
        output[o] = dot1_aligned(weight, bias, input, padded_in_dim, o);
        o += 1;
    }
}

/// 通用安全目标自适应 SIMD 矩阵向量乘加（支持任意未对齐输入维数，含零填充尾部 FMA）。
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

    #[cfg(target_feature = "avx512f")]
    {
        let full = (in_dim / 16) * 16;
        let rem = in_dim - full;
        let x_tail = if rem > 0 {
            let mut xt = [0.0f32; 16];
            xt[..rem].copy_from_slice(&input[full..in_dim]);
            f32x16::from_array(xt)
        } else {
            f32x16::ZERO
        };

        #[inline(always)]
        fn load_tail(row: &[f32], full: usize, rem: usize) -> f32x16 {
            let mut wt = [0.0f32; 16];
            wt[..rem].copy_from_slice(&row[full..full + rem]);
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

            let (mut a0, mut a1, mut a2, mut a3) =
                (f32x16::ZERO, f32x16::ZERO, f32x16::ZERO, f32x16::ZERO);
            let (mut a4, mut a5, mut a6, mut a7) =
                (f32x16::ZERO, f32x16::ZERO, f32x16::ZERO, f32x16::ZERO);

            let mut k = 0usize;
            while k < full {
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
                a0 = load_tail(r0, full, rem).mul_add(x_tail, a0);
                a1 = load_tail(r1, full, rem).mul_add(x_tail, a1);
                a2 = load_tail(r2, full, rem).mul_add(x_tail, a2);
                a3 = load_tail(r3, full, rem).mul_add(x_tail, a3);
                a4 = load_tail(r4, full, rem).mul_add(x_tail, a4);
                a5 = load_tail(r5, full, rem).mul_add(x_tail, a5);
                a6 = load_tail(r6, full, rem).mul_add(x_tail, a6);
                a7 = load_tail(r7, full, rem).mul_add(x_tail, a7);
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
        while o < out_dim {
            let r0 = &weight[o * in_dim..(o + 1) * in_dim];
            let mut a0 = f32x16::ZERO;
            let mut k = 0usize;
            while k < full {
                let x = f32x16::from_array(input[k..k + 16].try_into().unwrap());
                a0 = f32x16::from_array(r0[k..k + 16].try_into().unwrap()).mul_add(x, a0);
                k += 16;
            }
            if rem > 0 {
                a0 = load_tail(r0, full, rem).mul_add(x_tail, a0);
            }
            output[o] = bias[o] + a0.reduce_add();
            o += 1;
        }
    }

    #[cfg(all(not(target_feature = "avx512f"), target_feature = "avx2"))]
    {
        let full = (in_dim / 8) * 8;
        let rem = in_dim - full;
        let x_tail = if rem > 0 {
            let mut xt = [0.0f32; 8];
            xt[..rem].copy_from_slice(&input[full..in_dim]);
            f32x8::from_array(xt)
        } else {
            f32x8::ZERO
        };

        #[inline(always)]
        fn load_tail(row: &[f32], full: usize, rem: usize) -> f32x8 {
            let mut wt = [0.0f32; 8];
            wt[..rem].copy_from_slice(&row[full..full + rem]);
            f32x8::from_array(wt)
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

            let (mut a0, mut a1, mut a2, mut a3) =
                (f32x8::ZERO, f32x8::ZERO, f32x8::ZERO, f32x8::ZERO);
            let (mut a4, mut a5, mut a6, mut a7) =
                (f32x8::ZERO, f32x8::ZERO, f32x8::ZERO, f32x8::ZERO);

            let mut k = 0usize;
            while k < full {
                let x = f32x8::from_array(input[k..k + 8].try_into().unwrap());
                a0 = f32x8::from_array(r0[k..k + 8].try_into().unwrap()).mul_add(x, a0);
                a1 = f32x8::from_array(r1[k..k + 8].try_into().unwrap()).mul_add(x, a1);
                a2 = f32x8::from_array(r2[k..k + 8].try_into().unwrap()).mul_add(x, a2);
                a3 = f32x8::from_array(r3[k..k + 8].try_into().unwrap()).mul_add(x, a3);
                a4 = f32x8::from_array(r4[k..k + 8].try_into().unwrap()).mul_add(x, a4);
                a5 = f32x8::from_array(r5[k..k + 8].try_into().unwrap()).mul_add(x, a5);
                a6 = f32x8::from_array(r6[k..k + 8].try_into().unwrap()).mul_add(x, a6);
                a7 = f32x8::from_array(r7[k..k + 8].try_into().unwrap()).mul_add(x, a7);
                k += 8;
            }
            if rem > 0 {
                a0 = load_tail(r0, full, rem).mul_add(x_tail, a0);
                a1 = load_tail(r1, full, rem).mul_add(x_tail, a1);
                a2 = load_tail(r2, full, rem).mul_add(x_tail, a2);
                a3 = load_tail(r3, full, rem).mul_add(x_tail, a3);
                a4 = load_tail(r4, full, rem).mul_add(x_tail, a4);
                a5 = load_tail(r5, full, rem).mul_add(x_tail, a5);
                a6 = load_tail(r6, full, rem).mul_add(x_tail, a6);
                a7 = load_tail(r7, full, rem).mul_add(x_tail, a7);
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
        while o < out_dim {
            let r0 = &weight[o * in_dim..(o + 1) * in_dim];
            let mut a0 = f32x8::ZERO;
            let mut k = 0usize;
            while k < full {
                let x = f32x8::from_array(input[k..k + 8].try_into().unwrap());
                a0 = f32x8::from_array(r0[k..k + 8].try_into().unwrap()).mul_add(x, a0);
                k += 8;
            }
            if rem > 0 {
                a0 = load_tail(r0, full, rem).mul_add(x_tail, a0);
            }
            output[o] = bias[o] + a0.reduce_add();
            o += 1;
        }
    }

    #[cfg(not(any(target_feature = "avx512f", target_feature = "avx2")))]
    {
        let full = (in_dim / 4) * 4;
        let rem = in_dim - full;
        let x_tail = if rem > 0 {
            let mut xt = [0.0f32; 4];
            xt[..rem].copy_from_slice(&input[full..in_dim]);
            f32x4::from_array(xt)
        } else {
            f32x4::ZERO
        };

        #[inline(always)]
        fn load_tail(row: &[f32], full: usize, rem: usize) -> f32x4 {
            let mut wt = [0.0f32; 4];
            wt[..rem].copy_from_slice(&row[full..full + rem]);
            f32x4::from_array(wt)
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

            let (mut a0, mut a1, mut a2, mut a3) =
                (f32x4::ZERO, f32x4::ZERO, f32x4::ZERO, f32x4::ZERO);
            let (mut a4, mut a5, mut a6, mut a7) =
                (f32x4::ZERO, f32x4::ZERO, f32x4::ZERO, f32x4::ZERO);

            let mut k = 0usize;
            while k < full {
                let x = f32x4::from_array(input[k..k + 4].try_into().unwrap());
                a0 = f32x4::from_array(r0[k..k + 4].try_into().unwrap()).mul_add(x, a0);
                a1 = f32x4::from_array(r1[k..k + 4].try_into().unwrap()).mul_add(x, a1);
                a2 = f32x4::from_array(r2[k..k + 4].try_into().unwrap()).mul_add(x, a2);
                a3 = f32x4::from_array(r3[k..k + 4].try_into().unwrap()).mul_add(x, a3);
                a4 = f32x4::from_array(r4[k..k + 4].try_into().unwrap()).mul_add(x, a4);
                a5 = f32x4::from_array(r5[k..k + 4].try_into().unwrap()).mul_add(x, a5);
                a6 = f32x4::from_array(r6[k..k + 4].try_into().unwrap()).mul_add(x, a6);
                a7 = f32x4::from_array(r7[k..k + 4].try_into().unwrap()).mul_add(x, a7);
                k += 4;
            }
            if rem > 0 {
                a0 = load_tail(r0, full, rem).mul_add(x_tail, a0);
                a1 = load_tail(r1, full, rem).mul_add(x_tail, a1);
                a2 = load_tail(r2, full, rem).mul_add(x_tail, a2);
                a3 = load_tail(r3, full, rem).mul_add(x_tail, a3);
                a4 = load_tail(r4, full, rem).mul_add(x_tail, a4);
                a5 = load_tail(r5, full, rem).mul_add(x_tail, a5);
                a6 = load_tail(r6, full, rem).mul_add(x_tail, a6);
                a7 = load_tail(r7, full, rem).mul_add(x_tail, a7);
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
        while o < out_dim {
            let r0 = &weight[o * in_dim..(o + 1) * in_dim];
            let mut a0 = f32x4::ZERO;
            let mut k = 0usize;
            while k < full {
                let x = f32x4::from_array(input[k..k + 4].try_into().unwrap());
                a0 = f32x4::from_array(r0[k..k + 4].try_into().unwrap()).mul_add(x, a0);
                k += 4;
            }
            if rem > 0 {
                a0 = load_tail(r0, full, rem).mul_add(x_tail, a0);
            }
            output[o] = bias[o] + a0.reduce_add();
            o += 1;
        }
    }
}

/// 快速 SIMD `sigmoid(x) = 1 / (1 + fast_exp(-x))`（4 阶 Remez minimax，最大误差 `< 1e-6`）。
#[inline(always)]
pub fn sigmoid_f32x16(x: f32x16) -> f32x16 {
    f32x16::ONE / (f32x16::ONE + fast_exp_f32x16(-x))
}

#[cfg(target_feature = "avx512f")]
#[inline(always)]
fn silu_f32x16(x: f32x16) -> f32x16 {
    x / (f32x16::ONE + fast_exp_f32x16(-x))
}

#[inline(always)]
fn silu_f32x8(x: f32x8) -> f32x8 {
    x / (f32x8::ONE + fast_exp_f32x8(-x))
}

#[inline(always)]
fn silu_f32x4(x: f32x4) -> f32x4 {
    x / (f32x4::ONE + fast_exp_f32x4(-x))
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

/// Vectorized SiLU forward (`y = x * sigmoid(x)`) using 4th-order minimax `fast_exp`.
#[inline]
pub fn apply_silu_simd(input: &[f32], output: &mut [f32]) {
    debug_assert_eq!(input.len(), output.len());
    let n = input.len();
    let mut i = 0usize;
    #[cfg(target_feature = "avx512f")]
    while i + 16 <= n {
        let x = f32x16::from_array(input[i..i + 16].try_into().unwrap());
        output[i..i + 16].copy_from_slice(&silu_f32x16(x).to_array());
        i += 16;
    }
    #[cfg(any(target_feature = "avx512f", target_feature = "avx2"))]
    while i + 8 <= n {
        let x = f32x8::from_array(input[i..i + 8].try_into().unwrap());
        output[i..i + 8].copy_from_slice(&silu_f32x8(x).to_array());
        i += 8;
    }
    while i + 4 <= n {
        let x = f32x4::from_array(input[i..i + 4].try_into().unwrap());
        output[i..i + 4].copy_from_slice(&silu_f32x4(x).to_array());
        i += 4;
    }
    while i < n {
        let x = input[i];
        output[i] = x * sigmoid_scalar(x);
        i += 1;
    }
}

/// 1-pass `(sum, sum_sq)` 向量化 LayerNorm 统计量计算，返回 `(mean, inv_std)`。
#[inline]
pub fn layer_norm_stats_simd(input: &[f32]) -> (f32, f32) {
    let n = input.len();
    let inv_n = 1.0 / n as f32;
    let mut i = 0usize;
    let mut sum = 0.0f32;
    let mut sum_sq = 0.0f32;

    #[cfg(target_feature = "avx512f")]
    {
        let mut sv = f32x16::ZERO;
        let mut qv = f32x16::ZERO;
        while i + 16 <= n {
            let x = f32x16::from_array(input[i..i + 16].try_into().unwrap());
            sv += x;
            qv = x.mul_add(x, qv);
            i += 16;
        }
        sum += sv.reduce_add();
        sum_sq += qv.reduce_add();
    }

    #[cfg(all(not(target_feature = "avx512f"), target_feature = "avx2"))]
    {
        let mut sv = f32x8::ZERO;
        let mut qv = f32x8::ZERO;
        while i + 8 <= n {
            let x = f32x8::from_array(input[i..i + 8].try_into().unwrap());
            sv += x;
            qv = x.mul_add(x, qv);
            i += 8;
        }
        sum += sv.reduce_add();
        sum_sq += qv.reduce_add();
    }

    #[cfg(not(any(target_feature = "avx512f", target_feature = "avx2")))]
    {
        let mut sv = f32x4::ZERO;
        let mut qv = f32x4::ZERO;
        while i + 4 <= n {
            let x = f32x4::from_array(input[i..i + 4].try_into().unwrap());
            sv += x;
            qv = x.mul_add(x, qv);
            i += 4;
        }
        sum += sv.reduce_add();
        sum_sq += qv.reduce_add();
    }

    while i < n {
        let x = input[i];
        sum += x;
        sum_sq += x * x;
        i += 1;
    }

    let mean = sum * inv_n;
    let var = (sum_sq * inv_n - mean * mean).max(0.0);
    let inv_std = (var + LAYER_NORM_EPS).sqrt().recip();
    (mean, inv_std)
}

#[inline(always)]
fn apply_layer_norm_from_stats(
    input: &[f32],
    gamma: &[f32],
    beta: &[f32],
    output: &mut [f32],
    mean: f32,
    inv_std: f32,
) {
    let n = input.len();
    let mut i = 0usize;
    #[cfg(target_feature = "avx512f")]
    {
        let mv = f32x16::splat(mean);
        let iv = f32x16::splat(inv_std);
        while i + 16 <= n {
            let x = f32x16::from_array(input[i..i + 16].try_into().unwrap());
            let g = f32x16::from_array(gamma[i..i + 16].try_into().unwrap());
            let b = f32x16::from_array(beta[i..i + 16].try_into().unwrap());
            let y = g.mul_add((x - mv) * iv, b);
            output[i..i + 16].copy_from_slice(&y.to_array());
            i += 16;
        }
    }
    #[cfg(any(target_feature = "avx512f", target_feature = "avx2"))]
    {
        let mv = f32x8::splat(mean);
        let iv = f32x8::splat(inv_std);
        while i + 8 <= n {
            let x = f32x8::from_array(input[i..i + 8].try_into().unwrap());
            let g = f32x8::from_array(gamma[i..i + 8].try_into().unwrap());
            let b = f32x8::from_array(beta[i..i + 8].try_into().unwrap());
            let y = g.mul_add((x - mv) * iv, b);
            output[i..i + 8].copy_from_slice(&y.to_array());
            i += 8;
        }
    }
    {
        let mv = f32x4::splat(mean);
        let iv = f32x4::splat(inv_std);
        while i + 4 <= n {
            let x = f32x4::from_array(input[i..i + 4].try_into().unwrap());
            let g = f32x4::from_array(gamma[i..i + 4].try_into().unwrap());
            let b = f32x4::from_array(beta[i..i + 4].try_into().unwrap());
            let y = g.mul_add((x - mv) * iv, b);
            output[i..i + 4].copy_from_slice(&y.to_array());
            i += 4;
        }
    }
    while i < n {
        output[i] = gamma[i] * ((input[i] - mean) * inv_std) + beta[i];
        i += 1;
    }
}

/// Vectorized 1-pass LayerNorm inference: `output = gamma * (input - mean) * inv_std + beta`.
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
    let (mean, inv_std) = layer_norm_stats_simd(input);
    apply_layer_norm_from_stats(input, gamma, beta, output, mean, inv_std);
}

/// 融合 1-pass `LayerNorm + fast_SiLU` 推理：`output = SiLU(gamma * (input - mean) * inv_std + beta)`。
#[inline]
pub fn layer_norm_silu_infer_simd(input: &[f32], gamma: &[f32], beta: &[f32], output: &mut [f32]) {
    debug_assert_eq!(input.len(), gamma.len());
    debug_assert_eq!(input.len(), beta.len());
    debug_assert_eq!(input.len(), output.len());
    let n = input.len();
    let (mean, inv_std) = layer_norm_stats_simd(input);
    let mut i = 0usize;

    #[cfg(target_feature = "avx512f")]
    {
        let mv = f32x16::splat(mean);
        let iv = f32x16::splat(inv_std);
        while i + 16 <= n {
            let x = f32x16::from_array(input[i..i + 16].try_into().unwrap());
            let g = f32x16::from_array(gamma[i..i + 16].try_into().unwrap());
            let b = f32x16::from_array(beta[i..i + 16].try_into().unwrap());
            let ln = g.mul_add((x - mv) * iv, b);
            output[i..i + 16].copy_from_slice(&silu_f32x16(ln).to_array());
            i += 16;
        }
    }
    #[cfg(any(target_feature = "avx512f", target_feature = "avx2"))]
    {
        let mv = f32x8::splat(mean);
        let iv = f32x8::splat(inv_std);
        while i + 8 <= n {
            let x = f32x8::from_array(input[i..i + 8].try_into().unwrap());
            let g = f32x8::from_array(gamma[i..i + 8].try_into().unwrap());
            let b = f32x8::from_array(beta[i..i + 8].try_into().unwrap());
            let ln = g.mul_add((x - mv) * iv, b);
            output[i..i + 8].copy_from_slice(&silu_f32x8(ln).to_array());
            i += 8;
        }
    }
    {
        let mv = f32x4::splat(mean);
        let iv = f32x4::splat(inv_std);
        while i + 4 <= n {
            let x = f32x4::from_array(input[i..i + 4].try_into().unwrap());
            let g = f32x4::from_array(gamma[i..i + 4].try_into().unwrap());
            let b = f32x4::from_array(beta[i..i + 4].try_into().unwrap());
            let ln = g.mul_add((x - mv) * iv, b);
            output[i..i + 4].copy_from_slice(&silu_f32x4(ln).to_array());
            i += 4;
        }
    }
    while i < n {
        let ln = gamma[i] * ((input[i] - mean) * inv_std) + beta[i];
        output[i] = ln * sigmoid_scalar(ln);
        i += 1;
    }
}

/// 融合 1-pass `LayerNorm + 残差相加` 推理：`accum += gamma * (input - mean) * inv_std + beta`。
#[inline]
pub fn layer_norm_add_infer_simd(input: &[f32], gamma: &[f32], beta: &[f32], accum: &mut [f32]) {
    debug_assert_eq!(input.len(), gamma.len());
    debug_assert_eq!(input.len(), beta.len());
    debug_assert_eq!(input.len(), accum.len());
    let n = input.len();
    let (mean, inv_std) = layer_norm_stats_simd(input);
    let mut i = 0usize;

    #[cfg(target_feature = "avx512f")]
    {
        let mv = f32x16::splat(mean);
        let iv = f32x16::splat(inv_std);
        while i + 16 <= n {
            let x = f32x16::from_array(input[i..i + 16].try_into().unwrap());
            let g = f32x16::from_array(gamma[i..i + 16].try_into().unwrap());
            let b = f32x16::from_array(beta[i..i + 16].try_into().unwrap());
            let c = f32x16::from_array(accum[i..i + 16].try_into().unwrap());
            let y = c + g.mul_add((x - mv) * iv, b);
            accum[i..i + 16].copy_from_slice(&y.to_array());
            i += 16;
        }
    }
    #[cfg(any(target_feature = "avx512f", target_feature = "avx2"))]
    {
        let mv = f32x8::splat(mean);
        let iv = f32x8::splat(inv_std);
        while i + 8 <= n {
            let x = f32x8::from_array(input[i..i + 8].try_into().unwrap());
            let g = f32x8::from_array(gamma[i..i + 8].try_into().unwrap());
            let b = f32x8::from_array(beta[i..i + 8].try_into().unwrap());
            let c = f32x8::from_array(accum[i..i + 8].try_into().unwrap());
            let y = c + g.mul_add((x - mv) * iv, b);
            accum[i..i + 8].copy_from_slice(&y.to_array());
            i += 8;
        }
    }
    {
        let mv = f32x4::splat(mean);
        let iv = f32x4::splat(inv_std);
        while i + 4 <= n {
            let x = f32x4::from_array(input[i..i + 4].try_into().unwrap());
            let g = f32x4::from_array(gamma[i..i + 4].try_into().unwrap());
            let b = f32x4::from_array(beta[i..i + 4].try_into().unwrap());
            let c = f32x4::from_array(accum[i..i + 4].try_into().unwrap());
            let y = c + g.mul_add((x - mv) * iv, b);
            accum[i..i + 4].copy_from_slice(&y.to_array());
            i += 4;
        }
    }
    while i < n {
        let ln = gamma[i] * ((input[i] - mean) * inv_std) + beta[i];
        accum[i] += ln;
        i += 1;
    }
}

// ============================================================================
// 可复用 Pre-LN 融合算子与纯安全 FP32 微批 GEMM (B=4)（供正式 v1 Pre-LN 骨干调用）
// ============================================================================

/// Pre-LN 融合算子：`output = SiLU(W * input + bias)`（寄存器内直出 SiLU，零中间向量读写）。
#[inline]
pub fn linear_silu_fused_aligned(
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

    #[cfg(target_feature = "avx512f")]
    while o + 16 <= out_dim {
        let v0 = dot8_aligned(weight, bias, input, padded_in_dim, o);
        let v1 = dot8_aligned(weight, bias, input, padded_in_dim, o + 8);
        let mut arr = [0.0f32; 16];
        arr[..8].copy_from_slice(&v0);
        arr[8..16].copy_from_slice(&v1);
        output[o..o + 16].copy_from_slice(&silu_f32x16(f32x16::from_array(arr)).to_array());
        o += 16;
    }

    while o + 8 <= out_dim {
        let v0 = dot8_aligned(weight, bias, input, padded_in_dim, o);
        output[o..o + 8].copy_from_slice(&silu_f32x8(f32x8::from_array(v0)).to_array());
        o += 8;
    }

    while o + 4 <= out_dim {
        let v0 = dot4_aligned(weight, bias, input, padded_in_dim, o);
        output[o..o + 4].copy_from_slice(&silu_f32x4(f32x4::from_array(v0)).to_array());
        o += 4;
    }

    while o < out_dim {
        let x = dot1_aligned(weight, bias, input, padded_in_dim, o);
        output[o] = x * sigmoid_scalar(x);
        o += 1;
    }
}

/// Pre-LN Stem 融合算子：计算 `hidden_out = W * input + bias` 的同时 1-pass 累加 `(sum, sum_sq)`，
/// 并直接写出 `norm_out = preln_gamma * (hidden_out - mean) * inv_std + preln_beta`。
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn linear_preln_fused_aligned(
    weight: &[f32],
    bias: &[f32],
    input: &[f32],
    hidden_out: &mut [f32],
    preln_gamma: &[f32],
    preln_beta: &[f32],
    norm_out: &mut [f32],
    padded_in_dim: usize,
    out_dim: usize,
) {
    debug_assert_eq!(padded_in_dim % 16, 0);
    debug_assert_eq!(weight.len(), out_dim * padded_in_dim);
    debug_assert_eq!(bias.len(), out_dim);
    debug_assert_eq!(input.len(), padded_in_dim);
    debug_assert_eq!(hidden_out.len(), out_dim);
    debug_assert_eq!(preln_gamma.len(), out_dim);
    debug_assert_eq!(preln_beta.len(), out_dim);
    debug_assert_eq!(norm_out.len(), out_dim);

    let mut sum_v = f32x8::ZERO;
    let mut sq_v = f32x8::ZERO;
    let mut sum_tail = 0.0f32;
    let mut sq_tail = 0.0f32;
    let mut o = 0usize;

    while o + 8 <= out_dim {
        let v = f32x8::from_array(dot8_aligned(weight, bias, input, padded_in_dim, o));
        hidden_out[o..o + 8].copy_from_slice(&v.to_array());
        sum_v += v;
        sq_v = v.mul_add(v, sq_v);
        o += 8;
    }
    while o < out_dim {
        let v = dot1_aligned(weight, bias, input, padded_in_dim, o);
        hidden_out[o] = v;
        sum_tail += v;
        sq_tail += v * v;
        o += 1;
    }

    let inv_n = 1.0 / out_dim as f32;
    let mean = (sum_v.reduce_add() + sum_tail) * inv_n;
    let var = ((sq_v.reduce_add() + sq_tail) * inv_n - mean * mean).max(0.0);
    let inv_std = (var + LAYER_NORM_EPS).sqrt().recip();
    apply_layer_norm_from_stats(hidden_out, preln_gamma, preln_beta, norm_out, mean, inv_std);
}

/// Pre-LN 残差融合算子（`Linear2 + Residual Add + Next Pre-LN`）：
/// 1. 原地更新 `residual += W * input + bias`，同时 1-pass 累加 `(sum, sum_sq)`；
/// 2. 直接输出下一块（或 Head）的归一化输入 `norm_out = next_gamma * (residual - mean) * inv_std + next_beta`。
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn linear_resadd_preln_fused_aligned(
    weight: &[f32],
    bias: &[f32],
    input: &[f32],
    residual: &mut [f32],
    next_gamma: &[f32],
    next_beta: &[f32],
    norm_out: &mut [f32],
    padded_in_dim: usize,
    out_dim: usize,
) {
    debug_assert_eq!(padded_in_dim % 16, 0);
    debug_assert_eq!(weight.len(), out_dim * padded_in_dim);
    debug_assert_eq!(bias.len(), out_dim);
    debug_assert_eq!(input.len(), padded_in_dim);
    debug_assert_eq!(residual.len(), out_dim);
    debug_assert_eq!(next_gamma.len(), out_dim);
    debug_assert_eq!(next_beta.len(), out_dim);
    debug_assert_eq!(norm_out.len(), out_dim);

    let mut sum_v = f32x8::ZERO;
    let mut sq_v = f32x8::ZERO;
    let mut sum_tail = 0.0f32;
    let mut sq_tail = 0.0f32;
    let mut o = 0usize;

    while o + 8 <= out_dim {
        let delta = f32x8::from_array(dot8_aligned(weight, bias, input, padded_in_dim, o));
        let cur = f32x8::from_array(residual[o..o + 8].try_into().unwrap());
        let updated = cur + delta;
        residual[o..o + 8].copy_from_slice(&updated.to_array());
        sum_v += updated;
        sq_v = updated.mul_add(updated, sq_v);
        o += 8;
    }
    while o < out_dim {
        let updated = residual[o] + dot1_aligned(weight, bias, input, padded_in_dim, o);
        residual[o] = updated;
        sum_tail += updated;
        sq_tail += updated * updated;
        o += 1;
    }

    let inv_n = 1.0 / out_dim as f32;
    let mean = (sum_v.reduce_add() + sum_tail) * inv_n;
    let var = ((sq_v.reduce_add() + sq_tail) * inv_n - mean * mean).max(0.0);
    let inv_std = (var + LAYER_NORM_EPS).sqrt().recip();
    apply_layer_norm_from_stats(residual, next_gamma, next_beta, norm_out, mean, inv_std);
}

/// 纯安全 FP32 微批 GEMM（`B = 4`，输入维度按 16 宽对齐）：
/// 对 4 路输入同时计算 `outputs[b][o] = bias[o] + dot(weight[o], inputs[b])`，
/// 复用每次权重读取 4× 以突破 L2/L3 带宽墙：
/// - `avx512f`：`4 行 × 4 批 = 16 ZMM` 累加器（零溢出）
/// - `avx2`：`2 行 × 4 批 = 8 YMM` 累加器（零溢出）
/// - 其余（SSE2 / NEON）：`2 行 × 4 批 = 8 XMM/V` 累加器（零溢出）
#[inline]
pub fn linear_forward_batch4_aligned(
    weight: &[f32],
    bias: &[f32],
    inputs: [&[f32]; 4],
    outputs: [&mut [f32]; 4],
    padded_in_dim: usize,
    out_dim: usize,
) {
    debug_assert_eq!(padded_in_dim % 16, 0);
    debug_assert_eq!(weight.len(), out_dim * padded_in_dim);
    debug_assert_eq!(bias.len(), out_dim);
    for b in 0..4 {
        debug_assert_eq!(inputs[b].len(), padded_in_dim);
        debug_assert_eq!(outputs[b].len(), out_dim);
    }

    let x0_s = inputs[0];
    let x1_s = inputs[1];
    let x2_s = inputs[2];
    let x3_s = inputs[3];

    #[cfg(target_feature = "avx512f")]
    {
        let mut o = 0usize;
        while o + 4 <= out_dim {
            let r0 = &weight[o * padded_in_dim..(o + 1) * padded_in_dim];
            let r1 = &weight[(o + 1) * padded_in_dim..(o + 2) * padded_in_dim];
            let r2 = &weight[(o + 2) * padded_in_dim..(o + 3) * padded_in_dim];
            let r3 = &weight[(o + 3) * padded_in_dim..(o + 4) * padded_in_dim];

            let mut a0 = [f32x16::ZERO; 4];
            let mut a1 = [f32x16::ZERO; 4];
            let mut a2 = [f32x16::ZERO; 4];
            let mut a3 = [f32x16::ZERO; 4];

            let mut k = 0usize;
            while k < padded_in_dim {
                let x0 = f32x16::from_array(x0_s[k..k + 16].try_into().unwrap());
                let x1 = f32x16::from_array(x1_s[k..k + 16].try_into().unwrap());
                let x2 = f32x16::from_array(x2_s[k..k + 16].try_into().unwrap());
                let x3 = f32x16::from_array(x3_s[k..k + 16].try_into().unwrap());

                let w0 = f32x16::from_array(r0[k..k + 16].try_into().unwrap());
                let w1 = f32x16::from_array(r1[k..k + 16].try_into().unwrap());
                let w2 = f32x16::from_array(r2[k..k + 16].try_into().unwrap());
                let w3 = f32x16::from_array(r3[k..k + 16].try_into().unwrap());

                a0[0] = w0.mul_add(x0, a0[0]);
                a0[1] = w0.mul_add(x1, a0[1]);
                a0[2] = w0.mul_add(x2, a0[2]);
                a0[3] = w0.mul_add(x3, a0[3]);

                a1[0] = w1.mul_add(x0, a1[0]);
                a1[1] = w1.mul_add(x1, a1[1]);
                a1[2] = w1.mul_add(x2, a1[2]);
                a1[3] = w1.mul_add(x3, a1[3]);

                a2[0] = w2.mul_add(x0, a2[0]);
                a2[1] = w2.mul_add(x1, a2[1]);
                a2[2] = w2.mul_add(x2, a2[2]);
                a2[3] = w2.mul_add(x3, a2[3]);

                a3[0] = w3.mul_add(x0, a3[0]);
                a3[1] = w3.mul_add(x1, a3[1]);
                a3[2] = w3.mul_add(x2, a3[2]);
                a3[3] = w3.mul_add(x3, a3[3]);
                k += 16;
            }
            for bi in 0..4 {
                outputs[bi][o] = bias[o] + a0[bi].reduce_add();
                outputs[bi][o + 1] = bias[o + 1] + a1[bi].reduce_add();
                outputs[bi][o + 2] = bias[o + 2] + a2[bi].reduce_add();
                outputs[bi][o + 3] = bias[o + 3] + a3[bi].reduce_add();
            }
            o += 4;
        }
        while o < out_dim {
            let r0 = &weight[o * padded_in_dim..(o + 1) * padded_in_dim];
            let mut a0 = [f32x16::ZERO; 4];
            let mut k = 0usize;
            while k < padded_in_dim {
                let w0 = f32x16::from_array(r0[k..k + 16].try_into().unwrap());
                a0[0] = w0.mul_add(
                    f32x16::from_array(x0_s[k..k + 16].try_into().unwrap()),
                    a0[0],
                );
                a0[1] = w0.mul_add(
                    f32x16::from_array(x1_s[k..k + 16].try_into().unwrap()),
                    a0[1],
                );
                a0[2] = w0.mul_add(
                    f32x16::from_array(x2_s[k..k + 16].try_into().unwrap()),
                    a0[2],
                );
                a0[3] = w0.mul_add(
                    f32x16::from_array(x3_s[k..k + 16].try_into().unwrap()),
                    a0[3],
                );
                k += 16;
            }
            for bi in 0..4 {
                outputs[bi][o] = bias[o] + a0[bi].reduce_add();
            }
            o += 1;
        }
    }

    #[cfg(all(not(target_feature = "avx512f"), target_feature = "avx2"))]
    {
        let mut o = 0usize;
        while o + 2 <= out_dim {
            let r0 = &weight[o * padded_in_dim..(o + 1) * padded_in_dim];
            let r1 = &weight[(o + 1) * padded_in_dim..(o + 2) * padded_in_dim];

            let mut a0 = [f32x8::ZERO; 4];
            let mut a1 = [f32x8::ZERO; 4];

            let mut k = 0usize;
            while k < padded_in_dim {
                let x0 = f32x8::from_array(x0_s[k..k + 8].try_into().unwrap());
                let x1 = f32x8::from_array(x1_s[k..k + 8].try_into().unwrap());
                let x2 = f32x8::from_array(x2_s[k..k + 8].try_into().unwrap());
                let x3 = f32x8::from_array(x3_s[k..k + 8].try_into().unwrap());

                let w0 = f32x8::from_array(r0[k..k + 8].try_into().unwrap());
                let w1 = f32x8::from_array(r1[k..k + 8].try_into().unwrap());

                a0[0] = w0.mul_add(x0, a0[0]);
                a0[1] = w0.mul_add(x1, a0[1]);
                a0[2] = w0.mul_add(x2, a0[2]);
                a0[3] = w0.mul_add(x3, a0[3]);

                a1[0] = w1.mul_add(x0, a1[0]);
                a1[1] = w1.mul_add(x1, a1[1]);
                a1[2] = w1.mul_add(x2, a1[2]);
                a1[3] = w1.mul_add(x3, a1[3]);
                k += 8;
            }
            for bi in 0..4 {
                outputs[bi][o] = bias[o] + a0[bi].reduce_add();
                outputs[bi][o + 1] = bias[o + 1] + a1[bi].reduce_add();
            }
            o += 2;
        }
        while o < out_dim {
            let r0 = &weight[o * padded_in_dim..(o + 1) * padded_in_dim];
            let mut a0 = [f32x8::ZERO; 4];
            let mut k = 0usize;
            while k < padded_in_dim {
                let w0 = f32x8::from_array(r0[k..k + 8].try_into().unwrap());
                a0[0] = w0.mul_add(f32x8::from_array(x0_s[k..k + 8].try_into().unwrap()), a0[0]);
                a0[1] = w0.mul_add(f32x8::from_array(x1_s[k..k + 8].try_into().unwrap()), a0[1]);
                a0[2] = w0.mul_add(f32x8::from_array(x2_s[k..k + 8].try_into().unwrap()), a0[2]);
                a0[3] = w0.mul_add(f32x8::from_array(x3_s[k..k + 8].try_into().unwrap()), a0[3]);
                k += 8;
            }
            for bi in 0..4 {
                outputs[bi][o] = bias[o] + a0[bi].reduce_add();
            }
            o += 1;
        }
    }

    #[cfg(not(any(target_feature = "avx512f", target_feature = "avx2")))]
    {
        let mut o = 0usize;
        while o + 2 <= out_dim {
            let r0 = &weight[o * padded_in_dim..(o + 1) * padded_in_dim];
            let r1 = &weight[(o + 1) * padded_in_dim..(o + 2) * padded_in_dim];

            let mut a0 = [f32x4::ZERO; 4];
            let mut a1 = [f32x4::ZERO; 4];

            let mut k = 0usize;
            while k < padded_in_dim {
                let x0 = f32x4::from_array(x0_s[k..k + 4].try_into().unwrap());
                let x1 = f32x4::from_array(x1_s[k..k + 4].try_into().unwrap());
                let x2 = f32x4::from_array(x2_s[k..k + 4].try_into().unwrap());
                let x3 = f32x4::from_array(x3_s[k..k + 4].try_into().unwrap());

                let w0 = f32x4::from_array(r0[k..k + 4].try_into().unwrap());
                let w1 = f32x4::from_array(r1[k..k + 4].try_into().unwrap());

                a0[0] = w0.mul_add(x0, a0[0]);
                a0[1] = w0.mul_add(x1, a0[1]);
                a0[2] = w0.mul_add(x2, a0[2]);
                a0[3] = w0.mul_add(x3, a0[3]);

                a1[0] = w1.mul_add(x0, a1[0]);
                a1[1] = w1.mul_add(x1, a1[1]);
                a1[2] = w1.mul_add(x2, a1[2]);
                a1[3] = w1.mul_add(x3, a1[3]);
                k += 4;
            }
            for bi in 0..4 {
                outputs[bi][o] = bias[o] + a0[bi].reduce_add();
                outputs[bi][o + 1] = bias[o + 1] + a1[bi].reduce_add();
            }
            o += 2;
        }
        while o < out_dim {
            let r0 = &weight[o * padded_in_dim..(o + 1) * padded_in_dim];
            let mut a0 = [f32x4::ZERO; 4];
            let mut k = 0usize;
            while k < padded_in_dim {
                let w0 = f32x4::from_array(r0[k..k + 4].try_into().unwrap());
                a0[0] = w0.mul_add(f32x4::from_array(x0_s[k..k + 4].try_into().unwrap()), a0[0]);
                a0[1] = w0.mul_add(f32x4::from_array(x1_s[k..k + 4].try_into().unwrap()), a0[1]);
                a0[2] = w0.mul_add(f32x4::from_array(x2_s[k..k + 4].try_into().unwrap()), a0[2]);
                a0[3] = w0.mul_add(f32x4::from_array(x3_s[k..k + 4].try_into().unwrap()), a0[3]);
                k += 4;
            }
            for bi in 0..4 {
                outputs[bi][o] = bias[o] + a0[bi].reduce_add();
            }
            o += 1;
        }
    }
}

/// Vectorized elementwise `dst[i] += src[i]`.
#[inline]
pub fn add_assign_slice_simd(dst: &mut [f32], src: &[f32]) {
    debug_assert_eq!(dst.len(), src.len());
    let n = dst.len();
    let mut i = 0usize;
    #[cfg(target_feature = "avx512f")]
    while i + 16 <= n {
        let a = f32x16::from_array(dst[i..i + 16].try_into().unwrap());
        let b = f32x16::from_array(src[i..i + 16].try_into().unwrap());
        dst[i..i + 16].copy_from_slice(&(a + b).to_array());
        i += 16;
    }
    #[cfg(any(target_feature = "avx512f", target_feature = "avx2"))]
    while i + 8 <= n {
        let a = f32x8::from_array(dst[i..i + 8].try_into().unwrap());
        let b = f32x8::from_array(src[i..i + 8].try_into().unwrap());
        dst[i..i + 8].copy_from_slice(&(a + b).to_array());
        i += 8;
    }
    while i + 4 <= n {
        let a = f32x4::from_array(dst[i..i + 4].try_into().unwrap());
        let b = f32x4::from_array(src[i..i + 4].try_into().unwrap());
        dst[i..i + 4].copy_from_slice(&(a + b).to_array());
        i += 4;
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
    let mut i = 0usize;
    #[cfg(target_feature = "avx512f")]
    while i + 16 <= n {
        let av = f32x16::from_array(a[i..i + 16].try_into().unwrap());
        let bv = f32x16::from_array(b[i..i + 16].try_into().unwrap());
        dst[i..i + 16].copy_from_slice(&(av + bv).to_array());
        i += 16;
    }
    #[cfg(any(target_feature = "avx512f", target_feature = "avx2"))]
    while i + 8 <= n {
        let av = f32x8::from_array(a[i..i + 8].try_into().unwrap());
        let bv = f32x8::from_array(b[i..i + 8].try_into().unwrap());
        dst[i..i + 8].copy_from_slice(&(av + bv).to_array());
        i += 8;
    }
    while i + 4 <= n {
        let av = f32x4::from_array(a[i..i + 4].try_into().unwrap());
        let bv = f32x4::from_array(b[i..i + 4].try_into().unwrap());
        dst[i..i + 4].copy_from_slice(&(av + bv).to_array());
        i += 4;
    }
    while i < n {
        dst[i] = a[i] + b[i];
        i += 1;
    }
}

// ============================================================================
// Pure-safe Packed [out_tiles][padded_in_dim][16] Micro-Batch GEMM Kernels
// ============================================================================

const PACKED_MAX_STACK_IN_DIM: usize = 512;

/// 将行主序 `[out_dim, padded_in_dim]` 权重重排为 `[out_tiles][padded_in_dim][16]`
/// （`out_tiles = out_dim.div_ceil(16)`），消除微批 GEMM 中的全部水平归约。
pub fn pack_weight_o16(row_major_w: &[f32], out_dim: usize, padded_in_dim: usize) -> Vec<f32> {
    debug_assert_eq!(row_major_w.len(), out_dim * padded_in_dim);
    let out_tiles = out_dim.div_ceil(16);
    let mut packed = vec![0.0f32; out_tiles * padded_in_dim * 16];
    let tile_stride = padded_in_dim * 16;

    for t in 0..out_tiles {
        let tile_base = t * tile_stride;
        let o_base = t * 16;
        let valid_lanes = (out_dim - o_base).min(16);
        for k in 0..padded_in_dim {
            let dst = tile_base + k * 16;
            for lane in 0..valid_lanes {
                packed[dst + lane] = row_major_w[(o_base + lane) * padded_in_dim + k];
            }
        }
    }
    packed
}

#[cfg(target_feature = "avx512f")]
#[inline(always)]
fn load_bias_o16_avx512(bias: &[f32], o: usize, out_dim: usize) -> f32x16 {
    if o + 16 <= out_dim {
        f32x16::from_array(bias[o..o + 16].try_into().unwrap())
    } else {
        let mut arr = [0.0f32; 16];
        let rem = out_dim - o;
        arr[..rem].copy_from_slice(&bias[o..out_dim]);
        f32x16::from_array(arr)
    }
}

#[cfg(all(not(target_feature = "avx512f"), target_feature = "avx2"))]
#[inline(always)]
fn load_bias_o8_avx2(bias: &[f32], o: usize, out_dim: usize) -> f32x8 {
    if o + 8 <= out_dim {
        f32x8::from_array(bias[o..o + 8].try_into().unwrap())
    } else if o < out_dim {
        let mut arr = [0.0f32; 8];
        let rem = out_dim - o;
        arr[..rem].copy_from_slice(&bias[o..out_dim]);
        f32x8::from_array(arr)
    } else {
        f32x8::ZERO
    }
}

#[cfg(not(any(target_feature = "avx512f", target_feature = "avx2")))]
#[inline(always)]
fn load_bias_o4_fallback(bias: &[f32], o: usize, out_dim: usize) -> f32x4 {
    if o + 4 <= out_dim {
        f32x4::from_array(bias[o..o + 4].try_into().unwrap())
    } else if o < out_dim {
        let mut arr = [0.0f32; 4];
        let rem = out_dim - o;
        arr[..rem].copy_from_slice(&bias[o..out_dim]);
        f32x4::from_array(arr)
    } else {
        f32x4::ZERO
    }
}

#[inline]
fn linear_packed_batch_o16_with_xt<const B: usize, const SILU: bool>(
    packed_w: &[f32],
    bias: &[f32],
    x_t: &[[f32; B]],
    outputs: &mut [&mut [f32]; B],
    padded_in_dim: usize,
    out_dim: usize,
) {
    let out_tiles = out_dim.div_ceil(16);
    let tile_stride = padded_in_dim * 16;

    #[cfg(target_feature = "avx512f")]
    {
        let mut t = 0usize;
        if B <= 8 {
            while t + 2 <= out_tiles {
                let o0 = t * 16;
                let o1 = (t + 1) * 16;
                let b0 = load_bias_o16_avx512(bias, o0, out_dim);
                let b1 = load_bias_o16_avx512(bias, o1, out_dim);
                let mut a0 = [b0; B];
                let mut a1 = [b1; B];
                let w0_s = &packed_w[t * tile_stride..(t + 1) * tile_stride];
                let w1_s = &packed_w[(t + 1) * tile_stride..(t + 2) * tile_stride];

                for (w0c, (w1c, xk)) in w0_s
                    .chunks_exact(16)
                    .zip(w1_s.chunks_exact(16).zip(x_t[..padded_in_dim].iter()))
                {
                    let w0 = f32x16::from_array(w0c.try_into().unwrap());
                    let w1 = f32x16::from_array(w1c.try_into().unwrap());
                    for b in 0..B {
                        let xv = f32x16::splat(xk[b]);
                        a0[b] = w0.mul_add(xv, a0[b]);
                        a1[b] = w1.mul_add(xv, a1[b]);
                    }
                }

                let rem1 = out_dim - o1;
                if rem1 >= 16 {
                    for b in 0..B {
                        let v0 = if SILU { silu_f32x16(a0[b]) } else { a0[b] };
                        let v1 = if SILU { silu_f32x16(a1[b]) } else { a1[b] };
                        outputs[b][o0..o0 + 16].copy_from_slice(&v0.to_array());
                        outputs[b][o1..o1 + 16].copy_from_slice(&v1.to_array());
                    }
                } else {
                    for b in 0..B {
                        let v0 = if SILU { silu_f32x16(a0[b]) } else { a0[b] };
                        let v1 = if SILU { silu_f32x16(a1[b]) } else { a1[b] };
                        let arr1 = v1.to_array();
                        outputs[b][o0..o0 + 16].copy_from_slice(&v0.to_array());
                        outputs[b][o1..out_dim].copy_from_slice(&arr1[..rem1]);
                    }
                }
                t += 2;
            }
        }

        while t < out_tiles {
            let o0 = t * 16;
            let b0 = load_bias_o16_avx512(bias, o0, out_dim);
            let mut a0 = [b0; B];
            let w0_s = &packed_w[t * tile_stride..(t + 1) * tile_stride];

            for (w0c, xk) in w0_s.chunks_exact(16).zip(x_t[..padded_in_dim].iter()) {
                let w0 = f32x16::from_array(w0c.try_into().unwrap());
                for b in 0..B {
                    a0[b] = w0.mul_add(f32x16::splat(xk[b]), a0[b]);
                }
            }

            let rem0 = out_dim - o0;
            if rem0 >= 16 {
                for b in 0..B {
                    let v0 = if SILU { silu_f32x16(a0[b]) } else { a0[b] };
                    outputs[b][o0..o0 + 16].copy_from_slice(&v0.to_array());
                }
            } else {
                for b in 0..B {
                    let v0 = if SILU { silu_f32x16(a0[b]) } else { a0[b] };
                    let arr0 = v0.to_array();
                    outputs[b][o0..out_dim].copy_from_slice(&arr0[..rem0]);
                }
            }
            t += 1;
        }
    }

    #[cfg(all(not(target_feature = "avx512f"), target_feature = "avx2"))]
    {
        for t in 0..out_tiles {
            let w_s = &packed_w[t * tile_stride..(t + 1) * tile_stride];
            let o_lo = t * 16;
            let o_hi = o_lo + 8;

            if B <= 4 {
                // 2 half-tiles × B <= 8 YMM accumulators (zero spills on 16-YMM AVX2).
                let b_lo = load_bias_o8_avx2(bias, o_lo, out_dim);
                let b_hi = load_bias_o8_avx2(bias, o_hi, out_dim);
                let mut a_lo = [b_lo; B];
                let mut a_hi = [b_hi; B];

                for (wc, xk) in w_s.chunks_exact(16).zip(x_t[..padded_in_dim].iter()) {
                    let w_lo = f32x8::from_array(wc[0..8].try_into().unwrap());
                    let w_hi = f32x8::from_array(wc[8..16].try_into().unwrap());
                    for b in 0..B {
                        let xv = f32x8::splat(xk[b]);
                        a_lo[b] = w_lo.mul_add(xv, a_lo[b]);
                        a_hi[b] = w_hi.mul_add(xv, a_hi[b]);
                    }
                }

                let rem_lo = out_dim.saturating_sub(o_lo).min(8);
                let rem_hi = out_dim.saturating_sub(o_hi).min(8);
                for b in 0..B {
                    let v_lo = if SILU { silu_f32x8(a_lo[b]) } else { a_lo[b] };
                    let arr_lo = v_lo.to_array();
                    outputs[b][o_lo..o_lo + rem_lo].copy_from_slice(&arr_lo[..rem_lo]);
                    if rem_hi > 0 {
                        let v_hi = if SILU { silu_f32x8(a_hi[b]) } else { a_hi[b] };
                        let arr_hi = v_hi.to_array();
                        outputs[b][o_hi..o_hi + rem_hi].copy_from_slice(&arr_hi[..rem_hi]);
                    }
                }
            } else {
                // 1 half-tile (8 outputs) per pass in batch chunks of <= 8: <= 8 YMM accumulators (zero spills).
                for half in 0..2usize {
                    let o_base = o_lo + half * 8;
                    if o_base >= out_dim {
                        break;
                    }
                    let rem = (out_dim - o_base).min(8);
                    let lane_off = half * 8;
                    let b_vec = load_bias_o8_avx2(bias, o_base, out_dim);
                    let mut b0 = 0usize;
                    while b0 < B {
                        let chunk = (B - b0).min(8);
                        let mut acc = [b_vec; 8];
                        for (wc, xk) in w_s.chunks_exact(16).zip(x_t[..padded_in_dim].iter()) {
                            let wv =
                                f32x8::from_array(wc[lane_off..lane_off + 8].try_into().unwrap());
                            for j in 0..chunk {
                                acc[j] = wv.mul_add(f32x8::splat(xk[b0 + j]), acc[j]);
                            }
                        }
                        for j in 0..chunk {
                            let v = if SILU { silu_f32x8(acc[j]) } else { acc[j] };
                            let arr = v.to_array();
                            outputs[b0 + j][o_base..o_base + rem].copy_from_slice(&arr[..rem]);
                        }
                        b0 += chunk;
                    }
                }
            }
        }
    }

    #[cfg(not(any(target_feature = "avx512f", target_feature = "avx2")))]
    {
        for t in 0..out_tiles {
            let w_s = &packed_w[t * tile_stride..(t + 1) * tile_stride];
            let o_tile = t * 16;

            for q in 0..4usize {
                let o_base = o_tile + q * 4;
                if o_base >= out_dim {
                    break;
                }
                let rem = (out_dim - o_base).min(4);
                let lane_off = q * 4;
                let b_vec = load_bias_o4_fallback(bias, o_base, out_dim);
                let mut b0 = 0usize;
                while b0 < B {
                    let chunk = (B - b0).min(8);
                    let mut acc = [b_vec; 8];
                    for (wc, xk) in w_s.chunks_exact(16).zip(x_t[..padded_in_dim].iter()) {
                        let wv = f32x4::from_array(wc[lane_off..lane_off + 4].try_into().unwrap());
                        for j in 0..chunk {
                            acc[j] = wv.mul_add(f32x4::splat(xk[b0 + j]), acc[j]);
                        }
                    }
                    for j in 0..chunk {
                        let v = if SILU { silu_f32x4(acc[j]) } else { acc[j] };
                        let arr = v.to_array();
                        outputs[b0 + j][o_base..o_base + rem].copy_from_slice(&arr[..rem]);
                    }
                    b0 += chunk;
                }
            }
        }
    }
}

#[inline]
fn linear_packed_batch_o16_impl<const B: usize, const SILU: bool>(
    packed_w: &[f32],
    bias: &[f32],
    inputs: &[&[f32]; B],
    outputs: &mut [&mut [f32]; B],
    padded_in_dim: usize,
    out_dim: usize,
) {
    debug_assert_eq!(packed_w.len(), out_dim.div_ceil(16) * padded_in_dim * 16);
    debug_assert!(bias.len() >= out_dim);
    for b in 0..B {
        debug_assert!(inputs[b].len() <= padded_in_dim);
        debug_assert_eq!(outputs[b].len(), out_dim);
    }

    if padded_in_dim <= PACKED_MAX_STACK_IN_DIM {
        let mut x_t = [[0.0f32; B]; PACKED_MAX_STACK_IN_DIM];
        for b in 0..B {
            let src = inputs[b];
            for (xk, &val) in x_t[..src.len()].iter_mut().zip(src.iter()) {
                xk[b] = val;
            }
        }
        linear_packed_batch_o16_with_xt::<B, SILU>(
            packed_w,
            bias,
            &x_t[..padded_in_dim],
            outputs,
            padded_in_dim,
            out_dim,
        );
    } else {
        let mut x_t = vec![[0.0f32; B]; padded_in_dim];
        for b in 0..B {
            let src = inputs[b];
            for (xk, &val) in x_t[..src.len()].iter_mut().zip(src.iter()) {
                xk[b] = val;
            }
        }
        linear_packed_batch_o16_with_xt::<B, SILU>(
            packed_w,
            bias,
            &x_t,
            outputs,
            padded_in_dim,
            out_dim,
        );
    }
}

/// 纯安全目标自适应 Packed `[out_tiles][padded_in_dim][16]` 多批线性层：
/// `outputs[b] = W * inputs[b] + bias`（零水平归约、全平台零溢出）。
#[inline]
pub fn linear_packed_batch_o16<const B: usize>(
    packed_w: &[f32],
    bias: &[f32],
    inputs: &[&[f32]; B],
    outputs: &mut [&mut [f32]; B],
    padded_in_dim: usize,
    out_dim: usize,
) {
    linear_packed_batch_o16_impl::<B, false>(
        packed_w,
        bias,
        inputs,
        outputs,
        padded_in_dim,
        out_dim,
    );
}

/// 纯安全目标自适应 Packed `[out_tiles][padded_in_dim][16]` 融合 `Linear + SiLU` 多批内核：
/// `outputs[b] = SiLU(W * inputs[b] + bias)`（寄存器内直出 SiLU，零水平归约、全平台零溢出）。
#[inline]
pub fn linear_packed_batch_o16_silu<const B: usize>(
    packed_w: &[f32],
    bias: &[f32],
    inputs: &[&[f32]; B],
    outputs: &mut [&mut [f32]; B],
    padded_in_dim: usize,
    out_dim: usize,
) {
    linear_packed_batch_o16_impl::<B, true>(
        packed_w,
        bias,
        inputs,
        outputs,
        padded_in_dim,
        out_dim,
    );
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn linear_packed_batch_o16_preln_with_xt<const B: usize, const RESADD: bool>(
    packed_w: &[f32],
    bias: &[f32],
    x_t: &[[f32; B]],
    hidden: &mut [&mut [f32]; B],
    gammas: &[&[f32]; B],
    betas: &[&[f32]; B],
    norm_out: &mut [&mut [f32]; B],
    padded_in_dim: usize,
    out_dim: usize,
) {
    let out_tiles = out_dim.div_ceil(16);
    let tile_stride = padded_in_dim * 16;

    let mut sums = [0.0f32; B];
    let mut sum_sqs = [0.0f32; B];

    #[cfg(target_feature = "avx512f")]
    {
        let mut sum_v = [f32x16::ZERO; B];
        let mut sq_v = [f32x16::ZERO; B];
        let mut t = 0usize;

        if B <= 8 {
            while t + 2 <= out_tiles {
                let o0 = t * 16;
                let o1 = (t + 1) * 16;
                let b0 = load_bias_o16_avx512(bias, o0, out_dim);
                let b1 = load_bias_o16_avx512(bias, o1, out_dim);
                let mut a0 = [b0; B];
                let mut a1 = [b1; B];
                let w0_s = &packed_w[t * tile_stride..(t + 1) * tile_stride];
                let w1_s = &packed_w[(t + 1) * tile_stride..(t + 2) * tile_stride];

                for (w0c, (w1c, xk)) in w0_s
                    .chunks_exact(16)
                    .zip(w1_s.chunks_exact(16).zip(x_t[..padded_in_dim].iter()))
                {
                    let w0 = f32x16::from_array(w0c.try_into().unwrap());
                    let w1 = f32x16::from_array(w1c.try_into().unwrap());
                    for b in 0..B {
                        let xv = f32x16::splat(xk[b]);
                        a0[b] = w0.mul_add(xv, a0[b]);
                        a1[b] = w1.mul_add(xv, a1[b]);
                    }
                }

                let rem1 = out_dim - o1;
                if rem1 >= 16 {
                    for b in 0..B {
                        let v0 = if RESADD {
                            f32x16::from_array(hidden[b][o0..o0 + 16].try_into().unwrap()) + a0[b]
                        } else {
                            a0[b]
                        };
                        let v1 = if RESADD {
                            f32x16::from_array(hidden[b][o1..o1 + 16].try_into().unwrap()) + a1[b]
                        } else {
                            a1[b]
                        };
                        hidden[b][o0..o0 + 16].copy_from_slice(&v0.to_array());
                        hidden[b][o1..o1 + 16].copy_from_slice(&v1.to_array());
                        sum_v[b] += v0 + v1;
                        sq_v[b] = v0.mul_add(v0, sq_v[b]);
                        sq_v[b] = v1.mul_add(v1, sq_v[b]);
                    }
                } else {
                    for b in 0..B {
                        let v0 = if RESADD {
                            f32x16::from_array(hidden[b][o0..o0 + 16].try_into().unwrap()) + a0[b]
                        } else {
                            a0[b]
                        };
                        hidden[b][o0..o0 + 16].copy_from_slice(&v0.to_array());
                        sum_v[b] += v0;
                        sq_v[b] = v0.mul_add(v0, sq_v[b]);

                        let arr1 = a1[b].to_array();
                        for j in 0..rem1 {
                            let val = if RESADD {
                                hidden[b][o1 + j] + arr1[j]
                            } else {
                                arr1[j]
                            };
                            hidden[b][o1 + j] = val;
                            sums[b] += val;
                            sum_sqs[b] += val * val;
                        }
                    }
                }
                t += 2;
            }
        }

        while t < out_tiles {
            let o0 = t * 16;
            let b0 = load_bias_o16_avx512(bias, o0, out_dim);
            let mut a0 = [b0; B];
            let w0_s = &packed_w[t * tile_stride..(t + 1) * tile_stride];

            for (w0c, xk) in w0_s.chunks_exact(16).zip(x_t[..padded_in_dim].iter()) {
                let w0 = f32x16::from_array(w0c.try_into().unwrap());
                for b in 0..B {
                    a0[b] = w0.mul_add(f32x16::splat(xk[b]), a0[b]);
                }
            }

            let rem0 = out_dim - o0;
            if rem0 >= 16 {
                for b in 0..B {
                    let v0 = if RESADD {
                        f32x16::from_array(hidden[b][o0..o0 + 16].try_into().unwrap()) + a0[b]
                    } else {
                        a0[b]
                    };
                    hidden[b][o0..o0 + 16].copy_from_slice(&v0.to_array());
                    sum_v[b] += v0;
                    sq_v[b] = v0.mul_add(v0, sq_v[b]);
                }
            } else {
                for b in 0..B {
                    let arr0 = a0[b].to_array();
                    for j in 0..rem0 {
                        let val = if RESADD {
                            hidden[b][o0 + j] + arr0[j]
                        } else {
                            arr0[j]
                        };
                        hidden[b][o0 + j] = val;
                        sums[b] += val;
                        sum_sqs[b] += val * val;
                    }
                }
            }
            t += 1;
        }

        for b in 0..B {
            sums[b] += sum_v[b].reduce_add();
            sum_sqs[b] += sq_v[b].reduce_add();
        }
    }

    #[cfg(all(not(target_feature = "avx512f"), target_feature = "avx2"))]
    {
        let mut sum_v = [f32x8::ZERO; B];
        let mut sq_v = [f32x8::ZERO; B];

        for t in 0..out_tiles {
            let w_s = &packed_w[t * tile_stride..(t + 1) * tile_stride];
            let o_lo = t * 16;
            let o_hi = o_lo + 8;

            if B <= 4 {
                let b_lo = load_bias_o8_avx2(bias, o_lo, out_dim);
                let b_hi = load_bias_o8_avx2(bias, o_hi, out_dim);
                let mut a_lo = [b_lo; B];
                let mut a_hi = [b_hi; B];

                for (wc, xk) in w_s.chunks_exact(16).zip(x_t[..padded_in_dim].iter()) {
                    let w_lo = f32x8::from_array(wc[0..8].try_into().unwrap());
                    let w_hi = f32x8::from_array(wc[8..16].try_into().unwrap());
                    for b in 0..B {
                        let xv = f32x8::splat(xk[b]);
                        a_lo[b] = w_lo.mul_add(xv, a_lo[b]);
                        a_hi[b] = w_hi.mul_add(xv, a_hi[b]);
                    }
                }

                let rem_lo = out_dim.saturating_sub(o_lo).min(8);
                let rem_hi = out_dim.saturating_sub(o_hi).min(8);
                for b in 0..B {
                    if rem_lo == 8 {
                        let v_lo = if RESADD {
                            f32x8::from_array(hidden[b][o_lo..o_lo + 8].try_into().unwrap())
                                + a_lo[b]
                        } else {
                            a_lo[b]
                        };
                        hidden[b][o_lo..o_lo + 8].copy_from_slice(&v_lo.to_array());
                        sum_v[b] += v_lo;
                        sq_v[b] = v_lo.mul_add(v_lo, sq_v[b]);
                    } else {
                        let arr = a_lo[b].to_array();
                        for j in 0..rem_lo {
                            let val = if RESADD {
                                hidden[b][o_lo + j] + arr[j]
                            } else {
                                arr[j]
                            };
                            hidden[b][o_lo + j] = val;
                            sums[b] += val;
                            sum_sqs[b] += val * val;
                        }
                    }

                    if rem_hi == 8 {
                        let v_hi = if RESADD {
                            f32x8::from_array(hidden[b][o_hi..o_hi + 8].try_into().unwrap())
                                + a_hi[b]
                        } else {
                            a_hi[b]
                        };
                        hidden[b][o_hi..o_hi + 8].copy_from_slice(&v_hi.to_array());
                        sum_v[b] += v_hi;
                        sq_v[b] = v_hi.mul_add(v_hi, sq_v[b]);
                    } else if rem_hi > 0 {
                        let arr = a_hi[b].to_array();
                        for j in 0..rem_hi {
                            let val = if RESADD {
                                hidden[b][o_hi + j] + arr[j]
                            } else {
                                arr[j]
                            };
                            hidden[b][o_hi + j] = val;
                            sums[b] += val;
                            sum_sqs[b] += val * val;
                        }
                    }
                }
            } else {
                for half in 0..2usize {
                    let o_base = o_lo + half * 8;
                    if o_base >= out_dim {
                        break;
                    }
                    let rem = (out_dim - o_base).min(8);
                    let lane_off = half * 8;
                    let b_vec = load_bias_o8_avx2(bias, o_base, out_dim);
                    let mut b0 = 0usize;
                    while b0 < B {
                        let chunk = (B - b0).min(8);
                        let mut acc = [b_vec; 8];
                        for (wc, xk) in w_s.chunks_exact(16).zip(x_t[..padded_in_dim].iter()) {
                            let wv =
                                f32x8::from_array(wc[lane_off..lane_off + 8].try_into().unwrap());
                            for j in 0..chunk {
                                acc[j] = wv.mul_add(f32x8::splat(xk[b0 + j]), acc[j]);
                            }
                        }
                        if rem == 8 {
                            for (j, &acc_j) in acc.iter().enumerate().take(chunk) {
                                let bi = b0 + j;
                                let v = if RESADD {
                                    f32x8::from_array(
                                        hidden[bi][o_base..o_base + 8].try_into().unwrap(),
                                    ) + acc_j
                                } else {
                                    acc_j
                                };
                                hidden[bi][o_base..o_base + 8].copy_from_slice(&v.to_array());
                                sum_v[bi] += v;
                                sq_v[bi] = v.mul_add(v, sq_v[bi]);
                            }
                        } else {
                            for (j, &acc_j) in acc.iter().enumerate().take(chunk) {
                                let bi = b0 + j;
                                let arr = acc_j.to_array();
                                for l in 0..rem {
                                    let val = if RESADD {
                                        hidden[bi][o_base + l] + arr[l]
                                    } else {
                                        arr[l]
                                    };
                                    hidden[bi][o_base + l] = val;
                                    sums[bi] += val;
                                    sum_sqs[bi] += val * val;
                                }
                            }
                        }
                        b0 += chunk;
                    }
                }
            }
        }

        for b in 0..B {
            sums[b] += sum_v[b].reduce_add();
            sum_sqs[b] += sq_v[b].reduce_add();
        }
    }

    #[cfg(not(any(target_feature = "avx512f", target_feature = "avx2")))]
    {
        let mut sum_v = [f32x4::ZERO; B];
        let mut sq_v = [f32x4::ZERO; B];

        for t in 0..out_tiles {
            let w_s = &packed_w[t * tile_stride..(t + 1) * tile_stride];
            let o_tile = t * 16;

            for q in 0..4usize {
                let o_base = o_tile + q * 4;
                if o_base >= out_dim {
                    break;
                }
                let rem = (out_dim - o_base).min(4);
                let lane_off = q * 4;
                let b_vec = load_bias_o4_fallback(bias, o_base, out_dim);
                let mut b0 = 0usize;
                while b0 < B {
                    let chunk = (B - b0).min(8);
                    let mut acc = [b_vec; 8];
                    for (wc, xk) in w_s.chunks_exact(16).zip(x_t[..padded_in_dim].iter()) {
                        let wv = f32x4::from_array(wc[lane_off..lane_off + 4].try_into().unwrap());
                        for j in 0..chunk {
                            acc[j] = wv.mul_add(f32x4::splat(xk[b0 + j]), acc[j]);
                        }
                    }
                    if rem == 4 {
                        for (j, &acc_j) in acc.iter().enumerate().take(chunk) {
                            let bi = b0 + j;
                            let v = if RESADD {
                                f32x4::from_array(
                                    hidden[bi][o_base..o_base + 4].try_into().unwrap(),
                                ) + acc_j
                            } else {
                                acc_j
                            };
                            hidden[bi][o_base..o_base + 4].copy_from_slice(&v.to_array());
                            sum_v[bi] += v;
                            sq_v[bi] = v.mul_add(v, sq_v[bi]);
                        }
                    } else {
                        for (j, &acc_j) in acc.iter().enumerate().take(chunk) {
                            let bi = b0 + j;
                            let arr = acc_j.to_array();
                            for l in 0..rem {
                                let val = if RESADD {
                                    hidden[bi][o_base + l] + arr[l]
                                } else {
                                    arr[l]
                                };
                                hidden[bi][o_base + l] = val;
                                sums[bi] += val;
                                sum_sqs[bi] += val * val;
                            }
                        }
                    }
                    b0 += chunk;
                }
            }
        }

        for b in 0..B {
            sums[b] += sum_v[b].reduce_add();
            sum_sqs[b] += sq_v[b].reduce_add();
        }
    }

    let inv_n = 1.0 / out_dim as f32;
    for b in 0..B {
        let mean = sums[b] * inv_n;
        let var = (sum_sqs[b] * inv_n - mean * mean).max(0.0);
        let inv_std = (var + LAYER_NORM_EPS).sqrt().recip();
        apply_layer_norm_from_stats(hidden[b], gammas[b], betas[b], norm_out[b], mean, inv_std);
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn linear_packed_batch_o16_preln_impl<const B: usize, const RESADD: bool>(
    packed_w: &[f32],
    bias: &[f32],
    inputs: &[&[f32]; B],
    hidden: &mut [&mut [f32]; B],
    gammas: &[&[f32]; B],
    betas: &[&[f32]; B],
    norm_out: &mut [&mut [f32]; B],
    padded_in_dim: usize,
    out_dim: usize,
) {
    debug_assert_eq!(packed_w.len(), out_dim.div_ceil(16) * padded_in_dim * 16);
    debug_assert!(bias.len() >= out_dim);
    for b in 0..B {
        debug_assert!(inputs[b].len() <= padded_in_dim);
        debug_assert_eq!(hidden[b].len(), out_dim);
        debug_assert_eq!(gammas[b].len(), out_dim);
        debug_assert_eq!(betas[b].len(), out_dim);
        debug_assert_eq!(norm_out[b].len(), out_dim);
    }

    if padded_in_dim <= PACKED_MAX_STACK_IN_DIM {
        let mut x_t = [[0.0f32; B]; PACKED_MAX_STACK_IN_DIM];
        for b in 0..B {
            let src = inputs[b];
            for (xk, &val) in x_t[..src.len()].iter_mut().zip(src.iter()) {
                xk[b] = val;
            }
        }
        linear_packed_batch_o16_preln_with_xt::<B, RESADD>(
            packed_w,
            bias,
            &x_t[..padded_in_dim],
            hidden,
            gammas,
            betas,
            norm_out,
            padded_in_dim,
            out_dim,
        );
    } else {
        let mut x_t = vec![[0.0f32; B]; padded_in_dim];
        for b in 0..B {
            let src = inputs[b];
            for (xk, &val) in x_t[..src.len()].iter_mut().zip(src.iter()) {
                xk[b] = val;
            }
        }
        linear_packed_batch_o16_preln_with_xt::<B, RESADD>(
            packed_w,
            bias,
            &x_t,
            hidden,
            gammas,
            betas,
            norm_out,
            padded_in_dim,
            out_dim,
        );
    }
}

/// 纯安全目标自适应 Packed 融合 `Stem + Per-Sample Pre-LN` 多批内核：
/// 支持每路样本独立的 Root-Folded FiLM `(gammas[b], betas[b])`。
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn linear_packed_batch_o16_preln<const B: usize>(
    packed_w: &[f32],
    bias: &[f32],
    inputs: &[&[f32]; B],
    hidden_out: &mut [&mut [f32]; B],
    gammas: &[&[f32]; B],
    betas: &[&[f32]; B],
    norm_out: &mut [&mut [f32]; B],
    padded_in_dim: usize,
    out_dim: usize,
) {
    linear_packed_batch_o16_preln_impl::<B, false>(
        packed_w,
        bias,
        inputs,
        hidden_out,
        gammas,
        betas,
        norm_out,
        padded_in_dim,
        out_dim,
    );
}

/// 纯安全目标自适应 Packed 融合 `Linear + Residual Add + Per-Sample Next Pre-LN` 多批内核：
/// 原地更新 `residual[b] += W * inputs[b] + bias`，同时 1-pass 输出下一块（或 Head）的
/// 独立 FiLM 归一化激活 `norm_out[b]`。
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn linear_packed_batch_o16_resadd_preln<const B: usize>(
    packed_w: &[f32],
    bias: &[f32],
    inputs: &[&[f32]; B],
    residual: &mut [&mut [f32]; B],
    next_gammas: &[&[f32]; B],
    next_betas: &[&[f32]; B],
    norm_out: &mut [&mut [f32]; B],
    padded_in_dim: usize,
    out_dim: usize,
) {
    linear_packed_batch_o16_preln_impl::<B, true>(
        packed_w,
        bias,
        inputs,
        residual,
        next_gammas,
        next_betas,
        norm_out,
        padded_in_dim,
        out_dim,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TestRng(u64);
    impl TestRng {
        fn next_f32(&mut self, scale: f32) -> f32 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            let u = (((z ^ (z >> 31)) >> 40) as f32) / 16_777_216.0;
            (u - 0.5) * 2.0 * scale
        }
        fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
            (0..n).map(|_| self.next_f32(scale)).collect()
        }
    }

    fn linear_scalar(w: &[f32], b: &[f32], x: &[f32], out: &mut [f32], in_d: usize, out_d: usize) {
        for o in 0..out_d {
            let mut acc = b[o] as f64;
            let row = &w[o * in_d..(o + 1) * in_d];
            for k in 0..in_d {
                acc += (row[k] as f64) * (x[k] as f64);
            }
            out[o] = acc as f32;
        }
    }

    fn ln_scalar(x: &[f32], g: &[f32], b: &[f32], out: &mut [f32]) {
        let n = x.len() as f64;
        let mean = x.iter().map(|&v| v as f64).sum::<f64>() / n;
        let var = x
            .iter()
            .map(|&v| {
                let d = v as f64 - mean;
                d * d
            })
            .sum::<f64>()
            / n;
        let inv_std = 1.0 / (var + LAYER_NORM_EPS as f64).sqrt();
        for i in 0..x.len() {
            out[i] = ((g[i] as f64) * ((x[i] as f64 - mean) * inv_std) + (b[i] as f64)) as f32;
        }
    }

    #[test]
    fn fast_exp_and_silu_accuracy_within_1e4_and_2e5() {
        let n = 40_000usize;
        let xs: Vec<f32> = (0..=n)
            .map(|i| -20.0 + 40.0 * (i as f32) / (n as f32))
            .collect();
        let mut out = vec![0.0f32; xs.len()];
        apply_silu_simd(&xs, &mut out);

        let mut max_silu_err = 0.0f64;
        for (&x, &y) in xs.iter().zip(out.iter()) {
            let x64 = x as f64;
            let exact = x64 / (1.0 + (-x64).exp());
            let err = (y as f64 - exact).abs();
            max_silu_err = max_silu_err.max(err);
        }
        assert!(
            max_silu_err < 2e-5,
            "fast SiLU max abs err {max_silu_err:.3e} >= 2e-5"
        );
        assert!(max_silu_err < 1e-4);

        // Also validate fast_exp_f32x16 / x8 / x4 directly on [-16, 16]
        let mut max_exp_rel = 0.0f64;
        for &arr in xs.as_chunks::<16>().0 {
            let v16 = fast_exp_f32x16(f32x16::from_array(arr)).to_array();
            let v8_lo = fast_exp_f32x8(f32x8::from_array(arr[..8].try_into().unwrap())).to_array();
            let v4_lo = fast_exp_f32x4(f32x4::from_array(arr[..4].try_into().unwrap())).to_array();
            for i in 0..16 {
                if i < 8 {
                    assert!((v16[i] - v8_lo[i]).abs() <= 1e-5 * v16[i].abs().max(1.0));
                }
                if i < 4 {
                    assert!((v16[i] - v4_lo[i]).abs() <= 1e-5 * v16[i].abs().max(1.0));
                }
                if arr[i].abs() <= 15.5 {
                    let exact = (arr[i] as f64).exp();
                    let rel = (v16[i] as f64 - exact).abs() / exact;
                    max_exp_rel = max_exp_rel.max(rel);
                }
            }
        }
        assert!(
            max_exp_rel < 1e-5,
            "fast_exp max rel err {max_exp_rel:.3e} >= 1e-5"
        );
    }

    #[test]
    fn adaptive_gemv_aligned_and_unaligned_match_scalar_within_1e5() {
        let mut rng = TestRng(0xA11_CE01);
        for &(in_d, out_d) in &[
            (64usize, 35usize),
            (192, 192),
            (256, 256),
            (384, 384),
            (384, 35),
            (384, 4),
            (128, 13),
        ] {
            let w = rng.vec(out_d * in_d, 0.25);
            let b = rng.vec(out_d, 0.2);
            let x = rng.vec(in_d, 1.0);
            let mut got = vec![0.0f32; out_d];
            let mut ref_out = vec![0.0f32; out_d];
            linear_forward_vec_aligned(&w, &b, &x, &mut got, in_d, out_d);
            linear_scalar(&w, &b, &x, &mut ref_out, in_d, out_d);
            for o in 0..out_d {
                let err = (got[o] - ref_out[o]).abs();
                assert!(
                    err < 1e-5,
                    "aligned GEMV ({in_d}->{out_d}) row {o} err={err:.3e}"
                );
            }
        }

        // Unaligned input dimensions (e.g. EXPV v1..v4: 56, 60, 62, 63, plus 37)
        for &(in_d, out_d) in &[(56usize, 34usize), (63, 192), (37, 19)] {
            let w = rng.vec(out_d * in_d, 0.25);
            let b = rng.vec(out_d, 0.2);
            let x = rng.vec(in_d, 1.0);
            let mut got = vec![0.0f32; out_d];
            let mut ref_out = vec![0.0f32; out_d];
            linear_forward_vec(&w, &b, &x, &mut got, in_d, out_d);
            linear_scalar(&w, &b, &x, &mut ref_out, in_d, out_d);
            for o in 0..out_d {
                let err = (got[o] - ref_out[o]).abs();
                assert!(
                    err < 1e-5,
                    "unaligned GEMV ({in_d}->{out_d}) row {o} err={err:.3e}"
                );
            }
        }
    }

    #[test]
    fn preln_fused_operators_match_scalar_within_1e5() {
        let mut rng = TestRng(0xF05E_D001);
        for &(in_d, out_d) in &[(128usize, 192usize), (256, 256), (384, 384), (64, 35)] {
            let w = rng.vec(out_d * in_d, 0.2);
            let b = rng.vec(out_d, 0.1);
            let x = rng.vec(in_d, 1.0);
            let gamma = rng
                .vec(out_d, 0.5)
                .into_iter()
                .map(|v| v + 1.0)
                .collect::<Vec<_>>();
            let beta = rng.vec(out_d, 0.1);

            // 1. linear_silu_fused_aligned
            let mut got_silu = vec![0.0f32; out_d];
            let mut lin_ref = vec![0.0f32; out_d];
            linear_silu_fused_aligned(&w, &b, &x, &mut got_silu, in_d, out_d);
            linear_scalar(&w, &b, &x, &mut lin_ref, in_d, out_d);
            for o in 0..out_d {
                let x64 = lin_ref[o] as f64;
                let ref_silu = (x64 / (1.0 + (-x64).exp())) as f32;
                let err = (got_silu[o] - ref_silu).abs();
                assert!(
                    err < 1e-5,
                    "linear_silu_fused ({in_d}->{out_d}) row {o} err={err:.3e}"
                );
            }

            // 2. linear_preln_fused_aligned
            let mut got_h = vec![0.0f32; out_d];
            let mut got_ln = vec![0.0f32; out_d];
            let mut ref_ln = vec![0.0f32; out_d];
            linear_preln_fused_aligned(
                &w,
                &b,
                &x,
                &mut got_h,
                &gamma,
                &beta,
                &mut got_ln,
                in_d,
                out_d,
            );
            ln_scalar(&lin_ref, &gamma, &beta, &mut ref_ln);
            for o in 0..out_d {
                assert!((got_h[o] - lin_ref[o]).abs() < 1e-5);
                let err = (got_ln[o] - ref_ln[o]).abs();
                assert!(
                    err < 1e-5,
                    "linear_preln_fused ({in_d}->{out_d}) row {o} err={err:.3e}"
                );
            }

            // 3. linear_resadd_preln_fused_aligned
            let res_init = rng.vec(out_d, 1.0);
            let mut got_res = res_init.clone();
            let mut got_next_ln = vec![0.0f32; out_d];
            linear_resadd_preln_fused_aligned(
                &w,
                &b,
                &x,
                &mut got_res,
                &gamma,
                &beta,
                &mut got_next_ln,
                in_d,
                out_d,
            );
            let ref_res: Vec<f32> = res_init
                .iter()
                .zip(lin_ref.iter())
                .map(|(a, d)| a + d)
                .collect();
            let mut ref_next_ln = vec![0.0f32; out_d];
            ln_scalar(&ref_res, &gamma, &beta, &mut ref_next_ln);
            for o in 0..out_d {
                assert!((got_res[o] - ref_res[o]).abs() < 1e-5);
                let err = (got_next_ln[o] - ref_next_ln[o]).abs();
                assert!(
                    err < 1e-5,
                    "linear_resadd_preln_fused ({in_d}->{out_d}) row {o} err={err:.3e}"
                );
            }
        }
    }

    #[test]
    fn microbatch4_gemm_matches_scalar_within_1e5() {
        let mut rng = TestRng(0xB47C_0004);
        for &(in_d, out_d) in &[
            (64usize, 35usize),
            (128, 256),
            (256, 256),
            (384, 384),
            (384, 35),
            (256, 4),
            (192, 13),
        ] {
            let w = rng.vec(out_d * in_d, 0.2);
            let b = rng.vec(out_d, 0.15);
            let xs: [Vec<f32>; 4] = std::array::from_fn(|_| rng.vec(in_d, 1.0));
            let mut o0 = vec![0.0f32; out_d];
            let mut o1 = vec![0.0f32; out_d];
            let mut o2 = vec![0.0f32; out_d];
            let mut o3 = vec![0.0f32; out_d];
            linear_forward_batch4_aligned(
                &w,
                &b,
                [&xs[0], &xs[1], &xs[2], &xs[3]],
                [&mut o0, &mut o1, &mut o2, &mut o3],
                in_d,
                out_d,
            );
            let outs = [&o0, &o1, &o2, &o3];
            for bi in 0..4 {
                let mut ref_out = vec![0.0f32; out_d];
                linear_scalar(&w, &b, &xs[bi], &mut ref_out, in_d, out_d);
                for o in 0..out_d {
                    let err = (outs[bi][o] - ref_out[o]).abs();
                    assert!(
                        err < 1e-5,
                        "B=4 GEMM ({in_d}->{out_d}) batch {bi} row {o} err={err:.3e}"
                    );
                }
            }
        }
    }
}
