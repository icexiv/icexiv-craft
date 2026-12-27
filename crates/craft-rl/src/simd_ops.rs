#![forbid(unsafe_code)]

//! Pure-safe runtime multi-ISA SIMD kernels (`#![forbid(unsafe_code)]`).
//!
//! Automatically dispatches at runtime across CPU instruction sets even in generic release builds
//! compiled without `-C target-cpu=...`:
//! - `x86_64`: `AVX-512` (`pulp::x86::V4`, 16×f32 `zmm`) -> `AVX2+FMA` (`pulp::x86::V3`, 8×f32 `ymm`)
//!   -> `SSE2` (`wide::f32x4`, 4×f32 `xmm`)
//! - `aarch64`: `NEON` (`pulp::aarch64::Neon`, 4×f32 FMA)
//! - Other architectures: portable `wide::f32x4` fallback
//!
//! When compiled with explicit `-C target-cpu=native`, feature checks constant-fold at compile time
//! with zero runtime overhead.

use pulp::Simd;
use wide::{f32x4, f32x8, f32x16, i32x4, i32x8, i32x16};

const LAYER_NORM_EPS: f32 = 1e-5;

// 4th-order Remez minimax coefficients for exp(r) on [-ln(2)/2, ln(2)/2].
// Max relative error on exp(r): 2.59e-6; max absolute SiLU error on [-20, 20]: < 2e-6.
const EXP_MINIMAX_C0: f32 = 0.999_999_3;
const EXP_MINIMAX_C1: f32 = 0.999_963_4;
const EXP_MINIMAX_C2: f32 = 0.500_043_6;
const EXP_MINIMAX_C3: f32 = 0.167_909_07;
const EXP_MINIMAX_C4: f32 = 0.041_458_61;

// IEEE-754 magic constant for branchless round-to-nearest integer in [-126, 126]:
// 1.5 * 2^23 = 12_582_912.0 has bit pattern 0x4B40_0000; adding integer k yields 0x4B40_0000 + k.
const EXP_MAGIC_F32: f32 = 12_582_912.0;
const EXP_MAGIC_BIAS_U32: u32 = 127u32.wrapping_sub(0x4B40_0000);
const EXP_SHIFT_MUL_U32: u32 = 1u32 << 23;

/// Runtime-detected or explicitly selected SIMD instruction set backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimdIsa {
    /// x86_64 AVX-512 (F+BW+CD+DQ+VL+AVX2+FMA, 512-bit `zmm`, 16×f32)
    Avx512,
    /// x86_64 AVX2 + FMA (256-bit `ymm`, 8×f32)
    Avx2,
    /// x86_64 SSE2 baseline (128-bit `xmm`, 4×f32 via `wide::f32x4`)
    Sse2,
    /// aarch64 NEON (128-bit `v`, 4×f32 FMA via `pulp::aarch64::Neon`)
    Neon,
    /// Portable fallback (`wide::f32x4`)
    Scalar,
}

/// Detect the best SIMD backend supported by the current CPU at runtime.
#[inline]
pub fn detected_simd_isa() -> SimdIsa {
    #[cfg(target_arch = "x86_64")]
    {
        if pulp::x86::V4::try_new().is_some() {
            return SimdIsa::Avx512;
        }
        if pulp::x86::V3::try_new().is_some() {
            return SimdIsa::Avx2;
        }
        SimdIsa::Sse2
    }
    #[cfg(target_arch = "aarch64")]
    {
        if pulp::aarch64::Neon::try_new().is_some() {
            return SimdIsa::Neon;
        }
        SimdIsa::Scalar
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        SimdIsa::Scalar
    }
}

/// Trait for operations that can be dispatched once at runtime across AVX-512 / AVX2+FMA / NEON
/// (via `pulp::Simd`) or SSE2/portable `wide::f32x4`.
pub trait SimdDispatchOp {
    type Output;
    fn run_simd<S: Simd>(self, simd: S) -> Self::Output;
    fn run_sse2(self) -> Self::Output;
}

struct PulpAdapter<Op>(Op);

impl<Op: SimdDispatchOp> pulp::WithSimd for PulpAdapter<Op> {
    type Output = Op::Output;

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        self.0.run_simd(simd)
    }
}

/// Dispatch `op` once onto the best runtime-supported SIMD ISA (`AVX-512` -> `AVX2+FMA` -> `SSE2`,
/// or `NEON` on `aarch64`).
#[inline(always)]
pub fn dispatch_simd<Op: SimdDispatchOp>(op: Op) -> Op::Output {
    #[cfg(target_arch = "x86_64")]
    {
        if let Some(v4) = pulp::x86::V4::try_new() {
            return Simd::vectorize(v4, PulpAdapter(op));
        }
        if let Some(v3) = pulp::x86::V3::try_new() {
            return Simd::vectorize(v3, PulpAdapter(op));
        }
        op.run_sse2()
    }
    #[cfg(target_arch = "aarch64")]
    {
        if let Some(neon) = pulp::aarch64::Neon::try_new() {
            return Simd::vectorize(neon, PulpAdapter(op));
        }
        op.run_sse2()
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        op.run_sse2()
    }
}

/// Dispatch `op` on a specific requested [`SimdIsa`], returning `None` if unsupported on this CPU.
/// Useful for deterministic cross-ISA parity tests and per-ISA microbenchmarks inside a single
/// generic release binary.
#[inline]
pub fn dispatch_simd_with_isa<Op: SimdDispatchOp>(isa: SimdIsa, op: Op) -> Option<Op::Output> {
    match isa {
        SimdIsa::Avx512 => {
            #[cfg(target_arch = "x86_64")]
            {
                pulp::x86::V4::try_new().map(|v4| Simd::vectorize(v4, PulpAdapter(op)))
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                let _ = op;
                None
            }
        }
        SimdIsa::Avx2 => {
            #[cfg(target_arch = "x86_64")]
            {
                pulp::x86::V3::try_new().map(|v3| Simd::vectorize(v3, PulpAdapter(op)))
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                let _ = op;
                None
            }
        }
        SimdIsa::Sse2 | SimdIsa::Scalar => Some(op.run_sse2()),
        SimdIsa::Neon => {
            #[cfg(target_arch = "aarch64")]
            {
                pulp::aarch64::Neon::try_new().map(|neon| Simd::vectorize(neon, PulpAdapter(op)))
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                let _ = op;
                None
            }
        }
    }
}

// ============================================================================
// Pure-safe `wide` fast_exp / sigmoid helpers (preserved for compatibility + SSE2 path)
// ============================================================================

/// 纯安全 4 阶 Remez minimax `fast_exp`（钳位至 `[-87, 87]`，`f32x16` 宽）。
#[inline(always)]
pub fn fast_exp_f32x16(x: f32x16) -> f32x16 {
    let xc = x.fast_clamp(f32x16::splat(-87.0), f32x16::splat(87.0));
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

/// 纯安全 4 阶 Remez minimax `fast_exp`（钳位至 `[-87, 87]`，`f32x8` 宽）。
#[inline(always)]
pub fn fast_exp_f32x8(x: f32x8) -> f32x8 {
    let xc = x.fast_clamp(f32x8::splat(-87.0), f32x8::splat(87.0));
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

/// 纯安全 4 阶 Remez minimax `fast_exp`（钳位至 `[-87, 87]`，`f32x4` 宽）。
#[inline(always)]
pub fn fast_exp_f32x4(x: f32x4) -> f32x4 {
    let xc = x.fast_clamp(f32x4::splat(-87.0), f32x4::splat(87.0));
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

/// 快速 SIMD `sigmoid(x) = 1 / (1 + fast_exp(-x))`（4 阶 Remez minimax，最大误差 `< 1e-6`）。
#[inline(always)]
pub fn sigmoid_f32x16(x: f32x16) -> f32x16 {
    f32x16::ONE / (f32x16::ONE + fast_exp_f32x16(-x))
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

// ============================================================================
// Generic `pulp::Simd` Kernels (AVX-512 `V4`, AVX2+FMA `V3`, ARM64 `Neon`)
// ============================================================================

/// Generic `pulp::Simd` 4th-order Remez minimax `fast_exp` clamped to `[-87.0, 87.0]`.
/// Max relative error `< 2.6e-6` across the full normal IEEE-754 range `[-87, 87]`.
#[inline(always)]
pub(crate) fn fast_exp_simd<S: Simd>(simd: S, x: S::f32s) -> S::f32s {
    let xc = simd.min_f32s(
        simd.max_f32s(x, simd.splat_f32s(-87.0)),
        simd.splat_f32s(87.0),
    );
    let magic = simd.splat_f32s(EXP_MAGIC_F32);
    let z = simd.mul_add_e_f32s(xc, simd.splat_f32s(std::f32::consts::LOG2_E), magic);
    let k_f = simd.sub_f32s(z, magic);
    let r = simd.negate_mul_add_e_f32s(k_f, simd.splat_f32s(std::f32::consts::LN_2), xc);
    let p = simd.mul_add_e_f32s(
        simd.splat_f32s(EXP_MINIMAX_C4),
        r,
        simd.splat_f32s(EXP_MINIMAX_C3),
    );
    let p = simd.mul_add_e_f32s(p, r, simd.splat_f32s(EXP_MINIMAX_C2));
    let p = simd.mul_add_e_f32s(p, r, simd.splat_f32s(EXP_MINIMAX_C1));
    let p = simd.mul_add_e_f32s(p, r, simd.splat_f32s(EXP_MINIMAX_C0));
    let k_biased = simd.add_u32s(
        simd.transmute_u32s_f32s(z),
        simd.splat_u32s(EXP_MAGIC_BIAS_U32),
    );
    let pow2k =
        simd.transmute_f32s_u32s(simd.mul_u32s(k_biased, simd.splat_u32s(EXP_SHIFT_MUL_U32)));
    simd.mul_f32s(pow2k, p)
}

#[inline(always)]
pub(crate) fn silu_simd<S: Simd>(simd: S, x: S::f32s) -> S::f32s {
    let denom = simd.add_f32s(simd.splat_f32s(1.0), fast_exp_simd(simd, simd.neg_f32s(x)));
    simd.div_f32s(x, denom)
}

#[inline(always)]
fn dot8_aligned_simd<S: Simd>(
    simd: S,
    weight: &[f32],
    bias: &[f32],
    x_chunks: &[S::f32s],
    padded_in_dim: usize,
    o: usize,
) -> [f32; 8] {
    let n = x_chunks.len();
    let r0 = &S::as_simd_f32s(&weight[o * padded_in_dim..(o + 1) * padded_in_dim]).0[..n];
    let r1 = &S::as_simd_f32s(&weight[(o + 1) * padded_in_dim..(o + 2) * padded_in_dim]).0[..n];
    let r2 = &S::as_simd_f32s(&weight[(o + 2) * padded_in_dim..(o + 3) * padded_in_dim]).0[..n];
    let r3 = &S::as_simd_f32s(&weight[(o + 3) * padded_in_dim..(o + 4) * padded_in_dim]).0[..n];
    let r4 = &S::as_simd_f32s(&weight[(o + 4) * padded_in_dim..(o + 5) * padded_in_dim]).0[..n];
    let r5 = &S::as_simd_f32s(&weight[(o + 5) * padded_in_dim..(o + 6) * padded_in_dim]).0[..n];
    let r6 = &S::as_simd_f32s(&weight[(o + 6) * padded_in_dim..(o + 7) * padded_in_dim]).0[..n];
    let r7 = &S::as_simd_f32s(&weight[(o + 7) * padded_in_dim..(o + 8) * padded_in_dim]).0[..n];

    let zero = simd.splat_f32s(0.0);
    let (mut a0, mut a1, mut a2, mut a3) = (zero, zero, zero, zero);
    let (mut a4, mut a5, mut a6, mut a7) = (zero, zero, zero, zero);

    for k in 0..n {
        let x = x_chunks[k];
        a0 = simd.mul_add_e_f32s(r0[k], x, a0);
        a1 = simd.mul_add_e_f32s(r1[k], x, a1);
        a2 = simd.mul_add_e_f32s(r2[k], x, a2);
        a3 = simd.mul_add_e_f32s(r3[k], x, a3);
        a4 = simd.mul_add_e_f32s(r4[k], x, a4);
        a5 = simd.mul_add_e_f32s(r5[k], x, a5);
        a6 = simd.mul_add_e_f32s(r6[k], x, a6);
        a7 = simd.mul_add_e_f32s(r7[k], x, a7);
    }

    [
        bias[o] + simd.reduce_sum_f32s(a0),
        bias[o + 1] + simd.reduce_sum_f32s(a1),
        bias[o + 2] + simd.reduce_sum_f32s(a2),
        bias[o + 3] + simd.reduce_sum_f32s(a3),
        bias[o + 4] + simd.reduce_sum_f32s(a4),
        bias[o + 5] + simd.reduce_sum_f32s(a5),
        bias[o + 6] + simd.reduce_sum_f32s(a6),
        bias[o + 7] + simd.reduce_sum_f32s(a7),
    ]
}

#[inline(always)]
fn dot4_aligned_simd<S: Simd>(
    simd: S,
    weight: &[f32],
    bias: &[f32],
    x_chunks: &[S::f32s],
    padded_in_dim: usize,
    o: usize,
) -> [f32; 4] {
    let n = x_chunks.len();
    let r0 = &S::as_simd_f32s(&weight[o * padded_in_dim..(o + 1) * padded_in_dim]).0[..n];
    let r1 = &S::as_simd_f32s(&weight[(o + 1) * padded_in_dim..(o + 2) * padded_in_dim]).0[..n];
    let r2 = &S::as_simd_f32s(&weight[(o + 2) * padded_in_dim..(o + 3) * padded_in_dim]).0[..n];
    let r3 = &S::as_simd_f32s(&weight[(o + 3) * padded_in_dim..(o + 4) * padded_in_dim]).0[..n];

    let zero = simd.splat_f32s(0.0);
    let (mut a0, mut a1, mut a2, mut a3) = (zero, zero, zero, zero);

    for k in 0..n {
        let x = x_chunks[k];
        a0 = simd.mul_add_e_f32s(r0[k], x, a0);
        a1 = simd.mul_add_e_f32s(r1[k], x, a1);
        a2 = simd.mul_add_e_f32s(r2[k], x, a2);
        a3 = simd.mul_add_e_f32s(r3[k], x, a3);
    }

    [
        bias[o] + simd.reduce_sum_f32s(a0),
        bias[o + 1] + simd.reduce_sum_f32s(a1),
        bias[o + 2] + simd.reduce_sum_f32s(a2),
        bias[o + 3] + simd.reduce_sum_f32s(a3),
    ]
}

#[inline(always)]
fn dot1_aligned_simd<S: Simd>(
    simd: S,
    weight: &[f32],
    bias: &[f32],
    x_chunks: &[S::f32s],
    padded_in_dim: usize,
    o: usize,
) -> f32 {
    let n = x_chunks.len();
    let r0 = &S::as_simd_f32s(&weight[o * padded_in_dim..(o + 1) * padded_in_dim]).0[..n];
    let mut a0 = simd.splat_f32s(0.0);
    let mut a1 = simd.splat_f32s(0.0);
    let mut k = 0usize;
    while k + 2 <= n {
        a0 = simd.mul_add_e_f32s(r0[k], x_chunks[k], a0);
        a1 = simd.mul_add_e_f32s(r0[k + 1], x_chunks[k + 1], a1);
        k += 2;
    }
    if k < n {
        a0 = simd.mul_add_e_f32s(r0[k], x_chunks[k], a0);
    }
    bias[o] + simd.reduce_sum_f32s(simd.add_f32s(a0, a1))
}

#[inline(always)]
pub(crate) fn linear_forward_vec_aligned_simd<S: Simd>(
    simd: S,
    weight: &[f32],
    bias: &[f32],
    input: &[f32],
    output: &mut [f32],
    padded_in_dim: usize,
    out_dim: usize,
) {
    debug_assert_eq!(padded_in_dim % 16, 0);
    debug_assert!(weight.len() >= out_dim * padded_in_dim);
    debug_assert!(bias.len() >= out_dim);
    debug_assert_eq!(input.len(), padded_in_dim);
    debug_assert_eq!(output.len(), out_dim);

    let (x_chunks, _) = S::as_simd_f32s(input);
    let mut o = 0usize;

    while o + 8 <= out_dim {
        let v = dot8_aligned_simd(simd, weight, bias, x_chunks, padded_in_dim, o);
        output[o..o + 8].copy_from_slice(&v);
        o += 8;
    }

    while o + 4 <= out_dim {
        let v = dot4_aligned_simd(simd, weight, bias, x_chunks, padded_in_dim, o);
        output[o..o + 4].copy_from_slice(&v);
        o += 4;
    }

    while o < out_dim {
        output[o] = dot1_aligned_simd(simd, weight, bias, x_chunks, padded_in_dim, o);
        o += 1;
    }
}

#[inline(always)]
pub(crate) fn linear_forward_vec_simd<S: Simd>(
    simd: S,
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

    let (x_chunks, x_tail_slice) = S::as_simd_f32s(input);
    let n = x_chunks.len();
    let rem = x_tail_slice.len();
    let full = in_dim - rem;
    let x_tail = if rem > 0 {
        simd.partial_load_f32s(x_tail_slice)
    } else {
        simd.splat_f32s(0.0)
    };

    let mut o = 0usize;
    while o + 8 <= out_dim {
        let r0_s = &weight[o * in_dim..(o + 1) * in_dim];
        let r1_s = &weight[(o + 1) * in_dim..(o + 2) * in_dim];
        let r2_s = &weight[(o + 2) * in_dim..(o + 3) * in_dim];
        let r3_s = &weight[(o + 3) * in_dim..(o + 4) * in_dim];
        let r4_s = &weight[(o + 4) * in_dim..(o + 5) * in_dim];
        let r5_s = &weight[(o + 5) * in_dim..(o + 6) * in_dim];
        let r6_s = &weight[(o + 6) * in_dim..(o + 7) * in_dim];
        let r7_s = &weight[(o + 7) * in_dim..(o + 8) * in_dim];

        let r0 = &S::as_simd_f32s(r0_s).0[..n];
        let r1 = &S::as_simd_f32s(r1_s).0[..n];
        let r2 = &S::as_simd_f32s(r2_s).0[..n];
        let r3 = &S::as_simd_f32s(r3_s).0[..n];
        let r4 = &S::as_simd_f32s(r4_s).0[..n];
        let r5 = &S::as_simd_f32s(r5_s).0[..n];
        let r6 = &S::as_simd_f32s(r6_s).0[..n];
        let r7 = &S::as_simd_f32s(r7_s).0[..n];

        let zero = simd.splat_f32s(0.0);
        let (mut a0, mut a1, mut a2, mut a3) = (zero, zero, zero, zero);
        let (mut a4, mut a5, mut a6, mut a7) = (zero, zero, zero, zero);

        for k in 0..n {
            let x = x_chunks[k];
            a0 = simd.mul_add_e_f32s(r0[k], x, a0);
            a1 = simd.mul_add_e_f32s(r1[k], x, a1);
            a2 = simd.mul_add_e_f32s(r2[k], x, a2);
            a3 = simd.mul_add_e_f32s(r3[k], x, a3);
            a4 = simd.mul_add_e_f32s(r4[k], x, a4);
            a5 = simd.mul_add_e_f32s(r5[k], x, a5);
            a6 = simd.mul_add_e_f32s(r6[k], x, a6);
            a7 = simd.mul_add_e_f32s(r7[k], x, a7);
        }
        if rem > 0 {
            a0 = simd.mul_add_e_f32s(simd.partial_load_f32s(&r0_s[full..]), x_tail, a0);
            a1 = simd.mul_add_e_f32s(simd.partial_load_f32s(&r1_s[full..]), x_tail, a1);
            a2 = simd.mul_add_e_f32s(simd.partial_load_f32s(&r2_s[full..]), x_tail, a2);
            a3 = simd.mul_add_e_f32s(simd.partial_load_f32s(&r3_s[full..]), x_tail, a3);
            a4 = simd.mul_add_e_f32s(simd.partial_load_f32s(&r4_s[full..]), x_tail, a4);
            a5 = simd.mul_add_e_f32s(simd.partial_load_f32s(&r5_s[full..]), x_tail, a5);
            a6 = simd.mul_add_e_f32s(simd.partial_load_f32s(&r6_s[full..]), x_tail, a6);
            a7 = simd.mul_add_e_f32s(simd.partial_load_f32s(&r7_s[full..]), x_tail, a7);
        }
        output[o] = bias[o] + simd.reduce_sum_f32s(a0);
        output[o + 1] = bias[o + 1] + simd.reduce_sum_f32s(a1);
        output[o + 2] = bias[o + 2] + simd.reduce_sum_f32s(a2);
        output[o + 3] = bias[o + 3] + simd.reduce_sum_f32s(a3);
        output[o + 4] = bias[o + 4] + simd.reduce_sum_f32s(a4);
        output[o + 5] = bias[o + 5] + simd.reduce_sum_f32s(a5);
        output[o + 6] = bias[o + 6] + simd.reduce_sum_f32s(a6);
        output[o + 7] = bias[o + 7] + simd.reduce_sum_f32s(a7);
        o += 8;
    }

    while o < out_dim {
        let r0_s = &weight[o * in_dim..(o + 1) * in_dim];
        let r0 = &S::as_simd_f32s(r0_s).0[..n];
        let mut a0 = simd.splat_f32s(0.0);
        for k in 0..n {
            a0 = simd.mul_add_e_f32s(r0[k], x_chunks[k], a0);
        }
        if rem > 0 {
            a0 = simd.mul_add_e_f32s(simd.partial_load_f32s(&r0_s[full..]), x_tail, a0);
        }
        output[o] = bias[o] + simd.reduce_sum_f32s(a0);
        o += 1;
    }
}

#[inline(always)]
pub(crate) fn apply_silu_simd_with<S: Simd>(simd: S, input: &[f32], output: &mut [f32]) {
    debug_assert_eq!(input.len(), output.len());
    let (in_head, in_tail) = S::as_simd_f32s(input);
    let (out_head, out_tail) = S::as_mut_simd_f32s(output);
    for (&x, dst) in in_head.iter().zip(out_head.iter_mut()) {
        *dst = silu_simd(simd, x);
    }
    for (&x, dst) in in_tail.iter().zip(out_tail.iter_mut()) {
        *dst = x * sigmoid_scalar(x);
    }
}

#[inline(always)]
pub(crate) fn apply_swiglu_simd_with<S: Simd>(simd: S, gate: &[f32], up: &[f32], out: &mut [f32]) {
    debug_assert_eq!(gate.len(), up.len());
    debug_assert_eq!(gate.len(), out.len());
    let (g_head, g_tail) = S::as_simd_f32s(gate);
    let (u_head, u_tail) = S::as_simd_f32s(up);
    let (o_head, o_tail) = S::as_mut_simd_f32s(out);
    for ((&g, &u), dst) in g_head.iter().zip(u_head.iter()).zip(o_head.iter_mut()) {
        *dst = simd.mul_f32s(silu_simd(simd, g), u);
    }
    for ((&g, &u), dst) in g_tail.iter().zip(u_tail.iter()).zip(o_tail.iter_mut()) {
        *dst = (g * sigmoid_scalar(g)) * u;
    }
}

#[inline(always)]
pub(crate) fn layer_norm_stats_simd_with<S: Simd>(simd: S, input: &[f32]) -> (f32, f32) {
    let n = input.len();
    let inv_n = 1.0 / n as f32;
    let (head, tail) = S::as_simd_f32s(input);
    let mut sv = simd.splat_f32s(0.0);
    let mut qv = simd.splat_f32s(0.0);
    for &x in head {
        sv = simd.add_f32s(sv, x);
        qv = simd.mul_add_e_f32s(x, x, qv);
    }
    let mut sum = simd.reduce_sum_f32s(sv);
    let mut sum_sq = simd.reduce_sum_f32s(qv);
    for &x in tail {
        sum += x;
        sum_sq += x * x;
    }
    let mean = sum * inv_n;
    let var = (sum_sq * inv_n - mean * mean).max(0.0);
    let inv_std = (var + LAYER_NORM_EPS).sqrt().recip();
    (mean, inv_std)
}

#[inline(always)]
fn apply_layer_norm_from_stats_simd<S: Simd, const SILU: bool>(
    simd: S,
    input: &[f32],
    gamma: &[f32],
    beta: &[f32],
    output: &mut [f32],
    mean: f32,
    inv_std: f32,
) {
    let (x_h, x_t) = S::as_simd_f32s(input);
    let (g_h, g_t) = S::as_simd_f32s(gamma);
    let (b_h, b_t) = S::as_simd_f32s(beta);
    let (o_h, o_t) = S::as_mut_simd_f32s(output);
    let mv = simd.splat_f32s(mean);
    let iv = simd.splat_f32s(inv_std);
    for i in 0..x_h.len() {
        let norm = simd.mul_f32s(simd.sub_f32s(x_h[i], mv), iv);
        let y = simd.mul_add_e_f32s(g_h[i], norm, b_h[i]);
        o_h[i] = if SILU { silu_simd(simd, y) } else { y };
    }
    for i in 0..x_t.len() {
        let y = g_t[i] * ((x_t[i] - mean) * inv_std) + b_t[i];
        o_t[i] = if SILU { y * sigmoid_scalar(y) } else { y };
    }
}

#[inline(always)]
pub(crate) fn layer_norm_forward_infer_simd_with<S: Simd>(
    simd: S,
    input: &[f32],
    gamma: &[f32],
    beta: &[f32],
    output: &mut [f32],
) {
    let (mean, inv_std) = layer_norm_stats_simd_with(simd, input);
    apply_layer_norm_from_stats_simd::<S, false>(simd, input, gamma, beta, output, mean, inv_std);
}

#[inline(always)]
pub(crate) fn layer_norm_silu_infer_simd_with<S: Simd>(
    simd: S,
    input: &[f32],
    gamma: &[f32],
    beta: &[f32],
    output: &mut [f32],
) {
    let (mean, inv_std) = layer_norm_stats_simd_with(simd, input);
    apply_layer_norm_from_stats_simd::<S, true>(simd, input, gamma, beta, output, mean, inv_std);
}

#[inline(always)]
pub(crate) fn layer_norm_add_infer_simd_with<S: Simd>(
    simd: S,
    input: &[f32],
    gamma: &[f32],
    beta: &[f32],
    accum: &mut [f32],
) {
    let (mean, inv_std) = layer_norm_stats_simd_with(simd, input);
    let (x_h, x_t) = S::as_simd_f32s(input);
    let (g_h, g_t) = S::as_simd_f32s(gamma);
    let (b_h, b_t) = S::as_simd_f32s(beta);
    let (c_h, c_t) = S::as_mut_simd_f32s(accum);
    let mv = simd.splat_f32s(mean);
    let iv = simd.splat_f32s(inv_std);
    for i in 0..x_h.len() {
        let norm = simd.mul_f32s(simd.sub_f32s(x_h[i], mv), iv);
        let y = simd.mul_add_e_f32s(g_h[i], norm, b_h[i]);
        c_h[i] = simd.add_f32s(c_h[i], y);
    }
    for i in 0..x_t.len() {
        let ln = g_t[i] * ((x_t[i] - mean) * inv_std) + b_t[i];
        c_t[i] += ln;
    }
}

#[inline(always)]
pub(crate) fn linear_silu_fused_aligned_simd<S: Simd>(
    simd: S,
    weight: &[f32],
    bias: &[f32],
    input: &[f32],
    output: &mut [f32],
    padded_in_dim: usize,
    out_dim: usize,
) {
    debug_assert_eq!(padded_in_dim % 16, 0);
    let (x_chunks, _) = S::as_simd_f32s(input);
    let mut o = 0usize;

    while o + 8 <= out_dim {
        let v = dot8_aligned_simd(simd, weight, bias, x_chunks, padded_in_dim, o);
        apply_silu_simd_with(simd, &v, &mut output[o..o + 8]);
        o += 8;
    }

    while o + 4 <= out_dim {
        let v = dot4_aligned_simd(simd, weight, bias, x_chunks, padded_in_dim, o);
        apply_silu_simd_with(simd, &v, &mut output[o..o + 4]);
        o += 4;
    }

    while o < out_dim {
        let x = dot1_aligned_simd(simd, weight, bias, x_chunks, padded_in_dim, o);
        output[o] = x * sigmoid_scalar(x);
        o += 1;
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) fn linear_preln_fused_aligned_simd<S: Simd, const SILU: bool>(
    simd: S,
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
    let (x_chunks, _) = S::as_simd_f32s(input);
    let mut sum_v = simd.splat_f32s(0.0);
    let mut sq_v = simd.splat_f32s(0.0);
    let mut sum_tail = 0.0f32;
    let mut sq_tail = 0.0f32;
    let mut o = 0usize;

    while o + 8 <= out_dim {
        let v = dot8_aligned_simd(simd, weight, bias, x_chunks, padded_in_dim, o);
        hidden_out[o..o + 8].copy_from_slice(&v);
        let (vh, vt) = S::as_simd_f32s(&v);
        for &vv in vh {
            sum_v = simd.add_f32s(sum_v, vv);
            sq_v = simd.mul_add_e_f32s(vv, vv, sq_v);
        }
        for &val in vt {
            sum_tail += val;
            sq_tail += val * val;
        }
        o += 8;
    }

    while o < out_dim {
        let val = dot1_aligned_simd(simd, weight, bias, x_chunks, padded_in_dim, o);
        hidden_out[o] = val;
        sum_tail += val;
        sq_tail += val * val;
        o += 1;
    }

    let inv_n = 1.0 / out_dim as f32;
    let mean = (simd.reduce_sum_f32s(sum_v) + sum_tail) * inv_n;
    let var = ((simd.reduce_sum_f32s(sq_v) + sq_tail) * inv_n - mean * mean).max(0.0);
    let inv_std = (var + LAYER_NORM_EPS).sqrt().recip();
    apply_layer_norm_from_stats_simd::<S, SILU>(
        simd,
        hidden_out,
        preln_gamma,
        preln_beta,
        norm_out,
        mean,
        inv_std,
    );
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) fn linear_resadd_preln_fused_aligned_simd<S: Simd, const SILU: bool>(
    simd: S,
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
    let (x_chunks, _) = S::as_simd_f32s(input);
    let mut sum_v = simd.splat_f32s(0.0);
    let mut sq_v = simd.splat_f32s(0.0);
    let mut sum_tail = 0.0f32;
    let mut sq_tail = 0.0f32;
    let mut o = 0usize;

    while o + 8 <= out_dim {
        let delta = dot8_aligned_simd(simd, weight, bias, x_chunks, padded_in_dim, o);
        let (dh, dt) = S::as_simd_f32s(&delta);
        let (rh, rt) = S::as_mut_simd_f32s(&mut residual[o..o + 8]);
        for i in 0..dh.len() {
            let updated = simd.add_f32s(rh[i], dh[i]);
            rh[i] = updated;
            sum_v = simd.add_f32s(sum_v, updated);
            sq_v = simd.mul_add_e_f32s(updated, updated, sq_v);
        }
        for i in 0..dt.len() {
            let updated = rt[i] + dt[i];
            rt[i] = updated;
            sum_tail += updated;
            sq_tail += updated * updated;
        }
        o += 8;
    }

    while o < out_dim {
        let updated =
            residual[o] + dot1_aligned_simd(simd, weight, bias, x_chunks, padded_in_dim, o);
        residual[o] = updated;
        sum_tail += updated;
        sq_tail += updated * updated;
        o += 1;
    }

    let inv_n = 1.0 / out_dim as f32;
    let mean = (simd.reduce_sum_f32s(sum_v) + sum_tail) * inv_n;
    let var = ((simd.reduce_sum_f32s(sq_v) + sq_tail) * inv_n - mean * mean).max(0.0);
    let inv_std = (var + LAYER_NORM_EPS).sqrt().recip();
    apply_layer_norm_from_stats_simd::<S, SILU>(
        simd, residual, next_gamma, next_beta, norm_out, mean, inv_std,
    );
}

#[inline(always)]
pub(crate) fn add_assign_slice_simd_with<S: Simd>(simd: S, dst: &mut [f32], src: &[f32]) {
    debug_assert_eq!(dst.len(), src.len());
    let (d_h, d_t) = S::as_mut_simd_f32s(dst);
    let (s_h, s_t) = S::as_simd_f32s(src);
    for (d, &s) in d_h.iter_mut().zip(s_h.iter()) {
        *d = simd.add_f32s(*d, s);
    }
    for (d, &s) in d_t.iter_mut().zip(s_t.iter()) {
        *d += s;
    }
}

#[inline(always)]
pub(crate) fn add_slices_simd_with<S: Simd>(simd: S, a: &[f32], b: &[f32], dst: &mut [f32]) {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), dst.len());
    let (a_h, a_t) = S::as_simd_f32s(a);
    let (b_h, b_t) = S::as_simd_f32s(b);
    let (d_h, d_t) = S::as_mut_simd_f32s(dst);
    for i in 0..a_h.len() {
        d_h[i] = simd.add_f32s(a_h[i], b_h[i]);
    }
    for i in 0..a_t.len() {
        d_t[i] = a_t[i] + b_t[i];
    }
}

#[inline(always)]
pub(crate) fn linear_forward_batch4_aligned_simd<S: Simd>(
    simd: S,
    weight: &[f32],
    bias: &[f32],
    inputs: [&[f32]; 4],
    outputs: [&mut [f32]; 4],
    padded_in_dim: usize,
    out_dim: usize,
) {
    let x0_c = S::as_simd_f32s(inputs[0]).0;
    let x1_c = S::as_simd_f32s(inputs[1]).0;
    let x2_c = S::as_simd_f32s(inputs[2]).0;
    let x3_c = S::as_simd_f32s(inputs[3]).0;
    let n = x0_c.len();
    let zero = simd.splat_f32s(0.0);

    let mut o = 0usize;
    if const { S::REGISTER_COUNT >= 32 } {
        while o + 4 <= out_dim {
            let r0 = &S::as_simd_f32s(&weight[o * padded_in_dim..(o + 1) * padded_in_dim]).0[..n];
            let r1 =
                &S::as_simd_f32s(&weight[(o + 1) * padded_in_dim..(o + 2) * padded_in_dim]).0[..n];
            let r2 =
                &S::as_simd_f32s(&weight[(o + 2) * padded_in_dim..(o + 3) * padded_in_dim]).0[..n];
            let r3 =
                &S::as_simd_f32s(&weight[(o + 3) * padded_in_dim..(o + 4) * padded_in_dim]).0[..n];

            let mut a0 = [zero; 4];
            let mut a1 = [zero; 4];
            let mut a2 = [zero; 4];
            let mut a3 = [zero; 4];

            for k in 0..n {
                let (x0, x1, x2, x3) = (x0_c[k], x1_c[k], x2_c[k], x3_c[k]);
                let (w0, w1, w2, w3) = (r0[k], r1[k], r2[k], r3[k]);

                a0[0] = simd.mul_add_e_f32s(w0, x0, a0[0]);
                a0[1] = simd.mul_add_e_f32s(w0, x1, a0[1]);
                a0[2] = simd.mul_add_e_f32s(w0, x2, a0[2]);
                a0[3] = simd.mul_add_e_f32s(w0, x3, a0[3]);

                a1[0] = simd.mul_add_e_f32s(w1, x0, a1[0]);
                a1[1] = simd.mul_add_e_f32s(w1, x1, a1[1]);
                a1[2] = simd.mul_add_e_f32s(w1, x2, a1[2]);
                a1[3] = simd.mul_add_e_f32s(w1, x3, a1[3]);

                a2[0] = simd.mul_add_e_f32s(w2, x0, a2[0]);
                a2[1] = simd.mul_add_e_f32s(w2, x1, a2[1]);
                a2[2] = simd.mul_add_e_f32s(w2, x2, a2[2]);
                a2[3] = simd.mul_add_e_f32s(w2, x3, a2[3]);

                a3[0] = simd.mul_add_e_f32s(w3, x0, a3[0]);
                a3[1] = simd.mul_add_e_f32s(w3, x1, a3[1]);
                a3[2] = simd.mul_add_e_f32s(w3, x2, a3[2]);
                a3[3] = simd.mul_add_e_f32s(w3, x3, a3[3]);
            }
            for bi in 0..4 {
                outputs[bi][o] = bias[o] + simd.reduce_sum_f32s(a0[bi]);
                outputs[bi][o + 1] = bias[o + 1] + simd.reduce_sum_f32s(a1[bi]);
                outputs[bi][o + 2] = bias[o + 2] + simd.reduce_sum_f32s(a2[bi]);
                outputs[bi][o + 3] = bias[o + 3] + simd.reduce_sum_f32s(a3[bi]);
            }
            o += 4;
        }
    } else {
        while o + 2 <= out_dim {
            let r0 = &S::as_simd_f32s(&weight[o * padded_in_dim..(o + 1) * padded_in_dim]).0[..n];
            let r1 =
                &S::as_simd_f32s(&weight[(o + 1) * padded_in_dim..(o + 2) * padded_in_dim]).0[..n];

            let mut a0 = [zero; 4];
            let mut a1 = [zero; 4];

            for k in 0..n {
                let (x0, x1, x2, x3) = (x0_c[k], x1_c[k], x2_c[k], x3_c[k]);
                let (w0, w1) = (r0[k], r1[k]);

                a0[0] = simd.mul_add_e_f32s(w0, x0, a0[0]);
                a0[1] = simd.mul_add_e_f32s(w0, x1, a0[1]);
                a0[2] = simd.mul_add_e_f32s(w0, x2, a0[2]);
                a0[3] = simd.mul_add_e_f32s(w0, x3, a0[3]);

                a1[0] = simd.mul_add_e_f32s(w1, x0, a1[0]);
                a1[1] = simd.mul_add_e_f32s(w1, x1, a1[1]);
                a1[2] = simd.mul_add_e_f32s(w1, x2, a1[2]);
                a1[3] = simd.mul_add_e_f32s(w1, x3, a1[3]);
            }
            for bi in 0..4 {
                outputs[bi][o] = bias[o] + simd.reduce_sum_f32s(a0[bi]);
                outputs[bi][o + 1] = bias[o + 1] + simd.reduce_sum_f32s(a1[bi]);
            }
            o += 2;
        }
    }

    while o < out_dim {
        let r0 = &S::as_simd_f32s(&weight[o * padded_in_dim..(o + 1) * padded_in_dim]).0[..n];
        let mut a0 = [zero; 4];
        for k in 0..n {
            let w0 = r0[k];
            a0[0] = simd.mul_add_e_f32s(w0, x0_c[k], a0[0]);
            a0[1] = simd.mul_add_e_f32s(w0, x1_c[k], a0[1]);
            a0[2] = simd.mul_add_e_f32s(w0, x2_c[k], a0[2]);
            a0[3] = simd.mul_add_e_f32s(w0, x3_c[k], a0[3]);
        }
        for bi in 0..4 {
            outputs[bi][o] = bias[o] + simd.reduce_sum_f32s(a0[bi]);
        }
        o += 1;
    }
}

/// Fast single-pass SIMD HL-Gauss `(mean, std)` decoder for `k == 16` finite logits.
/// Computes `fast_exp` once in SIMD registers (`16` lanes in `1 ZMM` / `2 YMM` / `4 NEON`)
/// and evaluates exact two-pass centered variance in registers with `< 2e-6` error vs `f64`.
#[inline(always)]
pub(crate) fn decode_hl_gauss_16_simd<S: Simd, const NEED_STD: bool>(
    simd: S,
    logits: &[f32; 16],
    max_l: f32,
    range_min: f32,
    range_max: f32,
) -> (f32, f32) {
    const IDX16: [f32; 16] = [
        0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0,
    ];
    let step = (range_max - range_min) / 15.0;
    let mv = simd.splat_f32s(max_l);
    let l_chunks = S::as_simd_f32s(logits).0;
    let i_chunks = S::as_simd_f32s(&IDX16).0;

    let mut ev_buf = [0.0f32; 16];
    let ev_mut = S::as_mut_simd_f32s(&mut ev_buf).0;
    let mut sum_v = simd.splat_f32s(0.0);
    let mut w_v = simd.splat_f32s(0.0);
    for c in 0..l_chunks.len() {
        let e = fast_exp_simd(simd, simd.sub_f32s(l_chunks[c], mv));
        ev_mut[c] = e;
        sum_v = simd.add_f32s(sum_v, e);
        w_v = simd.mul_add_e_f32s(e, i_chunks[c], w_v);
    }

    let sum_e = simd.reduce_sum_f32s(sum_v);
    if sum_e <= 0.0 || !sum_e.is_finite() {
        return (0.5 * (range_min + range_max), 0.0);
    }
    let inv_sum = 1.0 / sum_e;
    let mean_idx = simd.reduce_sum_f32s(w_v) * inv_sum;
    let mean = (range_min + mean_idx * step).clamp(range_min, range_max);

    if !NEED_STD {
        return (mean, 0.0);
    }

    let ev_chunks = S::as_simd_f32s(&ev_buf).0;
    let m_idx_v = simd.splat_f32s(mean_idx);
    let mut var_v = simd.splat_f32s(0.0);
    for c in 0..ev_chunks.len() {
        let diff = simd.sub_f32s(i_chunks[c], m_idx_v);
        let sq = simd.mul_f32s(diff, diff);
        var_v = simd.mul_add_e_f32s(ev_chunks[c], sq, var_v);
    }
    let var_idx = (simd.reduce_sum_f32s(var_v) * inv_sum).max(0.0);
    (mean, var_idx.sqrt() * step)
}

// ============================================================================
// Pure-safe SSE2 / Portable `wide::f32x4` Fallback Kernels
// ============================================================================

#[inline(always)]
fn dot8_aligned_sse2(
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

    let (mut a0, mut a1, mut a2, mut a3) = (f32x4::ZERO, f32x4::ZERO, f32x4::ZERO, f32x4::ZERO);
    let (mut a4, mut a5, mut a6, mut a7) = (f32x4::ZERO, f32x4::ZERO, f32x4::ZERO, f32x4::ZERO);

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

#[inline(always)]
fn dot4_aligned_sse2(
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

#[inline(always)]
fn dot1_aligned_sse2(
    weight: &[f32],
    bias: &[f32],
    input: &[f32],
    padded_in_dim: usize,
    o: usize,
) -> f32 {
    let r0 = &weight[o * padded_in_dim..(o + 1) * padded_in_dim];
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

#[inline(always)]
pub(crate) fn linear_forward_vec_aligned_sse2(
    weight: &[f32],
    bias: &[f32],
    input: &[f32],
    output: &mut [f32],
    padded_in_dim: usize,
    out_dim: usize,
) {
    let mut o = 0usize;
    while o + 8 <= out_dim {
        let v = dot8_aligned_sse2(weight, bias, input, padded_in_dim, o);
        output[o..o + 8].copy_from_slice(&v);
        o += 8;
    }
    while o + 4 <= out_dim {
        let v = dot4_aligned_sse2(weight, bias, input, padded_in_dim, o);
        output[o..o + 4].copy_from_slice(&v);
        o += 4;
    }
    while o < out_dim {
        output[o] = dot1_aligned_sse2(weight, bias, input, padded_in_dim, o);
        o += 1;
    }
}

#[inline(always)]
fn linear_forward_vec_sse2(
    weight: &[f32],
    bias: &[f32],
    input: &[f32],
    output: &mut [f32],
    in_dim: usize,
    out_dim: usize,
) {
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

        let (mut a0, mut a1, mut a2, mut a3) = (f32x4::ZERO, f32x4::ZERO, f32x4::ZERO, f32x4::ZERO);
        let (mut a4, mut a5, mut a6, mut a7) = (f32x4::ZERO, f32x4::ZERO, f32x4::ZERO, f32x4::ZERO);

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

#[inline(always)]
pub(crate) fn apply_silu_sse2(input: &[f32], output: &mut [f32]) {
    let n = input.len();
    let mut i = 0usize;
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

#[inline(always)]
pub(crate) fn apply_swiglu_sse2(gate: &[f32], up: &[f32], out: &mut [f32]) {
    let n = gate.len();
    let mut i = 0usize;
    while i + 4 <= n {
        let g = f32x4::from_array(gate[i..i + 4].try_into().unwrap());
        let u = f32x4::from_array(up[i..i + 4].try_into().unwrap());
        let y = silu_f32x4(g) * u;
        out[i..i + 4].copy_from_slice(&y.to_array());
        i += 4;
    }
    while i < n {
        let g = gate[i];
        out[i] = (g * sigmoid_scalar(g)) * up[i];
        i += 1;
    }
}

#[inline(always)]
fn layer_norm_stats_sse2(input: &[f32]) -> (f32, f32) {
    let n = input.len();
    let inv_n = 1.0 / n as f32;
    let mut sv = f32x4::ZERO;
    let mut qv = f32x4::ZERO;
    let mut i = 0usize;
    while i + 4 <= n {
        let x = f32x4::from_array(input[i..i + 4].try_into().unwrap());
        sv += x;
        qv = x.mul_add(x, qv);
        i += 4;
    }
    let mut sum = sv.reduce_add();
    let mut sum_sq = qv.reduce_add();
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
fn apply_layer_norm_from_stats_sse2<const SILU: bool>(
    input: &[f32],
    gamma: &[f32],
    beta: &[f32],
    output: &mut [f32],
    mean: f32,
    inv_std: f32,
) {
    let n = input.len();
    let mv = f32x4::splat(mean);
    let iv = f32x4::splat(inv_std);
    let mut i = 0usize;
    while i + 4 <= n {
        let x = f32x4::from_array(input[i..i + 4].try_into().unwrap());
        let g = f32x4::from_array(gamma[i..i + 4].try_into().unwrap());
        let b = f32x4::from_array(beta[i..i + 4].try_into().unwrap());
        let y = g.mul_add((x - mv) * iv, b);
        let out_v = if SILU { silu_f32x4(y) } else { y };
        output[i..i + 4].copy_from_slice(&out_v.to_array());
        i += 4;
    }
    while i < n {
        let y = gamma[i] * ((input[i] - mean) * inv_std) + beta[i];
        output[i] = if SILU { y * sigmoid_scalar(y) } else { y };
        i += 1;
    }
}

#[inline(always)]
pub(crate) fn layer_norm_forward_infer_sse2(
    input: &[f32],
    gamma: &[f32],
    beta: &[f32],
    output: &mut [f32],
) {
    let (mean, inv_std) = layer_norm_stats_sse2(input);
    apply_layer_norm_from_stats_sse2::<false>(input, gamma, beta, output, mean, inv_std);
}

#[inline(always)]
pub(crate) fn layer_norm_silu_infer_sse2(
    input: &[f32],
    gamma: &[f32],
    beta: &[f32],
    output: &mut [f32],
) {
    let (mean, inv_std) = layer_norm_stats_sse2(input);
    apply_layer_norm_from_stats_sse2::<true>(input, gamma, beta, output, mean, inv_std);
}

#[inline(always)]
fn layer_norm_add_infer_sse2(input: &[f32], gamma: &[f32], beta: &[f32], accum: &mut [f32]) {
    let n = input.len();
    let (mean, inv_std) = layer_norm_stats_sse2(input);
    let mv = f32x4::splat(mean);
    let iv = f32x4::splat(inv_std);
    let mut i = 0usize;
    while i + 4 <= n {
        let x = f32x4::from_array(input[i..i + 4].try_into().unwrap());
        let g = f32x4::from_array(gamma[i..i + 4].try_into().unwrap());
        let b = f32x4::from_array(beta[i..i + 4].try_into().unwrap());
        let c = f32x4::from_array(accum[i..i + 4].try_into().unwrap());
        let y = c + g.mul_add((x - mv) * iv, b);
        accum[i..i + 4].copy_from_slice(&y.to_array());
        i += 4;
    }
    while i < n {
        accum[i] += gamma[i] * ((input[i] - mean) * inv_std) + beta[i];
        i += 1;
    }
}

#[inline(always)]
pub(crate) fn linear_silu_fused_aligned_sse2(
    weight: &[f32],
    bias: &[f32],
    input: &[f32],
    output: &mut [f32],
    padded_in_dim: usize,
    out_dim: usize,
) {
    let mut o = 0usize;
    while o + 8 <= out_dim {
        let v = dot8_aligned_sse2(weight, bias, input, padded_in_dim, o);
        let v0 = silu_f32x4(f32x4::from_array(v[0..4].try_into().unwrap()));
        let v1 = silu_f32x4(f32x4::from_array(v[4..8].try_into().unwrap()));
        output[o..o + 4].copy_from_slice(&v0.to_array());
        output[o + 4..o + 8].copy_from_slice(&v1.to_array());
        o += 8;
    }
    while o + 4 <= out_dim {
        let v = dot4_aligned_sse2(weight, bias, input, padded_in_dim, o);
        output[o..o + 4].copy_from_slice(&silu_f32x4(f32x4::from_array(v)).to_array());
        o += 4;
    }
    while o < out_dim {
        let x = dot1_aligned_sse2(weight, bias, input, padded_in_dim, o);
        output[o] = x * sigmoid_scalar(x);
        o += 1;
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) fn linear_preln_fused_aligned_sse2<const SILU: bool>(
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
    let mut sum_v = f32x4::ZERO;
    let mut sq_v = f32x4::ZERO;
    let mut sum_tail = 0.0f32;
    let mut sq_tail = 0.0f32;
    let mut o = 0usize;
    while o + 8 <= out_dim {
        let v = dot8_aligned_sse2(weight, bias, input, padded_in_dim, o);
        hidden_out[o..o + 8].copy_from_slice(&v);
        let v0 = f32x4::from_array(v[0..4].try_into().unwrap());
        let v1 = f32x4::from_array(v[4..8].try_into().unwrap());
        sum_v += v0 + v1;
        sq_v = v0.mul_add(v0, sq_v);
        sq_v = v1.mul_add(v1, sq_v);
        o += 8;
    }
    while o < out_dim {
        let v = dot1_aligned_sse2(weight, bias, input, padded_in_dim, o);
        hidden_out[o] = v;
        sum_tail += v;
        sq_tail += v * v;
        o += 1;
    }
    let inv_n = 1.0 / out_dim as f32;
    let mean = (sum_v.reduce_add() + sum_tail) * inv_n;
    let var = ((sq_v.reduce_add() + sq_tail) * inv_n - mean * mean).max(0.0);
    let inv_std = (var + LAYER_NORM_EPS).sqrt().recip();
    apply_layer_norm_from_stats_sse2::<SILU>(
        hidden_out,
        preln_gamma,
        preln_beta,
        norm_out,
        mean,
        inv_std,
    );
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) fn linear_resadd_preln_fused_aligned_sse2<const SILU: bool>(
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
    let mut sum_v = f32x4::ZERO;
    let mut sq_v = f32x4::ZERO;
    let mut sum_tail = 0.0f32;
    let mut sq_tail = 0.0f32;
    let mut o = 0usize;
    while o + 8 <= out_dim {
        let d = dot8_aligned_sse2(weight, bias, input, padded_in_dim, o);
        let u0 = f32x4::from_array(residual[o..o + 4].try_into().unwrap())
            + f32x4::from_array(d[0..4].try_into().unwrap());
        let u1 = f32x4::from_array(residual[o + 4..o + 8].try_into().unwrap())
            + f32x4::from_array(d[4..8].try_into().unwrap());
        residual[o..o + 4].copy_from_slice(&u0.to_array());
        residual[o + 4..o + 8].copy_from_slice(&u1.to_array());
        sum_v += u0 + u1;
        sq_v = u0.mul_add(u0, sq_v);
        sq_v = u1.mul_add(u1, sq_v);
        o += 8;
    }
    while o < out_dim {
        let updated = residual[o] + dot1_aligned_sse2(weight, bias, input, padded_in_dim, o);
        residual[o] = updated;
        sum_tail += updated;
        sq_tail += updated * updated;
        o += 1;
    }
    let inv_n = 1.0 / out_dim as f32;
    let mean = (sum_v.reduce_add() + sum_tail) * inv_n;
    let var = ((sq_v.reduce_add() + sq_tail) * inv_n - mean * mean).max(0.0);
    let inv_std = (var + LAYER_NORM_EPS).sqrt().recip();
    apply_layer_norm_from_stats_sse2::<SILU>(
        residual, next_gamma, next_beta, norm_out, mean, inv_std,
    );
}

#[inline(always)]
pub(crate) fn add_assign_slice_sse2(dst: &mut [f32], src: &[f32]) {
    let n = dst.len();
    let mut i = 0usize;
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

#[inline(always)]
fn add_slices_sse2(a: &[f32], b: &[f32], dst: &mut [f32]) {
    let n = a.len();
    let mut i = 0usize;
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

#[inline(always)]
fn linear_forward_batch4_aligned_sse2(
    weight: &[f32],
    bias: &[f32],
    inputs: [&[f32]; 4],
    outputs: [&mut [f32]; 4],
    padded_in_dim: usize,
    out_dim: usize,
) {
    let (x0_s, x1_s, x2_s, x3_s) = (inputs[0], inputs[1], inputs[2], inputs[3]);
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

/// SSE2 / portable single-pass 16-bin HL-Gauss `(mean, std)` decoder.
#[inline(always)]
pub(crate) fn decode_hl_gauss_16_sse2<const NEED_STD: bool>(
    logits: &[f32; 16],
    max_l: f32,
    range_min: f32,
    range_max: f32,
) -> (f32, f32) {
    let step = (range_max - range_min) / 15.0;
    let m = f32x4::splat(max_l);
    let e0 = fast_exp_f32x4(f32x4::from_array(logits[0..4].try_into().unwrap()) - m);
    let e1 = fast_exp_f32x4(f32x4::from_array(logits[4..8].try_into().unwrap()) - m);
    let e2 = fast_exp_f32x4(f32x4::from_array(logits[8..12].try_into().unwrap()) - m);
    let e3 = fast_exp_f32x4(f32x4::from_array(logits[12..16].try_into().unwrap()) - m);
    let i0 = f32x4::from_array([0.0, 1.0, 2.0, 3.0]);
    let i1 = f32x4::from_array([4.0, 5.0, 6.0, 7.0]);
    let i2 = f32x4::from_array([8.0, 9.0, 10.0, 11.0]);
    let i3 = f32x4::from_array([12.0, 13.0, 14.0, 15.0]);
    let sum_e = ((e0 + e1) + (e2 + e3)).reduce_add();
    if sum_e <= 0.0 || !sum_e.is_finite() {
        return (0.5 * (range_min + range_max), 0.0);
    }
    let inv_sum = 1.0 / sum_e;
    let mean_idx = ((e0 * i0 + e1 * i1) + (e2 * i2 + e3 * i3)).reduce_add() * inv_sum;
    let mean = (range_min + mean_idx * step).clamp(range_min, range_max);
    if !NEED_STD {
        return (mean, 0.0);
    }
    let mv = f32x4::splat(mean_idx);
    let d0 = i0 - mv;
    let d1 = i1 - mv;
    let d2 = i2 - mv;
    let d3 = i3 - mv;
    let var_idx = (((e0 * (d0 * d0) + e1 * (d1 * d1)) + (e2 * (d2 * d2) + e3 * (d3 * d3)))
        .reduce_add()
        * inv_sum)
        .max(0.0);
    (mean, var_idx.sqrt() * step)
}

// ============================================================================
// Public Runtime-Dispatched Single-Operator Entry Points
// ============================================================================

/// 纯安全运行时多指令集派发矩阵向量乘加（输入维度与权重行宽均已按 16 宽对齐零填充）：
/// `output[o] = bias[o] + dot(weight[o], input)`。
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

    struct Op<'a> {
        weight: &'a [f32],
        bias: &'a [f32],
        input: &'a [f32],
        output: &'a mut [f32],
        padded_in_dim: usize,
        out_dim: usize,
    }
    impl SimdDispatchOp for Op<'_> {
        type Output = ();
        #[inline(always)]
        fn run_simd<S: Simd>(self, simd: S) {
            linear_forward_vec_aligned_simd(
                simd,
                self.weight,
                self.bias,
                self.input,
                self.output,
                self.padded_in_dim,
                self.out_dim,
            );
        }
        #[inline(always)]
        fn run_sse2(self) {
            linear_forward_vec_aligned_sse2(
                self.weight,
                self.bias,
                self.input,
                self.output,
                self.padded_in_dim,
                self.out_dim,
            );
        }
    }
    dispatch_simd(Op {
        weight,
        bias,
        input,
        output,
        padded_in_dim,
        out_dim,
    });
}

/// 通用安全运行时多指令集派发矩阵向量乘加（支持任意未对齐输入维数）。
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

    struct Op<'a> {
        weight: &'a [f32],
        bias: &'a [f32],
        input: &'a [f32],
        output: &'a mut [f32],
        in_dim: usize,
        out_dim: usize,
    }
    impl SimdDispatchOp for Op<'_> {
        type Output = ();
        #[inline(always)]
        fn run_simd<S: Simd>(self, simd: S) {
            linear_forward_vec_simd(
                simd,
                self.weight,
                self.bias,
                self.input,
                self.output,
                self.in_dim,
                self.out_dim,
            );
        }
        #[inline(always)]
        fn run_sse2(self) {
            linear_forward_vec_sse2(
                self.weight,
                self.bias,
                self.input,
                self.output,
                self.in_dim,
                self.out_dim,
            );
        }
    }
    dispatch_simd(Op {
        weight,
        bias,
        input,
        output,
        in_dim,
        out_dim,
    });
}

/// Vectorized SiLU forward (`y = x * sigmoid(x)`) using 4th-order minimax `fast_exp`.
#[inline]
pub fn apply_silu_simd(input: &[f32], output: &mut [f32]) {
    debug_assert_eq!(input.len(), output.len());
    struct Op<'a>(&'a [f32], &'a mut [f32]);
    impl SimdDispatchOp for Op<'_> {
        type Output = ();
        #[inline(always)]
        fn run_simd<S: Simd>(self, simd: S) {
            apply_silu_simd_with(simd, self.0, self.1);
        }
        #[inline(always)]
        fn run_sse2(self) {
            apply_silu_sse2(self.0, self.1);
        }
    }
    dispatch_simd(Op(input, output));
}

/// 1-pass `(sum, sum_sq)` 向量化 LayerNorm 统计量计算，返回 `(mean, inv_std)`。
#[inline]
pub fn layer_norm_stats_simd(input: &[f32]) -> (f32, f32) {
    struct Op<'a>(&'a [f32]);
    impl SimdDispatchOp for Op<'_> {
        type Output = (f32, f32);
        #[inline(always)]
        fn run_simd<S: Simd>(self, simd: S) -> (f32, f32) {
            layer_norm_stats_simd_with(simd, self.0)
        }
        #[inline(always)]
        fn run_sse2(self) -> (f32, f32) {
            layer_norm_stats_sse2(self.0)
        }
    }
    dispatch_simd(Op(input))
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
    struct Op<'a>(&'a [f32], &'a [f32], &'a [f32], &'a mut [f32]);
    impl SimdDispatchOp for Op<'_> {
        type Output = ();
        #[inline(always)]
        fn run_simd<S: Simd>(self, simd: S) {
            layer_norm_forward_infer_simd_with(simd, self.0, self.1, self.2, self.3);
        }
        #[inline(always)]
        fn run_sse2(self) {
            layer_norm_forward_infer_sse2(self.0, self.1, self.2, self.3);
        }
    }
    dispatch_simd(Op(input, gamma, beta, output));
}

/// 融合 1-pass `LayerNorm + fast_SiLU` 推理：`output = SiLU(gamma * (input - mean) * inv_std + beta)`。
#[inline]
pub fn layer_norm_silu_infer_simd(input: &[f32], gamma: &[f32], beta: &[f32], output: &mut [f32]) {
    debug_assert_eq!(input.len(), gamma.len());
    debug_assert_eq!(input.len(), beta.len());
    debug_assert_eq!(input.len(), output.len());
    struct Op<'a>(&'a [f32], &'a [f32], &'a [f32], &'a mut [f32]);
    impl SimdDispatchOp for Op<'_> {
        type Output = ();
        #[inline(always)]
        fn run_simd<S: Simd>(self, simd: S) {
            layer_norm_silu_infer_simd_with(simd, self.0, self.1, self.2, self.3);
        }
        #[inline(always)]
        fn run_sse2(self) {
            layer_norm_silu_infer_sse2(self.0, self.1, self.2, self.3);
        }
    }
    dispatch_simd(Op(input, gamma, beta, output));
}

/// 融合 1-pass `LayerNorm + 残差相加` 推理：`accum += gamma * (input - mean) * inv_std + beta`。
#[inline]
pub fn layer_norm_add_infer_simd(input: &[f32], gamma: &[f32], beta: &[f32], accum: &mut [f32]) {
    debug_assert_eq!(input.len(), gamma.len());
    debug_assert_eq!(input.len(), beta.len());
    debug_assert_eq!(input.len(), accum.len());
    struct Op<'a>(&'a [f32], &'a [f32], &'a [f32], &'a mut [f32]);
    impl SimdDispatchOp for Op<'_> {
        type Output = ();
        #[inline(always)]
        fn run_simd<S: Simd>(self, simd: S) {
            layer_norm_add_infer_simd_with(simd, self.0, self.1, self.2, self.3);
        }
        #[inline(always)]
        fn run_sse2(self) {
            layer_norm_add_infer_sse2(self.0, self.1, self.2, self.3);
        }
    }
    dispatch_simd(Op(input, gamma, beta, accum));
}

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
    struct Op<'a> {
        weight: &'a [f32],
        bias: &'a [f32],
        input: &'a [f32],
        output: &'a mut [f32],
        padded_in_dim: usize,
        out_dim: usize,
    }
    impl SimdDispatchOp for Op<'_> {
        type Output = ();
        #[inline(always)]
        fn run_simd<S: Simd>(self, simd: S) {
            linear_silu_fused_aligned_simd(
                simd,
                self.weight,
                self.bias,
                self.input,
                self.output,
                self.padded_in_dim,
                self.out_dim,
            );
        }
        #[inline(always)]
        fn run_sse2(self) {
            linear_silu_fused_aligned_sse2(
                self.weight,
                self.bias,
                self.input,
                self.output,
                self.padded_in_dim,
                self.out_dim,
            );
        }
    }
    dispatch_simd(Op {
        weight,
        bias,
        input,
        output,
        padded_in_dim,
        out_dim,
    });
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

    struct Op<'a> {
        weight: &'a [f32],
        bias: &'a [f32],
        input: &'a [f32],
        hidden_out: &'a mut [f32],
        preln_gamma: &'a [f32],
        preln_beta: &'a [f32],
        norm_out: &'a mut [f32],
        padded_in_dim: usize,
        out_dim: usize,
    }
    impl SimdDispatchOp for Op<'_> {
        type Output = ();
        #[inline(always)]
        fn run_simd<S: Simd>(self, simd: S) {
            linear_preln_fused_aligned_simd::<S, false>(
                simd,
                self.weight,
                self.bias,
                self.input,
                self.hidden_out,
                self.preln_gamma,
                self.preln_beta,
                self.norm_out,
                self.padded_in_dim,
                self.out_dim,
            );
        }
        #[inline(always)]
        fn run_sse2(self) {
            linear_preln_fused_aligned_sse2::<false>(
                self.weight,
                self.bias,
                self.input,
                self.hidden_out,
                self.preln_gamma,
                self.preln_beta,
                self.norm_out,
                self.padded_in_dim,
                self.out_dim,
            );
        }
    }
    dispatch_simd(Op {
        weight,
        bias,
        input,
        hidden_out,
        preln_gamma,
        preln_beta,
        norm_out,
        padded_in_dim,
        out_dim,
    });
}

/// Pre-LN 残差融合算子（`Linear2 + Residual Add + Next Pre-LN`）。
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

    struct Op<'a> {
        weight: &'a [f32],
        bias: &'a [f32],
        input: &'a [f32],
        residual: &'a mut [f32],
        next_gamma: &'a [f32],
        next_beta: &'a [f32],
        norm_out: &'a mut [f32],
        padded_in_dim: usize,
        out_dim: usize,
    }
    impl SimdDispatchOp for Op<'_> {
        type Output = ();
        #[inline(always)]
        fn run_simd<S: Simd>(self, simd: S) {
            linear_resadd_preln_fused_aligned_simd::<S, false>(
                simd,
                self.weight,
                self.bias,
                self.input,
                self.residual,
                self.next_gamma,
                self.next_beta,
                self.norm_out,
                self.padded_in_dim,
                self.out_dim,
            );
        }
        #[inline(always)]
        fn run_sse2(self) {
            linear_resadd_preln_fused_aligned_sse2::<false>(
                self.weight,
                self.bias,
                self.input,
                self.residual,
                self.next_gamma,
                self.next_beta,
                self.norm_out,
                self.padded_in_dim,
                self.out_dim,
            );
        }
    }
    dispatch_simd(Op {
        weight,
        bias,
        input,
        residual,
        next_gamma,
        next_beta,
        norm_out,
        padded_in_dim,
        out_dim,
    });
}

/// 纯安全 FP32 微批 GEMM（`B = 4`，输入维度按 16 宽对齐）。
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

    struct Op<'a> {
        weight: &'a [f32],
        bias: &'a [f32],
        inputs: [&'a [f32]; 4],
        outputs: [&'a mut [f32]; 4],
        padded_in_dim: usize,
        out_dim: usize,
    }
    impl SimdDispatchOp for Op<'_> {
        type Output = ();
        #[inline(always)]
        fn run_simd<S: Simd>(self, simd: S) {
            linear_forward_batch4_aligned_simd(
                simd,
                self.weight,
                self.bias,
                self.inputs,
                self.outputs,
                self.padded_in_dim,
                self.out_dim,
            );
        }
        #[inline(always)]
        fn run_sse2(self) {
            linear_forward_batch4_aligned_sse2(
                self.weight,
                self.bias,
                self.inputs,
                self.outputs,
                self.padded_in_dim,
                self.out_dim,
            );
        }
    }
    dispatch_simd(Op {
        weight,
        bias,
        inputs,
        outputs,
        padded_in_dim,
        out_dim,
    });
}

/// Vectorized elementwise `dst[i] += src[i]`.
#[inline]
pub fn add_assign_slice_simd(dst: &mut [f32], src: &[f32]) {
    debug_assert_eq!(dst.len(), src.len());
    struct Op<'a>(&'a mut [f32], &'a [f32]);
    impl SimdDispatchOp for Op<'_> {
        type Output = ();
        #[inline(always)]
        fn run_simd<S: Simd>(self, simd: S) {
            add_assign_slice_simd_with(simd, self.0, self.1);
        }
        #[inline(always)]
        fn run_sse2(self) {
            add_assign_slice_sse2(self.0, self.1);
        }
    }
    dispatch_simd(Op(dst, src));
}

/// Vectorized elementwise `dst[i] = a[i] + b[i]`.
#[inline]
pub fn add_slices_simd(a: &[f32], b: &[f32], dst: &mut [f32]) {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), dst.len());
    struct Op<'a>(&'a [f32], &'a [f32], &'a mut [f32]);
    impl SimdDispatchOp for Op<'_> {
        type Output = ();
        #[inline(always)]
        fn run_simd<S: Simd>(self, simd: S) {
            add_slices_simd_with(simd, self.0, self.1, self.2);
        }
        #[inline(always)]
        fn run_sse2(self) {
            add_slices_sse2(self.0, self.1, self.2);
        }
    }
    dispatch_simd(Op(a, b, dst));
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

#[inline(always)]
fn load_bias_simd<S: Simd>(simd: S, bias: &[f32], o: usize, out_dim: usize) -> S::f32s {
    if o + S::F32_LANES <= out_dim {
        S::as_simd_f32s(&bias[o..o + S::F32_LANES]).0[0]
    } else if o < out_dim {
        simd.partial_load_f32s(&bias[o..out_dim])
    } else {
        simd.splat_f32s(0.0)
    }
}

#[inline(always)]
fn store_out_simd<S: Simd>(simd: S, dst: &mut [f32], o: usize, out_dim: usize, val: S::f32s) {
    if o + S::F32_LANES <= out_dim {
        S::as_mut_simd_f32s(&mut dst[o..o + S::F32_LANES]).0[0] = val;
    } else if o < out_dim {
        simd.partial_store_f32s(&mut dst[o..out_dim], val);
    }
}

#[inline(always)]
fn load_bias_o4_sse2(bias: &[f32], o: usize, out_dim: usize) -> f32x4 {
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

#[inline(always)]
fn linear_packed_batch_o16_with_xt_simd<S: Simd, const B: usize, const SILU: bool>(
    simd: S,
    packed_w: &[f32],
    bias: &[f32],
    x_t: &[[f32; B]],
    outputs: &mut [&mut [f32]; B],
    padded_in_dim: usize,
    out_dim: usize,
) {
    let out_tiles = out_dim.div_ceil(16);
    let tile_stride = padded_in_dim * 16;

    if const { S::F32_LANES == 16 && S::REGISTER_COUNT >= 32 } {
        let mut t = 0usize;
        if B <= 8 {
            while t + 2 <= out_tiles {
                let o0 = t * 16;
                let o1 = (t + 1) * 16;
                let b0 = load_bias_simd(simd, bias, o0, out_dim);
                let b1 = load_bias_simd(simd, bias, o1, out_dim);
                let mut a0 = [b0; B];
                let mut a1 = [b1; B];
                let w0_c = S::as_simd_f32s(&packed_w[t * tile_stride..(t + 1) * tile_stride]).0;
                let w1_c =
                    S::as_simd_f32s(&packed_w[(t + 1) * tile_stride..(t + 2) * tile_stride]).0;
                let n = padded_in_dim;
                let w0_c = &w0_c[..n];
                let w1_c = &w1_c[..n];
                let x_s = &x_t[..n];

                for k in 0..n {
                    let w0 = w0_c[k];
                    let w1 = w1_c[k];
                    let xk = &x_s[k];
                    for b in 0..B {
                        let xv = simd.splat_f32s(xk[b]);
                        a0[b] = simd.mul_add_e_f32s(w0, xv, a0[b]);
                        a1[b] = simd.mul_add_e_f32s(w1, xv, a1[b]);
                    }
                }

                for b in 0..B {
                    let v0 = if SILU { silu_simd(simd, a0[b]) } else { a0[b] };
                    let v1 = if SILU { silu_simd(simd, a1[b]) } else { a1[b] };
                    store_out_simd(simd, outputs[b], o0, out_dim, v0);
                    store_out_simd(simd, outputs[b], o1, out_dim, v1);
                }
                t += 2;
            }
        }
        while t < out_tiles {
            let o0 = t * 16;
            let b0 = load_bias_simd(simd, bias, o0, out_dim);
            let mut a0 = [b0; B];
            let w0_c = &S::as_simd_f32s(&packed_w[t * tile_stride..(t + 1) * tile_stride]).0
                [..padded_in_dim];
            let x_s = &x_t[..padded_in_dim];
            for k in 0..padded_in_dim {
                let w0 = w0_c[k];
                let xk = &x_s[k];
                for b in 0..B {
                    a0[b] = simd.mul_add_e_f32s(w0, simd.splat_f32s(xk[b]), a0[b]);
                }
            }
            for b in 0..B {
                let v0 = if SILU { silu_simd(simd, a0[b]) } else { a0[b] };
                store_out_simd(simd, outputs[b], o0, out_dim, v0);
            }
            t += 1;
        }
    } else {
        let sub_per_tile = 16 / S::F32_LANES;
        for t in 0..out_tiles {
            let w_c = S::as_simd_f32s(&packed_w[t * tile_stride..(t + 1) * tile_stride]).0;
            let o_tile = t * 16;
            for sub in 0..sub_per_tile {
                let o_base = o_tile + sub * S::F32_LANES;
                if o_base >= out_dim {
                    break;
                }
                let b_vec = load_bias_simd(simd, bias, o_base, out_dim);
                let mut b0 = 0usize;
                while b0 < B {
                    let chunk = (B - b0).min(8);
                    let mut acc = [b_vec; 8];
                    for (k, xk) in x_t[..padded_in_dim].iter().enumerate() {
                        let wv = w_c[k * sub_per_tile + sub];
                        for j in 0..chunk {
                            acc[j] = simd.mul_add_e_f32s(wv, simd.splat_f32s(xk[b0 + j]), acc[j]);
                        }
                    }
                    for (j, &acc_j) in acc.iter().enumerate().take(chunk) {
                        let v = if SILU { silu_simd(simd, acc_j) } else { acc_j };
                        store_out_simd(simd, outputs[b0 + j], o_base, out_dim, v);
                    }
                    b0 += chunk;
                }
            }
        }
    }
}

#[inline(always)]
fn linear_packed_batch_o16_with_xt_sse2<const B: usize, const SILU: bool>(
    packed_w: &[f32],
    bias: &[f32],
    x_t: &[[f32; B]],
    outputs: &mut [&mut [f32]; B],
    padded_in_dim: usize,
    out_dim: usize,
) {
    let out_tiles = out_dim.div_ceil(16);
    let tile_stride = padded_in_dim * 16;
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
            let b_vec = load_bias_o4_sse2(bias, o_base, out_dim);
            let mut b0 = 0usize;
            while b0 < B {
                let chunk = (B - b0).min(8);
                let mut acc = [b_vec; 8];
                for (wc, xk) in w_s
                    .as_chunks::<16>()
                    .0
                    .iter()
                    .zip(x_t[..padded_in_dim].iter())
                {
                    let wv = f32x4::from_array(wc[lane_off..lane_off + 4].try_into().unwrap());
                    for j in 0..chunk {
                        acc[j] = wv.mul_add(f32x4::splat(xk[b0 + j]), acc[j]);
                    }
                }
                for (j, &acc_j) in acc.iter().enumerate().take(chunk) {
                    let v = if SILU { silu_f32x4(acc_j) } else { acc_j };
                    let arr = v.to_array();
                    outputs[b0 + j][o_base..o_base + rem].copy_from_slice(&arr[..rem]);
                }
                b0 += chunk;
            }
        }
    }
}

#[inline]
pub(crate) fn linear_packed_batch_o16_impl_simd<S: Simd, const B: usize, const SILU: bool>(
    simd: S,
    packed_w: &[f32],
    bias: &[f32],
    inputs: &[&[f32]; B],
    outputs: &mut [&mut [f32]; B],
    padded_in_dim: usize,
    out_dim: usize,
) {
    if padded_in_dim <= PACKED_MAX_STACK_IN_DIM {
        let mut x_t = [[0.0f32; B]; PACKED_MAX_STACK_IN_DIM];
        for b in 0..B {
            let src = inputs[b];
            for (xk, &val) in x_t[..src.len()].iter_mut().zip(src.iter()) {
                xk[b] = val;
            }
        }
        linear_packed_batch_o16_with_xt_simd::<S, B, SILU>(
            simd,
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
        linear_packed_batch_o16_with_xt_simd::<S, B, SILU>(
            simd,
            packed_w,
            bias,
            &x_t,
            outputs,
            padded_in_dim,
            out_dim,
        );
    }
}

#[inline]
pub(crate) fn linear_packed_batch_o16_impl_sse2<const B: usize, const SILU: bool>(
    packed_w: &[f32],
    bias: &[f32],
    inputs: &[&[f32]; B],
    outputs: &mut [&mut [f32]; B],
    padded_in_dim: usize,
    out_dim: usize,
) {
    if padded_in_dim <= PACKED_MAX_STACK_IN_DIM {
        let mut x_t = [[0.0f32; B]; PACKED_MAX_STACK_IN_DIM];
        for b in 0..B {
            let src = inputs[b];
            for (xk, &val) in x_t[..src.len()].iter_mut().zip(src.iter()) {
                xk[b] = val;
            }
        }
        linear_packed_batch_o16_with_xt_sse2::<B, SILU>(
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
        linear_packed_batch_o16_with_xt_sse2::<B, SILU>(
            packed_w,
            bias,
            &x_t,
            outputs,
            padded_in_dim,
            out_dim,
        );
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

    struct Op<'a, 'b, const B: usize, const SILU: bool> {
        packed_w: &'a [f32],
        bias: &'a [f32],
        inputs: &'a [&'a [f32]; B],
        outputs: &'a mut [&'b mut [f32]; B],
        padded_in_dim: usize,
        out_dim: usize,
    }
    impl<const B: usize, const SILU: bool> SimdDispatchOp for Op<'_, '_, B, SILU> {
        type Output = ();
        #[inline(always)]
        fn run_simd<S: Simd>(self, simd: S) {
            linear_packed_batch_o16_impl_simd::<S, B, SILU>(
                simd,
                self.packed_w,
                self.bias,
                self.inputs,
                self.outputs,
                self.padded_in_dim,
                self.out_dim,
            );
        }
        #[inline(always)]
        fn run_sse2(self) {
            linear_packed_batch_o16_impl_sse2::<B, SILU>(
                self.packed_w,
                self.bias,
                self.inputs,
                self.outputs,
                self.padded_in_dim,
                self.out_dim,
            );
        }
    }
    dispatch_simd(Op::<B, SILU> {
        packed_w,
        bias,
        inputs,
        outputs,
        padded_in_dim,
        out_dim,
    });
}

/// 纯安全运行时多指令集派发 Packed `[out_tiles][padded_in_dim][16]` 多批线性层：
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

/// 纯安全运行时多指令集派发 Packed `[out_tiles][padded_in_dim][16]` 融合 `Linear + SiLU` 多批内核。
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
#[inline(always)]
fn linear_packed_batch_o16_preln_with_xt_simd<S: Simd, const B: usize, const RESADD: bool>(
    simd: S,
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
    let mut sum_v = [simd.splat_f32s(0.0); B];
    let mut sq_v = [simd.splat_f32s(0.0); B];

    if const { S::F32_LANES == 16 && S::REGISTER_COUNT >= 32 } {
        let mut t = 0usize;
        if B <= 8 {
            while t + 2 <= out_tiles {
                let o0 = t * 16;
                let o1 = (t + 1) * 16;
                let b0 = load_bias_simd(simd, bias, o0, out_dim);
                let b1 = load_bias_simd(simd, bias, o1, out_dim);
                let mut a0 = [b0; B];
                let mut a1 = [b1; B];
                let w0_c = &S::as_simd_f32s(&packed_w[t * tile_stride..(t + 1) * tile_stride]).0
                    [..padded_in_dim];
                let w1_c =
                    &S::as_simd_f32s(&packed_w[(t + 1) * tile_stride..(t + 2) * tile_stride]).0
                        [..padded_in_dim];
                let x_s = &x_t[..padded_in_dim];

                for k in 0..padded_in_dim {
                    let w0 = w0_c[k];
                    let w1 = w1_c[k];
                    let xk = &x_s[k];
                    for b in 0..B {
                        let xv = simd.splat_f32s(xk[b]);
                        a0[b] = simd.mul_add_e_f32s(w0, xv, a0[b]);
                        a1[b] = simd.mul_add_e_f32s(w1, xv, a1[b]);
                    }
                }

                let rem1 = out_dim - o1;
                for b in 0..B {
                    let h0_slot = &mut S::as_mut_simd_f32s(&mut hidden[b][o0..o0 + 16]).0[0];
                    let v0 = if RESADD {
                        simd.add_f32s(*h0_slot, a0[b])
                    } else {
                        a0[b]
                    };
                    *h0_slot = v0;
                    sum_v[b] = simd.add_f32s(sum_v[b], v0);
                    sq_v[b] = simd.mul_add_e_f32s(v0, v0, sq_v[b]);

                    if rem1 >= 16 {
                        let h1_slot = &mut S::as_mut_simd_f32s(&mut hidden[b][o1..o1 + 16]).0[0];
                        let v1 = if RESADD {
                            simd.add_f32s(*h1_slot, a1[b])
                        } else {
                            a1[b]
                        };
                        *h1_slot = v1;
                        sum_v[b] = simd.add_f32s(sum_v[b], v1);
                        sq_v[b] = simd.mul_add_e_f32s(v1, v1, sq_v[b]);
                    } else {
                        let mut tmp = [0.0f32; 16];
                        S::as_mut_simd_f32s(&mut tmp).0[0] = a1[b];
                        for j in 0..rem1 {
                            let val = if RESADD {
                                hidden[b][o1 + j] + tmp[j]
                            } else {
                                tmp[j]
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
            let b0 = load_bias_simd(simd, bias, o0, out_dim);
            let mut a0 = [b0; B];
            let w0_c = &S::as_simd_f32s(&packed_w[t * tile_stride..(t + 1) * tile_stride]).0
                [..padded_in_dim];
            let x_s = &x_t[..padded_in_dim];
            for k in 0..padded_in_dim {
                let w0 = w0_c[k];
                let xk = &x_s[k];
                for b in 0..B {
                    a0[b] = simd.mul_add_e_f32s(w0, simd.splat_f32s(xk[b]), a0[b]);
                }
            }
            let rem0 = out_dim - o0;
            for b in 0..B {
                if rem0 >= 16 {
                    let h0_slot = &mut S::as_mut_simd_f32s(&mut hidden[b][o0..o0 + 16]).0[0];
                    let v0 = if RESADD {
                        simd.add_f32s(*h0_slot, a0[b])
                    } else {
                        a0[b]
                    };
                    *h0_slot = v0;
                    sum_v[b] = simd.add_f32s(sum_v[b], v0);
                    sq_v[b] = simd.mul_add_e_f32s(v0, v0, sq_v[b]);
                } else {
                    let mut tmp = [0.0f32; 16];
                    S::as_mut_simd_f32s(&mut tmp).0[0] = a0[b];
                    for j in 0..rem0 {
                        let val = if RESADD {
                            hidden[b][o0 + j] + tmp[j]
                        } else {
                            tmp[j]
                        };
                        hidden[b][o0 + j] = val;
                        sums[b] += val;
                        sum_sqs[b] += val * val;
                    }
                }
            }
            t += 1;
        }
    } else {
        let sub_per_tile = 16 / S::F32_LANES;
        for t in 0..out_tiles {
            let w_c = S::as_simd_f32s(&packed_w[t * tile_stride..(t + 1) * tile_stride]).0;
            let o_tile = t * 16;
            for sub in 0..sub_per_tile {
                let o_base = o_tile + sub * S::F32_LANES;
                if o_base >= out_dim {
                    break;
                }
                let rem = (out_dim - o_base).min(S::F32_LANES);
                let b_vec = load_bias_simd(simd, bias, o_base, out_dim);
                let mut b0 = 0usize;
                while b0 < B {
                    let chunk = (B - b0).min(8);
                    let mut acc = [b_vec; 8];
                    for (k, xk) in x_t[..padded_in_dim].iter().enumerate() {
                        let wv = w_c[k * sub_per_tile + sub];
                        for j in 0..chunk {
                            acc[j] = simd.mul_add_e_f32s(wv, simd.splat_f32s(xk[b0 + j]), acc[j]);
                        }
                    }
                    if rem == S::F32_LANES {
                        for (j, &acc_j) in acc.iter().enumerate().take(chunk) {
                            let bi = b0 + j;
                            let h_slot = &mut S::as_mut_simd_f32s(
                                &mut hidden[bi][o_base..o_base + S::F32_LANES],
                            )
                            .0[0];
                            let v = if RESADD {
                                simd.add_f32s(*h_slot, acc_j)
                            } else {
                                acc_j
                            };
                            *h_slot = v;
                            sum_v[bi] = simd.add_f32s(sum_v[bi], v);
                            sq_v[bi] = simd.mul_add_e_f32s(v, v, sq_v[bi]);
                        }
                    } else {
                        let mut tmp = [0.0f32; 16];
                        for (j, &acc_j) in acc.iter().enumerate().take(chunk) {
                            let bi = b0 + j;
                            S::as_mut_simd_f32s(&mut tmp[..S::F32_LANES]).0[0] = acc_j;
                            for l in 0..rem {
                                let val = if RESADD {
                                    hidden[bi][o_base + l] + tmp[l]
                                } else {
                                    tmp[l]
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

    let inv_n = 1.0 / out_dim as f32;
    for b in 0..B {
        sums[b] += simd.reduce_sum_f32s(sum_v[b]);
        sum_sqs[b] += simd.reduce_sum_f32s(sq_v[b]);
        let mean = sums[b] * inv_n;
        let var = (sum_sqs[b] * inv_n - mean * mean).max(0.0);
        let inv_std = (var + LAYER_NORM_EPS).sqrt().recip();
        apply_layer_norm_from_stats_simd::<S, false>(
            simd,
            hidden[b],
            gammas[b],
            betas[b],
            norm_out[b],
            mean,
            inv_std,
        );
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn linear_packed_batch_o16_preln_with_xt_sse2<const B: usize, const RESADD: bool>(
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
            let b_vec = load_bias_o4_sse2(bias, o_base, out_dim);
            let mut b0 = 0usize;
            while b0 < B {
                let chunk = (B - b0).min(8);
                let mut acc = [b_vec; 8];
                for (wc, xk) in w_s
                    .as_chunks::<16>()
                    .0
                    .iter()
                    .zip(x_t[..padded_in_dim].iter())
                {
                    let wv = f32x4::from_array(wc[lane_off..lane_off + 4].try_into().unwrap());
                    for j in 0..chunk {
                        acc[j] = wv.mul_add(f32x4::splat(xk[b0 + j]), acc[j]);
                    }
                }
                if rem == 4 {
                    for (j, &acc_j) in acc.iter().enumerate().take(chunk) {
                        let bi = b0 + j;
                        let v = if RESADD {
                            f32x4::from_array(hidden[bi][o_base..o_base + 4].try_into().unwrap())
                                + acc_j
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

    let inv_n = 1.0 / out_dim as f32;
    for b in 0..B {
        sums[b] += sum_v[b].reduce_add();
        sum_sqs[b] += sq_v[b].reduce_add();
        let mean = sums[b] * inv_n;
        let var = (sum_sqs[b] * inv_n - mean * mean).max(0.0);
        let inv_std = (var + LAYER_NORM_EPS).sqrt().recip();
        apply_layer_norm_from_stats_sse2::<false>(
            hidden[b],
            gammas[b],
            betas[b],
            norm_out[b],
            mean,
            inv_std,
        );
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn linear_packed_batch_o16_preln_impl_simd<
    S: Simd,
    const B: usize,
    const RESADD: bool,
>(
    simd: S,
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
    if padded_in_dim <= PACKED_MAX_STACK_IN_DIM {
        let mut x_t = [[0.0f32; B]; PACKED_MAX_STACK_IN_DIM];
        for b in 0..B {
            let src = inputs[b];
            for (xk, &val) in x_t[..src.len()].iter_mut().zip(src.iter()) {
                xk[b] = val;
            }
        }
        linear_packed_batch_o16_preln_with_xt_simd::<S, B, RESADD>(
            simd,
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
        linear_packed_batch_o16_preln_with_xt_simd::<S, B, RESADD>(
            simd,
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

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn linear_packed_batch_o16_preln_impl_sse2<const B: usize, const RESADD: bool>(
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
    if padded_in_dim <= PACKED_MAX_STACK_IN_DIM {
        let mut x_t = [[0.0f32; B]; PACKED_MAX_STACK_IN_DIM];
        for b in 0..B {
            let src = inputs[b];
            for (xk, &val) in x_t[..src.len()].iter_mut().zip(src.iter()) {
                xk[b] = val;
            }
        }
        linear_packed_batch_o16_preln_with_xt_sse2::<B, RESADD>(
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
        linear_packed_batch_o16_preln_with_xt_sse2::<B, RESADD>(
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

    struct Op<'a, 'b, 'c, const B: usize, const RESADD: bool> {
        packed_w: &'a [f32],
        bias: &'a [f32],
        inputs: &'a [&'a [f32]; B],
        hidden: &'a mut [&'b mut [f32]; B],
        gammas: &'a [&'a [f32]; B],
        betas: &'a [&'a [f32]; B],
        norm_out: &'a mut [&'c mut [f32]; B],
        padded_in_dim: usize,
        out_dim: usize,
    }
    impl<const B: usize, const RESADD: bool> SimdDispatchOp for Op<'_, '_, '_, B, RESADD> {
        type Output = ();
        #[inline(always)]
        fn run_simd<S: Simd>(self, simd: S) {
            linear_packed_batch_o16_preln_impl_simd::<S, B, RESADD>(
                simd,
                self.packed_w,
                self.bias,
                self.inputs,
                self.hidden,
                self.gammas,
                self.betas,
                self.norm_out,
                self.padded_in_dim,
                self.out_dim,
            );
        }
        #[inline(always)]
        fn run_sse2(self) {
            linear_packed_batch_o16_preln_impl_sse2::<B, RESADD>(
                self.packed_w,
                self.bias,
                self.inputs,
                self.hidden,
                self.gammas,
                self.betas,
                self.norm_out,
                self.padded_in_dim,
                self.out_dim,
            );
        }
    }
    dispatch_simd(Op::<B, RESADD> {
        packed_w,
        bias,
        inputs,
        hidden,
        gammas,
        betas,
        norm_out,
        padded_in_dim,
        out_dim,
    });
}

/// 纯安全运行时多指令集派发 Packed 融合 `Stem + Per-Sample Pre-LN` 多批内核。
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

/// 纯安全运行时多指令集派发 Packed 融合 `Linear + Residual Add + Per-Sample Next Pre-LN` 多批内核。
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

// ============================================================================
// Pure-safe B=1 Packed [out_tiles][weight_in_stride][16] GEMV & Fused Kernels
// Zero horizontal reductions, zero GPR/SIMD spills, identical k-order across all ISAs.
// ============================================================================

/// Pack `[out_dim, in_dim]` row-major weights into `[out_tiles][in_dim][16]` with custom column
/// permutation `col_order` (length `in_dim`). Used by Stem to place the 101 dynamic feature columns
/// first (`0..101`) and the 27 root-invariant static columns last (`101..128`) with zero extra memory.
pub fn pack_weight_o16_reordered(
    row_major_w: &[f32],
    out_dim: usize,
    in_dim: usize,
    col_order: &[usize],
) -> Vec<f32> {
    debug_assert_eq!(row_major_w.len(), out_dim * in_dim);
    debug_assert_eq!(col_order.len(), in_dim);
    let out_tiles = out_dim.div_ceil(16);
    let mut packed = vec![0.0f32; out_tiles * in_dim * 16];
    let tile_stride = in_dim * 16;

    for t in 0..out_tiles {
        let tile_base = t * tile_stride;
        let o_base = t * 16;
        let valid_lanes = (out_dim - o_base).min(16);
        for (k_dst, &k_src) in col_order.iter().enumerate() {
            let dst = tile_base + k_dst * 16;
            for lane in 0..valid_lanes {
                packed[dst + lane] = row_major_w[(o_base + lane) * in_dim + k_src];
            }
        }
    }
    packed
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) fn linear_packed_b1_o16_simd<S: Simd, const SILU: bool>(
    simd: S,
    packed_w: &[f32],
    bias: &[f32],
    input: &[f32],
    output: &mut [f32],
    weight_in_stride: usize,
    in_dim: usize,
    out_dim: usize,
) {
    let out_tiles = out_dim.div_ceil(16);
    let tile_stride = weight_in_stride * 16;
    let x_s = &input[..in_dim];

    if const { S::F32_LANES == 16 } {
        let mut t = 0usize;
        while t + 4 <= out_tiles && (t + 4) * 16 <= out_dim {
            let o0 = t * 16;
            let b_c = S::as_simd_f32s(&bias[o0..o0 + 64]).0;
            let (mut a0, mut a1, mut a2, mut a3) = (b_c[0], b_c[1], b_c[2], b_c[3]);
            let w0 =
                &S::as_simd_f32s(&packed_w[t * tile_stride..(t + 1) * tile_stride]).0[..in_dim];
            let w1 = &S::as_simd_f32s(&packed_w[(t + 1) * tile_stride..(t + 2) * tile_stride]).0
                [..in_dim];
            let w2 = &S::as_simd_f32s(&packed_w[(t + 2) * tile_stride..(t + 3) * tile_stride]).0
                [..in_dim];
            let w3 = &S::as_simd_f32s(&packed_w[(t + 3) * tile_stride..(t + 4) * tile_stride]).0
                [..in_dim];
            for k in 0..in_dim {
                let xv = simd.splat_f32s(x_s[k]);
                a0 = simd.mul_add_e_f32s(w0[k], xv, a0);
                a1 = simd.mul_add_e_f32s(w1[k], xv, a1);
                a2 = simd.mul_add_e_f32s(w2[k], xv, a2);
                a3 = simd.mul_add_e_f32s(w3[k], xv, a3);
            }
            let om = S::as_mut_simd_f32s(&mut output[o0..o0 + 64]).0;
            om[0] = if SILU { silu_simd(simd, a0) } else { a0 };
            om[1] = if SILU { silu_simd(simd, a1) } else { a1 };
            om[2] = if SILU { silu_simd(simd, a2) } else { a2 };
            om[3] = if SILU { silu_simd(simd, a3) } else { a3 };
            t += 4;
        }
        while t < out_tiles {
            let o0 = t * 16;
            let mut a0 = load_bias_simd(simd, bias, o0, out_dim);
            let w0 =
                &S::as_simd_f32s(&packed_w[t * tile_stride..(t + 1) * tile_stride]).0[..in_dim];
            for k in 0..in_dim {
                a0 = simd.mul_add_e_f32s(w0[k], simd.splat_f32s(x_s[k]), a0);
            }
            let v0 = if SILU { silu_simd(simd, a0) } else { a0 };
            store_out_simd(simd, output, o0, out_dim, v0);
            t += 1;
        }
    } else if const { S::F32_LANES == 8 } {
        let mut t = 0usize;
        while t + 2 <= out_tiles && (t + 2) * 16 <= out_dim {
            let o0 = t * 16;
            let b_c = S::as_simd_f32s(&bias[o0..o0 + 32]).0;
            let (mut a0, mut a1, mut a2, mut a3) = (b_c[0], b_c[1], b_c[2], b_c[3]);
            let w0 =
                &S::as_simd_f32s(&packed_w[t * tile_stride..(t + 1) * tile_stride]).0[..in_dim * 2];
            let w1 = &S::as_simd_f32s(&packed_w[(t + 1) * tile_stride..(t + 2) * tile_stride]).0
                [..in_dim * 2];
            for k in 0..in_dim {
                let xv = simd.splat_f32s(x_s[k]);
                a0 = simd.mul_add_e_f32s(w0[2 * k], xv, a0);
                a1 = simd.mul_add_e_f32s(w0[2 * k + 1], xv, a1);
                a2 = simd.mul_add_e_f32s(w1[2 * k], xv, a2);
                a3 = simd.mul_add_e_f32s(w1[2 * k + 1], xv, a3);
            }
            let om = S::as_mut_simd_f32s(&mut output[o0..o0 + 32]).0;
            om[0] = if SILU { silu_simd(simd, a0) } else { a0 };
            om[1] = if SILU { silu_simd(simd, a1) } else { a1 };
            om[2] = if SILU { silu_simd(simd, a2) } else { a2 };
            om[3] = if SILU { silu_simd(simd, a3) } else { a3 };
            t += 2;
        }
        while t < out_tiles {
            let o0 = t * 16;
            let w0 =
                &S::as_simd_f32s(&packed_w[t * tile_stride..(t + 1) * tile_stride]).0[..in_dim * 2];
            if o0 + 8 < out_dim {
                let mut a0 = load_bias_simd(simd, bias, o0, out_dim);
                let mut a1 = load_bias_simd(simd, bias, o0 + 8, out_dim);
                for k in 0..in_dim {
                    let xv = simd.splat_f32s(x_s[k]);
                    a0 = simd.mul_add_e_f32s(w0[2 * k], xv, a0);
                    a1 = simd.mul_add_e_f32s(w0[2 * k + 1], xv, a1);
                }
                let v0 = if SILU { silu_simd(simd, a0) } else { a0 };
                let v1 = if SILU { silu_simd(simd, a1) } else { a1 };
                store_out_simd(simd, output, o0, out_dim, v0);
                store_out_simd(simd, output, o0 + 8, out_dim, v1);
            } else {
                let mut a0 = load_bias_simd(simd, bias, o0, out_dim);
                for k in 0..in_dim {
                    a0 = simd.mul_add_e_f32s(w0[2 * k], simd.splat_f32s(x_s[k]), a0);
                }
                let v0 = if SILU { silu_simd(simd, a0) } else { a0 };
                store_out_simd(simd, output, o0, out_dim, v0);
            }
            t += 1;
        }
    } else {
        // 4-lane SIMD (ARM64 NEON)
        for t in 0..out_tiles {
            let o0 = t * 16;
            let w0 =
                &S::as_simd_f32s(&packed_w[t * tile_stride..(t + 1) * tile_stride]).0[..in_dim * 4];
            if o0 + 16 <= out_dim {
                let b_c = S::as_simd_f32s(&bias[o0..o0 + 16]).0;
                let (mut a0, mut a1, mut a2, mut a3) = (b_c[0], b_c[1], b_c[2], b_c[3]);
                for k in 0..in_dim {
                    let xv = simd.splat_f32s(x_s[k]);
                    a0 = simd.mul_add_e_f32s(w0[4 * k], xv, a0);
                    a1 = simd.mul_add_e_f32s(w0[4 * k + 1], xv, a1);
                    a2 = simd.mul_add_e_f32s(w0[4 * k + 2], xv, a2);
                    a3 = simd.mul_add_e_f32s(w0[4 * k + 3], xv, a3);
                }
                let om = S::as_mut_simd_f32s(&mut output[o0..o0 + 16]).0;
                om[0] = if SILU { silu_simd(simd, a0) } else { a0 };
                om[1] = if SILU { silu_simd(simd, a1) } else { a1 };
                om[2] = if SILU { silu_simd(simd, a2) } else { a2 };
                om[3] = if SILU { silu_simd(simd, a3) } else { a3 };
            } else {
                for q in 0..4usize {
                    let ob = o0 + q * 4;
                    if ob >= out_dim {
                        break;
                    }
                    let mut a = load_bias_simd(simd, bias, ob, out_dim);
                    for k in 0..in_dim {
                        a = simd.mul_add_e_f32s(w0[4 * k + q], simd.splat_f32s(x_s[k]), a);
                    }
                    let v = if SILU { silu_simd(simd, a) } else { a };
                    store_out_simd(simd, output, ob, out_dim, v);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) fn linear_packed_b1_o16_sse2<const SILU: bool>(
    packed_w: &[f32],
    bias: &[f32],
    input: &[f32],
    output: &mut [f32],
    weight_in_stride: usize,
    in_dim: usize,
    out_dim: usize,
) {
    let out_tiles = out_dim.div_ceil(16);
    let tile_stride = weight_in_stride * 16;
    let x_s = &input[..in_dim];

    for t in 0..out_tiles {
        let o0 = t * 16;
        let w_s = &packed_w[t * tile_stride..(t + 1) * tile_stride];
        if o0 + 16 <= out_dim {
            let mut a0 = f32x4::from_array(bias[o0..o0 + 4].try_into().unwrap());
            let mut a1 = f32x4::from_array(bias[o0 + 4..o0 + 8].try_into().unwrap());
            let mut a2 = f32x4::from_array(bias[o0 + 8..o0 + 12].try_into().unwrap());
            let mut a3 = f32x4::from_array(bias[o0 + 12..o0 + 16].try_into().unwrap());
            for (wc, &xk) in w_s.as_chunks::<16>().0.iter().zip(x_s.iter()) {
                let xv = f32x4::splat(xk);
                a0 = f32x4::from_array(wc[0..4].try_into().unwrap()).mul_add(xv, a0);
                a1 = f32x4::from_array(wc[4..8].try_into().unwrap()).mul_add(xv, a1);
                a2 = f32x4::from_array(wc[8..12].try_into().unwrap()).mul_add(xv, a2);
                a3 = f32x4::from_array(wc[12..16].try_into().unwrap()).mul_add(xv, a3);
            }
            let v0 = if SILU { silu_f32x4(a0) } else { a0 };
            let v1 = if SILU { silu_f32x4(a1) } else { a1 };
            let v2 = if SILU { silu_f32x4(a2) } else { a2 };
            let v3 = if SILU { silu_f32x4(a3) } else { a3 };
            output[o0..o0 + 4].copy_from_slice(&v0.to_array());
            output[o0 + 4..o0 + 8].copy_from_slice(&v1.to_array());
            output[o0 + 8..o0 + 12].copy_from_slice(&v2.to_array());
            output[o0 + 12..o0 + 16].copy_from_slice(&v3.to_array());
        } else {
            for q in 0..4usize {
                let ob = o0 + q * 4;
                if ob >= out_dim {
                    break;
                }
                let rem = (out_dim - ob).min(4);
                let lane = q * 4;
                let mut a = load_bias_o4_sse2(bias, ob, out_dim);
                for (wc, &xk) in w_s.as_chunks::<16>().0.iter().zip(x_s.iter()) {
                    a = f32x4::from_array(wc[lane..lane + 4].try_into().unwrap())
                        .mul_add(f32x4::splat(xk), a);
                }
                let v = if SILU { silu_f32x4(a) } else { a };
                let arr = v.to_array();
                output[ob..ob + rem].copy_from_slice(&arr[..rem]);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) fn linear_packed_b1_o16_preln_simd<S: Simd, const RESADD: bool, const SILU: bool>(
    simd: S,
    packed_w: &[f32],
    bias: &[f32],
    input: &[f32],
    hidden: &mut [f32],
    gamma: &[f32],
    beta: &[f32],
    norm_out: &mut [f32],
    weight_in_stride: usize,
    in_dim: usize,
    out_dim: usize,
) {
    let out_tiles = out_dim.div_ceil(16);
    let tile_stride = weight_in_stride * 16;
    let x_s = &input[..in_dim];
    let mut sum_v = simd.splat_f32s(0.0);
    let mut sq_v = simd.splat_f32s(0.0);
    let mut sum_tail = 0.0f32;
    let mut sq_tail = 0.0f32;

    if const { S::F32_LANES == 16 } {
        let mut t = 0usize;
        while t + 4 <= out_tiles && (t + 4) * 16 <= out_dim {
            let o0 = t * 16;
            let b_c = S::as_simd_f32s(&bias[o0..o0 + 64]).0;
            let (mut a0, mut a1, mut a2, mut a3) = (b_c[0], b_c[1], b_c[2], b_c[3]);
            let w0 =
                &S::as_simd_f32s(&packed_w[t * tile_stride..(t + 1) * tile_stride]).0[..in_dim];
            let w1 = &S::as_simd_f32s(&packed_w[(t + 1) * tile_stride..(t + 2) * tile_stride]).0
                [..in_dim];
            let w2 = &S::as_simd_f32s(&packed_w[(t + 2) * tile_stride..(t + 3) * tile_stride]).0
                [..in_dim];
            let w3 = &S::as_simd_f32s(&packed_w[(t + 3) * tile_stride..(t + 4) * tile_stride]).0
                [..in_dim];
            for k in 0..in_dim {
                let xv = simd.splat_f32s(x_s[k]);
                a0 = simd.mul_add_e_f32s(w0[k], xv, a0);
                a1 = simd.mul_add_e_f32s(w1[k], xv, a1);
                a2 = simd.mul_add_e_f32s(w2[k], xv, a2);
                a3 = simd.mul_add_e_f32s(w3[k], xv, a3);
            }
            let hm = S::as_mut_simd_f32s(&mut hidden[o0..o0 + 64]).0;
            let v0 = if RESADD { simd.add_f32s(hm[0], a0) } else { a0 };
            let v1 = if RESADD { simd.add_f32s(hm[1], a1) } else { a1 };
            let v2 = if RESADD { simd.add_f32s(hm[2], a2) } else { a2 };
            let v3 = if RESADD { simd.add_f32s(hm[3], a3) } else { a3 };
            hm[0] = v0;
            hm[1] = v1;
            hm[2] = v2;
            hm[3] = v3;
            sum_v = simd.add_f32s(
                sum_v,
                simd.add_f32s(simd.add_f32s(v0, v1), simd.add_f32s(v2, v3)),
            );
            sq_v = simd.mul_add_e_f32s(v0, v0, sq_v);
            sq_v = simd.mul_add_e_f32s(v1, v1, sq_v);
            sq_v = simd.mul_add_e_f32s(v2, v2, sq_v);
            sq_v = simd.mul_add_e_f32s(v3, v3, sq_v);
            t += 4;
        }
        while t < out_tiles {
            let o0 = t * 16;
            let mut a0 = load_bias_simd(simd, bias, o0, out_dim);
            let w0 =
                &S::as_simd_f32s(&packed_w[t * tile_stride..(t + 1) * tile_stride]).0[..in_dim];
            for k in 0..in_dim {
                a0 = simd.mul_add_e_f32s(w0[k], simd.splat_f32s(x_s[k]), a0);
            }
            if o0 + 16 <= out_dim {
                let h_slot = &mut S::as_mut_simd_f32s(&mut hidden[o0..o0 + 16]).0[0];
                let v0 = if RESADD {
                    simd.add_f32s(*h_slot, a0)
                } else {
                    a0
                };
                *h_slot = v0;
                sum_v = simd.add_f32s(sum_v, v0);
                sq_v = simd.mul_add_e_f32s(v0, v0, sq_v);
            } else {
                let mut tmp = [0.0f32; 16];
                S::as_mut_simd_f32s(&mut tmp).0[0] = a0;
                for j in 0..(out_dim - o0) {
                    let val = if RESADD {
                        hidden[o0 + j] + tmp[j]
                    } else {
                        tmp[j]
                    };
                    hidden[o0 + j] = val;
                    sum_tail += val;
                    sq_tail += val * val;
                }
            }
            t += 1;
        }
    } else if const { S::F32_LANES == 8 } {
        let mut t = 0usize;
        while t + 2 <= out_tiles && (t + 2) * 16 <= out_dim {
            let o0 = t * 16;
            let b_c = S::as_simd_f32s(&bias[o0..o0 + 32]).0;
            let (mut a0, mut a1, mut a2, mut a3) = (b_c[0], b_c[1], b_c[2], b_c[3]);
            let w0 =
                &S::as_simd_f32s(&packed_w[t * tile_stride..(t + 1) * tile_stride]).0[..in_dim * 2];
            let w1 = &S::as_simd_f32s(&packed_w[(t + 1) * tile_stride..(t + 2) * tile_stride]).0
                [..in_dim * 2];
            for k in 0..in_dim {
                let xv = simd.splat_f32s(x_s[k]);
                a0 = simd.mul_add_e_f32s(w0[2 * k], xv, a0);
                a1 = simd.mul_add_e_f32s(w0[2 * k + 1], xv, a1);
                a2 = simd.mul_add_e_f32s(w1[2 * k], xv, a2);
                a3 = simd.mul_add_e_f32s(w1[2 * k + 1], xv, a3);
            }
            let hm = S::as_mut_simd_f32s(&mut hidden[o0..o0 + 32]).0;
            let v0 = if RESADD { simd.add_f32s(hm[0], a0) } else { a0 };
            let v1 = if RESADD { simd.add_f32s(hm[1], a1) } else { a1 };
            let v2 = if RESADD { simd.add_f32s(hm[2], a2) } else { a2 };
            let v3 = if RESADD { simd.add_f32s(hm[3], a3) } else { a3 };
            hm[0] = v0;
            hm[1] = v1;
            hm[2] = v2;
            hm[3] = v3;
            sum_v = simd.add_f32s(
                sum_v,
                simd.add_f32s(simd.add_f32s(v0, v1), simd.add_f32s(v2, v3)),
            );
            sq_v = simd.mul_add_e_f32s(v0, v0, sq_v);
            sq_v = simd.mul_add_e_f32s(v1, v1, sq_v);
            sq_v = simd.mul_add_e_f32s(v2, v2, sq_v);
            sq_v = simd.mul_add_e_f32s(v3, v3, sq_v);
            t += 2;
        }
        while t < out_tiles {
            let o0 = t * 16;
            let w0 =
                &S::as_simd_f32s(&packed_w[t * tile_stride..(t + 1) * tile_stride]).0[..in_dim * 2];
            for half in 0..2usize {
                let ob = o0 + half * 8;
                if ob >= out_dim {
                    break;
                }
                let mut a = load_bias_simd(simd, bias, ob, out_dim);
                for k in 0..in_dim {
                    a = simd.mul_add_e_f32s(w0[2 * k + half], simd.splat_f32s(x_s[k]), a);
                }
                if ob + 8 <= out_dim {
                    let h_slot = &mut S::as_mut_simd_f32s(&mut hidden[ob..ob + 8]).0[0];
                    let v = if RESADD { simd.add_f32s(*h_slot, a) } else { a };
                    *h_slot = v;
                    sum_v = simd.add_f32s(sum_v, v);
                    sq_v = simd.mul_add_e_f32s(v, v, sq_v);
                } else {
                    let mut tmp = [0.0f32; 8];
                    S::as_mut_simd_f32s(&mut tmp).0[0] = a;
                    for j in 0..(out_dim - ob) {
                        let val = if RESADD {
                            hidden[ob + j] + tmp[j]
                        } else {
                            tmp[j]
                        };
                        hidden[ob + j] = val;
                        sum_tail += val;
                        sq_tail += val * val;
                    }
                }
            }
            t += 1;
        }
    } else {
        for t in 0..out_tiles {
            let o0 = t * 16;
            let w0 =
                &S::as_simd_f32s(&packed_w[t * tile_stride..(t + 1) * tile_stride]).0[..in_dim * 4];
            if o0 + 16 <= out_dim {
                let b_c = S::as_simd_f32s(&bias[o0..o0 + 16]).0;
                let (mut a0, mut a1, mut a2, mut a3) = (b_c[0], b_c[1], b_c[2], b_c[3]);
                for k in 0..in_dim {
                    let xv = simd.splat_f32s(x_s[k]);
                    a0 = simd.mul_add_e_f32s(w0[4 * k], xv, a0);
                    a1 = simd.mul_add_e_f32s(w0[4 * k + 1], xv, a1);
                    a2 = simd.mul_add_e_f32s(w0[4 * k + 2], xv, a2);
                    a3 = simd.mul_add_e_f32s(w0[4 * k + 3], xv, a3);
                }
                let hm = S::as_mut_simd_f32s(&mut hidden[o0..o0 + 16]).0;
                let v0 = if RESADD { simd.add_f32s(hm[0], a0) } else { a0 };
                let v1 = if RESADD { simd.add_f32s(hm[1], a1) } else { a1 };
                let v2 = if RESADD { simd.add_f32s(hm[2], a2) } else { a2 };
                let v3 = if RESADD { simd.add_f32s(hm[3], a3) } else { a3 };
                hm[0] = v0;
                hm[1] = v1;
                hm[2] = v2;
                hm[3] = v3;
                sum_v = simd.add_f32s(
                    sum_v,
                    simd.add_f32s(simd.add_f32s(v0, v1), simd.add_f32s(v2, v3)),
                );
                sq_v = simd.mul_add_e_f32s(v0, v0, sq_v);
                sq_v = simd.mul_add_e_f32s(v1, v1, sq_v);
                sq_v = simd.mul_add_e_f32s(v2, v2, sq_v);
                sq_v = simd.mul_add_e_f32s(v3, v3, sq_v);
            } else {
                for q in 0..4usize {
                    let ob = o0 + q * 4;
                    if ob >= out_dim {
                        break;
                    }
                    let mut a = load_bias_simd(simd, bias, ob, out_dim);
                    for k in 0..in_dim {
                        a = simd.mul_add_e_f32s(w0[4 * k + q], simd.splat_f32s(x_s[k]), a);
                    }
                    let mut tmp = [0.0f32; 4];
                    S::as_mut_simd_f32s(&mut tmp).0[0] = a;
                    for j in 0..(out_dim - ob).min(4) {
                        let val = if RESADD {
                            hidden[ob + j] + tmp[j]
                        } else {
                            tmp[j]
                        };
                        hidden[ob + j] = val;
                        sum_tail += val;
                        sq_tail += val * val;
                    }
                }
            }
        }
    }

    let inv_n = 1.0 / out_dim as f32;
    let mean = (simd.reduce_sum_f32s(sum_v) + sum_tail) * inv_n;
    let var = ((simd.reduce_sum_f32s(sq_v) + sq_tail) * inv_n - mean * mean).max(0.0);
    let inv_std = (var + LAYER_NORM_EPS).sqrt().recip();
    apply_layer_norm_from_stats_simd::<S, SILU>(simd, hidden, gamma, beta, norm_out, mean, inv_std);
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) fn linear_packed_b1_o16_preln_sse2<const RESADD: bool, const SILU: bool>(
    packed_w: &[f32],
    bias: &[f32],
    input: &[f32],
    hidden: &mut [f32],
    gamma: &[f32],
    beta: &[f32],
    norm_out: &mut [f32],
    weight_in_stride: usize,
    in_dim: usize,
    out_dim: usize,
) {
    let out_tiles = out_dim.div_ceil(16);
    let tile_stride = weight_in_stride * 16;
    let x_s = &input[..in_dim];
    let mut sum_v = f32x4::ZERO;
    let mut sq_v = f32x4::ZERO;
    let mut sum_tail = 0.0f32;
    let mut sq_tail = 0.0f32;

    for t in 0..out_tiles {
        let o0 = t * 16;
        let w_s = &packed_w[t * tile_stride..(t + 1) * tile_stride];
        if o0 + 16 <= out_dim {
            let mut a0 = f32x4::from_array(bias[o0..o0 + 4].try_into().unwrap());
            let mut a1 = f32x4::from_array(bias[o0 + 4..o0 + 8].try_into().unwrap());
            let mut a2 = f32x4::from_array(bias[o0 + 8..o0 + 12].try_into().unwrap());
            let mut a3 = f32x4::from_array(bias[o0 + 12..o0 + 16].try_into().unwrap());
            for (wc, &xk) in w_s.as_chunks::<16>().0.iter().zip(x_s.iter()) {
                let xv = f32x4::splat(xk);
                a0 = f32x4::from_array(wc[0..4].try_into().unwrap()).mul_add(xv, a0);
                a1 = f32x4::from_array(wc[4..8].try_into().unwrap()).mul_add(xv, a1);
                a2 = f32x4::from_array(wc[8..12].try_into().unwrap()).mul_add(xv, a2);
                a3 = f32x4::from_array(wc[12..16].try_into().unwrap()).mul_add(xv, a3);
            }
            let v0 = if RESADD {
                f32x4::from_array(hidden[o0..o0 + 4].try_into().unwrap()) + a0
            } else {
                a0
            };
            let v1 = if RESADD {
                f32x4::from_array(hidden[o0 + 4..o0 + 8].try_into().unwrap()) + a1
            } else {
                a1
            };
            let v2 = if RESADD {
                f32x4::from_array(hidden[o0 + 8..o0 + 12].try_into().unwrap()) + a2
            } else {
                a2
            };
            let v3 = if RESADD {
                f32x4::from_array(hidden[o0 + 12..o0 + 16].try_into().unwrap()) + a3
            } else {
                a3
            };
            hidden[o0..o0 + 4].copy_from_slice(&v0.to_array());
            hidden[o0 + 4..o0 + 8].copy_from_slice(&v1.to_array());
            hidden[o0 + 8..o0 + 12].copy_from_slice(&v2.to_array());
            hidden[o0 + 12..o0 + 16].copy_from_slice(&v3.to_array());
            sum_v += (v0 + v1) + (v2 + v3);
            sq_v = v0.mul_add(v0, sq_v);
            sq_v = v1.mul_add(v1, sq_v);
            sq_v = v2.mul_add(v2, sq_v);
            sq_v = v3.mul_add(v3, sq_v);
        } else {
            for q in 0..4usize {
                let ob = o0 + q * 4;
                if ob >= out_dim {
                    break;
                }
                let rem = (out_dim - ob).min(4);
                let lane = q * 4;
                let mut a = load_bias_o4_sse2(bias, ob, out_dim);
                for (wc, &xk) in w_s.as_chunks::<16>().0.iter().zip(x_s.iter()) {
                    a = f32x4::from_array(wc[lane..lane + 4].try_into().unwrap())
                        .mul_add(f32x4::splat(xk), a);
                }
                let arr = a.to_array();
                for j in 0..rem {
                    let val = if RESADD {
                        hidden[ob + j] + arr[j]
                    } else {
                        arr[j]
                    };
                    hidden[ob + j] = val;
                    sum_tail += val;
                    sq_tail += val * val;
                }
            }
        }
    }

    let inv_n = 1.0 / out_dim as f32;
    let mean = (sum_v.reduce_add() + sum_tail) * inv_n;
    let var = ((sq_v.reduce_add() + sq_tail) * inv_n - mean * mean).max(0.0);
    let inv_std = (var + LAYER_NORM_EPS).sqrt().recip();
    apply_layer_norm_from_stats_sse2::<SILU>(hidden, gamma, beta, norm_out, mean, inv_std);
}

/// Indexed `B=1` packed `o16` Stem + Pre-LN kernel for root-folded static features:
/// reads `input[col_indices[k]]` for `k in 0..col_indices.len()` (e.g. 101 dynamic cols with
/// `768 B` `folded_stem_bias`, or all 128 cols on fallback), with zero gather buffer copy.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) fn linear_packed_b1_o16_preln_indexed_simd<S: Simd, const SILU: bool>(
    simd: S,
    packed_w: &[f32],
    bias: &[f32],
    input: &[f32],
    col_indices: &[usize],
    hidden: &mut [f32],
    gamma: &[f32],
    beta: &[f32],
    norm_out: &mut [f32],
    weight_in_stride: usize,
    out_dim: usize,
) {
    let in_dim = col_indices.len();
    let out_tiles = out_dim.div_ceil(16);
    let tile_stride = weight_in_stride * 16;
    let mut sum_v = simd.splat_f32s(0.0);
    let mut sq_v = simd.splat_f32s(0.0);
    let mut sum_tail = 0.0f32;
    let mut sq_tail = 0.0f32;

    if const { S::F32_LANES == 16 } {
        let mut t = 0usize;
        while t + 4 <= out_tiles && (t + 4) * 16 <= out_dim {
            let o0 = t * 16;
            let b_c = S::as_simd_f32s(&bias[o0..o0 + 64]).0;
            let (mut a0, mut a1, mut a2, mut a3) = (b_c[0], b_c[1], b_c[2], b_c[3]);
            let w0 =
                &S::as_simd_f32s(&packed_w[t * tile_stride..(t + 1) * tile_stride]).0[..in_dim];
            let w1 = &S::as_simd_f32s(&packed_w[(t + 1) * tile_stride..(t + 2) * tile_stride]).0
                [..in_dim];
            let w2 = &S::as_simd_f32s(&packed_w[(t + 2) * tile_stride..(t + 3) * tile_stride]).0
                [..in_dim];
            let w3 = &S::as_simd_f32s(&packed_w[(t + 3) * tile_stride..(t + 4) * tile_stride]).0
                [..in_dim];
            for k in 0..in_dim {
                let xv = simd.splat_f32s(input[col_indices[k]]);
                a0 = simd.mul_add_e_f32s(w0[k], xv, a0);
                a1 = simd.mul_add_e_f32s(w1[k], xv, a1);
                a2 = simd.mul_add_e_f32s(w2[k], xv, a2);
                a3 = simd.mul_add_e_f32s(w3[k], xv, a3);
            }
            let hm = S::as_mut_simd_f32s(&mut hidden[o0..o0 + 64]).0;
            hm[0] = a0;
            hm[1] = a1;
            hm[2] = a2;
            hm[3] = a3;
            sum_v = simd.add_f32s(
                sum_v,
                simd.add_f32s(simd.add_f32s(a0, a1), simd.add_f32s(a2, a3)),
            );
            sq_v = simd.mul_add_e_f32s(a0, a0, sq_v);
            sq_v = simd.mul_add_e_f32s(a1, a1, sq_v);
            sq_v = simd.mul_add_e_f32s(a2, a2, sq_v);
            sq_v = simd.mul_add_e_f32s(a3, a3, sq_v);
            t += 4;
        }
        while t < out_tiles {
            let o0 = t * 16;
            let mut a0 = load_bias_simd(simd, bias, o0, out_dim);
            let w0 =
                &S::as_simd_f32s(&packed_w[t * tile_stride..(t + 1) * tile_stride]).0[..in_dim];
            for k in 0..in_dim {
                a0 = simd.mul_add_e_f32s(w0[k], simd.splat_f32s(input[col_indices[k]]), a0);
            }
            if o0 + 16 <= out_dim {
                S::as_mut_simd_f32s(&mut hidden[o0..o0 + 16]).0[0] = a0;
                sum_v = simd.add_f32s(sum_v, a0);
                sq_v = simd.mul_add_e_f32s(a0, a0, sq_v);
            } else {
                let mut tmp = [0.0f32; 16];
                S::as_mut_simd_f32s(&mut tmp).0[0] = a0;
                for j in 0..(out_dim - o0) {
                    hidden[o0 + j] = tmp[j];
                    sum_tail += tmp[j];
                    sq_tail += tmp[j] * tmp[j];
                }
            }
            t += 1;
        }
    } else if const { S::F32_LANES == 8 } {
        let mut t = 0usize;
        while t + 2 <= out_tiles && (t + 2) * 16 <= out_dim {
            let o0 = t * 16;
            let b_c = S::as_simd_f32s(&bias[o0..o0 + 32]).0;
            let (mut a0, mut a1, mut a2, mut a3) = (b_c[0], b_c[1], b_c[2], b_c[3]);
            let w0 =
                &S::as_simd_f32s(&packed_w[t * tile_stride..(t + 1) * tile_stride]).0[..in_dim * 2];
            let w1 = &S::as_simd_f32s(&packed_w[(t + 1) * tile_stride..(t + 2) * tile_stride]).0
                [..in_dim * 2];
            for k in 0..in_dim {
                let xv = simd.splat_f32s(input[col_indices[k]]);
                a0 = simd.mul_add_e_f32s(w0[2 * k], xv, a0);
                a1 = simd.mul_add_e_f32s(w0[2 * k + 1], xv, a1);
                a2 = simd.mul_add_e_f32s(w1[2 * k], xv, a2);
                a3 = simd.mul_add_e_f32s(w1[2 * k + 1], xv, a3);
            }
            let hm = S::as_mut_simd_f32s(&mut hidden[o0..o0 + 32]).0;
            hm[0] = a0;
            hm[1] = a1;
            hm[2] = a2;
            hm[3] = a3;
            sum_v = simd.add_f32s(
                sum_v,
                simd.add_f32s(simd.add_f32s(a0, a1), simd.add_f32s(a2, a3)),
            );
            sq_v = simd.mul_add_e_f32s(a0, a0, sq_v);
            sq_v = simd.mul_add_e_f32s(a1, a1, sq_v);
            sq_v = simd.mul_add_e_f32s(a2, a2, sq_v);
            sq_v = simd.mul_add_e_f32s(a3, a3, sq_v);
            t += 2;
        }
        while t < out_tiles {
            let o0 = t * 16;
            let w0 =
                &S::as_simd_f32s(&packed_w[t * tile_stride..(t + 1) * tile_stride]).0[..in_dim * 2];
            for half in 0..2usize {
                let ob = o0 + half * 8;
                if ob >= out_dim {
                    break;
                }
                let mut a = load_bias_simd(simd, bias, ob, out_dim);
                for k in 0..in_dim {
                    a = simd.mul_add_e_f32s(
                        w0[2 * k + half],
                        simd.splat_f32s(input[col_indices[k]]),
                        a,
                    );
                }
                if ob + 8 <= out_dim {
                    S::as_mut_simd_f32s(&mut hidden[ob..ob + 8]).0[0] = a;
                    sum_v = simd.add_f32s(sum_v, a);
                    sq_v = simd.mul_add_e_f32s(a, a, sq_v);
                } else {
                    let mut tmp = [0.0f32; 8];
                    S::as_mut_simd_f32s(&mut tmp).0[0] = a;
                    for j in 0..(out_dim - ob) {
                        hidden[ob + j] = tmp[j];
                        sum_tail += tmp[j];
                        sq_tail += tmp[j] * tmp[j];
                    }
                }
            }
            t += 1;
        }
    } else {
        for t in 0..out_tiles {
            let o0 = t * 16;
            let w0 =
                &S::as_simd_f32s(&packed_w[t * tile_stride..(t + 1) * tile_stride]).0[..in_dim * 4];
            if o0 + 16 <= out_dim {
                let b_c = S::as_simd_f32s(&bias[o0..o0 + 16]).0;
                let (mut a0, mut a1, mut a2, mut a3) = (b_c[0], b_c[1], b_c[2], b_c[3]);
                for k in 0..in_dim {
                    let xv = simd.splat_f32s(input[col_indices[k]]);
                    a0 = simd.mul_add_e_f32s(w0[4 * k], xv, a0);
                    a1 = simd.mul_add_e_f32s(w0[4 * k + 1], xv, a1);
                    a2 = simd.mul_add_e_f32s(w0[4 * k + 2], xv, a2);
                    a3 = simd.mul_add_e_f32s(w0[4 * k + 3], xv, a3);
                }
                let hm = S::as_mut_simd_f32s(&mut hidden[o0..o0 + 16]).0;
                hm[0] = a0;
                hm[1] = a1;
                hm[2] = a2;
                hm[3] = a3;
                sum_v = simd.add_f32s(
                    sum_v,
                    simd.add_f32s(simd.add_f32s(a0, a1), simd.add_f32s(a2, a3)),
                );
                sq_v = simd.mul_add_e_f32s(a0, a0, sq_v);
                sq_v = simd.mul_add_e_f32s(a1, a1, sq_v);
                sq_v = simd.mul_add_e_f32s(a2, a2, sq_v);
                sq_v = simd.mul_add_e_f32s(a3, a3, sq_v);
            } else {
                for q in 0..4usize {
                    let ob = o0 + q * 4;
                    if ob >= out_dim {
                        break;
                    }
                    let mut a = load_bias_simd(simd, bias, ob, out_dim);
                    for k in 0..in_dim {
                        a = simd.mul_add_e_f32s(
                            w0[4 * k + q],
                            simd.splat_f32s(input[col_indices[k]]),
                            a,
                        );
                    }
                    let mut tmp = [0.0f32; 4];
                    S::as_mut_simd_f32s(&mut tmp).0[0] = a;
                    for j in 0..(out_dim - ob).min(4) {
                        hidden[ob + j] = tmp[j];
                        sum_tail += tmp[j];
                        sq_tail += tmp[j] * tmp[j];
                    }
                }
            }
        }
    }

    let inv_n = 1.0 / out_dim as f32;
    let mean = (simd.reduce_sum_f32s(sum_v) + sum_tail) * inv_n;
    let var = ((simd.reduce_sum_f32s(sq_v) + sq_tail) * inv_n - mean * mean).max(0.0);
    let inv_std = (var + LAYER_NORM_EPS).sqrt().recip();
    apply_layer_norm_from_stats_simd::<S, SILU>(simd, hidden, gamma, beta, norm_out, mean, inv_std);
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) fn linear_packed_b1_o16_preln_indexed_sse2<const SILU: bool>(
    packed_w: &[f32],
    bias: &[f32],
    input: &[f32],
    col_indices: &[usize],
    hidden: &mut [f32],
    gamma: &[f32],
    beta: &[f32],
    norm_out: &mut [f32],
    weight_in_stride: usize,
    out_dim: usize,
) {
    let out_tiles = out_dim.div_ceil(16);
    let tile_stride = weight_in_stride * 16;
    let mut sum_v = f32x4::ZERO;
    let mut sq_v = f32x4::ZERO;
    let mut sum_tail = 0.0f32;
    let mut sq_tail = 0.0f32;

    for t in 0..out_tiles {
        let o0 = t * 16;
        let w_s = &packed_w[t * tile_stride..(t + 1) * tile_stride];
        if o0 + 16 <= out_dim {
            let mut a0 = f32x4::from_array(bias[o0..o0 + 4].try_into().unwrap());
            let mut a1 = f32x4::from_array(bias[o0 + 4..o0 + 8].try_into().unwrap());
            let mut a2 = f32x4::from_array(bias[o0 + 8..o0 + 12].try_into().unwrap());
            let mut a3 = f32x4::from_array(bias[o0 + 12..o0 + 16].try_into().unwrap());
            for (wc, &idx) in w_s.as_chunks::<16>().0.iter().zip(col_indices.iter()) {
                let xv = f32x4::splat(input[idx]);
                a0 = f32x4::from_array(wc[0..4].try_into().unwrap()).mul_add(xv, a0);
                a1 = f32x4::from_array(wc[4..8].try_into().unwrap()).mul_add(xv, a1);
                a2 = f32x4::from_array(wc[8..12].try_into().unwrap()).mul_add(xv, a2);
                a3 = f32x4::from_array(wc[12..16].try_into().unwrap()).mul_add(xv, a3);
            }
            hidden[o0..o0 + 4].copy_from_slice(&a0.to_array());
            hidden[o0 + 4..o0 + 8].copy_from_slice(&a1.to_array());
            hidden[o0 + 8..o0 + 12].copy_from_slice(&a2.to_array());
            hidden[o0 + 12..o0 + 16].copy_from_slice(&a3.to_array());
            sum_v += (a0 + a1) + (a2 + a3);
            sq_v = a0.mul_add(a0, sq_v);
            sq_v = a1.mul_add(a1, sq_v);
            sq_v = a2.mul_add(a2, sq_v);
            sq_v = a3.mul_add(a3, sq_v);
        } else {
            for q in 0..4usize {
                let ob = o0 + q * 4;
                if ob >= out_dim {
                    break;
                }
                let rem = (out_dim - ob).min(4);
                let lane = q * 4;
                let mut a = load_bias_o4_sse2(bias, ob, out_dim);
                for (wc, &idx) in w_s.as_chunks::<16>().0.iter().zip(col_indices.iter()) {
                    a = f32x4::from_array(wc[lane..lane + 4].try_into().unwrap())
                        .mul_add(f32x4::splat(input[idx]), a);
                }
                let arr = a.to_array();
                for j in 0..rem {
                    hidden[ob + j] = arr[j];
                    sum_tail += arr[j];
                    sq_tail += arr[j] * arr[j];
                }
            }
        }
    }

    let inv_n = 1.0 / out_dim as f32;
    let mean = (sum_v.reduce_add() + sum_tail) * inv_n;
    let var = ((sq_v.reduce_add() + sq_tail) * inv_n - mean * mean).max(0.0);
    let inv_std = (var + LAYER_NORM_EPS).sqrt().recip();
    apply_layer_norm_from_stats_sse2::<SILU>(hidden, gamma, beta, norm_out, mean, inv_std);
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

        // Validate fast_exp across wide and pulp::Simd (including [-85, 85] dynamic range)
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
                let exact = (arr[i] as f64).exp();
                let rel = (v16[i] as f64 - exact).abs() / exact;
                max_exp_rel = max_exp_rel.max(rel);
            }
        }
        assert!(
            max_exp_rel < 1e-5,
            "fast_exp max rel err {max_exp_rel:.3e} >= 1e-5"
        );

        // Verify pulp::Simd fast_exp on extreme [-85, 85] across all available ISAs
        let wide_xs: [f32; 16] = [
            -85.0, -50.0, -20.0, -10.0, -3.5, -1.0, -0.5, 0.0, 0.5, 1.0, 3.5, 10.0, 20.0, 40.0,
            60.0, 85.0,
        ];
        struct ExpOp([f32; 16]);
        impl SimdDispatchOp for ExpOp {
            type Output = [f32; 16];
            fn run_simd<S: Simd>(self, simd: S) -> [f32; 16] {
                let mut dst = [0.0f32; 16];
                let src = S::as_simd_f32s(&self.0).0;
                let out = S::as_mut_simd_f32s(&mut dst).0;
                for i in 0..src.len() {
                    out[i] = fast_exp_simd(simd, src[i]);
                }
                dst
            }
            fn run_sse2(self) -> [f32; 16] {
                let mut dst = [0.0f32; 16];
                for i in (0..16).step_by(4) {
                    let v = fast_exp_f32x4(f32x4::from_array(self.0[i..i + 4].try_into().unwrap()));
                    dst[i..i + 4].copy_from_slice(&v.to_array());
                }
                dst
            }
        }
        for isa in [SimdIsa::Sse2, SimdIsa::Avx2, SimdIsa::Avx512, SimdIsa::Neon] {
            if let Some(got) = dispatch_simd_with_isa(isa, ExpOp(wide_xs)) {
                for (x, y) in wide_xs.iter().zip(got.iter()) {
                    let exact = (*x as f64).exp();
                    let rel = (*y as f64 - exact).abs() / exact;
                    assert!(
                        rel < 1e-5,
                        "ISA {isa:?} fast_exp({x})={y} vs exact={exact} rel={rel:.3e}"
                    );
                }
            }
        }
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
