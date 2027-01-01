//! 4D Joint Progress–Quality Lazy Bottom-Up DP (`JointPqDp`).
//!
//! Computes `dp[cp4][dur5][iq][p30] -> max_future_quality` (in `base_quality / 100` units)
//! in a single topological `(cp4, dur5)` sweep, jointly optimizing all synthesis, touch,
//! hybrid (`DelicateSynthesis`), and repair (`MasterMend`, `Manipulation`, `ImmaculateMend`,
//! `WasteNot`, `WasteNot2`) skills.
//!
//! - Built lazily ONLY on tight/high-pressure recipes where Stage 1 fast heuristic search
//!   does not already solve within ~2–60 ms.
//! - Supports both strictly admissible pruning (`tight_anti_poor = false`) and tight
//!   anti-Poor guidance (`tight_anti_poor = true`).
//! - Checks external `cancel: Option<&AtomicBool>` and `deadline` inside the outer `cu` loop
//!   for sub-millisecond abort responsiveness.

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use craft_sim::{ExpertCombo, ExpertRecipeSpec};

use super::state::{OrbCaps, RobustState};

/// 4D Joint Progress–Quality DP table (`dp[cp_u][dur5][iq][p30]`).
pub struct JointPqDp {
    cp_step: usize,
    max_cp_u: usize,
    max_d_cap: usize,
    p_bins: usize,
    base_progress: u32,
    base_quality: u32,
    job_level: u8,
    /// Flattened `[cp_u][d][iq][p_u]`, value = max quality in `base_quality / 100` (`u16::MAX` = unreachable).
    dp: Vec<u16>,
}

impl JointPqDp {
    const IMPOSSIBLE: u16 = u16::MAX;

    /// Builds the 4D DP table for `spec`. Returns `None` if cancelled or if `deadline` expires mid-build.
    pub fn build(
        spec: &ExpertRecipeSpec,
        caps: &OrbCaps,
        tight_anti_poor: bool,
        cancel: Option<&AtomicBool>,
        deadline: Option<Instant>,
    ) -> Option<Self> {
        let cp_step: usize = 4;
        let cp_pad: usize = if tight_anti_poor { 48 } else { 100 };
        let max_cp_u = (usize::from(spec.max_cp) + cp_pad) / cp_step;
        let max_dur5 = (usize::from(spec.max_durability) / 5).max(1);
        let max_d_cap = max_dur5 + 8;
        let base_p = spec.base_progress.max(1);
        // Progress bin = 30% potency (`0.3 * base_progress`): exact for BS(4/6), CS(6/9),
        // PS(6/9), GW(12/18), Ven+Delicate(5).
        let p_max_u =
            ((u64::from(spec.max_progress) * 10).div_ceil(u64::from(base_p) * 3) as usize).min(120);
        let p_bins = p_max_u + 1;

        let stride_iq = p_bins;
        let stride_d = 11 * stride_iq;
        let stride_cp = (max_d_cap + 1) * stride_d;
        let mut dp = vec![Self::IMPOSSIBLE; (max_cp_u + 1) * stride_cp];

        let has_iq = spec.job_level >= 11;
        let max_iq = if has_iq { 10usize } else { 0usize };
        let has_byregot = spec.job_level >= 50;
        let has_inno = spec.job_level >= 26;
        let has_ven = spec.job_level >= 15;
        let has_gs = spec.job_level >= 21;
        let has_wn = spec.job_level >= 15;
        let has_wn2 = spec.job_level >= 47;
        let has_manip = spec.manipulation_unlocked;
        let has_prep = spec.job_level >= 71;
        let has_prudent = spec.job_level >= 66;
        let has_tf = spec.job_level >= 90;
        let has_refined = spec.job_level >= 92;
        let has_imm = spec.job_level >= 98;
        let has_gw = spec.job_level >= 72;
        let has_careful = spec.job_level >= 62;
        let has_prud_s = spec.job_level >= 88;
        let has_delicate = spec.job_level >= 76;
        let has_combo_adv = spec.job_level >= 84;
        let has_combo_std = spec.job_level >= 18;

        // Convert CP to `cp_u`: floor for admissible mode (optimistic), nearest for tight mode.
        let c_u = |cp: usize| -> usize {
            if tight_anti_poor {
                (cp + cp_step / 2) / cp_step
            } else {
                cp / cp_step
            }
        };

        let inno_c: usize = if has_inno { 4 / cp_step } else { 0 };
        let inno_m10: u32 = if has_inno { 15 } else { 10 };
        let ven_c: usize = if has_ven { 4 / cp_step } else { 0 };
        let combo_pot: u32 = if tight_anti_poor {
            if has_combo_adv {
                123
            } else if has_combo_std {
                112
            } else {
                100
            }
        } else if has_combo_adv {
            125
        } else if has_combo_std {
            113
        } else {
            100
        };

        let offset = |cu: usize, d: usize, iq: usize| -> usize {
            cu * stride_cp + d * stride_d + iq * stride_iq
        };

        // Base case: 0 remaining progress (`p == 0`) yields 0 extra quality.
        for cu in 0..=max_cp_u {
            for d in 0..=max_d_cap {
                for iq in 0..=max_iq {
                    dp[offset(cu, d, iq)] = 0;
                }
            }
        }

        #[inline]
        fn relax_slice(
            dp: &mut [u16],
            dst_off: usize,
            src_off: usize,
            p_bins: usize,
            p_gain: usize,
            q_gain: u16,
        ) {
            debug_assert!(src_off + p_bins <= dst_off);
            let (head, tail) = dp.split_at_mut(dst_off);
            let src = &head[src_off..src_off + p_bins];
            let dst = &mut tail[..p_bins];
            let g = p_gain.min(p_bins);
            if g > 0 {
                let sv0 = src[0];
                if sv0 != JointPqDp::IMPOSSIBLE {
                    let cand0 = sv0.saturating_add(q_gain).min(60_000);
                    for dv in &mut dst[..g] {
                        if *dv == JointPqDp::IMPOSSIBLE || cand0 > *dv {
                            *dv = cand0;
                        }
                    }
                }
            }
            let dst_rest = &mut dst[g..];
            let src_rest = &src[..p_bins - g];
            if q_gain == 0 {
                for (dv, &sv) in dst_rest.iter_mut().zip(src_rest.iter()) {
                    if sv != JointPqDp::IMPOSSIBLE && (*dv == JointPqDp::IMPOSSIBLE || sv > *dv) {
                        *dv = sv;
                    }
                }
            } else {
                for (dv, &sv) in dst_rest.iter_mut().zip(src_rest.iter()) {
                    if sv != JointPqDp::IMPOSSIBLE {
                        let cand = sv.saturating_add(q_gain).min(60_000);
                        if *dv == JointPqDp::IMPOSSIBLE || cand > *dv {
                            *dv = cand;
                        }
                    }
                }
            }
        }

        let c_cs = c_u(7).max(1) + ven_c;
        let c_ps = c_u(18) + ven_c;
        let c_gw = c_u(18) + ven_c;
        let c_gw_wn = c_u(30) + ven_c; // GW(18) + 1/8 WN2(12.25)
        let c_del = c_u(32) + ven_c + inno_c;
        let c_mm = c_u(88);
        let c_manip = c_u(96);
        let c_imm = c_u(112);
        let c_wn = c_u(56);
        let c_wn2 = c_u(98);
        let c_combo = c_u(18) + inno_c;
        let c_prud_t = c_u(25) + inno_c;
        let c_prep = c_u(40) + inno_c;
        let c_prep_wn = c_u(52) + inno_c; // PrepTouch(40) + 1/8 WN2(12.25)
        let c_ref = c_u(24) + inno_c;
        let c_tf = c_u(32) + inno_c;
        let c_byr = c_u(24) + inno_c;
        let c_gs_byr = c_u(56) + inno_c;

        // Topological sweep: `cu` ascending, `d` ascending.
        for cu in 0..=max_cp_u {
            if (cu & 3) == 0 {
                if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                    return None;
                }
                if deadline.is_some_and(|dl| Instant::now() >= dl) {
                    return None;
                }
            }
            for d in 0..=max_d_cap {
                for iq in 0..=max_iq {
                    let dst = offset(cu, d, iq);
                    if cu > 0 {
                        let src = offset(cu - 1, d, iq);
                        relax_slice(&mut dp, dst, src, p_bins, 0, 0);
                    }
                    if d > 0 {
                        let src = offset(cu, d - 1, iq);
                        relax_slice(&mut dp, dst, src, p_bins, 0, 0);
                    }
                    if d == 0 {
                        continue;
                    }

                    let iq_m10 = 10u32 + iq as u32;
                    let iq1 = if has_iq { (iq + 1).min(10) } else { 0 };
                    let iq2 = if has_iq { (iq + 2).min(10) } else { 0 };

                    // A. 0-CP progress (BasicSynthesis: 120% -> 4u; Lv<31 100% -> 4 adm / 3 tight).
                    {
                        let p_bs = if spec.job_level >= 31 {
                            4
                        } else if tight_anti_poor {
                            3
                        } else {
                            4
                        };
                        let src = offset(cu, d.saturating_sub(2), iq);
                        relax_slice(&mut dp, dst, src, p_bins, p_bs, 0);
                    }
                    if has_ven && cu >= ven_c {
                        let p_bs_v = if spec.job_level >= 31 { 6 } else { 5 };
                        let src = offset(cu - ven_c, d.saturating_sub(2), iq);
                        relax_slice(&mut dp, dst, src, p_bins, p_bs_v, 0);
                    }

                    // B. Synthesis skills (exact 30% potency units).
                    if has_careful && cu >= c_cs {
                        let p_g = if has_ven { 9 } else { 6 };
                        let src = offset(cu - c_cs, d.saturating_sub(2), iq);
                        relax_slice(&mut dp, dst, src, p_bins, p_g, 0);
                    }
                    if has_prud_s && cu >= c_ps {
                        let p_g = if has_ven { 9 } else { 6 };
                        let src = offset(cu - c_ps, d.saturating_sub(1), iq);
                        relax_slice(&mut dp, dst, src, p_bins, p_g, 0);
                    }
                    if has_gw && cu >= c_gw {
                        let p_g = if has_ven { 18 } else { 12 };
                        let src = offset(cu - c_gw, d.saturating_sub(4), iq);
                        relax_slice(&mut dp, dst, src, p_bins, p_g, 0);
                    }
                    if !tight_anti_poor && has_gw && has_wn2 && cu >= c_gw_wn {
                        let p_g = if has_ven { 18 } else { 12 };
                        let src = offset(cu - c_gw_wn, d.saturating_sub(2), iq);
                        relax_slice(&mut dp, dst, src, p_bins, p_g, 0);
                    }

                    // C. Hybrid progress + quality (DelicateSynthesis).
                    if has_delicate && cu >= c_del {
                        let p_g = if has_ven {
                            5
                        } else if tight_anti_poor {
                            3
                        } else {
                            4
                        };
                        let q_g = (100 * inno_m10 * iq_m10 / 100) as u16;
                        let src = offset(cu - c_del, d.saturating_sub(2), iq1);
                        relax_slice(&mut dp, dst, src, p_bins, p_g, q_g);
                    }

                    // D. Durability repairs & WasteNot.
                    if cu >= c_mm && d < max_dur5 {
                        let src = offset(cu - c_mm, (d + 6).min(max_dur5), iq);
                        relax_slice(&mut dp, dst, src, p_bins, 0, 0);
                    }
                    if has_manip && cu >= c_manip && d < max_d_cap {
                        let src = offset(cu - c_manip, (d + 8).min(max_d_cap), iq);
                        relax_slice(&mut dp, dst, src, p_bins, 0, 0);
                    }
                    if has_imm && cu >= c_imm && d < max_dur5 {
                        let src = offset(cu - c_imm, max_dur5, iq);
                        relax_slice(&mut dp, dst, src, p_bins, 0, 0);
                    }
                    if has_wn && cu >= c_wn && d < max_d_cap {
                        let src = offset(cu - c_wn, (d + 4).min(max_d_cap), iq);
                        relax_slice(&mut dp, dst, src, p_bins, 0, 0);
                    }
                    if has_wn2 && cu >= c_wn2 && d < max_d_cap {
                        let src = offset(cu - c_wn2, (d + 8).min(max_d_cap), iq);
                        relax_slice(&mut dp, dst, src, p_bins, 0, 0);
                    }

                    // E. Quality actions (units = `base_quality / 100`).
                    if cu >= c_combo {
                        let q_g = (combo_pot * inno_m10 * iq_m10 / 100) as u16;
                        let src = offset(cu - c_combo, d.saturating_sub(2), iq1);
                        relax_slice(&mut dp, dst, src, p_bins, 0, q_g);
                    }
                    if has_prudent && cu >= c_prud_t {
                        let q_g = (100 * inno_m10 * iq_m10 / 100) as u16;
                        let src = offset(cu - c_prud_t, d.saturating_sub(1), iq1);
                        relax_slice(&mut dp, dst, src, p_bins, 0, q_g);
                    }
                    if has_prep && cu >= c_prep {
                        let q_g = (200 * inno_m10 * iq_m10 / 100) as u16;
                        let src = offset(cu - c_prep, d.saturating_sub(4), iq2);
                        relax_slice(&mut dp, dst, src, p_bins, 0, q_g);
                    }
                    if !tight_anti_poor && has_prep && (has_wn || has_wn2) && cu >= c_prep_wn {
                        let q_g = (200 * inno_m10 * iq_m10 / 100) as u16;
                        let src = offset(cu - c_prep_wn, d.saturating_sub(2), iq2);
                        relax_slice(&mut dp, dst, src, p_bins, 0, q_g);
                    }
                    if has_refined && cu >= c_ref {
                        let q_g = (100 * inno_m10 * iq_m10 / 100) as u16;
                        let src = offset(cu - c_ref, d.saturating_sub(2), iq2);
                        relax_slice(&mut dp, dst, src, p_bins, 0, q_g);
                    }
                    if has_tf && iq == 10 && cu >= c_tf {
                        let q_g = (100 * inno_m10 * iq_m10 / 100) as u16;
                        let src = offset(cu - c_tf, d, 10);
                        relax_slice(&mut dp, dst, src, p_bins, 0, q_g);
                    }
                    if has_byregot && iq >= 1 {
                        let byr_pot = 100 + 20 * iq as u32;
                        if cu >= c_byr {
                            let q_g = (byr_pot * inno_m10 * iq_m10 / 100) as u16;
                            let src = offset(cu - c_byr, d.saturating_sub(2), 0);
                            relax_slice(&mut dp, dst, src, p_bins, 0, q_g);
                        }
                        // On StandardMarkov anti-Poor (`has_excellent_poor && is_standard_markov`),
                        // GreatStrides rolls condition with dq=0, so worst-case `N -> E(GS) -> P(Byregot)`
                        // caps multiplier at 0.5 * 2.5 = 1.25x <= 1.5x (Innovation alone).
                        if has_gs
                            && !(caps.has_excellent_poor && caps.is_standard_markov)
                            && cu >= c_gs_byr
                        {
                            let gs_m10 = if has_inno { 25 } else { 20 };
                            let q_g = (byr_pot * gs_m10 * iq_m10 / 100) as u16;
                            let src = offset(cu - c_gs_byr, d.saturating_sub(2), 0);
                            relax_slice(&mut dp, dst, src, p_bins, 0, q_g);
                        }
                    }
                }
            }
        }

        Some(Self {
            cp_step,
            max_cp_u,
            max_d_cap,
            p_bins,
            base_progress: base_p,
            base_quality: spec.base_quality.max(1),
            job_level: spec.job_level,
            dp,
        })
    }

    /// O(1) lookup of maximum achievable future quality while simultaneously finishing remaining progress.
    /// Returns `None` if remaining progress is provably unreachable, else `Some(max_future_q)`.
    #[inline]
    pub fn eval_future_q(
        &self,
        st: &RobustState,
        spec: &ExpertRecipeSpec,
        generous: bool,
    ) -> Option<u32> {
        let prog_rem = spec.max_progress.saturating_sub(st.prog_min);
        let mm_p = if prog_rem > 0 && st.muscle_memory > 0 {
            spec.base_progress * 3
        } else {
            0
        };
        let eff_p_rem = prog_rem.saturating_sub(mm_p);
        let p_u = if eff_p_rem == 0 {
            0
        } else if generous {
            ((u64::from(eff_p_rem) * 10) / (u64::from(self.base_progress) * 3)) as usize
        } else {
            (u64::from(eff_p_rem) * 10).div_ceil(u64::from(self.base_progress) * 3) as usize
        }
        .min(self.p_bins - 1);

        let tp_d5 = if st.tp_active || st.tp_avail {
            4usize
        } else {
            0
        };
        let manip_d5 = usize::from(st.manip_min);
        let wn_d5 = if generous {
            usize::from(st.wn_min) * 2
        } else {
            usize::from(st.wn_min)
        };
        let d = (usize::from(st.dur_min) / 5 + manip_d5 + wn_d5 + tp_d5).min(self.max_d_cap);

        let buff_cp: u32 = if generous {
            u32::from(st.inno_min) * 5
                + if prog_rem > 0 {
                    u32::from(st.ven_min) * 5
                } else {
                    0
                }
                + if st.gs_min > 0 { 16 } else { 0 }
                + match st.combo {
                    ExpertCombo::BasicTouch => 4,
                    ExpertCombo::StandardTouch => 8,
                    ExpertCombo::None => 0,
                }
                + 4
        } else {
            u32::from(st.inno_min.min(4)) * 4
                + if prog_rem > 0 {
                    u32::from(st.ven_min.min(4)) * 4
                } else {
                    0
                }
                + if st.gs_min > 0 { 8 } else { 0 }
                + match st.combo {
                    ExpertCombo::BasicTouch => 4,
                    ExpertCombo::StandardTouch => 4,
                    ExpertCombo::None => 0,
                }
        };
        let cu = (usize::from(st.cp_min) + buff_cp as usize)
            .div_ceil(self.cp_step)
            .min(self.max_cp_u);
        let iq = if self.job_level >= 11 {
            usize::from(st.inner_quiet.min(10))
        } else {
            0
        };
        let stride_d = 11 * self.p_bins;
        let stride_cp = (self.max_d_cap + 1) * stride_d;
        let lookup = |cu_i: usize, d_i: usize, iq_i: usize, pu_i: usize| -> Option<u16> {
            let v = self.dp[cu_i * stride_cp + d_i * stride_d + iq_i * self.p_bins + pu_i];
            if v == Self::IMPOSSIBLE { None } else { Some(v) }
        };

        // Way 1: spend TrainedPerfection within the current durability pool before any Mend.
        let mut best_val = lookup(cu, d, iq, p_u);

        // Ways 2 & 3: reserve TrainedPerfection for AFTER an ImmaculateMend / MasterMend.
        if st.tp_avail || st.tp_active {
            let d_no_tp = (usize::from(st.dur_min) / 5 + manip_d5 + wn_d5).min(self.max_d_cap);
            let has_ven = self.job_level >= 15;
            let ven_c = if has_ven { 4 / self.cp_step } else { 0 };
            if self.job_level >= 72 && p_u > 0 {
                let c_gw = 18 / self.cp_step + ven_c;
                let p_gw = if has_ven { 18usize } else { 12usize };
                if cu >= c_gw
                    && let Some(v) = lookup(cu - c_gw, d_no_tp, iq, p_u.saturating_sub(p_gw))
                {
                    best_val = Some(best_val.map_or(v, |b| b.max(v)));
                }
            }
            if self.job_level >= 71 {
                let has_inno = self.job_level >= 26;
                let inno_c = if has_inno { 4 / self.cp_step } else { 0 };
                let inno_m10: u32 = if has_inno { 15 } else { 10 };
                let c_prep = 40 / self.cp_step + inno_c;
                if cu >= c_prep
                    && let Some(v) = lookup(cu - c_prep, d_no_tp, (iq + 2).min(10), p_u)
                {
                    let iq_eff = if generous && self.job_level >= 11 {
                        10u32
                    } else if self.job_level >= 11 {
                        (iq as u32 + 2).min(10)
                    } else {
                        0
                    };
                    let q_prep = (200 * inno_m10 * (10 + iq_eff) / 100) as u16;
                    let cand = v.saturating_add(q_prep).min(60_000);
                    best_val = Some(best_val.map_or(cand, |b| b.max(cand)));
                }
            }
        }

        best_val.map(|val| ((u64::from(val) * u64::from(self.base_quality)) / 100) as u32)
    }
}
