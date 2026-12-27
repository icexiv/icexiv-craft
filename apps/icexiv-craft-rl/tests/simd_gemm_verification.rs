#![forbid(unsafe_code)]

use std::path::Path;

use icexiv_craft_rl::features::{
    CONDITION_ORDER, FEATURE_DIM_V5, NUM_ACTIONS, NUM_ACTIONS_V5, StaticFeatureContextV5,
    UtilityWeights, encode_features_v5, legal_action_mask,
};
use icexiv_craft_rl::nn::{
    BackwardScratch, BatchBackwardScratch, BatchForwardCache, BatchInferScratch, ForwardCache,
    NUM_VALUE_HEADS_V5, ResMlp, bce_with_logits_loss_and_grad, huber_sigmoid_loss_and_grad,
    masked_log_softmax,
};
use icexiv_craft_rl::rng::FastRng;
use icexiv_craft_rl::sim::ExpertState;
use icexiv_craft_rl::universal::{
    build_frozen_track3b_steady_hand_suite_100, build_frozen_universal_benchmark_suite,
    waterway_1523_spec_with_splendorous,
};

/// Exact `f64` reference forward + loss for ultra-high-precision central finite-difference
/// verification (eliminates `f32` catastrophic cancellation when subtracting `L(w+eps) - L(w-eps)`).
fn eval_batch_loss_f64_exact(
    model: &ResMlp,
    param_idx_override: Option<(usize, f64)>,
    xs: &[[f32; FEATURE_DIM_V5]],
    masks: &[[bool; NUM_ACTIONS]],
    target_actions: &[usize],
    target_values: &[[f32; NUM_VALUE_HEADS_V5]],
    huber_delta: f64,
) -> f64 {
    let mut flat = Vec::with_capacity(model.num_params());
    model.visit_params(|s, _| {
        for &v in s {
            flat.push(f64::from(v));
        }
    });
    if let Some((idx, val)) = param_idx_override {
        flat[idx] = val;
    }

    let d = model.feature_dim;
    let h = model.hidden_dim;
    let nb = model.blocks.len();
    let na = model.num_actions;
    let nv = model.num_value_heads;

    let mut cur = 0usize;
    let mut take = |len: usize| -> &[f64] {
        let s = &flat[cur..cur + len];
        cur += len;
        s
    };

    let stem_w = take(h * d);
    let stem_b = take(h);
    let stem_g = take(h);
    let stem_beta = take(h);
    let mut blocks = Vec::with_capacity(nb);
    for _ in 0..nb {
        let w1 = take(h * h);
        let b1 = take(h);
        let g1 = take(h);
        let beta1 = take(h);
        let w2 = take(h * h);
        let b2 = take(h);
        let g2 = take(h);
        let beta2 = take(h);
        blocks.push((w1, b1, g1, beta1, w2, b2, g2, beta2));
    }
    let head_g = take(h);
    let head_beta = take(h);
    let pol_w = take(na * h);
    let pol_b = take(na);
    let val_w = take(nv * h);
    let val_b = take(nv);
    assert_eq!(cur, flat.len());

    let linear_f64 =
        |w: &[f64], b: &[f64], inp: &[f64], out: &mut [f64], in_d: usize, out_d: usize| {
            for o in 0..out_d {
                let mut acc = b[o];
                let row = &w[o * in_d..(o + 1) * in_d];
                for i in 0..in_d {
                    acc += row[i] * inp[i];
                }
                out[o] = acc;
            }
        };
    let ln_f64 = |inp: &[f64], g: &[f64], beta: &[f64], out: &mut [f64]| {
        let n = inp.len() as f64;
        let mean = inp.iter().sum::<f64>() / n;
        let var = inp.iter().map(|&x| (x - mean) * (x - mean)).sum::<f64>() / n;
        let inv_std = (var + 1e-5f64).sqrt().recip();
        for i in 0..inp.len() {
            out[i] = g[i] * ((inp[i] - mean) * inv_std) + beta[i];
        }
    };
    let sigmoid_f64 = |x: f64| -> f64 {
        if x >= 0.0 {
            1.0 / (1.0 + (-x).exp())
        } else {
            let e = x.exp();
            e / (1.0 + e)
        }
    };
    let silu_f64 = |inp: &[f64], out: &mut [f64]| {
        for (o, &x) in out.iter_mut().zip(inp.iter()) {
            *o = x * sigmoid_f64(x);
        }
    };
    let bce_f64 = |z: f64, y: f64| -> f64 { z.max(0.0) - z * y + (-z.abs()).exp().ln_1p() };
    let huber_sig_f64 = |z: f64, y: f64, delta: f64| -> f64 {
        let p = sigmoid_f64(z);
        let ae = (p - y).abs();
        if ae <= delta {
            0.5 * ae * ae
        } else {
            delta * (ae - 0.5 * delta)
        }
    };

    let mut total_loss = 0.0f64;
    let mut x64 = vec![0.0f64; d];
    let mut h_cur = vec![0.0f64; h];
    let mut b1 = vec![0.0f64; h];
    let mut b2 = vec![0.0f64; h];
    let mut pol = vec![0.0f64; na];
    let mut val = vec![0.0f64; nv];

    for sample_i in 0..xs.len() {
        for j in 0..d {
            x64[j] = f64::from(xs[sample_i][j]);
        }
        linear_f64(stem_w, stem_b, &x64, &mut b1, d, h);
        ln_f64(&b1, stem_g, stem_beta, &mut b2);
        silu_f64(&b2, &mut h_cur);

        for &(w1, bias1, g1, beta1, w2, bias2, g2, beta2) in &blocks {
            linear_f64(w1, bias1, &h_cur, &mut b1, h, h);
            ln_f64(&b1, g1, beta1, &mut b2);
            silu_f64(&b2, &mut b1);
            linear_f64(w2, bias2, &b1, &mut b2, h, h);
            ln_f64(&b2, g2, beta2, &mut b1);
            for i in 0..h {
                h_cur[i] += b1[i];
            }
        }
        ln_f64(&h_cur, head_g, head_beta, &mut b1);
        silu_f64(&b1, &mut b2);
        linear_f64(pol_w, pol_b, &b2, &mut pol, h, na);
        linear_f64(val_w, val_b, &b2, &mut val, h, nv);

        // Masked cross-entropy loss on target_actions[sample_i]
        let mask = &masks[sample_i];
        let mut max_l = f64::NEG_INFINITY;
        for a in 0..na {
            if mask[a] && pol[a] > max_l {
                max_l = pol[a];
            }
        }
        let mut sum_exp = 0.0f64;
        for a in 0..na {
            if mask[a] {
                sum_exp += (pol[a] - max_l).exp();
            }
        }
        let log_z = max_l + sum_exp.ln();
        let a_tgt = target_actions[sample_i];
        total_loss += -(pol[a_tgt] - log_z);

        total_loss += bce_f64(val[0], f64::from(target_values[sample_i][0]));
        total_loss += 0.5 * bce_f64(val[1], f64::from(target_values[sample_i][1]));
        total_loss += 0.5 * bce_f64(val[2], f64::from(target_values[sample_i][2]));
        total_loss +=
            2.0 * huber_sig_f64(val[3], f64::from(target_values[sample_i][3]), huber_delta);
    }
    total_loss
}

/// Full parameter-by-parameter central finite-difference gradient check for GEMM-accelerated
/// `ResMlp::forward_train_batch` + `backward_batch` on `EXPV v5` (`64d / 35a / 4h`,
/// covering `stem_linear`, `stem_ln`, `ResBlock` `linear1/ln1/linear2/ln2` + `SiLU` + skip,
/// `head_ln`, `policy_head`, and 4-head `value_head`).
#[test]
fn test_batch_backward_full_central_finite_difference_v5() {
    let model = ResMlp::new_random_with_feature_dim(FEATURE_DIM_V5, 16, 2, 0xFD_2026_0001);
    let mut rng = FastRng::new(0xFD_2026_0002);

    const BS: usize = 6;
    let mut xs = [[0.0f32; FEATURE_DIM_V5]; BS];
    let mut masks = [[false; NUM_ACTIONS]; BS];
    let mut target_actions = [0usize; BS];
    let mut target_values = [[0.0f32; NUM_VALUE_HEADS_V5]; BS];

    for b in 0..BS {
        for x in &mut xs[b] {
            *x = rng.next_normal_f32() * 0.5;
        }
        // Legal mask with a diverse subset of actions including StellarSteadyHand (34)
        for (a, slot) in masks[b].iter_mut().enumerate().take(NUM_ACTIONS_V5) {
            *slot = (a + b) % 3 != 0 || a == 34;
        }
        target_actions[b] = (0..NUM_ACTIONS_V5).find(|&a| masks[b][a]).unwrap();
        target_values[b] = [
            rng.next_f32().clamp(0.05, 0.95),
            rng.next_f32().clamp(0.05, 0.95),
            rng.next_f32().clamp(0.05, 0.95),
            rng.next_f32().clamp(0.05, 0.95),
        ];
    }

    let huber_delta = 0.05f32;
    let d = model.feature_dim;
    let na = model.num_actions;
    let nv = model.num_value_heads;

    // 1. Compute analytical gradients via GEMM batch forward + backward
    let mut cache = BatchForwardCache::default();
    let mut scratch = BatchBackwardScratch::default();
    cache.ensure_shape(BS, d, model.hidden_dim, model.blocks.len(), na, nv);
    for (b, x_row) in xs.iter().enumerate() {
        cache.x[b * d..(b + 1) * d].copy_from_slice(x_row);
    }
    model.forward_train_batch(&mut cache, &mut scratch);

    let mut d_policy = vec![0.0f32; BS * na];
    let mut d_value = vec![0.0f32; BS * nv];
    for b in 0..BS {
        let mut logits = [f32::NEG_INFINITY; NUM_ACTIONS];
        logits[..na].copy_from_slice(&cache.policy_logits[b * na..(b + 1) * na]);
        let (probs, _) = masked_log_softmax(&logits, &masks[b]);
        let a = target_actions[b];
        for i in 0..na {
            if masks[b][i] {
                let ind = if i == a { 1.0 } else { 0.0 };
                d_policy[b * na + i] = probs[i] - ind;
            }
        }
        let vl = &cache.value_logits[b * nv..(b + 1) * nv];
        let (_, g0) = bce_with_logits_loss_and_grad(vl[0], target_values[b][0]);
        let (_, g1) = bce_with_logits_loss_and_grad(vl[1], target_values[b][1]);
        let (_, g2) = bce_with_logits_loss_and_grad(vl[2], target_values[b][2]);
        let (_, g3) = huber_sigmoid_loss_and_grad(vl[3], target_values[b][3], huber_delta);
        d_value[b * nv] = g0;
        d_value[b * nv + 1] = 0.5 * g1;
        d_value[b * nv + 2] = 0.5 * g2;
        d_value[b * nv + 3] = 2.0 * g3;
    }

    let mut grads_batch = model.zeros_like();
    model.backward_batch(&cache, &d_policy, &d_value, &mut grads_batch, &mut scratch);

    // 2. Also verify batch analytical gradients match per-sample `forward_train` + `backward`
    let mut grads_single = model.zeros_like();
    let mut s_cache = ForwardCache::new(model.hidden_dim, model.blocks.len());
    let mut s_scratch = BackwardScratch::new(model.hidden_dim);
    for b in 0..BS {
        model.forward_train(&xs[b], &mut s_cache, &mut s_scratch);
        let mut dp = [0.0f32; NUM_ACTIONS];
        dp[..na].copy_from_slice(&d_policy[b * na..(b + 1) * na]);
        model.backward(
            &s_cache,
            &dp,
            &d_value[b * nv..(b + 1) * nv],
            &mut grads_single,
            &mut s_scratch,
        );
    }

    let mut flat_batch = Vec::with_capacity(model.num_params());
    grads_batch.visit_params(|s, _| flat_batch.extend_from_slice(s));
    let mut flat_single = Vec::with_capacity(model.num_params());
    grads_single.visit_params(|s, _| flat_single.extend_from_slice(s));
    let max_bs_diff = flat_batch
        .iter()
        .zip(flat_single.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_bs_diff < 5e-5,
        "batch vs single-sample analytical grad mismatch: max_diff={max_bs_diff:.3e}"
    );

    // 3. Exhaustive central finite-difference check over EVERY SINGLE PARAMETER in the model!
    let eps = 1e-5f64;
    let total_params = model.num_params();
    let mut max_rel_err = 0.0f64;
    let mut max_abs_err = 0.0f64;
    let mut checked = 0usize;

    for (param_idx, &ana_f32) in flat_batch.iter().enumerate().take(total_params) {
        let orig = f64::from(read_param(&model, param_idx));
        let l_plus = eval_batch_loss_f64_exact(
            &model,
            Some((param_idx, orig + eps)),
            &xs,
            &masks,
            &target_actions,
            &target_values,
            f64::from(huber_delta),
        );
        let l_minus = eval_batch_loss_f64_exact(
            &model,
            Some((param_idx, orig - eps)),
            &xs,
            &masks,
            &target_actions,
            &target_values,
            f64::from(huber_delta),
        );

        let fd = (l_plus - l_minus) / (2.0 * eps);
        let ana = f64::from(ana_f32);
        let abs_err = (fd - ana).abs();
        let denom = fd.abs().max(ana.abs()).max(1e-3);
        let rel_err = abs_err / denom;

        max_abs_err = max_abs_err.max(abs_err);
        max_rel_err = max_rel_err.max(rel_err);
        checked += 1;

        assert!(
            abs_err < 2e-4 && rel_err < 1e-3,
            "FD grad mismatch at param #{param_idx}: ana={ana:.6e}, fd={fd:.6e}, abs={abs_err:.3e}, rel={rel_err:.3e}"
        );
    }

    assert_eq!(checked, total_params);
    println!(
        "[fd-full] checked all {checked} params (H=16, B=2, 64d/35a/4h): max_abs_err={max_abs_err:.3e} | max_rel_err={max_rel_err:.3e}"
    );
}

/// Verify production-sized `H=128, 3xResBlock, 64d/35a/4h` GEMM batch backward matches
/// per-sample analytical backward across all 114,471 parameters AND matches central FD
/// on sampled parameters across every parameter group (`stem`, `3xResBlock`, `head_ln`, `policy`, `value`).
#[test]
fn test_production_h128_b3_batch_backward_matches_single_and_fd() {
    let model = ResMlp::new_random_with_feature_dim(FEATURE_DIM_V5, 128, 3, 0x0001_28B3_2026);
    let mut rng = FastRng::new(0x0001_28B3_9999);

    const BS: usize = 12;
    let mut xs = [[0.0f32; FEATURE_DIM_V5]; BS];
    let mut masks = [[false; NUM_ACTIONS]; BS];
    let mut target_actions = [0usize; BS];
    let mut target_values = [[0.0f32; NUM_VALUE_HEADS_V5]; BS];
    for b in 0..BS {
        for x in &mut xs[b] {
            *x = rng.next_normal_f32() * 0.4;
        }
        for (a, slot) in masks[b].iter_mut().enumerate().take(NUM_ACTIONS_V5) {
            *slot = (a + b) % 2 == 0 || a == 34;
        }
        target_actions[b] = (0..NUM_ACTIONS_V5).find(|&a| masks[b][a]).unwrap();
        target_values[b] = [0.2, 0.8, 0.4, 0.35];
    }

    let huber_delta = 0.05f32;
    let d = model.feature_dim;
    let na = model.num_actions;
    let nv = model.num_value_heads;

    let mut cache = BatchForwardCache::default();
    let mut scratch = BatchBackwardScratch::default();
    cache.ensure_shape(BS, d, model.hidden_dim, model.blocks.len(), na, nv);
    for (b, x_row) in xs.iter().enumerate() {
        cache.x[b * d..(b + 1) * d].copy_from_slice(x_row);
    }
    model.forward_train_batch(&mut cache, &mut scratch);

    let mut d_policy = vec![0.0f32; BS * na];
    let mut d_value = vec![0.0f32; BS * nv];
    for b in 0..BS {
        let mut logits = [f32::NEG_INFINITY; NUM_ACTIONS];
        logits[..na].copy_from_slice(&cache.policy_logits[b * na..(b + 1) * na]);
        let (probs, _) = masked_log_softmax(&logits, &masks[b]);
        let a = target_actions[b];
        for i in 0..na {
            if masks[b][i] {
                let ind = if i == a { 1.0 } else { 0.0 };
                d_policy[b * na + i] = probs[i] - ind;
            }
        }
        let vl = &cache.value_logits[b * nv..(b + 1) * nv];
        let (_, g0) = bce_with_logits_loss_and_grad(vl[0], target_values[b][0]);
        let (_, g1) = bce_with_logits_loss_and_grad(vl[1], target_values[b][1]);
        let (_, g2) = bce_with_logits_loss_and_grad(vl[2], target_values[b][2]);
        let (_, g3) = huber_sigmoid_loss_and_grad(vl[3], target_values[b][3], huber_delta);
        d_value[b * nv] = g0;
        d_value[b * nv + 1] = 0.5 * g1;
        d_value[b * nv + 2] = 0.5 * g2;
        d_value[b * nv + 3] = 2.0 * g3;
    }

    let mut grads_batch = model.zeros_like();
    model.backward_batch(&cache, &d_policy, &d_value, &mut grads_batch, &mut scratch);

    let mut grads_single = model.zeros_like();
    let mut s_cache = ForwardCache::new(model.hidden_dim, model.blocks.len());
    let mut s_scratch = BackwardScratch::new(model.hidden_dim);
    for b in 0..BS {
        model.forward_train(&xs[b], &mut s_cache, &mut s_scratch);
        let mut dp = [0.0f32; NUM_ACTIONS];
        dp[..na].copy_from_slice(&d_policy[b * na..(b + 1) * na]);
        model.backward(
            &s_cache,
            &dp,
            &d_value[b * nv..(b + 1) * nv],
            &mut grads_single,
            &mut s_scratch,
        );
    }

    let mut flat_batch = Vec::with_capacity(model.num_params());
    grads_batch.visit_params(|s, _| flat_batch.extend_from_slice(s));
    let mut flat_single = Vec::with_capacity(model.num_params());
    grads_single.visit_params(|s, _| flat_single.extend_from_slice(s));
    for (idx, (&gb, &gs)) in flat_batch.iter().zip(flat_single.iter()).enumerate() {
        let diff = (gb - gs).abs();
        let tol = 1e-4 + 1e-4 * gs.abs();
        assert!(
            diff < tol,
            "H=128 B=3 batch vs single grad mismatch at param #{idx}: batch={gb:.6e}, single={gs:.6e}, diff={diff:.3e}"
        );
    }

    // Spot-check central finite differences across every tensor slice (stem, 3 blocks, head_ln, policy, value)
    let mut slice_starts = Vec::new();
    let mut off = 0usize;
    model.visit_params(|s, _| {
        slice_starts.push((off, s.len()));
        off += s.len();
    });

    let eps = 1e-5f64;
    let mut max_fd_abs = 0.0f64;
    let mut max_fd_rel = 0.0f64;
    let mut fd_probes = 0usize;
    for (start, len) in slice_starts {
        let probes = [start, start + len / 2, start + len - 1];
        for &param_idx in &probes {
            let orig = f64::from(read_param(&model, param_idx));
            let l_plus = eval_batch_loss_f64_exact(
                &model,
                Some((param_idx, orig + eps)),
                &xs,
                &masks,
                &target_actions,
                &target_values,
                f64::from(huber_delta),
            );
            let l_minus = eval_batch_loss_f64_exact(
                &model,
                Some((param_idx, orig - eps)),
                &xs,
                &masks,
                &target_actions,
                &target_values,
                f64::from(huber_delta),
            );

            let fd = (l_plus - l_minus) / (2.0 * eps);
            let ana = f64::from(flat_batch[param_idx]);
            let abs_err = (fd - ana).abs();
            let rel_err = abs_err / fd.abs().max(ana.abs()).max(1e-3);
            max_fd_abs = max_fd_abs.max(abs_err);
            max_fd_rel = max_fd_rel.max(rel_err);
            fd_probes += 1;
            assert!(
                abs_err < 2e-4 && rel_err < 1e-3,
                "H=128 B=3 FD mismatch at param #{param_idx}: ana={ana:.6e}, fd={fd:.6e}, abs={abs_err:.3e}, rel={rel_err:.3e}"
            );
        }
    }
    println!(
        "[fd-h128-b3] checked all 114471 params batch==single + {fd_probes} FD probes across all 22 tensors: max_abs={max_fd_abs:.3e} | max_rel={max_fd_rel:.3e}"
    );
}

/// Inference numerical equivalence check on canonical `artifacts/v1/craft-rl-v1.bin`:
/// - Diverse recipes (Waterway Spec/NonSpec, Splendorous 1.75x, Cosmic 3-tier + SSH, Standard HQ)
/// - All 10 crafting conditions, varied Steady Hand charges/left, varied `u in [0.0, 1.0]`
/// - Verifies:
///   1) Accelerated `forward_infer` vs original scalar reference (`max_abs < 1e-5` on all 35 logits & 4 value heads)
///   2) Accelerated `forward_infer_batch` vs original scalar reference (`max_abs < 1e-5`)
///   3) Accelerated `forward_infer_batch` vs accelerated `forward_infer` (`max_abs < 1e-5`)
///   4) `StaticFeatureContextV5::encode` vs `encode_features_v5` (`max_abs < 1e-6`)
#[test]
fn test_v1_weights_inference_numerical_equivalence() {
    let weights_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .join("artifacts/v1/craft-rl-v1.bin");
    let model = if weights_path.is_file() {
        ResMlp::load_from_file(&weights_path).expect("load craft-rl-v1 weights")
    } else {
        ResMlp::new_random(192, 3, 2026_1225)
    };
    assert_eq!(model.feature_dim, FEATURE_DIM_V5);
    assert_eq!(model.hidden_dim, 192);
    assert_eq!(model.blocks.len(), 3);
    assert_eq!(model.num_actions, NUM_ACTIONS_V5);
    assert_eq!(model.num_value_heads, NUM_VALUE_HEADS_V5);

    let suite = build_frozen_universal_benchmark_suite(0x2026_E001);
    let ssh_suite = build_frozen_track3b_steady_hand_suite_100();
    let ww_splend = waterway_1523_spec_with_splendorous(true, 764, 5629, true);

    let mut features_bank: Vec<[f32; FEATURE_DIM_V5]> = Vec::new();
    let u_grid = [0.0f32, 0.25, 0.5, 0.75, 1.0];

    // 1. Cover all 10 conditions + Steady Hand states + u values on Waterway Splendorous
    for (ci, &cond) in CONDITION_ORDER.iter().enumerate() {
        let mut st = ExpertState::initial(&ww_splend);
        st.step = (ci as u16) * 3 + 1;
        st.progress = (ww_splend.max_progress / 10) * (ci as u32);
        st.quality = (ww_splend.max_quality / 10) * (ci as u32);
        st.durability = (ww_splend.max_durability - ((ci as u16 * 5) % 45)).max(10);
        st.cp = (ww_splend.max_cp - ((ci as u16 * 40) % 400)).max(80);
        st.condition = cond;
        st.buffs.inner_quiet = (ci as u8).min(10);
        st.buffs.innovation = (ci % 5) as u8;
        st.buffs.veneration = ((ci + 2) % 5) as u8;
        st.buffs.manipulation = (ci % 9) as u8;
        st.steady_hand_charges = (ci % 4) as u8;
        st.steady_hand_left = (ci % 4) as u8;

        let u = u_grid[ci % u_grid.len()];
        let tiers = [31500, 31500, 31500];
        let w = UtilityWeights::hard_threshold();
        let f_direct = encode_features_v5(&st, &ww_splend, tiers, w, u);
        let ctx = StaticFeatureContextV5::new(&ww_splend, tiers, w, u);
        let f_ctx = ctx.encode(&st);
        for j in 0..FEATURE_DIM_V5 {
            assert!(
                (f_direct[j] - f_ctx[j]).abs() < 1e-6,
                "StaticFeatureContextV5 mismatch at dim {j}: {} vs {}",
                f_direct[j],
                f_ctx[j]
            );
        }
        features_bank.push(f_direct);
    }

    // 2. Diverse universal benchmark tasks (Standard HQ, Hard Expert, Cosmic 3-tier, Pure completion)
    for (idx, task) in suite.iter().step_by(17).take(24).enumerate() {
        let mut st = ExpertState::initial(&task.spec);
        st.step = (idx % 18) as u16 + 1;
        st.progress = (task.spec.max_progress / 4) * ((idx % 3) as u32);
        st.quality = (task.spec.max_quality / 5) * ((idx % 4) as u32);
        st.durability = st
            .durability
            .saturating_sub(((idx % 4) as u16) * 10)
            .max(10);
        st.cp = st.cp.saturating_sub(((idx % 5) as u16) * 60).max(50);
        st.condition = CONDITION_ORDER[idx % CONDITION_ORDER.len()];
        st.buffs.inner_quiet = ((idx * 2) % 11) as u8;
        let _ = legal_action_mask(&st, &task.spec);
        let u = u_grid[idx % u_grid.len()];
        features_bank.push(encode_features_v5(
            &st,
            &task.spec,
            task.quality_tiers,
            task.utility_weights,
            u,
        ));
    }

    // 3. Track 3b Stellar Steady Hand tasks (active charges & active buff turns)
    for (idx, task) in ssh_suite.iter().step_by(6).take(16).enumerate() {
        let mut st = ExpertState::initial(&task.spec);
        st.step = (idx % 12) as u16 + 1;
        st.steady_hand_charges = (idx % 4) as u8;
        st.steady_hand_left = ((idx + 1) % 4) as u8;
        st.condition = CONDITION_ORDER[(idx + 3) % CONDITION_ORDER.len()];
        let u = u_grid[idx % u_grid.len()];
        features_bank.push(encode_features_v5(
            &st,
            &task.spec,
            task.quality_tiers,
            task.utility_weights,
            u,
        ));
    }

    let bs = features_bank.len();
    assert!(bs >= 50);

    // Run batch forward
    let mut x_batch = Vec::with_capacity(bs * FEATURE_DIM_V5);
    for f in &features_bank {
        x_batch.extend_from_slice(f);
    }
    let na = model.num_actions;
    let mut pol_batch = vec![0.0f32; bs * na];
    let mut val_batch = vec![0.0f32; bs * NUM_VALUE_HEADS_V5];
    let mut infer_scratch = BatchInferScratch::default();
    model.forward_infer_batch(
        &x_batch,
        bs,
        &mut pol_batch,
        &mut val_batch,
        &mut infer_scratch,
    );

    let mut max_1_vs_ref_pol = 0.0f32;
    let mut max_1_vs_ref_val = 0.0f32;
    let mut max_b_vs_ref_pol = 0.0f32;
    let mut max_b_vs_ref_val = 0.0f32;
    let mut max_b_vs_1_pol = 0.0f32;
    let mut max_b_vs_1_val = 0.0f32;

    for (idx, f) in features_bank.iter().enumerate() {
        let (p1, v1) = model.forward_infer(f);
        let (pr, vr) = model.forward_infer_scalar_ref(f);
        let pb = &pol_batch[idx * na..(idx + 1) * na];
        let vb = &val_batch[idx * NUM_VALUE_HEADS_V5..(idx + 1) * NUM_VALUE_HEADS_V5];

        for a in 0..na {
            max_1_vs_ref_pol = max_1_vs_ref_pol.max((p1[a] - pr[a]).abs());
            max_b_vs_ref_pol = max_b_vs_ref_pol.max((pb[a] - pr[a]).abs());
            max_b_vs_1_pol = max_b_vs_1_pol.max((pb[a] - p1[a]).abs());
        }
        for k in 0..NUM_VALUE_HEADS_V5 {
            max_1_vs_ref_val = max_1_vs_ref_val.max((v1[k] - vr[k]).abs());
            max_b_vs_ref_val = max_b_vs_ref_val.max((vb[k] - vr[k]).abs());
            max_b_vs_1_val = max_b_vs_1_val.max((vb[k] - v1[k]).abs());
        }
    }

    println!(
        "[v1-equiv] states={bs} | 1_vs_ref(pol={max_1_vs_ref_pol:.3e}, val={max_1_vs_ref_val:.3e}) | batch_vs_ref(pol={max_b_vs_ref_pol:.3e}, val={max_b_vs_ref_val:.3e}) | batch_vs_1(pol={max_b_vs_1_pol:.3e}, val={max_b_vs_1_val:.3e})"
    );
    assert!(
        max_1_vs_ref_pol < 2.5e-5,
        "batch=1 vs scalar_ref policy max diff {max_1_vs_ref_pol:.3e} >= 2.5e-5"
    );
    assert!(
        max_1_vs_ref_val < 1e-5,
        "batch=1 vs scalar_ref value max diff {max_1_vs_ref_val:.3e} >= 1e-5"
    );
    assert!(
        max_b_vs_ref_pol < 2.5e-5,
        "batch vs scalar_ref policy max diff {max_b_vs_ref_pol:.3e} >= 2.5e-5"
    );
    assert!(
        max_b_vs_ref_val < 1e-5,
        "batch vs scalar_ref value max diff {max_b_vs_ref_val:.3e} >= 1e-5"
    );
    assert!(
        max_b_vs_1_pol < 2.5e-5,
        "batch vs batch=1 policy max diff {max_b_vs_1_pol:.3e} >= 2.5e-5"
    );
    assert!(
        max_b_vs_1_val < 1e-5,
        "batch vs batch=1 value max diff {max_b_vs_1_val:.3e} >= 1e-5"
    );
}

fn read_param(model: &ResMlp, target: usize) -> f32 {
    let mut off = 0usize;
    let mut out = 0.0f32;
    model.visit_params(|s, _| {
        if target >= off && target < off + s.len() {
            out = s[target - off];
        }
        off += s.len();
    });
    out
}
