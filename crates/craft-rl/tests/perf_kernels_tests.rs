#![forbid(unsafe_code)]

use std::time::Instant;

use craft_rl::finish_oracle::{
    FINISH_CACHE_SLOTS, ProgressFinishOracle, TRAINING_FINISH_CACHE_SLOTS,
    TRAINING_MASK_CACHE_SLOTS, UNLIMITED_FINISH_HORIZON,
};
use craft_rl::model_v1::{FastSearchOutput, IcxvModel, IcxvRootContext, SIM_ACTION_COUNT};
use craft_rl::simd_ops::{
    linear_packed_batch_o16, linear_packed_batch_o16_preln, linear_packed_batch_o16_resadd_preln,
    linear_packed_batch_o16_silu, pack_weight_o16,
};
use craft_rl::{
    BackboneId, BlockParams, FilmParams, HeadKind, HeadSpec, HeadSpecEntry, HeadTransform,
    ICXV_ABI_VERSION_V1, ICXV_DEFAULT_FEATURE_MASK_HI, ICXV_DEFAULT_FEATURE_MASK_LO,
    ICXV_FEATURE_DIM_V1, ICXV_FLAG_HAS_FILM, ICXV_FLAG_HAS_HEAD_ACT, ICXV_HEADER_SIZE,
    IcxvCheckpoint, IcxvHeader, IcxvWeights, LayerNormParams, LinearParams, StaticFeatureContextV1,
    WeightDtype, canonical_action_table_v1, canonical_feature_schema_v1, canonical_film_spec_v1,
    canonical_head_spec_v1, decode_hl_gauss_uniform, legal_action_mask, masked_log_softmax,
};
use craft_sim::{
    CalibratedOrbModel, ConditionWeights, CraftCondition, CrafterProfile, ExpertAction,
    ExpertCombo, ExpertRecipeSpec, ExpertSim, ExpertState, RecipeMatchSource, StepBranch,
    UtilityWeights, damaged_waterway_component_preset, handle_material_preset,
};

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f32(&mut self, scale: f32) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    }

    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.next_f32(scale)).collect()
    }
}

fn rand_linear(rng: &mut SplitMix64, out_dim: usize, in_dim: usize, scale: f32) -> LinearParams {
    LinearParams {
        out_dim,
        in_dim,
        weight: rng.vec(out_dim * in_dim, scale),
        bias: rng.vec(out_dim, scale * 0.5),
    }
}

fn rand_ln(rng: &mut SplitMix64, dim: usize) -> LayerNormParams {
    LayerNormParams {
        gamma: (0..dim).map(|_| 1.0 + rng.next_f32(0.2)).collect(),
        beta: rng.vec(dim, 0.1),
    }
}

fn linear_scalar_f64(w: &[f32], b: &[f32], x: &[f32], out: &mut [f32], in_d: usize, out_d: usize) {
    for o in 0..out_d {
        let mut acc = f64::from(b[o]);
        let row = &w[o * in_d..(o + 1) * in_d];
        for k in 0..in_d {
            acc += f64::from(row[k]) * f64::from(x[k]);
        }
        out[o] = acc as f32;
    }
}

fn ln_scalar_f64(x: &[f32], g: &[f32], b: &[f32], out: &mut [f32]) {
    let n = x.len() as f64;
    let mean = x.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let var = x
        .iter()
        .map(|&v| {
            let d = f64::from(v) - mean;
            d * d
        })
        .sum::<f64>()
        / n;
    let inv_std = 1.0 / (var + 1e-5f64).sqrt();
    for i in 0..x.len() {
        out[i] = (f64::from(g[i]) * ((f64::from(x[i]) - mean) * inv_std) + f64::from(b[i])) as f32;
    }
}

#[allow(clippy::too_many_arguments)]
fn build_test_model(
    seed: u64,
    backbone: BackboneId,
    hidden_dim: u16,
    ff_dim: u16,
    num_blocks: u16,
    with_film: bool,
    with_head_act: bool,
    u_raw_range: (f32, f32),
) -> IcxvModel {
    let mut rng = SplitMix64(seed);
    let feature_dim = ICXV_FEATURE_DIM_V1 as u16;
    let action_table = canonical_action_table_v1();
    let num_actions = action_table.len() as u16;

    let mut head_spec = canonical_head_spec_v1();
    for entry in &mut head_spec.entries {
        if entry.head_kind == HeadKind::URaw {
            entry.range_min = u_raw_range.0;
            entry.range_max = u_raw_range.1;
        }
    }
    let num_value_logits: u16 = 38;

    let mut flags = 0u16;
    if with_film {
        flags |= ICXV_FLAG_HAS_FILM;
    }
    if with_head_act {
        flags |= ICXV_FLAG_HAS_HEAD_ACT;
    }

    let film_spec = if with_film {
        Some(canonical_film_spec_v1(num_blocks))
    } else {
        None
    };

    let h = usize::from(hidden_dim);
    let d = usize::from(feature_dim);
    let ff = usize::from(ff_dim);
    let b = usize::from(num_blocks);

    let stem = rand_linear(&mut rng, h, d, 0.12);
    let film = film_spec.as_ref().map(|fs| {
        let n_film = fs.num_applied_layers(b).unwrap();
        let f_hid = usize::from(fs.film_hidden);
        let c = usize::from(fs.cond_dim);
        FilmParams {
            fc1: rand_linear(&mut rng, f_hid, c, 0.25),
            fc2: rand_linear(&mut rng, n_film * 2 * h, f_hid, 0.20),
        }
    });

    let mut blocks = Vec::with_capacity(b);
    for _ in 0..b {
        let ln = rand_ln(&mut rng, h);
        match backbone {
            BackboneId::PreLnSilu => blocks.push(BlockParams::PreLnSilu {
                ln,
                fc1: rand_linear(&mut rng, h, h, 0.10),
                fc2: rand_linear(&mut rng, h, h, 0.10),
            }),
            BackboneId::PreLnSwiGlu => blocks.push(BlockParams::PreLnSwiGlu {
                ln,
                gate_up: rand_linear(&mut rng, 2 * ff, h, 0.10),
                down: rand_linear(&mut rng, h, ff, 0.10),
            }),
        }
    }

    let head_ln = rand_ln(&mut rng, h);
    let policy = rand_linear(&mut rng, usize::from(num_actions), h, 0.15);
    let value = rand_linear(&mut rng, usize::from(num_value_logits), h, 0.15);

    let header = IcxvHeader {
        abi_version: ICXV_ABI_VERSION_V1,
        header_size: ICXV_HEADER_SIZE as u16,
        tlv_count: 0,
        flags,
        weight_dtype: WeightDtype::Fp32,
        backbone_id: backbone,
        reserved0: 0,
        feature_dim,
        hidden_dim,
        ff_dim,
        num_blocks,
        num_actions,
        num_value_logits,
        reserved1: 0,
        feature_mask_lo: ICXV_DEFAULT_FEATURE_MASK_LO,
        feature_mask_hi: ICXV_DEFAULT_FEATURE_MASK_HI,
        tensor_offset: 0,
        tensor_bytes: 0,
    };

    let ckpt = IcxvCheckpoint {
        header,
        action_table,
        feature_schema: canonical_feature_schema_v1(),
        head_spec,
        film_spec,
        metadata_json: None,
        weights: IcxvWeights {
            stem,
            film,
            blocks,
            head_ln,
            policy,
            value,
        },
        fnv1a_64: 0,
        sha256: [0u8; 32],
    };
    IcxvModel::try_from_checkpoint(ckpt).expect("valid synthetic ICXV checkpoint")
}

fn mask_bool_to_u64(mask: &[bool; SIM_ACTION_COUNT]) -> u64 {
    let mut bits = 0u64;
    for (i, &m) in mask.iter().enumerate() {
        if m {
            bits |= 1u64 << i;
        }
    }
    bits
}

fn make_realistic_features_and_masks(
    count: usize,
    seed: u64,
) -> (Vec<Vec<f32>>, Vec<[bool; SIM_ACTION_COUNT]>) {
    let mut rng = SplitMix64(seed);
    let prof = CrafterProfile::default();
    let specs = [
        damaged_waterway_component_preset(&prof),
        handle_material_preset(&prof),
    ];
    let conds = [
        CraftCondition::Normal,
        CraftCondition::Good,
        CraftCondition::Centered,
        CraftCondition::Sturdy,
        CraftCondition::Pliant,
        CraftCondition::Malleable,
        CraftCondition::Primed,
        CraftCondition::GoodOmen,
    ];

    let mut feats = Vec::with_capacity(count);
    let mut masks = Vec::with_capacity(count);
    for i in 0..count {
        let spec = &specs[i % specs.len()];
        let w = match i % 4 {
            0 => UtilityWeights::hard_threshold(),
            1 => UtilityWeights::continuous_hq(),
            2 => UtilityWeights::hq_with_full_bonus(0.35),
            _ => UtilityWeights {
                w_hq: 0.0,
                w_tiers: [0.25, 0.35, 0.40],
            },
        };
        let u = 0.0005 + (i % 7) as f32 * 0.0012;
        let ctx =
            StaticFeatureContextV1::new(spec, spec.effective_quality_tiers(), w, u, i % 3 == 0);
        let mut st = ExpertState::initial(spec);
        let mut cur_steps = 0u16;
        let target_steps = (rng.next_u64() % 12) as u16;
        while cur_steps < target_steps && !st.is_terminal(spec) {
            let legal = ExpertSim::legal_actions(&st, spec);
            if legal.is_empty() {
                break;
            }
            let act = legal[(rng.next_u64() as usize) % legal.len()];
            let nc = conds[(rng.next_u64() as usize) % conds.len()];
            if let Some(out) = ExpertSim::apply_step(&st, spec, act, true, nc) {
                if !out.next_state.is_terminal(spec) {
                    st = out.next_state;
                } else {
                    break;
                }
            }
            cur_steps += 1;
        }
        let f = ctx
            .encode_state(&st, if i % 3 == 0 { Some(18) } else { None })
            .to_vec();
        let mask = legal_action_mask(&st, spec);
        feats.push(f);
        masks.push(mask);
    }
    (feats, masks)
}

fn make_diverse_root_contexts(model: &IcxvModel, count: usize) -> Vec<IcxvRootContext> {
    let prof = CrafterProfile::default();
    let spec = damaged_waterway_component_preset(&prof);
    let mut ctxs = Vec::with_capacity(count);
    for i in 0..count {
        let weights = UtilityWeights {
            w_hq: if i % 2 == 0 { 1.0 } else { 0.0 },
            w_tiers: if i % 2 == 1 {
                [
                    0.25 + (i % 3) as f32 * 0.1,
                    0.35,
                    0.40 - (i % 3) as f32 * 0.1,
                ]
            } else {
                [0.0; 3]
            },
        };
        let u = (i as f32) * 0.0015;
        ctxs.push(model.prepare_root(&spec, &weights, u, i % 3 == 0));
    }
    ctxs
}

// ============================================================================
// 1. Packed SIMD micro-batch kernels vs f64 scalar reference
// ============================================================================

fn verify_packed_kernels_for_batch<const B: usize>() {
    let mut rng = SplitMix64(0x51AD_0000 ^ (B as u64));
    for &(in_d, out_d) in &[
        (128usize, 256usize),
        (256, 256),
        (256, 38),
        (192, 35),
        (64, 13),
        (176, 256),
    ] {
        let w = rng.vec(out_d * in_d, 0.2);
        let bias = rng.vec(out_d, 0.15);
        let packed = pack_weight_o16(&w, out_d, in_d);
        assert_eq!(packed.len(), out_d.div_ceil(16) * in_d * 16);

        let xs: [Vec<f32>; B] = std::array::from_fn(|_| rng.vec(in_d, 1.0));
        let x_refs: [&[f32]; B] = std::array::from_fn(|b| xs[b].as_slice());

        // 1) linear_packed_batch_o16
        let mut outs: [Vec<f32>; B] = std::array::from_fn(|_| vec![0.0f32; out_d]);
        {
            let mut out_muts: [&mut [f32]; B] = outs.each_mut().map(|v| v.as_mut_slice());
            linear_packed_batch_o16::<B>(&packed, &bias, &x_refs, &mut out_muts, in_d, out_d);
        }

        // 2) linear_packed_batch_o16_silu
        let mut outs_silu: [Vec<f32>; B] = std::array::from_fn(|_| vec![0.0f32; out_d]);
        {
            let mut out_muts: [&mut [f32]; B] = outs_silu.each_mut().map(|v| v.as_mut_slice());
            linear_packed_batch_o16_silu::<B>(&packed, &bias, &x_refs, &mut out_muts, in_d, out_d);
        }

        // Distinct per-sample FiLM (gamma, beta)
        let gammas: [Vec<f32>; B] =
            std::array::from_fn(|_| rng.vec(out_d, 0.4).into_iter().map(|v| v + 1.0).collect());
        let betas: [Vec<f32>; B] = std::array::from_fn(|_| rng.vec(out_d, 0.15));
        let g_refs: [&[f32]; B] = std::array::from_fn(|b| gammas[b].as_slice());
        let b_refs: [&[f32]; B] = std::array::from_fn(|b| betas[b].as_slice());

        // 3) linear_packed_batch_o16_preln
        let mut hidden: [Vec<f32>; B] = std::array::from_fn(|_| vec![0.0f32; out_d]);
        let mut norm_out: [Vec<f32>; B] = std::array::from_fn(|_| vec![0.0f32; out_d]);
        {
            let mut h_muts: [&mut [f32]; B] = hidden.each_mut().map(|v| v.as_mut_slice());
            let mut n_muts: [&mut [f32]; B] = norm_out.each_mut().map(|v| v.as_mut_slice());
            linear_packed_batch_o16_preln::<B>(
                &packed,
                &bias,
                &x_refs,
                &mut h_muts,
                &g_refs,
                &b_refs,
                &mut n_muts,
                in_d,
                out_d,
            );
        }

        // 4) linear_packed_batch_o16_resadd_preln
        let res_init: [Vec<f32>; B] = std::array::from_fn(|_| rng.vec(out_d, 1.0));
        let mut res = res_init.clone();
        let mut next_norm: [Vec<f32>; B] = std::array::from_fn(|_| vec![0.0f32; out_d]);
        {
            let mut r_muts: [&mut [f32]; B] = res.each_mut().map(|v| v.as_mut_slice());
            let mut n_muts: [&mut [f32]; B] = next_norm.each_mut().map(|v| v.as_mut_slice());
            linear_packed_batch_o16_resadd_preln::<B>(
                &packed,
                &bias,
                &x_refs,
                &mut r_muts,
                &g_refs,
                &b_refs,
                &mut n_muts,
                in_d,
                out_d,
            );
        }

        for bi in 0..B {
            let mut lin_ref = vec![0.0f32; out_d];
            linear_scalar_f64(&w, &bias, &xs[bi], &mut lin_ref, in_d, out_d);
            let mut ln_ref = vec![0.0f32; out_d];
            ln_scalar_f64(&lin_ref, &gammas[bi], &betas[bi], &mut ln_ref);
            let res_ref: Vec<f32> = res_init[bi]
                .iter()
                .zip(lin_ref.iter())
                .map(|(a, d)| a + d)
                .collect();
            let mut next_ln_ref = vec![0.0f32; out_d];
            ln_scalar_f64(&res_ref, &gammas[bi], &betas[bi], &mut next_ln_ref);

            for o in 0..out_d {
                let lin_err = (outs[bi][o] - lin_ref[o]).abs();
                assert!(
                    lin_err < 1e-5,
                    "packed B={B} linear ({in_d}->{out_d}) b={bi} o={o} err={lin_err:.3e}"
                );
                let x64 = f64::from(lin_ref[o]);
                let ref_silu = (x64 / (1.0 + (-x64).exp())) as f32;
                let silu_err = (outs_silu[bi][o] - ref_silu).abs();
                assert!(
                    silu_err < 1e-5,
                    "packed B={B} silu ({in_d}->{out_d}) b={bi} o={o} err={silu_err:.3e}"
                );
                assert!((hidden[bi][o] - lin_ref[o]).abs() < 1e-5);
                let preln_err = (norm_out[bi][o] - ln_ref[o]).abs();
                assert!(
                    preln_err < 1e-5,
                    "packed B={B} preln ({in_d}->{out_d}) b={bi} o={o} err={preln_err:.3e}"
                );
                assert!((res[bi][o] - res_ref[o]).abs() < 1e-5);
                let resln_err = (next_norm[bi][o] - next_ln_ref[o]).abs();
                assert!(
                    resln_err < 1e-5,
                    "packed B={B} resadd_preln ({in_d}->{out_d}) b={bi} o={o} err={resln_err:.3e}"
                );
            }
        }
    }
}

#[test]
fn packed_o16_kernels_match_f64_scalar_for_b1_b4_b8_b16() {
    verify_packed_kernels_for_batch::<1>();
    verify_packed_kernels_for_batch::<4>();
    verify_packed_kernels_for_batch::<8>();
    verify_packed_kernels_for_batch::<16>();
}

// ============================================================================
// 2. IcxvModel packed multi-root FiLM batch inference (256 feats × 16 FiLM ×
//    PreLnSilu & PreLnSwiGlu × B=4 & B=8 × [-0.04, 1.04] expanded U_RAW)
// ============================================================================

fn assert_fast_search_matches_infer(
    fast: &FastSearchOutput,
    ref_out: &craft_rl::ModelOutput,
    legal_mask: &[bool; SIM_ACTION_COUNT],
    label: &str,
) -> (f32, f32) {
    // Check illegal actions are exact -inf
    for (i, &is_legal) in legal_mask.iter().enumerate() {
        if !is_legal {
            assert!(
                fast.policy_logits[i] == f32::NEG_INFINITY,
                "{label}: illegal action {i} must have -inf logit, got {}",
                fast.policy_logits[i]
            );
        }
    }

    let (_, fast_log_probs) = masked_log_softmax(&fast.policy_logits, legal_mask);
    let mut max_err = 0.0f32;
    for i in 0..SIM_ACTION_COUNT {
        if legal_mask[i] {
            let e = (fast_log_probs[i] - ref_out.policy_log_probs[i]).abs();
            max_err = max_err.max(e);
        }
    }

    let u_err = (fast.u_mean - ref_out.u_mean).abs();
    let steps_err = (fast.steps_mean - ref_out.steps_mean).abs();
    let p_comp_err = (fast.p_comp - ref_out.p_comp).abs();
    let p_full_err = (fast.p_full - ref_out.p_full).abs();

    assert!(
        (0.0..=1.0).contains(&fast.u_mean),
        "{label}: fast u_mean out of [0,1]: {}",
        fast.u_mean
    );
    assert!(
        (0.0..=1.0).contains(&ref_out.u_mean),
        "{label}: ref u_mean out of [0,1]: {}",
        ref_out.u_mean
    );

    max_err = max_err.max(u_err).max(p_comp_err).max(p_full_err);

    assert!(
        u_err < 5e-6,
        "{label}: u_err={u_err:.3e} >= 5e-6 (fast={}, ref={})",
        fast.u_mean,
        ref_out.u_mean
    );
    assert!(
        max_err < 1e-4,
        "{label}: max_abs_err={max_err:.3e} >= 1e-4 (p_comp_err={p_comp_err:.3e}, p_full_err={p_full_err:.3e})"
    );
    assert!(
        steps_err < 2e-4,
        "{label}: steps_err={steps_err:.3e} >= 2e-4 (fast={}, ref={})",
        fast.steps_mean,
        ref_out.steps_mean
    );
    (max_err, u_err)
}

#[test]
fn model_v1_packed_multiroot_b4_b8_silu_and_swiglu_expanded_u_raw_equivalence() {
    let (feats, masks) = make_realistic_features_and_masks(256, 0x2026_1227);
    let masks_u64: Vec<u64> = masks.iter().map(mask_bool_to_u64).collect();

    let configs = [
        (
            "PreLnSilu_std",
            BackboneId::PreLnSilu,
            256u16,
            256u16,
            4u16,
            true,
            true,
            (0.0f32, 1.0f32),
        ),
        (
            "PreLnSilu_expanded_u",
            BackboneId::PreLnSilu,
            256,
            256,
            4,
            true,
            true,
            (-0.04, 1.04),
        ),
        (
            "PreLnSwiGlu_expanded_u",
            BackboneId::PreLnSwiGlu,
            256,
            192,
            4,
            true,
            true,
            (-0.04, 1.04),
        ),
        (
            "PreLnSwiGlu_unaligned_ff_no_head_act",
            BackboneId::PreLnSwiGlu,
            192,
            170,
            2,
            true,
            false,
            (-0.04, 1.04),
        ),
    ];

    for (idx, &(name, backbone, h, ff, blocks, with_film, head_act, u_range)) in
        configs.iter().enumerate()
    {
        let model = build_test_model(
            0xC0FF_EE00 + idx as u64,
            backbone,
            h,
            ff,
            blocks,
            with_film,
            head_act,
            u_range,
        );
        // Production desktop RSS invariant: newly loaded model has 0 packed weight bytes!
        assert!(
            !model.has_packed_weights(),
            "{name}: freshly loaded model must not allocate packed weights"
        );

        let root_ctxs = make_diverse_root_contexts(&model, 16);

        // Single-sample infer & infer_single_fast_search must NOT trigger packed weight allocation!
        let ref0 = model.infer(&root_ctxs[0], &feats[0], &masks[0]);
        let single0 = model.infer_single_fast_search(&root_ctxs[0], &feats[0], masks_u64[0]);
        assert!(
            !model.has_packed_weights(),
            "{name}: B=1 infer / infer_single_fast_search must keep packed weights unallocated"
        );
        assert_fast_search_matches_infer(&single0, &ref0, &masks[0], &format!("{name}/single0"));

        // Explicit prepare_packed_weights materializes the shared packed weights once.
        model.prepare_packed_weights();
        assert!(model.has_packed_weights());

        let mut worst_abs_err = 0.0f32;
        let mut worst_u_err = 0.0f32;

        // Sweep all 256 features × 16 distinct FiLM contexts in B=8 batches (32 batches)
        for batch_idx in 0..(256 / 8) {
            let base = batch_idx * 8;
            let ctx_batch: [&IcxvRootContext; 8] =
                std::array::from_fn(|j| &root_ctxs[(base + j) % 16]);
            let feat_batch: [&[f32]; 8] = std::array::from_fn(|j| feats[base + j].as_slice());
            let mask_u64_batch: [u64; 8] = std::array::from_fn(|j| masks_u64[base + j]);
            let mask_bool_batch: [[bool; SIM_ACTION_COUNT]; 8] =
                std::array::from_fn(|j| masks[base + j]);

            let fast_outs =
                model.infer_batch_packed_fast_search::<8>(&ctx_batch, &feat_batch, &mask_u64_batch);
            let full_outs =
                model.infer_batch_packed::<8>(&ctx_batch, &feat_batch, &mask_bool_batch);

            for j in 0..8 {
                let ref_out = model.infer(ctx_batch[j], feat_batch[j], &mask_bool_batch[j]);
                let (e, ue) = assert_fast_search_matches_infer(
                    &fast_outs[j],
                    &ref_out,
                    &mask_bool_batch[j],
                    &format!("{name}/B8/{}", base + j),
                );
                worst_abs_err = worst_abs_err.max(e);
                worst_u_err = worst_u_err.max(ue);

                // Also verify full ModelOutput packed batch matches B=1 infer
                assert!((full_outs[j].u_mean - ref_out.u_mean).abs() < 5e-6);
                assert!((full_outs[j].steps_mean - ref_out.steps_mean).abs() < 1e-4);
                assert!((full_outs[j].p_comp - ref_out.p_comp).abs() < 1e-4);
                assert!((full_outs[j].p_full - ref_out.p_full).abs() < 1e-4);
            }
        }

        // Sweep B=4 batches (64 batches)
        for batch_idx in 0..(256 / 4) {
            let base = batch_idx * 4;
            let ctx_batch: [&IcxvRootContext; 4] =
                std::array::from_fn(|j| &root_ctxs[(base + j * 3) % 16]);
            let feat_batch: [&[f32]; 4] = std::array::from_fn(|j| feats[base + j].as_slice());
            let mask_u64_batch: [u64; 4] = std::array::from_fn(|j| masks_u64[base + j]);
            let mask_bool_batch: [[bool; SIM_ACTION_COUNT]; 4] =
                std::array::from_fn(|j| masks[base + j]);

            let fast_outs =
                model.infer_batch_packed_fast_search::<4>(&ctx_batch, &feat_batch, &mask_u64_batch);
            for j in 0..4 {
                let ref_out = model.infer(ctx_batch[j], feat_batch[j], &mask_bool_batch[j]);
                let (e, ue) = assert_fast_search_matches_infer(
                    &fast_outs[j],
                    &ref_out,
                    &mask_bool_batch[j],
                    &format!("{name}/B4/{}", base + j),
                );
                worst_abs_err = worst_abs_err.max(e);
                worst_u_err = worst_u_err.max(ue);
            }
        }

        assert!(worst_abs_err < 1e-4);
        assert!(worst_u_err < 5e-6);
    }
}

#[test]
fn expanded_u_raw_support_clamps_extreme_edge_bins_to_unit_interval() {
    // Construct a model whose value head biases push U_RAW bin 0 (+12.0) or bin 15 (+12.0)
    // over support [-0.04, 1.04], ensuring both `infer` and `infer_batch_packed_fast_search`
    // clamp decoded `u_mean` cleanly into `[0.0, 1.0]`.
    for &(peak_bin, expected_clamped) in &[(0usize, 0.0f32), (15usize, 1.0f32)] {
        let head_spec = HeadSpec {
            entries: vec![
                HeadSpecEntry {
                    head_kind: HeadKind::URaw,
                    offset: 0,
                    dim: 16,
                    transform: HeadTransform::HLGaussUniform,
                    flags: 0,
                    range_min: -0.04,
                    range_max: 1.04,
                },
                HeadSpecEntry {
                    head_kind: HeadKind::ESteps,
                    offset: 16,
                    dim: 16,
                    transform: HeadTransform::HLGaussUniform,
                    flags: 0,
                    range_min: 0.0,
                    range_max: 80.0,
                },
                HeadSpecEntry {
                    head_kind: HeadKind::PComp,
                    offset: 32,
                    dim: 1,
                    transform: HeadTransform::Sigmoid,
                    flags: 0,
                    range_min: 0.0,
                    range_max: 1.0,
                },
                HeadSpecEntry {
                    head_kind: HeadKind::PFull,
                    offset: 33,
                    dim: 1,
                    transform: HeadTransform::Sigmoid,
                    flags: 0,
                    range_min: 0.0,
                    range_max: 1.0,
                },
            ],
        };
        let mut raw_logits = [-12.0f32; 16];
        raw_logits[peak_bin] = 12.0;
        let (raw_mean, _) = decode_hl_gauss_uniform(&raw_logits, -0.04, 1.04);
        if peak_bin == 0 {
            assert!(
                raw_mean < 0.0,
                "raw HL-Gauss mean should be negative near -0.04"
            );
        } else {
            assert!(
                raw_mean > 1.0,
                "raw HL-Gauss mean should exceed 1.0 near 1.04"
            );
        }

        // Build tiny checkpoint with zeroed value weights and peaked bias
        let mut value_bias = vec![0.0f32; 34];
        for (i, slot) in value_bias.iter_mut().enumerate().take(16) {
            *slot = if i == peak_bin { 12.0 } else { -12.0 };
        }
        let h = 32usize;
        let d = ICXV_FEATURE_DIM_V1;
        let action_table = canonical_action_table_v1();
        let a = action_table.len();
        let ckpt = IcxvCheckpoint {
            header: IcxvHeader {
                abi_version: ICXV_ABI_VERSION_V1,
                header_size: ICXV_HEADER_SIZE as u16,
                tlv_count: 0,
                flags: 0,
                weight_dtype: WeightDtype::Fp32,
                backbone_id: BackboneId::PreLnSilu,
                reserved0: 0,
                feature_dim: d as u16,
                hidden_dim: h as u16,
                ff_dim: h as u16,
                num_blocks: 1,
                num_actions: a as u16,
                num_value_logits: 34,
                reserved1: 0,
                feature_mask_lo: ICXV_DEFAULT_FEATURE_MASK_LO,
                feature_mask_hi: ICXV_DEFAULT_FEATURE_MASK_HI,
                tensor_offset: 0,
                tensor_bytes: 0,
            },
            action_table,
            feature_schema: canonical_feature_schema_v1(),
            head_spec,
            film_spec: None,
            metadata_json: None,
            weights: IcxvWeights {
                stem: LinearParams {
                    out_dim: h,
                    in_dim: d,
                    weight: vec![0.0; h * d],
                    bias: vec![0.0; h],
                },
                film: None,
                blocks: vec![BlockParams::PreLnSilu {
                    ln: LayerNormParams {
                        gamma: vec![1.0; h],
                        beta: vec![0.0; h],
                    },
                    fc1: LinearParams {
                        out_dim: h,
                        in_dim: h,
                        weight: vec![0.0; h * h],
                        bias: vec![0.0; h],
                    },
                    fc2: LinearParams {
                        out_dim: h,
                        in_dim: h,
                        weight: vec![0.0; h * h],
                        bias: vec![0.0; h],
                    },
                }],
                head_ln: LayerNormParams {
                    gamma: vec![1.0; h],
                    beta: vec![0.0; h],
                },
                policy: LinearParams {
                    out_dim: a,
                    in_dim: h,
                    weight: vec![0.0; a * h],
                    bias: vec![0.0; a],
                },
                value: LinearParams {
                    out_dim: 34,
                    in_dim: h,
                    weight: vec![0.0; 34 * h],
                    bias: value_bias,
                },
            },
            fnv1a_64: 0,
            sha256: [0u8; 32],
        };
        let model = IcxvModel::try_from_checkpoint(ckpt).unwrap();
        let feat = vec![0.0f32; d];
        let ctx = model.prepare_root_from_features(&feat);
        let all_legal_bool = [true; SIM_ACTION_COUNT];
        let all_legal_u64 = (1u64 << SIM_ACTION_COUNT) - 1;

        let out_infer = model.infer(&ctx, &feat, &all_legal_bool);
        let out_single = model.infer_single_fast_search(&ctx, &feat, all_legal_u64);
        let out_b4 = model.infer_batch_packed_fast_search::<4>(
            &[&ctx; 4],
            &[&feat[..]; 4],
            &[all_legal_u64; 4],
        );

        assert_eq!(out_infer.u_mean, expected_clamped);
        assert_eq!(out_single.u_mean, expected_clamped);
        assert_eq!(out_b4[0].u_mean, expected_clamped);
    }
}

// ============================================================================
// 3. ProgressFinishOracle F1-F7 Soundness, Zero False Positives & Cache Config
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn make_oracle_spec(
    job_level: u8,
    max_progress: u32,
    max_durability: u16,
    max_cp: u16,
    base_progress: u32,
    specialist: bool,
    ssh_charges: u8,
    is_expert: bool,
) -> ExpertRecipeSpec {
    ExpertRecipeSpec {
        name_cn: "PerfKernelOracleTest".to_string(),
        recipe_level: 700,
        max_progress,
        max_quality: 10000,
        max_durability,
        base_progress,
        base_quality: 200,
        req_craftsmanship: 0,
        job_level,
        max_cp,
        is_expert,
        manipulation_unlocked: job_level >= 65,
        specialist,
        conditions: ConditionWeights::from_entries(vec![(CraftCondition::Normal, 1.0)]),
        recipe_id: None,
        target_quality: Some(10000),
        recipe_job_level: if is_expert {
            job_level
        } else {
            job_level.saturating_sub(10)
        },
        stellar_steady_hand_charges: ssh_charges,
        material_miracle_charges: 0,
        match_source: RecipeMatchSource::ManualPreset,
        splendorous_good_bonus: false,
        quality_tiers: [10000, 10000, 10000],
        utility_weights: UtilityWeights::hard_threshold(),
    }
}

/// Independent, cache-free exact DFS verifier for deterministic completion (used only in tests
/// to certify 0 false positives whenever `ProgressFinishOracle::can_finish` returns `true`).
fn independent_verify_finishable(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    max_steps_rem: u8,
) -> bool {
    const PROG_ACTS: [ExpertAction; 17] = [
        ExpertAction::RapidSynthesis,
        ExpertAction::IntensiveSynthesis,
        ExpertAction::Groundwork,
        ExpertAction::CarefulSynthesis,
        ExpertAction::PrudentSynthesis,
        ExpertAction::BasicSynthesis,
        ExpertAction::MuscleMemory,
        ExpertAction::Veneration,
        ExpertAction::StellarSteadyHand,
        ExpertAction::TrainedPerfection,
        ExpertAction::HeartAndSoul,
        ExpertAction::ImmaculateMend,
        ExpertAction::MasterMend,
        ExpertAction::Manipulation,
        ExpertAction::WasteNot,
        ExpertAction::WasteNot2,
        ExpertAction::TricksOfTheTrade,
    ];

    type VerifierKey = (u16, u16, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8);

    fn dfs(
        st: &ExpertState,
        spec: &ExpertRecipeSpec,
        steps_rem: u8,
        budget: &mut u32,
        seen: &mut std::collections::HashMap<VerifierKey, u32>,
    ) -> bool {
        if st.is_completed(spec) {
            return true;
        }
        if st.durability == 0 || steps_rem == 0 {
            return false;
        }
        if st.buffs.final_appraisal == 0 {
            let rem = spec.max_progress.saturating_sub(st.progress);
            for act in [
                ExpertAction::BasicSynthesis,
                ExpertAction::RapidSynthesis,
                ExpertAction::IntensiveSynthesis,
                ExpertAction::CarefulSynthesis,
                ExpertAction::PrudentSynthesis,
                ExpertAction::Groundwork,
                ExpertAction::MuscleMemory,
            ] {
                if ExpertSim::is_legal(st, spec, act)
                    && ExpertSim::success_rate(st, act) >= 100
                    && ExpertSim::progress_gain(st, spec, act) >= rem
                {
                    return true;
                }
            }
        }
        if *budget == 0 {
            return false;
        }
        *budget -= 1;

        let tp_code = if st.buffs.trained_perfection_active {
            2
        } else if st.buffs.trained_perfection_available {
            1
        } else {
            0
        };
        let hs_code = if st.buffs.heart_and_soul_active {
            2
        } else if st.buffs.heart_and_soul_available {
            1
        } else {
            0
        };
        let key = (
            st.durability,
            st.cp,
            st.buffs.veneration,
            st.buffs.waste_not,
            st.buffs.muscle_memory,
            st.buffs.manipulation,
            st.buffs.final_appraisal,
            st.steady_hand_left,
            st.steady_hand_charges,
            tp_code | (hs_code << 2) | (u8::from(st.step == 1) << 4),
            st.condition as u8,
            steps_rem,
        );
        if let Some(&best_prog) = seen.get(&key)
            && st.progress <= best_prog
        {
            return false;
        }
        seen.insert(key, st.progress);

        let next_cond = if st.condition == CraftCondition::GoodOmen {
            CraftCondition::Good
        } else {
            CraftCondition::Normal
        };

        for &act in &PROG_ACTS {
            if !ExpertSim::is_legal(st, spec, act) || ExpertSim::success_rate(st, act) < 100 {
                continue;
            }
            let nc = if act.advances_step() {
                next_cond
            } else {
                st.condition
            };
            let Some(out) = ExpertSim::apply_step(st, spec, act, true, nc) else {
                continue;
            };
            if out.next_state.is_completed(spec) {
                return true;
            }
            if out.next_state.is_broken(spec) {
                continue;
            }
            let ns_steps = if act.advances_step() {
                steps_rem - 1
            } else {
                steps_rem
            };
            if dfs(&out.next_state, spec, ns_steps, budget, seen) {
                return true;
            }
        }
        false
    }

    let mut budget = 16_384u32;
    let mut seen = std::collections::HashMap::new();
    dfs(state, spec, max_steps_rem, &mut budget, &mut seen)
}

#[test]
fn finish_oracle_cache_configs_and_zero_false_positives_under_stress() {
    let mut prod = ProgressFinishOracle::new();
    let mut train = ProgressFinishOracle::new_for_training();
    assert_eq!(prod.cache_slots(), FINISH_CACHE_SLOTS);
    assert_eq!(prod.mask_cache_slots(), 0);
    assert_eq!(train.cache_slots(), TRAINING_FINISH_CACHE_SLOTS);
    assert_eq!(train.mask_cache_slots(), TRAINING_MASK_CACHE_SLOTS);

    let mut rng = SplitMix64(0xF1F7_CAFE_BABE);
    let conds = [
        CraftCondition::Normal,
        CraftCondition::Good,
        CraftCondition::Centered,
        CraftCondition::Sturdy,
        CraftCondition::Pliant,
        CraftCondition::Malleable,
        CraftCondition::Primed,
        CraftCondition::GoodOmen,
    ];
    let dur_tiers = [20u16, 35, 40, 60, 80];
    let horizons = [1u8, 2, 3, 4, 6, 8, 12, 64, UNLIMITED_FINISH_HORIZON];

    let mut verified_true_count = 0usize;
    for trial in 0..800 {
        let lv = [50u8, 65, 78, 88, 98, 100][trial % 6];
        let max_dur = dur_tiers[(rng.next_u64() as usize) % dur_tiers.len()];
        let max_cp = 180 + (rng.next_u64() % 450) as u16;
        let bp = 120 + (rng.next_u64() % 260) as u32;
        let ssh_max = if lv >= 90 {
            (rng.next_u64() % 5) as u8
        } else {
            0
        }; // 0..=4!
        let max_prog = bp * (4 + (rng.next_u64() % 18) as u32);
        let spec = make_oracle_spec(lv, max_prog, max_dur, max_cp, bp, lv >= 55, ssh_max, true);

        let mut st = ExpertState::initial(&spec);
        st.step = if rng.next_u64().is_multiple_of(5) {
            1
        } else {
            8
        };
        st.durability = (5 + (rng.next_u64() % u64::from(max_dur - 4)) as u16).min(max_dur);
        st.cp = (rng.next_u64() % u64::from(max_cp.min(260) + 1)) as u16;
        st.progress = (rng.next_u64() % u64::from(max_prog)) as u32;
        st.condition = conds[(rng.next_u64() as usize) % conds.len()];
        st.buffs.veneration = (rng.next_u64() % 5) as u8;
        st.buffs.waste_not = (rng.next_u64() % 6) as u8;
        st.buffs.manipulation = if spec.manipulation_unlocked {
            (rng.next_u64() % 6) as u8
        } else {
            0
        };
        st.buffs.muscle_memory = if st.step > 1 && lv >= 54 {
            (rng.next_u64() % 3) as u8
        } else {
            0
        };
        st.buffs.final_appraisal = (rng.next_u64() % 8) as u8; // 0..=7!
        st.steady_hand_charges = ssh_max;
        st.steady_hand_left = if ssh_max > 0 {
            (rng.next_u64() % 4) as u8
        } else {
            0
        };
        let tp_mode = rng.next_u64() % 3;
        st.buffs.trained_perfection_available = lv >= 100 && tp_mode == 1;
        st.buffs.trained_perfection_active = lv >= 100 && tp_mode == 2;
        let hs_mode = rng.next_u64() % 3;
        st.buffs.heart_and_soul_available = spec.specialist && lv >= 86 && hs_mode == 1;
        st.buffs.heart_and_soul_active = spec.specialist && lv >= 86 && hs_mode == 2;

        let h = horizons[(rng.next_u64() as usize) % horizons.len()];
        let ok_prod = prod.can_finish(&st, &spec, h);
        let ok_train = train.can_finish(&st, &spec, h);

        // Zero false positives: every `can_finish == true` must have a 100% deterministic witness!
        if ok_prod || ok_train {
            verified_true_count += 1;
            let seq_opt = train.find_min_step_finish_sequence(&st, &spec, h);
            let verified_by_seq = seq_opt.is_some_and(|seq| {
                let mut cur = st;
                let mut used = 0u8;
                for act in seq {
                    if !ExpertSim::is_legal(&cur, &spec, act)
                        || ExpertSim::success_rate(&cur, act) < 100
                    {
                        return false;
                    }
                    let nc = if act.advances_step() {
                        if cur.condition == CraftCondition::GoodOmen {
                            CraftCondition::Good
                        } else {
                            CraftCondition::Normal
                        }
                    } else {
                        cur.condition
                    };
                    let Some(out) = ExpertSim::apply_step(&cur, &spec, act, true, nc) else {
                        return false;
                    };
                    cur = out.next_state;
                    if act.advances_step() {
                        used += 1;
                    }
                }
                cur.is_completed(&spec) && used <= h
            });
            if !verified_by_seq {
                assert!(
                    independent_verify_finishable(&st, &spec, h),
                    "FALSE POSITIVE detected on trial {trial}: ok_prod={ok_prod}, ok_train={ok_train}, h={h}, st={st:?}"
                );
            }
        }

        // Also check safe_action_mask_stack: every guaranteed-safe action must be legal and
        // its worst-case outcome(s) must be genuinely finishable!
        let (buf_p, len_p, mask_p, guar_p) = prod.safe_action_mask_stack(&st, &spec, h);
        let (buf_t, len_t, mask_t, guar_t) = train.safe_action_mask_stack(&st, &spec, h);
        // Second call on training oracle exercises exact mask_cache hit!
        let (buf_t2, len_t2, mask_t2, guar_t2) = train.safe_action_mask_stack(&st, &spec, h);
        assert_eq!(guar_t, guar_t2);
        assert_eq!(mask_t, mask_t2);
        assert_eq!(&buf_t[..len_t], &buf_t2[..len_t2]);

        // Every returned action must be legal
        for &act in &buf_p[..len_p] {
            assert!(ExpertSim::is_legal(&st, &spec, act));
        }
        for &act in &buf_t[..len_t] {
            assert!(ExpertSim::is_legal(&st, &spec, act));
        }
        if guar_p && trial < 120 {
            let worst_next = if st.condition == CraftCondition::GoodOmen {
                CraftCondition::Good
            } else {
                CraftCondition::Normal
            };
            for &act in &buf_p[..len_p] {
                let nc = if matches!(
                    act,
                    ExpertAction::CarefulObservation | ExpertAction::MaterialMiracle
                ) {
                    CraftCondition::Normal
                } else if act.advances_step() {
                    worst_next
                } else {
                    st.condition
                };
                let steps_after = if act.advances_step() {
                    h.saturating_sub(1)
                } else {
                    h
                };
                let ok_ns = ExpertSim::apply_step(&st, &spec, act, true, nc)
                    .expect("legal action")
                    .next_state;
                assert!(!ok_ns.is_broken(&spec));
                assert!(
                    ok_ns.is_completed(&spec) || prod.can_finish(&ok_ns, &spec, steps_after),
                    "guaranteed action {act:?} led to unfinishable state on trial {trial}"
                );
            }
        }
        let _ = (mask_p, guar_t);
    }
    assert!(
        verified_true_count > 100,
        "stress test must cover many finishable boundary states, got {verified_true_count}"
    );
}

#[test]
fn finish_oracle_edge_cases_precise_touch_hs_quick_inno_and_ssh4_non_aliasing() {
    let mut oracle = ProgressFinishOracle::new_for_training();

    // 1. PreciseTouch + HeartAndSoul soundness:
    //    `bp = 300`, `IntensiveSynthesis = 1200` (6 CP, 10 dur), `Groundwork = 1080` (18 CP, 20 dur),
    //    `Basic = 360`. With `prog_rem = 1150`, `dur = 20`, `cp = 24`, `heart_and_soul_active = true`,
    //    `condition = Normal`:
    //    - `Observe` (7 CP, 0 dur) keeps `heart_and_soul_active = true` -> remaining `cp = 17, dur = 20`
    //      -> `IntensiveSynthesis` (6 CP, 10 dur -> 1200 >= 1150) FINISHES!
    //    - `PreciseTouch` (18 CP, 10 dur) CONSUMES `heart_and_soul_active` -> remaining `cp = 6, dur = 10, hs = false`
    //      -> best is `BasicSynthesis` (360 < 1150) -> UNFINISHABLE!
    //    Pareto grouping MUST NOT lump `PreciseTouch` with `Observe`!
    let spec = make_oracle_spec(100, 2000, 60, 400, 300, true, 0, true);
    let mut st = ExpertState::initial(&spec);
    st.step = 10;
    st.progress = 850; // prog_rem = 1150
    st.durability = 20;
    st.cp = 24;
    st.condition = CraftCondition::Normal;
    st.buffs.trained_perfection_available = false;
    st.buffs.heart_and_soul_available = false;
    st.buffs.heart_and_soul_active = true;

    let (_, _, mask, guaranteed) =
        oracle.safe_action_mask_stack(&st, &spec, UNLIMITED_FINISH_HORIZON);
    assert!(guaranteed);
    assert!(mask[ExpertAction::Observe.bit_index() as usize]);
    assert!(
        !mask[ExpertAction::PreciseTouch.bit_index() as usize],
        "PreciseTouch consumes HeartAndSoul on Normal and leaves state unfinishable!"
    );

    // 2. mask_cache exactness for `QuickInnovation` (`innovation == 0` vs `innovation > 0`)
    let mut st_qi_ok = st;
    st_qi_ok.cp = 200;
    st_qi_ok.durability = 40;
    st_qi_ok.buffs.quick_innovation_available = true;
    st_qi_ok.buffs.innovation = 0;
    let (_, _, mask_qi_ok, _) =
        oracle.safe_action_mask_stack(&st_qi_ok, &spec, UNLIMITED_FINISH_HORIZON);
    assert!(mask_qi_ok[ExpertAction::QuickInnovation.bit_index() as usize]);

    let mut st_qi_blocked = st_qi_ok;
    st_qi_blocked.buffs.innovation = 2;
    let (_, _, mask_qi_blocked, _) =
        oracle.safe_action_mask_stack(&st_qi_blocked, &spec, UNLIMITED_FINISH_HORIZON);
    assert!(
        !mask_qi_blocked[ExpertAction::QuickInnovation.bit_index() as usize],
        "mask_cache must distinguish innovation==0 from innovation>0 for QuickInnovation legality"
    );

    // 3. SSH == 4 must NEVER alias SSH == 3 in the dominance cache!
    //    `bp = 100` -> `RapidSynthesis = 500`, `Basic = 120`.
    //    With `cp = 0, dur = 120` (wait: use `dur = 120`? Keep `dur = 120 <= 127`!),
    //    Wait: `ssh = 4` gives 4*3 = 12 RapidSynthesis uses = `6000` progress,
    //    `ssh = 3` gives 3*3 = 9 RapidSynthesis + 3 Basic = `4500 + 360 = 4860` progress!
    let spec_ssh = make_oracle_spec(100, 5200, 120, 400, 100, false, 4, true);
    let mut st_ssh4 = ExpertState::initial(&spec_ssh);
    st_ssh4.step = 5;
    st_ssh4.durability = 120;
    st_ssh4.cp = 0;
    st_ssh4.progress = 0;
    st_ssh4.buffs.trained_perfection_available = false;
    st_ssh4.steady_hand_charges = 4;
    st_ssh4.steady_hand_left = 0;
    assert!(
        oracle.can_finish(&st_ssh4, &spec_ssh, UNLIMITED_FINISH_HORIZON),
        "SSH=4 with 120 dur must deterministically reach 5200 progress"
    );

    let mut st_ssh3 = st_ssh4;
    st_ssh3.steady_hand_charges = 3;
    assert!(
        !oracle.can_finish(&st_ssh3, &spec_ssh, UNLIMITED_FINISH_HORIZON),
        "SSH=3 can reach at most 4860 < 5200 and must NOT suffer false positive from SSH=4 cache entry!"
    );
}

// ============================================================================
// 4. ExpertSim::expand_chance_branches_into zero-heap equivalence
// ============================================================================

#[test]
fn expand_chance_branches_into_matches_vec_version_field_by_field() {
    let prof = CrafterProfile::default();
    let mut spec_hmm = damaged_waterway_component_preset(&prof);
    spec_hmm.material_miracle_charges = 2;
    spec_hmm.stellar_steady_hand_charges = 2;

    let mut spec_markov = handle_material_preset(&prof);
    spec_markov.conditions = ConditionWeights::calibrated_standard_for_level(
        100,
        700,
        &CalibratedOrbModel::cn_live_755(),
    );

    let mut spec_iid = handle_material_preset(&prof);
    spec_iid.conditions = ConditionWeights::expert_7x_default();

    let conds = [
        CraftCondition::Normal,
        CraftCondition::Good,
        CraftCondition::Excellent,
        CraftCondition::Poor,
        CraftCondition::Centered,
        CraftCondition::Sturdy,
        CraftCondition::Pliant,
        CraftCondition::Malleable,
        CraftCondition::Primed,
        CraftCondition::GoodOmen,
    ];

    let specs = [&spec_hmm, &spec_markov, &spec_iid];
    let mut total_checked = 0usize;

    for spec in specs {
        for &cond in &conds {
            for &near_terminal in &[false, true] {
                for &fa in &[0u8, 2u8] {
                    let mut st = ExpertState::initial(spec);
                    st.condition = cond;
                    st.step = if near_terminal { 10 } else { 1 };
                    st.durability = if near_terminal {
                        10
                    } else {
                        spec.max_durability
                    };
                    st.progress = if near_terminal {
                        spec.max_progress.saturating_sub(spec.base_progress)
                    } else {
                        0
                    };
                    st.buffs.final_appraisal = fa;
                    st.buffs.inner_quiet = if near_terminal { 10 } else { 0 };
                    st.buffs.combo = if near_terminal {
                        ExpertCombo::BasicTouch
                    } else {
                        ExpertCombo::None
                    };
                    st.sturdy_streak = if cond == CraftCondition::Sturdy { 1 } else { 0 };

                    let mut buf = [StepBranch {
                        prob: 0.0,
                        succeeded: false,
                        state: st,
                    }; 20];

                    for &act in ExpertAction::ALL {
                        let expected = ExpertSim::expand_chance_branches(&st, spec, act);
                        let len = ExpertSim::expand_chance_branches_into(&st, spec, act, &mut buf);
                        assert_eq!(
                            len,
                            expected.len(),
                            "branch count mismatch for {act:?} under {cond:?}"
                        );
                        for i in 0..len {
                            assert_eq!(buf[i].prob.to_bits(), expected[i].prob.to_bits());
                            assert_eq!(buf[i].succeeded, expected[i].succeeded);
                            assert_eq!(buf[i].state, expected[i].state);
                        }
                        total_checked += 1;
                    }
                }
            }
        }
    }
    assert!(total_checked > 4_000);
}

// ============================================================================
// 5. Single-core performance sanity & benchmark print (`-- --nocapture`)
// ============================================================================

#[test]
fn bench_packed_b8_and_finish_oracle_single_core() {
    let model = build_test_model(
        0xBE4C_0001,
        BackboneId::PreLnSilu,
        256,
        256,
        4,
        true,
        true,
        (-0.04, 1.04),
    );
    model.prepare_packed_weights();
    let (feats, masks) = make_realistic_features_and_masks(64, 0xBE4C_0002);
    let masks_u64: Vec<u64> = masks.iter().map(mask_bool_to_u64).collect();
    let ctxs = make_diverse_root_contexts(&model, 8);
    let ctx_refs: [&IcxvRootContext; 8] = std::array::from_fn(|i| &ctxs[i]);
    let feat_refs: [&[f32]; 8] = std::array::from_fn(|i| feats[i].as_slice());
    let mask_batch: [u64; 8] = std::array::from_fn(|i| masks_u64[i]);

    // Warmup
    let mut acc = 0.0f32;
    for _ in 0..10 {
        let outs = model.infer_batch_packed_fast_search::<8>(&ctx_refs, &feat_refs, &mask_batch);
        acc += outs[0].u_mean;
    }

    let iters_b1 = if cfg!(debug_assertions) { 20 } else { 2000 };
    let t0 = Instant::now();
    for i in 0..iters_b1 {
        let o = model.infer(&ctxs[i % 8], &feats[i % 8], &masks[i % 8]);
        acc += o.u_mean;
    }
    let dt_b1_us = t0.elapsed().as_secs_f64() * 1e6 / iters_b1 as f64;

    let iters_b8 = if cfg!(debug_assertions) { 10 } else { 1000 };
    let t1 = Instant::now();
    for _ in 0..iters_b8 {
        let outs = model.infer_batch_packed_fast_search::<8>(&ctx_refs, &feat_refs, &mask_batch);
        acc += outs[0].u_mean + outs[7].steps_mean;
    }
    let dt_b8_us_per_sample = t1.elapsed().as_secs_f64() * 1e6 / (iters_b8 as f64 * 8.0);

    // FinishOracle P95/mean latency check on hard low-margin states
    let prof = CrafterProfile::default();
    let spec = damaged_waterway_component_preset(&prof);
    let mut hard_states = Vec::with_capacity(200);
    let mut rng = SplitMix64(0xDEAD_BEEF_1234);
    for _ in 0..200 {
        let mut st = ExpertState::initial(&spec);
        st.step = 15;
        st.durability = [5u16, 10, 15, 20][(rng.next_u64() as usize) % 4];
        st.cp = (10 + (rng.next_u64() % 180)) as u16;
        st.progress = spec
            .max_progress
            .saturating_sub(600 + (rng.next_u64() % 3000) as u32);
        st.buffs.trained_perfection_available = rng.next_u64().is_multiple_of(2);
        st.buffs.veneration = (rng.next_u64() % 3) as u8;
        st.buffs.waste_not = (rng.next_u64() % 4) as u8;
        st.buffs.manipulation = (rng.next_u64() % 4) as u8;
        hard_states.push(st);
    }

    let mut oracle_train = ProgressFinishOracle::new_for_training();
    let mut latencies_us = Vec::with_capacity(hard_states.len());
    let mut safe_sum = 0usize;
    for st in &hard_states {
        let ts = Instant::now();
        let (_, len, _, _) =
            oracle_train.safe_action_mask_stack(st, &spec, UNLIMITED_FINISH_HORIZON);
        latencies_us.push(ts.elapsed().as_secs_f64() * 1e6);
        safe_sum += len;
    }
    latencies_us.sort_by(|a, b| a.total_cmp(b));
    let mean_fo_us = latencies_us.iter().sum::<f64>() / latencies_us.len() as f64;
    let p95_fo_us = latencies_us[(latencies_us.len() * 95) / 100];

    eprintln!(
        "[perf_kernels_bench] B=1 infer: {dt_b1_us:.2} us/sample | B=8 packed fast_search: {dt_b8_us_per_sample:.2} us/sample ({:.2}x) | FinishOracle hard-200: mean={mean_fo_us:.2} us, P95={p95_fo_us:.2} us (sink={acc:.2}/{safe_sum})",
        dt_b1_us / dt_b8_us_per_sample.max(1e-6),
    );
    assert!(acc.is_finite());
    assert!(safe_sum > 0);
}
