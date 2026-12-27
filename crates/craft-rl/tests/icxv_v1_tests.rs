use std::time::Instant;

use craft_rl::{
    APP_MAX_ABI, BackboneId, BlockParams, CANONICAL_FORMAT, CompatibilityStatus, CraftStateExtView,
    FilmParams, HeadKind, HeadSpec, HeadSpecEntry, HeadTransform, ICXV_ABI_VERSION_V1,
    ICXV_DEFAULT_FEATURE_MASK_HI, ICXV_DEFAULT_FEATURE_MASK_LO, ICXV_FEATURE_DIM_V1,
    ICXV_FLAG_HAS_FILM, ICXV_FLAG_HAS_HEAD_ACT, ICXV_FORMAT, ICXV_HEADER_SIZE, ICXV_MAX_ABI,
    ICXV_TRAILER_SIZE, IcxvCheckpoint, IcxvError, IcxvHeader, IcxvModel, IcxvWeights,
    LayerNormParams, LinearParams, ModelArch, ModelBenchmarks, ModelCapabilities, ModelEntry,
    ModelManifest, ModelUrls, ModelVersion, RawTlv, SIM_ACTION_COUNT, StaticFeatureContextV1,
    TLV_FLAG_REQUIRED, WeightDtype, action_canonical_name, canonical_action_table_v1,
    canonical_feature_schema_v1, canonical_film_spec_v1, canonical_head_spec_v1,
    check_icxv_version_abi_gate, compare_models_by_version_desc, decode_f16_le_slice,
    decode_hl_gauss_uniform, encode_icxv_features_v1, encode_icxv_features_v1_from_spec,
    f16_to_f32, f32_to_f16, legal_action_mask, parse_model_release_tag, parse_model_version,
};
use craft_sim::{
    CraftCondition, CrafterProfile, ExpertAction, ExpertState, UtilityWeights,
    damaged_waterway_component_preset, handle_material_preset,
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
}

fn rand_linear(rng: &mut SplitMix64, out_dim: usize, in_dim: usize, scale: f32) -> LinearParams {
    let weight = (0..out_dim * in_dim).map(|_| rng.next_f32(scale)).collect();
    let bias = (0..out_dim).map(|_| rng.next_f32(scale * 0.5)).collect();
    LinearParams {
        out_dim,
        in_dim,
        weight,
        bias,
    }
}

fn rand_ln(rng: &mut SplitMix64, dim: usize) -> LayerNormParams {
    let gamma = (0..dim).map(|_| 1.0 + rng.next_f32(0.2)).collect();
    let beta = (0..dim).map(|_| rng.next_f32(0.1)).collect();
    LayerNormParams { gamma, beta }
}

#[allow(clippy::too_many_arguments)]
fn build_synthetic_checkpoint(
    seed: u64,
    dtype: WeightDtype,
    backbone: BackboneId,
    hidden_dim: u16,
    ff_dim: u16,
    num_blocks: u16,
    with_film: bool,
    apply_mask_override: Option<u32>,
    with_head_act: bool,
    action_table: Vec<String>,
) -> IcxvCheckpoint {
    let mut rng = SplitMix64(seed);
    let feature_dim: u16 = ICXV_FEATURE_DIM_V1 as u16;
    let num_actions = action_table.len() as u16;
    let head_spec = canonical_head_spec_v1();
    let num_value_logits: u16 = 38;

    let mut flags = 0u16;
    if with_film {
        flags |= ICXV_FLAG_HAS_FILM;
    }
    if with_head_act {
        flags |= ICXV_FLAG_HAS_HEAD_ACT;
    }

    let film_spec = if with_film {
        let mut fs = canonical_film_spec_v1(num_blocks);
        if let Some(m) = apply_mask_override {
            fs.apply_mask = m;
        }
        Some(fs)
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
        weight_dtype: dtype,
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

    IcxvCheckpoint {
        header,
        action_table,
        feature_schema: canonical_feature_schema_v1(),
        head_spec,
        film_spec,
        metadata_json: Some(r#"{"model":"synthetic-v1","trainer":"unit-test"}"#.to_string()),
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
    }
}

#[test]
fn fp16_codec_exhaustive_all_65536_bit_patterns() {
    for bits in 0u16..=u16::MAX {
        let f = f16_to_f32(bits);
        let exp = (bits >> 10) & 0x1F;
        let mant = bits & 0x03FF;
        if exp == 31 && mant != 0 {
            assert!(f.is_nan(), "expected NaN for {bits:#06x}");
            let re = f32_to_f16(f);
            assert_eq!((re >> 10) & 0x1F, 31);
            assert_ne!(re & 0x03FF, 0);
        } else {
            let re = f32_to_f16(f);
            assert_eq!(re, bits, "roundtrip mismatch for {bits:#06x} -> {f}");
            if exp == 0 && mant == 0 {
                assert_eq!(f, 0.0);
                assert_eq!(f.is_sign_negative(), (bits & 0x8000) != 0);
            } else if exp == 31 && mant == 0 {
                assert!(f.is_infinite());
                assert_eq!(f.is_sign_negative(), (bits & 0x8000) != 0);
            }
        }
    }

    // Check round-to-nearest-even edge cases
    assert_eq!(f32_to_f16(1.0), 0x3C00);
    assert_eq!(f32_to_f16(-2.0), 0xC000);
    assert_eq!(f32_to_f16(65504.0), 0x7BFF);
    assert_eq!(f32_to_f16(65520.0), 0x7C00); // overflow to +Inf
    assert_eq!(f32_to_f16(2.0f32.powi(-24)), 0x0001); // smallest subnormal
    assert_eq!(f32_to_f16(2.0f32.powi(-25)), 0x0000); // exact half -> even (0)
}

#[test]
fn icxv_v1_fp32_and_fp16_roundtrip_tamper_and_tlv_compat() {
    // 1. FP32 PreLnSwiGlu exact bit-for-bit roundtrip
    let ckpt_fp32 = build_synthetic_checkpoint(
        42,
        WeightDtype::Fp32,
        BackboneId::PreLnSwiGlu,
        64,
        48,
        2,
        true,
        None,
        true,
        canonical_action_table_v1(),
    );
    let bytes_fp32 = ckpt_fp32.to_bytes().expect("serialize FP32");
    let parsed_fp32 = IcxvCheckpoint::from_bytes(&bytes_fp32).expect("parse FP32");

    assert_eq!(&bytes_fp32[0..4], b"ICXV");
    assert_eq!(parsed_fp32.header.abi_version, 1);
    assert_eq!(parsed_fp32.header.header_size, 64);
    assert_eq!(parsed_fp32.header.tensor_offset % 16, 0);
    assert_eq!(parsed_fp32.header.feature_mask_lo, 0x0FFF);
    assert_eq!(parsed_fp32.header.feature_mask_hi, 0);
    assert_eq!(parsed_fp32.action_table.len(), 38);
    assert_eq!(parsed_fp32.action_table[35], "FinalAppraisal");
    assert_eq!(parsed_fp32.action_table[36], "TrainedEye");
    assert_eq!(parsed_fp32.action_table[37], "MaterialMiracle");
    // Verify exact TLV payload lengths on the wire (ACTION_TABLE, FEATURE_SCHEMA=100B, HEAD_SPEC=132B, FILM_SPEC=22B)
    {
        let mut p = ICXV_HEADER_SIZE;
        let mut seen = Vec::new();
        for _ in 0..parsed_fp32.header.tlv_count {
            let tag = u16::from_le_bytes([bytes_fp32[p], bytes_fp32[p + 1]]);
            let flags = u16::from_le_bytes([bytes_fp32[p + 2], bytes_fp32[p + 3]]);
            let len = u32::from_le_bytes([
                bytes_fp32[p + 4],
                bytes_fp32[p + 5],
                bytes_fp32[p + 6],
                bytes_fp32[p + 7],
            ]);
            seen.push((tag, flags, len));
            p += 8 + (len as usize).div_ceil(4) * 4;
        }
        assert_eq!(seen[0].0, 0x0001);
        assert_eq!(seen[0].1, TLV_FLAG_REQUIRED);
        assert_eq!(seen[1], (0x0002, TLV_FLAG_REQUIRED, 100));
        assert_eq!(seen[2], (0x0003, TLV_FLAG_REQUIRED, 132));
        assert_eq!(seen[3], (0x0004, TLV_FLAG_REQUIRED, 22));
        assert_eq!(seen[4].0, 0x0010);
        assert_eq!(seen[4].1, 0);
        assert!(p <= parsed_fp32.header.tensor_offset as usize);
    }
    assert_eq!(
        parsed_fp32.header.tensor_offset
            + parsed_fp32.header.tensor_bytes
            + ICXV_TRAILER_SIZE as u64,
        bytes_fp32.len() as u64
    );
    assert_eq!(parsed_fp32.action_table, ckpt_fp32.action_table);
    assert_eq!(parsed_fp32.feature_schema, ckpt_fp32.feature_schema);
    assert_eq!(parsed_fp32.head_spec, ckpt_fp32.head_spec);
    assert_eq!(parsed_fp32.film_spec, ckpt_fp32.film_spec);
    assert_eq!(parsed_fp32.metadata_json, ckpt_fp32.metadata_json);
    assert_eq!(parsed_fp32.weights, ckpt_fp32.weights);

    // 2. FP16 PreLnSilu roundtrip (matrices quantized to FP16, biases & LN remain exact FP32)
    let ckpt_fp16 = build_synthetic_checkpoint(
        99,
        WeightDtype::Fp16,
        BackboneId::PreLnSilu,
        64,
        64,
        2,
        true,
        None,
        true,
        canonical_action_table_v1(),
    );
    let bytes_fp16 = ckpt_fp16.to_bytes().expect("serialize FP16");
    let parsed_fp16 = IcxvCheckpoint::from_bytes(&bytes_fp16).expect("parse FP16");
    assert_eq!(parsed_fp16.weights.stem.bias, ckpt_fp16.weights.stem.bias);
    assert_eq!(parsed_fp16.weights.head_ln, ckpt_fp16.weights.head_ln);
    assert_eq!(
        parsed_fp16.weights.policy.bias,
        ckpt_fp16.weights.policy.bias
    );
    assert_eq!(parsed_fp16.weights.value.bias, ckpt_fp16.weights.value.bias);
    for (&orig, &dec) in ckpt_fp16
        .weights
        .stem
        .weight
        .iter()
        .zip(parsed_fp16.weights.stem.weight.iter())
    {
        assert_eq!(dec, f16_to_f32(f32_to_f16(orig)));
        assert!((orig - dec).abs() < 5e-4);
    }

    // 3. Tamper detection: flip 1 byte in tensor payload -> FNV-1a rejects
    let mut tampered = bytes_fp32.clone();
    let mid = parsed_fp32.header.tensor_offset as usize + 17;
    tampered[mid] ^= 0x01;
    assert!(matches!(
        IcxvCheckpoint::from_bytes(&tampered),
        Err(IcxvError::Fnv1aMismatch { .. })
    ));

    // Flip 1 byte in SHA-256 trailer -> SHA-256 rejects
    let mut tampered_sha = bytes_fp32.clone();
    let last = tampered_sha.len() - 1;
    tampered_sha[last] ^= 0x80;
    assert!(matches!(
        IcxvCheckpoint::from_bytes(&tampered_sha),
        Err(IcxvError::Sha256Mismatch)
    ));

    // 4. Unknown OPTIONAL TLV safely skipped
    let bytes_opt = ckpt_fp32
        .to_bytes_with_extra_tlvs(&[RawTlv {
            tag: 0x00F1,
            flags: 0,
            payload: vec![1, 2, 3, 4, 5], // non-4B-aligned to also test 4B zero padding
        }])
        .expect("serialize with unknown optional TLV");
    let parsed_opt = IcxvCheckpoint::from_bytes(&bytes_opt)
        .expect("unknown OPTIONAL TLV must be safely skipped");
    assert_eq!(parsed_opt.weights, ckpt_fp32.weights);

    // 5. Unknown REQUIRED TLV explicitly rejected
    let bytes_req = ckpt_fp32
        .to_bytes_with_extra_tlvs(&[RawTlv {
            tag: 0x00F2,
            flags: TLV_FLAG_REQUIRED,
            payload: vec![0xAA, 0xBB],
        }])
        .expect("serialize with unknown required TLV");
    assert!(matches!(
        IcxvCheckpoint::from_bytes(&bytes_req),
        Err(IcxvError::UnknownRequiredTlv { tag: 0x00F2, .. })
    ));
}

#[test]
fn dynamic_action_table_bidirectional_compatibility_41a_and_35a_to_38a() {
    let profile = CrafterProfile::default();
    let spec = damaged_waterway_component_preset(&profile);
    let state = ExpertState::initial(&spec);
    let feats =
        encode_icxv_features_v1_from_spec(CraftStateExtView::from_state(&state), &spec, 0.5);
    let legal_35 = legal_action_mask(&state, &spec);

    // Case A: Future 8.0 model with 41 actions (shuffled + 3 M1 + 3 hypothetical 8.0 skills)
    // running on current 35-action client.
    let mut actions_41 = canonical_action_table_v1(); // 38
    actions_41.push("DawntrailSynth80".to_string());
    actions_41.push("ArcaneTouch80".to_string());
    actions_41.push("MasteryFlow80".to_string());
    // Rotate action order to verify name-based (not index-based) mapping!
    actions_41.rotate_left(7);
    assert_eq!(actions_41.len(), 41);

    let ckpt_41 = build_synthetic_checkpoint(
        101,
        WeightDtype::Fp32,
        BackboneId::PreLnSwiGlu,
        64,
        48,
        2,
        true,
        None,
        true,
        actions_41.clone(),
    );
    let model_41 = IcxvModel::from_checkpoint(ckpt_41);
    for (sim_i, &act) in ExpertAction::ALL.iter().enumerate() {
        let m_idx = model_41.sim_to_model()[sim_i].expect("every current action must map");
        assert_eq!(actions_41[usize::from(m_idx)], action_canonical_name(act));
    }
    let root_41 = model_41.prepare_root(&spec, &spec.effective_utility_weights(), 0.5, false);
    let out_41 = model_41.infer(&root_41, &feats, &legal_35);
    let prob_sum_41: f32 = out_41
        .policy_log_probs
        .iter()
        .enumerate()
        .map(|(i, &lp)| {
            if legal_35[i] {
                assert!(lp.is_finite(), "legal action {i} must have finite log_prob");
                lp.exp()
            } else {
                assert_eq!(lp, f32::NEG_INFINITY);
                0.0
            }
        })
        .sum();
    assert!((prob_sum_41 - 1.0).abs() < 1e-5);

    // Case B: Older 35-action model evaluated against a 38-action client view
    // (35 base + FinalAppraisal, TrainedEye, MaterialMiracle).
    let actions_35: Vec<String> = ExpertAction::ALL
        .iter()
        .map(|&a| action_canonical_name(a).to_string())
        .collect();
    let ckpt_35 = build_synthetic_checkpoint(
        202,
        WeightDtype::Fp32,
        BackboneId::PreLnSilu,
        64,
        64,
        2,
        true,
        None,
        true,
        actions_35,
    );
    let model_35 = IcxvModel::from_checkpoint(ckpt_35);
    let view_38 = canonical_action_table_v1();
    let view_38_refs: Vec<&str> = view_38.iter().map(String::as_str).collect();
    let map_38 = model_35.map_action_names(&view_38_refs);
    assert_eq!(map_38.len(), 38);
    assert!(map_38[..35].iter().all(Option::is_some));
    assert!(map_38[35..38].iter().all(Option::is_none));

    let mut legal_38 = vec![false; 38];
    legal_38[..35].copy_from_slice(&legal_35);
    legal_38[35] = true; // FinalAppraisal legal in 38-action view
    legal_38[37] = true; // MaterialMiracle legal in 38-action view

    let root_35 = model_35.prepare_root(&spec, &spec.effective_utility_weights(), 0.5, false);
    let (lp_38, _) = model_35.infer_for_action_view(&root_35, &feats, &map_38, &legal_38);
    assert_eq!(lp_38[35], f32::NEG_INFINITY);
    assert_eq!(lp_38[37], f32::NEG_INFINITY);
    let prob_sum_38: f32 = lp_38
        .iter()
        .filter(|lp| lp.is_finite())
        .map(|lp| lp.exp())
        .sum();
    assert!((prob_sum_38 - 1.0).abs() < 1e-5);
}

#[test]
fn root_folded_film_matches_unfolded_film_within_1e6() {
    let profile = CrafterProfile::default();
    let spec = damaged_waterway_component_preset(&profile);
    let mut state = ExpertState::initial(&spec);
    state.step = 12;
    state.durability = 35;
    state.progress = 5200;
    state.quality = 14800;
    state.cp = 340;
    state.buffs.inner_quiet = 7;
    state.buffs.innovation = 3;

    let weights = UtilityWeights::multi_tier(0.2, 0.3, 0.5);
    let u = 0.72;
    let feats = encode_icxv_features_v1(
        CraftStateExtView::from_state(&state).with_horizon(Some(25)),
        &spec,
        spec.effective_quality_tiers(),
        weights,
        u,
    );
    let legal = legal_action_mask(&state, &spec);

    for (backbone, ff_dim, apply_mask) in [
        (BackboneId::PreLnSwiGlu, 176u16, Some(0x1Fu32)),
        (BackboneId::PreLnSwiGlu, 176u16, Some(0x15u32)), // sparse FiLM mask (blocks 0, 2, head_ln)
        (BackboneId::PreLnSilu, 256u16, Some(0x1Fu32)),
    ] {
        let ckpt = build_synthetic_checkpoint(
            777,
            WeightDtype::Fp32,
            backbone,
            256,
            ff_dim,
            4,
            true,
            apply_mask,
            true,
            canonical_action_table_v1(),
        );
        let model = IcxvModel::from_checkpoint(ckpt);
        let root_ctx = model.prepare_root(&spec, &weights, u, true);
        assert!(root_ctx.has_folded_film());

        let folded = model.infer(&root_ctx, &feats, &legal);
        let unfolded = model.infer_unfolded_film(&feats, &legal);

        for (i, &is_legal) in legal.iter().enumerate() {
            if is_legal {
                let diff = (folded.policy_log_probs[i] - unfolded.policy_log_probs[i]).abs();
                assert!(
                    diff < 1e-6,
                    "policy_log_probs[{i}] diff {diff} >= 1e-6 (backbone={backbone:?}, mask={apply_mask:?})"
                );
            } else {
                assert_eq!(folded.policy_log_probs[i], f32::NEG_INFINITY);
            }
        }
        assert!((folded.u_mean - unfolded.u_mean).abs() < 1e-6);
        assert!((folded.u_std.unwrap() - unfolded.u_std.unwrap()).abs() < 1e-6);
        // steps_mean has scale 160.0 -> normalized relative error strictly < 1e-6
        assert!(
            ((folded.steps_mean - unfolded.steps_mean) / 160.0).abs() < 1e-6,
            "steps_mean diff {} (norm {})",
            (folded.steps_mean - unfolded.steps_mean).abs(),
            ((folded.steps_mean - unfolded.steps_mean) / 160.0).abs()
        );
        assert!((folded.p_comp - unfolded.p_comp).abs() < 1e-6);
        assert!((folded.p_full - unfolded.p_full).abs() < 1e-6);
        assert!((folded.q_ratio.unwrap() - unfolded.q_ratio.unwrap()).abs() < 1e-6);
        let ft = folded.p_tiers.unwrap();
        let ut = unfolded.p_tiers.unwrap();
        for k in 0..3 {
            assert!((ft[k] - ut[k]).abs() < 1e-6);
        }
    }
}

#[test]
fn preln_silu_and_swiglu_infer_matches_infer_batch4_and_hl_gauss_math() {
    // Verify HL-Gauss uniform exact mean & std math
    let uniform_logits = [0.0f32; 16];
    let (mean_u, std_u) = decode_hl_gauss_uniform(&uniform_logits, 0.0, 1.0);
    assert!((mean_u - 0.5).abs() < 1e-6);
    // Variance of discrete uniform on {0, 1/15, ..., 1} = (N^2 - 1) / (12 * (N-1)^2) = 17 / (12 * 15)
    let expected_std = (17.0f32 / (12.0 * 15.0)).sqrt();
    assert!((std_u - expected_std).abs() < 1e-5);

    let mut peaked = [-100.0f32; 16];
    peaked[15] = 0.0;
    let (mean_p, std_p) = decode_hl_gauss_uniform(&peaked, 0.0, 160.0);
    assert!((mean_p - 160.0).abs() < 1e-4);
    assert!(std_p < 1e-3);

    // Prepare 4 distinct states
    let profile = CrafterProfile::default();
    let spec = damaged_waterway_component_preset(&profile);
    let mut states = [ExpertState::initial(&spec); 4];
    states[1].step = 5;
    states[1].durability = 40;
    states[1].progress = 2000;
    states[1].condition = CraftCondition::Good;
    states[2].step = 14;
    states[2].durability = 25;
    states[2].quality = 18000;
    states[2].buffs.inner_quiet = 8;
    states[2].condition = CraftCondition::Pliant;
    states[3].step = 26;
    states[3].durability = 15;
    states[3].progress = 9500;
    states[3].quality = 29000;
    states[3].cp = 120;
    states[3].condition = CraftCondition::Sturdy;

    let feats_arr: [[f32; ICXV_FEATURE_DIM_V1]; 4] = std::array::from_fn(|i| {
        encode_icxv_features_v1_from_spec(CraftStateExtView::from_state(&states[i]), &spec, 0.4)
    });
    let masks: [[bool; SIM_ACTION_COUNT]; 4] =
        std::array::from_fn(|i| legal_action_mask(&states[i], &spec));

    for (backbone, ff_dim, with_head_act) in [
        (BackboneId::PreLnSilu, 256u16, true),
        (BackboneId::PreLnSwiGlu, 176u16, true),
        (BackboneId::PreLnSwiGlu, 176u16, false),
    ] {
        let ckpt = build_synthetic_checkpoint(
            333,
            WeightDtype::Fp32,
            backbone,
            256,
            ff_dim,
            4,
            true,
            None,
            with_head_act,
            canonical_action_table_v1(),
        );
        let model = IcxvModel::from_checkpoint(ckpt);
        let root_ctx = model.prepare_root(&spec, &spec.effective_utility_weights(), 0.4, false);

        let batch_out = model.infer_batch4(
            &root_ctx,
            &[&feats_arr[0], &feats_arr[1], &feats_arr[2], &feats_arr[3]],
            &masks,
        );
        for b in 0..4 {
            let single = model.infer(&root_ctx, &feats_arr[b], &masks[b]);
            for (a, &is_legal) in masks[b].iter().enumerate() {
                if is_legal {
                    assert!(
                        (single.policy_log_probs[a] - batch_out[b].policy_log_probs[a]).abs()
                            < 1e-5,
                        "batch mismatch sample {b} action {a}"
                    );
                } else {
                    assert_eq!(batch_out[b].policy_log_probs[a], f32::NEG_INFINITY);
                }
            }
            assert!((single.u_mean - batch_out[b].u_mean).abs() < 1e-5);
            assert!((single.u_std.unwrap() - batch_out[b].u_std.unwrap()).abs() < 1e-5);
            assert!((single.steps_mean - batch_out[b].steps_mean).abs() < 1e-4);
            assert!((single.p_comp - batch_out[b].p_comp).abs() < 1e-5);
            assert!((single.p_full - batch_out[b].p_full).abs() < 1e-5);
            assert!((single.q_ratio.unwrap() - batch_out[b].q_ratio.unwrap()).abs() < 1e-5);
            assert!(single.u_mean >= 0.0 && single.u_mean <= 1.0);
            assert!(single.u_std.unwrap() >= 0.0);
            assert!(single.steps_mean >= 0.0 && single.steps_mean <= 160.0);
        }
    }
}

#[test]
fn features_v1_no_nan_inf_and_no_saturation_for_80_headroom() {
    let profile = CrafterProfile::default();
    let base_spec = damaged_waterway_component_preset(&profile);
    let base_state = ExpertState::initial(&base_spec);

    // 1. StaticFeatureContextV1 exact equivalence with encode_icxv_features_v1
    let ctx = StaticFeatureContextV1::from_spec(&base_spec, 0.5, true);
    let view = CraftStateExtView::from_state(&base_state)
        .with_final_appraisal(5)
        .with_material_miracle(45, true)
        .with_trained_eye(true)
        .with_horizon(Some(30));
    let f_ctx = ctx.encode(view);
    let f_direct = encode_icxv_features_v1_from_spec(view, &base_spec, 0.5);
    assert_eq!(f_ctx, f_direct);
    assert!(f_ctx.iter().all(|x| x.is_finite()));

    // 2. Degenerate / extreme values produce zero NaN/Inf
    let mut deg_spec = handle_material_preset(&profile);
    deg_spec.max_progress = 0;
    deg_spec.max_quality = 0;
    deg_spec.base_progress = 0;
    deg_spec.base_quality = 0;
    let mut deg_state = ExpertState::initial(&deg_spec);
    deg_state.durability = 0;
    deg_state.cp = 0;
    let f_deg = encode_icxv_features_v1(
        CraftStateExtView::from_state(&deg_state),
        &deg_spec,
        [0, 0, 0],
        UtilityWeights::pure_completion(),
        f32::NAN,
    );
    assert!(
        f_deg.iter().all(|x| x.is_finite()),
        "degenerate state produced non-finite feature"
    );

    // 3. No saturation for Lv110 / CP1200 / D120 / SSH4 / Primed5
    let mut spec_70 = base_spec.clone();
    spec_70.job_level = 100;
    spec_70.max_cp = 800;
    spec_70.max_durability = 80;
    let mut st_70 = ExpertState::initial(&spec_70);
    st_70.cp = 800;
    st_70.durability = 80;
    st_70.steady_hand_charges = 3;
    st_70.steady_hand_left = 3;
    let f_70 = encode_icxv_features_v1_from_spec(
        CraftStateExtView::from_state(&st_70).with_final_appraisal(5),
        &spec_70,
        0.5,
    );

    let mut spec_80 = base_spec.clone();
    spec_80.job_level = 110;
    spec_80.max_cp = 1200;
    spec_80.max_durability = 120;
    let mut st_80 = ExpertState::initial(&spec_80);
    st_80.cp = 1200;
    st_80.durability = 120;
    st_80.steady_hand_charges = 4;
    st_80.steady_hand_left = 5; // Primed +2
    let f_80 = encode_icxv_features_v1_from_spec(
        CraftStateExtView::from_state(&st_80).with_final_appraisal(7),
        &spec_80,
        0.5,
    );

    assert!(f_80.iter().all(|x| x.is_finite()));
    assert!(
        f_80[15] > f_70[15],
        "durability D120 must exceed D80 without clamping"
    );
    assert!(
        f_80[19] > f_70[19],
        "CP 1200 must exceed CP 800 without clamping"
    );
    assert!(f_80[39] > f_70[39], "FinalAppraisal Primed 7 must exceed 5");
    assert!(
        f_80[41] > f_70[41],
        "SSH Primed 5 must exceed 3 without clamping"
    );
    assert!(
        f_80[54] > f_70[54],
        "SSH 4 charges must exceed 3 without clamping"
    );
    assert!(
        f_80[92] > f_70[92],
        "Lv110 must exceed Lv100 without clamping"
    );

    // Next-step conditional orb distribution (Group 6) sums to 1.0
    let next_sum: f32 = f_80[70..80].iter().sum();
    assert!((next_sum - 1.0).abs() < 1e-5);
    let marg_sum: f32 = f_80[80..90].iter().sum();
    assert!((marg_sum - 1.0).abs() < 1e-5);
}

#[test]
fn manifest_version_parsing_numeric_ordering_and_abi_gating() {
    // Parsing v<X> and v<X>.<Y> (omitting .0)
    let v1 = parse_model_version("v1").unwrap();
    let v1_2 = parse_model_version("v1.2").unwrap();
    let v1_10 = parse_model_version("v1.10").unwrap();
    let v2 = parse_model_version("v2").unwrap();

    assert_eq!(v1, ModelVersion::new(1, 0));
    assert_eq!(v1_2, ModelVersion::new(1, 2));
    assert_eq!(v1_10, ModelVersion::new(1, 10));
    assert_eq!(v2, ModelVersion::new(2, 0));
    assert_eq!(v1.to_string(), "v1");
    assert_eq!(v1_2.to_string(), "v1.2");
    assert_eq!(v1.release_tag(), "model-v1");
    assert_eq!(v1_10.release_tag(), "model-v1.10");

    // Numeric ordering: v1 < v1.2 < v1.10 < v2
    assert!(v1 < v1_2);
    assert!(v1_2 < v1_10);
    assert!(v1_10 < v2);

    // Release tag parsing
    assert_eq!(parse_model_release_tag("model-v1").unwrap(), v1);
    assert_eq!(parse_model_release_tag("model-v1.10").unwrap(), v1_10);
    assert_eq!(parse_model_release_tag("model-v2").unwrap(), v2);

    // Strictly reject .0 and malformed versions
    for bad in [
        "v0", "v1.0", "v2.0", "v01", "v1.02", "v1.2.3", "v1-1226", "1.2", "model-v1",
    ] {
        assert!(
            parse_model_version(bad).is_err(),
            "expected {bad:?} to be rejected"
        );
    }
    assert!(parse_model_release_tag("model-v1.0").is_err());

    // Strict X == abi_version <= max_abi gating
    assert!(check_icxv_version_abi_gate("v1", 1, ICXV_MAX_ABI).is_ok());
    assert!(check_icxv_version_abi_gate("v1.10", 1, ICXV_MAX_ABI).is_ok());
    assert!(check_icxv_version_abi_gate("v1", 2, 2).is_err()); // major != abi_version
    assert!(check_icxv_version_abi_gate("v2", 2, ICXV_MAX_ABI).is_err()); // abi_version > ICXV_MAX_ABI
    assert!(check_icxv_version_abi_gate("v2", 2, 2).is_ok());

    // Manifest validation, sorting by numeric version + released_at tie-break, and compatibility
    let make_entry = |id: &str, ver: &str, abi: u32, fmt: &str, released_at: &str| ModelEntry {
        id: id.to_string(),
        version: ver.to_string(),
        display_name: id.to_string(),
        summary: String::new(),
        released_at: released_at.to_string(),
        abi_version: abi,
        format: fmt.to_string(),
        arch: ModelArch {
            feature_dim: 128,
            hidden_dim: 256,
            num_res_blocks: 4,
            action_dim: 38,
            value_heads: 38,
            param_count: 350_000,
        },
        capabilities: ModelCapabilities::default(),
        sha256: "a".repeat(64),
        fnv1a_64: None,
        size_bytes: 700_000,
        filename: format!("{id}.icxv"),
        urls: ModelUrls {
            cn_cdn: None,
            github_release: None,
        },
        benchmarks: ModelBenchmarks::default(),
        min_app_version: "0.2.0".to_string(),
        deprecated: false,
    };

    let manifest = ModelManifest {
        schema_version: 1,
        generated_at: "2026-12-27T00:00:00Z".to_string(),
        base_mirrors: Default::default(),
        default_model_id: "m-v1-10".to_string(),
        models: vec![
            make_entry("m-v1", "v1", 1, ICXV_FORMAT, "2026-12-20T00:00:00Z"),
            make_entry("m-v1-2", "v1.2", 1, ICXV_FORMAT, "2026-12-22T00:00:00Z"),
            make_entry("m-v2", "v2", 2, ICXV_FORMAT, "2027-01-01T00:00:00Z"),
            make_entry(
                "m-v1-10-old",
                "v1.10",
                1,
                ICXV_FORMAT,
                "2026-12-25T00:00:00Z",
            ),
            make_entry(
                "m-v1-10-new",
                "v1.10",
                1,
                ICXV_FORMAT,
                "2026-12-26T00:00:00Z",
            ),
        ],
    };
    manifest.validate().expect("valid ICXV manifest");

    let ordered_ids: Vec<&str> = manifest
        .models_by_version_desc()
        .into_iter()
        .map(|m| m.id.as_str())
        .collect();
    assert_eq!(
        ordered_ids,
        vec!["m-v2", "m-v1-10-new", "m-v1-10-old", "m-v1-2", "m-v1"]
    );
    assert_eq!(
        compare_models_by_version_desc(&manifest.models[4], &manifest.models[3]),
        std::cmp::Ordering::Less
    );

    let compat_ids: Vec<&str> = manifest
        .compatible_models_by_version_desc()
        .into_iter()
        .map(|m| m.id.as_str())
        .collect();
    assert_eq!(
        compat_ids,
        vec!["m-v1-10-new", "m-v1-10-old", "m-v1-2", "m-v1"]
    );
    assert!(matches!(
        manifest.find_model("m-v2").unwrap().compatibility(),
        CompatibilityStatus::IncompatibleAppTooOld {
            abi_version: 2,
            max_supported_abi: ICXV_MAX_ABI,
            ..
        }
    ));

    // Existing models/manifest.json (EXPV v5, version="v1", abi_version=5) remains 100% compatible
    let legacy_raw = include_str!("../../../models/manifest.json");
    let legacy: ModelManifest = serde_json::from_str(legacy_raw).expect("parse repo manifest.json");
    legacy
        .validate()
        .expect("repo manifest.json must stay valid");
    let entry = legacy.find_model("craft-rl-v1").expect("craft-rl-v1");
    assert_eq!(entry.format, CANONICAL_FORMAT);
    assert_eq!(entry.abi_version, APP_MAX_ABI);
    assert!(entry.compatibility().is_compatible());

    // HeadSpec smoke check for non-zero entries
    let hs = HeadSpec {
        entries: vec![HeadSpecEntry {
            head_kind: HeadKind::URaw,
            offset: 0,
            dim: 16,
            transform: HeadTransform::HLGaussUniform,
            flags: 1,
            range_min: 0.0,
            range_max: 1.0,
        }],
    };
    assert_eq!(hs.entries.len(), 1);
}

#[test]
fn icxv_v1_fp16_load_and_inference_latency_smoke() {
    let ckpt_fp16 = build_synthetic_checkpoint(
        555,
        WeightDtype::Fp16,
        BackboneId::PreLnSwiGlu,
        256,
        176,
        4,
        true,
        None,
        true,
        canonical_action_table_v1(),
    );
    let bytes = ckpt_fp16.to_bytes().expect("serialize H=256/4B FP16");

    // Measure pure FP16 matrix unpack latency (< 0.5 ms target)
    let raw_fp16_len = (ckpt_fp16.weights.stem.weight.len()
        + ckpt_fp16
            .weights
            .blocks
            .iter()
            .map(|b| match b {
                BlockParams::PreLnSwiGlu { gate_up, down, .. } => {
                    gate_up.weight.len() + down.weight.len()
                }
                BlockParams::PreLnSilu { fc1, fc2, .. } => fc1.weight.len() + fc2.weight.len(),
            })
            .sum::<usize>())
        * 2;
    let fp16_sample = vec![0x3C00u16.to_le_bytes(); raw_fp16_len / 2]
        .into_iter()
        .flatten()
        .collect::<Vec<u8>>();
    let mut fp32_dst = vec![0.0f32; raw_fp16_len / 2];
    let mut best_unpack_us = f64::INFINITY;
    for _ in 0..5 {
        let t0 = Instant::now();
        decode_f16_le_slice(&fp16_sample, &mut fp32_dst);
        let dt_us = t0.elapsed().as_secs_f64() * 1e6;
        if dt_us < best_unpack_us {
            best_unpack_us = dt_us;
        }
    }
    assert!(
        best_unpack_us < 500.0,
        "FP16 unpack took {best_unpack_us:.1}us (expected < 500us)"
    );

    // Measure full FP16 load + dual checksum + unpack latency (take best of 5 runs)
    let mut best_load_us = f64::INFINITY;
    let mut model_opt = None;
    for _ in 0..5 {
        let t0 = Instant::now();
        let m = IcxvModel::from_bytes(&bytes).expect("load FP16");
        let dt_us = t0.elapsed().as_secs_f64() * 1e6;
        if dt_us < best_load_us {
            best_load_us = dt_us;
        }
        model_opt = Some(m);
    }
    let model = model_opt.unwrap();

    let profile = CrafterProfile::default();
    let spec = damaged_waterway_component_preset(&profile);
    let state = ExpertState::initial(&spec);
    let legal = legal_action_mask(&state, &spec);
    let feat_ctx = StaticFeatureContextV1::from_spec(&spec, 0.5, false);
    let root_ctx = model.prepare_root(&spec, &spec.effective_utility_weights(), 0.5, false);

    // Measure feature encode
    let iters = 2000;
    let t_feat = Instant::now();
    let mut feat_sink = 0.0f32;
    let mut feats = [0.0f32; ICXV_FEATURE_DIM_V1];
    for _ in 0..iters {
        feats = feat_ctx.encode(CraftStateExtView::from_state(&state));
        feat_sink += feats[0];
    }
    let feat_ns = t_feat.elapsed().as_secs_f64() * 1e9 / iters as f64;

    // Measure single-sample infer
    let infer_iters = 200;
    let t_inf = Instant::now();
    let mut inf_sink = 0.0f32;
    for _ in 0..infer_iters {
        let out = model.infer(&root_ctx, &feats, &legal);
        inf_sink += out.u_mean;
    }
    let infer_us = t_inf.elapsed().as_secs_f64() * 1e6 / infer_iters as f64;

    // Measure batch4 infer
    let batch_iters = 100;
    let masks = [legal; 4];
    let t_b4 = Instant::now();
    for _ in 0..batch_iters {
        let outs = model.infer_batch4(&root_ctx, &[&feats, &feats, &feats, &feats], &masks);
        inf_sink += outs[0].u_mean;
    }
    let batch4_per_sample_us = t_b4.elapsed().as_secs_f64() * 1e6 / (batch_iters * 4) as f64;

    assert!(feat_sink.is_finite() && inf_sink.is_finite());
    eprintln!(
        "[ICXV v1 H=256/4B SwiGLU FP16] bytes={} fp16_unpack={:.1}us full_load={:.1}us feat={:.0}ns infer1={:.2}us batch4={:.2}us/sample",
        bytes.len(),
        best_unpack_us,
        best_load_us,
        feat_ns,
        infer_us,
        batch4_per_sample_us
    );
}
