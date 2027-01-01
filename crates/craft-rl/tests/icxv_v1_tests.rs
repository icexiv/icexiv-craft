use std::time::Instant;

use craft_rl::{
    APP_MAX_ABI, BackboneId, BlockParams, CANONICAL_FORMAT, CompatibilityStatus, CraftStateExtView,
    FEATURE_GROUP_FLAG_REQUIRED, FeatureGroupEntry, FilmParams, HeadKind, HeadSpec, HeadSpecEntry,
    HeadTransform, ICXV_ABI_VERSION_V1, ICXV_DEFAULT_FEATURE_MASK_HI, ICXV_DEFAULT_FEATURE_MASK_LO,
    ICXV_FEATURE_DIM_V1, ICXV_FLAG_HAS_FILM, ICXV_FLAG_HAS_HEAD_ACT, ICXV_FORMAT, ICXV_HEADER_SIZE,
    ICXV_MAX_ABI, ICXV_MAX_BLOCKS, ICXV_MAX_FILM_HIDDEN, ICXV_TRAILER_SIZE, IcxvCheckpoint,
    IcxvError, IcxvHeader, IcxvModel, IcxvWeights, LayerNormParams, LinearParams, ModelArch,
    ModelBenchmarks, ModelCapabilities, ModelEntry, ModelManifest, ModelUrls, ModelVersion, RawTlv,
    SIM_ACTION_COUNT, StaticFeatureContextV1, TLV_FLAG_REQUIRED, TLV_TAG_ACTION_TABLE,
    TLV_TAG_FEATURE_SCHEMA, TLV_TAG_FILM_SPEC, TLV_TAG_HEAD_SPEC, TLV_TAG_METADATA_JSON,
    WeightDtype, action_canonical_name, canonical_action_table_v1, canonical_feature_schema_v1,
    canonical_film_spec_v1, canonical_head_spec_v1, check_icxv_version_abi_gate,
    compare_models_by_version_desc, decode_f16_le_slice, decode_hl_gauss_uniform,
    encode_icxv_features_v1, encode_icxv_features_v1_from_spec, f16_to_f32, f32_to_f16, fnv1a_64,
    legal_action_mask, parse_model_release_tag, parse_model_version,
};
use craft_sim::{
    CraftCondition, CrafterProfile, ExpertAction, ExpertState, UtilityWeights,
    damaged_waterway_component_preset, handle_material_preset,
};
use sha2::{Digest, Sha256};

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
            BackboneId::HybridAfterstateNnue => {
                unreachable!("abi=1 test fixture does not use HybridAfterstateNnue")
            }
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

    // Case B: Older 35-action model evaluated against the 38-action client
    // (35 base + FinalAppraisal, TrainedEye, MaterialMiracle).
    let actions_35: Vec<String> = ExpertAction::ALL[..35]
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
    assert!(model_35.sim_to_model()[..35].iter().all(Option::is_some));
    assert!(model_35.sim_to_model()[35..38].iter().all(Option::is_none));

    let mut legal_38 = legal_35;
    legal_38[35] = true; // FinalAppraisal legal in 38-action view
    legal_38[37] = true; // MaterialMiracle legal in 38-action view

    let root_35 = model_35.prepare_root(&spec, &spec.effective_utility_weights(), 0.5, false);
    let out_35_direct = model_35.infer(&root_35, &feats, &legal_38);
    assert_eq!(out_35_direct.policy_log_probs[35], f32::NEG_INFINITY);
    assert_eq!(out_35_direct.policy_log_probs[37], f32::NEG_INFINITY);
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
fn m1_three_new_actions_end_to_end_in_features_v1_and_icxv_model() {
    use craft_rl::encode_icxv_features_v1_state;
    use craft_sim::{ExpertSim, MATERIAL_MIRACLE_DIST};

    // 1. Over-leveled non-expert recipe supporting TrainedEye + FinalAppraisal + MaterialMiracle
    let profile = CrafterProfile::default();
    let mut spec = handle_material_preset(&profile);
    spec.job_level = 100;
    spec.recipe_job_level = 80;
    spec.is_expert = false;
    spec.max_progress = 600;
    spec.max_quality = 10_000;
    spec.quality_tiers = [10_000; 3];
    spec.target_quality = None;
    spec.base_progress = 300;
    spec.base_quality = 400;
    spec.max_cp = 700;
    spec.material_miracle_charges = 3;

    let init_state = ExpertState::initial(&spec);
    assert!(ExpertSim::is_legal(
        &init_state,
        &spec,
        ExpertAction::FinalAppraisal
    ));
    assert!(ExpertSim::is_legal(
        &init_state,
        &spec,
        ExpertAction::TrainedEye
    ));
    assert!(ExpertSim::is_legal(
        &init_state,
        &spec,
        ExpertAction::MaterialMiracle
    ));

    // Direct 1-step state encoding reads real M1 fields without manual builder overrides
    let f_init = encode_icxv_features_v1_state(
        &spec,
        &init_state,
        spec.effective_quality_tiers(),
        spec.effective_utility_weights(),
        0.5,
        Some(20),
    );
    assert_eq!(f_init[38], 0.0, "FinalAppraisal inactive initially");
    assert_eq!(f_init[42], 0.0, "MaterialMiracle inactive initially");
    assert!(
        f_init[58] > 0.5,
        "MaterialMiracle 3 charges must be positive in Group 4"
    );
    assert_eq!(
        f_init[59], 1.0,
        "TrainedEye must be auto-detected legal in Group 4"
    );
    assert_eq!(
        f_init[105], 1.0,
        "TrainedEye guarantees q_ub_white >= goal_q in Group 10"
    );
    assert!(
        f_init[109] > 0.0 && f_init[114] > 0.0,
        "Group 11 1-step previews populated"
    );

    // 2. Cast FinalAppraisal -> Group 3 active, Group 9 guards 1-step finish!
    let mut near_finish = init_state;
    near_finish.step = 2;
    near_finish.progress = 400; // rem_p = 200 <= BasicSynthesis (360)
    let f_no_fa = encode_icxv_features_v1_state(
        &spec,
        &near_finish,
        spec.effective_quality_tiers(),
        spec.effective_utility_weights(),
        0.5,
        None,
    );
    assert_eq!(
        f_no_fa[101], 1.0,
        "without FinalAppraisal, 1-step finish is true"
    );

    let fa_out = ExpertSim::apply_step(
        &near_finish,
        &spec,
        ExpertAction::FinalAppraisal,
        true,
        CraftCondition::Normal,
    )
    .expect("FinalAppraisal legal");
    assert_eq!(fa_out.next_state.buffs.final_appraisal, 5);
    let f_with_fa = encode_icxv_features_v1_state(
        &spec,
        &fa_out.next_state,
        spec.effective_quality_tiers(),
        spec.effective_utility_weights(),
        0.5,
        None,
    );
    assert_eq!(f_with_fa[38], 1.0, "Group 3 FinalAppraisal flag active");
    // 1-step horizon + active FinalAppraisal: Lagrangian UB must also cap below prog_rem
    let f_with_fa_h1 = encode_icxv_features_v1_state(
        &spec,
        &fa_out.next_state,
        spec.effective_quality_tiers(),
        spec.effective_utility_weights(),
        0.5,
        Some(1),
    );
    assert_eq!(
        f_with_fa_h1[98], 0.0,
        "Group 9 can_finish_ub must be false when steps_rem==1 and FinalAppraisal is active"
    );
    assert_eq!(
        f_with_fa_h1[101], 0.0,
        "Group 9 can_1step_finish must be false when FinalAppraisal is active"
    );
    assert!(f_with_fa[39] > 0.5, "Group 3 FinalAppraisal log turns > 0");
    assert_eq!(
        f_with_fa[101], 0.0,
        "Group 9 must guard 1-step finish while FinalAppraisal is active"
    );

    // 3. Cast MaterialMiracle -> Group 3 left=45/45=1.0, Group 4 charges decreased, Group 6 exact 6-orb distribution!
    let mm_out = ExpertSim::apply_step(
        &init_state,
        &spec,
        ExpertAction::MaterialMiracle,
        true,
        CraftCondition::Malleable,
    )
    .expect("MaterialMiracle legal");
    assert_eq!(mm_out.next_state.material_miracle_left, 45);
    assert_eq!(mm_out.next_state.material_miracle_charges, 2);
    let f_mm = encode_icxv_features_v1_state(
        &spec,
        &mm_out.next_state,
        spec.effective_quality_tiers(),
        spec.effective_utility_weights(),
        0.5,
        None,
    );
    assert_eq!(f_mm[42], 1.0, "Group 3 MaterialMiracle active");
    assert!(
        (f_mm[43] - 1.0).abs() < 1e-6,
        "Group 3 MaterialMiracle 45/45"
    );
    assert!(
        f_mm[58] > 0.0 && f_mm[58] < f_init[58],
        "Group 4 MaterialMiracle charges log must decrease from 3 to 2"
    );
    // Group 6 [70..80) must exactly match MATERIAL_MIRACLE_DIST (Normal=0, 6 special orbs sum to 1.0)
    assert_eq!(
        f_mm[70 + craft_rl::condition_index(CraftCondition::Normal)],
        0.0
    );
    for &(cond, expected_p) in &MATERIAL_MIRACLE_DIST {
        let got = f_mm[70 + craft_rl::condition_index(cond)];
        assert!(
            (got - expected_p).abs() < 1e-5,
            "Group 6 MM prob mismatch for {:?}: got {} expected {}",
            cond,
            got,
            expected_p
        );
    }
    // Under Malleable condition from MM, Group 11 BasicSynthesis progress preview strictly increases
    assert!(
        f_mm[109] > f_init[109],
        "Group 11 BasicSynthesis preview must reflect Malleable 1.5x gain"
    );

    // 4. IcxvModel::infer & infer_batch4 cover all 38 actions (0..38) including FA(35), TE(36), MM(37)
    let ckpt = build_synthetic_checkpoint(
        909,
        WeightDtype::Fp16,
        BackboneId::PreLnSilu,
        128,
        128,
        2,
        true,
        None,
        true,
        canonical_action_table_v1(),
    );
    assert_eq!(ckpt.action_table.len(), 38);
    let model = IcxvModel::from_checkpoint(ckpt);
    assert_eq!(model.sim_to_model().len(), 38);
    assert!(model.sim_to_model().iter().all(Option::is_some));

    let root_ctx = model.prepare_root_from_features(&f_init);
    let states = [
        init_state,
        near_finish,
        fa_out.next_state,
        mm_out.next_state,
    ];
    let feats = [f_init, f_no_fa, f_with_fa, f_mm];
    let masks: [[bool; SIM_ACTION_COUNT]; 4] =
        std::array::from_fn(|i| legal_action_mask(&states[i], &spec));
    assert!(masks[0][35] && masks[0][36] && masks[0][37]);
    assert!(
        !masks[3][37],
        "MaterialMiracle cannot be re-cast while active"
    );

    let batch_out = model.infer_batch4(
        &root_ctx,
        &[&feats[0], &feats[1], &feats[2], &feats[3]],
        &masks,
    );
    for b in 0..4 {
        let single = model.infer(&root_ctx, &feats[b], &masks[b]);
        for (a, &is_legal) in masks[b].iter().enumerate() {
            if is_legal {
                assert!(single.policy_log_probs[a].is_finite());
                assert!(
                    (single.policy_log_probs[a] - batch_out[b].policy_log_probs[a]).abs() < 1e-5
                );
            } else {
                assert_eq!(single.policy_log_probs[a], f32::NEG_INFINITY);
                assert_eq!(batch_out[b].policy_log_probs[a], f32::NEG_INFINITY);
            }
        }
        assert!(single.policy_log_probs[35].is_finite());
        if b == 0 {
            assert!(single.policy_log_probs[36].is_finite());
            assert!(single.policy_log_probs[37].is_finite());
        }
        assert!((single.u_mean - batch_out[b].u_mean).abs() < 1e-5);
        assert!((single.steps_mean - batch_out[b].steps_mean).abs() < 1e-4);
    }
}

#[test]
fn root_folded_film_matches_unfolded_film_within_5e6() {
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

    // Tolerance 5e-6 accounts for FMA contraction ordering differences between fused Pre-LN SIMD
    // kernels and unfolded reference across SSE2 / AVX2+FMA (x86-64-v3) / AVX-512 targets.
    const TOL: f32 = 5e-6;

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
                    diff < TOL,
                    "policy_log_probs[{i}] diff {diff} >= {TOL} (backbone={backbone:?}, mask={apply_mask:?})"
                );
            } else {
                assert_eq!(folded.policy_log_probs[i], f32::NEG_INFINITY);
            }
        }
        assert!((folded.u_mean - unfolded.u_mean).abs() < TOL);
        assert!((folded.u_std.unwrap() - unfolded.u_std.unwrap()).abs() < TOL);
        // steps_mean has scale 160.0 -> normalized relative error strictly < 5e-6
        assert!(
            ((folded.steps_mean - unfolded.steps_mean) / 160.0).abs() < TOL,
            "steps_mean diff {} (norm {})",
            (folded.steps_mean - unfolded.steps_mean).abs(),
            ((folded.steps_mean - unfolded.steps_mean) / 160.0).abs()
        );
        assert!((folded.p_comp - unfolded.p_comp).abs() < TOL);
        assert!((folded.p_full - unfolded.p_full).abs() < TOL);
        assert!((folded.q_ratio.unwrap() - unfolded.q_ratio.unwrap()).abs() < TOL);
        let ft = folded.p_tiers.unwrap();
        let ut = unfolded.p_tiers.unwrap();
        for k in 0..3 {
            assert!((ft[k] - ut[k]).abs() < TOL);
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
    // Parsing tiered vX / vX-MMDD / vX.Y / vX.Y-MMDD (omitting .0)
    let v1 = parse_model_version("v1").unwrap();
    let v1_1228 = parse_model_version("v1-1228").unwrap();
    let v1_1230 = parse_model_version("v1-1230").unwrap();
    let v1_1 = parse_model_version("v1.1").unwrap();
    let v1_1_0115 = parse_model_version("v1.1-0115").unwrap();
    let v1_2 = parse_model_version("v1.2").unwrap();
    let v1_10 = parse_model_version("v1.10").unwrap();
    let v2 = parse_model_version("v2").unwrap();

    assert_eq!(v1, ModelVersion::new(1, 0));
    assert_eq!(v1_1228, ModelVersion::with_date(1, 0, 12, 28));
    assert_eq!(v1_1230, ModelVersion::with_date(1, 0, 12, 30));
    assert_eq!(v1_1, ModelVersion::new(1, 1));
    assert_eq!(v1_1_0115, ModelVersion::with_date(1, 1, 1, 15));
    assert_eq!(v1_2, ModelVersion::new(1, 2));
    assert_eq!(v1_10, ModelVersion::new(1, 10));
    assert_eq!(v2, ModelVersion::new(2, 0));
    assert_eq!(v1.to_string(), "v1");
    assert_eq!(v1_1230.to_string(), "v1-1230");
    assert_eq!(v1_1_0115.to_string(), "v1.1-0115");
    assert_eq!(v1_2.to_string(), "v1.2");
    assert_eq!(v1.release_tag(), "model-v1");
    assert_eq!(v1_1230.release_tag(), "model-v1-1230");
    assert_eq!(v1_10.release_tag(), "model-v1.10");

    // Exact total ordering: v1 < v1-1228 < v1-1230 < v1.1 < v1.1-0115 < v1.2 < v1.10 < v2
    assert!(v1 < v1_1228);
    assert!(v1_1228 < v1_1230);
    assert!(v1_1230 < v1_1);
    assert!(v1_1 < v1_1_0115);
    assert!(v1_1_0115 < v1_2);
    assert!(v1_2 < v1_10);
    assert!(v1_10 < v2);

    // Release tag parsing
    assert_eq!(parse_model_release_tag("model-v1").unwrap(), v1);
    assert_eq!(parse_model_release_tag("model-v1-1230").unwrap(), v1_1230);
    assert_eq!(
        parse_model_release_tag("model-v1.1-0115").unwrap(),
        v1_1_0115
    );
    assert_eq!(parse_model_release_tag("model-v1.10").unwrap(), v1_10);
    assert_eq!(parse_model_release_tag("model-v2").unwrap(), v2);

    // Strictly reject .0, leading zeros, 3-segment, and invalid calendar dates
    for bad in [
        "v0",
        "v1.0",
        "v1.0-1230",
        "v2.0",
        "v01",
        "v1.02",
        "v1.2.3",
        "v1-0230",
        "v1-1301",
        "v1-0431",
        "1.2",
        "model-v1",
    ] {
        assert!(
            parse_model_version(bad).is_err(),
            "expected {bad:?} to be rejected"
        );
    }
    assert!(parse_model_release_tag("model-v1.0").is_err());
    assert!(parse_model_release_tag("model-v1-0230").is_err());

    // Strict X == abi_version <= max_abi gating
    assert!(check_icxv_version_abi_gate("v1", 1, ICXV_MAX_ABI).is_ok());
    assert!(check_icxv_version_abi_gate("v1-1230", 1, ICXV_MAX_ABI).is_ok());
    assert!(check_icxv_version_abi_gate("v1.1-0115", 1, ICXV_MAX_ABI).is_ok());
    assert!(check_icxv_version_abi_gate("v1.10", 1, ICXV_MAX_ABI).is_ok());
    assert!(check_icxv_version_abi_gate("v1", 2, 2).is_err()); // major != abi_version
    assert!(check_icxv_version_abi_gate("v2", 2, 1).is_err()); // v0.1.x client gate
    assert!(check_icxv_version_abi_gate("v2", 2, ICXV_MAX_ABI).is_ok());
    assert!(check_icxv_version_abi_gate("v3", 3, ICXV_MAX_ABI).is_err()); // abi_version > ICXV_MAX_ABI

    // Manifest validation, sorting by version + released_at tie-break, and per-entry forward compatibility
    let make_entry = |id: &str, ver: &str, abi: u32, fmt: &str, released_at: &str| ModelEntry {
        id: id.to_string(),
        version: ver.to_string(),
        display_name: id.to_string(),
        summary: None,
        notes_url: None,
        released_at: released_at.to_string(),
        abi_version: abi,
        format: fmt.to_string(),
        arch: ModelArch {
            feature_dim: 128,
            hidden_dim: 192,
            num_res_blocks: 3,
            action_dim: 38,
            value_heads: 8,
            param_count: 257_518,
        },
        capabilities: ModelCapabilities::default(),
        sha256: "a".repeat(64),
        fnv1a_64: None,
        size_bytes: 522_032,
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
        generated_at: "2026-12-28T00:00:00Z".to_string(),
        base_mirrors: Default::default(),
        default_model_id: "m-v3-future-fmt".to_string(),
        models: vec![
            make_entry("m-v1", "v1", 1, ICXV_FORMAT, "2026-12-20T00:00:00Z"),
            make_entry(
                "m-v1-1230",
                "v1-1230",
                1,
                ICXV_FORMAT,
                "2026-12-30T00:00:00Z",
            ),
            make_entry("m-v1-2", "v1.2", 1, ICXV_FORMAT, "2026-12-22T00:00:00Z"),
            make_entry("m-v2", "v2", 2, ICXV_FORMAT, "2027-01-01T00:00:00Z"),
            make_entry(
                "m-v3-future-fmt",
                "v3",
                3,
                "future_fmt",
                "2028-01-01T00:00:00Z",
            ),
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
    manifest
        .validate()
        .expect("mixed ICXV + future ABI + unknown format manifest must pass validation");

    let ordered_ids: Vec<&str> = manifest
        .models_by_version_desc()
        .into_iter()
        .map(|m| m.id.as_str())
        .collect();
    assert_eq!(
        ordered_ids,
        vec![
            "m-v3-future-fmt",
            "m-v2",
            "m-v1-10-new",
            "m-v1-10-old",
            "m-v1-2",
            "m-v1-1230",
            "m-v1",
        ]
    );

    let compat_ids: Vec<&str> = manifest
        .compatible_models_by_version_desc()
        .into_iter()
        .map(|m| m.id.as_str())
        .collect();
    assert_eq!(
        compat_ids,
        vec![
            "m-v2",
            "m-v1-10-new",
            "m-v1-10-old",
            "m-v1-2",
            "m-v1-1230",
            "m-v1"
        ]
    );
    assert_eq!(manifest.default_compatible_model().unwrap().id, "m-v2");
    assert!(
        manifest
            .find_model("m-v2")
            .unwrap()
            .compatibility()
            .is_compatible()
    );
    assert!(matches!(
        manifest
            .find_model("m-v2")
            .unwrap()
            .compatibility_against(1),
        CompatibilityStatus::IncompatibleAppTooOld {
            abi_version: 2,
            max_supported_abi: 1,
            ..
        }
    ));
    assert!(matches!(
        manifest
            .find_model("m-v3-future-fmt")
            .unwrap()
            .compatibility(),
        CompatibilityStatus::IncompatibleAppTooOld {
            abi_version: 3,
            max_supported_abi: ICXV_MAX_ABI,
            ..
        }
    ));

    // Committed models/manifest.json (ICXV abi=1 Model A) is valid and compatible
    let repo_raw = include_str!("../../../models/manifest.json");
    let repo_man: ModelManifest = serde_json::from_str(repo_raw).expect("parse repo manifest.json");
    repo_man
        .validate()
        .expect("repo manifest.json must stay valid");
    let entry = repo_man.find_model("craft-rl-v1").expect("craft-rl-v1");
    assert_eq!(entry.format, CANONICAL_FORMAT);
    assert_eq!(entry.abi_version, 1);
    assert!(entry.abi_version <= APP_MAX_ABI);
    assert_eq!(entry.filename, "craft-rl-v1.icxv");
    assert_eq!(entry.arch.value_heads, 8);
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
    assert!(fp32_dst.iter().all(|&v| v == 1.0));
    assert!(best_unpack_us.is_finite() && best_unpack_us > 0.0);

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

fn resign_icxv(buf: &mut [u8]) {
    let end = buf.len() - ICXV_TRAILER_SIZE;
    let fnv = fnv1a_64(&buf[..end]);
    let sha: [u8; 32] = Sha256::digest(&buf[..end]).into();
    buf[end..end + 8].copy_from_slice(&fnv.to_le_bytes());
    buf[end + 8..end + 40].copy_from_slice(&sha);
}

#[test]
fn p1_1_num_blocks_32_rejected_and_max_blocks_is_31() {
    assert_eq!(ICXV_MAX_BLOCKS, 31);
    let ckpt = build_synthetic_checkpoint(
        11,
        WeightDtype::Fp32,
        BackboneId::PreLnSilu,
        32,
        32,
        2,
        true,
        None,
        true,
        canonical_action_table_v1(),
    );
    let mut bytes = ckpt.to_bytes().expect("serialize");
    // Overwrite num_blocks at header offset [22..24] with 32
    bytes[22..24].copy_from_slice(&32u16.to_le_bytes());
    resign_icxv(&mut bytes);
    assert!(matches!(
        IcxvHeader::from_bytes(&bytes),
        Err(IcxvError::InvalidHeader(_))
    ));
    assert!(matches!(
        IcxvCheckpoint::from_bytes(&bytes),
        Err(IcxvError::InvalidHeader(_))
    ));
}

#[test]
fn p1_2_malformed_tlv_padding_gap_duplicate_tag_and_overflow_guards() {
    let ckpt = build_synthetic_checkpoint(
        22,
        WeightDtype::Fp32,
        BackboneId::PreLnSwiGlu,
        32,
        32,
        2,
        true,
        None,
        true,
        canonical_action_table_v1(),
    );
    let base_bytes = ckpt.to_bytes().expect("serialize");
    let tensor_off = u64::from_le_bytes(base_bytes[48..56].try_into().unwrap()) as usize;

    // 1. Non-zero byte in 4-byte TLV padding after FILM_SPEC (22B payload -> 2B pad)
    {
        let mut p = ICXV_HEADER_SIZE;
        let mut film_pad_pos = None;
        for _ in 0..u16::from_le_bytes([base_bytes[8], base_bytes[9]]) {
            let tag = u16::from_le_bytes([base_bytes[p], base_bytes[p + 1]]);
            let len = u32::from_le_bytes([
                base_bytes[p + 4],
                base_bytes[p + 5],
                base_bytes[p + 6],
                base_bytes[p + 7],
            ]) as usize;
            p += 8;
            let padded = len.next_multiple_of(4);
            if tag == TLV_TAG_FILM_SPEC {
                assert!(padded > len);
                film_pad_pos = Some(p + len);
            }
            p += padded;
        }
        let mut bad = base_bytes.clone();
        bad[film_pad_pos.expect("FILM_SPEC pad")] = 0xFF;
        resign_icxv(&mut bad);
        assert!(matches!(
            IcxvCheckpoint::from_bytes(&bad),
            Err(IcxvError::MalformedTlv {
                tag: TLV_TAG_FILM_SPEC,
                ..
            })
        ));
    }

    // 2. Unparsed 16-byte zero hole inserted between TLV stream end and tensor_offset
    {
        let mut bad = Vec::with_capacity(base_bytes.len() + 16);
        bad.extend_from_slice(&base_bytes[..tensor_off]);
        bad.extend_from_slice(&[0u8; 16]);
        bad.extend_from_slice(&base_bytes[tensor_off..]);
        let new_off = (tensor_off + 16) as u64;
        bad[48..56].copy_from_slice(&new_off.to_le_bytes());
        resign_icxv(&mut bad);
        assert!(matches!(
            IcxvCheckpoint::from_bytes(&bad),
            Err(IcxvError::MalformedTlv { tag: 0, .. })
        ));
    }

    // 3. Non-zero byte in 16-byte alignment tail padding before tensor_offset
    {
        // Append an optional TLV whose end lands 4B after a 16B boundary -> guaranteed 12B tail pad
        let with_tail_pad = ckpt
            .to_bytes_with_extra_tlvs(&[RawTlv {
                tag: 0x00E0,
                flags: 0,
                payload: vec![1, 2, 3, 4],
            }])
            .expect("serialize with tail pad");
        let off = u64::from_le_bytes(with_tail_pad[48..56].try_into().unwrap()) as usize;
        let mut p = ICXV_HEADER_SIZE;
        for _ in 0..u16::from_le_bytes([with_tail_pad[8], with_tail_pad[9]]) {
            let len = u32::from_le_bytes([
                with_tail_pad[p + 4],
                with_tail_pad[p + 5],
                with_tail_pad[p + 6],
                with_tail_pad[p + 7],
            ]) as usize;
            p += 8 + len.next_multiple_of(4);
        }
        // Only run non-zero check if there is at least 1 byte of 16B tail padding; if aligned, add 4B TLV
        let (mut bad, pad_byte_idx) = if p < off {
            (with_tail_pad, off - 1)
        } else {
            let b2 = ckpt
                .to_bytes_with_extra_tlvs(&[RawTlv {
                    tag: 0x00E0,
                    flags: 0,
                    payload: vec![1, 2, 3, 4, 5, 6, 7, 8],
                }])
                .expect("serialize with guaranteed tail pad");
            let off2 = u64::from_le_bytes(b2[48..56].try_into().unwrap()) as usize;
            (b2, off2 - 1)
        };
        bad[pad_byte_idx] = 0x5A;
        resign_icxv(&mut bad);
        assert!(matches!(
            IcxvCheckpoint::from_bytes(&bad),
            Err(IcxvError::MalformedTlv { tag: 0, .. })
        ));
    }

    // 4. Duplicate known TLV tags rejected
    for dup_tag in [TLV_TAG_METADATA_JSON, TLV_TAG_ACTION_TABLE] {
        let payload = if dup_tag == TLV_TAG_METADATA_JSON {
            b"{}".to_vec()
        } else {
            canonical_action_table_v1().join(",").into_bytes()
        };
        let bad = ckpt
            .to_bytes_with_extra_tlvs(&[RawTlv {
                tag: dup_tag,
                flags: 0,
                payload,
            }])
            .expect("serialize with duplicate tag");
        assert!(matches!(
            IcxvCheckpoint::from_bytes(&bad),
            Err(IcxvError::MalformedTlv { tag, .. }) if tag == dup_tag
        ));
    }

    // 5. film_hidden > ICXV_MAX_FILM_HIDDEN rejected
    {
        let mut bad = base_bytes.clone();
        let mut p = ICXV_HEADER_SIZE;
        for _ in 0..u16::from_le_bytes([bad[8], bad[9]]) {
            let tag = u16::from_le_bytes([bad[p], bad[p + 1]]);
            let len = u32::from_le_bytes([bad[p + 4], bad[p + 5], bad[p + 6], bad[p + 7]]) as usize;
            p += 8;
            if tag == TLV_TAG_FILM_SPEC {
                // film_hidden is at payload offset [2..4]
                let too_big = (ICXV_MAX_FILM_HIDDEN as u16) + 1;
                bad[p + 2..p + 4].copy_from_slice(&too_big.to_le_bytes());
                break;
            }
            p += len.next_multiple_of(4);
        }
        resign_icxv(&mut bad);
        assert!(matches!(
            IcxvCheckpoint::from_bytes(&bad),
            Err(IcxvError::MalformedTlv {
                tag: TLV_TAG_FILM_SPEC,
                ..
            })
        ));
    }

    // 6. Malicious TLV len = u32::MAX must return Err cleanly (zero panic)
    {
        let mut bad = base_bytes.clone();
        bad[ICXV_HEADER_SIZE + 4..ICXV_HEADER_SIZE + 8].copy_from_slice(&u32::MAX.to_le_bytes());
        resign_icxv(&mut bad);
        assert!(matches!(
            IcxvCheckpoint::from_bytes(&bad),
            Err(IcxvError::MalformedTlv { .. })
        ));
    }
}

#[test]
fn p1_3_feature_schema_mask_and_unknown_required_vs_optional_groups() {
    // 1. Mismatch between FEATURE_SCHEMA groups and header feature_mask_lo rejected
    {
        let mut ckpt = build_synthetic_checkpoint(
            33,
            WeightDtype::Fp32,
            BackboneId::PreLnSilu,
            32,
            32,
            1,
            false,
            None,
            true,
            canonical_action_table_v1(),
        );
        let mut bytes = ckpt.to_bytes().expect("serialize");
        bytes[32..40].copy_from_slice(&0x0FFEu64.to_le_bytes()); // missing bit 0
        resign_icxv(&mut bytes);
        assert!(matches!(
            IcxvCheckpoint::from_bytes(&bytes),
            Err(IcxvError::MalformedTlv {
                tag: TLV_TAG_FEATURE_SCHEMA,
                ..
            })
        ));

        // Overlapping groups rejected on encode
        ckpt.feature_schema.entries[1].offset = 0;
        assert!(matches!(
            ckpt.to_bytes(),
            Err(IcxvError::MalformedTlv {
                tag: TLV_TAG_FEATURE_SCHEMA,
                ..
            })
        ));
    }

    // Helper to build a 144-dim checkpoint with an extra group_id=13 (offset=128, dim=16)
    let build_144d_ckpt = |extra_flags: u16| -> IcxvCheckpoint {
        let mut ckpt = build_synthetic_checkpoint(
            44,
            WeightDtype::Fp32,
            BackboneId::PreLnSwiGlu,
            32,
            32,
            1,
            true,
            None,
            true,
            canonical_action_table_v1(),
        );
        ckpt.header.feature_dim = 144;
        ckpt.header.feature_mask_lo = 0x1FFF; // groups 1..=13
        ckpt.feature_schema.entries.push(FeatureGroupEntry {
            group_id: 13,
            offset: 128,
            dim: 16,
            flags: extra_flags,
        });
        let mut rng = SplitMix64(440);
        ckpt.weights.stem = rand_linear(&mut rng, 32, 144, 0.1);
        ckpt
    };

    // 2. Unknown REQUIRED group_id=13 -> IcxvModel::from_bytes / try_from_checkpoint rejects cleanly
    let ckpt_req13 = build_144d_ckpt(FEATURE_GROUP_FLAG_REQUIRED);
    let bytes_req13 = ckpt_req13.to_bytes().expect("raw container serializes");
    assert!(IcxvCheckpoint::from_bytes(&bytes_req13).is_ok());
    assert!(matches!(
        IcxvModel::from_bytes(&bytes_req13),
        Err(IcxvError::MalformedTlv {
            tag: TLV_TAG_FEATURE_SCHEMA,
            ..
        })
    ));

    // 3. Unknown OPTIONAL group_id=13 -> IcxvModel loads AND infers with 128d input without panicking
    let ckpt_opt13 = build_144d_ckpt(0);
    let bytes_opt13 = ckpt_opt13.to_bytes().expect("serialize opt13");
    let model_opt13 = IcxvModel::from_bytes(&bytes_opt13).expect("optional group 13 allowed");
    let profile = CrafterProfile::default();
    let spec = damaged_waterway_component_preset(&profile);
    let state = ExpertState::initial(&spec);
    let feats_128 =
        encode_icxv_features_v1_from_spec(CraftStateExtView::from_state(&state), &spec, 0.5);
    let legal = legal_action_mask(&state, &spec);
    let root = model_opt13.prepare_root(&spec, &spec.effective_utility_weights(), 0.5, false);
    let out1 = model_opt13.infer(&root, &feats_128, &legal);
    let out4 = model_opt13.infer_batch4(
        &root,
        &[&feats_128, &feats_128, &feats_128, &feats_128],
        &[legal; 4],
    );
    assert!(out1.u_mean.is_finite());
    assert!((out1.u_mean - out4[0].u_mean).abs() < 1e-5);
}

#[test]
fn p1_4_icxv_default_capabilities_and_manifest_fallback_ordering() {
    let make_icxv_entry = |id: &str, ver: &str, abi: u32, released_at: &str| ModelEntry {
        id: id.to_string(),
        version: ver.to_string(),
        display_name: id.to_string(),
        summary: None,
        notes_url: None,
        released_at: released_at.to_string(),
        abi_version: abi,
        format: ICXV_FORMAT.to_string(),
        arch: ModelArch {
            feature_dim: 128,
            hidden_dim: 256,
            num_res_blocks: 4,
            action_dim: 38,
            value_heads: 38,
            param_count: 750_000,
        },
        capabilities: ModelCapabilities::default(), // omitted capabilities!
        sha256: "b".repeat(64),
        fnv1a_64: None,
        size_bytes: 1_500_000,
        filename: format!("{id}.icxv"),
        urls: ModelUrls {
            cn_cdn: None,
            github_release: None,
        },
        benchmarks: ModelBenchmarks::default(),
        min_app_version: "0.2.0".to_string(),
        deprecated: false,
    };

    // 1. Omitted capabilities on ICXV v1 must NOT degrade to EXPV v1
    let icxv_v1 = make_icxv_entry("m-v1-10", "v1.10", 1, "2026-12-26T00:00:00Z");
    let caps = icxv_v1.effective_capabilities();
    assert_eq!(caps, ModelCapabilities::from_icxv_abi_version(1));
    assert!(caps.supports_unified_utility());
    assert!(caps.supports_splendorous_175());
    assert!(caps.supports_cosmic_steady_hand());
    assert!(caps.supports_step_penalty_slider());
    assert!(caps.supports_expected_steps());
    assert!(caps.supports_auto_speed_mode());

    // 2. default_compatible_model on ICXV manifest picks highest (X, Y) even if an older minor has newer released_at
    let manifest = ModelManifest {
        schema_version: 1,
        generated_at: "2027-01-15T00:00:00Z".to_string(),
        base_mirrors: Default::default(),
        default_model_id: "m-v3-future".to_string(), // incompatible (abi_version=3 > ICXV_MAX_ABI)
        models: vec![
            make_icxv_entry("m-v1-2-newer-ts", "v1.2", 1, "2027-01-10T00:00:00Z"),
            make_icxv_entry("m-v1-10-older-ts", "v1.10", 1, "2026-12-26T00:00:00Z"),
            make_icxv_entry("m-v3-future", "v3", 3, "2027-02-01T00:00:00Z"),
        ],
    };
    manifest.validate().expect("valid ICXV manifest");
    let chosen = manifest
        .default_compatible_model()
        .expect("must pick compatible ICXV model");
    assert_eq!(chosen.id, "m-v1-10-older-ts");

    // 3. Invalid legacy `-` suffixes (non-MMDD like `v1-foo` or `v1-1399`) sort after valid versions
    let valid_v1 = make_icxv_entry("a-valid", "v1", 1, "2026-12-20T00:00:00Z");
    let mut bad_suffix = make_icxv_entry("b-bad", "v1-foo", 1, "2027-05-01T00:00:00Z");
    assert_eq!(
        compare_models_by_version_desc(&valid_v1, &bad_suffix),
        std::cmp::Ordering::Less
    );
    bad_suffix.version = "v1-1399".to_string();
    assert_eq!(
        compare_models_by_version_desc(&valid_v1, &bad_suffix),
        std::cmp::Ordering::Less
    );
}

#[test]
fn p2_action_table_head_spec_features_and_hl_gauss_edge_cases() {
    // P2-1: ACTION_TABLE rejects whitespace, NUL, and empty entries on encode & decode
    {
        let mut ckpt = build_synthetic_checkpoint(
            55,
            WeightDtype::Fp32,
            BackboneId::PreLnSilu,
            32,
            32,
            1,
            false,
            None,
            true,
            canonical_action_table_v1(),
        );
        ckpt.action_table[0] = " MuscleMemory".to_string();
        assert!(matches!(
            ckpt.to_bytes(),
            Err(IcxvError::MalformedTlv {
                tag: TLV_TAG_ACTION_TABLE,
                ..
            })
        ));
        ckpt.action_table[0] = "MuscleMemory\0".to_string();
        assert!(matches!(
            ckpt.to_bytes(),
            Err(IcxvError::MalformedTlv {
                tag: TLV_TAG_ACTION_TABLE,
                ..
            })
        ));

        // Decode rejection when whitespace is injected directly in wire bytes
        let mut ok_ckpt = build_synthetic_checkpoint(
            56,
            WeightDtype::Fp32,
            BackboneId::PreLnSilu,
            32,
            32,
            1,
            false,
            None,
            true,
            canonical_action_table_v1(),
        );
        ok_ckpt.action_table[0] = "MuscleMemory".to_string();
        let mut wire = ok_ckpt.to_bytes().expect("serialize");
        // Replace first char 'M' of ACTION_TABLE payload at offset 64+8 with space ' '
        wire[ICXV_HEADER_SIZE + 8] = b' ';
        resign_icxv(&mut wire);
        assert!(matches!(
            IcxvCheckpoint::from_bytes(&wire),
            Err(IcxvError::MalformedTlv {
                tag: TLV_TAG_ACTION_TABLE,
                ..
            })
        ));
    }

    // P2-2: HEAD_SPEC tolerates unknown OPTIONAL head with unknown transform,
    // while rejecting duplicate head_kind, overlapping ranges, and Sigmoid dim != 1
    {
        let mut ckpt = build_synthetic_checkpoint(
            57,
            WeightDtype::Fp32,
            BackboneId::PreLnSilu,
            32,
            32,
            1,
            false,
            None,
            true,
            canonical_action_table_v1(),
        );
        ckpt.header.num_value_logits = 40;
        let mut rng = SplitMix64(570);
        ckpt.weights.value = rand_linear(&mut rng, 40, 32, 0.1);
        ckpt.head_spec.entries.push(HeadSpecEntry {
            head_kind: HeadKind::Unknown(99),
            offset: 38,
            dim: 2,
            transform: HeadTransform::Unknown(77),
            flags: 0, // OPTIONAL
            range_min: 0.0,
            range_max: 1.0,
        });
        let bytes = ckpt
            .to_bytes()
            .expect("optional unknown head+transform must serialize");
        let parsed = IcxvCheckpoint::from_bytes(&bytes)
            .expect("optional unknown head+transform must deserialize");
        assert_eq!(parsed.head_spec.entries.len(), 9);
        assert!(IcxvModel::try_from_checkpoint(parsed).is_ok());

        // Reject Sigmoid with dim != 1
        let mut bad_dim = ckpt.clone();
        bad_dim.head_spec.entries[2].dim = 2; // PComp Sigmoid at offset 32 -> overlaps 33 & dim != 1
        assert!(matches!(
            bad_dim.to_bytes(),
            Err(IcxvError::MalformedTlv {
                tag: TLV_TAG_HEAD_SPEC,
                ..
            })
        ));

        // Reject duplicate head_kind
        let mut bad_dup = ckpt.clone();
        bad_dup.head_spec.entries[8] = HeadSpecEntry {
            head_kind: HeadKind::PComp,
            offset: 38,
            dim: 1,
            transform: HeadTransform::Sigmoid,
            flags: 0,
            range_min: 0.0,
            range_max: 1.0,
        };
        assert!(matches!(
            bad_dup.to_bytes(),
            Err(IcxvError::MalformedTlv {
                tag: TLV_TAG_HEAD_SPEC,
                ..
            })
        ));
    }

    // P2-3, P2-4, P2-5: Lv5 non-zero vcp_slack, step-1 MuscleMemory 1-step finish, NaN/Inf weights sanitized
    {
        let low_prof = CrafterProfile {
            level: 5,
            cp: 200,
            ..CrafterProfile::default()
        };
        let mut low_spec = handle_material_preset(&low_prof);
        low_spec.job_level = 5;
        low_spec.max_cp = 200;
        low_spec.max_durability = 60;
        low_spec.max_progress = 200;
        low_spec.max_quality = 500;
        low_spec.base_progress = 50;
        low_spec.base_quality = 80;
        let low_state = ExpertState::initial(&low_spec);

        // P2-5: NaN / Inf utility weights must produce 100% finite features
        let nan_weights = UtilityWeights {
            w_hq: f32::NAN,
            w_tiers: [f32::INFINITY, -0.5, f32::NEG_INFINITY],
        };
        let f_low = encode_icxv_features_v1(
            CraftStateExtView::from_state(&low_state),
            &low_spec,
            [200, 350, 500],
            nan_weights,
            0.5,
        );
        assert!(f_low.iter().all(|x| x.is_finite()));
        assert!(
            f_low[102] > 0.0,
            "Lv5 with full CP & durability must have positive vcp_slack (f[102]={})",
            f_low[102]
        );
        assert!(
            f_low[104] > 0.0,
            "Lv5 with full CP & durability must have positive q_gain_ub (f[104]={})",
            f_low[104]
        );

        // P2-4: Step-1 MuscleMemory (300% progress) triggers can_1step_finish at Lv60 (no Groundwork)
        let mut mm_spec = low_spec.clone();
        mm_spec.job_level = 60; // MuscleMemory unlocked (Lv54), Groundwork not yet (Lv72)
        mm_spec.base_progress = 100;
        mm_spec.max_progress = 280; // BasicSynthesis=120, MuscleMemory=300 >= 280!
        let mm_state = ExpertState::initial(&mm_spec);
        let f_mm = encode_icxv_features_v1_from_spec(
            CraftStateExtView::from_state(&mm_state),
            &mm_spec,
            0.5,
        );
        assert_eq!(
            f_mm[101], 1.0,
            "step-1 MuscleMemory must trigger can_1step_finish"
        );
    }

    // P2-6: HL-Gauss f64 two-pass variance accuracy on narrow [0, 160] distribution & endpoint clamping
    {
        let mut narrow = [-100.0f32; 16];
        narrow[14] = 0.0;
        narrow[15] = 0.0; // equal weight on last two bins: c14 = 160*14/15, c15 = 160
        let (mean, std) = decode_hl_gauss_uniform(&narrow, 0.0, 160.0);
        let c14 = 160.0f64 * 14.0 / 15.0;
        let c15 = 160.0f64;
        let exp_mean = 0.5 * (c14 + c15);
        let exp_std = 0.5 * (c15 - c14);
        assert!((f64::from(mean) - exp_mean).abs() < 1e-4);
        assert!((f64::from(std) - exp_std).abs() < 1e-4);
        assert!((0.0..=160.0).contains(&mean));

        let mut at_max = [-1000.0f32; 16];
        at_max[15] = 0.0;
        let (m_max, s_max) = decode_hl_gauss_uniform(&at_max, 0.0, 160.0);
        assert!((0.0..=160.0).contains(&m_max));
        assert_eq!(m_max, 160.0);
        assert!(s_max < 1e-6);
    }
}

fn scalar_linear(w: &[f32], b: &[f32], x: &[f32], in_dim: usize, out_dim: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; out_dim];
    for o in 0..out_dim {
        let mut acc = f64::from(b[o]);
        let row = &w[o * in_dim..(o + 1) * in_dim];
        for i in 0..in_dim {
            acc += f64::from(row[i]) * f64::from(x[i]);
        }
        out[o] = acc;
    }
    out
}

fn scalar_linear_f64(w: &[f32], b: &[f32], x: &[f64], in_dim: usize, out_dim: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; out_dim];
    for o in 0..out_dim {
        let mut acc = f64::from(b[o]);
        let row = &w[o * in_dim..(o + 1) * in_dim];
        for i in 0..in_dim {
            acc += f64::from(row[i]) * x[i];
        }
        out[o] = acc;
    }
    out
}

fn scalar_layer_norm(x: &[f64], gamma: &[f32], beta: &[f32]) -> Vec<f64> {
    let n = x.len() as f64;
    let mean = x.iter().sum::<f64>() / n;
    let var = x
        .iter()
        .map(|&v| {
            let d = v - mean;
            d * d
        })
        .sum::<f64>()
        / n;
    let inv_std = 1.0 / (var + 1e-5f64).sqrt();
    x.iter()
        .enumerate()
        .map(|(i, &v)| f64::from(gamma[i]) * (v - mean) * inv_std + f64::from(beta[i]))
        .collect()
}

fn scalar_silu(v: f64) -> f64 {
    v / (1.0 + (-v).exp())
}

fn scalar_reference_forward(
    ckpt: &IcxvCheckpoint,
    features: &[f32],
    legal_mask: &[bool; SIM_ACTION_COUNT],
) -> (Vec<f32>, f32, f32, f32, f32, f32) {
    let d = usize::from(ckpt.header.feature_dim);
    let h = usize::from(ckpt.header.hidden_dim);
    let ff = usize::from(ckpt.header.ff_dim);
    let a = usize::from(ckpt.header.num_actions);
    let v = usize::from(ckpt.header.num_value_logits);

    let film_deltas = match (&ckpt.film_spec, &ckpt.weights.film) {
        (Some(spec), Some(fp)) => {
            let cond: Vec<f32> = spec
                .cond_indices
                .iter()
                .map(|&idx| features.get(usize::from(idx)).copied().unwrap_or(0.0))
                .collect();
            let h1: Vec<f64> = scalar_linear(
                &fp.fc1.weight,
                &fp.fc1.bias,
                &cond,
                usize::from(spec.cond_dim),
                usize::from(spec.film_hidden),
            )
            .into_iter()
            .map(scalar_silu)
            .collect();
            let raw = scalar_linear_f64(
                &fp.fc2.weight,
                &fp.fc2.bias,
                &h1,
                usize::from(spec.film_hidden),
                fp.fc2.bias.len(),
            );
            let bound = f64::from(spec.scale_bound);
            Some((
                spec.apply_mask,
                raw.into_iter()
                    .map(|z| bound * z.tanh())
                    .collect::<Vec<_>>(),
            ))
        }
        _ => None,
    };

    let mut x = scalar_linear(
        &ckpt.weights.stem.weight,
        &ckpt.weights.stem.bias,
        &features[..d],
        d,
        h,
    );
    let mut film_slot = 0usize;

    for (blk_idx, blk) in ckpt.weights.blocks.iter().enumerate() {
        let ln = match blk {
            craft_rl::BlockParams::PreLnSilu { ln, .. }
            | craft_rl::BlockParams::PreLnSwiGlu { ln, .. } => ln,
        };
        let mut u = scalar_layer_norm(&x, &ln.gamma, &ln.beta);
        if let Some((mask, ref deltas)) = film_deltas
            && blk_idx < 32
            && (mask & (1u32 << blk_idx)) != 0
        {
            let dg = &deltas[film_slot * 2 * h..film_slot * 2 * h + h];
            let db = &deltas[film_slot * 2 * h + h..(film_slot + 1) * 2 * h];
            for i in 0..h {
                u[i] = (1.0 + dg[i]) * u[i] + db[i];
            }
            film_slot += 1;
        }
        let delta = match blk {
            craft_rl::BlockParams::PreLnSilu { fc1, fc2, .. } => {
                let mid: Vec<f64> = scalar_linear_f64(&fc1.weight, &fc1.bias, &u, h, h)
                    .into_iter()
                    .map(scalar_silu)
                    .collect();
                scalar_linear_f64(&fc2.weight, &fc2.bias, &mid, h, h)
            }
            craft_rl::BlockParams::PreLnSwiGlu { gate_up, down, .. } => {
                let gu = scalar_linear_f64(&gate_up.weight, &gate_up.bias, &u, h, 2 * ff);
                let act: Vec<f64> = (0..ff).map(|i| scalar_silu(gu[i]) * gu[ff + i]).collect();
                scalar_linear_f64(&down.weight, &down.bias, &act, ff, h)
            }
        };
        for i in 0..h {
            x[i] += delta[i];
        }
    }

    let mut head_in =
        scalar_layer_norm(&x, &ckpt.weights.head_ln.gamma, &ckpt.weights.head_ln.beta);
    let b = ckpt.weights.blocks.len();
    if let Some((mask, ref deltas)) = film_deltas
        && b < 32
        && (mask & (1u32 << b)) != 0
    {
        let dg = &deltas[film_slot * 2 * h..film_slot * 2 * h + h];
        let db = &deltas[film_slot * 2 * h + h..(film_slot + 1) * 2 * h];
        for i in 0..h {
            head_in[i] = (1.0 + dg[i]) * head_in[i] + db[i];
        }
    }
    if ckpt.header.has_head_act() {
        for v_elem in &mut head_in {
            *v_elem = scalar_silu(*v_elem);
        }
    }

    let pol_logits: Vec<f32> = scalar_linear_f64(
        &ckpt.weights.policy.weight,
        &ckpt.weights.policy.bias,
        &head_in,
        h,
        a,
    )
    .into_iter()
    .map(|z| z as f32)
    .collect();
    let val_logits: Vec<f32> = scalar_linear_f64(
        &ckpt.weights.value.weight,
        &ckpt.weights.value.bias,
        &head_in,
        h,
        v,
    )
    .into_iter()
    .map(|z| z as f32)
    .collect();

    let mut max_l = f32::NEG_INFINITY;
    for i in 0..SIM_ACTION_COUNT {
        if legal_mask[i] && pol_logits[i] > max_l {
            max_l = pol_logits[i];
        }
    }
    let sum_exp: f32 = (0..SIM_ACTION_COUNT)
        .filter(|&i| legal_mask[i])
        .map(|i| (pol_logits[i] - max_l).exp())
        .sum();
    let log_z = max_l + sum_exp.ln();
    let log_probs: Vec<f32> = (0..SIM_ACTION_COUNT)
        .map(|i| {
            if legal_mask[i] {
                pol_logits[i] - log_z
            } else {
                f32::NEG_INFINITY
            }
        })
        .collect();

    let mut u_mean = 0.0f32;
    let mut u_std = 0.0f32;
    let mut steps_mean = 0.0f32;
    let mut p_comp = 0.0f32;
    let mut p_full = 0.0f32;
    for entry in &ckpt.head_spec.entries {
        let off = usize::from(entry.offset);
        let dim = usize::from(entry.dim);
        let (mean, std_opt) = craft_rl::decode_head_slice(
            &val_logits[off..off + dim],
            entry.transform,
            entry.range_min,
            entry.range_max,
        );
        match entry.head_kind {
            HeadKind::URaw => {
                u_mean = mean;
                u_std = std_opt.unwrap_or(0.0);
            }
            HeadKind::ESteps => steps_mean = mean,
            HeadKind::PComp => p_comp = mean,
            HeadKind::PFull => p_full = mean,
            _ => {}
        }
    }
    (log_probs, u_mean, u_std, steps_mean, p_comp, p_full)
}

#[test]
fn icxv_simd_fused_infer_and_batch4_match_scalar_reference_within_1e4() {
    let profile = CrafterProfile::default();
    let spec = damaged_waterway_component_preset(&profile);
    let mut states = [ExpertState::initial(&spec); 4];
    states[1].step = 7;
    states[1].durability = 40;
    states[1].progress = 2600;
    states[1].condition = CraftCondition::Good;
    states[2].step = 15;
    states[2].durability = 25;
    states[2].quality = 17500;
    states[2].buffs.inner_quiet = 6;
    states[2].condition = CraftCondition::Pliant;
    states[3].step = 24;
    states[3].durability = 15;
    states[3].progress = 8800;
    states[3].quality = 27000;
    states[3].cp = 135;
    states[3].condition = CraftCondition::Sturdy;

    let weights = UtilityWeights::multi_tier(0.2, 0.3, 0.5);
    let u = 0.65;
    let feats_arr: [[f32; ICXV_FEATURE_DIM_V1]; 4] = std::array::from_fn(|i| {
        encode_icxv_features_v1(
            CraftStateExtView::from_state(&states[i]).with_horizon(Some(28)),
            &spec,
            spec.effective_quality_tiers(),
            weights,
            u,
        )
    });
    let masks: [[bool; SIM_ACTION_COUNT]; 4] =
        std::array::from_fn(|i| legal_action_mask(&states[i], &spec));

    for (backbone, ff_dim, film_mask, head_act) in [
        (BackboneId::PreLnSilu, 256u16, None, true),
        (BackboneId::PreLnSilu, 256u16, Some(0x1Fu32), false),
        (BackboneId::PreLnSwiGlu, 176u16, Some(0x1Fu32), true),
        (BackboneId::PreLnSwiGlu, 176u16, None, false),
    ] {
        let ckpt = build_synthetic_checkpoint(
            909,
            WeightDtype::Fp32,
            backbone,
            256,
            ff_dim,
            4,
            true,
            film_mask,
            head_act,
            canonical_action_table_v1(),
        );
        let model = IcxvModel::from_checkpoint(ckpt.clone());
        let root_ctx = model.prepare_root(&spec, &weights, u, true);
        let batch_out = model.infer_batch4(
            &root_ctx,
            &[&feats_arr[0], &feats_arr[1], &feats_arr[2], &feats_arr[3]],
            &masks,
        );

        for b in 0..4 {
            let (ref_lp, ref_u, ref_ustd, ref_steps, ref_comp, ref_full) =
                scalar_reference_forward(&ckpt, &feats_arr[b], &masks[b]);
            let single = model.infer(&root_ctx, &feats_arr[b], &masks[b]);

            for (label, out) in [("infer", &single), ("infer_batch4", &batch_out[b])] {
                for (a, &is_legal) in masks[b].iter().enumerate() {
                    if is_legal {
                        let diff = (out.policy_log_probs[a] - ref_lp[a]).abs();
                        assert!(
                            diff < 1e-4,
                            "{label} policy[{a}] diff {diff} >= 1e-4 (backbone={backbone:?}, film={film_mask:?}, head_act={head_act})"
                        );
                    } else {
                        assert_eq!(out.policy_log_probs[a], f32::NEG_INFINITY);
                    }
                }
                assert!(
                    (out.u_mean - ref_u).abs() < 1e-4,
                    "{label} u_mean diff {}",
                    (out.u_mean - ref_u).abs()
                );
                assert!(
                    (out.u_std.unwrap() - ref_ustd).abs() < 1e-4,
                    "{label} u_std diff {}",
                    (out.u_std.unwrap() - ref_ustd).abs()
                );
                // steps_mean is scaled by [0, 160]; relative diff < 1e-4 (abs < 1.6e-2, actually ~1e-4)
                assert!(
                    ((out.steps_mean - ref_steps) / 160.0).abs() < 1e-4,
                    "{label} steps_mean rel diff {}",
                    ((out.steps_mean - ref_steps) / 160.0).abs()
                );
                assert!((out.p_comp - ref_comp).abs() < 1e-4);
                assert!((out.p_full - ref_full).abs() < 1e-4);
            }
        }
    }
}

fn build_scalar_head_checkpoint(
    seed: u64,
    dtype: WeightDtype,
    hidden_dim: u16,
    num_blocks: u16,
    with_film: bool,
) -> IcxvCheckpoint {
    let mut rng = SplitMix64(seed);
    let feature_dim: u16 = ICXV_FEATURE_DIM_V1 as u16;
    let action_table = canonical_action_table_v1();
    let num_actions = action_table.len() as u16;
    let head_spec = HeadSpec {
        entries: vec![
            HeadSpecEntry {
                head_kind: HeadKind::URaw,
                offset: 0,
                dim: 1,
                transform: HeadTransform::Sigmoid,
                flags: 0,
                range_min: 0.0,
                range_max: 1.0,
            },
            HeadSpecEntry {
                head_kind: HeadKind::ESteps,
                offset: 1,
                dim: 1,
                transform: HeadTransform::Sigmoid,
                flags: 0,
                range_min: 0.0,
                range_max: 160.0,
            },
            HeadSpecEntry {
                head_kind: HeadKind::PComp,
                offset: 2,
                dim: 1,
                transform: HeadTransform::Sigmoid,
                flags: 0,
                range_min: 0.0,
                range_max: 1.0,
            },
            HeadSpecEntry {
                head_kind: HeadKind::PFull,
                offset: 3,
                dim: 1,
                transform: HeadTransform::Sigmoid,
                flags: 0,
                range_min: 0.0,
                range_max: 1.0,
            },
            HeadSpecEntry {
                head_kind: HeadKind::EQualityRatio,
                offset: 4,
                dim: 1,
                transform: HeadTransform::Sigmoid,
                flags: 0,
                range_min: 0.0,
                range_max: 1.0,
            },
            HeadSpecEntry {
                head_kind: HeadKind::PTier1,
                offset: 5,
                dim: 1,
                transform: HeadTransform::Sigmoid,
                flags: 0,
                range_min: 0.0,
                range_max: 1.0,
            },
            HeadSpecEntry {
                head_kind: HeadKind::PTier2,
                offset: 6,
                dim: 1,
                transform: HeadTransform::Sigmoid,
                flags: 0,
                range_min: 0.0,
                range_max: 1.0,
            },
            HeadSpecEntry {
                head_kind: HeadKind::PTier3,
                offset: 7,
                dim: 1,
                transform: HeadTransform::Sigmoid,
                flags: 0,
                range_min: 0.0,
                range_max: 1.0,
            },
        ],
    };
    let num_value_logits: u16 = 8;
    let mut flags = ICXV_FLAG_HAS_HEAD_ACT;
    if with_film {
        flags |= ICXV_FLAG_HAS_FILM;
    }
    let film_spec = if with_film {
        Some(canonical_film_spec_v1(num_blocks))
    } else {
        None
    };

    let h = usize::from(hidden_dim);
    let d = usize::from(feature_dim);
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
    let blocks = (0..b)
        .map(|_| BlockParams::PreLnSilu {
            ln: rand_ln(&mut rng, h),
            fc1: rand_linear(&mut rng, h, h, 0.10),
            fc2: rand_linear(&mut rng, h, h, 0.10),
        })
        .collect();
    let head_ln = rand_ln(&mut rng, h);
    let policy = rand_linear(&mut rng, usize::from(num_actions), h, 0.15);
    let value = rand_linear(&mut rng, usize::from(num_value_logits), h, 0.15);

    IcxvCheckpoint {
        header: IcxvHeader {
            abi_version: ICXV_ABI_VERSION_V1,
            header_size: ICXV_HEADER_SIZE as u16,
            tlv_count: 0,
            flags,
            weight_dtype: dtype,
            backbone_id: BackboneId::PreLnSilu,
            reserved0: 0,
            feature_dim,
            hidden_dim,
            ff_dim: hidden_dim,
            num_blocks,
            num_actions,
            num_value_logits,
            reserved1: 0,
            feature_mask_lo: ICXV_DEFAULT_FEATURE_MASK_LO,
            feature_mask_hi: ICXV_DEFAULT_FEATURE_MASK_HI,
            tensor_offset: 0,
            tensor_bytes: 0,
        },
        action_table,
        feature_schema: canonical_feature_schema_v1(),
        head_spec,
        film_spec,
        metadata_json: Some(r#"{"model":"scalar-head-v1"}"#.to_string()),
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
fn infer_for_search_matches_infer_and_skips_aux_heads_for_scalar_and_hl_gauss() {
    let profile = CrafterProfile::default();
    let spec = damaged_waterway_component_preset(&profile);
    let mut state = ExpertState::initial(&spec);
    state.step = 9;
    state.durability = 35;
    state.progress = 3800;
    state.quality = 14200;
    state.cp = 310;
    state.buffs.inner_quiet = 5;
    state.buffs.innovation = 2;
    state.condition = CraftCondition::Good;

    let weights = UtilityWeights::multi_tier(0.2, 0.3, 0.5);
    let feat_ctx =
        StaticFeatureContextV1::new(&spec, spec.effective_quality_tiers(), weights, 0.4, true);
    let feats = feat_ctx
        .encode(CraftStateExtView::from_state_and_spec(&state, &spec).with_horizon(Some(22)));
    let mask = legal_action_mask(&state, &spec);

    let checkpoints = [
        // Model A style: 192/3B scalar heads, no FiLM, FP16
        build_scalar_head_checkpoint(1111, WeightDtype::Fp16, 192, 3, false),
        // Scalar heads with FiLM, FP32
        build_scalar_head_checkpoint(1112, WeightDtype::Fp32, 192, 3, true),
        // HL-Gauss 38 value logits PreLnSilu with FiLM
        build_synthetic_checkpoint(
            1113,
            WeightDtype::Fp16,
            BackboneId::PreLnSilu,
            192,
            192,
            4,
            true,
            None,
            true,
            canonical_action_table_v1(),
        ),
        // HL-Gauss 38 value logits PreLnSwiGlu with FiLM
        build_synthetic_checkpoint(
            1114,
            WeightDtype::Fp32,
            BackboneId::PreLnSwiGlu,
            192,
            128,
            3,
            true,
            None,
            true,
            canonical_action_table_v1(),
        ),
    ];

    for (idx, ckpt) in checkpoints.into_iter().enumerate() {
        let bytes = ckpt.to_bytes().expect("serialize");
        let model = IcxvModel::from_bytes(&bytes).expect("load");
        let root_ctx = model.prepare_root_from_features(feat_ctx.root_template());
        let out_full = model.infer(&root_ctx, &feats, &mask);
        let out_search = model.infer_for_search(&root_ctx, &feats, &mask);

        assert!(
            out_full.q_ratio.is_some(),
            "ckpt {idx}: full infer should populate q_ratio"
        );
        assert!(
            out_full.p_tiers.is_some(),
            "ckpt {idx}: full infer should populate p_tiers"
        );
        assert!(
            out_search.q_ratio.is_none(),
            "ckpt {idx}: infer_for_search must skip q_ratio"
        );
        assert!(
            out_search.p_tiers.is_none(),
            "ckpt {idx}: infer_for_search must skip p_tiers"
        );

        for (a, &is_legal) in mask.iter().enumerate() {
            if is_legal {
                let d = (out_full.policy_log_probs[a] - out_search.policy_log_probs[a]).abs();
                assert!(d < 1e-5, "ckpt {idx} policy[{a}] diff={d}");
            } else {
                assert_eq!(out_search.policy_log_probs[a], f32::NEG_INFINITY);
            }
        }
        assert!((out_full.u_mean - out_search.u_mean).abs() < 1e-5);
        assert_eq!(out_full.u_std.is_some(), out_search.u_std.is_some());
        if let (Some(sa), Some(sb)) = (out_full.u_std, out_search.u_std) {
            assert!((sa - sb).abs() < 1e-5);
        }
        assert!((out_full.steps_mean - out_search.steps_mean).abs() < 1e-5);
        assert!((out_full.p_comp - out_search.p_comp).abs() < 1e-5);
        assert!((out_full.p_full - out_search.p_full).abs() < 1e-5);
    }
}

#[test]
fn runtime_simd_cross_isa_parity_and_stem_root_fold_fallback() {
    use craft_rl::simd_ops::{SimdIsa, detected_simd_isa};

    let profile = CrafterProfile::default();
    let spec = damaged_waterway_component_preset(&profile);
    let mut state = ExpertState::initial(&spec);
    state.step = 11;
    state.durability = 30;
    state.progress = 4200;
    state.quality = 16000;
    state.cp = 280;
    state.buffs.inner_quiet = 7;
    state.condition = CraftCondition::Pliant;

    let feat_ctx = StaticFeatureContextV1::from_spec(&spec, 0.35, false);
    let feats = feat_ctx.encode(CraftStateExtView::from_state_and_spec(&state, &spec));
    let mask = legal_action_mask(&state, &spec);

    // Perturbed features with modified static entries [17] & [21] to exercise the full-128 Stem fallback.
    let mut perturbed_feats = feats;
    perturbed_feats[17] += 0.25;
    perturbed_feats[21] += 0.15;

    let models = [
        IcxvModel::from_checkpoint(build_scalar_head_checkpoint(
            2221,
            WeightDtype::Fp32,
            192,
            3,
            false,
        )),
        IcxvModel::from_checkpoint(build_synthetic_checkpoint(
            2222,
            WeightDtype::Fp32,
            BackboneId::PreLnSilu,
            192,
            192,
            4,
            true,
            None,
            true,
            canonical_action_table_v1(),
        )),
        IcxvModel::from_checkpoint(build_synthetic_checkpoint(
            2223,
            WeightDtype::Fp32,
            BackboneId::PreLnSwiGlu,
            192,
            128,
            3,
            true,
            None,
            true,
            canonical_action_table_v1(),
        )),
    ];

    let all_isas = [SimdIsa::Sse2, SimdIsa::Avx2, SimdIsa::Avx512, SimdIsa::Neon];
    let auto_isa = detected_simd_isa();

    for (m_idx, model) in models.iter().enumerate() {
        let root_ctx = model.prepare_root_from_features(feat_ctx.root_template());
        let mut supported = Vec::new();
        for isa in all_isas {
            if let Some(out) = model.infer_with_isa(isa, &root_ctx, &feats, &mask) {
                let out_s = model
                    .infer_for_search_with_isa(isa, &root_ctx, &feats, &mask)
                    .expect("search isa must match infer isa availability");
                supported.push((isa, out, out_s));
            }
        }
        assert!(
            supported.iter().any(|(isa, _, _)| *isa == auto_isa),
            "detected ISA {auto_isa:?} must be supported"
        );
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        assert!(
            supported.iter().any(|(isa, _, _)| *isa == SimdIsa::Sse2),
            "x86_64 must always support SimdIsa::Sse2"
        );

        let (base_isa, base_out, base_search) = &supported[0];
        for (isa, out, out_s) in &supported[1..] {
            for (tag, a, b) in [
                ("infer", base_out, out),
                ("infer_for_search", base_search, out_s),
            ] {
                for (i, &is_legal) in mask.iter().enumerate() {
                    if is_legal {
                        let d = (a.policy_log_probs[i] - b.policy_log_probs[i]).abs();
                        assert!(
                            d < 1e-5,
                            "model {m_idx} {tag} {base_isa:?} vs {isa:?} policy[{i}] diff={d}"
                        );
                    } else {
                        assert_eq!(b.policy_log_probs[i], f32::NEG_INFINITY);
                    }
                }
                assert!(
                    (a.u_mean - b.u_mean).abs() < 1e-5,
                    "model {m_idx} {tag} {base_isa:?} vs {isa:?} u_mean diff={}",
                    (a.u_mean - b.u_mean).abs()
                );
                if let (Some(sa), Some(sb)) = (a.u_std, b.u_std) {
                    assert!(
                        (sa - sb).abs() < 1e-5,
                        "model {m_idx} {tag} {base_isa:?} vs {isa:?} u_std diff={}",
                        (sa - sb).abs()
                    );
                }
                assert!(
                    ((a.steps_mean - b.steps_mean) / 160.0).abs() < 1e-5,
                    "model {m_idx} {tag} {base_isa:?} vs {isa:?} steps_mean/160 diff={}",
                    ((a.steps_mean - b.steps_mean) / 160.0).abs()
                );
                assert!(
                    (a.p_comp - b.p_comp).abs() < 1e-5,
                    "model {m_idx} {tag} {base_isa:?} vs {isa:?} p_comp diff={}",
                    (a.p_comp - b.p_comp).abs()
                );
                assert!(
                    (a.p_full - b.p_full).abs() < 1e-5,
                    "model {m_idx} {tag} {base_isa:?} vs {isa:?} p_full diff={}",
                    (a.p_full - b.p_full).abs()
                );
            }
        }

        // Verify Stem root-fold mismatch fallback matches infer_unfolded_film on perturbed static inputs.
        let unfolded = model.infer_unfolded_film(&perturbed_feats, &mask);
        for (isa, _, _) in &supported {
            let folded_fb = model
                .infer_with_isa(*isa, &root_ctx, &perturbed_feats, &mask)
                .unwrap();
            for (i, &is_legal) in mask.iter().enumerate() {
                if is_legal {
                    let d = (folded_fb.policy_log_probs[i] - unfolded.policy_log_probs[i]).abs();
                    assert!(
                        d < 1e-5,
                        "model {m_idx} {isa:?} stem-fallback policy[{i}] diff={d}"
                    );
                }
            }
            assert!((folded_fb.u_mean - unfolded.u_mean).abs() < 1e-5);
            assert!(((folded_fb.steps_mean - unfolded.steps_mean) / 160.0).abs() < 1e-5);
            assert!((folded_fb.p_comp - unfolded.p_comp).abs() < 1e-5);
            assert!((folded_fb.p_full - unfolded.p_full).abs() < 1e-5);
        }
    }
}

#[test]
fn decode_hl_gauss_uniform_single_pass_simd_matches_exact_f64_reference() {
    fn exact_f64_hl_gauss(logits: &[f32], vmin: f32, vmax: f32) -> (f32, f32) {
        let n = logits.len();
        let max_l = logits
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, |a, b| a.max(f64::from(b)));
        let exps: Vec<f64> = logits
            .iter()
            .map(|&l| (f64::from(l) - max_l).exp())
            .collect();
        let sum: f64 = exps.iter().sum();
        let step = (f64::from(vmax) - f64::from(vmin)) / (n - 1) as f64;
        let mut mean = 0.0f64;
        for (i, &e) in exps.iter().enumerate() {
            let p = e / sum;
            let c = f64::from(vmin) + (i as f64) * step;
            mean += p * c;
        }
        let mean = mean.clamp(f64::from(vmin), f64::from(vmax));
        let mut var = 0.0f64;
        for (i, &e) in exps.iter().enumerate() {
            let p = e / sum;
            let c = f64::from(vmin) + (i as f64) * step;
            let d = c - mean;
            var += p * d * d;
        }
        (mean as f32, var.max(0.0).sqrt() as f32)
    }

    let cases_16: [(&str, [f32; 16]); 6] = [
        ("uniform", [0.0; 16]),
        (
            "unimodal",
            [
                -5.0, -3.5, -2.0, -0.5, 1.2, 2.8, 4.1, 3.6, 1.9, 0.2, -1.1, -2.5, -4.0, -5.2, -6.0,
                -7.0,
            ],
        ),
        (
            "bimodal",
            [
                3.5, 4.2, 2.1, -1.0, -4.0, -5.5, -6.0, -5.0, -3.0, -1.0, 1.5, 3.8, 4.4, 2.0, -1.5,
                -4.0,
            ],
        ),
        (
            "sharp_delta_left",
            [
                100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0,
                -100.0, -100.0, -100.0, -100.0, -100.0, -100.0,
            ],
        ),
        (
            "sharp_delta_right",
            [
                -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0,
                -100.0, -100.0, -100.0, -100.0, -100.0, 100.0,
            ],
        ),
        (
            "large_shifted",
            [
                1000.0, 1001.5, 1002.2, 1000.8, 999.1, 998.0, 997.5, 996.0, 995.0, 994.0, 993.0,
                992.0, 991.0, 990.0, 989.0, 988.0,
            ],
        ),
    ];

    let ranges = [(-0.08f32, 1.08f32), (0.0f32, 1.0f32), (0.0f32, 160.0f32)];
    for (name, logits) in cases_16 {
        for (vmin, vmax) in ranges {
            let (ref_mean, ref_std) = exact_f64_hl_gauss(&logits, vmin, vmax);
            let (got_mean, got_std) = decode_hl_gauss_uniform(&logits, vmin, vmax);
            let scale = (vmax - vmin).abs().max(1.0);
            let mean_rel = (got_mean - ref_mean).abs() / scale;
            let std_rel = (got_std - ref_std).abs() / scale;
            assert!(
                mean_rel < 1e-5,
                "HL-Gauss {name} [{vmin},{vmax}]: mean={got_mean} ref={ref_mean} rel={mean_rel:.3e}"
            );
            assert!(
                std_rel < 1e-5,
                "HL-Gauss {name} [{vmin},{vmax}]: std={got_std} ref={ref_std} rel={std_rel:.3e}"
            );
        }
    }

    // Also test non-16 bin counts (8 and 32)
    let logits_8 = [-3.0, -1.0, 2.5, 4.0, 1.5, -0.5, -2.0, -4.0];
    let (rm8, rs8) = exact_f64_hl_gauss(&logits_8, -0.08, 1.08);
    let (gm8, gs8) = decode_hl_gauss_uniform(&logits_8, -0.08, 1.08);
    assert!((gm8 - rm8).abs() < 1e-5 && (gs8 - rs8).abs() < 1e-5);

    let logits_32: Vec<f32> = (0..32)
        .map(|i| -0.15 * ((i as f32 - 19.0).powi(2)))
        .collect();
    let (rm32, rs32) = exact_f64_hl_gauss(&logits_32, 0.0, 160.0);
    let (gm32, gs32) = decode_hl_gauss_uniform(&logits_32, 0.0, 160.0);
    assert!((gm32 - rm32).abs() / 160.0 < 1e-5 && (gs32 - rs32).abs() / 160.0 < 1e-5);
}

#[test]
fn static_feature_context_v1_27_template_indices_are_bit_exact_with_encode() {
    use craft_rl::features_v1::ICXV_STATIC_FEATURE_INDICES_V1;

    assert_eq!(ICXV_STATIC_FEATURE_INDICES_V1.len(), 27);
    assert!(ICXV_STATIC_FEATURE_INDICES_V1.contains(&17));
    assert!(ICXV_STATIC_FEATURE_INDICES_V1.contains(&21));

    let profile = CrafterProfile::default();
    let mut no_hq_spec = damaged_waterway_component_preset(&profile);
    no_hq_spec.max_quality = 0;
    no_hq_spec.quality_tiers = [0, 0, 0];

    let mut lv50_normal = handle_material_preset(&profile);
    lv50_normal.job_level = 50;
    lv50_normal.recipe_level = 50;
    lv50_normal.is_expert = false;
    lv50_normal.specialist = false;
    lv50_normal.max_durability = 40;
    lv50_normal.max_cp = 350;

    let mut lv110_headroom = damaged_waterway_component_preset(&profile);
    lv110_headroom.job_level = 110;
    lv110_headroom.recipe_level = 850;
    lv110_headroom.max_durability = 90;
    lv110_headroom.max_cp = 980;
    lv110_headroom.splendorous_good_bonus = true;

    let recipes = [
        (
            damaged_waterway_component_preset(&profile),
            UtilityWeights::multi_tier(0.1, 0.2, 0.7),
            0.25,
            false,
        ),
        (
            handle_material_preset(&profile),
            UtilityWeights::continuous_hq(),
            0.75,
            true,
        ),
        (no_hq_spec, UtilityWeights::continuous_hq(), 0.5, false),
        (lv50_normal, UtilityWeights::continuous_hq(), 0.0, false),
        (
            lv110_headroom,
            UtilityWeights::multi_tier(0.3, 0.3, 0.4),
            1.0,
            true,
        ),
    ];

    for (r_idx, (spec, weights, u, horizon_active)) in recipes.iter().enumerate() {
        let ctx = StaticFeatureContextV1::new(
            spec,
            spec.effective_quality_tiers(),
            *weights,
            *u,
            *horizon_active,
        );
        let tpl = ctx.root_template();
        assert!(
            tpl[17] > 0.0,
            "recipe {r_idx}: template[17] (max_dur) must be populated"
        );
        assert!(
            tpl[21] > 0.0,
            "recipe {r_idx}: template[21] (max_cp) must be populated"
        );

        let mut st = ExpertState::initial(spec);
        for step_k in 0..4u16 {
            st.step = 1 + step_k * 5;
            st.durability = spec.max_durability.saturating_sub(step_k * 5).max(5);
            st.cp = spec.max_cp.saturating_sub(step_k * 40);
            st.progress = (spec.max_progress / 5).saturating_mul(u32::from(step_k));
            st.quality = (spec.max_quality / 5).saturating_mul(u32::from(step_k));
            let horizon = if *horizon_active {
                Some(20 - step_k * 3)
            } else {
                None
            };
            let encoded =
                ctx.encode(CraftStateExtView::from_state_and_spec(&st, spec).with_horizon(horizon));
            for &idx in &ICXV_STATIC_FEATURE_INDICES_V1 {
                assert_eq!(
                    tpl[idx].to_bits(),
                    encoded[idx].to_bits(),
                    "recipe {r_idx} step_k={step_k} static idx={idx}: template={} != encode={}",
                    tpl[idx],
                    encoded[idx]
                );
            }
        }
    }
}

#[test]
fn features_v1_optimized_encode_matches_scalar_reference_over_1024_diverse_states() {
    use craft_rl::condition_index;
    use craft_sim::{
        ExpertCombo, ExpertRecipeSpec, ExpertSim, ff14_hq_prob, unified_quality_utility,
    };

    fn scalar_log1p(val: f32, scale: f32) -> f32 {
        if !val.is_finite() || !scale.is_finite() || scale <= 0.0 || val <= 0.0 {
            0.0
        } else {
            (val / scale).ln_1p()
        }
    }

    fn ref_preview_prog(
        state: &ExpertState,
        spec: &ExpertRecipeSpec,
        bp: f32,
        act: ExpertAction,
    ) -> f32 {
        if !ExpertSim::is_legal(state, spec, act) {
            return 0.0;
        }
        scalar_log1p(ExpertSim::progress_gain(state, spec, act) as f32, bp)
    }

    fn ref_preview_qual(
        state: &ExpertState,
        spec: &ExpertRecipeSpec,
        bq: f32,
        act: ExpertAction,
    ) -> f32 {
        if !ExpertSim::is_legal(state, spec, act) {
            return 0.0;
        }
        scalar_log1p(ExpertSim::quality_gain(state, spec, act) as f32, bq)
    }

    let profile = CrafterProfile::default();
    let mut no_hq = damaged_waterway_component_preset(&profile);
    no_hq.max_quality = 0;
    no_hq.quality_tiers = [0, 0, 0];

    let mut splendorous_expert = damaged_waterway_component_preset(&profile);
    splendorous_expert.splendorous_good_bonus = true;
    splendorous_expert.specialist = true;

    let mut low_lv = handle_material_preset(&profile);
    low_lv.job_level = 60;
    low_lv.recipe_level = 130;
    low_lv.specialist = false;
    low_lv.manipulation_unlocked = false;

    let specs = [
        (
            damaged_waterway_component_preset(&profile),
            UtilityWeights::multi_tier(0.2, 0.3, 0.5),
            0.35,
        ),
        (
            handle_material_preset(&profile),
            UtilityWeights::continuous_hq(),
            0.65,
        ),
        (no_hq, UtilityWeights::continuous_hq(), 0.5),
        (
            splendorous_expert,
            UtilityWeights::multi_tier(0.15, 0.25, 0.6),
            0.15,
        ),
        (low_lv, UtilityWeights::continuous_hq(), 0.85),
    ];

    let all_conds = CraftCondition::ALL;
    let all_combos = [
        ExpertCombo::None,
        ExpertCombo::BasicTouch,
        ExpertCombo::StandardTouch,
    ];

    let mut rng = SplitMix64(0x5EED_F00D_1024);
    let mut max_err = 0.0f32;
    let total_states = 1024usize;

    for sample_idx in 0..total_states {
        let (spec, weights, u) = &specs[sample_idx % specs.len()];
        let tiers = spec.effective_quality_tiers();
        let horizon_default = (sample_idx & 1) == 0;
        let ctx = StaticFeatureContextV1::new(spec, tiers, *weights, *u, horizon_default);

        let mut st = ExpertState::initial(spec);
        st.step = 1 + (rng.next_u64() % 135) as u16;
        st.progress =
            (rng.next_u64() % u64::from(spec.max_progress.saturating_add(500).max(1))) as u32;
        st.quality = if spec.max_quality > 0 {
            (rng.next_u64() % u64::from(spec.max_quality.saturating_add(500))) as u32
        } else {
            0
        };
        // Include occasional state.durability > max_durability and state.cp > max_cp edge cases
        let max_d_gen = u64::from(spec.max_durability) + if sample_idx % 37 == 0 { 25 } else { 1 };
        let max_c_gen = u64::from(spec.max_cp) + if sample_idx % 41 == 0 { 80 } else { 1 };
        st.durability = (rng.next_u64() % max_d_gen.max(1)) as u16;
        st.cp = (rng.next_u64() % max_c_gen.max(1)) as u16;
        st.condition = all_conds[(rng.next_u64() as usize) % all_conds.len()];
        st.buffs.inner_quiet = (rng.next_u64() % 11) as u8;
        st.buffs.muscle_memory = if st.step <= 6 {
            (rng.next_u64() % 7) as u8
        } else {
            0
        };
        st.buffs.veneration = (rng.next_u64() % 8) as u8;
        st.buffs.innovation = (rng.next_u64() % 8) as u8;
        st.buffs.great_strides = (rng.next_u64() % 6) as u8;
        st.buffs.waste_not = (rng.next_u64() % 11) as u8;
        st.buffs.manipulation = (rng.next_u64() % 11) as u8;
        st.buffs.final_appraisal = (rng.next_u64() % 8) as u8;
        st.steady_hand_left = (rng.next_u64() % 6) as u8;
        st.steady_hand_charges = (rng.next_u64() % 5) as u8;
        st.material_miracle_left = if rng.next_u64().is_multiple_of(5) {
            1 + (rng.next_u64() % 45) as u8
        } else {
            0
        };
        st.material_miracle_charges = (rng.next_u64() % 5) as u8;
        st.buffs.combo = all_combos[(rng.next_u64() as usize) % all_combos.len()];
        st.buffs.expedience = (rng.next_u64() & 1) != 0;
        st.buffs.trained_perfection_active = rng.next_u64().is_multiple_of(4);
        st.buffs.trained_perfection_available =
            !st.buffs.trained_perfection_active && (rng.next_u64() & 1) != 0;
        st.buffs.heart_and_soul_active = rng.next_u64().is_multiple_of(4);
        st.buffs.heart_and_soul_available =
            !st.buffs.heart_and_soul_active && (rng.next_u64() & 1) != 0;
        st.buffs.quick_innovation_available = (rng.next_u64() & 1) != 0;
        st.buffs.careful_observation_charges = (rng.next_u64() % 5) as u8;

        let horizon = match rng.next_u64() % 3 {
            0 => None,
            1 => Some(1 + (rng.next_u64() % 35) as u16),
            _ => Some(125 + (rng.next_u64() % 20) as u16),
        };
        let view = CraftStateExtView::from_state_and_spec(&st, spec).with_horizon(horizon);
        let got = ctx.encode(view);

        // Independent scalar checks on every dim touched by LUTs / reciprocals / transition tables / deduplication
        let bp = spec.base_progress.max(1) as f32;
        let bq = spec.base_quality.max(1) as f32;
        let max_p = spec.max_progress.max(1) as f32;
        let rem_p = spec.max_progress.saturating_sub(st.progress);
        let goal_q = weights.effective_max_quality_goal(spec, tiers);
        let eff_max_dur = spec.max_durability.max(st.durability).max(1) as f32;
        let eff_max_cp = spec.max_cp.max(st.cp).max(1) as f32;

        let mut check_dim = |idx: usize, expected: f32| {
            let err = (got[idx] - expected).abs();
            max_err = max_err.max(err);
            assert!(
                err < 1e-6,
                "sample {sample_idx} dim[{idx}]: got={} expected={} err={err:.3e}",
                got[idx],
                expected
            );
        };

        // Group 1
        check_dim(0, (st.progress as f32 / max_p).clamp(0.0, 1.0));
        check_dim(1, scalar_log1p(rem_p as f32 / bp, 10.0));
        for (k, &tq) in tiers.iter().enumerate() {
            let r = if tq == 0 {
                1.0
            } else {
                (st.quality as f32 / tq as f32).clamp(0.0, 1.0)
            };
            check_dim(3 + 2 * k, r);
            check_dim(
                4 + 2 * k,
                scalar_log1p(tq.saturating_sub(st.quality) as f32 / bq, 20.0),
            );
        }
        check_dim(
            9,
            if spec.max_quality > 0 {
                ff14_hq_prob(st.quality, spec.max_quality)
            } else {
                0.0
            },
        );
        check_dim(
            10,
            unified_quality_utility(st.quality, spec.max_quality, tiers, *weights),
        );

        // Group 2
        let cur_dur = f32::from(st.durability);
        let cur_cp = f32::from(st.cp);
        let rem_work = (rem_p as f32 / bp) + (goal_q.saturating_sub(st.quality) as f32 / bq);
        check_dim(14, (cur_dur / eff_max_dur).clamp(0.0, 1.0));
        check_dim(15, scalar_log1p(cur_dur, 40.0));
        check_dim(16, scalar_log1p((eff_max_dur - cur_dur).max(0.0), 40.0));
        check_dim(17, scalar_log1p(eff_max_dur, 40.0));
        check_dim(18, (cur_cp / eff_max_cp).clamp(0.0, 1.0));
        check_dim(19, scalar_log1p(cur_cp, 400.0));
        check_dim(20, scalar_log1p((eff_max_cp - cur_cp).max(0.0), 400.0));
        check_dim(21, scalar_log1p(eff_max_cp, 400.0));
        check_dim(22, f32::from(st.buffs.inner_quiet) / 10.0);
        check_dim(25, scalar_log1p(cur_cp, rem_work * 18.0 + 18.0));

        // Group 3
        let timed = [
            (st.buffs.muscle_memory, 5.0),
            (st.buffs.veneration, 4.0),
            (st.buffs.innovation, 4.0),
            (st.buffs.great_strides, 3.0),
            (st.buffs.waste_not, 8.0),
            (st.buffs.manipulation, 8.0),
            (view.final_appraisal, 5.0),
            (st.steady_hand_left, 3.0),
        ];
        for (i, (turns, scale)) in timed.into_iter().enumerate() {
            check_dim(26 + 2 * i, if turns > 0 { 1.0 } else { 0.0 });
            check_dim(
                27 + 2 * i,
                if turns > 0 {
                    scalar_log1p(f32::from(turns), scale)
                } else {
                    0.0
                },
            );
        }
        check_dim(
            43,
            if view.material_miracle_left > 0 {
                f32::from(view.material_miracle_left) / 45.0
            } else {
                0.0
            },
        );

        // Group 4 charge logs
        check_dim(
            53,
            scalar_log1p(f32::from(st.buffs.careful_observation_charges), 3.0),
        );
        check_dim(54, scalar_log1p(f32::from(st.steady_hand_charges), 3.0));
        check_dim(
            58,
            if view.material_miracle_available {
                scalar_log1p(f32::from(view.material_miracle_charges.max(1)), 3.0)
            } else {
                0.0
            },
        );

        // Group 6 exact transition table reference
        let mut next_buf = [(CraftCondition::Normal, 0.0f32); 11];
        let next_len = spec.conditions.write_next_distribution_with_miracle(
            st.condition,
            view.material_miracle_left > 0,
            &mut next_buf,
        );
        let mut ref_next = [0.0f32; 10];
        let mut sum_next = 0.0f32;
        for &(c, pr) in &next_buf[..next_len] {
            let p_clamped = pr.max(0.0);
            ref_next[condition_index(c)] += p_clamped;
            sum_next += p_clamped;
        }
        if sum_next > 1e-6 {
            for slot in &mut ref_next {
                *slot /= sum_next;
            }
        } else {
            ref_next[condition_index(CraftCondition::Normal)] = 1.0;
        }
        for (k, &prob) in ref_next.iter().enumerate() {
            check_dim(70 + k, prob);
        }

        // Group 8
        check_dim(90, scalar_log1p(f32::from(st.step), 20.0));
        check_dim(
            91,
            match horizon {
                Some(r) => scalar_log1p(f32::from(r), 20.0),
                None => 0.0,
            },
        );
        check_dim(
            95,
            if view.material_miracle_left == 0 && st.condition == CraftCondition::Robust {
                1.0
            } else {
                0.0
            },
        );

        // Group 11 skill gain previews (including deduplicated Byregot)
        check_dim(
            109,
            ref_preview_prog(&st, spec, bp, ExpertAction::BasicSynthesis),
        );
        check_dim(
            110,
            ref_preview_prog(&st, spec, bp, ExpertAction::CarefulSynthesis),
        );
        check_dim(
            111,
            ref_preview_prog(&st, spec, bp, ExpertAction::Groundwork),
        );
        check_dim(
            112,
            ref_preview_prog(&st, spec, bp, ExpertAction::IntensiveSynthesis),
        );
        let ref_rapid = if ExpertSim::is_legal(&st, spec, ExpertAction::RapidSynthesis) {
            let sr = f32::from(ExpertSim::success_rate(&st, ExpertAction::RapidSynthesis)) / 100.0;
            scalar_log1p(
                ExpertSim::progress_gain(&st, spec, ExpertAction::RapidSynthesis) as f32 * sr,
                bp,
            )
        } else {
            0.0
        };
        check_dim(113, ref_rapid);
        check_dim(
            114,
            ref_preview_qual(&st, spec, bq, ExpertAction::BasicTouch),
        );
        check_dim(
            115,
            ref_preview_qual(&st, spec, bq, ExpertAction::StandardTouch),
        );
        check_dim(
            116,
            ref_preview_qual(&st, spec, bq, ExpertAction::AdvancedTouch),
        );
        check_dim(
            117,
            ref_preview_qual(&st, spec, bq, ExpertAction::PreparatoryTouch),
        );
        check_dim(
            118,
            ref_preview_qual(&st, spec, bq, ExpertAction::PreciseTouch),
        );
        check_dim(
            119,
            ref_preview_qual(&st, spec, bq, ExpertAction::ByregotsBlessing),
        );
        let missing_dur = spec.max_durability.saturating_sub(st.durability);
        let best_repair = if ExpertSim::is_legal(&st, spec, ExpertAction::ImmaculateMend) {
            missing_dur
        } else if ExpertSim::is_legal(&st, spec, ExpertAction::MasterMend) {
            missing_dur.min(30)
        } else {
            0
        };
        check_dim(120, scalar_log1p(f32::from(best_repair), 40.0));

        // Ensure no NaN/Inf anywhere in all 128 dims
        for (idx, &val) in got.iter().enumerate() {
            assert!(
                val.is_finite(),
                "sample {sample_idx} dim[{idx}] non-finite: {val}"
            );
        }
    }

    assert!(
        max_err < 1e-6,
        "max_err across {total_states} states = {max_err:.3e}"
    );
}

#[test]
fn features_v1_11state_robust_abi1_compatibility() {
    let profile = CrafterProfile::default();
    let spec = damaged_waterway_component_preset(&profile);
    let ctx = StaticFeatureContextV1::from_spec(&spec, 0.5, false);

    // Group 7 stationary marginal folds pi(Sturdy) + pi(Robust) into f[85]
    let p_s = spec.conditions.prob_of(CraftCondition::Sturdy);
    let p_r = spec.conditions.prob_of(CraftCondition::Robust);
    assert!((p_s - 0.1074).abs() < 1e-3);
    assert!((p_r - 0.0924).abs() < 1e-3);
    let expected_stat_slot5 = (p_s + 2.0 * p_r) / (1.0 + p_r);
    assert!((ctx.root_template()[85] - expected_stat_slot5).abs() < 1e-5);

    // Robust (non-miracle): Group 5 f[65]=1.0, Group 6 f[75]=1.0 (100% next Sturdy), Group 8 f[95]=1.0
    let mut st_rob = ExpertState::initial(&spec);
    st_rob.step = 5;
    st_rob.condition = CraftCondition::Robust;
    let f_rob = ctx.encode(CraftStateExtView::from_state_and_spec(&st_rob, &spec));
    assert_eq!(f_rob[65], 1.0);
    assert_eq!(f_rob[75], 1.0);
    for k in 0..10 {
        if k != 5 {
            assert_eq!(f_rob[60 + k], 0.0);
            assert_eq!(f_rob[70 + k], 0.0);
        }
    }
    assert_eq!(f_rob[95], 1.0);

    // Sturdy (non-miracle): Group 5 f[65]=1.0, Group 6 f[75]=p_S+p_R (fresh dist), Group 8 f[95]=0.0
    let mut st_sty = st_rob;
    st_sty.condition = CraftCondition::Sturdy;
    let f_sty = ctx.encode(CraftStateExtView::from_state_and_spec(&st_sty, &spec));
    assert_eq!(f_sty[65], 1.0);
    assert!((f_sty[75] - (p_s + p_r)).abs() < 1e-5);
    assert_eq!(f_sty[95], 0.0);

    // Robust under MaterialMiracle: Group 6 = miracle dist, Group 8 f[95]=0.0
    let mut st_mm = st_rob;
    st_mm.material_miracle_left = 30;
    let f_mm = ctx.encode(CraftStateExtView::from_state_and_spec(&st_mm, &spec));
    assert_eq!(f_mm[65], 1.0);
    assert!((f_mm[75] - 0.20).abs() < 1e-5);
    assert_eq!(f_mm[95], 0.0);
}
