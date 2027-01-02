#![forbid(unsafe_code)]

use std::path::Path;

use craft_rl::{
    BackboneId, BlockParams, HeadKind, HeadSpec, HeadSpecEntry, HeadTransform, ICXV_ABI_VERSION_V1,
    ICXV_DEFAULT_FEATURE_MASK_HI, ICXV_DEFAULT_FEATURE_MASK_LO, ICXV_FEATURE_DIM_V1,
    ICXV_FLAG_HAS_HEAD_ACT, ICXV_HEADER_SIZE, IcxvCheckpoint, IcxvHeader, IcxvWeights,
    LayerNormParams, LinearParams, RL_NUM_ACTIONS, WeightDtype, canonical_action_table_v1,
    canonical_feature_schema_v1,
};
use icexiv_craft_rl::manifest::{
    MANIFEST_SCHEMA_VERSION, generate_manifest, generate_manifest_with_existing, load_registry,
    serialize_manifest, validate_capabilities_against_binary, verify_manifest_file,
    verify_manifest_file_for_release, verify_manifest_file_with_options, verify_manifest_struct,
    verify_manifest_struct_for_release,
};

const CANONICAL_EXPECTED: &[(&str, &str, &str, u32, u64, &str, &str)] = &[
    (
        "craft-rl-v1",
        "v1",
        "craft-rl-v1.icxv",
        1,
        522_032,
        "89c2706bff044cdb38f8a70aff5123ea63cb18fae8145d5271f05e482261bf3a",
        "0521ad1744f066ce",
    ),
    (
        "craft-rl-v1-1231",
        "v1-1231",
        "craft-rl-v1-1231.icxv",
        1,
        522_032,
        "609ab4ae67c7cbeb361bc010d4bcb33fe4b1e76573232878f16b5dc8a2526882",
        "b635775f6d99e7bc",
    ),
    (
        "craft-rl-v2",
        "v2",
        "craft-rl-v2.icxv",
        2,
        256_516,
        "4979b6f0d08df2882bb7c0db40932c544b4082dc3a65c9d0273d778f18fd95bf",
        "ca7ce3eecf018b86",
    ),
    (
        "craft-rl-v2-0102",
        "v2-0102",
        "craft-rl-v2-0102.icxv",
        2,
        256_596,
        "f54892ca1697b2fa6b9ae920c662751b97ed9f039eeb681d2bc8355da588cbab",
        "fc9830f99f2b95b7",
    ),
];

fn workspace_root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("apps/icexiv-craft-rl must be nested two levels below workspace root")
}

fn make_synthetic_icxv_checkpoint(hidden: usize, num_blocks: usize) -> IcxvCheckpoint {
    let f_dim = ICXV_FEATURE_DIM_V1;
    let num_actions = RL_NUM_ACTIONS;
    let head_spec = HeadSpec {
        entries: vec![
            HeadSpecEntry {
                head_kind: HeadKind::URaw,
                offset: 0,
                dim: 1,
                transform: HeadTransform::Sigmoid,
                flags: 1,
                range_min: 0.0,
                range_max: 1.0,
            },
            HeadSpecEntry {
                head_kind: HeadKind::ESteps,
                offset: 1,
                dim: 1,
                transform: HeadTransform::Sigmoid,
                flags: 1,
                range_min: 0.0,
                range_max: 80.0,
            },
            HeadSpecEntry {
                head_kind: HeadKind::PComp,
                offset: 2,
                dim: 1,
                transform: HeadTransform::Sigmoid,
                flags: 1,
                range_min: 0.0,
                range_max: 1.0,
            },
            HeadSpecEntry {
                head_kind: HeadKind::PFull,
                offset: 3,
                dim: 1,
                transform: HeadTransform::Sigmoid,
                flags: 1,
                range_min: 0.0,
                range_max: 1.0,
            },
            HeadSpecEntry {
                head_kind: HeadKind::EQualityRatio,
                offset: 4,
                dim: 1,
                transform: HeadTransform::Sigmoid,
                flags: 1,
                range_min: 0.0,
                range_max: 1.0,
            },
            HeadSpecEntry {
                head_kind: HeadKind::PTier1,
                offset: 5,
                dim: 1,
                transform: HeadTransform::Sigmoid,
                flags: 1,
                range_min: 0.0,
                range_max: 1.0,
            },
            HeadSpecEntry {
                head_kind: HeadKind::PTier2,
                offset: 6,
                dim: 1,
                transform: HeadTransform::Sigmoid,
                flags: 1,
                range_min: 0.0,
                range_max: 1.0,
            },
            HeadSpecEntry {
                head_kind: HeadKind::PTier3,
                offset: 7,
                dim: 1,
                transform: HeadTransform::Sigmoid,
                flags: 1,
                range_min: 0.0,
                range_max: 1.0,
            },
        ],
    };
    let ckpt = IcxvCheckpoint {
        header: IcxvHeader {
            abi_version: ICXV_ABI_VERSION_V1,
            header_size: ICXV_HEADER_SIZE as u16,
            tlv_count: 3,
            flags: ICXV_FLAG_HAS_HEAD_ACT,
            weight_dtype: WeightDtype::Fp16,
            backbone_id: BackboneId::PreLnSilu,
            reserved0: 0,
            feature_dim: f_dim as u16,
            hidden_dim: hidden as u16,
            ff_dim: hidden as u16,
            num_blocks: num_blocks as u16,
            num_actions: num_actions as u16,
            num_value_logits: 8,
            reserved1: 0,
            feature_mask_lo: ICXV_DEFAULT_FEATURE_MASK_LO,
            feature_mask_hi: ICXV_DEFAULT_FEATURE_MASK_HI,
            tensor_offset: 0,
            tensor_bytes: 0,
        },
        action_table: canonical_action_table_v1(),
        feature_schema: canonical_feature_schema_v1(),
        head_spec,
        film_spec: None,
        metadata_json: None,
        weights: IcxvWeights {
            stem: LinearParams::zeros(hidden, f_dim),
            film: None,
            blocks: (0..num_blocks)
                .map(|_| BlockParams::PreLnSilu {
                    ln: LayerNormParams::identity(hidden),
                    fc1: LinearParams::zeros(hidden, hidden),
                    fc2: LinearParams::zeros(hidden, hidden),
                })
                .collect(),
            head_ln: LayerNormParams::identity(hidden),
            policy: LinearParams::zeros(num_actions, hidden),
            value: LinearParams::zeros(8, hidden),
        },
        fnv1a_64: 0,
        sha256: [0u8; 32],
    };
    let bytes = ckpt.to_bytes().expect("serialize synthetic ICXV");
    IcxvCheckpoint::from_bytes(&bytes).expect("reparse synthetic ICXV")
}

#[test]
fn test_committed_manifest_matches_registry_and_contract() {
    let repo_root = workspace_root();
    let registry = load_registry(&repo_root.join("models/registry.toml")).expect("load registry");
    let manifest_path = repo_root.join("models/manifest.json");

    let has_local_weights = registry
        .models
        .iter()
        .all(|m| repo_root.join(&m.source_path).is_file());

    let verified = verify_manifest_file_with_options(
        &manifest_path,
        &registry,
        repo_root,
        None,
        has_local_weights,
    )
    .expect("committed models/manifest.json must pass verification");

    assert_eq!(verified.schema_version, MANIFEST_SCHEMA_VERSION);
    assert_eq!(registry.release_tag, "model-v2-0102");
    assert_eq!(verified.default_model_id, "craft-rl-v2-0102");
    assert_eq!(verified.models.len(), CANONICAL_EXPECTED.len());
    assert_eq!(
        verified.base_mirrors.cn_cdn.as_deref(),
        Some("https://cdn.icexiv.top/releases/icexiv-craft")
    );
    assert_eq!(
        verified.base_mirrors.github_release.as_deref(),
        Some("https://github.com/icexiv/icexiv-craft/releases/download")
    );

    for (
        expected_id,
        expected_version,
        expected_file,
        expected_abi,
        expected_size,
        expected_sha,
        expected_fnv,
    ) in CANONICAL_EXPECTED
    {
        let m = verified
            .models
            .iter()
            .find(|m| m.id == *expected_id)
            .unwrap_or_else(|| panic!("missing model {expected_id}"));
        let expected_tag = format!("model-{}", m.version);
        assert_eq!(m.version, *expected_version);
        assert_eq!(m.filename, *expected_file);
        assert_eq!(m.abi_version, *expected_abi);
        assert_eq!(m.size_bytes, *expected_size);
        assert_eq!(m.sha256, *expected_sha);
        assert_eq!(m.fnv1a_64.as_deref(), Some(*expected_fnv));
        assert_eq!(m.format, "icxv");
        if *expected_abi == 2 {
            assert_eq!(m.arch.feature_dim, 296);
            assert_eq!(m.arch.hidden_dim, 256);
            assert_eq!(m.arch.num_res_blocks, 0);
            assert_eq!(m.arch.action_dim, 38);
            assert_eq!(m.arch.value_heads, 2);
            assert_eq!(m.arch.param_count, 125_867);
        } else {
            assert_eq!(m.arch.feature_dim, 128);
            assert_eq!(m.arch.hidden_dim, 192);
            assert_eq!(m.arch.num_res_blocks, 3);
            assert_eq!(m.arch.action_dim, 38);
            assert_eq!(m.arch.value_heads, 8);
            assert_eq!(m.arch.param_count, 257_518);
        }
        assert!(m.summary_text().is_some());
        let expected_notes_url = match *expected_id {
            "craft-rl-v1" => "https://craft.icexiv.top/docs/models/v1",
            "craft-rl-v1-1231" => "https://craft.icexiv.top/docs/models/v1#v1-1231",
            "craft-rl-v2" => "https://craft.icexiv.top/docs/models/v2",
            "craft-rl-v2-0102" => "https://craft.icexiv.top/docs/models/v2#v2-0102",
            other => panic!("unexpected model id {other}"),
        };
        assert_eq!(m.notes_url.as_deref(), Some(expected_notes_url));
        assert_eq!(m.https_notes_url(), Some(expected_notes_url));
        assert_eq!(
            m.urls.cn_cdn.as_deref(),
            Some(
                format!(
                    "https://cdn.icexiv.top/releases/icexiv-craft/{}/{}",
                    expected_tag, expected_file
                )
                .as_str()
            )
        );
        assert_eq!(
            m.urls.github_release.as_deref(),
            Some(
                format!(
                    "https://github.com/icexiv/icexiv-craft/releases/download/{}/{}",
                    expected_tag, expected_file
                )
                .as_str()
            )
        );
    }

    if has_local_weights {
        let regenerated = generate_manifest(&registry, repo_root, None).expect("generate manifest");
        assert_eq!(regenerated, verified);
        let committed_raw = std::fs::read_to_string(&manifest_path).expect("read manifest.json");
        let regenerated_raw = serialize_manifest(&regenerated).expect("serialize manifest");
        assert_eq!(
            committed_raw, regenerated_raw,
            "models/manifest.json is out of sync with models/registry.toml; regenerate via model_manifest"
        );
    }
}

#[test]
fn test_capability_validation_rejects_invalid_and_missing_base() {
    let ckpt = make_synthetic_icxv_checkpoint(16, 1);

    assert!(
        validate_capabilities_against_binary(
            "test-valid",
            &[
                "expert_puct".into(),
                "unified_utility".into(),
                "splendorous_175".into(),
                "cosmic_steady_hand".into(),
                "step_penalty_slider".into(),
                "expected_steps".into(),
                "auto_speed_mode".into(),
            ],
            &ckpt,
        )
        .is_ok()
    );

    let err = validate_capabilities_against_binary(
        "test-dup",
        &["expert_puct".into(), "expert_puct".into()],
        &ckpt,
    )
    .unwrap_err();
    assert!(err.contains("duplicate"), "unexpected error: {err}");

    let err = validate_capabilities_against_binary(
        "test-unknown",
        &["expert_puct".into(), "nonexistent_cap".into()],
        &ckpt,
    )
    .unwrap_err();
    assert!(
        err.contains("unknown capability"),
        "unexpected error: {err}"
    );

    let err =
        validate_capabilities_against_binary("test-no-base", &["unified_utility".into()], &ckpt)
            .unwrap_err();
    assert!(err.contains("expert_puct"), "unexpected error: {err}");
}

#[test]
fn test_verify_manifest_rejects_tampered_fields_version_mismatch_and_corrupted_binary() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let root = tmp.path();
    std::fs::create_dir_all(root.join("artifacts/v1")).expect("mkdir");
    std::fs::create_dir_all(root.join("models")).expect("mkdir");

    let ckpt = make_synthetic_icxv_checkpoint(16, 1);
    let synth_bytes = ckpt.to_bytes().expect("serialize synth icxv");
    let bin_path = root.join("artifacts/v1/craft-rl-v1.icxv");
    std::fs::write(&bin_path, &synth_bytes).expect("write synth icxv");

    let reg_toml = r#"
schema_version = 1
release_tag = "model-v1"
generated_at = "2026-12-28T00:00:00Z"

[base_mirrors]
cn_cdn = "https://cdn.icexiv.top/releases/icexiv-craft"
github_release = "https://github.com/icexiv/icexiv-craft/releases/download"

[[models]]
id = "craft-rl-v1"
version = "v1"
display_name = "Synthetic Craft RL v1"
summary = "Unit test checkpoint"
released_at = "2026-12-28T00:00:00Z"
source_path = "artifacts/v1/craft-rl-v1.icxv"
published_filename = "craft-rl-v1.icxv"
capabilities = [
  "expert_puct",
  "unified_utility",
  "splendorous_175",
  "cosmic_steady_hand",
  "step_penalty_slider",
  "expected_steps",
  "auto_speed_mode",
]
min_app_version = "0.2.0"
deprecated = false
default = true

[models.benchmarks]
suite = "unit-test"
"#;
    let reg_path = root.join("models/registry.toml");
    std::fs::write(&reg_path, reg_toml).expect("write registry");

    let registry = load_registry(&reg_path).expect("load registry");
    let baseline = generate_manifest(&registry, root, None).expect("generate baseline");
    let man_path = root.join("models/manifest.json");
    std::fs::write(&man_path, serialize_manifest(&baseline).unwrap()).expect("write manifest");
    verify_manifest_file(&man_path, &registry, root, None).expect("baseline passes");

    // Date-suffixed hotfix version `v1-1230` with exact tag `model-v1-1230` passes cleanly
    let mut reg_date = registry.clone();
    reg_date.release_tag = "model-v1-1230".to_string();
    reg_date.models[0].version = "v1-1230".to_string();
    let date_manifest = generate_manifest(&reg_date, root, None).expect("generate v1-1230");
    verify_manifest_struct(&date_manifest, &reg_date, root, None).expect("v1-1230 passes");

    // Tampered sha256
    let mut bad_sha = baseline.clone();
    bad_sha.models[0].sha256 = "0".repeat(64);
    let err = verify_manifest_struct(&bad_sha, &registry, root, None).unwrap_err();
    assert!(err.contains("sha256 mismatch"), "unexpected error: {err}");

    // Tampered size_bytes
    let mut bad_size = baseline.clone();
    bad_size.models[0].size_bytes += 1;
    let err = verify_manifest_struct(&bad_size, &registry, root, None).unwrap_err();
    assert!(
        err.contains("size_bytes mismatch"),
        "unexpected error: {err}"
    );

    // Major version != abi_version must be rejected
    let mut bad_abi = baseline.clone();
    bad_abi.models[0].abi_version = 2;
    let err = verify_manifest_struct(&bad_abi, &registry, root, None).unwrap_err();
    assert!(
        err.contains("does not match abi_version"),
        "unexpected error: {err}"
    );

    // Non-HTTPS mirror URL
    let mut bad_url = baseline.clone();
    bad_url.base_mirrors.cn_cdn = Some("http://cdn.icexiv.top/releases/icexiv-craft".to_string());
    let err = verify_manifest_struct(&bad_url, &registry, root, None).unwrap_err();
    assert!(err.contains("https://"), "unexpected error: {err}");

    // Asymmetric 1:1 path must be rejected
    let mut bad_sym = baseline.clone();
    bad_sym.models[0].urls.cn_cdn =
        Some("https://cdn.icexiv.top/releases/icexiv-craft/model-v9/craft-rl-v1.icxv".to_string());
    let err = verify_manifest_struct(&bad_sym, &registry, root, None).unwrap_err();
    assert!(err.contains("1:1"), "unexpected error: {err}");

    // Missing model- prefix on release tag must be rejected
    let mut bad_tag = baseline.clone();
    bad_tag.models[0].urls.cn_cdn =
        Some("https://cdn.icexiv.top/releases/icexiv-craft/v1/craft-rl-v1.icxv".to_string());
    bad_tag.models[0].urls.github_release = Some(
        "https://github.com/icexiv/icexiv-craft/releases/download/v1/craft-rl-v1.icxv".to_string(),
    );
    let err = verify_manifest_struct(&bad_tag, &registry, root, None).unwrap_err();
    assert!(
        err.contains("invalid model release tag"),
        "unexpected error: {err}"
    );

    // Tag not strictly equal to model-{version} (e.g. model-v1-1230 for version v1) must be rejected
    let mut bad_date_tag = baseline.clone();
    bad_date_tag.models[0].urls.cn_cdn = Some(
        "https://cdn.icexiv.top/releases/icexiv-craft/model-v1-1230/craft-rl-v1.icxv".to_string(),
    );
    bad_date_tag.models[0].urls.github_release = Some(
        "https://github.com/icexiv/icexiv-craft/releases/download/model-v1-1230/craft-rl-v1.icxv"
            .to_string(),
    );
    let err = verify_manifest_struct(&bad_date_tag, &registry, root, None).unwrap_err();
    assert!(
        err.contains("conflicts with manifest version"),
        "unexpected error: {err}"
    );

    // Non-HTTPS notes_url must be rejected
    let mut bad_notes = baseline.clone();
    bad_notes.models[0].notes_url = Some("http://craft.icexiv.top/docs/models/v1".to_string());
    let err = verify_manifest_struct(&bad_notes, &registry, root, None).unwrap_err();
    assert!(err.contains("https://"), "unexpected error: {err}");

    // Corrupted ICXV binary checksum
    let mut corrupted = synth_bytes.clone();
    corrupted[128] ^= 0x55;
    assert!(IcxvCheckpoint::from_bytes(&corrupted).is_err());
}

#[test]
fn test_multi_model_coexistence_generate_and_tag_filtered_verify() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let root = tmp.path();
    std::fs::create_dir_all(root.join("artifacts/v1")).expect("mkdir artifacts");
    std::fs::create_dir_all(root.join("models")).expect("mkdir models");
    let staged_dir = root.join("staged-weights");
    std::fs::create_dir_all(&staged_dir).expect("mkdir staged");

    let ckpt_v1 = make_synthetic_icxv_checkpoint(16, 1);
    let bytes_v1 = ckpt_v1.to_bytes().expect("serialize v1");
    let path_v1 = root.join("artifacts/v1/craft-rl-v1.icxv");
    std::fs::write(&path_v1, &bytes_v1).expect("write v1");

    let ckpt_1228 = make_synthetic_icxv_checkpoint(24, 1);
    let bytes_1228 = ckpt_1228.to_bytes().expect("serialize v1-1228");
    let path_1228 = root.join("artifacts/v1/craft-rl-v1-1228.icxv");
    std::fs::write(&path_1228, &bytes_1228).expect("write v1-1228");

    let reg_toml = r#"
schema_version = 1
release_tag = "model-v1-1228"
generated_at = "2026-12-28T12:00:00Z"

[base_mirrors]
cn_cdn = "https://cdn.icexiv.top/releases/icexiv-craft"
github_release = "https://github.com/icexiv/icexiv-craft/releases/download"

[[models]]
id = "craft-rl-v1"
version = "v1"
display_name = "Synthetic Craft RL v1"
summary = "Historical baseline checkpoint"
released_at = "2026-12-27T21:35:00Z"
source_path = "artifacts/v1/craft-rl-v1.icxv"
published_filename = "craft-rl-v1.icxv"
capabilities = [
  "expert_puct",
  "unified_utility",
  "splendorous_175",
  "cosmic_steady_hand",
  "step_penalty_slider",
  "expected_steps",
  "auto_speed_mode",
]
min_app_version = "0.2.0"
deprecated = false
default = false

[models.benchmarks]
suite = "unit-test-v1"

[[models]]
id = "craft-rl-v1-1228"
version = "v1-1228"
display_name = "Synthetic Craft RL v1-1228"
summary = "Current hotfix checkpoint"
released_at = "2026-12-28T12:00:00Z"
source_path = "artifacts/v1/craft-rl-v1-1228.icxv"
published_filename = "craft-rl-v1-1228.icxv"
capabilities = [
  "expert_puct",
  "unified_utility",
  "splendorous_175",
  "cosmic_steady_hand",
  "step_penalty_slider",
  "expected_steps",
  "auto_speed_mode",
]
min_app_version = "0.2.0"
deprecated = false
default = true

[models.benchmarks]
suite = "unit-test-v1-1228"
"#;
    let reg_path = root.join("models/registry.toml");
    std::fs::write(&reg_path, reg_toml).expect("write registry");
    let registry = load_registry(&reg_path).expect("load registry");

    // 1. Generate multi-model manifest with both local weights present
    let manifest = generate_manifest(&registry, root, None).expect("generate multi-model manifest");
    assert_eq!(manifest.default_model_id, "craft-rl-v1-1228");
    assert_eq!(manifest.models.len(), 2);

    let m_v1 = manifest
        .models
        .iter()
        .find(|m| m.id == "craft-rl-v1")
        .expect("v1 entry");
    let m_1228 = manifest
        .models
        .iter()
        .find(|m| m.id == "craft-rl-v1-1228")
        .expect("v1-1228 entry");
    assert_eq!(
        m_v1.urls.cn_cdn.as_deref(),
        Some("https://cdn.icexiv.top/releases/icexiv-craft/model-v1/craft-rl-v1.icxv")
    );
    assert_eq!(
        m_v1.urls.github_release.as_deref(),
        Some("https://github.com/icexiv/icexiv-craft/releases/download/model-v1/craft-rl-v1.icxv")
    );
    assert_eq!(
        m_1228.urls.cn_cdn.as_deref(),
        Some("https://cdn.icexiv.top/releases/icexiv-craft/model-v1-1228/craft-rl-v1-1228.icxv")
    );
    assert_eq!(
        m_1228.urls.github_release.as_deref(),
        Some(
            "https://github.com/icexiv/icexiv-craft/releases/download/model-v1-1228/craft-rl-v1-1228.icxv"
        )
    );

    // 2. Reject generate_manifest when release_tag matches no model version
    let err = generate_manifest(&registry, root, Some("model-v1-1230")).unwrap_err();
    assert!(
        err.contains("does not match any model version"),
        "unexpected error: {err}"
    );

    // 3. Remove historical v1 binary and regenerate via --existing-manifest reuse
    std::fs::remove_file(&path_v1).expect("remove historical local weight");
    let err = generate_manifest(&registry, root, None).unwrap_err();
    assert!(
        err.contains("failed to read weights"),
        "unexpected error without existing manifest: {err}"
    );
    let reused = generate_manifest_with_existing(&registry, root, None, Some(&manifest))
        .expect("reuse historical entry from existing manifest");
    assert_eq!(reused, manifest);

    // Existing manifest reuse must reject version/filename mismatch on historical entry
    let mut mismatched_existing = manifest.clone();
    mismatched_existing.models[0].filename = "other.icxv".to_string();
    let err = generate_manifest_with_existing(&registry, root, None, Some(&mismatched_existing))
        .unwrap_err();
    assert!(
        err.contains("filename mismatch"),
        "unexpected reuse error: {err}"
    );

    // 4. Write manifest.json and verify with only the current tag's weight in staged-weights
    let man_path = root.join("models/manifest.json");
    std::fs::write(&man_path, serialize_manifest(&manifest).unwrap()).expect("write manifest");
    std::fs::write(staged_dir.join("craft-rl-v1-1228.icxv"), &bytes_1228)
        .expect("stage current weight");

    verify_manifest_file_for_release(
        &man_path,
        &registry,
        root,
        Some(&staged_dir),
        true,
        Some("model-v1-1228"),
    )
    .expect("tag-filtered verification passes with only current tag weight");

    // Unfiltered verification must fail because historical v1 weight is not in staged-weights
    let err = verify_manifest_file(&man_path, &registry, root, Some(&staged_dir)).unwrap_err();
    assert!(
        err.contains("failed to read weights"),
        "unexpected unfiltered error: {err}"
    );

    // Unmatched release_tag filter must fail
    let err = verify_manifest_file_for_release(
        &man_path,
        &registry,
        root,
        Some(&staged_dir),
        true,
        Some("model-v1-1230"),
    )
    .unwrap_err();
    assert!(
        err.contains("does not match any model entry"),
        "unexpected unmatched-tag error: {err}"
    );

    // Historical entries must still enforce metadata, ABI, SHA-256 format, and 1:1 URL checks
    let mut bad_hist_url = manifest.clone();
    bad_hist_url.models[0].urls.cn_cdn = Some(
        "https://cdn.icexiv.top/releases/icexiv-craft/model-v1-1228/craft-rl-v1.icxv".to_string(),
    );
    let err = verify_manifest_struct_for_release(
        &bad_hist_url,
        &registry,
        root,
        Some(&staged_dir),
        true,
        Some("model-v1-1228"),
    )
    .unwrap_err();
    assert!(
        err.contains("1:1"),
        "unexpected historical URL error: {err}"
    );

    let mut bad_hist_sha = manifest.clone();
    bad_hist_sha.models[0].sha256 = "not-a-sha256".to_string();
    let err = verify_manifest_struct_for_release(
        &bad_hist_sha,
        &registry,
        root,
        Some(&staged_dir),
        true,
        Some("model-v1-1228"),
    )
    .unwrap_err();
    assert!(
        err.contains("invalid sha256"),
        "unexpected historical sha error: {err}"
    );

    // 5. Stray historical .icxv file inside staged-weights must be rejected to prevent contamination
    std::fs::write(staged_dir.join("craft-rl-v1.icxv"), &bytes_v1)
        .expect("inject stray historical weight");
    let err = verify_manifest_file_for_release(
        &man_path,
        &registry,
        root,
        Some(&staged_dir),
        true,
        Some("model-v1-1228"),
    )
    .unwrap_err();
    assert!(
        err.contains("historical weight file"),
        "unexpected contamination error: {err}"
    );
}

#[test]
fn generate_and_verify_icxv_abi_v2_manifest_roundtrip() {
    use craft_rl::{
        AfterstateActivation, AfterstateFeatureVersion, AfterstateNnue, HybridSearchDefaults,
        IcxvCheckpointV2, NNUE_H2_DIM_V21, PiTiny, WeightDtype,
    };

    let tmp = tempfile::tempdir().expect("tempdir");
    let root = tmp.path();
    let weights_dir = root.join("artifacts/v2");
    std::fs::create_dir_all(&weights_dir).expect("mkdir weights");
    std::fs::create_dir_all(root.join("models")).expect("mkdir models");

    let value = AfterstateNnue::new_random_with_arch(
        AfterstateFeatureVersion::V2_1,
        NNUE_H2_DIM_V21,
        AfterstateActivation::LeakyRelu,
        true,
        true,
        901,
    );
    let policy = PiTiny::new_random(903);
    let ckpt_v2 = IcxvCheckpointV2::from_models(
        &value,
        Some(&policy),
        WeightDtype::Fp16,
        HybridSearchDefaults::default(),
        Some(r#"{"abi_version":2,"note":"unit-test"}"#.to_string()),
    )
    .expect("build v2 ckpt");
    let bytes_v2 = ckpt_v2.to_bytes().expect("encode v2 bytes");
    std::fs::write(weights_dir.join("craft-rl-v2.icxv"), &bytes_v2).expect("write v2");

    let reg_toml = r#"schema_version = 1
release_tag = "model-v2"
generated_at = "2027-01-02T00:00:00Z"

[base_mirrors]
cn_cdn = "https://cdn.icexiv.top/releases/icexiv-craft"
github_release = "https://github.com/icexiv/icexiv-craft/releases/download"

[[models]]
id = "craft-rl-v2"
version = "v2"
display_name = "Craft RL v2 (Route4 V_as+PiTiny · ICXV v2 FP16 · 38 动作)"
summary = "Synthetic v2 test model"
notes_url = "https://craft.icexiv.top/docs/models/v2"
released_at = "2027-01-02T00:00:00Z"
source_path = "artifacts/v2/craft-rl-v2.icxv"
published_filename = "craft-rl-v2.icxv"
capabilities = [
  "expert_puct",
  "unified_utility",
  "splendorous_175",
  "cosmic_steady_hand",
  "step_penalty_slider",
  "expected_steps",
  "auto_speed_mode",
]
min_app_version = "0.2.0"
deprecated = false
default = true

[models.benchmarks]
suite = "unit-v2"
pure_latency_us = 1.03
"#;
    let reg_path = root.join("models/registry.toml");
    std::fs::write(&reg_path, reg_toml).expect("write registry");
    let registry = load_registry(&reg_path).expect("load registry");

    let manifest = generate_manifest(&registry, root, None).expect("generate v2 manifest");
    assert_eq!(manifest.models.len(), 1);
    let entry = &manifest.models[0];
    assert_eq!(entry.abi_version, 2);
    assert_eq!(entry.arch.feature_dim, 296);
    assert_eq!(entry.arch.hidden_dim, 256);
    assert_eq!(entry.arch.num_res_blocks, 0);
    assert_eq!(entry.arch.action_dim, 38);
    assert_eq!(entry.arch.value_heads, 2);
    assert_eq!(entry.arch.param_count, 125_867);
    assert_eq!(entry.size_bytes, bytes_v2.len() as u64);

    let man_path = root.join("models/manifest.json");
    std::fs::write(&man_path, serialize_manifest(&manifest).unwrap()).expect("write manifest");
    verify_manifest_file_for_release(
        &man_path,
        &registry,
        root,
        Some(&weights_dir),
        true,
        Some("model-v2"),
    )
    .expect("verify v2 manifest passes");
}
