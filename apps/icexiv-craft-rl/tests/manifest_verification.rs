#![forbid(unsafe_code)]

use std::path::Path;

use craft_rl::{ResMlpModel, WEIGHTS_FORMAT_VERSION_V5};
use icexiv_craft_rl::manifest::{
    MANIFEST_SCHEMA_VERSION, generate_manifest, load_registry, serialize_manifest,
    validate_capabilities_against_binary, verify_manifest_file, verify_manifest_file_with_options,
    verify_manifest_struct,
};
use icexiv_craft_rl::nn::{ExpvMetadata, ResMlp};

const CANONICAL_EXPECTED: &[(&str, &str, u32, u64, &str)] = &[(
    "craft-rl-v1",
    "craft-rl-v1.bin",
    5,
    982_184,
    "c9c7585772ba8d5e7ce2a031f04cba3f3f15683568f04afdd3ea356c2821e36b",
)];

fn workspace_root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("apps/icexiv-craft-rl must be nested two levels below workspace root")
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
    assert_eq!(registry.release_tag, "model-v1");
    assert_eq!(verified.default_model_id, "craft-rl-v1");
    assert_eq!(verified.models.len(), CANONICAL_EXPECTED.len());
    assert_eq!(
        verified.base_mirrors.cn_cdn.as_deref(),
        Some("https://cdn.icexiv.top/releases/icexiv-craft")
    );
    assert_eq!(
        verified.base_mirrors.github_release.as_deref(),
        Some("https://github.com/icexiv/icexiv-craft/releases/download")
    );

    for (expected_id, expected_file, expected_abi, expected_size, expected_sha) in
        CANONICAL_EXPECTED
    {
        let m = verified
            .models
            .iter()
            .find(|m| m.id == *expected_id)
            .unwrap_or_else(|| panic!("missing model {expected_id}"));
        assert_eq!(m.version, "v1");
        assert_eq!(m.filename, *expected_file);
        assert_eq!(m.abi_version, *expected_abi);
        assert_eq!(m.size_bytes, *expected_size);
        assert_eq!(m.sha256, *expected_sha);
        assert_eq!(m.format, "expv");
        assert_eq!(m.arch.hidden_dim, 192);
        assert_eq!(m.arch.num_res_blocks, 3);
        assert_eq!(m.arch.param_count, 245_415);
        assert_eq!(
            m.urls.cn_cdn.as_deref(),
            Some(
                format!(
                    "https://cdn.icexiv.top/releases/icexiv-craft/{}/{}",
                    registry.release_tag, expected_file
                )
                .as_str()
            )
        );
        assert_eq!(
            m.urls.github_release.as_deref(),
            Some(
                format!(
                    "https://github.com/icexiv/icexiv-craft/releases/download/{}/{}",
                    registry.release_tag, expected_file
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
fn test_capability_validation_rejects_abi_mismatches() {
    let make_meta = |abi: u32, f: usize, a: usize, vh: usize| ExpvMetadata {
        abi_version: abi,
        feature_dim: f,
        hidden_dim: 128,
        num_res_blocks: 3,
        num_actions: a,
        num_value_heads: vh,
        param_count: 100_000,
        size_bytes: 400_000,
        fnv1a_64: 0x1234_5678_9abc_def0,
    };

    let v1_meta = make_meta(1, 56, 34, 3);
    let v2_meta = make_meta(2, 60, 34, 3);
    let v3_meta = make_meta(3, 62, 34, 3);
    let v4_meta = make_meta(4, 63, 35, 3);

    let err = validate_capabilities_against_binary(
        "test-abi1",
        &["expert_puct".into(), "unified_utility".into()],
        &v1_meta,
    )
    .unwrap_err();
    assert!(err.contains("unified_utility"), "unexpected error: {err}");

    let err = validate_capabilities_against_binary(
        "test-abi2",
        &[
            "expert_puct".into(),
            "unified_utility".into(),
            "splendorous_175".into(),
        ],
        &v2_meta,
    )
    .unwrap_err();
    assert!(err.contains("splendorous_175"), "unexpected error: {err}");

    let err = validate_capabilities_against_binary(
        "test-abi3",
        &[
            "expert_puct".into(),
            "unified_utility".into(),
            "splendorous_175".into(),
            "cosmic_steady_hand".into(),
        ],
        &v3_meta,
    )
    .unwrap_err();
    assert!(
        err.contains("cosmic_steady_hand"),
        "unexpected error: {err}"
    );

    for v5_cap in ["step_penalty_slider", "expected_steps", "auto_speed_mode"] {
        let err = validate_capabilities_against_binary(
            "test-abi4",
            &[
                "expert_puct".into(),
                "unified_utility".into(),
                "splendorous_175".into(),
                "cosmic_steady_hand".into(),
                v5_cap.into(),
            ],
            &v4_meta,
        )
        .unwrap_err();
        assert!(err.contains(v5_cap), "unexpected error for {v5_cap}: {err}");
    }

    let err = validate_capabilities_against_binary(
        "test-dup",
        &["expert_puct".into(), "expert_puct".into()],
        &v1_meta,
    )
    .unwrap_err();
    assert!(err.contains("duplicate"), "unexpected error: {err}");

    let err = validate_capabilities_against_binary(
        "test-unknown",
        &["expert_puct".into(), "nonexistent_cap".into()],
        &v1_meta,
    )
    .unwrap_err();
    assert!(
        err.contains("unknown capability"),
        "unexpected error: {err}"
    );

    let err =
        validate_capabilities_against_binary("test-no-base", &["unified_utility".into()], &v2_meta)
            .unwrap_err();
    assert!(err.contains("expert_puct"), "unexpected error: {err}");
}

#[test]
fn test_verify_manifest_rejects_tampered_fields_and_corrupted_binary() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let root = tmp.path();
    std::fs::create_dir_all(root.join("artifacts/v1")).expect("mkdir");
    std::fs::create_dir_all(root.join("models")).expect("mkdir");

    let synth_bytes = ResMlpModel::zeros_with_version(WEIGHTS_FORMAT_VERSION_V5, 16, 1).to_bytes();
    let bin_path = root.join("artifacts/v1/craft-rl-v1.bin");
    std::fs::write(&bin_path, &synth_bytes).expect("write synth expv");

    let reg_toml = r#"
schema_version = 1
release_tag = "model-v1"
generated_at = "2026-12-26T00:00:00Z"

[base_mirrors]
cn_cdn = "https://cdn.icexiv.top/releases/icexiv-craft"
github_release = "https://github.com/icexiv/icexiv-craft/releases/download"

[[models]]
id = "craft-rl-v1"
version = "v1"
display_name = "Synthetic Craft RL v1"
summary = "Unit test checkpoint"
released_at = "2026-12-26T00:00:00Z"
source_path = "artifacts/v1/craft-rl-v1.bin"
published_filename = "craft-rl-v1.bin"
capabilities = [
  "expert_puct",
  "unified_utility",
  "splendorous_175",
  "cosmic_steady_hand",
  "step_penalty_slider",
  "expected_steps",
  "auto_speed_mode",
]
min_app_version = "0.1.0"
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

    // Tampered abi_version
    let mut bad_abi = baseline.clone();
    bad_abi.models[0].abi_version = 4;
    let err = verify_manifest_struct(&bad_abi, &registry, root, None).unwrap_err();
    assert!(
        err.contains("abi_version mismatch"),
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
        Some("https://cdn.icexiv.top/releases/icexiv-craft/model-v9/craft-rl-v1.bin".to_string());
    let err = verify_manifest_struct(&bad_sym, &registry, root, None).unwrap_err();
    assert!(err.contains("1:1"), "unexpected error: {err}");

    // Missing model- prefix on release tag must be rejected
    let mut bad_tag = baseline.clone();
    bad_tag.models[0].urls.cn_cdn =
        Some("https://cdn.icexiv.top/releases/icexiv-craft/v1/craft-rl-v1.bin".to_string());
    bad_tag.models[0].urls.github_release = Some(
        "https://github.com/icexiv/icexiv-craft/releases/download/v1/craft-rl-v1.bin".to_string(),
    );
    let err = verify_manifest_struct(&bad_tag, &registry, root, None).unwrap_err();
    assert!(
        err.contains("invalid model release tag"),
        "unexpected error: {err}"
    );

    // Tag base conflicting with manifest version must be rejected
    let mut bad_conflict = baseline.clone();
    bad_conflict.models[0].urls.cn_cdn =
        Some("https://cdn.icexiv.top/releases/icexiv-craft/model-v2/craft-rl-v1.bin".to_string());
    bad_conflict.models[0].urls.github_release = Some(
        "https://github.com/icexiv/icexiv-craft/releases/download/model-v2/craft-rl-v1.bin"
            .to_string(),
    );
    let err = verify_manifest_struct(&bad_conflict, &registry, root, None).unwrap_err();
    assert!(
        err.contains("conflicts with manifest version"),
        "unexpected error: {err}"
    );

    // Corrupted EXPV binary checksum
    let mut corrupted = synth_bytes.clone();
    corrupted[128] ^= 0x55;
    let err = ResMlp::inspect_bytes(&corrupted).unwrap_err();
    assert!(err.contains("checksum mismatch"), "unexpected error: {err}");
}
