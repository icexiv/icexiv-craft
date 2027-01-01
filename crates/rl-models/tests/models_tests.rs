use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;

use craft_rl::{
    BackboneId, BlockParams, HeadKind, HeadSpec, HeadSpecEntry, HeadTransform, ICXV_ABI_VERSION_V1,
    ICXV_DEFAULT_FEATURE_MASK_HI, ICXV_DEFAULT_FEATURE_MASK_LO, ICXV_FEATURE_DIM_V1,
    ICXV_FLAG_HAS_HEAD_ACT, ICXV_HEADER_SIZE, IcxvCheckpoint, IcxvHeader, IcxvWeights,
    LayerNormParams, LinearParams, RL_NUM_ACTIONS, WeightDtype, canonical_action_table_v1,
    canonical_feature_schema_v1,
};
use rl_models::{
    APP_MAX_ABI, ActiveModelStore, CompatibilityStatus, ICXV_MAX_ABI, MirrorSource,
    ModelCapabilities, ModelCapability, ModelError, ModelManager, ModelManagerConfig,
    ModelManifest, sha256_hex,
};

fn make_synthetic_icxv_v1_bytes(hidden: usize, num_blocks: usize) -> Vec<u8> {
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
    ckpt.to_bytes().expect("serialize synthetic ICXV")
}

struct MockRoute {
    status: u16,
    body: Vec<u8>,
}

struct MockHttpServer {
    base_url: String,
    stop: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
}

impl MockHttpServer {
    fn start(routes: HashMap<String, MockRoute>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock http");
        listener.set_nonblocking(true).expect("nonblocking");
        let addr = listener.local_addr().expect("local_addr");
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);

        let handle = thread::spawn(move || {
            while !stop_bg.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let mut req = [0u8; 4096];
                        let n = stream.read(&mut req).unwrap_or(0);
                        let req_str = String::from_utf8_lossy(&req[..n]);
                        let path = req_str
                            .lines()
                            .next()
                            .and_then(|l| l.split_whitespace().nth(1))
                            .unwrap_or("/");
                        if let Some(route) = routes.get(path) {
                            let reason = if route.status == 200 { "OK" } else { "Error" };
                            let hdr = format!(
                                "HTTP/1.1 {} {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                route.status,
                                reason,
                                route.body.len()
                            );
                            let _ = stream.write_all(hdr.as_bytes());
                            let _ = stream.write_all(&route.body);
                        } else {
                            let _ = stream.write_all(
                                b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                            );
                        }
                        let _ = stream.flush();
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(std::time::Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });

        Self {
            base_url: format!("http://{addr}"),
            stop,
            handle: Some(handle),
        }
    }
}

impl Drop for MockHttpServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn make_manifest_json(base_url: &str, icxv_bytes: &[u8], tampered_sha: bool) -> String {
    let sha = if tampered_sha {
        "0".repeat(64)
    } else {
        sha256_hex(icxv_bytes)
    };
    format!(
        r#"{{
  "schema_version": 1,
  "generated_at": "2026-12-28T00:00:00Z",
  "base_mirrors": {{
    "cn_cdn": "{base_url}/cn",
    "github_release": "{base_url}/gh"
  }},
  "default_model_id": "craft-rl-v1",
  "models": [
    {{
      "id": "craft-rl-v1",
      "version": "v1",
      "display_name": "Craft RL v1",
      "summary": "128d/38a/8v ICXV v1",
      "released_at": "2026-12-28T00:00:00Z",
      "abi_version": 1,
      "format": "icxv",
      "arch": {{
        "feature_dim": 128,
        "hidden_dim": 16,
        "num_res_blocks": 1,
        "action_dim": 38,
        "value_heads": 8,
        "param_count": 3390
      }},
      "capabilities": [
        "expert_puct",
        "unified_utility",
        "splendorous_175",
        "cosmic_steady_hand",
        "step_penalty_slider",
        "expected_steps",
        "auto_speed_mode"
      ],
      "sha256": "{sha}",
      "size_bytes": {},
      "filename": "craft-rl-v1.icxv",
      "urls": {{
        "cn_cdn": "{base_url}/cn/model-v1/craft-rl-v1.icxv",
        "github_release": "{base_url}/gh/model-v1/craft-rl-v1.icxv"
      }},
      "min_app_version": "0.2.0",
      "deprecated": false
    }},
    {{
      "id": "craft-rl-v99-future",
      "version": "v99",
      "display_name": "Future ABI v99",
      "summary": "Requires newer client",
      "released_at": "2028-01-01T00:00:00Z",
      "abi_version": 99,
      "format": "icxv",
      "arch": {{
        "feature_dim": 256,
        "hidden_dim": 256,
        "num_res_blocks": 4,
        "action_dim": 42,
        "value_heads": 38,
        "param_count": 500000
      }},
      "capabilities": [
        "expert_puct",
        "brand_new_quantum_capability"
      ],
      "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
      "size_bytes": 123456,
      "filename": "craft-rl-v99.icxv",
      "urls": {{
        "cn_cdn": "{base_url}/cn/model-v99/craft-rl-v99.icxv",
        "github_release": "{base_url}/gh/model-v99/craft-rl-v99.icxv"
      }},
      "min_app_version": "2.0.0",
      "deprecated": false
    }},
    {{
      "id": "craft-rl-v3-nextgen-fmt",
      "version": "v3",
      "display_name": "Future Format Model",
      "summary": "Unknown future binary container",
      "released_at": "2029-01-01T00:00:00Z",
      "abi_version": 3,
      "format": "icxv_nextgen",
      "arch": {{
        "feature_dim": 256,
        "hidden_dim": 256,
        "num_res_blocks": 4,
        "action_dim": 44,
        "value_heads": 38,
        "param_count": 600000
      }},
      "capabilities": ["expert_puct"],
      "sha256": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
      "size_bytes": 234567,
      "filename": "craft-rl-v3.nextgen",
      "urls": {{
        "cn_cdn": "{base_url}/cn/model-v3/craft-rl-v3.nextgen",
        "github_release": "{base_url}/gh/model-v3/craft-rl-v3.nextgen"
      }},
      "min_app_version": "3.0.0",
      "deprecated": false
    }}
  ]
}}"#,
        icxv_bytes.len()
    )
}

#[test]
fn manifest_fallback_download_verify_and_hot_swap() {
    let icxv_bytes = make_synthetic_icxv_v1_bytes(16, 1);

    let mut routes = HashMap::new();
    routes.insert(
        "/cn/manifest.json".to_string(),
        MockRoute {
            status: 503,
            body: b"cn down".to_vec(),
        },
    );
    routes.insert(
        "/cn/model-v1/craft-rl-v1.icxv".to_string(),
        MockRoute {
            status: 502,
            body: b"bad gateway".to_vec(),
        },
    );
    routes.insert(
        "/gh/model-v1/craft-rl-v1.icxv".to_string(),
        MockRoute {
            status: 200,
            body: icxv_bytes.clone(),
        },
    );

    let server_bin = MockHttpServer::start(routes);
    let manifest_str = make_manifest_json(&server_bin.base_url, &icxv_bytes, false);

    let mut manifest_routes = HashMap::new();
    manifest_routes.insert(
        "/cn/manifest.json".to_string(),
        MockRoute {
            status: 503,
            body: b"down".to_vec(),
        },
    );
    manifest_routes.insert(
        "/gh/manifest.json".to_string(),
        MockRoute {
            status: 200,
            body: manifest_str.into_bytes(),
        },
    );
    let server_manifest = MockHttpServer::start(manifest_routes);

    let tmp = tempfile::tempdir().expect("tempdir");
    let mgr = ModelManager::new(ModelManagerConfig {
        models_dir: tmp.path().join("models"),
        cache_dir: tmp.path().join("cache"),
        manifest_endpoints: vec![
            (
                MirrorSource::CnCdn,
                format!("{}/cn/manifest.json", server_manifest.base_url),
            ),
            (
                MirrorSource::Github,
                format!("{}/gh/manifest.json", server_manifest.base_url),
            ),
        ],
        allow_insecure_http: true,
        ..ModelManagerConfig::default()
    })
    .expect("create manager");

    // 1. Manifest fetch falls back from CN (503) to GitHub (200) and accepts future ABI + unknown format per-entry
    let fetched = mgr.fetch_manifest(true).expect("fetch manifest");
    assert_eq!(fetched.source, MirrorSource::Github);
    assert!(!fetched.from_cache);

    // 2. Subsequent non-forced call hits cache
    let cached = mgr.fetch_manifest(false).expect("cached manifest");
    assert!(cached.from_cache);

    // 3. Future ABI v99 AND unknown format entries parse cleanly without rejecting the manifest,
    //    report IncompatibleAppTooOld per-entry, and refuse download
    let future = fetched
        .manifest
        .find_model("craft-rl-v99-future")
        .expect("future entry parsed");
    assert!(future.capabilities.contains(&ModelCapability::Unknown(
        "brand_new_quantum_capability".to_string()
    )));
    assert_eq!(
        future.compatibility(),
        CompatibilityStatus::IncompatibleAppTooOld {
            required_app_version: "2.0.0".to_string(),
            abi_version: 99,
            max_supported_abi: APP_MAX_ABI,
        }
    );
    let err = mgr
        .download_and_install(future, |_| {})
        .expect_err("must block future abi");
    assert!(matches!(
        err,
        ModelError::IncompatibleAbi {
            abi_version: 99,
            ..
        }
    ));

    let future_fmt = fetched
        .manifest
        .find_model("craft-rl-v3-nextgen-fmt")
        .expect("unknown format entry parsed");
    assert_eq!(
        future_fmt.compatibility(),
        CompatibilityStatus::IncompatibleAppTooOld {
            required_app_version: "3.0.0".to_string(),
            abi_version: 3,
            max_supported_abi: ICXV_MAX_ABI,
        }
    );
    assert!(mgr.download_and_install(future_fmt, |_| {}).is_err());

    // 4. Compatible v1 downloads via GitHub fallback after CN 502, verifies SHA-256 + ICXV, and hot-swaps!
    let v1 = fetched
        .manifest
        .find_model("craft-rl-v1")
        .expect("v1 entry");
    assert_eq!(v1.version, "v1");
    let mut saw_progress = false;
    let (installed, src) = mgr
        .download_and_install(v1, |p| {
            if p.downloaded_bytes > 0 {
                saw_progress = true;
            }
        })
        .expect("download & install v1");
    assert_eq!(src, MirrorSource::Github);
    assert!(saw_progress);
    assert!(installed.path.is_file());
    assert_eq!(installed.abi_version, 1);
    assert!(installed.capabilities.supports_step_penalty_slider());
    assert!(installed.capabilities.supports_expected_steps());

    let store = ActiveModelStore::new();
    let loaded = store.hot_swap_installed(&installed).expect("hot swap");
    assert_eq!(loaded.abi_version, 1);
    assert!(store.current_capabilities().supports_auto_speed_mode());
}

#[test]
fn stale_or_legacy_expv_cache_is_rejected_by_resolve_local_file_and_overwritten_on_download() {
    let icxv_bytes = make_synthetic_icxv_v1_bytes(16, 1);
    let mut routes = HashMap::new();
    routes.insert(
        "/cn/model-v1/craft-rl-v1.icxv".to_string(),
        MockRoute {
            status: 200,
            body: icxv_bytes.clone(),
        },
    );
    let server = MockHttpServer::start(routes);
    let manifest: ModelManifest =
        serde_json::from_str(&make_manifest_json(&server.base_url, &icxv_bytes, false))
            .expect("parse manifest");
    let entry = manifest.find_model("craft-rl-v1").expect("entry");

    let tmp = tempfile::tempdir().expect("tempdir");
    let mgr = ModelManager::new(ModelManagerConfig {
        models_dir: tmp.path().join("models"),
        cache_dir: tmp.path().join("cache"),
        allow_insecure_http: true,
        ..ModelManagerConfig::default()
    })
    .expect("mgr");

    // Simulate a corrupted / legacy EXPV file sitting at the exact managed path with matching size!
    let target = mgr.installed_path_for(entry);
    std::fs::create_dir_all(target.parent().unwrap()).expect("mkdir");
    let mut fake_expv = vec![0u8; icxv_bytes.len()];
    fake_expv[..4].copy_from_slice(b"EXPV");
    std::fs::write(&target, &fake_expv).expect("write legacy expv");

    // resolve_local_file_for_entry MUST return None (not fooled by file existence or size)
    assert!(
        mgr.resolve_local_file_for_entry(entry).is_none(),
        "stale EXPV file at managed path must NOT be treated as valid installed cache"
    );

    // Direct import of EXPV must return clear upgrade error
    let err = mgr
        .import_local_file(&target)
        .expect_err("EXPV import must fail");
    assert!(
        err.to_string().contains("EXPV") && err.to_string().contains("ICXV"),
        "unexpected error: {err}"
    );

    // Downloading the genuine ICXV atomically overwrites the stale file and passes verification
    let (installed, src) = mgr
        .download_and_install(entry, |_| {})
        .expect("atomic overwrite with valid ICXV");
    assert_eq!(src, MirrorSource::CnCdn);
    assert_eq!(installed.path, target);
    assert_eq!(mgr.resolve_local_file_for_entry(entry), Some(target));
}

#[test]
fn tampered_sha256_is_rejected_without_installing() {
    let icxv_bytes = make_synthetic_icxv_v1_bytes(16, 1);
    let mut routes = HashMap::new();
    routes.insert(
        "/cn/model-v1/craft-rl-v1.icxv".to_string(),
        MockRoute {
            status: 200,
            body: icxv_bytes.clone(),
        },
    );
    routes.insert(
        "/gh/model-v1/craft-rl-v1.icxv".to_string(),
        MockRoute {
            status: 200,
            body: icxv_bytes.clone(),
        },
    );
    let server = MockHttpServer::start(routes);
    let manifest: ModelManifest =
        serde_json::from_str(&make_manifest_json(&server.base_url, &icxv_bytes, true))
            .expect("parse tampered manifest");
    let entry = manifest.find_model("craft-rl-v1").expect("entry");

    let tmp = tempfile::tempdir().expect("tempdir");
    let mgr = ModelManager::new(ModelManagerConfig {
        models_dir: tmp.path().join("models"),
        cache_dir: tmp.path().join("cache"),
        allow_insecure_http: true,
        ..ModelManagerConfig::default()
    })
    .expect("mgr");

    let err = mgr
        .download_and_install(entry, |_| {})
        .expect_err("tampered sha must fail");
    assert!(matches!(err, ModelError::Network(_)));
    assert!(!mgr.installed_path_for(entry).exists());
}

#[test]
fn icxv_capabilities_and_local_import_gating() {
    let c1 = ModelCapabilities::from_icxv_abi_version(1);
    assert!(c1.supports_unified_utility());
    assert!(c1.supports_splendorous_175());
    assert!(c1.supports_cosmic_steady_hand());
    assert!(c1.supports_step_penalty_slider());
    assert!(c1.supports_expected_steps());
    assert!(c1.supports_auto_speed_mode());

    let tmp = tempfile::tempdir().expect("tempdir");
    let local_icxv = tmp.path().join("local_v1.icxv");
    std::fs::write(&local_icxv, make_synthetic_icxv_v1_bytes(16, 1)).expect("write local icxv");

    let mgr = ModelManager::new(ModelManagerConfig {
        models_dir: tmp.path().join("models"),
        cache_dir: tmp.path().join("cache"),
        ..ModelManagerConfig::default()
    })
    .expect("mgr");
    let imported = mgr
        .import_local_file(&local_icxv)
        .expect("import local icxv");
    assert_eq!(imported.abi_version, 1);
    assert!(imported.capabilities.supports_cosmic_steady_hand());
    assert!(imported.capabilities.supports_step_penalty_slider());

    let store = ActiveModelStore::new();
    store
        .hot_swap_installed(&imported)
        .expect("hot swap local icxv");
    assert!(store.current_capabilities().supports_step_penalty_slider());
}

#[test]
fn default_manifest_and_cdn_release_endpoints_use_icexiv_craft() {
    assert_eq!(
        rl_models::DEFAULT_CN_MANIFEST_URL,
        "https://icexiv.top/downloads/icexiv-craft-rl.json"
    );
    assert_eq!(
        rl_models::DEFAULT_CN_CDN_BASE_URL,
        "https://cdn.icexiv.top/releases/icexiv-craft"
    );
    assert_eq!(
        rl_models::DEFAULT_GITHUB_RELEASE_BASE,
        "https://github.com/icexiv/icexiv-craft/releases/download"
    );
    assert_eq!(
        rl_models::DEFAULT_GITHUB_MANIFEST_URL,
        "https://raw.githubusercontent.com/icexiv/icexiv-craft/main/models/manifest.json"
    );
    assert_eq!(
        rl_models::default_cn_release_url("model-v1", "craft-rl-v1.icxv").as_deref(),
        Some("https://cdn.icexiv.top/releases/icexiv-craft/model-v1/craft-rl-v1.icxv")
    );
    assert_eq!(
        rl_models::default_cn_release_url("model-v1-1230", "craft-rl-v1-1230.icxv").as_deref(),
        Some("https://cdn.icexiv.top/releases/icexiv-craft/model-v1-1230/craft-rl-v1-1230.icxv")
    );
    assert_eq!(
        rl_models::default_cn_release_url("model-v1.1", "craft-rl-v1.1.icxv").as_deref(),
        Some("https://cdn.icexiv.top/releases/icexiv-craft/model-v1.1/craft-rl-v1.1.icxv")
    );
    let cfg = ModelManagerConfig::default();
    assert_eq!(
        cfg.manifest_endpoints[0],
        (
            MirrorSource::CnCdn,
            "https://icexiv.top/downloads/icexiv-craft-rl.json".to_string()
        )
    );
    assert_eq!(
        cfg.manifest_endpoints[1],
        (
            MirrorSource::Github,
            "https://raw.githubusercontent.com/icexiv/icexiv-craft/main/models/manifest.json"
                .to_string()
        )
    );
}

#[test]
fn tiered_versions_and_forward_compatible_mixed_manifest_sorting_and_fallback() {
    let manifest_json = r#"{
  "schema_version": 1,
  "generated_at": "2027-02-01T08:00:00Z",
  "base_mirrors": {
    "cn_cdn": "https://cdn.icexiv.top/releases/icexiv-craft",
    "github_release": "https://github.com/icexiv/icexiv-craft/releases/download"
  },
  "default_model_id": "craft-rl-v3-unknown-fmt",
  "models": [
    {
      "id": "craft-rl-v1",
      "version": "v1",
      "display_name": "Craft RL v1",
      "summary": "ICXV v1 首版",
      "released_at": "2026-12-28T00:00:00Z",
      "abi_version": 1,
      "format": "icxv",
      "arch": {
        "feature_dim": 128,
        "hidden_dim": 192,
        "num_res_blocks": 3,
        "action_dim": 38,
        "value_heads": 8,
        "param_count": 257518
      },
      "capabilities": ["expert_puct"],
      "sha256": "89c2706bff044cdb38f8a70aff5123ea63cb18fae8145d5271f05e482261bf3a",
      "size_bytes": 522032,
      "filename": "craft-rl-v1.icxv",
      "urls": {
        "cn_cdn": "https://cdn.icexiv.top/releases/icexiv-craft/model-v1/craft-rl-v1.icxv",
        "github_release": "https://github.com/icexiv/icexiv-craft/releases/download/model-v1/craft-rl-v1.icxv"
      },
      "min_app_version": "0.2.0",
      "deprecated": false
    },
    {
      "id": "craft-rl-v1-1230",
      "version": "v1-1230",
      "display_name": "Craft RL v1-1230",
      "summary": "同结构重训热更新",
      "released_at": "2026-12-30T00:00:00Z",
      "abi_version": 1,
      "format": "icxv",
      "arch": {
        "feature_dim": 128,
        "hidden_dim": 192,
        "num_res_blocks": 3,
        "action_dim": 38,
        "value_heads": 8,
        "param_count": 257518
      },
      "capabilities": ["expert_puct"],
      "sha256": "89c2706bff044cdb38f8a70aff5123ea63cb18fae8145d5271f05e482261bf3a",
      "size_bytes": 522032,
      "filename": "craft-rl-v1-1230.icxv",
      "urls": {
        "cn_cdn": "https://cdn.icexiv.top/releases/icexiv-craft/model-v1-1230/craft-rl-v1-1230.icxv",
        "github_release": "https://github.com/icexiv/icexiv-craft/releases/download/model-v1-1230/craft-rl-v1-1230.icxv"
      },
      "min_app_version": "0.2.0",
      "deprecated": false
    },
    {
      "id": "craft-rl-v1.1",
      "version": "v1.1",
      "display_name": "Craft RL v1.1",
      "summary": "同 ABI 架构升级",
      "released_at": "2027-01-10T16:00:00+08:00",
      "abi_version": 1,
      "format": "icxv",
      "arch": {
        "feature_dim": 128,
        "hidden_dim": 256,
        "num_res_blocks": 4,
        "action_dim": 38,
        "value_heads": 38,
        "param_count": 748236
      },
      "capabilities": ["expert_puct"],
      "sha256": "89c2706bff044cdb38f8a70aff5123ea63cb18fae8145d5271f05e482261bf3a",
      "size_bytes": 1512000,
      "filename": "craft-rl-v1.1.icxv",
      "urls": {
        "cn_cdn": "https://cdn.icexiv.top/releases/icexiv-craft/model-v1.1/craft-rl-v1.1.icxv",
        "github_release": "https://github.com/icexiv/icexiv-craft/releases/download/model-v1.1/craft-rl-v1.1.icxv"
      },
      "min_app_version": "0.2.0",
      "deprecated": false
    },
    {
      "id": "craft-rl-v1.1-0115",
      "version": "v1.1-0115",
      "display_name": "Craft RL v1.1-0115",
      "summary": "v1.1 重训热更新",
      "released_at": "2027-01-15T08:00:00Z",
      "abi_version": 1,
      "format": "icxv",
      "arch": {
        "feature_dim": 128,
        "hidden_dim": 256,
        "num_res_blocks": 4,
        "action_dim": 38,
        "value_heads": 38,
        "param_count": 748236
      },
      "capabilities": ["expert_puct"],
      "sha256": "89c2706bff044cdb38f8a70aff5123ea63cb18fae8145d5271f05e482261bf3a",
      "size_bytes": 1512000,
      "filename": "craft-rl-v1.1-0115.icxv",
      "urls": {
        "cn_cdn": "https://cdn.icexiv.top/releases/icexiv-craft/model-v1.1-0115/craft-rl-v1.1-0115.icxv",
        "github_release": "https://github.com/icexiv/icexiv-craft/releases/download/model-v1.1-0115/craft-rl-v1.1-0115.icxv"
      },
      "min_app_version": "0.2.0",
      "deprecated": false
    },
    {
      "id": "craft-rl-v2-future",
      "version": "v2",
      "display_name": "Craft RL v2",
      "summary": "未来 ABI 升级版本",
      "released_at": "2027-02-01T00:00:00Z",
      "abi_version": 2,
      "format": "icxv",
      "arch": {
        "feature_dim": 192,
        "hidden_dim": 256,
        "num_res_blocks": 4,
        "action_dim": 40,
        "value_heads": 38,
        "param_count": 800000
      },
      "capabilities": ["expert_puct"],
      "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
      "size_bytes": 1600000,
      "filename": "craft-rl-v2.icxv",
      "urls": {
        "cn_cdn": "https://cdn.icexiv.top/releases/icexiv-craft/model-v2/craft-rl-v2.icxv",
        "github_release": "https://github.com/icexiv/icexiv-craft/releases/download/model-v2/craft-rl-v2.icxv"
      },
      "min_app_version": "0.3.0",
      "deprecated": false
    },
    {
      "id": "craft-rl-v3-unknown-fmt",
      "version": "v3",
      "display_name": "Craft RL v3 (Future Format)",
      "summary": "未来未知容器格式",
      "released_at": "2027-03-01T00:00:00Z",
      "abi_version": 3,
      "format": "future_bin_v3",
      "arch": {
        "feature_dim": 256,
        "hidden_dim": 256,
        "num_res_blocks": 6,
        "action_dim": 44,
        "value_heads": 38,
        "param_count": 900000
      },
      "capabilities": ["expert_puct"],
      "sha256": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
      "size_bytes": 1800000,
      "filename": "craft-rl-v3.fb3",
      "urls": {
        "cn_cdn": "https://cdn.icexiv.top/releases/icexiv-craft/model-v3/craft-rl-v3.fb3",
        "github_release": "https://github.com/icexiv/icexiv-craft/releases/download/model-v3/craft-rl-v3.fb3"
      },
      "min_app_version": "1.0.0",
      "deprecated": false
    }
  ]
}"#;

    let manifest: ModelManifest = serde_json::from_str(manifest_json)
        .expect("mixed manifest with future ABI and unknown format must parse");
    manifest
        .validate()
        .expect("mixed manifest must pass per-entry forward-compatible validation");

    let all_versions: Vec<&str> = manifest
        .models_by_version_desc()
        .into_iter()
        .map(|m| m.version.as_str())
        .collect();
    assert_eq!(
        all_versions,
        vec!["v3", "v2", "v1.1-0115", "v1.1", "v1-1230", "v1"]
    );

    let compat_versions: Vec<&str> = manifest
        .compatible_models_by_version_desc()
        .into_iter()
        .map(|m| m.version.as_str())
        .collect();
    assert_eq!(
        compat_versions,
        vec!["v2", "v1.1-0115", "v1.1", "v1-1230", "v1"]
    );

    // ABI v2 is compatible with ICXV_MAX_ABI == 2 (and rejected by v0.1.x abi=1 gate),
    // while unknown format v3 is marked IncompatibleAppTooOld per-entry.
    let v2 = manifest.find_model("craft-rl-v2-future").expect("v2");
    assert!(v2.compatibility().is_compatible());
    assert!(!v2.compatibility_against(1).is_compatible());
    assert!(v2.compatibility_against(2).is_compatible());
    let v3 = manifest.find_model("craft-rl-v3-unknown-fmt").expect("v3");
    assert!(!v3.compatibility().is_compatible());

    // When default_model_id is incompatible (unknown format v3), automatic fallback picks
    // the highest compatible version (v2).
    let chosen = manifest
        .default_compatible_model()
        .expect("must pick highest compatible model");
    assert_eq!(chosen.id, "craft-rl-v2-future");
    assert_eq!(chosen.version, "v2");

    // Stale legacy EXPV-only manifest-cache.json on disk is discarded automatically by ModelManager
    let tmp = tempfile::tempdir().expect("tempdir");
    let cache_dir = tmp.path().join("cache");
    std::fs::create_dir_all(&cache_dir).expect("mkdir cache");
    let legacy_cache = r#"{
  "fetched_at": 1999999999,
  "source": "cn_cdn",
  "manifest": {
    "schema_version": 1,
    "generated_at": "2026-12-25T14:30:00Z",
    "base_mirrors": {},
    "default_model_id": "craft-rl-v1",
    "models": [{
      "id": "craft-rl-v1",
      "version": "v1",
      "display_name": "Legacy EXPV",
      "summary": "",
      "released_at": "2026-12-25T14:30:00Z",
      "abi_version": 5,
      "format": "expv",
      "arch": {"feature_dim":64,"hidden_dim":192,"num_res_blocks":3,"action_dim":35,"value_heads":4,"param_count":245415},
      "capabilities": ["expert_puct"],
      "sha256": "c9c7585772ba8d5e7ce2a031f04cba3f3f15683568f04afdd3ea356c2821e36b",
      "size_bytes": 982184,
      "filename": "craft-rl-v1.bin",
      "urls": {},
      "min_app_version": "0.1.0",
      "deprecated": false
    }]
  }
}"#;
    std::fs::write(cache_dir.join("manifest-cache.json"), legacy_cache).expect("write cache");
    let mgr = ModelManager::new(ModelManagerConfig {
        models_dir: tmp.path().join("models"),
        cache_dir,
        ..ModelManagerConfig::default()
    })
    .expect("mgr");
    assert!(
        mgr.load_cached_manifest().is_none(),
        "stale legacy EXPV-only manifest-cache.json must be discarded"
    );

    // Timezone offset normalization sanity check: +08:00 equals Z - 8h.
    assert_eq!(
        rl_models::parse_rfc3339_utc("2027-01-10T16:00:00+08:00"),
        rl_models::parse_rfc3339_utc("2027-01-10T08:00:00Z")
    );
}

#[test]
fn legacy_models_dir_fallback_preserves_existing_icxv_weights_and_prefers_local_data_for_new_installs()
 {
    let tmp = tempfile::tempdir().expect("tempdir");
    let preferred = tmp.path().join("local_data").join("models");
    let legacy = tmp.path().join("roaming_config").join("models");

    // 1. Fresh install (neither directory exists) -> prefers new data_local_dir.
    assert_eq!(
        rl_models::resolve_models_dir_with_legacy_fallback(
            Some(preferred.clone()),
            Some(legacy.clone())
        ),
        Some(preferred.clone())
    );

    // 2. Legacy dir exists but only contains non-.icxv files (e.g. stale manifest.json / .bin)
    //    -> still migrates cleanly to new data_local_dir.
    std::fs::create_dir_all(legacy.join("old-expv")).expect("mkdir legacy");
    std::fs::write(legacy.join("old-expv").join("craft-rl-v1.bin"), b"EXPV").expect("write bin");
    assert_eq!(
        rl_models::resolve_models_dir_with_legacy_fallback(
            Some(preferred.clone()),
            Some(legacy.clone())
        ),
        Some(preferred.clone())
    );

    // 3. Legacy dir contains a managed `<model-id>/*.icxv` checkpoint while preferred does not
    //    -> seamlessly falls back to legacy dir so existing users keep their downloaded models.
    std::fs::create_dir_all(legacy.join("craft-rl-v1")).expect("mkdir legacy model");
    std::fs::write(
        legacy.join("craft-rl-v1").join("craft-rl-v1.icxv"),
        make_synthetic_icxv_v1_bytes(16, 1),
    )
    .expect("write legacy icxv");
    assert_eq!(
        rl_models::resolve_models_dir_with_legacy_fallback(
            Some(preferred.clone()),
            Some(legacy.clone())
        ),
        Some(legacy.clone())
    );

    // 4. Once preferred data_local_dir also holds an `.icxv` model -> switches to preferred.
    std::fs::create_dir_all(preferred.join("craft-rl-v1")).expect("mkdir preferred model");
    std::fs::write(
        preferred.join("craft-rl-v1").join("craft-rl-v1.icxv"),
        make_synthetic_icxv_v1_bytes(16, 1),
    )
    .expect("write preferred icxv");
    assert_eq!(
        rl_models::resolve_models_dir_with_legacy_fallback(
            Some(preferred.clone()),
            Some(legacy.clone())
        ),
        Some(preferred.clone())
    );

    // 5. Top-level legacy `*.icxv` also triggers fallback when preferred is empty.
    let preferred_empty = tmp.path().join("local_data_empty").join("models");
    let legacy_flat = tmp.path().join("roaming_flat").join("models");
    std::fs::create_dir_all(&legacy_flat).expect("mkdir flat legacy");
    std::fs::write(
        legacy_flat.join("craft-rl-v1.icxv"),
        make_synthetic_icxv_v1_bytes(16, 1),
    )
    .expect("write flat legacy icxv");
    assert_eq!(
        rl_models::resolve_models_dir_with_legacy_fallback(
            Some(preferred_empty),
            Some(legacy_flat.clone())
        ),
        Some(legacy_flat)
    );

    // 6. Identical preferred & legacy paths (e.g. macOS) resolve cleanly without error.
    assert_eq!(
        rl_models::resolve_models_dir_with_legacy_fallback(
            Some(preferred.clone()),
            Some(preferred.clone())
        ),
        Some(preferred)
    );
}

#[test]
fn model_entry_optional_summary_and_notes_url_deserialization_and_serialization() {
    let manifest_json = r#"{
  "schema_version": 1,
  "generated_at": "2027-01-01T00:00:00Z",
  "base_mirrors": {
    "cn_cdn": "https://cdn.icexiv.top/releases/icexiv-craft",
    "github_release": "https://github.com/icexiv/icexiv-craft/releases/download"
  },
  "default_model_id": "craft-rl-v1-1231",
  "models": [
    {
      "id": "craft-rl-v1-1231",
      "version": "v1-1231",
      "display_name": "Craft RL v1-1231",
      "summary": "默认通用模型：改善强韧状态与高难配方表现。",
      "notes_url": "https://craft.icexiv.top/docs/models/v1#v1-1231",
      "released_at": "2026-12-31T01:45:00Z",
      "abi_version": 1,
      "format": "icxv",
      "arch": {
        "feature_dim": 128,
        "hidden_dim": 192,
        "num_res_blocks": 3,
        "action_dim": 38,
        "value_heads": 8,
        "param_count": 257518
      },
      "capabilities": ["expert_puct"],
      "sha256": "609ab4ae67c7cbeb361bc010d4bcb33fe4b1e76573232878f16b5dc8a2526882",
      "size_bytes": 522032,
      "filename": "craft-rl-v1-1231.icxv",
      "urls": {
        "cn_cdn": "https://cdn.icexiv.top/releases/icexiv-craft/model-v1-1231/craft-rl-v1-1231.icxv",
        "github_release": "https://github.com/icexiv/icexiv-craft/releases/download/model-v1-1231/craft-rl-v1-1231.icxv"
      },
      "min_app_version": "0.1.0",
      "deprecated": false
    },
    {
      "id": "craft-rl-v1",
      "version": "v1",
      "display_name": "Craft RL v1",
      "released_at": "2026-12-27T21:35:00Z",
      "abi_version": 1,
      "format": "icxv",
      "arch": {
        "feature_dim": 128,
        "hidden_dim": 192,
        "num_res_blocks": 3,
        "action_dim": 38,
        "value_heads": 8,
        "param_count": 257518
      },
      "capabilities": ["expert_puct"],
      "sha256": "89c2706bff044cdb38f8a70aff5123ea63cb18fae8145d5271f05e482261bf3a",
      "size_bytes": 522032,
      "filename": "craft-rl-v1.icxv",
      "urls": {
        "cn_cdn": "https://cdn.icexiv.top/releases/icexiv-craft/model-v1/craft-rl-v1.icxv",
        "github_release": "https://github.com/icexiv/icexiv-craft/releases/download/model-v1/craft-rl-v1.icxv"
      },
      "min_app_version": "0.1.0",
      "deprecated": false
    },
    {
      "id": "craft-rl-v1-1220",
      "version": "v1-1220",
      "display_name": "Craft RL v1-1220",
      "summary": "   ",
      "notes_url": "http://insecure.example.com/report",
      "released_at": "2026-12-20T00:00:00Z",
      "abi_version": 1,
      "format": "icxv",
      "arch": {
        "feature_dim": 128,
        "hidden_dim": 192,
        "num_res_blocks": 3,
        "action_dim": 38,
        "value_heads": 8,
        "param_count": 257518
      },
      "capabilities": ["expert_puct"],
      "sha256": "89c2706bff044cdb38f8a70aff5123ea63cb18fae8145d5271f05e482261bf3a",
      "size_bytes": 522032,
      "filename": "craft-rl-v1-1220.icxv",
      "urls": {},
      "min_app_version": "0.1.0",
      "deprecated": true
    }
  ]
}"#;

    let manifest: ModelManifest =
        serde_json::from_str(manifest_json).expect("manifest with/without optional fields parses");
    manifest.validate().expect("manifest passes validation");

    let with_fields = manifest
        .find_model("craft-rl-v1-1231")
        .expect("entry with summary and notes_url");
    assert_eq!(
        with_fields.summary.as_deref(),
        Some("默认通用模型：改善强韧状态与高难配方表现。")
    );
    assert_eq!(
        with_fields.summary_text(),
        Some("默认通用模型：改善强韧状态与高难配方表现。")
    );
    assert_eq!(
        with_fields.notes_url.as_deref(),
        Some("https://craft.icexiv.top/docs/models/v1#v1-1231")
    );
    assert_eq!(
        with_fields.https_notes_url(),
        Some("https://craft.icexiv.top/docs/models/v1#v1-1231")
    );

    let without_fields = manifest
        .find_model("craft-rl-v1")
        .expect("legacy entry omitting summary and notes_url");
    assert_eq!(without_fields.summary, None);
    assert_eq!(without_fields.notes_url, None);
    assert_eq!(without_fields.summary_text(), None);
    assert_eq!(without_fields.https_notes_url(), None);

    // Omitted Option::None fields must not be serialized as null.
    let serialized_without =
        serde_json::to_value(without_fields).expect("serialize entry without optional fields");
    let obj_without = serialized_without.as_object().expect("json object");
    assert!(!obj_without.contains_key("summary"));
    assert!(!obj_without.contains_key("notes_url"));

    // Blank summary and non-HTTPS notes_url are filtered out by UI helpers.
    let sanitized = manifest
        .find_model("craft-rl-v1-1220")
        .expect("entry with blank summary and http notes_url");
    assert_eq!(sanitized.summary_text(), None);
    assert_eq!(sanitized.https_notes_url(), None);

    // Committed repo manifest parses and exposes both summary and HTTPS notes_url.
    let repo_raw = include_str!("../../../models/manifest.json");
    let repo_manifest: ModelManifest =
        serde_json::from_str(repo_raw).expect("parse committed models/manifest.json");
    repo_manifest
        .validate()
        .expect("committed models/manifest.json is valid");
    let repo_v1 = repo_manifest.find_model("craft-rl-v1").expect("v1");
    let repo_1231 = repo_manifest
        .find_model("craft-rl-v1-1231")
        .expect("v1-1231");
    assert!(repo_v1.summary_text().is_some());
    assert_eq!(
        repo_v1.https_notes_url(),
        Some("https://craft.icexiv.top/docs/models/v1")
    );
    assert!(repo_1231.summary_text().is_some());
    assert_eq!(
        repo_1231.https_notes_url(),
        Some("https://craft.icexiv.top/docs/models/v1#v1-1231")
    );
}

fn make_synthetic_icxv_v2_bytes() -> Vec<u8> {
    use craft_rl::{
        AfterstateActivation, AfterstateFeatureVersion, AfterstateNnue, HybridSearchDefaults,
        IcxvCheckpointV2, NNUE_H2_DIM_V21, PiTiny, WeightDtype,
    };

    let value = AfterstateNnue::new_random_with_arch(
        AfterstateFeatureVersion::V2_1,
        NNUE_H2_DIM_V21,
        AfterstateActivation::LeakyRelu,
        true,
        true,
        2027,
    );
    let policy = PiTiny::new_random(2029);
    let ckpt = IcxvCheckpointV2::from_models(
        &value,
        Some(&policy),
        WeightDtype::Fp16,
        HybridSearchDefaults::default(),
        Some(r#"{"abi_version":2,"note":"rl-models-test"}"#.to_string()),
    )
    .expect("build synthetic abi=2 checkpoint");
    ckpt.to_bytes().expect("encode abi=2 bytes")
}

#[test]
fn icxv_v2_download_import_and_dual_abi_hot_swap_roundtrip() {
    let v1_bytes = make_synthetic_icxv_v1_bytes(16, 1);
    let v2_bytes = make_synthetic_icxv_v2_bytes();
    let v2_sha = sha256_hex(&v2_bytes);
    let v2_ckpt = craft_rl::IcxvCheckpointV2::from_bytes(&v2_bytes).expect("parse v2");
    let v2_fnv = format!("{:016x}", v2_ckpt.fnv1a_64);

    let mut routes = HashMap::new();
    routes.insert(
        "/cn/model-v2/craft-rl-v2.icxv".to_string(),
        MockRoute {
            status: 200,
            body: v2_bytes.clone(),
        },
    );
    let server = MockHttpServer::start(routes);

    let entry_v2 = rl_models::ModelEntry {
        id: "craft-rl-v2".to_string(),
        version: "v2".to_string(),
        display_name: "Craft RL v2 (Route4 V_as+PiTiny · ICXV v2 FP16 · 38 动作)".to_string(),
        summary: Some("Synthetic v2".to_string()),
        notes_url: Some("https://craft.icexiv.top/docs/models/v2".to_string()),
        released_at: "2027-01-02T00:00:00Z".to_string(),
        abi_version: 2,
        format: "icxv".to_string(),
        arch: craft_rl::ModelArch::from_icxv_v2(&v2_ckpt),
        capabilities: ModelCapabilities::from_icxv_abi_version(2),
        sha256: v2_sha.clone(),
        fnv1a_64: Some(v2_fnv),
        size_bytes: v2_bytes.len() as u64,
        filename: "craft-rl-v2.icxv".to_string(),
        urls: rl_models::ModelUrls {
            cn_cdn: Some(format!("{}/cn/model-v2/craft-rl-v2.icxv", server.base_url)),
            github_release: None,
        },
        benchmarks: Default::default(),
        min_app_version: "0.2.0".to_string(),
        deprecated: false,
    };
    assert!(entry_v2.compatibility().is_compatible());

    let tmp = tempfile::tempdir().expect("tempdir");
    let mgr = ModelManager::new(ModelManagerConfig {
        models_dir: tmp.path().join("models"),
        cache_dir: tmp.path().join("cache"),
        dev_rl_dir: None,
        manifest_endpoints: vec![],
        allow_insecure_http: true,
        ..ModelManagerConfig::default()
    })
    .expect("create manager");

    // 1. Download & verify abi=2 via mock mirror
    let (installed_v2, src) = mgr
        .download_and_install(&entry_v2, |_| {})
        .expect("download & install abi=2");
    assert_eq!(src, MirrorSource::CnCdn);
    assert_eq!(installed_v2.abi_version, 2);
    assert_eq!(installed_v2.metadata.feature_dim, 296);
    assert_eq!(installed_v2.metadata.hidden_dim, 256);
    assert_eq!(installed_v2.metadata.num_value_heads, 2);
    assert_eq!(installed_v2.metadata.num_params, 125_867);
    assert_eq!(
        mgr.resolve_local_file_for_entry(&entry_v2),
        Some(installed_v2.path.clone())
    );

    // 2. Local import of both v1 and v2 checkpoints
    let v1_path = tmp.path().join("craft-rl-v1.icxv");
    std::fs::write(&v1_path, &v1_bytes).expect("write v1");
    let imported_v1 = mgr.import_local_file(&v1_path).expect("import v1");
    assert_eq!(imported_v1.abi_version, 1);

    let imported_v2 = mgr
        .import_local_file(&installed_v2.path)
        .expect("import v2");
    assert_eq!(imported_v2.abi_version, 2);
    assert_eq!(imported_v2.sha256, v2_sha);

    // 3. Hot-swap v1 -> v2 -> v1 in ActiveModelStore
    let store = ActiveModelStore::new();
    let loaded_v1 = store.hot_swap_installed(&imported_v1).expect("swap v1");
    assert_eq!(loaded_v1.abi_version, 1);
    assert!(loaded_v1.v1_evaluator().is_some());
    assert!(loaded_v1.v2_hybrid().is_none());

    let loaded_v2 = store.hot_swap_installed(&installed_v2).expect("swap v2");
    assert_eq!(loaded_v2.abi_version, 2);
    assert!(loaded_v2.v1_evaluator().is_none());
    assert!(loaded_v2.v2_hybrid().is_some());
    assert_eq!(
        store.current_handle().map(|h| h.abi_version()),
        Some(craft_rl::ICXV_ABI_VERSION_V2)
    );

    let loaded_v1_again = store
        .hot_swap_installed(&imported_v1)
        .expect("swap back v1");
    assert_eq!(loaded_v1_again.abi_version, 1);
    assert!(loaded_v1_again.v1_evaluator().is_some());

    // 4. Default weights candidates probe craft-rl-v2.icxv before v1-1231 and v1
    let candidates = rl_models::default_rl_weights_candidates();
    let pos_v2 = candidates
        .iter()
        .position(|p| p.file_name().and_then(|n| n.to_str()) == Some("craft-rl-v2.icxv"))
        .expect("craft-rl-v2.icxv in candidates");
    let pos_v1_1231 = candidates
        .iter()
        .position(|p| p.file_name().and_then(|n| n.to_str()) == Some("craft-rl-v1-1231.icxv"))
        .expect("craft-rl-v1-1231.icxv in candidates");
    let pos_v1 = candidates
        .iter()
        .position(|p| p.file_name().and_then(|n| n.to_str()) == Some("craft-rl-v1.icxv"))
        .expect("craft-rl-v1.icxv in candidates");
    assert!(pos_v2 < pos_v1_1231 && pos_v1_1231 < pos_v1);
}
