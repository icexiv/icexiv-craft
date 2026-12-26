use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;

use craft_rl::{
    ResMlpModel, WEIGHTS_FORMAT_VERSION_V1, WEIGHTS_FORMAT_VERSION_V3, WEIGHTS_FORMAT_VERSION_V4,
    WEIGHTS_FORMAT_VERSION_V5,
};
use rl_models::{
    APP_MAX_ABI, ActiveModelStore, CompatibilityStatus, MirrorSource, ModelCapabilities,
    ModelCapability, ModelError, ModelManager, ModelManagerConfig, ModelManifest, sha256_hex,
};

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

fn make_manifest_json(base_url: &str, v6_bytes: &[u8], tampered_sha: bool) -> String {
    let sha = if tampered_sha {
        "0".repeat(64)
    } else {
        sha256_hex(v6_bytes)
    };
    format!(
        r#"{{
  "schema_version": 1,
  "generated_at": "2026-12-25T00:00:00Z",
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
      "summary": "64d/35a/4h",
      "released_at": "2026-12-25T14:30:00Z",
      "abi_version": 5,
      "format": "expv",
      "arch": {{
        "feature_dim": 64,
        "hidden_dim": 16,
        "num_res_blocks": 1,
        "action_dim": 35,
        "value_heads": 4,
        "param_count": 2000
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
      "filename": "craft-rl-v1.bin",
      "urls": {{
        "cn_cdn": "{base_url}/cn/v1/craft-rl-v1.bin",
        "github_release": "{base_url}/gh/v1/craft-rl-v1.bin"
      }},
      "min_app_version": "0.1.0",
      "deprecated": false
    }},
    {{
      "id": "craft-rl-v99-future",
      "version": "v99",
      "display_name": "Future ABI v99",
      "summary": "Requires newer client",
      "released_at": "2028-01-01T00:00:00Z",
      "abi_version": 99,
      "format": "expv",
      "arch": {{
        "feature_dim": 128,
        "hidden_dim": 256,
        "num_res_blocks": 4,
        "action_dim": 40,
        "value_heads": 6,
        "param_count": 500000
      }},
      "capabilities": [
        "expert_puct",
        "brand_new_quantum_capability"
      ],
      "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
      "size_bytes": 123456,
      "filename": "craft-rl-v99.bin",
      "urls": {{
        "cn_cdn": "{base_url}/cn/v99/craft-rl-v99.bin",
        "github_release": "{base_url}/gh/v99/craft-rl-v99.bin"
      }},
      "min_app_version": "2.0.0",
      "deprecated": false
    }}
  ]
}}"#,
        v6_bytes.len()
    )
}

#[test]
fn manifest_fallback_download_verify_and_hot_swap() {
    let v6_bytes = ResMlpModel::zeros_with_version(WEIGHTS_FORMAT_VERSION_V5, 16, 1).to_bytes();

    // Start server with broken CN endpoints and healthy GitHub endpoints.
    let mut routes = HashMap::new();
    routes.insert(
        "/cn/manifest.json".to_string(),
        MockRoute {
            status: 503,
            body: b"cn down".to_vec(),
        },
    );
    routes.insert(
        "/cn/v1/craft-rl-v1.bin".to_string(),
        MockRoute {
            status: 502,
            body: b"bad gateway".to_vec(),
        },
    );
    routes.insert(
        "/gh/v1/craft-rl-v1.bin".to_string(),
        MockRoute {
            status: 200,
            body: v6_bytes.clone(),
        },
    );

    // Reserve port first via server, then inject exact manifest with its URL.
    let server_bin = MockHttpServer::start(routes);
    let manifest_str = make_manifest_json(&server_bin.base_url, &v6_bytes, false);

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

    // 1. Manifest fetch falls back from CN (503) to GitHub (200)
    let fetched = mgr.fetch_manifest(true).expect("fetch manifest");
    assert_eq!(fetched.source, MirrorSource::Github);
    assert!(!fetched.from_cache);

    // 2. Subsequent non-forced call hits cache
    let cached = mgr.fetch_manifest(false).expect("cached manifest");
    assert!(cached.from_cache);

    // 3. Future ABI v99 entry parses cleanly, reports IncompatibleAppTooOld, and refuses download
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

    // 4. Compatible v1 downloads via GitHub fallback after CN 502, verifies SHA-256 + EXPV, and hot-swaps!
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
    assert_eq!(installed.abi_version, 5);
    assert!(installed.capabilities.supports_step_penalty_slider());
    assert!(installed.capabilities.supports_expected_steps());

    let store = ActiveModelStore::new();
    let loaded = store.hot_swap_installed(&installed).expect("hot swap");
    assert_eq!(loaded.abi_version, 5);
    assert!(store.current_capabilities().supports_auto_speed_mode());
}

#[test]
fn tampered_sha256_is_rejected_without_installing() {
    let v6_bytes = ResMlpModel::zeros_with_version(WEIGHTS_FORMAT_VERSION_V5, 16, 1).to_bytes();
    let mut routes = HashMap::new();
    routes.insert(
        "/cn/v1/craft-rl-v1.bin".to_string(),
        MockRoute {
            status: 200,
            body: v6_bytes.clone(),
        },
    );
    routes.insert(
        "/gh/v1/craft-rl-v1.bin".to_string(),
        MockRoute {
            status: 200,
            body: v6_bytes.clone(),
        },
    );
    let server = MockHttpServer::start(routes);
    let manifest: ModelManifest =
        serde_json::from_str(&make_manifest_json(&server.base_url, &v6_bytes, true))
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
fn legacy_abi_capabilities_and_local_import_gating() {
    let c1 = ModelCapabilities::from_abi_version(WEIGHTS_FORMAT_VERSION_V1);
    assert!(!c1.supports_unified_utility());
    assert!(!c1.supports_splendorous_175());
    assert!(!c1.supports_cosmic_steady_hand());
    assert!(!c1.supports_step_penalty_slider());
    assert!(!c1.supports_expected_steps());

    let c3 = ModelCapabilities::from_abi_version(WEIGHTS_FORMAT_VERSION_V3);
    assert!(c3.supports_unified_utility());
    assert!(c3.supports_splendorous_175());
    assert!(!c3.supports_cosmic_steady_hand());
    assert!(!c3.supports_step_penalty_slider());

    let c4 = ModelCapabilities::from_abi_version(WEIGHTS_FORMAT_VERSION_V4);
    assert!(c4.supports_cosmic_steady_hand());
    assert!(!c4.supports_step_penalty_slider());
    assert!(!c4.supports_expected_steps());

    let tmp = tempfile::tempdir().expect("tempdir");
    let local_v4 = tmp.path().join("local_v4.bin");
    std::fs::write(
        &local_v4,
        ResMlpModel::zeros_with_version(WEIGHTS_FORMAT_VERSION_V4, 16, 1).to_bytes(),
    )
    .expect("write local v4");

    let mgr = ModelManager::new(ModelManagerConfig {
        models_dir: tmp.path().join("models"),
        cache_dir: tmp.path().join("cache"),
        ..ModelManagerConfig::default()
    })
    .expect("mgr");
    let imported = mgr.import_local_file(&local_v4).expect("import local v4");
    assert_eq!(imported.abi_version, 4);
    assert!(imported.capabilities.supports_cosmic_steady_hand());
    assert!(!imported.capabilities.supports_step_penalty_slider());

    let store = ActiveModelStore::new();
    store
        .hot_swap_installed(&imported)
        .expect("hot swap local v4");
    assert!(!store.current_capabilities().supports_step_penalty_slider());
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
        rl_models::default_cn_release_url("model-v1", "craft-rl-v1.bin").as_deref(),
        Some("https://cdn.icexiv.top/releases/icexiv-craft/model-v1/craft-rl-v1.bin")
    );
    assert_eq!(
        rl_models::default_cn_release_url("model-v1-1226", "craft-rl-v1.bin").as_deref(),
        Some("https://cdn.icexiv.top/releases/icexiv-craft/model-v1-1226/craft-rl-v1.bin")
    );
    assert_eq!(
        rl_models::default_cn_release_url("model-v1.1", "craft-rl-v1.1.bin").as_deref(),
        Some("https://cdn.icexiv.top/releases/icexiv-craft/model-v1.1/craft-rl-v1.1.bin")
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
fn two_segment_and_date_suffix_versions_sort_by_released_at_across_years_and_gate_by_abi() {
    let manifest_json = r#"{
  "schema_version": 1,
  "generated_at": "2027-01-15T08:00:00Z",
  "base_mirrors": {
    "cn_cdn": "https://cdn.icexiv.top/releases/icexiv-craft",
    "github_release": "https://github.com/icexiv/icexiv-craft/releases/download"
  },
  "default_model_id": "craft-rl-v2-future",
  "models": [
    {
      "id": "craft-rl-v1-dec",
      "version": "v1-1226",
      "display_name": "Craft RL v1 (2026-12-26)",
      "summary": "年底纯性能迭代",
      "released_at": "2026-12-26T14:30:00Z",
      "abi_version": 5,
      "format": "expv",
      "arch": {
        "feature_dim": 64,
        "hidden_dim": 192,
        "num_res_blocks": 3,
        "action_dim": 35,
        "value_heads": 4,
        "param_count": 245415
      },
      "capabilities": ["expert_puct"],
      "sha256": "c9c7585772ba8d5e7ce2a031f04cba3f3f15683568f04afdd3ea356c2821e36b",
      "size_bytes": 982184,
      "filename": "craft-rl-v1.bin",
      "urls": {
        "cn_cdn": "https://cdn.icexiv.top/releases/icexiv-craft/model-v1-1226/craft-rl-v1.bin",
        "github_release": "https://github.com/icexiv/icexiv-craft/releases/download/model-v1-1226/craft-rl-v1.bin"
      },
      "min_app_version": "0.1.0",
      "deprecated": false
    },
    {
      "id": "craft-rl-v1",
      "version": "v1",
      "display_name": "Craft RL v1",
      "summary": "公开首版",
      "released_at": "2026-12-25T14:30:00Z",
      "abi_version": 5,
      "format": "expv",
      "arch": {
        "feature_dim": 64,
        "hidden_dim": 192,
        "num_res_blocks": 3,
        "action_dim": 35,
        "value_heads": 4,
        "param_count": 245415
      },
      "capabilities": ["expert_puct"],
      "sha256": "c9c7585772ba8d5e7ce2a031f04cba3f3f15683568f04afdd3ea356c2821e36b",
      "size_bytes": 982184,
      "filename": "craft-rl-v1.bin",
      "urls": {
        "cn_cdn": "https://cdn.icexiv.top/releases/icexiv-craft/model-v1/craft-rl-v1.bin",
        "github_release": "https://github.com/icexiv/icexiv-craft/releases/download/model-v1/craft-rl-v1.bin"
      },
      "min_app_version": "0.1.0",
      "deprecated": false
    },
    {
      "id": "craft-rl-v1-jan",
      "version": "v1-0115",
      "display_name": "Craft RL v1 (2027-01-15)",
      "summary": "跨年纯性能迭代",
      "released_at": "2027-01-15T08:00:00Z",
      "abi_version": 5,
      "format": "expv",
      "arch": {
        "feature_dim": 64,
        "hidden_dim": 192,
        "num_res_blocks": 3,
        "action_dim": 35,
        "value_heads": 4,
        "param_count": 245415
      },
      "capabilities": ["expert_puct"],
      "sha256": "c9c7585772ba8d5e7ce2a031f04cba3f3f15683568f04afdd3ea356c2821e36b",
      "size_bytes": 982184,
      "filename": "craft-rl-v1.bin",
      "urls": {
        "cn_cdn": "https://cdn.icexiv.top/releases/icexiv-craft/model-v1-0115/craft-rl-v1.bin",
        "github_release": "https://github.com/icexiv/icexiv-craft/releases/download/model-v1-0115/craft-rl-v1.bin"
      },
      "min_app_version": "0.1.0",
      "deprecated": false
    },
    {
      "id": "craft-rl-v1.1",
      "version": "v1.1",
      "display_name": "Craft RL v1.1",
      "summary": "同 ABI 小版本更新",
      "released_at": "2027-01-10T16:00:00+08:00",
      "abi_version": 5,
      "format": "expv",
      "arch": {
        "feature_dim": 64,
        "hidden_dim": 192,
        "num_res_blocks": 3,
        "action_dim": 35,
        "value_heads": 4,
        "param_count": 245415
      },
      "capabilities": ["expert_puct"],
      "sha256": "c9c7585772ba8d5e7ce2a031f04cba3f3f15683568f04afdd3ea356c2821e36b",
      "size_bytes": 982184,
      "filename": "craft-rl-v1.1.bin",
      "urls": {
        "cn_cdn": "https://cdn.icexiv.top/releases/icexiv-craft/model-v1.1/craft-rl-v1.1.bin",
        "github_release": "https://github.com/icexiv/icexiv-craft/releases/download/model-v1.1/craft-rl-v1.1.bin"
      },
      "min_app_version": "0.1.0",
      "deprecated": false
    },
    {
      "id": "craft-rl-v2-future",
      "version": "v2",
      "display_name": "Craft RL v2",
      "summary": "未来 ABI 升级版本",
      "released_at": "2027-02-01T00:00:00Z",
      "abi_version": 6,
      "format": "expv",
      "arch": {
        "feature_dim": 72,
        "hidden_dim": 192,
        "num_res_blocks": 3,
        "action_dim": 36,
        "value_heads": 4,
        "param_count": 260000
      },
      "capabilities": ["expert_puct"],
      "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
      "size_bytes": 1024000,
      "filename": "craft-rl-v2.bin",
      "urls": {
        "cn_cdn": "https://cdn.icexiv.top/releases/icexiv-craft/model-v2/craft-rl-v2.bin",
        "github_release": "https://github.com/icexiv/icexiv-craft/releases/download/model-v2/craft-rl-v2.bin"
      },
      "min_app_version": "0.2.0",
      "deprecated": false
    }
  ]
}"#;

    let manifest: ModelManifest = serde_json::from_str(manifest_json)
        .expect("manifest with two-segment & -MMDD versions must parse");
    manifest.validate().expect("manifest must pass validation");

    // All models sorted strictly by released_at UTC timestamp descending (never by version string).
    let all_versions: Vec<&str> = manifest
        .models_by_released_at_desc()
        .into_iter()
        .map(|m| m.version.as_str())
        .collect();
    assert_eq!(all_versions, vec!["v2", "v1-0115", "v1.1", "v1-1226", "v1"]);

    // Cross-year verification: v1-0115 (2027-01-15) MUST precede v1-1226 (2026-12-26)
    // even though "v1-0115" < "v1-1226" lexicographically.
    let compat_versions: Vec<&str> = manifest
        .compatible_models_by_released_at_desc()
        .into_iter()
        .map(|m| m.version.as_str())
        .collect();
    assert_eq!(compat_versions, vec!["v1-0115", "v1.1", "v1-1226", "v1"]);

    // Compatibility gating strictly checks abi_version <= APP_MAX_ABI, not version string.
    let v2 = manifest.find_model("craft-rl-v2-future").expect("v2");
    assert!(!v2.compatibility().is_compatible());
    assert!(v2.compatibility_against(6).is_compatible());

    // When default_model_id is incompatible (ABI 6 > APP_MAX_ABI), automatic fallback picks
    // the newest compatible model by released_at (v1-0115 from 2027-01-15, NOT v1-1226).
    let chosen = manifest
        .default_compatible_model()
        .expect("must pick latest compatible model");
    assert_eq!(chosen.id, "craft-rl-v1-jan");
    assert_eq!(chosen.version, "v1-0115");

    // Timezone offset normalization sanity check: +08:00 equals Z - 8h.
    assert_eq!(
        rl_models::parse_rfc3339_utc("2027-01-10T16:00:00+08:00"),
        rl_models::parse_rfc3339_utc("2027-01-10T08:00:00Z")
    );
}
