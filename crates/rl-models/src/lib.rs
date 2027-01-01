#![forbid(unsafe_code)]

//! Decoupled RL model registry, manifest v1 client, dual-mirror verifier, and atomic hot-swap store.
//!
//! Endpoints:
//! - Primary CN manifest: `https://icexiv.top/downloads/icexiv-craft-rl.json`
//! - Primary CN release mirror prefix: `https://cdn.icexiv.top/releases/icexiv-craft/<tag>/<filename>`
//! - GitHub raw fallback manifest: `https://raw.githubusercontent.com/icexiv/icexiv-craft/main/models/manifest.json`
//! - GitHub release download prefix: `https://github.com/icexiv/icexiv-craft/releases/download/<tag>/<filename>`

use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub use craft_rl::{
    APP_MAX_ABI, BaseMirrors, CANONICAL_FORMAT, CompatibilityStatus,
    DEFAULT_CN_CDN_BASE as DEFAULT_CN_CDN_BASE_URL, DEFAULT_GITHUB_RELEASE_BASE, HybridV2Model,
    ICXV_ABI_VERSION_V1, ICXV_ABI_VERSION_V2, ICXV_FORMAT, ICXV_MAX_ABI, MANIFEST_SCHEMA_VERSION,
    MAX_MANIFEST_BYTES, MAX_MODEL_BYTES, MODEL_RELEASE_TAG_PREFIX, ManifestValidationError,
    ModelArch, ModelBenchmarks, ModelCapabilities, ModelCapability, ModelEntry, ModelManifest,
    ModelUrls, ModelVersion, RlModelHandle, check_icxv_version_abi_gate,
    compare_models_by_released_at_desc, compare_models_by_version_desc, is_safe_token,
    is_valid_sha256, model_version_from_release_tag, parse_model_release_tag, parse_model_version,
    parse_rfc3339_utc, release_tag_from_model_version, validate_model_release_tag,
    validate_model_version,
};
use craft_rl::{
    ICXV_MAGIC, IcxvCheckpoint, IcxvCheckpointV2, IcxvModel, MlpPolicyValueEvaluator,
    RlModelMetadata,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

/// Primary domestic manifest endpoint (`icexiv.top/downloads/icexiv-craft-rl.json`).
pub const DEFAULT_CN_MANIFEST_URL: &str = "https://icexiv.top/downloads/icexiv-craft-rl.json";

/// Fallback GitHub raw manifest endpoint (`icexiv/icexiv-craft` `models/manifest.json`).
pub const DEFAULT_GITHUB_MANIFEST_URL: &str =
    "https://raw.githubusercontent.com/icexiv/icexiv-craft/main/models/manifest.json";

/// Optional environment variable pointing at a local `icexiv-craft` (or legacy `icexiv-craft-rl`) root for offline development.
pub const DEV_RL_DIR_ENV_VAR: &str = "ICEXIV_CRAFT_RL_DIR";

/// Optional environment variable overriding the managed models directory.
pub const MODELS_DIR_ENV_VAR: &str = "ICEXIV_CRAFT_HELPER_MODELS_DIR";

/// Default polling interval for [`RlWeightsWatcher`].
pub const DEFAULT_WEIGHTS_POLL_INTERVAL: Duration = Duration::from_secs(3);

/// Build the 1:1 symmetric `cdn.icexiv.top` release URL for a tag and filename.
pub fn default_cn_release_url(tag: &str, filename: &str) -> Option<String> {
    if !is_safe_token(tag) || !is_safe_token(filename) {
        return None;
    }
    Some(format!("{DEFAULT_CN_CDN_BASE_URL}/{tag}/{filename}"))
}

/// Default manifest cache TTL (6 hours).
pub const MANIFEST_CACHE_TTL_SECS: u64 = 6 * 60 * 60;

#[derive(Debug, Error)]
pub enum ModelError {
    #[error("不支持的模型清单 schema_version: {0}")]
    UnsupportedSchema(u32),
    #[error("模型清单无效: {0}")]
    InvalidManifest(String),
    #[error("不安全的下载链接（要求 https://）: {0}")]
    InsecureUrl(String),
    #[error("网络请求失败: {0}")]
    Network(String),
    #[error("模型文件体积超出上限或与清单不匹配: 期望 {expected} bytes，实际 {actual} bytes")]
    SizeMismatch { expected: u64, actual: u64 },
    #[error("模型 SHA-256 校验失败: 期望 {expected}，实际 {actual}")]
    ChecksumMismatch { expected: String, actual: String },
    #[error(
        "模型 ABI 版本 {abi_version} 高于当前客户端支持上限 ({max_supported})，需升级客户端至 >= {required_app_version}"
    )]
    IncompatibleAbi {
        abi_version: u32,
        max_supported: u32,
        required_app_version: String,
    },
    #[error("ICXV 权重文件解析或校验和失败: {0}")]
    InvalidWeights(String),
    #[error("下载已取消")]
    DownloadCancelled,
    #[error("文件系统 I/O 错误: {0}")]
    Io(String),
}

impl From<ManifestValidationError> for ModelError {
    fn from(err: ManifestValidationError) -> Self {
        match err {
            ManifestValidationError::UnsupportedSchema(v) => Self::UnsupportedSchema(v),
            ManifestValidationError::InvalidManifest(msg) => Self::InvalidManifest(msg),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MirrorSource {
    CnCdn,
    Github,
}

impl MirrorSource {
    pub fn label(self) -> &'static str {
        match self {
            Self::CnCdn => "国内镜像 (cdn.icexiv.top)",
            Self::Github => "GitHub Release",
        }
    }
}

fn is_cargo_test_process() -> bool {
    if cfg!(test) || std::env::var_os("CARGO_TARGET_TMPDIR").is_some() {
        return true;
    }
    std::env::current_exe()
        .ok()
        .and_then(|p| p.file_stem().map(|s| s.to_string_lossy().into_owned()))
        .is_some_and(|stem| {
            stem.rsplit_once('-').is_some_and(|(_, suffix)| {
                suffix.len() == 16 && suffix.bytes().all(|b| b.is_ascii_hexdigit())
            })
        })
}

fn test_isolated_root_dir() -> PathBuf {
    std::env::temp_dir().join(format!("icexiv-craft-helper-test-{}", std::process::id()))
}

/// Return `true` if `dir` contains any `.icxv` model file either directly (`dir/*.icxv`)
/// or one level down (`dir/<model-id>/*.icxv`).
fn dir_contains_icxv_models(dir: &Path) -> bool {
    let Ok(entries) = fs::read_dir(dir) else {
        return false;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_file() && path.extension().and_then(|e| e.to_str()) == Some("icxv") {
            return true;
        }
        if path.is_dir() {
            let Ok(sub) = fs::read_dir(&path) else {
                continue;
            };
            for sub_entry in sub.flatten() {
                let sub_path = sub_entry.path();
                if sub_path.is_file()
                    && sub_path.extension().and_then(|e| e.to_str()) == Some("icxv")
                {
                    return true;
                }
            }
        }
    }
    false
}

/// Resolve the effective managed models directory given the preferred `data_local_dir` target
/// and an optional legacy `config_dir` path.
///
/// Uses `preferred` unless `preferred` has no `.icxv` files yet AND `legacy` exists and already
/// contains `.icxv` files, so existing users seamlessly retain previously downloaded weights.
pub fn resolve_models_dir_with_legacy_fallback(
    preferred: Option<PathBuf>,
    legacy: Option<PathBuf>,
) -> Option<PathBuf> {
    match (preferred, legacy) {
        (Some(pref), Some(leg)) => {
            if pref != leg && !dir_contains_icxv_models(&pref) && dir_contains_icxv_models(&leg) {
                Some(leg)
            } else {
                Some(pref)
            }
        }
        (Some(pref), None) => Some(pref),
        (None, Some(leg)) => Some(leg),
        (None, None) => None,
    }
}

/// Return the default managed models directory (supports `ICEXIV_CRAFT_HELPER_MODELS_DIR` override).
///
/// Defaults to `dirs::data_local_dir()/icexiv-craft-helper/models` so large binary `.icxv` weights
/// are stored in local app data (never Windows Roaming `%APPDATA%`), while seamlessly falling back
/// to the legacy `dirs::config_dir()/icexiv-craft-helper/models` directory if it already holds
/// `.icxv` weights and the new location does not.
///
/// Under `cargo test`, redirects to a process-scoped temporary directory so tests never touch user files.
pub fn default_models_dir() -> Option<PathBuf> {
    if let Some(override_dir) = std::env::var_os(MODELS_DIR_ENV_VAR).filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(override_dir));
    }
    if is_cargo_test_process() {
        return Some(test_isolated_root_dir().join("data").join("models"));
    }
    let preferred = dirs::data_local_dir().map(|d| d.join("icexiv-craft-helper").join("models"));
    let legacy = dirs::config_dir().map(|d| d.join("icexiv-craft-helper").join("models"));
    resolve_models_dir_with_legacy_fallback(preferred, legacy)
}

/// Discover optional local developer `icexiv-craft` (or legacy `icexiv-craft-rl`) roots via
/// explicit config, `ICEXIV_CRAFT_RL_DIR`, current workspace root, or sibling directory.
pub fn discover_dev_rl_roots(explicit: Option<&Path>) -> Vec<PathBuf> {
    let mut roots = Vec::new();
    let mut push_unique = |p: PathBuf| {
        if !p.as_os_str().is_empty() && !roots.contains(&p) {
            roots.push(p);
        }
    };
    if let Some(dir) = explicit {
        push_unique(dir.to_path_buf());
    }
    if let Some(env_dir) = std::env::var_os(DEV_RL_DIR_ENV_VAR).filter(|v| !v.is_empty()) {
        push_unique(PathBuf::from(env_dir));
    }
    if let Ok(cwd) = std::env::current_dir() {
        if cwd.join("models/manifest.json").is_file() || cwd.join("artifacts").is_dir() {
            push_unique(cwd.clone());
        }
        if let Some(parent) = cwd.parent() {
            let sibling = parent.join("icexiv-craft-rl");
            if sibling.is_dir() {
                push_unique(sibling);
            }
        }
        let nested = cwd.join("../icexiv-craft-rl");
        if nested.is_dir() {
            push_unique(nested);
        }
    }
    roots
}

/// Default ordered RL weights probe candidates (managed user models dir + optional local dev repo artifacts).
pub fn default_rl_weights_candidates() -> Vec<PathBuf> {
    let mut out = Vec::new();
    let cfg_models = default_models_dir();
    let dev_roots = discover_dev_rl_roots(None);
    let mut push_unique = |p: PathBuf| {
        if !out.contains(&p) {
            out.push(p);
        }
    };

    const RELATIVE_SLOTS: &[(&str, &[&str])] = &[
        (
            "craft-rl-v2.icxv",
            &[
                "artifacts/v2_planb/release-ready/craft-rl-v2.icxv",
                "artifacts/v2/craft-rl-v2.icxv",
            ],
        ),
        (
            "craft-rl-v1-1231.icxv",
            &["artifacts/v1/craft-rl-v1-1231.icxv"],
        ),
        ("craft-rl-v1.icxv", &["artifacts/v1/craft-rl-v1.icxv"]),
        ("model_v1_fp16.icxv", &["artifacts/v1/model_v1_fp16.icxv"]),
    ];

    for &(managed_name, dev_rels) in RELATIVE_SLOTS {
        if let Some(ref dir) = cfg_models {
            push_unique(dir.join(managed_name));
        }
        for root in &dev_roots {
            for rel in dev_rels {
                push_unique(root.join(rel));
            }
        }
    }
    out
}

/// RL 权重热重载状态快照（供 UI 展示模型结构、更新时间、热切次数与异常容错提示）
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RlWeightsStatus {
    pub loaded: Option<RlModelMetadata>,
    pub custom_path: Option<PathBuf>,
    pub reload_count: u64,
    pub last_error: Option<String>,
}

/// 基于 `mtime + file_size` 的轻量级权重自动探测与热重载监控器
#[derive(Debug)]
pub struct RlWeightsWatcher {
    custom_path: Option<PathBuf>,
    candidates: Vec<PathBuf>,
    poll_interval: Duration,
    last_check: Option<Instant>,
    active_path: Option<PathBuf>,
    active_fingerprint: Option<(Option<SystemTime>, u64)>,
    loaded: Option<Arc<MlpPolicyValueEvaluator>>,
    reload_count: u64,
    last_error: Option<String>,
}

impl Default for RlWeightsWatcher {
    fn default() -> Self {
        Self::new_default()
    }
}

impl RlWeightsWatcher {
    pub fn new_default() -> Self {
        Self::with_candidates(
            default_rl_weights_candidates(),
            DEFAULT_WEIGHTS_POLL_INTERVAL,
        )
    }

    pub fn with_candidates(candidates: Vec<PathBuf>, poll_interval: Duration) -> Self {
        let mut watcher = Self {
            custom_path: None,
            candidates,
            poll_interval,
            last_check: None,
            active_path: None,
            active_fingerprint: None,
            loaded: None,
            reload_count: 0,
            last_error: None,
        };
        watcher.force_reload();
        watcher
    }

    pub fn set_custom_path(&mut self, path: Option<PathBuf>) -> bool {
        let normalized = path.filter(|p| !p.as_os_str().is_empty());
        if self.custom_path == normalized {
            return false;
        }
        self.custom_path = normalized;
        self.force_reload()
    }

    pub fn custom_path(&self) -> Option<&Path> {
        self.custom_path.as_deref()
    }

    pub fn current_model(&self) -> Option<Arc<MlpPolicyValueEvaluator>> {
        self.loaded.clone()
    }

    pub fn reload_count(&self) -> u64 {
        self.reload_count
    }

    pub fn status(&self) -> RlWeightsStatus {
        RlWeightsStatus {
            loaded: self.loaded.as_ref().and_then(|m| m.metadata().cloned()),
            custom_path: self.custom_path.clone(),
            reload_count: self.reload_count,
            last_error: self.last_error.clone(),
        }
    }

    pub fn poll_if_due(&mut self) -> bool {
        let now = Instant::now();
        if let Some(last) = self.last_check
            && now.duration_since(last) < self.poll_interval
        {
            return false;
        }
        self.check_now(now)
    }

    pub fn force_reload(&mut self) -> bool {
        self.check_now(Instant::now())
    }

    fn resolve_target_path(&self) -> Option<PathBuf> {
        if let Some(ref custom) = self.custom_path {
            if custom.is_file() {
                return Some(custom.clone());
            }
            return None;
        }
        self.candidates.iter().find(|p| p.is_file()).cloned()
    }

    fn check_now(&mut self, now: Instant) -> bool {
        self.last_check = Some(now);
        let Some(target) = self.resolve_target_path() else {
            if let Some(ref custom) = self.custom_path {
                self.last_error = Some(format!("指定权重文件不存在: {}", custom.display()));
            }
            return false;
        };

        let meta = match fs::metadata(&target) {
            Ok(m) => m,
            Err(e) => {
                self.last_error = Some(format!("读取权重元信息失败: {e}"));
                return false;
            }
        };
        let fingerprint = (meta.modified().ok(), meta.len());

        if self.active_path.as_ref() == Some(&target)
            && self.active_fingerprint == Some(fingerprint)
            && self.loaded.is_some()
        {
            self.last_error = None;
            return false;
        }

        match MlpPolicyValueEvaluator::load_from_file(&target) {
            Ok(eval) => {
                self.loaded = Some(Arc::new(eval));
                self.active_path = Some(target);
                self.active_fingerprint = Some(fingerprint);
                self.reload_count = self.reload_count.saturating_add(1);
                self.last_error = None;
                true
            }
            Err(err) => {
                self.last_error = Some(err);
                false
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct FetchedManifest {
    pub manifest: ModelManifest,
    pub source: MirrorSource,
    pub from_cache: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InstalledOrigin {
    ManagedDownload,
    LocalImport,
    LocalDevArtifact,
}

#[derive(Debug, Clone)]
pub struct InstalledModel {
    pub id: String,
    pub display_name: String,
    pub path: PathBuf,
    pub sha256: String,
    pub size_bytes: u64,
    pub abi_version: u32,
    pub capabilities: ModelCapabilities,
    pub metadata: RlModelMetadata,
    pub origin: InstalledOrigin,
}

#[derive(Debug, Clone, Copy)]
pub struct DownloadProgress {
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
    pub source: MirrorSource,
}

#[derive(Debug, Clone)]
pub struct ModelManagerConfig {
    pub models_dir: PathBuf,
    pub cache_dir: PathBuf,
    pub dev_rl_dir: Option<PathBuf>,
    pub manifest_endpoints: Vec<(MirrorSource, String)>,
    pub user_agent: String,
    pub allow_insecure_http: bool,
    pub connect_timeout: Duration,
    pub request_timeout: Duration,
}

impl Default for ModelManagerConfig {
    fn default() -> Self {
        let models_dir = default_models_dir()
            .unwrap_or_else(|| PathBuf::from(".local/share/icexiv-craft-helper/models"));
        let cache_dir = if is_cargo_test_process() {
            test_isolated_root_dir().join("cache").join("models")
        } else {
            dirs::cache_dir()
                .unwrap_or_else(std::env::temp_dir)
                .join("icexiv-craft-helper")
                .join("models")
        };
        Self {
            models_dir,
            cache_dir,
            dev_rl_dir: None,
            manifest_endpoints: vec![
                (MirrorSource::CnCdn, DEFAULT_CN_MANIFEST_URL.to_string()),
                (
                    MirrorSource::Github,
                    DEFAULT_GITHUB_MANIFEST_URL.to_string(),
                ),
            ],
            user_agent: concat!("icexiv-rl-models/", env!("CARGO_PKG_VERSION")).to_string(),
            allow_insecure_http: false,
            connect_timeout: Duration::from_secs(4),
            request_timeout: Duration::from_secs(30),
        }
    }
}

#[derive(Serialize, Deserialize)]
struct CachedManifest {
    fetched_at: u64,
    source: MirrorSource,
    manifest: ModelManifest,
}

/// Manages RL model discovery, dual-mirror downloads, local imports, and integrity checks.
pub struct ModelManager {
    config: ModelManagerConfig,
    client: reqwest::blocking::Client,
}

impl ModelManager {
    pub fn new(config: ModelManagerConfig) -> Result<Self, ModelError> {
        let mut builder = reqwest::blocking::Client::builder()
            .connect_timeout(config.connect_timeout)
            .timeout(config.request_timeout)
            .user_agent(config.user_agent.as_str());
        if !config.allow_insecure_http {
            builder = builder.https_only(true);
        }
        let client = builder
            .build()
            .map_err(|e| ModelError::Network(e.to_string()))?;
        Ok(Self { config, client })
    }

    pub fn with_defaults() -> Result<Self, ModelError> {
        Self::new(ModelManagerConfig::default())
    }

    pub fn models_dir(&self) -> &Path {
        &self.config.models_dir
    }

    pub fn installed_path_for(&self, entry: &ModelEntry) -> PathBuf {
        self.config.models_dir.join(&entry.id).join(&entry.filename)
    }

    /// Fetch `manifest.json` v1 with 6-hour disk cache and automatic CN CDN → GitHub fallback.
    pub fn fetch_manifest(&self, force_refresh: bool) -> Result<FetchedManifest, ModelError> {
        let now = now_unix_secs();
        if !force_refresh && let Some(cached) = self.read_manifest_cache(now) {
            return Ok(FetchedManifest {
                manifest: cached.manifest,
                source: cached.source,
                from_cache: true,
            });
        }

        let mut errors = Vec::new();
        for (source, url) in &self.config.manifest_endpoints {
            if let Err(e) = self.validate_url(url) {
                errors.push(format!("{}: {e}", source.label()));
                continue;
            }
            match self.fetch_manifest_from_url(url) {
                Ok(manifest) => {
                    let _ = self.write_manifest_cache(now, *source, &manifest);
                    return Ok(FetchedManifest {
                        manifest,
                        source: *source,
                        from_cache: false,
                    });
                }
                Err(e) => {
                    tracing::debug!(source = source.label(), error = %e, "拉取模型清单失败，尝试下一个镜像");
                    errors.push(format!("{}: {e}", source.label()));
                }
            }
        }

        if let Some(stale) = self.read_manifest_cache_ignore_ttl() {
            return Ok(FetchedManifest {
                manifest: stale.manifest,
                source: stale.source,
                from_cache: true,
            });
        }

        Err(ModelError::Network(errors.join("；")))
    }

    /// Download, verify (`https://`, `size_bytes`, `sha256`, `ICXV` 64B header + TLV + 40B dual trailer), and atomically install a model.
    pub fn download_and_install<F>(
        &self,
        entry: &ModelEntry,
        on_progress: F,
    ) -> Result<(InstalledModel, MirrorSource), ModelError>
    where
        F: FnMut(DownloadProgress),
    {
        let never_cancel = AtomicBool::new(false);
        self.download_and_install_cancellable(entry, &never_cancel, on_progress)
    }

    /// Cancellable variant of [`Self::download_and_install`], checking `cancel` between network reads.
    pub fn download_and_install_cancellable<F>(
        &self,
        entry: &ModelEntry,
        cancel: &AtomicBool,
        mut on_progress: F,
    ) -> Result<(InstalledModel, MirrorSource), ModelError>
    where
        F: FnMut(DownloadProgress),
    {
        if cancel.load(Ordering::Relaxed) {
            return Err(ModelError::DownloadCancelled);
        }
        if let CompatibilityStatus::IncompatibleAppTooOld {
            required_app_version,
            abi_version,
            max_supported_abi,
        } = entry.compatibility()
        {
            return Err(ModelError::IncompatibleAbi {
                abi_version,
                max_supported: max_supported_abi,
                required_app_version,
            });
        }

        let prefer_github = self
            .config
            .manifest_endpoints
            .first()
            .is_some_and(|(s, _)| *s == MirrorSource::Github);
        let mut candidates: Vec<(MirrorSource, &str)> = Vec::new();
        if prefer_github {
            if let Some(gh) = entry.urls.github_release.as_deref() {
                candidates.push((MirrorSource::Github, gh));
            }
            if let Some(cn) = entry.urls.cn_cdn.as_deref() {
                candidates.push((MirrorSource::CnCdn, cn));
            }
        } else {
            if let Some(cn) = entry.urls.cn_cdn.as_deref() {
                candidates.push((MirrorSource::CnCdn, cn));
            }
            if let Some(gh) = entry.urls.github_release.as_deref() {
                candidates.push((MirrorSource::Github, gh));
            }
        }
        if candidates.is_empty() {
            return Err(ModelError::InvalidManifest(format!(
                "模型 {} 缺少可用下载地址",
                entry.id
            )));
        }

        let mut errors = Vec::new();
        for (source, url) in candidates {
            if cancel.load(Ordering::Relaxed) {
                return Err(ModelError::DownloadCancelled);
            }
            if let Err(e) = self.validate_url(url) {
                errors.push(format!("{}: {e}", source.label()));
                continue;
            }
            match self.download_verify_and_persist(entry, source, url, cancel, &mut on_progress) {
                Ok(installed) => return Ok((installed, source)),
                Err(ModelError::DownloadCancelled) => return Err(ModelError::DownloadCancelled),
                Err(e) => {
                    tracing::warn!(model = %entry.id, source = source.label(), error = %e, "模型下载校验失败，回退镜像");
                    errors.push(format!("{}: {e}", source.label()));
                }
            }
        }

        Err(ModelError::Network(errors.join("；")))
    }

    pub fn cache_dir(&self) -> &Path {
        &self.config.cache_dir
    }

    /// Load the cached remote manifest from `cache_dir/manifest-cache.json` (ignoring TTL) so cold
    /// starts in packaged builds immediately know all previously fetched models.
    pub fn load_cached_manifest(&self) -> Option<ModelManifest> {
        self.read_manifest_cache_ignore_ttl().map(|c| c.manifest)
    }

    /// Scan `models_dir` for all installed `.icxv` checkpoints (both managed `models_dir/<id>/*.icxv`
    /// and top-level `models_dir/*.icxv`) so downloaded weights survive restarts without dev trees.
    pub fn discover_installed_models(&self) -> Vec<InstalledModel> {
        let mut found = Vec::new();
        let Ok(entries) = fs::read_dir(&self.config.models_dir) else {
            return found;
        };
        let mut sub_entries: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
        sub_entries.sort();

        for path in sub_entries {
            if path.is_dir() {
                let folder_id = path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .map(str::to_string);
                let Ok(inner) = fs::read_dir(&path) else {
                    continue;
                };
                let mut files: Vec<PathBuf> = inner.flatten().map(|e| e.path()).collect();
                files.sort();
                for file_path in files {
                    if !file_path.is_file()
                        || file_path.extension().and_then(|e| e.to_str()) != Some("icxv")
                    {
                        continue;
                    }
                    if let Ok(mut inst) = self.import_local_file(&file_path) {
                        if let Some(ref fid) = folder_id {
                            inst.id = fid.clone();
                        }
                        inst.origin = InstalledOrigin::ManagedDownload;
                        found.push(inst);
                        break;
                    }
                }
            } else if path.is_file()
                && path.extension().and_then(|e| e.to_str()) == Some("icxv")
                && let Ok(inst) = self.import_local_file(&path)
            {
                found.push(inst);
            }
        }
        found
    }

    /// Inspect and import a local `.icxv` checkpoint (verifying `ICXV` 64B header, TLV, 40B dual
    /// checksum trailer, and `abi_version <= ICXV_MAX_ABI`, supporting both `abi=1` and `abi=2`).
    pub fn import_local_file(&self, path: &Path) -> Result<InstalledModel, ModelError> {
        let bytes = fs::read(path).map_err(|e| ModelError::Io(e.to_string()))?;
        let (abi_version, _fnv1a_64, meta) = validate_icxv_bytes_for_install(&bytes, path)?;
        let sha256 = sha256_hex(&bytes);
        let file_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("imported_model.icxv")
            .to_string();
        let capabilities = ModelCapabilities::from_icxv_abi_version(abi_version);
        Ok(InstalledModel {
            id: format!("local-{}", &sha256[..12]),
            display_name: format!("本地模型 ({file_name})"),
            path: path.to_path_buf(),
            sha256,
            size_bytes: bytes.len() as u64,
            abi_version,
            capabilities,
            metadata: meta,
            origin: InstalledOrigin::LocalImport,
        })
    }

    /// Try loading a local developer manifest (`models/manifest.json`, `artifacts/manifest.json`, or `models_dir/manifest.json`) for offline startup.
    pub fn load_local_dev_manifest(&self) -> Option<ModelManifest> {
        let mut candidates = Vec::new();
        for root in discover_dev_rl_roots(self.config.dev_rl_dir.as_deref()) {
            candidates.push(root.join("models/manifest.json"));
            candidates.push(root.join("artifacts/manifest.json"));
            candidates.push(root.join("manifest.json"));
        }
        candidates.push(self.config.models_dir.join("manifest.json"));

        for path in candidates {
            if let Ok(raw) = fs::read(&path)
                && let Ok(manifest) = serde_json::from_slice::<ModelManifest>(&raw)
                && manifest.validate().is_ok()
                && !is_stale_legacy_expv_manifest(&manifest)
            {
                return Some(manifest);
            }
        }
        None
    }

    /// Resolve a manifest entry to an already-available verified local `.icxv` file
    /// (checking exact `size_bytes`, `ICXV` magic, and full-file `sha256` to ensure
    /// stale or legacy `EXPV` caches never masquerade as valid installed checkpoints).
    pub fn resolve_local_file_for_entry(&self, entry: &ModelEntry) -> Option<PathBuf> {
        if !entry.compatibility().is_compatible() {
            return None;
        }
        let managed = self.installed_path_for(entry);
        if verify_local_icxv_cache_file(&managed, entry) {
            return Some(managed);
        }
        let dev_match = self
            .discover_local_dev_models()
            .into_iter()
            .find(|m| m.sha256.eq_ignore_ascii_case(&entry.sha256));
        dev_match.map(|m| m.path)
    }

    /// Discover local developer checkpoints from configured/env/sibling `icexiv-craft` artifacts (read-only).
    pub fn discover_local_dev_models(&self) -> Vec<InstalledModel> {
        let roots = discover_dev_rl_roots(self.config.dev_rl_dir.as_deref());
        if roots.is_empty() {
            return Vec::new();
        }
        let dev_specs: &[(&str, &str, &[&str])] = &[
            (
                "dev-craft-rl-v2",
                "本地开发模型 craft-rl-v2 (ICXV v2)",
                &[
                    "artifacts/v2_planb/release-ready/craft-rl-v2.icxv",
                    "artifacts/v2/craft-rl-v2.icxv",
                ],
            ),
            (
                "dev-craft-rl-v1-1231",
                "本地开发模型 craft-rl-v1-1231 (ICXV v1)",
                &["artifacts/v1/craft-rl-v1-1231.icxv"],
            ),
            (
                "dev-craft-rl-v1",
                "本地开发模型 craft-rl-v1 (ICXV v1)",
                &["artifacts/v1/craft-rl-v1.icxv"],
            ),
            (
                "dev-model-v1-fp16",
                "本地开发模型 model_v1_fp16 (ICXV v1)",
                &["artifacts/v1/model_v1_fp16.icxv"],
            ),
        ];

        let mut found = Vec::new();
        for &(id, name, rels) in dev_specs {
            let mut match_path = None;
            'outer: for root in &roots {
                for rel in rels {
                    let candidate = root.join(rel);
                    if candidate.is_file() {
                        match_path = Some(candidate);
                        break 'outer;
                    }
                }
            }
            let Some(p) = match_path else {
                continue;
            };
            if let Ok(mut imported) = self.import_local_file(&p) {
                imported.id = id.to_string();
                imported.display_name = name.to_string();
                imported.origin = InstalledOrigin::LocalDevArtifact;
                found.push(imported);
            }
        }
        found
    }

    fn validate_url(&self, raw: &str) -> Result<(), ModelError> {
        let url = reqwest::Url::parse(raw).map_err(|e| ModelError::InsecureUrl(e.to_string()))?;
        let allowed_scheme = if self.config.allow_insecure_http {
            matches!(url.scheme(), "https" | "http")
        } else {
            url.scheme() == "https"
        };
        if !allowed_scheme
            || url.host_str().is_none()
            || !url.username().is_empty()
            || url.password().is_some()
        {
            return Err(ModelError::InsecureUrl(raw.to_string()));
        }
        Ok(())
    }

    fn fetch_manifest_from_url(&self, url: &str) -> Result<ModelManifest, ModelError> {
        let resp = self
            .client
            .get(url)
            .send()
            .map_err(|e| ModelError::Network(e.to_string()))?
            .error_for_status()
            .map_err(|e| ModelError::Network(e.to_string()))?;

        if resp
            .content_length()
            .is_some_and(|len| len > MAX_MANIFEST_BYTES as u64)
        {
            return Err(ModelError::InvalidManifest(
                "清单体积超过 256 KiB 上限".to_string(),
            ));
        }

        let mut buf = Vec::new();
        let mut limited = resp.take((MAX_MANIFEST_BYTES + 1) as u64);
        limited
            .read_to_end(&mut buf)
            .map_err(|e| ModelError::Network(e.to_string()))?;
        if buf.len() > MAX_MANIFEST_BYTES {
            return Err(ModelError::InvalidManifest(
                "清单体积超过 256 KiB 上限".to_string(),
            ));
        }

        let manifest: ModelManifest =
            serde_json::from_slice(&buf).map_err(|e| ModelError::InvalidManifest(e.to_string()))?;
        manifest.validate()?;
        Ok(manifest)
    }

    fn download_verify_and_persist<F>(
        &self,
        entry: &ModelEntry,
        source: MirrorSource,
        url: &str,
        cancel: &AtomicBool,
        on_progress: &mut F,
    ) -> Result<InstalledModel, ModelError>
    where
        F: FnMut(DownloadProgress),
    {
        let mut resp = self
            .client
            .get(url)
            .send()
            .map_err(|e| ModelError::Network(e.to_string()))?
            .error_for_status()
            .map_err(|e| ModelError::Network(e.to_string()))?;

        let dest_dir = self.config.models_dir.join(&entry.id);
        fs::create_dir_all(&dest_dir).map_err(|e| ModelError::Io(e.to_string()))?;

        let mut tmp = tempfile::NamedTempFile::new_in(&dest_dir)
            .map_err(|e| ModelError::Io(e.to_string()))?;
        let mut hasher = Sha256::new();
        let mut bytes = Vec::with_capacity(entry.size_bytes.min(MAX_MODEL_BYTES) as usize);
        let mut chunk = [0u8; 32 * 1024];
        let mut total_read = 0u64;

        loop {
            if cancel.load(Ordering::Relaxed) {
                return Err(ModelError::DownloadCancelled);
            }
            let n = resp
                .read(&mut chunk)
                .map_err(|e| ModelError::Network(e.to_string()))?;
            if n == 0 {
                break;
            }
            total_read += n as u64;
            if total_read > MAX_MODEL_BYTES || total_read > entry.size_bytes {
                return Err(ModelError::SizeMismatch {
                    expected: entry.size_bytes,
                    actual: total_read,
                });
            }
            hasher.update(&chunk[..n]);
            bytes.extend_from_slice(&chunk[..n]);
            tmp.write_all(&chunk[..n])
                .map_err(|e| ModelError::Io(e.to_string()))?;
            on_progress(DownloadProgress {
                downloaded_bytes: total_read,
                total_bytes: entry.size_bytes,
                source,
            });
        }

        if total_read != entry.size_bytes {
            return Err(ModelError::SizeMismatch {
                expected: entry.size_bytes,
                actual: total_read,
            });
        }

        let actual_sha = hex_encode(&hasher.finalize());
        if !actual_sha.eq_ignore_ascii_case(&entry.sha256) {
            return Err(ModelError::ChecksumMismatch {
                expected: entry.sha256.to_ascii_lowercase(),
                actual: actual_sha,
            });
        }

        let final_path = self.installed_path_for(entry);
        let (parsed_ver, actual_fnv_raw, mut meta) =
            validate_icxv_bytes_for_install(&bytes, &final_path)?;
        let actual_fnv = format!("{actual_fnv_raw:016x}");
        if let Some(expected_fnv) = entry.fnv1a_64.as_deref()
            && !actual_fnv.eq_ignore_ascii_case(expected_fnv)
        {
            return Err(ModelError::InvalidWeights(format!(
                "清单声明 FNV-1a-64 ({expected_fnv}) 与权重尾部校验和 ({actual_fnv}) 不一致"
            )));
        }
        if parsed_ver != entry.abi_version {
            return Err(ModelError::InvalidWeights(format!(
                "清单声明 ABI v{} 与权重头 ICXV v{} 不一致",
                entry.abi_version, parsed_ver
            )));
        }

        tmp.as_file()
            .sync_all()
            .map_err(|e| ModelError::Io(e.to_string()))?;
        tmp.persist(&final_path)
            .map_err(|e| ModelError::Io(e.error.to_string()))?;

        meta.modified_unix_ms = fs::metadata(&final_path)
            .ok()
            .and_then(|m| m.modified().ok())
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_millis() as u64);
        Ok(InstalledModel {
            id: entry.id.clone(),
            display_name: entry.display_name.clone(),
            path: final_path,
            sha256: actual_sha,
            size_bytes: total_read,
            abi_version: parsed_ver,
            capabilities: entry.effective_capabilities(),
            metadata: meta,
            origin: InstalledOrigin::ManagedDownload,
        })
    }

    fn manifest_cache_path(&self) -> PathBuf {
        self.config.cache_dir.join("manifest-cache.json")
    }

    fn read_manifest_cache(&self, now: u64) -> Option<CachedManifest> {
        let cached = self.read_manifest_cache_ignore_ttl()?;
        let age = now.checked_sub(cached.fetched_at)?;
        (age < MANIFEST_CACHE_TTL_SECS).then_some(cached)
    }

    fn read_manifest_cache_ignore_ttl(&self) -> Option<CachedManifest> {
        let path = self.manifest_cache_path();
        if fs::metadata(&path).ok()?.len() > (MAX_MANIFEST_BYTES * 2) as u64 {
            return None;
        }
        let raw = fs::read(path).ok()?;
        let cached: CachedManifest = serde_json::from_slice(&raw).ok()?;
        cached.manifest.validate().ok()?;
        if is_stale_legacy_expv_manifest(&cached.manifest) {
            return None;
        }
        Some(cached)
    }

    fn write_manifest_cache(
        &self,
        now: u64,
        source: MirrorSource,
        manifest: &ModelManifest,
    ) -> Result<(), ModelError> {
        fs::create_dir_all(&self.config.cache_dir).map_err(|e| ModelError::Io(e.to_string()))?;
        let mut tmp = tempfile::NamedTempFile::new_in(&self.config.cache_dir)
            .map_err(|e| ModelError::Io(e.to_string()))?;
        let saved = CachedManifest {
            fetched_at: now,
            source,
            manifest: manifest.clone(),
        };
        serde_json::to_writer(tmp.as_file_mut(), &saved)
            .map_err(|e| ModelError::Io(e.to_string()))?;
        tmp.as_file()
            .sync_all()
            .map_err(|e| ModelError::Io(e.to_string()))?;
        tmp.persist(self.manifest_cache_path())
            .map_err(|e| ModelError::Io(e.error.to_string()))?;
        Ok(())
    }
}

/// Active RL model (`ICXV abi=1` or `ICXV abi=2`) paired with its manifest/ABI metadata and capabilities.
#[derive(Clone)]
pub struct LoadedModel {
    pub id: String,
    pub display_name: String,
    pub path: PathBuf,
    pub abi_version: u32,
    pub capabilities: ModelCapabilities,
    pub model: RlModelHandle,
}

impl LoadedModel {
    #[inline]
    pub fn handle(&self) -> RlModelHandle {
        self.model.clone()
    }

    #[inline]
    pub fn v1_evaluator(&self) -> Option<Arc<MlpPolicyValueEvaluator>> {
        match &self.model {
            RlModelHandle::V1(eval) => Some(Arc::clone(eval)),
            RlModelHandle::V2Hybrid(_) => None,
        }
    }

    #[inline]
    pub fn v2_hybrid(&self) -> Option<Arc<HybridV2Model>> {
        match &self.model {
            RlModelHandle::V1(_) => None,
            RlModelHandle::V2Hybrid(hybrid) => Some(Arc::clone(hybrid)),
        }
    }
}

/// Thread-safe atomic hot-swap container for the active RL neural model (`abi=1` or `abi=2`).
#[derive(Default)]
pub struct ActiveModelStore {
    current: RwLock<Option<Arc<LoadedModel>>>,
}

impl ActiveModelStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn current(&self) -> Option<Arc<LoadedModel>> {
        self.current.read().ok().and_then(|g| g.clone())
    }

    pub fn current_handle(&self) -> Option<RlModelHandle> {
        self.current().map(|m| m.handle())
    }

    pub fn current_capabilities(&self) -> ModelCapabilities {
        self.current()
            .map(|m| m.capabilities.clone())
            .unwrap_or_default()
    }

    /// Atomically load and swap in a model (`abi=1` or `abi=2`) from disk; on failure keeps the previous model intact.
    pub fn hot_swap_installed(
        &self,
        installed: &InstalledModel,
    ) -> Result<Arc<LoadedModel>, ModelError> {
        if installed.abi_version == 0 || installed.abi_version > ICXV_MAX_ABI {
            return Err(ModelError::IncompatibleAbi {
                abi_version: installed.abi_version,
                max_supported: ICXV_MAX_ABI,
                required_app_version: "latest".to_string(),
            });
        }
        let model =
            RlModelHandle::load_icxv_file(&installed.path).map_err(ModelError::InvalidWeights)?;
        let loaded_abi = u32::from(model.abi_version());
        if loaded_abi != installed.abi_version {
            return Err(ModelError::InvalidWeights(format!(
                "权重 ABI 版本不一致：期望 v{}，实际 v{loaded_abi}",
                installed.abi_version
            )));
        }
        let loaded = Arc::new(LoadedModel {
            id: installed.id.clone(),
            display_name: installed.display_name.clone(),
            path: installed.path.clone(),
            abi_version: installed.abi_version,
            capabilities: installed.capabilities.clone(),
            model,
        });
        if let Ok(mut guard) = self.current.write() {
            *guard = Some(Arc::clone(&loaded));
        }
        Ok(loaded)
    }

    pub fn clear(&self) {
        if let Ok(mut guard) = self.current.write() {
            *guard = None;
        }
    }
}

fn validate_icxv_bytes_for_install(
    bytes: &[u8],
    path: &Path,
) -> Result<(u32, u64, RlModelMetadata), ModelError> {
    if bytes.len() as u64 > MAX_MODEL_BYTES {
        return Err(ModelError::SizeMismatch {
            expected: MAX_MODEL_BYTES,
            actual: bytes.len() as u64,
        });
    }
    if bytes.len() < 6 {
        return Err(ModelError::InvalidWeights(
            "权重文件过短（不足 6 字节头部）".to_string(),
        ));
    }
    if &bytes[0..4] == b"EXPV" {
        return Err(ModelError::InvalidWeights(
            "检测到旧版 EXPV 权重，当前版本仅支持 ICXV v1/v2 模型，请重新下载".to_string(),
        ));
    }
    if bytes[0..4] != ICXV_MAGIC {
        return Err(ModelError::InvalidWeights(
            "文件头魔数不是 ICXV".to_string(),
        ));
    }
    let header_abi = u32::from(u16::from_le_bytes([bytes[4], bytes[5]]));
    if header_abi == 0 || header_abi > ICXV_MAX_ABI {
        return Err(ModelError::IncompatibleAbi {
            abi_version: header_abi,
            max_supported: ICXV_MAX_ABI,
            required_app_version: "latest".to_string(),
        });
    }
    match header_abi as u16 {
        ICXV_ABI_VERSION_V1 => {
            let ckpt = IcxvCheckpoint::from_bytes(bytes)
                .map_err(|e| ModelError::InvalidWeights(e.to_string()))?;
            let fnv = ckpt.fnv1a_64;
            let model = IcxvModel::try_from_checkpoint(ckpt)
                .map_err(|e| ModelError::InvalidWeights(e.to_string()))?;
            let abi_version = u32::from(model.header().abi_version);
            let meta = build_model_metadata(&model, path, bytes.len() as u64);
            Ok((abi_version, fnv, meta))
        }
        ICXV_ABI_VERSION_V2 => {
            let ckpt = IcxvCheckpointV2::from_bytes(bytes)
                .map_err(|e| ModelError::InvalidWeights(e.to_string()))?;
            let fnv = ckpt.fnv1a_64;
            let abi_version = u32::from(ckpt.header.abi_version);
            let hybrid = HybridV2Model::from_icxv_v2(ckpt).map_err(ModelError::InvalidWeights)?;
            let meta = build_hybrid_v2_metadata(&hybrid, path, bytes.len() as u64);
            Ok((abi_version, fnv, meta))
        }
        _ => Err(ModelError::IncompatibleAbi {
            abi_version: header_abi,
            max_supported: ICXV_MAX_ABI,
            required_app_version: "latest".to_string(),
        }),
    }
}

fn build_hybrid_v2_metadata(
    model: &HybridV2Model,
    path: &Path,
    file_size_bytes: u64,
) -> RlModelMetadata {
    let modified_unix_ms = fs::metadata(path)
        .ok()
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_millis() as u64);
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("craft-rl-v2.icxv")
        .to_string();
    RlModelMetadata {
        path: path.to_path_buf(),
        file_name,
        format_version: u32::from(ICXV_ABI_VERSION_V2),
        feature_dim: model.metadata.feature_dim,
        num_actions: model.metadata.num_actions,
        num_value_heads: model.metadata.num_value_heads,
        hidden_dim: model.metadata.hidden_dim,
        num_res_blocks: 0,
        num_params: model.metadata.num_params,
        file_size_bytes,
        modified_unix_ms,
    }
}

fn build_model_metadata(model: &IcxvModel, path: &Path, file_size_bytes: u64) -> RlModelMetadata {
    let modified_unix_ms = fs::metadata(path)
        .ok()
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_millis() as u64);
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("model.icxv")
        .to_string();
    let h = model.header();
    RlModelMetadata {
        path: path.to_path_buf(),
        file_name,
        format_version: u32::from(h.abi_version),
        feature_dim: usize::from(h.feature_dim),
        num_actions: usize::from(h.num_actions),
        num_value_heads: usize::from(h.num_value_logits),
        hidden_dim: usize::from(h.hidden_dim),
        num_res_blocks: usize::from(h.num_blocks),
        num_params: model.num_params(),
        file_size_bytes,
        modified_unix_ms,
    }
}

fn is_stale_legacy_expv_manifest(manifest: &ModelManifest) -> bool {
    manifest.models.iter().all(|m| m.format == "expv")
}

fn verify_local_icxv_cache_file(path: &Path, entry: &ModelEntry) -> bool {
    let Ok(meta) = fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() || meta.len() != entry.size_bytes {
        return false;
    }
    let Ok(bytes) = fs::read(path) else {
        return false;
    };
    if bytes.len() < 4 || bytes[..4] != ICXV_MAGIC {
        return false;
    }
    sha256_hex(&bytes).eq_ignore_ascii_case(&entry.sha256)
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex_encode(&hasher.finalize())
}

fn hex_encode(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}
