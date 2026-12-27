#![forbid(unsafe_code)]

//! Cross-platform auto-updater with dual-mirror fallback, SHA-256 verification,
//! and atomic replace/rollback.
//!
//! All application-specific endpoints, build identity metadata, staging directories,
//! binary names, User-Agent strings, and platform hints are injected via [`UpdaterConfig`].

use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::fs;
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use flate2::read::GzDecoder;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tar::Archive;
use thiserror::Error;
use zip::ZipArchive;

/// Hard limit on `latest.json` size (256 KiB).
pub const MAX_MANIFEST_BYTES: usize = 256 * 1024;

/// Hard limit on release archive download size (256 MiB).
pub const MAX_ARCHIVE_BYTES: u64 = 256 * 1024 * 1024;

#[derive(Debug, Error)]
pub enum UpdaterError {
    #[error("不支持的更新清单 schema: {0}")]
    UnsupportedSchema(u32),
    #[error("更新清单无效: {0}")]
    InvalidManifest(String),
    #[error("不安全的下载链接（要求 https://）: {0}")]
    InsecureUrl(String),
    #[error("网络请求失败: {0}")]
    Network(String),
    #[error("安装包体积不匹配: 期望 {expected} bytes，实际 {actual} bytes")]
    SizeMismatch { expected: u64, actual: u64 },
    #[error("安装包 SHA-256 校验失败: 期望 {expected}，实际 {actual}")]
    ChecksumMismatch { expected: String, actual: String },
    #[error("压缩包包含非法路径或符号链接逃逸: {0}")]
    UnsafeArchivePath(String),
    #[error("压缩包解压失败: {0}")]
    ArchiveExtract(String),
    #[error("当前环境不支持原地自动替换: {0}")]
    ManualOnly(String),
    #[error("原子替换失败（已自动回滚原安装）: {0}")]
    ApplyFailed(String),
    #[error("文件系统 I/O 错误: {0}")]
    Io(String),
    #[error("更新下载已取消")]
    DownloadCancelled,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum UpdateChannel {
    Stable,
    #[serde(alias = "nightly")]
    Dev,
}

impl UpdateChannel {
    pub fn label(self) -> &'static str {
        match self {
            Self::Stable => "稳定版",
            Self::Dev => "开发版",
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
            Self::CnCdn => "国内镜像",
            Self::Github => "GitHub Release",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Distribution {
    Portable,
    Nix,
    Source,
}

impl Distribution {
    pub fn label(self) -> &'static str {
        match self {
            Self::Portable => "官方发行包",
            Self::Nix => "Nix 包（仅检查更新）",
            Self::Source => "源码构建",
        }
    }
}

/// Compile-time build identity used for authoritative update comparison.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BuildIdentity {
    pub version: String,
    pub commit: Option<String>,
    pub channel: UpdateChannel,
    pub build: Option<u64>,
    pub attempt: Option<u64>,
    pub published_at: Option<String>,
    pub distribution: Distribution,
}

impl BuildIdentity {
    #[allow(clippy::too_many_arguments)]
    pub fn from_metadata(
        version: &str,
        commit: Option<&str>,
        channel_str: Option<&str>,
        build: Option<u64>,
        attempt: Option<u64>,
        nix_feature: bool,
        declared_dist: Option<&str>,
        executable: Option<&Path>,
    ) -> Self {
        let channel = match channel_str {
            Some("stable") => UpdateChannel::Stable,
            Some("dev") | Some("nightly") => UpdateChannel::Dev,
            _ => UpdateChannel::Stable,
        };
        let distribution = if nix_feature
            || declared_dist == Some("nix")
            || executable.is_some_and(is_nix_store_path)
        {
            Distribution::Nix
        } else if declared_dist == Some("portable") {
            Distribution::Portable
        } else {
            Distribution::Source
        };
        Self {
            version: version.to_string(),
            commit: commit.map(ToString::to_string),
            channel,
            build,
            attempt,
            published_at: None,
            distribution,
        }
    }

    pub fn with_published_at(mut self, published_at: Option<&str>) -> Self {
        self.published_at = published_at
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);
        self
    }

    pub fn display_version(&self) -> String {
        format_version_label(&self.version, self.commit.as_deref(), self.build)
    }
}

pub fn format_version_label(version: &str, commit: Option<&str>, build: Option<u64>) -> String {
    if matches!(version, "dev-build" | "dev" | "nightly") {
        if let Some(sha) = commit.filter(|s| s.len() >= 7) {
            return format!("{version} ({})", &sha[..7]);
        }
        if let Some(b) = build {
            return format!("{version} (#{b})");
        }
        return version.to_string();
    }
    if version.starts_with("dev-") || version.starts_with("nightly-") {
        return version.to_string();
    }
    format!("v{}", version.trim_start_matches('v'))
}

pub fn is_nix_store_path(path: &Path) -> bool {
    path.starts_with("/nix/store")
}

pub fn current_platform_key() -> Option<&'static str> {
    match (std::env::consts::OS, std::env::consts::ARCH) {
        ("linux", "x86_64") => Some("linux-x86_64"),
        ("windows", "x86_64") => Some("windows-x86_64"),
        ("macos", "aarch64") => Some("macos-aarch64"),
        ("macos", "x86_64") => Some("macos-x86_64"),
        _ => None,
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlatformAsset {
    pub filename: String,
    pub url: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fallback_url: Option<String>,
    pub sha256: String,
    pub size: u64,
    #[serde(default)]
    pub experimental: bool,
}

impl PlatformAsset {
    pub fn archive_format(&self) -> Result<&'static str, UpdaterError> {
        if self.filename.ends_with(".app.tar.gz") {
            Ok("tar.gz-app")
        } else if self.filename.ends_with(".tar.gz") {
            Ok("tar.gz")
        } else if self.filename.ends_with(".zip") {
            Ok("zip")
        } else if self.filename.ends_with(".AppImage") {
            Ok("appimage")
        } else {
            Err(UpdaterError::ArchiveExtract(format!(
                "无法从文件名识别归档格式: {}",
                self.filename
            )))
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChannelRelease {
    pub version: String,
    pub tag: String,
    pub commit: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub build: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attempt: Option<u64>,
    pub published_at: String,
    #[serde(default)]
    pub release_notes: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub release_notes_url: Option<String>,
    #[serde(default = "default_min_updater_version")]
    pub min_updater_version: String,
    pub assets: BTreeMap<String, PlatformAsset>,
}

fn default_min_updater_version() -> String {
    "0.1.0".to_string()
}

fn default_manifest_source() -> String {
    "cdn".to_string()
}

impl ChannelRelease {
    pub fn is_fixed_dev_version(&self) -> bool {
        matches!(self.version.as_str(), "dev-build" | "dev" | "nightly")
    }

    pub fn is_valid_dev_release(&self) -> bool {
        if self.is_fixed_dev_version() {
            return self.build.is_none_or(|b| b > 0)
                && self.attempt.is_none_or(|a| a > 0)
                && !self.published_at.trim().is_empty();
        }
        self.dev_order().is_some()
    }

    pub fn dev_order(&self) -> Option<(u64, u64)> {
        if self.is_fixed_dev_version() {
            let build = self.build.filter(|&b| b > 0)?;
            let attempt = self.attempt.unwrap_or(1);
            return (attempt > 0).then_some((build, attempt));
        }
        let rest = self
            .version
            .strip_prefix("dev-")
            .or_else(|| self.version.strip_prefix("nightly-"))?;
        let mut parts = rest.split('-');
        let commit_prefix = parts.next()?;
        let build: u64 = parts.next()?.parse().ok()?;
        let attempt: u64 = parts.next()?.parse().ok()?;
        let commit_lower = self.commit.to_ascii_lowercase();
        let prefix_lower = commit_prefix.to_ascii_lowercase();
        (parts.next().is_none()
            && commit_prefix.len() >= 7
            && commit_lower.starts_with(&prefix_lower)
            && self.build.is_none_or(|b| b == build)
            && self.attempt.is_none_or(|a| a == attempt)
            && build > 0
            && attempt > 0)
            .then_some((build, attempt))
    }

    pub fn display_version(&self) -> String {
        format_version_label(&self.version, Some(self.commit.as_str()), self.build)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReleaseChannels {
    pub stable: Option<ChannelRelease>,
    pub dev: Option<ChannelRelease>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LatestManifest {
    pub schema: u32,
    #[serde(default = "default_manifest_source")]
    pub source: String,
    pub channels: ReleaseChannels,
}

impl LatestManifest {
    pub fn validate(&self) -> Result<(), UpdaterError> {
        if self.schema != 1 {
            return Err(UpdaterError::UnsupportedSchema(self.schema));
        }
        if !matches!(self.source.as_str(), "cdn" | "github") {
            return Err(UpdaterError::InvalidManifest(format!(
                "不支持的清单 source: {}",
                self.source
            )));
        }
        for (channel, rel_opt) in [
            (UpdateChannel::Stable, &self.channels.stable),
            (UpdateChannel::Dev, &self.channels.dev),
        ] {
            let Some(rel) = rel_opt else { continue };
            if !is_safe_token(&rel.version)
                || !is_safe_token(&rel.tag)
                || !is_hex_len(&rel.commit, 40)
            {
                return Err(UpdaterError::InvalidManifest(
                    "版本元数据字段格式非法".to_string(),
                ));
            }
            match channel {
                UpdateChannel::Stable => {
                    let parsed = semver::Version::parse(rel.version.trim_start_matches('v'))
                        .map_err(|_| {
                            UpdaterError::InvalidManifest("stable 版本非合法 SemVer".to_string())
                        })?;
                    if !parsed.pre.is_empty() {
                        return Err(UpdaterError::InvalidManifest(
                            "stable 通道不允许包含 prerelease".to_string(),
                        ));
                    }
                }
                UpdateChannel::Dev => {
                    if !rel.is_valid_dev_release() {
                        return Err(UpdaterError::InvalidManifest(
                            "dev 版本必须为 dev-build / dev 或 dev-<sha>-<build>-<attempt>"
                                .to_string(),
                        ));
                    }
                }
            }
            for asset in rel.assets.values() {
                if !is_safe_token(&asset.filename)
                    || asset.url.trim().is_empty()
                    || !is_hex_len(&asset.sha256, 64)
                    || asset.size == 0
                    || asset.size > MAX_ARCHIVE_BYTES
                {
                    return Err(UpdaterError::InvalidManifest(format!(
                        "平台产物 {} 校验元数据非法",
                        asset.filename
                    )));
                }
            }
        }
        Ok(())
    }

    pub fn release_for(&self, channel: UpdateChannel) -> Option<&ChannelRelease> {
        match channel {
            UpdateChannel::Stable => self.channels.stable.as_ref(),
            UpdateChannel::Dev => self.channels.dev.as_ref(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ManualUpdateReason {
    NixPackage,
    ReadOnlyInstallDir(PathBuf),
    ReadOnlyMacOsVolume {
        path: PathBuf,
        hint: Option<String>,
    },
    UpdaterTooOld {
        min_required: String,
        download_hint: Option<String>,
    },
    UnsupportedPlatform,
}

impl ManualUpdateReason {
    pub fn message(&self) -> String {
        match self {
            Self::NixPackage => {
                "当前为 Nix 安装包，请使用 `nix flake update` 或包管理器升级。".to_string()
            }
            Self::ReadOnlyInstallDir(p) => {
                format!(
                    "安装目录不可写（{}），请手动下载新版本覆盖安装。",
                    p.display()
                )
            }
            Self::ReadOnlyMacOsVolume { path, hint } => {
                if let Some(custom) = hint.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                    custom.replace("{path}", &path.display().to_string())
                } else {
                    format!(
                        "当前运行在只读卷（{}），请先将应用移入 /Applications 后再自动更新。",
                        path.display()
                    )
                }
            }
            Self::UpdaterTooOld {
                min_required,
                download_hint,
            } => {
                if let Some(hint) = download_hint
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    format!("此版本需要更新器 >= {min_required}，请前往 {hint} 手动下载安装。")
                } else {
                    format!("此版本需要更新器 >= {min_required}，请手动下载最新版本安装。")
                }
            }
            Self::UnsupportedPlatform => "当前平台暂无官方预编译更新包。".to_string(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct UpdateAvailable {
    pub channel: UpdateChannel,
    pub release: ChannelRelease,
    pub asset: PlatformAsset,
    pub manifest_source: MirrorSource,
}

#[derive(Debug, Clone)]
pub enum UpdateCheckOutcome {
    UpToDate {
        current_version: String,
    },
    UnpublishedChannel(UpdateChannel),
    Available(Box<UpdateAvailable>),
    ManualUpdateOnly {
        release: Box<ChannelRelease>,
        reason: ManualUpdateReason,
    },
}

#[derive(Debug, Clone, Copy)]
pub struct DownloadProgress {
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
    pub source: MirrorSource,
}

#[derive(Debug, Clone)]
pub struct StagedUpdate {
    pub version: String,
    pub archive_path: PathBuf,
    pub extracted_dir: PathBuf,
    pub archive_format: String,
    pub source: MirrorSource,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RelaunchPlan {
    pub executable: PathBuf,
    pub args: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct UpdaterConfig {
    /// Application binary stem (e.g. `"my-app"` -> looks for `"my-app"` / `"my-app.exe"` in archives).
    pub app_name: String,
    /// HTTP `User-Agent` header sent when fetching manifests and release archives.
    pub user_agent: String,
    pub identity: BuildIdentity,
    pub platform_key: Option<String>,
    pub current_exe: Option<PathBuf>,
    pub staging_root: PathBuf,
    pub manifest_endpoints: Vec<(MirrorSource, String)>,
    /// Optional custom message template for read-only macOS volumes (`{path}` is replaced with the bundle path).
    pub readonly_macos_volume_hint: Option<String>,
    /// Optional download page hint shown when `min_updater_version` exceeds the current binary.
    pub manual_download_hint: Option<String>,
    pub allow_insecure_http: bool,
    pub connect_timeout: Duration,
    pub request_timeout: Duration,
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

impl UpdaterConfig {
    /// Build a base configuration for a given application name, version/build identity,
    /// and manifest endpoints, deriving staging directory and User-Agent from `app_name`.
    pub fn for_app(
        app_name: impl Into<String>,
        identity: BuildIdentity,
        manifest_endpoints: Vec<(MirrorSource, String)>,
    ) -> Self {
        let app_name = app_name.into();
        let staging_root = if is_cargo_test_process() {
            std::env::temp_dir()
                .join(format!("icexiv-craft-helper-test-{}", std::process::id()))
                .join("cache")
                .join(&app_name)
                .join("updater")
                .join("staging")
        } else {
            dirs::cache_dir()
                .unwrap_or_else(std::env::temp_dir)
                .join(&app_name)
                .join("updater")
                .join("staging")
        };
        let user_agent = format!("{app_name}/{}", identity.version);
        Self {
            app_name,
            user_agent,
            identity,
            platform_key: current_platform_key().map(ToString::to_string),
            current_exe: std::env::current_exe().ok(),
            staging_root,
            manifest_endpoints,
            readonly_macos_volume_hint: None,
            manual_download_hint: None,
            allow_insecure_http: false,
            connect_timeout: Duration::from_secs(4),
            request_timeout: Duration::from_secs(60),
        }
    }
}

pub struct Updater {
    config: UpdaterConfig,
    client: reqwest::blocking::Client,
}

impl Updater {
    pub fn new(config: UpdaterConfig) -> Result<Self, UpdaterError> {
        let mut builder = reqwest::blocking::Client::builder()
            .connect_timeout(config.connect_timeout)
            .timeout(config.request_timeout)
            .user_agent(config.user_agent.as_str());
        if !config.allow_insecure_http {
            builder = builder.https_only(true);
        }
        let client = builder
            .build()
            .map_err(|e| UpdaterError::Network(e.to_string()))?;
        Ok(Self { config, client })
    }

    /// Check remote `latest.json` (CN CDN → GitHub fallback) and determine update eligibility.
    pub fn check_for_updates(
        &self,
        channel: UpdateChannel,
    ) -> Result<UpdateCheckOutcome, UpdaterError> {
        let (manifest, source) = self.fetch_latest_manifest()?;
        let Some(release) = manifest.release_for(channel).cloned() else {
            return Ok(UpdateCheckOutcome::UnpublishedChannel(channel));
        };

        if !is_remote_newer(&self.config.identity, channel, &release) {
            return Ok(UpdateCheckOutcome::UpToDate {
                current_version: self.config.identity.version.clone(),
            });
        }

        // Check manual-only gates before offering auto-apply.
        if let Some(reason) = self.detect_manual_only_reason(&release) {
            return Ok(UpdateCheckOutcome::ManualUpdateOnly {
                release: Box::new(release),
                reason,
            });
        }

        let Some(plat) = self.config.platform_key.as_deref() else {
            return Ok(UpdateCheckOutcome::ManualUpdateOnly {
                release: Box::new(release),
                reason: ManualUpdateReason::UnsupportedPlatform,
            });
        };
        let Some(asset) = release.assets.get(plat).cloned() else {
            return Ok(UpdateCheckOutcome::ManualUpdateOnly {
                release: Box::new(release),
                reason: ManualUpdateReason::UnsupportedPlatform,
            });
        };

        Ok(UpdateCheckOutcome::Available(Box::new(UpdateAvailable {
            channel,
            release,
            asset,
            manifest_source: source,
        })))
    }

    /// Download archive (CN → GitHub fallback), verify size + SHA-256, and safely unpack into staging dir.
    pub fn download_and_stage<F>(
        &self,
        available: &UpdateAvailable,
        on_progress: F,
    ) -> Result<StagedUpdate, UpdaterError>
    where
        F: FnMut(DownloadProgress),
    {
        let never_cancel = AtomicBool::new(false);
        self.download_and_stage_cancellable(available, &never_cancel, on_progress)
    }

    /// Cancellable variant of [`Self::download_and_stage`], checking `cancel` between network reads.
    pub fn download_and_stage_cancellable<F>(
        &self,
        available: &UpdateAvailable,
        cancel: &AtomicBool,
        mut on_progress: F,
    ) -> Result<StagedUpdate, UpdaterError>
    where
        F: FnMut(DownloadProgress),
    {
        if cancel.load(AtomicOrdering::Relaxed) {
            return Err(UpdaterError::DownloadCancelled);
        }
        let prefer_github = self
            .config
            .manifest_endpoints
            .first()
            .is_some_and(|(s, _)| *s == MirrorSource::Github);
        let mut candidates: Vec<(MirrorSource, &str)> = Vec::new();
        if prefer_github {
            if let Some(gh) = available.asset.fallback_url.as_deref() {
                candidates.push((MirrorSource::Github, gh));
            }
            if !available.asset.url.is_empty() {
                candidates.push((MirrorSource::CnCdn, available.asset.url.as_str()));
            }
        } else {
            if !available.asset.url.is_empty() {
                candidates.push((MirrorSource::CnCdn, available.asset.url.as_str()));
            }
            if let Some(gh) = available.asset.fallback_url.as_deref() {
                candidates.push((MirrorSource::Github, gh));
            }
        }
        if candidates.is_empty() {
            return Err(UpdaterError::InvalidManifest(
                "平台更新项缺少可用下载地址".to_string(),
            ));
        }

        let stage_dir = self.config.staging_root.join(format!(
            "{}-{}",
            available.release.version,
            now_unix_secs()
        ));
        fs::create_dir_all(&stage_dir).map_err(|e| UpdaterError::Io(e.to_string()))?;

        let mut errors = Vec::new();
        for (source, url) in candidates {
            if cancel.load(AtomicOrdering::Relaxed) {
                let _ = fs::remove_dir_all(&stage_dir);
                return Err(UpdaterError::DownloadCancelled);
            }
            if let Err(e) = self.validate_url(url) {
                errors.push(format!("{}: {e}", source.label()));
                continue;
            }
            match self.download_verify_and_extract(
                &stage_dir,
                &available.release.version,
                &available.asset,
                source,
                url,
                cancel,
                &mut on_progress,
            ) {
                Ok(staged) => return Ok(staged),
                Err(UpdaterError::DownloadCancelled) => {
                    let _ = fs::remove_dir_all(&stage_dir);
                    return Err(UpdaterError::DownloadCancelled);
                }
                Err(e) => {
                    tracing::warn!(source = source.label(), error = %e, "更新包下载或校验失败，尝试下一个镜像");
                    errors.push(format!("{}: {e}", source.label()));
                }
            }
        }

        let _ = fs::remove_dir_all(&stage_dir);
        Err(UpdaterError::Network(errors.join("；")))
    }

    /// Apply a verified staged update to the active installation and return the relaunch command.
    pub fn apply_staged(&self, staged: &StagedUpdate) -> Result<RelaunchPlan, UpdaterError> {
        let exe =
            self.config.current_exe.as_deref().ok_or_else(|| {
                UpdaterError::ManualOnly("无法定位当前可执行文件路径".to_string())
            })?;

        if self.config.identity.distribution == Distribution::Nix || is_nix_store_path(exe) {
            return Err(UpdaterError::ManualOnly(
                ManualUpdateReason::NixPackage.message(),
            ));
        }

        #[cfg(target_os = "linux")]
        {
            let target = std::env::var_os("APPIMAGE")
                .map(PathBuf::from)
                .unwrap_or_else(|| exe.to_path_buf());
            let new_bin = find_extracted_binary(&staged.extracted_dir, &self.config.app_name)?;
            apply_linux_binary(&target, &new_bin, &self.config.identity.version)
        }

        #[cfg(target_os = "windows")]
        {
            let win_bin = format!("{}.exe", self.config.app_name);
            let new_bin = find_extracted_binary(&staged.extracted_dir, &win_bin)?;
            apply_windows_binary(exe, &new_bin, &self.config.identity.version)
        }

        #[cfg(target_os = "macos")]
        {
            let bundle = find_enclosing_macos_bundle(exe).ok_or_else(|| {
                UpdaterError::ManualOnly("当前非 .app Bundle 启动，请手动替换".to_string())
            })?;
            let new_bundle = find_extracted_macos_bundle(&staged.extracted_dir)?;
            apply_macos_bundle_with_hint(
                &bundle,
                &new_bundle,
                &self.config.identity.version,
                self.config.readonly_macos_volume_hint.as_deref(),
            )
        }
    }

    fn detect_manual_only_reason(&self, release: &ChannelRelease) -> Option<ManualUpdateReason> {
        if self.config.identity.distribution == Distribution::Nix {
            return Some(ManualUpdateReason::NixPackage);
        }
        if let (Ok(local), Ok(min_req)) = (
            semver::Version::parse(
                self.config
                    .identity
                    .version
                    .trim_start_matches('v')
                    .split('-')
                    .next()
                    .unwrap_or("0.1.0"),
            ),
            semver::Version::parse(release.min_updater_version.trim_start_matches('v')),
        ) && local < min_req
        {
            return Some(ManualUpdateReason::UpdaterTooOld {
                min_required: release.min_updater_version.clone(),
                download_hint: self.config.manual_download_hint.clone(),
            });
        }
        if let Some(exe) = self.config.current_exe.as_deref() {
            if is_nix_store_path(exe) {
                return Some(ManualUpdateReason::NixPackage);
            }
            if is_readonly_macos_volume(exe) {
                return Some(ManualUpdateReason::ReadOnlyMacOsVolume {
                    path: exe.to_path_buf(),
                    hint: self.config.readonly_macos_volume_hint.clone(),
                });
            }
            if let Some(parent) = exe.parent()
                && !is_dir_writable(parent)
            {
                return Some(ManualUpdateReason::ReadOnlyInstallDir(parent.to_path_buf()));
            }
        }
        None
    }

    fn fetch_latest_manifest(&self) -> Result<(LatestManifest, MirrorSource), UpdaterError> {
        let mut errors = Vec::new();
        for (source, url) in &self.config.manifest_endpoints {
            if let Err(e) = self.validate_url(url) {
                errors.push(format!("{}: {e}", source.label()));
                continue;
            }
            match self.fetch_manifest_from_url(url) {
                Ok(m) => return Ok((m, *source)),
                Err(e) => {
                    tracing::debug!(source = source.label(), error = %e, "拉取 latest.json 失败");
                    errors.push(format!("{}: {e}", source.label()));
                }
            }
        }
        Err(UpdaterError::Network(errors.join("；")))
    }

    fn fetch_manifest_from_url(&self, url: &str) -> Result<LatestManifest, UpdaterError> {
        let resp = self
            .client
            .get(url)
            .send()
            .map_err(|e| UpdaterError::Network(e.to_string()))?
            .error_for_status()
            .map_err(|e| UpdaterError::Network(e.to_string()))?;

        if resp
            .content_length()
            .is_some_and(|n| n > MAX_MANIFEST_BYTES as u64)
        {
            return Err(UpdaterError::InvalidManifest(
                "latest.json 超过 256 KiB 限制".to_string(),
            ));
        }
        let mut buf = Vec::new();
        resp.take((MAX_MANIFEST_BYTES + 1) as u64)
            .read_to_end(&mut buf)
            .map_err(|e| UpdaterError::Network(e.to_string()))?;
        if buf.len() > MAX_MANIFEST_BYTES {
            return Err(UpdaterError::InvalidManifest(
                "latest.json 超过 256 KiB 限制".to_string(),
            ));
        }
        let manifest: LatestManifest = serde_json::from_slice(&buf)
            .map_err(|e| UpdaterError::InvalidManifest(e.to_string()))?;
        manifest.validate()?;
        Ok(manifest)
    }

    #[allow(clippy::too_many_arguments)]
    fn download_verify_and_extract<F>(
        &self,
        stage_dir: &Path,
        version: &str,
        asset: &PlatformAsset,
        source: MirrorSource,
        url: &str,
        cancel: &AtomicBool,
        on_progress: &mut F,
    ) -> Result<StagedUpdate, UpdaterError>
    where
        F: FnMut(DownloadProgress),
    {
        let mut resp = self
            .client
            .get(url)
            .send()
            .map_err(|e| UpdaterError::Network(e.to_string()))?
            .error_for_status()
            .map_err(|e| UpdaterError::Network(e.to_string()))?;

        let part_path = stage_dir.join(format!("{}.part", asset.filename));
        let final_archive = stage_dir.join(&asset.filename);
        let mut file = fs::File::create(&part_path).map_err(|e| UpdaterError::Io(e.to_string()))?;
        let mut hasher = Sha256::new();
        let mut buf = [0u8; 64 * 1024];
        let mut downloaded = 0u64;

        loop {
            if cancel.load(AtomicOrdering::Relaxed) {
                drop(file);
                let _ = fs::remove_file(&part_path);
                return Err(UpdaterError::DownloadCancelled);
            }
            let n = resp
                .read(&mut buf)
                .map_err(|e| UpdaterError::Network(e.to_string()))?;
            if n == 0 {
                break;
            }
            downloaded += n as u64;
            if downloaded > MAX_ARCHIVE_BYTES || downloaded > asset.size {
                let _ = fs::remove_file(&part_path);
                return Err(UpdaterError::SizeMismatch {
                    expected: asset.size,
                    actual: downloaded,
                });
            }
            hasher.update(&buf[..n]);
            file.write_all(&buf[..n])
                .map_err(|e| UpdaterError::Io(e.to_string()))?;
            on_progress(DownloadProgress {
                downloaded_bytes: downloaded,
                total_bytes: asset.size,
                source,
            });
        }
        file.sync_all()
            .map_err(|e| UpdaterError::Io(e.to_string()))?;
        drop(file);

        if downloaded != asset.size {
            let _ = fs::remove_file(&part_path);
            return Err(UpdaterError::SizeMismatch {
                expected: asset.size,
                actual: downloaded,
            });
        }

        let actual_sha = hex_encode(&hasher.finalize());
        if !actual_sha.eq_ignore_ascii_case(&asset.sha256) {
            let _ = fs::remove_file(&part_path);
            return Err(UpdaterError::ChecksumMismatch {
                expected: asset.sha256.to_ascii_lowercase(),
                actual: actual_sha,
            });
        }

        fs::rename(&part_path, &final_archive).map_err(|e| UpdaterError::Io(e.to_string()))?;

        let extracted_dir = stage_dir.join("extracted");
        fs::create_dir_all(&extracted_dir).map_err(|e| UpdaterError::Io(e.to_string()))?;

        let archive_format = asset.archive_format()?;
        match archive_format {
            "tar.gz" | "tar.gz-app" => extract_tar_gz_safe(&final_archive, &extracted_dir)?,
            "zip" => extract_zip_safe(&final_archive, &extracted_dir)?,
            "appimage" => {
                let dst = extracted_dir.join(&self.config.app_name);
                fs::copy(&final_archive, &dst).map_err(|e| UpdaterError::Io(e.to_string()))?;
            }
            other => {
                return Err(UpdaterError::ArchiveExtract(format!(
                    "未知归档格式: {other}"
                )));
            }
        }

        Ok(StagedUpdate {
            version: version.to_string(),
            archive_path: final_archive,
            extracted_dir,
            archive_format: archive_format.to_string(),
            source,
        })
    }

    fn validate_url(&self, raw: &str) -> Result<(), UpdaterError> {
        let url = reqwest::Url::parse(raw).map_err(|e| UpdaterError::InsecureUrl(e.to_string()))?;
        let ok_scheme = if self.config.allow_insecure_http {
            matches!(url.scheme(), "https" | "http")
        } else {
            url.scheme() == "https"
        };
        if !ok_scheme
            || url.host_str().is_none()
            || !url.username().is_empty()
            || url.password().is_some()
        {
            return Err(UpdaterError::InsecureUrl(raw.to_string()));
        }
        Ok(())
    }
}

/// Compare local build identity against remote release metadata; prevents silent downgrades.
pub fn is_remote_newer(
    local: &BuildIdentity,
    channel: UpdateChannel,
    remote: &ChannelRelease,
) -> bool {
    let same_commit = local
        .commit
        .as_deref()
        .is_some_and(|c| c.eq_ignore_ascii_case(&remote.commit));
    match channel {
        UpdateChannel::Stable => {
            if same_commit {
                return false;
            }
            let local_base = local
                .version
                .trim_start_matches('v')
                .split('-')
                .next()
                .unwrap_or(&local.version);
            let Ok(lv) = semver::Version::parse(local_base) else {
                return false;
            };
            let Ok(rv) = semver::Version::parse(remote.version.trim_start_matches('v')) else {
                return false;
            };
            rv.cmp_precedence(&lv) == Ordering::Greater
        }
        UpdateChannel::Dev => {
            if !remote.is_valid_dev_release() {
                return false;
            }
            if let Some(remote_ord) = remote.dev_order() {
                if let Some(local_b) = local.build {
                    let local_ord = (local_b, local.attempt.unwrap_or(1));
                    if same_commit {
                        return local.channel == UpdateChannel::Dev && remote_ord > local_ord;
                    }
                    return remote_ord > local_ord;
                }
                return !same_commit;
            }
            if same_commit {
                return false;
            }
            if let Some(local_ts) = local.published_at.as_deref()
                && !local_ts.trim().is_empty()
                && !remote.published_at.trim().is_empty()
            {
                return remote.published_at.as_str() > local_ts;
            }
            true
        }
    }
}

/// Validate a relative archive member path against path traversal, drive prefixes, and Windows ADS.
pub fn validate_archive_member_path(rel: &Path) -> Result<PathBuf, UpdaterError> {
    let raw = rel.to_string_lossy();
    if raw.is_empty() || raw.contains(':') || raw.starts_with('/') || raw.starts_with('\\') {
        return Err(UpdaterError::UnsafeArchivePath(raw.into_owned()));
    }
    let mut clean = PathBuf::new();
    for comp in rel.components() {
        match comp {
            Component::Normal(part) => {
                let s = part.to_string_lossy();
                if s.contains(':') || s.contains('\\') {
                    return Err(UpdaterError::UnsafeArchivePath(raw.into_owned()));
                }
                clean.push(part);
            }
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(UpdaterError::UnsafeArchivePath(raw.into_owned()));
            }
        }
    }
    if clean.as_os_str().is_empty() {
        return Err(UpdaterError::UnsafeArchivePath(raw.into_owned()));
    }
    Ok(clean)
}

/// Safely extract a `.tar.gz` archive (rejecting path traversal and symlinks).
pub fn extract_tar_gz_safe(archive_path: &Path, dst_dir: &Path) -> Result<(), UpdaterError> {
    let file = fs::File::open(archive_path).map_err(|e| UpdaterError::Io(e.to_string()))?;
    let mut archive = Archive::new(GzDecoder::new(file));
    for entry_res in archive
        .entries()
        .map_err(|e| UpdaterError::ArchiveExtract(e.to_string()))?
    {
        let mut entry = entry_res.map_err(|e| UpdaterError::ArchiveExtract(e.to_string()))?;
        let etype = entry.header().entry_type();
        if etype.is_symlink() || etype.is_hard_link() {
            return Err(UpdaterError::UnsafeArchivePath(
                "不允许归档内包含符号链接或硬链接".to_string(),
            ));
        }
        let path = entry
            .path()
            .map_err(|e| UpdaterError::ArchiveExtract(e.to_string()))?;
        let safe_rel = validate_archive_member_path(&path)?;
        let out_path = dst_dir.join(safe_rel);
        if etype.is_dir() {
            fs::create_dir_all(&out_path).map_err(|e| UpdaterError::Io(e.to_string()))?;
        } else if etype.is_file() {
            if let Some(parent) = out_path.parent() {
                fs::create_dir_all(parent).map_err(|e| UpdaterError::Io(e.to_string()))?;
            }
            let mut out =
                fs::File::create(&out_path).map_err(|e| UpdaterError::Io(e.to_string()))?;
            std::io::copy(&mut entry, &mut out).map_err(|e| UpdaterError::Io(e.to_string()))?;
        }
    }
    Ok(())
}

/// Safely extract a `.zip` archive (rejecting path traversal, drive prefixes, and ADS).
pub fn extract_zip_safe(archive_path: &Path, dst_dir: &Path) -> Result<(), UpdaterError> {
    let file = fs::File::open(archive_path).map_err(|e| UpdaterError::Io(e.to_string()))?;
    let mut zip = ZipArchive::new(file).map_err(|e| UpdaterError::ArchiveExtract(e.to_string()))?;
    for i in 0..zip.len() {
        let mut entry = zip
            .by_index(i)
            .map_err(|e| UpdaterError::ArchiveExtract(e.to_string()))?;
        let name = entry.name().to_string();
        if name.ends_with('/') {
            let trimmed = name.trim_end_matches('/');
            if !trimmed.is_empty() {
                let safe_rel = validate_archive_member_path(Path::new(trimmed))?;
                fs::create_dir_all(dst_dir.join(safe_rel))
                    .map_err(|e| UpdaterError::Io(e.to_string()))?;
            }
            continue;
        }
        let safe_rel = validate_archive_member_path(Path::new(&name))?;
        let out_path = dst_dir.join(safe_rel);
        if let Some(parent) = out_path.parent() {
            fs::create_dir_all(parent).map_err(|e| UpdaterError::Io(e.to_string()))?;
        }
        let mut out = fs::File::create(&out_path).map_err(|e| UpdaterError::Io(e.to_string()))?;
        std::io::copy(&mut entry, &mut out).map_err(|e| UpdaterError::Io(e.to_string()))?;
    }
    Ok(())
}

/// Linux atomic binary replacement (`same-dir .new -> chmod 0755 -> fsync -> rename(2)`).
pub fn apply_linux_binary(
    current_exe: &Path,
    new_binary: &Path,
    old_version: &str,
) -> Result<RelaunchPlan, UpdaterError> {
    if is_nix_store_path(current_exe) {
        return Err(UpdaterError::ManualOnly(
            ManualUpdateReason::NixPackage.message(),
        ));
    }
    let parent = current_exe
        .parent()
        .ok_or_else(|| UpdaterError::ApplyFailed("无法解析目标父目录".to_string()))?;
    let stem = current_exe
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("app");
    let staged_new = parent.join(format!(".{stem}.new.{}", std::process::id()));
    fs::copy(new_binary, &staged_new).map_err(|e| UpdaterError::ApplyFailed(e.to_string()))?;

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&staged_new, fs::Permissions::from_mode(0o755))
            .map_err(|e| UpdaterError::ApplyFailed(e.to_string()))?;
    }

    if let Ok(f) = fs::File::open(&staged_new) {
        let _ = f.sync_all();
    }

    if let Err(e) = fs::rename(&staged_new, current_exe) {
        let _ = fs::remove_file(&staged_new);
        return Err(UpdaterError::ApplyFailed(e.to_string()));
    }

    Ok(RelaunchPlan {
        executable: current_exe.to_path_buf(),
        args: vec!["--updated-from".to_string(), old_version.to_string()],
    })
}

/// Windows in-place atomic swap (`current.exe -> current.old.exe`, `new.exe -> current.exe`, rollback on failure).
pub fn apply_windows_binary(
    current_exe: &Path,
    new_binary: &Path,
    old_version: &str,
) -> Result<RelaunchPlan, UpdaterError> {
    let parent = current_exe
        .parent()
        .ok_or_else(|| UpdaterError::ApplyFailed("无法解析目标父目录".to_string()))?;
    let stem = current_exe
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("app");
    let staged_new = parent.join(format!("{stem}.new.exe"));
    let backup_old = parent.join(format!("{stem}.old.exe"));

    if backup_old.exists() {
        let _ = fs::remove_file(&backup_old);
    }
    fs::copy(new_binary, &staged_new).map_err(|e| UpdaterError::ApplyFailed(e.to_string()))?;

    if let Err(e) = fs::rename(current_exe, &backup_old) {
        let _ = fs::remove_file(&staged_new);
        return Err(UpdaterError::ApplyFailed(format!(
            "重命名旧可执行文件失败: {e}"
        )));
    }

    if let Err(e) = fs::rename(&staged_new, current_exe) {
        // Automatic rollback so the original installation remains intact.
        let _ = fs::rename(&backup_old, current_exe);
        let _ = fs::remove_file(&staged_new);
        return Err(UpdaterError::ApplyFailed(format!(
            "替换新可执行文件失败（已回滚）: {e}"
        )));
    }

    Ok(RelaunchPlan {
        executable: current_exe.to_path_buf(),
        args: vec![
            "--cleanup-old-binary".to_string(),
            backup_old.display().to_string(),
            "--updated-from".to_string(),
            old_version.to_string(),
        ],
    })
}

/// macOS `.app` bundle atomic swap (`bundle -> .old`, `new_bundle -> bundle`, rollback on error).
pub fn apply_macos_bundle(
    current_bundle: &Path,
    new_bundle: &Path,
    old_version: &str,
) -> Result<RelaunchPlan, UpdaterError> {
    apply_macos_bundle_with_hint(current_bundle, new_bundle, old_version, None)
}

/// macOS `.app` bundle atomic swap with optional custom read-only volume prompt template.
pub fn apply_macos_bundle_with_hint(
    current_bundle: &Path,
    new_bundle: &Path,
    old_version: &str,
    readonly_volume_hint: Option<&str>,
) -> Result<RelaunchPlan, UpdaterError> {
    if is_readonly_macos_volume(current_bundle) {
        return Err(UpdaterError::ManualOnly(
            ManualUpdateReason::ReadOnlyMacOsVolume {
                path: current_bundle.to_path_buf(),
                hint: readonly_volume_hint.map(ToString::to_string),
            }
            .message(),
        ));
    }
    let parent = current_bundle
        .parent()
        .ok_or_else(|| UpdaterError::ApplyFailed("无法解析 .app 父目录".to_string()))?;
    let bundle_name = current_bundle
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("app.app");
    let pid = std::process::id();
    let backup_old = parent.join(format!(".{bundle_name}.old.{pid}"));

    if backup_old.exists() {
        let _ = fs::remove_dir_all(&backup_old);
    }
    fs::rename(current_bundle, &backup_old)
        .map_err(|e| UpdaterError::ApplyFailed(format!("备份旧 .app 失败: {e}")))?;

    if let Err(e) = fs::rename(new_bundle, current_bundle) {
        let _ = fs::rename(&backup_old, current_bundle);
        return Err(UpdaterError::ApplyFailed(format!(
            "替换新 .app 失败（已回滚）: {e}"
        )));
    }

    let _ = fs::remove_dir_all(&backup_old);

    Ok(RelaunchPlan {
        executable: PathBuf::from("open"),
        args: vec![
            "-n".to_string(),
            current_bundle.display().to_string(),
            "--args".to_string(),
            "--updated-from".to_string(),
            old_version.to_string(),
        ],
    })
}

/// Cleanup helper invoked by `--cleanup-old-binary <path>` after relaunching on Windows.
pub fn cleanup_old_binary(old_path: &Path) -> Result<bool, UpdaterError> {
    if !old_path.exists() {
        return Ok(false);
    }
    // Guard against accidental arbitrary deletion: only delete `.old.exe` / `.old` files.
    let name = old_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or_default();
    if !(name.ends_with(".old.exe") || name.contains(".old.")) {
        return Err(UpdaterError::ApplyFailed(format!(
            "拒绝清理非更新备份路径: {}",
            old_path.display()
        )));
    }
    for attempt in 0..10 {
        match fs::remove_file(old_path) {
            Ok(()) => return Ok(true),
            Err(_) if attempt < 9 => std::thread::sleep(Duration::from_millis(100)),
            Err(e) => return Err(UpdaterError::Io(e.to_string())),
        }
    }
    Ok(false)
}

/// Spawn the relaunched process from a [`RelaunchPlan`].
pub fn spawn_relaunch(plan: &RelaunchPlan) -> Result<(), UpdaterError> {
    Command::new(&plan.executable)
        .args(&plan.args)
        .spawn()
        .map(|_| ())
        .map_err(|e| UpdaterError::ApplyFailed(format!("重启新进程失败: {e}")))
}

pub fn is_readonly_macos_volume(path: &Path) -> bool {
    path.starts_with("/Volumes")
}

#[allow(dead_code)]
fn find_extracted_binary(extracted_dir: &Path, binary_name: &str) -> Result<PathBuf, UpdaterError> {
    let direct = extracted_dir.join(binary_name);
    if direct.is_file() {
        return Ok(direct);
    }
    for entry in fs::read_dir(extracted_dir).map_err(|e| UpdaterError::Io(e.to_string()))? {
        let entry = entry.map_err(|e| UpdaterError::Io(e.to_string()))?;
        let p = entry.path();
        if p.is_dir() {
            let nested = p.join(binary_name);
            if nested.is_file() {
                return Ok(nested);
            }
        }
    }
    Err(UpdaterError::ArchiveExtract(format!(
        "归档中未找到预期可执行文件: {binary_name}"
    )))
}

#[allow(dead_code)]
fn find_enclosing_macos_bundle(exe: &Path) -> Option<PathBuf> {
    exe.ancestors()
        .find(|p| p.extension().and_then(|e| e.to_str()) == Some("app"))
        .map(Path::to_path_buf)
}

#[allow(dead_code)]
fn find_extracted_macos_bundle(extracted_dir: &Path) -> Result<PathBuf, UpdaterError> {
    for entry in fs::read_dir(extracted_dir).map_err(|e| UpdaterError::Io(e.to_string()))? {
        let p = entry.map_err(|e| UpdaterError::Io(e.to_string()))?.path();
        if p.is_dir() && p.extension().and_then(|e| e.to_str()) == Some("app") {
            return Ok(p);
        }
    }
    Err(UpdaterError::ArchiveExtract(
        "归档中未找到 .app Bundle".to_string(),
    ))
}

fn is_dir_writable(dir: &Path) -> bool {
    tempfile::NamedTempFile::new_in(dir).is_ok()
}

fn is_safe_token(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 128
        && !s.contains("..")
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._+-".contains(&b))
}

fn is_hex_len(s: &str, expected: usize) -> bool {
    s.len() == expected && s.bytes().all(|b| b.is_ascii_hexdigit())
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
