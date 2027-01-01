#![forbid(unsafe_code)]

//! Pure `ModelManifest` v1 schema, version validation (`v<major>[.<minor>][-MMDD]`),
//! ABI compatibility checks, and RFC 3339 UTC timestamp sorting.
//!
//! Zero network, filesystem, or host-path dependencies.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::icxv::{ICXV_ABI_VERSION_V2, IcxvCheckpoint, IcxvCheckpointV2};

/// Canonical manifest JSON schema version.
pub const MANIFEST_SCHEMA_VERSION: u32 = 1;

/// Upper bound on manifest JSON payload size (256 KiB).
pub const MAX_MANIFEST_BYTES: usize = 256 * 1024;

/// Canonical `ICXV` model binary format tag.
pub const CANONICAL_FORMAT: &str = "icxv";

/// Self-describing `ICXV` model binary format tag.
pub const ICXV_FORMAT: &str = "icxv";

/// Highest `ICXV` binary ABI version supported by this crate.
pub const ICXV_MAX_ABI: u32 = ICXV_ABI_VERSION_V2 as u32;

/// Highest binary ABI version supported by this application (`ICXV abi=1..=2`).
pub const APP_MAX_ABI: u32 = ICXV_MAX_ABI;

/// Upper bound on a single RL model checkpoint download (64 MiB).
pub const MAX_MODEL_BYTES: u64 = 64 * 1024 * 1024;

/// Canonical GitHub Release tag prefix for RL model releases
/// (`model-v1`, `model-v1-1230`, `model-v1.1`, `model-v1.1-0115`, `model-v2`).
pub const MODEL_RELEASE_TAG_PREFIX: &str = "model-";

/// Default domestic CDN release mirror base URL.
pub const DEFAULT_CN_CDN_BASE: &str = "https://cdn.icexiv.top/releases/icexiv-craft";

/// Default GitHub Release download mirror base URL.
pub const DEFAULT_GITHUB_RELEASE_BASE: &str =
    "https://github.com/icexiv/icexiv-craft/releases/download";

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum ManifestValidationError {
    #[error("不支持的模型清单 schema_version: {0}")]
    UnsupportedSchema(u32),
    #[error("模型清单无效: {0}")]
    InvalidManifest(String),
}

/// Forward-compatible model capability enum.
///
/// Unknown capability strings introduced by future manifests deserialize into `Unknown(String)`
/// instead of failing deserialization. Variant declaration order matches the canonical JSON order.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ModelCapability {
    ExpertPuct,
    UnifiedUtility,
    Splendorous175,
    CosmicSteadyHand,
    StepPenaltySlider,
    ExpectedSteps,
    AutoSpeedMode,
    Unknown(String),
}

impl ModelCapability {
    pub fn as_str(&self) -> &str {
        match self {
            Self::ExpertPuct => "expert_puct",
            Self::UnifiedUtility => "unified_utility",
            Self::Splendorous175 => "splendorous_175",
            Self::CosmicSteadyHand => "cosmic_steady_hand",
            Self::StepPenaltySlider => "step_penalty_slider",
            Self::ExpectedSteps => "expected_steps",
            Self::AutoSpeedMode => "auto_speed_mode",
            Self::Unknown(s) => s.as_str(),
        }
    }
}

impl From<String> for ModelCapability {
    fn from(s: String) -> Self {
        match s.as_str() {
            "expert_puct" => Self::ExpertPuct,
            "unified_utility" => Self::UnifiedUtility,
            "splendorous_175" => Self::Splendorous175,
            "cosmic_steady_hand" => Self::CosmicSteadyHand,
            "step_penalty_slider" => Self::StepPenaltySlider,
            "expected_steps" => Self::ExpectedSteps,
            "auto_speed_mode" => Self::AutoSpeedMode,
            _ => Self::Unknown(s),
        }
    }
}

impl From<&str> for ModelCapability {
    fn from(s: &str) -> Self {
        match s {
            "expert_puct" => Self::ExpertPuct,
            "unified_utility" => Self::UnifiedUtility,
            "splendorous_175" => Self::Splendorous175,
            "cosmic_steady_hand" => Self::CosmicSteadyHand,
            "step_penalty_slider" => Self::StepPenaltySlider,
            "expected_steps" => Self::ExpectedSteps,
            "auto_speed_mode" => Self::AutoSpeedMode,
            _ => Self::Unknown(s.to_string()),
        }
    }
}

impl Serialize for ModelCapability {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for ModelCapability {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = String::deserialize(deserializer)?;
        Ok(Self::from(raw))
    }
}

/// Typed capability set driving dynamic UI widget gating.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ModelCapabilities {
    inner: BTreeSet<ModelCapability>,
}

impl ModelCapabilities {
    pub fn new(caps: impl IntoIterator<Item = ModelCapability>) -> Self {
        Self {
            inner: caps.into_iter().collect(),
        }
    }

    /// Derive baseline capabilities purely from an `ICXV` header `abi_version` (for local `.icxv` imports
    /// or manifest entries that omit explicit `capabilities`).
    pub fn from_icxv_abi_version(abi_version: u32) -> Self {
        let mut caps = BTreeSet::new();
        if abi_version >= 1 {
            caps.insert(ModelCapability::ExpertPuct);
            caps.insert(ModelCapability::UnifiedUtility);
            caps.insert(ModelCapability::Splendorous175);
            caps.insert(ModelCapability::CosmicSteadyHand);
            caps.insert(ModelCapability::StepPenaltySlider);
            caps.insert(ModelCapability::ExpectedSteps);
            caps.insert(ModelCapability::AutoSpeedMode);
        }
        Self { inner: caps }
    }

    pub fn contains(&self, cap: &ModelCapability) -> bool {
        self.inner.contains(cap)
    }

    pub fn iter(&self) -> impl Iterator<Item = &ModelCapability> {
        self.inner.iter()
    }

    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    pub fn len(&self) -> usize {
        self.inner.len()
    }

    pub fn supports_unified_utility(&self) -> bool {
        self.contains(&ModelCapability::UnifiedUtility)
    }

    pub fn supports_splendorous_175(&self) -> bool {
        self.contains(&ModelCapability::Splendorous175)
    }

    pub fn supports_cosmic_steady_hand(&self) -> bool {
        self.contains(&ModelCapability::CosmicSteadyHand)
    }

    pub fn supports_step_penalty_slider(&self) -> bool {
        self.contains(&ModelCapability::StepPenaltySlider)
    }

    pub fn supports_expected_steps(&self) -> bool {
        self.contains(&ModelCapability::ExpectedSteps)
    }

    pub fn supports_auto_speed_mode(&self) -> bool {
        self.contains(&ModelCapability::AutoSpeedMode)
    }
}

/// Compatibility state of a manifest entry against the supported `ICXV` format and ABI version.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CompatibilityStatus {
    Compatible,
    IncompatibleAppTooOld {
        required_app_version: String,
        abi_version: u32,
        max_supported_abi: u32,
    },
}

impl CompatibilityStatus {
    pub fn is_compatible(&self) -> bool {
        matches!(self, Self::Compatible)
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BaseMirrors {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cn_cdn: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub github_release: Option<String>,
}

impl BaseMirrors {
    /// Canonical default mirrors for `icexiv-craft-rl` releases.
    pub fn default_mirrors() -> Self {
        Self {
            cn_cdn: Some(DEFAULT_CN_CDN_BASE.to_string()),
            github_release: Some(DEFAULT_GITHUB_RELEASE_BASE.to_string()),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelArch {
    pub feature_dim: usize,
    pub hidden_dim: usize,
    pub num_res_blocks: usize,
    pub action_dim: usize,
    pub value_heads: usize,
    pub param_count: usize,
}

impl ModelArch {
    pub fn from_icxv(ckpt: &IcxvCheckpoint, param_count: usize) -> Self {
        Self {
            feature_dim: usize::from(ckpt.header.feature_dim),
            hidden_dim: usize::from(ckpt.header.hidden_dim),
            num_res_blocks: usize::from(ckpt.header.num_blocks),
            action_dim: usize::from(ckpt.header.num_actions),
            value_heads: usize::from(ckpt.header.num_value_logits),
            param_count,
        }
    }

    /// Populate all 6 required `ModelArch` fields from an `ICXV abi=2` (`V_as + PiTiny`) checkpoint
    /// so deployed `v0.1.x` clients continue deserializing `manifest.json` cleanly.
    pub fn from_icxv_v2(ckpt: &IcxvCheckpointV2) -> Self {
        let policy_params = if ckpt.policy_model.is_some() {
            crate::policy_v2_tiny::PiTiny::param_count()
        } else {
            0
        };
        Self {
            feature_dim: usize::from(ckpt.header.v_in_dim),
            hidden_dim: usize::from(ckpt.header.v_h1_dim),
            num_res_blocks: 0,
            action_dim: usize::from(ckpt.header.num_actions),
            value_heads: crate::nnue_v2::NNUE_OUT_DIM,
            param_count: ckpt.value_model.instance_param_count() + policy_params,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelUrls {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cn_cdn: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub github_release: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ModelBenchmarks {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suite: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pure_latency_us: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub puct_50ms_utility: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub puct_50ms_completion_pct: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub puct_50ms_full_quality_pct: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub puct_50ms_mean_steps: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notes: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelEntry {
    pub id: String,
    pub version: String,
    pub display_name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notes_url: Option<String>,
    pub released_at: String,
    pub abi_version: u32,
    pub format: String,
    pub arch: ModelArch,
    #[serde(default)]
    pub capabilities: ModelCapabilities,
    pub sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fnv1a_64: Option<String>,
    pub size_bytes: u64,
    pub filename: String,
    pub urls: ModelUrls,
    #[serde(default)]
    pub benchmarks: ModelBenchmarks,
    #[serde(default = "default_min_app_version")]
    pub min_app_version: String,
    #[serde(default)]
    pub deprecated: bool,
}

fn default_min_app_version() -> String {
    "0.1.0".to_string()
}

impl ModelEntry {
    /// Return trimmed non-empty summary copy for UI display, if provided.
    pub fn summary_text(&self) -> Option<&str> {
        self.summary
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
    }

    /// Return trimmed valid `https://` notes/report URL, if provided.
    pub fn https_notes_url(&self) -> Option<&str> {
        self.notes_url.as_deref().map(str::trim).filter(|u| {
            u.starts_with("https://")
                && u.len() > "https://".len()
                && !u.contains(char::is_whitespace)
        })
    }

    pub fn compatibility(&self) -> CompatibilityStatus {
        self.compatibility_against(ICXV_MAX_ABI)
    }

    pub fn compatibility_against(&self, max_supported_abi: u32) -> CompatibilityStatus {
        if self.format != ICXV_FORMAT {
            return CompatibilityStatus::IncompatibleAppTooOld {
                required_app_version: self.min_app_version.clone(),
                abi_version: self.abi_version,
                max_supported_abi,
            };
        }
        if check_icxv_version_abi_gate(&self.version, self.abi_version, max_supported_abi).is_err()
        {
            return CompatibilityStatus::IncompatibleAppTooOld {
                required_app_version: self.min_app_version.clone(),
                abi_version: self.abi_version,
                max_supported_abi,
            };
        }
        CompatibilityStatus::Compatible
    }

    /// Return effective capabilities combining manifest declarations with ICXV ABI baseline.
    pub fn effective_capabilities(&self) -> ModelCapabilities {
        if self.capabilities.iter().next().is_some() {
            self.capabilities.clone()
        } else if self.format == ICXV_FORMAT {
            ModelCapabilities::from_icxv_abi_version(self.abi_version)
        } else {
            ModelCapabilities::default()
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelManifest {
    pub schema_version: u32,
    pub generated_at: String,
    #[serde(default)]
    pub base_mirrors: BaseMirrors,
    pub default_model_id: String,
    pub models: Vec<ModelEntry>,
}

impl ModelManifest {
    pub fn validate(&self) -> Result<(), ManifestValidationError> {
        if self.schema_version != MANIFEST_SCHEMA_VERSION {
            return Err(ManifestValidationError::UnsupportedSchema(
                self.schema_version,
            ));
        }
        if self.models.is_empty() {
            return Err(ManifestValidationError::InvalidManifest(
                "models 列表为空".to_string(),
            ));
        }
        for m in &self.models {
            if !is_safe_token(&m.id) || !is_safe_token(&m.filename) {
                return Err(ManifestValidationError::InvalidManifest(format!(
                    "非法的模型 ID 或文件名: {} / {}",
                    m.id, m.filename
                )));
            }
            if !is_valid_sha256(&m.sha256) {
                return Err(ManifestValidationError::InvalidManifest(format!(
                    "模型 {} 的 sha256 格式无效",
                    m.id
                )));
            }
            if m.size_bytes == 0 || m.size_bytes > MAX_MODEL_BYTES {
                return Err(ManifestValidationError::InvalidManifest(format!(
                    "模型 {} 的 size_bytes 无效: {}",
                    m.id, m.size_bytes
                )));
            }
            if !is_safe_token(&m.format) {
                return Err(ManifestValidationError::InvalidManifest(format!(
                    "模型 {} 的格式字段无效: {}",
                    m.id, m.format
                )));
            }
            // Per-entry forward compatibility: unknown future formats or newer ABI versions
            // (`abi_version > ICXV_MAX_ABI`) are accepted at the manifest level and marked
            // `IncompatibleAppTooOld` per entry via `ModelEntry::compatibility()` so older
            // clients never reject an entire catalog when a future model format/ABI ships.
            if m.format == ICXV_FORMAT && m.abi_version <= ICXV_MAX_ABI {
                let parsed = parse_model_version(&m.version).map_err(|e| {
                    ManifestValidationError::InvalidManifest(format!("模型 {} 版本无效: {e}", m.id))
                })?;
                if parsed.major != m.abi_version {
                    return Err(ManifestValidationError::InvalidManifest(format!(
                        "模型 {} 的主版本号 v{} 与 abi_version={} 不一致",
                        m.id, parsed.major, m.abi_version
                    )));
                }
            }
        }
        Ok(())
    }

    pub fn find_model(&self, id: &str) -> Option<&ModelEntry> {
        self.models.iter().find(|m| m.id == id)
    }

    /// Return all models ordered by `released_at` UTC timestamp descending (newest first).
    pub fn models_by_released_at_desc(&self) -> Vec<&ModelEntry> {
        let mut entries: Vec<&ModelEntry> = self.models.iter().collect();
        entries.sort_by(|a, b| compare_models_by_released_at_desc(a, b));
        entries
    }

    /// Return ABI-compatible models ordered by `released_at` UTC timestamp descending.
    pub fn compatible_models_by_released_at_desc(&self) -> Vec<&ModelEntry> {
        let mut entries: Vec<&ModelEntry> = self
            .models
            .iter()
            .filter(|m| m.compatibility().is_compatible())
            .collect();
        entries.sort_by(|a, b| compare_models_by_released_at_desc(a, b));
        entries
    }

    /// Return all models ordered by numeric version `(X, Y)` descending, breaking ties by `released_at` UTC descending.
    pub fn models_by_version_desc(&self) -> Vec<&ModelEntry> {
        let mut entries: Vec<&ModelEntry> = self.models.iter().collect();
        entries.sort_by(|a, b| compare_models_by_version_desc(a, b));
        entries
    }

    /// Return ABI-compatible models ordered by numeric version `(X, Y)` descending, breaking ties by `released_at` UTC descending.
    pub fn compatible_models_by_version_desc(&self) -> Vec<&ModelEntry> {
        let mut entries: Vec<&ModelEntry> = self
            .models
            .iter()
            .filter(|m| m.compatibility().is_compatible())
            .collect();
        entries.sort_by(|a, b| compare_models_by_version_desc(a, b));
        entries
    }

    pub fn default_compatible_model(&self) -> Option<&ModelEntry> {
        self.find_model(&self.default_model_id)
            .filter(|m| m.compatibility().is_compatible())
            .or_else(|| {
                let compatible = self.compatible_models_by_version_desc();
                compatible
                    .iter()
                    .copied()
                    .find(|m| !m.deprecated)
                    .or_else(|| compatible.into_iter().next())
            })
    }
}

fn is_positive_decimal(segment: &str) -> bool {
    let bytes = segment.as_bytes();
    !bytes.is_empty() && matches!(bytes[0], b'1'..=b'9') && bytes.iter().all(u8::is_ascii_digit)
}

fn max_days_in_month_any_year(month: u8) -> Option<u8> {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => Some(31),
        4 | 6 | 9 | 11 => Some(30),
        2 => Some(29),
        _ => None,
    }
}

/// Validate the tiered model version format:
/// `vX`, `vX-MMDD`, `vX.Y`, or `vX.Y-MMDD` (with `X >= 1`, `Y >= 1`, no `.0`, no leading zeros,
/// and calendar-valid `MMDD`).
pub fn validate_model_version(version: &str) -> Result<(), String> {
    parse_model_version(version).map(|_| ())
}

/// Validate a GitHub Release tag for RL model releases (`model-{version}`,
/// e.g. `model-v1`, `model-v1-1230`, `model-v1.1`, `model-v1.1-0115`, `model-v2`).
pub fn validate_model_release_tag(tag: &str) -> Result<(), String> {
    model_version_from_release_tag(tag).map(|_| ())
}

/// Extract the canonical model version (`vX[.<Y>][-MMDD]`) from a `model-*` release tag.
pub fn model_version_from_release_tag(tag: &str) -> Result<&str, String> {
    let Some(version) = tag.strip_prefix(MODEL_RELEASE_TAG_PREFIX) else {
        return Err(format!(
            "invalid model release tag {tag:?}: expected {MODEL_RELEASE_TAG_PREFIX}v<X>[.<Y>][-MMDD] (e.g. model-v1, model-v1-1230, model-v1.1, model-v2)"
        ));
    };
    parse_model_version(version).map_err(|_| {
        format!(
            "invalid model release tag {tag:?}: expected {MODEL_RELEASE_TAG_PREFIX}v<X>[.<Y>][-MMDD] (e.g. model-v1, model-v1-1230, model-v1.1, model-v2)"
        )
    })?;
    Ok(version)
}

/// Build the canonical `model-*` GitHub Release tag from a validated model version (`v1` -> `model-v1`).
pub fn release_tag_from_model_version(version: &str) -> Result<String, String> {
    validate_model_version(version)?;
    Ok(format!("{MODEL_RELEASE_TAG_PREFIX}{version}"))
}

/// Parse an RFC 3339 / ISO-8601 timestamp (e.g. `2026-12-26T14:30:00Z` or `+08:00`)
/// into `(unix_secs, nanos)` in UTC for reliable cross-year ordering.
pub fn parse_rfc3339_utc(ts: &str) -> Option<(i64, u32)> {
    let s = ts.trim();
    let bytes = s.as_bytes();
    if bytes.len() < 20 {
        return None;
    }
    if bytes[4] != b'-'
        || bytes[7] != b'-'
        || !matches!(bytes[10], b'T' | b't' | b' ')
        || bytes[13] != b':'
        || bytes[16] != b':'
    {
        return None;
    }

    let year: i64 = s[0..4].parse().ok()?;
    let month: u32 = s[5..7].parse().ok()?;
    let day: u32 = s[8..10].parse().ok()?;
    let hour: u32 = s[11..13].parse().ok()?;
    let minute: u32 = s[14..16].parse().ok()?;
    let second: u32 = s[17..19].parse().ok()?;

    let max_day = days_in_month(year, month)?;
    if day == 0 || day > max_day || hour > 23 || minute > 59 || second > 60 {
        return None;
    }

    let mut rest = &s[19..];
    let mut nanos: u32 = 0;
    if let Some(after_dot) = rest.strip_prefix('.') {
        let frac_len = after_dot.bytes().take_while(u8::is_ascii_digit).count();
        if frac_len == 0 {
            return None;
        }
        let frac = &after_dot[..frac_len];
        let mut scale = 100_000_000u32;
        for b in frac.bytes().take(9) {
            nanos += u32::from(b - b'0') * scale;
            scale /= 10;
        }
        rest = &after_dot[frac_len..];
    }

    let tz_offset_secs: i64 = if matches!(rest, "Z" | "z") {
        0
    } else if rest.len() == 6
        && matches!(rest.as_bytes()[0], b'+' | b'-')
        && rest.as_bytes()[3] == b':'
    {
        let tz_h: i64 = rest[1..3].parse().ok()?;
        let tz_m: i64 = rest[4..6].parse().ok()?;
        if !(0..=23).contains(&tz_h) || !(0..=59).contains(&tz_m) {
            return None;
        }
        let mag = tz_h * 3600 + tz_m * 60;
        if rest.as_bytes()[0] == b'+' {
            mag
        } else {
            -mag
        }
    } else {
        return None;
    };

    let days = days_from_civil(year, month, day);
    let local_secs = days
        .checked_mul(86_400)?
        .checked_add(i64::from(hour) * 3600 + i64::from(minute) * 60 + i64::from(second))?;
    let utc_secs = local_secs.checked_sub(tz_offset_secs)?;
    Some((utc_secs, nanos))
}

/// Parsed canonical model version `(major, minor, date_mmdd)` following the tiered scheme:
///
/// - `v<X>` -> `(X, 0, None)` where `X >= 1` (`Y=0` must omit `.0`)
/// - `v<X>-<MMDD>` -> `(X, 0, Some((MM, DD)))` (same-ABI/same-arch retrain hotfix)
/// - `v<X>.<Y>` -> `(X, Y, None)` where `X >= 1, Y >= 1` (same-ABI compatible arch upgrade)
/// - `v<X>.<Y>-<MMDD>` -> `(X, Y, Some((MM, DD)))` (retrain hotfix of `vX.Y`)
///
/// Total ordering: `major` asc -> `minor` asc -> `date_mmdd` (`None < Some((mm, dd))`),
/// ensuring `v1 < v1-1228 < v1-1230 < v1.1 < v1.1-0115 < v2`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ModelVersion {
    pub major: u32,
    pub minor: u32,
    pub date_mmdd: Option<(u8, u8)>,
}

impl ModelVersion {
    #[inline]
    pub const fn new(major: u32, minor: u32) -> Self {
        Self {
            major,
            minor,
            date_mmdd: None,
        }
    }

    #[inline]
    pub const fn with_date(major: u32, minor: u32, month: u8, day: u8) -> Self {
        Self {
            major,
            minor,
            date_mmdd: Some((month, day)),
        }
    }

    #[inline]
    pub const fn as_tuple(self) -> (u32, u32, Option<(u8, u8)>) {
        (self.major, self.minor, self.date_mmdd)
    }

    /// Canonical GitHub release tag (`model-vX`, `model-vX-MMDD`, `model-vX.Y`, or `model-vX.Y-MMDD`).
    pub fn release_tag(self) -> String {
        format!("{MODEL_RELEASE_TAG_PREFIX}{self}")
    }
}

impl std::fmt::Display for ModelVersion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.minor == 0 {
            write!(f, "v{}", self.major)?;
        } else {
            write!(f, "v{}.{}", self.major, self.minor)?;
        }
        if let Some((mm, dd)) = self.date_mmdd {
            write!(f, "-{mm:02}{dd:02}")?;
        }
        Ok(())
    }
}

/// Strictly parse canonical `v<X>`, `v<X>-<MMDD>`, `v<X>.<Y>`, or `v<X>.<Y>-<MMDD>`.
///
/// Strictly rejects `.0` (e.g. `v1.0`, `v1.0-1230`), leading zeros (`v01`, `v1.02`), zero major
/// (`v0`), three-segment semver (`v1.2.3`), or invalid calendar dates (`v1-0230`, `v1-1301`).
pub fn parse_model_version(version: &str) -> Result<ModelVersion, String> {
    let err = || {
        format!(
            "invalid model version {version:?}: expected v<X>[.<Y>][-MMDD] with X>=1, Y>=1 (no .0, valid calendar MMDD)"
        )
    };
    let Some(rest) = version.strip_prefix('v') else {
        return Err(err());
    };
    let (core, date_opt) = match rest.split_once('-') {
        Some((c, d)) => (c, Some(d)),
        None => (rest, None),
    };
    let mut parts = core.split('.');
    let Some(major_str) = parts.next() else {
        return Err(err());
    };
    if !is_positive_decimal(major_str) {
        return Err(err());
    }
    let major: u32 = major_str.parse().map_err(|_| err())?;
    let minor: u32 = match parts.next() {
        None => 0,
        Some(minor_str) => {
            if !is_positive_decimal(minor_str) {
                return Err(err());
            }
            minor_str.parse().map_err(|_| err())?
        }
    };
    if parts.next().is_some() {
        return Err(err());
    }
    let date_mmdd = if let Some(mmdd) = date_opt {
        let b = mmdd.as_bytes();
        if b.len() != 4 || !b.iter().all(u8::is_ascii_digit) {
            return Err(err());
        }
        let month = (b[0] - b'0') * 10 + (b[1] - b'0');
        let day = (b[2] - b'0') * 10 + (b[3] - b'0');
        let Some(max_day) = max_days_in_month_any_year(month) else {
            return Err(err());
        };
        if day == 0 || day > max_day {
            return Err(err());
        }
        Some((month, day))
    } else {
        None
    };
    Ok(ModelVersion {
        major,
        minor,
        date_mmdd,
    })
}

/// Strictly parse canonical `model-{version}` release tag (`model-v1`, `model-v1-1230`, `model-v1.1`, `model-v2`).
pub fn parse_model_release_tag(tag: &str) -> Result<ModelVersion, String> {
    let Some(version) = tag.strip_prefix(MODEL_RELEASE_TAG_PREFIX) else {
        return Err(format!(
            "invalid model release tag {tag:?}: expected {MODEL_RELEASE_TAG_PREFIX}v<X>[.<Y>][-MMDD] (no .0)"
        ));
    };
    parse_model_version(version).map_err(|_| {
        format!(
            "invalid model release tag {tag:?}: expected {MODEL_RELEASE_TAG_PREFIX}v<X>[.<Y>][-MMDD] (no .0)"
        )
    })
}

/// Strict ICXV ABI compatibility gate: `version` must parse as `vX[.<Y>][-MMDD]`, satisfy
/// `X == abi_version`, and satisfy `abi_version <= max_supported_abi`.
pub fn check_icxv_version_abi_gate(
    version: &str,
    abi_version: u32,
    max_supported_abi: u32,
) -> Result<ModelVersion, String> {
    let parsed = parse_model_version(version)?;
    if parsed.major != abi_version {
        return Err(format!(
            "version major v{} does not match abi_version {abi_version}",
            parsed.major
        ));
    }
    if abi_version > max_supported_abi {
        return Err(format!(
            "abi_version {abi_version} exceeds max_supported_abi {max_supported_abi}"
        ));
    }
    Ok(parsed)
}

/// Compare two models by version descending (`v2 > v1.1-0115 > v1.1 > v1-1230 > v1-1228 > v1`),
/// breaking ties by `released_at` UTC descending, then `id` ascending.
pub fn compare_models_by_version_desc(a: &ModelEntry, b: &ModelEntry) -> std::cmp::Ordering {
    match (
        parse_model_version(&a.version).ok(),
        parse_model_version(&b.version).ok(),
    ) {
        (Some(va), Some(vb)) => vb.cmp(&va),
        (Some(_), None) => std::cmp::Ordering::Less,
        (None, Some(_)) => std::cmp::Ordering::Greater,
        (None, None) => std::cmp::Ordering::Equal,
    }
    .then_with(|| compare_models_by_released_at_desc(a, b))
}

/// Compare two models by `released_at` UTC timestamp descending (newest first).
pub fn compare_models_by_released_at_desc(a: &ModelEntry, b: &ModelEntry) -> std::cmp::Ordering {
    match (
        parse_rfc3339_utc(&a.released_at),
        parse_rfc3339_utc(&b.released_at),
    ) {
        (Some(ta), Some(tb)) => tb.cmp(&ta),
        (Some(_), None) => std::cmp::Ordering::Less,
        (None, Some(_)) => std::cmp::Ordering::Greater,
        (None, None) => std::cmp::Ordering::Equal,
    }
    .then_with(|| a.id.cmp(&b.id))
}

pub fn is_safe_token(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 128
        && !s.contains("..")
        && !s.contains('/')
        && !s.contains('\\')
        && s.chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_' | '+'))
}

pub fn is_valid_sha256(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

fn is_leap_year(year: i64) -> bool {
    (year % 4 == 0 && year % 100 != 0) || year % 400 == 0
}

fn days_in_month(year: i64, month: u32) -> Option<u32> {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => Some(31),
        4 | 6 | 9 | 11 => Some(30),
        2 => Some(if is_leap_year(year) { 29 } else { 28 }),
        _ => None,
    }
}

fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let y = if month <= 2 { year - 1 } else { year };
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400) as u64;
    let m = u64::from(month);
    let d = u64::from(day);
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe as i64 - 719_468
}

#[cfg(test)]
mod tests {
    use super::{
        model_version_from_release_tag, parse_rfc3339_utc, release_tag_from_model_version,
        validate_model_release_tag, validate_model_version,
    };

    #[test]
    fn test_validate_model_release_tag_and_mapping() {
        for (tag, version) in [
            ("model-v1", "v1"),
            ("model-v2", "v2"),
            ("model-v1.1", "v1.1"),
            ("model-v1-1226", "v1-1226"),
            ("model-v1.1-0115", "v1.1-0115"),
        ] {
            assert!(validate_model_release_tag(tag).is_ok(), "tag={tag}");
            assert_eq!(model_version_from_release_tag(tag).unwrap(), version);
            assert_eq!(release_tag_from_model_version(version).unwrap(), tag);
        }
        for bad in [
            "",
            "v1",
            "v0.1.0",
            "rl-v1",
            "model-",
            "model-1",
            "model-v0",
            "model-v1.0.0",
            "model-v1-1301",
            "models-v1",
            "dev-build",
        ] {
            assert!(
                validate_model_release_tag(bad).is_err(),
                "expected {bad:?} to be rejected"
            );
        }
    }

    #[test]
    fn test_validate_model_version_accepts_canonical_formats() {
        for valid in [
            "v1",
            "v2",
            "v10",
            "v1.1",
            "v1.12",
            "v1-1226",
            "v1.1-0115",
            "v2-0229",
            "v2.3-0430",
        ] {
            assert!(
                validate_model_version(valid).is_ok(),
                "expected {valid:?} to be valid"
            );
        }
    }

    #[test]
    fn test_validate_model_version_rejects_invalid_formats() {
        for invalid in [
            "",
            "1",
            "1.0.0",
            "v0",
            "v01",
            "v1.0",
            "v1.01",
            "v1.0.0",
            "v1.1.1",
            "models-v1",
            "models-v1.0.0",
            "v1-",
            "v1.",
            "v1-122",
            "v1-12266",
            "v1-0015",
            "v1-1301",
            "v1-1399",
            "v1-0100",
            "v1-0132",
            "v1-0230",
            "v1-0431",
            "v1-12-26",
            "v1 1226",
            "V1",
        ] {
            assert!(
                validate_model_version(invalid).is_err(),
                "expected {invalid:?} to be rejected"
            );
        }
    }

    #[test]
    fn test_parse_rfc3339_utc_handles_cross_year_and_offsets() {
        let dec = parse_rfc3339_utc("2026-12-26T14:30:00Z").expect("dec");
        let jan = parse_rfc3339_utc("2027-01-15T00:00:00Z").expect("jan");
        assert!(jan > dec);

        let utc = parse_rfc3339_utc("2026-12-26T06:30:00Z").expect("utc");
        let cst = parse_rfc3339_utc("2026-12-26T14:30:00+08:00").expect("cst");
        assert_eq!(utc, cst);
    }

    #[test]
    fn test_model_arch_from_icxv_v2_plan_b_dimensions_and_param_count() {
        use crate::features_v2_afterstate::AfterstateFeatureVersion;
        use crate::icxv::{HybridSearchDefaults, IcxvCheckpointV2, WeightDtype};
        use crate::nnue_v2::{AfterstateActivation, AfterstateNnue, NNUE_H2_DIM_V21};
        use crate::policy_v2_tiny::PiTiny;

        let value = AfterstateNnue::new_random_with_arch(
            AfterstateFeatureVersion::V2_1,
            NNUE_H2_DIM_V21,
            AfterstateActivation::LeakyRelu,
            true,
            true,
            101,
        );
        let policy = PiTiny::new_random(103);
        let ckpt = IcxvCheckpointV2::from_models(
            &value,
            Some(&policy),
            WeightDtype::Fp16,
            HybridSearchDefaults::default(),
            None,
        )
        .expect("build abi=2 checkpoint");
        let arch = super::ModelArch::from_icxv_v2(&ckpt);
        assert_eq!(arch.feature_dim, 296);
        assert_eq!(arch.hidden_dim, 256);
        assert_eq!(arch.num_res_blocks, 0);
        assert_eq!(arch.action_dim, 38);
        assert_eq!(arch.value_heads, 2);
        assert_eq!(arch.param_count, 125_867);
        assert_eq!(super::ICXV_MAX_ABI, 2);
        assert_eq!(super::APP_MAX_ABI, 2);
    }
}
