use std::collections::{HashMap, HashSet};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use craft_rl::{CollectibleGoalMode, SpeedPreferenceMode};
use craft_session::{COSMIC_DUTY_LIMIT_DEFAULT, COSMIC_DUTY_LIMIT_MAX};
use craft_sim::{CrafterProfile, CrafterProfileSet, DoHJob};
use ffprofile::GeometryCalibration;
use local_api::DEFAULT_LOCAL_API_PORT;
use overlay::{HudAnchor, LayerMask};
use platform::CaptureBackendPreference;
use serde::{Deserialize, Serialize};
use telemetry::{DEFAULT_HISTORY_MAX_MB, RetentionPolicy};
use updater::UpdateChannel;

use crate::atomic_io::atomic_write_bytes;
use crate::overlay_builders::{
    LAYER_ADDON_LAYOUT, LAYER_CRAFT_HUD, LAYER_CUSTOM, LAYER_HOTBAR_HIGHLIGHT, LAYER_KEY_READINGS,
    LAYER_VISION_ROIS,
};

/// Current `config.json` schema version written by this build.
pub const CONFIG_SCHEMA_VERSION: u32 = 1;

const CONFIG_READ_RETRY_ATTEMPTS: usize = 3;
const CONFIG_READ_RETRY_BACKOFF: Duration = Duration::from_millis(30);

/// Outcome classification of loading `config.json` from disk, used to distinguish
/// fresh first-time installations (`Missing`) from existing user configurations (`Loaded`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConfigLoadOrigin {
    /// No `config.json` existed on disk (fresh first-time installation).
    Missing,
    /// Existing valid `config.json` was loaded from disk.
    Loaded,
    /// Existing `config.json` was empty or whitespace-only.
    Empty,
    /// Existing `config.json` was corrupt and quarantined to `.corrupt.<ts>`.
    Corrupt,
    /// Reading `config.json` failed with a non-`NotFound` I/O error.
    ReadFailed,
}

/// Non-fatal startup diagnostic emitted when `config.json` could not be read or parsed cleanly.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigLoadWarning {
    /// Human-readable notice suitable for the status bar / UI banner.
    pub message: String,
    /// Backup path created when an unparseable `config.json` was quarantined (`config.json.corrupt.<ts>`).
    pub backup_path: Option<PathBuf>,
    /// `true` when reading `config.json` failed with a non-`NotFound` I/O error after retries.
    /// Callers must NOT immediately overwrite `config.json` with defaults while this is `true`.
    pub read_failed: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ThemeMode {
    #[default]
    Light,
    Dark,
    System,
}

impl ThemeMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Light => "浅色",
            Self::Dark => "深色",
            Self::System => "跟随系统",
        }
    }

    pub fn resolve_dark(self, system_dark: Option<bool>) -> bool {
        match self {
            Self::Light => false,
            Self::Dark => true,
            Self::System => std::env::var("ICEXIV_CRAFT_HELPER_SYSTEM_DARK")
                .ok()
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .or(system_dark)
                .unwrap_or(false),
        }
    }

    #[allow(dead_code)]
    pub fn is_dark(self) -> bool {
        self.resolve_dark(None)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HudMode {
    #[default]
    DockSynthesis,
    FreePosition,
    Hidden,
}

impl HudMode {
    pub const ALL: [Self; 3] = [Self::DockSynthesis, Self::FreePosition, Self::Hidden];

    pub const fn label(self) -> &'static str {
        match self {
            Self::DockSynthesis => "贴合制作窗",
            Self::FreePosition => "自由位置",
            Self::Hidden => "隐藏卡片",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HudDockSide {
    #[default]
    Auto,
    Top,
    Bottom,
}

impl HudDockSide {
    pub const ALL: [Self; 3] = [Self::Auto, Self::Top, Self::Bottom];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Auto => "自动避让",
            Self::Top => "固定上方",
            Self::Bottom => "固定下方",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResolvedDockSide {
    Top,
    Bottom,
}

impl ResolvedDockSide {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Top => "上方",
            Self::Bottom => "下方",
        }
    }
}

pub fn default_hud_free_anchor() -> [f32; 2] {
    [0.50, 0.14]
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OverlayAnchor {
    #[default]
    TopLeft,
    TopRight,
    BottomLeft,
    BottomRight,
}

impl OverlayAnchor {
    #[allow(dead_code)]
    pub const ALL: [Self; 4] = [
        Self::TopLeft,
        Self::TopRight,
        Self::BottomLeft,
        Self::BottomRight,
    ];

    #[allow(dead_code)]
    pub fn label(self) -> &'static str {
        match self {
            Self::TopLeft => "左上",
            Self::TopRight => "右上",
            Self::BottomLeft => "左下",
            Self::BottomRight => "右下",
        }
    }

    pub fn to_hud_anchor(self) -> HudAnchor {
        match self {
            Self::TopLeft => HudAnchor::TopLeft,
            Self::TopRight => HudAnchor::TopRight,
            Self::BottomLeft => HudAnchor::BottomLeft,
            Self::BottomRight => HudAnchor::BottomRight,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OverlayPresetMode {
    #[default]
    Clean,
    Debug,
}

impl OverlayPresetMode {
    #[allow(dead_code)]
    pub fn label(self) -> &'static str {
        match self {
            Self::Clean => "简洁",
            Self::Debug => "调试",
        }
    }

    pub fn description(self) -> &'static str {
        match self {
            Self::Clean => "简洁：推荐卡片、高亮键与关键识别读数",
            Self::Debug => "调试：额外显示窗口外框与布局网格",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MirrorPreference {
    #[default]
    CnFirst,
    GithubFirst,
}

impl MirrorPreference {
    #[allow(dead_code)]
    pub fn label(self) -> &'static str {
        match self {
            Self::CnFirst => "国内 CDN 优先 (icexiv.top)",
            Self::GithubFirst => "GitHub 优先",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct OverlayLayerFlags {
    pub craft_hud: bool,
    pub hotbar_highlight: bool,
    #[serde(default = "default_true")]
    pub key_readings: bool,
    pub addon_layout: bool,
    pub vision_roi: bool,
    pub custom_rect: bool,
}

impl Default for OverlayLayerFlags {
    fn default() -> Self {
        Self::from_preset(OverlayPresetMode::Clean)
    }
}

impl OverlayLayerFlags {
    pub fn from_preset(preset: OverlayPresetMode) -> Self {
        match preset {
            OverlayPresetMode::Clean => Self {
                craft_hud: true,
                hotbar_highlight: true,
                key_readings: true,
                addon_layout: false,
                vision_roi: false,
                custom_rect: false,
            },
            OverlayPresetMode::Debug => Self {
                craft_hud: true,
                hotbar_highlight: true,
                key_readings: true,
                addon_layout: true,
                vision_roi: true,
                custom_rect: true,
            },
        }
    }

    pub fn to_mask(self) -> LayerMask {
        let mut mask = LayerMask::none();
        mask.set(LAYER_CRAFT_HUD, self.craft_hud);
        mask.set(LAYER_HOTBAR_HIGHLIGHT, self.hotbar_highlight);
        mask.set(LAYER_KEY_READINGS, self.key_readings);
        mask.set(LAYER_ADDON_LAYOUT, self.addon_layout);
        mask.set(LAYER_VISION_ROIS, self.vision_roi);
        mask.set(LAYER_CUSTOM, self.custom_rect);
        mask
    }

    pub fn any_enabled(self) -> bool {
        self.craft_hud
            || self.hotbar_highlight
            || self.key_readings
            || self.addon_layout
            || self.vision_roi
            || self.custom_rect
    }
}

/// Legacy single-job stats config kept only for seamless migration of v0.1 `config.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct LegacyCrafterStatsConfig {
    pub job_name: String,
    pub level: u8,
    pub craftsmanship: u16,
    pub control: u16,
    pub max_cp: u16,
    pub specialist: bool,
    pub splendorous_good_bonus: bool,
}

impl Default for LegacyCrafterStatsConfig {
    fn default() -> Self {
        Self {
            job_name: "裁衣匠".to_string(),
            level: 100,
            craftsmanship: 5634,
            control: 5629,
            max_cp: 764,
            specialist: false,
            splendorous_good_bonus: false,
        }
    }
}

impl LegacyCrafterStatsConfig {
    pub fn doh_job(&self) -> DoHJob {
        match self.job_name.as_str() {
            "刻木匠" | "刻木" => DoHJob::Crp,
            "锻铁匠" | "锻铁" => DoHJob::Bsm,
            "铸甲匠" | "铸甲" => DoHJob::Arm,
            "雕金匠" | "雕金" => DoHJob::Gsm,
            "制革匠" | "制革" => DoHJob::Ltw,
            "炼金术士" | "炼金" => DoHJob::Alc,
            "烹调师" | "烹调" => DoHJob::Cul,
            _ => DoHJob::Wvr,
        }
    }
}

fn default_config_schema_version() -> u32 {
    CONFIG_SCHEMA_VERSION
}

fn default_selected_job() -> DoHJob {
    DoHJob::Wvr
}

/// Leniently deserialize a field via `serde_json::Value`, falling back to `fallback()` with a
/// `tracing::warn!` if the value is `null` or an unknown/incompatible variant (e.g. when rolling
/// back from a newer app version).
fn deserialize_or_fallback<'de, D, T, F>(deserializer: D, fallback: F) -> Result<T, D::Error>
where
    D: serde::Deserializer<'de>,
    T: serde::de::DeserializeOwned,
    F: FnOnce() -> T,
{
    let raw = serde_json::Value::deserialize(deserializer)?;
    if raw.is_null() {
        return Ok(fallback());
    }
    match serde_json::from_value::<T>(raw.clone()) {
        Ok(val) => Ok(val),
        Err(err) => {
            tracing::warn!(
                type_name = std::any::type_name::<T>(),
                raw_value = %raw,
                error = %err,
                "unknown or invalid config enum value; falling back to default"
            );
            Ok(fallback())
        }
    }
}

/// Reusable lenient deserializer for config enums implementing [`Default`].
fn deserialize_or_default<'de, D, T>(deserializer: D) -> Result<T, D::Error>
where
    D: serde::Deserializer<'de>,
    T: serde::de::DeserializeOwned + Default,
{
    deserialize_or_fallback(deserializer, T::default)
}

fn deserialize_selected_job_or_default<'de, D>(deserializer: D) -> Result<DoHJob, D::Error>
where
    D: serde::Deserializer<'de>,
{
    deserialize_or_fallback(deserializer, default_selected_job)
}

fn deserialize_doh_job_set_or_empty<'de, D>(deserializer: D) -> Result<HashSet<DoHJob>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let raw = serde_json::Value::deserialize(deserializer)?;
    let serde_json::Value::Array(items) = raw else {
        if !raw.is_null() {
            tracing::warn!(raw_value = %raw, "invalid synced_jobs value in config.json; ignoring");
        }
        return Ok(HashSet::new());
    };
    let mut out = HashSet::with_capacity(items.len());
    for item in items {
        match serde_json::from_value::<DoHJob>(item.clone()) {
            Ok(job) => {
                out.insert(job);
            }
            Err(err) => {
                tracing::warn!(
                    raw_value = %item,
                    error = %err,
                    "ignoring unknown DoHJob entry in synced_jobs"
                );
            }
        }
    }
    Ok(out)
}

fn deserialize_manual_stats_overrides_lenient<'de, D>(
    deserializer: D,
) -> Result<HashMap<DoHJob, ManualStatsOverride>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let raw = serde_json::Value::deserialize(deserializer)?;
    let serde_json::Value::Object(map) = raw else {
        if !raw.is_null() {
            tracing::warn!(
                raw_value = %raw,
                "invalid manual_stats_overrides value in config.json; ignoring"
            );
        }
        return Ok(HashMap::new());
    };
    let mut out = HashMap::with_capacity(map.len());
    for (k, v) in map {
        let job = match serde_json::from_value::<DoHJob>(serde_json::Value::String(k.clone())) {
            Ok(job) => job,
            Err(err) => {
                tracing::warn!(
                    key = %k,
                    error = %err,
                    "ignoring unknown DoHJob key in manual_stats_overrides"
                );
                continue;
            }
        };
        match serde_json::from_value::<ManualStatsOverride>(v.clone()) {
            Ok(ov) => {
                out.insert(job, ov);
            }
            Err(err) => {
                tracing::warn!(
                    key = %k,
                    error = %err,
                    "ignoring invalid ManualStatsOverride entry in config.json"
                );
            }
        }
    }
    Ok(out)
}

/// Per-job Good-condition quality multiplier override mode (`Auto` / `Force175` / `Force150`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GoodMultiplierOverride {
    /// Auto-detect from synced `GEARSET.DAT` MainHand (with mid-craft Good-orb numerical fallback).
    #[default]
    Auto,
    /// Force `1.75×` Good bonus (卓越/宇宙肝武主手), taking priority over auto-detection.
    Force175,
    /// Force `1.50×` standard Good bonus, taking priority over auto-detection.
    Force150,
}

impl GoodMultiplierOverride {
    pub const fn index(self) -> usize {
        match self {
            Self::Auto => 0,
            Self::Force175 => 1,
            Self::Force150 => 2,
        }
    }

    pub const fn from_index(idx: usize) -> Self {
        match idx {
            1 => Self::Force175,
            2 => Self::Force150,
            _ => Self::Auto,
        }
    }

    pub const fn is_manual(self) -> bool {
        !matches!(self, Self::Auto)
    }
}

fn deserialize_good_multiplier_overrides_lenient<'de, D>(
    deserializer: D,
) -> Result<HashMap<DoHJob, GoodMultiplierOverride>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let raw = serde_json::Value::deserialize(deserializer)?;
    let serde_json::Value::Object(map) = raw else {
        if !raw.is_null() {
            tracing::warn!(
                raw_value = %raw,
                "invalid good_multiplier_overrides value in config.json; ignoring"
            );
        }
        return Ok(HashMap::new());
    };
    let mut out = HashMap::with_capacity(map.len());
    for (k, v) in map {
        let job = match serde_json::from_value::<DoHJob>(serde_json::Value::String(k.clone())) {
            Ok(job) => job,
            Err(err) => {
                tracing::warn!(
                    key = %k,
                    error = %err,
                    "ignoring unknown DoHJob key in good_multiplier_overrides"
                );
                continue;
            }
        };
        match serde_json::from_value::<GoodMultiplierOverride>(v.clone()) {
            Ok(mode) => {
                if mode.is_manual() {
                    out.insert(job, mode);
                }
            }
            Err(err) => {
                tracing::warn!(
                    key = %k,
                    error = %err,
                    "ignoring invalid GoodMultiplierOverride entry in config.json"
                );
            }
        }
    }
    Ok(out)
}

/// Independent manual crafter stats override decoupled from per-job auto-synced profiles.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ManualStatsOverride {
    pub level: u8,
    pub craftsmanship: u16,
    pub control: u16,
    pub cp: u16,
    pub splendorous_good_bonus: bool,
}

impl Default for ManualStatsOverride {
    fn default() -> Self {
        Self {
            level: 100,
            craftsmanship: 5634,
            control: 5629,
            cp: 764,
            splendorous_good_bonus: false,
        }
    }
}

fn default_overlay_margin() -> f32 {
    20.0
}

fn default_true() -> bool {
    true
}

fn default_cosmic_duty_per_craft_limit() -> u8 {
    COSMIC_DUTY_LIMIT_DEFAULT
}

fn deserialize_bool_default_true<'de, D>(deserializer: D) -> Result<bool, D::Error>
where
    D: serde::Deserializer<'de>,
{
    deserialize_or_fallback(deserializer, default_true)
}

/// Leniently deserialize `cosmic_duty_per_craft_limit` from either a numeric `0..=99`
/// or a legacy string enum (`"auto"` / `"zero"` / `"one"` / `"two"` / `"unlimited"`).
fn deserialize_cosmic_duty_per_craft_limit<'de, D>(deserializer: D) -> Result<u8, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let raw = serde_json::Value::deserialize(deserializer)?;
    match &raw {
        serde_json::Value::Null => Ok(COSMIC_DUTY_LIMIT_DEFAULT),
        serde_json::Value::Number(num) => {
            if let Some(v) = num.as_u64() {
                Ok(v.min(u64::from(COSMIC_DUTY_LIMIT_MAX)) as u8)
            } else if let Some(v) = num.as_i64() {
                Ok(v.clamp(0, i64::from(COSMIC_DUTY_LIMIT_MAX)) as u8)
            } else {
                tracing::warn!(
                    raw_value = %raw,
                    "non-integer cosmic_duty_per_craft_limit in config.json; falling back to default"
                );
                Ok(COSMIC_DUTY_LIMIT_DEFAULT)
            }
        }
        serde_json::Value::String(s) => match s.trim().to_ascii_lowercase().as_str() {
            "zero" => Ok(0),
            "auto" | "one" | "unlimited" => Ok(1),
            "two" => Ok(2),
            _ => {
                tracing::warn!(
                    raw_value = %raw,
                    "unknown legacy cosmic_duty_per_craft_limit string in config.json; falling back to default"
                );
                Ok(COSMIC_DUTY_LIMIT_DEFAULT)
            }
        },
        _ => {
            tracing::warn!(
                raw_value = %raw,
                "invalid cosmic_duty_per_craft_limit in config.json; falling back to default"
            );
            Ok(COSMIC_DUTY_LIMIT_DEFAULT)
        }
    }
}

pub const UI_ZOOM_PRESETS: [f32; 5] = [0.90, 1.00, 1.10, 1.25, 1.50];
pub const UI_ZOOM_DEFAULT: f32 = 1.00;
pub const UI_ZOOM_MIN: f32 = 0.85;
pub const UI_ZOOM_MAX: f32 = 1.50;

pub fn sanitize_ui_zoom(raw: f32) -> f32 {
    if raw.is_finite() {
        raw.clamp(UI_ZOOM_MIN, UI_ZOOM_MAX)
    } else {
        UI_ZOOM_DEFAULT
    }
}

fn default_ui_zoom() -> f32 {
    UI_ZOOM_DEFAULT
}

fn deserialize_ui_zoom<'de, D>(deserializer: D) -> Result<f32, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let raw = serde_json::Value::deserialize(deserializer)?;
    match raw.as_f64() {
        Some(v) if v.is_finite() && v > 0.0 => Ok(sanitize_ui_zoom(v as f32)),
        _ => {
            tracing::warn!(
                raw_value = %raw,
                "invalid ui_zoom in config.json; falling back to default 1.0"
            );
            Ok(UI_ZOOM_DEFAULT)
        }
    }
}

/// Sentinel stored in `AppConfig.ui_font_family` when the user explicitly chooses to follow
/// the host OS's system default CJK font chain instead of the built-in embedded `Sarasa UI SC`.
pub const UI_FONT_SYSTEM_DEFAULT: &str = "__system__";

pub fn sanitize_ui_font_family(raw: Option<&str>) -> Option<String> {
    let trimmed = raw.map(str::trim).filter(|s| !s.is_empty())?;
    if trimmed.eq_ignore_ascii_case(UI_FONT_SYSTEM_DEFAULT) {
        Some(UI_FONT_SYSTEM_DEFAULT.to_string())
    } else {
        Some(trimmed.to_string())
    }
}

fn deserialize_ui_font_family<'de, D>(deserializer: D) -> Result<Option<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let raw = serde_json::Value::deserialize(deserializer)?;
    match raw {
        serde_json::Value::Null => Ok(None),
        serde_json::Value::String(s) => Ok(sanitize_ui_font_family(Some(&s))),
        other => {
            tracing::warn!(
                raw_value = %other,
                "invalid ui_font_family in config.json; falling back to built-in default"
            );
            Ok(None)
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    #[serde(default = "default_config_schema_version")]
    pub schema_version: u32,
    #[serde(default, deserialize_with = "deserialize_or_default")]
    pub theme_mode: ThemeMode,
    /// User-configurable UI zoom factor (`0.85..=1.50`, presets `90% / 100% / 110% / 125% / 150%`, default `1.0`).
    #[serde(default = "default_ui_zoom", deserialize_with = "deserialize_ui_zoom")]
    pub ui_zoom: f32,
    /// User-selected UI & overlay font choice:
    /// - `None`: built-in embedded `Sarasa UI SC` (Regular + SemiBold) with system CJK fallback
    /// - `Some("__system__")`: follow system default CJK font chain
    /// - `Some("<family>")`: specific installed system font family
    #[serde(default, deserialize_with = "deserialize_ui_font_family")]
    pub ui_font_family: Option<String>,
    #[serde(default)]
    pub overlay_enabled: bool,
    #[serde(default, deserialize_with = "deserialize_or_default")]
    pub overlay_preset: OverlayPresetMode,
    pub overlay_layers: OverlayLayerFlags,
    pub overlay_opacity: f32,
    #[serde(default, deserialize_with = "deserialize_or_default")]
    pub overlay_anchor: OverlayAnchor,
    #[serde(default = "default_overlay_margin")]
    pub overlay_margin_x: f32,
    #[serde(default = "default_overlay_margin")]
    pub overlay_margin_y: f32,
    #[serde(default = "default_true")]
    pub overlay_hide_when_idle: bool,
    #[serde(default)]
    pub overlay_compact_mode: bool,
    #[serde(default = "default_true")]
    pub overlay_show_sparkline: bool,
    /// Whether to draw the dashed blue secondary (Top-2 alternative) highlight box on the hotbar
    /// when hotbar highlight is enabled (default `true`).
    #[serde(
        default = "default_true",
        deserialize_with = "deserialize_bool_default_true"
    )]
    pub overlay_show_secondary_highlight: bool,
    #[serde(default, deserialize_with = "deserialize_or_default")]
    pub hud_mode: HudMode,
    #[serde(default, deserialize_with = "deserialize_or_default")]
    pub hud_dock_side: HudDockSide,
    #[serde(default = "default_hud_free_anchor")]
    pub hud_free_anchor: [f32; 2],
    #[serde(default, deserialize_with = "deserialize_or_default")]
    pub capture_backend_preference: CaptureBackendPreference,
    pub roi_calibration: GeometryCalibration,
    pub speed_auto: bool,
    pub speed_manual_u: f32,
    #[serde(default, deserialize_with = "deserialize_or_default")]
    pub collectible_goal_mode: CollectibleGoalMode,
    /// Whether the single-craft Cosmic duty-action usage limit is enabled (`宇宙技能限制`, default `true`).
    #[serde(
        default = "default_true",
        deserialize_with = "deserialize_bool_default_true"
    )]
    pub cosmic_duty_limit_enabled: bool,
    /// Persistent single-craft usage limit for Cosmic duty actions (`0..=99`, default `1`).
    /// Seamlessly migrates legacy string values (`"auto"` / `"zero"` / `"one"` / `"two"` / `"unlimited"`).
    #[serde(
        default = "default_cosmic_duty_per_craft_limit",
        deserialize_with = "deserialize_cosmic_duty_per_craft_limit"
    )]
    pub cosmic_duty_per_craft_limit: u8,
    /// Experimental Cosmic Exploration mission-level tracking & automatic duty-action / target-quality
    /// scheduling (`false` by default; when `false`, 100% identical to single-craft mode).
    #[serde(default)]
    pub experimental_cosmic_mission_mode: bool,
    pub active_model_id: Option<String>,
    #[serde(default)]
    pub active_model_path: Option<PathBuf>,
    pub local_api_enabled: bool,
    pub local_api_port: u16,
    pub ffxiv_config_dir_override: Option<PathBuf>,
    pub ffxiv_game_dir_override: Option<PathBuf>,
    pub selected_character_id: Option<String>,
    #[serde(
        default = "default_selected_job",
        deserialize_with = "deserialize_selected_job_or_default"
    )]
    pub selected_job: DoHJob,
    /// Per-job auto-synced crafter stats (updated silently by background Character `C` OCR).
    pub crafter_profiles: CrafterProfileSet,
    /// Jobs whose stats have been auto-synced at least once via in-game Character OCR.
    #[serde(default, deserialize_with = "deserialize_doh_job_set_or_empty")]
    pub synced_jobs: HashSet<DoHJob>,
    /// Independent per-job manual stats override (strictly decoupled from auto-synced slots).
    #[serde(
        default,
        deserialize_with = "deserialize_manual_stats_overrides_lenient"
    )]
    pub manual_stats_overrides: HashMap<DoHJob, ManualStatsOverride>,
    /// Independent per-job Good multiplier override (`Auto` / `Force175` / `Force150`).
    /// Manual override (`Force175` / `Force150`) always takes priority over `GEARSET.DAT` & mid-craft detection.
    #[serde(
        default,
        deserialize_with = "deserialize_good_multiplier_overrides_lenient"
    )]
    pub good_multiplier_overrides: HashMap<DoHJob, GoodMultiplierOverride>,
    /// Legacy single-slot manual stats override; migrated into `manual_stats_overrides` on load.
    #[serde(default, skip_serializing)]
    pub manual_stats_override: Option<ManualStatsOverride>,
    /// Legacy single-job field; migrated into `crafter_profiles` on load if present.
    #[serde(default, skip_serializing)]
    pub crafter_stats: Option<LegacyCrafterStatsConfig>,
    #[serde(default, deserialize_with = "deserialize_or_default")]
    pub update_channel: UpdateChannel,
    #[serde(default, deserialize_with = "deserialize_or_default")]
    pub mirror_preference: MirrorPreference,
    #[serde(default)]
    pub dismissed_update_id: Option<String>,
    /// Last app version whose changelog has been viewed by the user.
    /// Backward-compatible: legacy `config.json` files without this field deserialize as `None`.
    #[serde(default)]
    pub last_seen_changelog_version: Option<String>,
    pub chart_show_durability: bool,
    pub chart_show_cp: bool,
    pub history_enabled: bool,
    pub history_max_days: Option<u32>,
    pub history_max_mb: Option<u32>,
    pub telemetry_opt_in: bool,
    #[serde(default)]
    pub install_id: Option<String>,
    pub telemetry_endpoint_override: Option<String>,
}

impl Default for AppConfig {
    fn default() -> Self {
        let mut profiles = CrafterProfileSet::default();
        for job in DoHJob::ALL {
            let p = profiles.get_mut(job);
            p.level = 100;
            p.craftsmanship = 4900;
            p.control = 4800;
            p.cp = 620;
            p.manipulation = true;
            p.set_specialist(false);
        }
        Self {
            schema_version: CONFIG_SCHEMA_VERSION,
            theme_mode: ThemeMode::Light,
            ui_zoom: UI_ZOOM_DEFAULT,
            ui_font_family: None,
            overlay_enabled: false,
            overlay_preset: OverlayPresetMode::Clean,
            overlay_layers: OverlayLayerFlags::default(),
            overlay_opacity: 0.90,
            overlay_anchor: OverlayAnchor::TopLeft,
            overlay_margin_x: 20.0,
            overlay_margin_y: 20.0,
            overlay_hide_when_idle: true,
            overlay_compact_mode: false,
            overlay_show_sparkline: true,
            overlay_show_secondary_highlight: true,
            hud_mode: HudMode::DockSynthesis,
            hud_dock_side: HudDockSide::Auto,
            hud_free_anchor: default_hud_free_anchor(),
            capture_backend_preference: CaptureBackendPreference::Auto,
            roi_calibration: GeometryCalibration::default(),
            speed_auto: true,
            speed_manual_u: 0.50,
            collectible_goal_mode: CollectibleGoalMode::MultiTier,
            cosmic_duty_limit_enabled: true,
            cosmic_duty_per_craft_limit: COSMIC_DUTY_LIMIT_DEFAULT,
            experimental_cosmic_mission_mode: false,
            active_model_id: None,
            active_model_path: None,
            local_api_enabled: false,
            local_api_port: DEFAULT_LOCAL_API_PORT,
            ffxiv_config_dir_override: None,
            ffxiv_game_dir_override: None,
            selected_character_id: None,
            selected_job: DoHJob::Wvr,
            crafter_profiles: profiles,
            synced_jobs: HashSet::new(),
            manual_stats_overrides: HashMap::new(),
            good_multiplier_overrides: HashMap::new(),
            manual_stats_override: None,
            crafter_stats: None,
            update_channel: UpdateChannel::default(),
            mirror_preference: MirrorPreference::CnFirst,
            dismissed_update_id: None,
            last_seen_changelog_version: None,
            chart_show_durability: false,
            chart_show_cp: false,
            history_enabled: true,
            history_max_days: None,
            history_max_mb: Some(DEFAULT_HISTORY_MAX_MB),
            telemetry_opt_in: false,
            install_id: None,
            telemetry_endpoint_override: None,
        }
    }
}

/// Detect whether the current binary is executing under `cargo test` (unit or integration test).
pub(crate) fn is_cargo_test_process() -> bool {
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

/// Process-scoped temporary root used by tests and offline headless audits so real user
/// `~/.config`, `~/.local/share`, and `~/.cache` directories are never touched.
pub(crate) fn test_isolated_root_dir() -> PathBuf {
    std::env::temp_dir().join(format!("icexiv-craft-helper-test-{}", std::process::id()))
}

impl AppConfig {
    pub fn history_retention_policy(&self) -> RetentionPolicy {
        RetentionPolicy {
            enabled: self.history_enabled,
            max_days: self.history_max_days,
            max_mb: self.history_max_mb,
        }
    }
    pub fn active_profile(&self) -> &CrafterProfile {
        self.crafter_profiles.get(self.selected_job)
    }

    pub fn active_profile_mut(&mut self) -> &mut CrafterProfile {
        self.crafter_profiles.get_mut(self.selected_job)
    }

    pub fn current_manual_override(&self) -> Option<&ManualStatsOverride> {
        self.manual_stats_overrides.get(&self.selected_job)
    }

    pub fn good_multiplier_override(&self, job: DoHJob) -> GoodMultiplierOverride {
        self.good_multiplier_overrides
            .get(&job)
            .copied()
            .unwrap_or(GoodMultiplierOverride::Auto)
    }

    pub fn current_good_multiplier_override(&self) -> GoodMultiplierOverride {
        self.good_multiplier_override(self.selected_job)
    }

    pub fn set_good_multiplier_override(&mut self, job: DoHJob, mode: GoodMultiplierOverride) {
        if mode.is_manual() {
            self.good_multiplier_overrides.insert(job, mode);
        } else {
            self.good_multiplier_overrides.remove(&job);
        }
    }

    /// Compute the effective `CrafterProfile` with an already-resolved Good multiplier flag:
    /// - When the current job has a manual stats override, uses manual level/craftsmanship/control/cp strictly;
    /// - Otherwise uses the job's auto-synced profile.
    pub fn effective_profile_with_multiplier(&self, effective_175: bool) -> CrafterProfile {
        let mut p = self.crafter_profiles.get(self.selected_job).clone();
        if let Some(ov) = self.manual_stats_overrides.get(&self.selected_job) {
            p.level = ov.level.clamp(1, 100);
            p.craftsmanship = ov.craftsmanship;
            p.control = ov.control;
            p.cp = ov.cp;
        }
        p.splendorous_good_bonus = effective_175;
        p
    }

    /// Compute the effective `CrafterProfile` used by solver/UI/telemetry when `GEARSET.DAT`
    /// is not evaluated externally (e.g. cold startup / legacy callers).
    pub fn effective_profile(&self, auto_detected_splendorous: bool) -> CrafterProfile {
        let effective_175 = match self.current_good_multiplier_override() {
            GoodMultiplierOverride::Force175 => true,
            GoodMultiplierOverride::Force150 => false,
            GoodMultiplierOverride::Auto => {
                self.crafter_profiles
                    .get(self.selected_job)
                    .splendorous_good_bonus
                    || auto_detected_splendorous
            }
        };
        self.effective_profile_with_multiplier(effective_175)
    }

    pub fn speed_mode(&self) -> SpeedPreferenceMode {
        if self.speed_auto {
            SpeedPreferenceMode::Auto
        } else {
            SpeedPreferenceMode::Manual(self.speed_manual_u.clamp(0.0, 1.0))
        }
    }

    pub fn default_config_path() -> PathBuf {
        if is_cargo_test_process() {
            return test_isolated_root_dir().join("config").join("config.json");
        }
        if let Some(dir) = dirs::config_dir() {
            return dir.join("icexiv-craft-helper").join("config.json");
        }
        PathBuf::from(".config/icexiv-craft-helper/config.json")
    }

    #[allow(dead_code)]
    pub fn load_from(path: &Path) -> Self {
        Self::load_from_with_report(path).0
    }

    pub fn load_from_with_report(path: &Path) -> (Self, Option<ConfigLoadWarning>) {
        let (cfg, _origin, warn) = Self::load_from_with_status(path);
        (cfg, warn)
    }

    /// Load `config.json` with origin classification (`Missing` vs `Loaded` vs `Empty` / `Corrupt`
    /// / `ReadFailed`), corrupt-file quarantine, and transient I/O retry protection:
    /// - Missing file (`NotFound`): silently returns defaults with [`ConfigLoadOrigin::Missing`].
    /// - Transient I/O error (not `NotFound`): retries 3 × 30 ms; if still unreadable, returns
    ///   defaults with `ConfigLoadWarning { read_failed: true }` so callers do NOT immediately
    ///   clobber the unreadable file on startup.
    /// - Existing non-empty file that fails UTF-8 or JSON parsing: backs up the file to
    ///   `<file>.corrupt.<unix_ts>` in the same directory, logs `tracing::error!`, and returns
    ///   defaults with a user-facing [`ConfigLoadWarning`].
    pub fn load_from_with_status(
        path: &Path,
    ) -> (Self, ConfigLoadOrigin, Option<ConfigLoadWarning>) {
        let raw_bytes = match read_bytes_with_retry(path) {
            Ok(bytes) => bytes,
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                return (Self::default(), ConfigLoadOrigin::Missing, None);
            }
            Err(err) => {
                tracing::error!(
                    path = %path.display(),
                    error = %err,
                    "failed to read config.json after retries; using defaults without overwriting file"
                );
                return (
                    Self::default(),
                    ConfigLoadOrigin::ReadFailed,
                    Some(ConfigLoadWarning {
                        message: format!(
                            "读取配置文件失败（已保留原文件未覆盖，暂用默认设置）：{err}"
                        ),
                        backup_path: None,
                        read_failed: true,
                    }),
                );
            }
        };

        if raw_bytes.iter().all(|b| b.is_ascii_whitespace()) {
            tracing::warn!(
                path = %path.display(),
                "config.json is empty; using default configuration"
            );
            return (Self::default(), ConfigLoadOrigin::Empty, None);
        }

        let raw_str = std::str::from_utf8(&raw_bytes).ok();
        let parse_result = std::str::from_utf8(&raw_bytes)
            .map_err(|e| format!("invalid UTF-8: {e}"))
            .and_then(|s| serde_json::from_str::<Self>(s).map_err(|e| e.to_string()));

        let mut cfg = match parse_result {
            Ok(cfg) => cfg,
            Err(err) => {
                let backup_path = backup_corrupt_config(path);
                tracing::error!(
                    path = %path.display(),
                    backup_path = ?backup_path,
                    error = %err,
                    "failed to parse config.json; backed up corrupt file and reset to defaults"
                );
                let message = match &backup_path {
                    Some(bak) => {
                        let name = bak
                            .file_name()
                            .map(|n| n.to_string_lossy().into_owned())
                            .unwrap_or_else(|| bak.display().to_string());
                        format!("配置文件已损坏，已备份至 {name} 并恢复默认设置")
                    }
                    None => "配置文件已损坏，已恢复默认设置（备份创建失败）".to_string(),
                };
                return (
                    Self::default(),
                    ConfigLoadOrigin::Corrupt,
                    Some(ConfigLoadWarning {
                        message,
                        backup_path,
                        read_failed: false,
                    }),
                );
            }
        };

        // Migrate legacy string `"cosmic_duty_per_craft_limit": "unlimited"` when
        // `cosmic_duty_limit_enabled` was not explicitly provided in `config.json`.
        if let Some(s) = raw_str
            && s.contains("cosmic_duty_per_craft_limit")
            && let Ok(serde_json::Value::Object(map)) = serde_json::from_str::<serde_json::Value>(s)
        {
            let has_explicit_enabled = map
                .get("cosmic_duty_limit_enabled")
                .is_some_and(|v| !v.is_null());
            if !has_explicit_enabled
                && map
                    .get("cosmic_duty_per_craft_limit")
                    .and_then(|v| v.as_str())
                    .is_some_and(|v| v.trim().eq_ignore_ascii_case("unlimited"))
            {
                cfg.cosmic_duty_limit_enabled = false;
                cfg.cosmic_duty_per_craft_limit = COSMIC_DUTY_LIMIT_DEFAULT;
            }
        }
        cfg.cosmic_duty_per_craft_limit =
            cfg.cosmic_duty_per_craft_limit.min(COSMIC_DUTY_LIMIT_MAX);

        if cfg.schema_version == 0 {
            cfg.schema_version = CONFIG_SCHEMA_VERSION;
        } else if cfg.schema_version > CONFIG_SCHEMA_VERSION {
            tracing::info!(
                loaded_schema = cfg.schema_version,
                supported_schema = CONFIG_SCHEMA_VERSION,
                "loaded newer config.json schema in downgrade-safe mode"
            );
        }

        // Migrate legacy single-slot `manual_stats_override` into per-job map once if present.
        if let Some(legacy_ov) = cfg.manual_stats_override.take() {
            cfg.manual_stats_overrides
                .entry(cfg.selected_job)
                .or_insert(legacy_ov);
        }

        // Migrate legacy `ManualStatsOverride.splendorous_good_bonus == true` into explicit `Force175`
        // when `good_multiplier_overrides` has no entry yet for that job.
        for (&job, ov) in &cfg.manual_stats_overrides {
            if ov.splendorous_good_bonus {
                cfg.good_multiplier_overrides
                    .entry(job)
                    .or_insert(GoodMultiplierOverride::Force175);
            }
        }

        // Migrate legacy single-job `crafter_stats` into `crafter_profiles` once if present.
        if let Some(legacy) = cfg.crafter_stats.take() {
            let job = legacy.doh_job();
            cfg.selected_job = job;
            let p = cfg.crafter_profiles.get_mut(job);
            p.level = legacy.level.clamp(1, 100);
            p.craftsmanship = legacy.craftsmanship;
            p.control = legacy.control;
            p.cp = legacy.max_cp;
            p.manipulation = true;
            p.set_specialist(legacy.specialist);
            p.splendorous_good_bonus = legacy.splendorous_good_bonus;
        }
        (cfg, ConfigLoadOrigin::Loaded, None)
    }

    pub fn save_to(&self, path: &Path) -> Result<(), String> {
        let body = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        atomic_write_bytes(path, "config", body.as_bytes()).map_err(|e| e.to_string())
    }
}

fn read_bytes_with_retry(path: &Path) -> io::Result<Vec<u8>> {
    let mut attempt = 0;
    loop {
        match fs::read(path) {
            Ok(bytes) => return Ok(bytes),
            Err(err) if err.kind() == io::ErrorKind::NotFound => return Err(err),
            Err(err) if attempt < CONFIG_READ_RETRY_ATTEMPTS => {
                attempt += 1;
                tracing::warn!(
                    path = %path.display(),
                    attempt,
                    error = %err,
                    "transient error reading config.json; retrying"
                );
                thread::sleep(CONFIG_READ_RETRY_BACKOFF);
            }
            Err(err) => return Err(err),
        }
    }
}

fn backup_corrupt_config(path: &Path) -> Option<PathBuf> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let base_name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "config.json".to_string());
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());

    let mut candidate = parent.join(format!("{base_name}.corrupt.{ts}"));
    if candidate.exists() {
        for idx in 1..=100u32 {
            let alt = parent.join(format!("{base_name}.corrupt.{ts}.{idx}"));
            if !alt.exists() {
                candidate = alt;
                break;
            }
        }
    }

    if fs::rename(path, &candidate).is_ok() {
        return Some(candidate);
    }
    if fs::copy(path, &candidate).is_ok() {
        return Some(candidate);
    }
    None
}
