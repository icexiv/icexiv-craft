use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use craft_rl::{CollectibleGoalMode, SpeedPreferenceMode};
use craft_sim::{CrafterProfile, CrafterProfileSet, DoHJob};
use ffprofile::GeometryCalibration;
use local_api::DEFAULT_LOCAL_API_PORT;
use overlay::{HudAnchor, LayerMask};
use platform::CaptureBackendPreference;
use serde::{Deserialize, Serialize};
use telemetry::{DEFAULT_HISTORY_MAX_MB, RetentionPolicy};
use updater::UpdateChannel;

use crate::overlay_builders::{
    LAYER_ADDON_LAYOUT, LAYER_CRAFT_HUD, LAYER_CUSTOM, LAYER_HOTBAR_HIGHLIGHT, LAYER_KEY_READINGS,
    LAYER_VISION_ROIS,
};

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

fn default_selected_job() -> DoHJob {
    DoHJob::Wvr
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

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    pub theme_mode: ThemeMode,
    #[serde(default)]
    pub overlay_enabled: bool,
    pub overlay_preset: OverlayPresetMode,
    pub overlay_layers: OverlayLayerFlags,
    pub overlay_opacity: f32,
    #[serde(default)]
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
    #[serde(default)]
    pub hud_mode: HudMode,
    #[serde(default)]
    pub hud_dock_side: HudDockSide,
    #[serde(default = "default_hud_free_anchor")]
    pub hud_free_anchor: [f32; 2],
    #[serde(default)]
    pub capture_backend_preference: CaptureBackendPreference,
    pub roi_calibration: GeometryCalibration,
    pub speed_auto: bool,
    pub speed_manual_u: f32,
    #[serde(default)]
    pub collectible_goal_mode: CollectibleGoalMode,
    pub active_model_id: Option<String>,
    #[serde(default)]
    pub active_model_path: Option<PathBuf>,
    pub local_api_enabled: bool,
    pub local_api_port: u16,
    pub ffxiv_config_dir_override: Option<PathBuf>,
    pub ffxiv_game_dir_override: Option<PathBuf>,
    pub selected_character_id: Option<String>,
    #[serde(default = "default_selected_job")]
    pub selected_job: DoHJob,
    /// Per-job auto-synced crafter stats (updated silently by background OCR / ExpBar).
    pub crafter_profiles: CrafterProfileSet,
    /// Jobs whose stats have been auto-synced at least once via in-game Character OCR.
    #[serde(default)]
    pub synced_jobs: HashSet<DoHJob>,
    /// Independent per-job manual stats override (strictly decoupled from auto-synced slots).
    #[serde(default)]
    pub manual_stats_overrides: HashMap<DoHJob, ManualStatsOverride>,
    /// Legacy single-slot manual stats override; migrated into `manual_stats_overrides` on load.
    #[serde(default, skip_serializing)]
    pub manual_stats_override: Option<ManualStatsOverride>,
    /// Legacy single-job field; migrated into `crafter_profiles` on load if present.
    #[serde(default, skip_serializing)]
    pub crafter_stats: Option<LegacyCrafterStatsConfig>,
    pub update_channel: UpdateChannel,
    pub mirror_preference: MirrorPreference,
    #[serde(default)]
    pub dismissed_update_id: Option<String>,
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
            theme_mode: ThemeMode::Light,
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
            hud_mode: HudMode::DockSynthesis,
            hud_dock_side: HudDockSide::Auto,
            hud_free_anchor: default_hud_free_anchor(),
            capture_backend_preference: CaptureBackendPreference::Auto,
            roi_calibration: GeometryCalibration::default(),
            speed_auto: true,
            speed_manual_u: 0.50,
            collectible_goal_mode: CollectibleGoalMode::MultiTier,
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
            manual_stats_override: None,
            crafter_stats: None,
            update_channel: UpdateChannel::Stable,
            mirror_preference: MirrorPreference::CnFirst,
            dismissed_update_id: None,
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

    /// Compute the effective `CrafterProfile` used by solver/UI/telemetry:
    /// - When the current job has a manual override, uses manual level/craftsmanship/control/cp strictly;
    /// - Otherwise uses the job's auto-synced profile.
    ///
    /// Specialist skill permission (`专家技`) and independent `1.75x 肝武` always compose cleanly.
    pub fn effective_profile(&self, auto_detected_splendorous: bool) -> CrafterProfile {
        let mut p = self.crafter_profiles.get(self.selected_job).clone();
        if let Some(ov) = self.manual_stats_overrides.get(&self.selected_job) {
            p.level = ov.level.clamp(1, 100);
            p.craftsmanship = ov.craftsmanship;
            p.control = ov.control;
            p.cp = ov.cp;
            p.splendorous_good_bonus = ov.splendorous_good_bonus;
        } else {
            p.splendorous_good_bonus = p.splendorous_good_bonus || auto_detected_splendorous;
        }
        p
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

    pub fn load_from(path: &Path) -> Self {
        let mut cfg = fs::read_to_string(path)
            .ok()
            .and_then(|s| serde_json::from_str::<Self>(&s).ok())
            .unwrap_or_default();

        // Migrate legacy single-slot `manual_stats_override` into per-job map once if present.
        if let Some(legacy_ov) = cfg.manual_stats_override.take() {
            cfg.manual_stats_overrides
                .entry(cfg.selected_job)
                .or_insert(legacy_ov);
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
        cfg
    }

    pub fn save_to(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let body = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        let tmp = path.with_extension("json.tmp");
        fs::write(&tmp, body).map_err(|e| e.to_string())?;
        fs::rename(&tmp, path).map_err(|e| e.to_string())?;
        Ok(())
    }
}
