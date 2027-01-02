use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use craft_rl::{
    CollectibleGoalMode, ExpertSolverEngine, RlModelMetadata, compute_auto_speed_pref,
    speed_pref_to_lambda,
};
use craft_session::{
    ActionConfidence as SessionActionConfidence, COSMIC_DUTY_LIMIT_MAX, CosmicDutyCraftState,
    CosmicMissionUiSnapshot, RecipeDatabase, SessionPersistOp, SessionPhase, SessionSnapshot,
    SessionStepRecord, SessionTerminalKind, SessionTransition,
};
#[cfg(test)]
use craft_sim::infer_utility_profile;
use craft_sim::{
    CraftCondition, CraftSessionOutcome, CrafterProfile, DoHJob, ExpertAction, ExpertRecipeSpec,
    ExpertState, STANDARD_CONDITIONS_FLAG, conditions_flag_for_rlvl, evaluate_low_winrate_alert,
    terminal_winrate,
};
use eframe::egui;
use ffprofile::{
    CharacterDir, DutyActionLayoutMode, FfxivProfileSnapshot, GEARSET_FLAG_EXISTS,
    GEARSET_INDEX_NONE, GearsetData, LocatedPath, LocationSource, PixelRect,
    config_dir_from_process_path, config_dirs_from_game_dir, default_data_locator,
    discover_characters, game_dir_from_process_path, resolve_config_dir_input, sanitize_path_input,
};
use local_api::LocalApiServer;
use overlay::{OverlayHostStatus, OverlayScene};
use platform::{
    CaptureBackendPreference, CaptureDegradedInfo, OverlayBackend,
    default_overlay_backend_with_config,
};
use rl_models::{
    APP_MAX_ABI, ActiveModelStore, CompatibilityStatus, FetchedManifest, InstalledModel,
    MirrorSource as ModelMirror, ModelArch, ModelBenchmarks, ModelCapabilities, ModelCapability,
    ModelEntry, ModelError, ModelManager, ModelManagerConfig, ModelManifest, ModelUrls,
};
#[cfg(test)]
use telemetry::CraftLogSession;
use telemetry::{
    ActionConfidence, HistoryCrafterHeader, HistoryDb, HistoryOutcome, HistoryProgressUpdate,
    HistoryRecoveryNotice, HistorySessionRecord, HistorySessionSummary, HistoryStep,
    HistoryStorageStats, HistoryTopAction, NewHistorySession, RetentionPolicy,
    TelemetryBuffsExtras, TelemetryClientStatus, TelemetryConfig, TelemetryCpuIsa,
    TelemetryCrafterInfo, TelemetryGoalMode, TelemetryManager, TelemetryModelInfo,
    TelemetrySolverInfo, TelemetrySolverMode, TelemetrySolverStrategy, current_platform_slug,
    encode_buffs_mask_full, generate_session_id, generate_uuid_v4, is_valid_uuid_v4,
    sample_report_preview_json, unix_now_secs,
};
use updater::{
    BuildIdentity, ChannelRelease, Distribution, MirrorSource as UpdaterMirror, PlatformAsset,
    RelaunchPlan, StagedUpdate, UpdateAvailable, UpdateChannel, UpdateCheckOutcome, Updater,
    UpdaterConfig, UpdaterError, apply_staged_with_config, current_platform_key, spawn_relaunch,
};
use vision::{
    ActionDispatch, CharacterStatsReading, SkillDispatchTable, SynthesisObservation,
    SynthesisWindowRois, ValuePair, WindowCalibration,
};

use crate::app_meta::{
    app_platform_host_config, app_updater_config, current_build_identity, ffxiv_window_selector,
};
use crate::chart::{ChartPoint, ChartSourceMode};
use crate::config::{
    AppConfig, ConfigLoadOrigin, ConfigLoadWarning, GoodMultiplierOverride, HudDockSide, HudMode,
    ManualStatsOverride, MirrorPreference, OverlayAnchor, OverlayPresetMode, ResolvedDockSide,
    ThemeMode, default_hud_free_anchor,
};
use crate::icon_cache::{ItemIconCache, default_icon_cache_dir, resolve_recipe_icon_id};
use crate::local_api_bridge;
use crate::overlay_builders::{
    CalibrationOffset, DebugOverlayWindowVisibility, ExpertHudRecommendation, ExpertHudSnapshot,
    KeyReadingsInput, build_addon_layout_scene_with_visibility, build_auxiliary_vision_roi_scene,
    build_cosmic_windows_debug_scene, build_craft_sparkline,
    build_expert_copilot_scene_with_placement, build_key_readings_scene, build_vision_roi_scene,
    collect_addon_hud_obstacles,
};
use crate::runtime::{
    CosmicWindowsDebugSnapshot, LiveCraftRuntime, RuntimeSamplePayload, RuntimeUpdate,
    SharedWorkerConfig, WorkerOverlayConfig, WorkerOverlayTarget, coalesce_runtime_updates,
};
use crate::sim_sandbox::{
    SimFrameOutput, SimRecipeKind, SimSandbox, SimScene, populate_sim_history_db,
};
use crate::theme::Palette;

/// Fallback TTL for refreshing cached telemetry status (e.g. after background upload completion).
pub(crate) const TELEMETRY_STATUS_CACHE_TTL: Duration = Duration::from_secs(5);

/// Compute fallback UI repaint interval (ms) while monitoring is running:
/// - `400ms` when minimized or unfocused (avoids burning CPU on backgrounded/unfocused windows),
/// - `200ms` when focused & crafting (worker wakes UI immediately via `egui::Context::request_repaint`),
/// - `250ms` when focused & idle.
pub(crate) fn compute_ui_fallback_repaint_ms(
    minimized: bool,
    focused: bool,
    is_crafting: bool,
) -> u64 {
    if minimized || !focused {
        400
    } else if is_crafting {
        200
    } else {
        250
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SettingsTab {
    #[default]
    General,
    Game,
    Model,
    Advanced,
    Experimental,
}

impl SettingsTab {
    pub const ALL: [Self; 5] = [
        Self::General,
        Self::Game,
        Self::Model,
        Self::Advanced,
        Self::Experimental,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::General => "常规与浮层",
            Self::Game => "游戏与目录",
            Self::Model => "模型与更新",
            Self::Advanced => "记录与高级",
            Self::Experimental => "实验性",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HistoryFilter {
    #[default]
    All,
    FullQuality,
    Broken,
}

impl HistoryFilter {
    pub const ALL: [Self; 3] = [Self::All, Self::FullQuality, Self::Broken];

    pub const fn label(self) -> &'static str {
        match self {
            Self::All => "全部",
            Self::FullQuality => "满品",
            Self::Broken => "炸炉",
        }
    }

    pub fn matches(self, row: &HistorySessionSummary) -> bool {
        match self {
            Self::All => row.outcome != HistoryOutcome::Aborted,
            Self::FullQuality => {
                row.outcome == HistoryOutcome::Completed && row.reached_full_quality()
            }
            Self::Broken => row.outcome == HistoryOutcome::Broken,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChangelogModalTab {
    IncomingUpdate,
    CurrentHistory,
}

#[derive(Debug, Clone)]
pub struct NoticeBanner {
    pub text: String,
    pub is_error: bool,
    pub created_at: Instant,
}

impl NoticeBanner {
    pub fn info(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            is_error: false,
            created_at: Instant::now(),
        }
    }

    pub fn error(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            is_error: true,
            created_at: Instant::now(),
        }
    }
}

impl std::ops::Deref for NoticeBanner {
    type Target = str;

    fn deref(&self) -> &Self::Target {
        &self.text
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FilePickTarget {
    ConfigDir,
    GameDir,
    LocalModel,
    ExportReplaySession(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NavPage {
    Live,
    Settings,
}

impl NavPage {
    #[allow(dead_code)]
    pub const ALL: [Self; 2] = [Self::Live, Self::Settings];

    #[allow(dead_code)]
    pub fn label(self) -> &'static str {
        match self {
            Self::Live => "实时助手",
            Self::Settings => "设置",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecipeCategory {
    NormalHq,
    RequiredQuality(u32),
    Collectable,
    Cosmic,
    Expert,
}

impl RecipeCategory {
    pub fn from_spec(spec: &ExpertRecipeSpec, is_cosmic: bool) -> Self {
        if is_cosmic {
            Self::Cosmic
        } else if spec.is_expert {
            Self::Expert
        } else if spec.is_collectable {
            Self::Collectable
        } else if let Some(req_q) = spec.target_quality.filter(|&q| q > 0) {
            Self::RequiredQuality(req_q)
        } else {
            Self::NormalHq
        }
    }

    pub fn label(self) -> std::borrow::Cow<'static, str> {
        match self {
            Self::NormalHq => std::borrow::Cow::Borrowed("普通HQ"),
            Self::RequiredQuality(q) => std::borrow::Cow::Owned(format!("需品质 {q}")),
            Self::Collectable => std::borrow::Cow::Borrowed("收藏品"),
            Self::Cosmic => std::borrow::Cow::Borrowed("宇宙探索"),
            Self::Expert => std::borrow::Cow::Borrowed("高难配方"),
        }
    }
}

#[derive(Debug, Clone)]
pub struct RecommendationView {
    pub action: ExpertAction,
    pub name_cn: String,
    pub keybind: Option<String>,
    pub hotbar_slot_rect: Option<PixelRect>,
    /// True when `.DAT` is loaded (`dat_snapshot.is_some()`) and this skill is not found on any current-job hotbar.
    pub missing_from_hotbar: bool,
    pub reason_tag: String,
    pub win_prob: f32,
    pub expected_quality: u32,
    pub completion_prob: f32,
    pub visits: u64,
    pub policy_prior: Option<f32>,
    pub delta_cp: i32,
    pub delta_durability: i32,
    pub expected_remaining_steps: Option<f32>,
}

/// Terminal crafting outcome captured directly while the synthesis window is open.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LiveTerminalOutcome {
    pub completed: bool,
    pub reached_goal: bool,
    pub pure_completion: bool,
    pub win_prob: f32,
}

impl LiveTerminalOutcome {
    pub fn from_state(state: &ExpertState, spec: &ExpertRecipeSpec) -> Option<Self> {
        let win_prob = terminal_winrate(state, spec)?;
        let completed = state.is_completed(spec);
        let tiers = spec.effective_quality_tiers();
        let weights = spec.effective_utility_weights();
        let goal_q = weights.effective_max_quality_goal(spec, tiers);
        let pure_completion = goal_q == 0;
        let reached_goal = completed && (pure_completion || state.quality >= goal_q);
        Some(Self {
            completed,
            reached_goal,
            pure_completion,
            win_prob,
        })
    }

    pub fn chart_action_label(self) -> &'static str {
        if !self.completed {
            "制作失败（炸炉）"
        } else if self.pure_completion {
            "制作完成（已完工）"
        } else if self.reached_goal {
            "制作完成（满品）"
        } else {
            "制作完成（已完工）"
        }
    }
}

#[derive(Debug, Clone)]
pub struct LiveCraftView {
    pub monitoring: bool,
    pub window_connected: bool,
    pub window_temporarily_hidden: bool,
    pub window_status_text: String,
    pub frame_size: Option<(u32, u32)>,
    pub raw_frame_size: Option<(u32, u32)>,
    pub client_crop: Option<platform::CropRect>,
    pub buffer_to_game_scale: f32,
    pub capture_ms: Option<f32>,
    pub capture_backend_label: String,
    pub capture_degraded: Option<CaptureDegradedInfo>,
    pub session_phase: SessionPhase,
    pub is_crafting: bool,
    pub recipe_identified: bool,
    pub is_settling: bool,
    pub settling_detail: Option<String>,
    pub terminal_outcome: Option<LiveTerminalOutcome>,
    pub in_deterministic_kill_zone: bool,
    pub engine_badge: String,
    pub recipe_id: Option<u32>,
    pub item_icon_id: Option<u32>,
    pub recipe_name: String,
    pub recipe_category: RecipeCategory,
    pub cosmic_steady_hand_charges: u8,
    pub cosmic_steady_hand_max_charges: u8,
    pub material_miracle_charges: u8,
    pub material_miracle_max_charges: u8,
    pub cosmic_duty_state: CosmicDutyCraftState,
    pub cosmic_mission: CosmicMissionUiSnapshot,
    pub cosmic_windows_debug: Option<CosmicWindowsDebugSnapshot>,
    pub duty_action_layout_mode: DutyActionLayoutMode,
    pub step: u16,
    pub condition: CraftCondition,
    pub progress: ValuePair,
    pub quality: ValuePair,
    pub target_quality: u32,
    pub durability: ValuePair,
    pub cp: ValuePair,
    pub active_buffs: Vec<String>,
    pub splendorous_auto_detected: bool,
    pub solve_elapsed_ms: f32,
    pub solve_elapsed_us: u64,
    pub simulations: u64,
    pub effective_speed_u: Option<f32>,
    pub auto_stance_label: Option<String>,
    pub expected_remaining_steps: Option<f32>,
    pub recommendations: Vec<RecommendationView>,
    pub low_winrate_warning: Option<String>,
    pub last_error: Option<String>,
    pub synthesis_window_rect: Option<PixelRect>,
    pub synthesis_relocation_offset: (f32, f32),
    pub synthesis_rois: SynthesisWindowRois,
    pub character_panel_open: bool,
    pub last_character_stats: Option<CharacterStatsReading>,
    pub last_observation: Option<SynthesisObservation>,
}

impl LiveCraftView {
    /// Clean real idle state (zero hardcoded waterway demo values).
    pub fn idle(backend_label: &str, max_cp: u32) -> Self {
        Self {
            monitoring: false,
            window_connected: false,
            window_temporarily_hidden: false,
            window_status_text: "监控已暂停，点击「开始监控」自动连接 FF14 窗口".to_string(),
            frame_size: None,
            raw_frame_size: None,
            client_crop: None,
            buffer_to_game_scale: 1.0,
            capture_ms: None,
            capture_backend_label: backend_label.to_string(),
            capture_degraded: None,
            session_phase: SessionPhase::Idle,
            is_crafting: false,
            recipe_identified: false,
            is_settling: false,
            settling_detail: None,
            terminal_outcome: None,
            in_deterministic_kill_zone: false,
            engine_badge: ExpertSolverEngine::default_for_weights(true)
                .short_badge()
                .to_string(),
            recipe_id: None,
            item_icon_id: None,
            recipe_name: String::new(),
            recipe_category: RecipeCategory::NormalHq,
            cosmic_steady_hand_charges: 0,
            cosmic_steady_hand_max_charges: 0,
            material_miracle_charges: 0,
            material_miracle_max_charges: 0,
            cosmic_duty_state: CosmicDutyCraftState::default(),
            cosmic_mission: CosmicMissionUiSnapshot::default(),
            cosmic_windows_debug: None,
            duty_action_layout_mode: DutyActionLayoutMode::Dual,
            step: 0,
            condition: CraftCondition::Normal,
            progress: ValuePair { current: 0, max: 0 },
            quality: ValuePair { current: 0, max: 0 },
            target_quality: 0,
            durability: ValuePair { current: 0, max: 0 },
            cp: ValuePair {
                current: max_cp,
                max: max_cp,
            },
            active_buffs: Vec::new(),
            splendorous_auto_detected: false,
            solve_elapsed_ms: 0.0,
            solve_elapsed_us: 0,
            simulations: 0,
            effective_speed_u: None,
            auto_stance_label: None,
            expected_remaining_steps: None,
            recommendations: Vec::new(),
            low_winrate_warning: None,
            last_error: None,
            synthesis_window_rect: None,
            synthesis_relocation_offset: (0.0, 0.0),
            synthesis_rois: SynthesisWindowRois::default(),
            character_panel_open: false,
            last_character_stats: None,
            last_observation: None,
        }
    }

    /// 格式化底部状态栏与设置页共用的抓帧后端、客户区与裁切诊断提示。
    pub fn capture_diagnostics_tooltip(&self) -> String {
        let mut tip = format!(
            "抓帧后端: {} · 缩放: {:.2}x",
            self.capture_backend_label, self.buffer_to_game_scale
        );
        if let Some(ref deg) = self.capture_degraded {
            tip.push_str(&format!(
                "\n⚠ 已从 {} 临时降级（每 5 秒自动尝试恢复）：{}",
                deg.primary_backend_name, deg.reason
            ));
        }
        if let Some((cw, ch)) = self.frame_size.filter(|(w, h)| *w > 0 && *h > 0) {
            if let Some(crop) = self.client_crop {
                let (rw, rh) = self.raw_frame_size.unwrap_or((cw, ch));
                tip.push_str(&format!(
                    "\n客户区: {cw}×{ch}（原始抓帧 {rw}×{rh}，裁切 x+{}, y+{}）",
                    crop.x, crop.y
                ));
            } else {
                tip.push_str(&format!("\n客户区: {cw}×{ch}"));
            }
        }
        tip
    }

    pub fn top1(&self) -> Option<&RecommendationView> {
        self.recommendations.first()
    }

    /// Whether a `Suspended` session has preserved recipe/craft telemetry that should stay visible
    /// in the bottom-left live card (changing status dot/badge only, with zero layout shift).
    pub fn has_suspended_craft_data(&self) -> bool {
        self.session_phase == SessionPhase::Suspended
            && ((!self.recipe_name.is_empty() && self.recipe_name != "正在识别配方…")
                || self.progress.max > 0)
    }

    /// Populate/refresh the live craft telemetry snapshot from an identified `spec` + `ExpertState`.
    pub fn apply_identified_craft_telemetry(&mut self, spec: &ExpertRecipeSpec, st: &ExpertState) {
        self.recipe_id = spec.recipe_id;
        self.item_icon_id = resolve_recipe_icon_id(spec.recipe_id, &spec.name_cn);
        self.recipe_name = spec.name_cn.clone();
        let is_cosmic_recipe = spec.stellar_steady_hand_charges > 0
            || spec.material_miracle_charges > 0
            || spec
                .recipe_id
                .and_then(|id| craft_session::RecipeDatabase::global().recipe(id))
                .is_some_and(|r| r.is_cosmic);
        self.recipe_category = RecipeCategory::from_spec(spec, is_cosmic_recipe);
        self.cosmic_steady_hand_charges = st.steady_hand_charges;
        self.cosmic_steady_hand_max_charges = spec.stellar_steady_hand_charges;
        self.material_miracle_charges = st.material_miracle_charges;
        self.material_miracle_max_charges = spec.material_miracle_charges;
        self.step = st.step;
        self.condition = st.condition;
        self.progress = ValuePair {
            current: st.progress,
            max: spec.max_progress,
        };
        self.quality = ValuePair {
            current: st.quality,
            max: spec.max_quality,
        };
        self.target_quality = spec.target_quality.unwrap_or(spec.max_quality);
        self.durability = ValuePair {
            current: u32::from(st.durability),
            max: u32::from(spec.max_durability),
        };
        self.cp = ValuePair {
            current: u32::from(st.cp),
            max: u32::from(spec.max_cp),
        };
        self.active_buffs = st.active_buff_capsules();
    }
}

#[derive(Debug, Clone)]
pub struct ActiveModelInfo {
    pub id: String,
    pub display_name: String,
    pub version: String,
    pub abi_version: u32,
    pub feature_dim: usize,
    pub action_dim: usize,
    pub value_heads: usize,
    pub hidden_dim: usize,
    pub num_res_blocks: usize,
    pub param_count: usize,
    pub size_bytes: u64,
    #[allow(dead_code)]
    pub sha256_verified: bool,
    pub sha256_short: String,
    pub loaded_in_memory: bool,
    #[allow(dead_code)]
    pub path: Option<PathBuf>,
    pub capabilities: ModelCapabilities,
}

impl ActiveModelInfo {
    pub fn from_entry(entry: &ModelEntry, path: Option<PathBuf>, loaded_in_memory: bool) -> Self {
        Self {
            id: entry.id.clone(),
            display_name: entry.display_name.clone(),
            version: entry.version.clone(),
            abi_version: entry.abi_version,
            feature_dim: entry.arch.feature_dim,
            action_dim: entry.arch.action_dim,
            value_heads: entry.arch.value_heads,
            hidden_dim: entry.arch.hidden_dim,
            num_res_blocks: entry.arch.num_res_blocks,
            param_count: entry.arch.param_count,
            size_bytes: entry.size_bytes,
            sha256_verified: true,
            sha256_short: entry.sha256.chars().take(12).collect(),
            loaded_in_memory,
            path,
            capabilities: entry.effective_capabilities(),
        }
    }

    pub fn from_installed(inst: &InstalledModel) -> Self {
        Self {
            id: inst.id.clone(),
            display_name: inst.display_name.clone(),
            version: format!("v{}", inst.abi_version),
            abi_version: inst.abi_version,
            feature_dim: inst.metadata.feature_dim,
            action_dim: inst.metadata.num_actions,
            value_heads: inst.metadata.num_value_heads,
            hidden_dim: inst.metadata.hidden_dim,
            num_res_blocks: inst.metadata.num_res_blocks,
            param_count: inst.metadata.num_params,
            size_bytes: inst.size_bytes,
            sha256_verified: true,
            sha256_short: inst.sha256.chars().take(12).collect(),
            loaded_in_memory: true,
            path: Some(inst.path.clone()),
            capabilities: inst.capabilities.clone(),
        }
    }

    pub fn unloaded_heuristic() -> Self {
        Self {
            id: "heuristic-mcts".to_string(),
            display_name: "未加载模型".to_string(),
            version: "builtin".to_string(),
            abi_version: 0,
            feature_dim: 0,
            action_dim: 38,
            value_heads: 0,
            hidden_dim: 0,
            num_res_blocks: 0,
            param_count: 0,
            size_bytes: 0,
            sha256_verified: false,
            sha256_short: String::new(),
            loaded_in_memory: false,
            path: None,
            capabilities: ModelCapabilities::default(),
        }
    }

    pub fn compact_badge(&self) -> String {
        if !self.loaded_in_memory || self.abi_version == 0 {
            "无".to_string()
        } else {
            let short_ver = self
                .id
                .strip_prefix("craft-rl-")
                .or_else(|| self.id.strip_prefix("dev-craft-rl-"))
                .or_else(|| self.id.strip_prefix("dev-"))
                .unwrap_or(&self.version);
            if short_ver.starts_with('v') {
                format!("Craft RL {short_ver}")
            } else {
                format!("Craft RL · {short_ver}")
            }
        }
    }

    pub fn tech_summary(&self) -> String {
        if !self.loaded_in_memory || self.abi_version == 0 {
            "未加载模型".to_string()
        } else {
            let size_label = if self.size_bytes >= 1024 * 1024 {
                format!("{:.2} MB", self.size_bytes as f64 / (1024.0 * 1024.0))
            } else {
                format!("{:.1} KB", self.size_bytes as f64 / 1024.0)
            };
            let arch_tag = if self.abi_version >= 2 || self.num_res_blocks == 0 {
                "Hybrid".to_string()
            } else {
                format!("{}×Block", self.num_res_blocks)
            };
            format!(
                "{} · {}d/{}a/{}v · H={} · {} · {}",
                self.id,
                self.feature_dim,
                self.action_dim,
                self.value_heads,
                self.hidden_dim,
                arch_tag,
                size_label,
            )
        }
    }
}

fn active_engine_badge(model_store: &ActiveModelStore) -> String {
    match model_store.current_handle() {
        Some(rl_models::RlModelHandle::V2Hybrid(_)) => "Hybrid-v2".to_string(),
        Some(rl_models::RlModelHandle::V1(_)) => ExpertSolverEngine::default_for_weights(true)
            .short_badge()
            .to_string(),
        None => ExpertSolverEngine::default_for_weights(false)
            .short_badge()
            .to_string(),
    }
}

/// Strip parenthetical internal architecture/format jargon (e.g. `H=192/3B`, `ICXV v1 FP16`,
/// `Gumbel`, `SH-Det`) from a model's display name while preserving any Chinese subtitle.
pub(crate) fn friendly_model_display_name(display_name: &str) -> String {
    let split = display_name
        .split_once('(')
        .map(|(h, r)| (h, r.trim_end_matches(')')))
        .or_else(|| {
            display_name
                .split_once('（')
                .map(|(h, r)| (h, r.trim_end_matches('）')))
        });
    if let Some((head, tail)) = split
        && (tail.contains("H=")
            || tail.contains("Gumbel")
            || tail.contains("SH-Det")
            || tail.contains("ICXV")
            || tail.contains("EXPV")
            || tail.contains("FP16")
            || tail.contains("ABI"))
    {
        if let Some(cn_part) = tail.split('·').map(str::trim).find(|seg| {
            seg.chars().any(|c| c as u32 >= 0x4E00)
                && !seg.contains("ICXV")
                && !seg.contains("EXPV")
                && !seg.contains("ABI")
        }) {
            return format!("{}（{cn_part}）", head.trim());
        }
        return head.trim().to_string();
    }
    display_name.to_string()
}

fn format_model_dropdown_label(badge: &str, display_name: &str) -> String {
    let friendly = friendly_model_display_name(display_name);
    if friendly.starts_with(badge) {
        friendly
    } else {
        format!("{badge} · {friendly}")
    }
}

fn sanitize_model_error(raw: &str) -> String {
    if raw.contains("EXPV") || raw.contains("ICXV") || raw.contains("文件头魔数") {
        "不支持的模型文件格式，请重新下载或选择有效的 .icxv 文件".to_string()
    } else {
        raw.to_string()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UpdaterUiState {
    Idle,
    Checking,
    UpToDate,
    Available {
        version: String,
        notes: String,
        filename: String,
        size_bytes: u64,
        source_label: String,
        archive_url_label: String,
    },
    Downloading {
        version: String,
        downloaded_bytes: u64,
        total_bytes: u64,
        progress: u8,
        source_label: String,
    },
    Staged {
        version: String,
        sha256_verified: bool,
    },
    Applying {
        version: String,
    },
    RelaunchFailed {
        version: String,
        plan: RelaunchPlan,
        error: String,
    },
    ManualOnly {
        version: String,
        reason: String,
    },
    Error(String),
}

#[derive(Debug, Clone)]
pub struct ModelDownloadState {
    pub model_id: String,
    pub display_name: String,
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
    pub source_label: String,
    pub cancel_flag: Arc<AtomicBool>,
}

impl ModelDownloadState {
    pub fn progress_ratio(&self) -> f32 {
        if self.total_bytes == 0 {
            0.0
        } else {
            (self.downloaded_bytes as f32 / self.total_bytes as f32).clamp(0.0, 1.0)
        }
    }

    pub fn progress_pct(&self) -> u8 {
        (self.progress_ratio() * 100.0).round().clamp(0.0, 100.0) as u8
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PendingRetentionChange {
    MaxDays(Option<u32>),
    MaxMb(Option<u32>),
}

pub enum NetEvent {
    ManifestRefreshed {
        silent: bool,
        result: Result<(FetchedManifest, HashMap<String, PathBuf>), String>,
    },
    ModelDownloadProgress {
        model_id: String,
        downloaded_bytes: u64,
        total_bytes: u64,
        source_label: String,
    },
    ModelDownloadFinished {
        model_id: String,
        result: Result<(InstalledModel, String), (bool, String)>,
    },
    UpdateCheckFinished {
        silent: bool,
        result: Result<UpdateCheckOutcome, String>,
    },
    UpdateDownloadProgress {
        version: String,
        downloaded_bytes: u64,
        total_bytes: u64,
        source_label: String,
    },
    UpdateDownloadFinished {
        version: String,
        result: Result<StagedUpdate, (bool, String)>,
    },
    UpdateApplyFinished(Result<RelaunchPlan, String>),
    FilePicked {
        target: FilePickTarget,
        path: Option<PathBuf>,
    },
    GameDirActivated {
        sqpack_dir: PathBuf,
        result: Result<
            (
                Arc<ffprofile::SqPackReader>,
                vision::NativeAssetsLoadSummary,
                String,
            ),
            String,
        >,
    },
}

/// Source that determined the active Good-condition quality multiplier (`1.75×` or `1.50×`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GoodMultiplierSource {
    /// Manual override active (`Force175` or `Force150`) — always takes top priority.
    ManualOverride,
    /// Synced `GEARSET.DAT` active gearset matches the current DoH job and resolved MainHand tool.
    GearsetAuto,
    /// Mid-craft Good-orb numerical fallback detected `1.75×` (`actual_dq / expected_dq`).
    InCraftDetected,
    /// `GEARSET.DAT` is loaded but unsynced (`has_unsaved_changes`, `0xFF`, mismatch, or job mismatch);
    /// preserves the existing multiplier without forcibly overwriting it.
    GearsetUnsynced,
    /// No `GEARSET.DAT` loaded, no manual override, and no mid-craft detection.
    Default,
}

/// Reason why `GEARSET.DAT` could not be trusted for synced MainHand auto-detection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GearsetUnsyncedReason {
    /// Player manually swapped equipment without clicking "Update Gearset" (`has_unsaved_changes != 0`).
    UnsavedChanges,
    /// `current_gearset_index == 0xFF` or slot does not exist.
    NoActiveGearset,
    /// Active gearset has `HasEquipMismatch` (`flags & 0x04`) or empty MainHand.
    EquipMismatch,
    /// Active synced gearset belongs to another `ClassJob` (`class_job_id != selected_job`).
    JobMismatch { gearset_class_job_id: u8 },
}

impl GearsetUnsyncedReason {
    /// Concise fixed-width sidebar label (fits cleanly at min sidebar width without layout jitter).
    pub const fn sidebar_label_cn(self) -> &'static str {
        match self {
            Self::UnsavedChanges => "请保存当前套装",
            Self::NoActiveGearset => "未保存套装",
            Self::EquipMismatch => "请重新保存套装",
            Self::JobMismatch { .. } => "套装职业不符",
        }
    }

    /// Plain, restrained guidance shown inside the correction modal.
    pub fn modal_hint_cn(self) -> &'static str {
        match self {
            Self::UnsavedChanges => "当前装备有未保存改动，请在游戏内保存当前套装后自动识别",
            Self::NoActiveGearset => "当前未保存或未启用套装，请在游戏内保存生产套装后自动识别",
            Self::EquipMismatch => "当前套装装备状态异常，请在游戏内检查并重新保存套装",
            Self::JobMismatch { .. } => "当前激活套装与所选职业不同，切换生产套装后自动识别",
        }
    }

    pub fn detail_cn(self, active_job: DoHJob) -> String {
        match self {
            Self::UnsavedChanges => {
                "当前装备有未保存改动，请在游戏「角色」窗口点击更新套装，以自动切换职业并识别主手倍率与专家之证"
                    .to_string()
            }
            Self::NoActiveGearset => {
                "当前未启用已保存的套装，请在游戏「角色」窗口保存生产套装，以自动切换职业并识别主手倍率与专家之证"
                    .to_string()
            }
            Self::EquipMismatch => {
                "当前套装存在装备不完整标记，请在游戏内检查并重新保存套装".to_string()
            }
            Self::JobMismatch {
                gearset_class_job_id,
            } => {
                if let Some(other) = DoHJob::from_class_job_id(gearset_class_job_id) {
                    format!(
                        "游戏当前激活套装为「{}」，与当前选中职业「{}」不同；切换套装或按 C 打开角色窗可重新同步",
                        other.full_name_cn(),
                        active_job.full_name_cn()
                    )
                } else {
                    format!(
                        "游戏当前处于非生产职业套装，暂保留「{}」；切换生产套装后自动同步",
                        active_job.full_name_cn()
                    )
                }
            }
        }
    }
}

/// Complete resolved MainHand weapon & Good multiplier state for UI, solver, and diagnostics.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MainHandResolution {
    pub effective_175: bool,
    pub source: GoodMultiplierSource,
    pub manual_override: GoodMultiplierOverride,
    pub main_hand_item_id: Option<u32>,
    pub weapon_name: Option<String>,
    pub icon_id: Option<u32>,
    pub gearset_name: Option<String>,
    pub gearset_unsynced: Option<GearsetUnsyncedReason>,
    pub gearset_detected_175: Option<bool>,
    pub gearset_detected_specialist: Option<bool>,
    pub in_craft_detected_175: bool,
}

/// Snapshot of the last synced active `GEARSET.DAT` edge used to trigger DoH job & specialist
/// synchronization without clobbering manual overrides on unchanged reloads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SyncedGearsetEdge {
    pub gearset_index: u8,
    pub class_job_id: u8,
    pub doh_specialist: bool,
}

/// Result of edge-triggered `GEARSET.DAT` job + specialist synchronization.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GearsetEdgeSyncOutcome {
    pub job_changed: bool,
    pub specialist_changed: bool,
}

impl GearsetEdgeSyncOutcome {
    pub const fn any_changed(self) -> bool {
        self.job_changed || self.specialist_changed
    }
}

impl MainHandResolution {
    pub const fn multiplier_label(&self) -> &'static str {
        if self.effective_175 {
            "1.75×"
        } else {
            "1.50×"
        }
    }
}

/// Synthetic `GEARSET.DAT` preset selectable in `--sim` sandbox mode (pure in-memory, never touches user files).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimGearsetPreset {
    Synced175,
    Synced150,
    Unsynced,
    None,
}

impl SimGearsetPreset {
    pub const ALL: [Self; 4] = [Self::Synced175, Self::Synced150, Self::Unsynced, Self::None];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Synced175 => "套装1.75×",
            Self::Synced150 => "套装1.50×",
            Self::Unsynced => "未同步",
            Self::None => "无套装",
        }
    }
}

#[derive(Debug, Clone)]
pub struct LocalModelOption {
    pub id: String,
    pub label: String,
    pub summary: Option<String>,
}

#[derive(Debug, Clone)]
pub struct DatDiagnosticRow {
    pub action_cn: String,
    pub hotbar: String,
    pub keybind: String,
    pub status: String,
}

#[derive(Debug, Clone)]
pub enum Message {
    #[allow(dead_code)]
    Navigate(NavPage),
    NavigateToSettingsTab(SettingsTab),
    SelectSettingsTab(SettingsTab),
    NavigateToFfxivPathsSettings,
    SelectLiveSession,
    ToggleThemeQuick,
    ToggleMonitoring,
    ToggleOverlay,
    SetOverlayPreset(OverlayPresetMode),
    ToggleOverlayLayer {
        layer: &'static str,
        enabled: bool,
    },
    SetOverlayOpacity(f32),
    #[allow(dead_code)]
    SetOverlayAnchor(OverlayAnchor),
    SetOverlayHideWhenIdle(bool),
    #[allow(dead_code)]
    SetOverlayCompactMode(bool),
    SetOverlayShowSparkline(bool),
    SetOverlayShowSecondaryHighlight(bool),
    SetHudMode(HudMode),
    SetHudDockSide(HudDockSide),
    SetHudFreeAnchor([f32; 2]),
    ResetHudFreeAnchor,
    #[allow(dead_code)]
    AdjustOverlayMargin {
        dx: f32,
        dy: f32,
    },
    RetryOverlay,
    SetCaptureBackendPreference(CaptureBackendPreference),
    AdjustRoiOffset {
        dx: f32,
        dy: f32,
    },
    ResetRoiOffset,
    SetSpeedAuto(bool),
    SetSpeedManualU(f32),
    SetCollectibleGoalMode(CollectibleGoalMode),
    // Production job switcher & crafter stats manual override
    SelectJob(DoHJob),
    EnterManualStatsOverride,
    ApplyManualStatsEdit,
    CancelManualStatsEdit,
    ResetManualStatsOverride,
    UpdateStatCraftsmanship(String),
    UpdateStatControl(String),
    UpdateStatMaxCp(String),
    UpdateStatLevel(String),
    ToggleSpecialist(bool),
    SetCosmicDutyLimitEnabled(bool),
    SetCosmicDutyPerCraftLimit(u8),
    SetExperimentalCosmicMissionMode(bool),
    FinishCosmicMission,
    ToggleCosmicMissionExpand(u64),
    #[allow(dead_code)]
    ToggleSplendorous(bool),
    SetGoodMultiplierOverride(GoodMultiplierOverride),
    // Chart & History Replay
    #[allow(dead_code)]
    SetChartMode(ChartSourceMode),
    ToggleChartDurability(bool),
    ToggleChartCp(bool),
    RequestClearChart,
    CancelClearChart,
    ClearChart,
    SelectReplaySession(String),
    SetHistoryFilter(HistoryFilter),
    LoadMoreHistory,
    RequestDeleteReplaySession,
    CancelDeleteReplaySession,
    DeleteReplaySession(String),
    ExportReplaySession(String),
    #[allow(dead_code)]
    RefreshHistoryList,
    // Models (in Settings)
    RefreshModelManifest,
    ActivateModel(String),
    UnloadModel,
    DownloadModel(String),
    CancelModelDownload,
    SetLocalImportPath(String),
    BrowseLocalModel,
    ImportLocalModel,
    // Local API (in Settings)
    ToggleLocalApi(bool),
    // Settings, Paths, History Storage & Updater
    SetThemeMode(ThemeMode),
    SetUiZoom(f32),
    SetUiFontFamily(Option<String>),
    SelectCharacter(String),
    SetConfigDirOverride(String),
    SetGameDirOverride(String),
    BrowseConfigDir,
    BrowseGameDir,
    ApplyDataPaths,
    ResetDataPathsToAuto,
    OpenDirectory(PathBuf),
    SetUpdateChannel(UpdateChannel),
    SetMirrorPreference(MirrorPreference),
    CheckForUpdates,
    StartDownloadUpdate,
    CancelUpdateDownload,
    RequestApplyStagedUpdate,
    ConfirmApplyStagedUpdate,
    CancelApplyStagedUpdate,
    SetHistoryEnabled(bool),
    SetHistoryMaxDays(Option<u32>),
    SetHistoryMaxMb(Option<u32>),
    ConfirmRetentionChange,
    CancelRetentionChange,
    RequestClearHistoryDb,
    CancelClearHistoryDb,
    ClearHistoryDb,
    SetTelemetryOptIn(bool),
    ResetTelemetryInstallId,
    ToggleTelemetryPreview,
    DismissBanner,
    DismissUpdateCard,
    ReopenUpdateCard,
    OpenChangelogModal(ChangelogModalTab),
    SetChangelogModalTab(ChangelogModalTab),
    SelectChangelogVersion(String),
    CloseChangelogModal,
    MarkVersionCopied,
    // Interactive --sim sandbox controls (only emitted when state.sim_mode == true)
    SimSelectScene(SimScene),
    SimStepRecommended,
    SimNewCraft(SimRecipeKind),
    SimSetCondition(CraftCondition),
    SimSetGearsetPreset(SimGearsetPreset),
}

pub const CONFIG_SAVE_DEBOUNCE: Duration = Duration::from_millis(350);

pub struct AppState {
    pub page: NavPage,
    pub settings_tab: SettingsTab,
    pub config: AppConfig,
    pub config_path: PathBuf,
    /// Timestamp of the latest debounced config mutation awaiting disk flush (e.g. sliders/drag).
    pub config_dirty_since: Option<Instant>,
    /// `true` when initial `config.json` load encountered a non-`NotFound` I/O read failure;
    /// prevents automatic saves from overwriting an unreadable user config file.
    pub config_read_failed: bool,
    /// Last `config.json` save error, if any.
    pub config_save_error: Option<String>,
    pub identity: BuildIdentity,
    pub live: LiveCraftView,
    pub runtime: LiveCraftRuntime,
    pub model_store: Arc<ActiveModelStore>,
    pub active_model: ActiveModelInfo,
    pub model_manifest: Option<ModelManifest>,
    pub local_model_paths: HashMap<String, PathBuf>,
    pub installed_models_meta: HashMap<String, ActiveModelInfo>,
    pub local_import_input: String,
    pub model_status_banner: Option<String>,
    pub model_rev: u64,
    pub solver_rev: u64,
    // Real FFXIV .DAT state
    pub detected_config_dirs: Vec<LocatedPath>,
    pub detected_game_dirs: Vec<LocatedPath>,
    pub active_config_dir: Option<PathBuf>,
    pub characters: Vec<CharacterDir>,
    pub active_character_id: Option<String>,
    pub dat_snapshot: Option<FfxivProfileSnapshot>,
    pub dat_snapshot_rev: u64,
    pub dat_mapped_skill_count: usize,
    pub dat_available_actions_mask: u64,
    pub dat_status_summary: String,
    pub dat_load_error: Option<String>,
    pub dat_diagnostics: Vec<DatDiagnosticRow>,
    pub config_dir_input: String,
    pub game_dir_input: String,
    pub running_game_process_path: Option<PathBuf>,
    pub activated_sqpack_dir: Option<PathBuf>,
    pub sqpack_reader: Option<Arc<ffprofile::SqPackReader>>,
    pub sqpack_game_version: Option<String>,
    pub sqpack_load_error: Option<String>,
    pub sqpack_loading: bool,
    pub native_assets_summary: Option<vision::NativeAssetsLoadSummary>,
    pub scroll_to_ffxiv_paths: bool,
    // Character stats inputs & feedback
    pub stats_editing: bool,
    stats_edit_snapshot: Option<(
        DoHJob,
        Option<ManualStatsOverride>,
        GoodMultiplierOverride,
        bool,
    )>,
    pub stats_validation_error: Option<String>,
    pub stats_sync_flash_at: Option<(DoHJob, Instant)>,
    pub stats_level_input: String,
    pub stats_craft_input: String,
    pub stats_control_input: String,
    pub stats_cp_input: String,
    pub stats_sync_status: Option<String>,
    pub auto_splendorous_jobs: HashSet<DoHJob>,
    // Live pipeline state & chart/replay
    pub reset_seq: u64,
    pub last_chart_step_key: Option<(u16, u32, u32)>,
    pub chart_mode: ChartSourceMode,
    pub live_points: Vec<ChartPoint>,
    pub replay_points: Vec<ChartPoint>,
    pub hovered_replay_step: Option<usize>,
    // Local SQLite history (`history.db`) & Replay cache
    pub history_db: Arc<HistoryDb>,
    history_persist_worker: HistoryPersistWorker,
    async_history_persist: bool,
    pub history_stats: HistoryStorageStats,
    pub history_recent: Vec<HistorySessionSummary>,
    pub history_filter: HistoryFilter,
    pub history_display_limit: usize,
    pub selected_replay_id: Option<String>,
    pub selected_replay_summary: Option<HistorySessionSummary>,
    pub selected_replay_record: Option<HistorySessionRecord>,
    pub confirm_delete_replay_at: Option<Instant>,
    // Overlay & Local API
    pub overlay_backend: Arc<dyn OverlayBackend>,
    pub overlay_enabled: bool,
    pub last_resolved_hud_dock_side: Arc<Mutex<Option<ResolvedDockSide>>>,
    pub local_api_server: Option<Arc<LocalApiServer>>,
    pub local_api_status: String,
    // Updater & Telemetry
    pub updater_state: UpdaterUiState,
    pub last_available_update: Option<UpdateAvailable>,
    pub incoming_update_release: Option<ChannelRelease>,
    pub update_card_force_open: bool,
    pub staged_update: Option<StagedUpdate>,
    pub confirm_apply_update: bool,
    pub apply_update_error: Option<(String, Option<PathBuf>)>,
    pub should_exit_for_update: bool,
    update_apply_was_monitoring: bool,
    // Background async network tasks (manifest / model download / updater)
    net_tx: Sender<NetEvent>,
    net_rx: Receiver<NetEvent>,
    pub manifest_refreshing: bool,
    pub model_download: Option<ModelDownloadState>,
    pub update_download_cancel: Option<Arc<AtomicBool>>,
    // Destructive-action two-step confirmation states
    pub confirm_clear_history_at: Option<Instant>,
    pub pending_retention_change: Option<PendingRetentionChange>,
    pub confirm_clear_chart_at: Option<Instant>,
    // OS system dark-mode state reported by egui/winit
    pub detected_system_dark: Option<bool>,
    // Last synced active `GEARSET.DAT` edge (`index`, `class_job_id`, `doh_specialist`) so manual
    // job dropdown & specialist toggle overrides are preserved until the active gearset changes.
    pub last_synced_gearset_edge: Option<SyncedGearsetEdge>,
    pub telemetry: TelemetryManager,
    pub cached_telemetry_status: TelemetryClientStatus,
    pub telemetry_status_refreshed_at: Instant,
    pub telemetry_preview_expanded: bool,
    pub telemetry_endpoint_error: Option<String>,
    wake_ctx_attached: bool,
    egui_ctx: Option<egui::Context>,
    pub notice_banner: Option<NoticeBanner>,
    pub changelog_modal: Option<ChangelogModalTab>,
    pub changelog_selected_version: Option<String>,
    pub version_copied_at: Option<Instant>,
    // Async CDN + disk + memory FFXIV item icon cache
    pub icon_cache: ItemIconCache,
    // Strictly isolated mode (tests / --render-audit / --render-qa): never touches user XDG dirs
    pub isolated_mode: bool,
    // Pure-local interactive UI sandbox mode (`--sim` only; false/None in production)
    pub sim_mode: bool,
    pub sim_sandbox: Option<SimSandbox>,
    pub sim_gearset_preset: SimGearsetPreset,
    // Experimental Cosmic mission UI helpers
    pub cosmic_mission_finish_seq: u64,
    pub cosmic_mission_expanded: HashSet<u64>,
    pub cosmic_mission_collapsed_active: HashSet<u64>,
}

impl AppState {
    /// Headless-safe real state constructor: loads real `.DAT` and real RL models,
    /// NEVER populates fake demo crafting data, and does not spawn background OS threads
    /// until `start_monitoring()` is invoked.
    pub fn new(updated_from: Option<String>) -> Self {
        Self::new_internal(updated_from, false, false)
    }

    /// Headless-safe isolated constructor (used by `--render-audit` / `--render-qa` and unit tests):
    /// identical to [`Self::new`] except it uses an in-memory SQLite `HistoryDb`, disables
    /// network telemetry, and skips auto-scanning host FFXIV directories so audit/test runs never
    /// depend on or touch host `~/.config` / `~/.local/share` / FFXIV `.DAT` files.
    pub fn new_isolated(updated_from: Option<String>) -> Self {
        Self::new_internal(updated_from, false, true)
    }

    fn new_internal(updated_from: Option<String>, sim_mode: bool, isolated_history: bool) -> Self {
        Self::new_internal_with_overrides(
            updated_from,
            sim_mode,
            isolated_history,
            None,
            None,
            false,
        )
    }

    /// Test-only isolated constructor bound to a caller-supplied temporary `config.json` path
    /// and [`BuildIdentity`] so real startup/upgrade/persistence flows can be verified end-to-end
    /// without touching host XDG directories.
    #[cfg(test)]
    pub fn new_with_config_path_for_test(
        config_path: PathBuf,
        identity: BuildIdentity,
        updated_from: Option<String>,
    ) -> Self {
        Self::new_internal_with_overrides(
            updated_from,
            false,
            true,
            Some(config_path),
            Some(identity),
            true,
        )
    }

    fn new_internal_with_overrides(
        updated_from: Option<String>,
        sim_mode: bool,
        isolated_history: bool,
        explicit_config_path: Option<PathBuf>,
        explicit_identity: Option<BuildIdentity>,
        allow_startup_config_persist: bool,
    ) -> Self {
        let isolated_mode = isolated_history || crate::config::is_cargo_test_process();
        let (config_path, mut config, config_load_origin, config_load_warning) =
            if let Some(cfg_path) = explicit_config_path {
                let (cfg, origin, warn) = AppConfig::load_from_with_status(&cfg_path);
                (cfg_path, cfg, origin, warn)
            } else if isolated_history && !sim_mode {
                let iso_cfg = crate::config::test_isolated_root_dir()
                    .join("config")
                    .join("config.json");
                (
                    iso_cfg,
                    AppConfig::default(),
                    ConfigLoadOrigin::Missing,
                    None,
                )
            } else if sim_mode && isolated_history {
                let iso_cfg = crate::config::test_isolated_root_dir()
                    .join("sim")
                    .join("config.json");
                (
                    iso_cfg,
                    AppConfig::default(),
                    ConfigLoadOrigin::Missing,
                    None,
                )
            } else {
                let cfg_path = AppConfig::default_config_path();
                let (cfg, origin, warn) = AppConfig::load_from_with_status(&cfg_path);
                (cfg_path, cfg, origin, warn)
            };
        let config_read_failed = config_load_warning
            .as_ref()
            .is_some_and(|warn| warn.read_failed);
        if sim_mode {
            // Preserve user's theme/model/job preferences read-only, while ensuring the in-memory
            // active crafter profile meets 7.55 food+syrup endgame stats for waterway expert crafts
            // (never written back to disk `config.json`).
            config.manual_stats_overrides.clear();
            let p = config.active_profile_mut();
            p.level = p.level.max(100);
            p.craftsmanship = p.craftsmanship.max(5634);
            p.control = p.control.max(5629);
            p.cp = p.cp.max(764);
            p.manipulation = true;
        }
        let mut generated_install_id = false;
        if config.telemetry_opt_in && !config.install_id.as_deref().is_some_and(is_valid_uuid_v4) {
            config.install_id = Some(generate_uuid_v4());
            generated_install_id = true;
        }
        let identity = explicit_identity.unwrap_or_else(current_build_identity);
        let current_changelog_token = changelog_version_token_for_identity(&identity);
        let should_persist_changelog_seen = apply_startup_changelog_seen_policy(
            &mut config,
            config_load_origin,
            &current_changelog_token,
            updated_from.is_some(),
        );

        let overlay_backend: Arc<dyn OverlayBackend> = if isolated_mode {
            Arc::new(platform::NoopOverlayBackend::new())
        } else {
            Arc::from(default_overlay_backend_with_config(
                app_platform_host_config(),
            ))
        };
        overlay_backend.set_target(ffxiv_window_selector());
        overlay_backend.set_opacity(config.overlay_opacity);
        overlay_backend.set_layer_mask(config.overlay_layers.to_mask());
        overlay_backend.set_font_set(crate::theme::overlay_font_set_for(
            config.ui_font_family.as_deref(),
        ));

        let model_store = Arc::new(ActiveModelStore::new());
        let runtime = LiveCraftRuntime::new(Arc::clone(&model_store));

        let (history_db, history_startup_notice, history_is_persistent) = if sim_mode {
            let db = HistoryDb::open_in_memory().expect("open isolated in-memory sandbox history");
            populate_sim_history_db(&db);
            (Arc::new(db), None, false)
        } else if isolated_history {
            (
                Arc::new(HistoryDb::open_in_memory().expect("open isolated in-memory history")),
                None,
                false,
            )
        } else {
            resolve_startup_history_db(HistoryDb::open_default_with_recovery())
        };
        if history_is_persistent {
            let _ = history_db.apply_retention(&config.history_retention_policy(), unix_now_secs());
        }
        let history_stats = history_db.visible_storage_stats().unwrap_or_default();
        let history_recent = history_db
            .list_recent_visible_sessions(30)
            .unwrap_or_default();

        let telemetry_cfg = TelemetryConfig {
            opt_in: config.telemetry_opt_in,
            install_id: config.install_id.clone(),
            app_version: Some(identity.version.clone()),
            endpoint_override: config.telemetry_endpoint_override.clone(),
            disable_network: sim_mode || isolated_history,
            ..TelemetryConfig::default()
        };
        let mut telemetry_endpoint_error: Option<String> = None;
        let telemetry = match TelemetryManager::new(Arc::clone(&history_db), telemetry_cfg) {
            Ok(mgr) => mgr,
            Err(err) => {
                telemetry_endpoint_error = Some(err.to_string());
                config.telemetry_opt_in = false;
                TelemetryManager::new(
                    Arc::clone(&history_db),
                    TelemetryConfig {
                        opt_in: false,
                        install_id: config.install_id.clone(),
                        app_version: Some(identity.version.clone()),
                        disable_network: sim_mode || isolated_history,
                        ..TelemetryConfig::default()
                    },
                )
                .expect("fallback default telemetry manager")
            }
        };
        let mut config_save_error = None;
        let can_persist_startup_config =
            !sim_mode && !config_read_failed && (!isolated_history || allow_startup_config_persist);
        if (generated_install_id || should_persist_changelog_seen)
            && can_persist_startup_config
            && let Err(err) = config.save_to(&config_path)
        {
            tracing::warn!(
                path = %config_path.display(),
                error = %err,
                "failed to persist startup config updates to config.json"
            );
            config_save_error = Some(err);
        }

        let cached_telemetry_status = TelemetryClientStatus {
            opt_in: telemetry.is_opt_in(),
            pending_count: history_stats.pending_upload_count,
            uploaded_count: history_stats.uploaded_count,
            endpoint: telemetry.endpoint().to_string(),
        };
        let telemetry_status_refreshed_at = Instant::now();

        let eff_prof = config.effective_profile(false);
        let live = LiveCraftView::idle(runtime.backend_label(), u32::from(eff_prof.cp));
        let initial_overlay_enabled = config.overlay_enabled;
        let (net_tx, net_rx) = mpsc::channel();

        let mut state = Self {
            page: NavPage::Live,
            settings_tab: SettingsTab::General,
            stats_editing: false,
            stats_edit_snapshot: None,
            stats_validation_error: None,
            stats_sync_flash_at: None,
            stats_level_input: eff_prof.level.to_string(),
            stats_craft_input: eff_prof.craftsmanship.to_string(),
            stats_control_input: eff_prof.control.to_string(),
            stats_cp_input: eff_prof.cp.to_string(),
            stats_sync_status: None,
            auto_splendorous_jobs: HashSet::new(),
            config_dir_input: config
                .ffxiv_config_dir_override
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_default(),
            game_dir_input: config
                .ffxiv_game_dir_override
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_default(),
            config,
            config_path,
            config_dirty_since: None,
            config_read_failed,
            config_save_error,
            identity,
            live,
            runtime,
            model_store,
            active_model: ActiveModelInfo::unloaded_heuristic(),
            model_manifest: None,
            local_model_paths: HashMap::new(),
            installed_models_meta: HashMap::new(),
            local_import_input: String::new(),
            model_status_banner: None,
            model_rev: 0,
            solver_rev: 0,
            detected_config_dirs: Vec::new(),
            detected_game_dirs: Vec::new(),
            active_config_dir: None,
            characters: Vec::new(),
            active_character_id: None,
            dat_snapshot: None,
            dat_snapshot_rev: 0,
            dat_mapped_skill_count: 0,
            dat_available_actions_mask: 0,
            dat_status_summary: "尚未检测到 FF14 角色配置目录".to_string(),
            dat_load_error: None,
            dat_diagnostics: Vec::new(),
            running_game_process_path: None,
            activated_sqpack_dir: None,
            sqpack_reader: None,
            sqpack_game_version: None,
            sqpack_load_error: None,
            sqpack_loading: false,
            native_assets_summary: None,
            scroll_to_ffxiv_paths: false,
            reset_seq: 0,
            last_chart_step_key: None,
            chart_mode: ChartSourceMode::Live,
            live_points: Vec::new(),
            replay_points: Vec::new(),
            hovered_replay_step: None,
            history_db,
            history_persist_worker: HistoryPersistWorker::new(),
            async_history_persist: !isolated_mode && !sim_mode,
            history_stats,
            history_recent,
            history_filter: HistoryFilter::All,
            history_display_limit: 30,
            selected_replay_id: None,
            selected_replay_summary: None,
            selected_replay_record: None,
            confirm_delete_replay_at: None,
            overlay_backend,
            overlay_enabled: initial_overlay_enabled,
            last_resolved_hud_dock_side: Arc::new(Mutex::new(None)),
            local_api_server: None,
            local_api_status: "已关闭（仅 127.0.0.1 回环，需手动开启）".to_string(),
            updater_state: UpdaterUiState::Idle,
            last_available_update: None,
            incoming_update_release: None,
            update_card_force_open: false,
            staged_update: None,
            confirm_apply_update: false,
            apply_update_error: None,
            should_exit_for_update: false,
            update_apply_was_monitoring: false,
            net_tx,
            net_rx,
            manifest_refreshing: false,
            model_download: None,
            update_download_cancel: None,
            confirm_clear_history_at: None,
            pending_retention_change: None,
            confirm_clear_chart_at: None,
            detected_system_dark: None,
            last_synced_gearset_edge: None,
            telemetry,
            cached_telemetry_status,
            telemetry_status_refreshed_at,
            telemetry_preview_expanded: false,
            telemetry_endpoint_error,
            wake_ctx_attached: false,
            egui_ctx: None,
            notice_banner: build_startup_notice_banner(
                config_load_warning,
                history_startup_notice,
                updated_from,
            ),
            changelog_modal: None,
            changelog_selected_version: None,
            version_copied_at: None,
            icon_cache: if isolated_mode {
                ItemIconCache::with_dir(
                    crate::config::test_isolated_root_dir()
                        .join("cache")
                        .join("icons"),
                    false,
                )
            } else {
                ItemIconCache::with_dir(default_icon_cache_dir(), true)
            },
            isolated_mode,
            sim_mode,
            sim_sandbox: sim_mode.then(SimSandbox::new),
            sim_gearset_preset: SimGearsetPreset::None,
            cosmic_mission_finish_seq: 0,
            cosmic_mission_expanded: HashSet::new(),
            cosmic_mission_collapsed_active: HashSet::new(),
        };

        state.load_local_models_catalog();
        if sim_mode {
            state.dat_status_summary = "SIM 沙盒 · 模拟快捷栏已就绪".to_string();
        } else if isolated_history {
            // Isolated/test constructor must never scan host FFXIV directories or bind real ports,
            // keeping unit tests and offline render audits deterministic across dev machines and CI.
            state.overlay_backend.set_paused(!state.live.monitoring);
            state
                .overlay_backend
                .set_enabled(state.config.overlay_enabled);
        } else {
            let _ = state.refresh_data_paths_and_load_dat();
            if state.config.local_api_enabled {
                state.start_local_api();
            }
            state.overlay_backend.set_paused(!state.live.monitoring);
            state
                .overlay_backend
                .set_enabled(state.config.overlay_enabled);
            if state.effective_overlay_active() {
                state.sync_live_overlay_if_enabled();
            }
        }
        state
    }

    /// Interactive pure-local UI debugging sandbox constructor (`--sim`).
    /// Strictly isolated: reads user config read-only (never writes `config.json`), uses an
    /// in-memory SQLite history DB pre-populated with 4 realistic sessions, disables all real
    /// telemetry network uploads, and drives the real `ExpertOnlineSolver` + `ExpertSim`.
    pub fn new_for_sim(scene: SimScene) -> Self {
        let mut state = Self::new_internal(None, true, true);
        state.apply_sim_gearset_preset(SimGearsetPreset::Synced175);
        state.apply_sim_scene(scene);
        state
    }

    /// GUI startup constructor: loads real `.DAT` + models AND starts live FF14 window monitoring
    /// immediately (showing clean waiting state if game is not yet running, zero fake data).
    /// Also triggers a non-blocking silent manifest sync and a 4s delayed silent update check.
    pub fn new_for_gui(updated_from: Option<String>) -> Self {
        let mut state = Self::new(updated_from);
        state.start_monitoring();
        if !state.isolated_mode && !state.sim_mode {
            state.spawn_stale_updater_cleanup();
            state.spawn_refresh_model_manifest(true);
            state.spawn_update_check(true, Some(Duration::from_secs(4)));
            state
                .telemetry
                .trigger_delayed_background_flush(Duration::from_secs(5));
        }
        state
    }

    pub fn sync_system_theme(&mut self, system_dark: Option<bool>) {
        self.detected_system_dark = system_dark;
    }

    pub fn is_dark_effective(&self) -> bool {
        self.config
            .theme_mode
            .resolve_dark(self.detected_system_dark)
    }

    pub fn palette(&self) -> Palette {
        Palette::for_dark(self.is_dark_effective())
    }

    pub fn active_profile(&self) -> &CrafterProfile {
        self.config.active_profile()
    }

    pub fn is_manual_stats_override(&self) -> bool {
        self.config.current_manual_override().is_some()
    }

    pub fn is_in_craft_splendorous_detected(&self) -> bool {
        self.auto_splendorous_jobs
            .contains(&self.config.selected_job)
    }

    pub fn is_splendorous_auto_detected(&self) -> bool {
        self.is_in_craft_splendorous_detected()
            || self.resolve_main_hand().gearset_detected_175 == Some(true)
    }

    /// Resolve MainHand weapon metadata and effective Good multiplier (`1.75×` vs `1.50×`) for `job`.
    ///
    /// Resolution priority:
    /// 1. Manual override (`Force175` / `Force150`) ALWAYS wins.
    /// 2. Synced `GEARSET.DAT` matching `job` (`!has_unsaved_changes`, slot `0..100`, `Exists`, `!HasEquipMismatch`).
    /// 3. Mid-craft Good-orb numerical fallback (`actual_dq / expected_dq`).
    /// 4. Unsynced `GEARSET.DAT` preserves the job's existing multiplier without forcibly overwriting it.
    pub fn resolve_main_hand_for_job(&self, job: DoHJob) -> MainHandResolution {
        let manual_override = self.config.good_multiplier_override(job);
        let in_craft_detected_175 = self.auto_splendorous_jobs.contains(&job);

        let mut main_hand_item_id: Option<u32> = None;
        let mut weapon_name: Option<String> = None;
        let mut icon_id: Option<u32> = None;
        let mut gearset_name: Option<String> = None;
        let mut gearset_unsynced: Option<GearsetUnsyncedReason> = None;
        let mut gearset_detected_175: Option<bool> = None;
        let mut gearset_detected_specialist: Option<bool> = None;

        if let Some(gs) = self.dat_snapshot.as_ref().and_then(|s| s.gearset.as_ref()) {
            if gs.has_unsaved_changes {
                gearset_unsynced = Some(GearsetUnsyncedReason::UnsavedChanges);
            } else if gs.current_gearset_index >= 100 {
                gearset_unsynced = Some(GearsetUnsyncedReason::NoActiveGearset);
            } else {
                match gs.user_slot(usize::from(gs.current_gearset_index)) {
                    None => {
                        gearset_unsynced = Some(GearsetUnsyncedReason::NoActiveGearset);
                    }
                    Some(entry) if !entry.exists() => {
                        gearset_unsynced = Some(GearsetUnsyncedReason::NoActiveGearset);
                    }
                    Some(entry) if entry.has_equip_mismatch() => {
                        gearset_unsynced = Some(GearsetUnsyncedReason::EquipMismatch);
                    }
                    Some(entry) if entry.class_job_id != job.class_job_id() => {
                        gearset_unsynced = Some(GearsetUnsyncedReason::JobMismatch {
                            gearset_class_job_id: entry.class_job_id,
                        });
                    }
                    Some(entry) => {
                        let base_id = entry.main_hand().base_item_id();
                        if base_id == 0 {
                            gearset_unsynced = Some(GearsetUnsyncedReason::EquipMismatch);
                        } else {
                            let db = RecipeDatabase::global();
                            let is_175 = db.is_good_175_tool(base_id);
                            let tool = db.doh_main_hand_tool(base_id);
                            main_hand_item_id = Some(base_id);
                            weapon_name = tool
                                .map(|t| t.name.clone())
                                .filter(|s| !s.is_empty())
                                .or_else(|| db.item_name(base_id).map(str::to_string))
                                .or_else(|| Some(format!("主手 #{base_id}")));
                            icon_id = tool
                                .map(|t| t.icon_id)
                                .or_else(|| db.item_icon_id(base_id))
                                .filter(|&id| id > 0);
                            if !entry.name.is_empty() {
                                gearset_name = Some(entry.name.clone());
                            }
                            gearset_detected_175 = Some(is_175);
                            gearset_detected_specialist =
                                Some(ffprofile::gearset_is_doh_specialist(entry));
                        }
                    }
                }
            }
        }

        let (effective_175, source) = match manual_override {
            GoodMultiplierOverride::Force175 => (true, GoodMultiplierSource::ManualOverride),
            GoodMultiplierOverride::Force150 => (false, GoodMultiplierSource::ManualOverride),
            GoodMultiplierOverride::Auto => {
                if let Some(gs_175) = gearset_detected_175 {
                    if gs_175 {
                        (true, GoodMultiplierSource::GearsetAuto)
                    } else if in_craft_detected_175 {
                        (true, GoodMultiplierSource::InCraftDetected)
                    } else {
                        (false, GoodMultiplierSource::GearsetAuto)
                    }
                } else if in_craft_detected_175 {
                    (true, GoodMultiplierSource::InCraftDetected)
                } else if gearset_unsynced.is_some() {
                    (
                        self.config.crafter_profiles.get(job).splendorous_good_bonus,
                        GoodMultiplierSource::GearsetUnsynced,
                    )
                } else {
                    (
                        self.config.crafter_profiles.get(job).splendorous_good_bonus,
                        GoodMultiplierSource::Default,
                    )
                }
            }
        };

        MainHandResolution {
            effective_175,
            source,
            manual_override,
            main_hand_item_id,
            weapon_name,
            icon_id,
            gearset_name,
            gearset_unsynced,
            gearset_detected_175,
            gearset_detected_specialist,
            in_craft_detected_175,
        }
    }

    pub fn resolve_main_hand(&self) -> MainHandResolution {
        self.resolve_main_hand_for_job(self.config.selected_job)
    }

    /// Edge-triggered DoH job & specialist auto-sync from synced `GEARSET.DAT` (`class_job_id 8..=15`).
    ///
    /// - Frozen while `synthesis_window_open == true` (does not consume the edge, so it fires
    ///   immediately once the craft window closes without tampering with an in-progress craft).
    /// - Ignores combat / DoL gearsets (never misjudging combat soul crystals as DoH specialist)
    ///   while still advancing the edge so switching back to a DoH gearset later re-triggers cleanly.
    /// - Never overwrites a manual job dropdown choice or manual specialist toggle until
    ///   `GEARSET.DAT` transitions to a new synced `(gearset_index, class_job_id, doh_specialist)` state.
    pub fn sync_from_gearset_if_changed(
        &mut self,
        synthesis_window_open: bool,
    ) -> GearsetEdgeSyncOutcome {
        if synthesis_window_open {
            return GearsetEdgeSyncOutcome::default();
        }
        let cur_edge = self
            .dat_snapshot
            .as_ref()
            .and_then(|s| s.gearset.as_ref())
            .and_then(|gs| {
                gs.synced_active_gearset().map(|e| SyncedGearsetEdge {
                    gearset_index: gs.current_gearset_index,
                    class_job_id: e.class_job_id,
                    doh_specialist: ffprofile::gearset_is_doh_specialist(e),
                })
            });
        if cur_edge == self.last_synced_gearset_edge {
            return GearsetEdgeSyncOutcome::default();
        }
        self.last_synced_gearset_edge = cur_edge;
        let mut outcome = GearsetEdgeSyncOutcome::default();
        if let Some(edge) = cur_edge
            && let Some(doh_job) = DoHJob::from_class_job_id(edge.class_job_id)
        {
            if self.config.selected_job != doh_job {
                self.config.selected_job = doh_job;
                self.stats_validation_error = None;
                outcome.job_changed = true;
            }
            let prof = self.config.crafter_profiles.get_mut(doh_job);
            if prof.is_specialist() != edge.doh_specialist {
                prof.set_specialist(edge.doh_specialist);
                outcome.specialist_changed = true;
            }
        }
        outcome
    }

    /// Convenience wrapper returning whether the active DoH job switched on a synced `GEARSET.DAT` edge.
    #[cfg(test)]
    pub fn sync_job_from_gearset_if_changed(&mut self, synthesis_window_open: bool) -> bool {
        self.sync_from_gearset_if_changed(synthesis_window_open)
            .job_changed
    }

    /// Synchronize the active job's baseline `splendorous_good_bonus` from synced `GEARSET.DAT`.
    ///
    /// - When `GEARSET.DAT` is synced and matches `selected_job`: updates the baseline flag and
    ///   clears stale `auto_splendorous_jobs` when switching to a `1.50×` tool.
    /// - When `GEARSET.DAT` is unsynced or absent: leaves the existing multiplier untouched.
    ///
    /// Returns `true` if the effective multiplier for `selected_job` changed.
    pub fn sync_gearset_main_hand_state(&mut self) -> bool {
        let job = self.config.selected_job;
        let prev_effective = self.effective_profile().splendorous_good_bonus;
        let res = self.resolve_main_hand_for_job(job);
        if let Some(gs_175) = res.gearset_detected_175 {
            self.config
                .crafter_profiles
                .get_mut(job)
                .splendorous_good_bonus = gs_175;
            if !gs_175 {
                self.auto_splendorous_jobs.remove(&job);
            }
        }
        let next_res = self.resolve_main_hand_for_job(job);
        self.live.splendorous_auto_detected =
            next_res.in_craft_detected_175 || next_res.gearset_detected_175 == Some(true);
        next_res.effective_175 != prev_effective
    }

    pub fn effective_profile(&self) -> CrafterProfile {
        let res = self.resolve_main_hand();
        self.config
            .effective_profile_with_multiplier(res.effective_175)
    }

    /// List all locally installed ABI-compatible models for the topbar inline dropdown selector.
    pub fn local_compatible_models(&self) -> Vec<LocalModelOption> {
        let mut out: Vec<LocalModelOption> = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();

        if let Some(ref manifest) = self.model_manifest {
            for entry in manifest.compatible_models_by_version_desc() {
                if !self.local_model_paths.contains_key(&entry.id)
                    && self.active_model.id != entry.id
                {
                    continue;
                }
                if seen.insert(entry.id.clone()) {
                    let info = ActiveModelInfo::from_entry(entry, None, true);
                    out.push(LocalModelOption {
                        id: entry.id.clone(),
                        label: format_model_dropdown_label(
                            &info.compact_badge(),
                            &entry.display_name,
                        ),
                        summary: entry.summary_text().map(str::to_string),
                    });
                }
            }
        }

        let mut extra_ids: Vec<String> = self
            .local_model_paths
            .keys()
            .filter(|id| !seen.contains(*id))
            .cloned()
            .collect();
        extra_ids.sort();
        for id in extra_ids {
            if let Some(meta) = self.installed_models_meta.get(&id)
                && meta.abi_version <= APP_MAX_ABI
                && seen.insert(id.clone())
            {
                out.push(LocalModelOption {
                    id,
                    label: format_model_dropdown_label(&meta.compact_badge(), &meta.display_name),
                    summary: None,
                });
            }
        }

        if self.active_model.loaded_in_memory
            && self.active_model.abi_version > 0
            && self.active_model.abi_version <= APP_MAX_ABI
            && seen.insert(self.active_model.id.clone())
        {
            out.push(LocalModelOption {
                id: self.active_model.id.clone(),
                label: format_model_dropdown_label(
                    &self.active_model.compact_badge(),
                    &self.active_model.display_name,
                ),
                summary: None,
            });
        }
        out
    }

    #[allow(dead_code)]
    pub fn active_chart_points(&self) -> &[ChartPoint] {
        match self.chart_mode {
            ChartSourceMode::Live => &self.live_points,
            ChartSourceMode::Replay => &self.replay_points,
        }
    }

    pub fn effective_speed_u(&self) -> f32 {
        if self.config.speed_auto {
            self.live.effective_speed_u.unwrap_or_else(|| {
                let win_prob = self
                    .live
                    .top1()
                    .map(|r| r.win_prob)
                    .or_else(|| self.live.terminal_outcome.map(|t| t.win_prob))
                    .unwrap_or(0.90);
                compute_auto_speed_pref(win_prob)
            })
        } else {
            self.config.speed_manual_u.clamp(0.0, 1.0)
        }
    }

    pub fn stance_label(&self) -> String {
        if self.config.speed_auto
            && let Some(ref lbl) = self.live.auto_stance_label
            && !lbl.is_empty()
        {
            return lbl.clone();
        }
        let u = self.effective_speed_u();
        if self.config.speed_auto {
            if u < 0.20 {
                "自动·求稳".to_string()
            } else if u < 0.65 {
                "自动·均衡".to_string()
            } else {
                "自动·提速".to_string()
            }
        } else if u < 0.25 {
            "手动·求稳".to_string()
        } else if u < 0.70 {
            "手动·均衡".to_string()
        } else {
            "手动·极速".to_string()
        }
    }

    pub fn current_lambda_pct_per_step(&self) -> f32 {
        speed_pref_to_lambda(self.effective_speed_u()) * 100.0
    }

    pub fn overlay_status(&self) -> OverlayHostStatus {
        self.overlay_backend.status()
    }

    /// Mark `config` as dirty so rapid continuous UI controls (sliders / free-anchor drag)
    /// coalesce into a single disk write after [`CONFIG_SAVE_DEBOUNCE`] idle (or on app exit).
    pub fn mark_config_dirty(&mut self) {
        if self.sim_mode {
            return;
        }
        self.config_dirty_since = Some(Instant::now());
    }

    /// Immediately flush any pending debounced config save to disk (called on app exit).
    pub fn flush_pending_config_save(&mut self) {
        if self.config_dirty_since.is_some() {
            self.persist_config();
        }
    }

    /// Flush a pending debounced config save if at least `debounce` has elapsed since the latest
    /// continuous edit. Returns `true` if a flush was triggered.
    pub fn flush_config_if_due(&mut self, debounce: Duration) -> bool {
        if let Some(since) = self.config_dirty_since
            && since.elapsed() >= debounce
        {
            self.persist_config();
            return true;
        }
        false
    }

    fn persist_config(&mut self) {
        self.config_dirty_since = None;
        if self.sim_mode {
            return;
        }
        if self.config_read_failed {
            tracing::warn!(
                path = %self.config_path.display(),
                "skipping config.json save because startup read failed; refusing to overwrite unreadable file"
            );
            return;
        }
        match self.config.save_to(&self.config_path) {
            Ok(()) => {
                self.config_save_error = None;
            }
            Err(err) => {
                tracing::warn!(
                    path = %self.config_path.display(),
                    error = %err,
                    "failed to save config.json"
                );
                let already_showing_same = self
                    .config_save_error
                    .as_deref()
                    .is_some_and(|prev| prev == err);
                self.config_save_error = Some(err.clone());
                if !already_showing_same {
                    self.set_error_notice(format!("保存配置失败：{err}"));
                }
            }
        }
    }

    fn sync_stats_inputs_from_profile(&mut self) {
        let p = self.effective_profile();
        self.stats_level_input = p.level.to_string();
        self.stats_craft_input = p.craftsmanship.to_string();
        self.stats_control_input = p.control.to_string();
        self.stats_cp_input = p.cp.to_string();
    }

    fn ensure_manual_override_mut(&mut self) -> &mut ManualStatsOverride {
        let job = self.config.selected_job;
        if !self.config.manual_stats_overrides.contains_key(&job) {
            let eff = self.effective_profile();
            self.config.manual_stats_overrides.insert(
                job,
                ManualStatsOverride {
                    level: eff.level.clamp(1, 100),
                    craftsmanship: eff.craftsmanship,
                    control: eff.control,
                    cp: eff.cp,
                    splendorous_good_bonus: eff.splendorous_good_bonus,
                },
            );
        }
        self.config
            .manual_stats_overrides
            .get_mut(&job)
            .expect("manual_stats_override initialized")
    }

    pub fn get_last_resolved_hud_dock_side(&self) -> Option<ResolvedDockSide> {
        self.last_resolved_hud_dock_side
            .lock()
            .ok()
            .and_then(|g| *g)
    }

    pub fn set_last_resolved_hud_dock_side(&self, side: Option<ResolvedDockSide>) {
        if let Ok(mut guard) = self.last_resolved_hud_dock_side.lock() {
            *guard = side;
        }
    }

    pub(crate) fn build_worker_overlay_config(&self) -> WorkerOverlayConfig {
        WorkerOverlayConfig {
            enabled: self.config.overlay_enabled,
            overlay_layers: self.config.overlay_layers,
            overlay_anchor: self.config.overlay_anchor,
            overlay_margin_x: self.config.overlay_margin_x,
            overlay_margin_y: self.config.overlay_margin_y,
            overlay_hide_when_idle: self.config.overlay_hide_when_idle,
            overlay_compact_mode: self.config.overlay_compact_mode,
            overlay_show_sparkline: self.config.overlay_show_sparkline,
            overlay_show_secondary_highlight: self.config.overlay_show_secondary_highlight,
            hud_mode: self.config.hud_mode,
            hud_dock_side: self.config.hud_dock_side,
            hud_free_anchor: self.config.hud_free_anchor,
            supports_step_penalty_slider: self
                .active_model
                .capabilities
                .supports_step_penalty_slider(),
            supports_expected_steps: self.active_model.capabilities.supports_expected_steps(),
        }
    }

    pub(crate) fn build_worker_config(&self) -> SharedWorkerConfig {
        SharedWorkerConfig {
            job: self.config.selected_job,
            profile: self.effective_profile(),
            pinned_spec: None,
            speed_preference: self.config.speed_mode(),
            collectible_goal_mode: self.config.collectible_goal_mode,
            cosmic_duty_limit_enabled: self.config.cosmic_duty_limit_enabled,
            cosmic_duty_per_craft_limit: self.config.cosmic_duty_per_craft_limit,
            experimental_cosmic_mission_mode: self.config.experimental_cosmic_mission_mode,
            cosmic_mission_finish_seq: self.cosmic_mission_finish_seq,
            calibration: self.config.roi_calibration,
            capture_backend_preference: self.config.capture_backend_preference,
            snapshot: self.dat_snapshot.clone(),
            snapshot_rev: self.dat_snapshot_rev,
            model_rev: self.model_rev,
            solver_rev: self.solver_rev,
            reset_seq: self.reset_seq,
            local_api: self.local_api_server.clone(),
            overlay: Some(WorkerOverlayTarget {
                backend: Arc::clone(&self.overlay_backend),
                config: self.build_worker_overlay_config(),
                last_resolved_hud_dock_side: Arc::clone(&self.last_resolved_hud_dock_side),
            }),
        }
    }

    fn push_worker_config(&self) {
        self.runtime.sync_config(self.build_worker_config());
    }

    /// Effective overlay runtime active state: user preference AND active monitoring.
    /// Pausing monitoring suspends the overlay host immediately without mutating `config.overlay_enabled`.
    pub fn effective_overlay_active(&self) -> bool {
        self.config.overlay_enabled && self.live.monitoring
    }

    /// Attach an `egui::Context` wake handle to the background runtime worker so every real
    /// `RuntimeUpdate` triggers an immediate event-driven UI repaint.
    pub fn set_egui_ctx(&mut self, ctx: egui::Context) {
        self.runtime.set_wake_ctx(ctx.clone());
        self.history_persist_worker.set_wake_ctx(ctx.clone());
        self.egui_ctx = Some(ctx);
        self.wake_ctx_attached = true;
    }

    /// Flush pending config writes and send shutdown signals to all background subsystems
    /// (`runtime`, `history_persist_worker`, `overlay_backend`, `local_api_server`) before process exit.
    ///
    /// Idempotent and bounded: safe to invoke both before relaunching the updated binary,
    /// when dispatching auto-update exit, and again from `eframe::App::on_exit`.
    /// Deliberately suppresses launching background `telemetry-sync` uploads during exit
    /// so no new thread competes for `history.db` right as the process terminates.
    pub fn prepare_for_exit(&mut self) {
        self.flush_pending_config_save();
        if !self.sim_mode {
            let final_updates = self.runtime.stop_worker();
            for upd in final_updates {
                if let RuntimeUpdate::SessionDisconnected(tr) = upd {
                    self.apply_session_disconnect_with_options(*tr, false, false);
                }
            }
            self.live.cosmic_duty_state = CosmicDutyCraftState::default();
            self.live.monitoring = false;
        }
        self.history_persist_worker.shutdown();
        self.poll_history_persist_results();
        self.overlay_backend.clear_target_foreground_hint();
        self.overlay_backend.shutdown();
        if let Some(srv) = self.local_api_server.take() {
            srv.shutdown();
        }
    }

    /// True while an in-place binary replacement is running, has already swapped the binary
    /// on disk awaiting relaunch retry, or the app is exiting for the relaunched version.
    pub fn is_update_apply_or_relaunch_locked(&self) -> bool {
        self.should_exit_for_update
            || matches!(
                self.updater_state,
                UpdaterUiState::Applying { .. } | UpdaterUiState::RelaunchFailed { .. }
            )
    }

    /// Start background read-only FF14 window monitoring & real-time solver thread.
    pub fn start_monitoring(&mut self) {
        if self.is_update_apply_or_relaunch_locked() {
            self.set_notice("正在应用更新，暂无法启动监控。");
            return;
        }
        if self.sim_mode {
            self.live.monitoring = true;
            return;
        }
        self.live.cosmic_duty_state = CosmicDutyCraftState::default();
        self.live.monitoring = true;
        self.live.last_error = None;
        self.live.window_status_text = "正在连接 FF14 游戏窗口…".to_string();
        let cfg = self.build_worker_config();
        self.runtime.start_worker(cfg);
        // Clear any stale foreground latch and resume overlay host while keeping `config.overlay_enabled` intact.
        self.overlay_backend.clear_target_foreground_hint();
        self.overlay_backend
            .set_enabled(self.config.overlay_enabled);
        self.overlay_backend.set_paused(false);
        if self.effective_overlay_active() {
            self.sync_live_overlay_if_enabled();
        }
        self.sync_local_api_health_and_bindings();
    }

    /// Stop background monitoring thread cleanly without freezing the UI, suspend overlay
    /// without mutating `config.overlay_enabled`, and clear all transient live/API state.
    pub fn stop_monitoring(&mut self) {
        if self.sim_mode {
            self.live.monitoring = false;
            return;
        }
        let final_updates = self.runtime.stop_worker();
        for upd in final_updates {
            match upd {
                RuntimeUpdate::DatReloaded(snap) => self.apply_dat_reloaded(*snap),
                RuntimeUpdate::Sampled(payload) => self.apply_runtime_sample(*payload),
                RuntimeUpdate::SessionDisconnected(tr) => self.apply_session_disconnect(*tr),
                _ => {}
            }
        }
        self.live.cosmic_duty_state = CosmicDutyCraftState::default();
        self.live.monitoring = false;
        self.live.window_connected = false;
        self.live.window_temporarily_hidden = false;
        self.live.session_phase = SessionPhase::Idle;
        self.live.is_crafting = false;
        self.live.recipe_identified = false;
        self.live.is_settling = false;
        self.live.settling_detail = None;
        self.live.terminal_outcome = None;
        self.live.low_winrate_warning = None;
        self.live.capture_ms = None;
        self.live.capture_degraded = None;
        self.live.in_deterministic_kill_zone = false;
        self.live.expected_remaining_steps = None;
        self.live.recommendations.clear();
        self.live.synthesis_relocation_offset = (0.0, 0.0);
        self.live.character_panel_open = false;
        self.live.last_character_stats = None;
        self.live.last_observation = None;
        self.live.window_status_text = "监控已暂停，点击「开始监控」恢复实机识别".to_string();

        // Pause overlay host immediately WITHOUT mutating `self.config.overlay_enabled`
        // or disabling the user overlay preference on `overlay_backend`, and clear any stale
        // foreground latch so resuming always respects live inspector state.
        self.overlay_backend.clear_target_foreground_hint();
        self.overlay_backend.set_paused(true);

        if let Some(ref server) = self.local_api_server {
            server.clear_to_idle();
        }
        self.sync_local_api_health_and_bindings();
    }

    /// Poll background item icon loads and request repaint whenever a new icon decodes.
    pub fn poll_icon_updates(&mut self, ctx: &egui::Context) {
        if self.icon_cache.poll() {
            ctx.request_repaint();
        }
    }

    /// Collect currently visible item icon IDs (active live craft, active main-hand tool,
    /// selected replay, and recent sidebar history rows).
    pub fn visible_icon_ids(&self) -> Vec<u32> {
        let mut ids: Vec<u32> = Vec::new();
        if let Some(id) = self
            .live
            .item_icon_id
            .or_else(|| resolve_recipe_icon_id(self.live.recipe_id, &self.live.recipe_name))
        {
            ids.push(id);
        }
        if let Some(id) = self.resolve_main_hand().icon_id {
            ids.push(id);
        }
        if let Some(ref rec) = self.selected_replay_record
            && let Some(id) = resolve_recipe_icon_id(rec.recipe_id, &rec.recipe_name)
        {
            ids.push(id);
        }
        for row in self.history_recent.iter().take(12) {
            if let Some(id) = resolve_recipe_icon_id(row.recipe_id, &row.recipe_name) {
                ids.push(id);
            }
        }
        ids.sort_unstable();
        ids.dedup();
        ids
    }

    /// Collect visible recipe item icon IDs (active live craft + recent history + selected replay)
    /// and synchronously prefetch them from local SqPack / disk cache / CDN for headless QA screenshots.
    pub fn prefetch_visible_icons_blocking(&mut self, timeout: Duration) {
        let ids = self.visible_icon_ids();
        self.icon_cache.prefetch_blocking(&ids, timeout);
    }

    pub fn set_notice(&mut self, text: impl Into<String>) {
        self.notice_banner = Some(NoticeBanner::info(text));
    }

    pub fn set_error_notice(&mut self, text: impl Into<String>) {
        self.notice_banner = Some(NoticeBanner::error(text));
    }

    /// Stable target identifier for the currently known incoming update release.
    pub fn current_update_id(&self) -> Option<String> {
        if let Some(ref rel) = self.incoming_update_release {
            return Some(crate::changelog::update_target_id(
                &rel.tag,
                &rel.version,
                &rel.commit,
            ));
        }
        if let Some(ref avail) = self.last_available_update {
            let rel = &avail.release;
            return Some(crate::changelog::update_target_id(
                &rel.tag,
                &rel.version,
                &rel.commit,
            ));
        }
        match &self.updater_state {
            UpdaterUiState::Available { version, .. }
            | UpdaterUiState::Downloading { version, .. }
            | UpdaterUiState::Staged { version, .. }
            | UpdaterUiState::Applying { version }
            | UpdaterUiState::RelaunchFailed { version, .. }
            | UpdaterUiState::ManualOnly { version, .. } => Some(version.clone()),
            _ => None,
        }
    }

    pub fn has_pending_update(&self) -> bool {
        matches!(
            self.updater_state,
            UpdaterUiState::Available { .. }
                | UpdaterUiState::Downloading { .. }
                | UpdaterUiState::Staged { .. }
                | UpdaterUiState::Applying { .. }
                | UpdaterUiState::RelaunchFailed { .. }
                | UpdaterUiState::ManualOnly { .. }
        )
    }

    /// True when the updater has a newer available, downloading, staged/ready-to-restart,
    /// or manual-download release.
    pub fn has_app_update(&self) -> bool {
        self.has_pending_update()
    }

    fn is_remote_model_downloaded_locally(&self, entry: &ModelEntry) -> bool {
        let remote_short: String = entry.sha256.chars().take(12).collect();
        let digest_matches = |info: &ActiveModelInfo| -> bool {
            info.sha256_short.is_empty()
                || remote_short.is_empty()
                || info.sha256_short.eq_ignore_ascii_case(&remote_short)
        };

        if self.local_model_paths.contains_key(&entry.id) {
            if let Some(meta) = self.installed_models_meta.get(&entry.id) {
                if !digest_matches(meta) {
                    return false;
                }
            } else if self.active_model.loaded_in_memory
                && self.active_model.id == entry.id
                && !digest_matches(&self.active_model)
            {
                return false;
            }
            return true;
        }

        if self.active_model.loaded_in_memory
            && self.active_model.id == entry.id
            && digest_matches(&self.active_model)
        {
            return true;
        }

        if !remote_short.is_empty() {
            if self.active_model.loaded_in_memory
                && !self.active_model.sha256_short.is_empty()
                && self
                    .active_model
                    .sha256_short
                    .eq_ignore_ascii_case(&remote_short)
            {
                return true;
            }
            if self.installed_models_meta.iter().any(|(id, meta)| {
                self.local_model_paths.contains_key(id)
                    && !meta.sha256_short.is_empty()
                    && meta.sha256_short.eq_ignore_ascii_case(&remote_short)
            }) {
                return true;
            }
        }

        false
    }

    /// True when the remote model manifest contains:
    /// - a compatible default model that is not yet downloaded locally (or whose digest changed), OR
    /// - a compatible non-deprecated remote model whose version/release/digest is newer than locally
    ///   downloaded models.
    ///
    /// Extinguishes automatically once the default/newest compatible model is downloaded and up-to-date.
    pub fn has_model_update(&self) -> bool {
        let Some(ref manifest) = self.model_manifest else {
            return false;
        };

        // 1. Compatible default model not yet downloaded locally (or stale digest)
        if let Some(default_entry) = manifest.default_compatible_model()
            && !self.is_remote_model_downloaded_locally(default_entry)
        {
            return true;
        }

        // 2. Newest compatible non-deprecated remote model compared against local compatible models
        let compatible = manifest.compatible_models_by_version_desc();
        let Some(newest_remote) = compatible
            .iter()
            .copied()
            .find(|m| !m.deprecated)
            .or_else(|| compatible.first().copied())
        else {
            return false;
        };

        if self.is_remote_model_downloaded_locally(newest_remote) {
            return false;
        }

        let remote_ver = rl_models::parse_model_version(&newest_remote.version).ok();
        let remote_ts = rl_models::parse_rfc3339_utc(&newest_remote.released_at);

        let mut best_local_ver: Option<rl_models::ModelVersion> = None;
        let mut best_local_ts: Option<(i64, u32)> = None;
        let mut has_any_local_compatible = false;

        for entry in &compatible {
            if self.is_remote_model_downloaded_locally(entry) {
                has_any_local_compatible = true;
                let v = rl_models::parse_model_version(&entry.version).ok();
                let ts = rl_models::parse_rfc3339_utc(&entry.released_at);
                if (v, ts) > (best_local_ver, best_local_ts) {
                    best_local_ver = v;
                    best_local_ts = ts;
                }
            }
        }

        for (id, meta) in &self.installed_models_meta {
            if self.local_model_paths.contains_key(id) && meta.abi_version <= APP_MAX_ABI {
                has_any_local_compatible = true;
                let v = rl_models::parse_model_version(&meta.version).ok();
                if v > best_local_ver {
                    best_local_ver = v;
                    best_local_ts = None;
                }
            }
        }

        if self.active_model.loaded_in_memory
            && self.active_model.abi_version > 0
            && self.active_model.abi_version <= APP_MAX_ABI
        {
            has_any_local_compatible = true;
            let v = rl_models::parse_model_version(&self.active_model.version).ok();
            if v > best_local_ver {
                best_local_ver = v;
                best_local_ts = None;
            }
        }

        if !has_any_local_compatible {
            return true;
        }

        if let (Some(rv), Some(lv)) = (remote_ver, best_local_ver) {
            if rv > lv {
                return true;
            }
            if rv < lv {
                return false;
            }
            if let (Some(rts), Some(lts)) = (remote_ts, best_local_ts) {
                return rts > lts;
            }
            if self.local_model_paths.contains_key(&newest_remote.id)
                || (self.active_model.loaded_in_memory && self.active_model.id == newest_remote.id)
            {
                return true;
            }
            return false;
        }

        if let (Some(rts), Some(lts)) = (remote_ts, best_local_ts) {
            return rts > lts;
        }
        false
    }

    pub fn has_any_update(&self) -> bool {
        self.has_app_update() || self.has_model_update()
    }

    pub fn settings_gear_tooltip(&self, settings_active: bool) -> &'static str {
        if settings_active {
            return "返回实时助手";
        }
        match (self.has_app_update(), self.has_model_update()) {
            (true, true) => "设置 · 应用与模型均有更新",
            (true, false) => "设置 · 有新版应用可用",
            (false, true) => "设置 · 有新版模型可用",
            (false, false) => "设置",
        }
    }

    pub fn update_summary_tooltip(&self) -> Option<&'static str> {
        match (self.has_app_update(), self.has_model_update()) {
            (true, true) => Some("应用与模型均有更新"),
            (true, false) => Some("有新版应用可用"),
            (false, true) => Some("有新版模型可用"),
            (false, false) => None,
        }
    }

    pub fn model_selector_tooltip(&self) -> String {
        let base = self.active_model.tech_summary();
        if !self.has_model_update() {
            return base;
        }
        let hint = if self.local_compatible_models().is_empty() {
            "有默认推荐模型可供下载，点击「管理模型...」前往下载"
        } else {
            "有新版兼容模型可用，点击「管理模型...」前往更新"
        };
        format!("{base}\n{hint}")
    }

    pub fn is_current_update_dismissed(&self) -> bool {
        if !self.has_pending_update() || self.update_card_force_open {
            return false;
        }
        self.current_update_id().is_some_and(|id| {
            self.config
                .dismissed_update_id
                .as_deref()
                .is_some_and(|d| d == id)
        })
    }

    pub fn should_show_update_card(&self) -> bool {
        self.has_pending_update() && !self.is_current_update_dismissed()
    }

    pub fn update_card_title(&self) -> Option<String> {
        let rel = self
            .incoming_update_release
            .as_ref()
            .or_else(|| self.last_available_update.as_ref().map(|a| &a.release));
        if let Some(r) = rel {
            return Some(crate::changelog::format_update_card_title(
                &r.version,
                Some(&r.tag),
                Some(&r.commit),
            ));
        }
        match &self.updater_state {
            UpdaterUiState::Available { version, .. }
            | UpdaterUiState::Downloading { version, .. }
            | UpdaterUiState::Staged { version, .. }
            | UpdaterUiState::Applying { version }
            | UpdaterUiState::RelaunchFailed { version, .. }
            | UpdaterUiState::ManualOnly { version, .. } => Some(
                crate::changelog::format_update_card_title(version, None, None),
            ),
            _ => None,
        }
    }

    pub fn incoming_release_notes(&self) -> Option<&str> {
        if let Some(ref rel) = self.incoming_update_release
            && !rel.release_notes.trim().is_empty()
        {
            return Some(rel.release_notes.as_str());
        }
        if let Some(ref avail) = self.last_available_update
            && !avail.release.release_notes.trim().is_empty()
        {
            return Some(avail.release.release_notes.as_str());
        }
        if let UpdaterUiState::Available { notes, .. } = &self.updater_state
            && !notes.trim().is_empty()
        {
            return Some(notes.as_str());
        }
        None
    }

    pub fn incoming_release_notes_url(&self) -> Option<&str> {
        self.incoming_update_release
            .as_ref()
            .and_then(|r| r.release_notes_url.as_deref())
            .or_else(|| {
                self.last_available_update
                    .as_ref()
                    .and_then(|a| a.release.release_notes_url.as_deref())
            })
            .map(str::trim)
            .filter(|s| s.starts_with("https://"))
    }

    /// Expire transient UI timers (4s auto-dismiss for normal notices, 3s stats sync pulse,
    /// 5s inline dangerous-action confirmations).
    pub fn tick_ephemeral_timers(&mut self, ctx: &egui::Context) {
        let now = Instant::now();
        if let Some(ref banner) = self.notice_banner
            && !banner.is_error
        {
            if now.saturating_duration_since(banner.created_at) >= Duration::from_secs(4) {
                self.notice_banner = None;
                ctx.request_repaint();
            } else {
                ctx.request_repaint_after(Duration::from_millis(250));
            }
        }
        if let Some((_, synced_at)) = self.stats_sync_flash_at {
            if now.saturating_duration_since(synced_at) >= Duration::from_secs(3) {
                self.stats_sync_flash_at = None;
                ctx.request_repaint();
            } else {
                ctx.request_repaint_after(Duration::from_millis(250));
            }
        }
        if self
            .confirm_clear_history_at
            .is_some_and(|t| now.saturating_duration_since(t) >= Duration::from_secs(5))
        {
            self.confirm_clear_history_at = None;
            ctx.request_repaint();
        }
        if self
            .confirm_clear_chart_at
            .is_some_and(|t| now.saturating_duration_since(t) >= Duration::from_secs(5))
        {
            self.confirm_clear_chart_at = None;
            ctx.request_repaint();
        }
        if self
            .confirm_delete_replay_at
            .is_some_and(|t| now.saturating_duration_since(t) >= Duration::from_secs(5))
        {
            self.confirm_delete_replay_at = None;
            ctx.request_repaint();
        }
        if let Some(copied_at) = self.version_copied_at {
            if now.saturating_duration_since(copied_at) >= Duration::from_secs(2) {
                self.version_copied_at = None;
                ctx.request_repaint();
            } else {
                ctx.request_repaint_after(Duration::from_millis(250));
            }
        }
        if self.confirm_clear_history_at.is_some()
            || self.confirm_clear_chart_at.is_some()
            || self.confirm_delete_replay_at.is_some()
        {
            ctx.request_repaint_after(Duration::from_millis(500));
        }
    }

    /// Canonical version token stored in `config.last_seen_changelog_version`.
    pub fn changelog_version_token(&self) -> String {
        changelog_version_token_for_identity(&self.identity)
    }

    /// True when the current running version has not yet been acknowledged in the changelog viewer.
    pub fn has_unread_changelog(&self) -> bool {
        let current = self.changelog_version_token();
        match self.config.last_seen_changelog_version.as_deref() {
            Some(seen) => {
                normalize_seen_changelog_version(seen) != normalize_seen_changelog_version(&current)
            }
            None => true,
        }
    }

    /// Mark the current running version's changelog as read and persist immediately.
    pub fn mark_changelog_seen(&mut self) {
        let current = self.changelog_version_token();
        let already_seen = self
            .config
            .last_seen_changelog_version
            .as_deref()
            .is_some_and(|seen| {
                normalize_seen_changelog_version(seen) == normalize_seen_changelog_version(&current)
            });
        if !already_seen {
            self.config.last_seen_changelog_version = Some(current);
            self.persist_config();
        }
    }

    /// Formatted version badge for the status bar & Settings updater card:
    /// `v0.1.0 · f605daf` (or `v0.1.0` when commit hash is unavailable).
    pub fn version_badge_text(&self) -> String {
        let short = crate::app_meta::identity_commit_short(&self.identity);
        crate::app_meta::format_version_badge(&self.identity.version, short.as_deref())
    }

    /// Plain version string copied to clipboard when clicking the status-bar version label.
    pub fn version_copy_text(&self) -> String {
        let short = crate::app_meta::identity_commit_short(&self.identity);
        let headline =
            crate::app_meta::format_cli_version_line(&self.identity.version, short.as_deref());
        if let Some(full) = self
            .identity
            .commit
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            format!("{headline} ({full})")
        } else {
            headline
        }
    }

    /// Poll background worker updates, `GEARSET.DAT` hot-reloads, async network tasks,
    /// and telemetry callbacks. Must be called from `eframe::App::update`.
    pub fn poll_live_updates(&mut self, ctx: &egui::Context) {
        if !self.wake_ctx_attached {
            self.set_egui_ctx(ctx.clone());
        }
        self.poll_net_events(ctx);
        self.tick_ephemeral_timers(ctx);
        if !self.flush_config_if_due(CONFIG_SAVE_DEBOUNCE)
            && let Some(since) = self.config_dirty_since
        {
            let remaining = CONFIG_SAVE_DEBOUNCE.saturating_sub(since.elapsed());
            ctx.request_repaint_after(remaining.max(Duration::from_millis(16)));
        }

        if self.page == NavPage::Settings
            && self.settings_tab == SettingsTab::Advanced
            && self.config.telemetry_opt_in
        {
            self.refresh_telemetry_status_if_stale();
        }

        if self.sim_mode {
            return;
        }
        self.poll_history_persist_results();
        let worker_drives_overlay = self.live.monitoring && self.runtime.is_running();
        let updates = coalesce_runtime_updates(self.runtime.drain_updates());
        for upd in updates {
            if !self.live.monitoring {
                // Only finalize late session disconnects from a worker unwinding off-thread;
                // ignore stale samples/status emitted before the worker observed `stop = true`.
                if let RuntimeUpdate::SessionDisconnected(tr) = upd {
                    self.apply_session_disconnect_with_options(*tr, true, false);
                }
                continue;
            }
            match upd {
                RuntimeUpdate::WindowStatus {
                    connected,
                    backend,
                    window_size,
                    process_path,
                    detail,
                } => {
                    self.live.window_connected = connected;
                    self.live.window_temporarily_hidden = false;
                    self.live.capture_backend_label = backend;
                    if let Some(sz) = window_size {
                        self.live.frame_size = Some(sz);
                        if !worker_drives_overlay {
                            self.overlay_backend.set_frame_size_hint(Some(sz));
                        }
                    }
                    self.live.window_status_text = detail;
                    if let Some(proc_path) = process_path {
                        self.on_running_game_process_detected(proc_path);
                    }
                    if !connected {
                        self.live.capture_degraded = None;
                        self.live.raw_frame_size = None;
                        self.live.client_crop = None;
                        self.live.session_phase = SessionPhase::Idle;
                        self.live.is_crafting = false;
                        self.live.is_settling = false;
                        self.live.terminal_outcome = None;
                        self.live.recommendations.clear();
                        if !worker_drives_overlay {
                            self.sync_live_overlay_if_enabled();
                        }
                    }
                }
                RuntimeUpdate::WindowVisibility { visible, detail } => {
                    self.live.window_temporarily_hidden = !visible;
                    if !visible {
                        self.live.window_status_text = detail;
                    }
                }
                RuntimeUpdate::PendingSolve { step } => {
                    self.live.is_settling = true;
                    self.live.settling_detail = Some(format!("正在求解工次 #{step}…"));
                    if !worker_drives_overlay {
                        self.sync_live_overlay_if_enabled();
                    }
                }
                RuntimeUpdate::AutoSyncedCharacterStats { job, stats } => {
                    self.apply_auto_synced_character_stats(job, stats);
                }
                RuntimeUpdate::DatReloaded(snap) => {
                    self.apply_dat_reloaded(*snap);
                }
                RuntimeUpdate::Sampled(payload) => {
                    self.apply_runtime_sample_inner(*payload, !worker_drives_overlay);
                }
                RuntimeUpdate::SessionDisconnected(tr) => {
                    self.apply_session_disconnect_with_options(*tr, true, !worker_drives_overlay);
                }
                RuntimeUpdate::Error(err) => {
                    self.live.last_error = Some(err);
                }
            }
        }

        let has_async_net = self.manifest_refreshing
            || self.model_download.is_some()
            || matches!(
                self.updater_state,
                UpdaterUiState::Checking
                    | UpdaterUiState::Downloading { .. }
                    | UpdaterUiState::Applying { .. }
            );
        if has_async_net {
            ctx.request_repaint_after(Duration::from_millis(80));
        }

        if self.live.monitoring && self.runtime.is_running() {
            let (minimized, focused) = ctx.input(|i| {
                let vp = i.viewport();
                (vp.minimized.unwrap_or(false), vp.focused.unwrap_or(true))
            });
            let interval_ms =
                compute_ui_fallback_repaint_ms(minimized, focused, self.live.is_crafting);
            ctx.request_repaint_after(Duration::from_millis(interval_ms));
        }
    }

    /// Apply 2-frame debounced background Character (`C`) OCR job/level/stats to the target job's
    /// independent auto-synced profile slot (never overwrites an active manual override).
    pub fn apply_auto_synced_character_stats(
        &mut self,
        job: DoHJob,
        res: crate::runtime::CharacterStatsSyncResult,
    ) {
        let mut job_switched = false;
        if !self.live.is_crafting && self.config.selected_job != job {
            self.config.selected_job = job;
            self.stats_validation_error = None;
            job_switched = true;
        }

        let prof = self.config.crafter_profiles.get_mut(job);
        let level_changed = res.level.is_some_and(|lv| prof.level != lv);
        let stats_changed = prof.craftsmanship != res.craftsmanship
            || prof.control != res.control
            || prof.cp != res.max_cp;
        let changed = level_changed || stats_changed;
        if let Some(lv) = res.level {
            prof.level = lv;
        }
        prof.craftsmanship = res.craftsmanship;
        prof.control = res.control;
        prof.cp = res.max_cp;
        let lv = prof.level;
        let newly_synced = self.config.synced_jobs.insert(job);

        self.stats_sync_status = Some(format!(
            "已自动同步 {} Lv.{lv}：作业 {} / 加工 {} / CP {}",
            job.full_name_cn(),
            res.craftsmanship,
            res.control,
            res.max_cp,
        ));
        self.stats_sync_flash_at = Some((job, Instant::now()));

        if job_switched {
            self.sync_gearset_main_hand_state();
            self.rebuild_dat_diagnostics();
            self.refresh_recommendation_keybinds();
            self.sync_live_overlay_if_enabled();
            self.sync_local_api_health_and_bindings();
        }

        if self.config.selected_job == job {
            if !self.is_manual_stats_override() {
                self.sync_stats_inputs_from_profile();
                let eff = self.effective_profile();
                self.live.cp.max = u32::from(eff.cp);
                if !self.live.is_crafting {
                    self.live.cp.current = u32::from(eff.cp);
                }
            } else if job_switched {
                self.sync_stats_inputs_from_profile();
            }
        }
        if job_switched || (changed && !self.is_manual_stats_override()) {
            self.solver_rev = self.solver_rev.wrapping_add(1);
            self.push_worker_config();
        }
        if job_switched || changed || newly_synced {
            self.persist_config();
        }
    }

    /// Apply an event-driven `.DAT` / `FFXIV.cfg` hot-reload pushed by the background watcher.
    ///
    /// Does NOT bump `dat_snapshot_rev` (the worker already holds the updated snapshot and active
    /// watcher on the same directories); performs edge-triggered DoH job auto-switching from
    /// synced `GEARSET.DAT` when not crafting, syncs MainHand multiplier, and refreshes
    /// diagnostics, active recommendation keybinds, overlay scene, and local API bindings.
    pub fn apply_dat_reloaded(&mut self, snap: FfxivProfileSnapshot) {
        self.apply_dat_reloaded_with_craft_open(snap, self.live.is_crafting);
    }

    fn apply_dat_reloaded_with_craft_open(
        &mut self,
        snap: FfxivProfileSnapshot,
        synthesis_window_open: bool,
    ) {
        if let Some(ref current) = self.dat_snapshot
            && (current.config_dir != snap.config_dir || current.character_id != snap.character_id)
        {
            return;
        }
        self.dat_snapshot = Some(snap);
        self.dat_load_error = None;
        let gearset_sync = self.sync_from_gearset_if_changed(synthesis_window_open);
        let multiplier_changed = self.sync_gearset_main_hand_state();
        if gearset_sync.job_changed {
            if !self.is_manual_stats_override() {
                self.sync_stats_inputs_from_profile();
            }
            let eff = self.effective_profile();
            self.live.cp.max = u32::from(eff.cp);
            if !synthesis_window_open {
                self.live.cp.current = u32::from(eff.cp);
            }
        }
        if gearset_sync.any_changed() {
            self.persist_config();
        }
        self.rebuild_dat_diagnostics();
        self.refresh_recommendation_keybinds();
        if gearset_sync.any_changed() || multiplier_changed {
            self.solver_rev = self.solver_rev.wrapping_add(1);
            self.push_worker_config();
        }
        self.sync_live_overlay_if_enabled();
        self.sync_local_api_health_and_bindings();
    }

    /// Re-resolve keycaps and missing-from-hotbar flags for active recommendations after `.DAT` / job updates.
    pub fn refresh_recommendation_keybinds(&mut self) {
        let dat_loaded = self.dat_snapshot.is_some();
        let frame_size = self.live.frame_size.unwrap_or_else(|| {
            self.dat_snapshot
                .as_ref()
                .map(|s| (s.cfg.screen_width.max(640), s.cfg.screen_height.max(480)))
                .unwrap_or((1920, 1080))
        });
        let dispatch_table = self.dat_snapshot.as_ref().map(|snap| {
            SkillDispatchTable::build_with_scale_and_duty_mode(
                self.config.selected_job,
                snap,
                frame_size,
                self.config.roi_calibration,
                self.live.buffer_to_game_scale,
                self.live.duty_action_layout_mode,
            )
        });
        for rec in &mut self.live.recommendations {
            let (kb, rect) = resolve_action_keybind_and_rect(rec.action, dispatch_table.as_ref());
            rec.missing_from_hotbar = dat_loaded && kb.is_none();
            rec.keybind = kb;
            rec.hotbar_slot_rect = rect;
        }
    }

    /// Apply a single real/test `RuntimeSamplePayload` to UI state, Overlay, Local API, and Telemetry.
    pub fn apply_runtime_sample(&mut self, payload: RuntimeSamplePayload) {
        self.apply_runtime_sample_inner(payload, true);
    }

    fn apply_runtime_sample_inner(&mut self, payload: RuntimeSamplePayload, sync_overlay: bool) {
        let prev_frame_size = self.live.frame_size;
        if sync_overlay && self.effective_overlay_active() {
            self.overlay_backend
                .set_frame_size_hint(Some(payload.frame_size));
            #[cfg(target_os = "windows")]
            {
                let _ = payload.target_is_foreground;
                self.overlay_backend.clear_target_foreground_hint();
            }
            #[cfg(not(target_os = "windows"))]
            self.overlay_backend
                .set_target_foreground(payload.target_is_foreground);
        }

        // Hot-reload `.DAT` snapshot back to UI if a legacy/test sample carried a reloaded snapshot.
        if payload.dat_reloaded
            && let Some(reloaded) = payload.reloaded_snapshot.clone()
        {
            self.apply_dat_reloaded_with_craft_open(reloaded, payload.observation.window_open);
        } else if prev_frame_size != Some(payload.frame_size) && self.dat_snapshot.is_some() {
            // 首次连接或游戏分辨率变化时刷新档案状态摘要，使分辨率显示与实测抓帧一致
            self.rebuild_dat_diagnostics();
        }

        // Rule 4 recovery: if a synced `GEARSET.DAT` edge arrived while synthesis window was open,
        // apply it immediately once the craft window closes.
        if !payload.observation.window_open {
            let gearset_sync = self.sync_from_gearset_if_changed(false);
            if gearset_sync.any_changed() {
                self.sync_gearset_main_hand_state();
                if gearset_sync.job_changed {
                    if !self.is_manual_stats_override() {
                        self.sync_stats_inputs_from_profile();
                    }
                    let eff = self.effective_profile();
                    self.live.cp.max = u32::from(eff.cp);
                    self.live.cp.current = u32::from(eff.cp);
                    self.rebuild_dat_diagnostics();
                    self.refresh_recommendation_keybinds();
                }
                self.solver_rev = self.solver_rev.wrapping_add(1);
                self.persist_config();
                self.push_worker_config();
                self.sync_local_api_health_and_bindings();
            }
        }

        // Propagate tracker's first Good-orb 1.75x auto-detection signal to AppState & future solves.
        if payload.splendorous_good_detected {
            let newly_detected = self.auto_splendorous_jobs.insert(self.config.selected_job);
            self.live.splendorous_auto_detected = true;
            if newly_detected && !self.config.current_good_multiplier_override().is_manual() {
                self.push_worker_config();
            }
        } else {
            self.live.splendorous_auto_detected = self.is_splendorous_auto_detected();
        }

        // Execute single-source-of-truth CraftSessionMachine persistence ops strictly in order
        // (off the UI thread when async SQLite persistence is active).
        self.enqueue_session_persist_ops(&payload.persist_ops, true);

        let (_, _, eff_cp) = self.effective_profile().effective_stats();
        apply_sample_to_live_view(
            &mut self.live,
            &mut self.live_points,
            &mut self.last_chart_step_key,
            &payload,
            self.config.selected_job,
            u32::from(eff_cp),
            self.config.roi_calibration,
            self.config.experimental_cosmic_mission_mode,
            self.dat_snapshot.as_ref(),
        );

        if sync_overlay {
            self.sync_live_overlay_if_enabled();
        }
    }

    pub fn apply_session_disconnect(&mut self, tr: SessionTransition) {
        self.apply_session_disconnect_with_options(tr, true, true);
    }

    fn apply_session_disconnect_with_options(
        &mut self,
        tr: SessionTransition,
        notify_telemetry: bool,
        sync_overlay: bool,
    ) {
        self.enqueue_session_persist_ops(&tr.persist_ops, notify_telemetry);
        self.live.session_phase = tr.snapshot.phase;
        self.live.is_crafting = false;
        self.live.recipe_identified = false;
        self.live.cosmic_duty_state = CosmicDutyCraftState::default();
        self.live.is_settling = false;
        self.live.settling_detail = None;
        self.live.terminal_outcome = None;
        self.live.recommendations.clear();
        if sync_overlay {
            self.sync_live_overlay_if_enabled();
        }
    }

    /// Display path for local SQLite history database in Settings (never hardcoded Linux paths).
    pub fn history_db_display_path(&self) -> String {
        if self.sim_mode {
            return ":memory:（SIM 沙盒隔离库，绝不写入真实历史库）".to_string();
        }
        let p = self.history_db.path();
        if p.as_os_str().is_empty() || p.to_string_lossy() == ":memory:" {
            telemetry::resolve_history_db_path(None)
                .display()
                .to_string()
        } else {
            p.display().to_string()
        }
    }

    /// Handle a running FF14 process executable path reported by the platform window inspector
    /// (e.g. `D:\最终幻想XIV\game\ffxiv_dx11.exe`): if `.DAT` is not loaded yet, derive
    /// `...\game\My Games\FINAL FANTASY XIV - A Realm Reborn` and hot-load automatically.
    pub fn on_running_game_process_detected(&mut self, process_path: PathBuf) {
        self.running_game_process_path = Some(process_path.clone());
        if let Some(game_dir) = game_dir_from_process_path(&process_path) {
            if !self.detected_game_dirs.iter().any(|d| d.path == game_dir) {
                self.detected_game_dirs.insert(
                    0,
                    LocatedPath {
                        path: game_dir.clone(),
                        source: LocationSource::RunningProcess,
                    },
                );
            }
            self.activate_game_dir_async(&game_dir);
        }

        if self.dat_snapshot.is_some() {
            return;
        }
        let Some(cfg_dir) = config_dir_from_process_path(&process_path) else {
            return;
        };

        if !self.detected_config_dirs.iter().any(|d| d.path == cfg_dir) {
            self.detected_config_dirs.insert(
                0,
                LocatedPath {
                    path: cfg_dir.clone(),
                    source: LocationSource::RunningProcess,
                },
            );
        }

        self.sync_detected_path_inputs();
        if self
            .load_first_valid_character_in_dir(&cfg_dir, None)
            .is_ok()
        {
            self.dat_load_error = None;
        }
    }

    /// Spawn a single background thread to open `SqPackReader` once and chain:
    /// 1. `vision::init_native_assets(&reader)` (digit font bank + ChnAXIS CJK font + icon references)
    /// 2. `RecipeDatabase::activate_sqpack_reader(&reader)` (live Excel recipe + tool catalog)
    /// 3. Return `Arc<SqPackReader>` to UI thread for `ItemIconCache` direct local icon decoding.
    pub fn activate_game_dir_async(&mut self, candidate: &Path) {
        if self.isolated_mode || cfg!(test) {
            return;
        }
        let Some(sqpack_dir) = ffprofile::resolve_sqpack_dir(candidate) else {
            return;
        };
        if self.activated_sqpack_dir.as_ref() == Some(&sqpack_dir) {
            return;
        }
        self.activated_sqpack_dir = Some(sqpack_dir.clone());
        self.sqpack_loading = true;
        self.sqpack_load_error = None;
        let tx = self.net_tx.clone();
        let _ = thread::Builder::new()
            .name("icexiv-game-dir-activator".to_string())
            .spawn(move || {
                let result = ffprofile::SqPackReader::open(&sqpack_dir)
                    .map_err(|e| e.to_string())
                    .map(|reader| {
                        let reader = Arc::new(reader);
                        let assets_summary = vision::init_native_assets(&reader);
                        let game_ver = match RecipeDatabase::activate_sqpack_reader(&reader) {
                            Ok(db) => db.game_version().to_string(),
                            Err(err) => {
                                tracing::warn!(
                                    sqpack_dir = %sqpack_dir.display(),
                                    error = %err,
                                    "live FFXIV SqPack RecipeDatabase unavailable; continuing with embedded offline snapshot"
                                );
                                reader.game_version().to_string()
                            }
                        };
                        (reader, assets_summary, game_ver)
                    });
                let _ = tx.send(NetEvent::GameDirActivated { sqpack_dir, result });
            });
    }

    /// Keep `config_dir_input` / `game_dir_input` directly showing the real auto-detected
    /// paths whenever the user has not explicitly specified a manual override.
    pub fn sync_detected_path_inputs(&mut self) {
        self.config_dir_input = if let Some(ref ov) = self.config.ffxiv_config_dir_override {
            ov.display().to_string()
        } else {
            self.detected_config_dirs
                .first()
                .map(|d| d.path.display().to_string())
                .unwrap_or_default()
        };
        self.game_dir_input = if let Some(ref ov) = self.config.ffxiv_game_dir_override {
            ov.display().to_string()
        } else {
            self.detected_game_dirs
                .first()
                .map(|d| d.path.display().to_string())
                .unwrap_or_default()
        };
    }

    fn clear_dat_snapshot(&mut self, summary: String, error: Option<String>) {
        self.dat_snapshot = None;
        self.active_character_id = None;
        self.last_synced_gearset_edge = None;
        self.dat_mapped_skill_count = 0;
        self.dat_available_actions_mask = 0;
        self.dat_diagnostics.clear();
        self.dat_status_summary = summary;
        self.dat_load_error = error;
        self.dat_snapshot_rev = self.dat_snapshot_rev.wrapping_add(1);
        self.refresh_recommendation_keybinds();
        self.push_worker_config();
        self.sync_live_overlay_if_enabled();
        self.sync_local_api_health_and_bindings();
    }

    fn load_first_valid_character_in_dir(
        &mut self,
        config_dir: &Path,
        preferred_char_id: Option<&str>,
    ) -> Result<(), String> {
        self.active_config_dir = Some(config_dir.to_path_buf());
        if !config_dir.join("FFXIV.cfg").is_file() {
            let err = format!(
                "配置目录 {} 缺少 FFXIV.cfg（请确认目录包含 FFXIV.cfg 与 FFXIV_CHR* 文件夹）",
                config_dir.display()
            );
            self.characters.clear();
            self.clear_dat_snapshot("缺少 FFXIV.cfg".to_string(), Some(err.clone()));
            return Err(err);
        }

        let chars = match discover_characters(config_dir) {
            Ok(c) => c,
            Err(e) => {
                let err = format!("扫描角色目录失败：{e}");
                self.characters.clear();
                self.clear_dat_snapshot("扫描角色目录失败".to_string(), Some(err.clone()));
                return Err(err);
            }
        };
        self.characters = chars;

        if self.characters.is_empty() {
            let err = format!(
                "配置目录 {} 下未找到 FFXIV_CHR* 角色文件夹",
                config_dir.display()
            );
            self.clear_dat_snapshot("未找到角色档案目录".to_string(), Some(err.clone()));
            return Err(err);
        }

        // Order candidate character directories:
        // 1. Explicit character ID inferred from user pasting a FFXIV_CHR* folder
        // 2. Saved config.selected_character_id
        // 3. Remaining FFXIV_CHR* directories by most-recent mtime
        // If the newest directory lacks required .DAT files, automatically fall through to the next.
        let mut ordered_ids: Vec<String> = Vec::with_capacity(self.characters.len());
        if let Some(pref) = preferred_char_id
            && self.characters.iter().any(|c| c.id == pref)
        {
            ordered_ids.push(pref.to_string());
        }
        if let Some(saved) = self.config.selected_character_id.as_deref()
            && self.characters.iter().any(|c| c.id == saved)
            && !ordered_ids.iter().any(|id| id == saved)
        {
            ordered_ids.push(saved.to_string());
        }
        for ch in &self.characters {
            if !ordered_ids.iter().any(|id| id == &ch.id) {
                ordered_ids.push(ch.id.clone());
            }
        }

        let mut last_err: Option<String> = None;
        for char_id in ordered_ids {
            match self.load_dat_snapshot(config_dir, &char_id) {
                Ok(()) => {
                    self.dat_load_error = None;
                    return Ok(());
                }
                Err(e) => {
                    if last_err.is_none() {
                        last_err = Some(format!("{char_id}：{e}"));
                    }
                }
            }
        }

        let err = format!(
            "角色目录缺少必要 .DAT 文件（如 ADDON.DAT / HOTBAR.DAT / COMMON.DAT / KEYBIND.DAT）或格式无法解析：{}",
            last_err.unwrap_or_else(|| "未知错误".to_string())
        );
        self.clear_dat_snapshot("角色配置加载失败".to_string(), Some(err.clone()));
        Err(err)
    }

    /// Re-scan FFXIV directories via `FfxivDataLocator` and load the real `FfxivProfileSnapshot`.
    /// Returns `Ok(())` only when a real `.DAT` snapshot is loaded; otherwise returns an explicit
    /// Chinese error reason and guarantees `dat_snapshot_rev` is bumped.
    pub fn refresh_data_paths_and_load_dat(&mut self) -> Result<(), String> {
        let locator = default_data_locator();
        let explicit_game = self.config.ffxiv_game_dir_override.clone();
        self.detected_game_dirs = locator.locate_game_installs(explicit_game.as_deref());
        if !self.isolated_mode && !cfg!(test) {
            let mut candidates: Vec<PathBuf> = explicit_game
                .iter()
                .cloned()
                .chain(self.detected_game_dirs.iter().map(|lp| lp.path.clone()))
                .collect();
            if let Some(ref proc_path) = self.running_game_process_path
                && let Some(game_dir) = game_dir_from_process_path(proc_path)
            {
                candidates.push(game_dir);
            }
            if let Some(ref cfg_ov) = self.config.ffxiv_config_dir_override
                && let Some(game_dir) = ffprofile::game_dir_from_config_dir(cfg_ov)
            {
                candidates.push(game_dir);
            }
            for candidate in candidates {
                if ffprofile::resolve_sqpack_dir(&candidate).is_some() {
                    self.activate_game_dir_async(&candidate);
                    break;
                }
            }
        }

        // 1. User specified an explicit config directory (supports any directory level & quoted paths)
        if let Some(raw_cfg) = self.config.ffxiv_config_dir_override.clone() {
            match resolve_config_dir_input(&raw_cfg) {
                Ok(resolved) => {
                    let norm_dir = resolved.config_dir;
                    if norm_dir != raw_cfg {
                        self.config.ffxiv_config_dir_override = Some(norm_dir.clone());
                        self.config_dir_input = norm_dir.display().to_string();
                    }
                    if let Some(ref pref_chr) = resolved.preferred_character_id {
                        self.config.selected_character_id = Some(pref_chr.clone());
                    }
                    self.detected_config_dirs = vec![LocatedPath {
                        path: norm_dir.clone(),
                        source: LocationSource::ExplicitOverride,
                    }];
                    self.sync_detected_path_inputs();
                    return self.load_first_valid_character_in_dir(
                        &norm_dir,
                        resolved.preferred_character_id.as_deref(),
                    );
                }
                Err(err) => {
                    let msg = err.to_string();
                    self.detected_config_dirs.clear();
                    self.active_config_dir = None;
                    self.characters.clear();
                    self.sync_detected_path_inputs();
                    self.clear_dat_snapshot("指定配置目录无效".to_string(), Some(msg.clone()));
                    return Err(msg);
                }
            }
        }

        // 2. Config directory left empty, but user specified a game installation directory
        if let Some(raw_game) = explicit_game.as_deref() {
            if !raw_game.exists() {
                let msg = format!("指定的游戏安装目录不存在：{}", raw_game.display());
                self.detected_config_dirs.clear();
                self.active_config_dir = None;
                self.characters.clear();
                self.sync_detected_path_inputs();
                self.clear_dat_snapshot("游戏安装目录不存在".to_string(), Some(msg.clone()));
                return Err(msg);
            }
            if !raw_game.is_dir() {
                let msg = format!("指定的游戏安装目录不是文件夹：{}", raw_game.display());
                self.detected_config_dirs.clear();
                self.active_config_dir = None;
                self.characters.clear();
                self.sync_detected_path_inputs();
                self.clear_dat_snapshot("游戏安装目录无效".to_string(), Some(msg.clone()));
                return Err(msg);
            }

            let mut found = locator.locate_config_dirs_with_game_dir(None, Some(raw_game));
            for cfg in config_dirs_from_game_dir(raw_game) {
                if !found.iter().any(|lp| lp.path == cfg) {
                    found.insert(
                        0,
                        LocatedPath {
                            path: cfg,
                            source: LocationSource::ExplicitOverride,
                        },
                    );
                }
            }
            self.detected_config_dirs = found;
            self.sync_detected_path_inputs();
            let Some(best_dir) = self.detected_config_dirs.first().map(|lp| lp.path.clone()) else {
                let msg = format!(
                    "在游戏安装目录 {} 下未找到角色配置目录（如 game/My Games/FINAL FANTASY XIV - A Realm Reborn），请直接填写角色配置目录",
                    raw_game.display()
                );
                self.active_config_dir = None;
                self.characters.clear();
                self.clear_dat_snapshot("未检测到角色配置目录".to_string(), Some(msg.clone()));
                return Err(msg);
            };
            return self.load_first_valid_character_in_dir(&best_dir, None);
        }

        // 3. Pure auto-detection (OS standard dirs + game installs + running ffxiv_dx11.exe process path)
        self.detected_config_dirs = locator.locate_config_dirs_with_game_dir(None, None);
        if let Some(ref proc_path) = self.running_game_process_path {
            if let Some(cfg_dir) = config_dir_from_process_path(proc_path)
                && !self.detected_config_dirs.iter().any(|d| d.path == cfg_dir)
            {
                let insert_idx = if self.detected_config_dirs.is_empty() {
                    0
                } else {
                    self.detected_config_dirs.len()
                };
                self.detected_config_dirs.insert(
                    insert_idx,
                    LocatedPath {
                        path: cfg_dir,
                        source: LocationSource::RunningProcess,
                    },
                );
            }
            if let Some(game_dir) = game_dir_from_process_path(proc_path)
                && !self.detected_game_dirs.iter().any(|d| d.path == game_dir)
            {
                self.detected_game_dirs.push(LocatedPath {
                    path: game_dir,
                    source: LocationSource::RunningProcess,
                });
            }
        }
        self.sync_detected_path_inputs();

        let Some(best_dir) = self.detected_config_dirs.first().map(|lp| lp.path.clone()) else {
            self.active_config_dir = None;
            self.characters.clear();
            self.clear_dat_snapshot("未检测到角色配置目录".to_string(), None);
            return Err("未自动检测到 FF14 角色配置目录（请在下方手动指定）".to_string());
        };

        self.load_first_valid_character_in_dir(&best_dir, None)
    }

    pub fn load_dat_snapshot(&mut self, dir: &Path, char_id: &str) -> Result<(), String> {
        let snap = FfxivProfileSnapshot::load(dir, char_id).map_err(|e| e.to_string())?;
        self.active_character_id = Some(char_id.to_string());
        self.config.selected_character_id = Some(char_id.to_string());
        self.dat_snapshot = Some(snap);
        self.dat_load_error = None;
        self.dat_snapshot_rev = self.dat_snapshot_rev.wrapping_add(1);
        self.last_synced_gearset_edge = None;
        let gearset_sync = self.sync_from_gearset_if_changed(self.live.is_crafting);
        self.sync_gearset_main_hand_state();
        if gearset_sync.job_changed {
            if !self.is_manual_stats_override() {
                self.sync_stats_inputs_from_profile();
            }
            let eff = self.effective_profile();
            self.live.cp.max = u32::from(eff.cp);
            if !self.live.is_crafting {
                self.live.cp.current = u32::from(eff.cp);
            }
        }
        if gearset_sync.any_changed() {
            self.solver_rev = self.solver_rev.wrapping_add(1);
            self.persist_config();
        }
        self.rebuild_dat_diagnostics();
        self.refresh_recommendation_keybinds();
        self.push_worker_config();
        self.sync_live_overlay_if_enabled();
        self.sync_local_api_health_and_bindings();
        Ok(())
    }

    pub fn rebuild_dat_diagnostics(&mut self) {
        let Some(ref snap) = self.dat_snapshot else {
            self.dat_diagnostics.clear();
            self.dat_mapped_skill_count = 0;
            self.dat_available_actions_mask = 0;
            return;
        };
        let (display_w, display_h) = self.effective_overlay_viewport_size();
        let frame_size = (display_w.max(640), display_h.max(480));
        let job = self.config.selected_job;
        let table = SkillDispatchTable::build_with_scale(
            job,
            snap,
            frame_size,
            self.config.roi_calibration,
            self.live.buffer_to_game_scale,
        );
        let mut mapped_count = 0usize;
        let mut actions_mask = 0u64;
        for &act in ExpertAction::ALL {
            if table.get(act).is_available() {
                mapped_count += 1;
                actions_mask |= 1u64 << act.bit_index();
            }
        }
        self.dat_mapped_skill_count = mapped_count;
        self.dat_available_actions_mask = actions_mask;

        let char_short = self
            .active_character_id
            .as_deref()
            .map(|id| {
                let idx = self
                    .characters
                    .iter()
                    .position(|c| c.id == id)
                    .map(|i| i + 1)
                    .unwrap_or(1);
                format!("角色 {idx} ({})", short_char_tail(id))
            })
            .unwrap_or_else(|| "角色档案".to_string());
        self.dat_status_summary = format!(
            "已加载 {char_short} · {} 已映射 {mapped_count} 技能 · {}×{}",
            job.full_name_cn(),
            display_w,
            display_h
        );

        let mut rows = Vec::new();
        for act in [
            ExpertAction::MuscleMemory,
            ExpertAction::Veneration,
            ExpertAction::Innovation,
            ExpertAction::Manipulation,
            ExpertAction::ImmaculateMend,
            ExpertAction::PreparatoryTouch,
            ExpertAction::PrudentTouch,
            ExpertAction::ByregotsBlessing,
        ] {
            let (hb, kb, st) = match table.get(act) {
                ActionDispatch::Keybind {
                    shortcut,
                    bar,
                    slot,
                    ..
                } => (
                    format!("栏{}-{}", bar + 1, slot + 1),
                    shortcut.to_string(),
                    "已绑定".to_string(),
                ),
                ActionDispatch::HotbarClick { bar, slot, .. } => (
                    format!("栏{}-{}", bar + 1, slot + 1),
                    "无键位".to_string(),
                    "仅热键栏".to_string(),
                ),
                ActionDispatch::Missing => ("—".to_string(), "—".to_string(), "未放置".to_string()),
            };
            rows.push(DatDiagnosticRow {
                action_cn: act.name_cn().to_string(),
                hotbar: hb,
                keybind: kb,
                status: st,
            });
        }
        self.dat_diagnostics = rows;
    }

    pub fn load_local_models_catalog(&mut self) {
        let Ok(mgr) = self.build_model_manager() else {
            return;
        };
        // 1. Discover installed managed models (`models_dir/<id>/*.bin`) + dev repo artifacts + saved local import path
        let installed_disk = mgr.discover_installed_models();
        for inst in &installed_disk {
            self.local_model_paths
                .insert(inst.id.clone(), inst.path.clone());
            self.installed_models_meta
                .insert(inst.id.clone(), ActiveModelInfo::from_installed(inst));
        }

        let discovered_dev = mgr.discover_local_dev_models();
        for inst in &discovered_dev {
            self.local_model_paths
                .entry(inst.id.clone())
                .or_insert_with(|| inst.path.clone());
            self.installed_models_meta
                .entry(inst.id.clone())
                .or_insert_with(|| ActiveModelInfo::from_installed(inst));
        }

        if let Some(ref saved_path) = self.config.active_model_path.clone()
            && saved_path.is_file()
        {
            match mgr.import_local_file(saved_path) {
                Ok(inst) if inst.abi_version <= APP_MAX_ABI => {
                    let target_id = self
                        .config
                        .active_model_id
                        .clone()
                        .unwrap_or_else(|| inst.id.clone());
                    self.local_model_paths
                        .entry(target_id.clone())
                        .or_insert_with(|| inst.path.clone());
                    let mut info = ActiveModelInfo::from_installed(&inst);
                    info.id = target_id.clone();
                    self.installed_models_meta.entry(target_id).or_insert(info);
                }
                _ => {}
            }
        }

        // 2. Load manifest from dev repo / models_dir OR cached remote manifest (`manifest-cache.json`)
        let manifest_opt = mgr
            .load_local_dev_manifest()
            .or_else(|| mgr.load_cached_manifest());

        if let Some(manifest) = manifest_opt {
            for entry in &manifest.models {
                if let Some(local_path) = mgr.resolve_local_file_for_entry(entry) {
                    self.local_model_paths.insert(entry.id.clone(), local_path);
                }
            }

            let target_id = self
                .config
                .active_model_id
                .clone()
                .unwrap_or_else(|| manifest.default_model_id.clone());

            // Try matching saved/default model in manifest with local file first, then any compatible
            // manifest model that is installed locally, then any installed/local model on disk.
            let mut activated = false;
            if let Some(entry) = manifest
                .find_model(&target_id)
                .filter(|m| m.compatibility().is_compatible())
                && let Some(local_path) = self.local_model_paths.get(&entry.id).cloned()
                && let Ok(inst) = mgr.import_local_file(&local_path)
                && self.model_store.hot_swap_installed(&inst).is_ok()
            {
                self.active_model = ActiveModelInfo::from_entry(entry, Some(local_path), true);
                self.model_rev = self.model_rev.wrapping_add(1);
                activated = true;
            }

            if !activated
                && let Some(saved_id) = self.config.active_model_id.as_deref()
                && let Some(local_path) = self.local_model_paths.get(saved_id).cloned()
                && let Ok(mut inst) = mgr.import_local_file(&local_path)
                && inst.abi_version <= APP_MAX_ABI
                && self.model_store.hot_swap_installed(&inst).is_ok()
            {
                inst.id = saved_id.to_string();
                let info = self
                    .installed_models_meta
                    .get(saved_id)
                    .cloned()
                    .unwrap_or_else(|| ActiveModelInfo::from_installed(&inst));
                self.active_model = info;
                self.model_rev = self.model_rev.wrapping_add(1);
                activated = true;
            }

            if !activated {
                for entry in manifest.compatible_models_by_version_desc() {
                    if let Some(local_path) = self.local_model_paths.get(&entry.id).cloned()
                        && let Ok(inst) = mgr.import_local_file(&local_path)
                        && self.model_store.hot_swap_installed(&inst).is_ok()
                    {
                        self.active_model =
                            ActiveModelInfo::from_entry(entry, Some(local_path), true);
                        self.model_rev = self.model_rev.wrapping_add(1);
                        activated = true;
                        break;
                    }
                }
            }

            if !activated
                && let Some(first_inst) = installed_disk
                    .iter()
                    .chain(discovered_dev.iter())
                    .find(|m| m.abi_version <= APP_MAX_ABI)
                && self.model_store.hot_swap_installed(first_inst).is_ok()
            {
                self.active_model = ActiveModelInfo::from_installed(first_inst);
                self.model_rev = self.model_rev.wrapping_add(1);
                activated = true;
            }

            if !activated {
                self.active_model = ActiveModelInfo::unloaded_heuristic();
            }
            self.model_manifest = Some(manifest);
        } else {
            // No manifest on disk yet: restore persisted active_model_id/path or first installed model
            let preferred = self
                .config
                .active_model_id
                .as_deref()
                .and_then(|id| self.local_model_paths.get(id).cloned())
                .or_else(|| {
                    self.config
                        .active_model_path
                        .clone()
                        .filter(|p| p.is_file())
                });
            let mut activated = false;
            if let Some(p) = preferred
                && let Ok(mut inst) = mgr.import_local_file(&p)
                && inst.abi_version <= APP_MAX_ABI
                && self.model_store.hot_swap_installed(&inst).is_ok()
            {
                if let Some(ref saved_id) = self.config.active_model_id {
                    inst.id = saved_id.clone();
                }
                self.active_model = self
                    .installed_models_meta
                    .get(&inst.id)
                    .cloned()
                    .unwrap_or_else(|| ActiveModelInfo::from_installed(&inst));
                self.model_rev = self.model_rev.wrapping_add(1);
                activated = true;
            }
            if !activated
                && let Some(first) = installed_disk
                    .iter()
                    .chain(discovered_dev.iter())
                    .find(|m| m.abi_version <= APP_MAX_ABI)
                && self.model_store.hot_swap_installed(first).is_ok()
            {
                self.active_model = ActiveModelInfo::from_installed(first);
                self.model_rev = self.model_rev.wrapping_add(1);
            }
        }

        self.live.engine_badge = active_engine_badge(&self.model_store);
    }

    /// Effective FF14 viewport/frame size used for HUD placement, Settings Virtual HUD Canvas,
    /// and profile status summary.
    ///
    /// Priority:
    /// 1. Live captured FF14 window frame size when connected;
    /// 2. `FFXIV.cfg` `FullScreenWidth × FullScreenHeight` when `ScreenMode != 0` (borderless/fullscreen);
    /// 3. `FFXIV.cfg` `ScreenWidth × ScreenHeight`;
    /// 4. Fallback `(1920, 1080)`.
    pub fn effective_overlay_viewport_size(&self) -> (u32, u32) {
        compute_overlay_viewport_size(self.live.frame_size, self.dat_snapshot.as_ref())
    }

    pub fn build_overlay_hud_snapshot(&self) -> ExpertHudSnapshot {
        let overlay_cfg = self.build_worker_overlay_config();
        let ctx = LiveOverlayBuildContext {
            live: &self.live,
            live_points: &self.live_points,
            dat_snapshot: self.dat_snapshot.as_ref(),
            selected_job: self.config.selected_job,
            speed_mode: self.config.speed_mode(),
            roi_calibration: self.config.roi_calibration,
            experimental_cosmic_mission_mode: self.config.experimental_cosmic_mission_mode,
            sim_mode: self.sim_mode,
            overlay_cfg: &overlay_cfg,
            last_resolved_hud_dock_side: self.get_last_resolved_hud_dock_side(),
        };
        build_overlay_hud_snapshot_shared(&ctx)
    }

    /// `FFXIV.cfg` `ScreenMode` mapping (note: NOT ordered like the in-game radio buttons):
    /// - `0` = 普通窗口模式 (Windowed)
    /// - `1` = 全屏模式（独占全屏 / Exclusive Fullscreen）
    /// - `2` = 窗口全屏模式（无边框 / Borderless Windowed）
    ///
    /// Returns `true` when the loaded `FFXIV.cfg` specifies Exclusive Fullscreen (`ScreenMode=1`),
    /// reading `cfg.get("ScreenMode")` first and falling back to `cfg.screen_mode`.
    pub fn is_ffxiv_exclusive_fullscreen(&self) -> bool {
        self.dat_snapshot.as_ref().is_some_and(|snap| {
            snap.cfg
                .get("ScreenMode")
                .and_then(|v| v.trim().parse::<u32>().ok())
                .unwrap_or(snap.cfg.screen_mode)
                == 1
        })
    }

    /// Returns `true` when the loaded character's `COMMON.DAT` specifies Gamepad mode (`PadMode == 1`).
    pub fn is_ffxiv_gamepad_mode(&self) -> bool {
        self.dat_snapshot
            .as_ref()
            .is_some_and(|snap| snap.is_gamepad_mode())
    }

    pub fn build_live_overlay_scene(&self) -> OverlayScene {
        let overlay_cfg = self.build_worker_overlay_config();
        let ctx = LiveOverlayBuildContext {
            live: &self.live,
            live_points: &self.live_points,
            dat_snapshot: self.dat_snapshot.as_ref(),
            selected_job: self.config.selected_job,
            speed_mode: self.config.speed_mode(),
            roi_calibration: self.config.roi_calibration,
            experimental_cosmic_mission_mode: self.config.experimental_cosmic_mission_mode,
            sim_mode: self.sim_mode,
            overlay_cfg: &overlay_cfg,
            last_resolved_hud_dock_side: self.get_last_resolved_hud_dock_side(),
        };
        let (scene, resolved_side) = build_live_overlay_scene_shared(&ctx);
        if let Some(side) = resolved_side {
            self.set_last_resolved_hud_dock_side(Some(side));
        }
        scene
    }

    pub fn sync_live_overlay_if_enabled(&self) {
        if !self.effective_overlay_active() {
            return;
        }
        if let Some(sz) = self.live.frame_size {
            self.overlay_backend.set_frame_size_hint(Some(sz));
        }
        self.overlay_backend
            .update_scene(self.build_live_overlay_scene());
    }

    fn start_local_api(&mut self) {
        if self.is_update_apply_or_relaunch_locked() {
            return;
        }
        match LocalApiServer::start(self.config.local_api_port) {
            Ok(server) => {
                let addr = server.bound_addr();
                self.local_api_server = Some(Arc::new(server));
                self.config.local_api_enabled = true;
                self.local_api_status = format!("运行中：http://{addr}/v1/health（仅回环只读）");
                self.sync_local_api_health_and_bindings();
                self.push_worker_config();
            }
            Err(e) => {
                self.local_api_server = None;
                self.config.local_api_enabled = false;
                self.local_api_status = format!("启动失败: {e}");
            }
        }
    }

    pub fn sync_local_api_health_and_bindings(&self) {
        let Some(ref api) = self.local_api_server else {
            return;
        };
        let loaded_meta = self.model_store.current().map(|m| {
            let arch = &self.active_model;
            RlModelMetadata {
                path: m.path.clone(),
                file_name: m
                    .path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("model.icxv")
                    .to_string(),
                format_version: m.abi_version,
                feature_dim: arch.feature_dim,
                num_actions: arch.action_dim,
                num_value_heads: arch.value_heads,
                hidden_dim: arch.hidden_dim,
                num_res_blocks: arch.num_res_blocks,
                num_params: arch.param_count,
                file_size_bytes: arch.size_bytes,
                modified_unix_ms: None,
            }
        });
        let engine = ExpertSolverEngine::default_for_weights(self.model_store.current().is_some());
        let model_info = local_api_bridge::build_model_info(engine, loaded_meta.as_ref());
        api.update_health(self.live.monitoring, model_info);

        let frame_size = self.live.frame_size.unwrap_or((1920, 1080));
        let bindings = local_api_bridge::build_bindings_snapshot_with_scale(
            self.config.selected_job,
            self.dat_snapshot.as_ref(),
            frame_size,
            self.config.roi_calibration,
            self.live.buffer_to_game_scale,
        );
        api.update_bindings(bindings);
    }

    pub fn update(&mut self, msg: Message) {
        match msg {
            Message::Navigate(page) => {
                self.page = page;
                if page == NavPage::Live {
                    self.chart_mode = ChartSourceMode::Live;
                    self.selected_replay_id = None;
                    self.selected_replay_summary = None;
                    self.selected_replay_record = None;
                    self.hovered_replay_step = None;
                    self.confirm_delete_replay_at = None;
                } else if page == NavPage::Settings {
                    self.refresh_history_cache();
                }
            }
            Message::NavigateToSettingsTab(tab) => {
                self.page = NavPage::Settings;
                self.settings_tab = tab;
                self.refresh_history_cache();
            }
            Message::SelectSettingsTab(tab) => {
                self.settings_tab = tab;
                if tab == SettingsTab::Advanced {
                    self.refresh_history_cache();
                }
            }
            Message::NavigateToFfxivPathsSettings => {
                self.page = NavPage::Settings;
                self.settings_tab = SettingsTab::Game;
                self.scroll_to_ffxiv_paths = true;
                self.refresh_history_cache();
            }
            Message::SelectLiveSession => {
                self.page = NavPage::Live;
                self.chart_mode = ChartSourceMode::Live;
                self.selected_replay_id = None;
                self.selected_replay_summary = None;
                self.selected_replay_record = None;
                self.hovered_replay_step = None;
                self.confirm_delete_replay_at = None;
            }
            Message::ToggleThemeQuick => {
                self.config.theme_mode = if self.is_dark_effective() {
                    ThemeMode::Light
                } else {
                    ThemeMode::Dark
                };
                self.persist_config();
            }
            Message::ToggleMonitoring => {
                if self.live.monitoring {
                    self.stop_monitoring();
                } else {
                    self.start_monitoring();
                }
            }
            Message::ToggleOverlay => {
                self.overlay_enabled = !self.overlay_enabled;
                self.config.overlay_enabled = self.overlay_enabled;
                self.overlay_backend.clear_target_foreground_hint();
                self.overlay_backend
                    .set_enabled(self.config.overlay_enabled);
                self.overlay_backend.set_paused(!self.live.monitoring);
                self.push_worker_config();
                if self.effective_overlay_active() {
                    self.sync_live_overlay_if_enabled();
                }
                self.persist_config();
            }
            Message::SetOverlayPreset(preset) => {
                self.config.overlay_preset = preset;
                self.config.overlay_layers = crate::config::OverlayLayerFlags::from_preset(preset);
                self.overlay_backend
                    .set_layer_mask(self.config.overlay_layers.to_mask());
                self.push_worker_config();
                self.sync_live_overlay_if_enabled();
                self.persist_config();
            }
            Message::ToggleOverlayLayer { layer, enabled } => {
                match layer {
                    "craft_hud" => self.config.overlay_layers.craft_hud = enabled,
                    "hotbar_highlight" => self.config.overlay_layers.hotbar_highlight = enabled,
                    "key_readings" => self.config.overlay_layers.key_readings = enabled,
                    "addon_layout" => self.config.overlay_layers.addon_layout = enabled,
                    "vision_roi" => self.config.overlay_layers.vision_roi = enabled,
                    "custom_rect" => self.config.overlay_layers.custom_rect = enabled,
                    _ => {}
                }
                self.config.overlay_preset = if self.config.overlay_layers.addon_layout
                    || self.config.overlay_layers.vision_roi
                    || self.config.overlay_layers.custom_rect
                {
                    OverlayPresetMode::Debug
                } else {
                    OverlayPresetMode::Clean
                };
                self.overlay_backend
                    .set_layer_mask(self.config.overlay_layers.to_mask());
                self.push_worker_config();
                self.sync_live_overlay_if_enabled();
                self.persist_config();
            }
            Message::SetOverlayOpacity(v) => {
                self.config.overlay_opacity = v.clamp(0.25, 1.0);
                self.overlay_backend
                    .set_opacity(self.config.overlay_opacity);
                self.push_worker_config();
                self.sync_live_overlay_if_enabled();
                self.mark_config_dirty();
            }
            Message::SetOverlayAnchor(anchor) => {
                self.config.overlay_anchor = anchor;
                self.push_worker_config();
                self.sync_live_overlay_if_enabled();
                self.persist_config();
            }
            Message::SetOverlayHideWhenIdle(hide) => {
                self.config.overlay_hide_when_idle = hide;
                self.push_worker_config();
                self.sync_live_overlay_if_enabled();
                self.persist_config();
            }
            Message::SetOverlayCompactMode(compact) => {
                self.config.overlay_compact_mode = compact;
                self.push_worker_config();
                self.sync_live_overlay_if_enabled();
                self.persist_config();
            }
            Message::SetOverlayShowSparkline(show) => {
                self.config.overlay_show_sparkline = show;
                self.push_worker_config();
                self.sync_live_overlay_if_enabled();
                self.persist_config();
            }
            Message::SetOverlayShowSecondaryHighlight(show) => {
                self.config.overlay_show_secondary_highlight = show;
                self.push_worker_config();
                self.sync_live_overlay_if_enabled();
                self.persist_config();
            }
            Message::SetHudMode(mode) => {
                self.config.hud_mode = mode;
                if mode != HudMode::Hidden {
                    self.config.overlay_layers.craft_hud = true;
                }
                self.set_last_resolved_hud_dock_side(None);
                self.overlay_backend
                    .set_layer_mask(self.config.overlay_layers.to_mask());
                self.push_worker_config();
                self.sync_live_overlay_if_enabled();
                self.persist_config();
            }
            Message::SetHudDockSide(side) => {
                self.config.hud_dock_side = side;
                self.set_last_resolved_hud_dock_side(None);
                self.push_worker_config();
                self.sync_live_overlay_if_enabled();
                self.persist_config();
            }
            Message::SetHudFreeAnchor([ax, ay]) => {
                let next = [
                    if ax.is_finite() {
                        ax.clamp(0.0, 1.0)
                    } else {
                        0.5
                    },
                    if ay.is_finite() {
                        ay.clamp(0.0, 1.0)
                    } else {
                        0.14
                    },
                ];
                if (self.config.hud_free_anchor[0] - next[0]).abs() > 1e-4
                    || (self.config.hud_free_anchor[1] - next[1]).abs() > 1e-4
                {
                    self.config.hud_free_anchor = next;
                    self.push_worker_config();
                    self.sync_live_overlay_if_enabled();
                    self.mark_config_dirty();
                }
            }
            Message::ResetHudFreeAnchor => {
                self.config.hud_free_anchor = default_hud_free_anchor();
                self.push_worker_config();
                self.sync_live_overlay_if_enabled();
                self.persist_config();
            }
            Message::AdjustOverlayMargin { dx, dy } => {
                self.config.overlay_margin_x =
                    (self.config.overlay_margin_x + dx).clamp(0.0, 240.0);
                self.config.overlay_margin_y =
                    (self.config.overlay_margin_y + dy).clamp(0.0, 240.0);
                self.push_worker_config();
                self.sync_live_overlay_if_enabled();
                self.persist_config();
            }
            Message::RetryOverlay => {
                self.overlay_enabled = true;
                self.config.overlay_enabled = true;
                self.overlay_backend.clear_target_foreground_hint();
                self.overlay_backend.set_paused(!self.live.monitoring);
                self.overlay_backend.set_enabled(true);
                self.overlay_backend.request_surface_recreate();
                self.push_worker_config();
                if self.effective_overlay_active() {
                    self.sync_live_overlay_if_enabled();
                }
                self.persist_config();
            }
            Message::SetCaptureBackendPreference(pref) => {
                if self.config.capture_backend_preference != pref {
                    self.config.capture_backend_preference = pref;
                    if !self.live.window_connected {
                        self.live.capture_backend_label = pref.display_label().to_string();
                    }
                    self.live.last_error = None;
                    self.persist_config();
                    self.push_worker_config();
                }
            }
            Message::AdjustRoiOffset { dx, dy } => {
                self.config.roi_calibration.dx += dx;
                self.config.roi_calibration.dy += dy;
                self.rebuild_dat_diagnostics();
                self.push_worker_config();
                self.sync_live_overlay_if_enabled();
                self.persist_config();
            }
            Message::ResetRoiOffset => {
                self.config.roi_calibration = CalibrationOffset::default();
                self.rebuild_dat_diagnostics();
                self.push_worker_config();
                self.sync_live_overlay_if_enabled();
                self.persist_config();
            }
            Message::SetSpeedAuto(is_auto) => {
                self.config.speed_auto = is_auto;
                self.push_worker_config();
                self.persist_config();
                if self.sim_mode {
                    self.sim_sync_config_and_resolve();
                }
            }
            Message::SetSpeedManualU(u) => {
                self.config.speed_auto = false;
                self.config.speed_manual_u = u.clamp(0.0, 1.0);
                self.push_worker_config();
                self.mark_config_dirty();
                if self.sim_mode {
                    self.sim_sync_config_and_resolve();
                }
            }
            Message::SetCollectibleGoalMode(mode) => {
                if self.config.collectible_goal_mode != mode {
                    self.config.collectible_goal_mode = mode;
                    self.solver_rev = self.solver_rev.wrapping_add(1);
                    self.push_worker_config();
                    self.persist_config();
                    if self.sim_mode {
                        self.sim_sync_config_and_resolve();
                    }
                }
            }
            Message::SelectJob(job) => {
                if self.config.selected_job != job {
                    self.config.selected_job = job;
                    self.stats_validation_error = None;
                    if self.stats_editing {
                        let prev_ov = self.config.manual_stats_overrides.get(&job).cloned();
                        let prev_mult = self.config.good_multiplier_override(job);
                        let prev_prof = self.config.active_profile();
                        self.stats_edit_snapshot =
                            Some((job, prev_ov, prev_mult, prev_prof.splendorous_good_bonus));
                    } else {
                        self.stats_edit_snapshot = None;
                    }
                    if self.sim_mode && self.sim_gearset_preset != SimGearsetPreset::None {
                        self.apply_sim_gearset_preset(self.sim_gearset_preset);
                    }
                    self.sync_gearset_main_hand_state();
                    self.sync_stats_inputs_from_profile();
                    let eff = self.effective_profile();
                    if !self.live.is_crafting {
                        self.live.cp.max = u32::from(eff.cp);
                        self.live.cp.current = u32::from(eff.cp);
                    } else {
                        self.live.cp.max = u32::from(eff.cp);
                    }
                    self.live.splendorous_auto_detected = self.is_splendorous_auto_detected();
                    self.rebuild_dat_diagnostics();
                    self.refresh_recommendation_keybinds();
                    self.solver_rev = self.solver_rev.wrapping_add(1);
                    self.push_worker_config();
                    self.sync_live_overlay_if_enabled();
                    self.sync_local_api_health_and_bindings();
                    self.persist_config();
                    if self.sim_mode {
                        self.sim_sync_config_and_resolve();
                    }
                }
            }
            Message::EnterManualStatsOverride => {
                let job = self.config.selected_job;
                if !self.stats_editing {
                    let prev_ov = self.config.manual_stats_overrides.get(&job).cloned();
                    let prev_mult = self.config.good_multiplier_override(job);
                    let prev_prof = self.config.active_profile();
                    self.stats_edit_snapshot =
                        Some((job, prev_ov, prev_mult, prev_prof.splendorous_good_bonus));
                }
                let _ = self.ensure_manual_override_mut();
                self.stats_editing = true;
                self.stats_validation_error = None;
                self.sync_stats_inputs_from_profile();
                self.solver_rev = self.solver_rev.wrapping_add(1);
                self.push_worker_config();
                if self.sim_mode {
                    self.sim_sync_config_and_resolve();
                }
            }
            Message::ApplyManualStatsEdit => {
                let lv = self.stats_level_input.trim().parse::<u8>().ok();
                let craft = self.stats_craft_input.trim().parse::<u16>().ok();
                let ctrl = self.stats_control_input.trim().parse::<u16>().ok();
                let cp = self.stats_cp_input.trim().parse::<u16>().ok();
                match (lv, craft, ctrl, cp) {
                    (Some(l), Some(cr), Some(co), Some(c))
                        if (1..=100).contains(&l)
                            && (100..=12000).contains(&cr)
                            && (100..=12000).contains(&co)
                            && (100..=2000).contains(&c) =>
                    {
                        let ov = self.ensure_manual_override_mut();
                        ov.level = l;
                        ov.craftsmanship = cr;
                        ov.control = co;
                        ov.cp = c;
                        self.live.cp.max = u32::from(c);
                        self.stats_editing = false;
                        self.stats_edit_snapshot = None;
                        self.stats_validation_error = None;
                        self.solver_rev = self.solver_rev.wrapping_add(1);
                        self.push_worker_config();
                        self.persist_config();
                        if self.sim_mode {
                            self.sim_sync_config_and_resolve();
                        }
                    }
                    _ => {
                        self.stats_validation_error = Some(
                            "请输入合理数值：等级 1~100，作业/加工 100~12000，CP 100~2000"
                                .to_string(),
                        );
                    }
                }
            }
            Message::CancelManualStatsEdit => {
                self.stats_editing = false;
                self.stats_validation_error = None;
                if let Some((snap_job, prev_ov, prev_mult, prev_splend)) =
                    self.stats_edit_snapshot.take()
                    && snap_job == self.config.selected_job
                {
                    if let Some(ov) = prev_ov {
                        self.config.manual_stats_overrides.insert(snap_job, ov);
                    } else {
                        self.config.manual_stats_overrides.remove(&snap_job);
                    }
                    self.config
                        .set_good_multiplier_override(snap_job, prev_mult);
                    let prof = self.config.active_profile_mut();
                    prof.splendorous_good_bonus = prev_splend;
                    let eff = self.effective_profile();
                    if !self.live.is_crafting {
                        self.live.cp.max = u32::from(eff.cp);
                        self.live.cp.current = u32::from(eff.cp);
                    } else {
                        self.live.cp.max = u32::from(eff.cp);
                    }
                    self.solver_rev = self.solver_rev.wrapping_add(1);
                    self.push_worker_config();
                    if self.sim_mode {
                        self.sim_sync_config_and_resolve();
                    }
                }
                self.sync_stats_inputs_from_profile();
            }
            Message::ResetManualStatsOverride => {
                let job = self.config.selected_job;
                self.config.manual_stats_overrides.remove(&job);
                self.config
                    .set_good_multiplier_override(job, GoodMultiplierOverride::Auto);
                self.stats_editing = false;
                self.stats_edit_snapshot = None;
                self.stats_validation_error = None;
                self.sync_gearset_main_hand_state();
                self.sync_stats_inputs_from_profile();
                let eff = self.effective_profile();
                if !self.live.is_crafting {
                    self.live.cp.max = u32::from(eff.cp);
                    self.live.cp.current = u32::from(eff.cp);
                } else {
                    self.live.cp.max = u32::from(eff.cp);
                }
                self.solver_rev = self.solver_rev.wrapping_add(1);
                self.push_worker_config();
                self.persist_config();
                if self.sim_mode {
                    self.sim_sync_config_and_resolve();
                }
            }
            Message::UpdateStatLevel(s) => {
                self.stats_level_input = s.clone();
                if let Ok(v) = s.trim().parse::<u8>()
                    && (1..=100).contains(&v)
                {
                    self.stats_validation_error = None;
                    self.ensure_manual_override_mut().level = v;
                    self.solver_rev = self.solver_rev.wrapping_add(1);
                    self.push_worker_config();
                    if self.sim_mode {
                        self.sim_sync_config_and_resolve();
                    }
                } else {
                    self.stats_validation_error = Some("等级需在 1~100 之间".to_string());
                }
            }
            Message::UpdateStatCraftsmanship(s) => {
                self.stats_craft_input = s.clone();
                if let Ok(v) = s.trim().parse::<u16>()
                    && (100..=12000).contains(&v)
                {
                    self.stats_validation_error = None;
                    self.ensure_manual_override_mut().craftsmanship = v;
                    self.solver_rev = self.solver_rev.wrapping_add(1);
                    self.push_worker_config();
                    if self.sim_mode {
                        self.sim_sync_config_and_resolve();
                    }
                } else {
                    self.stats_validation_error = Some("作业精度需在 100~12000 之间".to_string());
                }
            }
            Message::UpdateStatControl(s) => {
                self.stats_control_input = s.clone();
                if let Ok(v) = s.trim().parse::<u16>()
                    && (100..=12000).contains(&v)
                {
                    self.stats_validation_error = None;
                    self.ensure_manual_override_mut().control = v;
                    self.solver_rev = self.solver_rev.wrapping_add(1);
                    self.push_worker_config();
                    if self.sim_mode {
                        self.sim_sync_config_and_resolve();
                    }
                } else {
                    self.stats_validation_error = Some("加工精度需在 100~12000 之间".to_string());
                }
            }
            Message::UpdateStatMaxCp(s) => {
                self.stats_cp_input = s.clone();
                if let Ok(v) = s.trim().parse::<u16>()
                    && (100..=2000).contains(&v)
                {
                    self.stats_validation_error = None;
                    self.ensure_manual_override_mut().cp = v;
                    self.live.cp.max = u32::from(v);
                    self.solver_rev = self.solver_rev.wrapping_add(1);
                    self.push_worker_config();
                    if self.sim_mode {
                        self.sim_sync_config_and_resolve();
                    }
                } else {
                    self.stats_validation_error = Some("制作力 CP 需在 100~2000 之间".to_string());
                }
            }
            Message::ToggleSpecialist(v) => {
                let p = self.config.active_profile_mut();
                p.set_specialist(v);
                self.solver_rev = self.solver_rev.wrapping_add(1);
                self.push_worker_config();
                self.persist_config();
                if self.sim_mode {
                    self.sim_sync_config_and_resolve();
                }
            }
            Message::SetCosmicDutyLimitEnabled(enabled) => {
                if self.config.cosmic_duty_limit_enabled != enabled {
                    self.config.cosmic_duty_limit_enabled = enabled;
                    let _ = self.live.cosmic_duty_state.sync_limit_config(
                        self.config.cosmic_duty_limit_enabled,
                        self.config.cosmic_duty_per_craft_limit,
                    );
                    self.solver_rev = self.solver_rev.wrapping_add(1);
                    self.push_worker_config();
                    self.persist_config();
                    if self.sim_mode {
                        self.sim_sync_config_and_resolve();
                    }
                    self.sync_live_overlay_if_enabled();
                }
            }
            Message::SetCosmicDutyPerCraftLimit(limit) => {
                let clamped = limit.min(COSMIC_DUTY_LIMIT_MAX);
                if self.config.cosmic_duty_per_craft_limit != clamped {
                    self.config.cosmic_duty_per_craft_limit = clamped;
                    let _ = self.live.cosmic_duty_state.sync_limit_config(
                        self.config.cosmic_duty_limit_enabled,
                        self.config.cosmic_duty_per_craft_limit,
                    );
                    self.solver_rev = self.solver_rev.wrapping_add(1);
                    self.push_worker_config();
                    self.persist_config();
                    if self.sim_mode {
                        self.sim_sync_config_and_resolve();
                    }
                    self.sync_live_overlay_if_enabled();
                }
            }
            Message::SetExperimentalCosmicMissionMode(enabled) => {
                if self.config.experimental_cosmic_mission_mode != enabled {
                    self.config.experimental_cosmic_mission_mode = enabled;
                    if !enabled {
                        self.live.cosmic_mission = CosmicMissionUiSnapshot::default();
                        self.live.cosmic_windows_debug = None;
                    }
                    self.solver_rev = self.solver_rev.wrapping_add(1);
                    self.push_worker_config();
                    self.persist_config();
                    if self.sim_mode {
                        self.sim_sync_config_and_resolve();
                    }
                    self.sync_live_overlay_if_enabled();
                }
            }
            Message::FinishCosmicMission => {
                self.cosmic_mission_finish_seq = self.cosmic_mission_finish_seq.wrapping_add(1);
                if matches!(
                    self.live.cosmic_mission.state,
                    craft_session::CosmicMissionState::ArmedFromMissionBoard { .. }
                        | craft_session::CosmicMissionState::Completed(_)
                ) {
                    self.live.cosmic_mission.state = craft_session::CosmicMissionState::Idle;
                    self.live.cosmic_mission.directive = None;
                }
                self.solver_rev = self.solver_rev.wrapping_add(1);
                self.push_worker_config();
                if self.sim_mode
                    && let Some(mut sandbox) = self.sim_sandbox.take()
                {
                    let profile = self.effective_profile();
                    let rl_model = self.model_store.current_handle();
                    let speed_pref = self.config.speed_mode();
                    let out = sandbox.finish_cosmic_mission(&profile, rl_model, speed_pref);
                    self.sim_sandbox = Some(sandbox);
                    self.apply_sim_frame_output(out);
                }
            }
            Message::ToggleCosmicMissionExpand(instance_id) => {
                let is_active_instance = self
                    .live
                    .cosmic_mission
                    .state
                    .active()
                    .is_some_and(|m| m.instance_id == instance_id);
                if is_active_instance {
                    if !self.cosmic_mission_collapsed_active.remove(&instance_id) {
                        self.cosmic_mission_collapsed_active.insert(instance_id);
                    }
                } else if !self.cosmic_mission_expanded.remove(&instance_id) {
                    self.cosmic_mission_expanded.insert(instance_id);
                }
            }
            Message::ToggleSplendorous(v) => {
                let mode = if v {
                    GoodMultiplierOverride::Force175
                } else {
                    GoodMultiplierOverride::Force150
                };
                self.update(Message::SetGoodMultiplierOverride(mode));
            }
            Message::SetGoodMultiplierOverride(mode) => {
                let job = self.config.selected_job;
                self.config.set_good_multiplier_override(job, mode);
                let resolved_175 = match mode {
                    GoodMultiplierOverride::Force175 => true,
                    GoodMultiplierOverride::Force150 => false,
                    GoodMultiplierOverride::Auto => self.resolve_main_hand().effective_175,
                };
                if let Some(ov) = self.config.manual_stats_overrides.get_mut(&job) {
                    ov.splendorous_good_bonus = resolved_175;
                }
                self.solver_rev = self.solver_rev.wrapping_add(1);
                self.push_worker_config();
                if !self.stats_editing {
                    self.persist_config();
                }
                if self.sim_mode {
                    self.sim_sync_config_and_resolve();
                }
            }
            Message::SetChartMode(m) => {
                self.chart_mode = m;
                if m == ChartSourceMode::Replay {
                    self.refresh_history_cache();
                    if self.selected_replay_id.is_none()
                        && let Some(first_id) = self.history_recent.first().map(|s| s.id.clone())
                    {
                        self.select_replay_session(&first_id);
                    }
                }
            }
            Message::ToggleChartDurability(v) => {
                self.config.chart_show_durability = v;
                self.persist_config();
            }
            Message::ToggleChartCp(v) => {
                self.config.chart_show_cp = v;
                self.persist_config();
            }
            Message::RequestClearChart => {
                if self.chart_mode == ChartSourceMode::Live && self.live.is_crafting {
                    self.confirm_clear_chart_at = Some(Instant::now());
                } else {
                    self.confirm_clear_chart_at = None;
                    self.update(Message::ClearChart);
                }
            }
            Message::CancelClearChart => {
                self.confirm_clear_chart_at = None;
            }
            Message::ClearChart => {
                self.confirm_clear_chart_at = None;
                match self.chart_mode {
                    ChartSourceMode::Live => {
                        self.live_points.clear();
                        self.last_chart_step_key = None;
                    }
                    ChartSourceMode::Replay => {
                        self.replay_points.clear();
                        self.selected_replay_id = None;
                        self.selected_replay_summary = None;
                        self.selected_replay_record = None;
                    }
                }
            }
            Message::SelectReplaySession(id) => {
                self.select_replay_session(&id);
            }
            Message::SetHistoryFilter(filter) => {
                self.history_filter = filter;
            }
            Message::LoadMoreHistory => {
                self.history_display_limit = self.history_display_limit.saturating_add(30);
                self.refresh_history_cache();
            }
            Message::RequestDeleteReplaySession => {
                self.confirm_delete_replay_at = Some(Instant::now());
            }
            Message::CancelDeleteReplaySession => {
                self.confirm_delete_replay_at = None;
            }
            Message::DeleteReplaySession(id) => {
                self.confirm_delete_replay_at = None;
                self.flush_history_persist_worker();
                match self.history_db.delete_session(&id) {
                    Ok(true) => {
                        self.replay_points.clear();
                        self.selected_replay_id = None;
                        self.selected_replay_summary = None;
                        self.selected_replay_record = None;
                        self.hovered_replay_step = None;
                        self.chart_mode = ChartSourceMode::Live;
                        self.refresh_history_cache();
                        self.set_notice("已删除该条制作记录");
                    }
                    Ok(false) => {
                        self.set_error_notice("未找到要删除的记录");
                    }
                    Err(e) => {
                        self.set_error_notice(format!("删除记录失败：{e}"));
                    }
                }
            }
            Message::ExportReplaySession(id) => {
                self.spawn_file_picker(FilePickTarget::ExportReplaySession(id));
            }
            Message::RefreshHistoryList => {
                self.refresh_history_cache();
            }
            Message::RefreshModelManifest => {
                self.spawn_refresh_model_manifest(false);
            }
            Message::ActivateModel(model_id) => {
                self.activate_model_by_id(&model_id);
            }
            Message::UnloadModel => {
                self.unload_model();
            }
            Message::DownloadModel(model_id) => {
                self.spawn_download_model(&model_id);
            }
            Message::CancelModelDownload => {
                if let Some(ref dl) = self.model_download {
                    dl.cancel_flag.store(true, Ordering::Relaxed);
                }
                self.model_status_banner = Some("正在取消模型下载…".to_string());
            }
            Message::SetLocalImportPath(s) => {
                self.local_import_input = s;
            }
            Message::BrowseLocalModel => {
                self.spawn_file_picker(FilePickTarget::LocalModel);
            }
            Message::ImportLocalModel => {
                let path = PathBuf::from(self.local_import_input.trim());
                if let Ok(mgr) = self.build_model_manager() {
                    match mgr.import_local_file(&path) {
                        Ok(inst) => match self.model_store.hot_swap_installed(&inst) {
                            Ok(_) => {
                                self.local_model_paths
                                    .insert(inst.id.clone(), inst.path.clone());
                                let info = ActiveModelInfo::from_installed(&inst);
                                self.installed_models_meta
                                    .insert(inst.id.clone(), info.clone());
                                self.active_model = info;
                                self.config.active_model_id = Some(inst.id);
                                self.config.active_model_path = Some(inst.path);
                                self.model_rev = self.model_rev.wrapping_add(1);
                                self.live.engine_badge = active_engine_badge(&self.model_store);
                                self.push_worker_config();
                                self.sync_local_api_health_and_bindings();
                                self.persist_config();
                                if self.sim_mode {
                                    self.sim_sync_config_and_resolve();
                                }
                                self.model_status_banner = Some(format!(
                                    "已导入并启用 {}",
                                    friendly_model_display_name(&self.active_model.display_name)
                                ));
                            }
                            Err(e) => {
                                self.model_status_banner = Some(format!(
                                    "加载模型失败: {}",
                                    sanitize_model_error(&e.to_string())
                                ));
                            }
                        },
                        Err(e) => {
                            self.model_status_banner = Some(format!(
                                "导入模型失败: {}",
                                sanitize_model_error(&e.to_string())
                            ));
                        }
                    }
                }
            }
            Message::ToggleLocalApi(enable) => {
                if enable && self.is_update_apply_or_relaunch_locked() {
                    self.set_notice("正在应用更新，暂无法开启本地 API。");
                } else if enable {
                    self.start_local_api();
                    self.persist_config();
                } else {
                    if let Some(srv) = self.local_api_server.take() {
                        srv.shutdown();
                    }
                    self.config.local_api_enabled = false;
                    self.local_api_status = "已关闭（仅 127.0.0.1 回环，需手动开启）".to_string();
                    self.push_worker_config();
                    self.persist_config();
                }
            }
            Message::SetThemeMode(mode) => {
                self.config.theme_mode = mode;
                self.persist_config();
            }
            Message::SetUiZoom(zoom) => {
                let next = crate::config::sanitize_ui_zoom(zoom);
                if (self.config.ui_zoom - next).abs() > 1e-4 {
                    self.config.ui_zoom = next;
                    if let Some(ref ctx) = self.egui_ctx {
                        ctx.set_zoom_factor(next);
                    }
                    self.persist_config();
                }
            }
            Message::SetUiFontFamily(raw) => {
                let next = crate::config::sanitize_ui_font_family(raw.as_deref());
                if self.config.ui_font_family != next {
                    self.config.ui_font_family = next;
                    if let Some(ref ctx) = self.egui_ctx {
                        crate::theme::apply_fonts(ctx, self.config.ui_font_family.as_deref());
                    }
                    self.overlay_backend
                        .set_font_set(crate::theme::overlay_font_set_for(
                            self.config.ui_font_family.as_deref(),
                        ));
                    self.persist_config();
                }
            }
            Message::SelectCharacter(char_id) => {
                if let Some(dir) = self.active_config_dir.clone() {
                    match self.load_dat_snapshot(&dir, &char_id) {
                        Ok(()) => {
                            self.persist_config();
                            self.set_notice(format!(
                                "已切换角色配置：{}",
                                short_char_tail(&char_id)
                            ));
                        }
                        Err(e) => {
                            self.set_error_notice(format!("加载角色配置失败: {e}"));
                        }
                    }
                }
            }
            Message::SetConfigDirOverride(s) => {
                self.config_dir_input = s;
            }
            Message::SetGameDirOverride(s) => {
                self.game_dir_input = s;
            }
            Message::BrowseConfigDir => {
                self.spawn_file_picker(FilePickTarget::ConfigDir);
            }
            Message::BrowseGameDir => {
                self.spawn_file_picker(FilePickTarget::GameDir);
            }
            Message::ApplyDataPaths => {
                let cfg_sanitized = sanitize_path_input(&self.config_dir_input);
                let game_sanitized = sanitize_path_input(&self.game_dir_input);

                // If the input still matches the auto-detected path and wasn't previously overridden,
                // keep `override = None` so auto-detection remains active rather than freezing it.
                let auto_cfg = self.detected_config_dirs.first().map(|d| &d.path);
                let auto_game = self.detected_game_dirs.first().map(|d| &d.path);
                self.config.ffxiv_config_dir_override =
                    if self.config.ffxiv_config_dir_override.is_none()
                        && cfg_sanitized.as_ref() == auto_cfg
                    {
                        None
                    } else {
                        cfg_sanitized
                    };
                self.config.ffxiv_game_dir_override =
                    if self.config.ffxiv_game_dir_override.is_none()
                        && game_sanitized.as_ref() == auto_game
                    {
                        None
                    } else {
                        game_sanitized
                    };

                match self.refresh_data_paths_and_load_dat() {
                    Ok(()) => {
                        self.persist_config();
                        let char_id = self.active_character_id.as_deref().unwrap_or("角色档案");
                        self.set_notice(format!(
                            "已加载角色配置 {}（找到 {} 个角色，当前职业已映射 {} 个技能）",
                            short_char_tail(char_id),
                            self.characters.len(),
                            self.dat_mapped_skill_count
                        ));
                    }
                    Err(err) => {
                        self.persist_config();
                        self.set_error_notice(format!("路径配置未生效：{err}"));
                    }
                }
            }
            Message::ResetDataPathsToAuto => {
                self.config.ffxiv_config_dir_override = None;
                self.config.ffxiv_game_dir_override = None;
                self.config_dir_input.clear();
                self.game_dir_input.clear();
                match self.refresh_data_paths_and_load_dat() {
                    Ok(()) => {
                        self.persist_config();
                        let char_id = self.active_character_id.as_deref().unwrap_or("角色档案");
                        self.set_notice(format!(
                            "已恢复自动探测并加载角色配置 {}（已映射 {} 个技能）",
                            short_char_tail(char_id),
                            self.dat_mapped_skill_count
                        ));
                    }
                    Err(err) => {
                        self.persist_config();
                        self.set_error_notice(format!("已恢复自动探测，但{err}"));
                    }
                }
            }
            Message::OpenDirectory(path) => {
                if let Err(err) = self.open_directory_in_file_manager(&path) {
                    self.set_error_notice(format!("打开目录失败：{err}"));
                }
            }
            Message::SetUpdateChannel(ch) => {
                self.config.update_channel = ch;
                self.persist_config();
            }
            Message::SetMirrorPreference(pref) => {
                self.config.mirror_preference = pref;
                self.persist_config();
            }
            Message::CheckForUpdates => {
                self.spawn_update_check(false, None);
            }
            Message::StartDownloadUpdate => {
                self.spawn_download_update();
            }
            Message::CancelUpdateDownload => {
                if let Some(ref flag) = self.update_download_cancel {
                    flag.store(true, Ordering::Relaxed);
                }
            }
            Message::RequestApplyStagedUpdate => {
                if self.sim_mode {
                    self.set_error_notice("沙盒模式不执行程序替换。");
                } else if matches!(self.updater_state, UpdaterUiState::RelaunchFailed { .. }) {
                    self.execute_apply_staged_update();
                } else if self.staged_update.is_some() {
                    self.confirm_apply_update = true;
                    self.apply_update_error = None;
                } else {
                    self.set_error_notice("未找到已下载就绪的更新包，请重新下载。");
                }
            }
            Message::CancelApplyStagedUpdate => {
                self.confirm_apply_update = false;
            }
            Message::ConfirmApplyStagedUpdate => {
                self.execute_apply_staged_update();
            }
            Message::SetHistoryEnabled(enabled) => {
                self.config.history_enabled = enabled;
                self.persist_config();
            }
            Message::SetHistoryMaxDays(days) => {
                let is_stricter = is_retention_days_stricter(self.config.history_max_days, days);
                if is_stricter && self.history_stats.total_sessions > 0 {
                    self.pending_retention_change = Some(PendingRetentionChange::MaxDays(days));
                } else {
                    self.pending_retention_change = None;
                    self.apply_retention_days_now(days);
                }
            }
            Message::SetHistoryMaxMb(mb) => {
                let is_stricter = is_retention_mb_stricter(self.config.history_max_mb, mb);
                if is_stricter && self.history_stats.total_sessions > 0 {
                    self.pending_retention_change = Some(PendingRetentionChange::MaxMb(mb));
                } else {
                    self.pending_retention_change = None;
                    self.apply_retention_mb_now(mb);
                }
            }
            Message::ConfirmRetentionChange => {
                if let Some(change) = self.pending_retention_change.take() {
                    match change {
                        PendingRetentionChange::MaxDays(days) => {
                            self.apply_retention_days_now(days);
                        }
                        PendingRetentionChange::MaxMb(mb) => {
                            self.apply_retention_mb_now(mb);
                        }
                    }
                }
            }
            Message::CancelRetentionChange => {
                self.pending_retention_change = None;
            }
            Message::RequestClearHistoryDb => {
                self.confirm_clear_history_at = Some(Instant::now());
            }
            Message::CancelClearHistoryDb => {
                self.confirm_clear_history_at = None;
            }
            Message::ClearHistoryDb => {
                self.confirm_clear_history_at = None;
                self.flush_history_persist_worker();
                match self.history_db.clear_all() {
                    Ok(removed) => {
                        self.replay_points.clear();
                        self.selected_replay_id = None;
                        self.selected_replay_summary = None;
                        self.selected_replay_record = None;
                        self.hovered_replay_step = None;
                        self.live.cosmic_duty_state = CosmicDutyCraftState::default();
                        self.live.session_phase = SessionPhase::Idle;
                        self.reset_seq = self.reset_seq.saturating_add(1);
                        self.push_worker_config();
                        self.chart_mode = ChartSourceMode::Live;
                        self.refresh_history_cache();
                        self.set_notice(if removed > 0 {
                            format!("已清空 {removed} 炉本地制作记录")
                        } else {
                            "本地制作记录库已为空".to_string()
                        });
                    }
                    Err(e) => {
                        self.set_error_notice(format!("清空历史记录失败: {e}"));
                    }
                }
            }
            Message::SetTelemetryOptIn(enabled) => {
                if enabled {
                    if self.telemetry_endpoint_error.is_some() {
                        self.config.telemetry_endpoint_override = None;
                        self.telemetry_endpoint_error = None;
                    }
                    if !self
                        .config
                        .install_id
                        .as_deref()
                        .is_some_and(is_valid_uuid_v4)
                    {
                        let fresh = generate_uuid_v4();
                        self.config.install_id = Some(fresh.clone());
                        self.telemetry.set_install_id(Some(fresh));
                    }
                }
                self.config.telemetry_opt_in = enabled;
                self.telemetry.set_opt_in(enabled);
                self.refresh_history_cache();
                self.persist_config();
            }
            Message::ResetTelemetryInstallId => {
                let fresh = generate_uuid_v4();
                self.config.install_id = Some(fresh.clone());
                self.telemetry.set_install_id(Some(fresh));
                self.persist_config();
                self.set_notice("已重置匿名统计 ID");
            }
            Message::ToggleTelemetryPreview => {
                self.telemetry_preview_expanded = !self.telemetry_preview_expanded;
            }
            Message::DismissBanner => {
                self.notice_banner = None;
            }
            Message::DismissUpdateCard => {
                if let Some(id) = self.current_update_id() {
                    self.config.dismissed_update_id = Some(id);
                    self.persist_config();
                }
                self.update_card_force_open = false;
                self.confirm_apply_update = false;
            }
            Message::ReopenUpdateCard => {
                self.update_card_force_open = true;
            }
            Message::OpenChangelogModal(tab) => {
                self.mark_changelog_seen();
                let effective_tab = if tab == ChangelogModalTab::IncomingUpdate
                    && !self.has_pending_update()
                    && self.incoming_release_notes().is_none()
                {
                    ChangelogModalTab::CurrentHistory
                } else {
                    tab
                };
                self.changelog_selected_version = crate::changelog::resolve_default_version_id(
                    crate::changelog::embedded_changelog_versions(),
                    &self.identity.version,
                );
                self.changelog_modal = Some(effective_tab);
            }
            Message::SetChangelogModalTab(tab) => {
                if self.changelog_modal.is_some() {
                    if tab == ChangelogModalTab::CurrentHistory
                        && self.changelog_selected_version.is_none()
                    {
                        self.changelog_selected_version =
                            crate::changelog::resolve_default_version_id(
                                crate::changelog::embedded_changelog_versions(),
                                &self.identity.version,
                            );
                    }
                    self.changelog_modal = Some(tab);
                }
            }
            Message::SelectChangelogVersion(version_id) => {
                if self.changelog_modal.is_some() {
                    self.changelog_selected_version = Some(version_id);
                }
            }
            Message::CloseChangelogModal => {
                self.changelog_modal = None;
            }
            Message::MarkVersionCopied => {
                self.version_copied_at = Some(Instant::now());
            }
            Message::SimSelectScene(scene) => {
                if self.sim_mode {
                    self.apply_sim_scene(scene);
                }
            }
            Message::SimStepRecommended => {
                if self.sim_mode {
                    self.sim_step_recommended();
                }
            }
            Message::SimNewCraft(kind) => {
                if self.sim_mode {
                    self.sim_start_new_craft(kind);
                }
            }
            Message::SimSetCondition(cond) => {
                if self.sim_mode {
                    self.sim_set_condition(cond);
                }
            }
            Message::SimSetGearsetPreset(preset) => {
                if self.sim_mode {
                    self.apply_sim_gearset_preset(preset);
                    self.sim_sync_config_and_resolve();
                }
            }
        }
    }

    /// Apply a pure in-memory synthetic `GEARSET.DAT` preset for `--sim` / headless audits
    /// without touching any real user directory.
    pub fn apply_sim_gearset_preset(&mut self, preset: SimGearsetPreset) {
        self.sim_gearset_preset = preset;
        let job = self.config.selected_job;
        let job_offset = u32::from(job.job_index());
        match preset {
            SimGearsetPreset::Synced175 => {
                // Cosmic Exploration Stage 17 (`超空间*`, 49148..=49155, 1.75×)
                self.attach_synthetic_gearset(job, 49_148 + job_offset, false, false);
            }
            SimGearsetPreset::Synced150 => {
                // Splendorous Stage 1 (`卓越*`, 38715..=38722, 1.50×)
                self.attach_synthetic_gearset(job, 38_715 + job_offset, false, false);
            }
            SimGearsetPreset::Unsynced => {
                self.attach_synthetic_gearset(job, 49_148 + job_offset, true, false);
            }
            SimGearsetPreset::None => {
                if let Some(ref mut snap) = self.dat_snapshot {
                    snap.gearset = None;
                }
                self.auto_splendorous_jobs.remove(&job);
                self.config.active_profile_mut().splendorous_good_bonus = false;
                self.sync_gearset_main_hand_state();
            }
        }
    }

    /// Attach a synthetic in-memory `GEARSET.DAT` snapshot to `self.dat_snapshot` (creating a
    /// minimal snapshot container if absent) for tests, `--sim`, and `--render-audit`.
    pub fn attach_synthetic_gearset(
        &mut self,
        job: DoHJob,
        main_hand_item_id: u32,
        has_unsaved_changes: bool,
        no_active_index: bool,
    ) {
        let mut gs = GearsetData {
            current_gearset_index: if no_active_index {
                GEARSET_INDEX_NONE
            } else {
                0
            },
            has_unsaved_changes,
            ..Default::default()
        };
        gs.entries[0].id = 0;
        gs.entries[0].name = job.full_name_cn().to_string();
        gs.entries[0].class_job_id = job.class_job_id();
        gs.entries[0].item_level = 765;
        gs.entries[0].flags = GEARSET_FLAG_EXISTS;
        gs.entries[0].items[0].item_id = main_hand_item_id;

        if let Some(ref mut snap) = self.dat_snapshot {
            snap.gearset = Some(gs);
        } else {
            self.dat_snapshot = Some(FfxivProfileSnapshot {
                config_dir: PathBuf::new(),
                character_id: "SYNTHETIC_GEARSET".to_string(),
                character_dir: PathBuf::new(),
                cfg: icexiv_data::dat::FfxivCfg {
                    screen_width: 1920,
                    screen_height: 1080,
                    ..Default::default()
                },
                common: icexiv_data::dat::CommonDat::default(),
                hotbar: icexiv_data::dat::HotbarData::default(),
                keybind: icexiv_data::dat::KeybindData::default(),
                addon: icexiv_data::dat::AddonData::default(),
                control_mode: ffprofile::ControlMode::KeyboardMouse,
                control0: None,
                control1: None,
                gearset: Some(gs),
                file_timestamps: ffprofile::FileTimestamps::default(),
                loaded_at: std::time::SystemTime::now(),
            });
        }
        self.sync_gearset_main_hand_state();
    }

    pub fn apply_sim_scene(&mut self, scene: SimScene) {
        let Some(mut sandbox) = self.sim_sandbox.take() else {
            return;
        };
        let job = self.config.selected_job;
        let profile = self.effective_profile();
        let rl_model = self.model_store.current_handle();
        let speed_pref = self.config.speed_mode();
        if scene.is_cosmic_mission_preset() {
            self.config.experimental_cosmic_mission_mode = true;
        }
        sandbox.collectible_goal_mode = self.config.collectible_goal_mode;
        sandbox.cosmic_duty_limit_enabled = self.config.cosmic_duty_limit_enabled;
        sandbox.cosmic_duty_per_craft_limit = self.config.cosmic_duty_per_craft_limit;
        sandbox.experimental_cosmic_mission_mode = self.config.experimental_cosmic_mission_mode;
        let out = sandbox.load_scene(scene, job, &profile, rl_model, speed_pref);
        self.sim_sandbox = Some(sandbox);
        self.page = NavPage::Live;
        self.chart_mode = ChartSourceMode::Live;
        self.selected_replay_id = None;
        self.selected_replay_summary = None;
        self.selected_replay_record = None;
        self.apply_sim_frame_output(out);
    }

    pub fn sim_step_recommended(&mut self) {
        let Some(mut sandbox) = self.sim_sandbox.take() else {
            return;
        };
        let profile = self.effective_profile();
        let rl_model = self.model_store.current_handle();
        let speed_pref = self.config.speed_mode();
        sandbox.collectible_goal_mode = self.config.collectible_goal_mode;
        sandbox.cosmic_duty_limit_enabled = self.config.cosmic_duty_limit_enabled;
        sandbox.cosmic_duty_per_craft_limit = self.config.cosmic_duty_per_craft_limit;
        let out = sandbox.step_recommended(&profile, rl_model, speed_pref);
        self.sim_sandbox = Some(sandbox);
        self.apply_sim_frame_output(out);
    }

    pub fn sim_start_new_craft(&mut self, kind: SimRecipeKind) {
        let Some(mut sandbox) = self.sim_sandbox.take() else {
            return;
        };
        let job = self.config.selected_job;
        let profile = self.effective_profile();
        let rl_model = self.model_store.current_handle();
        let speed_pref = self.config.speed_mode();
        sandbox.collectible_goal_mode = self.config.collectible_goal_mode;
        sandbox.cosmic_duty_limit_enabled = self.config.cosmic_duty_limit_enabled;
        sandbox.cosmic_duty_per_craft_limit = self.config.cosmic_duty_per_craft_limit;
        let out = sandbox.start_new_craft(kind, job, &profile, rl_model, speed_pref);
        self.sim_sandbox = Some(sandbox);
        self.page = NavPage::Live;
        self.chart_mode = ChartSourceMode::Live;
        self.selected_replay_id = None;
        self.selected_replay_summary = None;
        self.selected_replay_record = None;
        self.apply_sim_frame_output(out);
    }

    pub fn sim_set_condition(&mut self, cond: CraftCondition) {
        let Some(mut sandbox) = self.sim_sandbox.take() else {
            return;
        };
        let profile = self.effective_profile();
        let rl_model = self.model_store.current_handle();
        let speed_pref = self.config.speed_mode();
        sandbox.collectible_goal_mode = self.config.collectible_goal_mode;
        sandbox.cosmic_duty_limit_enabled = self.config.cosmic_duty_limit_enabled;
        sandbox.cosmic_duty_per_craft_limit = self.config.cosmic_duty_per_craft_limit;
        let out = sandbox.set_condition(cond, &profile, rl_model, speed_pref);
        self.sim_sandbox = Some(sandbox);
        self.apply_sim_frame_output(out);
    }

    pub fn sim_sync_config_and_resolve(&mut self) {
        let Some(mut sandbox) = self.sim_sandbox.take() else {
            return;
        };
        let profile = self.effective_profile();
        let rl_model = self.model_store.current_handle();
        let speed_pref = self.config.speed_mode();
        sandbox.collectible_goal_mode = self.config.collectible_goal_mode;
        sandbox.cosmic_duty_limit_enabled = self.config.cosmic_duty_limit_enabled;
        sandbox.cosmic_duty_per_craft_limit = self.config.cosmic_duty_per_craft_limit;
        sandbox.experimental_cosmic_mission_mode = self.config.experimental_cosmic_mission_mode;
        let out = sandbox.sync_config_and_resolve(&profile, rl_model, speed_pref);
        self.sim_sandbox = Some(sandbox);
        self.apply_sim_frame_output(out);
    }

    fn apply_sim_frame_output(&mut self, out: SimFrameOutput) {
        self.live = out.live;
        self.live.splendorous_auto_detected = self.is_splendorous_auto_detected();
        self.live_points = out.chart_points;
        self.last_chart_step_key = None;

        if let Some(fin) = out.terminal_to_record
            && self.config.history_enabled
        {
            let init_q = fin
                .steps
                .first()
                .filter(|s| s.step == 1)
                .map_or(0, |s| s.quality);
            let new_sess = self.build_new_history_session(
                generate_session_id(),
                fin.started_at,
                &fin.spec,
                init_q,
            );
            let _ = self.history_db.insert_completed_session(
                &new_sess,
                fin.outcome,
                fin.ended_at,
                &fin.steps,
                fin.final_progress,
                fin.final_quality,
                fin.total_steps,
                &self.config.history_retention_policy(),
            );
            self.refresh_history_cache();
        }
        self.sync_live_overlay_if_enabled();
    }

    pub fn refresh_history_cache(&mut self) {
        let _ = self
            .history_db
            .prune_expired_aborted(unix_now_secs(), telemetry::ABORTED_PRUNE_AGE_SECS);
        self.history_stats = self.history_db.visible_storage_stats().unwrap_or_default();
        self.history_recent = self
            .history_db
            .list_recent_visible_sessions(self.history_display_limit.max(30))
            .unwrap_or_default();
        if let Some(ref sel_id) = self.selected_replay_id {
            self.selected_replay_summary = self
                .history_recent
                .iter()
                .find(|s| s.id == *sel_id)
                .cloned();
            if self.selected_replay_summary.is_none()
                && self
                    .selected_replay_record
                    .as_ref()
                    .is_some_and(|r| r.outcome == HistoryOutcome::Aborted)
            {
                self.selected_replay_id = None;
                self.selected_replay_record = None;
                self.chart_mode = ChartSourceMode::Live;
            }
        }
        self.sync_telemetry_status_from_history_stats();
    }

    pub fn select_replay_session(&mut self, id: &str) {
        self.flush_history_persist_worker();
        match self.history_db.load_session(id) {
            Ok(Some(rec)) => {
                self.replay_points = chart_points_from_history_session(&rec);
                self.selected_replay_id = Some(rec.id.clone());
                self.selected_replay_summary =
                    self.history_recent.iter().find(|s| s.id == rec.id).cloned();
                self.selected_replay_record = Some(rec);
                self.hovered_replay_step = None;
                self.confirm_delete_replay_at = None;
                self.chart_mode = ChartSourceMode::Replay;
                self.page = NavPage::Live;
            }
            Ok(None) => {
                self.set_error_notice("未找到该制作记录（可能已被裁剪或清空）");
            }
            Err(e) => {
                self.set_error_notice(format!("加载历史复盘失败: {e}"));
            }
        }
    }

    pub(crate) fn build_new_history_session(
        &self,
        id: String,
        started_at: i64,
        spec: &ExpertRecipeSpec,
        initial_quality: u32,
    ) -> NewHistorySession {
        let model = self.telemetry_model_info();
        let crafter = self.telemetry_crafter_info();
        let solver = self.telemetry_solver_info();
        NewHistorySession {
            id,
            report_uuid: Some(generate_uuid_v4()),
            started_at,
            recipe_id: spec.recipe_id,
            recipe_name: if spec.name_cn.trim().is_empty() {
                "未知配方".to_string()
            } else {
                spec.name_cn.clone()
            },
            conditions_flag: conditions_flag_for_rlvl(spec.recipe_level)
                .unwrap_or(STANDARD_CONDITIONS_FLAG),
            rlvl: spec.recipe_level,
            is_expert: spec.is_expert,
            is_collectable: spec.is_collectable,
            splendorous_175: spec.splendorous_good_bonus,
            cosmic_steady_hand_charges: spec.stellar_steady_hand_charges,
            material_miracle_charges: spec.material_miracle_charges,
            initial_quality,
            max_progress: spec.max_progress,
            max_quality: spec.max_quality,
            target_quality: spec.target_quality,
            max_durability: spec.max_durability,
            goal_mode: derive_telemetry_goal_mode(spec, self.config.collectible_goal_mode),
            collectible_thresholds: spec.effective_quality_tiers(),
            job_id: crafter.job_id,
            job_level: crafter.level,
            craftsmanship: crafter.craftsmanship,
            control: crafter.control,
            cp: crafter.cp,
            specialist: crafter.specialist,
            available_actions_mask: crafter.available_actions_mask,
            model_id: model.model_id,
            model_abi: model.abi_version,
            model_sha256: model.sha256_prefix,
            engine: self.live.engine_badge.clone(),
            solver_mode: solver.mode,
            solver_strategy: solver.strategy,
            speed_pref: solver.speed_pref,
            budget_ms: solver.budget_ms,
            solver_threads: solver.threads,
            cpu_isa: solver.cpu_isa,
            app_version: self.identity.version.clone(),
            platform: current_platform_slug(),
        }
    }

    fn convert_session_steps(steps: &[SessionStepRecord]) -> Vec<HistoryStep> {
        steps
            .iter()
            .enumerate()
            .map(|(idx, s)| HistoryStep {
                seq: if s.seq > 0 {
                    s.seq
                } else {
                    (idx + 1).min(u16::MAX as usize) as u16
                },
                step: s.step,
                dt: s.dt_ms,
                condition: s.condition,
                progress: s.progress,
                quality: s.quality,
                durability: s.durability,
                cp: s.cp,
                buffs_mask: encode_buffs_mask_full(
                    &s.buffs,
                    TelemetryBuffsExtras {
                        steady_hand_left: s.steady_hand_left,
                        material_miracle_left: s.material_miracle_left,
                        material_miracle_charges: s.material_miracle_charges,
                        steady_hand_charges: s.steady_hand_charges,
                    },
                ),
                physics_residual_ok: s.physics_residual_ok,
                inferred_action: s.inferred_action,
                inferred_action_confidence: s.inferred_action_confidence.map(|c| match c {
                    SessionActionConfidence::Exact => ActionConfidence::Exact,
                    SessionActionConfidence::Guessed => ActionConfidence::Guessed,
                }),
                action_succeeded: s.action_succeeded,
                is_terminal: s.is_terminal,
                terminal_inferred: s.terminal_inferred,
                mode: s.mode.clone(),
                speed_pref: s.speed_pref,
                top3: s
                    .top3
                    .iter()
                    .map(|a| HistoryTopAction {
                        action: a.action,
                        winrate: a.winrate,
                        expected_quality: a.expected_quality,
                        completion_prob: a.completion_prob,
                    })
                    .collect(),
                winrate: s.winrate,
                root_u: s.root_u,
                root_est_steps: s.root_est_steps,
                solve_ms: s.solve_ms,
                solve_sims: s.solve_sims,
            })
            .collect()
    }

    fn current_crafter_header(&self) -> HistoryCrafterHeader {
        let eff = self.effective_profile();
        let (craft, ctrl, cp) = eff.effective_stats();
        HistoryCrafterHeader {
            job_id: self.config.selected_job.class_job_id(),
            job_level: eff.level,
            craftsmanship: craft,
            control: ctrl,
            cp,
            specialist: eff.is_specialist(),
            splendorous_175: eff.splendorous_good_bonus,
            available_actions_mask: self.dat_available_actions_mask,
        }
    }

    /// Synchronously execute ordered [`SessionPersistOp`] instructions against `self.history_db`
    /// (used by direct synchronous unit tests).
    #[cfg(test)]
    pub fn execute_session_persist_ops(&mut self, ops: &[SessionPersistOp]) {
        self.execute_session_persist_ops_inner(ops, true);
    }

    fn build_history_persist_job(
        &self,
        ops: &[SessionPersistOp],
        notify_telemetry: bool,
    ) -> HistoryPersistJob {
        let header = self.current_crafter_header();
        let mut new_sessions = Vec::new();
        for op in ops {
            if let SessionPersistOp::Begin {
                session_id,
                started_at,
                spec,
                steps,
                ..
            } = op
            {
                let initial_quality = steps
                    .first()
                    .filter(|s| s.step == 1)
                    .map_or(0, |s| s.quality);
                new_sessions.push((
                    session_id.clone(),
                    self.build_new_history_session(
                        session_id.clone(),
                        *started_at,
                        spec,
                        initial_quality,
                    ),
                ));
            }
        }
        HistoryPersistJob {
            db: Arc::clone(&self.history_db),
            header,
            new_sessions,
            ops: ops.to_vec(),
            retention: self.config.history_retention_policy(),
            display_limit: self.history_display_limit.max(30),
            notify_telemetry,
        }
    }

    fn enqueue_session_persist_ops(&mut self, ops: &[SessionPersistOp], notify_telemetry: bool) {
        if ops.is_empty() || !self.config.history_enabled {
            return;
        }
        if self.async_history_persist {
            let job = self.build_history_persist_job(ops, notify_telemetry);
            self.history_persist_worker.enqueue(job);
        } else {
            self.execute_session_persist_ops_inner(ops, notify_telemetry);
        }
    }

    fn apply_history_persist_done(&mut self, done: HistoryPersistDone) {
        if done.touched_db {
            if let Some(stats) = done.stats {
                self.history_stats = stats;
            }
            if let Some(recent) = done.recent {
                self.history_recent = recent;
                if let Some(ref sel_id) = self.selected_replay_id {
                    self.selected_replay_summary = self
                        .history_recent
                        .iter()
                        .find(|s| s.id == *sel_id)
                        .cloned();
                    if self.selected_replay_summary.is_none()
                        && self
                            .selected_replay_record
                            .as_ref()
                            .is_some_and(|r| r.outcome == HistoryOutcome::Aborted)
                    {
                        self.selected_replay_id = None;
                        self.selected_replay_record = None;
                        self.chart_mode = ChartSourceMode::Live;
                    }
                }
            }
            self.sync_telemetry_status_from_history_stats();
        }
        if done.finalized_any && done.notify_telemetry {
            self.telemetry.notify_session_finalized();
        }
    }

    pub(crate) fn poll_history_persist_results(&mut self) {
        for done in self.history_persist_worker.drain_done() {
            self.apply_history_persist_done(done);
        }
    }

    pub(crate) fn flush_history_persist_worker(&mut self) {
        self.history_persist_worker.flush();
        self.poll_history_persist_results();
    }

    #[cfg(test)]
    pub(crate) fn set_async_history_persist_for_test(&mut self, enabled: bool) {
        self.async_history_persist = enabled;
    }

    fn execute_session_persist_ops_inner(
        &mut self,
        ops: &[SessionPersistOp],
        notify_telemetry: bool,
    ) {
        if ops.is_empty() || !self.config.history_enabled {
            return;
        }
        let job = self.build_history_persist_job(ops, notify_telemetry);
        let done = execute_history_persist_job_sync(&job);
        self.apply_history_persist_done(done);
    }

    fn build_model_manager(&self) -> Result<ModelManager, rl_models::ModelError> {
        let mut cfg = ModelManagerConfig::default();
        if self.isolated_mode {
            let root = crate::config::test_isolated_root_dir();
            cfg.models_dir = root.join("config").join("models");
            cfg.cache_dir = root.join("cache").join("models");
        }
        if self.config.mirror_preference == MirrorPreference::GithubFirst {
            cfg.manifest_endpoints = vec![
                (
                    ModelMirror::Github,
                    rl_models::DEFAULT_GITHUB_MANIFEST_URL.to_string(),
                ),
                (
                    ModelMirror::CnCdn,
                    rl_models::DEFAULT_CN_MANIFEST_URL.to_string(),
                ),
            ];
        }
        ModelManager::new(cfg)
    }

    fn build_updater_config(&self) -> UpdaterConfig {
        let mut cfg =
            app_updater_config(self.config.mirror_preference == MirrorPreference::GithubFirst);
        if self.isolated_mode {
            cfg.staging_root = crate::config::test_isolated_root_dir()
                .join("cache")
                .join("updater")
                .join("staging");
        }
        cfg
    }

    fn build_updater(&self) -> Result<Updater, updater::UpdaterError> {
        Updater::new(self.build_updater_config())
    }

    /// Spawn a lightweight background startup task to prune stale updater staging directories
    /// (`updater/staging/*`) and leftover `*.old.*.exe` / `.*.old.*` backup artifacts.
    ///
    /// Strictly skipped in `--sim`, isolated (`--render-audit` / `--render-qa`), and `cargo test`
    /// modes so real user cache and install directories are never touched during tests or audits.
    fn spawn_stale_updater_cleanup(&self) {
        if !should_run_startup_updater_cleanup(
            self.isolated_mode,
            self.sim_mode,
            crate::config::is_cargo_test_process(),
        ) {
            return;
        }
        let staging_root =
            app_updater_config(self.config.mirror_preference == MirrorPreference::GithubFirst)
                .staging_root;
        let current_exe = std::env::current_exe().ok();
        let _ = thread::Builder::new()
            .name("icexiv-updater-cleanup".to_string())
            .spawn(move || {
                let report =
                    updater::cleanup_stale_updater_artifacts(&staging_root, current_exe.as_deref());
                if report.removed_staging_dirs > 0 || report.removed_backup_entries > 0 {
                    tracing::info!(
                        staging_root = %staging_root.display(),
                        removed_staging_dirs = report.removed_staging_dirs,
                        removed_backup_entries = report.removed_backup_entries,
                        "pruned stale updater staging and backup artifacts at startup"
                    );
                }
            });
    }

    fn apply_retention_days_now(&mut self, days: Option<u32>) {
        self.flush_history_persist_worker();
        self.config.history_max_days = days;
        let _ = self
            .history_db
            .apply_retention(&self.config.history_retention_policy(), unix_now_secs());
        self.refresh_history_cache();
        self.persist_config();
    }

    fn apply_retention_mb_now(&mut self, mb: Option<u32>) {
        self.flush_history_persist_worker();
        self.config.history_max_mb = mb;
        let _ = self
            .history_db
            .apply_retention(&self.config.history_retention_policy(), unix_now_secs());
        self.refresh_history_cache();
        self.persist_config();
    }

    /// Spawn a non-blocking background thread to refresh the remote model manifest.
    pub fn spawn_refresh_model_manifest(&mut self, silent: bool) {
        if self.manifest_refreshing {
            return;
        }
        let Ok(mgr) = self.build_model_manager() else {
            if !silent {
                self.model_status_banner = Some("初始化模型管理器失败".to_string());
            }
            return;
        };
        self.manifest_refreshing = true;
        if !silent {
            self.model_status_banner = Some("正在获取模型列表…".to_string());
        }
        let tx = self.net_tx.clone();
        let _ = thread::Builder::new()
            .name("icexiv-model-manifest".to_string())
            .spawn(move || {
                let res = mgr.fetch_manifest(!silent).map(|fetched| {
                    let mut paths = HashMap::new();
                    for entry in &fetched.manifest.models {
                        if let Some(p) = mgr.resolve_local_file_for_entry(entry) {
                            paths.insert(entry.id.clone(), p);
                        }
                    }
                    (fetched, paths)
                });
                let _ = tx.send(NetEvent::ManifestRefreshed {
                    silent,
                    result: res.map_err(|e| e.to_string()),
                });
            });
    }

    /// Spawn a non-blocking background thread to download, verify, and install a model with live progress.
    pub fn spawn_download_model(&mut self, model_id: &str) {
        if self.model_download.is_some() {
            return;
        }
        let Some(entry) = self
            .model_manifest
            .as_ref()
            .and_then(|m| m.find_model(model_id))
            .cloned()
        else {
            return;
        };
        let Ok(mgr) = self.build_model_manager() else {
            self.model_status_banner = Some("初始化模型管理器失败".to_string());
            return;
        };
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let cancel_bg = Arc::clone(&cancel_flag);
        self.model_download = Some(ModelDownloadState {
            model_id: entry.id.clone(),
            display_name: entry.display_name.clone(),
            downloaded_bytes: 0,
            total_bytes: entry.size_bytes,
            source_label: "准备下载".to_string(),
            cancel_flag,
        });
        self.model_status_banner = None;
        let tx = self.net_tx.clone();
        let id = entry.id.clone();
        let _ = thread::Builder::new()
            .name("icexiv-model-download".to_string())
            .spawn(move || {
                let mut last_emit = Instant::now()
                    .checked_sub(Duration::from_secs(1))
                    .unwrap_or_else(Instant::now);
                let res = mgr.download_and_install_cancellable(&entry, &cancel_bg, |prog| {
                    if last_emit.elapsed() >= Duration::from_millis(60)
                        || prog.downloaded_bytes >= prog.total_bytes
                    {
                        last_emit = Instant::now();
                        let _ = tx.send(NetEvent::ModelDownloadProgress {
                            model_id: id.clone(),
                            downloaded_bytes: prog.downloaded_bytes,
                            total_bytes: prog.total_bytes,
                            source_label: prog.source.label().to_string(),
                        });
                    }
                });
                let mapped = match res {
                    Ok((inst, src)) => Ok((inst, src.label().to_string())),
                    Err(ModelError::DownloadCancelled) => Err((true, "已取消下载".to_string())),
                    Err(e) => Err((false, e.to_string())),
                };
                let _ = tx.send(NetEvent::ModelDownloadFinished {
                    model_id: id,
                    result: mapped,
                });
            });
    }

    /// Spawn a non-blocking background thread to check for application updates.
    pub fn spawn_update_check(&mut self, silent: bool, delay: Option<Duration>) {
        if self.is_update_apply_or_relaunch_locked() {
            return;
        }
        if !silent && matches!(self.updater_state, UpdaterUiState::Checking) {
            return;
        }
        let Ok(updater) = self.build_updater() else {
            if !silent {
                self.updater_state = UpdaterUiState::Error("初始化更新器失败".to_string());
            }
            return;
        };
        if !silent {
            self.updater_state = UpdaterUiState::Checking;
            self.apply_update_error = None;
        }
        let channel = self.config.update_channel;
        let tx = self.net_tx.clone();
        let _ = thread::Builder::new()
            .name("icexiv-update-check".to_string())
            .spawn(move || {
                if let Some(d) = delay {
                    thread::sleep(d);
                }
                let res = updater
                    .check_for_updates(channel)
                    .map_err(|e| e.to_string());
                let _ = tx.send(NetEvent::UpdateCheckFinished {
                    silent,
                    result: res,
                });
            });
    }

    /// Spawn a non-blocking background thread to download and stage the update archive.
    pub fn spawn_download_update(&mut self) {
        if self.is_update_apply_or_relaunch_locked()
            || matches!(self.updater_state, UpdaterUiState::Downloading { .. })
        {
            return;
        }
        let Some(avail) = self.last_available_update.clone() else {
            return;
        };
        let Ok(updater) = self.build_updater() else {
            self.updater_state = UpdaterUiState::Error("初始化更新器失败".to_string());
            return;
        };
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let cancel_bg = Arc::clone(&cancel_flag);
        self.update_download_cancel = Some(cancel_flag);
        self.staged_update = None;
        self.confirm_apply_update = false;
        self.apply_update_error = None;

        let version = avail.release.display_version();
        let total_bytes = avail.asset.size;
        self.updater_state = UpdaterUiState::Downloading {
            version: version.clone(),
            downloaded_bytes: 0,
            total_bytes,
            progress: 0,
            source_label: avail.manifest_source.label().to_string(),
        };

        let tx = self.net_tx.clone();
        let _ = thread::Builder::new()
            .name("icexiv-update-download".to_string())
            .spawn(move || {
                let mut last_emit = Instant::now()
                    .checked_sub(Duration::from_secs(1))
                    .unwrap_or_else(Instant::now);
                let res = updater.download_and_stage_cancellable(&avail, &cancel_bg, |prog| {
                    if last_emit.elapsed() >= Duration::from_millis(60)
                        || prog.downloaded_bytes >= prog.total_bytes
                    {
                        last_emit = Instant::now();
                        let _ = tx.send(NetEvent::UpdateDownloadProgress {
                            version: version.clone(),
                            downloaded_bytes: prog.downloaded_bytes,
                            total_bytes: prog.total_bytes,
                            source_label: prog.source.label().to_string(),
                        });
                    }
                });
                let mapped = match res {
                    Ok(staged) => Ok(staged),
                    Err(UpdaterError::DownloadCancelled) => {
                        Err((true, "已取消更新下载".to_string()))
                    }
                    Err(e) => Err((false, e.to_string())),
                };
                let _ = tx.send(NetEvent::UpdateDownloadFinished {
                    version,
                    result: mapped,
                });
            });
    }

    /// Open a native cross-platform folder/file picker on a background thread (never blocks UI).
    pub fn spawn_file_picker(&mut self, target: FilePickTarget) {
        if self.isolated_mode || cfg!(test) {
            return;
        }
        let tx = self.net_tx.clone();
        let initial_dir = match &target {
            FilePickTarget::ConfigDir => self
                .config
                .ffxiv_config_dir_override
                .clone()
                .or_else(|| self.detected_config_dirs.first().map(|d| d.path.clone())),
            FilePickTarget::GameDir => self
                .config
                .ffxiv_game_dir_override
                .clone()
                .or_else(|| self.detected_game_dirs.first().map(|d| d.path.clone())),
            FilePickTarget::LocalModel => self
                .build_model_manager()
                .ok()
                .map(|m| m.models_dir().to_path_buf()),
            FilePickTarget::ExportReplaySession(_) => dirs::document_dir().or_else(dirs::home_dir),
        };
        let _ = thread::Builder::new()
            .name("icexiv-file-picker".to_string())
            .spawn(move || {
                let path = match &target {
                    FilePickTarget::ConfigDir => {
                        let mut dlg = rfd::FileDialog::new().set_title("选择 FF14 角色配置目录");
                        if let Some(dir) = initial_dir.filter(|d| d.is_dir()) {
                            dlg = dlg.set_directory(dir);
                        }
                        dlg.pick_folder()
                    }
                    FilePickTarget::GameDir => {
                        let mut dlg = rfd::FileDialog::new().set_title("选择 FF14 游戏安装目录");
                        if let Some(dir) = initial_dir.filter(|d| d.is_dir()) {
                            dlg = dlg.set_directory(dir);
                        }
                        dlg.pick_folder()
                    }
                    FilePickTarget::LocalModel => {
                        let mut dlg = rfd::FileDialog::new()
                            .set_title("选择本地模型文件 (.icxv)")
                            .add_filter("模型文件", &["icxv"]);
                        if let Some(dir) = initial_dir.filter(|d| d.is_dir()) {
                            dlg = dlg.set_directory(dir);
                        }
                        dlg.pick_file()
                    }
                    FilePickTarget::ExportReplaySession(session_id) => {
                        let mut dlg = rfd::FileDialog::new()
                            .set_title("导出单炉制作记录 (JSON)")
                            .set_file_name(format!("craft-{session_id}.json"))
                            .add_filter("JSON 记录", &["json"]);
                        if let Some(dir) = initial_dir.filter(|d| d.is_dir()) {
                            dlg = dlg.set_directory(dir);
                        }
                        dlg.save_file()
                    }
                };
                let _ = tx.send(NetEvent::FilePicked { target, path });
            });
    }

    /// Stop background services, flush pending config, and asynchronously apply the verified
    /// staged update on a dedicated worker thread so the UI message pump never blocks.
    ///
    /// When disk replacement already succeeded and only launching the new executable failed
    /// (`UpdaterUiState::RelaunchFailed`), retries `updater::spawn_relaunch(&plan)` directly
    /// without re-running binary replacement.
    pub fn execute_apply_staged_update(&mut self) {
        if self.should_exit_for_update
            || matches!(self.updater_state, UpdaterUiState::Applying { .. })
        {
            return;
        }
        self.confirm_apply_update = false;
        if self.sim_mode {
            self.set_error_notice("沙盒模式不执行程序替换。");
            return;
        }
        if let UpdaterUiState::RelaunchFailed { version, plan, .. } = self.updater_state.clone() {
            self.apply_update_error = None;
            self.launch_replaced_update_plan(version, plan);
            return;
        }
        let Some(staged) = self.staged_update.clone() else {
            self.apply_update_error =
                Some(("未找到已就绪的更新包，请重新下载更新。".to_string(), None));
            return;
        };
        self.apply_update_error = None;
        let version = match &self.updater_state {
            UpdaterUiState::Staged { version, .. } => version.clone(),
            _ => staged.version.clone(),
        };

        // Record monitoring state so a failed disk swap can cleanly restore it.
        // `stop_monitoring()` pauses the overlay host without shutting it down so recovery
        // remains intact until the binary replacement actually succeeds.
        self.update_apply_was_monitoring = self.live.monitoring;
        self.flush_pending_config_save();
        self.stop_monitoring();
        if let Some(srv) = self.local_api_server.take() {
            srv.shutdown();
        }

        self.updater_state = UpdaterUiState::Applying {
            version: version.clone(),
        };
        self.set_notice("正在替换程序并准备重启…");

        let fallback_dir = staged.archive_path.parent().map(Path::to_path_buf);
        let cfg = self.build_updater_config();
        let tx = self.net_tx.clone();
        let wake_ctx = self.egui_ctx.clone();
        if let Some(ref ctx) = wake_ctx {
            ctx.request_repaint();
        }
        if let Err(err) = thread::Builder::new()
            .name("icexiv-update-apply".to_string())
            .spawn(move || {
                let res = apply_staged_with_config(&cfg, &staged).map_err(|e| e.to_string());
                let _ = tx.send(NetEvent::UpdateApplyFinished(res));
                if let Some(ctx) = wake_ctx {
                    ctx.request_repaint();
                }
            })
        {
            self.updater_state = UpdaterUiState::Staged {
                version,
                sha256_verified: true,
            };
            let msg = format!("无法启动更新线程：{err}");
            self.apply_update_error = Some((msg.clone(), fallback_dir));
            self.set_error_notice(msg);
            self.restore_services_after_failed_update_apply();
        }
    }

    fn restore_services_after_failed_update_apply(&mut self) {
        if self.config.local_api_enabled
            && self.local_api_server.is_none()
            && !self.sim_mode
            && !self.isolated_mode
        {
            self.start_local_api();
        }
        let was_monitoring = std::mem::take(&mut self.update_apply_was_monitoring);
        if was_monitoring && !self.live.monitoring {
            self.start_monitoring();
        }
    }

    fn launch_replaced_update_plan(&mut self, version: String, plan: RelaunchPlan) {
        self.update_apply_was_monitoring = false;
        let fallback_dir = plan.executable.parent().map(Path::to_path_buf).or_else(|| {
            self.staged_update
                .as_ref()
                .and_then(|s| s.archive_path.parent().map(Path::to_path_buf))
        });
        if self.isolated_mode {
            self.flush_pending_config_save();
            self.updater_state = UpdaterUiState::Staged {
                version,
                sha256_verified: true,
            };
            self.set_notice(format!(
                "更新替换已就绪（隔离模式跳过实际重启：{}）",
                plan.executable.display()
            ));
            return;
        }
        // Complete full teardown (config flush, worker stop without telemetry, overlay shutdown,
        // local API port release) BEFORE launching the new process so it starts cleanly.
        self.prepare_for_exit();
        match spawn_relaunch(&plan) {
            Ok(()) => {
                self.apply_update_error = None;
                self.should_exit_for_update = true;
                self.set_notice("正在重启至新版本…");
            }
            Err(err) => {
                let err_detail = match err {
                    UpdaterError::ApplyFailed(inner) => inner,
                    other => other.to_string(),
                };
                let msg = format!(
                    "新版本已替换完成，自动启动失败：{err_detail}，请点击重试启动或手动重新打开"
                );
                self.updater_state = UpdaterUiState::RelaunchFailed {
                    version,
                    plan,
                    error: err_detail,
                };
                self.update_card_force_open = true;
                self.apply_update_error = Some((msg.clone(), fallback_dir));
                self.set_error_notice(msg);
            }
        }
    }

    /// Drain completed/in-progress async network events without blocking the UI thread.
    #[cfg(test)]
    pub(crate) fn push_test_net_event(&self, ev: NetEvent) {
        let _ = self.net_tx.send(ev);
    }

    pub fn poll_net_events(&mut self, ctx: &egui::Context) {
        let mut any = false;
        while let Ok(ev) = self.net_rx.try_recv() {
            any = true;
            match ev {
                NetEvent::ManifestRefreshed { silent, result } => {
                    self.manifest_refreshing = false;
                    match result {
                        Ok((fetched, local_paths)) => {
                            let valid_ids: HashSet<String> = local_paths.keys().cloned().collect();
                            for entry in &fetched.manifest.models {
                                if !valid_ids.contains(&entry.id) {
                                    self.local_model_paths.remove(&entry.id);
                                }
                            }
                            for (id, p) in local_paths {
                                self.local_model_paths.insert(id, p);
                            }
                            self.model_manifest = Some(fetched.manifest);
                            // If we had no weights loaded yet, try activating a matching local model now.
                            if !self.active_model.loaded_in_memory {
                                self.load_local_models_catalog();
                            }
                            if !silent {
                                self.model_status_banner = Some(format!(
                                    "已同步模型列表（来源：{}）",
                                    fetched.source.label()
                                ));
                            }
                        }
                        Err(err) => {
                            if !silent {
                                self.load_local_models_catalog();
                                self.model_status_banner = Some(format!("获取模型列表失败: {err}"));
                            }
                        }
                    }
                }
                NetEvent::ModelDownloadProgress {
                    model_id,
                    downloaded_bytes,
                    total_bytes,
                    source_label,
                } => {
                    if let Some(ref mut dl) = self.model_download
                        && dl.model_id == model_id
                    {
                        dl.downloaded_bytes = downloaded_bytes;
                        dl.total_bytes = total_bytes.max(dl.total_bytes);
                        dl.source_label = source_label;
                    }
                }
                NetEvent::ModelDownloadFinished { model_id, result } => {
                    self.model_download = None;
                    match result {
                        Ok((inst, source_label)) => {
                            let loaded_ok = self.model_store.hot_swap_installed(&inst).is_ok();
                            self.local_model_paths
                                .insert(model_id.clone(), inst.path.clone());
                            let info = if let Some(entry) = self
                                .model_manifest
                                .as_ref()
                                .and_then(|m| m.find_model(&model_id))
                            {
                                ActiveModelInfo::from_entry(
                                    entry,
                                    Some(inst.path.clone()),
                                    loaded_ok,
                                )
                            } else {
                                ActiveModelInfo::from_installed(&inst)
                            };
                            self.installed_models_meta
                                .insert(model_id.clone(), info.clone());
                            self.active_model = info;
                            self.config.active_model_id = Some(model_id);
                            self.config.active_model_path = Some(inst.path);
                            self.model_rev = self.model_rev.wrapping_add(1);
                            self.live.engine_badge = active_engine_badge(&self.model_store);
                            self.push_worker_config();
                            self.sync_local_api_health_and_bindings();
                            self.persist_config();
                            if self.sim_mode {
                                self.sim_sync_config_and_resolve();
                            }
                            self.model_status_banner = Some(format!(
                                "已从 {source_label} 下载并启用 {}",
                                friendly_model_display_name(&self.active_model.display_name)
                            ));
                        }
                        Err((true, msg)) => {
                            self.model_status_banner = Some(msg);
                        }
                        Err((false, err)) => {
                            self.model_status_banner =
                                Some(format!("下载模型失败：{}", sanitize_model_error(&err)));
                        }
                    }
                }
                NetEvent::UpdateCheckFinished { silent, result } => match result {
                    Ok(UpdateCheckOutcome::UpToDate { .. }) => {
                        if !silent {
                            self.last_available_update = None;
                            self.incoming_update_release = None;
                            self.update_card_force_open = false;
                            self.updater_state = UpdaterUiState::UpToDate;
                        }
                    }
                    Ok(UpdateCheckOutcome::UnpublishedChannel(ch)) => {
                        if !silent {
                            self.last_available_update = None;
                            self.incoming_update_release = None;
                            self.update_card_force_open = false;
                            self.updater_state =
                                UpdaterUiState::Error(format!("{}通道尚未发布版本", ch.label()));
                        }
                    }
                    Ok(UpdateCheckOutcome::Available(avail)) => {
                        let st = UpdaterUiState::Available {
                            version: avail.release.display_version(),
                            notes: avail.release.release_notes.clone(),
                            filename: avail.asset.filename.clone(),
                            size_bytes: avail.asset.size,
                            source_label: avail.manifest_source.label().to_string(),
                            archive_url_label: if avail.asset.url.is_empty() {
                                avail.asset.fallback_url.clone().unwrap_or_default()
                            } else {
                                avail.asset.url.clone()
                            },
                        };
                        self.incoming_update_release = Some(avail.release.clone());
                        self.last_available_update = Some(*avail);
                        self.updater_state = st;
                        if !silent {
                            self.update_card_force_open = true;
                        }
                    }
                    Ok(UpdateCheckOutcome::ManualUpdateOnly { release, reason }) => {
                        self.last_available_update = None;
                        let rel = *release;
                        self.updater_state = UpdaterUiState::ManualOnly {
                            version: rel.display_version(),
                            reason: reason.message(),
                        };
                        self.incoming_update_release = Some(rel);
                        if !silent {
                            self.update_card_force_open = true;
                        }
                    }
                    Err(e) => {
                        if !silent {
                            self.updater_state = UpdaterUiState::Error(e);
                        }
                    }
                },
                NetEvent::UpdateDownloadProgress {
                    version,
                    downloaded_bytes,
                    total_bytes,
                    source_label,
                } => {
                    let pct = if total_bytes > 0 {
                        ((downloaded_bytes as f64 / total_bytes as f64) * 100.0)
                            .round()
                            .clamp(0.0, 100.0) as u8
                    } else {
                        0
                    };
                    self.updater_state = UpdaterUiState::Downloading {
                        version,
                        downloaded_bytes,
                        total_bytes,
                        progress: pct,
                        source_label,
                    };
                }
                NetEvent::UpdateDownloadFinished { version, result } => {
                    self.update_download_cancel = None;
                    match result {
                        Ok(staged) => {
                            self.staged_update = Some(staged);
                            self.updater_state = UpdaterUiState::Staged {
                                version,
                                sha256_verified: true,
                            };
                        }
                        Err((true, _)) => {
                            // Restores Available state if we still have it
                            if let Some(ref avail) = self.last_available_update {
                                self.updater_state = UpdaterUiState::Available {
                                    version: avail.release.display_version(),
                                    notes: avail.release.release_notes.clone(),
                                    filename: avail.asset.filename.clone(),
                                    size_bytes: avail.asset.size,
                                    source_label: avail.manifest_source.label().to_string(),
                                    archive_url_label: if avail.asset.url.is_empty() {
                                        avail.asset.fallback_url.clone().unwrap_or_default()
                                    } else {
                                        avail.asset.url.clone()
                                    },
                                };
                            } else {
                                self.updater_state = UpdaterUiState::Idle;
                            }
                            self.set_notice("已取消更新包下载");
                        }
                        Err((false, e)) => {
                            self.updater_state = UpdaterUiState::Error(e);
                        }
                    }
                }
                NetEvent::UpdateApplyFinished(result) => {
                    let version = match &self.updater_state {
                        UpdaterUiState::Applying { version }
                        | UpdaterUiState::Staged { version, .. }
                        | UpdaterUiState::RelaunchFailed { version, .. } => version.clone(),
                        _ => self
                            .staged_update
                            .as_ref()
                            .map(|s| s.version.clone())
                            .unwrap_or_default(),
                    };
                    let fallback_dir = self
                        .staged_update
                        .as_ref()
                        .and_then(|s| s.archive_path.parent().map(Path::to_path_buf));
                    match result {
                        Ok(plan) => {
                            self.launch_replaced_update_plan(version, plan);
                        }
                        Err(e) => {
                            let msg = format!("应用更新失败：{e}");
                            self.updater_state = UpdaterUiState::Staged {
                                version,
                                sha256_verified: true,
                            };
                            self.apply_update_error = Some((msg.clone(), fallback_dir));
                            self.set_error_notice(msg);
                            self.restore_services_after_failed_update_apply();
                        }
                    }
                }
                NetEvent::GameDirActivated { sqpack_dir, result } => {
                    self.sqpack_loading = false;
                    match result {
                        Ok((reader, assets_summary, game_ver)) => {
                            tracing::info!(
                                sqpack_dir = %sqpack_dir.display(),
                                game_version = %game_ver,
                                cjk_available = assets_summary.cjk_font.available,
                                cjk_source = assets_summary.cjk_font.source.as_deref().unwrap_or("none"),
                                "activated unified FFXIV SqPack resources (vision assets + RecipeDatabase + ItemIconCache)"
                            );
                            let visible_ids = self.visible_icon_ids();
                            self.icon_cache
                                .set_sqpack_reader(Arc::clone(&reader), &visible_ids);
                            self.sqpack_reader = Some(reader);
                            self.sqpack_game_version = Some(game_ver);
                            self.sqpack_load_error = None;
                            self.native_assets_summary = Some(assets_summary);
                            if self.sync_gearset_main_hand_state() {
                                self.solver_rev = self.solver_rev.wrapping_add(1);
                                self.push_worker_config();
                            }
                        }
                        Err(err) => {
                            tracing::warn!(
                                sqpack_dir = %sqpack_dir.display(),
                                error = %err,
                                "failed to activate local FFXIV SqPack resources"
                            );
                            self.sqpack_load_error = Some(err);
                        }
                    }
                }
                NetEvent::FilePicked { target, path } => {
                    let Some(picked) = path else {
                        continue;
                    };
                    match target {
                        FilePickTarget::ConfigDir => {
                            self.config_dir_input = picked.display().to_string();
                            self.update(Message::ApplyDataPaths);
                        }
                        FilePickTarget::GameDir => {
                            self.game_dir_input = picked.display().to_string();
                            self.update(Message::ApplyDataPaths);
                        }
                        FilePickTarget::LocalModel => {
                            self.local_import_input = picked.display().to_string();
                            self.update(Message::ImportLocalModel);
                        }
                        FilePickTarget::ExportReplaySession(session_id) => {
                            match self.history_db.load_session(&session_id) {
                                Ok(Some(rec)) => {
                                    let export = rec.to_export_record();
                                    match serde_json::to_string_pretty(&export)
                                        .map_err(|e| e.to_string())
                                        .and_then(|json| {
                                            std::fs::write(&picked, json).map_err(|e| e.to_string())
                                        }) {
                                        Ok(()) => {
                                            self.set_notice(format!(
                                                "已导出记录至 {}",
                                                picked.display()
                                            ));
                                        }
                                        Err(e) => {
                                            self.set_error_notice(format!("导出失败：{e}"));
                                        }
                                    }
                                }
                                Ok(None) => self.set_error_notice("未找到该制作记录"),
                                Err(e) => self.set_error_notice(format!("读取记录失败：{e}")),
                            }
                        }
                    }
                }
            }
        }
        if any {
            ctx.request_repaint();
        }
    }

    pub fn open_directory_in_file_manager(&self, path: &Path) -> Result<(), String> {
        if self.isolated_mode || cfg!(test) {
            return Ok(());
        }
        let target = if path.is_file() {
            path.parent().unwrap_or(path)
        } else {
            path
        };
        if !target.exists() {
            let _ = std::fs::create_dir_all(target);
        }
        #[cfg(target_os = "windows")]
        let mut cmd = {
            let mut c = std::process::Command::new("explorer");
            c.arg(target);
            c
        };
        #[cfg(target_os = "macos")]
        let mut cmd = {
            let mut c = std::process::Command::new("open");
            c.arg(target);
            c
        };
        #[cfg(target_os = "linux")]
        let mut cmd = {
            let mut c = std::process::Command::new("xdg-open");
            c.arg(target);
            c
        };
        cmd.spawn()
            .map(|_| ())
            .map_err(|e| format!("无法启动系统文件管理器：{e}"))
    }

    pub fn activate_model_by_id(&mut self, model_id: &str) {
        if let Some(entry) = self
            .model_manifest
            .as_ref()
            .and_then(|m| m.find_model(model_id))
            .cloned()
        {
            if let CompatibilityStatus::IncompatibleAppTooOld {
                required_app_version,
                ..
            } = entry.compatibility()
            {
                self.model_status_banner = Some(format!(
                    "当前客户端版本不兼容该模型，请升级客户端 (>= v{required_app_version})"
                ));
                return;
            }
            let local_path = self.local_model_paths.get(&entry.id).cloned();
            let mut loaded_ok = false;
            if let Some(ref p) = local_path
                && let Ok(mgr) = self.build_model_manager()
                && let Ok(inst) = mgr.import_local_file(p)
                && inst.sha256.eq_ignore_ascii_case(&entry.sha256)
                && inst.size_bytes == entry.size_bytes
                && self.model_store.hot_swap_installed(&inst).is_ok()
            {
                loaded_ok = true;
            }
            if !loaded_ok {
                self.local_model_paths.remove(&entry.id);
                self.model_status_banner =
                    Some("本地模型文件缺失或校验失败，请重新下载".to_string());
                return;
            }
            self.active_model = ActiveModelInfo::from_entry(&entry, local_path.clone(), true);
            self.config.active_model_id = Some(entry.id.clone());
            self.config.active_model_path = local_path;
            self.model_rev = self.model_rev.wrapping_add(1);
            self.live.engine_badge =
                ExpertSolverEngine::default_for_weights(self.model_store.current().is_some())
                    .short_badge()
                    .to_string();
            self.push_worker_config();
            self.sync_local_api_health_and_bindings();
            self.persist_config();
            if self.sim_mode {
                self.sim_sync_config_and_resolve();
            }
            self.model_status_banner = Some(format!(
                "已切换至 {}",
                friendly_model_display_name(&entry.display_name)
            ));
            return;
        }

        // Fallback: locally discovered/imported model not present in manifest
        if let Some(local_path) = self.local_model_paths.get(model_id).cloned()
            && let Ok(mgr) = self.build_model_manager()
            && let Ok(inst) = mgr.import_local_file(&local_path)
            && inst.abi_version <= APP_MAX_ABI
            && self.model_store.hot_swap_installed(&inst).is_ok()
        {
            let info = ActiveModelInfo::from_installed(&inst);
            self.installed_models_meta
                .insert(inst.id.clone(), info.clone());
            self.active_model = info;
            self.config.active_model_id = Some(inst.id);
            self.config.active_model_path = Some(local_path);
            self.model_rev = self.model_rev.wrapping_add(1);
            self.live.engine_badge =
                ExpertSolverEngine::default_for_weights(self.model_store.current().is_some())
                    .short_badge()
                    .to_string();
            self.push_worker_config();
            self.sync_local_api_health_and_bindings();
            self.persist_config();
            if self.sim_mode {
                self.sim_sync_config_and_resolve();
            }
            self.model_status_banner = Some(format!(
                "已切换至 {}",
                friendly_model_display_name(&self.active_model.display_name)
            ));
        }
    }

    pub fn unload_model(&mut self) {
        self.model_store.clear();
        self.active_model = ActiveModelInfo::unloaded_heuristic();
        self.config.active_model_id = None;
        self.config.active_model_path = None;
        self.model_rev = self.model_rev.wrapping_add(1);
        self.live.engine_badge = active_engine_badge(&self.model_store);
        self.push_worker_config();
        self.sync_local_api_health_and_bindings();
        self.persist_config();
        if self.sim_mode {
            self.sim_sync_config_and_resolve();
        }
        self.model_status_banner = Some("已取消加载模型".to_string());
    }

    fn sync_telemetry_status_from_history_stats(&mut self) {
        self.cached_telemetry_status = TelemetryClientStatus {
            opt_in: self.telemetry.is_opt_in(),
            pending_count: self.history_stats.pending_upload_count,
            uploaded_count: self.history_stats.uploaded_count,
            endpoint: self.telemetry.endpoint().to_string(),
        };
        self.telemetry_status_refreshed_at = Instant::now();
    }

    /// Explicitly refresh `cached_telemetry_status` from SQLite (`visible_storage_stats`).
    pub fn refresh_telemetry_status_cache(&mut self) {
        let _ = self
            .history_db
            .prune_expired_aborted(unix_now_secs(), telemetry::ABORTED_PRUNE_AGE_SECS);
        self.history_stats = self.history_db.visible_storage_stats().unwrap_or_default();
        self.sync_telemetry_status_from_history_stats();
    }

    /// Refresh `cached_telemetry_status` only if the fallback TTL (`5s`) has elapsed.
    pub fn refresh_telemetry_status_if_stale(&mut self) -> bool {
        if self.telemetry_status_refreshed_at.elapsed() >= TELEMETRY_STATUS_CACHE_TTL {
            self.refresh_telemetry_status_cache();
            true
        } else {
            false
        }
    }

    /// Return the cached telemetry status (zero SQLite / `fs::metadata` I/O on UI render frames).
    pub fn telemetry_status(&self) -> TelemetryClientStatus {
        self.cached_telemetry_status.clone()
    }

    pub fn telemetry_model_info(&self) -> TelemetryModelInfo {
        TelemetryModelInfo::sanitized(
            &self.active_model.id,
            self.active_model.abi_version,
            &self.active_model.sha256_short,
        )
    }

    pub fn telemetry_crafter_info(&self) -> TelemetryCrafterInfo {
        let p = self.effective_profile();
        TelemetryCrafterInfo {
            job_id: self.config.selected_job.class_job_id(),
            level: p.level,
            craftsmanship: p.craftsmanship,
            control: p.control,
            cp: p.cp,
            specialist: p.heart_and_soul || p.quick_innovation,
            available_actions_mask: self.dat_available_actions_mask,
        }
    }

    pub fn telemetry_solver_info(&self) -> TelemetrySolverInfo {
        let has_rl = self.model_store.current().is_some();
        let engine = ExpertSolverEngine::default_for_weights(has_rl);
        let mode = match engine {
            ExpertSolverEngine::RlPuct => TelemetrySolverMode::RlPuct,
            ExpertSolverEngine::RlShDet => TelemetrySolverMode::RlShDet,
            ExpertSolverEngine::PureRl => TelemetrySolverMode::PureRl,
            ExpertSolverEngine::HeuristicMcts => TelemetrySolverMode::Heuristic,
        };
        let budget_ms = if has_rl {
            crate::runtime::DEFAULT_RL_SOLVER_BUDGET_MS as u32
        } else {
            crate::runtime::DEFAULT_HEURISTIC_SOLVER_BUDGET_MS as u32
        };
        TelemetrySolverInfo {
            mode,
            strategy: if self.config.speed_auto {
                TelemetrySolverStrategy::Auto
            } else {
                TelemetrySolverStrategy::Manual
            },
            speed_pref: self.effective_speed_u(),
            budget_ms,
            threads: crate::runtime::DEFAULT_SOLVER_THREADS as u8,
            cpu_isa: current_telemetry_cpu_isa(),
            mean_step_ms: 0.0,
            mean_sims_per_step: 0,
        }
    }

    pub fn telemetry_preview_json(&self) -> String {
        sample_report_preview_json(
            &self.identity.version,
            self.config.install_id.as_deref(),
            self.telemetry_model_info(),
            self.telemetry_crafter_info(),
            self.telemetry_solver_info(),
        )
    }

    pub fn install_update_mode_label(&self) -> &'static str {
        match self.identity.distribution {
            Distribution::Nix => "NixOS 只读包 · 仅检查提示",
            Distribution::Portable => "官方发行包 · 支持原地原子更新",
            Distribution::Source => {
                if std::env::current_exe()
                    .ok()
                    .is_some_and(|p| updater::is_nix_store_path(&p))
                {
                    "NixOS 只读包 · 仅检查提示"
                } else {
                    "开发/便携构建 · 支持原地原子更新"
                }
            }
        }
    }

    #[allow(dead_code)]
    pub fn has_update_badge(&self) -> Option<String> {
        match &self.updater_state {
            UpdaterUiState::Available { version, .. }
            | UpdaterUiState::Staged { version, .. }
            | UpdaterUiState::Applying { version }
            | UpdaterUiState::RelaunchFailed { version, .. }
            | UpdaterUiState::ManualOnly { version, .. } => {
                if version.starts_with('v')
                    || version.starts_with("dev")
                    || version.starts_with("nightly")
                {
                    Some(format!("新版 {version}"))
                } else {
                    Some(format!("新版 v{version}"))
                }
            }
            _ => None,
        }
    }

    // ── Dedicated Offline Render-Audit Constructors (NEVER used during real startup!) ──

    pub fn audit_live_state(dark: bool, abi3_compat: bool) -> Self {
        let mut s = Self::new_isolated(None);
        s.config_path = std::env::temp_dir().join("icexiv-craft-helper-audit-config.json");
        s.config.theme_mode = if dark {
            ThemeMode::Dark
        } else {
            ThemeMode::Light
        };
        s.config.selected_job = DoHJob::Wvr;
        s.config.manual_stats_overrides.clear();
        s.config.synced_jobs.insert(DoHJob::Wvr);
        {
            let p = s.config.active_profile_mut();
            p.level = 100;
            p.craftsmanship = 5634;
            p.control = 5629;
            p.cp = 764;
            p.heart_and_soul = true;
            p.quick_innovation = true;
            p.splendorous_good_bonus = false;
        }
        s.auto_splendorous_jobs.insert(DoHJob::Wvr);
        if let Some(ref mut snap) = s.dat_snapshot {
            snap.gearset = None;
        }
        s.sync_stats_inputs_from_profile();
        s.stats_sync_status =
            Some("已同步 裁衣匠 Lv.100：作业 5634 / 加工 5629 / CP 764".to_string());
        s.page = NavPage::Live;
        s.live = LiveCraftView {
            monitoring: true,
            window_connected: true,
            window_temporarily_hidden: false,
            window_status_text: "已连接 FF14（3366×1319 · 11.4ms）".to_string(),
            frame_size: Some((3366, 1319)),
            raw_frame_size: None,
            client_crop: None,
            buffer_to_game_scale: 1.0,
            capture_ms: Some(11.4),
            capture_backend_label: "ext-image-copy-capture-v1".to_string(),
            capture_degraded: None,
            session_phase: SessionPhase::Crafting,
            is_crafting: true,
            recipe_identified: true,
            is_settling: false,
            settling_detail: None,
            terminal_outcome: None,
            in_deterministic_kill_zone: false,
            engine_badge: ExpertSolverEngine::default_for_weights(true)
                .short_badge()
                .to_string(),
            recipe_id: Some(38251),
            item_icon_id: resolve_recipe_icon_id(Some(38251), "损毁的水道部件"),
            recipe_name: "损毁的水道部件".to_string(),
            recipe_category: RecipeCategory::Expert,
            cosmic_steady_hand_charges: 0,
            cosmic_steady_hand_max_charges: 0,
            material_miracle_charges: 0,
            material_miracle_max_charges: 0,
            cosmic_duty_state: CosmicDutyCraftState::default(),
            cosmic_mission: CosmicMissionUiSnapshot::default(),
            cosmic_windows_debug: None,
            duty_action_layout_mode: DutyActionLayoutMode::Dual,
            step: 14,
            condition: CraftCondition::Sturdy,
            progress: ValuePair {
                current: 6840,
                max: 11250,
            },
            quality: ValuePair {
                current: 17420,
                max: 31520,
            },
            target_quality: 31500,
            durability: ValuePair {
                current: 35,
                max: 60,
            },
            cp: ValuePair {
                current: 446,
                max: 764,
            },
            active_buffs: vec![
                "内静 7".to_string(),
                "改革 3".to_string(),
                "掌握 5".to_string(),
            ],
            splendorous_auto_detected: true,
            solve_elapsed_ms: 19.8,
            solve_elapsed_us: 19_800,
            simulations: 2_160,
            effective_speed_u: Some(0.48),
            auto_stance_label: Some("自动·均衡".to_string()),
            expected_remaining_steps: Some(18.0),
            recommendations: vec![
                RecommendationView {
                    action: ExpertAction::PreparatoryTouch,
                    name_cn: ExpertAction::PreparatoryTouch.name_cn().to_string(),
                    keybind: Some("栏2-6".to_string()),
                    hotbar_slot_rect: None,
                    missing_from_hotbar: false,
                    reason_tag: "结实省耐 · 改革叠品".to_string(),
                    win_prob: 0.942,
                    expected_quality: 31520,
                    completion_prob: 0.986,
                    visits: 1_120,
                    policy_prior: Some(0.68),
                    delta_cp: -40,
                    delta_durability: -10,
                    expected_remaining_steps: Some(18.0),
                },
                RecommendationView {
                    action: ExpertAction::PrudentTouch,
                    name_cn: ExpertAction::PrudentTouch.name_cn().to_string(),
                    keybind: Some("6".to_string()),
                    hotbar_slot_rect: None,
                    missing_from_hotbar: false,
                    reason_tag: "稳健低耗推品".to_string(),
                    win_prob: 0.918,
                    expected_quality: 31180,
                    completion_prob: 0.991,
                    visits: 420,
                    policy_prior: Some(0.21),
                    delta_cp: -25,
                    delta_durability: -3,
                    expected_remaining_steps: Some(19.0),
                },
                RecommendationView {
                    action: ExpertAction::StandardTouch,
                    name_cn: ExpertAction::StandardTouch.name_cn().to_string(),
                    keybind: Some("Alt+1".to_string()),
                    hotbar_slot_rect: None,
                    missing_from_hotbar: false,
                    reason_tag: "低蓝平推".to_string(),
                    win_prob: 0.889,
                    expected_quality: 30640,
                    completion_prob: 0.988,
                    visits: 180,
                    policy_prior: Some(0.08),
                    delta_cp: -32,
                    delta_durability: -5,
                    expected_remaining_steps: Some(20.0),
                },
            ],
            low_winrate_warning: None,
            last_error: None,
            synthesis_window_rect: None,
            synthesis_relocation_offset: (0.0, 0.0),
            synthesis_rois: SynthesisWindowRois::default(),
            character_panel_open: false,
            last_character_stats: None,
            last_observation: None,
        };
        s.live_points = audit_waterway_curve();
        s.config.chart_show_durability = false;
        s.config.chart_show_cp = false;
        if let Ok(db) = HistoryDb::open_in_memory() {
            populate_audit_history_db(&db);
            let db = Arc::new(db);
            s.history_db = Arc::clone(&db);
            if let Ok(mgr) = TelemetryManager::new(
                db,
                TelemetryConfig {
                    opt_in: false,
                    disable_network: true,
                    ..TelemetryConfig::default()
                },
            ) {
                s.telemetry = mgr;
            }
            s.refresh_history_cache();
        }
        if s.model_manifest.is_none() {
            s.model_manifest = Some(audit_sample_manifest());
        }
        if abi3_compat {
            s.active_model = ActiveModelInfo {
                id: "craft-rl-v1-compat".to_string(),
                display_name: "Craft RL v1 兼容档（仅基础能力）".to_string(),
                version: "v1-1220".to_string(),
                abi_version: 1,
                feature_dim: 128,
                action_dim: 38,
                value_heads: 8,
                hidden_dim: 192,
                num_res_blocks: 3,
                param_count: 257_518,
                size_bytes: 522_032,
                sha256_verified: true,
                sha256_short: "89c2706bff04".to_string(),
                loaded_in_memory: true,
                path: None,
                capabilities: ModelCapabilities::new([
                    ModelCapability::ExpertPuct,
                    ModelCapability::Splendorous175,
                ]),
            };
        } else {
            s.active_model = audit_v1_model_info();
        }
        s
    }

    #[allow(dead_code)]
    pub fn audit_live_override_state(dark: bool) -> Self {
        let mut s = Self::audit_live_state(dark, false);
        s.update(Message::EnterManualStatsOverride);
        s
    }

    pub fn audit_live_replay_state(dark: bool) -> Self {
        let mut s = Self::audit_live_state(dark, false);
        if let Some(first_id) = s.history_recent.first().map(|r| r.id.clone()) {
            s.select_replay_session(&first_id);
        }
        s
    }

    #[allow(dead_code)]
    pub fn audit_live_idle_state(dark: bool) -> Self {
        let mut s = Self::new_isolated(None);
        s.config_path = std::env::temp_dir().join("icexiv-craft-helper-audit-config.json");
        s.config.theme_mode = if dark {
            ThemeMode::Dark
        } else {
            ThemeMode::Light
        };
        s.page = NavPage::Live;
        s.live.monitoring = true;
        s.live.window_connected = true;
        s.live.frame_size = Some((3366, 1319));
        s.live.capture_ms = Some(10.8);
        s.live.is_crafting = false;
        s.live.recommendations.clear();
        s.live.window_status_text = "已连接 FF14（3366×1319）· 准备就绪".to_string();
        s.live_points.clear();
        s.config.chart_show_durability = false;
        s.config.chart_show_cp = false;
        s.active_model = audit_v1_model_info();
        s.dat_mapped_skill_count = 34;
        if let Some(ref mut snap) = s.dat_snapshot {
            snap.gearset = None;
        }
        s
    }

    #[allow(dead_code)]
    pub fn audit_settings_state(dark: bool) -> Self {
        let mut s = Self::new_isolated(None);
        s.config_path = std::env::temp_dir().join("icexiv-craft-helper-audit-config.json");
        s.config.theme_mode = if dark {
            ThemeMode::Dark
        } else {
            ThemeMode::Light
        };
        s.config.history_enabled = true;
        s.config.history_max_days = Some(90);
        s.config.history_max_mb = Some(50);
        s.config.telemetry_opt_in = false;
        static AUDIT_SETTINGS_DB_SEQ: std::sync::atomic::AtomicU64 =
            std::sync::atomic::AtomicU64::new(0);
        let db_seq = AUDIT_SETTINGS_DB_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let audit_db_path =
            crate::config::test_isolated_root_dir().join(format!("audit-settings-{db_seq}.db"));
        let _ = std::fs::remove_file(&audit_db_path);
        let _ = std::fs::remove_file(audit_db_path.with_extension("db-wal"));
        let _ = std::fs::remove_file(audit_db_path.with_extension("db-shm"));
        if let Ok(db) = HistoryDb::open(&audit_db_path) {
            populate_audit_history_db(&db);
            let _ = db.mark_uploaded(&["audit_sess_01".to_string()], 1_798_200_000);
            let db = Arc::new(db);
            s.history_db = Arc::clone(&db);
            if let Ok(mgr) = TelemetryManager::new(
                db,
                TelemetryConfig {
                    opt_in: false,
                    ..TelemetryConfig::default()
                },
            ) {
                s.telemetry = mgr;
            }
            s.refresh_history_cache();
        }
        s.telemetry_preview_expanded = false;
        s.page = NavPage::Settings;
        s.settings_tab = SettingsTab::General;
        // Always replace with neutral placeholder paths & characters so audit/QA screenshots
        // never leak host paths or real character IDs on any developer machine.
        {
            let sample_root =
                PathBuf::from(r"D:\最终幻想XIV\game\My Games\FINAL FANTASY XIV - A Realm Reborn");
            s.dat_snapshot = None;
            s.dat_load_error = None;
            s.config.ffxiv_config_dir_override = None;
            s.config.ffxiv_game_dir_override = None;
            s.config_dir_input.clear();
            s.game_dir_input.clear();
            s.active_config_dir = Some(sample_root.clone());
            s.detected_config_dirs = vec![LocatedPath {
                path: sample_root.clone(),
                source: LocationSource::StandardPath,
            }];
            s.detected_game_dirs = vec![LocatedPath {
                path: PathBuf::from(r"D:\最终幻想XIV"),
                source: LocationSource::StandardPath,
            }];
            s.sync_detected_path_inputs();
            s.characters = vec![
                CharacterDir {
                    id: "FFXIV_CHR0040000001".to_string(),
                    path: sample_root.join("FFXIV_CHR0040000001"),
                    modified: Some(
                        std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_798_218_600),
                    ),
                },
                CharacterDir {
                    id: "FFXIV_CHR0040000002".to_string(),
                    path: sample_root.join("FFXIV_CHR0040000002"),
                    modified: Some(
                        std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_797_850_000),
                    ),
                },
            ];
            s.active_character_id = Some("FFXIV_CHR0040000001".to_string());
            s.dat_mapped_skill_count = 34;
            s.dat_status_summary =
                "已加载 角色 1 (…00001) · 裁衣匠 已映射 34 技能 · 1920×1080".to_string();
            s.dat_diagnostics = vec![
                DatDiagnosticRow {
                    action_cn: "坚信".to_string(),
                    hotbar: "栏1-1".to_string(),
                    keybind: "1".to_string(),
                    status: "已绑定".to_string(),
                },
                DatDiagnosticRow {
                    action_cn: "崇敬".to_string(),
                    hotbar: "栏1-2".to_string(),
                    keybind: "2".to_string(),
                    status: "已绑定".to_string(),
                },
                DatDiagnosticRow {
                    action_cn: "改革".to_string(),
                    hotbar: "栏1-3".to_string(),
                    keybind: "3".to_string(),
                    status: "已绑定".to_string(),
                },
                DatDiagnosticRow {
                    action_cn: "掌握".to_string(),
                    hotbar: "栏1-4".to_string(),
                    keybind: "4".to_string(),
                    status: "已绑定".to_string(),
                },
                DatDiagnosticRow {
                    action_cn: "坯料加工".to_string(),
                    hotbar: "栏2-6".to_string(),
                    keybind: "无键位".to_string(),
                    status: "仅热键栏".to_string(),
                },
                DatDiagnosticRow {
                    action_cn: "比尔格的祝福".to_string(),
                    hotbar: "栏1-8".to_string(),
                    keybind: "Alt+4".to_string(),
                    status: "已绑定".to_string(),
                },
            ];
        }

        let mut manifest = s
            .model_manifest
            .clone()
            .unwrap_or_else(audit_sample_manifest);
        if !manifest.models.iter().any(|m| m.abi_version > APP_MAX_ABI) {
            let next_abi = APP_MAX_ABI + 1;
            manifest.models.push(ModelEntry {
                id: "craft-rl-v3-nextgen".to_string(),
                version: format!("v{next_abi}"),
                display_name: format!("NextGen Craft RL v{next_abi} (未来架构预览)"),
                summary: Some("实验性下一代模型架构，需升级新版客户端。".to_string()),
                notes_url: Some("https://craft.icexiv.top/docs/models/".to_string()),
                released_at: "2027-06-01T00:00:00Z".to_string(),
                abi_version: next_abi,
                format: "icxv".to_string(),
                arch: ModelArch {
                    feature_dim: 320,
                    hidden_dim: 256,
                    num_res_blocks: 0,
                    action_dim: 40,
                    value_heads: 2,
                    param_count: 820_000,
                },
                capabilities: ModelCapabilities::new([
                    ModelCapability::ExpertPuct,
                    ModelCapability::StepPenaltySlider,
                    ModelCapability::ExpectedSteps,
                    ModelCapability::Unknown("multi_step_lookahead".to_string()),
                ]),
                sha256: "a".repeat(64),
                fnv1a_64: None,
                size_bytes: 1_640_000,
                filename: format!("craft-rl-v{next_abi}.icxv"),
                urls: ModelUrls {
                    cn_cdn: Some(format!(
                        "https://cdn.icexiv.top/releases/icexiv-craft/model-v{next_abi}/craft-rl-v{next_abi}.icxv"
                    )),
                    github_release: Some(format!(
                        "https://github.com/icexiv/icexiv-craft/releases/download/model-v{next_abi}/craft-rl-v{next_abi}.icxv"
                    )),
                },
                benchmarks: ModelBenchmarks::default(),
                min_app_version: "0.3.0".to_string(),
                deprecated: false,
            });
        }
        if !manifest.models.iter().any(|m| m.id == "craft-rl-v1-compat")
            && let Some(compat) = audit_sample_manifest()
                .models
                .into_iter()
                .find(|m| m.id == "craft-rl-v1-compat")
        {
            manifest.models.push(compat);
        }
        s.model_manifest = Some(manifest);
        s.active_model = audit_v1_model_info();

        s.updater_state = UpdaterUiState::Available {
            version: "0.2.0".to_string(),
            notes: "1. 完整接通后台抓帧、游戏角色档案热重载与智能决策求解\n2. 极简优雅双页界面，对齐游戏内进展/品质视觉结构".to_string(),
            filename: "icexiv-craft-helper-v0.2.0-linux-x86_64.tar.gz".to_string(),
            size_bytes: 14_620_000,
            source_label: "国内镜像 (cdn.icexiv.top)".to_string(),
            archive_url_label: "https://cdn.icexiv.top/releases/icexiv-craft/v0.2.0/icexiv-craft-helper-v0.2.0-linux-x86_64.tar.gz".to_string(),
        };
        let mut assets = std::collections::BTreeMap::new();
        assets.insert(
            current_platform_key().unwrap_or("linux-x86_64").to_string(),
            PlatformAsset {
                filename: "icexiv-craft-helper-v0.2.0-linux-x86_64.tar.gz".to_string(),
                url: "https://cdn.icexiv.top/releases/icexiv-craft/v0.2.0/icexiv-craft-helper-v0.2.0-linux-x86_64.tar.gz"
                    .to_string(),
                fallback_url: Some(
                    "https://github.com/icexiv/icexiv-craft/releases/download/v0.2.0/icexiv-craft-helper-v0.2.0-linux-x86_64.tar.gz"
                        .to_string(),
                ),
                sha256: "1".repeat(64),
                size: 14_620_000,
                experimental: false,
            },
        );
        s.last_available_update = Some(UpdateAvailable {
            channel: UpdateChannel::Stable,
            release: ChannelRelease {
                version: "0.2.0".to_string(),
                tag: "v0.2.0".to_string(),
                commit: "b".repeat(40),
                build: Some(88),
                attempt: Some(1),
                published_at: "2027-01-15T08:00:00Z".to_string(),
                release_notes: "优化与实机管线升级".to_string(),
                release_notes_url: None,
                min_updater_version: "0.1.0".to_string(),
                assets,
            },
            asset: PlatformAsset {
                filename: "icexiv-craft-helper-v0.2.0-linux-x86_64.tar.gz".to_string(),
                url: "https://cdn.icexiv.top/releases/icexiv-craft/v0.2.0/icexiv-craft-helper-v0.2.0-linux-x86_64.tar.gz"
                    .to_string(),
                fallback_url: None,
                sha256: "1".repeat(64),
                size: 14_620_000,
                experimental: false,
            },
            manifest_source: UpdaterMirror::CnCdn,
        });
        s
    }
}

pub(crate) fn build_chart_point(
    st: &ExpertState,
    spec: &ExpertRecipeSpec,
    top1_win_prob: Option<f32>,
    top1_action_cn: Option<&str>,
    fallback_win_pct: Option<f32>,
) -> ChartPoint {
    let max_p = spec.max_progress.max(1) as f32;
    let max_q = spec
        .target_quality
        .filter(|&q| q > 0)
        .unwrap_or(spec.max_quality)
        .max(1) as f32;
    let max_d = spec.max_durability.max(1) as f32;
    let max_c = spec.max_cp.max(1) as f32;
    let term = LiveTerminalOutcome::from_state(st, spec);
    let win_pct = if let Some(t) = term {
        t.win_prob * 100.0
    } else if let Some(w) = top1_win_prob {
        w * 100.0
    } else {
        fallback_win_pct.unwrap_or(0.0)
    };
    let action_cn = if let Some(t) = term {
        t.chart_action_label().to_string()
    } else {
        top1_action_cn.unwrap_or_default().to_string()
    };
    ChartPoint {
        step: st.step,
        progress_pct: (st.progress as f32 / max_p * 100.0).clamp(0.0, 100.0),
        quality_pct: (st.quality as f32 / max_q * 100.0).clamp(0.0, 100.0),
        winrate_pct: win_pct.clamp(0.0, 100.0),
        durability_pct: (f32::from(st.durability) / max_d * 100.0).clamp(0.0, 100.0),
        cp_pct: (f32::from(st.cp) / max_c * 100.0).clamp(0.0, 100.0),
        condition: st.condition,
        action_cn,
    }
}

pub(crate) fn upsert_chart_point(points: &mut Vec<ChartPoint>, pt: ChartPoint) {
    if let Some(last) = points.last_mut()
        && last.step == pt.step
    {
        *last = pt;
    } else {
        points.push(pt);
    }
}

/// Convert a parsed JSONL `CraftLogSession` into chart points using the exact same
/// terminal winrate / utility semantics as live capture and overlay sparkline.
#[cfg(test)]
pub fn chart_points_from_craft_log(session: &CraftLogSession) -> Vec<ChartPoint> {
    let mut pts: Vec<ChartPoint> = Vec::new();
    for snap in &session.snapshots {
        let spec = session.reconstruct_spec(snap);
        let mut st = snap.solver_input.state;
        st.step = snap.step;
        if let Some(p) = snap.observation.progress {
            st.progress = p.current;
        }
        if let Some(q) = snap.observation.quality {
            st.quality = q.current;
        }
        if let Some(d) = snap.observation.durability {
            st.durability = d.current.min(u32::from(u16::MAX)) as u16;
        }
        if let Some(c) = snap.observation.cp {
            st.cp = c.current.min(u32::from(u16::MAX)) as u16;
        }
        if let Some(cond) = snap.observation.condition {
            st.condition = cond;
        }
        let top1_win = snap.solver_output.as_ref().and_then(|o| {
            o.recommendations
                .first()
                .map(|r| r.max_quality_prob)
                .or(o.win_prob)
        });
        let top1_act = snap
            .solver_output
            .as_ref()
            .and_then(|o| o.recommendations.first())
            .map(|r| r.name_cn.as_str());
        let fallback_win = pts.last().map(|p| p.winrate_pct).or(Some(50.0));
        let pt = build_chart_point(&st, &spec, top1_win, top1_act, fallback_win);
        upsert_chart_point(&mut pts, pt);
    }

    if let Some(ref end) = session.end
        && matches!(
            end.outcome,
            CraftSessionOutcome::Completed | CraftSessionOutcome::Failed
        )
    {
        let spec = session
            .snapshots
            .last()
            .map(|s| session.reconstruct_spec(s))
            .unwrap_or_else(|| {
                let r = &session.start.recipe;
                let (quality_tiers, utility_weights) = infer_utility_profile(
                    r.max_quality,
                    r.target_quality,
                    r.is_expert,
                    r.is_collectable,
                    r.stellar_steady_hand_charges > 0,
                );
                ExpertRecipeSpec {
                    name_cn: r.name.clone(),
                    recipe_level: r.rlvl,
                    max_progress: r.max_progress,
                    max_quality: r.max_quality,
                    max_durability: r.max_durability,
                    base_progress: 1,
                    base_quality: 1,
                    req_craftsmanship: r.req_craftsmanship,
                    job_level: session.start.level,
                    max_cp: session.start.crafter_stats.max_cp,
                    is_expert: r.is_expert,
                    is_collectable: r.is_collectable,
                    manipulation_unlocked: session.start.crafter_stats.manipulation,
                    specialist: session.start.crafter_stats.specialist,
                    conditions: r.conditions.clone(),
                    recipe_id: r.recipe_id,
                    target_quality: r.target_quality,
                    recipe_job_level: 0,
                    stellar_steady_hand_charges: r.stellar_steady_hand_charges,
                    material_miracle_charges: 0,
                    match_source: r.detect_source.clone(),
                    splendorous_good_bonus: session.start.crafter_stats.splendorous_good_bonus,
                    quality_tiers,
                    utility_weights,
                }
            });
        let mut final_st = session
            .snapshots
            .last()
            .map(|s| s.solver_input.state)
            .unwrap_or_else(|| ExpertState::initial(&spec));
        final_st.step = end.total_steps;
        final_st.progress = end.final_progress;
        final_st.quality = end.final_quality;
        final_st.durability = end.final_durability;
        final_st.cp = end.final_cp;
        let fallback_win = Some(if end.outcome == CraftSessionOutcome::Completed {
            100.0
        } else {
            0.0
        });
        let pt = build_chart_point(&final_st, &spec, None, None, fallback_win);
        upsert_chart_point(&mut pts, pt);
    }

    pts
}

pub(crate) struct LiveOverlayBuildContext<'a> {
    pub live: &'a LiveCraftView,
    pub live_points: &'a [ChartPoint],
    pub dat_snapshot: Option<&'a FfxivProfileSnapshot>,
    pub selected_job: DoHJob,
    pub speed_mode: craft_rl::SpeedPreferenceMode,
    pub roi_calibration: CalibrationOffset,
    pub experimental_cosmic_mission_mode: bool,
    pub sim_mode: bool,
    pub overlay_cfg: &'a WorkerOverlayConfig,
    pub last_resolved_hud_dock_side: Option<ResolvedDockSide>,
}

pub(crate) fn compute_overlay_viewport_size(
    frame_size: Option<(u32, u32)>,
    dat_snapshot: Option<&FfxivProfileSnapshot>,
) -> (u32, u32) {
    if let Some((w, h)) = frame_size.filter(|&(w, h)| w > 0 && h > 0) {
        return (w, h);
    }
    if let Some(snap) = dat_snapshot {
        let screen_mode = snap
            .cfg
            .get("ScreenMode")
            .and_then(|v| v.trim().parse::<u32>().ok())
            .unwrap_or(snap.cfg.screen_mode);
        if screen_mode != 0 {
            let fw = snap
                .cfg
                .get("FullScreenWidth")
                .and_then(|v| v.trim().parse::<u32>().ok())
                .unwrap_or(0);
            let fh = snap
                .cfg
                .get("FullScreenHeight")
                .and_then(|v| v.trim().parse::<u32>().ok())
                .unwrap_or(0);
            if fw > 0 && fh > 0 {
                return (fw, fh);
            }
        }
        if snap.cfg.screen_width > 0 && snap.cfg.screen_height > 0 {
            return (snap.cfg.screen_width, snap.cfg.screen_height);
        }
    }
    (1920, 1080)
}

fn compute_stance_label_for_overlay(
    speed_mode: craft_rl::SpeedPreferenceMode,
    live: &LiveCraftView,
) -> String {
    match speed_mode {
        craft_rl::SpeedPreferenceMode::Auto => {
            if let Some(ref lbl) = live.auto_stance_label
                && !lbl.is_empty()
            {
                return lbl.clone();
            }
            let u = live.effective_speed_u.unwrap_or_else(|| {
                let win_prob = live
                    .top1()
                    .map(|r| r.win_prob)
                    .unwrap_or(0.5)
                    .clamp(0.0, 1.0);
                compute_auto_speed_pref(win_prob)
            });
            if u < 0.20 {
                "自动·求稳".to_string()
            } else if u < 0.65 {
                "自动·均衡".to_string()
            } else {
                "自动·提速".to_string()
            }
        }
        craft_rl::SpeedPreferenceMode::Manual(raw_u) => {
            let u = raw_u.clamp(0.0, 1.0);
            if u < 0.25 {
                "手动·求稳".to_string()
            } else if u < 0.70 {
                "手动·均衡".to_string()
            } else {
                "手动·极速".to_string()
            }
        }
    }
}

pub(crate) fn build_overlay_hud_snapshot_shared(
    ctx: &LiveOverlayBuildContext<'_>,
) -> ExpertHudSnapshot {
    let live = ctx.live;
    let cfg = ctx.overlay_cfg;
    let recs: Vec<ExpertHudRecommendation> = live
        .recommendations
        .iter()
        .map(|r| ExpertHudRecommendation {
            action: r.action,
            name_cn: r.name_cn.clone(),
            shortcut_label: r.keybind.clone(),
            hotbar_slot_rect: if cfg.overlay_layers.hotbar_highlight {
                r.hotbar_slot_rect
            } else {
                None
            },
            missing_from_hotbar: r.missing_from_hotbar,
            expected_quality: r.expected_quality,
            max_quality_prob: r.win_prob,
            completion_prob: r.completion_prob,
            visits: r.visits,
            policy_prior: r.policy_prior,
            delta_cp: r.delta_cp,
            delta_durability: r.delta_durability,
            strategy_tag: r.reason_tag.clone(),
        })
        .collect();

    let crafting_identified = live.is_crafting && live.recipe_identified;
    let sparkline = if crafting_identified {
        let progress_series: Vec<f32> = ctx
            .live_points
            .iter()
            .map(|p| p.progress_pct / 100.0)
            .collect();
        let quality_series: Vec<f32> = ctx
            .live_points
            .iter()
            .map(|p| p.quality_pct / 100.0)
            .collect();
        let winrate_series: Vec<f32> = ctx
            .live_points
            .iter()
            .map(|p| p.winrate_pct / 100.0)
            .collect();
        build_craft_sparkline(progress_series, quality_series, winrate_series)
    } else {
        None
    };

    let recipe_source_tag = if live.is_crafting {
        if live.recipe_identified {
            Some(format!("自动识别 · {}", live.recipe_category.label()))
        } else {
            Some("等待识别".to_string())
        }
    } else {
        None
    };

    let viewport_size = compute_overlay_viewport_size(live.frame_size, ctx.dat_snapshot);
    let action_contents_visible = live.cosmic_steady_hand_charges > 0
        || live.cosmic_steady_hand_max_charges > 0
        || live.material_miracle_charges > 0
        || live.material_miracle_max_charges > 0
        || live.recommendations.iter().any(|r| {
            matches!(
                r.action,
                ExpertAction::StellarSteadyHand | ExpertAction::MaterialMiracle
            )
        });
    let synthesis_rect = live.synthesis_window_rect.or_else(|| {
        ctx.dat_snapshot.and_then(|snap| {
            ffprofile::AddonGeometryProjector::new(
                &snap.addon,
                &snap.cfg,
                viewport_size,
                ctx.roi_calibration,
            )
            .with_buffer_to_game_scale(live.buffer_to_game_scale)
            .project_addon("Synthesis")
        })
    });
    let obstacle_rects = ctx
        .dat_snapshot
        .map(|snap| {
            collect_addon_hud_obstacles(
                snap,
                viewport_size,
                &ctx.roi_calibration,
                live.buffer_to_game_scale,
                live.character_panel_open,
                action_contents_visible,
            )
        })
        .unwrap_or_default();

    let dat_loaded = ctx.dat_snapshot.is_some() || ctx.sim_mode;
    ExpertHudSnapshot {
        recipe_name: if live.is_crafting {
            if live.recipe_identified {
                live.recipe_name.clone()
            } else {
                "正在识别配方…".to_string()
            }
        } else if !dat_loaded {
            "未配置 FF14 目录".to_string()
        } else {
            "等待制作".to_string()
        },
        recipe_source_tag,
        target_quality: (crafting_identified && live.target_quality > 0)
            .then_some(live.target_quality),
        warning_banner: crafting_identified
            .then(|| live.low_winrate_warning.clone())
            .flatten(),
        info_hint: if !dat_loaded {
            Some("未加载 FF14 角色配置目录 · 请在主窗口「设置」中指定".to_string())
        } else if live.is_crafting && !live.recipe_identified {
            Some("已检测到制作窗口，等待参数稳定以锁定配方".to_string())
        } else {
            (!live.is_crafting).then(|| live.window_status_text.clone())
        },
        is_casting_transition: live.is_settling,
        is_pending_solve: live.is_settling,
        casting_transition_badge: live.settling_detail.clone(),
        job: ctx.selected_job,
        monitoring: live.monitoring,
        is_crafting: live.is_crafting,
        dat_loaded,
        capture_latency_ms: live.capture_ms,
        step: live.is_crafting.then_some(live.step),
        durability: (live.is_crafting && live.durability.max > 0).then_some(live.durability),
        progress: (live.is_crafting && live.progress.max > 0).then_some(live.progress),
        quality: (live.is_crafting && live.quality.max > 0).then_some(live.quality),
        cp: live.is_crafting.then_some(live.cp),
        condition: live.is_crafting.then_some(live.condition),
        buff_capsules: live.active_buffs.clone(),
        recommendations: if live.is_settling || !crafting_identified {
            Vec::new()
        } else {
            recs
        },
        simulations: live.simulations,
        solve_elapsed_ms: live.solve_elapsed_ms.round() as u64,
        solve_elapsed_us: live.solve_elapsed_us,
        engine_badge: Some(live.engine_badge.clone()),
        stance_badge: cfg
            .supports_step_penalty_slider
            .then(|| compute_stance_label_for_overlay(ctx.speed_mode, live)),
        expected_remaining_steps: cfg
            .supports_expected_steps
            .then_some(live.expected_remaining_steps)
            .flatten(),
        win_prob: live
            .terminal_outcome
            .map(|t| t.win_prob)
            .or_else(|| live.top1().map(|r| r.win_prob)),
        in_deterministic_kill_zone: live.in_deterministic_kill_zone,
        anchor: cfg.overlay_anchor.to_hud_anchor(),
        margin: (cfg.overlay_margin_x, cfg.overlay_margin_y),
        show_hud_card: cfg.overlay_layers.craft_hud && cfg.hud_mode != HudMode::Hidden,
        show_hotbar_highlight: cfg.overlay_layers.hotbar_highlight,
        show_secondary_hotbar_highlight: cfg.overlay_show_secondary_highlight,
        hide_when_idle: cfg.overlay_hide_when_idle,
        compact_mode: cfg.overlay_compact_mode,
        show_sparkline: cfg.overlay_show_sparkline,
        sparkline,
        hud_mode: cfg.hud_mode,
        hud_dock_side: cfg.hud_dock_side,
        hud_free_anchor: cfg.hud_free_anchor,
        viewport_size,
        buffer_to_game_scale: live.buffer_to_game_scale,
        synthesis_rect,
        obstacle_rects,
        last_resolved_dock_side: ctx.last_resolved_hud_dock_side,
    }
}

pub(crate) fn build_live_overlay_scene_shared(
    ctx: &LiveOverlayBuildContext<'_>,
) -> (OverlayScene, Option<ResolvedDockSide>) {
    // Keep scene opacity at 1.0: global user opacity is applied exactly once by
    // `overlay_backend.set_opacity(config.overlay_opacity)` to prevent `opacity²` darkening.
    let mut scene = OverlayScene::new();
    let live = ctx.live;
    let cfg = ctx.overlay_cfg;
    let layers = cfg.overlay_layers;
    let frame_size = live.frame_size.unwrap_or((1920, 1080));
    let synthesis_open = live
        .last_observation
        .as_ref()
        .is_some_and(|o| o.window_open);
    let action_contents_visible = live.cosmic_duty_state.action_kind.is_some()
        || live.cosmic_steady_hand_charges > 0
        || live.cosmic_steady_hand_max_charges > 0
        || live.material_miracle_charges > 0
        || live.material_miracle_max_charges > 0
        || live.recommendations.iter().any(|r| {
            matches!(
                r.action,
                ExpertAction::StellarSteadyHand | ExpertAction::MaterialMiracle
            )
        });
    let duty_steady_hand_charges = if live.cosmic_duty_state.action_kind.is_some() {
        if ctx.experimental_cosmic_mission_mode
            && let Some(active_m) = live.cosmic_mission.state.active()
        {
            let max_charges = active_m
                .duty_charges_max_known
                .max(active_m.duty_initial_charges)
                .max(live.cosmic_duty_state.recipe_max_charges);
            let rem = if live.cosmic_duty_state.action_contents_exhausted {
                0
            } else {
                active_m.duty_charges_left
            };
            (max_charges > 0).then_some((rem, max_charges))
        } else {
            let max_charges = live.cosmic_duty_state.recipe_max_charges;
            (max_charges > 0).then(|| (live.cosmic_duty_state.effective_remaining(), max_charges))
        }
    } else if live.cosmic_steady_hand_max_charges > 0 {
        Some((
            live.cosmic_steady_hand_charges,
            live.cosmic_steady_hand_max_charges,
        ))
    } else if live.material_miracle_max_charges > 0 {
        Some((
            live.material_miracle_charges,
            live.material_miracle_max_charges,
        ))
    } else {
        None
    };
    let visibility = DebugOverlayWindowVisibility {
        synthesis_open,
        character_panel_open: live.character_panel_open,
        action_contents_visible,
        duty_action_layout_mode: live.duty_action_layout_mode,
        duty_steady_hand_charges,
    };
    let cp_reading = live
        .last_observation
        .as_ref()
        .and_then(|o| o.cp)
        .or_else(|| live.is_crafting.then_some(live.cp));
    let locked_synthesis_cal = if synthesis_open
        && let Some(locked_rect) = live.synthesis_window_rect
    {
        let (base_width, base_height) = ctx
            .dat_snapshot
            .and_then(|snap| snap.addon.get_by_name("Synthesis"))
            .map(|entry| {
                (
                    f32::from(entry.width.max(1)),
                    f32::from(entry.height.max(1)),
                )
            })
            .unwrap_or((476.0, 379.0));
        Some(WindowCalibration {
            origin_x: locked_rect.x,
            origin_y: locked_rect.y,
            eff_scale: (locked_rect.width / base_width + locked_rect.height / base_height) * 0.5,
            base_width,
            base_height,
        })
    } else {
        None
    };

    // 1. 调试层：严格遵循 `cfg.overlay_layers` 掩码按需构建；
    //    简洁模式下完全跳过 `LAYER_ADDON_LAYOUT` 与 `LAYER_VISION_ROIS`。
    if let Some(snap) = ctx.dat_snapshot {
        if layers.addon_layout {
            scene.extend_from(build_addon_layout_scene_with_visibility(
                snap,
                ctx.selected_job,
                frame_size,
                &ctx.roi_calibration,
                live.buffer_to_game_scale,
                synthesis_open
                    .then_some(live.synthesis_window_rect)
                    .flatten(),
                live.synthesis_relocation_offset,
                visibility,
            ));
        }
        if layers.vision_roi {
            scene.extend_from(build_auxiliary_vision_roi_scene(
                snap,
                frame_size,
                &ctx.roi_calibration,
                live.buffer_to_game_scale,
                synthesis_open,
                cp_reading,
                live.character_panel_open,
                live.last_character_stats.as_ref(),
            ));
        }
    }

    if layers.vision_roi
        && let Some(ref locked_cal) = locked_synthesis_cal
    {
        scene.extend_from(build_vision_roi_scene(
            locked_cal,
            &live.synthesis_rois,
            live.last_observation.as_ref(),
        ));
    }

    // 1b. 实验性宇宙探索调试框（仅在调试模式且开启实验性宇宙任务模式、非制作中绘制）
    if ctx.experimental_cosmic_mission_mode && layers.vision_roi && !synthesis_open {
        scene.extend_from(build_cosmic_windows_debug_scene(
            ctx.dat_snapshot,
            frame_size,
            &ctx.roi_calibration,
            live.buffer_to_game_scale,
            live.cosmic_windows_debug.as_ref(),
        ));
    }

    // 2. 共享关键识别框与实时读数层
    if layers.key_readings {
        let duty_rec_count = if cfg.overlay_show_secondary_highlight {
            2
        } else {
            1
        };
        let duty_action_recommended = live.recommendations.iter().take(duty_rec_count).any(|r| {
            matches!(
                r.action,
                ExpertAction::StellarSteadyHand | ExpertAction::MaterialMiracle
            )
        });
        scene.extend_from(build_key_readings_scene(&KeyReadingsInput {
            snapshot: ctx.dat_snapshot,
            frame_size,
            calibration: &ctx.roi_calibration,
            buffer_to_game_scale: live.buffer_to_game_scale,
            synthesis_calibration: locked_synthesis_cal.as_ref(),
            synthesis_rois: &live.synthesis_rois,
            observation: live.last_observation.as_ref(),
            cp_reading,
            action_contents_visible,
            duty_action_recommended,
            duty_action_layout_mode: live.duty_action_layout_mode,
            duty_steady_hand_charges,
            character_panel_open: live.character_panel_open,
            character_stats: live.last_character_stats.as_ref(),
        }));
    }

    // 3. 推荐决策 HUD 横条与下一步技能高亮层
    let mut resolved_side_out = None;
    if layers.craft_hud || layers.hotbar_highlight {
        let (copilot_scene, resolved_side) =
            build_expert_copilot_scene_with_placement(&build_overlay_hud_snapshot_shared(ctx));
        resolved_side_out = resolved_side;
        scene.extend_from(copilot_scene);
    }
    (scene, resolved_side_out)
}

/// Shared pure projection from [`RuntimeSamplePayload`] into [`LiveCraftView`] + chart points,
/// used identically by both `icexiv-live-worker` (direct background overlay push) and `AppState`
/// (main-window dashboard observer).
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_sample_to_live_view(
    live: &mut LiveCraftView,
    live_points: &mut Vec<ChartPoint>,
    last_chart_step_key: &mut Option<(u16, u32, u32)>,
    payload: &RuntimeSamplePayload,
    selected_job: DoHJob,
    effective_max_cp: u32,
    roi_calibration: CalibrationOffset,
    experimental_cosmic_mission_mode: bool,
    dat_snapshot: Option<&FfxivProfileSnapshot>,
) {
    live.cosmic_mission = if experimental_cosmic_mission_mode {
        payload.cosmic_mission_snapshot.clone()
    } else {
        CosmicMissionUiSnapshot::default()
    };
    live.cosmic_windows_debug = if experimental_cosmic_mission_mode {
        payload.cosmic_windows_debug.clone()
    } else {
        None
    };
    live.window_connected = true;
    live.window_temporarily_hidden = false;
    live.capture_backend_label = payload.backend_name.clone();
    live.capture_degraded = payload.capture_degraded.clone();
    live.capture_ms = Some(payload.capture_ms);
    live.frame_size = Some(payload.frame_size);
    live.raw_frame_size = payload.raw_frame_size;
    live.client_crop = payload.client_crop;
    live.buffer_to_game_scale = payload.buffer_to_game_scale;
    live.last_error = None;
    live.synthesis_window_rect = payload.synthesis_window_rect;
    live.synthesis_relocation_offset = payload.synthesis_relocation_offset;
    live.synthesis_rois = payload.synthesis_rois;
    live.character_panel_open = payload.character_panel_open;
    live.last_character_stats = payload.character_stats_reading.clone();
    live.duty_action_layout_mode = payload.duty_action_layout_mode;
    live.last_observation = Some(payload.observation.clone());
    live.session_phase = payload.session_snapshot.phase;

    if !payload.observation.window_open {
        if let Some((outcome, final_st)) = payload.finished_session
            && matches!(
                outcome,
                CraftSessionOutcome::Completed | CraftSessionOutcome::Failed
            )
        {
            let fallback_win = Some(if outcome == CraftSessionOutcome::Completed {
                100.0
            } else {
                0.0
            });
            let pt = build_chart_point(&final_st, &payload.spec, None, None, fallback_win);
            upsert_chart_point(live_points, pt);
        }

        live.is_crafting = false;
        live.is_settling = false;
        live.settling_detail = None;
        live.terminal_outcome = None;
        live.in_deterministic_kill_zone = false;
        live.expected_remaining_steps = None;
        live.recommendations.clear();
        live.low_winrate_warning = None;
        if payload.session_snapshot.phase == SessionPhase::Suspended {
            if payload.recipe_identified && payload.spec.max_progress > 0 {
                live.apply_identified_craft_telemetry(&payload.spec, &payload.tracked_state);
                live.cosmic_duty_state = payload.cosmic_duty_state;
                live.recipe_identified = true;
            }
            live.window_status_text = format!(
                "制作挂起 · 等待制作窗恢复 (#{})",
                live.step
                    .max(payload.session_snapshot.state.map_or(0, |s| s.step))
            );
        } else {
            live.recipe_identified = false;
            live.cosmic_duty_state = CosmicDutyCraftState::default();
            live.window_status_text = format!(
                "已连接 FF14（{}×{}）· 准备就绪",
                payload.frame_size.0, payload.frame_size.1
            );
            *last_chart_step_key = None;
        }
        return;
    }

    if !payload.recipe_identified {
        let has_core_reading =
            payload.observation.durability.is_some() || payload.observation.progress.is_some();
        if !live.is_crafting && !has_core_reading {
            live.is_crafting = false;
            live.recipe_identified = false;
            live.is_settling = false;
            live.settling_detail = None;
            live.terminal_outcome = None;
            live.in_deterministic_kill_zone = false;
            live.expected_remaining_steps = None;
            live.recommendations.clear();
            live.low_winrate_warning = None;
            live.window_status_text = format!(
                "已连接 FF14（{}×{} · {:.1}ms）· 正在识别配方",
                payload.frame_size.0, payload.frame_size.1, payload.capture_ms
            );
            return;
        }
        live.is_crafting = true;
        live.recipe_identified = false;
        live.is_settling = false;
        live.settling_detail = None;
        live.terminal_outcome = None;
        live.in_deterministic_kill_zone = false;
        live.window_status_text = format!(
            "已连接 FF14（{}×{} · {:.1}ms）· 正在识别配方",
            payload.frame_size.0, payload.frame_size.1, payload.capture_ms
        );
        live.recipe_id = None;
        live.item_icon_id = None;
        live.recipe_name = "正在识别配方…".to_string();
        live.cosmic_steady_hand_charges = 0;
        live.cosmic_steady_hand_max_charges = 0;
        live.material_miracle_charges = 0;
        live.material_miracle_max_charges = 0;
        live.cosmic_duty_state = CosmicDutyCraftState::default();
        live.step = payload.observation.step.unwrap_or(1);
        live.condition = payload
            .observation
            .condition
            .unwrap_or(CraftCondition::Normal);
        live.progress = payload.observation.progress.unwrap_or(ValuePair::new(0, 0));
        live.quality = payload.observation.quality.unwrap_or(ValuePair::new(0, 0));
        live.target_quality = live.quality.max;
        live.durability = payload
            .observation
            .durability
            .unwrap_or(ValuePair::new(0, 0));
        live.cp = payload
            .observation
            .cp
            .unwrap_or_else(|| ValuePair::new(effective_max_cp, effective_max_cp));
        live.active_buffs.clear();
        live.solve_elapsed_ms = 0.0;
        live.solve_elapsed_us = 0;
        live.simulations = 0;
        live.expected_remaining_steps = None;
        live.recommendations.clear();
        live.low_winrate_warning = None;
        return;
    }

    let st = payload.tracked_state;
    let spec = &payload.spec;
    live.is_crafting = true;
    live.recipe_identified = true;
    live.is_settling = payload.casting_transition.is_casting_transition;
    live.settling_detail = payload.casting_transition.badge_detail.clone();
    live.terminal_outcome = LiveTerminalOutcome::from_state(&st, spec);
    live.window_status_text = format!(
        "已连接 FF14（{}×{} · {:.1}ms）",
        payload.frame_size.0, payload.frame_size.1, payload.capture_ms
    );
    live.apply_identified_craft_telemetry(spec, &st);
    live.cosmic_duty_state = payload.cosmic_duty_state;

    let dat_loaded = dat_snapshot.is_some();
    let dispatch_table = dat_snapshot.map(|snap| {
        SkillDispatchTable::build_with_scale_and_duty_mode(
            selected_job,
            snap,
            payload.frame_size,
            roi_calibration,
            payload.buffer_to_game_scale,
            live.duty_action_layout_mode,
        )
    });
    if let Some(ref out) = payload.solve_output {
        live.in_deterministic_kill_zone = out.in_deterministic_kill_zone;
        live.engine_badge = if out.auto_stance_label.contains("Hybrid") {
            "Hybrid-v2".to_string()
        } else {
            out.engine_used.short_badge().to_string()
        };
        live.solve_elapsed_us = out.elapsed_us;
        live.solve_elapsed_ms = if out.elapsed_us > 0 {
            out.elapsed_us as f32 / 1000.0
        } else {
            out.elapsed_ms as f32
        };
        live.simulations = out.simulations;
        live.effective_speed_u = Some(out.effective_speed_pref);
        live.auto_stance_label =
            (!out.auto_stance_label.is_empty()).then(|| out.auto_stance_label.clone());
        live.expected_remaining_steps = out.expected_remaining_steps;

        live.recommendations = out
            .recommendations
            .iter()
            .take(3)
            .map(|r| {
                let (kb, rect) = resolve_action_keybind_and_rect(r.action, dispatch_table.as_ref());
                let missing_from_hotbar = dat_loaded && kb.is_none();
                RecommendationView {
                    action: r.action,
                    name_cn: r.name_cn.clone(),
                    keybind: kb,
                    hotbar_slot_rect: rect,
                    missing_from_hotbar,
                    reason_tag: r.strategy_tag.clone(),
                    win_prob: r.max_quality_prob,
                    expected_quality: r.expected_quality,
                    completion_prob: r.completion_prob,
                    visits: r.visits,
                    policy_prior: r.policy_prior,
                    delta_cp: r.delta_cp,
                    delta_durability: r.delta_durability,
                    expected_remaining_steps: r.expected_remaining_steps,
                }
            })
            .collect();

        let top1_p_full = out
            .recommendations
            .first()
            .map(|r| r.max_quality_prob.max(out.win_prob))
            .unwrap_or(out.win_prob);
        let top1_comp = out
            .recommendations
            .first()
            .map(|r| r.completion_prob)
            .unwrap_or(out.predicted_completion_prob);
        live.low_winrate_warning = evaluate_low_winrate_alert(
            st.step,
            spec.max_quality > 0,
            out.in_deterministic_kill_zone,
            top1_p_full,
            top1_comp,
        )
        .map(|a| a.message);
    } else {
        live.recommendations.clear();
        live.low_winrate_warning = None;
        live.in_deterministic_kill_zone = false;
        live.expected_remaining_steps = None;
    }

    if !live.is_settling {
        let live_top1_win = live
            .top1()
            .map(|r| r.win_prob)
            .or_else(|| payload.solve_output.as_ref().map(|o| o.win_prob));
        let live_top1_act = live.top1().map(|r| r.name_cn.as_str());
        let spliced = chart_points_from_session_snapshot(
            &payload.session_snapshot,
            spec,
            live_top1_win,
            live_top1_act,
        );
        if !spliced.is_empty() {
            *live_points = spliced;
            *last_chart_step_key = Some((st.step, st.progress, st.quality));
        }
    }
}

struct HistoryPersistJob {
    db: Arc<HistoryDb>,
    header: HistoryCrafterHeader,
    new_sessions: Vec<(String, NewHistorySession)>,
    ops: Vec<SessionPersistOp>,
    retention: RetentionPolicy,
    display_limit: usize,
    notify_telemetry: bool,
}

struct HistoryPersistDone {
    touched_db: bool,
    finalized_any: bool,
    notify_telemetry: bool,
    stats: Option<HistoryStorageStats>,
    recent: Option<Vec<HistorySessionSummary>>,
}

enum HistoryPersistCmd {
    Persist(Box<HistoryPersistJob>),
    Flush(Sender<()>),
    Shutdown,
}

/// Lightweight lazy background SQLite writer thread keeping `history.db` disk I/O off the UI thread.
struct HistoryPersistWorker {
    cmd_tx: Option<Sender<HistoryPersistCmd>>,
    done_rx: Option<Receiver<HistoryPersistDone>>,
    handle: Option<JoinHandle<()>>,
    wake_ctx: Arc<Mutex<Option<egui::Context>>>,
}

impl Drop for HistoryPersistWorker {
    fn drop(&mut self) {
        self.shutdown();
    }
}

impl HistoryPersistWorker {
    fn new() -> Self {
        Self {
            cmd_tx: None,
            done_rx: None,
            handle: None,
            wake_ctx: Arc::new(Mutex::new(None)),
        }
    }

    fn set_wake_ctx(&self, ctx: egui::Context) {
        if let Ok(mut guard) = self.wake_ctx.lock() {
            *guard = Some(ctx);
        }
    }

    fn ensure_started(&mut self) {
        if self.cmd_tx.is_some() {
            return;
        }
        let (cmd_tx, cmd_rx) = mpsc::channel::<HistoryPersistCmd>();
        let (done_tx, done_rx) = mpsc::channel::<HistoryPersistDone>();
        let wake_ctx = Arc::clone(&self.wake_ctx);
        if let Ok(handle) = thread::Builder::new()
            .name("icexiv-history-writer".to_string())
            .spawn(move || {
                while let Ok(cmd) = cmd_rx.recv() {
                    match cmd {
                        HistoryPersistCmd::Persist(job) => {
                            let done = execute_history_persist_job_sync(&job);
                            let _ = done_tx.send(done);
                            if let Ok(guard) = wake_ctx.lock()
                                && let Some(ref ctx) = *guard
                            {
                                ctx.request_repaint();
                            }
                        }
                        HistoryPersistCmd::Flush(ack) => {
                            let _ = ack.send(());
                        }
                        HistoryPersistCmd::Shutdown => break,
                    }
                }
            })
        {
            self.cmd_tx = Some(cmd_tx);
            self.done_rx = Some(done_rx);
            self.handle = Some(handle);
        }
    }

    fn enqueue(&mut self, job: HistoryPersistJob) {
        self.ensure_started();
        if let Some(ref tx) = self.cmd_tx
            && tx.send(HistoryPersistCmd::Persist(Box::new(job))).is_err()
        {
            self.cmd_tx = None;
        }
    }

    fn drain_done(&self) -> Vec<HistoryPersistDone> {
        let mut out = Vec::new();
        if let Some(ref rx) = self.done_rx {
            while let Ok(item) = rx.try_recv() {
                out.push(item);
            }
        }
        out
    }

    fn flush(&self) {
        if let Some(ref tx) = self.cmd_tx {
            let (ack_tx, ack_rx) = mpsc::channel();
            if tx.send(HistoryPersistCmd::Flush(ack_tx)).is_ok() {
                let _ = ack_rx.recv_timeout(Duration::from_secs(5));
            }
        }
    }

    fn shutdown(&mut self) {
        if let Some(tx) = self.cmd_tx.take() {
            let _ = tx.send(HistoryPersistCmd::Shutdown);
        }
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

fn execute_history_persist_job_sync(job: &HistoryPersistJob) -> HistoryPersistDone {
    let mut touched_db = false;
    let mut finalized_any = false;

    for op in &job.ops {
        match op {
            SessionPersistOp::Begin {
                session_id,
                steps,
                final_progress,
                final_quality,
                total_steps,
                ..
            } => {
                let converted = AppState::convert_session_steps(steps);
                if let Some((_, new_sess)) =
                    job.new_sessions.iter().find(|(id, _)| id == session_id)
                    && job.db.begin_session(new_sess).is_ok()
                {
                    let _ = job.db.update_session_progress(
                        session_id,
                        &HistoryProgressUpdate {
                            steps: &converted,
                            final_progress: *final_progress,
                            final_quality: *final_quality,
                            total_steps: *total_steps,
                        },
                    );
                    touched_db = true;
                }
            }
            SessionPersistOp::UpsertStep {
                session_id,
                steps,
                final_progress,
                final_quality,
                total_steps,
            } => {
                let converted = AppState::convert_session_steps(steps);
                let _ = job
                    .db
                    .update_session_crafter_header(session_id, &job.header);
                if job
                    .db
                    .update_session_progress(
                        session_id,
                        &HistoryProgressUpdate {
                            steps: &converted,
                            final_progress: *final_progress,
                            final_quality: *final_quality,
                            total_steps: *total_steps,
                        },
                    )
                    .is_ok()
                {
                    touched_db = true;
                }
            }
            SessionPersistOp::Finalize {
                session_id,
                outcome,
                ended_at,
                steps,
                final_progress,
                final_quality,
                total_steps,
                ..
            } => {
                let converted = AppState::convert_session_steps(steps);
                let _ = job
                    .db
                    .update_session_crafter_header(session_id, &job.header);
                let hist_outcome = match outcome {
                    SessionTerminalKind::Completed => HistoryOutcome::Completed,
                    SessionTerminalKind::Broken => HistoryOutcome::Broken,
                    SessionTerminalKind::Aborted => HistoryOutcome::Aborted,
                };
                if job
                    .db
                    .finish_session(
                        session_id,
                        hist_outcome,
                        *ended_at,
                        &HistoryProgressUpdate {
                            steps: &converted,
                            final_progress: *final_progress,
                            final_quality: *final_quality,
                            total_steps: *total_steps,
                        },
                        &job.retention,
                    )
                    .is_ok()
                {
                    touched_db = true;
                    finalized_any = true;
                }
            }
        }
    }

    let (stats, recent) = if touched_db {
        let _ = job
            .db
            .prune_expired_aborted(unix_now_secs(), telemetry::ABORTED_PRUNE_AGE_SECS);
        (
            Some(job.db.visible_storage_stats().unwrap_or_default()),
            Some(
                job.db
                    .list_recent_visible_sessions(job.display_limit.max(30))
                    .unwrap_or_default(),
            ),
        )
    } else {
        (None, None)
    };

    HistoryPersistDone {
        touched_db,
        finalized_any,
        notify_telemetry: job.notify_telemetry,
        stats,
        recent,
    }
}

pub(crate) fn resolve_action_keybind_and_rect(
    action: ExpertAction,
    table: Option<&SkillDispatchTable>,
) -> (Option<String>, Option<PixelRect>) {
    let Some(t) = table else {
        return (None, None);
    };
    match t.get(action) {
        ActionDispatch::Keybind {
            shortcut,
            bar,
            projected_rect,
            ..
        } => {
            let visible_rect = if *bar == 255 || t.is_hotbar_hud_visible(*bar) {
                *projected_rect
            } else {
                None
            };
            (Some(shortcut.to_string()), visible_rect)
        }
        ActionDispatch::HotbarClick {
            bar: 255,
            slot,
            projected_rect,
        } => (Some(format!("特殊{}", slot + 1)), Some(*projected_rect)),
        ActionDispatch::HotbarClick {
            bar,
            slot,
            projected_rect,
        } => (
            Some(format!("栏{}-{}", bar + 1, slot + 1)),
            Some(*projected_rect),
        ),
        ActionDispatch::Missing => (None, None),
    }
}

fn audit_v1_model_info() -> ActiveModelInfo {
    ActiveModelInfo {
        id: "craft-rl-v1".to_string(),
        display_name: "Craft RL v1 (H=192/3B · 38 动作)".to_string(),
        version: "v1".to_string(),
        abi_version: 1,
        feature_dim: 128,
        action_dim: 38,
        value_heads: 8,
        hidden_dim: 192,
        num_res_blocks: 3,
        param_count: 257_518,
        size_bytes: 522_032,
        sha256_verified: true,
        sha256_short: "89c2706bff04".to_string(),
        loaded_in_memory: true,
        path: None,
        capabilities: ModelCapabilities::from_icxv_abi_version(1),
    }
}

fn audit_sample_manifest() -> ModelManifest {
    ModelManifest {
        schema_version: 1,
        generated_at: "2026-12-28T00:00:00Z".to_string(),
        base_mirrors: Default::default(),
        default_model_id: "craft-rl-v1".to_string(),
        models: vec![
            ModelEntry {
                id: "craft-rl-v1".to_string(),
                version: "v1".to_string(),
                display_name: "Craft RL v1 (H=192/3B · 38 动作)".to_string(),
                summary: Some("通用模型：支持 38 动作与全版本配方。".to_string()),
                notes_url: Some("https://craft.icexiv.top/docs/models/v1".to_string()),
                released_at: "2026-12-28T00:00:00Z".to_string(),
                abi_version: 1,
                format: "icxv".to_string(),
                arch: ModelArch {
                    feature_dim: 128,
                    hidden_dim: 192,
                    num_res_blocks: 3,
                    action_dim: 38,
                    value_heads: 8,
                    param_count: 257_518,
                },
                capabilities: ModelCapabilities::from_icxv_abi_version(1),
                sha256: "89c2706bff044cdb38f8a70aff5123ea63cb18fae8145d5271f05e482261bf3a".to_string(),
                fnv1a_64: Some("0521ad1744f066ce".to_string()),
                size_bytes: 522_032,
                filename: "craft-rl-v1.icxv".to_string(),
                urls: ModelUrls {
                    cn_cdn: Some(
                        "https://cdn.icexiv.top/releases/icexiv-craft/model-v1/craft-rl-v1.icxv"
                            .to_string(),
                    ),
                    github_release: Some(
                        "https://github.com/icexiv/icexiv-craft/releases/download/model-v1/craft-rl-v1.icxv"
                            .to_string(),
                    ),
                },
                benchmarks: ModelBenchmarks::default(),
                min_app_version: "0.2.0".to_string(),
                deprecated: false,
            },
            ModelEntry {
                id: "craft-rl-v1-compat".to_string(),
                version: "v1-1220".to_string(),
                display_name: "Craft RL v1 兼容档（仅基础能力）".to_string(),
                summary: Some("能力裁剪兼容测试样例。".to_string()),
                notes_url: None,
                released_at: "2026-12-20T00:00:00Z".to_string(),
                abi_version: 1,
                format: "icxv".to_string(),
                arch: ModelArch {
                    feature_dim: 128,
                    hidden_dim: 192,
                    num_res_blocks: 3,
                    action_dim: 38,
                    value_heads: 8,
                    param_count: 257_518,
                },
                capabilities: ModelCapabilities::new([
                    ModelCapability::ExpertPuct,
                    ModelCapability::Splendorous175,
                ]),
                sha256: "89c2706bff044cdb38f8a70aff5123ea63cb18fae8145d5271f05e482261bf3a".to_string(),
                fnv1a_64: Some("0521ad1744f066ce".to_string()),
                size_bytes: 522_032,
                filename: "craft-rl-v1-compat.icxv".to_string(),
                urls: ModelUrls {
                    cn_cdn: None,
                    github_release: None,
                },
                benchmarks: ModelBenchmarks::default(),
                min_app_version: "0.2.0".to_string(),
                deprecated: true,
            },
        ],
    }
}

type SamplePointRow = (u16, f32, f32, f32, f32, f32, CraftCondition, &'static str);

fn audit_waterway_curve() -> Vec<ChartPoint> {
    let raw: &[SamplePointRow] = &[
        (
            1,
            0.0,
            0.0,
            86.0,
            100.0,
            100.0,
            CraftCondition::Normal,
            "坚信",
        ),
        (
            2,
            24.0,
            0.0,
            87.5,
            83.3,
            99.2,
            CraftCondition::Malleable,
            "崇敬",
        ),
        (
            3,
            52.0,
            0.0,
            91.2,
            66.7,
            96.8,
            CraftCondition::Normal,
            "高速制作",
        ),
        (
            4,
            60.8,
            0.0,
            90.4,
            50.0,
            96.8,
            CraftCondition::Pliant,
            "掌握",
        ),
        (
            5,
            60.8,
            0.0,
            92.8,
            50.0,
            90.5,
            CraftCondition::Normal,
            "长期俭约",
        ),
        (
            6,
            60.8,
            8.2,
            91.9,
            50.0,
            81.2,
            CraftCondition::Good,
            "集中加工",
        ),
        (
            7,
            60.8,
            17.5,
            93.4,
            41.7,
            78.8,
            CraftCondition::Normal,
            "改革",
        ),
        (
            8,
            60.8,
            25.0,
            92.6,
            50.0,
            76.4,
            CraftCondition::Sturdy,
            "坯料加工",
        ),
        (
            9,
            60.8,
            36.2,
            94.1,
            41.7,
            71.2,
            CraftCondition::Centered,
            "仓促",
        ),
        (
            10,
            60.8,
            42.8,
            93.5,
            41.7,
            71.2,
            CraftCondition::GoodOmen,
            "精修",
        ),
        (
            11,
            60.8,
            42.8,
            95.0,
            91.7,
            59.7,
            CraftCondition::Good,
            "集中加工",
        ),
        (
            12,
            60.8,
            50.6,
            94.8,
            83.3,
            57.3,
            CraftCondition::Primed,
            "改革",
        ),
        (
            13,
            60.8,
            55.3,
            93.9,
            66.7,
            58.4,
            CraftCondition::Normal,
            "俭约加工",
        ),
        (
            14,
            60.8,
            55.3,
            94.2,
            58.3,
            58.4,
            CraftCondition::Sturdy,
            "坯料加工",
        ),
    ];
    raw.iter()
        .map(|&(step, prog, qual, win, dur, cp, cond, act)| ChartPoint {
            step,
            progress_pct: prog,
            quality_pct: qual,
            winrate_pct: win,
            durability_pct: dur,
            cp_pct: cp,
            condition: cond,
            action_cn: act.to_string(),
        })
        .collect()
}

/// Splice committed append-only decision steps + in-memory `pending_state` from `SessionSnapshot`
/// into live chart points (1-to-1 aligned, zero same-step overwrite for 0-step skills).
fn chart_points_from_session_snapshot(
    snap: &SessionSnapshot,
    spec: &ExpertRecipeSpec,
    live_top1_win: Option<f32>,
    live_top1_act: Option<&str>,
) -> Vec<ChartPoint> {
    let max_p = spec.max_progress.max(1) as f32;
    let has_quality_goal = spec.max_quality > 0 || spec.target_quality.is_some_and(|q| q > 0);
    let max_q = spec
        .target_quality
        .filter(|&q| q > 0)
        .unwrap_or(spec.max_quality)
        .max(1) as f32;
    let max_d = spec.max_durability.max(1) as f32;
    let max_c = spec.max_cp.max(1) as f32;

    let mut pts = Vec::with_capacity(snap.committed_steps.len() + 1);
    let mut last_win = 50.0_f32;

    for s in &snap.committed_steps {
        let win_pct = s
            .winrate
            .or_else(|| s.top3.first().map(|a| a.winrate))
            .map(|w| (w * 100.0).clamp(0.0, 100.0))
            .unwrap_or(last_win);
        last_win = win_pct;
        let action_cn = if s.is_terminal {
            if s.durability == 0 && s.progress < spec.max_progress {
                "制作失败（炸炉）".to_string()
            } else if has_quality_goal
                && s.quality >= spec.target_quality.unwrap_or(spec.max_quality)
            {
                "制作完成（满品）".to_string()
            } else {
                "制作完成".to_string()
            }
        } else {
            match (s.inferred_action, s.inferred_action_confidence) {
                (Some(act), Some(SessionActionConfidence::Guessed)) => {
                    format!("{}?", act.name_cn())
                }
                (Some(act), _) => act.name_cn().to_string(),
                (None, _) => "—".to_string(),
            }
        };
        pts.push(ChartPoint {
            step: s.step,
            progress_pct: (s.progress as f32 / max_p * 100.0).clamp(0.0, 100.0),
            quality_pct: if has_quality_goal {
                (s.quality as f32 / max_q * 100.0).clamp(0.0, 100.0)
            } else {
                0.0
            },
            winrate_pct: win_pct,
            durability_pct: (f32::from(s.durability) / max_d * 100.0).clamp(0.0, 100.0),
            cp_pct: (f32::from(s.cp) / max_c * 100.0).clamp(0.0, 100.0),
            condition: s.condition,
            action_cn,
        });
    }

    if let Some(ref pending) = snap.pending_state {
        let pending_win = live_top1_win.or(pending.winrate);
        let fallback = (!pts.is_empty()).then_some(last_win);
        pts.push(build_chart_point(
            &pending.state,
            spec,
            pending_win,
            live_top1_act,
            fallback,
        ));
    }

    pts
}

/// Convert a hydrated `HistorySessionRecord` (decompressed from `history.db` `trace_gz`)
/// into pure-vector Go-style `ChartPoint`s for instant replay (preserving every `seq` row
/// including same-`craft_step` 0-step actions and standalone terminal rows).
pub fn chart_points_from_history_session(rec: &HistorySessionRecord) -> Vec<ChartPoint> {
    if rec.steps.is_empty() {
        return Vec::new();
    }
    let max_step_prog = rec.steps.iter().map(|s| s.progress).max().unwrap_or(0);
    let max_p = rec
        .max_progress
        .max(rec.final_progress)
        .max(max_step_prog)
        .max(1) as f32;
    let has_quality_goal = rec.max_quality > 0 || rec.target_quality.is_some_and(|q| q > 0);
    let max_q = rec
        .target_quality
        .filter(|&q| q > 0)
        .unwrap_or(rec.max_quality)
        .max(1) as f32;
    let max_step_dur = rec.steps.iter().map(|s| s.durability).max().unwrap_or(0);
    let max_d = rec.max_durability.max(max_step_dur).max(1) as f32;
    let max_step_cp = rec.steps.iter().map(|s| s.cp).max().unwrap_or(0);
    let max_c = rec.cp.max(max_step_cp).max(1) as f32;

    let mut ordered: Vec<(usize, &HistoryStep)> = rec.steps.iter().enumerate().collect();
    if ordered
        .windows(2)
        .any(|w| w[1].1.effective_seq(w[1].0) < w[0].1.effective_seq(w[0].0))
    {
        ordered.sort_by_key(|&(idx, s)| s.effective_seq(idx));
    }

    let goal_q = rec
        .target_quality
        .filter(|&q| q > 0)
        .unwrap_or(rec.max_quality);
    let mut last_win = 50.0_f32;
    let mut pts: Vec<ChartPoint> = Vec::with_capacity(ordered.len());
    for (_, s) in ordered {
        let win_pct = s
            .effective_winrate()
            .map(|w| (w * 100.0).clamp(0.0, 100.0))
            .unwrap_or(last_win);
        last_win = win_pct;
        let action_cn = if s.is_terminal {
            match rec.outcome {
                HistoryOutcome::Broken => "制作失败（炸炉）".to_string(),
                HistoryOutcome::Completed if goal_q > 0 && s.quality >= goal_q => {
                    "制作完成（满品）".to_string()
                }
                HistoryOutcome::Completed => "制作完成".to_string(),
                HistoryOutcome::Aborted => "制作中断".to_string(),
                HistoryOutcome::OcrLost => "识别断开".to_string(),
                HistoryOutcome::InProgress => "进行中".to_string(),
            }
        } else {
            match (s.inferred_action, s.inferred_action_confidence) {
                (Some(act), Some(ActionConfidence::Guessed)) => format!("{}?", act.name_cn()),
                (Some(act), _) => act.name_cn().to_string(),
                (None, _) => "—".to_string(),
            }
        };
        let quality_pct = if has_quality_goal {
            (s.quality as f32 / max_q * 100.0).clamp(0.0, 100.0)
        } else {
            0.0
        };
        pts.push(ChartPoint {
            step: s.step,
            progress_pct: (s.progress as f32 / max_p * 100.0).clamp(0.0, 100.0),
            quality_pct,
            winrate_pct: win_pct,
            durability_pct: (f32::from(s.durability) / max_d * 100.0).clamp(0.0, 100.0),
            cp_pct: (f32::from(s.cp) / max_c * 100.0).clamp(0.0, 100.0),
            condition: s.condition,
            action_cn,
        });
    }
    pts
}

/// Extract a readable short suffix (last 5 chars) from an `FFXIV_CHR...` directory ID.
pub fn short_char_tail(id: &str) -> String {
    let chars: Vec<char> = id.chars().collect();
    if chars.len() > 5 {
        let tail: String = chars[chars.len() - 5..].iter().collect();
        format!("…{tail}")
    } else {
        id.to_string()
    }
}

/// Format a character profile chip label with 1-based index, short ID tail, and last active date.
pub fn format_character_button_label(idx: usize, ch: &CharacterDir) -> String {
    let tail = short_char_tail(&ch.id);
    if let Some(secs) = ch
        .modified
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_secs() as i64)
    {
        let full_ts = format_history_timestamp(secs);
        let date_only = full_ts.split(' ').next().unwrap_or(&full_ts);
        format!("角色 {} ({tail}) · {date_only} 活跃", idx + 1)
    } else {
        format!("角色 {} ({tail})", idx + 1)
    }
}

/// Format a Unix epoch timestamp (seconds) as a compact `MM-DD HH:MM` local-friendly (+08:00) string
/// with zero external date-time crate dependency.
pub fn format_history_timestamp(unix_secs: i64) -> String {
    let local = unix_secs.saturating_add(8 * 3600);
    let days = local.div_euclid(86_400);
    let secs_of_day = local.rem_euclid(86_400);
    let hour = secs_of_day / 3600;
    let minute = (secs_of_day % 3600) / 60;

    // Howard Hinnant's civil_from_days algorithm
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    format!("{month:02}-{day:02} {hour:02}:{minute:02}")
}

fn populate_audit_history_db(db: &HistoryDb) {
    let unlimited = RetentionPolicy {
        enabled: true,
        max_days: None,
        max_mb: None,
    };
    let mk_session = |id: &str,
                      started_at: i64,
                      recipe_id: u32,
                      recipe_name: &str,
                      max_p: u32,
                      max_q: u32,
                      target_q: Option<u32>,
                      max_d: u16| NewHistorySession {
        id: id.to_string(),
        report_uuid: None,
        started_at,
        recipe_id: Some(recipe_id),
        recipe_name: recipe_name.to_string(),
        conditions_flag: 0b11_1111_0011,
        rlvl: 776,
        is_expert: true,
        is_collectable: false,
        splendorous_175: false,
        cosmic_steady_hand_charges: 0,
        material_miracle_charges: 0,
        initial_quality: 0,
        max_progress: max_p,
        max_quality: max_q,
        target_quality: target_q,
        max_durability: max_d,
        goal_mode: TelemetryGoalMode::HardThreshold,
        collectible_thresholds: {
            let tq = target_q.unwrap_or(max_q);
            [tq, tq, tq]
        },
        job_id: DoHJob::Wvr.class_job_id(),
        job_level: 100,
        craftsmanship: 5634,
        control: 5629,
        cp: 764,
        specialist: true,
        available_actions_mask: 0x3F_FFFF_FFFF,
        model_id: "craft-rl-v1".to_string(),
        model_abi: 5,
        model_sha256: "c9c7585772ba".to_string(),
        engine: ExpertSolverEngine::default_for_weights(true)
            .short_badge()
            .to_string(),
        solver_mode: TelemetrySolverMode::RlPuct,
        solver_strategy: TelemetrySolverStrategy::Auto,
        speed_pref: 0.48,
        budget_ms: crate::runtime::DEFAULT_RL_SOLVER_BUDGET_MS as u32,
        solver_threads: crate::runtime::DEFAULT_SOLVER_THREADS as u8,
        cpu_isa: current_telemetry_cpu_isa(),
        app_version: env!("CARGO_PKG_VERSION").to_string(),
        platform: current_platform_slug(),
    };

    // 1. Most recent: Full-quality 18-step completion of Waterway Component
    type AuditStepRow = (u16, u32, u32, u16, u16, CraftCondition, ExpertAction, f32);
    let full_curve: &[AuditStepRow] = &[
        (
            1,
            0,
            0,
            60,
            764,
            CraftCondition::Normal,
            ExpertAction::MuscleMemory,
            0.86,
        ),
        (
            2,
            2700,
            0,
            50,
            758,
            CraftCondition::Malleable,
            ExpertAction::Veneration,
            0.88,
        ),
        (
            3,
            5850,
            0,
            40,
            740,
            CraftCondition::Normal,
            ExpertAction::RapidSynthesis,
            0.91,
        ),
        (
            4,
            6840,
            0,
            30,
            740,
            CraftCondition::Pliant,
            ExpertAction::Manipulation,
            0.90,
        ),
        (
            5,
            6840,
            0,
            30,
            692,
            CraftCondition::Normal,
            ExpertAction::WasteNot2,
            0.92,
        ),
        (
            6,
            6840,
            2600,
            30,
            622,
            CraftCondition::Good,
            ExpertAction::PreciseTouch,
            0.93,
        ),
        (
            7,
            6840,
            5600,
            25,
            604,
            CraftCondition::Normal,
            ExpertAction::Innovation,
            0.94,
        ),
        (
            8,
            6840,
            8900,
            30,
            586,
            CraftCondition::Sturdy,
            ExpertAction::PreparatoryTouch,
            0.95,
        ),
        (
            9,
            6840,
            12600,
            25,
            546,
            CraftCondition::Centered,
            ExpertAction::HastyTouch,
            0.94,
        ),
        (
            10,
            6840,
            15200,
            25,
            546,
            CraftCondition::GoodOmen,
            ExpertAction::MasterMend,
            0.95,
        ),
        (
            11,
            6840,
            15200,
            55,
            458,
            CraftCondition::Good,
            ExpertAction::PreciseTouch,
            0.96,
        ),
        (
            12,
            6840,
            19800,
            50,
            440,
            CraftCondition::Primed,
            ExpertAction::Innovation,
            0.97,
        ),
        (
            13,
            6840,
            23200,
            40,
            422,
            CraftCondition::Robust,
            ExpertAction::PrudentTouch,
            0.96,
        ),
        (
            14,
            6840,
            26800,
            35,
            397,
            CraftCondition::Sturdy,
            ExpertAction::PreparatoryTouch,
            0.98,
        ),
        (
            15,
            6840,
            29400,
            30,
            357,
            CraftCondition::Normal,
            ExpertAction::GreatStrides,
            0.99,
        ),
        (
            16,
            6840,
            29400,
            30,
            325,
            CraftCondition::Good,
            ExpertAction::ByregotsBlessing,
            1.00,
        ),
        (
            17,
            6840,
            31520,
            20,
            301,
            CraftCondition::Normal,
            ExpertAction::Groundwork,
            1.00,
        ),
        (
            18,
            9400,
            31520,
            15,
            283,
            CraftCondition::Normal,
            ExpertAction::CarefulSynthesis,
            1.00,
        ),
    ];
    // Build complete 18-turn `(s_t, a_t)` trajectory + 0-step same-craft_step `seq` row +
    // Exact / Guessed? / None confidence levels + standalone `is_terminal = true` outcome row.
    let mut steps_full: Vec<HistoryStep> = Vec::with_capacity(full_curve.len() + 2);
    // seq=1, step=#1: 0-step QuickInnovation (Exact) before step=#1 MuscleMemory (seq=2, step=#1)
    steps_full.push(HistoryStep {
        seq: 1,
        step: 1,
        dt: 0,
        condition: CraftCondition::Normal,
        progress: 0,
        quality: 0,
        durability: 60,
        cp: 764,
        buffs_mask: 0,
        physics_residual_ok: true,
        inferred_action: Some(ExpertAction::QuickInnovation),
        inferred_action_confidence: Some(ActionConfidence::Exact),
        action_succeeded: Some(true),
        is_terminal: false,
        terminal_inferred: false,
        mode: Some("auto".to_string()),
        speed_pref: Some(0.48),
        top3: vec![HistoryTopAction {
            action: ExpertAction::QuickInnovation,
            winrate: 0.90,
            expected_quality: 31520,
            completion_prob: 0.99,
        }],
        winrate: Some(0.90),
        root_u: Some(0.90),
        root_est_steps: Some(18.0),
        solve_ms: Some(19.2),
        solve_sims: Some(2080),
    });
    for (i, &(st, p, q, d, cp, cond, act, win)) in full_curve.iter().enumerate() {
        let seq = (steps_full.len() + 1) as u16;
        // Showcase all 3 honest confidence states on realistic turns:
        // - turn #7 (idx 6): tied failed 0-CP guess -> `Guessed` (`仓促?`)
        // - turn #11 (idx 10): unresolved step -> `None` (`—`, hover shows recommended skill)
        // - all other turns: `Exact` (`技能名`)
        let (inferred_action, inferred_action_confidence) = if i == 6 {
            (
                Some(ExpertAction::HastyTouch),
                Some(ActionConfidence::Guessed),
            )
        } else if i == 10 {
            (None, None)
        } else {
            (Some(act), Some(ActionConfidence::Exact))
        };
        steps_full.push(HistoryStep {
            seq,
            step: st,
            dt: ((i + 1) as u32) * 2300,
            condition: cond,
            progress: p,
            quality: q,
            durability: d,
            cp,
            buffs_mask: 0,
            physics_residual_ok: i != 10,
            inferred_action,
            inferred_action_confidence,
            action_succeeded: inferred_action.map(|_| i != 6),
            is_terminal: false,
            terminal_inferred: false,
            mode: Some("auto".to_string()),
            speed_pref: Some(0.48),
            top3: vec![HistoryTopAction {
                action: act,
                winrate: win,
                expected_quality: 31520,
                completion_prob: 0.99,
            }],
            winrate: Some(win),
            root_u: Some(win),
            root_est_steps: Some((18usize.saturating_sub(i)) as f32),
            solve_ms: Some(19.8),
            solve_sims: Some(2160),
        });
    }
    // Final standalone terminal outcome entry (`is_terminal = true`, `inferred_action = None`)
    let term_seq = (steps_full.len() + 1) as u16;
    steps_full.push(HistoryStep {
        seq: term_seq,
        step: 19,
        dt: (term_seq as u32) * 2300,
        condition: CraftCondition::Normal,
        progress: 11250,
        quality: 31520,
        durability: 10,
        cp: 276,
        buffs_mask: 0,
        physics_residual_ok: true,
        inferred_action: None,
        inferred_action_confidence: None,
        action_succeeded: None,
        is_terminal: true,
        terminal_inferred: false,
        mode: None,
        speed_pref: None,
        top3: Vec::new(),
        winrate: Some(1.0),
        root_u: Some(1.0),
        root_est_steps: Some(0.0),
        solve_ms: None,
        solve_sims: None,
    });
    let _ = db.insert_completed_session(
        &mk_session(
            "audit_sess_04",
            1_798_218_600,
            38251,
            "损毁的水道部件",
            11250,
            31520,
            Some(31500),
            60,
        ),
        HistoryOutcome::Completed,
        1_798_218_648,
        &steps_full,
        11250,
        31520,
        19,
        &unlimited,
    );

    // 2. Completed mid-craft join record (`中途`: joined from step #8, clean thereafter)
    let partial_curve: &[AuditStepRow] = &[
        (
            8,
            7850,
            10400,
            20,
            543,
            CraftCondition::Normal,
            ExpertAction::MasterMend,
            0.69,
        ),
        (
            9,
            7850,
            10400,
            50,
            455,
            CraftCondition::Normal,
            ExpertAction::Innovation,
            0.66,
        ),
        (
            10,
            7850,
            13600,
            45,
            437,
            CraftCondition::Good,
            ExpertAction::PreciseTouch,
            0.74,
        ),
        (
            11,
            7850,
            17200,
            35,
            419,
            CraftCondition::Normal,
            ExpertAction::PrudentTouch,
            0.64,
        ),
        (
            12,
            7850,
            19500,
            30,
            394,
            CraftCondition::Normal,
            ExpertAction::GreatStrides,
            0.52,
        ),
        (
            13,
            7850,
            21400,
            20,
            338,
            CraftCondition::Normal,
            ExpertAction::ByregotsBlessing,
            0.35,
        ),
        (
            14,
            8900,
            21400,
            15,
            314,
            CraftCondition::Normal,
            ExpertAction::CarefulSynthesis,
            0.22,
        ),
        (
            15,
            9400,
            21400,
            10,
            307,
            CraftCondition::Normal,
            ExpertAction::BasicSynthesis,
            0.10,
        ),
    ];
    let mut steps_partial: Vec<HistoryStep> = partial_curve
        .iter()
        .enumerate()
        .map(|(i, &(st, p, q, d, cp, cond, act, win))| HistoryStep {
            seq: (i + 1) as u16,
            step: st,
            dt: (i as u32) * 2300,
            condition: cond,
            progress: p,
            quality: q,
            durability: d,
            cp,
            buffs_mask: 0,
            physics_residual_ok: true,
            inferred_action: Some(act),
            inferred_action_confidence: Some(ActionConfidence::Exact),
            action_succeeded: Some(true),
            is_terminal: false,
            terminal_inferred: false,
            mode: Some("auto".to_string()),
            speed_pref: Some(0.48),
            top3: vec![HistoryTopAction {
                action: act,
                winrate: win,
                expected_quality: 21400,
                completion_prob: 0.99,
            }],
            winrate: Some(win),
            root_u: Some(win),
            root_est_steps: Some((8usize.saturating_sub(i)) as f32),
            solve_ms: Some(19.4),
            solve_sims: Some(2040),
        })
        .collect();
    steps_partial.push(HistoryStep {
        seq: (steps_partial.len() + 1) as u16,
        step: 16,
        dt: 20_000,
        condition: CraftCondition::Normal,
        progress: 9800,
        quality: 21400,
        durability: 10,
        cp: 307,
        buffs_mask: 0,
        physics_residual_ok: true,
        inferred_action: None,
        inferred_action_confidence: None,
        action_succeeded: None,
        is_terminal: true,
        terminal_inferred: false,
        mode: None,
        speed_pref: None,
        top3: Vec::new(),
        winrate: Some(0.0),
        root_u: Some(0.0),
        root_est_steps: Some(0.0),
        solve_ms: None,
        solve_sims: None,
    });
    let _ = db.insert_completed_session(
        &mk_session(
            "audit_sess_03",
            1_798_217_400,
            36405,
            "无人机用的微型齿轮",
            9800,
            26000,
            Some(24500),
            60,
        ),
        HistoryOutcome::Completed,
        1_798_217_442,
        &steps_partial,
        9800,
        21400,
        16,
        &unlimited,
    );

    // 3. Broken with step gap + closed-window inferred terminal (`不完整`)
    let mut broken_steps: Vec<HistoryStep> = steps_full[1..5]
        .iter()
        .chain(steps_full[7..9].iter())
        .cloned()
        .enumerate()
        .map(|(i, mut s)| {
            s.seq = (i + 1) as u16;
            s
        })
        .collect();
    broken_steps.push(HistoryStep {
        seq: (broken_steps.len() + 1) as u16,
        step: 9,
        dt: 21_000,
        condition: CraftCondition::Normal,
        progress: 6840,
        quality: 12600,
        durability: 0,
        cp: 420,
        buffs_mask: 0,
        physics_residual_ok: true,
        inferred_action: None,
        inferred_action_confidence: None,
        action_succeeded: None,
        is_terminal: true,
        terminal_inferred: true,
        mode: None,
        speed_pref: None,
        top3: Vec::new(),
        winrate: Some(0.0),
        root_u: Some(0.0),
        root_est_steps: Some(0.0),
        solve_ms: None,
        solve_sims: None,
    });
    let _ = db.insert_completed_session(
        &mk_session(
            "audit_sess_02",
            1_798_215_900,
            38251,
            "损毁的水道部件",
            11250,
            31520,
            Some(31500),
            60,
        ),
        HistoryOutcome::Broken,
        1_798_215_928,
        &broken_steps,
        6840,
        12600,
        9,
        &unlimited,
    );
}

fn is_retention_days_stricter(current: Option<u32>, next: Option<u32>) -> bool {
    match (current, next) {
        (_, None) => false,
        (None, Some(_)) => true,
        (Some(cur), Some(nxt)) => nxt < cur,
    }
}

fn is_retention_mb_stricter(current: Option<u32>, next: Option<u32>) -> bool {
    match (current, next) {
        (_, None) => false,
        (None, Some(_)) => true,
        (Some(cur), Some(nxt)) => nxt < cur,
    }
}

pub(crate) fn current_telemetry_cpu_isa() -> TelemetryCpuIsa {
    match craft_rl::simd_ops::detected_simd_isa() {
        craft_rl::simd_ops::SimdIsa::Avx512 => TelemetryCpuIsa::Avx512,
        craft_rl::simd_ops::SimdIsa::Avx2 => TelemetryCpuIsa::Avx2,
        craft_rl::simd_ops::SimdIsa::Sse2 => TelemetryCpuIsa::Sse2,
        craft_rl::simd_ops::SimdIsa::Neon => TelemetryCpuIsa::Neon,
        craft_rl::simd_ops::SimdIsa::Scalar => TelemetryCpuIsa::Scalar,
    }
}

pub(crate) fn should_run_startup_updater_cleanup(
    isolated_mode: bool,
    sim_mode: bool,
    is_cargo_test: bool,
) -> bool {
    !isolated_mode && !sim_mode && !is_cargo_test
}

pub(crate) fn resolve_startup_history_db(
    open_result: Result<(HistoryDb, Option<HistoryRecoveryNotice>), String>,
) -> (Arc<HistoryDb>, Option<String>, bool) {
    match open_result {
        Ok((db, None)) => (Arc::new(db), None, true),
        Ok((db, Some(notice))) => {
            let backup_name = notice
                .backup_path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| notice.backup_path.display().to_string());
            tracing::warn!(
                backup_path = %notice.backup_path.display(),
                reason = %notice.reason,
                "corrupt history.db recovered at startup; surfacing UI status notice"
            );
            (
                Arc::new(db),
                Some(format!(
                    "历史数据库已损坏，已备份至 {backup_name} 并重建空库"
                )),
                true,
            )
        }
        Err(err) => {
            tracing::error!(
                error = %err,
                "failed to open or recover default history.db; falling back to volatile in-memory database"
            );
            let db = HistoryDb::open_in_memory().expect("open volatile in-memory history fallback");
            (
                Arc::new(db),
                Some(format!(
                    "历史数据库打开失败，本次暂以内存模式运行（记录不会落盘）：{err}"
                )),
                false,
            )
        }
    }
}

/// Normalize a persisted `last_seen_changelog_version` token for comparison.
pub(crate) fn normalize_seen_changelog_version(raw: &str) -> String {
    let trimmed = raw.trim();
    trimmed
        .strip_prefix('v')
        .or_else(|| trimmed.strip_prefix('V'))
        .unwrap_or(trimmed)
        .trim()
        .to_ascii_lowercase()
}

/// Build the canonical version token persisted in `config.last_seen_changelog_version`:
/// - Stable builds: `"0.1.1"` (leading `v` stripped)
/// - Rolling dev builds (`dev-build` / `dev` / `nightly`): includes short commit or build number
///   so upgrading between dev builds also lights up the unread changelog indicator.
pub(crate) fn changelog_version_token_for_identity(identity: &BuildIdentity) -> String {
    let ver = identity.version.trim();
    let is_rolling_dev = matches!(ver, "dev-build" | "dev" | "nightly")
        || ver.starts_with("dev-")
        || ver.starts_with("nightly");
    if is_rolling_dev {
        if let Some(short) = crate::app_meta::identity_commit_short(identity) {
            return format!("{ver}:{short}");
        }
        if let Some(build) = identity.build {
            return format!("{ver}:#{build}");
        }
        return ver.to_string();
    }
    ver.strip_prefix('v')
        .or_else(|| ver.strip_prefix('V'))
        .unwrap_or(ver)
        .trim()
        .to_string()
}

/// Apply the startup unread-changelog policy on `config.last_seen_changelog_version`.
///
/// Returns `true` when the caller should persist the initialized baseline to disk:
/// - Launched via self-updater (`updated_from_present == true`): ensures unread indicator lights up.
/// - Fresh first-time install (`ConfigLoadOrigin::Missing` without `updated_from`): initializes
///   `last_seen_changelog_version` to the current running version so first-run users do not see a
///   spurious "just updated" red dot, and asks caller to persist the baseline.
/// - Existing user config (`ConfigLoadOrigin::Loaded`): leaves stored value untouched so legacy
///   configs (`None`) and older versions (`Some(old)`) both trigger the red dot until opened.
/// - Empty / corrupt / unreadable config: initializes in memory without overwriting disk.
pub(crate) fn apply_startup_changelog_seen_policy(
    config: &mut AppConfig,
    origin: ConfigLoadOrigin,
    current_token: &str,
    updated_from_present: bool,
) -> bool {
    if updated_from_present {
        if config
            .last_seen_changelog_version
            .as_deref()
            .is_some_and(|seen| {
                normalize_seen_changelog_version(seen)
                    == normalize_seen_changelog_version(current_token)
            })
        {
            config.last_seen_changelog_version = None;
        }
        return false;
    }

    match origin {
        ConfigLoadOrigin::Missing => {
            config.last_seen_changelog_version = Some(current_token.to_string());
            true
        }
        ConfigLoadOrigin::Loaded => false,
        ConfigLoadOrigin::Empty | ConfigLoadOrigin::Corrupt | ConfigLoadOrigin::ReadFailed => {
            config.last_seen_changelog_version = Some(current_token.to_string());
            false
        }
    }
}

pub(crate) fn build_startup_notice_banner(
    config_load_warning: Option<ConfigLoadWarning>,
    history_startup_notice: Option<String>,
    updated_from: Option<String>,
) -> Option<NoticeBanner> {
    let mut errors = Vec::new();
    if let Some(warn) = config_load_warning {
        errors.push(warn.message);
    }
    if let Some(msg) = history_startup_notice {
        errors.push(msg);
    }
    if !errors.is_empty() {
        Some(NoticeBanner::error(errors.join("；")))
    } else {
        updated_from.map(|v| NoticeBanner::info(format!("已从 v{v} 更新至当前版本")))
    }
}

pub(crate) fn derive_telemetry_goal_mode(
    spec: &ExpertRecipeSpec,
    collectible_goal_mode: CollectibleGoalMode,
) -> TelemetryGoalMode {
    let tiers = spec.effective_quality_tiers();
    let weights = spec.effective_utility_weights();
    if weights.w_hq > 1e-5 {
        return TelemetryGoalMode::StandardHq;
    }
    let max_weighted_q = (0..3)
        .filter(|&k| weights.w_tiers[k] > 1e-5)
        .map(|k| tiers[k])
        .max()
        .unwrap_or(0);
    if max_weighted_q == 0 {
        return TelemetryGoalMode::PureCompletion;
    }
    let positive_tiers = weights.w_tiers.iter().filter(|&&w| w > 1e-5).count();
    if spec.is_collectable || positive_tiers >= 2 || tiers[0] < tiers[2] {
        match collectible_goal_mode {
            CollectibleGoalMode::TopTier => TelemetryGoalMode::TopTier,
            CollectibleGoalMode::MultiTier => TelemetryGoalMode::MultiTier,
        }
    } else {
        TelemetryGoalMode::HardThreshold
    }
}

#[cfg(test)]
mod dat_reload_tests {
    use super::*;
    use ffprofile::{ControlDat, ControlMode, FileTimestamps};
    use icexiv_data::dat::{AddonData, CommonDat, FfxivCfg, HotbarData, KeybindData};

    fn make_test_snapshot(char_id: &str, width: u32, hotbar_disp: u16) -> FfxivProfileSnapshot {
        let cfg = FfxivCfg {
            screen_width: width,
            screen_height: 1080,
            ..Default::default()
        };
        FfxivProfileSnapshot {
            config_dir: PathBuf::from("/tmp/ffxiv_cfg_test"),
            character_id: char_id.to_string(),
            character_dir: PathBuf::from(format!("/tmp/ffxiv_cfg_test/{char_id}")),
            cfg,
            common: CommonDat::default(),
            hotbar: HotbarData::default(),
            keybind: KeybindData::default(),
            addon: AddonData::default(),
            control_mode: ControlMode::KeyboardMouse,
            control0: Some(ControlDat::with_hotbar_disp(hotbar_disp)),
            control1: None,
            gearset: None,
            file_timestamps: FileTimestamps::default(),
            loaded_at: std::time::SystemTime::now(),
        }
    }

    #[test]
    fn apply_dat_reloaded_updates_snapshot_without_bumping_rev_and_ignores_stale_character() {
        let mut state = AppState::audit_live_state(false, false);
        let initial = make_test_snapshot("FFXIV_CHR0000000000000001", 1920, 0x0003);
        state.dat_snapshot = Some(initial);
        state.live.frame_size = None;
        state.rebuild_dat_diagnostics();
        let rev_before = state.dat_snapshot_rev;
        assert!(state.dat_status_summary.contains("1920×1080"));

        // 1. Hot-reload for the active character updates snapshot & diagnostics without bumping rev.
        let updated = make_test_snapshot("FFXIV_CHR0000000000000001", 2560, 0x03FF);
        state.apply_dat_reloaded(updated);
        assert_eq!(state.dat_snapshot_rev, rev_before);
        assert_eq!(state.dat_snapshot.as_ref().unwrap().cfg.screen_width, 2560);
        assert_eq!(
            state
                .dat_snapshot
                .as_ref()
                .unwrap()
                .control0
                .as_ref()
                .and_then(|c| c.hotbar_disp),
            Some(0x03FF)
        );
        assert!(state.dat_status_summary.contains("2560×1080"));

        // 2. Stale hot-reload from a different character is safely ignored.
        let stale_other = make_test_snapshot("FFXIV_CHR0000000000000002", 1280, 0x0001);
        state.apply_dat_reloaded(stale_other);
        assert_eq!(state.dat_snapshot_rev, rev_before);
        assert_eq!(
            state.dat_snapshot.as_ref().unwrap().character_id,
            "FFXIV_CHR0000000000000001"
        );
        assert_eq!(state.dat_snapshot.as_ref().unwrap().cfg.screen_width, 2560);
    }

    #[test]
    fn gearset_main_hand_resolution_priority_unsynced_and_manual_override() {
        let mut state = AppState::audit_live_idle_state(false);
        state.config.selected_job = DoHJob::Wvr;
        state.auto_splendorous_jobs.clear();
        state.config.active_profile_mut().splendorous_good_bonus = false;

        // 1. Synced GEARSET.DAT with Cosmic Stage 17 WVR tool (49153 = 超空间缝针, 1.75×)
        state.attach_synthetic_gearset(DoHJob::Wvr, 49_153, false, false);
        let r1 = state.resolve_main_hand();
        assert!(r1.effective_175);
        assert_eq!(r1.source, GoodMultiplierSource::GearsetAuto);
        assert_eq!(r1.gearset_detected_175, Some(true));
        assert_eq!(r1.weapon_name.as_deref(), Some("超空间缝针"));
        assert!(r1.icon_id.is_some_and(|id| id > 0));
        assert!(state.effective_profile().splendorous_good_bonus);

        // 2. Manual override Force150 ALWAYS wins over synced 1.75× GEARSET.DAT
        state.update(Message::SetGoodMultiplierOverride(
            GoodMultiplierOverride::Force150,
        ));
        let r2 = state.resolve_main_hand();
        assert!(!r2.effective_175);
        assert_eq!(r2.source, GoodMultiplierSource::ManualOverride);
        assert_eq!(r2.gearset_detected_175, Some(true));
        assert!(!state.effective_profile().splendorous_good_bonus);

        // 3. Reverting to Auto restores synced 1.75× GEARSET.DAT immediately
        state.update(Message::SetGoodMultiplierOverride(
            GoodMultiplierOverride::Auto,
        ));
        assert!(state.effective_profile().splendorous_good_bonus);
        assert_eq!(
            state.resolve_main_hand().source,
            GoodMultiplierSource::GearsetAuto
        );

        // 4. Unsynced GEARSET.DAT (has_unsaved_changes=true) preserves existing multiplier (1.75×)
        //    without forcibly overwriting and surfaces GearsetUnsynced
        state.attach_synthetic_gearset(DoHJob::Wvr, 38_720, true, false);
        let r4 = state.resolve_main_hand();
        assert!(
            r4.effective_175,
            "unsynced gearset must NOT forcibly overwrite previously known multiplier"
        );
        assert_eq!(r4.source, GoodMultiplierSource::GearsetUnsynced);
        assert_eq!(
            r4.gearset_unsynced,
            Some(GearsetUnsyncedReason::UnsavedChanges)
        );

        // 5. Hot-reload via apply_dat_reloaded to synced 1.50× tool (38720 = 卓越缝针) clears stale
        //    mid-craft detection, drops multiplier to 1.50×, and bumps solver_rev!
        state.auto_splendorous_jobs.insert(DoHJob::Wvr);
        let mut reloaded_snap = state.dat_snapshot.clone().expect("snap");
        let mut gs150 = GearsetData {
            current_gearset_index: 0,
            has_unsaved_changes: false,
            ..Default::default()
        };
        gs150.entries[0].id = 0;
        gs150.entries[0].class_job_id = DoHJob::Wvr.class_job_id();
        gs150.entries[0].flags = GEARSET_FLAG_EXISTS;
        gs150.entries[0].items[0].item_id = 38_720; // Splendorous Stage 1 WVR (1.50×)
        reloaded_snap.gearset = Some(gs150);

        let solver_rev_before = state.solver_rev;
        state.apply_dat_reloaded(reloaded_snap);
        assert_ne!(state.solver_rev, solver_rev_before);
        let r5 = state.resolve_main_hand();
        assert!(!r5.effective_175);
        assert_eq!(r5.source, GoodMultiplierSource::GearsetAuto);
        assert_eq!(r5.gearset_detected_175, Some(false));
        assert!(r5.weapon_name.is_some());
        assert!(!state.auto_splendorous_jobs.contains(&DoHJob::Wvr));

        // 6. Active gearset belonging to a different job (CRP=8 while selected_job=WVR=13) -> JobMismatch
        state.attach_synthetic_gearset(DoHJob::Crp, 49_148, false, false);
        let r6 = state.resolve_main_hand();
        assert!(!r6.effective_175);
        assert_eq!(r6.source, GoodMultiplierSource::GearsetUnsynced);
        assert_eq!(
            r6.gearset_unsynced,
            Some(GearsetUnsyncedReason::JobMismatch {
                gearset_class_job_id: DoHJob::Crp.class_job_id()
            })
        );

        // 7. Mid-craft Good-orb numerical fallback still self-corrects while gearset is unsynced!
        state.auto_splendorous_jobs.insert(DoHJob::Wvr);
        let r7 = state.resolve_main_hand();
        assert!(r7.effective_175);
        assert_eq!(r7.source, GoodMultiplierSource::InCraftDetected);
        assert!(r7.gearset_unsynced.is_some());

        // 8. Manual Force150 beats even mid-craft detection; Force175 beats synced 1.50×!
        state.update(Message::SetGoodMultiplierOverride(
            GoodMultiplierOverride::Force150,
        ));
        assert!(!state.resolve_main_hand().effective_175);
        assert_eq!(
            state.resolve_main_hand().source,
            GoodMultiplierSource::ManualOverride
        );

        state.attach_synthetic_gearset(DoHJob::Wvr, 38_720, false, false);
        state.update(Message::SetGoodMultiplierOverride(
            GoodMultiplierOverride::Force175,
        ));
        assert!(state.resolve_main_hand().effective_175);
        assert_eq!(
            state.resolve_main_hand().source,
            GoodMultiplierSource::ManualOverride
        );

        // 9. current_gearset_index == 0xFF -> NoActiveGearset
        state.update(Message::ResetManualStatsOverride);
        state.attach_synthetic_gearset(DoHJob::Wvr, 49_153, false, true);
        let r9 = state.resolve_main_hand();
        assert_eq!(r9.source, GoodMultiplierSource::GearsetUnsynced);
        assert_eq!(
            r9.gearset_unsynced,
            Some(GearsetUnsyncedReason::NoActiveGearset)
        );
    }

    #[test]
    fn good_multiplier_override_persists_in_temp_config_and_migrates_legacy_splendorous() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "icexiv_good_mult_override_cfg_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).expect("create temp dir");
        let cfg_path = tmp_dir.join("config.json");

        let mut cfg = AppConfig::default();
        cfg.set_good_multiplier_override(DoHJob::Wvr, GoodMultiplierOverride::Force150);
        cfg.set_good_multiplier_override(DoHJob::Crp, GoodMultiplierOverride::Force175);
        cfg.save_to(&cfg_path).expect("save config");

        let (loaded, warn) = AppConfig::load_from_with_report(&cfg_path);
        assert!(warn.is_none());
        assert_eq!(
            loaded.good_multiplier_override(DoHJob::Wvr),
            GoodMultiplierOverride::Force150
        );
        assert_eq!(
            loaded.good_multiplier_override(DoHJob::Crp),
            GoodMultiplierOverride::Force175
        );
        assert_eq!(
            loaded.good_multiplier_override(DoHJob::Cul),
            GoodMultiplierOverride::Auto
        );

        // Legacy config without `good_multiplier_overrides` migrates manual splendorous=true -> Force175
        let legacy_path = tmp_dir.join("legacy_config.json");
        std::fs::write(
            &legacy_path,
            r#"{
                "schema_version": 1,
                "selected_job": "Wvr",
                "manual_stats_overrides": {
                    "Wvr": { "level": 100, "craftsmanship": 5600, "control": 5600, "cp": 760, "splendorous_good_bonus": true },
                    "Bsm": { "level": 100, "craftsmanship": 5600, "control": 5600, "cp": 760, "splendorous_good_bonus": false }
                }
            }"#,
        )
        .expect("write legacy");
        let (migrated, warn2) = AppConfig::load_from_with_report(&legacy_path);
        assert!(warn2.is_none());
        assert_eq!(
            migrated.good_multiplier_override(DoHJob::Wvr),
            GoodMultiplierOverride::Force175
        );
        assert_eq!(
            migrated.good_multiplier_override(DoHJob::Bsm),
            GoodMultiplierOverride::Auto
        );
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn async_apply_staged_update_is_non_blocking_guards_reentry_and_handles_results() {
        let tmp_dir =
            std::env::temp_dir().join(format!("icexiv_async_apply_update_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).expect("create temp dir");

        let mut state = AppState::new_isolated(None);
        state.config_path = tmp_dir.join("config.json");
        state.mark_config_dirty();

        // Bind a local API server on an ephemeral loopback port to verify teardown frees it.
        let api = LocalApiServer::start(0).expect("start ephemeral local api");
        state.local_api_server = Some(Arc::new(api));

        // Use a non-existent extracted_dir so the background thread fails fast without touching
        // any real executable on disk.
        let missing_extracted = tmp_dir.join("missing_extracted");
        state.staged_update = Some(StagedUpdate {
            version: "0.2.0".to_string(),
            archive_path: tmp_dir.join("pkg.tar.gz"),
            extracted_dir: missing_extracted,
            archive_format: "tar.gz".to_string(),
            source: UpdaterMirror::CnCdn,
        });
        state.updater_state = UpdaterUiState::Staged {
            version: "0.2.0".to_string(),
            sha256_verified: true,
        };
        state.confirm_apply_update = true;

        // 1. Simulate active monitoring before applying update; triggering ConfirmApplyStagedUpdate
        //    records `was_monitoring`, stops monitoring, flushes config, releases local_api,
        //    and transitions to Applying without blocking.
        state.live.monitoring = true;
        state.update(Message::ConfirmApplyStagedUpdate);
        assert!(
            matches!(
                state.updater_state,
                UpdaterUiState::Applying { ref version } if version == "0.2.0"
            ),
            "expected Applying state immediately after confirm, got {:?}",
            state.updater_state
        );
        assert!(!state.confirm_apply_update);
        assert!(!state.should_exit_for_update);
        assert!(
            !state.live.monitoring,
            "monitoring must be stopped during Applying"
        );
        assert!(
            state.update_apply_was_monitoring,
            "previous monitoring state must be recorded for failure recovery"
        );
        assert!(
            state.local_api_server.is_none(),
            "local_api_server must be stopped and released before applying update"
        );
        assert!(
            state.config_path.is_file(),
            "pending config save must be flushed before applying update"
        );
        assert!(state.has_pending_update());
        assert_eq!(state.current_update_id().as_deref(), Some("0.2.0"));

        // 2. Re-entrant ConfirmApplyStagedUpdate, ToggleMonitoring, and ToggleLocalApi(true)
        //    while Applying are all ignored cleanly.
        state.update(Message::ConfirmApplyStagedUpdate);
        assert!(matches!(
            state.updater_state,
            UpdaterUiState::Applying { .. }
        ));
        state.update(Message::ToggleMonitoring);
        assert!(
            !state.live.monitoring,
            "starting monitoring must be blocked while Applying"
        );
        state.update(Message::ToggleLocalApi(true));
        assert!(
            state.local_api_server.is_none(),
            "enabling local API must be blocked while Applying"
        );

        // 3. Poll until the background apply thread delivers its error event, restores Staged,
        //    and resumes monitoring because `update_apply_was_monitoring` was true.
        let ctx = egui::Context::default();
        let wait_start = Instant::now();
        while matches!(state.updater_state, UpdaterUiState::Applying { .. })
            && wait_start.elapsed() < Duration::from_secs(3)
        {
            state.poll_net_events(&ctx);
            thread::sleep(Duration::from_millis(5));
        }
        assert!(
            matches!(
                state.updater_state,
                UpdaterUiState::Staged { ref version, sha256_verified: true } if version == "0.2.0"
            ),
            "failed apply must restore Staged state for retry, got {:?}",
            state.updater_state
        );
        assert!(
            state.apply_update_error.is_some(),
            "failed apply must surface readable error"
        );
        assert!(!state.should_exit_for_update);
        assert!(
            state.live.monitoring,
            "failed apply must restore monitoring when it was active beforehand"
        );
        assert!(!state.update_apply_was_monitoring);
        state.stop_monitoring();

        // 4. Simulated UpdateApplyFinished(Ok(plan)) in isolated_mode flushes config and stays alive.
        state.updater_state = UpdaterUiState::Applying {
            version: "0.2.0".to_string(),
        };
        state.push_test_net_event(NetEvent::UpdateApplyFinished(Ok(RelaunchPlan {
            executable: tmp_dir.join("fake-new-exe"),
            args: vec!["--updated-from".to_string(), "0.1.3".to_string()],
        })));
        state.poll_net_events(&ctx);
        assert!(!state.should_exit_for_update);
        assert!(matches!(
            state.updater_state,
            UpdaterUiState::Staged { ref version, .. } if version == "0.2.0"
        ));

        // 5. Simulated UpdateApplyFinished(Ok(plan)) when real spawn_relaunch fails MUST enter
        //    RelaunchFailed (never falling back to Staged), preserve the RelaunchPlan, and retry
        //    ONLY via spawn_relaunch without re-running binary replacement even if staged_update is None.
        let missing_bin_plan = RelaunchPlan {
            executable: tmp_dir.join("definitely_nonexistent_icexiv_relaunch_bin"),
            args: vec!["--updated-from".to_string(), "0.1.3".to_string()],
        };
        state.isolated_mode = false;
        state.config.local_api_enabled = false;
        state.updater_state = UpdaterUiState::Applying {
            version: "0.2.0".to_string(),
        };
        state.push_test_net_event(NetEvent::UpdateApplyFinished(Ok(missing_bin_plan.clone())));
        state.poll_net_events(&ctx);
        assert!(!state.should_exit_for_update);
        assert!(state.update_card_force_open);
        assert!(
            matches!(
                &state.updater_state,
                UpdaterUiState::RelaunchFailed { version, plan, error }
                    if version == "0.2.0" && *plan == missing_bin_plan && !error.is_empty()
            ),
            "spawn failure after disk swap must enter RelaunchFailed preserving plan, got {:?}",
            state.updater_state
        );
        // Monitoring and Local API stay locked after disk replacement while waiting to relaunch.
        state.update(Message::ToggleMonitoring);
        assert!(!state.live.monitoring);
        state.update(Message::ToggleLocalApi(true));
        assert!(state.local_api_server.is_none());

        // Clear staged_update so any accidental re-run of apply_staged_with_config would fail with
        // missing staged update; retrying in RelaunchFailed must invoke spawn_relaunch(&plan) only
        // and never transition back into Applying or Staged.
        state.staged_update = None;
        state.update(Message::ConfirmApplyStagedUpdate);
        assert!(
            matches!(
                &state.updater_state,
                UpdaterUiState::RelaunchFailed { version, plan, .. }
                    if version == "0.2.0" && *plan == missing_bin_plan
            ),
            "retry from RelaunchFailed must stay in RelaunchFailed with preserved plan, got {:?}",
            state.updater_state
        );
        state.isolated_mode = true;

        // 6. prepare_for_exit() is idempotent and flushes config + shuts down subsystems cleanly.
        state.mark_config_dirty();
        state.prepare_for_exit();
        state.prepare_for_exit();
        assert!(!state.live.monitoring);
        assert!(state.local_api_server.is_none());

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn exit_disconnect_persists_without_triggering_telemetry_upload() {
        let mut state = AppState::new_isolated(None);
        state.config.history_enabled = true;

        // Point telemetry at a local TCP listener that counts any connection attempts.
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind listener");
        listener.set_nonblocking(true).expect("nonblocking");
        let addr = listener.local_addr().expect("local_addr");
        let tele_cfg = TelemetryConfig {
            opt_in: true,
            allow_insecure_http: true,
            endpoint_override: Some(format!("http://{addr}/api/telemetry")),
            ..TelemetryConfig::default()
        };
        state.telemetry =
            TelemetryManager::new(Arc::clone(&state.history_db), tele_cfg).expect("telemetry");

        let spec = craft_sim::damaged_waterway_component_preset(&state.effective_profile());
        let final_state = ExpertState::initial(&spec);
        let now_s = unix_now_secs();
        let sid = "exit_no_telemetry_sess_1".to_string();
        let steps: Vec<SessionStepRecord> = (1u16..=4)
            .map(|step| SessionStepRecord {
                seq: step,
                step,
                dt_ms: u32::from(step) * 2000,
                condition: CraftCondition::Normal,
                progress: u32::from(step) * 2500,
                quality: u32::from(step) * 6000,
                durability: 60u16.saturating_sub(step * 5),
                cp: 764u16.saturating_sub(step * 18),
                buffs: craft_sim::ExpertBuffs::default(),
                steady_hand_left: 0,
                steady_hand_charges: 0,
                material_miracle_left: 0,
                material_miracle_charges: 0,
                physics_residual_ok: true,
                inferred_action: Some(ExpertAction::MuscleMemory),
                inferred_action_confidence: Some(SessionActionConfidence::Exact),
                action_succeeded: Some(true),
                is_terminal: step == 4,
                terminal_inferred: false,
                mode: Some("auto".to_string()),
                speed_pref: Some(0.48),
                top3: vec![],
                winrate: Some(0.91),
                root_u: Some(0.91),
                root_est_steps: Some(10.0),
                solve_ms: Some(15.0),
                solve_sims: Some(3000),
            })
            .collect();
        let tr = SessionTransition {
            snapshot: SessionSnapshot::default(),
            persist_ops: vec![
                SessionPersistOp::Begin {
                    session_id: sid.clone(),
                    started_at: now_s.saturating_sub(10),
                    spec: spec.clone(),
                    steps: steps.clone(),
                    final_progress: 10_000,
                    final_quality: 24_000,
                    total_steps: 4,
                },
                SessionPersistOp::Finalize {
                    session_id: sid.clone(),
                    outcome: SessionTerminalKind::Completed,
                    ended_at: now_s,
                    spec,
                    final_state,
                    steps,
                    final_progress: 10_000,
                    final_quality: 24_000,
                    total_steps: 4,
                },
            ],
            lock_recipe_limits: false,
        };

        state.apply_session_disconnect_with_options(tr, false, false);
        assert!(
            state
                .history_db
                .load_session(&sid)
                .expect("load persisted session")
                .is_some(),
            "exit disconnect must still persist finalized session to history.db"
        );
        assert!(
            state.telemetry.pending_count() >= 1,
            "persisted completed session must remain queued for future upload"
        );

        // Give any accidental background thread a brief moment; listener must receive 0 connections.
        thread::sleep(Duration::from_millis(60));
        assert!(
            matches!(listener.accept(), Err(e) if e.kind() == std::io::ErrorKind::WouldBlock),
            "exit disconnect must not spawn telemetry-sync upload thread"
        );
    }

    #[test]
    fn gearset_specialist_auto_sync_edge_triggered_preserves_manual_override_and_freezes_mid_craft()
    {
        use ffprofile::{GearsetEquipSlot, doh_soul_crystal_item_id};

        let tmp_dir = std::env::temp_dir().join(format!(
            "icexiv_gearset_specialist_sync_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        let cfg_dir = tmp_dir.join("ffxiv_cfg");
        let char_id = "FFXIV_CHR0000000000000099";
        let char_dir = cfg_dir.join(char_id);
        std::fs::create_dir_all(&char_dir).expect("create temp char dir");

        let mk_snap = |idx: u8,
                       unsaved: bool,
                       entries: &[(u8, u8, u32, u32, &str)]|
         -> FfxivProfileSnapshot {
            let mut gs = GearsetData {
                current_gearset_index: idx,
                has_unsaved_changes: unsaved,
                ..Default::default()
            };
            for &(slot, cj, mh_id, soul_id, name) in entries {
                let e = &mut gs.entries[usize::from(slot)];
                e.id = slot;
                e.class_job_id = cj;
                e.name = name.to_string();
                e.flags = GEARSET_FLAG_EXISTS;
                e.items[GearsetEquipSlot::MainHand.index()].item_id = mh_id;
                e.items[GearsetEquipSlot::SoulCrystal.index()].item_id = soul_id;
            }
            FfxivProfileSnapshot {
                config_dir: cfg_dir.clone(),
                character_id: char_id.to_string(),
                character_dir: char_dir.clone(),
                cfg: FfxivCfg {
                    screen_width: 1920,
                    screen_height: 1080,
                    ..Default::default()
                },
                common: CommonDat::default(),
                hotbar: HotbarData::default(),
                keybind: KeybindData::default(),
                addon: AddonData::default(),
                control_mode: ControlMode::KeyboardMouse,
                control0: None,
                control1: None,
                gearset: Some(gs),
                file_timestamps: FileTimestamps::default(),
                loaded_at: std::time::SystemTime::now(),
            }
        };

        let wvr_soul = doh_soul_crystal_item_id(DoHJob::Wvr.class_job_id()).expect("wvr soul");
        let alc_soul = doh_soul_crystal_item_id(DoHJob::Alc.class_job_id()).expect("alc soul");
        assert_eq!(wvr_soul, 10_342);
        assert_eq!(alc_soul, 10_343);

        let base_entries = [
            // Combat job with combat soul crystal (WHM = 24, Soul of the White Mage = 4547)
            (0u8, 24u8, 10_000u32, 4_547u32, "白魔法师"),
            // Gatherer (MIN = 16, no soul crystal)
            (1u8, 16u8, 20_000u32, 0u32, "采矿工"),
            // WVR with Soul of the Weaver (specialist = true)
            (
                2u8,
                DoHJob::Wvr.class_job_id(),
                49_153u32,
                wvr_soul,
                "裁衣专家",
            ),
            // CRP without Soul Crystal (specialist = false)
            (3u8, DoHJob::Crp.class_job_id(), 38_715u32, 0u32, "刻木常规"),
            // ALC with Soul of the Alchemist (specialist = true)
            (
                4u8,
                DoHJob::Alc.class_job_id(),
                49_154u32,
                alc_soul,
                "炼金专家",
            ),
            // Corrupted/mismatched WVR slot carrying CRP's crystal -> must NOT be specialist
            (
                5u8,
                DoHJob::Wvr.class_job_id(),
                49_153u32,
                10_337u32,
                "裁衣错水晶",
            ),
        ];

        let mut state = AppState::new_isolated(None);
        state.config_path = tmp_dir.join("config.json");
        state.config.selected_job = DoHJob::Bsm;
        state
            .config
            .crafter_profiles
            .get_mut(DoHJob::Wvr)
            .set_specialist(false);
        state
            .config
            .crafter_profiles
            .get_mut(DoHJob::Crp)
            .set_specialist(true);
        state
            .config
            .crafter_profiles
            .get_mut(DoHJob::Alc)
            .set_specialist(false);

        // 1. Initial reload on synced WVR with Soul of the Weaver -> switches to WVR + specialist=true
        let rev0 = state.solver_rev;
        state.apply_dat_reloaded(mk_snap(2, false, &base_entries));
        assert_eq!(state.config.selected_job, DoHJob::Wvr);
        assert!(state.active_profile().is_specialist());
        assert!(state.effective_profile().is_specialist());
        assert_eq!(
            state.resolve_main_hand().gearset_detected_specialist,
            Some(true)
        );
        assert_ne!(state.solver_rev, rev0);

        // 2. Manual temporary toggle OFF must NOT be overwritten by unchanged reloads or idle polling
        state.update(Message::ToggleSpecialist(false));
        assert!(!state.active_profile().is_specialist());
        state.apply_dat_reloaded(mk_snap(2, false, &base_entries));
        assert!(
            !state.active_profile().is_specialist(),
            "unchanged GEARSET.DAT reload must preserve manual specialist toggle"
        );
        assert!(!state.sync_from_gearset_if_changed(false).any_changed());
        assert!(!state.active_profile().is_specialist());

        // 3. Switching to combat job (WHM with soul crystal 4547) or gatherer (MIN) must NOT alter
        //    selected DoH job or any DoH specialist flag!
        state.apply_dat_reloaded(mk_snap(0, false, &base_entries));
        assert_eq!(state.config.selected_job, DoHJob::Wvr);
        assert!(
            !state.active_profile().is_specialist(),
            "combat soul crystal must never flip DoH specialist state"
        );
        state.apply_dat_reloaded(mk_snap(1, false, &base_entries));
        assert_eq!(state.config.selected_job, DoHJob::Wvr);
        assert!(!state.active_profile().is_specialist());

        // 4. Switching back to WVR slot 2 fires a fresh edge -> restores specialist=true
        state.apply_dat_reloaded(mk_snap(2, false, &base_entries));
        assert_eq!(state.config.selected_job, DoHJob::Wvr);
        assert!(state.active_profile().is_specialist());

        // 5. Switching to CRP (slot 3, no soul crystal) -> switches to CRP + specialist=false,
        //    while preserving WVR's profile specialist=true
        state.apply_dat_reloaded(mk_snap(3, false, &base_entries));
        assert_eq!(state.config.selected_job, DoHJob::Crp);
        assert!(!state.active_profile().is_specialist());
        assert_eq!(
            state.resolve_main_hand().gearset_detected_specialist,
            Some(false)
        );
        assert!(
            state
                .config
                .crafter_profiles
                .get(DoHJob::Wvr)
                .is_specialist(),
            "other DoH job profiles must retain their independent specialist flag"
        );

        // 6. Updating the SAME slot in-place (slot 3 CRP adds Soul of the Carpenter 10337) ->
        //    same index & same class_job_id still triggers specialist edge and bumps solver_rev!
        let mut crp_updated_entries = base_entries;
        crp_updated_entries[3].3 = 10_337;
        let rev_before_same_slot = state.solver_rev;
        state.apply_dat_reloaded(mk_snap(3, false, &crp_updated_entries));
        assert_eq!(state.config.selected_job, DoHJob::Crp);
        assert!(state.active_profile().is_specialist());
        assert_eq!(
            state.resolve_main_hand().gearset_detected_specialist,
            Some(true)
        );
        assert_ne!(state.solver_rev, rev_before_same_slot);

        // 7. Mismatched crystal on WVR (slot 5 has CRP crystal 10337) -> specialist=false
        state.apply_dat_reloaded(mk_snap(5, false, &base_entries));
        assert_eq!(state.config.selected_job, DoHJob::Wvr);
        assert!(!state.active_profile().is_specialist());
        assert_eq!(
            state.resolve_main_hand().gearset_detected_specialist,
            Some(false)
        );

        // 8. Unsaved changes (`has_unsaved_changes = true`) & no active gearset (`0xFF`) preserve
        //    user's manual specialist toggle without forcing it back
        state.update(Message::ToggleSpecialist(true));
        state.apply_dat_reloaded(mk_snap(2, true, &base_entries));
        assert!(state.active_profile().is_specialist());
        assert_eq!(state.resolve_main_hand().gearset_detected_specialist, None);
        assert_eq!(
            state.resolve_main_hand().gearset_unsynced,
            Some(GearsetUnsyncedReason::UnsavedChanges)
        );

        state.apply_dat_reloaded(mk_snap(GEARSET_INDEX_NONE, false, &base_entries));
        assert!(state.active_profile().is_specialist());
        assert_eq!(state.resolve_main_hand().gearset_detected_specialist, None);
        assert_eq!(
            state.resolve_main_hand().gearset_unsynced,
            Some(GearsetUnsyncedReason::NoActiveGearset)
        );

        // 9. Mid-craft freeze: while crafting (`is_crafting == true`), GEARSET.DAT reloads MUST
        //    NOT mutate selected_job or specialist mid-craft; once craft ends, pending edge fires!
        state.apply_dat_reloaded(mk_snap(3, false, &base_entries)); // CRP, specialist=false
        assert_eq!(state.config.selected_job, DoHJob::Crp);
        assert!(!state.active_profile().is_specialist());

        state.live.is_crafting = true;
        // Same-job specialist update while crafting (CRP slot 3 now has 10337)
        state.apply_dat_reloaded(mk_snap(3, false, &crp_updated_entries));
        assert!(
            !state.active_profile().is_specialist(),
            "specialist must remain frozen while synthesis window is open"
        );
        // Different-job specialist gearset while crafting (ALC slot 4 with 10343)
        state.apply_dat_reloaded(mk_snap(4, false, &base_entries));
        assert_eq!(state.config.selected_job, DoHJob::Crp);
        assert!(!state.active_profile().is_specialist());

        // Craft ends -> pending edge fires immediately and syncs ALC + specialist=true
        state.live.is_crafting = false;
        let recovered = state.sync_from_gearset_if_changed(false);
        assert!(recovered.job_changed);
        assert!(recovered.specialist_changed);
        assert_eq!(state.config.selected_job, DoHJob::Alc);
        assert!(state.active_profile().is_specialist());
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn worker_overlay_pusher_updates_overlay_backend_directly_without_ui_loop() {
        use crate::runtime::{
            CastingTransitionDiag, WorkerOverlayConfig, WorkerOverlayPusher, WorkerOverlayTarget,
        };
        use craft_sim::damaged_waterway_component_preset;

        #[derive(Default)]
        struct RecordingOverlayBackend {
            scenes: Mutex<Vec<OverlayScene>>,
            frame_hints: Mutex<Vec<Option<(u32, u32)>>>,
        }

        impl OverlayBackend for RecordingOverlayBackend {
            fn backend_name(&self) -> &'static str {
                "recording-overlay"
            }
            fn set_enabled(&self, _enabled: bool) {}
            fn is_enabled(&self) -> bool {
                true
            }
            fn set_target(&self, _selector: platform::WindowSelector) {}
            fn update_scene(&self, scene: OverlayScene) {
                self.scenes.lock().unwrap().push(scene);
            }
            fn set_opacity(&self, _opacity: f32) {}
            fn set_layer_mask(&self, _mask: overlay::LayerMask) {}
            fn set_frame_size_hint(&self, frame_size: Option<(u32, u32)>) {
                self.frame_hints.lock().unwrap().push(frame_size);
            }
            fn set_font_bytes(&self, _bytes: Option<Arc<[u8]>>) {}
            fn status(&self) -> OverlayHostStatus {
                OverlayHostStatus::default()
            }
            fn shutdown(&self) {}
        }

        let recorder = Arc::new(RecordingOverlayBackend::default());
        let profile = CrafterProfile::default();
        let spec = damaged_waterway_component_preset(&profile);
        let st = ExpertState::initial(&spec);

        let cfg = SharedWorkerConfig {
            job: DoHJob::Crp,
            profile: profile.clone(),
            pinned_spec: None,
            speed_preference: craft_rl::SpeedPreferenceMode::Auto,
            collectible_goal_mode: CollectibleGoalMode::MultiTier,
            cosmic_duty_limit_enabled: false,
            cosmic_duty_per_craft_limit: 1,
            experimental_cosmic_mission_mode: false,
            cosmic_mission_finish_seq: 0,
            calibration: ffprofile::GeometryCalibration::default(),
            capture_backend_preference: CaptureBackendPreference::Auto,
            snapshot: None,
            snapshot_rev: 0,
            model_rev: 0,
            solver_rev: 0,
            reset_seq: 0,
            local_api: None,
            overlay: Some(WorkerOverlayTarget {
                backend: Arc::clone(&recorder) as Arc<dyn OverlayBackend>,
                config: WorkerOverlayConfig {
                    enabled: true,
                    overlay_hide_when_idle: false,
                    ..WorkerOverlayConfig::default()
                },
                last_resolved_hud_dock_side: Arc::new(Mutex::new(None)),
            }),
        };

        let mut pusher = WorkerOverlayPusher::new("windows-wgc", u32::from(profile.cp));

        // 1. PendingSolve pushes immediately from background worker before solving completes.
        pusher.on_pending_solve(&cfg, None, 2);
        assert_eq!(recorder.scenes.lock().unwrap().len(), 1);

        // 2. RuntimeSamplePayload pushes full crafting HUD + sets frame_size_hint directly.
        let payload = RuntimeSamplePayload {
            backend_name: "Windows.Graphics.Capture (WGC)".to_string(),
            capture_degraded: None,
            window_title: "最终幻想XIV".to_string(),
            capture_ms: 2.1,
            read_ms: 1.4,
            frame_size: (1920, 1080),
            raw_frame_size: Some((1920, 1080)),
            client_crop: None,
            buffer_to_game_scale: 1.0,
            target_is_foreground: true,
            observation: SynthesisObservation {
                window_open: true,
                step: Some(1),
                progress: Some(ValuePair::new(0, spec.max_progress)),
                quality: Some(ValuePair::new(0, spec.max_quality)),
                durability: Some(ValuePair::new(
                    u32::from(spec.max_durability),
                    u32::from(spec.max_durability),
                )),
                cp: Some(ValuePair::new(
                    u32::from(spec.max_cp),
                    u32::from(spec.max_cp),
                )),
                condition: Some(CraftCondition::Normal),
                ..SynthesisObservation::default()
            },
            condition_classification: None,
            synthesis_window_rect: None,
            synthesis_relocation_offset: (0.0, 0.0),
            synthesis_rois: SynthesisWindowRois::default(),
            character_panel_open: false,
            character_stats_reading: None,
            duty_action_layout_mode: DutyActionLayoutMode::Dual,
            duty_steady_hand: None,
            cosmic_duty_state: CosmicDutyCraftState::default(),
            cosmic_mission_snapshot: CosmicMissionUiSnapshot::default(),
            cosmic_windows_debug: None,
            recipe_identified: true,
            spec: spec.clone(),
            tracked_state: st,
            solve_output: None,
            solve_step: Some(1),
            casting_transition: CastingTransitionDiag::default(),
            dat_reloaded: false,
            reloaded_snapshot: None,
            physics_residual_ok: true,
            splendorous_good_detected: false,
            efficiency_alert: None,
            inferred_action: None,
            inferred_action_confidence: None,
            finished_session: None,
            session_snapshot: SessionSnapshot::default(),
            persist_ops: Vec::new(),
        };
        pusher.on_sample(&cfg, None, &payload);
        assert_eq!(recorder.scenes.lock().unwrap().len(), 2);
        assert!(
            !recorder.scenes.lock().unwrap()[1].items.is_empty(),
            "sampled crafting scene pushed directly by worker must contain HUD primitives"
        );
        assert!(
            recorder
                .frame_hints
                .lock()
                .unwrap()
                .contains(&Some((1920, 1080)))
        );

        // 3. WindowVisibility(false) clears overlay immediately with empty scene; true restores it.
        pusher.on_window_visibility(&cfg, None, false, "窗口已最小化");
        assert!(
            recorder
                .scenes
                .lock()
                .unwrap()
                .last()
                .unwrap()
                .items
                .is_empty()
        );
        pusher.on_window_visibility(&cfg, None, true, "已恢复");
        assert!(
            !recorder
                .scenes
                .lock()
                .unwrap()
                .last()
                .unwrap()
                .items
                .is_empty()
        );

        // 4. Disconnected pushes idle scene cleanly.
        pusher.on_disconnected(&cfg, None, SessionPhase::Idle);
        assert_eq!(recorder.scenes.lock().unwrap().len(), 5);
    }

    #[test]
    fn coalesce_runtime_updates_merges_backlogged_samples_and_preserves_persist_ops() {
        use crate::runtime::CastingTransitionDiag;
        use craft_sim::damaged_waterway_component_preset;

        let profile = CrafterProfile::default();
        let spec = damaged_waterway_component_preset(&profile);
        let st = ExpertState::initial(&spec);

        let mk_sample =
            |step: u16, splendorous: bool, ops: Vec<SessionPersistOp>| -> RuntimeUpdate {
                let mut tracked = st;
                tracked.step = step;
                RuntimeUpdate::Sampled(Box::new(RuntimeSamplePayload {
                    backend_name: "windows-wgc".to_string(),
                    capture_degraded: None,
                    window_title: "FFXIV".to_string(),
                    capture_ms: 1.0,
                    read_ms: 1.0,
                    frame_size: (1920, 1080),
                    raw_frame_size: None,
                    client_crop: None,
                    buffer_to_game_scale: 1.0,
                    target_is_foreground: true,
                    observation: SynthesisObservation {
                        window_open: true,
                        step: Some(step),
                        ..SynthesisObservation::default()
                    },
                    condition_classification: None,
                    synthesis_window_rect: None,
                    synthesis_relocation_offset: (0.0, 0.0),
                    synthesis_rois: SynthesisWindowRois::default(),
                    character_panel_open: false,
                    character_stats_reading: None,
                    duty_action_layout_mode: DutyActionLayoutMode::Dual,
                    duty_steady_hand: None,
                    cosmic_duty_state: CosmicDutyCraftState::default(),
                    cosmic_mission_snapshot: CosmicMissionUiSnapshot::default(),
                    cosmic_windows_debug: None,
                    recipe_identified: true,
                    spec: spec.clone(),
                    tracked_state: tracked,
                    solve_output: None,
                    solve_step: Some(step),
                    casting_transition: CastingTransitionDiag::default(),
                    dat_reloaded: false,
                    reloaded_snapshot: None,
                    physics_residual_ok: true,
                    splendorous_good_detected: splendorous,
                    efficiency_alert: None,
                    inferred_action: None,
                    inferred_action_confidence: None,
                    finished_session: None,
                    session_snapshot: SessionSnapshot::default(),
                    persist_ops: ops,
                }))
            };

        let op_begin = SessionPersistOp::Begin {
            session_id: "sess-1".to_string(),
            started_at: 1_700_000_000,
            spec: spec.clone(),
            steps: Vec::new(),
            final_progress: 0,
            final_quality: 0,
            total_steps: 1,
        };
        let op_step2 = SessionPersistOp::UpsertStep {
            session_id: "sess-1".to_string(),
            steps: Vec::new(),
            final_progress: 500,
            final_quality: 0,
            total_steps: 2,
        };
        let op_step3 = SessionPersistOp::UpsertStep {
            session_id: "sess-1".to_string(),
            steps: Vec::new(),
            final_progress: 1000,
            final_quality: 500,
            total_steps: 3,
        };

        let coalesced = coalesce_runtime_updates(vec![
            RuntimeUpdate::PendingSolve { step: 1 },
            mk_sample(1, false, vec![op_begin]),
            RuntimeUpdate::PendingSolve { step: 2 },
            mk_sample(2, true, vec![op_step2]),
            mk_sample(3, false, vec![op_step3]),
        ]);

        assert_eq!(
            coalesced.len(),
            1,
            "consecutive PendingSolve + Sampled backlog must collapse into 1 Sampled update"
        );
        let RuntimeUpdate::Sampled(merged) = &coalesced[0] else {
            panic!("expected merged Sampled");
        };
        assert_eq!(merged.tracked_state.step, 3);
        assert!(
            merged.splendorous_good_detected,
            "OR of splendorous_good_detected across coalesced frames must be preserved"
        );
        assert_eq!(
            merged.persist_ops.len(),
            3,
            "ALL ordered persist_ops from skipped intermediate frames must be preserved"
        );
        assert!(matches!(
            merged.persist_ops[0],
            SessionPersistOp::Begin { .. }
        ));
        assert!(matches!(
            merged.persist_ops[1],
            SessionPersistOp::UpsertStep { total_steps: 2, .. }
        ));
        assert!(matches!(
            merged.persist_ops[2],
            SessionPersistOp::UpsertStep { total_steps: 3, .. }
        ));
    }

    #[test]
    fn async_history_persist_worker_writes_off_ui_thread_and_flushes_on_exit() {
        use craft_sim::damaged_waterway_component_preset;

        let tmp_dir = std::env::temp_dir().join(format!(
            "icexiv-async-history-test-{}",
            generate_session_id()
        ));
        let _ = std::fs::create_dir_all(&tmp_dir);
        let db_path = tmp_dir.join("history.db");

        let mut state = AppState::new_isolated(None);
        state.history_db = Arc::new(HistoryDb::open(&db_path).expect("open temp history db"));
        state.set_async_history_persist_for_test(true);

        let spec = damaged_waterway_component_preset(&state.effective_profile());
        let final_state = ExpertState::initial(&spec);
        let sid = "async-sess-001".to_string();
        state.enqueue_session_persist_ops(
            &[
                SessionPersistOp::Begin {
                    session_id: sid.clone(),
                    started_at: 1_700_000_000,
                    spec: spec.clone(),
                    steps: Vec::new(),
                    final_progress: 0,
                    final_quality: 0,
                    total_steps: 1,
                },
                SessionPersistOp::Finalize {
                    session_id: sid.clone(),
                    outcome: SessionTerminalKind::Completed,
                    ended_at: 1_700_000_042,
                    spec: spec.clone(),
                    final_state,
                    steps: Vec::new(),
                    final_progress: spec.max_progress,
                    final_quality: spec.max_quality,
                    total_steps: 10,
                },
            ],
            false,
        );

        // Graceful shutdown flushes all queued background SQLite writes cleanly.
        state.prepare_for_exit();
        let rec = state
            .history_db
            .load_session(&sid)
            .expect("load session")
            .expect("session must be flushed to SQLite before exit");
        assert_eq!(rec.outcome, HistoryOutcome::Completed);
        assert_eq!(rec.total_steps, 10);
        assert_eq!(state.history_stats.total_sessions, 1);

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn capture_diagnostics_tooltip_reports_degraded_backend_clearly() {
        let mut live = LiveCraftView::idle("PrintWindow (GDI)", 600);
        live.frame_size = Some((1920, 1080));
        live.capture_degraded = Some(CaptureDegradedInfo {
            primary_backend_id: "windows-wgc",
            primary_backend_name: "Windows.Graphics.Capture (WGC)",
            reason: "WGC 捕获会话已关闭".to_string(),
        });
        let tip = live.capture_diagnostics_tooltip();
        assert!(tip.contains("PrintWindow (GDI)"));
        assert!(tip.contains("临时降级"));
        assert!(tip.contains("Windows.Graphics.Capture (WGC)"));
        assert!(tip.contains("WGC 捕获会话已关闭"));
    }
}
