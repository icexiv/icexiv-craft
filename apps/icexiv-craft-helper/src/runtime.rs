//! Real background read-only capture, `.DAT` hot-reload, vision, state-tracking,
//! and `RL-PUCT` (`ExpertOnlineSolver`) runtime pipeline for `icexiv-craft-helper`.
//!
//! Strictly 100% read-only: zero keyboard/mouse input injection.

use std::cell::RefCell;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use eframe::egui;

use craft_rl::{
    CollectibleGoalMode, DualBoxDutyAction, DualBoxSolverPool, ExpertSolveOutput,
    ExpertSolverEngine, HybridDualBoxPool, HybridDutyAction, RlModelHandle, SpeedPreferenceMode,
};
use craft_session::{
    ActionConfidence, CosmicCraftDirective, CosmicCraftOutcome, CosmicDutyActionKind,
    CosmicDutyCraftState, CosmicMissionInput, CosmicMissionMachine, CosmicMissionUiSnapshot,
    CosmicNotebookObservation, CosmicRecipeRole, CraftSessionMachine, DutyActionDisambiguationHint,
    EfficiencyCalibrationAlert, ExpertStateTracker, LimitsDecision, RecipeCollisionInfo,
    RecipeDatabase, RecipeDisambiguationHints, RecipeLimitsStabilizer, SESSION_CLOSED_CLEAR_STREAK,
    SESSION_REOPEN_CHANGE_CONFIRM_STREAK, SESSION_REOPEN_OPENING_CONFIRM_STREAK, SessionInput,
    SessionPersistOp, SessionPhase, SessionSnapshot, SessionTerminalKind, SessionTopAction,
    SessionTransition, identify_recipe_detailed, identify_recipe_detailed_with_cp_floor,
    identify_recipe_from_pq_detailed, is_true_opening_state, recipe_spec_from_id,
    reset_observed_cp_debounce,
};
use craft_sim::{
    CraftCondition, CraftSessionOutcome, CrafterProfile, DoHJob, ExpertAction, ExpertRecipeSpec,
    ExpertState, damaged_waterway_component_preset, terminal_winrate,
};
use ffprofile::{
    AddonGeometryProjector, DatFileWatcher, DutyActionLayoutMode, FfxivProfileSnapshot,
    GeometryCalibration, PixelRect,
};
use local_api::LocalApiServer;
use platform::{
    CaptureBackendPreference, CaptureDegradedInfo, ClientSizeHint, CropRect, OverlayBackend,
    PlatformError, default_window_capturer_with_config, default_window_capturer_with_preference,
};
use rl_models::ActiveModelStore;
use telemetry::{unix_now_secs, unix_timestamp_ms};
use vision::{
    CharacterStatsReader, CharacterStatsReading, ConditionClassification, CraftLogLandmark,
    CraftLogReader, CraftLogWindowKind, CraftingBuffKind, DutyActionIconKind,
    DutySteadyHandObservation, DutySteadyHandObservationSource, HotbarGcdDetector,
    HotbarGcdReading, HotbarSpecialistAvailabilityDetector, HotbarSpecialistReading,
    IconAvailabilityConfig, IconAvailabilityState, RECIPE_TITLE_HIGH_CONF_MARGIN,
    RECIPE_TITLE_HIGH_CONF_SCORE, RECIPE_TITLE_MIN_MARGIN, RECIPE_TITLE_MIN_SCORE,
    SkillDispatchTable, SynthesisFrameReader, SynthesisLayoutKind, SynthesisObservation,
    SynthesisWindowRois, TextMatchResult, TextPolarity, WindowArbiter, WindowHypothesis,
    WksMissionBoardDebouncer, WksMissionBoardReader, WksRecipeNotebookReader,
    WksRecipeNotebookReading,
};

use crate::app_meta::{app_platform_host_config, ffxiv_window_selector};
use crate::chart::ChartPoint;
use crate::config::{
    HudDockSide, HudMode, OverlayAnchor, OverlayLayerFlags, ResolvedDockSide,
    default_hud_free_anchor,
};
use crate::state::LiveCraftView;

/// Safety timeout for GCD dimming casting gate (ms).
const CASTING_GATE_TIMEOUT_MS: u64 = 3_200;

/// Consecutive stable `Settled` frames required before committing hotbar specialist availability.
const SPECIALIST_AVAILABILITY_DEBOUNCE_FRAMES: u8 = 3;

/// Consecutive closed-window frames detecting `RecipeNote` or `WKSRecipeNotebook` required
/// to confirm craft termination (filters fade transitions and single-frame glitches).
pub const CRAFT_LOG_OPEN_CONFIRM_STREAK: u8 = 2;

/// 「设计变动」热键栏亮态同步写入的内部充能值（纯无状态 `亮=3 / 灰=0`）。
///
/// 原因与实测依据：
/// - FF14 热键栏无剩余次数数字，仅对不可用状态（次数耗尽或缺少能工巧匠图纸）统一施加 `0.50× MultiplyRGB` 变暗；
/// - 6 组敏感高难配方 3,600 局配对消融（生产 `ExpertOnlineSolver` 1T 20ms）实测：
///   `Disabled` 75.00%、`Oracle` 精确计数 78.00%、`亮=1` 78.89%（会推迟首次使用 +11.4 步，紧 CP 配方单题最差掉 -5.33 pp）、
///   `亮=3` 79.89%（单题最差仅 -0.67 pp），统计非劣且彻底避免炉内 3→2→1 计数漂移与闪断；
/// - 注意：后续 UI 切勿将该内部值 `3` 当作精确剩余次数展示。
const CAREFUL_OBSERVATION_BRIGHT_CHARGES: u8 = 3;

/// Default per-step solver time budget (ms) when RL weights are loaded (`RL-PUCT`).
pub const DEFAULT_RL_SOLVER_BUDGET_MS: u64 = 20;

/// Default per-step solver time budget (ms) for heuristic MCTS fallback without RL weights.
pub const DEFAULT_HEURISTIC_SOLVER_BUDGET_MS: u64 = 180;

/// Default solver search thread count (`1T` single-threaded zero-pool path).
pub const DEFAULT_SOLVER_THREADS: usize = 1;
/// Short burst capture polling interval (ms) during non-Casting settling/confirmation waits.
pub(crate) const CAPTURE_POLL_BURST_MS: u64 = 90;
/// Background capture polling interval while synthesis window is open (active crafting).
pub(crate) const CAPTURE_POLL_ACTIVE_MS: u64 = 220;
/// Background capture polling interval while FF14 is connected/visible but not crafting.
pub(crate) const CAPTURE_POLL_IDLE_MS: u64 = 550;
/// Background capture polling interval when FF14 window is missing, hidden, or minimized.
pub(crate) const CAPTURE_POLL_MISSING_OR_HIDDEN_MS: u64 = 1_000;
/// Unified upper bound (ms) for PostGcdSettle panel refresh & 2-frame quiet observation convergence.
pub(crate) const SETTLE_WAIT_TIMEOUT_MS: u64 = 500;
/// Bounded UI-thread grace window when stopping the worker before handing off to a detached reaper.
const STOP_WORKER_GRACE_MS: u64 = 75;
/// Idle background Character window (`C`) stats OCR polling interval.
const CHARACTER_STATS_POLL_INTERVAL: Duration = Duration::from_millis(500);

/// Compute dynamic worker capture poll interval (ms):
/// - `90ms` when synthesis window is open in a non-Casting settling/confirmation wait,
/// - `220ms` when synthesis window is open in Ready or Casting state,
/// - `550ms` when FF14 is connected & visible but idle (`!window_open`),
/// - `1000ms` when FF14 window is missing, hidden, or minimized.
pub(crate) fn compute_worker_poll_interval_ms(
    window_connected: bool,
    window_visible: bool,
    synthesis_window_open: bool,
) -> u64 {
    compute_worker_poll_interval_ms_with_burst(
        window_connected,
        window_visible,
        synthesis_window_open,
        false,
    )
}

pub(crate) fn compute_worker_poll_interval_ms_with_burst(
    window_connected: bool,
    window_visible: bool,
    synthesis_window_open: bool,
    burst_polling: bool,
) -> u64 {
    if !window_connected || !window_visible {
        CAPTURE_POLL_MISSING_OR_HIDDEN_MS
    } else if synthesis_window_open {
        if burst_polling {
            CAPTURE_POLL_BURST_MS
        } else {
            CAPTURE_POLL_ACTIVE_MS
        }
    } else {
        CAPTURE_POLL_IDLE_MS
    }
}

/// Burst-poll at `90ms` strictly during non-Casting extinguished waiting periods;
/// snap back to `220ms` immediately in Ready or Casting.
pub(crate) fn should_burst_poll(synthesis_window_open: bool, diag: &CastingTransitionDiag) -> bool {
    synthesis_window_open
        && diag.is_casting_transition
        && !matches!(diag.gate_phase, TurnGatePhase::Casting { .. })
}

/// Explicit turn-tracking drive mode (visible in logs and diagnostics; never silently mixed).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum TrackingDriveMode {
    /// Hotbar GCD detector has `baseline_ready == true`:
    /// driven by GCD dim (`Casting`) -> recover (`PostGcdSettle`) -> commit `(s_t, a_t)`,
    /// with explicit `MissedGcdSync` fallback on 2-frame stable `craft_step` increment.
    GcdDriven,
    /// No `.DAT` hotbar configured or `baseline_ready == false`:
    /// purely driven by 2-frame stable `craft_step` increments (same-step progress/quality/durability locked;
    /// no same-step 0-step guessing without hotbar).
    #[default]
    StepOnly,
}

/// Explicit turn-gate phase inside [`LiveCopilotPipeline`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum TurnGatePhase {
    /// Waiting to lock the first open-window state of a craft (or after recipe switch / reset).
    #[default]
    Unlocked,
    /// Frozen on `pending_state = s_t` (zero DB writes; same-step progress/quality/durability locked).
    Settled,
    /// Hotbar GCD dimming detected (Signal A) — frozen until GCD recovers to bright (or safety timeout).
    Casting { since_ms: u64 },
    /// GCD just recovered to bright — waiting up to `SETTLE_WAIT_TIMEOUT_MS` for the panel to
    /// refresh and for 2 consecutive quiet core-state frames before committing `(s_t, a_t)`.
    PostGcdSettle,
}

/// Explicit GCD-driven casting/settling diagnostics.
#[derive(Debug, Clone, Default)]
pub struct CastingTransitionDiag {
    pub is_casting_transition: bool,
    pub badge_detail: Option<String>,
    #[allow(dead_code)]
    pub drive_mode: TrackingDriveMode,
    #[allow(dead_code)]
    pub gate_phase: TurnGatePhase,
    #[allow(dead_code)]
    pub missed_gcd_sync: bool,
}

/// 2-frame debouncer for background automatic `Character` (`C`) job/level/stats OCR synchronization.
#[derive(Debug, Default, Clone)]
pub struct CharacterStatsDebouncer {
    pending: Option<(DoHJob, Option<u8>, u16, u16, u16)>,
    streak: u8,
    last_emitted: Option<(DoHJob, Option<u8>, u16, u16, u16)>,
}

impl CharacterStatsDebouncer {
    pub fn reset_pending(&mut self) {
        self.pending = None;
        self.streak = 0;
    }

    pub fn reset(&mut self) {
        self.pending = None;
        self.streak = 0;
        self.last_emitted = None;
    }

    /// Observe a single `CharacterStatsReading` using `(fallback_job, fallback_level)` when
    /// the right-hand job/level region of the Character window is occluded or unavailable.
    /// Requires 2 consecutive identical valid readings passing level-aware sanity checks.
    pub fn observe(
        &mut self,
        fallback_job: DoHJob,
        fallback_level: u8,
        reading: &CharacterStatsReading,
    ) -> Option<CharacterStatsSyncResult> {
        if !reading.window_open {
            self.reset();
            return None;
        }
        let (Some(craft), Some(ctrl), Some(cp)) =
            (reading.craftsmanship, reading.control, reading.max_cp)
        else {
            self.reset_pending();
            return None;
        };
        let effective_job = reading.job.unwrap_or(fallback_job);
        let detected_level = reading.level.filter(|lv| (1..=100).contains(lv));
        let sanity_level = detected_level.unwrap_or(fallback_level);
        if validate_character_stats_for_level(sanity_level, craft, ctrl, cp).is_err() {
            self.reset_pending();
            return None;
        }

        let key = (effective_job, detected_level, craft, ctrl, cp);
        if self.pending == Some(key) {
            self.streak = self.streak.saturating_add(1);
        } else {
            self.pending = Some(key);
            self.streak = 1;
        }

        if self.streak >= 2 && self.last_emitted != Some(key) {
            self.last_emitted = Some(key);
            return Some(CharacterStatsSyncResult {
                job: effective_job,
                level: detected_level,
                craftsmanship: craft,
                control: ctrl,
                max_cp: cp,
                confidence: reading.confidence,
            });
        }
        None
    }
}

/// Read-only overlay rendering settings mirrored into the background worker so it can build
/// and push [`overlay::OverlayScene`] directly to [`OverlayBackend`] without round-tripping
/// through `eframe::App::update()` or OpenGL `SwapBuffers`.
#[derive(Debug, Clone, PartialEq)]
pub struct WorkerOverlayConfig {
    pub enabled: bool,
    pub overlay_layers: OverlayLayerFlags,
    pub overlay_anchor: OverlayAnchor,
    pub overlay_margin_x: f32,
    pub overlay_margin_y: f32,
    pub overlay_hide_when_idle: bool,
    pub overlay_compact_mode: bool,
    pub overlay_show_sparkline: bool,
    pub overlay_show_secondary_highlight: bool,
    pub hud_mode: HudMode,
    pub hud_dock_side: HudDockSide,
    pub hud_free_anchor: [f32; 2],
    pub supports_step_penalty_slider: bool,
    pub supports_expected_steps: bool,
}

impl Default for WorkerOverlayConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            overlay_layers: OverlayLayerFlags::default(),
            overlay_anchor: OverlayAnchor::TopRight,
            overlay_margin_x: 18.0,
            overlay_margin_y: 18.0,
            overlay_hide_when_idle: true,
            overlay_compact_mode: false,
            overlay_show_sparkline: true,
            overlay_show_secondary_highlight: true,
            hud_mode: HudMode::DockSynthesis,
            hud_dock_side: HudDockSide::Auto,
            hud_free_anchor: default_hud_free_anchor(),
            supports_step_penalty_slider: true,
            supports_expected_steps: true,
        }
    }
}

/// Shared overlay backend handle + read-only config passed to `icexiv-live-worker`.
#[derive(Clone)]
pub struct WorkerOverlayTarget {
    pub backend: Arc<dyn OverlayBackend>,
    pub config: WorkerOverlayConfig,
    pub last_resolved_hud_dock_side: Arc<Mutex<Option<ResolvedDockSide>>>,
}

/// Live worker config shared cleanly between UI main thread and capture/solver thread.
#[derive(Clone)]
pub struct SharedWorkerConfig {
    pub job: DoHJob,
    pub profile: CrafterProfile,
    pub pinned_spec: Option<ExpertRecipeSpec>,
    pub speed_preference: SpeedPreferenceMode,
    pub collectible_goal_mode: CollectibleGoalMode,
    pub cosmic_duty_limit_enabled: bool,
    pub cosmic_duty_per_craft_limit: u8,
    pub experimental_cosmic_mission_mode: bool,
    pub cosmic_mission_finish_seq: u64,
    pub calibration: GeometryCalibration,
    pub capture_backend_preference: CaptureBackendPreference,
    pub snapshot: Option<FfxivProfileSnapshot>,
    pub snapshot_rev: u64,
    pub model_rev: u64,
    pub solver_rev: u64,
    pub reset_seq: u64,
    pub local_api: Option<Arc<LocalApiServer>>,
    pub overlay: Option<WorkerOverlayTarget>,
}

/// Real-time out-of-craft detection diagnostics for `WKSMission` and `WKSRecipeNotebook`
/// (populated only when `experimental_cosmic_mission_mode == true` for Debug Overlay rendering).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CosmicWindowsDebugSnapshot {
    pub mission_board_rect: Option<PixelRect>,
    pub mission_board_scale: f32,
    pub mission_board_detection: Option<(f32, f32)>,
    pub mission_board_confirmed_open: bool,
    pub notebook_rect: Option<PixelRect>,
    pub notebook_scale: f32,
    pub notebook_reading: Option<WksRecipeNotebookReading>,
    pub notebook_resolution_tag: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum CosmicNotebookLogState {
    #[default]
    Absent,
    Matched {
        mission_id: u16,
        recipe_id: u32,
        craftable: u16,
        held: u16,
    },
    Ambiguous {
        difficulty: u32,
        durability: u16,
        max_quality: u32,
        craftable: u16,
        candidate_missions: usize,
    },
    Unmatched {
        difficulty: u32,
        durability: u16,
        max_quality: u32,
        craftable: u16,
    },
}

/// Complete sampled frame + tracker + solver payload emitted by the background worker.
#[derive(Debug, Clone)]
pub struct RuntimeSamplePayload {
    pub backend_name: String,
    pub capture_degraded: Option<CaptureDegradedInfo>,
    #[allow(dead_code)]
    pub window_title: String,
    pub capture_ms: f32,
    #[allow(dead_code)]
    pub read_ms: f32,
    pub frame_size: (u32, u32),
    pub raw_frame_size: Option<(u32, u32)>,
    pub client_crop: Option<CropRect>,
    pub buffer_to_game_scale: f32,
    pub target_is_foreground: bool,
    pub observation: SynthesisObservation,
    #[allow(dead_code)]
    pub condition_classification: Option<ConditionClassification>,
    pub synthesis_window_rect: Option<PixelRect>,
    pub synthesis_relocation_offset: (f32, f32),
    pub synthesis_rois: SynthesisWindowRois,
    pub character_panel_open: bool,
    pub character_stats_reading: Option<CharacterStatsReading>,
    pub duty_action_layout_mode: DutyActionLayoutMode,
    #[allow(dead_code)]
    pub duty_steady_hand: Option<DutySteadyHandObservation>,
    pub cosmic_duty_state: CosmicDutyCraftState,
    pub cosmic_mission_snapshot: CosmicMissionUiSnapshot,
    pub cosmic_windows_debug: Option<CosmicWindowsDebugSnapshot>,
    /// True once a real recipe has been pinned or identified from live observation limits
    /// (prevents cold-start placeholder specs from ever leaking into solver or UI).
    pub recipe_identified: bool,
    pub spec: ExpertRecipeSpec,
    pub tracked_state: ExpertState,
    pub solve_output: Option<ExpertSolveOutput>,
    #[allow(dead_code)]
    pub solve_step: Option<u16>,
    pub casting_transition: CastingTransitionDiag,
    pub dat_reloaded: bool,
    pub reloaded_snapshot: Option<FfxivProfileSnapshot>,
    #[allow(dead_code)]
    pub physics_residual_ok: bool,
    pub splendorous_good_detected: bool,
    #[allow(dead_code)]
    pub efficiency_alert: Option<EfficiencyCalibrationAlert>,
    #[allow(dead_code)]
    pub inferred_action: Option<ExpertAction>,
    #[allow(dead_code)]
    pub inferred_action_confidence: Option<ActionConfidence>,
    pub finished_session: Option<(CraftSessionOutcome, ExpertState)>,
    pub session_snapshot: SessionSnapshot,
    pub persist_ops: Vec<SessionPersistOp>,
}

/// Events streamed from background capture/solver thread to UI main thread.
#[derive(Debug, Clone)]
pub enum RuntimeUpdate {
    WindowStatus {
        connected: bool,
        backend: String,
        window_size: Option<(u32, u32)>,
        process_path: Option<PathBuf>,
        detail: String,
    },
    WindowVisibility {
        visible: bool,
        detail: String,
    },
    PendingSolve {
        step: u16,
    },
    AutoSyncedCharacterStats {
        job: DoHJob,
        stats: CharacterStatsSyncResult,
    },
    DatReloaded(Box<FfxivProfileSnapshot>),
    Sampled(Box<RuntimeSamplePayload>),
    SessionDisconnected(Box<SessionTransition>),
    Error(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SolveConfigSignature {
    max_progress: u32,
    max_quality: u32,
    max_durability: u16,
    max_cp: u16,
    base_progress: u32,
    base_quality: u32,
    recipe_level: u16,
    conditions_mask: u16,
    job_level: u8,
    recipe_job_level: u8,
    stellar_steady_hand_charges: u8,
    material_miracle_charges: u8,
    effective_duty_usable: bool,
    is_expert: bool,
    is_collectable: bool,
    specialist: bool,
    splendorous_good_bonus: bool,
    quality_tiers: [u32; 3],
    utility_weight_bits: [u32; 4],
    solver_engine: ExpertSolverEngine,
    speed_pref_bits: (bool, u32),
    collectible_goal_mode: CollectibleGoalMode,
    cosmic_mission_active: bool,
    cosmic_rem_low: u8,
    cosmic_rem_high: u8,
    cosmic_tau_bits: u32,
    cosmic_goal_tiers: Option<[u32; 3]>,
    cosmic_goal_weights_bits: Option<[u32; 4]>,
    model_rev: u64,
    solver_rev: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ProfileLookupKey {
    job: DoHJob,
    level: u8,
    craftsmanship: u16,
    control: u16,
    cp: u16,
    manipulation: bool,
    specialist: bool,
    splendorous_good_bonus: bool,
}

impl ProfileLookupKey {
    fn from_cfg(cfg: &SharedWorkerConfig) -> Self {
        let (craftsmanship, control, cp) = cfg.profile.effective_stats();
        Self {
            job: cfg.job,
            level: cfg.profile.level,
            craftsmanship,
            control,
            cp,
            manipulation: cfg.profile.manipulation,
            specialist: cfg.profile.is_specialist(),
            splendorous_good_bonus: cfg.profile.splendorous_good_bonus,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CorePanelQuietSig {
    step: u16,
    progress: Option<u32>,
    quality: Option<u32>,
    durability: Option<u16>,
    cp: Option<u16>,
    condition: Option<CraftCondition>,
    buff_sig: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PostGcdSettleState {
    entered_ms: u64,
    quiet_sig: Option<(CorePanelQuietSig, u8)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct StepAdvancePending {
    step: u16,
    first_seen_ms: u64,
    quiet_sig: CorePanelQuietSig,
    streak: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SettledStateDivergenceSig {
    cp: Option<u16>,
    progress: Option<u32>,
    quality: Option<u32>,
    durability: Option<u16>,
    inner_quiet: Option<u8>,
    buff_sig: u64,
}

impl SettledStateDivergenceSig {
    fn matches(&self, other: &Self) -> bool {
        let cp_ok = match (self.cp, other.cp) {
            (Some(a), Some(b)) => a.abs_diff(b) <= 2,
            (None, None) => true,
            _ => false,
        };
        cp_ok
            && self.progress == other.progress
            && self.quality == other.quality
            && self.durability == other.durability
            && self.inner_quiet == other.inner_quiet
            && self.buff_sig == other.buff_sig
    }
}

#[derive(Debug, Default, Clone, Copy)]
struct SpecialistAvailabilityDebouncer {
    co_pending: Option<(IconAvailabilityState, u8)>,
    hs_pending: Option<(IconAvailabilityState, u8)>,
    qi_pending: Option<(IconAvailabilityState, u8)>,
    tp_pending: Option<(IconAvailabilityState, u8)>,
    tot_pending: Option<(IconAvailabilityState, u8)>,
    /// Whether `CarefulObservation` has ever been observed `Bright` during the current craft session.
    co_seen_bright_in_session: bool,
}

impl SpecialistAvailabilityDebouncer {
    fn clear_streaks(&mut self) {
        self.co_pending = None;
        self.hs_pending = None;
        self.qi_pending = None;
        self.tp_pending = None;
        self.tot_pending = None;
    }

    fn reset_session(&mut self) {
        self.clear_streaks();
        self.co_seen_bright_in_session = false;
    }

    fn advance_streak(
        slot: &mut Option<(IconAvailabilityState, u8)>,
        state: IconAvailabilityState,
    ) -> Option<IconAvailabilityState> {
        if state == IconAvailabilityState::Unknown {
            *slot = None;
            return None;
        }
        let streak = match *slot {
            Some((prev, n)) if prev == state => n.saturating_add(1),
            _ => 1,
        };
        *slot = Some((state, streak));
        (streak >= SPECIALIST_AVAILABILITY_DEBOUNCE_FRAMES).then_some(state)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PipelineReopenCandidate {
    /// Strong 4-field `#1` opener (`step == 1 && progress == 0 && quality == 0 && durability == max_durability`).
    Opening {
        limits: Option<(u32, u32, u16)>,
        streak: u8,
    },
    /// Recipe limits `(max_progress, max_quality, max_durability)` changed consistently across frames.
    RecipeChanged { limits: (u32, u32, u16), streak: u8 },
    /// Sustained mid-craft regression (`step < prev_step || progress < prev_progress || quality < prev_quality`).
    MidCraftRegression {
        limits: Option<(u32, u32, u16)>,
        last_step: Option<u16>,
        last_progress: Option<u32>,
        last_quality: Option<u32>,
        streak: u8,
    },
}

/// Headlessly unit-testable capture-observation -> tracker -> casting-gate -> RL-PUCT solver
/// -> single-source-of-truth `CraftSessionMachine` pipeline.
pub struct LiveCopilotPipeline {
    tracker: ExpertStateTracker,
    limits_stabilizer: RecipeLimitsStabilizer,
    recipe_initialized: bool,
    /// Locked `(stabilized_limits, profile_key)` so `LimitsDecision::Keep` frames skip
    /// rescanning 11,000+ recipes and preserve online tracker calibration & session `max_cp`.
    locked_recipe_lookup: Option<((u32, u32, u16), ProfileLookupKey)>,
    /// Collision-group metadata for the active locked recipe lookup (distinct candidate names
    /// and all non-zero duty-action variants across colliding candidates).
    locked_recipe_collision: Option<RecipeCollisionInfo>,
    /// Confirmed N47 recipe-title match locked for the current craft (0.00 ms steady-state OCR).
    locked_recipe_name_hint: Option<String>,
    /// Pending 2-frame N47 recipe-title confirmation `(label, streak)`.
    pending_recipe_name_hint: Option<(String, u8)>,
    /// Confirmed `_ActionContents` duty-action disambiguation hint locked for the current craft.
    locked_duty_action_hint: Option<DutyActionDisambiguationHint>,
    /// Pending 2-frame `_ActionContents` disambiguation hint `(hint, agreed_charges, streak)`.
    pending_duty_action_hint: Option<(DutyActionDisambiguationHint, Option<u8>, u8)>,
    /// Monotonically observed max CP for the active craft session (survives transient `obs.cp == None`).
    session_observed_max_cp: Option<u16>,
    /// Whether the previous frame used an explicit `cfg.pinned_spec`.
    last_used_pinned_spec: bool,
    solver_pool: DualBoxSolverPool,
    hybrid_pool: HybridDualBoxPool,
    craft_seed_seq: u64,
    session_machine: CraftSessionMachine,
    /// Pre-terminal `ExpertStateTracker` snapshot captured right before ingesting the 1st
    /// terminal frame that arms `pending_terminal` inside `SessionPhase::Crafting`, so a
    /// non-terminal 2nd frame cleanly restores tracker & solver state and clears `pending_terminal`.
    pre_terminal_tracker_snapshot: Option<ExpertStateTracker>,
    cached_solve: Option<ExpertSolveOutput>,
    cached_solve_step: Option<u16>,
    last_reset_seq: u64,
    last_job: Option<DoHJob>,
    last_snapshot_rev: Option<u64>,
    last_solve_cfg_sig: Option<SolveConfigSignature>,
    turn_gate: TurnGatePhase,
    post_gcd_settle: Option<PostGcdSettleState>,
    last_drive_mode: TrackingDriveMode,
    step_advance_streak: Option<StepAdvancePending>,
    settled_cond_divergence_streak: Option<(CraftCondition, u8)>,
    settled_state_divergence_streak: Option<(SettledStateDivergenceSig, u8)>,
    consecutive_missed_gcd_syncs: u8,
    casting_gate_timeout_count: u8,
    gcd_demoted_for_session: bool,
    need_gcd_force_demote: bool,
    new_craft_open_streak: u8,
    reopen_new_craft_candidate: Option<PipelineReopenCandidate>,
    suspended_closed_frames: u8,
    craft_log_open_streak: u8,
    gate_suppressed_until_clear: bool,
    need_gcd_baseline_reset: bool,
    recent_casting_ts_ms: Option<u64>,
    duty_availability_pending: Option<(IconAvailabilityState, u8)>,
    duty_charge_value_pending: Option<(u8, u8)>,
    last_duty_action_mode: DutyActionLayoutMode,
    cosmic_duty_state: CosmicDutyCraftState,
    cosmic_duty_recipe_key: Option<(Option<u32>, Option<CosmicDutyActionKind>, u8)>,
    cosmic_mission: CosmicMissionMachine,
    cosmic_mission_board_debouncer: WksMissionBoardDebouncer,
    cosmic_board_arm_suppressed_until_close: bool,
    last_experimental_cosmic_mode: bool,
    last_cosmic_mission_finish_seq: u64,
    cosmic_craft_opened_announced: bool,
    cosmic_craft_opened_ms: u64,
    cosmic_craft_opened_recipe_id: Option<u32>,
    cosmic_pre_craft_open_snapshot: Option<CosmicMissionMachine>,
    cosmic_craft_open_defer_frames: u8,
    cosmic_craft_open_first_seen_ms: Option<u64>,
    last_cosmic_notebook_log_state: CosmicNotebookLogState,
    specialist_debouncer: SpecialistAvailabilityDebouncer,
    need_specialist_baseline_reset: bool,
    stop_flag: Option<Arc<AtomicBool>>,
}

impl LiveCopilotPipeline {
    pub fn new(init_spec: ExpertRecipeSpec, init_reset_seq: u64) -> Self {
        Self {
            tracker: ExpertStateTracker::new(init_spec),
            limits_stabilizer: RecipeLimitsStabilizer::new(),
            recipe_initialized: false,
            locked_recipe_lookup: None,
            locked_recipe_collision: None,
            locked_recipe_name_hint: None,
            pending_recipe_name_hint: None,
            locked_duty_action_hint: None,
            pending_duty_action_hint: None,
            session_observed_max_cp: None,
            last_used_pinned_spec: false,
            solver_pool: DualBoxSolverPool::new(0x5EED_CAFE_1234_5678),
            hybrid_pool: HybridDualBoxPool::new(),
            craft_seed_seq: 0,
            session_machine: CraftSessionMachine::new(),
            pre_terminal_tracker_snapshot: None,
            cached_solve: None,
            cached_solve_step: None,
            last_reset_seq: init_reset_seq,
            last_job: None,
            last_snapshot_rev: None,
            last_solve_cfg_sig: None,
            turn_gate: TurnGatePhase::Unlocked,
            post_gcd_settle: None,
            last_drive_mode: TrackingDriveMode::StepOnly,
            step_advance_streak: None,
            settled_cond_divergence_streak: None,
            settled_state_divergence_streak: None,
            consecutive_missed_gcd_syncs: 0,
            casting_gate_timeout_count: 0,
            gcd_demoted_for_session: false,
            need_gcd_force_demote: false,
            new_craft_open_streak: 0,
            reopen_new_craft_candidate: None,
            suspended_closed_frames: 0,
            craft_log_open_streak: 0,
            gate_suppressed_until_clear: false,
            need_gcd_baseline_reset: false,
            recent_casting_ts_ms: None,
            duty_availability_pending: None,
            duty_charge_value_pending: None,
            last_duty_action_mode: DutyActionLayoutMode::Dual,
            cosmic_duty_state: CosmicDutyCraftState::default(),
            cosmic_duty_recipe_key: None,
            cosmic_mission: CosmicMissionMachine::new(),
            cosmic_mission_board_debouncer: WksMissionBoardDebouncer::default(),
            cosmic_board_arm_suppressed_until_close: false,
            last_experimental_cosmic_mode: false,
            last_cosmic_mission_finish_seq: 0,
            cosmic_craft_opened_announced: false,
            cosmic_craft_opened_ms: 0,
            cosmic_craft_opened_recipe_id: None,
            cosmic_pre_craft_open_snapshot: None,
            cosmic_craft_open_defer_frames: 0,
            cosmic_craft_open_first_seen_ms: None,
            last_cosmic_notebook_log_state: CosmicNotebookLogState::Absent,
            specialist_debouncer: SpecialistAvailabilityDebouncer::default(),
            need_specialist_baseline_reset: false,
            stop_flag: None,
        }
    }

    /// Install an optional cooperative cancellation flag so in-flight multi-threaded solves
    /// abort promptly when monitoring stops.
    pub fn set_stop_flag(&mut self, stop: Option<Arc<AtomicBool>>) {
        self.stop_flag = stop;
    }

    pub fn last_duty_action_mode(&self) -> DutyActionLayoutMode {
        self.last_duty_action_mode
    }

    #[allow(dead_code)]
    pub fn cosmic_duty_state(&self) -> CosmicDutyCraftState {
        self.cosmic_duty_state
    }

    #[allow(dead_code)]
    pub fn cosmic_mission_machine(&self) -> &CosmicMissionMachine {
        &self.cosmic_mission
    }

    /// True while `WKSMission` has been confirmed open and we are waiting for its close edge
    /// (used to shorten idle polling from `550ms` to `220ms` only while the mission board is open).
    pub fn is_cosmic_mission_board_tracking_active(&self) -> bool {
        self.cosmic_mission_board_debouncer.is_confirmed_open()
    }

    /// When `Synthesis` opens directly after `WKSMission` was confirmed open (before 2 idle
    /// closed frames could elapse), immediately flush the board-closed edge so `ArmedFromMissionBoard`
    /// is armed prior to `CraftOpened`.
    pub fn flush_cosmic_mission_board_closed_on_craft_open(&mut self, now_ms: u64) -> bool {
        if !self.cosmic_mission_board_debouncer.is_confirmed_open() {
            return false;
        }
        self.cosmic_mission_board_debouncer.reset();
        if self.cosmic_board_arm_suppressed_until_close {
            self.cosmic_board_arm_suppressed_until_close = false;
            return false;
        }
        let db = RecipeDatabase::global();
        self.cosmic_mission
            .handle_input(CosmicMissionInput::MissionBoardClosed { now_ms }, &db);
        tracing::info!(
            trigger = "craft_opened_while_board_open",
            "WKSMission board closed; armed ready state"
        );
        true
    }

    fn reset_cosmic_craft_open_tracking(&mut self) {
        self.cosmic_craft_opened_announced = false;
        self.cosmic_craft_opened_recipe_id = None;
        self.cosmic_pre_craft_open_snapshot = None;
        self.cosmic_craft_open_defer_frames = 0;
        self.cosmic_craft_open_first_seen_ms = None;
    }

    fn has_pending_cosmic_disambiguation(
        &self,
        spec: &ExpertRecipeSpec,
        db: &RecipeDatabase,
    ) -> bool {
        if self.last_used_pinned_spec {
            return false;
        }
        let Some(ref col) = self.locked_recipe_collision else {
            return false;
        };
        if col.matched_count <= 1 {
            return false;
        }
        let name_pending =
            col.distinct_candidate_names.len() > 1 && self.locked_recipe_name_hint.is_none();
        let duty_pending = col.has_duty_action_ambiguity && self.locked_duty_action_hint.is_none();
        if !name_pending && !duty_pending {
            return false;
        }
        spec.recipe_id
            .is_some_and(|rid| db.cosmic_mission_for_recipe(rid).is_some())
            || col.any_candidate_has_duty_charges
            || matches!(
                self.cosmic_mission.state(),
                craft_session::CosmicMissionState::ArmedFromMissionBoard { .. }
                    | craft_session::CosmicMissionState::Active(_)
            )
    }

    /// Out-of-craft Cosmic Exploration vision hook (invoked ONLY when
    /// `experimental_cosmic_mission_mode == true` AND `!synthesis_window_open`, zero in-craft cost).
    ///
    /// Returns an optional short status tag for `WKSRecipeNotebook` resolution (used by Debug Overlay).
    pub fn ingest_cosmic_out_of_craft(
        &mut self,
        mission_board_open: bool,
        notebook: Option<&WksRecipeNotebookReading>,
        job: DoHJob,
        now_ms: u64,
    ) -> Option<String> {
        let db = RecipeDatabase::global();
        let was_board_open = self.cosmic_mission_board_debouncer.is_confirmed_open();
        let closed_edge = self
            .cosmic_mission_board_debouncer
            .observe(mission_board_open);
        let is_board_open = self.cosmic_mission_board_debouncer.is_confirmed_open();
        let opened_edge = !was_board_open && is_board_open;
        if opened_edge {
            self.cosmic_board_arm_suppressed_until_close = false;
            tracing::info!("WKSMission board confirmed open (2-frame debounce)");
            match self.cosmic_mission.state() {
                craft_session::CosmicMissionState::Idle => {
                    self.cosmic_mission
                        .handle_input(CosmicMissionInput::MissionBoardOpened { now_ms }, &db);
                    tracing::info!("WKSMission board confirmed open; armed ready state");
                }
                craft_session::CosmicMissionState::ArmedFromMissionBoard { .. } => {
                    self.cosmic_mission
                        .handle_input(CosmicMissionInput::MissionBoardOpened { now_ms }, &db);
                    tracing::info!("WKSMission board reopened while armed; refreshed ready state");
                }
                craft_session::CosmicMissionState::FallbackSingleCraft {
                    mission_id,
                    reason,
                    ..
                } => {
                    let cleared_mission_id = *mission_id;
                    let cleared_reason = *reason;
                    self.cosmic_mission
                        .handle_input(CosmicMissionInput::MissionBoardOpened { now_ms }, &db);
                    tracing::info!(
                        mission_id = ?cleared_mission_id,
                        reason = ?cleared_reason,
                        "WKSMission board confirmed open; cleared stale FallbackSingleCraft banner and armed ready state"
                    );
                }
                craft_session::CosmicMissionState::Completed(done) => {
                    let cleared_mission_id = done.mission_id;
                    self.cosmic_mission
                        .handle_input(CosmicMissionInput::MissionBoardOpened { now_ms }, &db);
                    tracing::info!(
                        mission_id = cleared_mission_id,
                        "WKSMission board confirmed open; cleared Completed banner and armed ready state"
                    );
                }
                craft_session::CosmicMissionState::Active(_) => {}
            }
        }
        if closed_edge {
            if self.cosmic_board_arm_suppressed_until_close {
                self.cosmic_board_arm_suppressed_until_close = false;
                tracing::info!(
                    "WKSMission board closed after manual cancel; staying Idle until next open"
                );
            } else {
                self.cosmic_mission
                    .handle_input(CosmicMissionInput::MissionBoardClosed { now_ms }, &db);
                tracing::info!(
                    trigger = "board_closed_debounce",
                    "WKSMission board closed; armed waiting-for-craft ready state"
                );
            }
        }

        let mut notebook_resolution_tag: Option<String> = None;
        if let Some(nb) = notebook {
            let active_mission_id = self.cosmic_mission.state().active().map(|m| m.mission_id);
            match resolve_cosmic_notebook_observation_detailed(nb, job, &db, active_mission_id) {
                CosmicNotebookResolveOutcome::Matched(obs) => {
                    notebook_resolution_tag = Some(format!("U{}", obs.mission_id));
                    let prev_disc = std::mem::discriminant(self.cosmic_mission.state());
                    self.cosmic_mission
                        .handle_input(CosmicMissionInput::NotebookObserved { obs, now_ms }, &db);
                    let next_log = CosmicNotebookLogState::Matched {
                        mission_id: obs.mission_id,
                        recipe_id: obs.recipe_id,
                        craftable: obs.craftable_count,
                        held: obs.total_held(),
                    };
                    if std::mem::discriminant(self.cosmic_mission.state()) != prev_disc
                        || self.last_cosmic_notebook_log_state != next_log
                    {
                        self.last_cosmic_notebook_log_state = next_log;
                        tracing::info!(
                            mission_id = obs.mission_id,
                            recipe_id = obs.recipe_id,
                            craftable = obs.craftable_count,
                            held = obs.total_held(),
                            req_per_craft = ?obs.material_req_per_craft,
                            next_state = ?cosmic_mission_state_tag(self.cosmic_mission.state()),
                            "WKSRecipeNotebook matched Cosmic mission"
                        );
                    }
                }
                CosmicNotebookResolveOutcome::Ambiguous { candidate_missions } => {
                    notebook_resolution_tag = Some(format!("撞重({candidate_missions})"));
                    let next_log = CosmicNotebookLogState::Ambiguous {
                        difficulty: nb.difficulty,
                        durability: nb.durability,
                        max_quality: nb.max_quality,
                        craftable: nb.craftable_count,
                        candidate_missions,
                    };
                    if self.last_cosmic_notebook_log_state != next_log {
                        self.last_cosmic_notebook_log_state = next_log;
                        tracing::info!(
                            job = ?job,
                            difficulty = nb.difficulty,
                            durability = nb.durability,
                            max_quality = nb.max_quality,
                            craftable = nb.craftable_count,
                            held_nq = nb.held_nq,
                            held_hq_or_collectable = nb.held_hq_or_collectable,
                            req_per_craft = ?nb.material_req_per_craft,
                            candidate_missions,
                            "WKSRecipeNotebook reading ambiguous across Cosmic missions; relying on WKSMission arming"
                        );
                    }
                }
                CosmicNotebookResolveOutcome::Unmatched => {
                    notebook_resolution_tag = Some("未匹配任务".to_string());
                    let next_log = CosmicNotebookLogState::Unmatched {
                        difficulty: nb.difficulty,
                        durability: nb.durability,
                        max_quality: nb.max_quality,
                        craftable: nb.craftable_count,
                    };
                    if self.last_cosmic_notebook_log_state != next_log {
                        self.last_cosmic_notebook_log_state = next_log;
                        tracing::info!(
                            job = ?job,
                            difficulty = nb.difficulty,
                            durability = nb.durability,
                            max_quality = nb.max_quality,
                            craftable = nb.craftable_count,
                            "WKSRecipeNotebook reading did not match any Cosmic mission"
                        );
                    }
                }
            }
        } else {
            self.last_cosmic_notebook_log_state = CosmicNotebookLogState::Absent;
        }

        self.cosmic_mission
            .handle_input(CosmicMissionInput::Tick { now_ms }, &db);
        notebook_resolution_tag
    }

    fn build_cosmic_mission_ui_snapshot(
        &self,
        enabled: bool,
        _now_ms: u64,
    ) -> CosmicMissionUiSnapshot {
        if !enabled {
            return CosmicMissionUiSnapshot::default();
        }
        let directive = if self.recipe_initialized
            && let Some(rid) = self.tracker.spec().recipe_id
        {
            let d = self
                .cosmic_mission
                .craft_directive(rid, self.tracker.spec().max_quality);
            d.active.then_some(d)
        } else {
            None
        };
        self.cosmic_mission.ui_snapshot(directive)
    }

    fn apply_cosmic_mission_finalized_ops(&mut self, ops: &[SessionPersistOp], now_ms: u64) {
        let db = RecipeDatabase::global();
        for op in ops {
            if let SessionPersistOp::Finalize {
                session_id,
                outcome,
                spec,
                final_state,
                total_steps,
                ..
            } = op
            {
                if let Some(rid) = spec.recipe_id
                    && db.cosmic_mission_for_recipe(rid).is_some()
                {
                    let cosmic_outcome = match outcome {
                        SessionTerminalKind::Completed => CosmicCraftOutcome::Completed,
                        SessionTerminalKind::Broken => CosmicCraftOutcome::Failed,
                        SessionTerminalKind::Aborted => CosmicCraftOutcome::Aborted,
                    };
                    let duty_uses = self.cosmic_duty_state.used_this_craft;
                    let duration_ms = now_ms.saturating_sub(self.cosmic_craft_opened_ms);
                    self.cosmic_mission.handle_input(
                        CosmicMissionInput::CraftFinished {
                            recipe_id: rid,
                            outcome: cosmic_outcome,
                            final_quality: final_state.quality,
                            max_quality: spec.max_quality,
                            duty_uses,
                            steps: *total_steps,
                            duration_ms,
                            observed_pool_remaining: self.cosmic_duty_state.observed_pool_remaining,
                            session_id: Some(session_id.clone()),
                            now_ms,
                        },
                        &db,
                    );
                }
                self.reset_cosmic_craft_open_tracking();
            }
        }
    }

    fn cosmic_duty_recipe_key_for_spec(
        spec: &ExpertRecipeSpec,
    ) -> (Option<u32>, Option<CosmicDutyActionKind>, u8) {
        let (kind, max_c) =
            CosmicDutyActionKind::from_spec(spec).map_or((None, 0), |(k, m)| (Some(k), m));
        (spec.recipe_id, kind, max_c)
    }

    fn clear_cosmic_duty_budget(&mut self) {
        self.cosmic_duty_state = CosmicDutyCraftState::default();
        self.cosmic_duty_recipe_key = None;
        self.duty_availability_pending = None;
        self.duty_charge_value_pending = None;
    }

    fn init_cosmic_duty_budget_for_current_spec(
        &mut self,
        limit_enabled: bool,
        per_craft_limit: u8,
    ) {
        let spec = self.tracker.spec();
        self.cosmic_duty_state =
            CosmicDutyCraftState::for_spec(spec, limit_enabled, per_craft_limit);
        self.cosmic_duty_recipe_key = Some(Self::cosmic_duty_recipe_key_for_spec(spec));
        self.duty_availability_pending = None;
        self.duty_charge_value_pending = None;
    }

    fn sync_cosmic_duty_budget_with_spec_and_cfg(&mut self, cfg: &SharedWorkerConfig) -> bool {
        let key = Self::cosmic_duty_recipe_key_for_spec(self.tracker.spec());
        let mut changed = false;
        if self.cosmic_duty_recipe_key != Some(key) {
            self.init_cosmic_duty_budget_for_current_spec(
                cfg.cosmic_duty_limit_enabled,
                cfg.cosmic_duty_per_craft_limit,
            );
            changed = true;
        } else if self.cosmic_duty_state.sync_limit_config(
            cfg.cosmic_duty_limit_enabled,
            cfg.cosmic_duty_per_craft_limit,
        ) {
            changed = true;
        }
        if changed {
            self.reset_solver_search_cache();
            self.cached_solve = None;
            self.cached_solve_step = None;
        }
        changed
    }

    fn sync_cosmic_duty_uses_from_tracker(&mut self) -> bool {
        let Some(kind) = self.cosmic_duty_state.action_kind else {
            return false;
        };
        let prev_usable = self.cosmic_duty_state.effective_usable();
        let uses = self.tracker.duty_action_uses_this_craft(kind);
        let changed = self.cosmic_duty_state.sync_uses_this_craft(uses);
        if changed && self.cosmic_duty_state.effective_usable() != prev_usable {
            self.reset_solver_search_cache();
            self.cached_solve = None;
            self.cached_solve_step = None;
        }
        changed
    }

    #[allow(dead_code)]
    pub fn turn_gate(&self) -> TurnGatePhase {
        self.turn_gate
    }

    pub fn is_terminal_state(&self) -> bool {
        self.tracker.state().is_terminal(self.tracker.spec())
    }

    #[allow(dead_code)]
    pub fn is_specialist_enabled(&self) -> bool {
        self.tracker.spec().specialist
    }

    pub fn is_hotbar_availability_enabled(&self) -> bool {
        let spec = self.tracker.spec();
        spec.specialist || spec.job_level >= 100
    }

    pub fn take_need_specialist_baseline_reset(&mut self) -> bool {
        std::mem::take(&mut self.need_specialist_baseline_reset)
    }

    fn reset_specialist_availability_state(&mut self, request_baseline_reset: bool) {
        self.specialist_debouncer.reset_session();
        if request_baseline_reset {
            self.need_specialist_baseline_reset = true;
        }
    }

    fn clear_recipe_disambiguation(&mut self) {
        self.locked_recipe_collision = None;
        self.locked_recipe_name_hint = None;
        self.pending_recipe_name_hint = None;
        self.locked_duty_action_hint = None;
        self.pending_duty_action_hint = None;
    }

    fn current_disambiguation_hints(&self) -> RecipeDisambiguationHints<'_> {
        RecipeDisambiguationHints {
            matched_recipe_name: self.locked_recipe_name_hint.as_deref(),
            duty_action: self.locked_duty_action_hint,
        }
    }

    /// Whether the current active crafting session has locked/initialized a recognized recipe.
    pub fn is_recipe_initialized(&self) -> bool {
        self.recipe_initialized
    }

    /// 返回当前帧是否需要按需执行 `Synthesis` N47 配方标题封闭词表消歧：
    /// - 稳态已通过 N47 锁定配方名、单配方无多名称碰撞、或手动固定配方时严格返回 `None`（0.00 ms OCR）；
    /// - 仅在同 `(job, P, Q, D, layout)` 碰撞组包含 `> 1` 个不同配方名且尚未锁定时返回去重候选名列表。
    pub fn pending_recipe_title_candidates(
        &self,
        obs: &SynthesisObservation,
        cfg: &SharedWorkerConfig,
        layout_kind: SynthesisLayoutKind,
    ) -> Option<Vec<String>> {
        if !obs.window_open || cfg.pinned_spec.is_some() || self.locked_recipe_name_hint.is_some() {
            return None;
        }
        let cur_profile_key = ProfileLookupKey::from_cfg(cfg);
        let cur_limits = match (obs.progress, obs.quality, obs.durability) {
            (Some(p), Some(q), Some(d)) if p.max > 0 && d.max > 0 && d.max <= 120 => {
                Some((p.max, q.max, d.max as u16))
            }
            _ => None,
        };
        if self.recipe_initialized
            && !self.last_used_pinned_spec
            && let Some(ref col) = self.locked_recipe_collision
            && cur_limits.is_none_or(|lim| {
                self.locked_recipe_lookup
                    .is_some_and(|(locked_lim, locked_pk)| {
                        locked_lim == lim && locked_pk.job == cur_profile_key.job
                    })
            })
        {
            return (col.distinct_candidate_names.len() > 1)
                .then(|| col.distinct_candidate_names.clone());
        }

        let limits = cur_limits?;
        let hints = if self
            .locked_recipe_lookup
            .is_some_and(|(locked_lim, locked_pk)| {
                locked_lim == limits && locked_pk.job == cur_profile_key.job
            }) {
            self.current_disambiguation_hints()
        } else {
            RecipeDisambiguationHints::default()
        };
        let res = identify_recipe_detailed_with_cp_floor(
            limits,
            &cfg.profile,
            Some(cfg.job),
            obs.cp,
            self.session_observed_max_cp,
            obs.condition,
            true,
            layout_kind.as_collectable_hint(),
            &hints,
        )?;
        (res.collision.distinct_candidate_names.len() > 1)
            .then_some(res.collision.distinct_candidate_names)
    }

    /// 返回当前帧（或同参碰撞组中**任意**候选）可能出现的所有非零任务指令 1 变体 `Vec<(ExpertAction, u8)>`。
    /// 只要 `(job, P, Q, D, layout)` 碰撞组中任意候选具有 `stellar_steady_hand_charges > 0 || material_miracle_charges > 0`，
    /// 即触发 `<0.25ms` `_ActionContents` 扫描（彻底修复旧逻辑仅检查主候选导致高难 `rlvl=742` 等碰撞被致盲的缺陷）。
    pub fn expected_duty_action_candidates(
        &self,
        obs: &SynthesisObservation,
        cfg: &SharedWorkerConfig,
        layout_kind: SynthesisLayoutKind,
    ) -> Vec<(ExpertAction, u8)> {
        let mut out: Vec<(ExpertAction, u8)> = Vec::new();
        let push_unique = |list: &mut Vec<(ExpertAction, u8)>, act: ExpertAction, max_c: u8| {
            if max_c > 0 && !list.contains(&(act, max_c)) {
                list.push((act, max_c));
            }
        };
        if let Some(ref pinned) = cfg.pinned_spec {
            push_unique(
                &mut out,
                ExpertAction::StellarSteadyHand,
                pinned.stellar_steady_hand_charges,
            );
            push_unique(
                &mut out,
                ExpertAction::MaterialMiracle,
                pinned.material_miracle_charges,
            );
            return out;
        }
        if let (Some(p), Some(q), Some(d)) = (obs.progress, obs.quality, obs.durability)
            && p.max > 0
            && d.max > 0
            && d.max <= 120
        {
            let cur_limits = (p.max, q.max, d.max as u16);
            let cur_profile_key = ProfileLookupKey::from_cfg(cfg);
            if self.recipe_initialized
                && !self.last_used_pinned_spec
                && self.locked_recipe_lookup == Some((cur_limits, cur_profile_key))
            {
                if let Some(ref col) = self.locked_recipe_collision {
                    for v in &col.candidate_duty_variants {
                        push_unique(&mut out, v.action, v.max_charges);
                    }
                }
                let spec = self.tracker.spec();
                push_unique(
                    &mut out,
                    ExpertAction::StellarSteadyHand,
                    spec.stellar_steady_hand_charges,
                );
                push_unique(
                    &mut out,
                    ExpertAction::MaterialMiracle,
                    spec.material_miracle_charges,
                );
                return out;
            }
            let hints = if self
                .locked_recipe_lookup
                .is_some_and(|(locked_lim, locked_pk)| {
                    locked_lim == cur_limits && locked_pk.job == cur_profile_key.job
                }) {
                self.current_disambiguation_hints()
            } else {
                RecipeDisambiguationHints::default()
            };
            if let Some(res) = identify_recipe_detailed_with_cp_floor(
                cur_limits,
                &cfg.profile,
                Some(cfg.job),
                obs.cp,
                self.session_observed_max_cp,
                obs.condition,
                true,
                layout_kind.as_collectable_hint(),
                &hints,
            ) {
                for v in &res.collision.candidate_duty_variants {
                    push_unique(&mut out, v.action, v.max_charges);
                }
                push_unique(
                    &mut out,
                    ExpertAction::StellarSteadyHand,
                    res.spec.stellar_steady_hand_charges,
                );
                push_unique(
                    &mut out,
                    ExpertAction::MaterialMiracle,
                    res.spec.material_miracle_charges,
                );
                return out;
            }
        }
        if self.recipe_initialized
            && !self.last_used_pinned_spec
            && let Some(ref col) = self.locked_recipe_collision
        {
            for v in &col.candidate_duty_variants {
                push_unique(&mut out, v.action, v.max_charges);
            }
        }
        let spec = self.tracker.spec();
        push_unique(
            &mut out,
            ExpertAction::StellarSteadyHand,
            spec.stellar_steady_hand_charges,
        );
        push_unique(
            &mut out,
            ExpertAction::MaterialMiracle,
            spec.material_miracle_charges,
        );
        out
    }

    /// 预判当前帧对应配方是否具备任务指令 1（宇宙稳手 / 奇迹之材，互斥）及其静态充能上限（兼容旧单候选接口）。
    #[allow(dead_code)]
    pub fn expected_duty_action_max_charges(
        &self,
        obs: &SynthesisObservation,
        cfg: &SharedWorkerConfig,
        layout_kind: SynthesisLayoutKind,
    ) -> Option<(ExpertAction, u8)> {
        self.expected_duty_action_candidates(obs, cfg, layout_kind)
            .into_iter()
            .next()
    }

    #[allow(dead_code)]
    pub fn session_phase(&self) -> SessionPhase {
        self.session_machine.phase()
    }

    #[allow(dead_code)]
    pub fn craft_log_open_streak(&self) -> u8 {
        self.craft_log_open_streak
    }

    pub fn disconnect(&mut self, ts_ms: u64) -> SessionTransition {
        let tr = self
            .session_machine
            .step(SessionInput::Disconnect, ts_ms, unix_now_secs());
        self.pre_terminal_tracker_snapshot = None;
        self.sync_lock_flags(tr.lock_recipe_limits);
        self.tracker.reset();
        self.limits_stabilizer.clear();
        self.recipe_initialized = false;
        self.locked_recipe_lookup = None;
        self.clear_recipe_disambiguation();
        self.clear_cosmic_duty_budget();
        self.reset_cosmic_craft_open_tracking();
        self.last_cosmic_notebook_log_state = CosmicNotebookLogState::Absent;
        self.session_observed_max_cp = None;
        reset_observed_cp_debounce();
        self.last_used_pinned_spec = false;
        self.reset_solver_search_cache();
        self.cached_solve = None;
        self.cached_solve_step = None;
        self.last_solve_cfg_sig = None;
        self.recent_casting_ts_ms = None;
        self.reopen_new_craft_candidate = None;
        self.suspended_closed_frames = 0;
        self.craft_log_open_streak = 0;
        self.clear_casting_gate(true);
        tr
    }

    fn sync_lock_flags(&mut self, locked: bool) {
        if locked {
            self.limits_stabilizer.lock();
            self.tracker.set_session_active(true);
        } else {
            self.limits_stabilizer.unlock();
            self.tracker.set_session_active(false);
        }
    }

    pub fn take_need_gcd_baseline_reset(&mut self) -> bool {
        std::mem::take(&mut self.need_gcd_baseline_reset)
    }

    pub fn take_need_gcd_force_demote(&mut self) -> bool {
        std::mem::take(&mut self.need_gcd_force_demote)
    }

    #[allow(dead_code)]
    pub fn is_gcd_demoted_for_session(&self) -> bool {
        self.gcd_demoted_for_session
    }

    fn reset_solver_search_cache(&mut self) {
        self.craft_seed_seq = self.craft_seed_seq.wrapping_add(1);
        let next_seed =
            0x5EED_CAFE_1234_5678u64 ^ self.craft_seed_seq.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        self.solver_pool.begin_craft(next_seed);
        self.hybrid_pool.reset_search_cache();
    }

    fn reset_gcd_watchdog(&mut self) {
        self.consecutive_missed_gcd_syncs = 0;
        self.casting_gate_timeout_count = 0;
        self.gcd_demoted_for_session = false;
        self.need_gcd_force_demote = false;
    }

    fn clear_casting_gate(&mut self, request_gcd_reset: bool) {
        self.turn_gate = TurnGatePhase::Unlocked;
        self.post_gcd_settle = None;
        self.step_advance_streak = None;
        self.settled_cond_divergence_streak = None;
        self.settled_state_divergence_streak = None;
        self.reset_gcd_watchdog();
        self.new_craft_open_streak = 0;
        self.gate_suppressed_until_clear = false;
        self.duty_availability_pending = None;
        self.duty_charge_value_pending = None;
        self.reset_specialist_availability_state(request_gcd_reset);
        if request_gcd_reset {
            self.need_gcd_baseline_reset = true;
        }
    }

    fn current_snapshot_noop(&self) -> SessionSnapshot {
        self.session_machine.snapshot()
    }

    #[allow(dead_code, clippy::too_many_arguments)]
    pub fn ingest_sample(
        &mut self,
        backend_name: &str,
        window_title: &str,
        obs: SynthesisObservation,
        condition_classification: Option<ConditionClassification>,
        hotbar_gcd: Option<HotbarGcdReading>,
        capture_ms: f32,
        read_ms: f32,
        frame_size: (u32, u32),
        synthesis_window_rect: Option<PixelRect>,
        synthesis_rois: SynthesisWindowRois,
        buff_panel_empty: Option<bool>,
        dat_reloaded: bool,
        reloaded_snapshot: Option<FfxivProfileSnapshot>,
        cfg: &SharedWorkerConfig,
        rl_model: Option<RlModelHandle>,
        ts_ms: u64,
        on_solve_start: Option<&dyn Fn(u16)>,
    ) -> Result<RuntimeSamplePayload, String> {
        self.ingest_sample_with_duty(
            backend_name,
            window_title,
            obs,
            condition_classification,
            hotbar_gcd,
            None,
            capture_ms,
            read_ms,
            frame_size,
            synthesis_window_rect,
            synthesis_rois,
            buff_panel_empty,
            dat_reloaded,
            reloaded_snapshot,
            cfg,
            rl_model,
            ts_ms,
            on_solve_start,
        )
    }

    #[allow(dead_code, clippy::too_many_arguments)]
    pub fn ingest_sample_with_duty(
        &mut self,
        backend_name: &str,
        window_title: &str,
        obs: SynthesisObservation,
        condition_classification: Option<ConditionClassification>,
        hotbar_gcd: Option<HotbarGcdReading>,
        duty_steady_hand: Option<DutySteadyHandObservation>,
        capture_ms: f32,
        read_ms: f32,
        frame_size: (u32, u32),
        synthesis_window_rect: Option<PixelRect>,
        synthesis_rois: SynthesisWindowRois,
        buff_panel_empty: Option<bool>,
        dat_reloaded: bool,
        reloaded_snapshot: Option<FfxivProfileSnapshot>,
        cfg: &SharedWorkerConfig,
        rl_model: Option<RlModelHandle>,
        ts_ms: u64,
        on_solve_start: Option<&dyn Fn(u16)>,
    ) -> Result<RuntimeSamplePayload, String> {
        self.ingest_sample_with_duty_and_step_alternatives(
            backend_name,
            window_title,
            obs,
            &[],
            condition_classification,
            hotbar_gcd,
            duty_steady_hand,
            capture_ms,
            read_ms,
            frame_size,
            synthesis_window_rect,
            synthesis_rois,
            buff_panel_empty,
            dat_reloaded,
            reloaded_snapshot,
            cfg,
            rl_model,
            ts_ms,
            on_solve_start,
        )
    }

    #[allow(dead_code, clippy::too_many_arguments)]
    pub fn ingest_sample_with_duty_and_step_alternatives(
        &mut self,
        backend_name: &str,
        window_title: &str,
        obs: SynthesisObservation,
        step_alternatives: &[u16],
        condition_classification: Option<ConditionClassification>,
        hotbar_gcd: Option<HotbarGcdReading>,
        duty_steady_hand: Option<DutySteadyHandObservation>,
        capture_ms: f32,
        read_ms: f32,
        frame_size: (u32, u32),
        synthesis_window_rect: Option<PixelRect>,
        synthesis_rois: SynthesisWindowRois,
        buff_panel_empty: Option<bool>,
        dat_reloaded: bool,
        reloaded_snapshot: Option<FfxivProfileSnapshot>,
        cfg: &SharedWorkerConfig,
        rl_model: Option<RlModelHandle>,
        ts_ms: u64,
        on_solve_start: Option<&dyn Fn(u16)>,
    ) -> Result<RuntimeSamplePayload, String> {
        self.ingest_sample_with_duty_specialist_and_step_alternatives(
            backend_name,
            window_title,
            obs,
            step_alternatives,
            condition_classification,
            hotbar_gcd,
            duty_steady_hand,
            None,
            capture_ms,
            read_ms,
            frame_size,
            synthesis_window_rect,
            synthesis_rois,
            buff_panel_empty,
            dat_reloaded,
            reloaded_snapshot,
            cfg,
            rl_model,
            ts_ms,
            on_solve_start,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ingest_sample_with_duty_specialist_and_step_alternatives(
        &mut self,
        backend_name: &str,
        window_title: &str,
        obs: SynthesisObservation,
        step_alternatives: &[u16],
        condition_classification: Option<ConditionClassification>,
        hotbar_gcd: Option<HotbarGcdReading>,
        duty_steady_hand: Option<DutySteadyHandObservation>,
        hotbar_specialist: Option<HotbarSpecialistReading>,
        capture_ms: f32,
        read_ms: f32,
        frame_size: (u32, u32),
        synthesis_window_rect: Option<PixelRect>,
        synthesis_rois: SynthesisWindowRois,
        buff_panel_empty: Option<bool>,
        dat_reloaded: bool,
        reloaded_snapshot: Option<FfxivProfileSnapshot>,
        cfg: &SharedWorkerConfig,
        rl_model: Option<RlModelHandle>,
        ts_ms: u64,
        on_solve_start: Option<&dyn Fn(u16)>,
    ) -> Result<RuntimeSamplePayload, String> {
        self.ingest_sample_with_full_observations(
            backend_name,
            window_title,
            obs,
            step_alternatives,
            condition_classification,
            hotbar_gcd,
            duty_steady_hand,
            hotbar_specialist,
            None,
            capture_ms,
            read_ms,
            frame_size,
            synthesis_window_rect,
            synthesis_rois,
            buff_panel_empty,
            dat_reloaded,
            reloaded_snapshot,
            cfg,
            rl_model,
            ts_ms,
            on_solve_start,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ingest_sample_with_full_observations(
        &mut self,
        backend_name: &str,
        window_title: &str,
        obs: SynthesisObservation,
        step_alternatives: &[u16],
        condition_classification: Option<ConditionClassification>,
        hotbar_gcd: Option<HotbarGcdReading>,
        duty_steady_hand: Option<DutySteadyHandObservation>,
        hotbar_specialist: Option<HotbarSpecialistReading>,
        recipe_title_match: Option<&TextMatchResult>,
        capture_ms: f32,
        read_ms: f32,
        frame_size: (u32, u32),
        synthesis_window_rect: Option<PixelRect>,
        synthesis_rois: SynthesisWindowRois,
        buff_panel_empty: Option<bool>,
        dat_reloaded: bool,
        reloaded_snapshot: Option<FfxivProfileSnapshot>,
        cfg: &SharedWorkerConfig,
        rl_model: Option<RlModelHandle>,
        ts_ms: u64,
        on_solve_start: Option<&dyn Fn(u16)>,
    ) -> Result<RuntimeSamplePayload, String> {
        self.ingest_sample_with_full_observations_and_craft_log(
            backend_name,
            window_title,
            obs,
            step_alternatives,
            condition_classification,
            hotbar_gcd,
            duty_steady_hand,
            hotbar_specialist,
            recipe_title_match,
            false,
            capture_ms,
            read_ms,
            frame_size,
            synthesis_window_rect,
            synthesis_rois,
            buff_panel_empty,
            dat_reloaded,
            reloaded_snapshot,
            cfg,
            rl_model,
            ts_ms,
            on_solve_start,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ingest_sample_with_full_observations_and_craft_log(
        &mut self,
        backend_name: &str,
        window_title: &str,
        obs: SynthesisObservation,
        step_alternatives: &[u16],
        condition_classification: Option<ConditionClassification>,
        hotbar_gcd: Option<HotbarGcdReading>,
        duty_steady_hand: Option<DutySteadyHandObservation>,
        hotbar_specialist: Option<HotbarSpecialistReading>,
        recipe_title_match: Option<&TextMatchResult>,
        craft_log_open: bool,
        capture_ms: f32,
        read_ms: f32,
        frame_size: (u32, u32),
        synthesis_window_rect: Option<PixelRect>,
        synthesis_rois: SynthesisWindowRois,
        buff_panel_empty: Option<bool>,
        dat_reloaded: bool,
        reloaded_snapshot: Option<FfxivProfileSnapshot>,
        cfg: &SharedWorkerConfig,
        rl_model: Option<RlModelHandle>,
        ts_ms: u64,
        on_solve_start: Option<&dyn Fn(u16)>,
    ) -> Result<RuntimeSamplePayload, String> {
        let mut forced_resolve = false;
        let mut session_reset_this_frame = false;
        let mut preflight_persist_ops: Vec<SessionPersistOp> = Vec::new();
        let mut preflight_finished_session: Option<(CraftSessionOutcome, ExpertState)> = None;

        if cfg.reset_seq != self.last_reset_seq {
            self.last_reset_seq = cfg.reset_seq;
            let tr = self.disconnect(ts_ms);
            preflight_persist_ops.extend(tr.persist_ops);
            if tr.snapshot.finished_session.is_some() {
                preflight_finished_session = tr.snapshot.finished_session;
            }
            self.reset_cosmic_craft_open_tracking();
            forced_resolve = true;
            session_reset_this_frame = true;
        }

        if !cfg.experimental_cosmic_mission_mode {
            if self.last_experimental_cosmic_mode {
                let db = RecipeDatabase::global();
                self.cosmic_mission
                    .handle_input(CosmicMissionInput::Reset, &db);
                self.cosmic_mission_board_debouncer.reset();
                self.cosmic_board_arm_suppressed_until_close = false;
                self.reset_cosmic_craft_open_tracking();
                self.last_cosmic_notebook_log_state = CosmicNotebookLogState::Absent;
                self.last_experimental_cosmic_mode = false;
                self.reset_solver_search_cache();
                self.cached_solve = None;
                self.cached_solve_step = None;
                self.last_solve_cfg_sig = None;
                forced_resolve = true;
            }
        } else {
            if !self.last_experimental_cosmic_mode {
                self.last_experimental_cosmic_mode = true;
                self.reset_cosmic_craft_open_tracking();
                self.last_solve_cfg_sig = None;
                forced_resolve = true;
            }
            if cfg.cosmic_mission_finish_seq != self.last_cosmic_mission_finish_seq {
                self.last_cosmic_mission_finish_seq = cfg.cosmic_mission_finish_seq;
                let db = RecipeDatabase::global();
                let cancelling_open_board = matches!(
                    self.cosmic_mission.state(),
                    craft_session::CosmicMissionState::ArmedFromMissionBoard {
                        board_open: true,
                        ..
                    }
                );
                self.cosmic_mission
                    .handle_input(CosmicMissionInput::ManualFinish { now_ms: ts_ms }, &db);
                if cancelling_open_board && self.cosmic_mission_board_debouncer.is_confirmed_open()
                {
                    self.cosmic_board_arm_suppressed_until_close = true;
                }
                self.last_solve_cfg_sig = None;
                forced_resolve = true;
            }
        }

        let job_switched = self.last_job.is_some_and(|prev| prev != cfg.job);
        let snapshot_switched = self
            .last_snapshot_rev
            .is_some_and(|prev| prev != cfg.snapshot_rev);
        self.last_job = Some(cfg.job);
        self.last_snapshot_rev = Some(cfg.snapshot_rev);
        if (job_switched || snapshot_switched)
            && self.session_machine.phase() == SessionPhase::Suspended
        {
            let tr = self.disconnect(ts_ms);
            preflight_persist_ops.extend(tr.persist_ops);
            if tr.snapshot.finished_session.is_some() {
                preflight_finished_session = tr.snapshot.finished_session;
            }
            forced_resolve = true;
            session_reset_this_frame = true;
        }

        let layout_kind = SynthesisLayoutKind::from_rois(&synthesis_rois, obs.window_open);

        // Guard (P1): while Suspended or during Staging/Finalized close debounce (`closed_streak > 0`),
        // an incomplete observation lacking BOTH durability and progress MUST NOT be treated as a valid
        // open/resume frame (cannot reset `closed_streak` or mutate tracker / flash ghost HUD).
        if obs.window_open
            && obs.durability.is_none()
            && obs.progress.is_none()
            && self.session_machine.has_pending_close_debounce()
        {
            self.specialist_debouncer.clear_streaks();
            self.craft_log_open_streak = 0;
            let mut suppressed_obs = obs;
            suppressed_obs.window_open = false;
            return Ok(RuntimeSamplePayload {
                backend_name: backend_name.to_string(),
                capture_degraded: None,
                window_title: window_title.to_string(),
                capture_ms,
                read_ms,
                frame_size,
                raw_frame_size: None,
                client_crop: None,
                buffer_to_game_scale: 1.0,
                target_is_foreground: true,
                observation: suppressed_obs,
                condition_classification,
                synthesis_window_rect: None,
                synthesis_relocation_offset: (0.0, 0.0),
                synthesis_rois,
                character_panel_open: false,
                character_stats_reading: None,
                duty_action_layout_mode: self.last_duty_action_mode,
                duty_steady_hand: None,
                cosmic_duty_state: self.cosmic_duty_state,
                cosmic_mission_snapshot: self
                    .build_cosmic_mission_ui_snapshot(cfg.experimental_cosmic_mission_mode, ts_ms),
                cosmic_windows_debug: None,
                recipe_identified: self.recipe_initialized,
                spec: self.tracker.spec().clone(),
                tracked_state: *self.tracker.state(),
                solve_output: self.cached_solve.clone(),
                solve_step: self.cached_solve_step,
                casting_transition: CastingTransitionDiag {
                    drive_mode: self.last_drive_mode,
                    gate_phase: self.turn_gate,
                    ..CastingTransitionDiag::default()
                },
                dat_reloaded,
                reloaded_snapshot,
                physics_residual_ok: self.tracker.efficiency_alert().is_none(),
                splendorous_good_detected: self.tracker.splendorous_good_detected(),
                efficiency_alert: self.tracker.efficiency_alert().cloned(),
                inferred_action: None,
                inferred_action_confidence: None,
                finished_session: preflight_finished_session,
                session_snapshot: self.current_snapshot_noop(),
                persist_ops: preflight_persist_ops,
            });
        }

        if !obs.window_open {
            self.specialist_debouncer.clear_streaks();
            self.reopen_new_craft_candidate = None;
            let pre_close_top1 = self
                .cached_solve
                .as_ref()
                .and_then(|s| s.recommendations.first())
                .map(|r| r.action);
            let had_recent_casting = matches!(
                self.turn_gate,
                TurnGatePhase::Casting { .. } | TurnGatePhase::PostGcdSettle
            ) || self
                .recent_casting_ts_ms
                .is_some_and(|t| ts_ms.saturating_sub(t) <= 6_000);

            let craft_log_confirmed = if self.session_machine.phase() == SessionPhase::Idle {
                self.craft_log_open_streak = 0;
                false
            } else if craft_log_open {
                self.craft_log_open_streak = self.craft_log_open_streak.saturating_add(1);
                self.craft_log_open_streak >= CRAFT_LOG_OPEN_CONFIRM_STREAK
            } else {
                self.craft_log_open_streak = 0;
                false
            };

            let tr = self.session_machine.step(
                SessionInput::FrameClosed {
                    had_recent_casting,
                    last_top1: pre_close_top1,
                    craft_log_confirmed,
                },
                ts_ms,
                unix_now_secs(),
            );
            if !tr.snapshot.pending_terminal {
                self.pre_terminal_tracker_snapshot = None;
            }
            self.sync_lock_flags(tr.lock_recipe_limits);

            let mut tracked_state_out = *self.tracker.state();
            if let Some((CraftSessionOutcome::Completed | CraftSessionOutcome::Failed, final_st)) =
                tr.snapshot.finished_session
            {
                tracked_state_out = final_st;
            }

            if tr.snapshot.phase == SessionPhase::Suspended {
                self.suspended_closed_frames = self.suspended_closed_frames.saturating_add(1);
                // Clear transient pre-occlusion partial streaks without resetting tracker or baselines.
                self.step_advance_streak = None;
                self.settled_cond_divergence_streak = None;
                self.settled_state_divergence_streak = None;
                self.pending_recipe_name_hint = None;
                self.pending_duty_action_hint = None;
                self.duty_availability_pending = None;
                self.duty_charge_value_pending = None;
                self.new_craft_open_streak = 0;
                if self.suspended_closed_frames >= SESSION_CLOSED_CLEAR_STREAK
                    && matches!(
                        self.turn_gate,
                        TurnGatePhase::Casting { .. } | TurnGatePhase::PostGcdSettle
                    )
                {
                    self.turn_gate = TurnGatePhase::Settled;
                    self.post_gcd_settle = None;
                }
            } else if tr.snapshot.phase == SessionPhase::Idle {
                self.tracker.reset();
                self.limits_stabilizer.clear();
                self.recipe_initialized = false;
                self.locked_recipe_lookup = None;
                self.clear_recipe_disambiguation();
                self.clear_cosmic_duty_budget();
                self.session_observed_max_cp = None;
                reset_observed_cp_debounce();
                self.last_used_pinned_spec = false;
                self.reset_solver_search_cache();
                self.cached_solve = None;
                self.cached_solve_step = None;
                self.last_solve_cfg_sig = None;
                self.recent_casting_ts_ms = None;
                self.suspended_closed_frames = 0;
                self.craft_log_open_streak = 0;
                self.clear_casting_gate(true);
            }

            let mut persist_ops = preflight_persist_ops;
            persist_ops.extend(tr.persist_ops);
            let finished_session = tr.snapshot.finished_session.or(preflight_finished_session);
            if cfg.experimental_cosmic_mission_mode {
                self.apply_cosmic_mission_finalized_ops(&persist_ops, ts_ms);
                if tr.snapshot.phase == SessionPhase::Idle {
                    self.reset_cosmic_craft_open_tracking();
                }
            }

            return Ok(RuntimeSamplePayload {
                backend_name: backend_name.to_string(),
                capture_degraded: None,
                window_title: window_title.to_string(),
                capture_ms,
                read_ms,
                frame_size,
                raw_frame_size: None,
                client_crop: None,
                buffer_to_game_scale: 1.0,
                target_is_foreground: true,
                observation: obs,
                condition_classification,
                synthesis_window_rect,
                synthesis_relocation_offset: (0.0, 0.0),
                synthesis_rois,
                character_panel_open: false,
                character_stats_reading: None,
                duty_action_layout_mode: self.last_duty_action_mode,
                duty_steady_hand: None,
                cosmic_duty_state: self.cosmic_duty_state,
                cosmic_mission_snapshot: self
                    .build_cosmic_mission_ui_snapshot(cfg.experimental_cosmic_mission_mode, ts_ms),
                cosmic_windows_debug: None,
                recipe_identified: self.recipe_initialized,
                spec: self.tracker.spec().clone(),
                tracked_state: tracked_state_out,
                solve_output: self.cached_solve.clone(),
                solve_step: self.cached_solve_step,
                casting_transition: CastingTransitionDiag {
                    drive_mode: self.last_drive_mode,
                    gate_phase: self.turn_gate,
                    ..CastingTransitionDiag::default()
                },
                dat_reloaded,
                reloaded_snapshot,
                physics_residual_ok: self.tracker.efficiency_alert().is_none(),
                splendorous_good_detected: self.tracker.splendorous_good_detected(),
                efficiency_alert: self.tracker.efficiency_alert().cloned(),
                inferred_action: None,
                inferred_action_confidence: None,
                finished_session,
                session_snapshot: tr.snapshot,
                persist_ops,
            });
        }

        // 0e. Reopen gate when resuming from `SessionPhase::Suspended`:
        //     Compare raw open observation against the suspended craft snapshot BEFORE recipe-limit
        //     locking or tracker clamping so genuine multi-frame new crafts (2-frame 4-field #1 opener,
        //     3-frame recipe-limits change, or 3-frame sustained mid-craft regression) cleanly finalize
        //     the prior suspended craft as Aborted and reset tracker/baselines, while single-frame OCR
        //     glitches are ignored and same-craft resumes preserve all tracker & hotbar state!
        self.suspended_closed_frames = 0;
        self.craft_log_open_streak = 0;
        if let Some((susp_spec, susp_state)) = self.session_machine.suspended_craft_snapshot() {
            let susp_limits = (
                susp_spec.max_progress,
                susp_spec.max_quality,
                susp_spec.max_durability,
            );
            let susp_step = susp_state.step;
            let susp_prog = susp_state.progress;
            let susp_qual = susp_state.quality;
            let prior_progressed = susp_step > 1 || susp_prog > 0 || susp_qual > 0;

            let raw_limits_opt = match (obs.progress, obs.quality, obs.durability) {
                (Some(p), Some(q), Some(d)) if p.max > 0 && d.max > 0 && d.max <= 120 => {
                    Some((p.max, q.max, d.max as u16))
                }
                _ => None,
            };

            let strong_opener_4field = obs.step == Some(1)
                && obs.progress.is_some_and(|p| p.current == 0)
                && obs.quality.is_some_and(|q| q.current == 0)
                && obs
                    .durability
                    .is_some_and(|d| d.max > 0 && d.current == d.max)
                && obs
                    .observed_buffs
                    .as_ref()
                    .is_none_or(|b| !b.is_high_confidence() || b.is_empty());

            let recipe_limits_changed = raw_limits_opt.is_some_and(|lim| lim != susp_limits);
            let raw_prog_regressed = obs.progress.is_some_and(|p| p.current < susp_prog);
            let raw_qual_regressed = obs.quality.is_some_and(|q| q.current < susp_qual);
            let step_rescued_by_alts = !raw_prog_regressed
                && !raw_qual_regressed
                && (step_alternatives.contains(&susp_step)
                    || step_alternatives.contains(&susp_step.saturating_add(1)));
            let raw_step_regressed =
                !step_rescued_by_alts && obs.step.is_some_and(|s| s < susp_step);
            let mid_craft_regressed =
                raw_step_regressed || raw_prog_regressed || raw_qual_regressed;

            enum ReopenVerdict {
                SameCraftResume,
                PendingConfirmation,
                ConfirmedNewCraft,
            }

            let verdict = if prior_progressed && strong_opener_4field {
                let next_streak = match self.reopen_new_craft_candidate {
                    Some(PipelineReopenCandidate::Opening { limits, streak })
                        if limits == raw_limits_opt =>
                    {
                        streak.saturating_add(1)
                    }
                    _ => 1,
                };
                self.reopen_new_craft_candidate = Some(PipelineReopenCandidate::Opening {
                    limits: raw_limits_opt,
                    streak: next_streak,
                });
                if next_streak >= SESSION_REOPEN_OPENING_CONFIRM_STREAK {
                    ReopenVerdict::ConfirmedNewCraft
                } else {
                    ReopenVerdict::PendingConfirmation
                }
            } else if let Some(new_lim) = raw_limits_opt.filter(|_| recipe_limits_changed) {
                let next_streak = match self.reopen_new_craft_candidate {
                    Some(PipelineReopenCandidate::RecipeChanged { limits, streak })
                        if limits == new_lim =>
                    {
                        streak.saturating_add(1)
                    }
                    _ => 1,
                };
                self.reopen_new_craft_candidate = Some(PipelineReopenCandidate::RecipeChanged {
                    limits: new_lim,
                    streak: next_streak,
                });
                if next_streak >= SESSION_REOPEN_CHANGE_CONFIRM_STREAK {
                    ReopenVerdict::ConfirmedNewCraft
                } else {
                    ReopenVerdict::PendingConfirmation
                }
            } else if mid_craft_regressed {
                let cur_step = obs.step;
                let cur_prog = obs.progress.map(|p| p.current);
                let cur_qual = obs.quality.map(|q| q.current);
                let consistent = match self.reopen_new_craft_candidate {
                    Some(PipelineReopenCandidate::MidCraftRegression {
                        limits,
                        last_step,
                        last_progress,
                        last_quality,
                        ..
                    }) if limits == raw_limits_opt => {
                        let step_ok = match (last_step, cur_step) {
                            (Some(prev), Some(cur)) => cur >= prev && cur <= prev.saturating_add(2),
                            (None, None) => true,
                            _ => false,
                        };
                        let prog_ok = match (last_progress, cur_prog) {
                            (Some(prev), Some(cur)) => cur >= prev,
                            (None, None) => true,
                            _ => false,
                        };
                        let qual_ok = match (last_quality, cur_qual) {
                            (Some(prev), Some(cur)) => cur >= prev,
                            (None, None) => true,
                            _ => false,
                        };
                        step_ok && prog_ok && qual_ok
                    }
                    _ => false,
                };
                let next_streak = if consistent {
                    match self.reopen_new_craft_candidate {
                        Some(PipelineReopenCandidate::MidCraftRegression { streak, .. }) => {
                            streak.saturating_add(1)
                        }
                        _ => 1,
                    }
                } else {
                    1
                };
                self.reopen_new_craft_candidate =
                    Some(PipelineReopenCandidate::MidCraftRegression {
                        limits: raw_limits_opt,
                        last_step: cur_step,
                        last_progress: cur_prog,
                        last_quality: cur_qual,
                        streak: next_streak,
                    });
                if next_streak >= SESSION_REOPEN_CHANGE_CONFIRM_STREAK {
                    ReopenVerdict::ConfirmedNewCraft
                } else {
                    ReopenVerdict::PendingConfirmation
                }
            } else {
                self.reopen_new_craft_candidate = None;
                ReopenVerdict::SameCraftResume
            };

            match verdict {
                ReopenVerdict::PendingConfirmation => {
                    self.specialist_debouncer.clear_streaks();
                    let mut suppressed_obs = obs;
                    suppressed_obs.window_open = false;
                    return Ok(RuntimeSamplePayload {
                        backend_name: backend_name.to_string(),
                        capture_degraded: None,
                        window_title: window_title.to_string(),
                        capture_ms,
                        read_ms,
                        frame_size,
                        raw_frame_size: None,
                        client_crop: None,
                        buffer_to_game_scale: 1.0,
                        target_is_foreground: true,
                        observation: suppressed_obs,
                        condition_classification,
                        synthesis_window_rect: None,
                        synthesis_relocation_offset: (0.0, 0.0),
                        synthesis_rois,
                        character_panel_open: false,
                        character_stats_reading: None,
                        duty_action_layout_mode: self.last_duty_action_mode,
                        duty_steady_hand: None,
                        cosmic_duty_state: self.cosmic_duty_state,
                        cosmic_mission_snapshot: self.build_cosmic_mission_ui_snapshot(
                            cfg.experimental_cosmic_mission_mode,
                            ts_ms,
                        ),
                        cosmic_windows_debug: None,
                        recipe_identified: self.recipe_initialized,
                        spec: self.tracker.spec().clone(),
                        tracked_state: *self.tracker.state(),
                        solve_output: self.cached_solve.clone(),
                        solve_step: self.cached_solve_step,
                        casting_transition: CastingTransitionDiag {
                            drive_mode: self.last_drive_mode,
                            gate_phase: self.turn_gate,
                            ..CastingTransitionDiag::default()
                        },
                        dat_reloaded,
                        reloaded_snapshot,
                        physics_residual_ok: self.tracker.efficiency_alert().is_none(),
                        splendorous_good_detected: self.tracker.splendorous_good_detected(),
                        efficiency_alert: self.tracker.efficiency_alert().cloned(),
                        inferred_action: None,
                        inferred_action_confidence: None,
                        finished_session: preflight_finished_session,
                        session_snapshot: self.current_snapshot_noop(),
                        persist_ops: preflight_persist_ops,
                    });
                }
                ReopenVerdict::ConfirmedNewCraft => {
                    let tr = self.disconnect(ts_ms);
                    preflight_persist_ops.extend(tr.persist_ops);
                    if tr.snapshot.finished_session.is_some() {
                        preflight_finished_session = tr.snapshot.finished_session;
                    }
                    forced_resolve = true;
                    session_reset_this_frame = true;
                }
                ReopenVerdict::SameCraftResume => {}
            }
        } else {
            self.reopen_new_craft_candidate = None;
        }

        // 1. Stabilize recipe limits across frames (locked while Active/Suspended; unlocked only on 2-frame true opening).
        let raw_is_opening = obs.step == Some(1)
            && obs.progress.is_some_and(|p| p.current == 0)
            && obs.quality.is_some_and(|q| q.current == 0)
            && obs
                .durability
                .is_some_and(|d| d.max > 0 && d.current == d.max)
            && obs
                .observed_buffs
                .as_ref()
                .is_none_or(|b| !b.is_high_confidence() || b.is_empty());
        let raw_limits = match (obs.progress, obs.quality, obs.durability) {
            (Some(p), Some(q), Some(d)) if p.max > 0 && d.max > 0 && d.max <= 120 => {
                Some((p.max, q.max, d.max as u16))
            }
            _ => None,
        };
        let decision = self
            .limits_stabilizer
            .observe_with_opening(raw_limits, raw_is_opening);
        if matches!(decision, LimitsDecision::IgnoreGlitch { .. }) {
            self.specialist_debouncer.clear_streaks();
            return Ok(RuntimeSamplePayload {
                backend_name: backend_name.to_string(),
                capture_degraded: None,
                window_title: window_title.to_string(),
                capture_ms,
                read_ms,
                frame_size,
                raw_frame_size: None,
                client_crop: None,
                buffer_to_game_scale: 1.0,
                target_is_foreground: true,
                observation: obs,
                condition_classification,
                synthesis_window_rect,
                synthesis_relocation_offset: (0.0, 0.0),
                synthesis_rois,
                character_panel_open: false,
                character_stats_reading: None,
                duty_action_layout_mode: self.last_duty_action_mode,
                duty_steady_hand,
                cosmic_duty_state: self.cosmic_duty_state,
                cosmic_mission_snapshot: self
                    .build_cosmic_mission_ui_snapshot(cfg.experimental_cosmic_mission_mode, ts_ms),
                cosmic_windows_debug: None,
                recipe_identified: self.recipe_initialized,
                spec: self.tracker.spec().clone(),
                tracked_state: *self.tracker.state(),
                solve_output: self.cached_solve.clone(),
                solve_step: self.cached_solve_step,
                casting_transition: CastingTransitionDiag {
                    drive_mode: self.last_drive_mode,
                    gate_phase: self.turn_gate,
                    ..CastingTransitionDiag::default()
                },
                dat_reloaded,
                reloaded_snapshot,
                physics_residual_ok: self.tracker.efficiency_alert().is_none(),
                splendorous_good_detected: self.tracker.splendorous_good_detected(),
                efficiency_alert: self.tracker.efficiency_alert().cloned(),
                inferred_action: None,
                inferred_action_confidence: None,
                finished_session: preflight_finished_session,
                session_snapshot: self.current_snapshot_noop(),
                persist_ops: preflight_persist_ops,
            });
        }

        // 1a. `pending_terminal` 2nd-frame guard BEFORE tracker sanitization:
        //     Frame 1 already ingested the candidate terminal state into `self.tracker`. If we
        //     sanitized Frame 2 against that poisoned terminal tracker, monotonicity clamping would
        //     force Frame 2 back to terminal and trigger a false confirmation! Evaluate raw
        //     terminality against the pre-terminal snapshot first, and restore `self.tracker`
        //     immediately whenever Frame 2 is genuinely non-terminal.
        let mut reverted_from_pending_terminal = false;
        if self.session_machine.has_pending_terminal() {
            let ref_state = self
                .pre_terminal_tracker_snapshot
                .as_ref()
                .map(|t| *t.state())
                .unwrap_or(*self.tracker.state());
            let raw_eff_max_prog = obs
                .progress
                .map(|p| p.max)
                .filter(|&m| m > 0)
                .unwrap_or(self.tracker.spec().max_progress);
            let raw_step_for_term = obs.step.unwrap_or(self.tracker.state().step);
            let step_diff_for_term = raw_step_for_term.saturating_sub(ref_state.step);
            let max_drop_for_term = if step_diff_for_term == 0 {
                0
            } else {
                step_diff_for_term.saturating_mul(20)
            };
            let raw_dur_zero_valid = obs.durability.is_some_and(|d| {
                d.current == 0 && u32::from(ref_state.durability) <= u32::from(max_drop_for_term)
            });
            let raw_is_terminal_obs = obs
                .progress
                .is_some_and(|p| raw_eff_max_prog > 0 && p.current >= raw_eff_max_prog)
                || raw_dur_zero_valid;

            if !raw_is_terminal_obs
                && let Some(prev_tracker) = self.pre_terminal_tracker_snapshot.take()
            {
                self.tracker = prev_tracker;
                reverted_from_pending_terminal = true;
                forced_resolve = true;
            }
        }

        // 1b. Physics sanity preview for spec lookup & gate evaluation, preserving `raw_obs`
        //     so tracker only runs on confirmed transitions or initial lock.
        let raw_obs = obs;
        let obs = self
            .tracker
            .sanitize_observation_with_step_alternatives(&raw_obs, step_alternatives);

        // 2. Update recipe spec from pinned manual override or live observation limits.
        //    Manual stats / CP / toggle edits unconditionally overwrite `spec` (higher OR lower)
        //    and trigger memory-only re-solve (zero DB writes while idle).
        let cur_profile_key = ProfileLookupKey::from_cfg(cfg);
        if let Some(obs_cp) = obs.cp {
            let seen_max = obs_cp.max.max(obs_cp.current).min(u32::from(u16::MAX)) as u16;
            if seen_max > 0 {
                self.session_observed_max_cp = Some(
                    self.session_observed_max_cp
                        .map_or(seen_max, |prev| prev.max(seen_max)),
                );
            }
        }
        let prev_spec_snapshot = (
            self.tracker.spec().base_progress,
            self.tracker.spec().base_quality,
            self.tracker.spec().max_cp,
            self.tracker.spec().specialist,
            self.tracker.spec().splendorous_good_bonus,
        );
        let pre_gcd_dimmed = hotbar_gcd.is_some_and(|g| g.gcd_active);
        let pre_terminal =
            self.recipe_initialized && self.tracker.state().is_terminal(self.tracker.spec());
        let mut confirmed_duty_charges: Option<u8> = None;
        if let Some(ref pinned) = cfg.pinned_spec {
            let same_pinned = self.recipe_initialized
                && self.tracker.spec().recipe_id == pinned.recipe_id
                && self.tracker.spec().name_cn == pinned.name_cn
                && self.tracker.spec().max_progress == pinned.max_progress
                && self.tracker.spec().max_quality == pinned.max_quality
                && self.tracker.spec().max_durability == pinned.max_durability
                && self.tracker.spec().max_cp == pinned.max_cp
                && self.tracker.spec().base_progress == pinned.base_progress
                && self.tracker.spec().base_quality == pinned.base_quality
                && self.tracker.spec().specialist == pinned.specialist
                && self.tracker.spec().splendorous_good_bonus == pinned.splendorous_good_bonus
                && self.tracker.spec().recipe_job_level == pinned.recipe_job_level
                && self.tracker.spec().stellar_steady_hand_charges
                    == pinned.stellar_steady_hand_charges
                && self.tracker.spec().material_miracle_charges == pinned.material_miracle_charges;
            if !same_pinned {
                self.tracker.set_spec(pinned.clone());
                forced_resolve = true;
            }
            self.locked_recipe_lookup = None;
            self.clear_recipe_disambiguation();
            self.last_used_pinned_spec = true;
            self.recipe_initialized = true;
        } else {
            let prev_profile_cp = self.locked_recipe_lookup.map(|(_, k)| k.cp);
            let prev_locked_job = self.locked_recipe_lookup.map(|(_, k)| k.job);
            if prev_locked_job.is_some_and(|j| j != cur_profile_key.job) {
                self.clear_recipe_disambiguation();
            }
            let manual_cp_edited =
                prev_profile_cp.is_some_and(|prev_cp| prev_cp != cur_profile_key.cp);
            if manual_cp_edited {
                self.session_observed_max_cp = None;
                reset_observed_cp_debounce();
            }

            let mut skip_recipe_rescan = false;
            let stabilized_limits = match decision {
                LimitsDecision::Switch { limits, is_initial } => {
                    if !is_initial {
                        if self.session_machine.has_started()
                            || self.session_machine.has_pending_terminal()
                        {
                            let tr_disc = self.session_machine.step(
                                SessionInput::Disconnect,
                                ts_ms,
                                unix_now_secs(),
                            );
                            self.sync_lock_flags(tr_disc.lock_recipe_limits);
                            preflight_persist_ops.extend(tr_disc.persist_ops);
                            if tr_disc.snapshot.finished_session.is_some() {
                                preflight_finished_session = tr_disc.snapshot.finished_session;
                            }
                        }
                        self.pre_terminal_tracker_snapshot = None;
                        self.reset_solver_search_cache();
                        self.cached_solve = None;
                        self.cached_solve_step = None;
                        self.clear_casting_gate(true);
                        self.clear_cosmic_duty_budget();
                        forced_resolve = true;
                        session_reset_this_frame = true;
                    }
                    self.locked_recipe_lookup = None;
                    self.clear_recipe_disambiguation();
                    self.duty_availability_pending = None;
                    self.duty_charge_value_pending = None;
                    reset_observed_cp_debounce();
                    self.session_observed_max_cp = obs
                        .cp
                        .map(|c| c.max.max(c.current).min(u32::from(u16::MAX)) as u16)
                        .filter(|&v| v > 0);
                    Some(limits)
                }
                LimitsDecision::Keep { limits } => Some(limits),
                LimitsDecision::NoneYet | LimitsDecision::IgnoreGlitch { .. } => None,
            };

            // 2b. 3 路消歧信号确认（仅在非固定配方、非 GCD 变暗、非终态时推进防抖）：
            //     (a) Synthesis N47 配方标题：单帧高置信 (score>=0.60 && margin>=0.12) 或连续 2 帧一致即锁定；
            //     (b) _ActionContents 任务指令 1：连续 2 帧兼容观测即锁定（单槽无技能 / 双槽图标 + 上限 y）。
            let name_hint_updated = self.advance_recipe_name_disambiguation(recipe_title_match);
            let (duty_hint_updated, disambig_duty_charges) = self
                .advance_duty_action_disambiguation(duty_steady_hand, pre_gcd_dimmed, pre_terminal);
            confirmed_duty_charges = disambig_duty_charges;
            let disambiguation_updated = name_hint_updated || duty_hint_updated;

            if matches!(decision, LimitsDecision::Keep { .. })
                && let Some(limits) = stabilized_limits
                && !disambiguation_updated
                && self.recipe_initialized
                && !self.last_used_pinned_spec
                && self.locked_recipe_lookup == Some((limits, cur_profile_key))
            {
                // Fast path: recipe & profile are locked on `LimitsDecision::Keep`.
                // Do NOT rescan all 13,800+ recipes or overwrite online efficiency calibration;
                // only monotonically lift `max_cp` if food/potion CP just became readable.
                if let Some(obs_max_cp) = self.session_observed_max_cp
                    && obs_max_cp > self.tracker.spec().max_cp
                {
                    let mut updated = self.tracker.spec().clone();
                    updated.max_cp = obs_max_cp;
                    self.tracker.set_spec(updated);
                    forced_resolve = true;
                }
                skip_recipe_rescan = true;
            }

            if !skip_recipe_rescan {
                let effective_obs_cp = obs.cp.or_else(|| {
                    (!manual_cp_edited)
                        .then_some(self.session_observed_max_cp)
                        .flatten()
                        .map(|m| vision::ValuePair::new(u32::from(m), u32::from(m)))
                });
                let hints = self.current_disambiguation_hints();
                if let Some(limits) = stabilized_limits
                    && let Some(res) = identify_recipe_detailed(
                        limits,
                        &cfg.profile,
                        Some(cfg.job),
                        effective_obs_cp,
                        obs.condition,
                        true,
                        layout_kind.as_collectable_hint(),
                        &hints,
                    )
                {
                    let spec_changed = self.tracker.set_spec_if_changed(res.spec);
                    self.locked_recipe_collision = Some(res.collision);
                    self.locked_recipe_lookup = Some((limits, cur_profile_key));
                    self.last_used_pinned_spec = false;
                    self.recipe_initialized = true;
                    if spec_changed {
                        self.reset_solver_search_cache();
                        forced_resolve = true;
                    }
                } else if !self.recipe_initialized
                    && let (Some(p), Some(q)) = (obs.progress, obs.quality)
                    && p.max > 0
                    && let Some(res) = identify_recipe_from_pq_detailed(
                        (p.max, q.max),
                        &cfg.profile,
                        Some(cfg.job),
                        effective_obs_cp,
                        obs.condition,
                        true,
                        layout_kind.as_collectable_hint(),
                        &hints,
                    )
                {
                    let inferred_limits = (
                        res.spec.max_progress,
                        res.spec.max_quality,
                        res.spec.max_durability,
                    );
                    let _ = self
                        .limits_stabilizer
                        .observe_with_opening(Some(inferred_limits), raw_is_opening);
                    self.tracker.set_spec(res.spec);
                    self.locked_recipe_collision = Some(res.collision);
                    self.locked_recipe_lookup = Some((inferred_limits, cur_profile_key));
                    self.last_used_pinned_spec = false;
                    self.recipe_initialized = true;
                    forced_resolve = true;
                } else if self.recipe_initialized {
                    let (_, _, eff_cp) = cfg.profile.effective_stats();
                    let desired_max_cp = if manual_cp_edited {
                        eff_cp
                    } else {
                        eff_cp.max(self.session_observed_max_cp.unwrap_or(0))
                    };
                    if self.tracker.spec().specialist != cfg.profile.is_specialist()
                        || self.tracker.spec().splendorous_good_bonus
                            != cfg.profile.splendorous_good_bonus
                        || self.tracker.spec().max_cp != desired_max_cp
                    {
                        let mut updated = self.tracker.spec().clone();
                        updated.specialist = cfg.profile.is_specialist();
                        updated.splendorous_good_bonus = cfg.profile.splendorous_good_bonus;
                        updated.max_cp = desired_max_cp;
                        self.tracker.set_spec(updated);
                        forced_resolve = true;
                    }
                    self.last_used_pinned_spec = false;
                }
            }
        }
        let cur_spec_snapshot = (
            self.tracker.spec().base_progress,
            self.tracker.spec().base_quality,
            self.tracker.spec().max_cp,
            self.tracker.spec().specialist,
            self.tracker.spec().splendorous_good_bonus,
        );
        if self.recipe_initialized && cur_spec_snapshot != prev_spec_snapshot {
            forced_resolve = true;
        }

        // Guard: never feed an uninitialized cold-start placeholder recipe into tracker, solver, or UI.
        if !self.recipe_initialized {
            self.specialist_debouncer.clear_streaks();
            self.cached_solve = None;
            self.cached_solve_step = None;
            return Ok(RuntimeSamplePayload {
                backend_name: backend_name.to_string(),
                capture_degraded: None,
                window_title: window_title.to_string(),
                capture_ms,
                read_ms,
                frame_size,
                raw_frame_size: None,
                client_crop: None,
                buffer_to_game_scale: 1.0,
                target_is_foreground: true,
                observation: raw_obs,
                condition_classification,
                synthesis_window_rect,
                synthesis_relocation_offset: (0.0, 0.0),
                synthesis_rois,
                character_panel_open: false,
                character_stats_reading: None,
                duty_action_layout_mode: self.last_duty_action_mode,
                duty_steady_hand,
                cosmic_duty_state: CosmicDutyCraftState::default(),
                cosmic_mission_snapshot: self
                    .build_cosmic_mission_ui_snapshot(cfg.experimental_cosmic_mission_mode, ts_ms),
                cosmic_windows_debug: None,
                recipe_identified: false,
                spec: self.tracker.spec().clone(),
                tracked_state: *self.tracker.state(),
                solve_output: None,
                solve_step: None,
                casting_transition: CastingTransitionDiag {
                    drive_mode: self.last_drive_mode,
                    gate_phase: self.turn_gate,
                    ..CastingTransitionDiag::default()
                },
                dat_reloaded,
                reloaded_snapshot,
                physics_residual_ok: true,
                splendorous_good_detected: false,
                efficiency_alert: None,
                inferred_action: None,
                inferred_action_confidence: None,
                finished_session: preflight_finished_session,
                session_snapshot: self.current_snapshot_noop(),
                persist_ops: preflight_persist_ops,
            });
        }

        // 2a-bis. Sync single-craft Cosmic duty-action limit state (`limit_enabled` / `per_craft_limit`)
        //         with the identified recipe and live user config (immediate effect at any step).
        if self.sync_cosmic_duty_budget_with_spec_and_cfg(cfg) {
            forced_resolve = true;
        }
        // Apply 2-frame confirmed disambiguation `x/y` charges immediately (especially when
        // disambiguation just switched recipes on frame 2, avoiding an extra frame of delay).
        if let Some(cur) = confirmed_duty_charges
            && !pre_gcd_dimmed
            && !pre_terminal
            && self.cosmic_duty_state.action_kind.is_some()
            && let Some(d_obs) = duty_steady_hand
            && d_obs.source != DutySteadyHandObservationSource::SingleSlotLayout
            && let Some((ocr_cur, ocr_max)) = d_obs.ocr_fraction
            && ocr_cur == cur
            && ocr_cur <= ocr_max
            && ocr_max == self.cosmic_duty_state.recipe_max_charges
            && self.commit_observed_duty_pool_charges(ocr_cur, ocr_max)
        {
            forced_resolve = true;
        }

        // 3. Explicit dual drive mode (GcdDriven when hotbar baseline_ready == true and not demoted; StepOnly otherwise).
        let mut drive_mode =
            if !self.gcd_demoted_for_session && hotbar_gcd.is_some_and(|g| g.baseline_ready) {
                TrackingDriveMode::GcdDriven
            } else {
                TrackingDriveMode::StepOnly
            };
        if drive_mode != self.last_drive_mode {
            tracing::info!(
                prev_mode = ?self.last_drive_mode,
                next_mode = ?drive_mode,
                "tracking drive mode switched"
            );
            self.last_drive_mode = drive_mode;
            if drive_mode == TrackingDriveMode::StepOnly
                && matches!(
                    self.turn_gate,
                    TurnGatePhase::Casting { .. } | TurnGatePhase::PostGcdSettle
                )
            {
                self.turn_gate = TurnGatePhase::Settled;
                self.post_gcd_settle = None;
            }
        }

        let gcd_active = hotbar_gcd.is_some_and(|g| g.gcd_active);
        let raw_signal_a = drive_mode == TrackingDriveMode::GcdDriven && gcd_active;
        if !raw_signal_a {
            self.gate_suppressed_until_clear = false;
        }

        let prev_state = *self.tracker.state();
        let eff_max_prog = obs
            .progress
            .map(|p| p.max)
            .filter(|&m| m > 0)
            .unwrap_or(self.tracker.spec().max_progress);
        let raw_step_eff = {
            let raw_implausible = match raw_obs.step {
                None => true,
                Some(s) => s < prev_state.step || s > prev_state.step.saturating_add(2),
            };
            if raw_implausible
                && !step_alternatives.is_empty()
                && let Some(rescued) = obs.step
            {
                rescued
            } else {
                raw_obs.step.unwrap_or(prev_state.step)
            }
        };
        let step_diff_for_term = raw_step_eff.saturating_sub(prev_state.step);
        let max_dur_drop_for_term = if step_diff_for_term == 0 {
            0
        } else {
            step_diff_for_term.saturating_mul(20)
        };
        let dur_zero_physically_valid = raw_obs.durability.is_some_and(|d| {
            d.current == 0
                && (self.turn_gate == TurnGatePhase::Unlocked
                    || u32::from(prev_state.durability) <= u32::from(max_dur_drop_for_term))
        });
        let is_terminal_obs = obs
            .progress
            .is_some_and(|p| eff_max_prog > 0 && p.current >= eff_max_prog)
            || dur_zero_physically_valid;

        let mut should_ingest_tracker = false;
        let mut ingest_obs_for_tracker = raw_obs.clone();
        let mut is_transition = false;
        let mut missed_gcd_sync = false;
        let mut call_session_machine = false;
        let mut duty_changed = false;
        let mut pending_step_only_suppress = false;
        let mut step_only_badge_detail: Option<String> = None;

        match self.turn_gate {
            TurnGatePhase::Unlocked => {
                // First valid open frame: lock initial `pending_state` and enter Settled.
                should_ingest_tracker = true;
                call_session_machine = true;
                self.post_gcd_settle = None;
                self.step_advance_streak = None;
                self.settled_cond_divergence_streak = None;
                self.settled_state_divergence_streak = None;
                self.new_craft_open_streak = 0;
                self.specialist_debouncer.clear_streaks();
                self.turn_gate = TurnGatePhase::Settled;
            }
            TurnGatePhase::Casting { since_ms } => {
                self.duty_availability_pending = None;
                self.duty_charge_value_pending = None;
                self.specialist_debouncer.clear_streaks();
                self.recent_casting_ts_ms = Some(ts_ms);
                if raw_signal_a {
                    let elapsed_ms = ts_ms.saturating_sub(since_ms);
                    if elapsed_ms >= CASTING_GATE_TIMEOUT_MS {
                        self.casting_gate_timeout_count =
                            self.casting_gate_timeout_count.saturating_add(1);
                        tracing::warn!(
                            elapsed_ms,
                            timeouts = self.casting_gate_timeout_count,
                            "GCD casting gate hit safety timeout; resetting baseline and returning to Settled"
                        );
                        self.gate_suppressed_until_clear = true;
                        self.need_gcd_baseline_reset = true;
                        self.post_gcd_settle = None;
                        self.turn_gate = TurnGatePhase::Settled;
                        if self.casting_gate_timeout_count >= 2 && !self.gcd_demoted_for_session {
                            self.gcd_demoted_for_session = true;
                            self.need_gcd_force_demote = true;
                            drive_mode = TrackingDriveMode::StepOnly;
                            self.last_drive_mode = TrackingDriveMode::StepOnly;
                            tracing::warn!(
                                timeouts = self.casting_gate_timeout_count,
                                step = prev_state.step,
                                "GcdDriven health watchdog: demoting craft session to StepOnly after repeated casting gate timeouts"
                            );
                        }
                    } else {
                        let detail = hotbar_gcd
                            .map(|g| format!("GCD 变暗 {}/{}", g.dimmed_slots, g.eligible_slots))
                            .unwrap_or_else(|| "GCD 冷却中".to_string());
                        return Ok(self.build_frozen_payload(
                            backend_name,
                            window_title,
                            capture_ms,
                            read_ms,
                            frame_size,
                            obs,
                            condition_classification,
                            synthesis_window_rect,
                            synthesis_rois,
                            duty_steady_hand,
                            dat_reloaded,
                            reloaded_snapshot,
                            CastingTransitionDiag {
                                is_casting_transition: true,
                                badge_detail: Some(detail),
                                drive_mode,
                                gate_phase: self.turn_gate,
                                missed_gcd_sync: false,
                            },
                        ));
                    }
                } else {
                    // GCD recovered to bright -> enter PostGcdSettle (keep extinguished up to
                    // SETTLE_WAIT_TIMEOUT_MS, require 2 consecutive identical core observations).
                    // Hotbar is already bright: sample duty & specialist availability immediately.
                    self.turn_gate = TurnGatePhase::PostGcdSettle;
                    let step_advanced = raw_step_eff > prev_state.step;
                    let same_step_changed = raw_step_eff == prev_state.step
                        && (is_terminal_obs || has_same_step_panel_change(&prev_state, &raw_obs));
                    let quiet_sig = (step_advanced || same_step_changed).then(|| {
                        (
                            compute_core_panel_quiet_sig(raw_step_eff, &obs, &raw_obs),
                            1,
                        )
                    });
                    self.post_gcd_settle = Some(PostGcdSettleState {
                        entered_ms: ts_ms,
                        quiet_sig,
                    });
                    let _ = self.update_duty_availability_debounced(duty_steady_hand, false);
                    if !is_terminal_obs
                        && (self.tracker.spec().specialist || self.tracker.spec().job_level >= 100)
                    {
                        let _ = self.update_specialist_availability_debounced(
                            hotbar_specialist,
                            &raw_obs,
                            &obs,
                        );
                    }
                    return Ok(self.build_frozen_payload(
                        backend_name,
                        window_title,
                        capture_ms,
                        read_ms,
                        frame_size,
                        obs,
                        condition_classification,
                        synthesis_window_rect,
                        synthesis_rois,
                        duty_steady_hand,
                        dat_reloaded,
                        reloaded_snapshot,
                        CastingTransitionDiag {
                            is_casting_transition: true,
                            badge_detail: Some("GCD 恢复 · 等待结算稳定".to_string()),
                            drive_mode,
                            gate_phase: self.turn_gate,
                            missed_gcd_sync: false,
                        },
                    ));
                }
            }
            TurnGatePhase::PostGcdSettle => {
                let mut settle = self.post_gcd_settle.unwrap_or(PostGcdSettleState {
                    entered_ms: ts_ms,
                    quiet_sig: None,
                });
                let step_advanced = raw_step_eff > prev_state.step;
                let same_step_changed = raw_step_eff == prev_state.step
                    && (is_terminal_obs || has_same_step_panel_change(&prev_state, &raw_obs));
                let timed_out = ts_ms.saturating_sub(settle.entered_ms) >= SETTLE_WAIT_TIMEOUT_MS;
                let mut wait_badge: Option<String> = None;

                if raw_signal_a && !self.gate_suppressed_until_clear && !is_terminal_obs {
                    self.post_gcd_settle = None;
                    self.step_advance_streak = None;
                    self.settled_cond_divergence_streak = None;
                    self.settled_state_divergence_streak = None;
                    self.recent_casting_ts_ms = Some(ts_ms);
                    self.turn_gate = TurnGatePhase::Casting { since_ms: ts_ms };
                    if step_advanced || same_step_changed {
                        self.consecutive_missed_gcd_syncs = 0;
                        if raw_step_eff == prev_state.step {
                            lock_same_step_pqd(&mut ingest_obs_for_tracker, &prev_state);
                        }
                        should_ingest_tracker = true;
                        is_transition = true;
                        call_session_machine = true;
                    } else {
                        self.duty_availability_pending = None;
                        self.duty_charge_value_pending = None;
                        self.specialist_debouncer.clear_streaks();
                        wait_badge = Some(
                            hotbar_gcd
                                .map(|g| {
                                    format!("GCD 变暗 {}/{}", g.dimmed_slots, g.eligible_slots)
                                })
                                .unwrap_or_else(|| "GCD 冷却中".to_string()),
                        );
                    }
                } else if step_advanced || same_step_changed {
                    let core_sig = compute_core_panel_quiet_sig(raw_step_eff, &obs, &raw_obs);
                    let next_streak = match settle.quiet_sig {
                        Some((prev_sig, n)) if prev_sig == core_sig => n.saturating_add(1),
                        _ => 1,
                    };
                    settle.quiet_sig = Some((core_sig, next_streak));
                    if is_terminal_obs || next_streak >= 2 || timed_out {
                        self.consecutive_missed_gcd_syncs = 0;
                        if raw_step_eff == prev_state.step && !is_terminal_obs {
                            lock_same_step_pqd(&mut ingest_obs_for_tracker, &prev_state);
                        }
                        should_ingest_tracker = true;
                        is_transition = true;
                        call_session_machine = true;
                        self.post_gcd_settle = None;
                        self.step_advance_streak = None;
                        self.settled_cond_divergence_streak = None;
                        self.settled_state_divergence_streak = None;
                        self.turn_gate = TurnGatePhase::Settled;
                    } else {
                        self.post_gcd_settle = Some(settle);
                        wait_badge = Some("等待状态稳定…".to_string());
                    }
                } else {
                    settle.quiet_sig = None;
                    if !timed_out {
                        self.post_gcd_settle = Some(settle);
                        wait_badge = Some("GCD 恢复 · 等待结算稳定".to_string());
                    } else {
                        tracing::debug!(
                            mode = "gcd_driven",
                            step = prev_state.step,
                            "PostGcdSettle: no panel state change within wait window; returning to Settled with 0 writes"
                        );
                        duty_changed =
                            self.update_duty_availability_debounced(duty_steady_hand, false);
                        self.post_gcd_settle = None;
                        self.step_advance_streak = None;
                        self.settled_cond_divergence_streak = None;
                        self.settled_state_divergence_streak = None;
                        self.turn_gate = TurnGatePhase::Settled;
                    }
                }

                if let Some(badge) = wait_badge {
                    if self.turn_gate == TurnGatePhase::PostGcdSettle {
                        let _ = self.update_duty_availability_debounced(duty_steady_hand, false);
                        if !is_terminal_obs
                            && (self.tracker.spec().specialist
                                || self.tracker.spec().job_level >= 100)
                        {
                            let _ = self.update_specialist_availability_debounced(
                                hotbar_specialist,
                                &raw_obs,
                                &obs,
                            );
                        }
                    }
                    return Ok(self.build_frozen_payload(
                        backend_name,
                        window_title,
                        capture_ms,
                        read_ms,
                        frame_size,
                        obs,
                        condition_classification,
                        synthesis_window_rect,
                        synthesis_rois,
                        duty_steady_hand,
                        dat_reloaded,
                        reloaded_snapshot,
                        CastingTransitionDiag {
                            is_casting_transition: true,
                            badge_detail: Some(badge),
                            drive_mode,
                            gate_phase: self.turn_gate,
                            missed_gcd_sync: false,
                        },
                    ));
                }
            }
            TurnGatePhase::Settled => {
                if drive_mode == TrackingDriveMode::GcdDriven
                    && raw_signal_a
                    && !self.gate_suppressed_until_clear
                    && !is_terminal_obs
                    && !self.session_machine.has_pending_terminal()
                {
                    self.post_gcd_settle = None;
                    self.step_advance_streak = None;
                    self.settled_cond_divergence_streak = None;
                    self.settled_state_divergence_streak = None;
                    self.duty_availability_pending = None;
                    self.duty_charge_value_pending = None;
                    self.specialist_debouncer.clear_streaks();
                    self.recent_casting_ts_ms = Some(ts_ms);
                    self.turn_gate = TurnGatePhase::Casting { since_ms: ts_ms };
                    let detail = hotbar_gcd
                        .map(|g| format!("GCD 变暗 {}/{}", g.dimmed_slots, g.eligible_slots))
                        .unwrap_or_else(|| "GCD 冷却中".to_string());
                    return Ok(self.build_frozen_payload(
                        backend_name,
                        window_title,
                        capture_ms,
                        read_ms,
                        frame_size,
                        obs,
                        condition_classification,
                        synthesis_window_rect,
                        synthesis_rois,
                        duty_steady_hand,
                        dat_reloaded,
                        reloaded_snapshot,
                        CastingTransitionDiag {
                            is_casting_transition: true,
                            badge_detail: Some(detail),
                            drive_mode,
                            gate_phase: self.turn_gate,
                            missed_gcd_sync: false,
                        },
                    ));
                }

                // Subcase A: 2nd frame while `pending_terminal` is armed (confirming terminal or reverting false glitch)
                if self.session_machine.has_pending_terminal() {
                    call_session_machine = true;
                    if !is_terminal_obs || reverted_from_pending_terminal {
                        self.step_advance_streak = None;
                        self.settled_cond_divergence_streak = None;
                        self.settled_state_divergence_streak = None;
                    }
                } else if raw_is_opening
                    && (prev_state.step > 1 || prev_state.progress > 0 || prev_state.quality > 0)
                    && !is_terminal_obs
                {
                    // Subcase B: Genuine fresh opening while Crafting / Finalized
                    self.new_craft_open_streak = self.new_craft_open_streak.saturating_add(1);
                    let need_frames = if self.session_machine.phase() == SessionPhase::Finalized {
                        1
                    } else {
                        2
                    };
                    if self.new_craft_open_streak >= need_frames {
                        self.new_craft_open_streak = 0;
                        self.post_gcd_settle = None;
                        self.step_advance_streak = None;
                        self.settled_cond_divergence_streak = None;
                        self.settled_state_divergence_streak = None;
                        if self.session_machine.has_started()
                            || self.session_machine.has_pending_terminal()
                        {
                            let tr_disc = self.session_machine.step(
                                SessionInput::Disconnect,
                                ts_ms,
                                unix_now_secs(),
                            );
                            self.sync_lock_flags(tr_disc.lock_recipe_limits);
                            preflight_persist_ops.extend(tr_disc.persist_ops);
                            if tr_disc.snapshot.finished_session.is_some() {
                                preflight_finished_session = tr_disc.snapshot.finished_session;
                            }
                            self.pre_terminal_tracker_snapshot = None;
                        }
                        self.tracker.reset();
                        self.clear_recipe_disambiguation();
                        self.locked_recipe_lookup = None;
                        self.init_cosmic_duty_budget_for_current_spec(
                            cfg.cosmic_duty_limit_enabled,
                            cfg.cosmic_duty_per_craft_limit,
                        );
                        self.reset_gcd_watchdog();
                        self.reset_specialist_availability_state(true);
                        self.recent_casting_ts_ms = None;
                        self.reset_solver_search_cache();
                        self.cached_solve = None;
                        self.cached_solve_step = None;
                        forced_resolve = true;
                        session_reset_this_frame = true;
                        should_ingest_tracker = true;
                        call_session_machine = true;
                    }
                } else {
                    self.new_craft_open_streak = 0;
                    let can_advance_step = raw_step_eff > prev_state.step && {
                        let stat_changed = raw_obs
                            .progress
                            .is_some_and(|p| p.current != prev_state.progress)
                            || raw_obs
                                .quality
                                .is_some_and(|q| q.current != prev_state.quality)
                            || raw_obs
                                .durability
                                .is_some_and(|d| d.current != u32::from(prev_state.durability))
                            || raw_obs
                                .cp
                                .is_some_and(|c| c.current != u32::from(prev_state.cp));
                        raw_step_eff <= prev_state.step.saturating_add(2) || stat_changed
                    };

                    if can_advance_step {
                        // Subcase C: craft_step increased without GCD -> extinguish on frame 1,
                        // commit after 2 consecutive identical core observations (or unified cap).
                        self.settled_cond_divergence_streak = None;
                        self.settled_state_divergence_streak = None;
                        let core_sig = compute_core_panel_quiet_sig(raw_step_eff, &obs, &raw_obs);
                        let (first_seen_ms, streak) = match self.step_advance_streak {
                            Some(prev) if prev.step == raw_step_eff => {
                                let next_streak = if prev.quiet_sig == core_sig {
                                    prev.streak.saturating_add(1)
                                } else {
                                    1
                                };
                                (prev.first_seen_ms, next_streak)
                            }
                            _ => (ts_ms, 1),
                        };
                        let timed_out = ts_ms.saturating_sub(first_seen_ms)
                            >= SETTLE_WAIT_TIMEOUT_MS
                            && self
                                .step_advance_streak
                                .is_some_and(|prev| prev.step == raw_step_eff);
                        self.step_advance_streak = Some(StepAdvancePending {
                            step: raw_step_eff,
                            first_seen_ms,
                            quiet_sig: core_sig,
                            streak,
                        });
                        if is_terminal_obs || streak >= 2 || timed_out {
                            self.step_advance_streak = None;
                            if drive_mode == TrackingDriveMode::GcdDriven {
                                missed_gcd_sync = true;
                                self.consecutive_missed_gcd_syncs =
                                    self.consecutive_missed_gcd_syncs.saturating_add(1);
                                tracing::info!(
                                    mode = "gcd_driven",
                                    event = "MissedGcdSync",
                                    consecutive_misses = self.consecutive_missed_gcd_syncs,
                                    from_step = prev_state.step,
                                    to_step = raw_step_eff,
                                    step_diff = raw_step_eff.saturating_sub(prev_state.step),
                                    "MissedGcdSync: advancing after 2-frame stable craft_step increment"
                                );
                                if self.consecutive_missed_gcd_syncs >= 2
                                    && !self.gcd_demoted_for_session
                                {
                                    self.gcd_demoted_for_session = true;
                                    self.need_gcd_force_demote = true;
                                    drive_mode = TrackingDriveMode::StepOnly;
                                    self.last_drive_mode = TrackingDriveMode::StepOnly;
                                    tracing::warn!(
                                        consecutive_misses = self.consecutive_missed_gcd_syncs,
                                        from_step = prev_state.step,
                                        to_step = raw_step_eff,
                                        "GcdDriven health watchdog: demoting craft session to StepOnly after consecutive MissedGcdSync transitions"
                                    );
                                }
                            }
                            should_ingest_tracker = true;
                            is_transition = true;
                            call_session_machine = true;
                        } else {
                            pending_step_only_suppress = true;
                            step_only_badge_detail = Some("等待状态稳定…".to_string());
                            duty_changed =
                                self.update_duty_availability_debounced(duty_steady_hand, false);
                        }
                    } else {
                        // Subcase D: same-step divergence check.
                        self.step_advance_streak = None;

                        let diverged_cond = obs.condition.filter(|&c| c != prev_state.condition);
                        let cond_confirmed = if let Some(c) = diverged_cond {
                            let streak = match self.settled_cond_divergence_streak {
                                Some((prev_c, n)) if prev_c == c => n.saturating_add(1),
                                _ => 1,
                            };
                            self.settled_cond_divergence_streak = Some((c, streak));
                            streak >= 2
                        } else {
                            self.settled_cond_divergence_streak = None;
                            false
                        };

                        let state_div =
                            detect_settled_state_divergence(&prev_state, &obs, &raw_obs);
                        let (state_confirmed, pqd_confirmed) =
                            if let Some((sig, pqd_moved)) = state_div {
                                let streak = match self.settled_state_divergence_streak {
                                    Some((prev_sig, n)) if prev_sig.matches(&sig) => {
                                        n.saturating_add(1)
                                    }
                                    _ => 1,
                                };
                                self.settled_state_divergence_streak = Some((sig, streak));
                                (streak >= 2, streak >= 2 && pqd_moved)
                            } else {
                                self.settled_state_divergence_streak = None;
                                (false, false)
                            };

                        if cond_confirmed || state_confirmed {
                            self.settled_cond_divergence_streak = None;
                            self.settled_state_divergence_streak = None;
                            ingest_obs_for_tracker.step = Some(prev_state.step);
                            if let Some(c) = ingest_obs_for_tracker.cp
                                && ((prev_state.cp >= 200 && (c.current as u16) < 80)
                                    || c.current > 1_200)
                            {
                                ingest_obs_for_tracker.cp = None;
                            }
                            if !pqd_confirmed {
                                lock_same_step_pqd(&mut ingest_obs_for_tracker, &prev_state);
                            }
                            tracing::info!(
                                step = prev_state.step,
                                prev_cond = ?prev_state.condition,
                                next_cond = ?obs.condition,
                                cond_confirmed,
                                state_confirmed,
                                pqd_confirmed,
                                "Settled divergence confirmed for 2 frames; forcing tracker sync and re-solve"
                            );
                            should_ingest_tracker = true;
                            call_session_machine = true;
                        } else {
                            let step_only_panel_moved = diverged_cond.is_some()
                                || state_div.is_some_and(|(sig, pqd_moved)| {
                                    pqd_moved || sig.inner_quiet.is_some() || sig.buff_sig != 0
                                });
                            if drive_mode == TrackingDriveMode::StepOnly && step_only_panel_moved {
                                pending_step_only_suppress = true;
                                step_only_badge_detail = Some("等待状态稳定…".to_string());
                            }
                            duty_changed = self
                                .update_duty_availability_debounced(duty_steady_hand, raw_signal_a);
                            if self.session_machine.phase() == SessionPhase::Suspended
                                && (raw_obs.durability.is_some() || raw_obs.progress.is_some())
                            {
                                call_session_machine = true;
                            }
                        }
                    }
                }
            }
        }

        if reverted_from_pending_terminal {
            call_session_machine = true;
        }

        // 4. Feed ExpertStateTracker ONLY on confirmed initial lock or settled transition.
        let tracker_before_ingest = (!self.session_machine.has_pending_terminal()
            && should_ingest_tracker)
            .then(|| self.tracker.clone());
        let mut state_changed = duty_changed;
        let mut transition_action: Option<(ExpertAction, ActionConfidence)> = None;
        let mut transition_succeeded: Option<bool> = None;
        if should_ingest_tracker {
            let expected_hint = self
                .cached_solve
                .as_ref()
                .and_then(|s| s.recommendations.first().map(|r| r.action));
            self.tracker.set_expected_action_hint(expected_hint);
            if self
                .tracker
                .ingest_confirmed_observation_with_step_alternatives(
                    &ingest_obs_for_tracker,
                    step_alternatives,
                )
            {
                state_changed = true;
            }
            if is_transition {
                transition_action = self.tracker.last_transition_action();
                transition_succeeded = self.tracker.last_transition_succeeded();
            }
            if obs
                .observed_buffs
                .as_ref()
                .is_none_or(|b| !b.is_high_confidence() && !b.has_any_confident_slot())
                && buff_panel_empty == Some(true)
                && !self.tracker.state().active_buff_capsules().is_empty()
            {
                self.tracker.notify_buff_panel_empty();
                state_changed = true;
            }
            if self.update_duty_availability_debounced(duty_steady_hand, raw_signal_a) {
                state_changed = true;
            }
        }

        let is_terminal_state = self.tracker.state().is_terminal(self.tracker.spec());
        let craft_step_restarted = self.tracker.state().step < prev_state.step;
        if craft_step_restarted {
            self.post_gcd_settle = None;
            self.clear_recipe_disambiguation();
            self.locked_recipe_lookup = None;
            self.init_cosmic_duty_budget_for_current_spec(
                cfg.cosmic_duty_limit_enabled,
                cfg.cosmic_duty_per_craft_limit,
            );
            self.reset_cosmic_craft_open_tracking();
            self.reset_specialist_availability_state(true);
            state_changed = true;
        }
        if self.sync_cosmic_duty_uses_from_tracker() {
            state_changed = true;
        }

        // 4b. Hotbar availability: sample immediately whenever hotbar is bright (!gcd_active)
        //     in Settled or PostGcdSettle (no wasted 1-frame wait on `prev_turn_gate == Settled`).
        let allow_specialist_sample = !session_reset_this_frame
            && !craft_step_restarted
            && matches!(
                self.turn_gate,
                TurnGatePhase::Settled | TurnGatePhase::PostGcdSettle
            )
            && !gcd_active
            && !is_terminal_obs
            && !is_terminal_state
            && (self.tracker.spec().specialist
                || self.tracker.spec().job_level >= 100
                || self.tracker.state().buffs.heart_and_soul_active);
        if allow_specialist_sample {
            if self.update_specialist_availability_debounced(hotbar_specialist, &raw_obs, &obs) {
                state_changed = true;
            }
        } else {
            self.specialist_debouncer.clear_streaks();
        }

        if is_terminal_state {
            self.reset_solver_search_cache();
            self.cached_solve = None;
            self.cached_solve_step = None;
            self.last_solve_cfg_sig = None;
            self.recent_casting_ts_ms = None;
        } else {
            if craft_step_restarted {
                self.reset_solver_search_cache();
            }
            // Hard invariant: never keep emitting a stale cached_solve computed for condition A
            // once tracked condition has synced to condition B.
            if self.tracker.state().condition != prev_state.condition {
                self.cached_solve = None;
                self.cached_solve_step = None;
            }
            if is_transition {
                self.recent_casting_ts_ms = None;
            }
        }

        // 4.5. Sync experimental Cosmic Mission state machine before solving (zero cost when OFF).
        //      Never emit `CraftOpened` / `NonCosmicCraftOpened` / `CraftDutyUsed` on terminal or
        //      still-closing `SessionPhase::Finalized` frames: after `Finalize` fires `CraftFinished`
        //      and resets `cosmic_craft_opened_announced`, the dying `Synthesis` window can linger
        //      on screen for ~250ms and would otherwise emit a phantom `CraftOpened(is_opening_step1=false)`
        //      overwriting a just-`Completed` mission with `FallbackSingleCraft(MidCraftJoin)`.
        let is_terminal_or_stale_finalized = is_terminal_state
            || is_terminal_obs
            || (self.session_machine.phase() == SessionPhase::Finalized
                && !craft_step_restarted
                && !session_reset_this_frame);
        let cosmic_directive = if cfg.experimental_cosmic_mission_mode {
            let db = RecipeDatabase::global();
            if self.recipe_initialized && !is_terminal_or_stale_finalized {
                let spec_ref = self.tracker.spec();
                let st_ref = self.tracker.state();
                let is_opening_step1 = st_ref.step <= 1 && st_ref.progress == 0;
                if !is_opening_step1 {
                    self.cosmic_pre_craft_open_snapshot = None;
                    self.cosmic_craft_open_defer_frames = 0;
                    self.cosmic_craft_open_first_seen_ms = None;
                }

                // If `CraftOpened` already ran on an earlier Step #1 frame with a pre-disambiguation
                // `recipe_id` and 2-frame N47 / `_ActionContents` disambiguation just changed
                // `spec.recipe_id`, restore the pre-open CosmicMissionMachine snapshot and re-run
                // `CraftOpened` cleanly with the resolved `recipe_id`.
                if self.cosmic_craft_opened_announced
                    && is_opening_step1
                    && spec_ref.recipe_id != self.cosmic_craft_opened_recipe_id
                    && let Some(ref pre_open_snapshot) = self.cosmic_pre_craft_open_snapshot
                {
                    tracing::info!(
                        prev_recipe_id = ?self.cosmic_craft_opened_recipe_id,
                        next_recipe_id = ?spec_ref.recipe_id,
                        "cosmic mission re-evaluating CraftOpened after Step #1 recipe disambiguation"
                    );
                    self.cosmic_mission = pre_open_snapshot.clone();
                    self.cosmic_craft_opened_announced = false;
                    self.last_solve_cfg_sig = None;
                    forced_resolve = true;
                }

                let should_defer_open = !self.cosmic_craft_opened_announced
                    && is_opening_step1
                    && self.cosmic_craft_open_defer_frames < 2
                    && self.has_pending_cosmic_disambiguation(spec_ref, &db);

                if should_defer_open {
                    if self.cosmic_craft_open_first_seen_ms.is_none() {
                        self.cosmic_craft_open_first_seen_ms = Some(ts_ms);
                    }
                    self.cosmic_craft_open_defer_frames =
                        self.cosmic_craft_open_defer_frames.saturating_add(1);
                } else if !self.cosmic_craft_opened_announced {
                    if is_opening_step1 && self.cosmic_pre_craft_open_snapshot.is_none() {
                        self.cosmic_pre_craft_open_snapshot = Some(self.cosmic_mission.clone());
                    }
                    let open_ts_ms = self.cosmic_craft_open_first_seen_ms.unwrap_or(ts_ms);
                    self.cosmic_craft_opened_announced = true;
                    self.cosmic_craft_opened_ms = open_ts_ms;
                    self.cosmic_craft_opened_recipe_id = spec_ref.recipe_id;
                    self.cosmic_craft_open_defer_frames = 0;
                    if let Some(rid) = spec_ref.recipe_id
                        && db.cosmic_mission_for_recipe(rid).is_some()
                    {
                        let prev_tag = cosmic_mission_state_tag(self.cosmic_mission.state());
                        self.cosmic_mission.handle_input(
                            CosmicMissionInput::CraftOpened {
                                recipe_id: rid,
                                max_quality: spec_ref.max_quality,
                                is_opening_step1,
                                observed_duty_charges: self
                                    .cosmic_duty_state
                                    .observed_pool_remaining,
                                now_ms: open_ts_ms,
                            },
                            &db,
                        );
                        match self.cosmic_mission.state() {
                            craft_session::CosmicMissionState::Active(m) => {
                                tracing::info!(
                                    prev_state = prev_tag,
                                    mission_id = m.mission_id,
                                    mission = %m.mission_name,
                                    recipe_id = rid,
                                    is_opening_step1,
                                    observed_duty_charges = ?self.cosmic_duty_state.observed_pool_remaining,
                                    "cosmic mission CraftOpened -> Active"
                                );
                            }
                            craft_session::CosmicMissionState::FallbackSingleCraft {
                                mission_id,
                                mission_name,
                                reason,
                            } => {
                                tracing::info!(
                                    prev_state = prev_tag,
                                    mission_id = ?mission_id,
                                    mission = %mission_name,
                                    recipe_id = rid,
                                    reason = ?reason,
                                    is_opening_step1,
                                    observed_duty_charges = ?self.cosmic_duty_state.observed_pool_remaining,
                                    "cosmic mission CraftOpened -> FallbackSingleCraft"
                                );
                            }
                            _ => {}
                        }
                    } else {
                        self.cosmic_mission.handle_input(
                            CosmicMissionInput::NonCosmicCraftOpened { now_ms: open_ts_ms },
                            &db,
                        );
                    }
                }
                if self.cosmic_craft_opened_announced
                    && let Some(kind) = self.cosmic_duty_state.action_kind
                {
                    self.cosmic_mission.handle_input(
                        CosmicMissionInput::CraftDutyUsed {
                            kind,
                            uses_this_craft: self.cosmic_duty_state.used_this_craft,
                            observed_pool_remaining: self.cosmic_duty_state.observed_pool_remaining,
                            now_ms: ts_ms,
                        },
                        &db,
                    );
                }
                if self.cosmic_craft_opened_announced
                    && let Some(rid) = spec_ref.recipe_id
                {
                    self.cosmic_mission
                        .craft_directive(rid, spec_ref.max_quality)
                } else {
                    CosmicCraftDirective::inactive()
                }
            } else {
                CosmicCraftDirective::inactive()
            }
        } else {
            CosmicCraftDirective::inactive()
        };

        // 5. Solve with `RL-PUCT` (`ExpertSolverEngine::RlPuct`), gracefully falling back to `HeuristicMcts`.
        //    When experimental Cosmic Mission mode is active, run timeless DualBox two-slot counterfactual
        //    scheduling (35%/65% budget split, preserving per-slot persistent trees & seeds).
        let effective_engine = ExpertSolverEngine::default_for_weights(rl_model.is_some());
        let budget_ms = if rl_model.is_some() {
            DEFAULT_RL_SOLVER_BUDGET_MS
        } else {
            DEFAULT_HEURISTIC_SOLVER_BUDGET_MS
        };
        let mut spec_copy = self.tracker.spec().clone();
        if cosmic_directive.active
            && let Some(goal) = cosmic_directive.quality_goal
        {
            goal.apply_to_spec(&mut spec_copy);
        }
        let effective_goal_mode =
            if cosmic_directive.active && cosmic_directive.quality_goal.is_some() {
                CollectibleGoalMode::MultiTier
            } else {
                cfg.collectible_goal_mode
            };
        let duty_action_dualbox = match cosmic_directive.duty_action {
            Some(CosmicDutyActionKind::StellarSteadyHand) => DualBoxDutyAction::StellarSteadyHand,
            Some(CosmicDutyActionKind::MaterialMiracle) => DualBoxDutyAction::MaterialMiracle,
            None => DualBoxDutyAction::None,
        };
        let duty_action_hybrid = match cosmic_directive.duty_action {
            Some(CosmicDutyActionKind::StellarSteadyHand) => HybridDutyAction::StellarSteadyHand,
            Some(CosmicDutyActionKind::MaterialMiracle) => HybridDutyAction::MaterialMiracle,
            None => HybridDutyAction::None,
        };
        let live_pool_charges = if self.cosmic_duty_state.action_kind.is_none()
            || self.cosmic_duty_state.action_contents_exhausted
        {
            0
        } else {
            self.cosmic_duty_state.pool_remaining()
        };
        let (cosmic_rem_low, cosmic_rem_high, cosmic_eff_tau) = if cosmic_directive.active {
            let (eff_b_low, eff_b_high, eff_tau) =
                if let Some(stage_idx) = cosmic_directive.mastery_stage_idx {
                    match rl_model.as_ref() {
                        Some(RlModelHandle::V2Hybrid(hybrid)) => {
                            self.hybrid_pool.refine_mastery3_bracket(
                                stage_idx,
                                cosmic_directive.pool_charges_at_craft_start,
                                &spec_copy,
                                duty_action_hybrid,
                                hybrid,
                            )
                        }
                        Some(RlModelHandle::V1(v1)) => self.solver_pool.refine_mastery3_bracket(
                            stage_idx,
                            cosmic_directive.pool_charges_at_craft_start,
                            &spec_copy,
                            duty_action_dualbox,
                            Some(v1),
                        ),
                        None => self.solver_pool.refine_mastery3_bracket(
                            stage_idx,
                            cosmic_directive.pool_charges_at_craft_start,
                            &spec_copy,
                            duty_action_dualbox,
                            None,
                        ),
                    }
                } else {
                    (
                        cosmic_directive.b_low,
                        cosmic_directive.b_high,
                        cosmic_directive.dualbox_tau,
                    )
                };
            let (rl, rh) = cosmic_directive.effective_step_bracket(
                Some((eff_b_low, eff_b_high)),
                self.cosmic_duty_state.used_this_craft,
                live_pool_charges,
            );
            (rl, rh, eff_tau)
        } else {
            (0, 0, 0.0)
        };
        let conditions_mask = spec_copy.conditions.source_flag.unwrap_or(0);
        let eff_tiers = spec_copy.effective_quality_tiers();
        let eff_weights = spec_copy.effective_utility_weights().as_array();
        let effective_duty_usable_for_solver = if cosmic_directive.active {
            cosmic_rem_high > 0
        } else {
            self.cosmic_duty_state.effective_usable()
        };
        let cfg_sig = SolveConfigSignature {
            max_progress: spec_copy.max_progress,
            max_quality: spec_copy.max_quality,
            max_durability: spec_copy.max_durability,
            max_cp: spec_copy.max_cp,
            base_progress: spec_copy.base_progress,
            base_quality: spec_copy.base_quality,
            recipe_level: spec_copy.recipe_level,
            conditions_mask,
            job_level: spec_copy.job_level,
            recipe_job_level: spec_copy.recipe_job_level,
            stellar_steady_hand_charges: spec_copy.stellar_steady_hand_charges,
            material_miracle_charges: spec_copy.material_miracle_charges,
            effective_duty_usable: effective_duty_usable_for_solver,
            is_expert: spec_copy.is_expert,
            is_collectable: spec_copy.is_collectable,
            specialist: spec_copy.specialist,
            splendorous_good_bonus: spec_copy.splendorous_good_bonus,
            quality_tiers: eff_tiers,
            utility_weight_bits: [
                eff_weights[0].to_bits(),
                eff_weights[1].to_bits(),
                eff_weights[2].to_bits(),
                eff_weights[3].to_bits(),
            ],
            solver_engine: effective_engine,
            speed_pref_bits: cfg.speed_preference.signature_bits(),
            collectible_goal_mode: effective_goal_mode,
            cosmic_mission_active: cosmic_directive.active,
            cosmic_rem_low,
            cosmic_rem_high,
            cosmic_tau_bits: cosmic_eff_tau.to_bits(),
            cosmic_goal_tiers: cosmic_directive.quality_goal.map(|g| g.quality_tiers),
            cosmic_goal_weights_bits: cosmic_directive.quality_goal.map(|g| g.weights_bits()),
            model_rev: cfg.model_rev,
            solver_rev: cfg.solver_rev,
        };
        let cfg_changed = self.last_solve_cfg_sig != Some(cfg_sig);

        let casting_reentered_after_commit =
            matches!(self.turn_gate, TurnGatePhase::Casting { .. });
        if casting_reentered_after_commit {
            self.cached_solve = None;
            self.cached_solve_step = None;
        }
        let suppress_solve_and_highlight =
            pending_step_only_suppress || casting_reentered_after_commit;

        let mut solved_this_frame = false;
        let mut solve_err: Option<String> = None;
        if !is_terminal_state
            && !suppress_solve_and_highlight
            && (state_changed || self.cached_solve.is_none() || cfg_changed || forced_resolve)
        {
            let raw_state_copy = *self.tracker.state();
            if let Some(cb) = on_solve_start {
                cb(raw_state_copy.step);
            }
            let chain_final_probs = if cosmic_directive.active
                && cosmic_directive.use_chain_bellman
                && cosmic_rem_low < cosmic_rem_high
                && let Some(final_rid) = cosmic_directive.chain_final_recipe_id
                && let Some(handle) = rl_model.as_ref()
                && let Some(final_spec) = recipe_spec_from_id(final_rid, &cfg.profile)
            {
                Some(match handle {
                    RlModelHandle::V1(net) => self.solver_pool.calibrate_chain_final_probs(
                        &final_spec,
                        duty_action_dualbox,
                        cosmic_directive.chain_final_is_normal_hq,
                        net,
                    ),
                    RlModelHandle::V2Hybrid(hybrid) => {
                        self.hybrid_pool.calibrate_chain_final_probs(
                            &final_spec,
                            duty_action_hybrid,
                            cosmic_directive.chain_final_is_normal_hq,
                            hybrid,
                        )
                    }
                })
            } else {
                None
            };
            let cancel_flag = self.stop_flag.as_deref();
            let solve_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                if cosmic_directive.active {
                    match rl_model {
                        Some(RlModelHandle::V2Hybrid(hybrid)) => {
                            self.hybrid_pool
                                .solve_dualbox_step(
                                    &raw_state_copy,
                                    &spec_copy,
                                    duty_action_hybrid,
                                    cosmic_rem_low,
                                    cosmic_rem_high,
                                    cosmic_eff_tau,
                                    chain_final_probs,
                                    hybrid.as_ref(),
                                    budget_ms,
                                    cfg.speed_preference,
                                    effective_goal_mode,
                                    cancel_flag,
                                )
                                .output
                        }
                        v1_or_none => {
                            let v1_eval = match v1_or_none {
                                Some(RlModelHandle::V1(v1)) => Some(v1),
                                _ => None,
                            };
                            self.solver_pool
                                .solve_dualbox_step(
                                    &raw_state_copy,
                                    &spec_copy,
                                    duty_action_dualbox,
                                    cosmic_rem_low,
                                    cosmic_rem_high,
                                    cosmic_eff_tau,
                                    chain_final_probs,
                                    effective_engine,
                                    v1_eval,
                                    budget_ms,
                                    DEFAULT_SOLVER_THREADS,
                                    3,
                                    cfg.speed_preference,
                                    effective_goal_mode,
                                    cancel_flag,
                                )
                                .output
                        }
                    }
                } else {
                    let state_copy = self
                        .cosmic_duty_state
                        .apply_lit_as_1_to_solver_state(raw_state_copy);
                    match rl_model {
                        Some(RlModelHandle::V2Hybrid(hybrid)) => {
                            self.hybrid_pool.solve_single_step(
                                hybrid.as_ref(),
                                &state_copy,
                                &spec_copy,
                                budget_ms,
                                cfg.speed_preference,
                                cfg.collectible_goal_mode,
                                cancel_flag,
                            )
                        }
                        v1_or_none => {
                            let v1_eval = match v1_or_none {
                                Some(RlModelHandle::V1(v1)) => Some(v1),
                                _ => None,
                            };
                            self.solver_pool.solve_slot(
                                0,
                                effective_engine,
                                v1_eval,
                                budget_ms,
                                DEFAULT_SOLVER_THREADS,
                                3,
                                cfg.speed_preference,
                                cfg.collectible_goal_mode,
                                &state_copy,
                                &spec_copy,
                                cancel_flag,
                            )
                        }
                    }
                }
            }));
            match solve_result {
                Ok(out) => {
                    if !cancel_flag.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
                        self.cached_solve = Some(out);
                        self.cached_solve_step = Some(raw_state_copy.step);
                        self.last_solve_cfg_sig = Some(cfg_sig);
                        solved_this_frame = true;
                    }
                }
                Err(_) => {
                    solve_err = Some("实时求解器发生内部异常，已捕获并保持监控运行".to_string());
                }
            }
        }

        if let Some(err) = solve_err {
            return Err(err);
        }

        // 6. Advance single-source-of-truth CraftSessionMachine (only on transition, initial lock,
        //    terminal confirmation, suspend recovery, or in-memory recommendation refresh).
        let st = *self.tracker.state();
        let sp = self.tracker.spec().clone();
        let (inferred_action, inferred_action_confidence) = match transition_action {
            Some((act, conf)) => (Some(act), Some(conf)),
            None => (None, None),
        };

        let (session_snapshot, mut persist_ops, finished_session) =
            if call_session_machine || solved_this_frame {
                let top3: Vec<SessionTopAction> = self
                    .cached_solve
                    .as_ref()
                    .map(|o| {
                        o.recommendations
                            .iter()
                            .take(3)
                            .map(|r| SessionTopAction {
                                action: r.action,
                                winrate: r.max_quality_prob,
                                expected_quality: r.expected_quality,
                                completion_prob: r.completion_prob,
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                let top1_win = terminal_winrate(&st, &sp)
                    .or_else(|| top3.first().map(|r| r.winrate))
                    .or_else(|| self.cached_solve.as_ref().map(|o| o.win_prob));
                let root_u = terminal_winrate(&st, &sp)
                    .or_else(|| self.cached_solve.as_ref().map(|o| o.win_prob));
                let root_est_steps = if st.is_terminal(&sp) {
                    Some(0.0)
                } else {
                    self.cached_solve.as_ref().and_then(|o| {
                        o.expected_remaining_steps.or_else(|| {
                            o.recommendations
                                .first()
                                .and_then(|r| r.expected_remaining_steps)
                        })
                    })
                };
                let solve_ms = self.cached_solve.as_ref().map(|o| {
                    if o.elapsed_us > 0 {
                        (o.elapsed_us as f32) / 1000.0
                    } else {
                        o.elapsed_ms as f32
                    }
                });
                let solve_sims = self
                    .cached_solve
                    .as_ref()
                    .map(|o| o.simulations.min(u64::from(u32::MAX)) as u32);
                let mode_str = match cfg.speed_preference {
                    SpeedPreferenceMode::Auto => "auto".to_string(),
                    SpeedPreferenceMode::Manual(_) => "manual".to_string(),
                };
                let speed_pref = self.cached_solve.as_ref().map(|o| o.effective_speed_pref);
                let is_opening = raw_is_opening || is_true_opening_state(&st, &sp);

                let tr = self.session_machine.step(
                    SessionInput::FrameOpen {
                        spec: sp.clone(),
                        state: st,
                        inferred_action,
                        inferred_action_confidence,
                        inferred_action_succeeded: transition_succeeded,
                        physics_residual_ok: self.tracker.efficiency_alert().is_none(),
                        top3,
                        winrate: top1_win,
                        root_u,
                        root_est_steps,
                        solve_ms,
                        solve_sims,
                        mode: Some(mode_str),
                        speed_pref,
                        is_opening_frame: is_opening,
                        is_transition,
                    },
                    ts_ms,
                    unix_now_secs(),
                );
                if tr.snapshot.pending_terminal {
                    if self.pre_terminal_tracker_snapshot.is_none() {
                        self.pre_terminal_tracker_snapshot = tracker_before_ingest;
                    }
                } else {
                    self.pre_terminal_tracker_snapshot = None;
                }
                self.sync_lock_flags(tr.lock_recipe_limits);
                (
                    tr.snapshot.clone(),
                    tr.persist_ops,
                    tr.snapshot.finished_session,
                )
            } else {
                (self.current_snapshot_noop(), Vec::new(), None)
            };

        if !preflight_persist_ops.is_empty() {
            preflight_persist_ops.extend(persist_ops);
            persist_ops = preflight_persist_ops;
        }
        let finished_session = finished_session.or(preflight_finished_session);
        if cfg.experimental_cosmic_mission_mode {
            self.apply_cosmic_mission_finalized_ops(&persist_ops, ts_ms);
        }

        let final_badge_detail = if casting_reentered_after_commit {
            Some(
                hotbar_gcd
                    .map(|g| format!("GCD 变暗 {}/{}", g.dimmed_slots, g.eligible_slots))
                    .unwrap_or_else(|| "GCD 冷却中".to_string()),
            )
        } else if pending_step_only_suppress {
            step_only_badge_detail
        } else {
            None
        };

        Ok(RuntimeSamplePayload {
            backend_name: backend_name.to_string(),
            capture_degraded: None,
            window_title: window_title.to_string(),
            capture_ms,
            read_ms,
            frame_size,
            raw_frame_size: None,
            client_crop: None,
            buffer_to_game_scale: 1.0,
            target_is_foreground: true,
            observation: obs,
            condition_classification,
            synthesis_window_rect,
            synthesis_relocation_offset: (0.0, 0.0),
            synthesis_rois,
            character_panel_open: false,
            character_stats_reading: None,
            duty_action_layout_mode: self.last_duty_action_mode,
            duty_steady_hand,
            cosmic_duty_state: self.cosmic_duty_state,
            cosmic_mission_snapshot: self
                .build_cosmic_mission_ui_snapshot(cfg.experimental_cosmic_mission_mode, ts_ms),
            cosmic_windows_debug: None,
            recipe_identified: self.recipe_initialized,
            spec: sp,
            tracked_state: st,
            solve_output: self.cached_solve.clone(),
            solve_step: self.cached_solve_step,
            casting_transition: CastingTransitionDiag {
                is_casting_transition: suppress_solve_and_highlight,
                badge_detail: final_badge_detail,
                drive_mode,
                gate_phase: self.turn_gate,
                missed_gcd_sync,
            },
            dat_reloaded,
            reloaded_snapshot,
            physics_residual_ok: self.tracker.efficiency_alert().is_none(),
            splendorous_good_detected: self.tracker.splendorous_good_detected(),
            efficiency_alert: self.tracker.efficiency_alert().cloned(),
            inferred_action,
            inferred_action_confidence,
            finished_session,
            session_snapshot,
            persist_ops,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn build_frozen_payload(
        &self,
        backend_name: &str,
        window_title: &str,
        capture_ms: f32,
        read_ms: f32,
        frame_size: (u32, u32),
        obs: SynthesisObservation,
        condition_classification: Option<ConditionClassification>,
        synthesis_window_rect: Option<PixelRect>,
        synthesis_rois: SynthesisWindowRois,
        duty_steady_hand: Option<DutySteadyHandObservation>,
        dat_reloaded: bool,
        reloaded_snapshot: Option<FfxivProfileSnapshot>,
        casting_transition: CastingTransitionDiag,
    ) -> RuntimeSamplePayload {
        RuntimeSamplePayload {
            backend_name: backend_name.to_string(),
            capture_degraded: None,
            window_title: window_title.to_string(),
            capture_ms,
            read_ms,
            frame_size,
            raw_frame_size: None,
            client_crop: None,
            buffer_to_game_scale: 1.0,
            target_is_foreground: true,
            observation: obs,
            condition_classification,
            synthesis_window_rect,
            synthesis_relocation_offset: (0.0, 0.0),
            synthesis_rois,
            character_panel_open: false,
            character_stats_reading: None,
            duty_action_layout_mode: self.last_duty_action_mode,
            duty_steady_hand,
            cosmic_duty_state: self.cosmic_duty_state,
            cosmic_mission_snapshot: self.build_cosmic_mission_ui_snapshot(
                self.last_experimental_cosmic_mode,
                unix_timestamp_ms(),
            ),
            cosmic_windows_debug: None,
            recipe_identified: self.recipe_initialized,
            spec: self.tracker.spec().clone(),
            tracked_state: *self.tracker.state(),
            solve_output: self.cached_solve.clone(),
            solve_step: self.cached_solve_step,
            casting_transition,
            dat_reloaded,
            reloaded_snapshot,
            physics_residual_ok: self.tracker.efficiency_alert().is_none(),
            splendorous_good_detected: self.tracker.splendorous_good_detected(),
            efficiency_alert: self.tracker.efficiency_alert().cloned(),
            inferred_action: None,
            inferred_action_confidence: None,
            finished_session: None,
            session_snapshot: self.current_snapshot_noop(),
            persist_ops: Vec::new(),
        }
    }

    /// 推进 `Synthesis` N47 配方标题确认状态机：
    /// - 单帧高置信（`score >= 0.60 && margin >= 0.12`）立即锁定；
    /// - 常规安全命中（`score >= 0.45 && margin >= 0.020`）连续 2 帧一致后锁定。
    ///
    /// 返回本帧是否新锁定了配方名提示。
    fn advance_recipe_name_disambiguation(
        &mut self,
        recipe_title_match: Option<&TextMatchResult>,
    ) -> bool {
        if self.locked_recipe_name_hint.is_some() {
            return false;
        }
        let Some(m) = recipe_title_match else {
            self.pending_recipe_name_hint = None;
            return false;
        };
        let score = m.best.score;
        let margin = m.margin();
        if score < RECIPE_TITLE_MIN_SCORE || margin < RECIPE_TITLE_MIN_MARGIN {
            self.pending_recipe_name_hint = None;
            return false;
        }
        if score >= RECIPE_TITLE_HIGH_CONF_SCORE && margin >= RECIPE_TITLE_HIGH_CONF_MARGIN {
            self.locked_recipe_name_hint = Some(m.best.label.clone());
            self.pending_recipe_name_hint = None;
            return true;
        }
        let streak = match &self.pending_recipe_name_hint {
            Some((prev, n)) if prev == &m.best.label => n.saturating_add(1),
            _ => 1,
        };
        if streak >= 2 {
            self.locked_recipe_name_hint = Some(m.best.label.clone());
            self.pending_recipe_name_hint = None;
            true
        } else {
            self.pending_recipe_name_hint = Some((m.best.label.clone(), streak));
            false
        }
    }

    /// 推进 `_ActionContents` 任务指令 1 配方消歧状态机（2 帧兼容防抖，GCD 变暗与终态期间冻结）。
    /// 返回 `(是否新锁定或精化了任务技能消歧提示, 连续两帧一致确认的剩余次数)`。
    fn advance_duty_action_disambiguation(
        &mut self,
        duty_steady_hand: Option<DutySteadyHandObservation>,
        gcd_dimmed: bool,
        is_terminal: bool,
    ) -> (bool, Option<u8>) {
        if gcd_dimmed || is_terminal {
            self.pending_duty_action_hint = None;
            return (false, None);
        }
        let Some(d_obs) = duty_steady_hand else {
            return (false, None);
        };
        let obs_hint = if d_obs.source == DutySteadyHandObservationSource::SingleSlotLayout
            && d_obs.layout_confidence >= 0.55
        {
            Some(DutyActionDisambiguationHint::SingleSlotNoDutyAction)
        } else if d_obs.layout_mode == DutyActionLayoutMode::Dual && d_obs.layout_confidence >= 0.55
        {
            let kind = (d_obs.detected_icon_kind != DutyActionIconKind::Unknown)
                .then_some(d_obs.detected_icon_kind);
            let max_charges = d_obs.ocr_fraction.map(|(_, max_y)| max_y);
            if kind.is_some()
                || max_charges.is_some()
                || d_obs.source == DutySteadyHandObservationSource::GreyedOutIcon
            {
                Some(DutyActionDisambiguationHint::DualSlot { kind, max_charges })
            } else {
                None
            }
        } else {
            None
        };
        let Some(obs_hint) = obs_hint else {
            self.pending_duty_action_hint = None;
            return (false, None);
        };

        let merge_compatible = |prev: DutyActionDisambiguationHint,
                                cur: DutyActionDisambiguationHint|
         -> Option<DutyActionDisambiguationHint> {
            match (prev, cur) {
                (
                    DutyActionDisambiguationHint::SingleSlotNoDutyAction,
                    DutyActionDisambiguationHint::SingleSlotNoDutyAction,
                ) => Some(DutyActionDisambiguationHint::SingleSlotNoDutyAction),
                (
                    DutyActionDisambiguationHint::DualSlot {
                        kind: k1,
                        max_charges: m1,
                    },
                    DutyActionDisambiguationHint::DualSlot {
                        kind: k2,
                        max_charges: m2,
                    },
                ) => {
                    let kind = match (k1, k2) {
                        (Some(a), Some(b)) if a != b => return None,
                        (Some(a), _) | (_, Some(a)) => Some(a),
                        (None, None) => None,
                    };
                    let max_charges = match (m1, m2) {
                        (Some(a), Some(b)) if a != b => return None,
                        (Some(a), _) | (_, Some(a)) => Some(a),
                        (None, None) => None,
                    };
                    Some(DutyActionDisambiguationHint::DualSlot { kind, max_charges })
                }
                _ => None,
            }
        };

        let (merged, agreed_charges, streak) = match self.pending_duty_action_hint {
            Some((prev, prev_charges, n)) => match merge_compatible(prev, obs_hint) {
                Some(m) => {
                    let same_charges = match (prev_charges, d_obs.observed_charges) {
                        (Some(a), Some(b)) if a == b => Some(a),
                        _ => None,
                    };
                    (m, same_charges, n.saturating_add(1))
                }
                None => (obs_hint, d_obs.observed_charges, 1),
            },
            None => (obs_hint, d_obs.observed_charges, 1),
        };
        self.pending_duty_action_hint = Some((merged, agreed_charges, streak));
        if streak < 2 {
            return (false, None);
        }

        let next_locked = match self.locked_duty_action_hint {
            None => Some(merged),
            Some(existing) => match merge_compatible(existing, merged) {
                Some(refined) if refined != existing => Some(refined),
                _ => None,
            },
        };
        if let Some(new_locked) = next_locked {
            self.locked_duty_action_hint = Some(new_locked);
            (true, agreed_charges)
        } else {
            (false, None)
        }
    }

    fn commit_observed_duty_pool_charges(&mut self, cur: u8, max: u8) -> bool {
        let prev_used = self.cosmic_duty_state.used_this_craft;
        let prev_rem = self.cosmic_duty_state.effective_remaining();
        let prev_usable = self.cosmic_duty_state.effective_usable();
        if !self.cosmic_duty_state.sync_observed_pool_fraction(cur, max) {
            return false;
        }
        if self.cosmic_duty_state.used_this_craft != prev_used
            || self.cosmic_duty_state.effective_remaining() != prev_rem
            || self.cosmic_duty_state.effective_usable() != prev_usable
        {
            self.reset_solver_search_cache();
            self.cached_solve = None;
            self.cached_solve_step = None;
        }
        true
    }

    /// `_ActionContents` 任务指令 1（宇宙稳手 / 奇迹之材）双轨 2 帧防抖同步：
    /// 1. 主源 `x/y` 充能分子（`duty_charge_value_pending`）：非 GCD、非终态、非单槽且
    ///    `cur <= max && max == recipe_max_charges` 连续 2 帧一致时，同步实时池余量并按
    ///    `start_x - cur_x` 单调非增更新本炉已用次数；
    /// 2. `0.50×` 亮/暗可用性（`duty_availability_pending`）：连续 2 帧确认灰暗 `Disabled`
    ///    时标记 `action_contents_exhausted = true`（并将池余量同步为 `0`），误判灰暗恢复亮态时可自愈。
    fn update_duty_availability_debounced(
        &mut self,
        duty_steady_hand: Option<DutySteadyHandObservation>,
        gcd_dimmed: bool,
    ) -> bool {
        let is_terminal_state = self.tracker.state().is_terminal(self.tracker.spec());
        if let Some(d_obs) = duty_steady_hand {
            self.last_duty_action_mode = d_obs.layout_mode;
            if gcd_dimmed || is_terminal_state || self.cosmic_duty_state.action_kind.is_none() {
                self.duty_availability_pending = None;
                self.duty_charge_value_pending = None;
                return false;
            }

            let mut changed = false;

            // Track 1: 2-frame debounced `x/y` numerator (`cur_x`) primary pool & usage delta
            let valid_ocr_fraction = if d_obs.source
                != DutySteadyHandObservationSource::SingleSlotLayout
                && let Some((cur, max)) = d_obs.ocr_fraction
                && cur <= max
                && max == self.cosmic_duty_state.recipe_max_charges
            {
                Some((cur, max))
            } else {
                None
            };
            if let Some((cur, max)) = valid_ocr_fraction {
                let count = match self.duty_charge_value_pending {
                    Some((prev_cur, n)) if prev_cur == cur => n.saturating_add(1),
                    _ => 1,
                };
                self.duty_charge_value_pending = Some((cur, count));
                if count >= 2 && self.commit_observed_duty_pool_charges(cur, max) {
                    changed = true;
                }
            } else {
                self.duty_charge_value_pending = None;
            }

            // Track 2: 2-frame debounced `0.50×` dimmed / bright availability state
            let avail = d_obs.effective_availability_state();
            if avail == IconAvailabilityState::Unknown {
                self.duty_availability_pending = None;
            } else {
                let count = match self.duty_availability_pending {
                    Some((prev, n)) if prev == avail => n.saturating_add(1),
                    _ => 1,
                };
                self.duty_availability_pending = Some((avail, count));
                if count >= 2 {
                    let exhausted = avail == IconAvailabilityState::Disabled;
                    let prev_used = self.cosmic_duty_state.used_this_craft;
                    let prev_rem = self.cosmic_duty_state.effective_remaining();
                    let prev_usable = self.cosmic_duty_state.effective_usable();
                    if self
                        .cosmic_duty_state
                        .set_action_contents_exhausted(exhausted)
                    {
                        changed = true;
                        if self.cosmic_duty_state.used_this_craft != prev_used
                            || self.cosmic_duty_state.effective_remaining() != prev_rem
                            || self.cosmic_duty_state.effective_usable() != prev_usable
                        {
                            self.reset_solver_search_cache();
                            self.cached_solve = None;
                            self.cached_solve_step = None;
                        }
                    }
                }
            }

            return changed;
        } else if gcd_dimmed || is_terminal_state {
            self.duty_availability_pending = None;
            self.duty_charge_value_pending = None;
        } else {
            self.duty_charge_value_pending = None;
        }
        false
    }

    /// 热键栏可用性 3 帧防抖同步：
    /// - 3 专家技（设计变动 / 专心致志 / 快速改革）仅在 `spec.specialist` 时同步
    ///   （含「设计变动 亮=3/灰=0」与可逆自愈、改革中门控快速改革、开炉 0 图纸联动）；
    /// - 通用技「工匠的绝技」（TrainedPerfection）在 `spec.job_level >= 100` 时独立同步
    ///   （与专家证与 0 图纸联动完全解耦，且在 `trained_perfection_active` 期间绝不重开）。
    fn update_specialist_availability_debounced(
        &mut self,
        reading: Option<HotbarSpecialistReading>,
        raw_obs: &SynthesisObservation,
        obs: &SynthesisObservation,
    ) -> bool {
        let Some(reading) = reading else {
            self.specialist_debouncer.clear_streaks();
            return false;
        };
        let is_specialist = self.tracker.spec().specialist;
        let has_trained_perfection = self.tracker.spec().job_level >= 100;
        let check_tricks_hs_falsify = self.tracker.state().buffs.heart_and_soul_active;
        if reading.gcd_suppressed
            || (!is_specialist && !has_trained_perfection && !check_tricks_hs_falsify)
        {
            self.specialist_debouncer.clear_streaks();
            return false;
        }

        let mut changed = false;

        if is_specialist {
            if reading.careful_observation.state == IconAvailabilityState::Bright
                || reading.careful_observation.learned_baseline_slots > 0
            {
                self.specialist_debouncer.co_seen_bright_in_session = true;
            }

            // 1. 设计变动（CarefulObservation）：纯无状态「亮=3 / 灰=0」，Unknown 保持原值不动。
            //    热键栏无次数角标仅做 0.50× 置暗；3,600 局配对消融实测亮=3（79.89%，单题最差 -0.67 pp）
            //    全面优于亮=1（78.89%，推迟首用 +11.4 步且紧 CP 单题最差 -5.33 pp）并与 Oracle（78.00%）统计非劣，
            //    同时避免炉内 3→2→1 计数漂移；注意 UI 切勿将内部值 3 当作精确剩余次数展示。
            let co_confirmed = SpecialistAvailabilityDebouncer::advance_streak(
                &mut self.specialist_debouncer.co_pending,
                reading.careful_observation.state,
            );
            if let Some(co_state) = co_confirmed {
                let co_changed = match co_state {
                    IconAvailabilityState::Disabled => {
                        self.tracker.set_careful_observation_charges(0)
                    }
                    IconAvailabilityState::Bright => self
                        .tracker
                        .set_careful_observation_charges(CAREFUL_OBSERVATION_BRIGHT_CHARGES),
                    IconAvailabilityState::Unknown => false,
                };
                if co_changed {
                    tracing::debug!(
                        action = "CarefulObservation",
                        state = ?co_state,
                        g_hat = ?reading.careful_observation.state_gain,
                        alpha_hat = ?reading.careful_observation.veil_alpha,
                        v_ratio = ?reading.careful_observation.v_ratio,
                        chroma_ratio = ?reading.careful_observation.chroma_ratio,
                        visible_slots = reading.careful_observation.visible_slots,
                        learned_slots = reading.careful_observation.learned_baseline_slots,
                        "hotbar specialist availability changed"
                    );
                    changed = true;
                }
            }

            // 2. 专心致志（HeartAndSoul）：Disabled -> false；Bright -> 物理上必未激活，先清 active 再置 available=true；Unknown 不动
            let hs_confirmed = SpecialistAvailabilityDebouncer::advance_streak(
                &mut self.specialist_debouncer.hs_pending,
                reading.heart_and_soul.state,
            );
            if let Some(hs_state) = hs_confirmed {
                let hs_changed = match hs_state {
                    IconAvailabilityState::Disabled => {
                        self.tracker.set_heart_and_soul_available(false)
                    }
                    IconAvailabilityState::Bright => {
                        let cleared_active = self.tracker.clear_heart_and_soul_active();
                        let restored_avail = self.tracker.set_heart_and_soul_available(true);
                        cleared_active || restored_avail
                    }
                    IconAvailabilityState::Unknown => false,
                };
                if hs_changed {
                    tracing::debug!(
                        action = "HeartAndSoul",
                        state = ?hs_state,
                        g_hat = ?reading.heart_and_soul.state_gain,
                        alpha_hat = ?reading.heart_and_soul.veil_alpha,
                        v_ratio = ?reading.heart_and_soul.v_ratio,
                        chroma_ratio = ?reading.heart_and_soul.chroma_ratio,
                        visible_slots = reading.heart_and_soul.visible_slots,
                        learned_slots = reading.heart_and_soul.learned_baseline_slots,
                        "hotbar specialist availability changed"
                    );
                    changed = true;
                }
            }

            // 3. 快速改革（QuickInnovation）：仅在 innovation == 0 且本帧未观测到 Innovation > 0 时采样
            let innovation_active = self.tracker.state().buffs.innovation > 0
                || obs_has_innovation(raw_obs)
                || obs_has_innovation(obs);
            if innovation_active {
                self.specialist_debouncer.qi_pending = None;
            } else if let Some(qi_state) = SpecialistAvailabilityDebouncer::advance_streak(
                &mut self.specialist_debouncer.qi_pending,
                reading.quick_innovation.state,
            ) {
                let qi_changed = match qi_state {
                    IconAvailabilityState::Disabled => {
                        self.tracker.set_quick_innovation_available(false)
                    }
                    IconAvailabilityState::Bright => {
                        self.tracker.set_quick_innovation_available(true)
                    }
                    IconAvailabilityState::Unknown => false,
                };
                if qi_changed {
                    tracing::debug!(
                        action = "QuickInnovation",
                        state = ?qi_state,
                        g_hat = ?reading.quick_innovation.state_gain,
                        alpha_hat = ?reading.quick_innovation.veil_alpha,
                        v_ratio = ?reading.quick_innovation.v_ratio,
                        chroma_ratio = ?reading.quick_innovation.chroma_ratio,
                        visible_slots = reading.quick_innovation.visible_slots,
                        learned_slots = reading.quick_innovation.learned_baseline_slots,
                        "hotbar specialist availability changed"
                    );
                    changed = true;
                }
            }

            // 4. 开炉 0 图纸联动：step == 1 连续 3 帧测到设计变动冷启动 Disabled（且本炉从未见过亮态），
            //    对当前返回 Unknown（未放可见栏）的专心致志 / 快速改革同步置 false（有可见栏的仍独立判定）。
            //    严格绝不触碰 Lv.100 通用非专家技「工匠的绝技」(TrainedPerfection)。
            if co_confirmed == Some(IconAvailabilityState::Disabled)
                && self.tracker.state().step <= 1
                && !self.specialist_debouncer.co_seen_bright_in_session
                && reading.careful_observation.learned_baseline_slots == 0
            {
                if reading.heart_and_soul.state == IconAvailabilityState::Unknown {
                    changed |= self.tracker.set_heart_and_soul_available(false);
                }
                if !innovation_active
                    && reading.quick_innovation.state == IconAvailabilityState::Unknown
                {
                    changed |= self.tracker.set_quick_innovation_available(false);
                }
            }
        } else {
            self.specialist_debouncer.co_pending = None;
            self.specialist_debouncer.hs_pending = None;
            self.specialist_debouncer.qi_pending = None;
        }

        // 5. 工匠的绝技（TrainedPerfection，Lv.100 通用非专家技）：
        //    Disabled -> false；Bright（且 !trained_perfection_active）-> true；Unknown 不动。
        if has_trained_perfection {
            let tp_confirmed = SpecialistAvailabilityDebouncer::advance_streak(
                &mut self.specialist_debouncer.tp_pending,
                reading.trained_perfection.state,
            );
            if let Some(tp_state) = tp_confirmed {
                let tp_changed = match tp_state {
                    IconAvailabilityState::Disabled => {
                        self.tracker.set_trained_perfection_available(false)
                    }
                    IconAvailabilityState::Bright => {
                        if !self.tracker.state().buffs.trained_perfection_active {
                            self.tracker.set_trained_perfection_available(true)
                        } else {
                            false
                        }
                    }
                    IconAvailabilityState::Unknown => false,
                };
                if tp_changed {
                    tracing::debug!(
                        action = "TrainedPerfection",
                        state = ?tp_state,
                        g_hat = ?reading.trained_perfection.state_gain,
                        alpha_hat = ?reading.trained_perfection.veil_alpha,
                        v_ratio = ?reading.trained_perfection.v_ratio,
                        chroma_ratio = ?reading.trained_perfection.chroma_ratio,
                        visible_slots = reading.trained_perfection.visible_slots,
                        learned_slots = reading.trained_perfection.learned_baseline_slots,
                        "hotbar specialist availability changed"
                    );
                    changed = true;
                }
            }
        } else {
            self.specialist_debouncer.tp_pending = None;
        }

        // 6. 0 蓝条件限定技「秘诀」（TricksOfTheTrade）：
        //    在 Settled、非 GCD、非红/彩球且 `heart_and_soul_active == true` 时，
        //    若连续 3 帧确认为 Disabled，物理证伪 `heart_and_soul_active`，立即清为 false 并重求解。
        let is_good_or_exc = matches!(
            self.tracker.state().condition,
            CraftCondition::Good | CraftCondition::Excellent
        ) || obs
            .condition
            .is_some_and(|c| matches!(c, CraftCondition::Good | CraftCondition::Excellent))
            || raw_obs
                .condition
                .is_some_and(|c| matches!(c, CraftCondition::Good | CraftCondition::Excellent));
        if self.turn_gate == TurnGatePhase::Settled
            && !is_good_or_exc
            && self.tracker.state().buffs.heart_and_soul_active
        {
            if let Some(IconAvailabilityState::Disabled) =
                SpecialistAvailabilityDebouncer::advance_streak(
                    &mut self.specialist_debouncer.tot_pending,
                    reading.tricks_of_the_trade.state,
                )
                && self.tracker.clear_heart_and_soul_active()
            {
                tracing::debug!(
                    action = "TricksOfTheTrade",
                    state = ?reading.tricks_of_the_trade.state,
                    g_hat = ?reading.tricks_of_the_trade.state_gain,
                    alpha_hat = ?reading.tricks_of_the_trade.veil_alpha,
                    v_ratio = ?reading.tricks_of_the_trade.v_ratio,
                    chroma_ratio = ?reading.tricks_of_the_trade.chroma_ratio,
                    visible_slots = reading.tricks_of_the_trade.visible_slots,
                    learned_slots = reading.tricks_of_the_trade.learned_baseline_slots,
                    "cleared sticky heart_and_soul_active via disabled TricksOfTheTrade on non-Good/Excellent condition"
                );
                self.specialist_debouncer.tot_pending = None;
                changed = true;
            }
        } else {
            self.specialist_debouncer.tot_pending = None;
        }

        if changed {
            self.cached_solve = None;
            self.cached_solve_step = None;
            self.reset_solver_search_cache();
        }
        changed
    }
}

fn compute_core_buff_sig(obs: &SynthesisObservation) -> u64 {
    let Some(ref b) = obs.observed_buffs else {
        return 0;
    };
    if b.is_high_confidence() {
        (1u64 << 62)
            | u64::from(b.inner_quiet.min(10) & 0xF)
            | (u64::from(b.heart_and_soul_active) << 4)
            | (u64::from(b.trained_perfection_active) << 5)
            | (u64::from(b.expedience) << 6)
            | (u64::from(b.material_miracle > 0) << 7)
            | (u64::from(b.innovation & 0xF) << 8)
            | (u64::from(b.veneration & 0xF) << 12)
            | (u64::from(b.waste_not & 0xF) << 16)
            | (u64::from(b.manipulation & 0xF) << 20)
            | (u64::from(b.great_strides & 0xF) << 24)
            | (u64::from(b.muscle_memory & 0xF) << 28)
            | (u64::from(b.final_appraisal & 0xF) << 32)
            | (u64::from(b.cosmic_steady_hand.min(5) & 0xF) << 36)
    } else {
        let mut sig = 0u64;
        for s in &b.slots {
            if s.name_score >= 0.55 {
                let bit = (s.kind as u8).min(15);
                sig ^= (u64::from(s.value.unwrap_or(1)) + 1).rotate_left(u32::from(bit) * 4);
            }
        }
        sig
    }
}

fn compute_core_panel_quiet_sig(
    step: u16,
    obs: &SynthesisObservation,
    raw_obs: &SynthesisObservation,
) -> CorePanelQuietSig {
    CorePanelQuietSig {
        step,
        progress: obs.progress.map(|p| p.current),
        quality: obs.quality.map(|q| q.current),
        durability: raw_obs
            .durability
            .or(obs.durability)
            .map(|d| d.current.min(u32::from(u16::MAX)) as u16),
        cp: raw_obs
            .cp
            .or(obs.cp)
            .map(|c| c.current.min(u32::from(u16::MAX)) as u16),
        condition: obs.condition,
        buff_sig: compute_core_buff_sig(obs),
    }
}

fn obs_has_innovation(obs: &SynthesisObservation) -> bool {
    obs.observed_buffs.as_ref().is_some_and(|ob| {
        if ob.is_high_confidence() {
            ob.innovation > 0
        } else {
            ob.innovation > 0
                || ob.slots.iter().any(|s| {
                    s.kind == CraftingBuffKind::Innovation
                        && s.name_score >= 0.55
                        && s.value.is_none_or(|v| v > 0)
                })
        }
    })
}

fn detect_settled_state_divergence(
    prev: &ExpertState,
    obs: &SynthesisObservation,
    raw_obs: &SynthesisObservation,
) -> Option<(SettledStateDivergenceSig, bool)> {
    // (b) Same-step panel change: CP delta >= 6 (filtering drop-digit OCR glitches) or buff change.
    let cp = raw_obs.cp.and_then(|c| {
        let cur = c.current.min(u32::from(u16::MAX)) as u16;
        let plausible = !(prev.cp >= 200 && cur < 80) && cur <= 1_200;
        (plausible && cur.abs_diff(prev.cp) >= 6).then_some(cur)
    });

    // (c) P/Q/D strictly moved (progress > prev, quality > prev, or plausible durability < prev).
    let progress = obs
        .progress
        .map(|p| p.current)
        .filter(|&p| p > prev.progress);
    let quality = obs.quality.map(|q| q.current).filter(|&q| q > prev.quality);
    let durability = raw_obs
        .durability
        .map(|d| d.current.min(u32::from(u16::MAX)) as u16)
        .filter(|&d| d < prev.durability && prev.durability.saturating_sub(d) <= 20);
    let pqd_moved = progress.is_some() || quality.is_some() || durability.is_some();

    // (d) Confident observed_buffs.inner_quiet differs from prev_state.buffs.inner_quiet:
    //     accept either full high-confidence panel (which also catches IQ -> 0) OR a confident
    //     single InnerQuiet slot via `has_confident_inner_quiet()` (unaffected by unrelated low-score slots).
    let inner_quiet = obs
        .observed_buffs
        .as_ref()
        .filter(|b| b.is_high_confidence() || b.has_confident_inner_quiet())
        .map(|b| {
            if b.is_high_confidence() {
                b.inner_quiet.min(10)
            } else {
                b.slots
                    .iter()
                    .filter(|s| s.kind == CraftingBuffKind::InnerQuiet && s.value.is_some())
                    .max_by(|a, b| {
                        let sa = a.name_score * 0.65 + a.value_confidence * 0.35;
                        let sb = b.name_score * 0.65 + b.value_confidence * 0.35;
                        sa.total_cmp(&sb)
                    })
                    .and_then(|s| s.value)
                    .unwrap_or(b.inner_quiet)
                    .min(10)
            }
        })
        .filter(|&iq| iq != prev.buffs.inner_quiet);

    let buff_sig = obs.observed_buffs.as_ref().map_or(0u64, |b| {
        if b.is_high_confidence() {
            let changed = b.heart_and_soul_active != prev.buffs.heart_and_soul_active
                || b.innovation != prev.buffs.innovation
                || b.final_appraisal != prev.buffs.final_appraisal
                || (b.material_miracle > 0) != (prev.material_miracle_left > 0)
                || b.waste_not != prev.buffs.waste_not
                || b.veneration != prev.buffs.veneration
                || b.manipulation != prev.buffs.manipulation
                || b.great_strides != prev.buffs.great_strides
                || b.muscle_memory != prev.buffs.muscle_memory
                || b.trained_perfection_active != prev.buffs.trained_perfection_active
                || b.expedience != prev.buffs.expedience
                || b.cosmic_steady_hand.min(5) != prev.steady_hand_left;
            if !changed {
                0
            } else {
                let mut sig = 1u64;
                sig |= u64::from(b.heart_and_soul_active) << 1;
                sig |= u64::from(b.trained_perfection_active) << 2;
                sig |= u64::from(b.expedience) << 3;
                sig |= u64::from(b.material_miracle > 0) << 4;
                sig |= u64::from(b.innovation & 0xF) << 8;
                sig |= u64::from(b.veneration & 0xF) << 12;
                sig |= u64::from(b.waste_not & 0xF) << 16;
                sig |= u64::from(b.manipulation & 0xF) << 20;
                sig |= u64::from(b.great_strides & 0xF) << 24;
                sig |= u64::from(b.muscle_memory & 0xF) << 28;
                sig |= u64::from(b.final_appraisal & 0xF) << 32;
                sig |= u64::from(b.cosmic_steady_hand.min(5) & 0xF) << 36;
                sig
            }
        } else {
            let slot_inno = b
                .confident_slot_value(CraftingBuffKind::Innovation)
                .unwrap_or(0);
            let slot_ven = b
                .confident_slot_value(CraftingBuffKind::Veneration)
                .unwrap_or(0);
            let slot_wn = b
                .confident_slot_value(CraftingBuffKind::WasteNot)
                .max(b.confident_slot_value(CraftingBuffKind::WasteNot2))
                .unwrap_or(0);
            let slot_manip = b
                .confident_slot_value(CraftingBuffKind::Manipulation)
                .unwrap_or(0);
            let slot_gs = b
                .confident_slot_value(CraftingBuffKind::GreatStrides)
                .unwrap_or(0);
            let slot_mm_open = b
                .confident_slot_value(CraftingBuffKind::MuscleMemory)
                .unwrap_or(0);
            let slot_hs = b.has_confident_slot(CraftingBuffKind::HeartAndSoul);
            let slot_tp = b.has_confident_slot(CraftingBuffKind::TrainedPerfection);
            let slot_exp = b.has_confident_slot(CraftingBuffKind::Expedience);
            let slot_fa = b
                .confident_slot_value(CraftingBuffKind::FinalAppraisal)
                .unwrap_or(0);
            let slot_ssh = b
                .confident_slot(CraftingBuffKind::CosmicSteadyHand)
                .map(|s| s.value.unwrap_or(1).clamp(1, 5))
                .unwrap_or(0);
            let slot_mm = b.has_confident_slot(CraftingBuffKind::MaterialMiracle);
            let complete_ids = b.has_complete_identities();
            let hs_changed = if complete_ids {
                b.heart_and_soul_active != prev.buffs.heart_and_soul_active
            } else {
                slot_hs && !prev.buffs.heart_and_soul_active
            };
            let tp_changed = if complete_ids {
                b.trained_perfection_active != prev.buffs.trained_perfection_active
            } else {
                slot_tp && !prev.buffs.trained_perfection_active
            };
            let exp_changed = if complete_ids {
                b.expedience != prev.buffs.expedience
            } else {
                slot_exp && !prev.buffs.expedience
            };
            let changed = (slot_inno > 0 && slot_inno != prev.buffs.innovation)
                || (slot_ven > 0 && slot_ven != prev.buffs.veneration)
                || (slot_wn > 0 && slot_wn != prev.buffs.waste_not)
                || (slot_manip > 0 && slot_manip != prev.buffs.manipulation)
                || (slot_gs > 0 && slot_gs != prev.buffs.great_strides)
                || (slot_mm_open > 0 && slot_mm_open != prev.buffs.muscle_memory)
                || hs_changed
                || tp_changed
                || exp_changed
                || (slot_fa > 0 && slot_fa != prev.buffs.final_appraisal)
                || (slot_ssh > 0 && slot_ssh != prev.steady_hand_left)
                || (slot_mm && prev.material_miracle_left == 0);
            if !changed {
                0
            } else {
                let mut sig = 1u64 << 63;
                sig |= u64::from(if complete_ids {
                    b.heart_and_soul_active
                } else {
                    slot_hs
                }) << 1;
                sig |= u64::from(if complete_ids {
                    b.trained_perfection_active
                } else {
                    slot_tp
                }) << 2;
                sig |= u64::from(if complete_ids { b.expedience } else { slot_exp }) << 3;
                sig |= u64::from(slot_mm) << 4;
                sig |= u64::from(slot_inno & 0xF) << 8;
                sig |= u64::from(slot_ven & 0xF) << 12;
                sig |= u64::from(slot_wn & 0xF) << 16;
                sig |= u64::from(slot_manip & 0xF) << 20;
                sig |= u64::from(slot_gs & 0xF) << 24;
                sig |= u64::from(slot_mm_open & 0xF) << 28;
                sig |= u64::from(slot_fa & 0xF) << 32;
                sig |= u64::from(slot_ssh & 0xF) << 36;
                sig
            }
        }
    });

    if cp.is_some() || pqd_moved || inner_quiet.is_some() || buff_sig != 0 {
        Some((
            SettledStateDivergenceSig {
                cp,
                progress,
                quality,
                durability,
                inner_quiet,
                buff_sig,
            },
            pqd_moved,
        ))
    } else {
        None
    }
}

fn has_same_step_panel_change(prev: &ExpertState, obs: &SynthesisObservation) -> bool {
    let buff_changed = obs.observed_buffs.as_ref().is_some_and(|b| {
        if b.is_high_confidence() {
            b.heart_and_soul_active != prev.buffs.heart_and_soul_active
                || b.innovation != prev.buffs.innovation
                || b.final_appraisal != prev.buffs.final_appraisal
                || b.material_miracle != prev.material_miracle_left
        } else {
            let slot_inno = b
                .slots
                .iter()
                .find(|s| s.kind == CraftingBuffKind::Innovation && s.name_score >= 0.55)
                .and_then(|s| s.value)
                .unwrap_or(0);
            let slot_hs = b
                .slots
                .iter()
                .any(|s| s.kind == CraftingBuffKind::HeartAndSoul && s.name_score >= 0.55);
            let slot_fa = b
                .slots
                .iter()
                .find(|s| s.kind == CraftingBuffKind::FinalAppraisal && s.name_score >= 0.55)
                .and_then(|s| s.value)
                .unwrap_or(0);
            let slot_mm = b
                .slots
                .iter()
                .any(|s| s.kind == CraftingBuffKind::MaterialMiracle && s.name_score >= 0.55);
            let bool_buff_changed = if b.has_complete_identities() {
                b.heart_and_soul_active != prev.buffs.heart_and_soul_active
                    || b.trained_perfection_active != prev.buffs.trained_perfection_active
                    || b.expedience != prev.buffs.expedience
            } else {
                slot_hs && !prev.buffs.heart_and_soul_active
            };
            slot_inno > prev.buffs.innovation
                || bool_buff_changed
                || slot_fa > prev.buffs.final_appraisal
                || (slot_mm && prev.material_miracle_left == 0)
        }
    });
    let cond_changed = obs.condition.is_some_and(|c| c != prev.condition);
    let cp_changed = obs.cp.is_some_and(|c| {
        let cur = c.current as u16;
        let plausible = !(prev.cp >= 200 && cur < 80);
        plausible && cur != prev.cp
    });
    buff_changed || cond_changed || cp_changed
}

fn lock_same_step_pqd(obs: &mut SynthesisObservation, prev: &ExpertState) {
    if let Some(ref mut p) = obs.progress {
        p.current = prev.progress.min(p.max);
    }
    if let Some(ref mut q) = obs.quality {
        q.current = prev.quality.min(q.max);
    }
    if let Some(ref mut d) = obs.durability {
        d.current = u32::from(prev.durability).min(d.max);
    }
}

/// Apply pending GCD detector lifecycle actions emitted by `LiveCopilotPipeline`'s health watchdog:
/// `force_demote()` locks the detector to `StepOnly` for the remainder of the current craft,
/// `clear_demotion()` restores `GcdDriven` sampling once the pipeline resets for a new craft / Idle,
/// and `reset_baselines()` clears learned brightness baselines without demoting.
pub(crate) fn sync_gcd_detector_with_pipeline(
    pipeline: &mut LiveCopilotPipeline,
    gcd_detector: &mut Option<HotbarGcdDetector>,
) {
    let force_demote = pipeline.take_need_gcd_force_demote();
    let baseline_reset = pipeline.take_need_gcd_baseline_reset();
    if let Some(det) = gcd_detector.as_mut() {
        if force_demote {
            det.force_demote();
        } else if det.is_demoted() && !pipeline.is_gcd_demoted_for_session() {
            det.clear_demotion();
        } else if baseline_reset {
            det.reset_baselines();
        }
    }
}

/// Apply pending specialist availability detector baseline reset when a craft session resets or switches.
pub(crate) fn sync_specialist_detector_with_pipeline(
    pipeline: &mut LiveCopilotPipeline,
    specialist_detector: &mut Option<HotbarSpecialistAvailabilityDetector>,
) {
    if pipeline.take_need_specialist_baseline_reset()
        && let Some(det) = specialist_detector.as_mut()
    {
        det.reset_baselines();
    }
}

/// Validate OCR character stats against 10x drop-digit errors (e.g. `5633 / 559 / 748`).
pub fn validate_character_stats_sanity(craft: u16, ctrl: u16, cp: u16) -> Result<(), String> {
    if craft >= 2000 && (ctrl < 1000 || f32::from(ctrl) < f32::from(craft) * 0.35) {
        return Err(format!(
            "加工精度识别疑似丢位（作业 {craft} / 加工 {ctrl} / CP {cp}），已保留原档案"
        ));
    }
    if ctrl >= 2000 && (craft < 1000 || f32::from(craft) < f32::from(ctrl) * 0.35) {
        return Err(format!(
            "作业精度识别疑似丢位（作业 {craft} / 加工 {ctrl} / CP {cp}），已保留原档案"
        ));
    }
    if cp < 100 || (craft >= 3000 && cp < 250) {
        return Err(format!(
            "CP 识别异常（作业 {craft} / 加工 {ctrl} / CP {cp}），已保留原档案"
        ));
    }
    Ok(())
}

/// Validate OCR character stats with level-aware sanity bounds (blocking Lv.100 dropped/extra digits).
pub fn validate_character_stats_for_level(
    level: u8,
    craft: u16,
    ctrl: u16,
    cp: u16,
) -> Result<(), String> {
    validate_character_stats_sanity(craft, ctrl, cp)?;
    if craft > 12_000 || ctrl > 12_000 || cp > 1_500 {
        return Err(format!(
            "三围识别超出合理上限（作业 {craft} / 加工 {ctrl} / CP {cp}），已忽略"
        ));
    }
    if level >= 100 && (craft < 2_000 || ctrl < 2_000 || !(300..=1_200).contains(&cp)) {
        return Err(format!(
            "Lv.100 三围识别超出合理区间（作业 {craft} / 加工 {ctrl} / CP {cp}），已拦截"
        ));
    }
    Ok(())
}

/// Result of a one-shot strictly read-only live probe against the running FF14 window.
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct LiveProbeReport {
    pub backend: String,
    pub window_native_id: String,
    pub window_class: String,
    pub frame_size: (u32, u32),
    pub capture_ms: f32,
    pub mean_luma: f64,
    pub window_open: bool,
    pub read_ms: f32,
}

/// Result of automatic background Character window (`C`) OCR job/level/stats synchronization.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CharacterStatsSyncResult {
    pub job: DoHJob,
    pub level: Option<u8>,
    pub craftsmanship: u16,
    pub control: u16,
    pub max_cp: u16,
    pub confidence: f32,
}

struct FlagOnDrop(Arc<AtomicBool>);

impl Drop for FlagOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

/// Real background runtime bridge connecting `platform`, `vision`,
/// `craft-sim`, `craft-rl`, `craft-session`, `rl-models`, and `local-api`.
pub struct LiveCraftRuntime {
    backend_name: &'static str,
    model_store: Arc<ActiveModelStore>,
    stop_flag: Option<Arc<AtomicBool>>,
    worker_wake: Option<Arc<WorkerWakeSignal>>,
    worker_finished: Option<Arc<AtomicBool>>,
    shared_cfg: Option<Arc<Mutex<SharedWorkerConfig>>>,
    worker_rx: Option<Receiver<RuntimeUpdate>>,
    worker_handle: Option<JoinHandle<()>>,
    /// Optional `egui::Context` wake handle shared with the worker so every real
    /// `RuntimeUpdate` immediately wakes the UI via `ctx.request_repaint()`.
    wake_ctx: Arc<Mutex<Option<egui::Context>>>,
    /// Receivers from workers handed off to a detached reaper thread during non-blocking stop,
    /// kept alive until disconnected so any late `SessionDisconnected` persists cleanly.
    draining_rx: Vec<Receiver<RuntimeUpdate>>,
}

impl Drop for LiveCraftRuntime {
    fn drop(&mut self) {
        let _ = self.stop_worker();
    }
}

impl LiveCraftRuntime {
    pub fn new(model_store: Arc<ActiveModelStore>) -> Self {
        let cap = default_window_capturer_with_config(app_platform_host_config());
        let backend_name = cap.backend_name();
        Self {
            backend_name,
            model_store,
            stop_flag: None,
            worker_wake: None,
            worker_finished: None,
            shared_cfg: None,
            worker_rx: None,
            worker_handle: None,
            wake_ctx: Arc::new(Mutex::new(None)),
            draining_rx: Vec::new(),
        }
    }

    pub fn backend_label(&self) -> &'static str {
        self.backend_name
    }

    pub fn is_running(&self) -> bool {
        self.worker_handle.is_some()
    }

    /// Attach an `egui::Context` wake handle so the background worker wakes the UI
    /// immediately whenever it emits a `RuntimeUpdate` (event-driven UI repaint).
    pub fn set_wake_ctx(&self, ctx: egui::Context) {
        if let Ok(mut guard) = self.wake_ctx.lock() {
            *guard = Some(ctx);
        }
    }

    /// Start the strictly read-only background capture + vision + SH-Det solver thread.
    pub fn start_worker(&mut self, initial_cfg: SharedWorkerConfig) {
        let _ = self.stop_worker();

        let stop = Arc::new(AtomicBool::new(false));
        let wake = Arc::new(WorkerWakeSignal::new(Arc::clone(&stop)));
        let wake_bg = Arc::clone(&wake);
        let finished = Arc::new(AtomicBool::new(false));
        let finished_bg = Arc::clone(&finished);
        let shared = Arc::new(Mutex::new(initial_cfg.clone()));
        let shared_bg = Arc::clone(&shared);
        let model_store_bg = Arc::clone(&self.model_store);
        let wake_ctx_bg = Arc::clone(&self.wake_ctx);
        let (tx, rx) = mpsc::channel();

        let handle = thread::Builder::new()
            .name("icexiv-live-worker".to_string())
            .spawn(move || {
                let _done_guard = FlagOnDrop(finished_bg);
                run_worker_loop(
                    wake_bg,
                    shared_bg,
                    model_store_bg,
                    tx,
                    wake_ctx_bg,
                    initial_cfg,
                );
            })
            .ok();

        self.stop_flag = Some(stop);
        self.worker_wake = Some(wake);
        self.worker_finished = Some(finished);
        self.shared_cfg = Some(shared);
        self.worker_rx = Some(rx);
        self.worker_handle = handle;
    }

    /// Stop the background worker WITHOUT freezing the UI thread:
    /// sets `stop = true`, wakes the worker's `Condvar` immediately, polls completion for a short
    /// bounded grace window (`<= 75ms`) draining any queued final updates, and if the worker is
    /// still unwinding (e.g. blocked inside an OS capture call), hands `handle.join()` off to a
    /// tiny detached reaper thread.
    pub fn stop_worker(&mut self) -> Vec<RuntimeUpdate> {
        if let Some(wake) = self.worker_wake.take() {
            wake.signal_stop();
        }
        if let Some(flag) = self.stop_flag.take() {
            flag.store(true, Ordering::Release);
        }
        let finished = self.worker_finished.take();
        let handle = self.worker_handle.take();
        let rx = self.worker_rx.take();
        self.shared_cfg = None;

        let mut final_updates = Vec::new();
        if let Some(handle) = handle {
            let deadline = Instant::now() + Duration::from_millis(STOP_WORKER_GRACE_MS);
            let mut exited = finished.as_ref().is_some_and(|f| f.load(Ordering::Acquire));
            while !exited && Instant::now() < deadline {
                if let Some(ref rx_ref) = rx {
                    while let Ok(msg) = rx_ref.try_recv() {
                        final_updates.push(msg);
                    }
                }
                thread::sleep(Duration::from_millis(5));
                exited = finished.as_ref().is_some_and(|f| f.load(Ordering::Acquire));
            }
            if exited {
                let _ = handle.join();
                if let Some(rx) = rx {
                    while let Ok(msg) = rx.try_recv() {
                        final_updates.push(msg);
                    }
                }
            } else {
                // Worker is still unwinding past the UI grace window; reap off-thread so the UI NEVER freezes.
                let _ = thread::Builder::new()
                    .name("icexiv-worker-reaper".to_string())
                    .spawn(move || {
                        let _ = handle.join();
                    });
                if let Some(rx) = rx {
                    while let Ok(msg) = rx.try_recv() {
                        final_updates.push(msg);
                    }
                    self.draining_rx.push(rx);
                }
            }
        } else if let Some(rx) = rx {
            while let Ok(msg) = rx.try_recv() {
                final_updates.push(msg);
            }
        }
        final_updates
    }

    /// Push updated UI/config parameters into the live worker without restarting it.
    pub fn sync_config(&self, next: SharedWorkerConfig) {
        if let Some(ref shared) = self.shared_cfg
            && let Ok(mut guard) = shared.lock()
        {
            *guard = next;
        }
    }

    /// Drain all pending updates from the active worker and any unwinding reaped worker (non-blocking).
    pub fn drain_updates(&mut self) -> Vec<RuntimeUpdate> {
        let mut out = Vec::new();
        if !self.draining_rx.is_empty() {
            self.draining_rx.retain(|rx| {
                loop {
                    match rx.try_recv() {
                        Ok(msg) => out.push(msg),
                        Err(TryRecvError::Empty) => return true,
                        Err(TryRecvError::Disconnected) => return false,
                    }
                }
            });
        }
        if let Some(ref rx) = self.worker_rx {
            while let Ok(msg) = rx.try_recv() {
                out.push(msg);
            }
        }
        out
    }

    /// Perform a single strictly read-only headless probe against the live FF14 window.
    #[allow(dead_code)]
    pub fn probe_live_frame_once(
        snapshot: &FfxivProfileSnapshot,
        calibration: GeometryCalibration,
        max_cp: u32,
    ) -> Result<LiveProbeReport, String> {
        let mut cap = default_window_capturer_with_config(app_platform_host_config());
        cap.set_client_size_hint(Some(client_size_hint_from_snapshot(snapshot)));
        let info = cap
            .connect(&ffxiv_window_selector())
            .map_err(|e| e.to_string())?;
        let captured = cap.capture_frame().map_err(|e| e.to_string())?;
        let (w, h) = captured.image.dimensions();
        let total = (w as usize) * (h as usize);
        let sum: u64 = captured
            .image
            .pixels()
            .map(|px| u64::from(px[0]) + u64::from(px[1]) + u64::from(px[2]))
            .sum();
        let mean_luma = sum as f64 / (total.max(1) as f64 * 3.0);

        let reader = SynthesisFrameReader::default().with_max_cp(max_cp);
        let read_out = reader.read_frame_with_scale(
            &captured.image,
            snapshot,
            calibration,
            captured.buffer_to_game_scale,
            None,
        );

        Ok(LiveProbeReport {
            backend: captured.backend_name.to_string(),
            window_native_id: info.native_id,
            window_class: info.class,
            frame_size: (w, h),
            capture_ms: captured.elapsed.as_secs_f32() * 1000.0,
            mean_luma,
            window_open: read_out.observation.window_open,
            read_ms: read_out.elapsed_ms,
        })
    }
}

/// Shared `Condvar` wakeup signal for `icexiv-live-worker`.
/// Allows either `stop_worker()` OR `DatFileWatcher` (`dat_dirty`) to immediately
/// wake `sleep_interruptible` while consuming 0% CPU while idle/paused/stopped.
struct WorkerWakeSignal {
    stop: Arc<AtomicBool>,
    dat_dirty: AtomicBool,
    lock: Mutex<()>,
    cvar: Condvar,
}

impl WorkerWakeSignal {
    fn new(stop: Arc<AtomicBool>) -> Self {
        Self {
            stop,
            dat_dirty: AtomicBool::new(false),
            lock: Mutex::new(()),
            cvar: Condvar::new(),
        }
    }

    fn signal_stop(&self) {
        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        self.stop.store(true, Ordering::Release);
        self.cvar.notify_all();
    }

    fn mark_dat_dirty(&self) {
        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        self.dat_dirty.store(true, Ordering::Release);
        self.cvar.notify_all();
    }

    fn take_dat_dirty(&self) -> bool {
        self.dat_dirty.swap(false, Ordering::AcqRel)
    }

    fn clear_dat_dirty(&self) {
        self.dat_dirty.store(false, Ordering::Release);
    }

    fn is_stopped(&self) -> bool {
        self.stop.load(Ordering::Acquire)
    }

    fn sleep_interruptible(&self, total_ms: u64) {
        if total_ms == 0 || self.is_stopped() || self.dat_dirty.load(Ordering::Acquire) {
            return;
        }
        let deadline = Instant::now() + Duration::from_millis(total_ms);
        let mut guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        while !self.stop.load(Ordering::Acquire) && !self.dat_dirty.load(Ordering::Acquire) {
            let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                break;
            };
            if remaining.is_zero() {
                break;
            }
            let (next_guard, wait_res) = self
                .cvar
                .wait_timeout(guard, remaining)
                .unwrap_or_else(|e| e.into_inner());
            guard = next_guard;
            if wait_res.timed_out() {
                break;
            }
        }
    }
}

fn attach_dat_watcher(
    snapshot: Option<&FfxivProfileSnapshot>,
    wake: &Arc<WorkerWakeSignal>,
) -> Option<DatFileWatcher> {
    let snap = snapshot?;
    let wake_cb = Arc::clone(wake);
    let watcher = DatFileWatcher::start(
        snap.config_dir.clone(),
        snap.character_dir.clone(),
        move || {
            wake_cb.mark_dat_dirty();
        },
    );
    if let Some(reason) = watcher.fallback_reason() {
        tracing::warn!(
            config_dir = %snap.config_dir.display(),
            character_dir = %snap.character_dir.display(),
            error = %reason,
            "ffprofile OS watcher unavailable; degraded to lightweight fallback polling"
        );
    } else {
        tracing::debug!(
            config_dir = %snap.config_dir.display(),
            character_dir = %snap.character_dir.display(),
            "attached event-driven DatFileWatcher"
        );
    }
    Some(watcher)
}

fn send_worker_update(
    tx: &mpsc::Sender<RuntimeUpdate>,
    wake_ctx: &Mutex<Option<egui::Context>>,
    upd: RuntimeUpdate,
) -> bool {
    let ok = tx.send(upd).is_ok();
    if ok
        && let Ok(guard) = wake_ctx.lock()
        && let Some(ref ctx) = *guard
    {
        ctx.request_repaint();
    }
    ok
}

fn client_size_hint_from_snapshot(snap: &FfxivProfileSnapshot) -> ClientSizeHint {
    ClientSizeHint {
        screen_mode: snap.cfg.screen_mode,
        width: snap.cfg.screen_width,
        height: snap.cfg.screen_height,
    }
}

/// Collapse backlogged `RuntimeUpdate` items drained on the UI thread without losing any
/// ordered persistence ops, `.DAT` reload snapshots, splendorous detections, or terminal sessions.
pub(crate) fn coalesce_runtime_updates(updates: Vec<RuntimeUpdate>) -> Vec<RuntimeUpdate> {
    if updates.len() <= 1 {
        return updates;
    }
    let mut out: Vec<RuntimeUpdate> = Vec::with_capacity(updates.len());
    for upd in updates {
        match upd {
            RuntimeUpdate::Sampled(mut next) => {
                // Drop any superseded `PendingSolve` right before a completed sample.
                if matches!(out.last(), Some(RuntimeUpdate::PendingSolve { .. })) {
                    out.pop();
                }
                if let Some(RuntimeUpdate::Sampled(prev)) = out.last_mut() {
                    let mut merged_ops = std::mem::take(&mut prev.persist_ops);
                    merged_ops.extend(next.persist_ops);
                    next.persist_ops = merged_ops;
                    next.splendorous_good_detected |= prev.splendorous_good_detected;
                    if !next.dat_reloaded && prev.dat_reloaded {
                        next.dat_reloaded = true;
                        next.reloaded_snapshot = prev.reloaded_snapshot.take();
                    }
                    if next.finished_session.is_none()
                        && prev.finished_session.is_some()
                        && !next.observation.window_open
                    {
                        next.finished_session = prev.finished_session.take();
                    }
                    *prev = next;
                } else {
                    out.push(RuntimeUpdate::Sampled(next));
                }
            }
            RuntimeUpdate::PendingSolve { step } => {
                if let Some(RuntimeUpdate::PendingSolve { step: prev_step }) = out.last_mut() {
                    *prev_step = step;
                } else {
                    out.push(RuntimeUpdate::PendingSolve { step });
                }
            }
            RuntimeUpdate::WindowVisibility { visible, detail } => {
                if let Some(RuntimeUpdate::WindowVisibility {
                    visible: prev_vis,
                    detail: prev_detail,
                }) = out.last_mut()
                {
                    *prev_vis = visible;
                    *prev_detail = detail;
                } else {
                    out.push(RuntimeUpdate::WindowVisibility { visible, detail });
                }
            }
            other => out.push(other),
        }
    }
    out
}

/// Lightweight background-thread overlay mirror that builds and pushes [`overlay::OverlayScene`]
/// directly from `icexiv-live-worker` with zero `eframe` / `winit` / OpenGL coupling.
pub(crate) struct WorkerOverlayPusher {
    live: LiveCraftView,
    live_points: Vec<ChartPoint>,
    last_chart_step_key: Option<(u16, u32, u32)>,
}

impl WorkerOverlayPusher {
    pub(crate) fn new(backend_label: &str, max_cp: u32) -> Self {
        let mut live = LiveCraftView::idle(backend_label, max_cp);
        live.monitoring = true;
        Self {
            live,
            live_points: Vec::new(),
            last_chart_step_key: None,
        }
    }

    pub(crate) fn push_scene(&self, cfg: &SharedWorkerConfig, snap: Option<&FfxivProfileSnapshot>) {
        let Some(ref target) = cfg.overlay else {
            return;
        };
        if !target.config.enabled {
            return;
        }
        if let Some(sz) = self.live.frame_size {
            target.backend.set_frame_size_hint(Some(sz));
        }
        let last_side = target
            .last_resolved_hud_dock_side
            .lock()
            .ok()
            .and_then(|g| *g);
        let ctx = crate::state::LiveOverlayBuildContext {
            live: &self.live,
            live_points: &self.live_points,
            dat_snapshot: snap,
            selected_job: cfg.job,
            speed_mode: cfg.speed_preference,
            roi_calibration: cfg.calibration,
            experimental_cosmic_mission_mode: cfg.experimental_cosmic_mission_mode,
            sim_mode: false,
            overlay_cfg: &target.config,
            last_resolved_hud_dock_side: last_side,
        };
        let (scene, resolved_side) = crate::state::build_live_overlay_scene_shared(&ctx);
        if let Some(side) = resolved_side
            && let Ok(mut guard) = target.last_resolved_hud_dock_side.lock()
        {
            *guard = Some(side);
        }
        target.backend.update_scene(scene);
    }

    pub(crate) fn on_window_status(
        &mut self,
        cfg: &SharedWorkerConfig,
        snap: Option<&FfxivProfileSnapshot>,
        connected: bool,
        backend: &str,
        window_size: Option<(u32, u32)>,
        detail: &str,
    ) {
        self.live.monitoring = true;
        self.live.window_connected = connected;
        self.live.window_temporarily_hidden = false;
        self.live.capture_backend_label = backend.to_string();
        if let Some(sz) = window_size {
            self.live.frame_size = Some(sz);
            if let Some(ref target) = cfg.overlay
                && target.config.enabled
            {
                target.backend.set_frame_size_hint(Some(sz));
            }
        }
        self.live.window_status_text = detail.to_string();
        if !connected {
            self.live.capture_degraded = None;
            self.live.raw_frame_size = None;
            self.live.client_crop = None;
            self.live.session_phase = SessionPhase::Idle;
            self.live.is_crafting = false;
            self.live.recipe_identified = false;
            self.live.is_settling = false;
            self.live.settling_detail = None;
            self.live.terminal_outcome = None;
            self.live.recommendations.clear();
            self.live.last_observation = None;
            self.push_scene(cfg, snap);
        }
    }

    pub(crate) fn on_window_visibility(
        &mut self,
        cfg: &SharedWorkerConfig,
        snap: Option<&FfxivProfileSnapshot>,
        visible: bool,
        detail: &str,
    ) {
        self.live.window_temporarily_hidden = !visible;
        if !visible {
            self.live.window_status_text = detail.to_string();
            if let Some(ref target) = cfg.overlay
                && target.config.enabled
            {
                target.backend.update_scene(overlay::OverlayScene::new());
            }
        } else {
            self.push_scene(cfg, snap);
        }
    }

    pub(crate) fn on_pending_solve(
        &mut self,
        cfg: &SharedWorkerConfig,
        snap: Option<&FfxivProfileSnapshot>,
        step: u16,
    ) {
        self.live.is_settling = true;
        self.live.settling_detail = Some(format!("正在求解工次 #{step}…"));
        self.push_scene(cfg, snap);
    }

    pub(crate) fn on_sample(
        &mut self,
        cfg: &SharedWorkerConfig,
        snap: Option<&FfxivProfileSnapshot>,
        payload: &RuntimeSamplePayload,
    ) {
        self.live.monitoring = true;
        let (_, _, eff_cp) = cfg.profile.effective_stats();
        crate::state::apply_sample_to_live_view(
            &mut self.live,
            &mut self.live_points,
            &mut self.last_chart_step_key,
            payload,
            cfg.job,
            u32::from(eff_cp),
            cfg.calibration,
            cfg.experimental_cosmic_mission_mode,
            snap,
        );
        if let Some(ref target) = cfg.overlay
            && target.config.enabled
        {
            target.backend.set_frame_size_hint(Some(payload.frame_size));
            #[cfg(target_os = "windows")]
            {
                let _ = payload.target_is_foreground;
                target.backend.clear_target_foreground_hint();
            }
            #[cfg(not(target_os = "windows"))]
            target
                .backend
                .set_target_foreground(payload.target_is_foreground);
        }
        self.push_scene(cfg, snap);
    }

    pub(crate) fn on_disconnected(
        &mut self,
        cfg: &SharedWorkerConfig,
        snap: Option<&FfxivProfileSnapshot>,
        phase: SessionPhase,
    ) {
        self.live.session_phase = phase;
        self.live.is_crafting = false;
        self.live.recipe_identified = false;
        self.live.cosmic_duty_state = CosmicDutyCraftState::default();
        self.live.is_settling = false;
        self.live.settling_detail = None;
        self.live.terminal_outcome = None;
        self.live.recommendations.clear();
        self.live.last_observation = None;
        self.push_scene(cfg, snap);
    }
}

fn run_worker_loop(
    wake: Arc<WorkerWakeSignal>,
    shared_cfg: Arc<Mutex<SharedWorkerConfig>>,
    model_store: Arc<ActiveModelStore>,
    tx: mpsc::Sender<RuntimeUpdate>,
    wake_ctx: Arc<Mutex<Option<egui::Context>>>,
    init_cfg: SharedWorkerConfig,
) {
    let stop = Arc::clone(&wake.stop);
    let mut applied_capture_pref = init_cfg.capture_backend_preference;
    let mut capturer =
        default_window_capturer_with_preference(app_platform_host_config(), applied_capture_pref);
    capturer.set_stop_flag(Some(Arc::clone(&stop)));
    let mut reader = SynthesisFrameReader::default();
    let mut char_stats_reader = CharacterStatsReader::default();
    let mut char_stats_debouncer = CharacterStatsDebouncer::default();

    let mut local_snapshot: Option<FfxivProfileSnapshot> = init_cfg.snapshot.clone();
    capturer.set_client_size_hint(local_snapshot.as_ref().map(client_size_hint_from_snapshot));
    let mut craft_log_reader = local_snapshot
        .as_ref()
        .map(|snap| CraftLogReader::from_profile_snapshot(snap, init_cfg.calibration, 1.0))
        .unwrap_or_default();
    let mut wks_mission_board_reader = local_snapshot
        .as_ref()
        .map(|snap| WksMissionBoardReader::from_profile_snapshot(snap, init_cfg.calibration, 1.0))
        .unwrap_or_default();
    let mut applied_snapshot_rev = init_cfg.snapshot_rev;
    let mut applied_job = init_cfg.job;
    let mut dat_watcher = attach_dat_watcher(local_snapshot.as_ref(), &wake);
    let mut last_char_stats_poll = Instant::now()
        .checked_sub(CHARACTER_STATS_POLL_INTERVAL)
        .unwrap_or_else(Instant::now);
    let mut last_frame_size: Option<(u32, u32)> = None;
    let mut last_calibration = init_cfg.calibration;
    let mut character_panel_open = false;
    let mut last_character_stats: Option<CharacterStatsReading> = None;
    // Fallback foreground flag when a capture backend reports no geometry for the current frame.
    let mut cached_target_is_foreground = true;

    let init_spec = init_cfg
        .pinned_spec
        .clone()
        .unwrap_or_else(|| damaged_waterway_component_preset(&init_cfg.profile));
    let mut pipeline = LiveCopilotPipeline::new(init_spec, init_cfg.reset_seq);
    pipeline.set_stop_flag(Some(Arc::clone(&stop)));
    let mut gcd_detector: Option<HotbarGcdDetector> = None;
    let mut specialist_detector: Option<HotbarSpecialistAvailabilityDetector> = None;
    let mut gcd_detector_key: Option<(DoHJob, (u32, u32), GeometryCalibration, u32)> = None;

    let mut connected_info: Option<(String, String, Option<PathBuf>)> = None;
    let mut last_not_found_reported = false;
    let mut transient_capture_failures: u8 = 0;
    const TRANSIENT_FAILURE_TOLERANCE: u8 = 3;
    let (_, _, init_eff_cp) = init_cfg.profile.effective_stats();
    let overlay_pusher = RefCell::new(WorkerOverlayPusher::new(
        capturer.backend_name(),
        u32::from(init_eff_cp),
    ));

    while !wake.is_stopped() {
        let cfg = match shared_cfg.lock() {
            Ok(g) => g.clone(),
            Err(_) => break,
        };

        if cfg.capture_backend_preference != applied_capture_pref {
            applied_capture_pref = cfg.capture_backend_preference;
            capturer.set_capture_preference(applied_capture_pref);
            if connected_info.is_some() {
                capturer.disconnect();
                connected_info = None;
                last_not_found_reported = false;
            }
        }

        if cfg.snapshot_rev != applied_snapshot_rev {
            // Release old directory handles cleanly before attaching to new character/path.
            drop(dat_watcher.take());
            wake.clear_dat_dirty();
            local_snapshot = cfg.snapshot.clone();
            capturer
                .set_client_size_hint(local_snapshot.as_ref().map(client_size_hint_from_snapshot));
            if let Some(ref snap) = local_snapshot {
                craft_log_reader.update_from_snapshot(snap, cfg.calibration, 1.0);
                wks_mission_board_reader.update_from_snapshot(snap, cfg.calibration, 1.0);
            } else {
                craft_log_reader = CraftLogReader::default();
                wks_mission_board_reader = WksMissionBoardReader::default();
            }
            applied_snapshot_rev = cfg.snapshot_rev;
            dat_watcher = attach_dat_watcher(local_snapshot.as_ref(), &wake);
            reader.reset_live_offset();
            gcd_detector_key = None;
            specialist_detector = None;
            char_stats_debouncer.reset();
            character_panel_open = false;
            last_character_stats = None;
            if pipeline.session_phase() == SessionPhase::Suspended {
                let tr = pipeline.disconnect(unix_timestamp_ms());
                sync_gcd_detector_with_pipeline(&mut pipeline, &mut gcd_detector);
                sync_specialist_detector_with_pipeline(&mut pipeline, &mut specialist_detector);
                overlay_pusher.borrow_mut().on_disconnected(
                    &cfg,
                    local_snapshot.as_ref(),
                    tr.snapshot.phase,
                );
                if !tr.persist_ops.is_empty() {
                    let _ = send_worker_update(
                        &tx,
                        &wake_ctx,
                        RuntimeUpdate::SessionDisconnected(Box::new(tr)),
                    );
                }
            }
        }
        if cfg.job != applied_job {
            applied_job = cfg.job;
            if pipeline.session_phase() == SessionPhase::Suspended {
                let tr = pipeline.disconnect(unix_timestamp_ms());
                sync_gcd_detector_with_pipeline(&mut pipeline, &mut gcd_detector);
                sync_specialist_detector_with_pipeline(&mut pipeline, &mut specialist_detector);
                overlay_pusher.borrow_mut().on_disconnected(
                    &cfg,
                    local_snapshot.as_ref(),
                    tr.snapshot.phase,
                );
                if !tr.persist_ops.is_empty() {
                    let _ = send_worker_update(
                        &tx,
                        &wake_ctx,
                        RuntimeUpdate::SessionDisconnected(Box::new(tr)),
                    );
                }
            }
        }
        if cfg.calibration != last_calibration {
            last_calibration = cfg.calibration;
            reader.reset_live_offset();
            craft_log_reader.set_calibration(cfg.calibration);
            wks_mission_board_reader.set_calibration(cfg.calibration);
        }
        let (_, _, eff_cp) = cfg.profile.effective_stats();
        reader.known_max_cp = Some(u32::from(eff_cp));

        // 1. Event-driven `.DAT` / `FFXIV.cfg` hot-reload (runs even when FF14 window is
        //    disconnected or minimized; woken immediately by `DatFileWatcher` via Condvar).
        let dat_check_due = wake.take_dat_dirty()
            || dat_watcher
                .as_mut()
                .is_some_and(DatFileWatcher::poll_fallback_due);
        let mut dat_reloaded = false;
        if dat_check_due
            && let Some(ref mut snap) = local_snapshot
            && snap.has_any_file_changed()
        {
            let prev_loaded_at = snap.loaded_at;
            match snap.reload_if_changed() {
                Ok(true) => {
                    dat_reloaded = true;
                }
                Ok(false) => {}
                Err(err) => {
                    tracing::warn!(
                        error = %err,
                        "transient .DAT/FFXIV.cfg reload error after retries; preserving previous valid snapshot"
                    );
                    if snap.loaded_at != prev_loaded_at {
                        dat_reloaded = true;
                    }
                }
            }
            if dat_reloaded {
                capturer.set_client_size_hint(Some(client_size_hint_from_snapshot(snap)));
                reader.reset_live_offset();
                craft_log_reader.update_addon_and_cfg(snap.addon.clone(), snap.cfg.clone());
                wks_mission_board_reader.update_addon_and_cfg(snap.addon.clone(), snap.cfg.clone());
                gcd_detector_key = None;
                let _ = send_worker_update(
                    &tx,
                    &wake_ctx,
                    RuntimeUpdate::DatReloaded(Box::new(snap.clone())),
                );
            }
        }

        // 2. Ensure connected to FF14 window.
        if connected_info.is_none() {
            match capturer.connect(&ffxiv_window_selector()) {
                Ok(info) => {
                    connected_info = Some((
                        info.native_id.clone(),
                        info.title.clone(),
                        info.process_path.clone(),
                    ));
                    cached_target_is_foreground = true;
                    last_not_found_reported = false;
                    let detail = format!("已连接 FF14（{}×{}）", info.width, info.height);
                    let window_size =
                        (info.width > 0 && info.height > 0).then_some((info.width, info.height));
                    overlay_pusher.borrow_mut().on_window_status(
                        &cfg,
                        local_snapshot.as_ref(),
                        true,
                        capturer.backend_name(),
                        window_size,
                        &detail,
                    );
                    let _ = send_worker_update(
                        &tx,
                        &wake_ctx,
                        RuntimeUpdate::WindowStatus {
                            connected: true,
                            backend: capturer.backend_name().to_string(),
                            window_size,
                            process_path: info.process_path.clone(),
                            detail,
                        },
                    );
                }
                Err(PlatformError::WindowNotFound(_)) => {
                    if !last_not_found_reported {
                        last_not_found_reported = true;
                        let detail = "未检测到 FF14 窗口，启动游戏后自动连接".to_string();
                        overlay_pusher.borrow_mut().on_window_status(
                            &cfg,
                            local_snapshot.as_ref(),
                            false,
                            capturer.backend_name(),
                            None,
                            &detail,
                        );
                        let _ = send_worker_update(
                            &tx,
                            &wake_ctx,
                            RuntimeUpdate::WindowStatus {
                                connected: false,
                                backend: capturer.backend_name().to_string(),
                                window_size: None,
                                process_path: None,
                                detail,
                            },
                        );
                    }
                    wake.sleep_interruptible(compute_worker_poll_interval_ms(false, false, false));
                    continue;
                }
                Err(err) => {
                    let msg = err.to_string();
                    let detail = format!("抓帧初始化失败：{msg}");
                    overlay_pusher.borrow_mut().on_window_status(
                        &cfg,
                        local_snapshot.as_ref(),
                        false,
                        capturer.backend_name(),
                        None,
                        &detail,
                    );
                    let _ = send_worker_update(
                        &tx,
                        &wake_ctx,
                        RuntimeUpdate::WindowStatus {
                            connected: false,
                            backend: capturer.backend_name().to_string(),
                            window_size: None,
                            process_path: None,
                            detail,
                        },
                    );
                    let _ = send_worker_update(&tx, &wake_ctx, RuntimeUpdate::Error(msg));
                    wake.sleep_interruptible(compute_worker_poll_interval_ms(false, false, false));
                    continue;
                }
            }
        }

        // 3. Capture a read-only frame (with transient failure tolerance for Alt+Tab / minimize).
        let captured = match capturer.capture_frame() {
            Ok(f) => {
                if transient_capture_failures > 0 {
                    transient_capture_failures = 0;
                    let detail = "已恢复游戏画面捕获".to_string();
                    overlay_pusher.borrow_mut().on_window_visibility(
                        &cfg,
                        local_snapshot.as_ref(),
                        true,
                        &detail,
                    );
                    let _ = send_worker_update(
                        &tx,
                        &wake_ctx,
                        RuntimeUpdate::WindowVisibility {
                            visible: true,
                            detail,
                        },
                    );
                }
                f
            }
            Err(PlatformError::WindowNotFound(_)) => {
                if wake.is_stopped() {
                    break;
                }
                transient_capture_failures = 0;
                capturer.disconnect();
                connected_info = None;
                reader.reset_live_offset();
                char_stats_debouncer.reset();
                character_panel_open = false;
                last_character_stats = None;
                let tr = pipeline.disconnect(unix_timestamp_ms());
                sync_gcd_detector_with_pipeline(&mut pipeline, &mut gcd_detector);
                sync_specialist_detector_with_pipeline(&mut pipeline, &mut specialist_detector);
                overlay_pusher.borrow_mut().on_disconnected(
                    &cfg,
                    local_snapshot.as_ref(),
                    tr.snapshot.phase,
                );
                if !tr.persist_ops.is_empty() {
                    let _ = send_worker_update(
                        &tx,
                        &wake_ctx,
                        RuntimeUpdate::SessionDisconnected(Box::new(tr)),
                    );
                }
                let detail = "FF14 窗口已关闭，重新启动游戏后自动连接".to_string();
                overlay_pusher.borrow_mut().on_window_status(
                    &cfg,
                    local_snapshot.as_ref(),
                    false,
                    capturer.backend_name(),
                    None,
                    &detail,
                );
                let _ = send_worker_update(
                    &tx,
                    &wake_ctx,
                    RuntimeUpdate::WindowStatus {
                        connected: false,
                        backend: capturer.backend_name().to_string(),
                        window_size: None,
                        process_path: None,
                        detail,
                    },
                );
                wake.sleep_interruptible(compute_worker_poll_interval_ms(false, false, false));
                continue;
            }
            Err(err) => {
                if wake.is_stopped() {
                    break;
                }
                let geom = capturer.target_geometry().ok().flatten();
                let window_still_exists = geom.is_some();
                if let Some(g) = geom {
                    cached_target_is_foreground = g.is_foreground;
                }
                transient_capture_failures = transient_capture_failures.saturating_add(1);
                if window_still_exists || transient_capture_failures < TRANSIENT_FAILURE_TOLERANCE {
                    let detail = "游戏窗口暂不可见或已最小化（已保留当前制作状态）".to_string();
                    overlay_pusher.borrow_mut().on_window_visibility(
                        &cfg,
                        local_snapshot.as_ref(),
                        false,
                        &detail,
                    );
                    let _ = send_worker_update(
                        &tx,
                        &wake_ctx,
                        RuntimeUpdate::WindowVisibility {
                            visible: false,
                            detail,
                        },
                    );
                    wake.sleep_interruptible(compute_worker_poll_interval_ms(true, false, false));
                    continue;
                }
                transient_capture_failures = 0;
                capturer.disconnect();
                connected_info = None;
                reader.reset_live_offset();
                char_stats_debouncer.reset();
                character_panel_open = false;
                last_character_stats = None;
                let tr = pipeline.disconnect(unix_timestamp_ms());
                sync_gcd_detector_with_pipeline(&mut pipeline, &mut gcd_detector);
                sync_specialist_detector_with_pipeline(&mut pipeline, &mut specialist_detector);
                overlay_pusher.borrow_mut().on_disconnected(
                    &cfg,
                    local_snapshot.as_ref(),
                    tr.snapshot.phase,
                );
                if !tr.persist_ops.is_empty() {
                    let _ = send_worker_update(
                        &tx,
                        &wake_ctx,
                        RuntimeUpdate::SessionDisconnected(Box::new(tr)),
                    );
                }
                let detail = format!("游戏窗口连接已断开，正在重连… ({err})");
                overlay_pusher.borrow_mut().on_window_status(
                    &cfg,
                    local_snapshot.as_ref(),
                    false,
                    capturer.backend_name(),
                    None,
                    &detail,
                );
                let _ = send_worker_update(
                    &tx,
                    &wake_ctx,
                    RuntimeUpdate::WindowStatus {
                        connected: false,
                        backend: capturer.backend_name().to_string(),
                        window_size: None,
                        process_path: None,
                        detail,
                    },
                );
                wake.sleep_interruptible(compute_worker_poll_interval_ms(false, false, false));
                continue;
            }
        };

        let capture_ms = captured.elapsed.as_secs_f32() * 1000.0;
        let frame_size = captured.image.dimensions();
        let buffer_to_game_scale = captured.buffer_to_game_scale;
        let frame_size_changed = last_frame_size.is_some_and(|prev| prev != frame_size);
        if frame_size_changed {
            reader.reset_live_offset();
            gcd_detector_key = None;
        }
        last_frame_size = Some(frame_size);

        // Reuse target window geometry cached during `capture_frame()` to avoid duplicate
        // per-frame Hyprland IPC + `/proc` queries, falling back only if uncached.
        if let Some(g) = capturer
            .last_target_geometry()
            .or_else(|| capturer.target_geometry().ok().flatten())
        {
            cached_target_is_foreground = g.is_foreground;
        }
        let target_is_foreground = cached_target_is_foreground;

        let Some(ref snap) = local_snapshot else {
            let proc_path = connected_info.as_ref().and_then(|(_, _, p)| p.clone());
            let _ = send_worker_update(
                &tx,
                &wake_ctx,
                RuntimeUpdate::WindowStatus {
                    connected: true,
                    backend: captured.backend_name.to_string(),
                    window_size: Some(frame_size),
                    process_path: proc_path,
                    detail: format!(
                        "已连接 FF14（{}×{}），请在「设置」指定 FF14 角色配置目录以启用画面识别",
                        frame_size.0, frame_size.1
                    ),
                },
            );
            wake.sleep_interruptible(compute_worker_poll_interval_ms(true, false, false));
            continue;
        };

        // 4. Vision readers: derive shared L1 1-bit text polarity once from FFXIV.cfg,
        //    then run Synthesis window + Hotbar GCD (no per-frame `_Exp` OCR).
        let text_polarity = TextPolarity::from_cfg_optional(&snap.cfg);
        let mut read_out = reader.read_frame_with_scale(
            &captured.image,
            snap,
            cfg.calibration,
            buffer_to_game_scale,
            None,
        );

        let gcd_key = (
            cfg.job,
            frame_size,
            cfg.calibration,
            buffer_to_game_scale.to_bits(),
        );
        if dat_reloaded || gcd_detector_key != Some(gcd_key) {
            let table = SkillDispatchTable::build_with_scale(
                cfg.job,
                snap,
                frame_size,
                cfg.calibration,
                buffer_to_game_scale,
            );
            gcd_detector = Some(HotbarGcdDetector::from_dispatch_table(&table));
            let det = HotbarSpecialistAvailabilityDetector::from_profile_snapshot(
                cfg.job,
                snap,
                frame_size,
                cfg.calibration,
                buffer_to_game_scale,
                IconAvailabilityConfig::default(),
            );
            let slot_summary: Vec<String> = det
                .slots()
                .map(|s| {
                    format!(
                        "{:?}@H{}-{:02}(alpha={})",
                        s.action,
                        s.bar + 1,
                        s.slot + 1,
                        s.alpha
                    )
                })
                .collect();
            tracing::info!(
                job = ?cfg.job,
                slot_count = det.slot_count(),
                slots = %slot_summary.join(", "),
                "initialized hotbar specialist availability detector"
            );
            specialist_detector = Some(det);
            gcd_detector_key = Some(gcd_key);
        }

        let hotbar_gcd = if read_out.observation.window_open {
            gcd_detector.as_mut().map(|det| {
                det.observe_frame(&captured.image, read_out.observation.cp.map(|c| c.current))
            })
        } else {
            None
        };

        let bright_gain = gcd_detector
            .as_ref()
            .and_then(HotbarGcdDetector::bright_reference_gain);
        let gcd_active = hotbar_gcd.is_some_and(|g| g.gcd_active);
        let availability_polling_enabled = cfg.pinned_spec.as_ref().map_or(
            cfg.profile.is_specialist() || cfg.profile.level >= 100,
            |s| s.specialist || s.job_level >= 100,
        ) || pipeline.is_hotbar_availability_enabled();
        let hotbar_specialist = if read_out.observation.window_open
            && !gcd_active
            && !pipeline.is_terminal_state()
            && availability_polling_enabled
        {
            specialist_detector.as_mut().map(|det| {
                det.observe_frame(
                    &captured.image,
                    read_out.synthesis_window_rect,
                    bright_gain,
                    false,
                )
            })
        } else {
            None
        };

        let on_solve_start = |step: u16| {
            overlay_pusher
                .borrow_mut()
                .on_pending_solve(&cfg, Some(snap), step);
            let _ = send_worker_update(&tx, &wake_ctx, RuntimeUpdate::PendingSolve { step });
        };

        let rl_eval = model_store.current_handle();
        let win_title = connected_info
            .as_ref()
            .map(|(_, t, _)| t.as_str())
            .unwrap_or("FFXIV");

        let read_relocation_offset = read_out.relocation_offset;
        let layout_kind = SynthesisLayoutKind::from_rois(
            &read_out.effective_rois,
            read_out.observation.window_open,
        );
        let duty_candidates = if read_out.observation.window_open {
            pipeline.expected_duty_action_candidates(&read_out.observation, &cfg, layout_kind)
        } else {
            Vec::new()
        };
        let duty_steady_hand = if read_out.observation.window_open && !duty_candidates.is_empty() {
            let duty_proj =
                AddonGeometryProjector::new(&snap.addon, &snap.cfg, frame_size, cfg.calibration)
                    .with_buffer_to_game_scale(buffer_to_game_scale);
            let duty_alpha = snap
                .addon
                .get_by_name("_ActionContents")
                .map(|e| e.alpha)
                .unwrap_or(255);
            duty_proj
                .project_action_contents_window()
                .map(|widget_rect| {
                    vision::detect_duty_action_charges_for_candidates(
                        &captured.image,
                        widget_rect,
                        &duty_candidates,
                        pipeline.last_duty_action_mode(),
                        duty_alpha,
                        None,
                        bright_gain,
                    )
                })
        } else {
            None
        };

        let recipe_title_match = if read_out.observation.window_open
            && let Some(syn_rect) = read_out.synthesis_window_rect
            && let Some(candidate_names) =
                pipeline.pending_recipe_title_candidates(&read_out.observation, &cfg, layout_kind)
        {
            vision::match_recipe_title_in_frame_with_polarity(
                &captured.image,
                syn_rect,
                read_out.effective_rois.recipe_title,
                &candidate_names,
                text_polarity,
            )
        } else {
            None
        };

        // Layer-L3 Unified Window Competition Arbiter
        // ({Synthesis} ⊥ {WKSRecipeNotebook, RecipeNote, WksMission}):
        // Breaks the old one-way `if !synthesis_window_open` short-circuit!
        // - Zero steady-state overhead when Synthesis has strong positive identity (>= 0.72) AND
        //   either the recipe is locked or it does not overlap a projected rival prior;
        // - When Synthesis identity is weak OR recipe is not yet recognized and overlaps a projected
        //   rival prior, run CraftLogReader (and WksMissionBoardReader when Cosmic mode is active)
        //   in the SAME frame and let WindowArbiter adjudicate deterministically.
        let arbiter = WindowArbiter::default();
        craft_log_reader.set_calibration(cfg.calibration);
        craft_log_reader.set_buffer_to_game_scale(buffer_to_game_scale);
        craft_log_reader.set_text_polarity(text_polarity);
        if cfg.experimental_cosmic_mission_mode {
            wks_mission_board_reader.set_calibration(cfg.calibration);
            wks_mission_board_reader.set_buffer_to_game_scale(buffer_to_game_scale);
            wks_mission_board_reader.set_text_polarity(text_polarity);
        }

        let mut arbiter_confirmed_nb: Option<vision::CraftLogDetection> = None;
        let mut arbiter_confirmed_wks_board: Option<vision::WksMissionBoardDetection> = None;
        let mut arbiter_vetoed_craft_log = false;
        if read_out.observation.window_open
            && let Some(syn_rect) = read_out.synthesis_window_rect
        {
            let mut rival_priors: Vec<PixelRect> = Vec::with_capacity(3);
            for kind in [
                CraftLogWindowKind::WKSRecipeNotebook,
                CraftLogWindowKind::RecipeNote,
            ] {
                if let Some((rect, _, _)) =
                    craft_log_reader.project_window_rect(kind, frame_size.0, frame_size.1)
                {
                    rival_priors.push(rect);
                }
            }
            if cfg.experimental_cosmic_mission_mode
                && let Some((rect, _, _)) =
                    wks_mission_board_reader.project_window_rect(frame_size.0, frame_size.1)
            {
                rival_priors.push(rect);
            }
            let recipe_recognized = cfg.pinned_spec.is_some() || pipeline.is_recipe_initialized();
            if arbiter.should_challenge_synthesis(
                syn_rect,
                read_out.identity_score,
                recipe_recognized,
                &rival_priors,
            ) {
                let nb_det = craft_log_reader.detect_open(&captured.image);
                let board_det = if cfg.experimental_cosmic_mission_mode {
                    wks_mission_board_reader.detect_open(&captured.image)
                } else {
                    None
                };
                let mut rival_hyps: Vec<WindowHypothesis> = Vec::with_capacity(2);
                if let Some(det) = nb_det {
                    rival_hyps.push(WindowHypothesis::from_craft_log_detection(&det));
                }
                if let Some(det) = board_det {
                    rival_hyps.push(WindowHypothesis::from_wks_mission_detection(&det));
                }
                if !rival_hyps.is_empty() {
                    let syn_hyp = WindowHypothesis::from_synthesis_read(&read_out);
                    let decision = arbiter.arbitrate(syn_hyp, &rival_hyps);
                    if !decision.synthesis_active() {
                        tracing::debug!(
                            winner = ?decision.active,
                            syn_id = read_out.identity_score,
                            nb_score = nb_det.map(|d| d.score),
                            wks_board_score = board_det.map(|d| d.score),
                            "WindowArbiter vetoed weak/overlapping Synthesis hypothesis in favor of confirmed rival window"
                        );
                        read_out.observation.window_open = false;
                        if decision.notebook_active() {
                            arbiter_vetoed_craft_log = true;
                            arbiter_confirmed_nb = nb_det;
                        } else if decision.wks_mission_active() {
                            arbiter_confirmed_wks_board = board_det;
                        }
                    }
                }
            }
        }

        let synthesis_window_open = read_out.observation.window_open;

        // 4b. Passive idle auto-sync for Character window (`C`) job/level/stats (~500ms throttled + 2-frame debounce).
        //     Runs strictly AFTER WindowArbiter so a vetoed Synthesis false positive never suppresses Character stats sync!
        if !synthesis_window_open {
            if last_char_stats_poll.elapsed() >= CHARACTER_STATS_POLL_INTERVAL {
                last_char_stats_poll = Instant::now();
                char_stats_reader.set_text_polarity(text_polarity);
                let char_reading = char_stats_reader.read_frame_with_scale(
                    &captured.image,
                    snap,
                    cfg.calibration,
                    buffer_to_game_scale,
                );
                character_panel_open = char_reading.window_open;
                last_character_stats = char_reading.window_open.then(|| char_reading.clone());
                if let Some(synced) =
                    char_stats_debouncer.observe(cfg.job, cfg.profile.level, &char_reading)
                {
                    let _ = send_worker_update(
                        &tx,
                        &wake_ctx,
                        RuntimeUpdate::AutoSyncedCharacterStats {
                            job: synced.job,
                            stats: synced,
                        },
                    );
                }
            }
        } else {
            character_panel_open = false;
            last_character_stats = None;
            char_stats_debouncer.reset_pending();
        }

        let sample_now_ms = unix_timestamp_ms();
        // Experimental Cosmic Exploration out-of-craft observers (WKSMission presence +
        // WKSRecipeNotebook opportunistic inventory): strictly 0.00 ms when toggle is OFF
        // or while Synthesis is open! Runs AFTER WindowArbiter so a vetoed Synthesis false
        // positive over WKSRecipeNotebook or WKSMission still flows cleanly into the Cosmic observer.
        let mut wks_notebook_detected_open = false;
        let mut wks_board_detected_open = false;
        let mut cosmic_windows_debug: Option<CosmicWindowsDebugSnapshot> = None;
        if cfg.experimental_cosmic_mission_mode {
            if !synthesis_window_open {
                let board_proj =
                    wks_mission_board_reader.project_window_rect(frame_size.0, frame_size.1);
                let board_det = arbiter_confirmed_wks_board
                    .or_else(|| wks_mission_board_reader.detect_open(&captured.image));
                wks_board_detected_open = board_det.is_some();
                if let Some(det) = board_det
                    && !pipeline.is_cosmic_mission_board_tracking_active()
                {
                    tracing::debug!(
                        score = det.score,
                        margin = det.margin,
                        source = ?det.source,
                        rect_x = det.rect.x,
                        rect_y = det.rect.y,
                        rect_w = det.rect.width,
                        rect_h = det.rect.height,
                        "WKSMission board candidate frame detected"
                    );
                }
                let nb_proj = craft_log_reader.project_window_rect(
                    CraftLogWindowKind::WKSRecipeNotebook,
                    frame_size.0,
                    frame_size.1,
                );
                let nb_reading = if let Some(nb_det) = arbiter_confirmed_nb
                    && nb_det.kind == CraftLogWindowKind::WKSRecipeNotebook
                    && nb_det.landmark == CraftLogLandmark::TitleBar
                {
                    WksRecipeNotebookReader::read_from_detection_with_polarity(
                        &captured.image,
                        &nb_det,
                        text_polarity,
                    )
                } else {
                    WksRecipeNotebookReader::detect_and_read(&craft_log_reader, &captured.image)
                };
                wks_notebook_detected_open = nb_reading.is_some();
                let nb_resolution_tag = pipeline.ingest_cosmic_out_of_craft(
                    wks_board_detected_open,
                    nb_reading.as_ref(),
                    cfg.job,
                    sample_now_ms,
                );
                cosmic_windows_debug = Some(CosmicWindowsDebugSnapshot {
                    mission_board_rect: board_det
                        .map(|d| d.rect)
                        .or_else(|| board_proj.map(|(r, _, _)| r)),
                    mission_board_scale: board_proj.map_or(1.0, |(_, _, s)| s),
                    mission_board_detection: board_det.map(|d| (d.score, d.margin)),
                    mission_board_confirmed_open: pipeline
                        .is_cosmic_mission_board_tracking_active(),
                    notebook_rect: nb_reading
                        .map(|r| r.rect)
                        .or_else(|| nb_proj.map(|(r, _, _)| r)),
                    notebook_scale: nb_reading
                        .map(|r| r.eff_scale)
                        .or_else(|| nb_proj.map(|(_, _, s)| s))
                        .unwrap_or(1.0),
                    notebook_reading: nb_reading,
                    notebook_resolution_tag: nb_resolution_tag,
                });
            } else {
                // If Synthesis opened immediately after WKSMission was confirmed open (before
                // 2 idle closed frames could elapse), flush the board-closed edge right away.
                pipeline.flush_cosmic_mission_board_closed_on_craft_open(sample_now_ms);
            }
        }

        // Zero steady-state overhead gate: ONLY run CraftLogReader when synthesis window is
        // closed AND the session is not already Idle (0.00 ms during active craft & idle).
        let craft_log_open = if arbiter_vetoed_craft_log || wks_notebook_detected_open {
            true
        } else if !synthesis_window_open && pipeline.session_phase() != SessionPhase::Idle {
            craft_log_reader.detect_open(&captured.image).is_some()
        } else {
            false
        };

        let mut burst_poll = false;
        match pipeline.ingest_sample_with_full_observations_and_craft_log(
            captured.backend_name.as_ref(),
            win_title,
            read_out.observation,
            &read_out.step_alternatives,
            read_out.condition_classification,
            hotbar_gcd,
            duty_steady_hand,
            hotbar_specialist,
            recipe_title_match.as_ref(),
            craft_log_open,
            capture_ms,
            read_out.elapsed_ms,
            frame_size,
            read_out.synthesis_window_rect,
            read_out.effective_rois,
            read_out.buff_panel_empty,
            dat_reloaded,
            None,
            &cfg,
            rl_eval,
            sample_now_ms,
            Some(&on_solve_start),
        ) {
            Ok(mut payload) => {
                payload.capture_degraded = captured.degraded.clone();
                payload.raw_frame_size = Some(captured.raw_frame_size);
                payload.client_crop = captured.client_crop;
                payload.buffer_to_game_scale = buffer_to_game_scale;
                payload.target_is_foreground = target_is_foreground;
                payload.synthesis_relocation_offset = read_relocation_offset;
                payload.character_panel_open = character_panel_open;
                payload.character_stats_reading = last_character_stats.clone();
                payload.cosmic_windows_debug = cosmic_windows_debug;
                if payload.duty_steady_hand.is_none()
                    && (payload.spec.stellar_steady_hand_charges > 0
                        || payload.tracked_state.steady_hand_charges > 0
                        || payload.spec.material_miracle_charges > 0
                        || payload.tracked_state.material_miracle_charges > 0)
                {
                    let duty_proj = AddonGeometryProjector::new(
                        &snap.addon,
                        &snap.cfg,
                        frame_size,
                        cfg.calibration,
                    )
                    .with_buffer_to_game_scale(buffer_to_game_scale);
                    if let Some(widget_rect) = duty_proj.project_action_contents_window() {
                        let (mode, _conf) = vision::detect_duty_action_layout_mode(
                            &captured.image,
                            widget_rect,
                            DutyActionLayoutMode::Dual,
                        );
                        payload.duty_action_layout_mode = mode;
                    }
                }
                sync_gcd_detector_with_pipeline(&mut pipeline, &mut gcd_detector);
                sync_specialist_detector_with_pipeline(&mut pipeline, &mut specialist_detector);

                if wake.is_stopped() {
                    break;
                }

                // Push updated overlay scene directly from the background worker so overlay
                // updates NEVER block on main-window `eframe::App::update()` or OpenGL SwapBuffers.
                overlay_pusher
                    .borrow_mut()
                    .on_sample(&cfg, Some(snap), &payload);

                // Publish directly to local read-only WS/HTTP API when active.
                if let Some(ref api) = cfg.local_api {
                    let bindings = crate::local_api_bridge::build_bindings_snapshot_with_scale(
                        cfg.job,
                        Some(snap),
                        payload.frame_size,
                        cfg.calibration,
                        buffer_to_game_scale,
                    );
                    api.update_bindings(bindings.clone());
                    let (api_snap, ended) = crate::local_api_bridge::build_state_snapshot(
                        true,
                        payload.observation.window_open && payload.recipe_identified,
                        cfg.job,
                        &cfg.profile,
                        &payload.spec,
                        &payload.tracked_state,
                        payload.solve_output.as_ref(),
                        payload.casting_transition.is_casting_transition,
                        false,
                        payload.finished_session,
                        &bindings,
                    );
                    api.publish_state(api_snap, ended);
                }

                burst_poll = should_burst_poll(synthesis_window_open, &payload.casting_transition);
                if !send_worker_update(&tx, &wake_ctx, RuntimeUpdate::Sampled(Box::new(payload))) {
                    break;
                }
            }
            Err(err) => {
                let _ = send_worker_update(&tx, &wake_ctx, RuntimeUpdate::Error(err));
            }
        }

        let fast_poll_for_wks_board = cfg.experimental_cosmic_mission_mode
            && !synthesis_window_open
            && (wks_board_detected_open || pipeline.is_cosmic_mission_board_tracking_active());
        let poll_ms = compute_worker_poll_interval_ms_with_burst(
            true,
            true,
            synthesis_window_open || fast_poll_for_wks_board,
            burst_poll,
        );
        wake.sleep_interruptible(poll_ms);
    }

    drop(dat_watcher);
    let tr = pipeline.disconnect(unix_timestamp_ms());
    if let Ok(cfg) = shared_cfg.lock() {
        overlay_pusher.borrow_mut().on_disconnected(
            &cfg,
            local_snapshot.as_ref(),
            tr.snapshot.phase,
        );
    }
    if !tr.persist_ops.is_empty() {
        let _ = send_worker_update(
            &tx,
            &wake_ctx,
            RuntimeUpdate::SessionDisconnected(Box::new(tr)),
        );
    }
    capturer.disconnect();
}

fn cosmic_mission_state_tag(state: &craft_session::CosmicMissionState) -> &'static str {
    match state {
        craft_session::CosmicMissionState::Idle => "Idle",
        craft_session::CosmicMissionState::ArmedFromMissionBoard {
            board_open: true, ..
        } => "ArmedFromMissionBoard(open)",
        craft_session::CosmicMissionState::ArmedFromMissionBoard {
            board_open: false, ..
        } => "ArmedFromMissionBoard(closed)",
        craft_session::CosmicMissionState::Active(_) => "Active",
        craft_session::CosmicMissionState::FallbackSingleCraft { .. } => "FallbackSingleCraft",
        craft_session::CosmicMissionState::Completed(_) => "Completed",
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CosmicNotebookResolveOutcome {
    Matched(CosmicNotebookObservation),
    Ambiguous { candidate_missions: usize },
    Unmatched,
}

fn count_distinct_missions(list: &[(u16, u32)]) -> usize {
    let mut ids: Vec<u16> = list.iter().map(|&(m, _)| m).collect();
    ids.sort_unstable();
    ids.dedup();
    ids.len()
}

fn narrow_cosmic_notebook_candidates(
    candidates: &[(u16, u32)],
    nb: &WksRecipeNotebookReading,
    db: &RecipeDatabase,
    active_mission_id: Option<u16>,
) -> Option<(u16, u32)> {
    if candidates.is_empty() {
        return None;
    }
    if candidates.len() == 1 {
        return Some(candidates[0]);
    }
    if count_distinct_missions(candidates) == 1 {
        return Some(candidates[0]);
    }

    // 1. Filter by collectable / HQ held consistency (`is_collectable` / `can_be_hq`)
    //    and physical supply upper bounds (`supply_count` vs `craftable_count` & `material_req_per_craft`).
    let req = nb.material_req_per_craft.unwrap_or(1).max(1);
    let needed_crates = nb.craftable_count.saturating_mul(req);
    let total_owned = if nb.material_self_consistent {
        Some(
            nb.material_owned_nq
                .unwrap_or(0)
                .saturating_add(nb.material_owned_hq.unwrap_or(0)),
        )
    } else {
        None
    };

    let mut filtered: Vec<(u16, u32)> = candidates
        .iter()
        .copied()
        .filter(|&(mid, rid)| {
            let Some(mission) = db.cosmic_mission(mid) else {
                return false;
            };
            let Some(entry) = mission.recipe_entry(rid) else {
                return false;
            };
            // Collectable items cannot be held in the NQ row (`held_nq > 0`).
            if nb.held_nq > 0 && entry.is_collectable {
                return false;
            }
            // Row 2 (`held_hq_or_collectable > 0`) requires either `can_be_hq` or `is_collectable`.
            if nb.held_hq_or_collectable > 0 && !entry.can_be_hq && !entry.is_collectable {
                return false;
            }
            let has_intermediate = mission
                .recipes
                .iter()
                .any(|r| r.role == CosmicRecipeRole::Intermediate);
            let is_chain_final = has_intermediate && entry.role == CosmicRecipeRole::Final;

            if mission.supply_count > 0 && !is_chain_final {
                if nb.craftable_count > 0 && needed_crates > mission.supply_count {
                    return false;
                }
                if let Some(owned) = total_owned
                    && owned > mission.supply_count
                {
                    return false;
                }
                if !has_intermediate && entry.amount_result <= 1 {
                    let total_accounted = nb
                        .craftable_count
                        .saturating_add(nb.held_nq)
                        .saturating_add(nb.held_hq_or_collectable);
                    if total_accounted > mission.supply_count {
                        return false;
                    }
                }
            }
            true
        })
        .collect();

    if filtered.is_empty() {
        return None;
    }
    if count_distinct_missions(&filtered) == 1 {
        return Some(filtered[0]);
    }

    // 2. If we are already tracking an active mission and it survives the physical filters,
    //    bind inter-craft notebook readings to that active mission.
    if let Some(aid) = active_mission_id {
        let active_only: Vec<(u16, u32)> = filtered
            .iter()
            .copied()
            .filter(|&(mid, _)| mid == aid)
            .collect();
        if !active_only.is_empty() {
            return Some(active_only[0]);
        }
    }

    // 3. Fresh-start exact `supply_count` convergence (`held == 0 && craftable_count > 0`):
    //    match `craftable_count == supply_count` or `craftable_count * req == supply_count`.
    if nb.held_nq == 0 && nb.held_hq_or_collectable == 0 && nb.craftable_count > 0 {
        let exact_supply: Vec<(u16, u32)> = filtered
            .iter()
            .copied()
            .filter(|&(mid, rid)| {
                let Some(mission) = db.cosmic_mission(mid) else {
                    return false;
                };
                let Some(entry) = mission.recipe_entry(rid) else {
                    return false;
                };
                let has_intermediate = mission
                    .recipes
                    .iter()
                    .any(|r| r.role == CosmicRecipeRole::Intermediate);
                if has_intermediate && entry.role == CosmicRecipeRole::Final {
                    return false;
                }
                mission.supply_count > 0
                    && (nb.craftable_count == mission.supply_count
                        || nb.material_req_per_craft.is_some_and(|r| {
                            r > 0 && nb.craftable_count.saturating_mul(r) == mission.supply_count
                        }))
            })
            .collect();
        if !exact_supply.is_empty() && count_distinct_missions(&exact_supply) == 1 {
            return Some(exact_supply[0]);
        }
        if !exact_supply.is_empty() {
            filtered = exact_supply;
        }
    }

    // 4. If `max_quality == 0` explicitly (pure progress recipe), prefer non-collectable
    //    candidates with `max_quality == 0`.
    if nb.max_quality == 0 {
        let no_q: Vec<(u16, u32)> = filtered
            .iter()
            .copied()
            .filter(|&(mid, rid)| {
                db.cosmic_mission(mid)
                    .and_then(|m| m.recipe_entry(rid))
                    .is_some_and(|e| !e.is_collectable)
            })
            .collect();
        if !no_q.is_empty() && count_distinct_missions(&no_q) == 1 {
            return Some(no_q[0]);
        }
    }

    None
}

/// Cross-validate a [`WksRecipeNotebookReading`] (`N22` difficulty, `N25` durability, `N30` max_quality)
/// against [`RecipeDatabase`] Cosmic recipes (never relying on `N19/N28` which the post-accept blue
/// splash banner sweeps across!) to produce a structured [`CosmicNotebookObservation`].
#[allow(dead_code)]
pub(crate) fn resolve_cosmic_notebook_observation(
    nb: &WksRecipeNotebookReading,
    job: DoHJob,
    db: &RecipeDatabase,
) -> Option<CosmicNotebookObservation> {
    match resolve_cosmic_notebook_observation_detailed(nb, job, db, None) {
        CosmicNotebookResolveOutcome::Matched(obs) => Some(obs),
        _ => None,
    }
}

pub(crate) fn resolve_cosmic_notebook_observation_detailed(
    nb: &WksRecipeNotebookReading,
    job: DoHJob,
    db: &RecipeDatabase,
    active_mission_id: Option<u16>,
) -> CosmicNotebookResolveOutcome {
    let job_idx = job.job_index();
    let mut job_matches: Vec<(u16, u32)> = Vec::new();
    let mut any_matches: Vec<(u16, u32)> = Vec::new();

    for r in db.recipes() {
        let Some(mission_id) = r.cosmic_mission_id else {
            continue;
        };
        let Some(rl) = db.rlvl(r.recipe_level) else {
            continue;
        };
        let max_p = (rl.max_progress * u32::from(r.progress_factor)) / 100;
        let max_d = ((u32::from(rl.max_durability) * u32::from(r.durability_factor)) / 100) as u16;
        let max_q = (rl.max_quality * u32::from(r.quality_factor)) / 100;
        if max_p == nb.difficulty
            && max_d == nb.durability
            && (nb.max_quality == 0 || max_q == nb.max_quality)
        {
            if r.job_id == job_idx {
                job_matches.push((mission_id, r.id));
            }
            any_matches.push((mission_id, r.id));
        }
    }

    let chosen = if !job_matches.is_empty() {
        if let Some(hit) =
            narrow_cosmic_notebook_candidates(&job_matches, nb, db, active_mission_id)
        {
            hit
        } else {
            return CosmicNotebookResolveOutcome::Ambiguous {
                candidate_missions: count_distinct_missions(&job_matches),
            };
        }
    } else if !any_matches.is_empty() {
        if let Some(hit) =
            narrow_cosmic_notebook_candidates(&any_matches, nb, db, active_mission_id)
        {
            hit
        } else {
            return CosmicNotebookResolveOutcome::Ambiguous {
                candidate_missions: count_distinct_missions(&any_matches),
            };
        }
    } else {
        return CosmicNotebookResolveOutcome::Unmatched;
    };

    CosmicNotebookResolveOutcome::Matched(CosmicNotebookObservation {
        mission_id: chosen.0,
        recipe_id: chosen.1,
        craftable_count: nb.craftable_count,
        held_nq: nb.held_nq,
        held_hq_or_collectable: nb.held_hq_or_collectable,
        material_req_per_craft: nb.material_req_per_craft,
        material_owned_nq: nb.material_owned_nq,
        material_owned_hq: nb.material_owned_hq,
        material_self_consistent: nb.material_self_consistent,
        observed_duty_charges: None,
    })
}

#[cfg(test)]
mod wake_signal_tests {
    use super::*;

    #[test]
    fn worker_wake_signal_wakes_immediately_on_dat_dirty_and_stop() {
        let stop = Arc::new(AtomicBool::new(false));
        let wake = Arc::new(WorkerWakeSignal::new(stop));

        // 1. Waking via dat_dirty interrupts a long 2000ms sleep immediately.
        let wake_bg = Arc::clone(&wake);
        let t0 = Instant::now();
        let handle = thread::spawn(move || {
            wake_bg.sleep_interruptible(2_000);
        });
        thread::sleep(Duration::from_millis(20));
        wake.mark_dat_dirty();
        handle.join().unwrap();
        assert!(
            t0.elapsed() < Duration::from_millis(500),
            "dat_dirty must wake sleep_interruptible immediately, took {:?}",
            t0.elapsed()
        );
        assert!(wake.take_dat_dirty());
        assert!(!wake.take_dat_dirty());

        // 2. Waking via signal_stop interrupts a long 2000ms sleep immediately.
        let wake_bg2 = Arc::clone(&wake);
        let t1 = Instant::now();
        let handle2 = thread::spawn(move || {
            wake_bg2.sleep_interruptible(2_000);
        });
        thread::sleep(Duration::from_millis(20));
        wake.signal_stop();
        handle2.join().unwrap();
        assert!(
            t1.elapsed() < Duration::from_millis(500),
            "signal_stop must wake sleep_interruptible immediately, took {:?}",
            t1.elapsed()
        );
        assert!(wake.is_stopped());
    }
}

#[cfg(test)]
mod specialist_availability_tests {
    use super::*;
    use image::{Rgba, RgbaImage};
    use vision::{ObservedCraftingBuffs, SpecialistHotbarSlot, ValuePair};

    fn fill_slot(img: &mut RgbaImage, rect: PixelRect, rgb: [u8; 3]) {
        let x0 = rect.x as u32;
        let y0 = rect.y as u32;
        let x1 = (rect.x + rect.width) as u32;
        let y1 = (rect.y + rect.height) as u32;
        for y in y0..y1 {
            for x in x0..x1 {
                img.put_pixel(x, y, Rgba([rgb[0], rgb[1], rgb[2], 255]));
            }
        }
    }

    fn dim_50pct(rgb: [u8; 3]) -> [u8; 3] {
        [
            (f32::from(rgb[0]) * 0.50).round() as u8,
            (f32::from(rgb[1]) * 0.50).round() as u8,
            (f32::from(rgb[2]) * 0.50).round() as u8,
        ]
    }

    fn specialist_test_cfg() -> (ExpertRecipeSpec, SharedWorkerConfig) {
        let profile = CrafterProfile {
            level: 100,
            craftsmanship: 5600,
            control: 5500,
            cp: 700,
            manipulation: true,
            heart_and_soul: true,
            quick_innovation: true,
            food: None,
            potion: None,
            splendorous_good_bonus: false,
        };
        let mut spec = damaged_waterway_component_preset(&profile);
        spec.specialist = true;
        let cfg = SharedWorkerConfig {
            job: DoHJob::Wvr,
            profile,
            pinned_spec: Some(spec.clone()),
            speed_preference: SpeedPreferenceMode::Auto,
            collectible_goal_mode: CollectibleGoalMode::MultiTier,
            cosmic_duty_limit_enabled: true,
            cosmic_duty_per_craft_limit: craft_session::COSMIC_DUTY_LIMIT_DEFAULT,
            experimental_cosmic_mission_mode: false,
            cosmic_mission_finish_seq: 0,
            calibration: GeometryCalibration::default(),
            capture_backend_preference: CaptureBackendPreference::Auto,
            snapshot: None,
            snapshot_rev: 0,
            model_rev: 0,
            solver_rev: 1,
            reset_seq: 1,
            local_api: None,
            overlay: None,
        };
        (spec, cfg)
    }

    fn gcd_reading(active: bool) -> HotbarGcdReading {
        HotbarGcdReading {
            gcd_active: active,
            dimmed_slots: if active { 6 } else { 0 },
            eligible_slots: 8,
            dimmed_ratio: if active { 0.75 } else { 0.0 },
            median_v_ratio: if active { 0.51 } else { 1.0 },
            baseline_ready: true,
            elapsed_ms: 0.3,
        }
    }

    fn make_obs(
        spec: &ExpertRecipeSpec,
        step: u16,
        condition: CraftCondition,
        innovation: u8,
    ) -> SynthesisObservation {
        let mut buffs = ObservedCraftingBuffs::confirmed_empty();
        buffs.innovation = innovation;
        buffs.confidence = 0.98;
        SynthesisObservation {
            window_open: true,
            step: Some(step),
            durability: Some(ValuePair::new(
                u32::from(spec.max_durability),
                u32::from(spec.max_durability),
            )),
            progress: Some(ValuePair::new(0, spec.max_progress)),
            quality: Some(ValuePair::new(0, spec.max_quality)),
            cp: Some(ValuePair::new(
                u32::from(spec.max_cp),
                u32::from(spec.max_cp),
            )),
            condition: Some(condition),
            crafter_level: Some(100),
            observed_buffs: Some(buffs),
            confidence: 0.98,
        }
    }

    #[test]
    fn specialist_e2e_co_bright_to_dim_blocks_solver_gcd_freezes_and_recovers_reversibly() {
        let (spec, cfg) = specialist_test_cfg();
        let mut pipeline = LiveCopilotPipeline::new(spec.clone(), 1);

        let rect_co = PixelRect::new(20.0, 20.0, 56.0, 56.0);
        let rect_hs = PixelRect::new(90.0, 20.0, 56.0, 56.0);
        let rect_qi = PixelRect::new(160.0, 20.0, 56.0, 56.0);
        let co_bright = [164u8, 140, 114];
        let hs_bright = [136u8, 110, 85];
        let qi_bright = [174u8, 118, 67];

        let mut det = HotbarSpecialistAvailabilityDetector::new(
            vec![
                SpecialistHotbarSlot {
                    action: ExpertAction::CarefulObservation,
                    bar: 0,
                    slot: 0,
                    rect: rect_co,
                    alpha: 255,
                },
                SpecialistHotbarSlot {
                    action: ExpertAction::HeartAndSoul,
                    bar: 0,
                    slot: 1,
                    rect: rect_hs,
                    alpha: 255,
                },
                SpecialistHotbarSlot {
                    action: ExpertAction::QuickInnovation,
                    bar: 0,
                    slot: 2,
                    rect: rect_qi,
                    alpha: 255,
                },
            ],
            IconAvailabilityConfig::default(),
        );

        let mk_frame = |co_dim: bool, hs_dim: bool, qi_dim: bool| {
            let mut img = RgbaImage::from_pixel(260, 100, Rgba([20, 22, 26, 255]));
            fill_slot(
                &mut img,
                rect_co,
                if co_dim {
                    dim_50pct(co_bright)
                } else {
                    co_bright
                },
            );
            fill_slot(
                &mut img,
                rect_hs,
                if hs_dim {
                    dim_50pct(hs_bright)
                } else {
                    hs_bright
                },
            );
            fill_slot(
                &mut img,
                rect_qi,
                if qi_dim {
                    dim_50pct(qi_bright)
                } else {
                    qi_bright
                },
            );
            img
        };

        let obs_s1 = make_obs(&spec, 1, CraftCondition::Normal, 0);
        let bright_img = mk_frame(false, false, false);
        let co_dim_img = mk_frame(true, false, false);
        let all_dim_img = mk_frame(true, true, true);

        // 0. Opening frame locks initial state (`Unlocked -> Settled`, charges starts at 3).
        let p0 = pipeline
            .ingest_sample_with_duty_specialist_and_step_alternatives(
                "mock",
                "FFXIV",
                obs_s1.clone(),
                &[],
                None,
                Some(gcd_reading(false)),
                None,
                None,
                1.0,
                1.0,
                (260, 100),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                false,
                None,
                &cfg,
                None,
                1_000,
                None,
            )
            .expect("open craft");
        assert_eq!(pipeline.turn_gate(), TurnGatePhase::Settled);
        assert_eq!(p0.tracked_state.buffs.careful_observation_charges, 3);

        // 1. 3 consecutive Bright frames keep `CarefulObservation` at 3 (`亮=3 / 灰=0`) and learn baseline.
        for i in 0..3u64 {
            let reading = det.observe_frame(&bright_img, None, Some(1.0), false);
            let p = pipeline
                .ingest_sample_with_duty_specialist_and_step_alternatives(
                    "mock",
                    "FFXIV",
                    obs_s1.clone(),
                    &[],
                    None,
                    Some(gcd_reading(false)),
                    None,
                    Some(reading),
                    1.0,
                    1.0,
                    (260, 100),
                    None,
                    SynthesisWindowRois::default(),
                    Some(true),
                    false,
                    None,
                    &cfg,
                    None,
                    1_200 + i * 220,
                    None,
                )
                .expect("bright frame");
            assert_eq!(p.tracked_state.buffs.careful_observation_charges, 3);
        }

        // 2. Global 2s-3s GCD dimming (`Casting` + `PostGcdSettle`) MUST freeze & clear streaks!
        // Feed 2 Settled dim frames first (not yet committed), then enter GCD dimming for 3 frames.
        for i in 0..2u64 {
            let reading = det.observe_frame(&co_dim_img, None, Some(1.0), false);
            let p = pipeline
                .ingest_sample_with_duty_specialist_and_step_alternatives(
                    "mock",
                    "FFXIV",
                    obs_s1.clone(),
                    &[],
                    None,
                    Some(gcd_reading(false)),
                    None,
                    Some(reading),
                    1.0,
                    1.0,
                    (260, 100),
                    None,
                    SynthesisWindowRois::default(),
                    Some(true),
                    false,
                    None,
                    &cfg,
                    None,
                    2_000 + i * 220,
                    None,
                )
                .expect("pre-gcd dim");
            assert_eq!(p.tracked_state.buffs.careful_observation_charges, 3);
        }
        // Enter Casting (gcd_active = true) for 3 frames with ALL icons dimmed 0.50x
        for i in 0..3u64 {
            let reading = det.observe_frame(&all_dim_img, None, Some(1.0), false);
            let p = pipeline
                .ingest_sample_with_duty_specialist_and_step_alternatives(
                    "mock",
                    "FFXIV",
                    obs_s1.clone(),
                    &[],
                    None,
                    Some(gcd_reading(true)),
                    None,
                    Some(reading),
                    1.0,
                    1.0,
                    (260, 100),
                    None,
                    SynthesisWindowRois::default(),
                    Some(true),
                    false,
                    None,
                    &cfg,
                    None,
                    2_600 + i * 220,
                    None,
                )
                .expect("casting frame");
            assert_eq!(p.tracked_state.buffs.careful_observation_charges, 3);
            assert!(p.tracked_state.buffs.heart_and_soul_available);
            assert!(p.tracked_state.buffs.quick_innovation_available);
        }
        // Recover from Casting -> PostGcdSettle: within the 500ms wait cap, 2 dimmed frames
        // still cannot commit (< 3), and after >= 500ms with bright hotbar & no panel change
        // PostGcdSettle returns cleanly to Settled with full charges preserved!
        for i in 0..2u64 {
            let reading = det.observe_frame(&all_dim_img, None, Some(1.0), false);
            let p = pipeline
                .ingest_sample_with_duty_specialist_and_step_alternatives(
                    "mock",
                    "FFXIV",
                    obs_s1.clone(),
                    &[],
                    None,
                    Some(gcd_reading(false)),
                    None,
                    Some(reading),
                    1.0,
                    1.0,
                    (260, 100),
                    None,
                    SynthesisWindowRois::default(),
                    Some(true),
                    false,
                    None,
                    &cfg,
                    None,
                    3_400 + i * 220,
                    None,
                )
                .expect("post-gcd settle");
            assert_eq!(pipeline.turn_gate(), TurnGatePhase::PostGcdSettle);
            assert_eq!(p.tracked_state.buffs.careful_observation_charges, 3);
            assert!(p.tracked_state.buffs.heart_and_soul_available);
            assert!(p.tracked_state.buffs.quick_innovation_available);
        }
        let bright_recover = det.observe_frame(&bright_img, None, Some(1.0), false);
        let p_settled = pipeline
            .ingest_sample_with_duty_specialist_and_step_alternatives(
                "mock",
                "FFXIV",
                obs_s1.clone(),
                &[],
                None,
                Some(gcd_reading(false)),
                None,
                Some(bright_recover),
                1.0,
                1.0,
                (260, 100),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                false,
                None,
                &cfg,
                None,
                3_960,
                None,
            )
            .expect("post-gcd settle timeout to Settled");
        assert_eq!(pipeline.turn_gate(), TurnGatePhase::Settled);
        assert_eq!(p_settled.tracked_state.buffs.careful_observation_charges, 3);

        // 3. Now back in Settled: because GCD cleared prior streaks, 1st & 2nd dim frames keep
        //    charges == 3; 3rd consecutive dim frame zeroes charges & immediately re-solves!
        for i in 0..3u64 {
            let reading = det.observe_frame(&co_dim_img, None, Some(1.0), false);
            let p = pipeline
                .ingest_sample_with_duty_specialist_and_step_alternatives(
                    "mock",
                    "FFXIV",
                    obs_s1.clone(),
                    &[],
                    None,
                    Some(gcd_reading(false)),
                    None,
                    Some(reading),
                    1.0,
                    1.0,
                    (260, 100),
                    None,
                    SynthesisWindowRois::default(),
                    Some(true),
                    false,
                    None,
                    &cfg,
                    None,
                    4_000 + i * 220,
                    None,
                )
                .expect("settled co dim");
            if i < 2 {
                assert_eq!(
                    p.tracked_state.buffs.careful_observation_charges,
                    3,
                    "frame {} must stay debounced",
                    i + 1
                );
            } else {
                assert_eq!(p.tracked_state.buffs.careful_observation_charges, 0);
                // Because CO was previously seen Bright in this session, step==1 0-delineation
                // linkage must NOT disable HeartAndSoul or QuickInnovation.
                assert!(p.tracked_state.buffs.heart_and_soul_available);
                assert!(p.tracked_state.buffs.quick_innovation_available);
                let solve = p
                    .solve_output
                    .expect("must immediately re-solve when CarefulObservation drops to 0");
                assert!(
                    !solve.recommendations.is_empty(),
                    "solver must immediately provide another legal recommendation"
                );
                assert!(
                    solve
                        .recommendations
                        .iter()
                        .all(|r| r.action != ExpertAction::CarefulObservation),
                    "solver must NOT recommend CarefulObservation once charges == 0"
                );
            }
        }

        // 4. Reversible self-heal: occlusion/dim clears -> 3 consecutive Bright frames restore 0 -> 3!
        for i in 0..3u64 {
            let reading = det.observe_frame(&bright_img, None, Some(1.0), false);
            let p = pipeline
                .ingest_sample_with_duty_specialist_and_step_alternatives(
                    "mock",
                    "FFXIV",
                    obs_s1.clone(),
                    &[],
                    None,
                    Some(gcd_reading(false)),
                    None,
                    Some(reading),
                    1.0,
                    1.0,
                    (260, 100),
                    None,
                    SynthesisWindowRois::default(),
                    Some(true),
                    false,
                    None,
                    &cfg,
                    None,
                    5_000 + i * 220,
                    None,
                )
                .expect("bright recovery");
            if i < 2 {
                assert_eq!(p.tracked_state.buffs.careful_observation_charges, 0);
            } else {
                assert_eq!(
                    p.tracked_state.buffs.careful_observation_charges, 3,
                    "3 consecutive Bright frames must self-heal CarefulObservation back to 3"
                );
            }
        }
    }

    #[test]
    fn specialist_e2e_quick_innovation_gated_by_innovation_and_hs_dim_disables() {
        let (spec, cfg) = specialist_test_cfg();
        let mut pipeline = LiveCopilotPipeline::new(spec.clone(), 1);

        let rect_hs = PixelRect::new(20.0, 20.0, 56.0, 56.0);
        let rect_qi = PixelRect::new(90.0, 20.0, 56.0, 56.0);
        let hs_bright = [136u8, 110, 85];
        let qi_bright = [174u8, 118, 67];

        let mut det = HotbarSpecialistAvailabilityDetector::new(
            vec![
                SpecialistHotbarSlot {
                    action: ExpertAction::HeartAndSoul,
                    bar: 0,
                    slot: 1,
                    rect: rect_hs,
                    alpha: 255,
                },
                SpecialistHotbarSlot {
                    action: ExpertAction::QuickInnovation,
                    bar: 0,
                    slot: 2,
                    rect: rect_qi,
                    alpha: 255,
                },
            ],
            IconAvailabilityConfig::default(),
        );

        let mut dim_both = RgbaImage::from_pixel(200, 100, Rgba([20, 22, 26, 255]));
        fill_slot(&mut dim_both, rect_hs, dim_50pct(hs_bright));
        fill_slot(&mut dim_both, rect_qi, dim_50pct(qi_bright));

        // Step 1 open
        let obs_s1 = make_obs(&spec, 1, CraftCondition::Normal, 0);
        let _ = pipeline
            .ingest_sample_with_duty_specialist_and_step_alternatives(
                "mock",
                "FFXIV",
                obs_s1,
                &[],
                None,
                Some(gcd_reading(false)),
                None,
                None,
                1.0,
                1.0,
                (200, 100),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                false,
                None,
                &cfg,
                None,
                1_000,
                None,
            )
            .expect("open");

        // Advance to Step 2 with regular 18 CP Innovation active (`innovation = 4`, CP 700 -> 682)
        let mut obs_s2_inno = make_obs(&spec, 2, CraftCondition::Normal, 4);
        obs_s2_inno.cp = Some(ValuePair::new(682, 700));
        // 2 frames to advance step in Settled without GCD
        for i in 0..2u64 {
            let _ = pipeline
                .ingest_sample_with_duty_specialist_and_step_alternatives(
                    "mock",
                    "FFXIV",
                    obs_s2_inno.clone(),
                    &[],
                    None,
                    Some(gcd_reading(false)),
                    None,
                    None,
                    1.0,
                    1.0,
                    (200, 100),
                    None,
                    SynthesisWindowRois::default(),
                    Some(true),
                    false,
                    None,
                    &cfg,
                    None,
                    1_300 + i * 220,
                    None,
                )
                .expect("advance to step 2 with innovation");
        }

        // Feed 4 Settled frames where BOTH HeartAndSoul & QuickInnovation icons are 0.50x dimmed
        // while `innovation == 4`:
        // - HeartAndSoul MUST be disabled on frame 3;
        // - QuickInnovation MUST remain `true` (gated while `innovation > 0`)!
        for i in 0..4u64 {
            let reading = det.observe_frame(&dim_both, None, Some(1.0), false);
            let p = pipeline
                .ingest_sample_with_duty_specialist_and_step_alternatives(
                    "mock",
                    "FFXIV",
                    obs_s2_inno.clone(),
                    &[],
                    None,
                    Some(gcd_reading(false)),
                    None,
                    Some(reading),
                    1.0,
                    1.0,
                    (200, 100),
                    None,
                    SynthesisWindowRois::default(),
                    Some(true),
                    false,
                    None,
                    &cfg,
                    None,
                    2_000 + i * 220,
                    None,
                )
                .expect("dim during innovation");
            assert_eq!(p.tracked_state.buffs.innovation, 4);
            assert!(
                p.tracked_state.buffs.quick_innovation_available,
                "QuickInnovation must NOT be falsely disabled while regular Innovation > 0"
            );
            if i < 2 {
                assert!(p.tracked_state.buffs.heart_and_soul_available);
            } else {
                assert!(
                    !p.tracked_state.buffs.heart_and_soul_available,
                    "HeartAndSoul must be disabled after 3 consecutive dimmed Settled frames"
                );
                let solve = p.solve_output.expect("re-solved after HS disabled");
                assert!(
                    solve
                        .recommendations
                        .iter()
                        .all(|r| r.action != ExpertAction::HeartAndSoul),
                    "solver must not recommend HeartAndSoul once disabled"
                );
            }
        }

        // Once Innovation expires (`innovation == 0`), QuickInnovation dimming disables after 3 frames.
        let mut obs_s6_no_inno = make_obs(&spec, 6, CraftCondition::Normal, 0);
        obs_s6_no_inno.cp = Some(ValuePair::new(664, 700));
        for i in 0..2u64 {
            let _ = pipeline
                .ingest_sample_with_duty_specialist_and_step_alternatives(
                    "mock",
                    "FFXIV",
                    obs_s6_no_inno.clone(),
                    &[],
                    None,
                    Some(gcd_reading(false)),
                    None,
                    None,
                    1.0,
                    1.0,
                    (200, 100),
                    None,
                    SynthesisWindowRois::default(),
                    Some(true),
                    false,
                    None,
                    &cfg,
                    None,
                    3_200 + i * 220,
                    None,
                )
                .expect("advance past innovation");
        }
        for i in 0..3u64 {
            let reading = det.observe_frame(&dim_both, None, Some(1.0), false);
            let p = pipeline
                .ingest_sample_with_duty_specialist_and_step_alternatives(
                    "mock",
                    "FFXIV",
                    obs_s6_no_inno.clone(),
                    &[],
                    None,
                    Some(gcd_reading(false)),
                    None,
                    Some(reading),
                    1.0,
                    1.0,
                    (200, 100),
                    None,
                    SynthesisWindowRois::default(),
                    Some(true),
                    false,
                    None,
                    &cfg,
                    None,
                    4_000 + i * 220,
                    None,
                )
                .expect("qi dim after innovation expired");
            if i < 2 {
                assert!(p.tracked_state.buffs.quick_innovation_available);
            } else {
                assert!(!p.tracked_state.buffs.quick_innovation_available);
                let solve = p.solve_output.expect("re-solved after QI disabled");
                assert!(
                    solve
                        .recommendations
                        .iter()
                        .all(|r| r.action != ExpertAction::QuickInnovation),
                    "solver must not recommend QuickInnovation once disabled"
                );
            }
        }
    }

    #[test]
    fn specialist_e2e_step1_zero_delineation_cold_start_and_craft_reset_cleanup() {
        let (spec, cfg) = specialist_test_cfg();
        let mut pipeline = LiveCopilotPipeline::new(spec.clone(), 1);

        // Only CarefulObservation is placed on a visible hotbar; HeartAndSoul & QuickInnovation
        // are absent (returning Unknown).
        let rect_co = PixelRect::new(20.0, 20.0, 56.0, 56.0);
        let co_bright = [164u8, 140, 114];
        let mut det = Some(HotbarSpecialistAvailabilityDetector::new(
            vec![SpecialistHotbarSlot {
                action: ExpertAction::CarefulObservation,
                bar: 0,
                slot: 0,
                rect: rect_co,
                alpha: 255,
            }],
            IconAvailabilityConfig::default(),
        ));

        let mut co_dim_img = RgbaImage::from_pixel(120, 100, Rgba([20, 22, 26, 255]));
        fill_slot(&mut co_dim_img, rect_co, dim_50pct(co_bright));
        let mut co_bright_img = RgbaImage::from_pixel(120, 100, Rgba([20, 22, 26, 255]));
        fill_slot(&mut co_bright_img, rect_co, co_bright);

        let obs_s1 = make_obs(&spec, 1, CraftCondition::Normal, 0);
        let _ = pipeline
            .ingest_sample_with_duty_specialist_and_step_alternatives(
                "mock",
                "FFXIV",
                obs_s1.clone(),
                &[],
                None,
                Some(gcd_reading(false)),
                None,
                None,
                1.0,
                1.0,
                (120, 100),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                false,
                None,
                &cfg,
                None,
                1_000,
                None,
            )
            .expect("open craft 1");

        // 3 consecutive cold-start Disabled frames at step == 1 disable CO AND cascade to
        // Unknown HeartAndSoul / QuickInnovation!
        for i in 0..3u64 {
            let reading = det
                .as_mut()
                .unwrap()
                .observe_frame(&co_dim_img, None, Some(1.0), false);
            let p = pipeline
                .ingest_sample_with_duty_specialist_and_step_alternatives(
                    "mock",
                    "FFXIV",
                    obs_s1.clone(),
                    &[],
                    None,
                    Some(gcd_reading(false)),
                    None,
                    Some(reading),
                    1.0,
                    1.0,
                    (120, 100),
                    None,
                    SynthesisWindowRois::default(),
                    Some(true),
                    false,
                    None,
                    &cfg,
                    None,
                    1_200 + i * 220,
                    None,
                )
                .expect("zero delineation frame");
            if i < 2 {
                assert_eq!(p.tracked_state.buffs.careful_observation_charges, 3);
                assert!(p.tracked_state.buffs.heart_and_soul_available);
                assert!(p.tracked_state.buffs.quick_innovation_available);
            } else {
                assert_eq!(p.tracked_state.buffs.careful_observation_charges, 0);
                assert!(
                    !p.tracked_state.buffs.heart_and_soul_available,
                    "step==1 cold-start CO Disabled must cascade to Unknown HeartAndSoul"
                );
                assert!(
                    !p.tracked_state.buffs.quick_innovation_available,
                    "step==1 cold-start CO Disabled must cascade to Unknown QuickInnovation"
                );
                assert!(
                    p.tracked_state.buffs.trained_perfection_available,
                    "step==1 zero-delineation specialist cascade must NEVER disable TrainedPerfection"
                );
                let solve = p.solve_output.expect("re-solved after 0-delineation lock");
                assert!(solve.recommendations.iter().all(|r| !matches!(
                    r.action,
                    ExpertAction::CarefulObservation
                        | ExpertAction::HeartAndSoul
                        | ExpertAction::QuickInnovation
                )));
            }
        }

        // Start Craft #2 via reset_seq bump: baselines & session flags must reset cleanly so
        // Craft #2 restores bright specialist availability with zero leakage from Craft #1!
        let _ = det
            .as_mut()
            .unwrap()
            .observe_frame(&co_bright_img, None, Some(1.0), false);
        assert!(
            det.as_ref()
                .unwrap()
                .learned_baselines()
                .iter()
                .any(|(_, _, _, b)| b.is_some()),
            "precondition: detector learned a baseline in Craft #1"
        );
        let mut cfg_c2 = cfg.clone();
        cfg_c2.reset_seq = 2;
        let p_c2 = pipeline
            .ingest_sample_with_duty_specialist_and_step_alternatives(
                "mock",
                "FFXIV",
                obs_s1.clone(),
                &[],
                None,
                Some(gcd_reading(false)),
                None,
                None,
                1.0,
                1.0,
                (120, 100),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                false,
                None,
                &cfg_c2,
                None,
                3_000,
                None,
            )
            .expect("open craft 2");
        sync_specialist_detector_with_pipeline(&mut pipeline, &mut det);
        assert!(
            det.as_ref()
                .unwrap()
                .learned_baselines()
                .iter()
                .all(|(_, _, _, b)| b.is_none()),
            "resetting craft must clear HotbarSpecialistAvailabilityDetector baselines"
        );
        assert_eq!(p_c2.tracked_state.buffs.careful_observation_charges, 3);
        assert!(p_c2.tracked_state.buffs.heart_and_soul_available);
        assert!(p_c2.tracked_state.buffs.quick_innovation_available);
        assert!(p_c2.tracked_state.buffs.trained_perfection_available);
    }

    #[test]
    fn trained_perfection_non_specialist_lv100_3frame_settled_debounce_sync_and_active_guard() {
        let (mut spec, mut cfg) = specialist_test_cfg();
        spec.specialist = false;
        spec.job_level = 100;
        cfg.profile.set_specialist(false);
        cfg.profile.level = 100;
        cfg.pinned_spec = Some(spec.clone());

        let mut pipeline = LiveCopilotPipeline::new(spec.clone(), 1);
        assert!(!pipeline.is_specialist_enabled());
        assert!(pipeline.is_hotbar_availability_enabled());

        let rect_tp = PixelRect::new(20.0, 20.0, 56.0, 56.0);
        let tp_bright = [190u8, 134, 79];
        let mut det = HotbarSpecialistAvailabilityDetector::new(
            vec![SpecialistHotbarSlot {
                action: ExpertAction::TrainedPerfection,
                bar: 0,
                slot: 4,
                rect: rect_tp,
                alpha: 255,
            }],
            IconAvailabilityConfig::default(),
        );

        let mut bright_img = RgbaImage::from_pixel(120, 100, Rgba([20, 22, 26, 255]));
        fill_slot(&mut bright_img, rect_tp, tp_bright);
        let mut dim_img = RgbaImage::from_pixel(120, 100, Rgba([20, 22, 26, 255]));
        fill_slot(&mut dim_img, rect_tp, dim_50pct(tp_bright));

        // 0. Open craft at step 1 -> Settled with trained_perfection_available == true
        let obs_s1 = make_obs(&spec, 1, CraftCondition::Normal, 0);
        let p0 = pipeline
            .ingest_sample_with_duty_specialist_and_step_alternatives(
                "mock",
                "FFXIV",
                obs_s1.clone(),
                &[],
                None,
                Some(gcd_reading(false)),
                None,
                None,
                1.0,
                1.0,
                (120, 100),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                false,
                None,
                &cfg,
                None,
                1_000,
                None,
            )
            .expect("open non-specialist lv100 craft");
        assert_eq!(pipeline.turn_gate(), TurnGatePhase::Settled);
        assert!(p0.tracked_state.buffs.trained_perfection_available);
        assert_eq!(p0.tracked_state.buffs.careful_observation_charges, 0);
        assert!(!p0.tracked_state.buffs.heart_and_soul_available);
        assert!(!p0.tracked_state.buffs.quick_innovation_available);

        // 1. 2 dimmed frames followed by a GCD casting cycle must NOT commit (streak cleared on GCD)
        for i in 0..2u64 {
            let reading = det.observe_frame(&dim_img, None, Some(1.0), false);
            let p = pipeline
                .ingest_sample_with_duty_specialist_and_step_alternatives(
                    "mock",
                    "FFXIV",
                    obs_s1.clone(),
                    &[],
                    None,
                    Some(gcd_reading(false)),
                    None,
                    Some(reading),
                    1.0,
                    1.0,
                    (120, 100),
                    None,
                    SynthesisWindowRois::default(),
                    Some(true),
                    false,
                    None,
                    &cfg,
                    None,
                    1_200 + i * 220,
                    None,
                )
                .expect("pre-gcd tp dim");
            assert!(p.tracked_state.buffs.trained_perfection_available);
        }
        // Enter Casting (gcd_active = true), then recover through PostGcdSettle -> Settled
        let r_gcd = det.observe_frame(&dim_img, None, Some(1.0), false);
        let p_cast = pipeline
            .ingest_sample_with_duty_specialist_and_step_alternatives(
                "mock",
                "FFXIV",
                obs_s1.clone(),
                &[],
                None,
                Some(gcd_reading(true)),
                None,
                Some(r_gcd),
                1.0,
                1.0,
                (120, 100),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                false,
                None,
                &cfg,
                None,
                1_700,
                None,
            )
            .expect("casting");
        assert!(p_cast.tracked_state.buffs.trained_perfection_available);
        for i in 0..2u64 {
            let reading = det.observe_frame(&dim_img, None, Some(1.0), false);
            let p = pipeline
                .ingest_sample_with_duty_specialist_and_step_alternatives(
                    "mock",
                    "FFXIV",
                    obs_s1.clone(),
                    &[],
                    None,
                    Some(gcd_reading(false)),
                    None,
                    Some(reading),
                    1.0,
                    1.0,
                    (120, 100),
                    None,
                    SynthesisWindowRois::default(),
                    Some(true),
                    false,
                    None,
                    &cfg,
                    None,
                    2_000 + i * 220,
                    None,
                )
                .expect("post-gcd settle");
            assert_eq!(pipeline.turn_gate(), TurnGatePhase::PostGcdSettle);
            assert!(p.tracked_state.buffs.trained_perfection_available);
        }
        let r_bright_recover = det.observe_frame(&bright_img, None, Some(1.0), false);
        let p_tp_settled = pipeline
            .ingest_sample_with_duty_specialist_and_step_alternatives(
                "mock",
                "FFXIV",
                obs_s1.clone(),
                &[],
                None,
                Some(gcd_reading(false)),
                None,
                Some(r_bright_recover),
                1.0,
                1.0,
                (120, 100),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                false,
                None,
                &cfg,
                None,
                2_560,
                None,
            )
            .expect("post-gcd settle timeout");
        assert_eq!(pipeline.turn_gate(), TurnGatePhase::Settled);
        assert!(
            p_tp_settled
                .tracked_state
                .buffs
                .trained_perfection_available
        );

        // 2. 3 consecutive Settled Disabled frames disable TrainedPerfection on frame 3 & re-solve
        for i in 0..3u64 {
            let reading = det.observe_frame(&dim_img, None, Some(1.0), false);
            let p = pipeline
                .ingest_sample_with_duty_specialist_and_step_alternatives(
                    "mock",
                    "FFXIV",
                    obs_s1.clone(),
                    &[],
                    None,
                    Some(gcd_reading(false)),
                    None,
                    Some(reading),
                    1.0,
                    1.0,
                    (120, 100),
                    None,
                    SynthesisWindowRois::default(),
                    Some(true),
                    false,
                    None,
                    &cfg,
                    None,
                    2_800 + i * 220,
                    None,
                )
                .expect("settled tp dim");
            if i < 2 {
                assert!(p.tracked_state.buffs.trained_perfection_available);
            } else {
                assert!(!p.tracked_state.buffs.trained_perfection_available);
                let solve = p
                    .solve_output
                    .expect("must immediately re-solve when TrainedPerfection is disabled");
                assert!(
                    solve
                        .recommendations
                        .iter()
                        .all(|r| r.action != ExpertAction::TrainedPerfection),
                    "solver must not recommend TrainedPerfection once disabled"
                );
            }
        }

        // 3. Reversible self-heal: 3 consecutive Settled Bright frames restore true when !active
        for i in 0..3u64 {
            let reading = det.observe_frame(&bright_img, None, Some(1.0), false);
            let p = pipeline
                .ingest_sample_with_duty_specialist_and_step_alternatives(
                    "mock",
                    "FFXIV",
                    obs_s1.clone(),
                    &[],
                    None,
                    Some(gcd_reading(false)),
                    None,
                    Some(reading),
                    1.0,
                    1.0,
                    (120, 100),
                    None,
                    SynthesisWindowRois::default(),
                    Some(true),
                    false,
                    None,
                    &cfg,
                    None,
                    3_400 + i * 220,
                    None,
                )
                .expect("settled tp bright self-heal");
            if i < 2 {
                assert!(!p.tracked_state.buffs.trained_perfection_available);
            } else {
                assert!(p.tracked_state.buffs.trained_perfection_available);
            }
        }

        // 4. Active-buff guard: once TrainedPerfection is active on the buff bar, even 3+ Bright
        //    hotbar readings MUST NOT re-enable trained_perfection_available.
        let mut obs_s2_tp_active = make_obs(&spec, 2, CraftCondition::Normal, 0);
        if let Some(ref mut ob) = obs_s2_tp_active.observed_buffs {
            ob.trained_perfection_active = true;
        }
        // Advance to step 2 (2 frames in Settled)
        for i in 0..2u64 {
            let _ = pipeline
                .ingest_sample_with_duty_specialist_and_step_alternatives(
                    "mock",
                    "FFXIV",
                    obs_s2_tp_active.clone(),
                    &[],
                    None,
                    Some(gcd_reading(false)),
                    None,
                    None,
                    1.0,
                    1.0,
                    (120, 100),
                    None,
                    SynthesisWindowRois::default(),
                    Some(false),
                    false,
                    None,
                    &cfg,
                    None,
                    4_200 + i * 220,
                    None,
                )
                .expect("advance to step 2 with tp active");
        }
        for i in 0..4u64 {
            let reading = det.observe_frame(&bright_img, None, Some(1.0), false);
            let p = pipeline
                .ingest_sample_with_duty_specialist_and_step_alternatives(
                    "mock",
                    "FFXIV",
                    obs_s2_tp_active.clone(),
                    &[],
                    None,
                    Some(gcd_reading(false)),
                    None,
                    Some(reading),
                    1.0,
                    1.0,
                    (120, 100),
                    None,
                    SynthesisWindowRois::default(),
                    Some(false),
                    false,
                    None,
                    &cfg,
                    None,
                    4_800 + i * 220,
                    None,
                )
                .expect("bright while tp active");
            assert!(p.tracked_state.buffs.trained_perfection_active);
            assert!(
                !p.tracked_state.buffs.trained_perfection_available,
                "Bright readings must NEVER re-enable TrainedPerfection while active buff is up"
            );
        }

        // 5. Non-specialist Lv.99 has hotbar availability polling disabled
        let mut lv99_spec = spec;
        lv99_spec.job_level = 99;
        let lv99_pipeline = LiveCopilotPipeline::new(lv99_spec, 1);
        assert!(!lv99_pipeline.is_hotbar_availability_enabled());
    }

    #[test]
    fn occlusion_over_10s_resume_preserves_tp_flags_and_baselines_and_rejects_single_frame_glitch()
    {
        let (spec, cfg) = specialist_test_cfg();
        let mut pipeline = LiveCopilotPipeline::new(spec.clone(), 1);

        let rect_tp = PixelRect::new(20.0, 20.0, 56.0, 56.0);
        let rect_co = PixelRect::new(90.0, 20.0, 56.0, 56.0);
        let tp_bright = [190u8, 134, 79];
        let co_bright = [164u8, 140, 114];
        let mut det = Some(HotbarSpecialistAvailabilityDetector::new(
            vec![
                SpecialistHotbarSlot {
                    action: ExpertAction::TrainedPerfection,
                    bar: 0,
                    slot: 4,
                    rect: rect_tp,
                    alpha: 255,
                },
                SpecialistHotbarSlot {
                    action: ExpertAction::CarefulObservation,
                    bar: 0,
                    slot: 0,
                    rect: rect_co,
                    alpha: 255,
                },
            ],
            IconAvailabilityConfig::default(),
        ));
        let mut bright_img = RgbaImage::from_pixel(200, 100, Rgba([20, 22, 26, 255]));
        fill_slot(&mut bright_img, rect_tp, tp_bright);
        fill_slot(&mut bright_img, rect_co, co_bright);

        let ingest = |pl: &mut LiveCopilotPipeline,
                      obs: SynthesisObservation,
                      sp_read: Option<HotbarSpecialistReading>,
                      ts_ms: u64,
                      c: &SharedWorkerConfig| {
            pl.ingest_sample_with_duty_specialist_and_step_alternatives(
                "mock",
                "FFXIV",
                obs,
                &[],
                None,
                Some(gcd_reading(false)),
                None,
                sp_read,
                1.0,
                1.0,
                (200, 100),
                None,
                SynthesisWindowRois::default(),
                None,
                false,
                None,
                c,
                None,
                ts_ms,
                None,
            )
            .expect("ingest")
        };

        // 1. Open step #1, learn bright hotbar baselines, cast TrainedPerfection at step #2, advance to #19.
        let obs_s1 = make_obs(&spec, 1, CraftCondition::Normal, 0);
        let _ = ingest(&mut pipeline, obs_s1.clone(), None, 1_000, &cfg);
        let sp_r = det
            .as_mut()
            .unwrap()
            .observe_frame(&bright_img, None, Some(1.0), false);
        let _ = ingest(&mut pipeline, obs_s1.clone(), Some(sp_r), 1_220, &cfg);
        assert!(
            det.as_ref()
                .unwrap()
                .learned_baselines()
                .iter()
                .all(|(_, _, _, b)| b.is_some()),
            "precondition: hotbar bright baselines learned"
        );

        let mut obs_s2_tp = make_obs(&spec, 2, CraftCondition::Normal, 0);
        obs_s2_tp
            .observed_buffs
            .as_mut()
            .unwrap()
            .trained_perfection_active = true;
        for dt in [1_500u64, 1_720] {
            let _ = ingest(&mut pipeline, obs_s2_tp.clone(), None, dt, &cfg);
        }
        let mut obs_s19 = make_obs(&spec, 19, CraftCondition::Normal, 0);
        obs_s19.durability = Some(ValuePair::new(30, u32::from(spec.max_durability)));
        obs_s19.progress = Some(ValuePair::new(8000, spec.max_progress));
        obs_s19.quality = Some(ValuePair::new(15000, spec.max_quality));
        obs_s19.cp = Some(ValuePair::new(310, u32::from(spec.max_cp)));
        let mut sid = String::new();
        for dt in [2_000u64, 2_220] {
            let p = ingest(&mut pipeline, obs_s19.clone(), None, dt, &cfg);
            if let Some(id) = p.session_snapshot.session_id {
                sid = id;
            }
            if dt == 2_220 {
                assert_eq!(p.session_snapshot.phase, SessionPhase::Crafting);
                assert!(p.session_snapshot.has_started);
                assert!(!p.tracked_state.buffs.trained_perfection_available);
            }
        }
        assert!(!sid.is_empty());

        // 2. Occlude synthesis window for 60 seconds (well beyond old 10s timeout!):
        //    MUST stay Suspended indefinitely with zero Aborted Finalize and preserved baselines!
        let closed_obs = SynthesisObservation {
            window_open: false,
            ..Default::default()
        };
        for ts in [5_000u64, 15_000, 35_000, 65_000] {
            let p = ingest(&mut pipeline, closed_obs.clone(), None, ts, &cfg);
            sync_specialist_detector_with_pipeline(&mut pipeline, &mut det);
            assert_eq!(p.session_snapshot.phase, SessionPhase::Suspended);
            assert_eq!(p.session_snapshot.session_id.as_deref(), Some(sid.as_str()));
            assert!(p.persist_ops.is_empty());
            assert!(p.finished_session.is_none());
            assert!(
                !p.tracked_state.buffs.trained_perfection_available,
                "occlusion must never reset trained_perfection_available at ts={ts}"
            );
            assert!(
                det.as_ref()
                    .unwrap()
                    .learned_baselines()
                    .iter()
                    .all(|(_, _, _, b)| b.is_some()),
                "occlusion must never wipe learned hotbar bright baselines at ts={ts}"
            );
        }

        // 3. Single-frame OCR glitches on reopen (step drop to 9, progress drop to 800, 1-frame #1 opener)
        //    MUST be ignored without resetting tracker or aborting the suspended craft!
        let mut glitch_step = obs_s19.clone();
        glitch_step.step = Some(9);
        let pg1 = ingest(&mut pipeline, glitch_step, None, 66_000, &cfg);
        assert_eq!(pg1.session_snapshot.phase, SessionPhase::Suspended);
        assert!(!pg1.observation.window_open);
        assert!(pg1.persist_ops.is_empty());
        assert!(!pg1.tracked_state.buffs.trained_perfection_available);

        let mut glitch_prog = obs_s19.clone();
        glitch_prog.progress = Some(ValuePair::new(800, spec.max_progress));
        let pg2 = ingest(&mut pipeline, glitch_prog, None, 66_220, &cfg);
        assert_eq!(pg2.session_snapshot.phase, SessionPhase::Suspended);
        assert!(!pg2.observation.window_open);
        assert!(pg2.persist_ops.is_empty());
        assert!(!pg2.tracked_state.buffs.trained_perfection_available);

        let pg3 = ingest(&mut pipeline, obs_s1, None, 66_440, &cfg);
        assert_eq!(pg3.session_snapshot.phase, SessionPhase::Suspended);
        assert!(!pg3.observation.window_open);
        assert!(pg3.persist_ops.is_empty());
        assert!(!pg3.tracked_state.buffs.trained_perfection_available);

        // 4. Reopen same craft at #19 -> resumes Suspended -> Crafting seamlessly with exact same session_id,
        //    trained_perfection_available == false, and intact hotbar bright baselines!
        let p_resume = ingest(&mut pipeline, obs_s19, None, 66_660, &cfg);
        sync_specialist_detector_with_pipeline(&mut pipeline, &mut det);
        assert_eq!(p_resume.session_snapshot.phase, SessionPhase::Crafting);
        assert!(p_resume.session_snapshot.has_started);
        assert_eq!(
            p_resume.session_snapshot.session_id.as_deref(),
            Some(sid.as_str())
        );
        assert!(p_resume.persist_ops.is_empty());
        assert!(p_resume.observation.window_open);
        assert_eq!(p_resume.tracked_state.step, 19);
        assert!(!p_resume.tracked_state.buffs.trained_perfection_available);
        assert!(
            det.as_ref()
                .unwrap()
                .learned_baselines()
                .iter()
                .all(|(_, _, _, b)| b.is_some()),
            "same-craft resume must preserve learned hotbar bright baselines"
        );
    }

    #[test]
    fn multiframe_confirmed_new_craft_and_external_lifecycle_events_abort_suspended_cleanly() {
        let (spec, mut cfg) = specialist_test_cfg();
        cfg.pinned_spec = None; // Allow live auto-identification on recipe switch!

        let start_suspended_at_19 =
            |c: &SharedWorkerConfig| -> (LiveCopilotPipeline, String, SynthesisObservation) {
                let mut pl = LiveCopilotPipeline::new(spec.clone(), c.reset_seq);
                let obs1 = make_obs(&spec, 1, CraftCondition::Normal, 0);
                let _ = pl
                    .ingest_sample(
                        "mock",
                        "FFXIV",
                        obs1.clone(),
                        None,
                        None,
                        1.0,
                        1.0,
                        (1920, 1080),
                        None,
                        SynthesisWindowRois::default(),
                        Some(true),
                        false,
                        None,
                        c,
                        None,
                        1_000,
                        None,
                    )
                    .expect("s1");
                let mut obs2 = make_obs(&spec, 2, CraftCondition::Normal, 0);
                obs2.observed_buffs
                    .as_mut()
                    .unwrap()
                    .trained_perfection_active = true;
                for dt in [1_220u64, 1_440] {
                    let _ = pl
                        .ingest_sample(
                            "mock",
                            "FFXIV",
                            obs2.clone(),
                            None,
                            None,
                            1.0,
                            1.0,
                            (1920, 1080),
                            None,
                            SynthesisWindowRois::default(),
                            Some(false),
                            false,
                            None,
                            c,
                            None,
                            dt,
                            None,
                        )
                        .expect("s2");
                }
                let mut obs19 = make_obs(&spec, 19, CraftCondition::Normal, 0);
                obs19.durability = Some(ValuePair::new(30, u32::from(spec.max_durability)));
                obs19.progress = Some(ValuePair::new(8000, spec.max_progress));
                obs19.quality = Some(ValuePair::new(15000, spec.max_quality));
                obs19.cp = Some(ValuePair::new(310, u32::from(spec.max_cp)));
                let mut sid = String::new();
                for dt in [2_000u64, 2_220] {
                    let p = pl
                        .ingest_sample(
                            "mock",
                            "FFXIV",
                            obs19.clone(),
                            None,
                            None,
                            1.0,
                            1.0,
                            (1920, 1080),
                            None,
                            SynthesisWindowRois::default(),
                            Some(true),
                            false,
                            None,
                            c,
                            None,
                            dt,
                            None,
                        )
                        .expect("s19");
                    if let Some(id) = p.session_snapshot.session_id {
                        sid = id;
                    }
                }
                let closed = SynthesisObservation {
                    window_open: false,
                    ..Default::default()
                };
                let p_susp = pl
                    .ingest_sample(
                        "mock",
                        "FFXIV",
                        closed,
                        None,
                        None,
                        1.0,
                        1.0,
                        (1920, 1080),
                        None,
                        SynthesisWindowRois::default(),
                        None,
                        false,
                        None,
                        c,
                        None,
                        5_000,
                        None,
                    )
                    .expect("suspend");
                assert_eq!(p_susp.session_snapshot.phase, SessionPhase::Suspended);
                assert!(!p_susp.tracked_state.buffs.trained_perfection_available);
                (pl, sid, obs1)
            };

        // Case A: 2 consecutive matching frames of 4-field #1 opener -> Aborted + tracker reset!
        {
            let (mut pl, sid, obs1) = start_suspended_at_19(&cfg);
            let p1 = pl
                .ingest_sample(
                    "mock",
                    "FFXIV",
                    obs1.clone(),
                    None,
                    None,
                    1.0,
                    1.0,
                    (1920, 1080),
                    None,
                    SynthesisWindowRois::default(),
                    Some(true),
                    false,
                    None,
                    &cfg,
                    None,
                    30_000,
                    None,
                )
                .expect("opener frame 1");
            assert_eq!(p1.session_snapshot.phase, SessionPhase::Suspended);
            assert!(p1.persist_ops.is_empty());

            let p2 = pl
                .ingest_sample(
                    "mock",
                    "FFXIV",
                    obs1,
                    None,
                    None,
                    1.0,
                    1.0,
                    (1920, 1080),
                    None,
                    SynthesisWindowRois::default(),
                    Some(true),
                    false,
                    None,
                    &cfg,
                    None,
                    30_220,
                    None,
                )
                .expect("opener frame 2");
            assert_eq!(p2.session_snapshot.phase, SessionPhase::Crafting);
            assert!(!p2.session_snapshot.has_started);
            assert!(p2.tracked_state.buffs.trained_perfection_available);
            assert_eq!(p2.tracked_state.step, 1);
            assert!(matches!(
                p2.persist_ops.as_slice(),
                [SessionPersistOp::Finalize {
                    session_id,
                    outcome: craft_session::SessionTerminalKind::Aborted,
                    ..
                }] if session_id == &sid
            ));
            assert!(pl.take_need_specialist_baseline_reset());
        }

        // Case B: 3 consecutive matching frames of recipe limits change (mid-craft at step 4) -> Aborted + new recipe!
        {
            let (mut pl, sid, _) = start_suspended_at_19(&cfg);
            let other_obs = SynthesisObservation {
                window_open: true,
                step: Some(4),
                durability: Some(ValuePair::new(25, 35)),
                progress: Some(ValuePair::new(2000, 5622)),
                quality: Some(ValuePair::new(4000, 14204)),
                cp: Some(ValuePair::new(550, 700)),
                condition: Some(CraftCondition::Normal),
                crafter_level: Some(100),
                observed_buffs: Some(ObservedCraftingBuffs::confirmed_empty()),
                confidence: 0.99,
            };
            for dt in [30_000u64, 30_220] {
                let p = pl
                    .ingest_sample(
                        "mock",
                        "FFXIV",
                        other_obs.clone(),
                        None,
                        None,
                        1.0,
                        1.0,
                        (1920, 1080),
                        None,
                        SynthesisWindowRois::default(),
                        Some(true),
                        false,
                        None,
                        &cfg,
                        None,
                        dt,
                        None,
                    )
                    .expect("recipe change pending");
                assert_eq!(p.session_snapshot.phase, SessionPhase::Suspended);
                assert!(p.persist_ops.is_empty());
            }
            let p3 = pl
                .ingest_sample(
                    "mock",
                    "FFXIV",
                    other_obs,
                    None,
                    None,
                    1.0,
                    1.0,
                    (1920, 1080),
                    None,
                    SynthesisWindowRois::default(),
                    Some(true),
                    false,
                    None,
                    &cfg,
                    None,
                    30_440,
                    None,
                )
                .expect("recipe change confirmed");
            assert_eq!(p3.session_snapshot.phase, SessionPhase::Crafting);
            assert!(!p3.session_snapshot.has_started);
            assert_eq!(p3.spec.max_progress, 5622);
            assert_eq!(p3.spec.max_durability, 35);
            assert_eq!(p3.tracked_state.step, 4);
            assert!(p3.tracked_state.buffs.trained_perfection_available);
            assert!(matches!(
                p3.persist_ops.as_slice(),
                [SessionPersistOp::Finalize {
                    session_id,
                    outcome: craft_session::SessionTerminalKind::Aborted,
                    ..
                }] if session_id == &sid
            ));
        }

        // Case C: 3 consecutive matching frames of mid-craft regression (same recipe, step 4 < 19) -> Aborted + reset to Staging!
        {
            let (mut pl, sid, _) = start_suspended_at_19(&cfg);
            let mut reg_obs = make_obs(&spec, 4, CraftCondition::Normal, 0);
            reg_obs.durability = Some(ValuePair::new(40, u32::from(spec.max_durability)));
            reg_obs.progress = Some(ValuePair::new(2000, spec.max_progress));
            reg_obs.quality = Some(ValuePair::new(500, spec.max_quality));
            reg_obs.cp = Some(ValuePair::new(620, u32::from(spec.max_cp)));
            for dt in [30_000u64, 30_220] {
                let p = pl
                    .ingest_sample(
                        "mock",
                        "FFXIV",
                        reg_obs.clone(),
                        None,
                        None,
                        1.0,
                        1.0,
                        (1920, 1080),
                        None,
                        SynthesisWindowRois::default(),
                        Some(true),
                        false,
                        None,
                        &cfg,
                        None,
                        dt,
                        None,
                    )
                    .expect("regression pending");
                assert_eq!(p.session_snapshot.phase, SessionPhase::Suspended);
                assert!(p.persist_ops.is_empty());
            }
            let p3 = pl
                .ingest_sample(
                    "mock",
                    "FFXIV",
                    reg_obs,
                    None,
                    None,
                    1.0,
                    1.0,
                    (1920, 1080),
                    None,
                    SynthesisWindowRois::default(),
                    Some(true),
                    false,
                    None,
                    &cfg,
                    None,
                    30_440,
                    None,
                )
                .expect("regression confirmed");
            assert_eq!(p3.session_snapshot.phase, SessionPhase::Crafting);
            assert!(!p3.session_snapshot.has_started);
            assert_eq!(p3.tracked_state.step, 4);
            assert!(p3.tracked_state.buffs.trained_perfection_available);
            assert!(matches!(
                p3.persist_ops.as_slice(),
                [SessionPersistOp::Finalize {
                    session_id,
                    outcome: craft_session::SessionTerminalKind::Aborted,
                    ..
                }] if session_id == &sid
            ));
        }

        // Case D: Explicit lifecycle events (disconnect/stop-monitoring, job switch, profile switch, reset_seq)
        //         finalize Suspended craft cleanly as Aborted and reset tracker!
        {
            let (mut pl, sid, _) = start_suspended_at_19(&cfg);
            let tr = pl.disconnect(40_000);
            assert_eq!(tr.snapshot.phase, SessionPhase::Idle);
            assert!(matches!(
                tr.persist_ops.as_slice(),
                [SessionPersistOp::Finalize {
                    session_id,
                    outcome: craft_session::SessionTerminalKind::Aborted,
                    ..
                }] if session_id == &sid
            ));
        }
        {
            let (mut pl, sid, _) = start_suspended_at_19(&cfg);
            let mut cfg_job = cfg.clone();
            cfg_job.job = DoHJob::Crp;
            let closed = SynthesisObservation {
                window_open: false,
                ..Default::default()
            };
            let p = pl
                .ingest_sample(
                    "mock",
                    "FFXIV",
                    closed,
                    None,
                    None,
                    1.0,
                    1.0,
                    (1920, 1080),
                    None,
                    SynthesisWindowRois::default(),
                    None,
                    false,
                    None,
                    &cfg_job,
                    None,
                    40_000,
                    None,
                )
                .expect("job switch");
            assert_eq!(p.session_snapshot.phase, SessionPhase::Idle);
            assert!(p.tracked_state.buffs.trained_perfection_available);
            assert!(matches!(
                p.persist_ops.as_slice(),
                [SessionPersistOp::Finalize {
                    session_id,
                    outcome: craft_session::SessionTerminalKind::Aborted,
                    ..
                }] if session_id == &sid
            ));
        }
        {
            let (mut pl, sid, _) = start_suspended_at_19(&cfg);
            let mut cfg_reset = cfg.clone();
            cfg_reset.reset_seq = cfg.reset_seq + 1;
            let closed = SynthesisObservation {
                window_open: false,
                ..Default::default()
            };
            let p = pl
                .ingest_sample(
                    "mock",
                    "FFXIV",
                    closed,
                    None,
                    None,
                    1.0,
                    1.0,
                    (1920, 1080),
                    None,
                    SynthesisWindowRois::default(),
                    None,
                    false,
                    None,
                    &cfg_reset,
                    None,
                    40_000,
                    None,
                )
                .expect("reset_seq");
            assert_eq!(p.session_snapshot.phase, SessionPhase::Idle);
            assert!(matches!(
                p.persist_ops.as_slice(),
                [SessionPersistOp::Finalize {
                    session_id,
                    outcome: craft_session::SessionTerminalKind::Aborted,
                    ..
                }] if session_id == &sid
            ));
        }
    }

    #[test]
    fn three_way_recipe_disambiguation_locks_n47_zero_steady_ocr_and_duty_reresolves_cleanly() {
        use craft_session::RecipeDatabase;
        use vision::{TextMatchCandidate, TextMatchResult, ValuePair};

        let (_, base_cfg) = specialist_test_cfg();
        let make_cfg = |job: DoHJob| -> SharedWorkerConfig {
            let mut c = base_cfg.clone();
            c.job = job;
            c.pinned_spec = None;
            c
        };

        // ── Part 1: N47 2-frame lock + 0 steady-state OCR calls after lock on ALC 10000/12000/55 triple ──
        let db = RecipeDatabase::embedded();
        let target_alc = db
            .recipes()
            .iter()
            .find(|r| {
                r.job_id == DoHJob::Alc.job_index()
                    && db.item_name(r.item_id) == Some("宇宙探索用的名匠药")
            })
            .expect("cosmic expert 名匠药 recipe exists");
        let cfg_alc = make_cfg(DoHJob::Alc);
        let init_spec = damaged_waterway_component_preset(&cfg_alc.profile);
        let mut pl = LiveCopilotPipeline::new(init_spec, cfg_alc.reset_seq);

        let obs_alc = SynthesisObservation {
            window_open: true,
            step: Some(1),
            durability: Some(ValuePair::new(55, 55)),
            progress: Some(ValuePair::new(0, 10_000)),
            quality: Some(ValuePair::new(0, 12_000)),
            cp: Some(ValuePair::new(664, 664)),
            condition: Some(CraftCondition::Normal),
            crafter_level: Some(100),
            observed_buffs: Some(vision::ObservedCraftingBuffs::confirmed_empty()),
            confidence: 0.99,
        };
        let rois_compact = SynthesisWindowRois::default();
        let layout_compact = SynthesisLayoutKind::from_rois(&rois_compact, true);

        // Before lock: pending_recipe_title_candidates returns all 3 colliding Cosmic Expert names
        let pending0 = pl
            .pending_recipe_title_candidates(&obs_alc, &cfg_alc, layout_compact)
            .expect("3-way collision must request N47 OCR before lock");
        assert_eq!(pending0.len(), 3);
        assert!(pending0.iter().any(|n| n == "宇宙探索用的名匠药"));

        let moderate_match = TextMatchResult {
            best: TextMatchCandidate {
                index: 0,
                label: "宇宙探索用的名匠药".to_string(),
                score: 0.54,
                raw_zncc: 0.54,
            },
            second: Some(TextMatchCandidate {
                index: 1,
                label: "宇宙探索用的巨匠药".to_string(),
                score: 0.46,
                raw_zncc: 0.46,
            }),
            aspect_ratio: 9.0,
            bbox_size: (180, 20),
        };

        // Frame 1 (moderate confidence): streak=1 -> not yet locked, still requests N47 on Frame 2
        let p1 = pl
            .ingest_sample_with_full_observations(
                "mock",
                "FFXIV",
                obs_alc.clone(),
                &[],
                None,
                None,
                None,
                None,
                Some(&moderate_match),
                1.0,
                1.0,
                (1920, 1080),
                None,
                rois_compact,
                Some(true),
                false,
                None,
                &cfg_alc,
                None,
                1_000,
                None,
            )
            .expect("frame 1");
        assert!(p1.spec.name_cn.contains("同参配方"));
        assert!(
            pl.pending_recipe_title_candidates(&obs_alc, &cfg_alc, layout_compact)
                .is_some(),
            "moderate 1-frame match must wait for 2nd confirming frame"
        );

        // Frame 2 (2nd confirming frame): locks exact recipe_id & clean name with zero stale suffix!
        let p2 = pl
            .ingest_sample_with_full_observations(
                "mock",
                "FFXIV",
                obs_alc.clone(),
                &[],
                None,
                None,
                None,
                None,
                Some(&moderate_match),
                1.0,
                1.0,
                (1920, 1080),
                None,
                rois_compact,
                Some(true),
                false,
                None,
                &cfg_alc,
                None,
                1_220,
                None,
            )
            .expect("frame 2");
        assert_eq!(p2.spec.recipe_id, Some(target_alc.id));
        assert_eq!(p2.spec.name_cn, "宇宙探索用的名匠药");
        assert!(!p2.spec.name_cn.contains("同参配方"));

        // Steady-state Frame 3+: pending_recipe_title_candidates MUST return None (0.00 ms OCR!)
        assert!(
            pl.pending_recipe_title_candidates(&obs_alc, &cfg_alc, layout_compact)
                .is_none(),
            "locked recipe must execute 0 steady-state N47 OCR calls"
        );

        // High-confidence 1-frame lock (score >= 0.60 && margin >= 0.12) locks immediately on Frame 1!
        let mut pl_hi = LiveCopilotPipeline::new(
            damaged_waterway_component_preset(&cfg_alc.profile),
            cfg_alc.reset_seq,
        );
        let high_conf_match = TextMatchResult {
            best: TextMatchCandidate {
                index: 0,
                label: "宇宙探索用的名匠药".to_string(),
                score: 0.72,
                raw_zncc: 0.72,
            },
            second: Some(TextMatchCandidate {
                index: 1,
                label: "宇宙探索用的巨匠药".to_string(),
                score: 0.55,
                raw_zncc: 0.55,
            }),
            aspect_ratio: 9.0,
            bbox_size: (180, 20),
        };
        let p_hi = pl_hi
            .ingest_sample_with_full_observations(
                "mock",
                "FFXIV",
                obs_alc.clone(),
                &[],
                None,
                None,
                None,
                None,
                Some(&high_conf_match),
                1.0,
                1.0,
                (1920, 1080),
                None,
                rois_compact,
                Some(true),
                false,
                None,
                &cfg_alc,
                None,
                2_000,
                None,
            )
            .expect("high-conf frame 1");
        assert_eq!(p_hi.spec.recipe_id, Some(target_alc.id));
        assert_eq!(p_hi.spec.name_cn, "宇宙探索用的名匠药");
        assert!(
            pl_hi
                .pending_recipe_title_candidates(&obs_alc, &cfg_alc, layout_compact)
                .is_none()
        );

        // ── Part 2: Cosmic Expert rlvl=742 pair (36205 MM x1 vs 36207 无技能) ──
        // Verifies collision gating fix + mid-craft _ActionContents re-resolution without corrupting step/buffs!
        let cfg_crp = make_cfg(DoHJob::Crp);
        let mut pl742 = LiveCopilotPipeline::new(
            damaged_waterway_component_preset(&cfg_crp.profile),
            cfg_crp.reset_seq,
        );
        let obs_742_s1 = SynthesisObservation {
            window_open: true,
            step: Some(1),
            durability: Some(ValuePair::new(20, 20)),
            progress: Some(ValuePair::new(0, 4_700)),
            quality: Some(ValuePair::new(0, 14_900)),
            cp: Some(ValuePair::new(664, 664)),
            condition: Some(CraftCondition::Normal),
            crafter_level: Some(100),
            observed_buffs: Some(vision::ObservedCraftingBuffs::confirmed_empty()),
            confidence: 0.99,
        };
        // Gating fix: even BEFORE lock (when primary tie-break picks 36207 with 0 charges!),
        // expected_duty_action_candidates MUST return [(MaterialMiracle, 1)] so _ActionContents is scanned!
        let duty_cands_before =
            pl742.expected_duty_action_candidates(&obs_742_s1, &cfg_crp, layout_compact);
        assert!(
            duty_cands_before.contains(&(ExpertAction::MaterialMiracle, 1)),
            "collision group containing 36205 must scan _ActionContents even when primary 36207 has 0 charges"
        );
        // Same-name pair (distinct_candidate_names.len() == 1) must NOT waste N47 OCR!
        assert!(
            pl742
                .pending_recipe_title_candidates(&obs_742_s1, &cfg_crp, layout_compact)
                .is_none()
        );

        // Start craft on Frame 1 without _ActionContents yet -> tie-break picks 36207 (mm=0)
        let f1 = pl742
            .ingest_sample_with_full_observations(
                "mock",
                "FFXIV",
                obs_742_s1.clone(),
                &[],
                None,
                None,
                None,
                None,
                None,
                1.0,
                1.0,
                (1920, 1080),
                None,
                rois_compact,
                Some(true),
                false,
                None,
                &cfg_crp,
                None,
                3_000,
                None,
            )
            .expect("742 f1");
        assert_eq!(f1.spec.recipe_id, Some(36207));
        assert_eq!(f1.spec.material_miracle_charges, 0);
        // Still exposes (MaterialMiracle, 1) after initial lock so _ActionContents keeps scanning!
        assert!(
            pl742
                .expected_duty_action_candidates(&obs_742_s1, &cfg_crp, layout_compact)
                .contains(&(ExpertAction::MaterialMiracle, 1))
        );

        // Advance to Step 2 with active Reflect buffs (IQ=2) BEFORE _ActionContents settles
        let obs_742_s2 = SynthesisObservation {
            step: Some(2),
            durability: Some(ValuePair::new(10, 20)),
            quality: Some(ValuePair::new(1_200, 14_900)),
            cp: Some(ValuePair::new(658, 664)),
            observed_buffs: Some(vision::ObservedCraftingBuffs {
                inner_quiet: 2,
                waste_not: 4,
                confidence: 0.99,
                ..Default::default()
            }),
            ..obs_742_s1.clone()
        };
        let dual_mm_obs = DutySteadyHandObservation {
            layout_mode: DutyActionLayoutMode::Dual,
            layout_confidence: 0.92,
            observed_charges: Some(1),
            ocr_fraction: Some((1, 1)),
            icon_mean_value: 0.79,
            icon_p90_value: 0.98,
            icon_mean_chroma: 0.40,
            icon_p90_chroma: 0.75,
            source: DutySteadyHandObservationSource::ChargeFractionOcr,
            confidence: 0.91,
            detected_icon_kind: DutyActionIconKind::MaterialMiracle,
            icon_kind_confidence: 0.88,
            availability_state: IconAvailabilityState::Bright,
        };
        // 2 consecutive Step-2 frames advance tracker to Step 2 AND confirm DualSlot(MM, 1/1)
        let _ = pl742
            .ingest_sample_with_full_observations(
                "mock",
                "FFXIV",
                obs_742_s2.clone(),
                &[],
                None,
                None,
                Some(dual_mm_obs),
                None,
                None,
                1.0,
                1.0,
                (1920, 1080),
                None,
                rois_compact,
                Some(false),
                false,
                None,
                &cfg_crp,
                None,
                3_220,
                None,
            )
            .expect("742 s2 f1");
        let f_resolved = pl742
            .ingest_sample_with_full_observations(
                "mock",
                "FFXIV",
                obs_742_s2.clone(),
                &[],
                None,
                None,
                Some(dual_mm_obs),
                None,
                None,
                1.0,
                1.0,
                (1920, 1080),
                None,
                rois_compact,
                Some(false),
                false,
                None,
                &cfg_crp,
                None,
                3_440,
                None,
            )
            .expect("742 s2 f2");
        assert_eq!(f_resolved.spec.recipe_id, Some(36205));
        assert_eq!(f_resolved.spec.name_cn, "宇宙探索用的硬化木板");
        assert!(!f_resolved.spec.name_cn.contains("同参配方"));
        assert_eq!(f_resolved.spec.material_miracle_charges, 1);
        assert_eq!(f_resolved.tracked_state.material_miracle_charges, 1);
        // Active step & buff state MUST remain completely intact after mid-craft re-resolution!
        assert_eq!(f_resolved.tracked_state.step, 2);
        assert_eq!(f_resolved.tracked_state.durability, 10);
        assert_eq!(f_resolved.tracked_state.buffs.inner_quiet, 2);
        assert_eq!(f_resolved.tracked_state.buffs.waste_not, 4);

        // ── Part 3: Non-expert 7128/960/25 (primary 37972 SSH x2 -> SingleSlot clears to 0 cleanly) ──
        let mut pl7128 = LiveCopilotPipeline::new(
            damaged_waterway_component_preset(&cfg_crp.profile),
            cfg_crp.reset_seq,
        );
        let rois_normal = SynthesisWindowRois::default().with_normal_hq_offset();
        let obs_7128 = SynthesisObservation {
            window_open: true,
            step: Some(1),
            durability: Some(ValuePair::new(25, 25)),
            progress: Some(ValuePair::new(0, 7_128)),
            quality: Some(ValuePair::new(0, 960)),
            cp: Some(ValuePair::new(664, 664)),
            condition: Some(CraftCondition::Normal),
            crafter_level: Some(100),
            observed_buffs: Some(vision::ObservedCraftingBuffs::confirmed_empty()),
            confidence: 0.99,
        };
        let single_obs = DutySteadyHandObservation {
            layout_mode: DutyActionLayoutMode::Single,
            layout_confidence: 0.94,
            observed_charges: Some(0),
            ocr_fraction: None,
            icon_mean_value: 0.0,
            icon_p90_value: 0.0,
            icon_mean_chroma: 0.0,
            icon_p90_chroma: 0.0,
            source: DutySteadyHandObservationSource::SingleSlotLayout,
            confidence: 0.94,
            detected_icon_kind: DutyActionIconKind::Unknown,
            icon_kind_confidence: 0.0,
            availability_state: IconAvailabilityState::Disabled,
        };
        let p_7128_1 = pl7128
            .ingest_sample_with_full_observations(
                "mock",
                "FFXIV",
                obs_7128.clone(),
                &[],
                None,
                None,
                Some(single_obs),
                None,
                None,
                1.0,
                1.0,
                (1920, 1080),
                None,
                rois_normal,
                Some(true),
                false,
                None,
                &cfg_crp,
                None,
                4_000,
                None,
            )
            .expect("7128 f1");
        assert_eq!(p_7128_1.spec.stellar_steady_hand_charges, 2);
        let p_7128_2 = pl7128
            .ingest_sample_with_full_observations(
                "mock",
                "FFXIV",
                obs_7128,
                &[],
                None,
                None,
                Some(single_obs),
                None,
                None,
                1.0,
                1.0,
                (1920, 1080),
                None,
                rois_normal,
                Some(true),
                false,
                None,
                &cfg_crp,
                None,
                4_220,
                None,
            )
            .expect("7128 f2");
        assert_eq!(p_7128_2.spec.stellar_steady_hand_charges, 0);
        assert_eq!(p_7128_2.spec.material_miracle_charges, 0);
        assert_eq!(p_7128_2.tracked_state.steady_hand_charges, 0);
        assert_eq!(p_7128_2.tracked_state.material_miracle_charges, 0);
    }

    #[test]
    fn disambiguation_resets_on_same_limits_new_craft_and_guards_transient_duty_glitches() {
        use craft_session::RecipeDatabase;
        use vision::{TextMatchCandidate, TextMatchResult, ValuePair};

        let (_, base_cfg) = specialist_test_cfg();
        let make_cfg = |job: DoHJob| -> SharedWorkerConfig {
            let mut c = base_cfg.clone();
            c.job = job;
            c.pinned_spec = None;
            c
        };
        let rois_compact = SynthesisWindowRois::default();
        let layout_compact = SynthesisLayoutKind::from_rois(&rois_compact, true);

        // ── Part 1: Same-limits back-to-back craft restart unlocks N47 name lock! ──
        let db = RecipeDatabase::embedded();
        let rid_ming = db
            .recipes()
            .iter()
            .find(|r| {
                r.job_id == DoHJob::Alc.job_index()
                    && db.item_name(r.item_id) == Some("宇宙探索用的名匠药")
            })
            .expect("名匠药")
            .id;
        let rid_ju = db
            .recipes()
            .iter()
            .find(|r| {
                r.job_id == DoHJob::Alc.job_index()
                    && db.item_name(r.item_id) == Some("宇宙探索用的巨匠药")
            })
            .expect("巨匠药")
            .id;

        let cfg_alc = make_cfg(DoHJob::Alc);
        let mut pl = LiveCopilotPipeline::new(
            damaged_waterway_component_preset(&cfg_alc.profile),
            cfg_alc.reset_seq,
        );
        let obs_alc_s1 = SynthesisObservation {
            window_open: true,
            step: Some(1),
            durability: Some(ValuePair::new(55, 55)),
            progress: Some(ValuePair::new(0, 10_000)),
            quality: Some(ValuePair::new(0, 12_000)),
            cp: Some(ValuePair::new(664, 664)),
            condition: Some(CraftCondition::Normal),
            crafter_level: Some(100),
            observed_buffs: Some(vision::ObservedCraftingBuffs::confirmed_empty()),
            confidence: 0.99,
        };
        let make_hi_match = |label: &str| TextMatchResult {
            best: TextMatchCandidate {
                index: 0,
                label: label.to_string(),
                score: 0.75,
                raw_zncc: 0.75,
            },
            second: Some(TextMatchCandidate {
                index: 1,
                label: "宇宙探索用的魔匠药".to_string(),
                score: 0.50,
                raw_zncc: 0.50,
            }),
            aspect_ratio: 9.0,
            bbox_size: (180, 20),
        };

        // Craft 1 locks 名匠药 on Frame 1 (high-conf) and advances to Step 2
        let ming_match = make_hi_match("宇宙探索用的名匠药");
        let c1_f1 = pl
            .ingest_sample_with_full_observations(
                "mock",
                "FFXIV",
                obs_alc_s1.clone(),
                &[],
                None,
                None,
                None,
                None,
                Some(&ming_match),
                1.0,
                1.0,
                (1920, 1080),
                None,
                rois_compact,
                Some(true),
                false,
                None,
                &cfg_alc,
                None,
                10_000,
                None,
            )
            .expect("c1 f1");
        assert_eq!(c1_f1.spec.recipe_id, Some(rid_ming));
        assert!(
            pl.pending_recipe_title_candidates(&obs_alc_s1, &cfg_alc, layout_compact)
                .is_none()
        );

        let obs_alc_s2 = SynthesisObservation {
            step: Some(2),
            durability: Some(ValuePair::new(45, 55)),
            progress: Some(ValuePair::new(1_200, 10_000)),
            cp: Some(ValuePair::new(646, 664)),
            ..obs_alc_s1.clone()
        };
        for ts in [10_220u64, 10_440] {
            let _ = pl
                .ingest_sample_with_full_observations(
                    "mock",
                    "FFXIV",
                    obs_alc_s2.clone(),
                    &[],
                    None,
                    None,
                    None,
                    None,
                    None,
                    1.0,
                    1.0,
                    (1920, 1080),
                    None,
                    rois_compact,
                    Some(true),
                    false,
                    None,
                    &cfg_alc,
                    None,
                    ts,
                    None,
                )
                .expect("c1 s2");
        }
        assert_eq!(pl.tracker.state().step, 2);

        // Craft 2 starts back-to-back with the EXACT SAME (10000, 12000, 55) limits (2-frame fresh opening while Active)
        for ts in [10_660u64, 10_880] {
            let _ = pl
                .ingest_sample_with_full_observations(
                    "mock",
                    "FFXIV",
                    obs_alc_s1.clone(),
                    &[],
                    None,
                    None,
                    None,
                    None,
                    None,
                    1.0,
                    1.0,
                    (1920, 1080),
                    None,
                    rois_compact,
                    Some(true),
                    false,
                    None,
                    &cfg_alc,
                    None,
                    ts,
                    None,
                )
                .expect("c2 restart");
        }
        // Disambiguation lock MUST have been cleared so Craft 2 re-requests N47 OCR!
        let c2_cands = pl
            .pending_recipe_title_candidates(&obs_alc_s1, &cfg_alc, layout_compact)
            .expect("same-limits Craft 2 must unlock and re-request N47 OCR");
        assert_eq!(c2_cands.len(), 3);

        // Craft 2 locks 巨匠药 cleanly!
        let ju_match = make_hi_match("宇宙探索用的巨匠药");
        let c2_locked = pl
            .ingest_sample_with_full_observations(
                "mock",
                "FFXIV",
                obs_alc_s1.clone(),
                &[],
                None,
                None,
                None,
                None,
                Some(&ju_match),
                1.0,
                1.0,
                (1920, 1080),
                None,
                rois_compact,
                Some(true),
                false,
                None,
                &cfg_alc,
                None,
                11_100,
                None,
            )
            .expect("c2 locked");
        assert_eq!(c2_locked.spec.recipe_id, Some(rid_ju));
        assert_eq!(c2_locked.spec.name_cn, "宇宙探索用的巨匠药");

        // ── Part 2: Transient durability=None keeps collision duty variants AND 1-frame GreyedOut glitch does NOT zero charges ──
        let cfg_crp = make_cfg(DoHJob::Crp);
        let mut pl742 = LiveCopilotPipeline::new(
            damaged_waterway_component_preset(&cfg_crp.profile),
            cfg_crp.reset_seq,
        );
        let obs_742_s1 = SynthesisObservation {
            window_open: true,
            step: Some(1),
            durability: Some(ValuePair::new(20, 20)),
            progress: Some(ValuePair::new(0, 4_700)),
            quality: Some(ValuePair::new(0, 14_900)),
            cp: Some(ValuePair::new(664, 664)),
            condition: Some(CraftCondition::Normal),
            crafter_level: Some(100),
            observed_buffs: Some(vision::ObservedCraftingBuffs::confirmed_empty()),
            confidence: 0.99,
        };
        let dual_mm_bright = DutySteadyHandObservation {
            layout_mode: DutyActionLayoutMode::Dual,
            layout_confidence: 0.92,
            observed_charges: Some(1),
            ocr_fraction: Some((1, 1)),
            icon_mean_value: 0.79,
            icon_p90_value: 0.98,
            icon_mean_chroma: 0.40,
            icon_p90_chroma: 0.75,
            source: DutySteadyHandObservationSource::ChargeFractionOcr,
            confidence: 0.91,
            detected_icon_kind: DutyActionIconKind::MaterialMiracle,
            icon_kind_confidence: 0.88,
            availability_state: IconAvailabilityState::Bright,
        };
        let dual_transient_grey_glitch = DutySteadyHandObservation {
            layout_mode: DutyActionLayoutMode::Dual,
            layout_confidence: 0.85,
            observed_charges: Some(0),
            ocr_fraction: None,
            icon_mean_value: 0.34,
            icon_p90_value: 0.42,
            icon_mean_chroma: 0.14,
            icon_p90_chroma: 0.22,
            source: DutySteadyHandObservationSource::GreyedOutIcon,
            confidence: 0.78,
            detected_icon_kind: DutyActionIconKind::Unknown,
            icon_kind_confidence: 0.0,
            availability_state: IconAvailabilityState::Disabled,
        };

        // Frame 1: locks initial 36207 (mm=0) + streak=1 DualSlot(MM, 1, obs=1)
        let f1 = pl742
            .ingest_sample_with_full_observations(
                "mock",
                "FFXIV",
                obs_742_s1.clone(),
                &[],
                None,
                None,
                Some(dual_mm_bright),
                None,
                None,
                1.0,
                1.0,
                (1920, 1080),
                None,
                rois_compact,
                Some(true),
                false,
                None,
                &cfg_crp,
                None,
                20_000,
                None,
            )
            .expect("742 f1");
        assert_eq!(f1.spec.recipe_id, Some(36207));

        // Even if durability is transiently None while locked on 36207, collision duty variants MUST stay visible!
        let mut obs_742_missing_dur = obs_742_s1.clone();
        obs_742_missing_dur.durability = None;
        assert!(
            pl742
                .expected_duty_action_candidates(&obs_742_missing_dur, &cfg_crp, layout_compact)
                .contains(&(ExpertAction::MaterialMiracle, 1)),
            "transient durability=None must still expose collision duty variants for _ActionContents scanning"
        );

        // Frame 2: 1-frame transient GreyedOutIcon(0) merges with Frame 1 DualSlot(MM, 1) to lock 36205,
        // but MUST NOT immediately zero material_miracle_charges on a single disagreeing frame!
        let f2 = pl742
            .ingest_sample_with_full_observations(
                "mock",
                "FFXIV",
                obs_742_s1.clone(),
                &[],
                None,
                None,
                Some(dual_transient_grey_glitch),
                None,
                None,
                1.0,
                1.0,
                (1920, 1080),
                None,
                rois_compact,
                Some(true),
                false,
                None,
                &cfg_crp,
                None,
                20_220,
                None,
            )
            .expect("742 f2");
        assert_eq!(f2.spec.recipe_id, Some(36205));
        assert_eq!(f2.spec.material_miracle_charges, 1);
        assert_eq!(
            f2.tracked_state.material_miracle_charges, 1,
            "1-frame transient GreyedOutIcon(0) must NOT zero charges on the locking frame"
        );

        // Advance to Step 2, then start same-limits Craft 2 with SingleSlotLayout -> unlocks DualSlot & resolves 36207!
        let obs_742_s2 = SynthesisObservation {
            step: Some(2),
            durability: Some(ValuePair::new(10, 20)),
            progress: Some(ValuePair::new(900, 4_700)),
            cp: Some(ValuePair::new(646, 664)),
            ..obs_742_s1.clone()
        };
        for ts in [20_440u64, 20_660] {
            let _ = pl742
                .ingest_sample_with_full_observations(
                    "mock",
                    "FFXIV",
                    obs_742_s2.clone(),
                    &[],
                    None,
                    None,
                    Some(dual_mm_bright),
                    None,
                    None,
                    1.0,
                    1.0,
                    (1920, 1080),
                    None,
                    rois_compact,
                    Some(true),
                    false,
                    None,
                    &cfg_crp,
                    None,
                    ts,
                    None,
                )
                .expect("742 s2");
        }
        assert_eq!(pl742.tracker.state().step, 2);

        let single_obs = DutySteadyHandObservation {
            layout_mode: DutyActionLayoutMode::Single,
            layout_confidence: 0.94,
            observed_charges: Some(0),
            ocr_fraction: None,
            icon_mean_value: 0.0,
            icon_p90_value: 0.0,
            icon_mean_chroma: 0.0,
            icon_p90_chroma: 0.0,
            source: DutySteadyHandObservationSource::SingleSlotLayout,
            confidence: 0.94,
            detected_icon_kind: DutyActionIconKind::Unknown,
            icon_kind_confidence: 0.0,
            availability_state: IconAvailabilityState::Disabled,
        };
        // 2-frame opening restarts Craft 2 -> clears old DualSlot lock
        for ts in [20_880u64, 21_100] {
            let _ = pl742
                .ingest_sample_with_full_observations(
                    "mock",
                    "FFXIV",
                    obs_742_s1.clone(),
                    &[],
                    None,
                    None,
                    Some(single_obs),
                    None,
                    None,
                    1.0,
                    1.0,
                    (1920, 1080),
                    None,
                    rois_compact,
                    Some(true),
                    false,
                    None,
                    &cfg_crp,
                    None,
                    ts,
                    None,
                )
                .expect("742 c2 restart");
        }
        // Next 2 frames with SingleSlotLayout confirm Craft 2 is 36207 (mm = 0)!
        let _ = pl742
            .ingest_sample_with_full_observations(
                "mock",
                "FFXIV",
                obs_742_s1.clone(),
                &[],
                None,
                None,
                Some(single_obs),
                None,
                None,
                1.0,
                1.0,
                (1920, 1080),
                None,
                rois_compact,
                Some(true),
                false,
                None,
                &cfg_crp,
                None,
                21_320,
                None,
            )
            .expect("742 c2 f1");
        let c2_final = pl742
            .ingest_sample_with_full_observations(
                "mock",
                "FFXIV",
                obs_742_s1,
                &[],
                None,
                None,
                Some(single_obs),
                None,
                None,
                1.0,
                1.0,
                (1920, 1080),
                None,
                rois_compact,
                Some(true),
                false,
                None,
                &cfg_crp,
                None,
                21_540,
                None,
            )
            .expect("742 c2 f2");
        assert_eq!(c2_final.spec.recipe_id, Some(36207));
        assert_eq!(c2_final.spec.material_miracle_charges, 0);
        assert_eq!(c2_final.tracked_state.material_miracle_charges, 0);
    }

    #[test]
    fn craft_log_two_frame_debounce_and_idle_active_gating() {
        let prof = CrafterProfile {
            level: 100,
            craftsmanship: 5634,
            control: 5629,
            cp: 764,
            manipulation: true,
            heart_and_soul: true,
            quick_innovation: true,
            food: None,
            potion: None,
            splendorous_good_bonus: false,
        };
        let spec = damaged_waterway_component_preset(&prof);
        let cfg = SharedWorkerConfig {
            job: DoHJob::Wvr,
            profile: prof,
            pinned_spec: Some(spec.clone()),
            speed_preference: SpeedPreferenceMode::default(),
            collectible_goal_mode: CollectibleGoalMode::default(),
            cosmic_duty_limit_enabled: true,
            cosmic_duty_per_craft_limit: craft_session::COSMIC_DUTY_LIMIT_DEFAULT,
            experimental_cosmic_mission_mode: false,
            cosmic_mission_finish_seq: 0,
            calibration: GeometryCalibration::default(),
            capture_backend_preference: CaptureBackendPreference::Auto,
            snapshot: None,
            snapshot_rev: 1,
            model_rev: 1,
            solver_rev: 1,
            reset_seq: 1,
            local_api: None,
            overlay: None,
        };
        let mut pl = LiveCopilotPipeline::new(spec.clone(), cfg.reset_seq);

        let closed_obs = SynthesisObservation {
            window_open: false,
            ..SynthesisObservation::default()
        };
        let open_step3 = SynthesisObservation {
            window_open: true,
            durability: Some(vision::ValuePair {
                current: 40,
                max: spec.max_durability as u32,
            }),
            progress: Some(vision::ValuePair {
                current: 3000,
                max: spec.max_progress,
            }),
            quality: Some(vision::ValuePair {
                current: 1200,
                max: spec.max_quality,
            }),
            cp: Some(vision::ValuePair {
                current: 600,
                max: spec.max_cp as u32,
            }),
            condition: Some(CraftCondition::Normal),
            step: Some(3),
            ..SynthesisObservation::default()
        };

        let ingest = |pipeline: &mut LiveCopilotPipeline,
                      obs: SynthesisObservation,
                      craft_log_open: bool,
                      ts_ms: u64| {
            pipeline
                .ingest_sample_with_full_observations_and_craft_log(
                    "mock",
                    "FFXIV",
                    obs,
                    &[],
                    None,
                    None,
                    None,
                    None,
                    None,
                    craft_log_open,
                    1.0,
                    1.0,
                    (1920, 1080),
                    None,
                    SynthesisWindowRois::default(),
                    Some(true),
                    false,
                    None,
                    &cfg,
                    None,
                    ts_ms,
                    None,
                )
                .expect("ingest")
        };

        // 1. In Idle phase: passing craft_log_open=true MUST NOT increment streak or emit ops.
        assert_eq!(pl.session_phase(), SessionPhase::Idle);
        let p_idle = ingest(&mut pl, closed_obs.clone(), true, 1_000);
        assert_eq!(p_idle.session_snapshot.phase, SessionPhase::Idle);
        assert_eq!(pl.craft_log_open_streak(), 0);
        assert!(p_idle.persist_ops.is_empty());

        // 2. Started craft (mid-craft join enters unstarted Crafting -> 1st real step sets db_opened=true):
        //    passing craft_log_open=true while window_open=true MUST keep streak 0.
        let p_stg = ingest(&mut pl, open_step3.clone(), true, 1_500);
        assert_eq!(p_stg.session_snapshot.phase, SessionPhase::Crafting);
        assert!(!p_stg.session_snapshot.has_started);
        assert_eq!(pl.craft_log_open_streak(), 0);
        assert!(p_stg.persist_ops.is_empty());

        let open_step4 = SynthesisObservation {
            durability: Some(vision::ValuePair {
                current: 40,
                max: spec.max_durability as u32,
            }),
            progress: Some(vision::ValuePair {
                current: 4500,
                max: spec.max_progress,
            }),
            cp: Some(vision::ValuePair {
                current: 593,
                max: spec.max_cp as u32,
            }),
            step: Some(4),
            ..open_step3
        };
        let _ = ingest(&mut pl, open_step4.clone(), true, 1_800);
        let p_act = ingest(&mut pl, open_step4, true, 2_000);
        assert_eq!(p_act.session_snapshot.phase, SessionPhase::Crafting);
        assert!(p_act.session_snapshot.has_started);
        assert_eq!(pl.craft_log_open_streak(), 0);
        let sid = p_act
            .session_snapshot
            .session_id
            .clone()
            .expect("active session_id");

        // 3. 1st closed frame with craft_log_open=true -> Suspended (streak == 1, NOT finalized yet!)
        let p_hit1 = ingest(&mut pl, closed_obs.clone(), true, 2_550);
        assert_eq!(p_hit1.session_snapshot.phase, SessionPhase::Suspended);
        assert_eq!(pl.craft_log_open_streak(), 1);
        assert!(p_hit1.persist_ops.is_empty());

        // 4. Intervening miss frame resets debounce streak to 0 and keeps Suspended.
        let p_miss = ingest(&mut pl, closed_obs.clone(), false, 3_100);
        assert_eq!(p_miss.session_snapshot.phase, SessionPhase::Suspended);
        assert_eq!(pl.craft_log_open_streak(), 0);
        assert!(p_miss.persist_ops.is_empty());

        // 5. 1st hit after reset -> streak == 1, still Suspended.
        let p_hit2a = ingest(&mut pl, closed_obs.clone(), true, 3_650);
        assert_eq!(p_hit2a.session_snapshot.phase, SessionPhase::Suspended);
        assert_eq!(pl.craft_log_open_streak(), 1);
        assert!(p_hit2a.persist_ops.is_empty());

        // 6. 2nd consecutive hit -> cleanly finalizes Suspended -> Idle with Finalize(Aborted),
        //    resets streak/caches/tracker cleanly!
        let p_hit2b = ingest(&mut pl, closed_obs, true, 4_200);
        assert_eq!(p_hit2b.session_snapshot.phase, SessionPhase::Idle);
        assert_eq!(pl.craft_log_open_streak(), 0);
        assert!(!p_hit2b.recipe_identified);
        assert!(p_hit2b.solve_output.is_none());
        assert!(matches!(
            p_hit2b.persist_ops.as_slice(),
            [SessionPersistOp::Finalize {
                session_id,
                outcome: craft_session::SessionTerminalKind::Aborted,
                ..
            }] if session_id == &sid
        ));
    }

    #[test]
    fn pending_terminal_frame2_non_terminal_reverts_cleanly_for_active_and_staging() {
        use vision::{HotbarGcdReading, ValuePair};

        let (spec, cfg) = specialist_test_cfg();
        let gcd_idle = HotbarGcdReading {
            gcd_active: false,
            eligible_slots: 6,
            dimmed_slots: 0,
            dimmed_ratio: 0.0,
            median_v_ratio: 1.0,
            baseline_ready: true,
            elapsed_ms: 0.2,
        };
        let gcd_dim = HotbarGcdReading {
            gcd_active: true,
            eligible_slots: 6,
            dimmed_slots: 6,
            dimmed_ratio: 1.0,
            median_v_ratio: 0.55,
            baseline_ready: true,
            elapsed_ms: 0.2,
        };
        let mk_obs = |step: u16, prog: u32, qual: u32, dur: u32, cp: u32| SynthesisObservation {
            window_open: true,
            step: Some(step),
            durability: Some(ValuePair::new(dur, u32::from(spec.max_durability))),
            progress: Some(ValuePair::new(prog, spec.max_progress)),
            quality: Some(ValuePair::new(qual, spec.max_quality)),
            cp: Some(ValuePair::new(cp, u32::from(spec.max_cp))),
            condition: Some(CraftCondition::Normal),
            crafter_level: Some(100),
            observed_buffs: Some(ObservedCraftingBuffs::confirmed_empty()),
            confidence: 0.99,
        };
        let step_pl = |pl: &mut LiveCopilotPipeline,
                       obs: SynthesisObservation,
                       gcd: Option<HotbarGcdReading>,
                       ts: u64| {
            pl.ingest_sample(
                "mock",
                "FFXIV",
                obs,
                None,
                gcd,
                1.0,
                1.0,
                (1920, 1080),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                false,
                None,
                &cfg,
                None,
                ts,
                None,
            )
            .expect("ingest")
        };

        // Case A: Started Crafting(db_opened=true) -> 1-frame false progress-terminal glitch ->
        //         pending_terminal -> Frame 2 real non-terminal frame MUST truly revert (NOT fake Finalized!)
        //         and restore pre-terminal tracker state + solver recommendations!
        {
            let mut pl = LiveCopilotPipeline::new(spec.clone(), cfg.reset_seq);
            let p_step8 = spec.max_progress.saturating_sub(1800);
            let p_step9 = spec.max_progress.saturating_sub(900);
            let obs8 = mk_obs(8, p_step8, 1000, 20, u32::from(spec.max_cp) - 100);
            let p8 = step_pl(&mut pl, obs8.clone(), Some(gcd_idle), 1_000);
            assert_eq!(p8.session_snapshot.phase, SessionPhase::Crafting);
            assert!(!p8.session_snapshot.has_started);

            // Advance 8 -> 9 via GCD casting (physically valid +900 progress, -10 durability -> dur=10)
            // so craft sets db_opened=true.
            let obs9 = mk_obs(9, p_step9, 1000, 10, u32::from(spec.max_cp) - 100);
            let _ = step_pl(&mut pl, obs8, Some(gcd_dim), 1_200);
            let _ = step_pl(&mut pl, obs9.clone(), Some(gcd_idle), 1_500);
            let p_act = step_pl(&mut pl, obs9.clone(), Some(gcd_idle), 1_720);
            assert_eq!(p_act.session_snapshot.phase, SessionPhase::Crafting);
            assert!(p_act.session_snapshot.has_started);
            assert_eq!(p_act.tracked_state.durability, 10);
            let sid = p_act.session_snapshot.session_id.clone().expect("sid");

            // Unified durability-0 guard: same-step (`step_diff == 0`) 10 -> 0 MUST be rejected!
            let obs9_same_step_zero = mk_obs(9, p_step9, 1000, 0, u32::from(spec.max_cp) - 100);
            let _ = step_pl(&mut pl, obs9.clone(), Some(gcd_dim), 2_000);
            let _ = step_pl(&mut pl, obs9_same_step_zero.clone(), Some(gcd_idle), 2_220);
            let p_same_zero = step_pl(&mut pl, obs9_same_step_zero, Some(gcd_idle), 2_440);
            assert_eq!(p_same_zero.session_snapshot.phase, SessionPhase::Crafting);
            assert!(
                !p_same_zero.session_snapshot.pending_terminal,
                "same-step 10 -> 0 durability glitch must NOT arm pending_terminal"
            );
            assert_eq!(p_same_zero.tracked_state.durability, 10);

            // Frame 1 false terminal glitch via GCD settle: step=10 reads progress=max_progress!
            let obs10_fake_done = mk_obs(
                10,
                spec.max_progress,
                1000,
                10,
                u32::from(spec.max_cp) - 100,
            );
            let _ = step_pl(&mut pl, obs9.clone(), Some(gcd_dim), 3_000);
            let _ = step_pl(&mut pl, obs10_fake_done.clone(), Some(gcd_idle), 3_220);
            let p_pt = step_pl(&mut pl, obs10_fake_done, Some(gcd_idle), 3_440);
            assert_eq!(p_pt.session_snapshot.phase, SessionPhase::Crafting);
            assert!(p_pt.session_snapshot.pending_terminal);
            assert!(p_pt.persist_ops.is_empty());

            // Frame 2 real live frame returns to non-terminal obs9 -> MUST clear pending_terminal,
            // restore tracker state to step=9/p_step9, restore solver recommendations, 0 Finalize!
            let p_rev = step_pl(&mut pl, obs9.clone(), Some(gcd_idle), 3_660);
            assert_eq!(p_rev.session_snapshot.phase, SessionPhase::Crafting);
            assert!(p_rev.session_snapshot.has_started);
            assert!(
                !p_rev.session_snapshot.pending_terminal,
                "non-terminal frame 2 must truly clear pending_terminal"
            );
            assert_eq!(
                p_rev.session_snapshot.session_id.as_deref(),
                Some(sid.as_str())
            );
            assert_eq!(p_rev.tracked_state.step, 9);
            assert_eq!(p_rev.tracked_state.progress, p_step9);
            assert_eq!(p_rev.tracked_state.durability, 10);
            assert!(
                p_rev.solve_output.is_some(),
                "solver output must be restored on revert"
            );
            assert!(p_rev.persist_ops.is_empty());
            assert!(p_rev.finished_session.is_none());

            // Now a REAL 2-frame terminal (durability 10 -> 0 on step 10) MUST confirm to Finalized!
            let obs10_real_brk = mk_obs(10, p_step9, 1000, 0, u32::from(spec.max_cp) - 100);
            let _ = step_pl(&mut pl, obs9, Some(gcd_dim), 4_000);
            let _ = step_pl(&mut pl, obs10_real_brk.clone(), Some(gcd_idle), 4_220);
            let p_brk1 = step_pl(&mut pl, obs10_real_brk.clone(), Some(gcd_idle), 4_440);
            assert_eq!(p_brk1.session_snapshot.phase, SessionPhase::Crafting);
            assert!(p_brk1.session_snapshot.pending_terminal);
            let p_brk2 = step_pl(&mut pl, obs10_real_brk, Some(gcd_idle), 4_660);
            assert_eq!(p_brk2.session_snapshot.phase, SessionPhase::Finalized);
            assert!(matches!(
                p_brk2.finished_session,
                Some((CraftSessionOutcome::Failed, st)) if st.durability == 0
            ));
        }

        // Case B: Unstarted Crafting(db_opened=false) 1-shot false terminal -> pending_terminal ->
        //         Frame 2 real step #1 MUST clear pending_terminal with 0 DB ops and db_opened=false!
        {
            let mut low_spec = spec.clone();
            low_spec.max_progress = 900;
            let mut low_cfg = cfg.clone();
            low_cfg.pinned_spec = Some(low_spec.clone());
            let mut pl = LiveCopilotPipeline::new(low_spec.clone(), low_cfg.reset_seq);
            let mk_low_obs = |step: u16, prog: u32, dur: u32| SynthesisObservation {
                window_open: true,
                step: Some(step),
                durability: Some(ValuePair::new(dur, u32::from(low_spec.max_durability))),
                progress: Some(ValuePair::new(prog, low_spec.max_progress)),
                quality: Some(ValuePair::new(0, low_spec.max_quality)),
                cp: Some(ValuePair::new(
                    u32::from(low_spec.max_cp),
                    u32::from(low_spec.max_cp),
                )),
                condition: Some(CraftCondition::Normal),
                crafter_level: Some(100),
                observed_buffs: Some(ObservedCraftingBuffs::confirmed_empty()),
                confidence: 0.99,
            };
            let step_low = |pl: &mut LiveCopilotPipeline,
                            obs: SynthesisObservation,
                            gcd: Option<HotbarGcdReading>,
                            ts: u64| {
                pl.ingest_sample(
                    "mock",
                    "FFXIV",
                    obs,
                    None,
                    gcd,
                    1.0,
                    1.0,
                    (1920, 1080),
                    None,
                    SynthesisWindowRois::default(),
                    Some(true),
                    false,
                    None,
                    &low_cfg,
                    None,
                    ts,
                    None,
                )
                .expect("ingest")
            };

            let obs1 = mk_low_obs(1, 0, u32::from(low_spec.max_durability));
            let p1 = step_low(&mut pl, obs1.clone(), Some(gcd_idle), 1_000);
            assert_eq!(p1.session_snapshot.phase, SessionPhase::Crafting);
            assert!(!p1.session_snapshot.has_started);

            let obs2_fake_done = mk_low_obs(
                2,
                low_spec.max_progress,
                u32::from(low_spec.max_durability) - 10,
            );
            let _ = step_low(&mut pl, obs1.clone(), Some(gcd_dim), 1_200);
            let _ = step_low(&mut pl, obs2_fake_done.clone(), Some(gcd_idle), 1_420);
            let p_pt = step_low(&mut pl, obs2_fake_done, Some(gcd_idle), 1_640);
            assert_eq!(p_pt.session_snapshot.phase, SessionPhase::Crafting);
            assert!(!p_pt.session_snapshot.has_started);
            assert!(p_pt.session_snapshot.pending_terminal);
            assert!(p_pt.persist_ops.is_empty());

            let p_rev = step_low(&mut pl, obs1, Some(gcd_idle), 1_860);
            assert_eq!(p_rev.session_snapshot.phase, SessionPhase::Crafting);
            assert!(!p_rev.session_snapshot.has_started);
            assert!(
                !p_rev.session_snapshot.pending_terminal,
                "1-shot unstarted false terminal must clear pending_terminal cleanly"
            );
            assert_eq!(p_rev.tracked_state.step, 1);
            assert_eq!(p_rev.tracked_state.progress, 0);
            assert!(p_rev.solve_output.is_some());
            assert!(p_rev.persist_ops.is_empty());
        }
    }

    #[test]
    fn gcd_watchdog_demotion_recovers_on_next_craft_and_continuous_active_new_craft_takes_two_frames()
     {
        use vision::{ActionDispatch, HotbarGcdDetector, SkillDispatchTable, ValuePair};

        let (spec, cfg) = specialist_test_cfg();
        let mk_slot = |idx: u8| ActionDispatch::HotbarClick {
            bar: 0,
            slot: idx,
            projected_rect: ffprofile::PixelRect::new(
                100.0 + f32::from(idx) * 60.0,
                800.0,
                48.0,
                48.0,
            ),
        };
        let table = SkillDispatchTable::from_entries(
            DoHJob::Wvr,
            (1371, 1000),
            vec![
                (ExpertAction::BasicSynthesis, mk_slot(0)),
                (ExpertAction::CarefulSynthesis, mk_slot(1)),
                (ExpertAction::BasicTouch, mk_slot(2)),
                (ExpertAction::Veneration, mk_slot(3)),
            ],
        );
        let mut gcd_detector = Some(HotbarGcdDetector::from_dispatch_table(&table));
        let bright_frame =
            image::RgbaImage::from_pixel(1371, 1000, image::Rgba([210, 210, 210, 255]));
        // Warm up baseline
        let _ = gcd_detector
            .as_mut()
            .unwrap()
            .observe_frame(&bright_frame, Some(u32::from(spec.max_cp)));
        assert!(
            gcd_detector
                .as_mut()
                .unwrap()
                .observe_frame(&bright_frame, Some(u32::from(spec.max_cp)))
                .baseline_ready
        );

        let mk_obs = |step: u16, dur: u32, prog: u32| SynthesisObservation {
            window_open: true,
            step: Some(step),
            durability: Some(ValuePair::new(dur, u32::from(spec.max_durability))),
            progress: Some(ValuePair::new(prog, spec.max_progress)),
            quality: Some(ValuePair::new(0, spec.max_quality)),
            cp: Some(ValuePair::new(
                u32::from(spec.max_cp),
                u32::from(spec.max_cp),
            )),
            condition: Some(CraftCondition::Normal),
            crafter_level: Some(100),
            observed_buffs: Some(ObservedCraftingBuffs::confirmed_empty()),
            confidence: 0.99,
        };

        let mut pl = LiveCopilotPipeline::new(spec.clone(), cfg.reset_seq);
        // 1. Open Craft #1 in GcdDriven mode
        let g0 = gcd_detector
            .as_mut()
            .unwrap()
            .observe_frame(&bright_frame, Some(u32::from(spec.max_cp)));
        let p0 = pl
            .ingest_sample(
                "mock",
                "FFXIV",
                mk_obs(1, u32::from(spec.max_durability), 0),
                None,
                Some(g0),
                1.0,
                1.0,
                (1371, 1000),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                false,
                None,
                &cfg,
                None,
                1_000,
                None,
            )
            .expect("open craft 1");
        sync_gcd_detector_with_pipeline(&mut pl, &mut gcd_detector);
        assert_eq!(
            p0.casting_transition.drive_mode,
            TrackingDriveMode::GcdDriven
        );

        // 2. Trigger 2 MissedGcdSync transitions (steps 1 -> 2 -> 3) -> demotes to StepOnly!
        let mut last_sid = None;
        for (step, dur, prog, t1, t2) in [
            (
                2u16,
                u32::from(spec.max_durability) - 10,
                900u32,
                1_200u64,
                1_420u64,
            ),
            (
                3u16,
                u32::from(spec.max_durability) - 20,
                1800u32,
                1_800u64,
                2_020u64,
            ),
        ] {
            for ts in [t1, t2] {
                let g = gcd_detector
                    .as_mut()
                    .unwrap()
                    .observe_frame(&bright_frame, Some(u32::from(spec.max_cp)));
                let p = pl
                    .ingest_sample(
                        "mock",
                        "FFXIV",
                        mk_obs(step, dur, prog),
                        None,
                        Some(g),
                        1.0,
                        1.0,
                        (1371, 1000),
                        None,
                        SynthesisWindowRois::default(),
                        Some(true),
                        false,
                        None,
                        &cfg,
                        None,
                        ts,
                        None,
                    )
                    .expect("miss step");
                sync_gcd_detector_with_pipeline(&mut pl, &mut gcd_detector);
                if p.session_snapshot.session_id.is_some() {
                    last_sid = p.session_snapshot.session_id.clone();
                }
            }
        }
        assert!(pl.is_gcd_demoted_for_session());
        assert!(gcd_detector.as_ref().unwrap().is_demoted());
        let sid1 = last_sid.expect("active craft 1 sid");

        // 3. Continuous Active -> direct fresh `#1` new craft (WITHOUT closing window!)
        //    MUST complete in EXACTLY 2 frames (not 2x2 = 4 frames!), finalize Craft #1 as Aborted,
        //    enter Staging for Craft #2, AND clear HotbarGcdDetector::demoted!
        let obs_new1 = mk_obs(1, u32::from(spec.max_durability), 0);
        let g_n1 = gcd_detector
            .as_mut()
            .unwrap()
            .observe_frame(&bright_frame, Some(u32::from(spec.max_cp)));
        let p_n1 = pl
            .ingest_sample(
                "mock",
                "FFXIV",
                obs_new1.clone(),
                None,
                Some(g_n1),
                1.0,
                1.0,
                (1371, 1000),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                false,
                None,
                &cfg,
                None,
                2_400,
                None,
            )
            .expect("new craft frame 1");
        sync_gcd_detector_with_pipeline(&mut pl, &mut gcd_detector);
        assert_eq!(p_n1.session_snapshot.phase, SessionPhase::Crafting);
        assert!(p_n1.session_snapshot.has_started);
        assert!(p_n1.persist_ops.is_empty());

        let g_n2 = gcd_detector
            .as_mut()
            .unwrap()
            .observe_frame(&bright_frame, Some(u32::from(spec.max_cp)));
        let p_n2 = pl
            .ingest_sample(
                "mock",
                "FFXIV",
                obs_new1.clone(),
                None,
                Some(g_n2),
                1.0,
                1.0,
                (1371, 1000),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                false,
                None,
                &cfg,
                None,
                2_620,
                None,
            )
            .expect("new craft frame 2");
        sync_gcd_detector_with_pipeline(&mut pl, &mut gcd_detector);
        assert_eq!(
            p_n2.session_snapshot.phase,
            SessionPhase::Crafting,
            "continuous Crafting(db_opened=true) -> fresh #1 must switch to unstarted Crafting in exactly 2 frames"
        );
        assert!(!p_n2.session_snapshot.has_started);
        assert_eq!(p_n2.tracked_state.step, 1);
        assert!(matches!(
            p_n2.persist_ops.as_slice(),
            [SessionPersistOp::Finalize {
                session_id,
                outcome: craft_session::SessionTerminalKind::Aborted,
                ..
            }] if session_id == &sid1
        ));
        assert!(
            !pl.is_gcd_demoted_for_session(),
            "pipeline watchdog must reset on new craft"
        );
        assert!(
            !gcd_detector.as_ref().unwrap().is_demoted(),
            "HotbarGcdDetector::demoted must be cleared for next craft"
        );

        // 4. Warm up 2 bright frames on Craft #2 -> automatically recovers TrackingDriveMode::GcdDriven!
        let mut recovered_gcd_driven = false;
        for i in 0..3u64 {
            let g = gcd_detector
                .as_mut()
                .unwrap()
                .observe_frame(&bright_frame, Some(u32::from(spec.max_cp)));
            let p = pl
                .ingest_sample(
                    "mock",
                    "FFXIV",
                    obs_new1.clone(),
                    None,
                    Some(g),
                    1.0,
                    1.0,
                    (1371, 1000),
                    None,
                    SynthesisWindowRois::default(),
                    Some(true),
                    false,
                    None,
                    &cfg,
                    None,
                    3_000 + i * 220,
                    None,
                )
                .expect("warmup frame");
            sync_gcd_detector_with_pipeline(&mut pl, &mut gcd_detector);
            if p.casting_transition.drive_mode == TrackingDriveMode::GcdDriven {
                recovered_gcd_driven = true;
            }
        }
        assert!(
            recovered_gcd_driven,
            "next craft must automatically recover GcdDriven after prior-craft watchdog demotion"
        );
    }

    /// Regression test for the 17:01:46 live bug:
    /// After a Cosmic mission's final craft hits terminal completion (`1600/1600` Gold ->
    /// `SessionPhase::Finalized` -> `CosmicMissionState::Completed`), the dying `Synthesis`
    /// window can linger on screen for ~250ms before closing. Those lingering `Finalized`/terminal
    /// frames MUST NOT emit a phantom `CraftOpened(is_opening_step1=false)` that overwrites
    /// `CosmicMissionState::Completed` with `FallbackSingleCraft(MidCraftJoin)`.
    #[test]
    fn cosmic_completed_mission_lingering_finalized_frames_do_not_trigger_mid_craft_fallback() {
        let db = RecipeDatabase::global();
        let mission_id = 1524u16; // 重现加工强化建材 (2 crates, Gold = 1600, WVR 统一规格的强化纤维)
        let recipe_id = 38125u32;
        let mission = db
            .cosmic_mission(mission_id)
            .expect("embedded Cosmic mission 1524 must exist");
        assert_eq!(mission.gold_score, 1600);
        assert_eq!(mission.supply_count, 2);

        let (mut spec, mut cfg) = specialist_test_cfg();
        spec.recipe_id = Some(recipe_id);
        spec.name_cn = "统一规格的强化纤维".to_string();
        spec.max_progress = 12300;
        spec.max_quality = 2500;
        spec.max_durability = 60;
        spec.max_cp = 758;
        spec.job_level = 100;
        spec.recipe_level = 701;

        cfg.job = DoHJob::Wvr;
        cfg.experimental_cosmic_mission_mode = true;
        cfg.pinned_spec = Some(spec.clone());

        let mk_obs = |step: u16, dur: u32, prog: u32, qual: u32| SynthesisObservation {
            window_open: true,
            step: Some(step),
            durability: Some(ValuePair::new(dur, u32::from(spec.max_durability))),
            progress: Some(ValuePair::new(prog, spec.max_progress)),
            quality: Some(ValuePair::new(qual, spec.max_quality)),
            cp: Some(ValuePair::new(600, u32::from(spec.max_cp))),
            condition: Some(CraftCondition::Normal),
            crafter_level: Some(100),
            observed_buffs: Some(ObservedCraftingBuffs::confirmed_empty()),
            confidence: 0.99,
        };
        let mk_closed = || SynthesisObservation {
            window_open: false,
            step: None,
            durability: None,
            progress: None,
            quality: None,
            cp: None,
            condition: None,
            crafter_level: None,
            observed_buffs: None,
            confidence: 0.0,
        };

        let mut pl = LiveCopilotPipeline::new(spec.clone(), cfg.reset_seq);
        // 1. Arm via WKSMission board open (2f) -> close (2f)
        pl.ingest_cosmic_out_of_craft(true, None, DoHJob::Wvr, 1_000);
        pl.ingest_cosmic_out_of_craft(true, None, DoHJob::Wvr, 1_200);
        pl.ingest_cosmic_out_of_craft(false, None, DoHJob::Wvr, 1_400);
        pl.ingest_cosmic_out_of_craft(false, None, DoHJob::Wvr, 1_600);
        assert!(matches!(
            pl.cosmic_mission_machine().state(),
            craft_session::CosmicMissionState::ArmedFromMissionBoard {
                board_open: false,
                ..
            }
        ));

        let send_frame = |pl: &mut LiveCopilotPipeline, obs: SynthesisObservation, ts: u64| {
            pl.ingest_sample(
                "mock",
                "FFXIV",
                obs,
                None,
                None,
                1.0,
                1.0,
                (1920, 1080),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                false,
                None,
                &cfg,
                None,
                ts,
                None,
            )
            .expect("ingest sample")
        };

        let run_full_hq_craft =
            |pl: &mut LiveCopilotPipeline, t0: u64| -> (RuntimeSamplePayload, u64) {
                let mut t = t0;
                // Step 1 opening
                send_frame(pl, mk_obs(1, 60, 0, 0), t);
                t += 300;
                // Realistic multi-step HQ completion (each progress step <= +2100)
                for (step, dur, prog, qual) in [
                    (2u16, 55u32, 2100u32, 0u32),
                    (3, 50, 4200, 0),
                    (4, 45, 6300, 0),
                    (5, 40, 8400, 0),
                    (6, 35, 10500, 0),
                    (7, 25, 10500, 2500),
                ] {
                    send_frame(pl, mk_obs(step, dur, prog, qual), t);
                    t += 300;
                    send_frame(pl, mk_obs(step, dur, prog, qual), t);
                    t += 300;
                }
                // Terminal step 8: 2f step settle -> pending_terminal + 1f confirm -> Finalized
                send_frame(pl, mk_obs(8, 15, 12300, 2500), t);
                t += 300;
                send_frame(pl, mk_obs(8, 15, 12300, 2500), t);
                t += 300;
                let done = send_frame(pl, mk_obs(8, 15, 12300, 2500), t);
                t += 300;
                (done, t)
            };

        // 2. Run Craft #1 to Finalized + 3 lingering closing frames
        let (p_c1_done, mut ts) = run_full_hq_craft(&mut pl, 2_000);
        assert_eq!(p_c1_done.session_snapshot.phase, SessionPhase::Finalized);
        assert!(matches!(
            pl.cosmic_mission_machine().state(),
            craft_session::CosmicMissionState::Active(m)
                if m.mission_id == mission_id && m.crafts.len() == 1 && m.active_craft.is_none()
        ));
        // Linger 3 closing frames while Synthesis is still fading out: active_craft MUST stay None!
        for _ in 0..3 {
            send_frame(&mut pl, mk_obs(8, 15, 12300, 2500), ts);
            ts += 250;
            assert!(
                matches!(
                    pl.cosmic_mission_machine().state(),
                    craft_session::CosmicMissionState::Active(m) if m.active_craft.is_none()
                ),
                "lingering Finalized frame after Craft #1 must not emit phantom CraftOpened"
            );
        }
        // Close window (2f -> Idle)
        send_frame(&mut pl, mk_closed(), ts);
        ts += 250;
        send_frame(&mut pl, mk_closed(), ts);
        ts += 300;

        // 3. Run Craft #2 to Finalized -> Mission Completed 1600/1600 Gold!
        let (p_c2_done, mut ts) = run_full_hq_craft(&mut pl, ts);
        assert_eq!(p_c2_done.session_snapshot.phase, SessionPhase::Finalized);
        assert!(matches!(
            pl.cosmic_mission_machine().state(),
            craft_session::CosmicMissionState::Completed(c)
                if c.mission_id == mission_id
                    && c.estimated_score == 1600
                    && c.star_tier == craft_session::CosmicStarTier::Gold
                    && c.crafts.len() == 2
        ));

        // 4. Linger 3 closing Finalized frames (including a fade-out noisy frame with lower progress):
        //    MUST STAY Completed (Gold 1600/1600) and NEVER flip to FallbackSingleCraft(MidCraftJoin)!
        for (i, obs) in [
            mk_obs(8, 15, 12300, 2500),
            mk_obs(8, 15, 12300, 2500),
            mk_obs(8, 15, 9000, 2500),
        ]
        .into_iter()
        .enumerate()
        {
            let p = send_frame(&mut pl, obs, ts);
            ts += 250;
            assert!(
                matches!(
                    p.cosmic_mission_snapshot.state,
                    craft_session::CosmicMissionState::Completed(ref c)
                        if c.mission_id == mission_id
                            && c.estimated_score == 1600
                            && c.star_tier == craft_session::CosmicStarTier::Gold
                            && c.crafts.len() == 2
                ),
                "lingering Finalized closing frame #{i} must preserve Completed Gold state, got {:?}",
                p.cosmic_mission_snapshot.state
            );
        }
    }
}

#[cfg(test)]
mod publish_gating_tests {
    use super::*;
    use std::cell::Cell;
    use vision::{ObservedCraftingBuffs, SpecialistActionAvailability, ValuePair};

    fn mk_cfg(spec: ExpertRecipeSpec, specialist: bool) -> SharedWorkerConfig {
        let mut profile = CrafterProfile {
            level: 100,
            craftsmanship: 5300,
            control: 5100,
            cp: 680,
            manipulation: true,
            heart_and_soul: specialist,
            quick_innovation: specialist,
            food: None,
            potion: None,
            splendorous_good_bonus: false,
        };
        profile.set_specialist(specialist);
        SharedWorkerConfig {
            job: DoHJob::Crp,
            profile,
            pinned_spec: Some(spec),
            speed_preference: SpeedPreferenceMode::Manual(0.5),
            collectible_goal_mode: CollectibleGoalMode::default(),
            cosmic_duty_limit_enabled: false,
            cosmic_duty_per_craft_limit: 1,
            experimental_cosmic_mission_mode: false,
            cosmic_mission_finish_seq: 0,
            calibration: GeometryCalibration::default(),
            capture_backend_preference: CaptureBackendPreference::Auto,
            snapshot: None,
            snapshot_rev: 0,
            model_rev: 0,
            solver_rev: 0,
            reset_seq: 1,
            local_api: None,
            overlay: None,
        }
    }

    fn gcd(active: bool) -> HotbarGcdReading {
        HotbarGcdReading {
            gcd_active: active,
            dimmed_slots: if active { 6 } else { 0 },
            eligible_slots: 8,
            dimmed_ratio: if active { 0.75 } else { 0.0 },
            median_v_ratio: if active { 0.50 } else { 1.0 },
            baseline_ready: true,
            elapsed_ms: 0.4,
        }
    }

    fn mk_obs(
        spec: &ExpertRecipeSpec,
        step: u16,
        prog: u32,
        dur: u16,
        cp: u16,
        cond: CraftCondition,
        buffs: ObservedCraftingBuffs,
    ) -> SynthesisObservation {
        SynthesisObservation {
            window_open: true,
            step: Some(step),
            durability: Some(ValuePair::new(
                u32::from(dur),
                u32::from(spec.max_durability),
            )),
            progress: Some(ValuePair::new(prog, spec.max_progress)),
            quality: Some(ValuePair::new(0, spec.max_quality)),
            cp: Some(ValuePair::new(u32::from(cp), u32::from(spec.max_cp))),
            condition: Some(cond),
            crafter_level: Some(100),
            observed_buffs: Some(buffs),
            confidence: 0.96,
        }
    }

    fn feed(
        pl: &mut LiveCopilotPipeline,
        cfg: &SharedWorkerConfig,
        obs: SynthesisObservation,
        hotbar_gcd: Option<HotbarGcdReading>,
        hotbar_specialist: Option<HotbarSpecialistReading>,
        ts_ms: u64,
        on_solve: Option<&dyn Fn(u16)>,
    ) -> RuntimeSamplePayload {
        pl.ingest_sample_with_duty_specialist_and_step_alternatives(
            "mock",
            "FFXIV",
            obs,
            &[],
            None,
            hotbar_gcd,
            None,
            hotbar_specialist,
            1.0,
            1.0,
            (1920, 1080),
            None,
            SynthesisWindowRois::default(),
            Some(true),
            false,
            None,
            cfg,
            None,
            ts_ms,
            on_solve,
        )
        .expect("ingest")
    }

    #[test]
    fn post_gcd_wait_cap_prevents_relighting_old_a_and_restores_on_timeout() {
        let mut spec = damaged_waterway_component_preset(&CrafterProfile::default());
        spec.max_cp = 680;
        let cfg = mk_cfg(spec.clone(), false);
        let mut pl = LiveCopilotPipeline::new(spec.clone(), cfg.reset_seq);
        let empty = ObservedCraftingBuffs::confirmed_empty();
        let obs1 = mk_obs(
            &spec,
            1,
            0,
            spec.max_durability,
            680,
            CraftCondition::Normal,
            empty.clone(),
        );

        let p0 = feed(
            &mut pl,
            &cfg,
            obs1.clone(),
            Some(gcd(false)),
            None,
            1_000,
            None,
        );
        assert!(!p0.casting_transition.is_casting_transition);
        assert!(!should_burst_poll(true, &p0.casting_transition));

        // Slow settlement: stays extinguished inside 500ms cap, burst-polls at 90ms, never re-lights old A
        let p_cast = feed(
            &mut pl,
            &cfg,
            obs1.clone(),
            Some(gcd(true)),
            None,
            1_300,
            None,
        );
        assert!(p_cast.casting_transition.is_casting_transition);
        assert!(!should_burst_poll(true, &p_cast.casting_transition)); // Casting uses 220ms
        for ts in [2_000u64, 2_090, 2_270] {
            let pw = feed(
                &mut pl,
                &cfg,
                obs1.clone(),
                Some(gcd(false)),
                None,
                ts,
                None,
            );
            assert_eq!(
                pw.casting_transition.gate_phase,
                TurnGatePhase::PostGcdSettle
            );
            assert!(pw.casting_transition.is_casting_transition);
            assert!(should_burst_poll(true, &pw.casting_transition));
            assert!(pw.persist_ops.is_empty());
        }

        // Panel refreshes at +360ms (< 500ms) -> 2 consecutive quiet frames commit & light B once
        let obs2 = mk_obs(
            &spec,
            2,
            1_200,
            spec.max_durability - 10,
            674,
            CraftCondition::Good,
            ObservedCraftingBuffs {
                muscle_memory: 5,
                confidence: 0.98,
                ..Default::default()
            },
        );
        let p2a = feed(
            &mut pl,
            &cfg,
            obs2.clone(),
            Some(gcd(false)),
            None,
            2_360,
            None,
        );
        assert!(p2a.casting_transition.is_casting_transition);
        let p2b = feed(
            &mut pl,
            &cfg,
            obs2.clone(),
            Some(gcd(false)),
            None,
            2_450,
            None,
        );
        assert!(!p2b.casting_transition.is_casting_transition);
        assert!(!should_burst_poll(true, &p2b.casting_transition));
        assert_eq!(p2b.tracked_state.step, 2);
        let top1_s2 = p2b.solve_output.as_ref().expect("solved").recommendations[0].action;

        // Misclick non-crafting skill: >= 500ms unchanged -> restores Ready with 0 re-solves & 0 DB writes
        let _ = feed(
            &mut pl,
            &cfg,
            obs2.clone(),
            Some(gcd(true)),
            None,
            3_000,
            None,
        );
        let pw1 = feed(
            &mut pl,
            &cfg,
            obs2.clone(),
            Some(gcd(false)),
            None,
            3_500,
            None,
        );
        assert!(pw1.casting_transition.is_casting_transition);
        let pw2 = feed(
            &mut pl,
            &cfg,
            obs2.clone(),
            Some(gcd(false)),
            None,
            3_910,
            None,
        );
        assert!(pw2.casting_transition.is_casting_transition);
        let solves = Cell::new(0usize);
        let cb = |_: u16| solves.set(solves.get() + 1);
        let p_res = feed(
            &mut pl,
            &cfg,
            obs2,
            Some(gcd(false)),
            None,
            4_000,
            Some(&cb),
        );
        assert_eq!(p_res.casting_transition.gate_phase, TurnGatePhase::Settled);
        assert!(!p_res.casting_transition.is_casting_transition);
        assert!(!should_burst_poll(true, &p_res.casting_transition));
        assert!(p_res.persist_ops.is_empty());
        assert_eq!(solves.get(), 0);
        assert_eq!(
            p_res.solve_output.as_ref().expect("cached").recommendations[0].action,
            top1_s2
        );
    }

    #[test]
    fn semi_settled_waits_two_quiet_frames_and_500ms_cap_releases_oscillation() {
        let mut spec = damaged_waterway_component_preset(&CrafterProfile::default());
        spec.max_cp = 680;
        let cfg = mk_cfg(spec.clone(), false);
        let mut pl = LiveCopilotPipeline::new(spec.clone(), cfg.reset_seq);
        let empty = ObservedCraftingBuffs::confirmed_empty();
        let obs1 = mk_obs(
            &spec,
            1,
            0,
            spec.max_durability,
            680,
            CraftCondition::Normal,
            empty.clone(),
        );
        let _ = feed(
            &mut pl,
            &cfg,
            obs1.clone(),
            Some(gcd(false)),
            None,
            1_000,
            None,
        );
        let _ = feed(&mut pl, &cfg, obs1, Some(gcd(true)), None, 1_300, None);

        let solves = Cell::new(0usize);
        let cb = |_: u16| solves.set(solves.get() + 1);
        // Frame 1: step=2 updated, CP/orb/buff still stale (semi-settled)
        let obs_half = mk_obs(
            &spec,
            2,
            1_200,
            spec.max_durability - 10,
            680,
            CraftCondition::Normal,
            empty,
        );
        let ph = feed(
            &mut pl,
            &cfg,
            obs_half,
            Some(gcd(false)),
            None,
            2_000,
            Some(&cb),
        );
        assert!(ph.casting_transition.is_casting_transition);
        assert_eq!(solves.get(), 0);
        // Frame 2: CP/orb/buff finish updating -> quiet streak resets to 1, still extinguished
        let obs_full = mk_obs(
            &spec,
            2,
            1_200,
            spec.max_durability - 10,
            674,
            CraftCondition::Good,
            ObservedCraftingBuffs {
                muscle_memory: 5,
                confidence: 0.98,
                ..Default::default()
            },
        );
        let pf1 = feed(
            &mut pl,
            &cfg,
            obs_full.clone(),
            Some(gcd(false)),
            None,
            2_090,
            Some(&cb),
        );
        assert!(pf1.casting_transition.is_casting_transition);
        assert_eq!(solves.get(), 0);
        // Frame 3: 2nd identical frame -> commits & solves ONCE with full state
        let pf2 = feed(
            &mut pl,
            &cfg,
            obs_full.clone(),
            Some(gcd(false)),
            None,
            2_180,
            Some(&cb),
        );
        assert!(!pf2.casting_transition.is_casting_transition);
        assert_eq!(solves.get(), 1);
        assert_eq!(pf2.tracked_state.condition, CraftCondition::Good);
        assert_eq!(pf2.tracked_state.cp, 674);

        // Oscillating orb releases cleanly at 500ms cap
        let _ = feed(&mut pl, &cfg, obs_full, Some(gcd(true)), None, 3_000, None);
        let mut released_ms = None;
        for i in 0..8u64 {
            let cond = if i % 2 == 0 {
                CraftCondition::Normal
            } else {
                CraftCondition::Good
            };
            let obs_osc = mk_obs(
                &spec,
                3,
                1_200,
                spec.max_durability - 10,
                656,
                cond,
                ObservedCraftingBuffs {
                    muscle_memory: 4,
                    veneration: 4,
                    confidence: 0.98,
                    ..Default::default()
                },
            );
            let ts = 3_500 + i * 90;
            let p = feed(&mut pl, &cfg, obs_osc, Some(gcd(false)), None, ts, None);
            if !p.casting_transition.is_casting_transition {
                released_ms = Some(ts - 3_500);
                break;
            }
        }
        assert!(released_ms.is_some_and(|e| (500..=540).contains(&e)));
    }

    #[test]
    fn specialist_samples_in_post_gcd_settle_without_wasted_frame_and_step_only_recovers_noise() {
        let mut spec = damaged_waterway_component_preset(&CrafterProfile::default());
        spec.max_cp = 680;
        spec.specialist = true;
        let cfg = mk_cfg(spec.clone(), true);
        let mut pl = LiveCopilotPipeline::new(spec.clone(), cfg.reset_seq);
        let empty = ObservedCraftingBuffs::confirmed_empty();
        let obs1 = mk_obs(
            &spec,
            1,
            0,
            spec.max_durability,
            680,
            CraftCondition::Normal,
            empty.clone(),
        );

        let mk_avail =
            |action: ExpertAction, state: IconAvailabilityState| SpecialistActionAvailability {
                action,
                state,
                visible_slots: u8::from(state != IconAvailabilityState::Unknown),
                occluded_slots: 0,
                bright_slots: u8::from(state == IconAvailabilityState::Bright),
                disabled_slots: u8::from(state == IconAvailabilityState::Disabled),
                learned_baseline_slots: 0,
                v_ratio: Some(0.5),
                chroma_ratio: Some(0.5),
                state_gain: Some(0.5),
                veil_alpha: Some(0.0),
                confidence: 0.95,
            };
        let co_dim = HotbarSpecialistReading {
            careful_observation: mk_avail(
                ExpertAction::CarefulObservation,
                IconAvailabilityState::Disabled,
            ),
            heart_and_soul: mk_avail(ExpertAction::HeartAndSoul, IconAvailabilityState::Unknown),
            quick_innovation: mk_avail(
                ExpertAction::QuickInnovation,
                IconAvailabilityState::Unknown,
            ),
            trained_perfection: mk_avail(
                ExpertAction::TrainedPerfection,
                IconAvailabilityState::Unknown,
            ),
            tricks_of_the_trade: mk_avail(
                ExpertAction::TricksOfTheTrade,
                IconAvailabilityState::Unknown,
            ),
            gcd_suppressed: false,
            elapsed_ms: 0.3,
        };

        // Opening + Casting -> 3 consecutive bright-GCD dim frames (starting right in PostGcdSettle!)
        // commit CarefulObservation=0 on the 3rd frame without wasting an extra Settled frame.
        let _ = feed(
            &mut pl,
            &cfg,
            obs1.clone(),
            Some(gcd(false)),
            None,
            1_000,
            None,
        );
        let _ = feed(
            &mut pl,
            &cfg,
            obs1.clone(),
            Some(gcd(true)),
            None,
            1_300,
            None,
        );
        let obs2 = mk_obs(
            &spec,
            2,
            1_200,
            spec.max_durability - 10,
            674,
            CraftCondition::Normal,
            empty.clone(),
        );
        let p_g1 = feed(
            &mut pl,
            &cfg,
            obs2.clone(),
            Some(gcd(false)),
            Some(co_dim),
            1_600,
            None,
        );
        assert_eq!(p_g1.tracked_state.buffs.careful_observation_charges, 3);
        let p_g2 = feed(
            &mut pl,
            &cfg,
            obs2.clone(),
            Some(gcd(false)),
            Some(co_dim),
            1_690,
            None,
        );
        assert_eq!(p_g2.tracked_state.buffs.careful_observation_charges, 3);
        let p_g3 = feed(
            &mut pl,
            &cfg,
            obs2,
            Some(gcd(false)),
            Some(co_dim),
            1_910,
            None,
        );
        assert_eq!(p_g3.tracked_state.buffs.careful_observation_charges, 0);

        // StepOnly: 1st-frame change extinguishes & bursts 90ms; noise fallback restores Ready with 0 re-solves
        let mut pl_so = LiveCopilotPipeline::new(spec.clone(), cfg.reset_seq);
        let ps0 = feed(&mut pl_so, &cfg, obs1.clone(), None, None, 1_000, None);
        assert!(!ps0.casting_transition.is_casting_transition);
        assert_eq!(
            compute_worker_poll_interval_ms_with_burst(
                true,
                true,
                true,
                should_burst_poll(true, &ps0.casting_transition)
            ),
            220
        );

        let solves = Cell::new(0usize);
        let cb = |_: u16| solves.set(solves.get() + 1);
        let obs_glitch = mk_obs(
            &spec,
            2,
            0,
            spec.max_durability,
            680,
            CraftCondition::Normal,
            empty.clone(),
        );
        let pg1 = feed(&mut pl_so, &cfg, obs_glitch, None, None, 1_220, Some(&cb));
        assert!(pg1.casting_transition.is_casting_transition);
        assert_eq!(
            compute_worker_poll_interval_ms_with_burst(
                true,
                true,
                true,
                should_burst_poll(true, &pg1.casting_transition)
            ),
            90
        );
        let pg2 = feed(&mut pl_so, &cfg, obs1.clone(), None, None, 1_310, Some(&cb));
        assert!(!pg2.casting_transition.is_casting_transition);
        assert_eq!(solves.get(), 0);
        assert_eq!(
            compute_worker_poll_interval_ms_with_burst(
                true,
                true,
                true,
                should_burst_poll(true, &pg2.casting_transition)
            ),
            220
        );

        // StepOnly genuine 2-frame step advance extinguishes on frame 1, solves once on frame 2
        let obs_s2 = mk_obs(
            &spec,
            2,
            1_200,
            spec.max_durability - 10,
            674,
            CraftCondition::Good,
            empty,
        );
        let pr1 = feed(
            &mut pl_so,
            &cfg,
            obs_s2.clone(),
            None,
            None,
            2_000,
            Some(&cb),
        );
        assert!(pr1.casting_transition.is_casting_transition);
        assert!(should_burst_poll(true, &pr1.casting_transition));
        let pr2 = feed(&mut pl_so, &cfg, obs_s2, None, None, 2_090, Some(&cb));
        assert!(!pr2.casting_transition.is_casting_transition);
        assert!(!should_burst_poll(true, &pr2.casting_transition));
        assert_eq!(solves.get(), 1);
    }

    #[test]
    fn heart_and_soul_hotbar_invariants_bright_and_tricks_disabled_heal_sticky_active() {
        use vision::{
            BuffSlotLayout, CraftingBuffKind, HotbarSpecialistReading, IconAvailabilityState,
            ObservedBuffSlot, ObservedCraftingBuffs, SpecialistActionAvailability,
        };

        let mut spec = damaged_waterway_component_preset(&CrafterProfile::default());
        spec.max_cp = 680;
        spec.specialist = true;
        spec.job_level = 100;
        let cfg = mk_cfg(spec.clone(), true);
        let mut pl = LiveCopilotPipeline::new(spec.clone(), cfg.reset_seq);

        let mk_avail =
            |action: ExpertAction, state: IconAvailabilityState| SpecialistActionAvailability {
                action,
                state,
                visible_slots: u8::from(state != IconAvailabilityState::Unknown),
                occluded_slots: 0,
                bright_slots: u8::from(state == IconAvailabilityState::Bright),
                disabled_slots: u8::from(state == IconAvailabilityState::Disabled),
                learned_baseline_slots: 0,
                v_ratio: Some(if state == IconAvailabilityState::Bright {
                    1.0
                } else {
                    0.5
                }),
                chroma_ratio: Some(if state == IconAvailabilityState::Bright {
                    1.0
                } else {
                    0.5
                }),
                state_gain: Some(if state == IconAvailabilityState::Bright {
                    1.0
                } else {
                    0.5
                }),
                veil_alpha: Some(0.0),
                confidence: 0.95,
            };
        let mk_reading =
            |hs: IconAvailabilityState, tot: IconAvailabilityState| HotbarSpecialistReading {
                careful_observation: mk_avail(
                    ExpertAction::CarefulObservation,
                    IconAvailabilityState::Unknown,
                ),
                heart_and_soul: mk_avail(ExpertAction::HeartAndSoul, hs),
                quick_innovation: mk_avail(
                    ExpertAction::QuickInnovation,
                    IconAvailabilityState::Unknown,
                ),
                trained_perfection: mk_avail(
                    ExpertAction::TrainedPerfection,
                    IconAvailabilityState::Unknown,
                ),
                tricks_of_the_trade: mk_avail(ExpertAction::TricksOfTheTrade, tot),
                gcd_suppressed: false,
                elapsed_ms: 0.2,
            };

        let mut s9 = ExpertState::initial(&spec);
        s9.step = 9;
        s9.progress = 3_200;
        s9.quality = 1_276;
        s9.durability = 55;
        s9.cp = 496;
        s9.condition = CraftCondition::Normal;
        s9.buffs.inner_quiet = 3;
        s9.buffs.heart_and_soul_active = true;
        s9.buffs.heart_and_soul_available = false;

        let obs_normal = SynthesisObservation {
            window_open: true,
            step: Some(9),
            durability: Some(ValuePair::new(55, u32::from(spec.max_durability))),
            progress: Some(ValuePair::new(3_200, spec.max_progress)),
            quality: Some(ValuePair::new(1_276, spec.max_quality)),
            cp: Some(ValuePair::new(496, u32::from(spec.max_cp))),
            condition: Some(CraftCondition::Normal),
            crafter_level: Some(100),
            observed_buffs: None,
            confidence: 0.95,
        };

        // Case A: HeartAndSoul == Bright for 3 frames clears sticky heart_and_soul_active and restores available=true
        pl.tracker
            .sync_from_snapshot(spec.clone(), s9, Vec::new(), true, None);
        pl.turn_gate = TurnGatePhase::Settled;
        let hs_bright = mk_reading(
            IconAvailabilityState::Bright,
            IconAvailabilityState::Unknown,
        );
        for i in 0..2u64 {
            let p = feed(
                &mut pl,
                &cfg,
                obs_normal.clone(),
                Some(gcd(false)),
                Some(hs_bright),
                1_000 + i * 100,
                None,
            );
            assert!(p.tracked_state.buffs.heart_and_soul_active);
        }
        let p3 = feed(
            &mut pl,
            &cfg,
            obs_normal.clone(),
            Some(gcd(false)),
            Some(hs_bright),
            1_200,
            None,
        );
        assert!(
            !p3.tracked_state.buffs.heart_and_soul_active,
            "HeartAndSoul == Bright must clear sticky heart_and_soul_active"
        );
        assert!(
            p3.tracked_state.buffs.heart_and_soul_available,
            "HeartAndSoul == Bright must restore heart_and_soul_available"
        );

        // Case B: TricksOfTheTrade == Disabled on Normal orb for 3 Settled frames falsifies heart_and_soul_active
        pl.tracker
            .sync_from_snapshot(spec.clone(), s9, Vec::new(), true, None);
        pl.turn_gate = TurnGatePhase::Settled;
        let tot_disabled = mk_reading(
            IconAvailabilityState::Unknown,
            IconAvailabilityState::Disabled,
        );
        for i in 0..2u64 {
            let p = feed(
                &mut pl,
                &cfg,
                obs_normal.clone(),
                Some(gcd(false)),
                Some(tot_disabled),
                2_000 + i * 100,
                None,
            );
            assert!(p.tracked_state.buffs.heart_and_soul_active);
        }
        let p_tot3 = feed(
            &mut pl,
            &cfg,
            obs_normal.clone(),
            Some(gcd(false)),
            Some(tot_disabled),
            2_300,
            None,
        );
        assert!(
            !p_tot3.tracked_state.buffs.heart_and_soul_active,
            "TricksOfTheTrade == Disabled on Normal orb must clear sticky heart_and_soul_active"
        );
        assert!(
            !p_tot3.tracked_state.buffs.heart_and_soul_available,
            "TricksOfTheTrade == Disabled must NOT restore heart_and_soul_available"
        );

        // Case C: TricksOfTheTrade == Disabled on Good orb must NOT clear heart_and_soul_active
        let mut s9_good = s9;
        s9_good.condition = CraftCondition::Good;
        let obs_good = SynthesisObservation {
            condition: Some(CraftCondition::Good),
            ..obs_normal.clone()
        };
        pl.tracker
            .sync_from_snapshot(spec.clone(), s9_good, Vec::new(), true, None);
        pl.turn_gate = TurnGatePhase::Settled;
        for i in 0..4u64 {
            let p = feed(
                &mut pl,
                &cfg,
                obs_good.clone(),
                Some(gcd(false)),
                Some(tot_disabled),
                3_000 + i * 100,
                None,
            );
            assert!(
                p.tracked_state.buffs.heart_and_soul_active,
                "Good orb must not allow TricksOfTheTrade == Disabled to clear heart_and_soul_active"
            );
        }

        // Case D: detect_settled_state_divergence & has_same_step_panel_change detect true -> false
        // when observed_buffs has complete identities (only InnerQuiet with value=None).
        let mut iq_only = ObservedCraftingBuffs {
            unrecognized_slots: 0,
            confidence: 0.55,
            ..Default::default()
        };
        iq_only.apply_slot(ObservedBuffSlot {
            row: 0,
            col: 0,
            kind: CraftingBuffKind::InnerQuiet,
            label_cn: "内静".to_string(),
            value: None,
            name_score: 0.85,
            value_confidence: 0.0,
            layout: BuffSlotLayout::default_at(0, 0),
        });
        assert!(!iq_only.is_high_confidence());
        assert!(iq_only.has_complete_identities());
        let obs_iq_only = SynthesisObservation {
            observed_buffs: Some(iq_only),
            ..obs_normal
        };
        assert!(
            detect_settled_state_divergence(&s9, &obs_iq_only, &obs_iq_only).is_some(),
            "detect_settled_state_divergence must detect heart_and_soul_active true -> false via has_complete_identities()"
        );
        assert!(
            has_same_step_panel_change(&s9, &obs_iq_only),
            "has_same_step_panel_change must detect heart_and_soul_active true -> false via has_complete_identities()"
        );
    }
}
