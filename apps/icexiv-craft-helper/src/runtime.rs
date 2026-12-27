//! Real background read-only capture, `.DAT` hot-reload, vision, state-tracking,
//! and `RL-PUCT` (`ExpertOnlineSolver`) runtime pipeline for `icexiv-craft-helper`.
//!
//! Strictly 100% read-only: zero keyboard/mouse input injection.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use craft_rl::{
    ExpertOnlineSolver, ExpertSolveOutput, ExpertSolverConfig, ExpertSolverEngine,
    MlpPolicyValueEvaluator, SpeedPreferenceMode,
};
use craft_session::{
    ExpertStateTracker, LimitsDecision, RecipeLimitsStabilizer,
    identify_recipe_from_limits_with_layout,
};
use craft_sim::{
    CraftCondition, CraftSessionOutcome, CrafterProfile, DoHJob, ExpertAction, ExpertRecipeSpec,
    ExpertState, STANDARD_CONDITIONS_FLAG, conditions_flag_for_rlvl,
    damaged_waterway_component_preset, infer_closed_session_outcome, terminal_winrate,
};
use ffprofile::{FfxivProfileSnapshot, GeometryCalibration, PixelRect};
use local_api::LocalApiServer;
use platform::{
    CaptureBackendPreference, PlatformError, default_window_capturer_with_config,
    default_window_capturer_with_preference,
};
use rl_models::ActiveModelStore;
use telemetry::{
    HistoryStep, HistoryTopAction, TelemetryOutcomeStatus, TelemetryRecipeInfo, encode_buffs_mask,
    unix_now_secs, unix_timestamp_ms,
};
use vision::{
    CharacterStatsReader, CharacterStatsReading, ConditionClassification, CraftingBuffKind,
    ExpBarReader, ExpBarReading, HotbarGcdDetector, HotbarGcdReading, SkillDispatchTable,
    SynthesisFrameReader, SynthesisLayoutKind, SynthesisObservation, SynthesisWindowRois,
};

use crate::app_meta::{app_platform_host_config, ffxiv_window_selector};

/// Bitmask covering only *active* crafting buff bits in `encode_buffs_mask`
/// (excludes static availability/charge bits like `trained_perfection_available`,
/// `heart_and_soul_available`, `quick_innovation_available`, and
/// `careful_observation_charges` that change when toggling the UI specialist checkbox
/// before any crafting skill is actually executed).
pub(crate) const ACTIVE_BUFFS_BITS_MASK: u64 =
    ((1u64 << 30) - 1) | (1u64 << 31) | (1u64 << 33) | (0x7u64 << 38);

/// Canonical deduplication key for recorded crafting steps, capturing both numeric state
/// and same-step 0-CP specialist skill effects (buffs, condition, inferred action).
pub(crate) type HistoryStepKey = (
    u16,
    u32,
    u32,
    u16,
    u16,
    CraftCondition,
    u64,
    Option<ExpertAction>,
);

/// Opening state snapshot captured when a synthesis window first appears at step #1,
/// used to detect genuine crafting actions relative to the initial state (including HQ
/// starting quality and non-food max CP).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CraftOpeningBaseline {
    pub progress: u32,
    pub quality: u32,
    pub durability: u16,
    pub cp: u16,
    pub active_buffs_mask: u64,
}

impl CraftOpeningBaseline {
    pub fn from_state(st: &ExpertState) -> Self {
        Self {
            progress: st.progress,
            quality: st.quality,
            durability: st.durability,
            cp: st.cp,
            active_buffs_mask: encode_buffs_mask(&st.buffs, st.steady_hand_left)
                & ACTIVE_BUFFS_BITS_MASK,
        }
    }

    /// Keep opening baseline CP synchronized when `spec.max_cp` locks to the observed full CP
    /// on an opening frame (e.g. player opened a craft without food so CP is 664/664).
    pub fn sync_opening_full_cp(&mut self, st: &ExpertState, spec: &ExpertRecipeSpec) {
        if st.step <= 1 && st.cp == spec.max_cp {
            self.cp = st.cp;
        }
    }
}

/// Returns `true` iff the player has genuinely started crafting (executed at least one
/// crafting action, joined mid-craft at `step >= 2` with consistent non-opening state,
/// or activated a 0-step specialist buff relative to the opening baseline).
///
/// Crucially, at `step <= 1`, raw `progress > 0`, `quality > 0`, or CP jitter alone are
/// NEVER treated as started because OCR noise on step #1 (e.g. `0/4500` misread as `2/6522`
/// or CP jitter `664 -> 12`) must never create phantom 1-step rows in `history.db`.
pub(crate) fn has_craft_action_started(
    st: &ExpertState,
    spec: &ExpertRecipeSpec,
    inferred_action: Option<ExpertAction>,
    baseline: Option<CraftOpeningBaseline>,
) -> bool {
    let active_buffs = encode_buffs_mask(&st.buffs, st.steady_hand_left) & ACTIVE_BUFFS_BITS_MASK;
    if inferred_action.is_some() {
        return true;
    }

    if st.step <= 1 {
        // At step #1 in FF14, only 0-step specialist buffs (Heart and Soul / Quick Innovation)
        // can legitimately activate before step advances to #2.
        if active_buffs != 0 && baseline.is_none_or(|b| active_buffs != b.active_buffs_mask) {
            return true;
        }
        return false;
    }

    // `step >= 2`: genuine mid-craft progress, durability consumption, active buff, terminal,
    // or consistent state change relative to the step #1 opening baseline.
    if st.is_terminal(spec)
        || st.progress > 0
        || (spec.max_durability > 0 && st.durability < spec.max_durability)
        || active_buffs != 0
    {
        return true;
    }
    match baseline {
        None => true,
        Some(base) => {
            st.progress > base.progress
                || st.quality > base.quality
                || st.durability < base.durability
                || (st.cp < base.cp && st.cp < spec.max_cp)
                || active_buffs != base.active_buffs_mask
        }
    }
}

/// Consecutive closed-window frames before clearing unstarted/terminal cached recommendations.
pub(crate) const CLOSED_WINDOW_CLEAR_STREAK: u8 = 3;
/// Grace period (ms) before finalizing an active mid-craft session as `Aborted` when the
/// synthesis panel temporarily disappears (e.g. being dragged in-game or occluded), preventing
/// premature abort and session splitting.
pub(crate) const MID_CRAFT_LOST_GRACE_MS: u64 = 4_500;
/// Safety timeout for dual-signal casting/GCD tear-prevention gate (ms).
const CASTING_GATE_TIMEOUT_MS: u64 = 3_200;
/// Plausible single-skill CP expenditure bounds for Signal B tear gate (min 6 CP for
/// Muscle Memory / Reflect; max 112 CP for Immaculate Mend, with small margin to 120 CP).
const MIN_SIGNAL_B_CP_SPEND: i64 = 6;
const MAX_SIGNAL_B_CP_SPEND: i64 = 120;
/// `.DAT` / `FFXIV.cfg` `mtime` hot-reload interval.
const DAT_MTIME_POLL_INTERVAL: Duration = Duration::from_secs(2);
/// Background capture polling interval.
const CAPTURE_POLL_INTERVAL_MS: u64 = 220;
/// Idle background Character window (`C`) stats OCR polling interval.
const CHARACTER_STATS_POLL_INTERVAL: Duration = Duration::from_millis(500);
/// Window reconnect retry interval when FF14 is not yet open.
const RECONNECT_RETRY_MS: u64 = 1_500;

/// Terminal crafting session payload emitted when a craft reaches a terminal/closed end.
#[derive(Debug, Clone)]
pub struct LiveCraftTerminalEvent {
    pub recipe_name: String,
    pub recipe: TelemetryRecipeInfo,
    pub max_progress: u32,
    pub max_quality: u32,
    pub target_quality: Option<u32>,
    pub max_durability: u16,
    pub started_at: i64,
    pub ended_at: i64,
    pub steps: Vec<HistoryStep>,
    pub status: TelemetryOutcomeStatus,
    pub final_progress: u32,
    pub final_quality: u32,
    pub total_steps: u16,
}

impl LiveCraftTerminalEvent {
    /// Returns `true` iff this session contains at least one genuine crafting action
    /// (step >= 2, inferred action, active crafting buff, or real multi-step terminal).
    /// Step #1 OCR noise (e.g. `progress = 2` with 0 real actions) is rejected.
    pub fn has_crafting_activity(&self) -> bool {
        if self.total_steps >= 2 {
            return true;
        }
        if matches!(
            self.status,
            TelemetryOutcomeStatus::Completed | TelemetryOutcomeStatus::Broken
        ) && (self.steps.len() >= 2
            || self.steps.iter().any(|s| {
                s.step >= 2
                    || s.inferred_action.is_some()
                    || (self.max_durability > 0 && s.durability < self.max_durability)
            }))
        {
            return true;
        }
        self.steps.iter().any(|s| {
            s.step >= 2
                || s.inferred_action.is_some()
                || (s.buffs_mask & ACTIVE_BUFFS_BITS_MASK) != 0
        })
    }
}

type CraftEndedCallback = Box<dyn FnMut(LiveCraftTerminalEvent) + Send>;

/// Dual-signal casting/GCD transition tear-prevention diagnostics.
#[derive(Debug, Clone, Default)]
pub struct CastingTransitionDiag {
    pub is_casting_transition: bool,
    pub badge_detail: Option<String>,
}

/// 2-frame debouncer for `_Exp` DoH job and level auto-switching.
#[derive(Debug, Default, Clone)]
pub struct ExpJobLevelDebouncer {
    pending_job: Option<DoHJob>,
    job_streak: u8,
    pending_level: Option<(DoHJob, u8)>,
    level_streak: u8,
}

impl ExpJobLevelDebouncer {
    pub fn observe(&mut self, reading: &ExpBarReading) -> Option<(DoHJob, Option<u8>)> {
        let Some(job) = reading.job else {
            self.pending_job = None;
            self.job_streak = 0;
            self.pending_level = None;
            self.level_streak = 0;
            return None;
        };

        if self.pending_job == Some(job) {
            self.job_streak = self.job_streak.saturating_add(1);
        } else {
            self.pending_job = Some(job);
            self.job_streak = 1;
        }

        let stable_level = match reading.level {
            Some(lv) if (1..=100).contains(&lv) => {
                if self.pending_level == Some((job, lv)) {
                    self.level_streak = self.level_streak.saturating_add(1);
                } else {
                    self.pending_level = Some((job, lv));
                    self.level_streak = 1;
                }
                (self.level_streak >= 2).then_some(lv)
            }
            _ => {
                self.pending_level = None;
                self.level_streak = 0;
                None
            }
        };

        (self.job_streak >= 2).then_some((job, stable_level))
    }
}

/// 2-frame debouncer for background automatic `Character` (`C`) stats OCR synchronization.
#[derive(Debug, Default, Clone)]
pub struct CharacterStatsDebouncer {
    pending: Option<(DoHJob, u16, u16, u16)>,
    streak: u8,
    last_emitted: Option<(DoHJob, u16, u16, u16)>,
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

    /// Observe a single `CharacterStatsReading` for `(job, level)`.
    /// Requires 2 consecutive identical valid readings passing level-aware sanity checks.
    pub fn observe(
        &mut self,
        job: DoHJob,
        level: u8,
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
        if validate_character_stats_for_level(level, craft, ctrl, cp).is_err() {
            self.reset_pending();
            return None;
        }

        let key = (job, craft, ctrl, cp);
        if self.pending == Some(key) {
            self.streak = self.streak.saturating_add(1);
        } else {
            self.pending = Some(key);
            self.streak = 1;
        }

        if self.streak >= 2 && self.last_emitted != Some(key) {
            self.last_emitted = Some(key);
            return Some(CharacterStatsSyncResult {
                craftsmanship: craft,
                control: ctrl,
                max_cp: cp,
                confidence: reading.confidence,
            });
        }
        None
    }
}

/// Live worker config shared cleanly between UI main thread and capture/solver thread.
#[derive(Clone)]
pub struct SharedWorkerConfig {
    pub job: DoHJob,
    pub profile: CrafterProfile,
    pub pinned_spec: Option<ExpertRecipeSpec>,
    pub speed_preference: SpeedPreferenceMode,
    pub calibration: GeometryCalibration,
    pub capture_backend_preference: CaptureBackendPreference,
    pub snapshot: Option<FfxivProfileSnapshot>,
    pub snapshot_rev: u64,
    pub model_rev: u64,
    pub solver_rev: u64,
    pub reset_seq: u64,
    pub local_api: Option<Arc<LocalApiServer>>,
}

/// Complete sampled frame + tracker + solver payload emitted by the background worker.
#[derive(Debug, Clone)]
pub struct RuntimeSamplePayload {
    pub backend_name: String,
    #[allow(dead_code)]
    pub window_title: String,
    pub capture_ms: f32,
    #[allow(dead_code)]
    pub read_ms: f32,
    pub frame_size: (u32, u32),
    pub buffer_to_game_scale: f32,
    pub target_is_foreground: bool,
    pub observation: SynthesisObservation,
    #[allow(dead_code)]
    pub condition_classification: Option<ConditionClassification>,
    pub exp_bar: ExpBarReading,
    pub synthesis_window_rect: Option<PixelRect>,
    pub synthesis_relocation_offset: (f32, f32),
    pub synthesis_rois: SynthesisWindowRois,
    pub character_panel_open: bool,
    pub spec: ExpertRecipeSpec,
    pub tracked_state: ExpertState,
    pub solve_output: Option<ExpertSolveOutput>,
    #[allow(dead_code)]
    pub solve_step: Option<u16>,
    pub casting_transition: CastingTransitionDiag,
    pub dat_reloaded: bool,
    pub reloaded_snapshot: Option<FfxivProfileSnapshot>,
    pub physics_residual_ok: bool,
    pub splendorous_good_detected: bool,
    pub inferred_action: Option<ExpertAction>,
    pub finished_session: Option<(CraftSessionOutcome, ExpertState)>,
    pub terminal_event: Option<LiveCraftTerminalEvent>,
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
    Sampled(Box<RuntimeSamplePayload>),
    Error(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SettledCraftAnchor {
    step: u16,
    cp: u32,
    condition: Option<CraftCondition>,
    heart_and_soul_active: bool,
    innovation: u8,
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
    is_expert: bool,
    specialist: bool,
    splendorous_good_bonus: bool,
    quality_tiers: [u32; 3],
    utility_weight_bits: [u32; 4],
    solver_engine: ExpertSolverEngine,
    speed_pref_bits: (bool, u32),
    model_rev: u64,
    solver_rev: u64,
}

struct CachedOnlineSolver {
    engine: ExpertSolverEngine,
    model_rev: u64,
    budget_ms: u64,
    speed_sig: (bool, u32),
    solver: ExpertOnlineSolver,
}

/// Headlessly unit-testable capture-observation -> tracker -> casting-gate -> RL-PUCT solver pipeline.
pub struct LiveCopilotPipeline {
    tracker: ExpertStateTracker,
    limits_stabilizer: RecipeLimitsStabilizer,
    cached_solver: Option<CachedOnlineSolver>,
    cached_solve: Option<ExpertSolveOutput>,
    cached_solve_step: Option<u16>,
    closed_streak: u8,
    closed_since_ts_ms: Option<u64>,
    last_reset_seq: u64,
    last_solve_cfg_sig: Option<SolveConfigSignature>,
    settled_anchor: Option<SettledCraftAnchor>,
    casting_gate_since_ms: Option<u64>,
    gate_suppressed_until_clear: bool,
    need_gcd_baseline_reset: bool,
    recent_casting_ts_ms: Option<u64>,
    active_session_seen: bool,
    active_session_started: bool,
    active_opening_baseline: Option<CraftOpeningBaseline>,
    active_recipe_sig: Option<(Option<u32>, u32, u32, u16)>,
    terminal_finalized_in_window: bool,
    active_telemetry_recipe: Option<TelemetryRecipeInfo>,
    active_recipe_name: String,
    active_max_progress: u32,
    active_max_quality: u32,
    active_target_quality: Option<u32>,
    active_max_durability: u16,
    active_session_start_ts_ms: Option<u64>,
    active_session_started_at: i64,
    recorded_steps: Vec<HistoryStep>,
    last_recorded_step_key: Option<HistoryStepKey>,
}

impl LiveCopilotPipeline {
    pub fn new(init_spec: ExpertRecipeSpec, init_reset_seq: u64) -> Self {
        Self {
            tracker: ExpertStateTracker::new(init_spec),
            limits_stabilizer: RecipeLimitsStabilizer::new(),
            cached_solver: None,
            cached_solve: None,
            cached_solve_step: None,
            closed_streak: 0,
            closed_since_ts_ms: None,
            last_reset_seq: init_reset_seq,
            last_solve_cfg_sig: None,
            settled_anchor: None,
            casting_gate_since_ms: None,
            gate_suppressed_until_clear: false,
            need_gcd_baseline_reset: false,
            recent_casting_ts_ms: None,
            active_session_seen: false,
            active_session_started: false,
            active_opening_baseline: None,
            active_recipe_sig: None,
            terminal_finalized_in_window: false,
            active_telemetry_recipe: None,
            active_recipe_name: String::new(),
            active_max_progress: 0,
            active_max_quality: 0,
            active_target_quality: None,
            active_max_durability: 0,
            active_session_start_ts_ms: None,
            active_session_started_at: 0,
            recorded_steps: Vec::new(),
            last_recorded_step_key: None,
        }
    }

    pub fn take_need_gcd_baseline_reset(&mut self) -> bool {
        std::mem::take(&mut self.need_gcd_baseline_reset)
    }

    fn reset_solver_search_cache(&self) {
        if let Some(entry) = &self.cached_solver {
            entry.solver.reset_search_cache();
        }
    }

    fn clear_casting_gate(&mut self, request_gcd_reset: bool) {
        self.settled_anchor = None;
        self.casting_gate_since_ms = None;
        self.gate_suppressed_until_clear = false;
        if request_gcd_reset {
            self.need_gcd_baseline_reset = true;
        }
    }

    fn build_telemetry_recipe(spec: &ExpertRecipeSpec) -> TelemetryRecipeInfo {
        TelemetryRecipeInfo {
            recipe_id: spec.recipe_id,
            rlvl: spec.recipe_level,
            conditions_flag: conditions_flag_for_rlvl(spec.recipe_level)
                .unwrap_or(STANDARD_CONDITIONS_FLAG),
            is_expert: spec.is_expert,
            is_collectable: spec.target_quality.is_some() || spec.quality_tiers[0] > 0,
            splendorous_175: spec.splendorous_good_bonus,
            cosmic_steady_hand_charges: spec.stellar_steady_hand_charges,
        }
    }

    fn finalize_telemetry_event(
        &mut self,
        outcome: CraftSessionOutcome,
        final_st: &ExpertState,
    ) -> Option<LiveCraftTerminalEvent> {
        let started = self.active_session_started;
        let recipe = self.active_telemetry_recipe.take()?;
        let steps = std::mem::take(&mut self.recorded_steps);
        self.last_recorded_step_key = None;
        self.active_session_start_ts_ms = None;
        self.active_session_started = false;
        self.active_opening_baseline = None;
        self.active_recipe_sig = None;
        if steps.is_empty()
            || (!started && matches!(outcome, CraftSessionOutcome::AbortedOrUnknown))
        {
            return None;
        }
        let status = match outcome {
            CraftSessionOutcome::Completed => TelemetryOutcomeStatus::Completed,
            CraftSessionOutcome::Failed => TelemetryOutcomeStatus::Broken,
            CraftSessionOutcome::AbortedOrUnknown => TelemetryOutcomeStatus::Aborted,
        };
        let ended_at = unix_now_secs();
        let started_at = if self.active_session_started_at > 0 {
            self.active_session_started_at
        } else {
            ended_at
        };
        Some(LiveCraftTerminalEvent {
            recipe_name: std::mem::take(&mut self.active_recipe_name),
            recipe,
            max_progress: self.active_max_progress,
            max_quality: self.active_max_quality,
            target_quality: self.active_target_quality,
            max_durability: self.active_max_durability,
            started_at,
            ended_at,
            steps,
            status,
            final_progress: final_st.progress,
            final_quality: final_st.quality,
            total_steps: final_st.step,
        })
    }

    #[allow(clippy::too_many_arguments)]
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
        exp_bar: ExpBarReading,
        dat_reloaded: bool,
        reloaded_snapshot: Option<FfxivProfileSnapshot>,
        cfg: &SharedWorkerConfig,
        rl_model: Option<Arc<MlpPolicyValueEvaluator>>,
        ts_ms: u64,
        on_solve_start: Option<&dyn Fn(u16)>,
    ) -> Result<RuntimeSamplePayload, String> {
        let mut forced_resolve = false;
        if cfg.reset_seq != self.last_reset_seq {
            self.last_reset_seq = cfg.reset_seq;
            self.tracker.reset();
            self.limits_stabilizer.clear();
            self.reset_solver_search_cache();
            self.cached_solve = None;
            self.cached_solve_step = None;
            self.closed_streak = 0;
            self.closed_since_ts_ms = None;
            self.last_solve_cfg_sig = None;
            self.recent_casting_ts_ms = None;
            self.active_session_seen = false;
            self.active_session_started = false;
            self.active_opening_baseline = None;
            self.active_recipe_sig = None;
            self.terminal_finalized_in_window = false;
            self.active_telemetry_recipe = None;
            self.active_recipe_name.clear();
            self.active_session_start_ts_ms = None;
            self.recorded_steps.clear();
            self.last_recorded_step_key = None;
            self.clear_casting_gate(true);
            forced_resolve = true;
        }

        let layout_kind = SynthesisLayoutKind::from_rois(&synthesis_rois, obs.window_open);

        if !obs.window_open {
            self.closed_streak = self.closed_streak.saturating_add(1);
            let closed_since = *self.closed_since_ts_ms.get_or_insert(ts_ms);
            let closed_elapsed_ms = ts_ms.saturating_sub(closed_since);
            let mut finished_session = None;
            let mut terminal_event = None;
            let pre_close_state = *self.tracker.state();
            let pre_close_spec = self.tracker.spec().clone();
            let pre_close_top1 = self
                .cached_solve
                .as_ref()
                .and_then(|s| s.recommendations.first())
                .map(|r| r.action);
            let had_recent_casting = self
                .recent_casting_ts_ms
                .is_some_and(|t| ts_ms.saturating_sub(t) <= 6_000);

            let mut tracked_state_out = *self.tracker.state();
            if self.closed_streak >= CLOSED_WINDOW_CLEAR_STREAK {
                let (outcome, inferred_st) =
                    if self.active_session_seen && !self.terminal_finalized_in_window {
                        infer_closed_session_outcome(
                            &pre_close_state,
                            &pre_close_spec,
                            pre_close_top1,
                            had_recent_casting,
                        )
                    } else {
                        (CraftSessionOutcome::AbortedOrUnknown, None)
                    };
                let inferred_terminal = matches!(
                    outcome,
                    CraftSessionOutcome::Completed | CraftSessionOutcome::Failed
                ) && inferred_st.is_some();

                // If an active started craft temporarily loses its window (e.g. player dragging
                // the Synthesis panel in-game before ADDON.DAT flushes, or brief occlusion),
                // hold state across the grace window (`MID_CRAFT_LOST_GRACE_MS`) so relocating
                // the panel seamlessly resumes the exact same session without aborting/splitting!
                let hold_for_drag_grace = self.active_session_seen
                    && self.active_session_started
                    && !self.terminal_finalized_in_window
                    && !inferred_terminal
                    && closed_elapsed_ms < MID_CRAFT_LOST_GRACE_MS;

                if !hold_for_drag_grace {
                    if self.active_session_seen
                        && !self.terminal_finalized_in_window
                        && (self.active_session_started || inferred_terminal)
                    {
                        let final_st = inferred_st.unwrap_or(pre_close_state);
                        if inferred_terminal {
                            self.active_session_started = true;
                            let active_buffs =
                                encode_buffs_mask(&final_st.buffs, final_st.steady_hand_left)
                                    & ACTIVE_BUFFS_BITS_MASK;
                            let term_key: HistoryStepKey = (
                                final_st.step,
                                final_st.progress,
                                final_st.quality,
                                final_st.durability,
                                final_st.cp,
                                final_st.condition,
                                active_buffs,
                                pre_close_top1,
                            );
                            if self.last_recorded_step_key != Some(term_key) {
                                self.last_recorded_step_key = Some(term_key);
                                let dt = self
                                    .active_session_start_ts_ms
                                    .map(|s| {
                                        ts_ms.saturating_sub(s).min(u64::from(u32::MAX)) as u32
                                    })
                                    .unwrap_or(0);
                                self.recorded_steps.push(HistoryStep {
                                    step: final_st.step,
                                    dt,
                                    condition: final_st.condition,
                                    progress: final_st.progress,
                                    quality: final_st.quality,
                                    durability: final_st.durability,
                                    cp: final_st.cp,
                                    buffs_mask: encode_buffs_mask(
                                        &final_st.buffs,
                                        final_st.steady_hand_left,
                                    ),
                                    sturdy_streak: final_st.sturdy_streak,
                                    physics_residual_ok: self.tracker.efficiency_alert().is_none(),
                                    inferred_action: pre_close_top1,
                                    mode: None,
                                    speed_pref: None,
                                    top3: Vec::new(),
                                    winrate: terminal_winrate(&final_st, &pre_close_spec),
                                });
                            }
                        }
                        finished_session = Some((outcome, final_st));
                        terminal_event = self.finalize_telemetry_event(outcome, &final_st);
                        if outcome == CraftSessionOutcome::Completed
                            || outcome == CraftSessionOutcome::Failed
                        {
                            tracked_state_out = final_st;
                        }
                    }
                    let _ = self.tracker.ingest_observation(&obs);
                    self.limits_stabilizer.clear();
                    self.reset_solver_search_cache();
                    self.cached_solve = None;
                    self.cached_solve_step = None;
                    self.last_solve_cfg_sig = None;
                    self.active_session_seen = false;
                    self.active_session_started = false;
                    self.active_opening_baseline = None;
                    self.active_recipe_sig = None;
                    self.terminal_finalized_in_window = false;
                    self.recent_casting_ts_ms = None;
                    self.active_telemetry_recipe = None;
                    self.active_recipe_name.clear();
                    self.active_session_start_ts_ms = None;
                    self.recorded_steps.clear();
                    self.last_recorded_step_key = None;
                    self.closed_since_ts_ms = None;
                    self.clear_casting_gate(true);
                }
            }

            return Ok(RuntimeSamplePayload {
                backend_name: backend_name.to_string(),
                window_title: window_title.to_string(),
                capture_ms,
                read_ms,
                frame_size,
                buffer_to_game_scale: 1.0,
                target_is_foreground: true,
                observation: obs,
                condition_classification,
                exp_bar,
                synthesis_window_rect,
                synthesis_relocation_offset: (0.0, 0.0),
                synthesis_rois,
                character_panel_open: false,
                spec: self.tracker.spec().clone(),
                tracked_state: tracked_state_out,
                solve_output: self.cached_solve.clone(),
                solve_step: self.cached_solve_step,
                casting_transition: CastingTransitionDiag::default(),
                dat_reloaded,
                reloaded_snapshot,
                physics_residual_ok: self.tracker.efficiency_alert().is_none(),
                splendorous_good_detected: self.tracker.splendorous_good_detected(),
                inferred_action: self.tracker.history().last().map(|h| h.action),
                finished_session,
                terminal_event,
            });
        }

        self.closed_streak = 0;
        self.closed_since_ts_ms = None;

        // 1. Stabilize recipe limits across frames (2-frame majority filter).
        let raw_limits = match (obs.progress, obs.quality, obs.durability) {
            (Some(p), Some(q), Some(d)) if p.max > 0 && d.max > 0 && d.max <= 120 => {
                Some((p.max, q.max, d.max as u16))
            }
            _ => None,
        };
        let decision = self.limits_stabilizer.observe(raw_limits);
        if matches!(decision, LimitsDecision::IgnoreGlitch { .. }) {
            return Ok(RuntimeSamplePayload {
                backend_name: backend_name.to_string(),
                window_title: window_title.to_string(),
                capture_ms,
                read_ms,
                frame_size,
                buffer_to_game_scale: 1.0,
                target_is_foreground: true,
                observation: obs,
                condition_classification,
                exp_bar,
                synthesis_window_rect,
                synthesis_relocation_offset: (0.0, 0.0),
                synthesis_rois,
                character_panel_open: false,
                spec: self.tracker.spec().clone(),
                tracked_state: *self.tracker.state(),
                solve_output: self.cached_solve.clone(),
                solve_step: self.cached_solve_step,
                casting_transition: CastingTransitionDiag::default(),
                dat_reloaded,
                reloaded_snapshot,
                physics_residual_ok: self.tracker.efficiency_alert().is_none(),
                splendorous_good_detected: self.tracker.splendorous_good_detected(),
                inferred_action: self.tracker.history().last().map(|h| h.action),
                finished_session: None,
                terminal_event: None,
            });
        }

        // 1b. Physics sanity correction for 1<->7 opening step & buff misreads.
        let obs = self.tracker.sanitize_observation(&obs);

        // 2. Update recipe spec from pinned manual override or live observation limits.
        if let Some(ref pinned) = cfg.pinned_spec {
            let same_pinned = self.tracker.spec().recipe_id == pinned.recipe_id
                && self.tracker.spec().name_cn == pinned.name_cn
                && self.tracker.spec().max_progress == pinned.max_progress
                && self.tracker.spec().max_quality == pinned.max_quality
                && self.tracker.spec().max_durability == pinned.max_durability
                && self.tracker.spec().base_progress == pinned.base_progress
                && self.tracker.spec().base_quality == pinned.base_quality
                && self.tracker.spec().specialist == pinned.specialist
                && self.tracker.spec().splendorous_good_bonus == pinned.splendorous_good_bonus
                && self.tracker.spec().stellar_steady_hand_charges
                    == pinned.stellar_steady_hand_charges;
            if !same_pinned {
                let mut spec = pinned.clone();
                if let Some(cp) = obs.cp {
                    let obs_max = (cp.max.max(cp.current) as u16).min(3000);
                    if obs_max > spec.max_cp {
                        spec.max_cp = obs_max;
                    }
                }
                self.tracker.set_spec(spec);
                forced_resolve = true;
            }
        } else {
            let stabilized_limits = match decision {
                LimitsDecision::Switch { limits, is_initial } => {
                    if !is_initial {
                        self.reset_solver_search_cache();
                        self.cached_solve = None;
                        self.cached_solve_step = None;
                        self.clear_casting_gate(true);
                        forced_resolve = true;
                    }
                    Some(limits)
                }
                LimitsDecision::Keep { limits } => Some(limits),
                LimitsDecision::NoneYet | LimitsDecision::IgnoreGlitch { .. } => None,
            };
            if let Some(limits) = stabilized_limits
                && let Some(spec) = identify_recipe_from_limits_with_layout(
                    limits,
                    &cfg.profile,
                    Some(cfg.job),
                    obs.cp,
                    obs.condition,
                    true,
                    layout_kind.as_collectable_hint(),
                )
            {
                self.tracker.set_spec(spec);
            } else if self.tracker.spec().specialist != cfg.profile.is_specialist()
                || self.tracker.spec().splendorous_good_bonus != cfg.profile.splendorous_good_bonus
            {
                let mut updated = self.tracker.spec().clone();
                updated.specialist = cfg.profile.is_specialist();
                updated.splendorous_good_bonus = cfg.profile.splendorous_good_bonus;
                self.tracker.set_spec(updated);
                forced_resolve = true;
            }
        }

        // 3. Dual-signal casting/GCD tear-prevention gate with terminal-frame passthrough
        //    and immediate passthrough for 0-step specialist skills (QuickInnovation / HeartAndSoul / CarefulObservation).
        let raw_signal_a = hotbar_gcd.is_some_and(|g| g.gcd_active);
        let (raw_signal_b, cp_tear_pair, zero_step_specialist_passthrough) =
            match (self.settled_anchor, obs.step) {
                (Some(anchor), Some(cur_step)) if cur_step == anchor.step => {
                    let cp_delta = obs
                        .cp
                        .map(|c| i64::from(c.current) - i64::from(anchor.cp))
                        .unwrap_or(0);
                    // Only genuine crafting CP expenditure (-6..-120 CP, or +15..+25 Tricks of the Trade
                    // on Good/Excellent) may trigger Signal B; ignore upward OCR jitter, < 6 CP noise,
                    // and physically impossible drops (> 120 CP like 664 -> 12).
                    let cp_changed = (-MAX_SIGNAL_B_CP_SPEND..=-MIN_SIGNAL_B_CP_SPEND)
                        .contains(&cp_delta)
                        || (matches!(
                            anchor.condition,
                            Some(CraftCondition::Good | CraftCondition::Excellent)
                        ) && (15..=25).contains(&cp_delta));
                    let zero_step_specialist_changed = {
                        let buff_changed = obs.observed_buffs.as_ref().is_some_and(|b| {
                            if b.is_high_confidence() {
                                b.heart_and_soul_active != anchor.heart_and_soul_active
                                    || b.innovation > anchor.innovation
                            } else {
                                let slot_inno = b
                                    .slots
                                    .iter()
                                    .find(|s| {
                                        s.kind == CraftingBuffKind::Innovation
                                            && s.name_score >= 0.55
                                    })
                                    .and_then(|s| s.value)
                                    .unwrap_or(0);
                                let slot_hs = b.slots.iter().any(|s| {
                                    s.kind == CraftingBuffKind::HeartAndSoul && s.name_score >= 0.55
                                });
                                slot_inno > anchor.innovation
                                    || (slot_hs && !anchor.heart_and_soul_active)
                            }
                        });
                        let cond_changed = obs.condition.is_some()
                            && anchor.condition.is_some()
                            && obs.condition != anchor.condition;
                        buff_changed || cond_changed
                    };
                    if cp_changed && !zero_step_specialist_changed {
                        let cur_cp_val = obs.cp.map(|c| c.current).unwrap_or(anchor.cp);
                        (true, Some((anchor.cp, cur_cp_val)), false)
                    } else {
                        (false, None, zero_step_specialist_changed && !cp_changed)
                    }
                }
                _ => (false, None, false),
            };

        if !raw_signal_a && !raw_signal_b {
            self.gate_suppressed_until_clear = false;
        }

        let eff_max_prog = obs
            .progress
            .map(|p| p.max)
            .filter(|&m| m > 0)
            .unwrap_or(self.tracker.spec().max_progress);
        let is_terminal_obs = obs
            .progress
            .is_some_and(|p| eff_max_prog > 0 && p.current >= eff_max_prog)
            || obs.durability.is_some_and(|d| d.current == 0);

        let raw_triggered = (raw_signal_a || raw_signal_b)
            && !self.gate_suppressed_until_clear
            && !forced_resolve
            && !is_terminal_obs
            && !zero_step_specialist_passthrough;

        if raw_triggered {
            self.recent_casting_ts_ms = Some(ts_ms);
            let since = *self.casting_gate_since_ms.get_or_insert(ts_ms);
            let elapsed_ms = ts_ms.saturating_sub(since);
            if elapsed_ms >= CASTING_GATE_TIMEOUT_MS {
                self.casting_gate_since_ms = None;
                self.gate_suppressed_until_clear = true;
                self.need_gcd_baseline_reset = true;
            } else {
                let detail = match (hotbar_gcd.filter(|g| g.gcd_active), cp_tear_pair) {
                    (Some(g), Some(_)) => format!(
                        "GCD 变暗 {}/{} · CP 已扣等待工次",
                        g.dimmed_slots, g.eligible_slots
                    ),
                    (Some(g), None) => {
                        format!("GCD 变暗 {}/{}", g.dimmed_slots, g.eligible_slots)
                    }
                    (None, Some((old_cp, new_cp))) => {
                        format!("CP 已扣等待工次 ({old_cp}→{new_cp})")
                    }
                    (None, None) => "等待技能结算".to_string(),
                };
                return Ok(RuntimeSamplePayload {
                    backend_name: backend_name.to_string(),
                    window_title: window_title.to_string(),
                    capture_ms,
                    read_ms,
                    frame_size,
                    buffer_to_game_scale: 1.0,
                    target_is_foreground: true,
                    observation: obs,
                    condition_classification,
                    exp_bar,
                    synthesis_window_rect,
                    synthesis_relocation_offset: (0.0, 0.0),
                    synthesis_rois,
                    character_panel_open: false,
                    spec: self.tracker.spec().clone(),
                    tracked_state: *self.tracker.state(),
                    solve_output: self.cached_solve.clone(),
                    solve_step: self.cached_solve_step,
                    casting_transition: CastingTransitionDiag {
                        is_casting_transition: true,
                        badge_detail: Some(detail),
                    },
                    dat_reloaded,
                    reloaded_snapshot,
                    physics_residual_ok: self.tracker.efficiency_alert().is_none(),
                    splendorous_good_detected: self.tracker.splendorous_good_detected(),
                    inferred_action: self.tracker.history().last().map(|h| h.action),
                    finished_session: None,
                    terminal_event: None,
                });
            }
        } else {
            self.casting_gate_since_ms = None;
            if is_terminal_obs {
                self.clear_casting_gate(false);
            }
        }

        // 4. Feed ExpertStateTracker (automatically updates `sturdy_streak` for cn_live_755 HMM).
        let prev_step = self.tracker.state().step;
        let mut state_changed = self.tracker.ingest_observation(&obs);

        if obs
            .observed_buffs
            .as_ref()
            .is_none_or(|b| !b.is_high_confidence())
            && buff_panel_empty == Some(true)
            && !self.tracker.state().buffs.active_capsules().is_empty()
        {
            self.tracker.notify_buff_panel_empty();
            state_changed = true;
        }

        let is_terminal_state = self.tracker.state().is_terminal(self.tracker.spec());
        if is_terminal_state {
            self.reset_solver_search_cache();
            self.cached_solve = None;
            self.cached_solve_step = None;
            self.last_solve_cfg_sig = None;
        } else {
            let cur_recipe_sig = {
                let sp = self.tracker.spec();
                (
                    sp.recipe_id,
                    sp.max_progress,
                    sp.max_quality,
                    sp.max_durability,
                )
            };
            let recipe_switched_before_start = !self.active_session_started
                && self
                    .active_recipe_sig
                    .is_some_and(|prev| prev != cur_recipe_sig)
                && self.tracker.state().step <= 1;
            if !self.active_session_seen
                || self.tracker.state().step < prev_step
                || recipe_switched_before_start
            {
                self.reset_solver_search_cache();
                let sp = self.tracker.spec();
                let st_now = *self.tracker.state();
                self.active_telemetry_recipe = Some(Self::build_telemetry_recipe(sp));
                self.active_recipe_name = sp.name_cn.clone();
                self.active_max_progress = sp.max_progress;
                self.active_max_quality = sp.max_quality;
                self.active_target_quality = sp.target_quality;
                self.active_max_durability = sp.max_durability;
                self.active_session_start_ts_ms = Some(ts_ms);
                self.active_session_started_at = unix_now_secs();
                self.active_session_started = false;
                self.active_opening_baseline = Some(CraftOpeningBaseline::from_state(&st_now));
                self.active_recipe_sig = Some(cur_recipe_sig);
                self.recorded_steps.clear();
                self.last_recorded_step_key = None;
            }
            self.active_session_seen = true;
            if self.tracker.state().step != prev_step || state_changed {
                self.recent_casting_ts_ms = None;
                self.terminal_finalized_in_window = false;
            }
        }

        // 5. Solve with `RL-PUCT` (`ExpertSolverEngine::RlPuct`), gracefully falling back to `HeuristicMcts`.
        let effective_engine = ExpertSolverEngine::default_for_weights(rl_model.is_some());
        let budget_ms = if rl_model.is_some() { 50 } else { 180 };
        let cur_spec = self.tracker.spec();
        let eff_tiers = cur_spec.effective_quality_tiers();
        let eff_weights = cur_spec.effective_utility_weights().as_array();
        let cfg_sig = SolveConfigSignature {
            max_progress: cur_spec.max_progress,
            max_quality: cur_spec.max_quality,
            max_durability: cur_spec.max_durability,
            max_cp: cur_spec.max_cp,
            base_progress: cur_spec.base_progress,
            base_quality: cur_spec.base_quality,
            recipe_level: cur_spec.recipe_level,
            is_expert: cur_spec.is_expert,
            specialist: cur_spec.specialist,
            splendorous_good_bonus: cur_spec.splendorous_good_bonus,
            quality_tiers: eff_tiers,
            utility_weight_bits: [
                eff_weights[0].to_bits(),
                eff_weights[1].to_bits(),
                eff_weights[2].to_bits(),
                eff_weights[3].to_bits(),
            ],
            solver_engine: effective_engine,
            speed_pref_bits: cfg.speed_preference.signature_bits(),
            model_rev: cfg.model_rev,
            solver_rev: cfg.solver_rev,
        };
        let cfg_changed = self.last_solve_cfg_sig != Some(cfg_sig);

        let mut solve_err: Option<String> = None;
        if !is_terminal_state
            && (state_changed || self.cached_solve.is_none() || cfg_changed || forced_resolve)
        {
            let state_copy = *self.tracker.state();
            let spec_copy = self.tracker.spec().clone();
            if let Some(cb) = on_solve_start {
                cb(state_copy.step);
            }
            let speed_sig = cfg.speed_preference.signature_bits();
            let need_rebuild = !matches!(
                &self.cached_solver,
                Some(entry)
                    if entry.engine == effective_engine
                        && entry.model_rev == cfg.model_rev
                        && entry.budget_ms == budget_ms
                        && entry.speed_sig == speed_sig
            );
            if need_rebuild {
                self.cached_solver = Some(CachedOnlineSolver {
                    engine: effective_engine,
                    model_rev: cfg.model_rev,
                    budget_ms,
                    speed_sig,
                    solver: ExpertOnlineSolver::with_engine(
                        effective_engine,
                        rl_model,
                        ExpertSolverConfig {
                            budget_ms,
                            num_threads: 4,
                            speed_preference: cfg.speed_preference,
                            ..Default::default()
                        },
                    ),
                });
            }
            let solver = &self
                .cached_solver
                .as_ref()
                .expect("solver initialized")
                .solver;
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                solver.solve(&state_copy, &spec_copy)
            })) {
                Ok(out) => {
                    self.cached_solve = Some(out);
                    self.cached_solve_step = Some(state_copy.step);
                    self.last_solve_cfg_sig = Some(cfg_sig);
                }
                Err(_) => {
                    solve_err = Some("实时求解器发生内部异常，已捕获并保持监控运行".to_string());
                }
            }
        }

        if let Some(err) = solve_err {
            return Err(err);
        }

        // Update settled anchor for next frame's Signal B check.
        {
            let st = self.tracker.state();
            let settled_cp = obs.cp.map(|c| c.current).unwrap_or(u32::from(st.cp));
            let (hs_active, inno) = obs
                .observed_buffs
                .as_ref()
                .filter(|b| b.is_high_confidence())
                .map(|b| (b.heart_and_soul_active, b.innovation))
                .unwrap_or((st.buffs.heart_and_soul_active, st.buffs.innovation));
            self.settled_anchor = Some(SettledCraftAnchor {
                step: st.step,
                cp: settled_cp,
                condition: obs.condition.or(Some(st.condition)),
                heart_and_soul_active: hs_active,
                innovation: inno,
            });
        }

        // Record sanitized step for local SQLite history and optional opt-in telemetry.
        {
            let st = self.tracker.state();
            let sp = self.tracker.spec();
            let inferred = self.tracker.history().last().map(|h| h.action);
            if !self.active_session_started {
                if let Some(ref mut base) = self.active_opening_baseline {
                    base.sync_opening_full_cp(st, sp);
                }
                if has_craft_action_started(st, sp, inferred, self.active_opening_baseline) {
                    self.active_session_started = true;
                }
            }
            let active_buffs =
                encode_buffs_mask(&st.buffs, st.steady_hand_left) & ACTIVE_BUFFS_BITS_MASK;
            let step_key: HistoryStepKey = (
                st.step,
                st.progress,
                st.quality,
                st.durability,
                st.cp,
                st.condition,
                active_buffs,
                inferred,
            );
            if self.last_recorded_step_key != Some(step_key) {
                self.last_recorded_step_key = Some(step_key);
                let dt = self
                    .active_session_start_ts_ms
                    .map(|s| ts_ms.saturating_sub(s).min(u64::from(u32::MAX)) as u32)
                    .unwrap_or(0);
                let top3: Vec<HistoryTopAction> = self
                    .cached_solve
                    .as_ref()
                    .map(|o| {
                        o.recommendations
                            .iter()
                            .take(3)
                            .map(|r| HistoryTopAction {
                                action: r.action,
                                winrate: r.max_quality_prob,
                                expected_quality: r.expected_quality,
                                completion_prob: r.completion_prob,
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                let top1_win = top3
                    .first()
                    .map(|r| r.winrate)
                    .or_else(|| terminal_winrate(st, sp));
                let mode_str = match cfg.speed_preference {
                    SpeedPreferenceMode::Auto => "auto".to_string(),
                    SpeedPreferenceMode::Manual(_) => "manual".to_string(),
                };
                let speed_pref = self.cached_solve.as_ref().map(|o| o.effective_speed_pref);
                let hstep = HistoryStep {
                    step: st.step,
                    dt,
                    condition: st.condition,
                    progress: st.progress,
                    quality: st.quality,
                    durability: st.durability,
                    cp: st.cp,
                    buffs_mask: encode_buffs_mask(&st.buffs, st.steady_hand_left),
                    sturdy_streak: st.sturdy_streak,
                    physics_residual_ok: self.tracker.efficiency_alert().is_none(),
                    inferred_action: inferred,
                    mode: Some(mode_str),
                    speed_pref,
                    top3,
                    winrate: top1_win,
                };
                if let Some(last) = self.recorded_steps.last_mut()
                    && last.step == hstep.step
                {
                    *last = hstep;
                } else {
                    self.recorded_steps.push(hstep);
                }
            }
        }

        let mut obs = obs;
        if let Some(ref mut cp_pair) = obs.cp
            && self.tracker.locked_session_max_cp().is_some()
        {
            cp_pair.max = u32::from(self.tracker.spec().max_cp).max(cp_pair.current);
        }

        let mut finished_session = None;
        let mut terminal_event = None;
        if is_terminal_state && !self.terminal_finalized_in_window {
            let st = *self.tracker.state();
            let outcome = if st.is_completed(self.tracker.spec()) {
                CraftSessionOutcome::Completed
            } else {
                CraftSessionOutcome::Failed
            };
            finished_session = Some((outcome, st));
            terminal_event = self.finalize_telemetry_event(outcome, &st);
            self.terminal_finalized_in_window = true;
            self.active_session_seen = false;
            self.recent_casting_ts_ms = None;
        }

        Ok(RuntimeSamplePayload {
            backend_name: backend_name.to_string(),
            window_title: window_title.to_string(),
            capture_ms,
            read_ms,
            frame_size,
            buffer_to_game_scale: 1.0,
            target_is_foreground: true,
            observation: obs,
            condition_classification,
            exp_bar,
            synthesis_window_rect,
            synthesis_relocation_offset: (0.0, 0.0),
            synthesis_rois,
            character_panel_open: false,
            spec: self.tracker.spec().clone(),
            tracked_state: *self.tracker.state(),
            solve_output: self.cached_solve.clone(),
            solve_step: self.cached_solve_step,
            casting_transition: CastingTransitionDiag::default(),
            dat_reloaded,
            reloaded_snapshot,
            physics_residual_ok: self.tracker.efficiency_alert().is_none(),
            splendorous_good_detected: self.tracker.splendorous_good_detected(),
            inferred_action: self.tracker.history().last().map(|h| h.action),
            finished_session,
            terminal_event,
        })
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
    pub exp_bar: ExpBarReading,
    pub window_open: bool,
    pub read_ms: f32,
}

/// Result of automatic background Character window (`C`) OCR stats synchronization.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CharacterStatsSyncResult {
    pub craftsmanship: u16,
    pub control: u16,
    pub max_cp: u16,
    pub confidence: f32,
}

/// Real background runtime bridge connecting `platform`, `vision`,
/// `craft-sim`, `craft-rl`, `craft-session`, `rl-models`, and `local-api`.
pub struct LiveCraftRuntime {
    backend_name: &'static str,
    model_store: Arc<ActiveModelStore>,
    stop_flag: Option<Arc<AtomicBool>>,
    shared_cfg: Option<Arc<Mutex<SharedWorkerConfig>>>,
    worker_rx: Option<Receiver<RuntimeUpdate>>,
    worker_handle: Option<JoinHandle<()>>,
    // Direct telemetry hooks kept for unit tests and terminal callbacks.
    active_recipe: Option<TelemetryRecipeInfo>,
    recorded_steps: Vec<HistoryStep>,
    on_craft_ended: Option<CraftEndedCallback>,
}

impl Drop for LiveCraftRuntime {
    fn drop(&mut self) {
        self.stop_worker();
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
            shared_cfg: None,
            worker_rx: None,
            worker_handle: None,
            active_recipe: None,
            recorded_steps: Vec::new(),
            on_craft_ended: None,
        }
    }

    pub fn backend_label(&self) -> &'static str {
        self.backend_name
    }

    pub fn is_running(&self) -> bool {
        self.worker_handle.is_some()
    }

    pub fn set_craft_ended_callback<F>(&mut self, callback: F)
    where
        F: FnMut(LiveCraftTerminalEvent) + Send + 'static,
    {
        self.on_craft_ended = Some(Box::new(callback));
    }

    pub fn emit_terminal_event(&mut self, event: LiveCraftTerminalEvent) {
        if let Some(cb) = self.on_craft_ended.as_mut() {
            cb(event);
        }
    }

    #[allow(dead_code)]
    pub fn begin_craft_session(&mut self, recipe: TelemetryRecipeInfo) {
        self.active_recipe = Some(recipe);
        self.recorded_steps.clear();
    }

    #[allow(dead_code)]
    pub fn record_craft_step(&mut self, step: HistoryStep) {
        self.recorded_steps.push(step);
    }

    #[allow(dead_code)]
    pub fn complete_craft_session(
        &mut self,
        status: TelemetryOutcomeStatus,
        final_progress: u32,
        final_quality: u32,
        total_steps: u16,
    ) -> Option<LiveCraftTerminalEvent> {
        let recipe = self.active_recipe.take()?;
        let steps = std::mem::take(&mut self.recorded_steps);
        let now = unix_now_secs();
        let event = LiveCraftTerminalEvent {
            recipe_name: "测试配方".to_string(),
            recipe,
            max_progress: final_progress.max(11250),
            max_quality: final_quality.max(31520),
            target_quality: Some(31500),
            max_durability: 60,
            started_at: now.saturating_sub(30),
            ended_at: now,
            steps,
            status,
            final_progress,
            final_quality,
            total_steps,
        };
        if let Some(cb) = self.on_craft_ended.as_mut() {
            cb(event.clone());
        }
        Some(event)
    }

    /// Start the strictly read-only background capture + vision + SH-Det solver thread.
    pub fn start_worker(&mut self, initial_cfg: SharedWorkerConfig) {
        self.stop_worker();

        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let shared = Arc::new(Mutex::new(initial_cfg.clone()));
        let shared_bg = Arc::clone(&shared);
        let model_store_bg = Arc::clone(&self.model_store);
        let (tx, rx) = mpsc::channel();

        let handle = thread::Builder::new()
            .name("icexiv-live-worker".to_string())
            .spawn(move || {
                run_worker_loop(stop_bg, shared_bg, model_store_bg, tx, initial_cfg);
            })
            .ok();

        self.stop_flag = Some(stop);
        self.shared_cfg = Some(shared);
        self.worker_rx = Some(rx);
        self.worker_handle = handle;
    }

    /// Stop the background worker cleanly and join its thread.
    pub fn stop_worker(&mut self) {
        if let Some(flag) = self.stop_flag.take() {
            flag.store(true, Ordering::Relaxed);
        }
        if let Some(handle) = self.worker_handle.take() {
            let _ = handle.join();
        }
        self.worker_rx = None;
        self.shared_cfg = None;
    }

    /// Push updated UI/config parameters into the live worker without restarting it.
    pub fn sync_config(&self, next: SharedWorkerConfig) {
        if let Some(ref shared) = self.shared_cfg
            && let Ok(mut guard) = shared.lock()
        {
            *guard = next;
        }
    }

    /// Drain all pending updates from the background worker (non-blocking).
    pub fn drain_updates(&mut self) -> Vec<RuntimeUpdate> {
        let mut out = Vec::new();
        let Some(ref rx) = self.worker_rx else {
            return out;
        };
        while let Ok(msg) = rx.try_recv() {
            out.push(msg);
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
        let exp_bar = ExpBarReader::default().read_frame_with_scale(
            &captured.image,
            snapshot,
            calibration,
            captured.buffer_to_game_scale,
        );

        Ok(LiveProbeReport {
            backend: captured.backend_name.to_string(),
            window_native_id: info.native_id,
            window_class: info.class,
            frame_size: (w, h),
            capture_ms: captured.elapsed.as_secs_f32() * 1000.0,
            mean_luma,
            exp_bar,
            window_open: read_out.observation.window_open,
            read_ms: read_out.elapsed_ms,
        })
    }
}

fn sleep_interruptible(stop: &AtomicBool, total_ms: u64) {
    let mut slept = 0u64;
    while slept < total_ms && !stop.load(Ordering::Relaxed) {
        let step = (total_ms - slept).min(50);
        thread::sleep(Duration::from_millis(step));
        slept += step;
    }
}

fn run_worker_loop(
    stop: Arc<AtomicBool>,
    shared_cfg: Arc<Mutex<SharedWorkerConfig>>,
    model_store: Arc<ActiveModelStore>,
    tx: mpsc::Sender<RuntimeUpdate>,
    init_cfg: SharedWorkerConfig,
) {
    let mut applied_capture_pref = init_cfg.capture_backend_preference;
    let mut capturer =
        default_window_capturer_with_preference(app_platform_host_config(), applied_capture_pref);
    let mut reader = SynthesisFrameReader::default();
    let exp_reader = ExpBarReader::default();
    let char_stats_reader = CharacterStatsReader::default();
    let mut worker_exp_debouncer = ExpJobLevelDebouncer::default();
    let mut char_stats_debouncer = CharacterStatsDebouncer::default();

    let mut local_snapshot: Option<FfxivProfileSnapshot> = init_cfg.snapshot.clone();
    let mut applied_snapshot_rev = init_cfg.snapshot_rev;
    let mut last_dat_poll = Instant::now();
    let mut last_char_stats_poll = Instant::now()
        .checked_sub(CHARACTER_STATS_POLL_INTERVAL)
        .unwrap_or_else(Instant::now);
    let mut last_frame_size: Option<(u32, u32)> = None;
    let mut last_calibration = init_cfg.calibration;
    let mut character_panel_open = false;

    let init_spec = init_cfg
        .pinned_spec
        .clone()
        .unwrap_or_else(|| damaged_waterway_component_preset(&init_cfg.profile));
    let mut pipeline = LiveCopilotPipeline::new(init_spec, init_cfg.reset_seq);
    let mut gcd_detector: Option<HotbarGcdDetector> = None;
    let mut gcd_detector_key: Option<(DoHJob, (u32, u32), GeometryCalibration)> = None;

    let mut connected_info: Option<(String, String, Option<PathBuf>)> = None;
    let mut last_not_found_reported = false;
    let mut transient_capture_failures: u8 = 0;
    const TRANSIENT_FAILURE_TOLERANCE: u8 = 3;

    while !stop.load(Ordering::Relaxed) {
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
            local_snapshot = cfg.snapshot.clone();
            applied_snapshot_rev = cfg.snapshot_rev;
            reader.reset_live_offset();
            gcd_detector_key = None;
            char_stats_debouncer.reset();
            character_panel_open = false;
        }
        if cfg.calibration != last_calibration {
            last_calibration = cfg.calibration;
            reader.reset_live_offset();
        }
        let (_, _, eff_cp) = cfg.profile.effective_stats();
        reader.known_max_cp = Some(u32::from(eff_cp));

        // 1. Ensure connected to FF14 window.
        if connected_info.is_none() {
            match capturer.connect(&ffxiv_window_selector()) {
                Ok(info) => {
                    if !vision::is_native_font_bank_loaded()
                        && let Some(ref proc_path) = info.process_path
                        && let Some(game_dir) = ffprofile::game_dir_from_process_path(proc_path)
                    {
                        match vision::init_native_font_bank(&game_dir) {
                            Ok(summary) if !summary.already_loaded => {
                                tracing::info!(
                                    condensed = summary.condensed_glyphs,
                                    geometric = summary.geometric_glyphs,
                                    regular = summary.regular_glyphs,
                                    "loaded native FFXIV OCR digit font bank from running game process"
                                );
                            }
                            Ok(_) => {}
                            Err(err) => {
                                tracing::debug!(
                                    error = %err,
                                    "native FFXIV OCR font bank unavailable from process path; using offline prototypes"
                                );
                            }
                        }
                    }
                    connected_info = Some((
                        info.native_id.clone(),
                        info.title.clone(),
                        info.process_path.clone(),
                    ));
                    last_not_found_reported = false;
                    let _ = tx.send(RuntimeUpdate::WindowStatus {
                        connected: true,
                        backend: capturer.backend_name().to_string(),
                        window_size: (info.width > 0 && info.height > 0)
                            .then_some((info.width, info.height)),
                        process_path: info.process_path.clone(),
                        detail: format!("已连接 FF14（{}×{}）", info.width, info.height),
                    });
                }
                Err(PlatformError::WindowNotFound(_)) => {
                    if !last_not_found_reported {
                        last_not_found_reported = true;
                        let _ = tx.send(RuntimeUpdate::WindowStatus {
                            connected: false,
                            backend: capturer.backend_name().to_string(),
                            window_size: None,
                            process_path: None,
                            detail: "未检测到 FF14 窗口，启动游戏后自动连接".to_string(),
                        });
                    }
                    sleep_interruptible(&stop, RECONNECT_RETRY_MS);
                    continue;
                }
                Err(err) => {
                    let msg = err.to_string();
                    let _ = tx.send(RuntimeUpdate::WindowStatus {
                        connected: false,
                        backend: capturer.backend_name().to_string(),
                        window_size: None,
                        process_path: None,
                        detail: format!("抓帧初始化失败：{msg}"),
                    });
                    let _ = tx.send(RuntimeUpdate::Error(msg));
                    sleep_interruptible(&stop, RECONNECT_RETRY_MS);
                    continue;
                }
            }
        }

        // 2. Periodically hot-reload `.DAT` / `FFXIV.cfg` when mtime changes.
        let mut dat_reloaded = false;
        let mut reloaded_snapshot_out: Option<FfxivProfileSnapshot> = None;
        if last_dat_poll.elapsed() >= DAT_MTIME_POLL_INTERVAL {
            last_dat_poll = Instant::now();
            if let Some(ref mut snap) = local_snapshot
                && snap.has_any_file_changed()
                && let Ok(true) = snap.reload_if_changed()
            {
                reader.reset_live_offset();
                gcd_detector_key = None;
                dat_reloaded = true;
                reloaded_snapshot_out = Some(snap.clone());
            }
        }

        // 3. Capture a read-only frame (with transient failure tolerance for Alt+Tab / minimize).
        let captured = match capturer.capture_frame() {
            Ok(f) => {
                if transient_capture_failures > 0 {
                    transient_capture_failures = 0;
                    let _ = tx.send(RuntimeUpdate::WindowVisibility {
                        visible: true,
                        detail: "已恢复游戏画面捕获".to_string(),
                    });
                }
                f
            }
            Err(PlatformError::WindowNotFound(_)) => {
                transient_capture_failures = 0;
                capturer.disconnect();
                connected_info = None;
                reader.reset_live_offset();
                char_stats_debouncer.reset();
                character_panel_open = false;
                let _ = tx.send(RuntimeUpdate::WindowStatus {
                    connected: false,
                    backend: capturer.backend_name().to_string(),
                    window_size: None,
                    process_path: None,
                    detail: "FF14 窗口已关闭，重新启动游戏后自动连接".to_string(),
                });
                sleep_interruptible(&stop, 800);
                continue;
            }
            Err(err) => {
                let window_still_exists = capturer.target_geometry().ok().flatten().is_some();
                transient_capture_failures = transient_capture_failures.saturating_add(1);
                if window_still_exists || transient_capture_failures < TRANSIENT_FAILURE_TOLERANCE {
                    let _ = tx.send(RuntimeUpdate::WindowVisibility {
                        visible: false,
                        detail: "游戏窗口暂不可见或已最小化（已保留当前制作状态）".to_string(),
                    });
                    sleep_interruptible(&stop, 300);
                    continue;
                }
                transient_capture_failures = 0;
                capturer.disconnect();
                connected_info = None;
                reader.reset_live_offset();
                char_stats_debouncer.reset();
                character_panel_open = false;
                let _ = tx.send(RuntimeUpdate::WindowStatus {
                    connected: false,
                    backend: capturer.backend_name().to_string(),
                    window_size: None,
                    process_path: None,
                    detail: format!("游戏窗口连接已断开，正在重连… ({err})"),
                });
                sleep_interruptible(&stop, 800);
                continue;
            }
        };

        let capture_ms = captured.elapsed.as_secs_f32() * 1000.0;
        let frame_size = captured.image.dimensions();
        let buffer_to_game_scale = captured.buffer_to_game_scale;
        let target_is_foreground = capturer
            .target_geometry()
            .ok()
            .flatten()
            .map(|g| g.is_foreground)
            .unwrap_or(true);
        if last_frame_size.is_some_and(|prev| prev != frame_size) {
            reader.reset_live_offset();
            gcd_detector_key = None;
        }
        last_frame_size = Some(frame_size);

        let Some(ref snap) = local_snapshot else {
            let proc_path = connected_info.as_ref().and_then(|(_, _, p)| p.clone());
            let _ = tx.send(RuntimeUpdate::WindowStatus {
                connected: true,
                backend: captured.backend_name.to_string(),
                window_size: Some(frame_size),
                process_path: proc_path,
                detail: format!(
                    "已连接 FF14（{}×{}），请在「设置」指定 FF14 角色配置目录以启用画面识别",
                    frame_size.0, frame_size.1
                ),
            });
            sleep_interruptible(&stop, 800);
            continue;
        };

        // 4. Vision readers: Synthesis window + _Exp job/level + Hotbar GCD.
        let mut read_out = reader.read_frame_with_scale(
            &captured.image,
            snap,
            cfg.calibration,
            buffer_to_game_scale,
            None,
        );
        let exp_bar = exp_reader.read_frame_with_scale(
            &captured.image,
            snap,
            cfg.calibration,
            buffer_to_game_scale,
        );
        let stable_exp = worker_exp_debouncer.observe(&exp_bar);
        if let Some(lv) = exp_bar.level {
            read_out.observation.crafter_level = Some(lv);
        }

        // 4b. Passive idle auto-sync for Character window (`C`) stats (~500ms throttled + 2-frame debounce).
        if !read_out.observation.window_open {
            if last_char_stats_poll.elapsed() >= CHARACTER_STATS_POLL_INTERVAL {
                last_char_stats_poll = Instant::now();
                let char_reading = char_stats_reader.read_frame_with_scale(
                    &captured.image,
                    snap,
                    cfg.calibration,
                    buffer_to_game_scale,
                );
                character_panel_open = char_reading.window_open;
                let target_opt = if let Some((stable_job, stable_lv)) = stable_exp {
                    Some((stable_job, stable_lv.unwrap_or(cfg.profile.level)))
                } else if exp_bar.job.is_some_and(|j| j != cfg.job) {
                    // `_Exp` detected a different DoH job that hasn't settled yet; wait before attributing stats.
                    char_stats_debouncer.reset_pending();
                    None
                } else {
                    Some((cfg.job, cfg.profile.level))
                };
                if let Some((target_job, target_level)) = target_opt
                    && let Some(synced) =
                        char_stats_debouncer.observe(target_job, target_level, &char_reading)
                {
                    let _ = tx.send(RuntimeUpdate::AutoSyncedCharacterStats {
                        job: target_job,
                        stats: synced,
                    });
                }
            }
        } else {
            character_panel_open = false;
            char_stats_debouncer.reset_pending();
        }

        let gcd_key = (cfg.job, frame_size, cfg.calibration);
        if dat_reloaded || gcd_detector_key != Some(gcd_key) {
            let table = SkillDispatchTable::build_with_scale(
                cfg.job,
                snap,
                frame_size,
                cfg.calibration,
                buffer_to_game_scale,
            );
            gcd_detector = Some(HotbarGcdDetector::from_dispatch_table(&table));
            gcd_detector_key = Some(gcd_key);
        }

        let hotbar_gcd = if read_out.observation.window_open {
            gcd_detector.as_mut().map(|det| {
                det.observe_frame(&captured.image, read_out.observation.cp.map(|c| c.current))
            })
        } else {
            None
        };

        let on_solve_start = |step: u16| {
            let _ = tx.send(RuntimeUpdate::PendingSolve { step });
        };

        let rl_eval = model_store.current().map(|m| Arc::clone(&m.evaluator));
        let win_title = connected_info
            .as_ref()
            .map(|(_, t, _)| t.as_str())
            .unwrap_or("FFXIV");

        let read_relocation_offset = read_out.relocation_offset;
        match pipeline.ingest_sample(
            captured.backend_name.as_ref(),
            win_title,
            read_out.observation,
            read_out.condition_classification,
            hotbar_gcd,
            capture_ms,
            read_out.elapsed_ms,
            frame_size,
            read_out.synthesis_window_rect,
            read_out.effective_rois,
            read_out.buff_panel_empty,
            exp_bar,
            dat_reloaded,
            reloaded_snapshot_out,
            &cfg,
            rl_eval,
            unix_timestamp_ms(),
            Some(&on_solve_start),
        ) {
            Ok(mut payload) => {
                payload.buffer_to_game_scale = buffer_to_game_scale;
                payload.target_is_foreground = target_is_foreground;
                payload.synthesis_relocation_offset = read_relocation_offset;
                payload.character_panel_open = character_panel_open;
                if pipeline.take_need_gcd_baseline_reset()
                    && let Some(det) = gcd_detector.as_mut()
                {
                    det.reset_baselines();
                }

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
                        payload.observation.window_open,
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

                if tx.send(RuntimeUpdate::Sampled(Box::new(payload))).is_err() {
                    break;
                }
            }
            Err(err) => {
                let _ = tx.send(RuntimeUpdate::Error(err));
            }
        }

        sleep_interruptible(&stop, CAPTURE_POLL_INTERVAL_MS);
    }

    capturer.disconnect();
}
