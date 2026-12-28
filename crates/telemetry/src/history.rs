use std::collections::HashSet;
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use craft_sim::{CraftCondition, ExpertAction};
use flate2::Compression;
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::schema::{
    CraftTelemetryReportV1, TELEMETRY_REPORT_SCHEMA_VERSION, TelemetryActionConf, TelemetryCpuIsa,
    TelemetryCrafterInfo, TelemetryGoalMode, TelemetryModelInfo, TelemetryOutcome,
    TelemetryOutcomeStatus, TelemetryRecipeInfo, TelemetryReportInput, TelemetrySolverInfo,
    TelemetrySolverMode, TelemetrySolverStrategy, TelemetryStep, current_platform_slug,
    generate_uuid_v4, is_valid_uuid_v4,
};

/// Environment variable overriding the default SQLite history database path.
pub const HISTORY_DB_ENV_VAR: &str = "ICEXIV_CRAFT_HELPER_HISTORY_DB";

/// Default maximum disk budget for `history.db` (MB).
pub const DEFAULT_HISTORY_MAX_MB: u32 = 50;

/// Minimum advancing steps required for incremental anonymous telemetry upload.
pub const MIN_UPLOAD_STEPS: u16 = 3;

/// Current SQLite schema version tracked via `PRAGMA user_version`.
pub const HISTORY_SCHEMA_VERSION: u32 = 2;

static SESSION_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Error)]
pub enum HistoryError {
    #[error("SQLite 历史库操作失败: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("历史库文件 I/O 失败: {0}")]
    Io(#[from] std::io::Error),
    #[error("制作轨迹序列化/反序列化失败: {0}")]
    Serde(#[from] serde_json::Error),
    #[error("SQLite 历史库已损坏: {0}")]
    Corrupt(String),
    #[error("历史库互斥锁已损坏")]
    LockPoisoned,
}

/// Notice returned when a corrupted `history.db` was quarantined and recreated cleanly.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HistoryRecoveryNotice {
    pub backup_path: PathBuf,
    pub reason: String,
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

/// Return the default cross-platform `history.db` path (`~/.local/share/icexiv-craft-helper/history.db`).
///
/// Under `cargo test` (unit or integration test binaries), always redirects to a process-scoped
/// temporary directory so tests can never pollute real user history data.
pub fn default_history_db_path() -> PathBuf {
    if is_cargo_test_process() {
        return std::env::temp_dir()
            .join(format!("icexiv-craft-helper-test-{}", std::process::id()))
            .join("data")
            .join("history.db");
    }
    dirs::data_local_dir()
        .unwrap_or_else(|| PathBuf::from(".local/share"))
        .join("icexiv-craft-helper")
        .join("history.db")
}

/// Resolve the active `history.db` path using priority:
/// 1. Explicit override path
/// 2. `ICEXIV_CRAFT_HELPER_HISTORY_DB` environment variable
/// 3. [`default_history_db_path`]
pub fn resolve_history_db_path(override_path: Option<&Path>) -> PathBuf {
    if let Some(p) = override_path {
        return p.to_path_buf();
    }
    if let Ok(env_val) = std::env::var(HISTORY_DB_ENV_VAR) {
        let trimmed = env_val.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    default_history_db_path()
}

/// Return current Unix epoch timestamp in seconds.
pub fn unix_now_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// Generate a stable, sortable, process-unique local SQLite primary key (never uploaded).
pub fn generate_session_id() -> String {
    let ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    let seq = SESSION_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    format!("craft_{ms:013}_{pid:05}_{seq:04}")
}

/// Lifecycle state / terminal outcome of a stored crafting session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HistoryOutcome {
    InProgress,
    Completed,
    Broken,
    Aborted,
    OcrLost,
}

impl HistoryOutcome {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InProgress => "in_progress",
            Self::Completed => "completed",
            Self::Broken => "broken",
            Self::Aborted => "aborted",
            Self::OcrLost => "ocr_lost",
        }
    }

    pub fn from_db_str(s: &str) -> Self {
        match s {
            "completed" => Self::Completed,
            "broken" => Self::Broken,
            "aborted" => Self::Aborted,
            "ocr_lost" => Self::OcrLost,
            _ => Self::InProgress,
        }
    }

    pub fn to_telemetry_status(self) -> TelemetryOutcomeStatus {
        match self {
            Self::Completed => TelemetryOutcomeStatus::Completed,
            Self::Broken => TelemetryOutcomeStatus::Broken,
            Self::OcrLost => TelemetryOutcomeStatus::OcrLost,
            Self::Aborted | Self::InProgress => TelemetryOutcomeStatus::Aborted,
        }
    }
}

impl From<TelemetryOutcomeStatus> for HistoryOutcome {
    fn from(value: TelemetryOutcomeStatus) -> Self {
        match value {
            TelemetryOutcomeStatus::Completed => Self::Completed,
            TelemetryOutcomeStatus::Broken => Self::Broken,
            TelemetryOutcomeStatus::Aborted => Self::Aborted,
            TelemetryOutcomeStatus::OcrLost => Self::OcrLost,
        }
    }
}

/// Confidence level of an inferred crafting action for a single `(s_t, a_t) -> s_{t+1}` step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActionConfidence {
    /// Clean single-step physical match (low residual with no near-tied runner-up)
    /// or high-confidence direct buff-panel confirmation of a 0-step skill.
    Exact,
    /// Medium residual (`15..=140`), tied/ambiguous candidates, structural fallback,
    /// or closed-window lethal-finish inference.
    Guessed,
}

/// Top-K solver action snapshot saved inside a compressed crafting trace.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HistoryTopAction {
    pub action: ExpertAction,
    pub winrate: f32,
    #[serde(default)]
    pub expected_quality: u32,
    #[serde(default)]
    pub completion_prob: f32,
}

/// Single step entry stored inside `sessions.trace_gz` (compact gzipped JSON array).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HistoryStep {
    /// Monotonically increasing step sequence primary key (`1, 2, 3...`).
    /// Legacy traces without `seq` deserialize as `0` and are normalized to `idx + 1`.
    #[serde(default)]
    pub seq: u16,
    /// In-game synthesis panel step counter ("工次", `1, 1, 2, 3, 3, 4...`), state attribute only.
    pub step: u16,
    /// Elapsed milliseconds since session start (or previous step).
    pub dt: u32,
    pub condition: CraftCondition,
    pub progress: u32,
    pub quality: u32,
    pub durability: u16,
    pub cp: u16,
    pub buffs_mask: u64,
    pub sturdy_streak: u8,
    pub physics_residual_ok: bool,
    pub inferred_action: Option<ExpertAction>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inferred_action_confidence: Option<ActionConfidence>,
    /// Whether the inferred action succeeded (`Some(false)` for failed Rapid/Hasty/Daring).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub action_succeeded: Option<bool>,
    /// Marks a standalone terminal outcome event (`s_end`, `inferred_action = None`).
    #[serde(default)]
    pub is_terminal: bool,
    /// True when the terminal outcome was inferred from GCD press + immediate window close
    /// rather than observed directly on an open terminal frame.
    #[serde(default)]
    pub terminal_inferred: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speed_pref: Option<f32>,
    #[serde(default)]
    pub top3: Vec<HistoryTopAction>,
    /// Explicit winrate for this step (preserves terminal 1.0 / 0.0 when `top3` is empty).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub winrate: Option<f32>,
    /// Solver root expected utility `U ∈ [0.0, 1.0]` for this step.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub root_u: Option<f32>,
    /// Solver root expected remaining advancing steps for this step.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub root_est_steps: Option<f32>,
    /// Solver elapsed duration for this step (milliseconds, used to compute `mean_step_ms`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solve_ms: Option<f32>,
    /// Solver simulation count for this step (used to compute `mean_sims_per_step`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solve_sims: Option<u32>,
}

impl HistoryStep {
    /// Return the 1-based monotonic sequence number, falling back to `idx + 1` for legacy rows (`seq == 0`).
    pub fn effective_seq(&self, idx: usize) -> u16 {
        if self.seq > 0 {
            self.seq
        } else {
            (idx + 1).min(u16::MAX as usize) as u16
        }
    }

    pub fn effective_winrate(&self) -> Option<f32> {
        self.winrate
            .or_else(|| self.top3.first().map(|a| a.winrate))
    }

    pub fn to_telemetry_step(&self) -> TelemetryStep {
        let mut buffs_mask = self.buffs_mask;
        // Backfill sturdy_streak bits 54..=57 for legacy traces that stored it only in the side field.
        if ((buffs_mask >> 54) & 0xF) == 0 && self.sturdy_streak > 0 {
            buffs_mask |= u64::from(self.sturdy_streak.min(15)) << 54;
        }
        let action_conf = match self.inferred_action_confidence {
            Some(ActionConfidence::Exact) => TelemetryActionConf::Exact,
            Some(ActionConfidence::Guessed) => TelemetryActionConf::Guessed,
            None => TelemetryActionConf::Unresolved,
        };
        TelemetryStep {
            step: self.step,
            condition: self.condition,
            progress: self.progress,
            quality: self.quality,
            durability: self.durability,
            cp: self.cp,
            buffs_mask,
            recommended_action: self.top3.first().map(|a| a.action),
            inferred_actual_action: self.inferred_action,
            action_conf,
            action_succeeded: self.action_succeeded,
            is_terminal: self.is_terminal,
            top1_winrate: self.effective_winrate(),
            root_u: self.root_u,
            root_est_steps: self.root_est_steps,
            physics_residual_ok: self.physics_residual_ok,
        }
    }
}

/// Optional retention policy controlling local SQLite age and disk footprint caps.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct RetentionPolicy {
    pub enabled: bool,
    pub max_days: Option<u32>,
    pub max_mb: Option<u32>,
}

impl Default for RetentionPolicy {
    fn default() -> Self {
        Self {
            enabled: true,
            max_days: None,
            max_mb: Some(DEFAULT_HISTORY_MAX_MB),
        }
    }
}

/// Result counts returned by retention pruning.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RetentionStats {
    pub deleted_by_age: usize,
    pub deleted_by_size: usize,
    pub deleted_expired_aborted: usize,
}

/// Aggregate storage & upload telemetry statistics for Settings UI display.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HistoryStorageStats {
    pub total_sessions: u64,
    pub db_bytes: u64,
    pub pending_upload_count: u64,
    pub uploaded_count: u64,
}

/// Honest completeness facts derived directly from a session's recorded `steps`
/// (zero guessing, 100% backward-compatible with legacy `trace_gz` records).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct TraceCompleteness {
    /// First recorded step starts at `craft_step > 1` (joined mid-craft).
    pub started_mid_craft: bool,
    /// First observed `craft_step` when `started_mid_craft` is true.
    pub first_step: Option<u16>,
    /// Trajectory contains missing step gaps (`next.step > prev.step + 1`).
    pub has_step_gaps: bool,
    /// Inclusive missing `craft_step` ranges `(start, end)`.
    pub missing_ranges: Vec<(u16, u16)>,
    /// Terminal outcome was inferred from GCD press + immediate window close.
    pub terminal_inferred: bool,
}

impl TraceCompleteness {
    pub fn from_steps(steps: &[HistoryStep]) -> Self {
        let mut out = Self::default();
        if steps.is_empty() {
            return out;
        }
        let first = steps[0].step;
        if first > 1 {
            out.started_mid_craft = true;
            out.first_step = Some(first);
        }
        let mut prev_step = first;
        for s in steps {
            if s.is_terminal && s.terminal_inferred {
                out.terminal_inferred = true;
            }
            if s.step > prev_step.saturating_add(1) {
                out.has_step_gaps = true;
                out.missing_ranges.push((prev_step + 1, s.step - 1));
            }
            if s.step > prev_step {
                prev_step = s.step;
            }
        }
        out
    }

    /// Whether the recorded trajectory covers the craft continuously from step #1 without
    /// missing intermediate steps.
    ///
    /// Note: in FFXIV the synthesis window closes immediately when the finishing action completes
    /// or breaks a craft, so `terminal_inferred == true` is the normal end-of-craft path and does
    /// NOT make a continuous step-1-to-finish trace incomplete.
    pub fn is_complete(&self) -> bool {
        !self.started_mid_craft && !self.has_step_gaps
    }

    /// Compact understated sidebar label (`None` for continuous step-1-to-finish records).
    pub fn compact_badge_cn(&self) -> Option<&'static str> {
        if self.has_step_gaps {
            Some("不完整")
        } else if self.started_mid_craft {
            Some("中途")
        } else {
            None
        }
    }

    /// Concise, factual explanation line for the replay page header (`None` for complete records).
    pub fn detail_summary_cn(&self) -> Option<String> {
        if self.is_complete() {
            return None;
        }
        let mut parts: Vec<String> = Vec::new();
        if let Some(first) = self.first_step.filter(|_| self.started_mid_craft) {
            parts.push(format!("从工次 #{first} 接入"));
        }
        if !self.missing_ranges.is_empty() {
            let ranges: Vec<String> = self
                .missing_ranges
                .iter()
                .map(|&(a, b)| {
                    if a == b {
                        format!("#{a}")
                    } else {
                        format!("#{a}–#{b}")
                    }
                })
                .collect();
            parts.push(format!("中间缺失 {}", ranges.join("、")));
        } else if self.has_step_gaps {
            parts.push("中间存在缺失工次".to_string());
        }
        if self.terminal_inferred {
            parts.push("终局由关窗推断".to_string());
        }
        if parts.is_empty() {
            None
        } else {
            Some(format!("部分记录：{}", parts.join(" · ")))
        }
    }

    fn from_cached_columns(
        started_mid_craft: bool,
        first_step: u16,
        has_step_gaps: bool,
        terminal_inferred: bool,
        missing_ranges_raw: &str,
    ) -> Self {
        let missing_ranges = decode_missing_ranges(missing_ranges_raw);
        Self {
            started_mid_craft,
            first_step: if started_mid_craft {
                Some(first_step.max(1))
            } else {
                None
            },
            has_step_gaps: has_step_gaps || !missing_ranges.is_empty(),
            missing_ranges,
            terminal_inferred,
        }
    }

    fn cached_first_step_col(&self) -> i64 {
        i64::from(self.first_step.unwrap_or(1))
    }

    fn encode_missing_ranges(&self) -> String {
        encode_missing_ranges(&self.missing_ranges)
    }
}

fn encode_missing_ranges(ranges: &[(u16, u16)]) -> String {
    if ranges.is_empty() {
        return String::new();
    }
    let mut out = String::new();
    for (idx, &(start, end)) in ranges.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{start}-{end}");
    }
    out
}

fn decode_missing_ranges(raw: &str) -> Vec<(u16, u16)> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    for part in trimmed.split(',') {
        let Some((a_str, b_str)) = part.split_once('-') else {
            continue;
        };
        if let (Ok(a), Ok(b)) = (a_str.trim().parse::<u16>(), b_str.trim().parse::<u16>()) {
            out.push((a, b));
        }
    }
    out
}

/// Default retention age for hidden `aborted` / `ocr_lost` rows before auto-pruning (seconds).
pub const ABORTED_PRUNE_AGE_SECS: i64 = 60;

/// Initial metadata passed when opening a new crafting session row in `history.db`.
#[derive(Debug, Clone)]
pub struct NewHistorySession {
    pub id: String,
    /// Optional explicit per-craft UUID v4; when `None` or invalid, `begin_session` generates a fresh UUID v4.
    pub report_uuid: Option<String>,
    pub started_at: i64,
    pub recipe_id: Option<u32>,
    pub recipe_name: String,
    pub conditions_flag: u16,
    pub rlvl: u16,
    pub is_expert: bool,
    pub is_collectable: bool,
    pub splendorous_175: bool,
    pub cosmic_steady_hand_charges: u8,
    pub material_miracle_charges: u8,
    pub initial_quality: u32,
    pub max_progress: u32,
    pub max_quality: u32,
    pub target_quality: Option<u32>,
    pub max_durability: u16,
    pub goal_mode: TelemetryGoalMode,
    pub collectible_thresholds: [u32; 3],
    pub job_id: u8,
    pub job_level: u8,
    pub craftsmanship: u16,
    pub control: u16,
    pub cp: u16,
    pub specialist: bool,
    pub available_actions_mask: u64,
    pub model_id: String,
    pub model_abi: u32,
    pub model_sha256: String,
    pub engine: String,
    pub solver_mode: TelemetrySolverMode,
    pub solver_strategy: TelemetrySolverStrategy,
    pub speed_pref: f32,
    pub budget_ms: u32,
    pub solver_threads: u8,
    pub cpu_isa: TelemetryCpuIsa,
    pub app_version: String,
    pub platform: String,
}

/// Updated crafter stats / toggles header synced onto an active `sessions` row
/// without splitting the session or mutating already-committed historical steps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HistoryCrafterHeader {
    pub job_id: u8,
    pub job_level: u8,
    pub craftsmanship: u16,
    pub control: u16,
    pub cp: u16,
    pub specialist: bool,
    pub splendorous_175: bool,
    pub available_actions_mask: u64,
}

/// Incremental step progress update written on every advancing crafting step.
#[derive(Debug, Clone, Copy)]
pub struct HistoryProgressUpdate<'a> {
    pub steps: &'a [HistoryStep],
    pub final_progress: u32,
    pub final_quality: u32,
    pub total_steps: u16,
}

/// Lightweight summary row for replay list display (with derived trace completeness metadata).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HistorySessionSummary {
    pub id: String,
    pub started_at: i64,
    pub ended_at: Option<i64>,
    pub recipe_id: Option<u32>,
    pub recipe_name: String,
    pub is_expert: bool,
    pub is_collectable: bool,
    pub job_id: u8,
    pub outcome: HistoryOutcome,
    pub final_progress: u32,
    pub max_progress: u32,
    pub final_quality: u32,
    pub max_quality: u32,
    pub target_quality: Option<u32>,
    pub max_durability: u16,
    pub total_steps: u16,
    pub uploaded_at: Option<i64>,
    pub completeness: TraceCompleteness,
}

impl HistorySessionSummary {
    /// Whether the craft completed and hit the target/max quality threshold.
    pub fn reached_full_quality(&self) -> bool {
        if self.outcome != HistoryOutcome::Completed {
            return false;
        }
        let goal = self
            .target_quality
            .filter(|&q| q > 0)
            .unwrap_or(self.max_quality);
        goal > 0 && self.final_quality >= goal
    }
}

/// Full hydrated crafting session including decompressed `steps`.
#[derive(Debug, Clone, PartialEq)]
pub struct HistorySessionRecord {
    pub id: String,
    pub report_uuid: String,
    pub started_at: i64,
    pub ended_at: Option<i64>,
    pub recipe_id: Option<u32>,
    pub recipe_name: String,
    pub conditions_flag: u16,
    pub rlvl: u16,
    pub is_expert: bool,
    pub is_collectable: bool,
    pub splendorous_175: bool,
    pub cosmic_steady_hand_charges: u8,
    pub material_miracle_charges: u8,
    pub initial_quality: u32,
    pub goal_mode: TelemetryGoalMode,
    pub collectible_thresholds: [u32; 3],
    pub job_id: u8,
    pub job_level: u8,
    pub craftsmanship: u16,
    pub control: u16,
    pub cp: u16,
    pub specialist: bool,
    pub available_actions_mask: u64,
    pub model_id: String,
    pub model_abi: u32,
    pub model_sha256: String,
    pub engine: String,
    pub solver_mode: TelemetrySolverMode,
    pub solver_strategy: TelemetrySolverStrategy,
    pub speed_pref: f32,
    pub budget_ms: u32,
    pub solver_threads: u8,
    pub cpu_isa: TelemetryCpuIsa,
    pub mean_step_ms: f32,
    pub mean_sims_per_step: u32,
    pub app_version: String,
    pub platform: String,
    pub outcome: HistoryOutcome,
    pub final_progress: u32,
    pub max_progress: u32,
    pub final_quality: u32,
    pub max_quality: u32,
    pub target_quality: Option<u32>,
    pub max_durability: u16,
    pub total_steps: u16,
    pub advancing_steps: u16,
    pub clean_transitions: u16,
    pub trace_bytes: u64,
    pub uploaded_at: Option<i64>,
    pub upload_rejected_at: Option<i64>,
    pub steps: Vec<HistoryStep>,
}

/// Lossless zero-PII JSONL export record for `icexiv-craft-rl` training and offline replay.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HistoryExportRecordV1 {
    pub schema_version: u32,
    pub session_id: String,
    pub session_hash: String,
    pub started_at: i64,
    pub ended_at: Option<i64>,
    pub app_version: String,
    pub platform: String,
    pub engine: String,
    pub model: TelemetryModelInfo,
    pub solver: TelemetrySolverInfo,
    pub recipe: TelemetryRecipeInfo,
    pub max_progress: u32,
    pub max_quality: u32,
    pub target_quality: Option<u32>,
    pub max_durability: u16,
    pub crafter: TelemetryCrafterInfo,
    pub steps: Vec<HistoryStep>,
    pub outcome: TelemetryOutcome,
}

impl HistorySessionRecord {
    /// Derive honest completeness facts (`started_mid_craft`, `has_step_gaps`, `terminal_inferred`)
    /// directly from this record's stored steps.
    pub fn completeness(&self) -> TraceCompleteness {
        TraceCompleteness::from_steps(&self.steps)
    }

    /// Convert this stored session into a canonical zero-PII `CraftTelemetryReportV1`
    /// with per-craft UUID v4 `session_id` and optional anonymous `install_id`.
    pub fn to_telemetry_report_with_install_id(
        &self,
        install_id: Option<&str>,
    ) -> CraftTelemetryReportV1 {
        let model =
            TelemetryModelInfo::sanitized(&self.model_id, self.model_abi, &self.model_sha256);
        let (computed_ms, computed_sims) = compute_solver_step_means(&self.steps);
        let mean_step_ms = if self.mean_step_ms > 0.0 {
            self.mean_step_ms
        } else {
            computed_ms
        };
        let mean_sims_per_step = if self.mean_sims_per_step > 0 {
            self.mean_sims_per_step
        } else {
            computed_sims
        };
        let solver = TelemetrySolverInfo {
            mode: self.solver_mode,
            strategy: self.solver_strategy,
            speed_pref: self.speed_pref,
            budget_ms: self.budget_ms,
            threads: self.solver_threads,
            cpu_isa: self.cpu_isa,
            mean_step_ms,
            mean_sims_per_step,
        };
        let initial_quality = if self.initial_quality > 0 {
            self.initial_quality
        } else {
            self.steps
                .first()
                .filter(|s| s.step == 1)
                .map_or(0, |s| s.quality)
        };
        let recipe = TelemetryRecipeInfo {
            recipe_id: self.recipe_id,
            rlvl: self.rlvl,
            conditions_flag: self.conditions_flag,
            is_expert: self.is_expert,
            is_collectable: self.is_collectable,
            splendorous_175: self.splendorous_175,
            cosmic_steady_hand_charges: self.cosmic_steady_hand_charges,
            initial_quality,
            max_progress: self.max_progress,
            max_quality: self.max_quality,
            max_durability: self.max_durability,
            goal_mode: self.goal_mode,
            collectible_thresholds: self.collectible_thresholds,
            material_miracle_charges: self.material_miracle_charges,
        };
        let crafter = TelemetryCrafterInfo {
            job_id: self.job_id,
            level: self.job_level,
            craftsmanship: self.craftsmanship,
            control: self.control,
            cp: self.cp,
            specialist: self.specialist,
            available_actions_mask: self.available_actions_mask,
        };
        let steps: Vec<TelemetryStep> = self
            .steps
            .iter()
            .map(HistoryStep::to_telemetry_step)
            .collect();
        let app_version = if self.app_version.trim().is_empty() {
            env!("CARGO_PKG_VERSION").to_string()
        } else {
            self.app_version.clone()
        };
        let platform = if self.platform.trim().is_empty() {
            current_platform_slug()
        } else {
            self.platform.clone()
        };

        CraftTelemetryReportV1::build(TelemetryReportInput {
            session_id: Some(self.report_uuid.clone()),
            install_id: install_id.map(ToString::to_string),
            app_version,
            platform,
            model,
            solver,
            recipe,
            crafter,
            steps,
            status: self.outcome.to_telemetry_status(),
            final_progress: self.final_progress,
            final_quality: self.final_quality,
            total_steps: self.total_steps,
            advancing_steps_override: Some(self.advancing_steps),
        })
    }

    /// Convert this stored session into a canonical zero-PII `CraftTelemetryReportV1`
    /// without attaching an `install_id`.
    pub fn to_telemetry_report(&self) -> CraftTelemetryReportV1 {
        self.to_telemetry_report_with_install_id(None)
    }

    /// Convert this stored session into a lossless zero-PII JSONL export record.
    pub fn to_export_record(&self) -> HistoryExportRecordV1 {
        let report = self.to_telemetry_report();
        HistoryExportRecordV1 {
            schema_version: TELEMETRY_REPORT_SCHEMA_VERSION,
            session_id: report.session_id,
            session_hash: report.session_hash,
            started_at: self.started_at,
            ended_at: self.ended_at,
            app_version: report.app_version,
            platform: report.platform,
            engine: sanitize_engine_label(&self.engine),
            model: report.model,
            solver: report.solver,
            recipe: report.recipe,
            max_progress: self.max_progress,
            max_quality: self.max_quality,
            target_quality: self.target_quality,
            max_durability: self.max_durability,
            crafter: report.crafter,
            steps: self.steps.clone(),
            outcome: report.outcome,
        }
    }
}

/// Thread-safe, WAL-mode single-file SQLite store (`history.db`) serving as the single
/// source of truth for local crafting replay, JSONL export, future analytics/heatmaps,
/// and splitrail-style incremental anonymous telemetry uploads.
pub struct HistoryDb {
    path: PathBuf,
    conn: Mutex<Connection>,
}

impl HistoryDb {
    /// Open (or create) `history.db` at `path`, run `PRAGMA quick_check(1)`, configure WAL +
    /// incremental vacuum, run numbered `PRAGMA user_version` migrations, and recover any
    /// crash-orphaned `in_progress` rows to `aborted`.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, HistoryError> {
        Self::open_raw(path.as_ref())
    }

    /// Open (or create) `history.db` at `path` with automatic corruption quarantine & recovery.
    ///
    /// Runs `PRAGMA quick_check(1)` on open. If opening, integrity check, or schema migration
    /// fails with SQLite corruption (`SQLITE_CORRUPT`, `SQLITE_NOTADB`, or non-`ok` quick_check),
    /// quarantines the corrupt `history.db` (plus `-wal` and `-shm` if present) to
    /// `history.db.corrupt.<unix_ts>` in the same directory, recreates a clean `history.db`, and
    /// returns `Some(HistoryRecoveryNotice { backup_path, reason })`.
    pub fn open_with_recovery(
        path: impl AsRef<Path>,
    ) -> Result<(Self, Option<HistoryRecoveryNotice>), String> {
        let path = path.as_ref();
        match Self::open_raw(path) {
            Ok(db) => Ok((db, None)),
            Err(err) if is_corruption_error(&err) => {
                let reason = err.to_string();
                let backup_path = quarantine_corrupt_db_files(path).map_err(|io_err| {
                    format!(
                        "failed to quarantine corrupt history.db ({}): {io_err}",
                        path.display()
                    )
                })?;
                tracing::error!(
                    path = %path.display(),
                    backup_path = %backup_path.display(),
                    reason = %reason,
                    "corrupt history.db quarantined; recreating clean database"
                );
                let db = Self::open_raw(path).map_err(|recreate_err| {
                    format!(
                        "quarantined corrupt history.db to {} but failed to recreate clean database: {recreate_err}",
                        backup_path.display()
                    )
                })?;
                Ok((
                    db,
                    Some(HistoryRecoveryNotice {
                        backup_path,
                        reason,
                    }),
                ))
            }
            Err(err) => Err(err.to_string()),
        }
    }

    /// Open `history.db` at the resolved default path with automatic corruption quarantine & recovery.
    pub fn open_default_with_recovery() -> Result<(Self, Option<HistoryRecoveryNotice>), String> {
        Self::open_with_recovery(resolve_history_db_path(None))
    }

    fn open_raw(path: &Path) -> Result<Self, HistoryError> {
        let path = path.to_path_buf();
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent)?;
        }
        check_sqlite_file_header(&path)?;
        let mut conn = Connection::open(&path)?;
        conn.execute_batch("PRAGMA busy_timeout = 5000;")?;
        check_database_integrity(&conn)?;
        conn.execute_batch(
            "PRAGMA auto_vacuum = INCREMENTAL;
             PRAGMA journal_mode = WAL;
             PRAGMA synchronous = NORMAL;
             PRAGMA busy_timeout = 5000;",
        )?;
        migrate_schema(&mut conn)?;

        let db = Self {
            path,
            conn: Mutex::new(conn),
        };
        let _ = db.recover_in_progress_sessions()?;
        Ok(db)
    }

    /// Open an isolated, purely in-memory SQLite `HistoryDb` (zero disk I/O).
    /// Used by `--sim` interactive UI sandbox mode and isolated tests.
    pub fn open_in_memory() -> Result<Self, HistoryError> {
        let mut conn = Connection::open_in_memory()?;
        conn.execute_batch(
            "PRAGMA auto_vacuum = INCREMENTAL;
             PRAGMA busy_timeout = 5000;",
        )?;
        migrate_schema(&mut conn)?;
        Ok(Self {
            path: PathBuf::from(":memory:"),
            conn: Mutex::new(conn),
        })
    }

    /// Open `history.db` at the resolved default path (`ICEXIV_CRAFT_HELPER_HISTORY_DB` or XDG data dir).
    pub fn open_default() -> Result<Self, HistoryError> {
        Self::open(resolve_history_db_path(None))
    }

    /// Return the current SQLite `PRAGMA user_version` of this history database.
    pub fn schema_version(&self) -> Result<u32, HistoryError> {
        let conn = self.conn.lock().map_err(|_| HistoryError::LockPoisoned)?;
        let version: u32 = conn.query_row("PRAGMA user_version", [], |row| row.get(0))?;
        Ok(version)
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Mark any leftover `in_progress` rows (e.g. after an unclean crash or kill) as `aborted`.
    /// Any empty 0-step `in_progress` stub (never recorded a step) is removed rather than turned
    /// into a phantom 0-step aborted record.
    pub fn recover_in_progress_sessions(&self) -> Result<usize, HistoryError> {
        let conn = self.conn.lock().map_err(|_| HistoryError::LockPoisoned)?;
        let _ = conn.execute(
            "DELETE FROM sessions
             WHERE outcome = 'in_progress'
               AND total_steps = 0",
            [],
        )?;
        let updated = conn.execute(
            "UPDATE sessions
             SET outcome = 'aborted',
                 ended_at = COALESCE(ended_at, started_at)
             WHERE outcome = 'in_progress'",
            [],
        )?;
        Ok(updated)
    }

    /// Insert a newly started crafting session in `in_progress` state (crash-safe opening write).
    pub fn begin_session(&self, session: &NewHistorySession) -> Result<(), HistoryError> {
        let conn = self.conn.lock().map_err(|_| HistoryError::LockPoisoned)?;
        let empty_gz = compress_trace(&[])?;
        let trace_bytes = empty_gz.len() as i64;
        let sanitized_model = TelemetryModelInfo::sanitized(
            &session.model_id,
            session.model_abi,
            &session.model_sha256,
        );
        let report_uuid = session
            .report_uuid
            .as_deref()
            .filter(|id| is_valid_uuid_v4(id))
            .map(ToString::to_string)
            .unwrap_or_else(generate_uuid_v4);

        conn.execute(
            "INSERT OR REPLACE INTO sessions (
                id, report_uuid, started_at, ended_at,
                recipe_id, recipe_name, conditions_flag, rlvl,
                is_expert, is_collectable, splendorous_175, cosmic_steady_hand_charges,
                material_miracle_charges, initial_quality, goal_mode,
                collectible_t1, collectible_t2, collectible_t3,
                job_id, job_level, craftsmanship, control, cp, specialist,
                available_actions_mask,
                model_id, model_abi, model_sha256, engine,
                solver_mode, solver_strategy, speed_pref, budget_ms,
                solver_threads, cpu_isa, mean_step_ms, mean_sims_per_step,
                app_version, platform,
                outcome, final_progress, max_progress, final_quality, max_quality,
                target_quality, max_durability,
                total_steps, advancing_steps, clean_transitions,
                trace_gz, trace_bytes, uploaded_at, upload_rejected_at,
                completeness_cached, started_mid_craft, first_step,
                has_step_gaps, terminal_inferred, completeness_missing_ranges
            ) VALUES (
                ?1, ?2, ?3, NULL,
                ?4, ?5, ?6, ?7,
                ?8, ?9, ?10, ?11,
                ?12, ?13, ?14,
                ?15, ?16, ?17,
                ?18, ?19, ?20, ?21, ?22, ?23,
                ?24,
                ?25, ?26, ?27, ?28,
                ?29, ?30, ?31, ?32,
                ?33, ?34, 0.0, 0,
                ?35, ?36,
                'in_progress', 0, ?37, 0, ?38,
                ?39, ?40,
                0, 0, 0,
                ?41, ?42, NULL, NULL,
                1, 0, 1,
                0, 0, ''
            )",
            params![
                session.id,
                report_uuid,
                session.started_at,
                session.recipe_id.map(i64::from),
                session.recipe_name,
                i64::from(session.conditions_flag),
                i64::from(session.rlvl),
                i64::from(session.is_expert),
                i64::from(session.is_collectable),
                i64::from(session.splendorous_175),
                i64::from(session.cosmic_steady_hand_charges),
                i64::from(session.material_miracle_charges),
                i64::from(session.initial_quality),
                session.goal_mode.as_str(),
                i64::from(session.collectible_thresholds[0]),
                i64::from(session.collectible_thresholds[1]),
                i64::from(session.collectible_thresholds[2]),
                i64::from(session.job_id),
                i64::from(session.job_level),
                i64::from(session.craftsmanship),
                i64::from(session.control),
                i64::from(session.cp),
                i64::from(session.specialist),
                session.available_actions_mask as i64,
                sanitized_model.model_id,
                i64::from(sanitized_model.abi_version),
                sanitized_model.sha256_prefix,
                sanitize_engine_label(&session.engine),
                solver_mode_to_str(session.solver_mode),
                solver_strategy_to_str(session.solver_strategy),
                f64::from(session.speed_pref.clamp(0.0, 1.0)),
                i64::from(session.budget_ms),
                i64::from(session.solver_threads),
                session.cpu_isa.as_str(),
                session.app_version,
                session.platform,
                i64::from(session.max_progress),
                i64::from(session.max_quality),
                session.target_quality.map(i64::from),
                i64::from(session.max_durability),
                empty_gz,
                trace_bytes,
            ],
        )?;
        Ok(())
    }

    /// Synchronize updated crafter stats/toggles onto an active session row header
    /// without splitting the session or altering already-committed history steps.
    pub fn update_session_crafter_header(
        &self,
        id: &str,
        header: &HistoryCrafterHeader,
    ) -> Result<(), HistoryError> {
        let conn = self.conn.lock().map_err(|_| HistoryError::LockPoisoned)?;
        conn.execute(
            "UPDATE sessions
             SET job_id = ?2,
                 job_level = ?3,
                 craftsmanship = ?4,
                 control = ?5,
                 cp = ?6,
                 specialist = ?7,
                 splendorous_175 = ?8,
                 available_actions_mask = ?9
             WHERE id = ?1",
            params![
                id,
                i64::from(header.job_id),
                i64::from(header.job_level),
                i64::from(header.craftsmanship),
                i64::from(header.control),
                i64::from(header.cp),
                i64::from(header.specialist),
                i64::from(header.splendorous_175),
                header.available_actions_mask as i64,
            ],
        )?;
        Ok(())
    }

    /// Persist incremental step trace and counters for an `in_progress` session.
    pub fn update_session_progress(
        &self,
        id: &str,
        update: &HistoryProgressUpdate<'_>,
    ) -> Result<(), HistoryError> {
        let trace_gz = compress_trace(update.steps)?;
        let trace_bytes = trace_gz.len() as i64;
        let (advancing_steps, clean_transitions) = compute_step_counters(update.steps);
        let total_steps = compute_effective_total_steps(update.total_steps, update.steps);
        let (mean_step_ms, mean_sims_per_step) = compute_solver_step_means(update.steps);
        let completeness = TraceCompleteness::from_steps(update.steps);
        let missing_ranges = completeness.encode_missing_ranges();

        let conn = self.conn.lock().map_err(|_| HistoryError::LockPoisoned)?;
        conn.execute(
            "UPDATE sessions
             SET final_progress = ?2,
                 final_quality = ?3,
                 total_steps = ?4,
                 advancing_steps = ?5,
                 clean_transitions = ?6,
                 mean_step_ms = ?7,
                 mean_sims_per_step = ?8,
                 trace_gz = ?9,
                 trace_bytes = ?10,
                 completeness_cached = 1,
                 started_mid_craft = ?11,
                 first_step = ?12,
                 has_step_gaps = ?13,
                 terminal_inferred = ?14,
                 completeness_missing_ranges = ?15
             WHERE id = ?1",
            params![
                id,
                i64::from(update.final_progress),
                i64::from(update.final_quality),
                i64::from(total_steps),
                i64::from(advancing_steps),
                i64::from(clean_transitions),
                f64::from(mean_step_ms),
                i64::from(mean_sims_per_step),
                trace_gz,
                trace_bytes,
                i64::from(completeness.started_mid_craft),
                completeness.cached_first_step_col(),
                i64::from(completeness.has_step_gaps),
                i64::from(completeness.terminal_inferred),
                missing_ranges,
            ],
        )?;
        Ok(())
    }

    /// Finalize an active session with its terminal outcome, `ended_at`, compressed trace,
    /// and apply optional age/size retention pruning.
    pub fn finish_session(
        &self,
        id: &str,
        outcome: HistoryOutcome,
        ended_at: i64,
        update: &HistoryProgressUpdate<'_>,
        policy: &RetentionPolicy,
    ) -> Result<RetentionStats, HistoryError> {
        let trace_gz = compress_trace(update.steps)?;
        let trace_bytes = trace_gz.len() as i64;
        let (advancing_steps, clean_transitions) = compute_step_counters(update.steps);
        let total_steps = compute_effective_total_steps(update.total_steps, update.steps);
        let (mean_step_ms, mean_sims_per_step) = compute_solver_step_means(update.steps);
        let completeness = TraceCompleteness::from_steps(update.steps);
        let missing_ranges = completeness.encode_missing_ranges();

        {
            let conn = self.conn.lock().map_err(|_| HistoryError::LockPoisoned)?;
            conn.execute(
                "UPDATE sessions
                 SET outcome = ?2,
                     ended_at = ?3,
                     final_progress = ?4,
                     final_quality = ?5,
                     total_steps = ?6,
                     advancing_steps = ?7,
                     clean_transitions = ?8,
                     mean_step_ms = ?9,
                     mean_sims_per_step = ?10,
                     trace_gz = ?11,
                     trace_bytes = ?12,
                     completeness_cached = 1,
                     started_mid_craft = ?13,
                     first_step = ?14,
                     has_step_gaps = ?15,
                     terminal_inferred = ?16,
                     completeness_missing_ranges = ?17
                 WHERE id = ?1",
                params![
                    id,
                    outcome.as_str(),
                    ended_at,
                    i64::from(update.final_progress),
                    i64::from(update.final_quality),
                    i64::from(total_steps),
                    i64::from(advancing_steps),
                    i64::from(clean_transitions),
                    f64::from(mean_step_ms),
                    i64::from(mean_sims_per_step),
                    trace_gz,
                    trace_bytes,
                    i64::from(completeness.started_mid_craft),
                    completeness.cached_first_step_col(),
                    i64::from(completeness.has_step_gaps),
                    i64::from(completeness.terminal_inferred),
                    missing_ranges,
                ],
            )?;
        }

        self.apply_retention_inner(
            policy.max_days,
            policy.max_mb.map(|mb| u64::from(mb) * 1024 * 1024),
            ended_at.max(unix_now_secs()),
            ended_at,
        )
    }

    /// Convenience one-shot insert of a completed/broken/aborted/ocr_lost crafting session.
    #[allow(clippy::too_many_arguments)]
    pub fn insert_completed_session(
        &self,
        session: &NewHistorySession,
        outcome: HistoryOutcome,
        ended_at: i64,
        steps: &[HistoryStep],
        final_progress: u32,
        final_quality: u32,
        total_steps: u16,
        policy: &RetentionPolicy,
    ) -> Result<RetentionStats, HistoryError> {
        self.begin_session(session)?;
        self.finish_session(
            &session.id,
            outcome,
            ended_at,
            &HistoryProgressUpdate {
                steps,
                final_progress,
                final_quality,
                total_steps,
            },
            policy,
        )
    }

    /// Delete expired `aborted` / `ocr_lost` rows older than `max_age_secs` (beyond the seamless resume
    /// window) without touching any `completed`, `broken`, or active `in_progress` rows.
    pub fn prune_expired_aborted(
        &self,
        now_secs: i64,
        max_age_secs: i64,
    ) -> Result<usize, HistoryError> {
        let conn = self.conn.lock().map_err(|_| HistoryError::LockPoisoned)?;
        let cutoff = now_secs.saturating_sub(max_age_secs.max(1));
        let deleted = conn.execute(
            "DELETE FROM sessions
             WHERE outcome IN ('aborted', 'ocr_lost')
               AND COALESCE(ended_at, started_at) < ?1",
            params![cutoff],
        )?;
        if deleted > 0 {
            let _ = conn.execute_batch("PRAGMA incremental_vacuum;");
        }
        Ok(deleted)
    }

    /// Enforce optional retention limits (`max_days` and `max_mb`) plus expired-aborted cleanup
    /// using lightweight incremental deletion and `PRAGMA incremental_vacuum`.
    pub fn apply_retention(
        &self,
        policy: &RetentionPolicy,
        now_secs: i64,
    ) -> Result<RetentionStats, HistoryError> {
        let max_bytes = policy.max_mb.map(|mb| u64::from(mb) * 1024 * 1024);
        self.apply_retention_with_byte_limit(policy.max_days, max_bytes, now_secs)
    }

    /// Enforce retention with an explicit byte budget (also used directly in unit tests).
    pub fn apply_retention_with_byte_limit(
        &self,
        max_days: Option<u32>,
        max_bytes: Option<u64>,
        now_secs: i64,
    ) -> Result<RetentionStats, HistoryError> {
        self.apply_retention_inner(max_days, max_bytes, now_secs, now_secs)
    }

    fn apply_retention_inner(
        &self,
        max_days: Option<u32>,
        max_bytes: Option<u64>,
        now_secs: i64,
        aborted_now_secs: i64,
    ) -> Result<RetentionStats, HistoryError> {
        let mut stats = RetentionStats::default();
        let conn = self.conn.lock().map_err(|_| HistoryError::LockPoisoned)?;

        // Purge expired hidden `aborted` / `ocr_lost` rows (never touches `completed`, `broken`, or `in_progress`).
        let aborted_cutoff = aborted_now_secs.saturating_sub(ABORTED_PRUNE_AGE_SECS);
        stats.deleted_expired_aborted = conn.execute(
            "DELETE FROM sessions
             WHERE outcome IN ('aborted', 'ocr_lost')
               AND COALESCE(ended_at, started_at) < ?1",
            params![aborted_cutoff],
        )?;
        if stats.deleted_expired_aborted > 0 {
            let _ = conn.execute_batch("PRAGMA incremental_vacuum;");
        }

        if let Some(days) = max_days {
            let cutoff = now_secs.saturating_sub(i64::from(days) * 86_400);
            stats.deleted_by_age = conn.execute(
                "DELETE FROM sessions WHERE outcome != 'in_progress' AND started_at < ?1",
                params![cutoff],
            )?;
            if stats.deleted_by_age > 0 {
                let _ = conn.execute_batch("PRAGMA incremental_vacuum;");
            }
        }

        if let Some(limit_bytes) = max_bytes {
            // Evict oldest rows in batches using lightweight incremental vacuum only;
            // never run full VACUUM inside the delete loop.
            loop {
                let est_bytes: i64 = conn.query_row(
                    "SELECT COALESCE(SUM(trace_bytes + 512), 0) FROM sessions",
                    [],
                    |row| row.get(0),
                )?;
                let (live_bytes, shm_bytes) = if self.path == Path::new(":memory:") {
                    (0, 0)
                } else {
                    let shm = fs::metadata(append_os_suffix(&self.path, "-shm"))
                        .map(|m| m.len())
                        .unwrap_or(0);
                    (compute_live_page_bytes(&conn), shm)
                };
                let effective_bytes = (est_bytes.max(0) as u64)
                    .max(live_bytes)
                    .saturating_add(shm_bytes);
                if effective_bytes <= limit_bytes {
                    break;
                }

                let deleted = conn.execute(
                    "DELETE FROM sessions
                     WHERE id IN (
                         SELECT id FROM sessions
                         WHERE outcome != 'in_progress'
                         ORDER BY started_at ASC, rowid ASC
                         LIMIT 20
                     )",
                    [],
                )?;
                if deleted == 0 {
                    break;
                }
                stats.deleted_by_size += deleted;
                let _ = conn.execute_batch("PRAGMA incremental_vacuum;");
            }

            // Compact at most ONCE after all batch deletes finish, and only if on-disk
            // footprint still exceeds the configured budget.
            if compute_db_footprint_bytes(&self.path) > limit_bytes {
                let _ = conn.execute_batch("VACUUM; PRAGMA wal_checkpoint(TRUNCATE);");
            }
        }

        Ok(stats)
    }

    /// Query storage footprint and upload status counters (including hidden `aborted` / `ocr_lost` rows).
    pub fn storage_stats(&self) -> Result<HistoryStorageStats, HistoryError> {
        self.storage_stats_inner(true)
    }

    /// Query UI-visible storage counters (`total_sessions` counts only `completed`, `broken`,
    /// and active `in_progress` sessions, while `pending_upload_count` strictly matches the
    /// exact SQL upload eligibility filter `query_pending_uploads`).
    pub fn visible_storage_stats(&self) -> Result<HistoryStorageStats, HistoryError> {
        self.storage_stats_inner(false)
    }

    fn storage_stats_inner(
        &self,
        include_aborted: bool,
    ) -> Result<HistoryStorageStats, HistoryError> {
        let conn = self.conn.lock().map_err(|_| HistoryError::LockPoisoned)?;
        let total_sessions: i64 = if include_aborted {
            conn.query_row("SELECT COUNT(*) FROM sessions", [], |r| r.get(0))?
        } else {
            conn.query_row(
                "SELECT COUNT(*) FROM sessions WHERE outcome NOT IN ('aborted', 'ocr_lost')",
                [],
                |r| r.get(0),
            )?
        };
        let pending_upload_count: i64 = conn.query_row(
            COUNT_PENDING_UPLOADS_SQL,
            params![i64::from(MIN_UPLOAD_STEPS)],
            |r| r.get(0),
        )?;
        let uploaded_count: i64 = conn.query_row(
            "SELECT COUNT(*) FROM sessions WHERE uploaded_at IS NOT NULL",
            [],
            |r| r.get(0),
        )?;
        let db_bytes = if self.path == Path::new(":memory:") {
            let page_count: i64 = conn
                .query_row("PRAGMA page_count", [], |r| r.get(0))
                .unwrap_or(0);
            let page_size: i64 = conn
                .query_row("PRAGMA page_size", [], |r| r.get(0))
                .unwrap_or(4096);
            (page_count.max(0) as u64).saturating_mul(page_size.max(0) as u64)
        } else {
            compute_db_footprint_bytes(&self.path)
        };
        Ok(HistoryStorageStats {
            total_sessions: total_sessions.max(0) as u64,
            db_bytes,
            pending_upload_count: pending_upload_count.max(0) as u64,
            uploaded_count: uploaded_count.max(0) as u64,
        })
    }

    /// Delete a single stored session by `id`. Returns `true` if a row was removed.
    pub fn delete_session(&self, id: &str) -> Result<bool, HistoryError> {
        let conn = self.conn.lock().map_err(|_| HistoryError::LockPoisoned)?;
        let deleted = conn.execute("DELETE FROM sessions WHERE id = ?1", params![id])?;
        if deleted > 0 {
            let _ = conn.execute_batch("PRAGMA incremental_vacuum;");
        }
        Ok(deleted > 0)
    }

    /// Delete all stored sessions and reclaim disk space via `VACUUM`.
    pub fn clear_all(&self) -> Result<u64, HistoryError> {
        let conn = self.conn.lock().map_err(|_| HistoryError::LockPoisoned)?;
        let deleted = conn.execute("DELETE FROM sessions", [])?;
        let _ = conn.execute_batch("PRAGMA wal_checkpoint(TRUNCATE); VACUUM;");
        Ok(deleted as u64)
    }

    /// List most recent sessions (lightweight metadata only, without decompressing `trace_gz`).
    pub fn list_recent_sessions(
        &self,
        limit: usize,
    ) -> Result<Vec<HistorySessionSummary>, HistoryError> {
        self.list_recent_sessions_inner(limit, true)
    }

    /// List most recent UI-visible sessions (`completed`, `broken`, and active `in_progress`),
    /// completely hiding internal `aborted` / `ocr_lost` resume rows from the sidebar and history counters.
    pub fn list_recent_visible_sessions(
        &self,
        limit: usize,
    ) -> Result<Vec<HistorySessionSummary>, HistoryError> {
        self.list_recent_sessions_inner(limit, false)
    }

    fn list_recent_sessions_inner(
        &self,
        limit: usize,
        include_aborted: bool,
    ) -> Result<Vec<HistorySessionSummary>, HistoryError> {
        let conn = self.conn.lock().map_err(|_| HistoryError::LockPoisoned)?;
        let sql = if include_aborted {
            "SELECT
                id, started_at, ended_at,
                recipe_id, recipe_name, is_expert, is_collectable,
                job_id, outcome,
                final_progress, max_progress, final_quality, max_quality,
                target_quality, max_durability, total_steps, uploaded_at,
                completeness_cached, started_mid_craft, first_step,
                has_step_gaps, terminal_inferred, completeness_missing_ranges
             FROM sessions
             ORDER BY started_at DESC, rowid DESC
             LIMIT ?1"
        } else {
            "SELECT
                id, started_at, ended_at,
                recipe_id, recipe_name, is_expert, is_collectable,
                job_id, outcome,
                final_progress, max_progress, final_quality, max_quality,
                target_quality, max_durability, total_steps, uploaded_at,
                completeness_cached, started_mid_craft, first_step,
                has_step_gaps, terminal_inferred, completeness_missing_ranges
             FROM sessions
             WHERE outcome NOT IN ('aborted', 'ocr_lost')
             ORDER BY started_at DESC, rowid DESC
             LIMIT ?1"
        };
        let mut out = Vec::new();
        let mut uncached_indices = Vec::new();
        {
            let mut stmt = conn.prepare(sql)?;
            let rows = stmt.query_map(params![limit as i64], |row| {
                let cached = row.get::<_, Option<i64>>(17)?.unwrap_or(0) != 0;
                let completeness = if cached {
                    let started_mid_craft = row.get::<_, Option<i64>>(18)?.unwrap_or(0) != 0;
                    let first_step = row
                        .get::<_, Option<i64>>(19)?
                        .unwrap_or(1)
                        .clamp(1, i64::from(u16::MAX)) as u16;
                    let has_step_gaps = row.get::<_, Option<i64>>(20)?.unwrap_or(0) != 0;
                    let terminal_inferred = row.get::<_, Option<i64>>(21)?.unwrap_or(0) != 0;
                    let missing_ranges_raw = row.get::<_, Option<String>>(22)?.unwrap_or_default();
                    TraceCompleteness::from_cached_columns(
                        started_mid_craft,
                        first_step,
                        has_step_gaps,
                        terminal_inferred,
                        &missing_ranges_raw,
                    )
                } else {
                    TraceCompleteness::default()
                };
                Ok((
                    cached,
                    HistorySessionSummary {
                        id: row.get(0)?,
                        started_at: row.get(1)?,
                        ended_at: row.get(2)?,
                        recipe_id: row.get::<_, Option<i64>>(3)?.map(|v| v.max(0) as u32),
                        recipe_name: row.get(4)?,
                        is_expert: row.get::<_, i64>(5)? != 0,
                        is_collectable: row.get::<_, i64>(6)? != 0,
                        job_id: row.get::<_, i64>(7)?.clamp(0, 255) as u8,
                        outcome: HistoryOutcome::from_db_str(&row.get::<_, String>(8)?),
                        final_progress: row.get::<_, i64>(9)?.max(0) as u32,
                        max_progress: row.get::<_, i64>(10)?.max(0) as u32,
                        final_quality: row.get::<_, i64>(11)?.max(0) as u32,
                        max_quality: row.get::<_, i64>(12)?.max(0) as u32,
                        target_quality: row.get::<_, Option<i64>>(13)?.map(|v| v.max(0) as u32),
                        max_durability: row.get::<_, i64>(14)?.clamp(0, i64::from(u16::MAX)) as u16,
                        total_steps: row.get::<_, i64>(15)?.clamp(0, i64::from(u16::MAX)) as u16,
                        uploaded_at: row.get(16)?,
                        completeness,
                    },
                ))
            })?;
            for item in rows {
                let (cached, summary) = item?;
                if !cached {
                    uncached_indices.push(out.len());
                }
                out.push(summary);
            }
        }

        // Only fall back to reading and gunzipping `trace_gz` for uncached rows (`completeness_cached == 0`).
        if !uncached_indices.is_empty() {
            let mut trace_stmt = conn.prepare("SELECT trace_gz FROM sessions WHERE id = ?1")?;
            for idx in uncached_indices {
                let id = out[idx].id.clone();
                if let Some(trace_gz) = trace_stmt
                    .query_row(params![id], |r| r.get::<_, Vec<u8>>(0))
                    .optional()?
                {
                    out[idx].completeness = decompress_trace(&trace_gz)
                        .map(|steps| TraceCompleteness::from_steps(&steps))
                        .unwrap_or_default();
                }
            }
        }
        Ok(out)
    }

    /// Load a single full session by `id`, decompressing `trace_gz` into `steps`.
    pub fn load_session(&self, id: &str) -> Result<Option<HistorySessionRecord>, HistoryError> {
        let conn = self.conn.lock().map_err(|_| HistoryError::LockPoisoned)?;
        let mut stmt = conn.prepare(SELECT_FULL_SESSION_BY_ID_SQL)?;
        let row_opt = stmt.query_row(params![id], row_to_raw_session).optional()?;
        match row_opt {
            Some(raw) => Ok(Some(raw.hydrate()?)),
            None => Ok(None),
        }
    }

    /// Query completed/broken/aborted/ocr_lost sessions eligible for incremental anonymous upload
    /// (`WHERE outcome != 'in_progress' AND uploaded_at IS NULL AND upload_rejected_at IS NULL AND advancing_steps >= 3`).
    pub fn query_pending_uploads(
        &self,
        limit: usize,
    ) -> Result<Vec<HistorySessionRecord>, HistoryError> {
        let conn = self.conn.lock().map_err(|_| HistoryError::LockPoisoned)?;
        let mut stmt = conn.prepare(SELECT_PENDING_UPLOADS_SQL)?;
        let raw_rows = stmt.query_map(
            params![i64::from(MIN_UPLOAD_STEPS), limit.max(1) as i64],
            row_to_raw_session,
        )?;
        let mut out = Vec::new();
        for raw in raw_rows {
            let raw = raw?;
            match raw.hydrate() {
                Ok(rec) => out.push(rec),
                Err(err) => {
                    tracing::debug!(error = %err, "skipping corrupt trace row during upload query");
                }
            }
        }
        Ok(out)
    }

    /// Atomically mark a batch of session IDs as uploaded inside a single SQLite transaction.
    pub fn mark_uploaded(&self, ids: &[String], uploaded_at: i64) -> Result<usize, HistoryError> {
        if ids.is_empty() {
            return Ok(0);
        }
        let mut conn = self.conn.lock().map_err(|_| HistoryError::LockPoisoned)?;
        let tx = conn.transaction()?;
        let mut updated = 0usize;
        {
            let mut stmt = tx.prepare(
                "UPDATE sessions SET uploaded_at = ?1 WHERE id = ?2 AND uploaded_at IS NULL",
            )?;
            for id in ids {
                updated += stmt.execute(params![uploaded_at, id])?;
            }
        }
        tx.commit()?;
        Ok(updated)
    }

    /// Atomically mark a batch of session IDs as permanently rejected by the telemetry server
    /// (HTTP 400 / 413 / 422) so they are removed from the upload queue without inflating
    /// `uploaded_count` and never head-of-line block newer sessions behind them.
    pub fn mark_upload_rejected(
        &self,
        ids: &[String],
        rejected_at: i64,
    ) -> Result<usize, HistoryError> {
        if ids.is_empty() {
            return Ok(0);
        }
        let mut conn = self.conn.lock().map_err(|_| HistoryError::LockPoisoned)?;
        let tx = conn.transaction()?;
        let mut updated = 0usize;
        {
            let mut stmt = tx.prepare(
                "UPDATE sessions
                 SET upload_rejected_at = ?1
                 WHERE id = ?2
                   AND uploaded_at IS NULL
                   AND upload_rejected_at IS NULL",
            )?;
            for id in ids {
                updated += stmt.execute(params![rejected_at, id])?;
            }
        }
        tx.commit()?;
        Ok(updated)
    }

    /// Export sessions from `history.db` as zero-PII JSONL (one JSON record per line)
    /// for `icexiv-craft-rl` training or offline analysis.
    pub fn export_jsonl<W: Write>(
        &self,
        days: Option<u32>,
        now_secs: Option<i64>,
        writer: &mut W,
    ) -> Result<usize, HistoryError> {
        let raw_list = {
            let conn = self.conn.lock().map_err(|_| HistoryError::LockPoisoned)?;
            let mut out = Vec::new();
            if let Some(d) = days {
                let cutoff = now_secs
                    .unwrap_or_else(unix_now_secs)
                    .saturating_sub(i64::from(d) * 86_400);
                let mut stmt = conn.prepare(SELECT_EXPORT_SINCE_SQL)?;
                let rows = stmt.query_map(params![cutoff], row_to_raw_session)?;
                for r in rows {
                    out.push(r?);
                }
            } else {
                let mut stmt = conn.prepare(SELECT_EXPORT_ALL_SQL)?;
                let rows = stmt.query_map([], row_to_raw_session)?;
                for r in rows {
                    out.push(r?);
                }
            }
            out
        };

        let mut exported = 0usize;
        for raw in raw_list {
            let row_id = raw.id.clone();
            let rec = match raw.hydrate() {
                Ok(rec) => rec,
                Err(err) => {
                    tracing::warn!(
                        session_id = %row_id,
                        error = %err,
                        "skipping session with unreadable trace_gz during JSONL export"
                    );
                    continue;
                }
            };
            let export_row = rec.to_export_record();
            serde_json::to_writer(&mut *writer, &export_row)?;
            writer.write_all(b"\n")?;
            exported += 1;
        }
        writer.flush()?;
        Ok(exported)
    }
}

fn check_sqlite_file_header(path: &Path) -> Result<(), HistoryError> {
    const SQLITE_MAGIC: &[u8; 16] = b"SQLite format 3\0";
    let meta = match fs::metadata(path) {
        Ok(m) => m,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(err) => return Err(HistoryError::Io(err)),
    };
    if meta.len() == 0 {
        return Ok(());
    }
    if meta.len() < 100 {
        return Err(HistoryError::Corrupt(format!(
            "file is not a SQLite database (truncated header: {} bytes)",
            meta.len()
        )));
    }
    let mut file = fs::File::open(path)?;
    let mut header = [0u8; 16];
    file.read_exact(&mut header)?;
    if &header != SQLITE_MAGIC {
        return Err(HistoryError::Corrupt(
            "file is not a SQLite database (invalid header magic)".to_string(),
        ));
    }
    Ok(())
}

fn check_database_integrity(conn: &Connection) -> Result<(), HistoryError> {
    let mut stmt = conn.prepare("PRAGMA quick_check(1)")?;
    let mut rows = stmt.query([])?;
    if let Some(row) = rows.next()? {
        let result: String = row.get(0)?;
        if !result.eq_ignore_ascii_case("ok") {
            return Err(HistoryError::Corrupt(format!(
                "PRAGMA quick_check(1) failed: {result}"
            )));
        }
    }
    Ok(())
}

fn is_corruption_error(err: &HistoryError) -> bool {
    match err {
        HistoryError::Corrupt(_) => true,
        HistoryError::Sqlite(sqlite_err) => is_sqlite_corruption(sqlite_err),
        _ => false,
    }
}

fn is_sqlite_corruption(err: &rusqlite::Error) -> bool {
    if err.sqlite_error().is_some_and(|ffi_err| {
        matches!(
            ffi_err.code,
            rusqlite::ErrorCode::DatabaseCorrupt | rusqlite::ErrorCode::NotADatabase
        )
    }) {
        return true;
    }
    let msg = err.to_string().to_ascii_lowercase();
    msg.contains("file is not a database")
        || msg.contains("database disk image is malformed")
        || msg.contains("malformed")
}

fn append_os_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(suffix);
    PathBuf::from(os)
}

fn allocate_corrupt_backup_path(db_path: &Path) -> PathBuf {
    let ts = unix_now_secs();
    let base_name = db_path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "history.db".to_string());
    let parent = db_path.parent().unwrap_or_else(|| Path::new("."));
    let candidate = parent.join(format!("{base_name}.corrupt.{ts}"));
    if !candidate.exists() {
        return candidate;
    }
    for suffix in 1u32..10_000 {
        let next = parent.join(format!("{base_name}.corrupt.{ts}.{suffix}"));
        if !next.exists() {
            return next;
        }
    }
    parent.join(format!("{base_name}.corrupt.{ts}.{}", std::process::id()))
}

fn quarantine_corrupt_db_files(db_path: &Path) -> Result<PathBuf, std::io::Error> {
    let backup_path = allocate_corrupt_backup_path(db_path);
    if db_path.exists() {
        fs::rename(db_path, &backup_path)?;
    }
    for suffix in ["-wal", "-shm"] {
        let sidecar_src = append_os_suffix(db_path, suffix);
        if sidecar_src.exists() {
            let sidecar_dst = append_os_suffix(&backup_path, suffix);
            if fs::rename(&sidecar_src, &sidecar_dst).is_err() {
                let _ = fs::remove_file(&sidecar_src);
            }
        }
    }
    Ok(backup_path)
}

fn read_table_columns(conn: &Connection) -> Result<HashSet<String>, HistoryError> {
    let mut cols = HashSet::new();
    let mut stmt = conn.prepare("PRAGMA table_info(sessions)")?;
    let rows = stmt.query_map([], |row| row.get::<_, String>(1))?;
    for col in rows {
        cols.insert(col?);
    }
    Ok(cols)
}

/// Apply numbered SQLite schema migrations tracked by `PRAGMA user_version` inside transactions:
/// - v1: initial `sessions` schema + idempotent legacy column upgrades (`report_uuid`,
///   `upload_rejected_at`, `initial_quality`, etc.) + UUID v4 backfill for legacy v0 databases.
/// - v2: lightweight completeness cache columns (`completeness_cached`, `started_mid_craft`,
///   `first_step`, `has_step_gaps`, `terminal_inferred`, `completeness_missing_ranges`) +
///   one-time backfill from `trace_gz` for existing rows.
fn migrate_schema(conn: &mut Connection) -> Result<(), HistoryError> {
    let mut version: u32 = conn.query_row("PRAGMA user_version", [], |row| row.get(0))?;

    if version < 1 {
        let tx = conn.transaction()?;
        tx.execute_batch(SCHEMA_V1_SQL)?;

        let existing_cols = read_table_columns(&tx)?;
        const V1_ALTER_COLUMNS: &[(&str, &str)] = &[
            (
                "report_uuid",
                "ALTER TABLE sessions ADD COLUMN report_uuid TEXT",
            ),
            (
                "initial_quality",
                "ALTER TABLE sessions ADD COLUMN initial_quality INTEGER NOT NULL DEFAULT 0",
            ),
            (
                "goal_mode",
                "ALTER TABLE sessions ADD COLUMN goal_mode TEXT NOT NULL DEFAULT 'standard_hq'",
            ),
            (
                "collectible_t1",
                "ALTER TABLE sessions ADD COLUMN collectible_t1 INTEGER NOT NULL DEFAULT 0",
            ),
            (
                "collectible_t2",
                "ALTER TABLE sessions ADD COLUMN collectible_t2 INTEGER NOT NULL DEFAULT 0",
            ),
            (
                "collectible_t3",
                "ALTER TABLE sessions ADD COLUMN collectible_t3 INTEGER NOT NULL DEFAULT 0",
            ),
            (
                "material_miracle_charges",
                "ALTER TABLE sessions ADD COLUMN material_miracle_charges INTEGER NOT NULL DEFAULT 0",
            ),
            (
                "available_actions_mask",
                "ALTER TABLE sessions ADD COLUMN available_actions_mask INTEGER NOT NULL DEFAULT 0",
            ),
            (
                "solver_threads",
                "ALTER TABLE sessions ADD COLUMN solver_threads INTEGER NOT NULL DEFAULT 4",
            ),
            (
                "cpu_isa",
                "ALTER TABLE sessions ADD COLUMN cpu_isa TEXT NOT NULL DEFAULT 'scalar'",
            ),
            (
                "mean_step_ms",
                "ALTER TABLE sessions ADD COLUMN mean_step_ms REAL NOT NULL DEFAULT 0.0",
            ),
            (
                "mean_sims_per_step",
                "ALTER TABLE sessions ADD COLUMN mean_sims_per_step INTEGER NOT NULL DEFAULT 0",
            ),
            (
                "upload_rejected_at",
                "ALTER TABLE sessions ADD COLUMN upload_rejected_at INTEGER",
            ),
        ];

        for &(col, alter_sql) in V1_ALTER_COLUMNS {
            if !existing_cols.contains(col) {
                tx.execute_batch(alter_sql)?;
            }
        }

        tx.execute_batch(
            "CREATE INDEX IF NOT EXISTS idx_sessions_upload_v2
             ON sessions(started_at)
             WHERE uploaded_at IS NULL AND upload_rejected_at IS NULL;",
        )?;

        // Backfill missing/legacy `report_uuid` rows with stable per-craft UUID v4 values.
        let missing_ids: Vec<String> = {
            let mut stmt = tx
                .prepare("SELECT id FROM sessions WHERE report_uuid IS NULL OR report_uuid = ''")?;
            let rows = stmt.query_map([], |row| row.get::<_, String>(0))?;
            let mut ids = Vec::new();
            for id in rows {
                ids.push(id?);
            }
            ids
        };
        if !missing_ids.is_empty() {
            let mut stmt = tx.prepare("UPDATE sessions SET report_uuid = ?1 WHERE id = ?2")?;
            for id in missing_ids {
                let uuid = generate_uuid_v4();
                stmt.execute(params![uuid, id])?;
            }
        }

        tx.execute_batch("PRAGMA user_version = 1;")?;
        tx.commit()?;
        version = 1;
    }

    if version < 2 {
        let tx = conn.transaction()?;
        let existing_cols = read_table_columns(&tx)?;
        const V2_ALTER_COLUMNS: &[(&str, &str)] = &[
            (
                "completeness_cached",
                "ALTER TABLE sessions ADD COLUMN completeness_cached INTEGER NOT NULL DEFAULT 0",
            ),
            (
                "started_mid_craft",
                "ALTER TABLE sessions ADD COLUMN started_mid_craft INTEGER NOT NULL DEFAULT 0",
            ),
            (
                "first_step",
                "ALTER TABLE sessions ADD COLUMN first_step INTEGER NOT NULL DEFAULT 1",
            ),
            (
                "has_step_gaps",
                "ALTER TABLE sessions ADD COLUMN has_step_gaps INTEGER NOT NULL DEFAULT 0",
            ),
            (
                "terminal_inferred",
                "ALTER TABLE sessions ADD COLUMN terminal_inferred INTEGER NOT NULL DEFAULT 0",
            ),
            (
                "completeness_missing_ranges",
                "ALTER TABLE sessions ADD COLUMN completeness_missing_ranges TEXT NOT NULL DEFAULT ''",
            ),
        ];

        for &(col, alter_sql) in V2_ALTER_COLUMNS {
            if !existing_cols.contains(col) {
                tx.execute_batch(alter_sql)?;
            }
        }

        // Backfill completeness cache once for all pre-existing rows.
        let uncached_rows: Vec<(String, Vec<u8>)> = {
            let mut stmt =
                tx.prepare("SELECT id, trace_gz FROM sessions WHERE completeness_cached = 0")?;
            let rows = stmt.query_map([], |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, Vec<u8>>(1)?))
            })?;
            let mut items = Vec::new();
            for item in rows {
                items.push(item?);
            }
            items
        };

        if !uncached_rows.is_empty() {
            let mut update_stmt = tx.prepare(
                "UPDATE sessions
                 SET completeness_cached = 1,
                     started_mid_craft = ?2,
                     first_step = ?3,
                     has_step_gaps = ?4,
                     terminal_inferred = ?5,
                     completeness_missing_ranges = ?6
                 WHERE id = ?1",
            )?;
            for (id, trace_gz) in uncached_rows {
                let comp = match decompress_trace(&trace_gz) {
                    Ok(steps) => TraceCompleteness::from_steps(&steps),
                    Err(err) => {
                        tracing::warn!(
                            session_id = %id,
                            error = %err,
                            "failed to decompress trace_gz during v2 completeness backfill; defaulting cached flags"
                        );
                        TraceCompleteness::default()
                    }
                };
                let missing_ranges = comp.encode_missing_ranges();
                update_stmt.execute(params![
                    id,
                    i64::from(comp.started_mid_craft),
                    comp.cached_first_step_col(),
                    i64::from(comp.has_step_gaps),
                    i64::from(comp.terminal_inferred),
                    missing_ranges,
                ])?;
            }
        }

        tx.execute_batch("PRAGMA user_version = 2;")?;
        tx.commit()?;
        version = 2;
    }

    if version > HISTORY_SCHEMA_VERSION {
        tracing::warn!(
            db_version = version,
            supported_version = HISTORY_SCHEMA_VERSION,
            "history.db schema version is newer than this build; continuing in forward-compatible mode"
        );
    }

    Ok(())
}

/// Compress a step slice into a compact gzipped JSON blob.
pub fn compress_trace(steps: &[HistoryStep]) -> Result<Vec<u8>, HistoryError> {
    let json = serde_json::to_vec(steps)?;
    let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
    encoder.write_all(&json)?;
    Ok(encoder.finish()?)
}

/// Decompress a `trace_gz` blob back into `Vec<HistoryStep>`,
/// normalizing legacy rows (`seq == 0`) to 1-based `idx + 1`.
pub fn decompress_trace(gz: &[u8]) -> Result<Vec<HistoryStep>, HistoryError> {
    let mut decoder = GzDecoder::new(gz);
    let mut buf = Vec::new();
    decoder.read_to_end(&mut buf)?;
    let mut steps: Vec<HistoryStep> = serde_json::from_slice(&buf)?;
    for (idx, step) in steps.iter_mut().enumerate() {
        if step.seq == 0 {
            step.seq = (idx + 1).min(u16::MAX as usize) as u16;
        }
    }
    Ok(steps)
}

fn compute_effective_total_steps(hint: u16, steps: &[HistoryStep]) -> u16 {
    let decision_count = steps
        .iter()
        .filter(|s| !s.is_terminal)
        .count()
        .min(u16::MAX as usize) as u16;
    hint.max(steps.last().map_or(0, |s| s.step))
        .max(decision_count)
}

fn compute_step_counters(steps: &[HistoryStep]) -> (u16, u16) {
    let mut advancing = 0u16;
    let mut prev_step: Option<u16> = None;
    let mut clean = 0u16;
    for s in steps {
        if s.is_terminal {
            if prev_step.is_some_and(|p| s.step > p)
                && !steps
                    .iter()
                    .any(|d| !d.is_terminal && d.inferred_action.is_some())
            {
                advancing = advancing.saturating_add(1);
            }
            prev_step = Some(s.step);
            continue;
        }
        let is_zero_step_action = s.inferred_action.is_some_and(|a| !a.advances_step());
        if !is_zero_step_action
            && (s.inferred_action.is_some() || prev_step.is_some_and(|p| s.step > p))
        {
            advancing = advancing.saturating_add(1);
        }
        if s.physics_residual_ok {
            clean = clean.saturating_add(1);
        }
        prev_step = Some(s.step);
    }
    (advancing, clean)
}

fn compute_solver_step_means(steps: &[HistoryStep]) -> (f32, u32) {
    let mut ms_sum = 0.0f64;
    let mut ms_count = 0u64;
    let mut sims_sum = 0u64;
    let mut sims_count = 0u64;
    for s in steps {
        if s.is_terminal {
            continue;
        }
        if let Some(ms) = s.solve_ms.filter(|ms| ms.is_finite() && *ms >= 0.0) {
            ms_sum += f64::from(ms);
            ms_count += 1;
        }
        if let Some(sims) = s.solve_sims {
            sims_sum = sims_sum.saturating_add(u64::from(sims));
            sims_count += 1;
        }
    }
    let mean_ms = if ms_count > 0 {
        (((ms_sum / ms_count as f64) * 100.0).round() / 100.0) as f32
    } else {
        0.0
    };
    let mean_sims = sims_sum
        .checked_div(sims_count)
        .map_or(0, |avg| avg.min(u64::from(u32::MAX)) as u32);
    (mean_ms, mean_sims)
}

fn compute_live_page_bytes(conn: &Connection) -> u64 {
    let page_count: i64 = conn
        .query_row("PRAGMA page_count", [], |r| r.get(0))
        .unwrap_or(0);
    let freelist_count: i64 = conn
        .query_row("PRAGMA freelist_count", [], |r| r.get(0))
        .unwrap_or(0);
    let page_size: i64 = conn
        .query_row("PRAGMA page_size", [], |r| r.get(0))
        .unwrap_or(4096);
    let live_pages = (page_count.max(0) as u64).saturating_sub(freelist_count.max(0) as u64);
    live_pages.saturating_mul(page_size.max(0) as u64)
}

fn compute_db_footprint_bytes(db_path: &Path) -> u64 {
    if db_path == Path::new(":memory:") {
        return 0;
    }
    let mut total = fs::metadata(db_path).map(|m| m.len()).unwrap_or(0);
    total += fs::metadata(append_os_suffix(db_path, "-wal"))
        .map(|m| m.len())
        .unwrap_or(0);
    total += fs::metadata(append_os_suffix(db_path, "-shm"))
        .map(|m| m.len())
        .unwrap_or(0);
    total
}

fn sanitize_engine_label(raw: &str) -> String {
    let clean: String = raw
        .trim()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | ' '))
        .take(32)
        .collect();
    if clean.is_empty() {
        "RL-PUCT".to_string()
    } else {
        clean
    }
}

const fn solver_mode_to_str(mode: TelemetrySolverMode) -> &'static str {
    match mode {
        TelemetrySolverMode::RlPuct => "rl_puct",
        TelemetrySolverMode::RlShDet => "rl_sh_det",
        TelemetrySolverMode::PureRl => "pure_rl",
        TelemetrySolverMode::Heuristic => "heuristic",
    }
}

fn solver_mode_from_str(s: &str) -> TelemetrySolverMode {
    match s {
        "rl_sh_det" => TelemetrySolverMode::RlShDet,
        "pure_rl" => TelemetrySolverMode::PureRl,
        "heuristic" | "raphael" => TelemetrySolverMode::Heuristic,
        _ => TelemetrySolverMode::RlPuct,
    }
}

const fn solver_strategy_to_str(strategy: TelemetrySolverStrategy) -> &'static str {
    match strategy {
        TelemetrySolverStrategy::Auto => "auto",
        TelemetrySolverStrategy::Manual => "manual",
    }
}

fn solver_strategy_from_str(s: &str) -> TelemetrySolverStrategy {
    match s {
        "manual" => TelemetrySolverStrategy::Manual,
        _ => TelemetrySolverStrategy::Auto,
    }
}

struct RawSessionRow {
    id: String,
    report_uuid: String,
    started_at: i64,
    ended_at: Option<i64>,
    recipe_id: Option<u32>,
    recipe_name: String,
    conditions_flag: u16,
    rlvl: u16,
    is_expert: bool,
    is_collectable: bool,
    splendorous_175: bool,
    cosmic_steady_hand_charges: u8,
    material_miracle_charges: u8,
    initial_quality: u32,
    goal_mode: TelemetryGoalMode,
    collectible_thresholds: [u32; 3],
    job_id: u8,
    job_level: u8,
    craftsmanship: u16,
    control: u16,
    cp: u16,
    specialist: bool,
    available_actions_mask: u64,
    model_id: String,
    model_abi: u32,
    model_sha256: String,
    engine: String,
    solver_mode: TelemetrySolverMode,
    solver_strategy: TelemetrySolverStrategy,
    speed_pref: f32,
    budget_ms: u32,
    solver_threads: u8,
    cpu_isa: TelemetryCpuIsa,
    mean_step_ms: f32,
    mean_sims_per_step: u32,
    app_version: String,
    platform: String,
    outcome: HistoryOutcome,
    final_progress: u32,
    max_progress: u32,
    final_quality: u32,
    max_quality: u32,
    target_quality: Option<u32>,
    max_durability: u16,
    total_steps: u16,
    advancing_steps: u16,
    clean_transitions: u16,
    trace_gz: Vec<u8>,
    trace_bytes: u64,
    uploaded_at: Option<i64>,
    upload_rejected_at: Option<i64>,
}

impl RawSessionRow {
    fn hydrate(self) -> Result<HistorySessionRecord, HistoryError> {
        let steps = decompress_trace(&self.trace_gz)?;
        Ok(HistorySessionRecord {
            id: self.id,
            report_uuid: self.report_uuid,
            started_at: self.started_at,
            ended_at: self.ended_at,
            recipe_id: self.recipe_id,
            recipe_name: self.recipe_name,
            conditions_flag: self.conditions_flag,
            rlvl: self.rlvl,
            is_expert: self.is_expert,
            is_collectable: self.is_collectable,
            splendorous_175: self.splendorous_175,
            cosmic_steady_hand_charges: self.cosmic_steady_hand_charges,
            material_miracle_charges: self.material_miracle_charges,
            initial_quality: self.initial_quality,
            goal_mode: self.goal_mode,
            collectible_thresholds: self.collectible_thresholds,
            job_id: self.job_id,
            job_level: self.job_level,
            craftsmanship: self.craftsmanship,
            control: self.control,
            cp: self.cp,
            specialist: self.specialist,
            available_actions_mask: self.available_actions_mask,
            model_id: self.model_id,
            model_abi: self.model_abi,
            model_sha256: self.model_sha256,
            engine: self.engine,
            solver_mode: self.solver_mode,
            solver_strategy: self.solver_strategy,
            speed_pref: self.speed_pref,
            budget_ms: self.budget_ms,
            solver_threads: self.solver_threads,
            cpu_isa: self.cpu_isa,
            mean_step_ms: self.mean_step_ms,
            mean_sims_per_step: self.mean_sims_per_step,
            app_version: self.app_version,
            platform: self.platform,
            outcome: self.outcome,
            final_progress: self.final_progress,
            max_progress: self.max_progress,
            final_quality: self.final_quality,
            max_quality: self.max_quality,
            target_quality: self.target_quality,
            max_durability: self.max_durability,
            total_steps: self.total_steps,
            advancing_steps: self.advancing_steps,
            clean_transitions: self.clean_transitions,
            trace_bytes: self.trace_bytes,
            uploaded_at: self.uploaded_at,
            upload_rejected_at: self.upload_rejected_at,
            steps,
        })
    }
}

fn row_to_raw_session(row: &rusqlite::Row<'_>) -> rusqlite::Result<RawSessionRow> {
    let raw_uuid = row.get::<_, Option<String>>(1)?;
    let report_uuid = raw_uuid
        .filter(|id| is_valid_uuid_v4(id))
        .unwrap_or_else(generate_uuid_v4);
    Ok(RawSessionRow {
        id: row.get(0)?,
        report_uuid,
        started_at: row.get(2)?,
        ended_at: row.get(3)?,
        recipe_id: row.get::<_, Option<i64>>(4)?.map(|v| v.max(0) as u32),
        recipe_name: row.get(5)?,
        conditions_flag: row
            .get::<_, Option<i64>>(6)?
            .unwrap_or(0)
            .clamp(0, i64::from(u16::MAX)) as u16,
        rlvl: row
            .get::<_, Option<i64>>(7)?
            .unwrap_or(0)
            .clamp(0, i64::from(u16::MAX)) as u16,
        is_expert: row.get::<_, i64>(8)? != 0,
        is_collectable: row.get::<_, i64>(9)? != 0,
        splendorous_175: row.get::<_, i64>(10)? != 0,
        cosmic_steady_hand_charges: row.get::<_, i64>(11)?.clamp(0, 255) as u8,
        material_miracle_charges: row.get::<_, Option<i64>>(12)?.unwrap_or(0).clamp(0, 255) as u8,
        initial_quality: row.get::<_, Option<i64>>(13)?.unwrap_or(0).max(0) as u32,
        goal_mode: TelemetryGoalMode::from_db_str(
            row.get::<_, Option<String>>(14)?.as_deref().unwrap_or(""),
        ),
        collectible_thresholds: [
            row.get::<_, Option<i64>>(15)?.unwrap_or(0).max(0) as u32,
            row.get::<_, Option<i64>>(16)?.unwrap_or(0).max(0) as u32,
            row.get::<_, Option<i64>>(17)?.unwrap_or(0).max(0) as u32,
        ],
        job_id: row.get::<_, i64>(18)?.clamp(0, 255) as u8,
        job_level: row.get::<_, i64>(19)?.clamp(0, 255) as u8,
        craftsmanship: row.get::<_, i64>(20)?.clamp(0, i64::from(u16::MAX)) as u16,
        control: row.get::<_, i64>(21)?.clamp(0, i64::from(u16::MAX)) as u16,
        cp: row.get::<_, i64>(22)?.clamp(0, i64::from(u16::MAX)) as u16,
        specialist: row.get::<_, i64>(23)? != 0,
        available_actions_mask: row.get::<_, Option<i64>>(24)?.unwrap_or(0) as u64,
        model_id: row.get::<_, Option<String>>(25)?.unwrap_or_default(),
        model_abi: row.get::<_, Option<i64>>(26)?.unwrap_or(0).max(0) as u32,
        model_sha256: row.get::<_, Option<String>>(27)?.unwrap_or_default(),
        engine: row.get::<_, Option<String>>(28)?.unwrap_or_default(),
        solver_mode: solver_mode_from_str(
            row.get::<_, Option<String>>(29)?.as_deref().unwrap_or(""),
        ),
        solver_strategy: solver_strategy_from_str(
            row.get::<_, Option<String>>(30)?.as_deref().unwrap_or(""),
        ),
        speed_pref: row.get::<_, Option<f64>>(31)?.unwrap_or(0.5) as f32,
        budget_ms: row.get::<_, Option<i64>>(32)?.unwrap_or(50).max(0) as u32,
        solver_threads: row.get::<_, Option<i64>>(33)?.unwrap_or(4).clamp(0, 255) as u8,
        cpu_isa: TelemetryCpuIsa::from_db_str(
            row.get::<_, Option<String>>(34)?.as_deref().unwrap_or(""),
        ),
        mean_step_ms: row.get::<_, Option<f64>>(35)?.unwrap_or(0.0).max(0.0) as f32,
        mean_sims_per_step: row.get::<_, Option<i64>>(36)?.unwrap_or(0).max(0) as u32,
        app_version: row.get::<_, Option<String>>(37)?.unwrap_or_default(),
        platform: row.get::<_, Option<String>>(38)?.unwrap_or_default(),
        outcome: HistoryOutcome::from_db_str(&row.get::<_, String>(39)?),
        final_progress: row.get::<_, i64>(40)?.max(0) as u32,
        max_progress: row.get::<_, i64>(41)?.max(0) as u32,
        final_quality: row.get::<_, i64>(42)?.max(0) as u32,
        max_quality: row.get::<_, i64>(43)?.max(0) as u32,
        target_quality: row.get::<_, Option<i64>>(44)?.map(|v| v.max(0) as u32),
        max_durability: row.get::<_, i64>(45)?.clamp(0, i64::from(u16::MAX)) as u16,
        total_steps: row.get::<_, i64>(46)?.clamp(0, i64::from(u16::MAX)) as u16,
        advancing_steps: row.get::<_, i64>(47)?.clamp(0, i64::from(u16::MAX)) as u16,
        clean_transitions: row.get::<_, i64>(48)?.clamp(0, i64::from(u16::MAX)) as u16,
        trace_gz: row.get(49)?,
        trace_bytes: row.get::<_, i64>(50)?.max(0) as u64,
        uploaded_at: row.get(51)?,
        upload_rejected_at: row.get(52)?,
    })
}

const SELECT_FULL_SESSION_BY_ID_SQL: &str = "
    SELECT
        id, report_uuid, started_at, ended_at,
        recipe_id, recipe_name, conditions_flag, rlvl,
        is_expert, is_collectable, splendorous_175, cosmic_steady_hand_charges,
        material_miracle_charges, initial_quality, goal_mode,
        collectible_t1, collectible_t2, collectible_t3,
        job_id, job_level, craftsmanship, control, cp, specialist,
        available_actions_mask,
        model_id, model_abi, model_sha256, engine,
        solver_mode, solver_strategy, speed_pref, budget_ms,
        solver_threads, cpu_isa, mean_step_ms, mean_sims_per_step,
        app_version, platform,
        outcome, final_progress, max_progress, final_quality, max_quality,
        target_quality, max_durability,
        total_steps, advancing_steps, clean_transitions,
        trace_gz, trace_bytes, uploaded_at, upload_rejected_at
    FROM sessions
    WHERE id = ?1
";

const COUNT_PENDING_UPLOADS_SQL: &str = "
    SELECT COUNT(*)
    FROM sessions
    WHERE outcome != 'in_progress'
      AND uploaded_at IS NULL
      AND upload_rejected_at IS NULL
      AND advancing_steps >= ?1
";

const SELECT_PENDING_UPLOADS_SQL: &str = "
    SELECT
        id, report_uuid, started_at, ended_at,
        recipe_id, recipe_name, conditions_flag, rlvl,
        is_expert, is_collectable, splendorous_175, cosmic_steady_hand_charges,
        material_miracle_charges, initial_quality, goal_mode,
        collectible_t1, collectible_t2, collectible_t3,
        job_id, job_level, craftsmanship, control, cp, specialist,
        available_actions_mask,
        model_id, model_abi, model_sha256, engine,
        solver_mode, solver_strategy, speed_pref, budget_ms,
        solver_threads, cpu_isa, mean_step_ms, mean_sims_per_step,
        app_version, platform,
        outcome, final_progress, max_progress, final_quality, max_quality,
        target_quality, max_durability,
        total_steps, advancing_steps, clean_transitions,
        trace_gz, trace_bytes, uploaded_at, upload_rejected_at
    FROM sessions
    WHERE outcome != 'in_progress'
      AND uploaded_at IS NULL
      AND upload_rejected_at IS NULL
      AND advancing_steps >= ?1
    ORDER BY started_at ASC, rowid ASC
    LIMIT ?2
";

const SELECT_EXPORT_ALL_SQL: &str = "
    SELECT
        id, report_uuid, started_at, ended_at,
        recipe_id, recipe_name, conditions_flag, rlvl,
        is_expert, is_collectable, splendorous_175, cosmic_steady_hand_charges,
        material_miracle_charges, initial_quality, goal_mode,
        collectible_t1, collectible_t2, collectible_t3,
        job_id, job_level, craftsmanship, control, cp, specialist,
        available_actions_mask,
        model_id, model_abi, model_sha256, engine,
        solver_mode, solver_strategy, speed_pref, budget_ms,
        solver_threads, cpu_isa, mean_step_ms, mean_sims_per_step,
        app_version, platform,
        outcome, final_progress, max_progress, final_quality, max_quality,
        target_quality, max_durability,
        total_steps, advancing_steps, clean_transitions,
        trace_gz, trace_bytes, uploaded_at, upload_rejected_at
    FROM sessions
    ORDER BY started_at ASC, rowid ASC
";

const SELECT_EXPORT_SINCE_SQL: &str = "
    SELECT
        id, report_uuid, started_at, ended_at,
        recipe_id, recipe_name, conditions_flag, rlvl,
        is_expert, is_collectable, splendorous_175, cosmic_steady_hand_charges,
        material_miracle_charges, initial_quality, goal_mode,
        collectible_t1, collectible_t2, collectible_t3,
        job_id, job_level, craftsmanship, control, cp, specialist,
        available_actions_mask,
        model_id, model_abi, model_sha256, engine,
        solver_mode, solver_strategy, speed_pref, budget_ms,
        solver_threads, cpu_isa, mean_step_ms, mean_sims_per_step,
        app_version, platform,
        outcome, final_progress, max_progress, final_quality, max_quality,
        target_quality, max_durability,
        total_steps, advancing_steps, clean_transitions,
        trace_gz, trace_bytes, uploaded_at, upload_rejected_at
    FROM sessions
    WHERE started_at >= ?1
    ORDER BY started_at ASC, rowid ASC
";

const SCHEMA_V1_SQL: &str = "
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    report_uuid TEXT,
    started_at INTEGER NOT NULL,
    ended_at INTEGER,
    recipe_id INTEGER,
    recipe_name TEXT NOT NULL,
    conditions_flag INTEGER,
    rlvl INTEGER,
    is_expert INTEGER NOT NULL DEFAULT 0,
    is_collectable INTEGER NOT NULL DEFAULT 0,
    splendorous_175 INTEGER NOT NULL DEFAULT 0,
    cosmic_steady_hand_charges INTEGER NOT NULL DEFAULT 0,
    material_miracle_charges INTEGER NOT NULL DEFAULT 0,
    initial_quality INTEGER NOT NULL DEFAULT 0,
    goal_mode TEXT NOT NULL DEFAULT 'standard_hq',
    collectible_t1 INTEGER NOT NULL DEFAULT 0,
    collectible_t2 INTEGER NOT NULL DEFAULT 0,
    collectible_t3 INTEGER NOT NULL DEFAULT 0,
    job_id INTEGER NOT NULL DEFAULT 0,
    job_level INTEGER NOT NULL DEFAULT 100,
    craftsmanship INTEGER NOT NULL DEFAULT 0,
    control INTEGER NOT NULL DEFAULT 0,
    cp INTEGER NOT NULL DEFAULT 0,
    specialist INTEGER NOT NULL DEFAULT 0,
    available_actions_mask INTEGER NOT NULL DEFAULT 0,
    model_id TEXT,
    model_abi INTEGER,
    model_sha256 TEXT,
    engine TEXT,
    solver_mode TEXT,
    solver_strategy TEXT,
    speed_pref REAL,
    budget_ms INTEGER,
    solver_threads INTEGER NOT NULL DEFAULT 4,
    cpu_isa TEXT NOT NULL DEFAULT 'scalar',
    mean_step_ms REAL NOT NULL DEFAULT 0.0,
    mean_sims_per_step INTEGER NOT NULL DEFAULT 0,
    app_version TEXT,
    platform TEXT,
    outcome TEXT NOT NULL,
    final_progress INTEGER NOT NULL DEFAULT 0,
    max_progress INTEGER NOT NULL DEFAULT 0,
    final_quality INTEGER NOT NULL DEFAULT 0,
    max_quality INTEGER NOT NULL DEFAULT 0,
    target_quality INTEGER,
    max_durability INTEGER NOT NULL DEFAULT 0,
    total_steps INTEGER NOT NULL DEFAULT 0,
    advancing_steps INTEGER NOT NULL DEFAULT 0,
    clean_transitions INTEGER NOT NULL DEFAULT 0,
    trace_gz BLOB NOT NULL,
    trace_bytes INTEGER NOT NULL DEFAULT 0,
    uploaded_at INTEGER,
    upload_rejected_at INTEGER
);
CREATE INDEX IF NOT EXISTS idx_sessions_started_at ON sessions(started_at);
CREATE INDEX IF NOT EXISTS idx_sessions_upload ON sessions(started_at) WHERE uploaded_at IS NULL;
";
