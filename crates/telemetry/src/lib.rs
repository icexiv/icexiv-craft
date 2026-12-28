#![forbid(unsafe_code)]

//! Unified local SQLite crafting history store (`history.db`, WAL mode),
//! offline JSONL session replay/comparison, and opt-in zero-PII incremental anonymous telemetry uploader.

#[cfg(feature = "client")]
pub mod client;
#[cfg(feature = "client")]
pub mod history;
#[cfg(feature = "client")]
pub mod replay;
pub mod schema;

#[cfg(feature = "client")]
pub use client::{
    DEFAULT_HTTP_TIMEOUT_SECS, DEFAULT_TELEMETRY_ENDPOINT, DEFAULT_UPLOAD_BATCH_SIZE, FlushStats,
    TELEMETRY_URL_ENV_VAR, TelemetryClientStatus, TelemetryConfig, TelemetryError,
    TelemetryManager, resolve_telemetry_endpoint,
};
#[cfg(feature = "client")]
pub use history::{
    ABORTED_PRUNE_AGE_SECS, ActionConfidence, DEFAULT_HISTORY_MAX_MB, HISTORY_DB_ENV_VAR,
    HISTORY_SCHEMA_VERSION, HistoryCrafterHeader, HistoryDb, HistoryError, HistoryExportRecordV1,
    HistoryOutcome, HistoryProgressUpdate, HistoryRecoveryNotice, HistorySessionRecord,
    HistorySessionSummary, HistoryStep, HistoryStorageStats, HistoryTopAction, MIN_UPLOAD_STEPS,
    NewHistorySession, RetentionPolicy, RetentionStats, TraceCompleteness, compress_trace,
    decompress_trace, default_history_db_path, generate_session_id, resolve_history_db_path,
    unix_now_secs,
};
#[cfg(feature = "client")]
pub use replay::{
    CraftLogCorpusSummary, CraftLogError, CraftLogEvent, CraftLogRecord, CraftLogSession,
    ReplayComparisonReport, ReplayStepComparison, ResidualSummary, SessionEndEvent,
    SessionStartEvent, StepSnapshotEvent, StepTransitionEvent, TELEMETRY_SCHEMA_VERSION,
    TelemetryCrafterStats, TelemetryObservation, TelemetryRecipeMeta, TelemetryRecommendation,
    TelemetrySolverInput, TelemetrySolverOutput, TelemetryTextMatchDiag, TransitionResidual,
    condition_key, parse_craft_log_str, read_craft_log, replay_and_compare, summarize_craft_logs,
    unix_timestamp_ms,
};
pub use schema::{
    CraftTelemetryBatchV1, CraftTelemetryReportV1, FORBIDDEN_PII_KEYS, MIN_TELEMETRY_STEPS,
    SAMPLE_PREVIEW_INSTALL_ID, TELEMETRY_REPORT_SCHEMA_VERSION, TelemetryActionConf,
    TelemetryBuffsExtras, TelemetryCpuIsa, TelemetryCrafterInfo, TelemetryGoalMode,
    TelemetryModelInfo, TelemetryOutcome, TelemetryOutcomeStatus, TelemetryRecipeInfo,
    TelemetryReportInput, TelemetrySolverInfo, TelemetrySolverMode, TelemetrySolverStrategy,
    TelemetryStep, current_platform_slug, decode_buffs_mask, decode_buffs_mask_full,
    encode_buffs_mask, encode_buffs_mask_full, encode_state_buffs_mask, generate_uuid_v4,
    is_valid_uuid_v4, sample_default_report_preview_json, sample_report_preview_json,
    validate_zero_pii_json,
};
