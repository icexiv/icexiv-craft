use std::fmt;
use std::io::{Read, Write};

use flate2::Compression;
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use telemetry::{
    CraftTelemetryBatchV1, CraftTelemetryReportV1, MIN_TELEMETRY_STEPS,
    TELEMETRY_REPORT_SCHEMA_VERSION, TelemetryOutcomeStatus, TelemetrySolverMode,
    TelemetrySolverStrategy, TelemetryStep, is_valid_uuid_v4, validate_zero_pii_json,
};
use uuid::Uuid;

use crate::storage::CraftSessionRow;

pub const MAX_COMPRESSED_BODY_BYTES: usize = 2 * 1024 * 1024;
pub const MAX_DECOMPRESSED_BODY_BYTES: usize = 8 * 1024 * 1024;
pub const MAX_REPORTS_PER_BATCH: usize = 100;
pub const MAX_STEPS_PER_REPORT: usize = 2000;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PayloadDecodeError {
    PayloadTooLarge(String),
    BadRequest(String),
}

impl fmt::Display for PayloadDecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PayloadTooLarge(msg) | Self::BadRequest(msg) => write!(f, "{msg}"),
        }
    }
}

impl std::error::Error for PayloadDecodeError {}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BatchParseError {
    InvalidJson(String),
    ValidationFailed(String),
    Internal(String),
}

impl fmt::Display for BatchParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidJson(msg) | Self::ValidationFailed(msg) | Self::Internal(msg) => {
                write!(f, "{msg}")
            }
        }
    }
}

impl std::error::Error for BatchParseError {}

/// Decode a raw HTTP body (gzip or plain JSON) with strict size caps to prevent gzip bombs.
pub fn decode_request_body(
    raw: &[u8],
    content_encoding: Option<&str>,
) -> Result<String, PayloadDecodeError> {
    if raw.len() > MAX_COMPRESSED_BODY_BYTES {
        return Err(PayloadDecodeError::PayloadTooLarge(format!(
            "compressed request body exceeds {} byte limit",
            MAX_COMPRESSED_BODY_BYTES
        )));
    }

    let encoding = content_encoding
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase);

    let plain_bytes = match encoding.as_deref() {
        None | Some("identity") => raw.to_vec(),
        Some("gzip") => {
            let decoder = GzDecoder::new(raw);
            let mut limited = decoder.take((MAX_DECOMPRESSED_BODY_BYTES + 1) as u64);
            let mut out = Vec::new();
            limited.read_to_end(&mut out).map_err(|e| {
                PayloadDecodeError::BadRequest(format!("invalid gzip payload: {e}"))
            })?;
            if out.len() > MAX_DECOMPRESSED_BODY_BYTES {
                return Err(PayloadDecodeError::PayloadTooLarge(format!(
                    "decompressed payload exceeds {} byte limit",
                    MAX_DECOMPRESSED_BODY_BYTES
                )));
            }
            out
        }
        Some(other) => {
            return Err(PayloadDecodeError::BadRequest(format!(
                "unsupported Content-Encoding: {other}"
            )));
        }
    };

    String::from_utf8(plain_bytes)
        .map_err(|_| PayloadDecodeError::BadRequest("request body must be valid UTF-8".to_string()))
}

/// Parse, PII-validate, domain-validate, and convert a `CraftTelemetryBatchV1` JSON string
/// into PostgreSQL rows with compressed `trace_gz`.
pub fn parse_and_validate_batch(json_str: &str) -> Result<Vec<CraftSessionRow>, BatchParseError> {
    let raw_val: serde_json::Value = serde_json::from_str(json_str)
        .map_err(|e| BatchParseError::InvalidJson(format!("malformed JSON payload: {e}")))?;

    validate_zero_pii_json(json_str).map_err(|violations| {
        BatchParseError::ValidationFailed(format!(
            "zero-PII validation failed: {}",
            violations.join("; ")
        ))
    })?;

    let batch: CraftTelemetryBatchV1 = serde_json::from_value(raw_val)
        .map_err(|e| BatchParseError::ValidationFailed(format!("invalid telemetry schema: {e}")))?;

    validate_and_convert_batch(&batch)
}

pub fn validate_and_convert_batch(
    batch: &CraftTelemetryBatchV1,
) -> Result<Vec<CraftSessionRow>, BatchParseError> {
    if batch.schema_version != TELEMETRY_REPORT_SCHEMA_VERSION {
        return Err(BatchParseError::ValidationFailed(format!(
            "unsupported batch schema_version: expected {}, got {}",
            TELEMETRY_REPORT_SCHEMA_VERSION, batch.schema_version
        )));
    }

    if batch.reports.is_empty() || batch.reports.len() > MAX_REPORTS_PER_BATCH {
        return Err(BatchParseError::ValidationFailed(format!(
            "reports length must be in 1..={MAX_REPORTS_PER_BATCH}, got {}",
            batch.reports.len()
        )));
    }

    let batch_install_id = parse_optional_uuid_v4(batch.install_id.as_deref(), "batch.install_id")?;

    let mut rows = Vec::with_capacity(batch.reports.len());
    for (idx, report) in batch.reports.iter().enumerate() {
        rows.push(convert_report(report, idx, batch_install_id)?);
    }
    Ok(rows)
}

fn convert_report(
    report: &CraftTelemetryReportV1,
    idx: usize,
    batch_install_id: Option<Uuid>,
) -> Result<CraftSessionRow, BatchParseError> {
    if report.schema_version != TELEMETRY_REPORT_SCHEMA_VERSION {
        return Err(BatchParseError::ValidationFailed(format!(
            "reports[{idx}].schema_version must be {}, got {}",
            TELEMETRY_REPORT_SCHEMA_VERSION, report.schema_version
        )));
    }

    let session_id =
        parse_required_uuid_v4(&report.session_id, &format!("reports[{idx}].session_id"))?;
    let report_install_id = parse_optional_uuid_v4(
        report.install_id.as_deref(),
        &format!("reports[{idx}].install_id"),
    )?;
    let install_id = report_install_id.or(batch_install_id);

    if report.session_hash.len() != 64
        || !report
            .session_hash
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
    {
        return Err(BatchParseError::ValidationFailed(format!(
            "reports[{idx}].session_hash must be a 64-character lowercase hex SHA-256"
        )));
    }

    validate_nonempty_len(
        &report.app_version,
        64,
        &format!("reports[{idx}].app_version"),
    )?;
    validate_nonempty_len(&report.platform, 64, &format!("reports[{idx}].platform"))?;
    validate_nonempty_len(
        &report.model.model_id,
        128,
        &format!("reports[{idx}].model.model_id"),
    )?;
    if report.model.sha256_prefix.len() > 64 {
        return Err(BatchParseError::ValidationFailed(format!(
            "reports[{idx}].model.sha256_prefix exceeds 64 characters"
        )));
    }

    if usize::from(report.outcome.advancing_steps) < MIN_TELEMETRY_STEPS {
        return Err(BatchParseError::ValidationFailed(format!(
            "reports[{idx}].outcome.advancing_steps must be >= {MIN_TELEMETRY_STEPS}, got {}",
            report.outcome.advancing_steps
        )));
    }

    if report.steps.is_empty() || report.steps.len() > MAX_STEPS_PER_REPORT {
        return Err(BatchParseError::ValidationFailed(format!(
            "reports[{idx}].steps length must be in 1..={MAX_STEPS_PER_REPORT}, got {}",
            report.steps.len()
        )));
    }

    validate_unit_f32(
        report.solver.speed_pref,
        &format!("reports[{idx}].solver.speed_pref"),
    )?;
    validate_nonneg_f32(
        report.solver.mean_step_ms,
        &format!("reports[{idx}].solver.mean_step_ms"),
    )?;

    for (sidx, step) in report.steps.iter().enumerate() {
        if let Some(w) = step.top1_winrate {
            validate_unit_f32(w, &format!("reports[{idx}].steps[{sidx}].top1_winrate"))?;
        }
        if let Some(u) = step.root_u {
            validate_unit_f32(u, &format!("reports[{idx}].steps[{sidx}].root_u"))?;
        }
        if let Some(est) = step.root_est_steps {
            validate_nonneg_f32(est, &format!("reports[{idx}].steps[{sidx}].root_est_steps"))?;
        }
    }

    let schema_version = to_i16(
        report.schema_version,
        &format!("reports[{idx}].schema_version"),
    )?;
    let model_abi = to_i16(
        report.model.abi_version,
        &format!("reports[{idx}].model.abi_version"),
    )?;
    let budget_ms = to_i32(
        report.solver.budget_ms,
        &format!("reports[{idx}].solver.budget_ms"),
    )?;
    let mean_sims_per_step = to_i32(
        report.solver.mean_sims_per_step,
        &format!("reports[{idx}].solver.mean_sims_per_step"),
    )?;
    let recipe_id = match report.recipe.recipe_id {
        Some(id) => Some(to_i32(id, &format!("reports[{idx}].recipe.recipe_id"))?),
        None => None,
    };
    let initial_quality = to_i32(
        report.recipe.initial_quality,
        &format!("reports[{idx}].recipe.initial_quality"),
    )?;
    let max_progress = to_i32(
        report.recipe.max_progress,
        &format!("reports[{idx}].recipe.max_progress"),
    )?;
    let max_quality = to_i32(
        report.recipe.max_quality,
        &format!("reports[{idx}].recipe.max_quality"),
    )?;
    let max_durability = to_i16_from_u16(
        report.recipe.max_durability,
        &format!("reports[{idx}].recipe.max_durability"),
    )?;
    let mut collectible_thresholds = Vec::with_capacity(3);
    for (tidx, &t) in report.recipe.collectible_thresholds.iter().enumerate() {
        collectible_thresholds.push(to_i32(
            t,
            &format!("reports[{idx}].recipe.collectible_thresholds[{tidx}]"),
        )?);
    }

    let start_step = to_i16_from_u16(
        report.outcome.start_step,
        &format!("reports[{idx}].outcome.start_step"),
    )?;
    let final_progress = to_i32(
        report.outcome.final_progress,
        &format!("reports[{idx}].outcome.final_progress"),
    )?;
    let final_quality = to_i32(
        report.outcome.final_quality,
        &format!("reports[{idx}].outcome.final_quality"),
    )?;
    let total_steps = to_i16_from_u16(
        report.outcome.total_steps,
        &format!("reports[{idx}].outcome.total_steps"),
    )?;
    let advancing_steps = to_i16_from_u16(
        report.outcome.advancing_steps,
        &format!("reports[{idx}].outcome.advancing_steps"),
    )?;
    let clean_transition_count = to_i16_from_u16(
        report.outcome.clean_transition_count,
        &format!("reports[{idx}].outcome.clean_transition_count"),
    )?;
    let user_override_count = to_i16_from_u16(
        report.outcome.user_override_count,
        &format!("reports[{idx}].outcome.user_override_count"),
    )?;

    let step_count = i16::try_from(report.steps.len()).map_err(|_| {
        BatchParseError::ValidationFailed(format!("reports[{idx}].steps length out of range"))
    })?;
    let fail_count = report
        .steps
        .iter()
        .filter(|s| !s.is_terminal && !s.physics_residual_ok)
        .count();
    let physics_residual_fail_count = i16::try_from(fail_count).map_err(|_| {
        BatchParseError::ValidationFailed(format!(
            "reports[{idx}].physics_residual_fail_count out of range"
        ))
    })?;

    let trace_gz = compress_steps(&report.steps)?;

    Ok(CraftSessionRow {
        session_id,
        install_id,
        session_hash: report.session_hash.clone(),
        schema_version,
        app_version: report.app_version.clone(),
        platform: report.platform.clone(),
        model_id: report.model.model_id.clone(),
        model_abi,
        model_sha256_prefix: report.model.sha256_prefix.clone(),
        solver_mode: solver_mode_str(report.solver.mode).to_string(),
        solver_strategy: solver_strategy_str(report.solver.strategy).to_string(),
        speed_pref: report.solver.speed_pref,
        budget_ms,
        threads: i16::from(report.solver.threads),
        cpu_isa: report.solver.cpu_isa.as_str().to_string(),
        mean_step_ms: report.solver.mean_step_ms,
        mean_sims_per_step,
        recipe_id,
        rlvl: i32::from(report.recipe.rlvl),
        conditions_flag: i32::from(report.recipe.conditions_flag),
        is_expert: report.recipe.is_expert,
        is_collectable: report.recipe.is_collectable,
        splendorous_175: report.recipe.splendorous_175,
        cosmic_steady_hand_charges: i16::from(report.recipe.cosmic_steady_hand_charges),
        material_miracle_charges: i16::from(report.recipe.material_miracle_charges),
        initial_quality,
        max_progress,
        max_quality,
        max_durability,
        goal_mode: report.recipe.goal_mode.as_str().to_string(),
        collectible_thresholds,
        job_id: i16::from(report.crafter.job_id),
        crafter_level: i16::from(report.crafter.level),
        craftsmanship: i32::from(report.crafter.craftsmanship),
        control: i32::from(report.crafter.control),
        cp: i32::from(report.crafter.cp),
        specialist: report.crafter.specialist,
        available_actions_mask: report.crafter.available_actions_mask as i64,
        outcome_status: outcome_status_str(report.outcome.status).to_string(),
        start_step,
        final_progress,
        final_quality,
        total_steps,
        advancing_steps,
        clean_transition_count,
        user_override_count,
        step_count,
        physics_residual_fail_count,
        trace_gz,
    })
}

pub fn compress_steps(steps: &[TelemetryStep]) -> Result<Vec<u8>, BatchParseError> {
    let json = serde_json::to_vec(steps)
        .map_err(|e| BatchParseError::Internal(format!("failed to serialize steps: {e}")))?;
    let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
    encoder
        .write_all(&json)
        .map_err(|e| BatchParseError::Internal(format!("failed to gzip steps: {e}")))?;
    encoder
        .finish()
        .map_err(|e| BatchParseError::Internal(format!("failed to finish gzip stream: {e}")))
}

pub fn decompress_steps(trace_gz: &[u8]) -> Result<Vec<TelemetryStep>, String> {
    let mut decoder = GzDecoder::new(trace_gz);
    let mut out = Vec::new();
    decoder
        .read_to_end(&mut out)
        .map_err(|e| format!("gzip decode failed: {e}"))?;
    serde_json::from_slice(&out).map_err(|e| format!("steps JSON decode failed: {e}"))
}

fn parse_required_uuid_v4(raw: &str, field: &str) -> Result<Uuid, BatchParseError> {
    if !is_valid_uuid_v4(raw) {
        return Err(BatchParseError::ValidationFailed(format!(
            "{field} must be a lowercase RFC 4122 UUID v4"
        )));
    }
    Uuid::parse_str(raw)
        .map_err(|e| BatchParseError::ValidationFailed(format!("{field} is not a valid UUID: {e}")))
}

fn parse_optional_uuid_v4(raw: Option<&str>, field: &str) -> Result<Option<Uuid>, BatchParseError> {
    match raw {
        Some(s) => parse_required_uuid_v4(s, field).map(Some),
        None => Ok(None),
    }
}

fn validate_nonempty_len(s: &str, max_len: usize, field: &str) -> Result<(), BatchParseError> {
    if s.trim().is_empty() || s.len() > max_len {
        return Err(BatchParseError::ValidationFailed(format!(
            "{field} must be non-empty and at most {max_len} bytes"
        )));
    }
    Ok(())
}

fn validate_unit_f32(v: f32, field: &str) -> Result<(), BatchParseError> {
    if !v.is_finite() || !(0.0..=1.0).contains(&v) {
        return Err(BatchParseError::ValidationFailed(format!(
            "{field} must be finite and in 0.0..=1.0, got {v}"
        )));
    }
    Ok(())
}

fn validate_nonneg_f32(v: f32, field: &str) -> Result<(), BatchParseError> {
    if !v.is_finite() || v < 0.0 {
        return Err(BatchParseError::ValidationFailed(format!(
            "{field} must be finite and >= 0.0, got {v}"
        )));
    }
    Ok(())
}

fn to_i16(v: u32, field: &str) -> Result<i16, BatchParseError> {
    i16::try_from(v).map_err(|_| {
        BatchParseError::ValidationFailed(format!("{field} exceeds SMALLINT range: {v}"))
    })
}

fn to_i16_from_u16(v: u16, field: &str) -> Result<i16, BatchParseError> {
    i16::try_from(v).map_err(|_| {
        BatchParseError::ValidationFailed(format!("{field} exceeds SMALLINT range: {v}"))
    })
}

fn to_i32(v: u32, field: &str) -> Result<i32, BatchParseError> {
    i32::try_from(v).map_err(|_| {
        BatchParseError::ValidationFailed(format!("{field} exceeds INTEGER range: {v}"))
    })
}

const fn solver_mode_str(mode: TelemetrySolverMode) -> &'static str {
    match mode {
        TelemetrySolverMode::RlPuct => "rl_puct",
        TelemetrySolverMode::RlShDet => "rl_sh_det",
        TelemetrySolverMode::PureRl => "pure_rl",
        TelemetrySolverMode::Heuristic => "heuristic",
    }
}

const fn solver_strategy_str(strategy: TelemetrySolverStrategy) -> &'static str {
    match strategy {
        TelemetrySolverStrategy::Auto => "auto",
        TelemetrySolverStrategy::Manual => "manual",
    }
}

const fn outcome_status_str(status: TelemetryOutcomeStatus) -> &'static str {
    match status {
        TelemetryOutcomeStatus::Completed => "completed",
        TelemetryOutcomeStatus::Broken => "broken",
        TelemetryOutcomeStatus::Aborted => "aborted",
        TelemetryOutcomeStatus::OcrLost => "ocr_lost",
    }
}
