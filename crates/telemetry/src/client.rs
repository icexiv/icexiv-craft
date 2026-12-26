use std::io::Write;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::Duration;

use flate2::Compression;
use flate2::write::GzEncoder;
use thiserror::Error;

use crate::history::{HistoryDb, HistoryError, unix_now_secs};
use crate::schema::{CraftTelemetryBatchV1, TELEMETRY_REPORT_SCHEMA_VERSION};

/// Default anonymous telemetry ingestion endpoint (`analytics.icexiv.top`).
pub const DEFAULT_TELEMETRY_ENDPOINT: &str = "https://analytics.icexiv.top/v1/craft-telemetry";

/// Environment variable overriding the default telemetry ingestion endpoint.
pub const TELEMETRY_URL_ENV_VAR: &str = "ICEXIV_CRAFT_HELPER_TELEMETRY_URL";

/// Default short HTTP timeout (seconds) so failed uploads never linger.
pub const DEFAULT_HTTP_TIMEOUT_SECS: u64 = 5;

/// Default batch size queried per incremental upload pass.
pub const DEFAULT_UPLOAD_BATCH_SIZE: usize = 20;

#[derive(Debug, Error)]
pub enum TelemetryError {
    #[error("不安全的遥测端点（要求 https:// 或本地回环）: {0}")]
    InsecureEndpoint(String),
    #[error("初始化 HTTP 客户端失败: {0}")]
    HttpClient(String),
    #[error("SQLite 历史库读写失败: {0}")]
    History(#[from] HistoryError),
}

/// Resolve the active telemetry endpoint using priority:
/// 1. Explicit config override (if non-empty)
/// 2. `ICEXIV_CRAFT_HELPER_TELEMETRY_URL` env var (if non-empty)
/// 3. `DEFAULT_TELEMETRY_ENDPOINT`
pub fn resolve_telemetry_endpoint(config_override: Option<&str>) -> String {
    if let Some(ov) = config_override.map(str::trim).filter(|s| !s.is_empty()) {
        return ov.to_string();
    }
    if let Ok(env_val) = std::env::var(TELEMETRY_URL_ENV_VAR) {
        let trimmed = env_val.trim();
        if !trimmed.is_empty() {
            return trimmed.to_string();
        }
    }
    DEFAULT_TELEMETRY_ENDPOINT.to_string()
}

/// Configuration for [`TelemetryManager`].
#[derive(Debug, Clone)]
pub struct TelemetryConfig {
    /// Opt-in flag (**defaults to `false`**).
    pub opt_in: bool,
    /// Optional explicit endpoint override (takes precedence over env var and default).
    pub endpoint_override: Option<String>,
    /// Maximum sessions uploaded per HTTP batch (default 20).
    pub batch_size: usize,
    /// HTTP connect timeout.
    pub connect_timeout: Duration,
    /// HTTP request timeout.
    pub request_timeout: Duration,
    /// Allow `http://` endpoints (enabled only in local tests or loopback).
    pub allow_insecure_http: bool,
    /// Completely suppress all network I/O and background flush threads (used by `--sim` sandbox).
    pub disable_network: bool,
}

impl Default for TelemetryConfig {
    fn default() -> Self {
        Self {
            opt_in: false,
            endpoint_override: None,
            batch_size: DEFAULT_UPLOAD_BATCH_SIZE,
            connect_timeout: Duration::from_secs(3),
            request_timeout: Duration::from_secs(DEFAULT_HTTP_TIMEOUT_SECS),
            allow_insecure_http: false,
            disable_network: false,
        }
    }
}

/// Statistics returned by a synchronous flush pass.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FlushStats {
    pub batches_attempted: usize,
    pub attempted: usize,
    pub uploaded: usize,
    pub retained: usize,
}

/// Read-only status snapshot for UI display (backed directly by SQLite `history.db`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TelemetryClientStatus {
    pub opt_in: bool,
    pub pending_count: u64,
    pub uploaded_count: u64,
    pub endpoint: String,
}

struct TelemetryInner {
    opt_in: AtomicBool,
    flush_in_flight: AtomicBool,
    disable_network: bool,
    history: Arc<HistoryDb>,
    batch_size: usize,
    endpoint: String,
    client: reqwest::blocking::Client,
}

/// Thread-safe, non-blocking, splitrail-style incremental anonymous telemetry uploader
/// reading un-uploaded sessions directly from SQLite `history.db` (`uploaded_at IS NULL`).
#[derive(Clone)]
pub struct TelemetryManager {
    inner: Arc<TelemetryInner>,
}

impl TelemetryManager {
    pub fn new(history: Arc<HistoryDb>, config: TelemetryConfig) -> Result<Self, TelemetryError> {
        let endpoint = resolve_telemetry_endpoint(config.endpoint_override.as_deref());
        let is_loopback_http = is_loopback_http_url(&endpoint);
        if !endpoint.starts_with("https://") && !config.allow_insecure_http && !is_loopback_http {
            return Err(TelemetryError::InsecureEndpoint(endpoint));
        }

        let mut builder = reqwest::blocking::Client::builder()
            .connect_timeout(config.connect_timeout)
            .timeout(config.request_timeout)
            .user_agent(concat!("icexiv-craft-helper/", env!("CARGO_PKG_VERSION")));
        if !config.allow_insecure_http && !is_loopback_http {
            builder = builder.https_only(true);
        }
        if config.allow_insecure_http || is_loopback_http {
            builder = builder.no_proxy();
        }
        let client = builder
            .build()
            .map_err(|e| TelemetryError::HttpClient(e.to_string()))?;

        Ok(Self {
            inner: Arc::new(TelemetryInner {
                opt_in: AtomicBool::new(config.opt_in),
                flush_in_flight: AtomicBool::new(false),
                disable_network: config.disable_network,
                history,
                batch_size: config.batch_size.clamp(1, 100),
                endpoint,
                client,
            }),
        })
    }

    pub fn with_defaults(history: Arc<HistoryDb>, opt_in: bool) -> Result<Self, TelemetryError> {
        Self::new(
            history,
            TelemetryConfig {
                opt_in,
                ..TelemetryConfig::default()
            },
        )
    }

    pub fn history(&self) -> &Arc<HistoryDb> {
        &self.inner.history
    }

    /// Whether anonymous telemetry reporting is currently enabled.
    pub fn is_opt_in(&self) -> bool {
        self.inner.opt_in.load(Ordering::Acquire)
    }

    /// Toggle opt-in state at runtime. When turned on with pending sessions in `history.db`,
    /// triggers a non-blocking background flush.
    pub fn set_opt_in(&self, enabled: bool) {
        self.inner.opt_in.store(enabled, Ordering::Release);
        if enabled && self.pending_count() > 0 {
            self.trigger_background_flush();
        }
    }

    /// Active telemetry endpoint URL.
    pub fn endpoint(&self) -> &str {
        &self.inner.endpoint
    }

    /// Number of eligible completed sessions waiting for upload (`uploaded_at IS NULL`).
    pub fn pending_count(&self) -> u64 {
        self.inner
            .history
            .storage_stats()
            .map(|s| s.pending_upload_count)
            .unwrap_or(0)
    }

    /// Number of sessions already marked uploaded in `history.db`.
    pub fn uploaded_count(&self) -> u64 {
        self.inner
            .history
            .storage_stats()
            .map(|s| s.uploaded_count)
            .unwrap_or(0)
    }

    /// Snapshot current opt-in state, SQLite pending/uploaded counts, and endpoint.
    pub fn status(&self) -> TelemetryClientStatus {
        let stats = self.inner.history.storage_stats().unwrap_or_default();
        TelemetryClientStatus {
            opt_in: self.is_opt_in(),
            pending_count: stats.pending_upload_count,
            uploaded_count: stats.uploaded_count,
            endpoint: self.inner.endpoint.clone(),
        }
    }

    /// Notify uploader that a session has finalized in `history.db`.
    /// When `opt_in == true`, triggers a non-blocking incremental background upload.
    pub fn notify_session_finalized(&self) {
        if self.is_opt_in() {
            self.trigger_background_flush();
        }
    }

    /// Trigger a non-blocking background flush thread if opt-in is enabled and no flush
    /// is already running.
    pub fn trigger_background_flush(&self) {
        if self.inner.disable_network || !self.is_opt_in() {
            return;
        }
        if self
            .inner
            .flush_in_flight
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return;
        }
        let inner = Arc::clone(&self.inner);
        let spawn_res = thread::Builder::new()
            .name("telemetry-sync".to_string())
            .spawn(move || {
                let _stats = flush_inner(&inner);
                inner.flush_in_flight.store(false, Ordering::Release);
            });
        if spawn_res.is_err() {
            self.inner.flush_in_flight.store(false, Ordering::Release);
        }
    }

    /// Synchronously upload pending eligible sessions from `history.db` in batches of `batch_size`.
    /// Respects `opt_in` strictly: when disabled, sends 0 HTTP requests.
    /// On HTTP 2xx/409, atomically marks `uploaded_at` in SQLite; on failure, silently retains
    /// `uploaded_at IS NULL` for future retry.
    pub fn flush_blocking(&self) -> FlushStats {
        if self.inner.disable_network || !self.is_opt_in() {
            return FlushStats::default();
        }
        flush_inner(&self.inner)
    }
}

fn flush_inner(inner: &TelemetryInner) -> FlushStats {
    let mut stats = FlushStats::default();
    if !inner.opt_in.load(Ordering::Acquire) {
        return stats;
    }

    // Drain pending rows in bounded batches (safety cap: 50 batches per flush pass).
    for _ in 0..50 {
        if !inner.opt_in.load(Ordering::Acquire) {
            break;
        }

        let pending = match inner.history.query_pending_uploads(inner.batch_size) {
            Ok(rows) => rows,
            Err(err) => {
                tracing::debug!(error = %err, "failed to query pending history rows for telemetry");
                break;
            }
        };
        if pending.is_empty() {
            break;
        }

        let ids: Vec<String> = pending.iter().map(|r| r.id.clone()).collect();
        let reports = pending
            .iter()
            .map(|r| r.to_telemetry_report())
            .collect::<Vec<_>>();
        let batch_len = reports.len();
        let batch = CraftTelemetryBatchV1 {
            schema_version: TELEMETRY_REPORT_SCHEMA_VERSION,
            reports,
        };

        stats.batches_attempted += 1;
        stats.attempted += batch_len;

        match post_gzip_batch(&inner.client, &inner.endpoint, &batch) {
            UploadOutcome::Delivered => {
                let now = unix_now_secs();
                match inner.history.mark_uploaded(&ids, now) {
                    Ok(marked) => {
                        stats.uploaded += marked;
                        if marked == 0 {
                            break;
                        }
                    }
                    Err(err) => {
                        tracing::debug!(error = %err, "failed to mark sessions uploaded in SQLite");
                        stats.retained += batch_len;
                        break;
                    }
                }
            }
            UploadOutcome::RetryLater => {
                stats.retained += batch_len;
                // Stop draining on first network/server error to avoid hammering an offline endpoint.
                break;
            }
        }
    }

    stats
}

enum UploadOutcome {
    Delivered,
    RetryLater,
}

fn post_gzip_batch(
    client: &reqwest::blocking::Client,
    endpoint: &str,
    batch: &CraftTelemetryBatchV1,
) -> UploadOutcome {
    let Ok(json_bytes) = serde_json::to_vec(batch) else {
        return UploadOutcome::RetryLater;
    };
    let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
    if encoder.write_all(&json_bytes).is_err() {
        return UploadOutcome::RetryLater;
    }
    let Ok(gzip_bytes) = encoder.finish() else {
        return UploadOutcome::RetryLater;
    };

    let mut req = client
        .post(endpoint)
        .header(reqwest::header::CONTENT_TYPE, "application/json")
        .header(reqwest::header::CONTENT_ENCODING, "gzip")
        .header(
            "X-Telemetry-Schema",
            TELEMETRY_REPORT_SCHEMA_VERSION.to_string(),
        )
        .header("X-Batch-Size", batch.reports.len().to_string());
    if batch.reports.len() == 1 {
        req = req.header("X-Session-Hash", &batch.reports[0].session_hash);
    }

    match req.body(gzip_bytes).send() {
        Ok(r) if r.status().is_success() || r.status().as_u16() == 409 => UploadOutcome::Delivered,
        Ok(r) => {
            tracing::debug!(
                status = r.status().as_u16(),
                "telemetry server returned non-success status; retaining uploaded_at IS NULL"
            );
            UploadOutcome::RetryLater
        }
        Err(err) => {
            tracing::debug!(
                error = %err,
                "telemetry upload failed; retaining uploaded_at IS NULL"
            );
            UploadOutcome::RetryLater
        }
    }
}

fn is_loopback_http_url(url: &str) -> bool {
    let Some(rest) = url.strip_prefix("http://") else {
        return false;
    };
    let host_port = rest.split('/').next().unwrap_or("");
    let host = if let Some(after_bracket) = host_port.strip_prefix('[') {
        after_bracket.split(']').next().unwrap_or("")
    } else {
        host_port.split(':').next().unwrap_or("")
    };
    matches!(host, "127.0.0.1" | "localhost" | "::1")
}
