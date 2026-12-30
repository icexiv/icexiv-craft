use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};
use std::thread;
use std::time::Duration;

use flate2::Compression;
use flate2::write::GzEncoder;
use thiserror::Error;

use crate::history::{HistoryDb, HistoryError, unix_now_secs};
use crate::schema::{CraftTelemetryBatchV1, TELEMETRY_REPORT_SCHEMA_VERSION, is_valid_uuid_v4};

/// Default anonymous telemetry ingestion endpoint (`craft.icexiv.top/api/telemetry`).
pub const DEFAULT_TELEMETRY_ENDPOINT: &str = "https://craft.icexiv.top/api/telemetry";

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
    /// Optional anonymous pure random UUID v4 installation identifier (never hardware-derived).
    pub install_id: Option<String>,
    /// Optional real application build version used in the HTTP `User-Agent` header.
    pub app_version: Option<String>,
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
            install_id: None,
            app_version: None,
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
    pub rejected: usize,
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
    install_id: RwLock<Option<String>>,
    history: Arc<HistoryDb>,
    batch_size: usize,
    endpoint: String,
    user_agent: String,
    connect_timeout: Duration,
    request_timeout: Duration,
    https_only: bool,
    no_proxy: bool,
}

/// Thread-safe, non-blocking, splitrail-style incremental anonymous telemetry uploader
/// reading un-uploaded sessions directly from SQLite `history.db` (`uploaded_at IS NULL`).
#[derive(Clone)]
pub struct TelemetryManager {
    inner: Arc<TelemetryInner>,
}

impl std::fmt::Debug for TelemetryManager {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TelemetryManager")
            .field("opt_in", &self.is_opt_in())
            .field("endpoint", &self.inner.endpoint)
            .field("disable_network", &self.inner.disable_network)
            .finish()
    }
}

impl TelemetryManager {
    pub fn new(history: Arc<HistoryDb>, config: TelemetryConfig) -> Result<Self, TelemetryError> {
        let endpoint = resolve_telemetry_endpoint(config.endpoint_override.as_deref());
        let is_loopback_http = is_loopback_http_url(&endpoint);
        if !endpoint.starts_with("https://") && !config.allow_insecure_http && !is_loopback_http {
            return Err(TelemetryError::InsecureEndpoint(endpoint));
        }

        let user_agent = build_user_agent(config.app_version.as_deref());
        let https_only = !config.allow_insecure_http && !is_loopback_http;
        let no_proxy = config.allow_insecure_http || is_loopback_http;
        let sanitized_install_id = config.install_id.filter(|id| is_valid_uuid_v4(id));

        // Do NOT construct or store a persistent `reqwest::blocking::Client` here:
        // `reqwest::blocking::Client` spawns an internal Tokio runtime thread whose `Drop`
        // synchronously `join()`s on the thread dropping `TelemetryManager` (typically the
        // main UI thread on exit). Instead, `flush_inner` builds and drops the client inside
        // the `telemetry-sync` worker pass only when pending rows actually exist.
        Ok(Self {
            inner: Arc::new(TelemetryInner {
                opt_in: AtomicBool::new(config.opt_in),
                flush_in_flight: AtomicBool::new(false),
                disable_network: config.disable_network,
                install_id: RwLock::new(sanitized_install_id),
                history,
                batch_size: config.batch_size.clamp(1, 100),
                endpoint,
                user_agent,
                connect_timeout: config.connect_timeout,
                request_timeout: config.request_timeout,
                https_only,
                no_proxy,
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

    /// Update the active anonymous `install_id` (validated as RFC 4122 UUID v4).
    pub fn set_install_id(&self, install_id: Option<String>) {
        let clean = install_id.filter(|id| is_valid_uuid_v4(id));
        if let Ok(mut guard) = self.inner.install_id.write() {
            *guard = clean;
        }
    }

    /// Current active anonymous `install_id` (UUID v4), if set.
    pub fn install_id(&self) -> Option<String> {
        self.inner.install_id.read().ok().and_then(|g| g.clone())
    }

    /// Active HTTP `User-Agent` string sent with telemetry requests.
    pub fn user_agent(&self) -> &str {
        &self.inner.user_agent
    }

    /// Active telemetry endpoint URL.
    pub fn endpoint(&self) -> &str {
        &self.inner.endpoint
    }

    /// Number of eligible sessions waiting for upload (`uploaded_at IS NULL AND upload_rejected_at IS NULL`).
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

    /// Schedule a one-shot delayed background flush (e.g. 5s after GUI startup) to drain
    /// offline queued sessions automatically on restart.
    ///
    /// Returns `true` iff a background startup flush was scheduled (`opt_in && !disable_network && pending_count > 0`).
    pub fn trigger_delayed_background_flush(&self, delay: Duration) -> bool {
        if self.inner.disable_network || !self.is_opt_in() || self.pending_count() == 0 {
            return false;
        }
        let mgr = self.clone();
        thread::Builder::new()
            .name("telemetry-startup-flush".to_string())
            .spawn(move || {
                if !delay.is_zero() {
                    thread::sleep(delay);
                }
                if mgr.is_opt_in() && !mgr.inner.disable_network && mgr.pending_count() > 0 {
                    mgr.trigger_background_flush();
                }
            })
            .is_ok()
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
    /// - HTTP 2xx / 409: atomically marks `uploaded_at` in SQLite.
    /// - HTTP 400 / 413 / 422: isolates permanently rejected sessions with `upload_rejected_at`
    ///   so they never head-of-line block newer sessions behind them.
    /// - HTTP 408 / 429 / 5xx / network errors: retains `uploaded_at IS NULL` for future retry.
    pub fn flush_blocking(&self) -> FlushStats {
        if self.inner.disable_network || !self.is_opt_in() {
            return FlushStats::default();
        }
        flush_inner(&self.inner)
    }
}

fn build_http_client(inner: &TelemetryInner) -> Result<reqwest::blocking::Client, TelemetryError> {
    let mut builder = reqwest::blocking::Client::builder()
        .connect_timeout(inner.connect_timeout)
        .timeout(inner.request_timeout)
        .user_agent(&inner.user_agent);
    if inner.https_only {
        builder = builder.https_only(true);
    }
    if inner.no_proxy {
        builder = builder.no_proxy();
    }
    builder
        .build()
        .map_err(|e| TelemetryError::HttpClient(e.to_string()))
}

fn flush_inner(inner: &TelemetryInner) -> FlushStats {
    let mut stats = FlushStats::default();
    if !inner.opt_in.load(Ordering::Acquire) {
        return stats;
    }

    let mut client: Option<reqwest::blocking::Client> = None;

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

        let http_client = match client.as_ref() {
            Some(c) => c,
            None => match build_http_client(inner) {
                Ok(c) => client.insert(c),
                Err(err) => {
                    tracing::debug!(error = %err, "failed to build on-demand telemetry HTTP client");
                    stats.retained += pending.len();
                    break;
                }
            },
        };

        let current_install_id = inner.install_id.read().ok().and_then(|g| g.clone());
        let ids: Vec<String> = pending.iter().map(|r| r.id.clone()).collect();
        let reports = pending
            .iter()
            .map(|r| r.to_telemetry_report_with_install_id(current_install_id.as_deref()))
            .collect::<Vec<_>>();
        let batch_len = reports.len();
        let batch = CraftTelemetryBatchV1 {
            schema_version: TELEMETRY_REPORT_SCHEMA_VERSION,
            install_id: current_install_id.clone(),
            reports,
        };

        stats.batches_attempted += 1;
        stats.attempted += batch_len;

        match post_gzip_batch(http_client, &inner.endpoint, &batch) {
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
            UploadOutcome::PermanentReject => {
                let now = unix_now_secs();
                if batch_len == 1 {
                    match inner.history.mark_upload_rejected(&ids, now) {
                        Ok(marked) => {
                            stats.rejected += marked;
                            if marked == 0 {
                                break;
                            }
                        }
                        Err(err) => {
                            tracing::debug!(
                                error = %err,
                                "failed to mark rejected telemetry session in SQLite"
                            );
                            stats.retained += batch_len;
                            break;
                        }
                    }
                } else {
                    // Multi-report batch hit 400/413/422: isolate report-by-report so a single bad
                    // payload or 413 size cap never drops valid sibling reports or blocks newer batches.
                    let mut retry_later_hit = false;
                    for (idx, (id, report)) in ids.iter().zip(batch.reports).enumerate() {
                        let single_batch = CraftTelemetryBatchV1 {
                            schema_version: TELEMETRY_REPORT_SCHEMA_VERSION,
                            install_id: current_install_id.clone(),
                            reports: vec![report],
                        };
                        match post_gzip_batch(http_client, &inner.endpoint, &single_batch) {
                            UploadOutcome::Delivered => {
                                match inner.history.mark_uploaded(std::slice::from_ref(id), now) {
                                    Ok(marked) => stats.uploaded += marked,
                                    Err(err) => {
                                        tracing::debug!(
                                            error = %err,
                                            "failed to mark single session uploaded in SQLite"
                                        );
                                        stats.retained += batch_len.saturating_sub(idx);
                                        retry_later_hit = true;
                                        break;
                                    }
                                }
                            }
                            UploadOutcome::PermanentReject => {
                                match inner
                                    .history
                                    .mark_upload_rejected(std::slice::from_ref(id), now)
                                {
                                    Ok(marked) => stats.rejected += marked,
                                    Err(err) => {
                                        tracing::debug!(
                                            error = %err,
                                            "failed to mark single rejected session in SQLite"
                                        );
                                        stats.retained += batch_len.saturating_sub(idx);
                                        retry_later_hit = true;
                                        break;
                                    }
                                }
                            }
                            UploadOutcome::RetryLater => {
                                stats.retained += batch_len.saturating_sub(idx);
                                retry_later_hit = true;
                                break;
                            }
                        }
                    }
                    if retry_later_hit {
                        break;
                    }
                }
            }
            UploadOutcome::RetryLater => {
                stats.retained += batch_len;
                // Stop draining on first transient network/server error to avoid hammering an offline endpoint.
                break;
            }
        }
    }

    stats
}

enum UploadOutcome {
    Delivered,
    PermanentReject,
    RetryLater,
}

fn post_gzip_batch(
    client: &reqwest::blocking::Client,
    endpoint: &str,
    batch: &CraftTelemetryBatchV1,
) -> UploadOutcome {
    let Ok(json_bytes) = serde_json::to_vec(batch) else {
        return UploadOutcome::PermanentReject;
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
    if let Some(ref install_id) = batch.install_id {
        req = req.header("X-Install-Id", install_id);
    }
    if batch.reports.len() == 1 {
        req = req
            .header("X-Session-Id", &batch.reports[0].session_id)
            .header("X-Session-Hash", &batch.reports[0].session_hash);
    }

    match req.body(gzip_bytes).send() {
        Ok(r) if r.status().is_success() || r.status().as_u16() == 409 => UploadOutcome::Delivered,
        Ok(r) if matches!(r.status().as_u16(), 400 | 413 | 422) => {
            tracing::debug!(
                status = r.status().as_u16(),
                "telemetry server permanently rejected payload; marking upload_rejected_at"
            );
            UploadOutcome::PermanentReject
        }
        Ok(r) => {
            tracing::debug!(
                status = r.status().as_u16(),
                "telemetry server returned retryable status; retaining uploaded_at IS NULL"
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

fn build_user_agent(app_version: Option<&str>) -> String {
    let raw = app_version.unwrap_or(env!("CARGO_PKG_VERSION")).trim();
    let clean: String = raw
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | '+'))
        .take(32)
        .collect();
    let ver = if clean.is_empty() {
        env!("CARGO_PKG_VERSION")
    } else {
        clean.as_str()
    };
    format!("icexiv-craft-helper/{ver}")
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
