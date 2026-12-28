use std::collections::HashMap;
use std::io::Write;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::Router;
use axum::body::Body;
use axum::extract::ConnectInfo;
use axum::http::header::{CONTENT_ENCODING, CONTENT_LENGTH, CONTENT_TYPE, RETRY_AFTER};
use axum::http::{Request, StatusCode};
use flate2::Compression;
use flate2::write::GzEncoder;
use http_body_util::BodyExt;
use icexiv_craft_telemetry::config::{Config, ConfigError, redact_url_password};
use icexiv_craft_telemetry::http::{AppState, IngestResponse, build_router};
use icexiv_craft_telemetry::rate_limit::{IpRateLimiter, RateLimitDecision};
use icexiv_craft_telemetry::storage::{
    BatchInsertResult, BoxFuture, CraftSessionRow, INSERT_CRAFT_SESSION_SQL, MIGRATION_001_SQL,
    StorageError, TelemetryStorage,
};
use icexiv_craft_telemetry::validation::{
    MAX_COMPRESSED_BODY_BYTES, MAX_DECOMPRESSED_BODY_BYTES, decompress_steps,
};
use serde_json::{Value, json};
use telemetry::{
    CraftTelemetryBatchV1, CraftTelemetryReportV1, SAMPLE_PREVIEW_INSTALL_ID,
    TELEMETRY_REPORT_SCHEMA_VERSION, TelemetryActionConf, TelemetryCpuIsa, TelemetryCrafterInfo,
    TelemetryGoalMode, TelemetryModelInfo, TelemetryOutcomeStatus, TelemetryRecipeInfo,
    TelemetryReportInput, TelemetrySolverInfo, TelemetrySolverMode, TelemetrySolverStrategy,
    TelemetryStep, generate_uuid_v4, sample_default_report_preview_json,
};
use tower::ServiceExt;
use uuid::Uuid;

#[derive(Default)]
struct MockStorage {
    healthy: AtomicBool,
    fail_insert: AtomicBool,
    rows: Mutex<HashMap<Uuid, CraftSessionRow>>,
}

impl MockStorage {
    fn new_healthy() -> Arc<Self> {
        Arc::new(Self {
            healthy: AtomicBool::new(true),
            fail_insert: AtomicBool::new(false),
            rows: Mutex::new(HashMap::new()),
        })
    }

    fn set_healthy(&self, healthy: bool) {
        self.healthy.store(healthy, Ordering::SeqCst);
    }

    fn stored_row(&self, id: &Uuid) -> Option<CraftSessionRow> {
        self.rows.lock().unwrap().get(id).cloned()
    }

    fn len(&self) -> usize {
        self.rows.lock().unwrap().len()
    }
}

impl TelemetryStorage for MockStorage {
    fn health_check(&self) -> BoxFuture<'_, Result<(), StorageError>> {
        Box::pin(async move {
            if self.healthy.load(Ordering::SeqCst) {
                Ok(())
            } else {
                Err(StorageError::Pool("mock db down".to_string()))
            }
        })
    }

    fn insert_batch(
        &self,
        rows: Vec<CraftSessionRow>,
    ) -> BoxFuture<'_, Result<BatchInsertResult, StorageError>> {
        Box::pin(async move {
            if self.fail_insert.load(Ordering::SeqCst) {
                return Err(StorageError::Query("mock insert error".to_string()));
            }
            let mut map = self.rows.lock().unwrap();
            let mut accepted = 0usize;
            let mut duplicates = 0usize;
            for row in rows {
                if let std::collections::hash_map::Entry::Vacant(e) = map.entry(row.session_id) {
                    e.insert(row);
                    accepted += 1;
                } else {
                    duplicates += 1;
                }
            }
            Ok(BatchInsertResult {
                accepted,
                duplicates,
            })
        })
    }
}

fn test_app(storage: Arc<MockStorage>, burst: u32, per_min: u32) -> Router {
    build_router(AppState {
        storage,
        rate_limiter: Arc::new(IpRateLimiter::new(burst, per_min)),
    })
}

fn gzip_bytes(data: &[u8]) -> Vec<u8> {
    let mut enc = GzEncoder::new(Vec::new(), Compression::default());
    enc.write_all(data).unwrap();
    enc.finish().unwrap()
}

fn sample_report_with_id(
    session_id: Option<String>,
    install_id: Option<String>,
) -> CraftTelemetryReportV1 {
    let preview: CraftTelemetryReportV1 =
        serde_json::from_str(&sample_default_report_preview_json()).unwrap();
    CraftTelemetryReportV1::build(TelemetryReportInput {
        session_id: Some(session_id.unwrap_or_else(generate_uuid_v4)),
        install_id,
        app_version: preview.app_version,
        platform: preview.platform,
        model: preview.model,
        solver: preview.solver,
        recipe: preview.recipe,
        crafter: preview.crafter,
        steps: preview.steps,
        status: preview.outcome.status,
        final_progress: preview.outcome.final_progress,
        final_quality: preview.outcome.final_quality,
        total_steps: preview.outcome.total_steps,
        advancing_steps_override: Some(preview.outcome.advancing_steps),
    })
}

fn sample_batch(
    reports: Vec<CraftTelemetryReportV1>,
    install_id: Option<String>,
) -> CraftTelemetryBatchV1 {
    CraftTelemetryBatchV1 {
        schema_version: TELEMETRY_REPORT_SCHEMA_VERSION,
        install_id,
        reports,
    }
}

async fn response_json(resp: axum::response::Response) -> (StatusCode, Value) {
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let json = serde_json::from_slice(&bytes).unwrap_or_else(|e| {
        panic!(
            "expected JSON body (status {status}), got {:?}: {e}",
            String::from_utf8_lossy(&bytes)
        )
    });
    (status, json)
}

#[tokio::test]
async fn health_endpoint_reports_ok_and_503_when_db_down() {
    let storage = MockStorage::new_healthy();
    let app = test_app(storage.clone(), 30, 10);

    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/health")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let (status, body) = response_json(resp).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        body,
        json!({"status": "ok", "db": "ok", "schema_version": 1})
    );

    storage.set_healthy(false);
    let resp = app
        .oneshot(
            Request::builder()
                .uri("/api/health")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let (status, body) = response_json(resp).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        body,
        json!({"status": "error", "db": "unavailable", "schema_version": 1})
    );
}

#[tokio::test]
async fn gzip_and_plain_json_ingest_and_trace_gz_roundtrip() {
    let storage = MockStorage::new_healthy();
    let app = test_app(storage.clone(), 30, 10);

    let mut r1 = sample_report_with_id(None, None);
    // Add one non-terminal physics fail step and one terminal step to verify physics_residual_fail_count.
    let mut extra_fail = r1.steps[0].clone();
    extra_fail.step = 4;
    extra_fail.physics_residual_ok = false;
    extra_fail.is_terminal = false;
    let mut terminal_step = r1.steps[0].clone();
    terminal_step.step = 5;
    terminal_step.physics_residual_ok = false;
    terminal_step.is_terminal = true;
    terminal_step.inferred_actual_action = None;
    r1.steps.push(extra_fail);
    r1.steps.push(terminal_step);
    r1.session_hash = r1.compute_session_hash();

    let expected_steps = r1.steps.clone();
    let r1_uuid = Uuid::parse_str(&r1.session_id).unwrap();
    let batch_install = SAMPLE_PREVIEW_INSTALL_ID.to_string();
    let batch = sample_batch(vec![r1], Some(batch_install.clone()));
    let gz = gzip_bytes(&serde_json::to_vec(&batch).unwrap());

    let req = Request::builder()
        .method("POST")
        .uri("/api/telemetry")
        .header(CONTENT_TYPE, "application/json")
        .header(CONTENT_ENCODING, "gzip")
        .header("x-real-ip", "198.51.100.1")
        .body(Body::from(gz))
        .unwrap();
    let (status, body) = response_json(app.clone().oneshot(req).await.unwrap()).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        serde_json::from_value::<IngestResponse>(body).unwrap(),
        IngestResponse {
            accepted: 1,
            duplicates: 0
        }
    );

    let row = storage.stored_row(&r1_uuid).expect("row stored");
    assert_eq!(
        row.install_id,
        Some(Uuid::parse_str(&batch_install).unwrap())
    );
    assert_eq!(row.schema_version, 1);
    assert_eq!(row.step_count, 5);
    assert_eq!(row.physics_residual_fail_count, 1);
    assert_eq!(row.available_actions_mask as u64, 0x3F_FFFF_FFFF);
    assert_eq!(row.outcome_status, "completed");
    assert_eq!(row.solver_mode, "rl_puct");
    assert_eq!(row.solver_strategy, "auto");
    assert_eq!(row.goal_mode, "hard_threshold");
    assert_eq!(row.collectible_thresholds, vec![31500, 31500, 31500]);

    let decoded_steps = decompress_steps(&row.trace_gz).expect("decompress trace_gz");
    assert_eq!(decoded_steps, expected_steps);

    // Also verify plain JSON (no Content-Encoding) works identically.
    let r2 = sample_report_with_id(None, Some(batch_install));
    let batch2 = sample_batch(vec![r2], None);
    let req2 = Request::builder()
        .method("POST")
        .uri("/api/telemetry")
        .header(CONTENT_TYPE, "application/json")
        .header("x-real-ip", "198.51.100.1")
        .body(Body::from(serde_json::to_vec(&batch2).unwrap()))
        .unwrap();
    let (status2, body2) = response_json(app.oneshot(req2).await.unwrap()).await;
    assert_eq!(status2, StatusCode::OK);
    assert_eq!(body2, json!({"accepted": 1, "duplicates": 0}));
    assert_eq!(storage.len(), 2);
}

#[tokio::test]
async fn duplicate_single_report_returns_409_and_batch_returns_200() {
    let storage = MockStorage::new_healthy();
    let app = test_app(storage.clone(), 30, 10);

    let r1 = sample_report_with_id(None, None);
    let r1_clone = r1.clone();
    let body_bytes = serde_json::to_vec(&sample_batch(vec![r1], None)).unwrap();

    // First single-report upload -> 200.
    let req1 = Request::builder()
        .method("POST")
        .uri("/api/telemetry")
        .body(Body::from(body_bytes.clone()))
        .unwrap();
    let (status, body) = response_json(app.clone().oneshot(req1).await.unwrap()).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body, json!({"accepted": 1, "duplicates": 0}));

    // Repeat identical single-report upload -> 409 Conflict.
    let req2 = Request::builder()
        .method("POST")
        .uri("/api/telemetry")
        .body(Body::from(body_bytes))
        .unwrap();
    let (status, body) = response_json(app.clone().oneshot(req2).await.unwrap()).await;
    assert_eq!(status, StatusCode::CONFLICT);
    assert_eq!(body, json!({"accepted": 0, "duplicates": 1}));

    // Same craft content (same session_hash) with a new session_id -> 200 accepted!
    let mut r1_repeat_craft = r1_clone.clone();
    r1_repeat_craft.session_id = generate_uuid_v4();
    assert_eq!(r1_repeat_craft.session_hash, r1_clone.session_hash);
    let req3 = Request::builder()
        .method("POST")
        .uri("/api/telemetry")
        .body(Body::from(
            serde_json::to_vec(&sample_batch(vec![r1_repeat_craft], None)).unwrap(),
        ))
        .unwrap();
    let (status, body) = response_json(app.clone().oneshot(req3).await.unwrap()).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body, json!({"accepted": 1, "duplicates": 0}));

    // Multi-report batch [duplicate, fresh] -> 200 OK {"accepted":1,"duplicates":1}.
    let r_fresh = sample_report_with_id(None, None);
    let multi = sample_batch(vec![r1_clone.clone(), r_fresh.clone()], None);
    let req4 = Request::builder()
        .method("POST")
        .uri("/api/telemetry")
        .body(Body::from(serde_json::to_vec(&multi).unwrap()))
        .unwrap();
    let (status, body) = response_json(app.clone().oneshot(req4).await.unwrap()).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body, json!({"accepted": 1, "duplicates": 1}));

    // Multi-report batch where ALL 2 reports are duplicates -> 200 OK {"accepted":0,"duplicates":2}.
    let multi_dup = sample_batch(vec![r1_clone, r_fresh], None);
    let req5 = Request::builder()
        .method("POST")
        .uri("/api/telemetry")
        .body(Body::from(serde_json::to_vec(&multi_dup).unwrap()))
        .unwrap();
    let (status, body) = response_json(app.oneshot(req5).await.unwrap()).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body, json!({"accepted": 0, "duplicates": 2}));
}

#[tokio::test]
async fn rejects_2mib_body_cap_and_8mib_gzip_bomb_with_413() {
    let storage = MockStorage::new_healthy();
    let app = test_app(storage, 30, 10);

    // 1. Streaming 2 MiB + 1 byte raw body (no Content-Length header) -> 413.
    let oversized = vec![b' '; MAX_COMPRESSED_BODY_BYTES + 1];
    let req = Request::builder()
        .method("POST")
        .uri("/api/telemetry")
        .body(Body::from(oversized))
        .unwrap();
    let (status, body) = response_json(app.clone().oneshot(req).await.unwrap()).await;
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
    assert_eq!(body["error"], "payload_too_large");

    // 2. Fast-path Content-Length > 2 MiB -> 413.
    let req_cl = Request::builder()
        .method("POST")
        .uri("/api/telemetry")
        .header(CONTENT_LENGTH, (MAX_COMPRESSED_BODY_BYTES + 10).to_string())
        .body(Body::from("{}"))
        .unwrap();
    let (status, _) = response_json(app.clone().oneshot(req_cl).await.unwrap()).await;
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);

    // 3. Gzip bomb: 9 MiB of zeros compresses to ~10 KiB (far under 2 MiB) but exceeds 8 MiB decompressed -> 413.
    let bomb_plain = vec![b'a'; MAX_DECOMPRESSED_BODY_BYTES + 1024 * 1024];
    let bomb_gz = gzip_bytes(&bomb_plain);
    assert!(bomb_gz.len() < 64 * 1024);

    let req_bomb = Request::builder()
        .method("POST")
        .uri("/api/telemetry")
        .header(CONTENT_ENCODING, "gzip")
        .body(Body::from(bomb_gz))
        .unwrap();
    let (status, body) = response_json(app.oneshot(req_bomb).await.unwrap()).await;
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
    assert_eq!(body["error"], "payload_too_large");
}

#[tokio::test]
async fn rejects_bad_gzip_and_malformed_json_with_400() {
    let storage = MockStorage::new_healthy();
    let app = test_app(storage, 30, 10);

    // Corrupt gzip stream -> 400.
    let req_gz = Request::builder()
        .method("POST")
        .uri("/api/telemetry")
        .header(CONTENT_ENCODING, "gzip")
        .body(Body::from(b"not-valid-gzip-bytes".to_vec()))
        .unwrap();
    let (status, _) = response_json(app.clone().oneshot(req_gz).await.unwrap()).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    // Unsupported encoding -> 400.
    let req_br = Request::builder()
        .method("POST")
        .uri("/api/telemetry")
        .header(CONTENT_ENCODING, "br")
        .body(Body::from("{}"))
        .unwrap();
    let (status, _) = response_json(app.clone().oneshot(req_br).await.unwrap()).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    // Malformed JSON -> 400.
    let req_json = Request::builder()
        .method("POST")
        .uri("/api/telemetry")
        .body(Body::from("{invalid json"))
        .unwrap();
    let (status, _) = response_json(app.clone().oneshot(req_json).await.unwrap()).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    // Invalid UTF-8 -> 400.
    let req_utf8 = Request::builder()
        .method("POST")
        .uri("/api/telemetry")
        .body(Body::from(vec![0xff, 0xfe, 0xfd]))
        .unwrap();
    let (status, _) = response_json(app.oneshot(req_utf8).await.unwrap()).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn rejects_schema_uuid_pii_and_bound_violations_with_422() {
    let storage = MockStorage::new_healthy();
    let app = test_app(storage, 100, 100);

    let send_val = |val: Value| {
        let app = app.clone();
        async move {
            let req = Request::builder()
                .method("POST")
                .uri("/api/telemetry")
                .body(Body::from(serde_json::to_vec(&val).unwrap()))
                .unwrap();
            response_json(app.oneshot(req).await.unwrap()).await
        }
    };

    let base_batch = sample_batch(vec![sample_report_with_id(None, None)], None);
    let base_val = serde_json::to_value(&base_batch).unwrap();

    // 1. Wrong schema_version -> 422.
    let mut v = base_val.clone();
    v["schema_version"] = json!(2);
    assert_eq!(send_val(v).await.0, StatusCode::UNPROCESSABLE_ENTITY);

    // 2. Empty reports -> 422.
    let mut v = base_val.clone();
    v["reports"] = json!([]);
    assert_eq!(send_val(v).await.0, StatusCode::UNPROCESSABLE_ENTITY);

    // 3. > 100 reports -> 422.
    let too_many = sample_batch(
        (0..101)
            .map(|_| sample_report_with_id(None, None))
            .collect(),
        None,
    );
    assert_eq!(
        send_val(serde_json::to_value(&too_many).unwrap()).await.0,
        StatusCode::UNPROCESSABLE_ENTITY
    );

    // 4. Non-v4 session_id -> 422.
    let mut v = base_val.clone();
    v["reports"][0]["session_id"] = json!("550e8400-e29b-11d4-a716-446655440000"); // v1, not v4
    assert_eq!(send_val(v).await.0, StatusCode::UNPROCESSABLE_ENTITY);

    // 5. Non-v4 install_id -> 422.
    let mut v = base_val.clone();
    v["install_id"] = json!("not-a-uuid");
    assert_eq!(send_val(v).await.0, StatusCode::UNPROCESSABLE_ENTITY);

    // 6. Forbidden PII key injected -> 422.
    let mut v = base_val.clone();
    v["reports"][0]["character_name"] = json!("Yshtola");
    assert_eq!(send_val(v).await.0, StatusCode::UNPROCESSABLE_ENTITY);

    // 7. Path/character leak inside string value -> 422.
    let mut v = base_val.clone();
    v["reports"][0]["app_version"] = json!("/home/player/FFXIV_CHR0040001");
    assert_eq!(send_val(v).await.0, StatusCode::UNPROCESSABLE_ENTITY);

    // 8. advancing_steps < 3 -> 422.
    let mut v = base_val.clone();
    v["reports"][0]["outcome"]["advancing_steps"] = json!(2);
    assert_eq!(send_val(v).await.0, StatusCode::UNPROCESSABLE_ENTITY);

    // 9. steps.len() > 2000 -> 422.
    let mut big_report = sample_report_with_id(None, None);
    let template = big_report.steps[0].clone();
    big_report.steps = vec![template; 2001];
    big_report.session_hash = big_report.compute_session_hash();
    assert_eq!(
        send_val(serde_json::to_value(sample_batch(vec![big_report], None)).unwrap())
            .await
            .0,
        StatusCode::UNPROCESSABLE_ENTITY
    );

    // 10. Out-of-bounds numeric (speed_pref > 1.0) -> 422.
    let mut v = base_val.clone();
    v["reports"][0]["solver"]["speed_pref"] = json!(1.5);
    assert_eq!(send_val(v).await.0, StatusCode::UNPROCESSABLE_ENTITY);

    // 11. Negative mean_step_ms -> 422.
    let mut v = base_val.clone();
    v["reports"][0]["solver"]["mean_step_ms"] = json!(-0.5);
    assert_eq!(send_val(v).await.0, StatusCode::UNPROCESSABLE_ENTITY);

    // 12. Invalid session_hash -> 422.
    let mut v = base_val.clone();
    v["reports"][0]["session_hash"] = json!("short");
    assert_eq!(send_val(v).await.0, StatusCode::UNPROCESSABLE_ENTITY);

    // 13. Out-of-range top1_winrate -> 422.
    let mut v = base_val;
    v["reports"][0]["steps"][0]["top1_winrate"] = json!(1.2);
    assert_eq!(send_val(v).await.0, StatusCode::UNPROCESSABLE_ENTITY);
}

#[tokio::test]
async fn per_ip_rate_limiting_returns_429_with_retry_after() {
    let storage = MockStorage::new_healthy();
    let app = test_app(storage, 2, 10);

    let make_req = |ip_header: Option<&str>, peer_ip: Option<SocketAddr>| {
        let batch = sample_batch(vec![sample_report_with_id(None, None)], None);
        let mut builder = Request::builder().method("POST").uri("/api/telemetry");
        if let Some(ip) = ip_header {
            builder = builder.header("x-real-ip", ip);
        }
        let mut req = builder
            .body(Body::from(serde_json::to_vec(&batch).unwrap()))
            .unwrap();
        if let Some(addr) = peer_ip {
            req.extensions_mut().insert(ConnectInfo(addr));
        }
        req
    };

    // First 2 requests from 203.0.113.10 allowed.
    assert_eq!(
        app.clone()
            .oneshot(make_req(Some("203.0.113.10"), None))
            .await
            .unwrap()
            .status(),
        StatusCode::OK
    );
    assert_eq!(
        app.clone()
            .oneshot(make_req(Some("203.0.113.10"), None))
            .await
            .unwrap()
            .status(),
        StatusCode::OK
    );

    // 3rd request from same IP -> 429 with Retry-After >= 1.
    let resp = app
        .clone()
        .oneshot(make_req(Some("203.0.113.10"), None))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::TOO_MANY_REQUESTS);
    let retry_after: u64 = resp
        .headers()
        .get(RETRY_AFTER)
        .expect("Retry-After header present")
        .to_str()
        .unwrap()
        .parse()
        .unwrap();
    assert!(retry_after >= 1);

    // Different IP via X-Real-IP still allowed.
    assert_eq!(
        app.clone()
            .oneshot(make_req(Some("203.0.113.11"), None))
            .await
            .unwrap()
            .status(),
        StatusCode::OK
    );

    // Fallback to ConnectInfo peer IP when X-Real-IP is absent.
    let peer = SocketAddr::new(IpAddr::V4(Ipv4Addr::new(192, 0, 2, 77)), 41234);
    assert_eq!(
        app.clone()
            .oneshot(make_req(None, Some(peer)))
            .await
            .unwrap()
            .status(),
        StatusCode::OK
    );
    assert_eq!(
        app.clone()
            .oneshot(make_req(None, Some(peer)))
            .await
            .unwrap()
            .status(),
        StatusCode::OK
    );
    assert_eq!(
        app.oneshot(make_req(None, Some(peer)))
            .await
            .unwrap()
            .status(),
        StatusCode::TOO_MANY_REQUESTS
    );
}

#[test]
fn rate_limiter_refills_and_prunes_stale_entries() {
    let limiter = IpRateLimiter::with_limits(
        2,
        60, // 1 token/sec
        4,
        Duration::from_secs(30),
        Duration::from_secs(10),
    );
    let t0 = Instant::now();
    let ip1 = IpAddr::V4(Ipv4Addr::new(10, 0, 0, 1));

    assert_eq!(limiter.check_at(ip1, t0), RateLimitDecision::Allowed);
    assert_eq!(limiter.check_at(ip1, t0), RateLimitDecision::Allowed);
    assert_eq!(
        limiter.check_at(ip1, t0),
        RateLimitDecision::Limited {
            retry_after_secs: 1
        }
    );

    // After 1 second, 1 token has refilled.
    assert_eq!(
        limiter.check_at(ip1, t0 + Duration::from_secs(1)),
        RateLimitDecision::Allowed
    );

    // Fill up to max_entries = 4, then add a 5th IP -> map remains bounded at <= 4.
    for oct in 2..=6 {
        let ip = IpAddr::V4(Ipv4Addr::new(10, 0, 0, oct));
        assert_eq!(
            limiter.check_at(ip, t0 + Duration::from_secs(2)),
            RateLimitDecision::Allowed
        );
    }
    assert!(limiter.tracked_ip_count() <= 4);

    // After stale_ttl (30s) passes, all prior IPs are pruned when a new IP arrives.
    let ip_fresh = IpAddr::V4(Ipv4Addr::new(10, 0, 1, 1));
    assert_eq!(
        limiter.check_at(ip_fresh, t0 + Duration::from_secs(40)),
        RateLimitDecision::Allowed
    );
    assert_eq!(limiter.tracked_ip_count(), 1);
}

#[test]
fn config_parsing_defaults_clamping_and_redaction() {
    assert_eq!(
        Config::from_lookup(|_| None),
        Err(ConfigError::MissingDatabaseUrl)
    );

    let cfg = Config::from_lookup(|k| match k {
        "DATABASE_URL" => {
            Some("postgres://craft_telemetry:s3cr3t@127.0.0.1:5432/craft_telemetry".to_string())
        }
        "PG_POOL_MAX_SIZE" => Some("99".to_string()),
        "RATE_LIMIT_BURST" => Some("0".to_string()),
        "RATE_LIMIT_PER_MIN" => Some("15".to_string()),
        _ => None,
    })
    .unwrap();
    assert_eq!(cfg.listen_addr.to_string(), "127.0.0.1:8790");
    assert_eq!(cfg.pg_pool_max_size, 16);
    assert_eq!(cfg.rate_limit_burst, 1);
    assert_eq!(cfg.rate_limit_per_min, 15);
    assert_eq!(
        cfg.redacted_database_url(),
        "postgres://craft_telemetry:***@127.0.0.1:5432/craft_telemetry"
    );
    assert_eq!(
        redact_url_password("postgres://craft_telemetry@127.0.0.1:5432/db"),
        "postgres://craft_telemetry@127.0.0.1:5432/db"
    );
}

#[test]
fn migration_sql_and_insert_sql_columns_stay_in_sync() {
    // Extract column names from INSERT INTO craft_sessions (...)
    let insert_cols_raw = INSERT_CRAFT_SESSION_SQL
        .split("INSERT INTO craft_sessions (")
        .nth(1)
        .unwrap()
        .split(") VALUES (")
        .next()
        .unwrap();
    let insert_cols: Vec<&str> = insert_cols_raw
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    assert_eq!(insert_cols.len(), 49);

    // Every inserted column must exist in 001_init.sql.
    for col in &insert_cols {
        assert!(
            MIGRATION_001_SQL.contains(col),
            "column {col} missing from 001_init.sql"
        );
    }

    // Verify all 5 required lean indexes exist in 001_init.sql.
    for idx in [
        "idx_craft_sessions_received_at",
        "idx_craft_sessions_recipe_received",
        "idx_craft_sessions_install_id",
        "idx_craft_sessions_model_received",
        "idx_craft_sessions_conditions_received",
    ] {
        assert!(
            MIGRATION_001_SQL.contains(idx),
            "index {idx} missing from 001_init.sql"
        );
    }
}

#[test]
fn handles_all_optional_nulls_and_zero_actions_mask() {
    let step = TelemetryStep {
        step: 1,
        condition: craft_sim::CraftCondition::Normal,
        progress: 0,
        quality: 0,
        durability: 40,
        cp: 500,
        buffs_mask: 0,
        recommended_action: None,
        inferred_actual_action: None,
        action_conf: TelemetryActionConf::Unresolved,
        action_succeeded: None,
        is_terminal: false,
        top1_winrate: None,
        root_u: None,
        root_est_steps: None,
        physics_residual_ok: true,
    };
    let report = CraftTelemetryReportV1::build(TelemetryReportInput {
        session_id: None,
        install_id: None,
        app_version: "0.1.0".to_string(),
        platform: "windows-x86_64".to_string(),
        model: TelemetryModelInfo::sanitized("craft-rl-v1", 5, ""),
        solver: TelemetrySolverInfo {
            mode: TelemetrySolverMode::Heuristic,
            strategy: TelemetrySolverStrategy::Manual,
            speed_pref: 0.0,
            budget_ms: 10,
            threads: 1,
            cpu_isa: TelemetryCpuIsa::Scalar,
            mean_step_ms: 0.0,
            mean_sims_per_step: 0,
        },
        recipe: TelemetryRecipeInfo {
            recipe_id: None,
            rlvl: 710,
            conditions_flag: 15,
            is_expert: false,
            is_collectable: false,
            splendorous_175: false,
            cosmic_steady_hand_charges: 0,
            initial_quality: 0,
            max_progress: 3000,
            max_quality: 0,
            max_durability: 40,
            goal_mode: TelemetryGoalMode::PureCompletion,
            collectible_thresholds: [0, 0, 0],
            material_miracle_charges: 0,
        },
        crafter: TelemetryCrafterInfo {
            job_id: 8,
            level: 100,
            craftsmanship: 4000,
            control: 4000,
            cp: 500,
            specialist: false,
            available_actions_mask: 0,
        },
        steps: vec![step.clone(), step.clone(), step],
        status: TelemetryOutcomeStatus::OcrLost,
        final_progress: 1200,
        final_quality: 0,
        total_steps: 3,
        advancing_steps_override: Some(3),
    });

    let batch = sample_batch(vec![report], None);
    let json = serde_json::to_string(&batch).unwrap();
    let rows = icexiv_craft_telemetry::validation::parse_and_validate_batch(&json).unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].install_id, None);
    assert_eq!(rows[0].recipe_id, None);
    assert_eq!(rows[0].outcome_status, "ocr_lost");
    assert_eq!(rows[0].goal_mode, "pure_completion");
    assert_eq!(rows[0].cpu_isa, "scalar");
}

#[tokio::test]
async fn storage_failure_returns_500_and_intra_batch_dup_counts_correctly() {
    let storage = MockStorage::new_healthy();
    let app = test_app(storage.clone(), 30, 10);

    // Intra-batch duplicate (two reports in one batch sharing same session_id) -> 200 {"accepted":1,"duplicates":1}.
    let r = sample_report_with_id(None, None);
    let batch = sample_batch(vec![r.clone(), r], None);
    let req = Request::builder()
        .method("POST")
        .uri("/api/telemetry")
        .body(Body::from(serde_json::to_vec(&batch).unwrap()))
        .unwrap();
    let (status, body) = response_json(app.clone().oneshot(req).await.unwrap()).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body, json!({"accepted": 1, "duplicates": 1}));

    // Storage insert failure -> 500 Internal Server Error.
    storage.fail_insert.store(true, Ordering::SeqCst);
    let batch2 = sample_batch(vec![sample_report_with_id(None, None)], None);
    let req2 = Request::builder()
        .method("POST")
        .uri("/api/telemetry")
        .body(Body::from(serde_json::to_vec(&batch2).unwrap()))
        .unwrap();
    let (status2, body2) = response_json(app.oneshot(req2).await.unwrap()).await;
    assert_eq!(status2, StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(body2["error"], "storage_error");
}
