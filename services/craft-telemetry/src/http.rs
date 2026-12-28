use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::Arc;

use axum::Json;
use axum::Router;
use axum::body::{Body, to_bytes};
use axum::extract::{ConnectInfo, DefaultBodyLimit, State};
use axum::http::header::{CONTENT_ENCODING, CONTENT_LENGTH, RETRY_AFTER};
use axum::http::{HeaderMap, HeaderValue, Request, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use serde::{Deserialize, Serialize};
use telemetry::TELEMETRY_REPORT_SCHEMA_VERSION;

use crate::rate_limit::{IpRateLimiter, RateLimitDecision};
use crate::storage::TelemetryStorage;
use crate::validation::{
    BatchParseError, MAX_COMPRESSED_BODY_BYTES, PayloadDecodeError, decode_request_body,
    parse_and_validate_batch,
};

#[derive(Clone)]
pub struct AppState {
    pub storage: Arc<dyn TelemetryStorage>,
    pub rate_limiter: Arc<IpRateLimiter>,
}

#[derive(Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct HealthResponse {
    pub status: &'static str,
    pub db: &'static str,
    pub schema_version: u32,
}

#[derive(Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct IngestResponse {
    pub accepted: usize,
    pub duplicates: usize,
}

#[derive(Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct ErrorResponse {
    pub error: &'static str,
    pub message: String,
}

pub fn build_router(state: AppState) -> Router {
    Router::new()
        .route("/api/health", get(health_handler))
        .route(
            "/api/telemetry",
            post(ingest_telemetry_handler).layer(DefaultBodyLimit::disable()),
        )
        .with_state(state)
}

async fn health_handler(State(state): State<AppState>) -> Response {
    match state.storage.health_check().await {
        Ok(()) => (
            StatusCode::OK,
            Json(HealthResponse {
                status: "ok",
                db: "ok",
                schema_version: TELEMETRY_REPORT_SCHEMA_VERSION,
            }),
        )
            .into_response(),
        Err(err) => {
            tracing::warn!(error = %err, "database health check failed");
            (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(HealthResponse {
                    status: "error",
                    db: "unavailable",
                    schema_version: TELEMETRY_REPORT_SCHEMA_VERSION,
                }),
            )
                .into_response()
        }
    }
}

async fn ingest_telemetry_handler(
    State(state): State<AppState>,
    request: Request<Body>,
) -> Response {
    let (parts, body) = request.into_parts();
    let client_ip = extract_client_ip(
        &parts.headers,
        parts.extensions.get::<ConnectInfo<SocketAddr>>(),
    );

    if let RateLimitDecision::Limited { retry_after_secs } = state.rate_limiter.check(client_ip) {
        let mut resp = (
            StatusCode::TOO_MANY_REQUESTS,
            Json(ErrorResponse {
                error: "rate_limited",
                message: format!("rate limit exceeded; retry after {retry_after_secs}s"),
            }),
        )
            .into_response();
        if let Ok(val) = HeaderValue::from_str(&retry_after_secs.to_string()) {
            resp.headers_mut().insert(RETRY_AFTER, val);
        }
        return resp;
    }

    let content_length = parts
        .headers
        .get(CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<usize>().ok());
    if content_length.is_some_and(|cl| cl > MAX_COMPRESSED_BODY_BYTES) {
        return error_response(
            StatusCode::PAYLOAD_TOO_LARGE,
            "payload_too_large",
            format!(
                "compressed request body exceeds {} byte limit",
                MAX_COMPRESSED_BODY_BYTES
            ),
        );
    }

    let raw_bytes = match to_bytes(body, MAX_COMPRESSED_BODY_BYTES).await {
        Ok(bytes) => bytes,
        Err(err) => {
            let msg = err.to_string();
            if msg.contains("length limit") {
                return error_response(
                    StatusCode::PAYLOAD_TOO_LARGE,
                    "payload_too_large",
                    format!(
                        "compressed request body exceeds {} byte limit",
                        MAX_COMPRESSED_BODY_BYTES
                    ),
                );
            }
            return error_response(
                StatusCode::BAD_REQUEST,
                "bad_request",
                format!("failed to read request body: {msg}"),
            );
        }
    };

    let content_encoding = match parts.headers.get(CONTENT_ENCODING) {
        Some(v) => match v.to_str() {
            Ok(s) => Some(s),
            Err(_) => {
                return error_response(
                    StatusCode::BAD_REQUEST,
                    "bad_request",
                    "invalid Content-Encoding header".to_string(),
                );
            }
        },
        None => None,
    };

    let json_str = match decode_request_body(&raw_bytes, content_encoding) {
        Ok(s) => s,
        Err(PayloadDecodeError::PayloadTooLarge(msg)) => {
            return error_response(StatusCode::PAYLOAD_TOO_LARGE, "payload_too_large", msg);
        }
        Err(PayloadDecodeError::BadRequest(msg)) => {
            return error_response(StatusCode::BAD_REQUEST, "bad_request", msg);
        }
    };

    let rows = match parse_and_validate_batch(&json_str) {
        Ok(rows) => rows,
        Err(BatchParseError::InvalidJson(msg)) => {
            return error_response(StatusCode::BAD_REQUEST, "bad_request", msg);
        }
        Err(BatchParseError::ValidationFailed(msg)) => {
            return error_response(StatusCode::UNPROCESSABLE_ENTITY, "validation_failed", msg);
        }
        Err(BatchParseError::Internal(msg)) => {
            tracing::error!(error = %msg, "internal error encoding telemetry trace");
            return error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "internal_error",
                "internal telemetry processing error".to_string(),
            );
        }
    };

    let report_count = rows.len();
    match state.storage.insert_batch(rows).await {
        Ok(res) => {
            let status = if report_count == 1 && res.accepted == 0 && res.duplicates == 1 {
                StatusCode::CONFLICT
            } else {
                StatusCode::OK
            };
            (
                status,
                Json(IngestResponse {
                    accepted: res.accepted,
                    duplicates: res.duplicates,
                }),
            )
                .into_response()
        }
        Err(err) => {
            tracing::error!(error = %err, "failed to persist telemetry batch");
            error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "storage_error",
                "failed to persist telemetry batch".to_string(),
            )
        }
    }
}

pub fn extract_client_ip(
    headers: &HeaderMap,
    connect_info: Option<&ConnectInfo<SocketAddr>>,
) -> IpAddr {
    if let Some(ip) = headers
        .get("x-real-ip")
        .and_then(|v| v.to_str().ok())
        .and_then(|raw| raw.trim().parse::<IpAddr>().ok())
    {
        return ip;
    }
    if let Some(ConnectInfo(addr)) = connect_info {
        return addr.ip();
    }
    IpAddr::V4(Ipv4Addr::UNSPECIFIED)
}

fn error_response(status: StatusCode, code: &'static str, message: String) -> Response {
    (
        status,
        Json(ErrorResponse {
            error: code,
            message,
        }),
    )
        .into_response()
}
