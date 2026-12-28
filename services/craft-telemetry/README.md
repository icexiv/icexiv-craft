# `icexiv-craft-telemetry`

Standalone pure-Rust PostgreSQL 19 ingestion service for zero-PII FFXIV crafting telemetry (`CraftTelemetryBatchV1`, `schema_version = 1`).

- **Shared schema**: depends directly on `crates/telemetry` (`default-features = false`, pure Rust, zero SQLite/vision/C dependencies) so server and desktop client share the exact same `CraftTelemetryBatchV1`, `CraftTelemetryReportV1`, and `validate_zero_pii_json` types.
- **Standalone workspace**: excluded from the root workspace so root `Cargo.lock` and Windows/macOS desktop client CI builds remain completely unaffected.
- **Storage model**: 1 craft session = 1 row in `craft_sessions` with gzipped JSON steps in `trace_gz` (`BYTEA`), deduplicated idempotently on `session_id` (RFC 4122 UUID v4), with configurable rolling retention cleanup (`RETENTION_DAYS`, default `7` days).

## Environment Variables

| Variable | Required | Default | Notes |
|---|---|---|---|
| `DATABASE_URL` | Yes | — | PostgreSQL connection URI, e.g. `postgres://craft_telemetry:<pw>@127.0.0.1:5432/craft_telemetry` |
| `LISTEN_ADDR` | No | `127.0.0.1:8790` | Local socket address bound behind reverse proxy (Caddy/Nginx) |
| `PG_POOL_MAX_SIZE` | No | `8` | Connection pool size, clamped to `1..=16` |
| `RATE_LIMIT_BURST` | No | `30` | Per-IP token bucket burst size (`>= 1`) |
| `RATE_LIMIT_PER_MIN` | No | `10` | Per-IP sustained refill rate per minute (`>= 1`) |
| `RETENTION_DAYS` | No | `7` | Rolling retention window in days (`0` disables pruning; clamped to `0..=3650`) |
| `RETENTION_INTERVAL_SECS` | No | `3600` | Background retention cleanup interval in seconds (clamped `>= 60`) |
| `RETENTION_BATCH_SIZE` | No | `5000` | Rows deleted per bounded `ctid` batch (clamped to `100..=50000`, up to 20 batches per sweep) |
| `RUST_LOG` | No | `info,icexiv_craft_telemetry=info` | Standard `tracing_subscriber` filter |

When `RETENTION_DAYS > 0`, a background task runs an initial cleanup pass 30 seconds after startup and then repeats every `RETENTION_INTERVAL_SECS`, pruning rows older than `RETENTION_DAYS` in non-locking `ctid` batches backed by `idx_craft_sessions_received_at`. Set `RETENTION_DAYS=0` to disable automatic pruning.

## HTTP Endpoints

- `GET /api/health`
  - Runs `SELECT 1` against PostgreSQL.
  - `200 OK`: `{"status":"ok","db":"ok","schema_version":1}`
  - `503 Service Unavailable`: `{"status":"error","db":"unavailable","schema_version":1}`
- `POST /api/telemetry`
  - Accepts `Content-Encoding: gzip` (preferred) or plain UTF-8 JSON.
  - Limits: `2 MiB` max compressed body (`413`), `8 MiB` max decompressed body (`413`), `1..=100` reports per batch, `1..=2000` steps per report, `advancing_steps >= 3`, strict UUID v4 + zero-PII checks (`400` bad gzip/JSON, `422` validation failure).
  - Rate limiting: per-IP token bucket reading `X-Real-IP` (falling back to peer IP), returns `429 Too Many Requests` with `Retry-After`.
  - Deduplication: single-report duplicate returns `409 Conflict` `{"accepted":0,"duplicates":1}`; all other persisted batches return `200 OK` `{"accepted":n,"duplicates":m}`.

## Build & Deploy

Requires Rust `>= 1.85.1` (pure Rust, zero OpenSSL/libpq/C build dependencies):

```bash
cd services/craft-telemetry
cargo test --locked
cargo build --release --locked
```

Install binary and hardened systemd unit (Debian 13 target host):

```bash
sudo install -m 0755 target/release/icexiv-craft-telemetry /opt/craft-telemetry/icexiv-craft-telemetry
sudo install -m 0644 deploy/icexiv-craft-telemetry.service /etc/systemd/system/icexiv-craft-telemetry.service
sudo systemctl daemon-reload
sudo systemctl enable --now icexiv-craft-telemetry
curl -fsS http://127.0.0.1:8790/api/health
```

Migrations (`migrations/001_init.sql`) are embedded in the binary and applied idempotently at startup inside a PostgreSQL transaction tracked by `schema_migrations`.

## Sample Analytics SQL Queries

### 1. Daily Active Installs (DAU) & Session Volume

```sql
SELECT
    date_trunc('day', received_at AT TIME ZONE 'UTC')::date AS day_utc,
    COUNT(*) AS total_sessions,
    COUNT(DISTINCT install_id) FILTER (WHERE install_id IS NOT NULL) AS active_installs,
    COUNT(*) FILTER (WHERE outcome_status = 'completed') AS completed_sessions
FROM craft_sessions
WHERE received_at >= now() - INTERVAL '30 days'
GROUP BY 1
ORDER BY 1 DESC;
```

### 2. Winrate & Step Performance by Recipe and Model

```sql
SELECT
    recipe_id,
    rlvl,
    model_id,
    model_abi,
    COUNT(*) AS sessions,
    ROUND(100.0 * AVG((outcome_status = 'completed' AND final_quality >= max_quality)::int), 2) AS max_quality_pct,
    ROUND(100.0 * AVG((outcome_status = 'completed')::int), 2) AS completion_pct,
    ROUND(AVG(advancing_steps)::numeric, 2) AS avg_advancing_steps,
    ROUND(AVG(mean_step_ms)::numeric, 2) AS avg_step_ms
FROM craft_sessions
WHERE received_at >= now() - INTERVAL '14 days'
  AND start_step = 1
GROUP BY recipe_id, rlvl, model_id, model_abi
HAVING COUNT(*) >= 10
ORDER BY sessions DESC;
```

### 3. Physics Residual Anomalies

```sql
SELECT
    received_at,
    session_id,
    app_version,
    recipe_id,
    rlvl,
    conditions_flag,
    step_count,
    physics_residual_fail_count,
    clean_transition_count,
    outcome_status
FROM craft_sessions
WHERE physics_residual_fail_count > 0
ORDER BY received_at DESC
LIMIT 100;
```

### 4. Orb Calibration Export (Clean Expert Trajectories by `conditions_flag`)

Export clean trajectories with base64-encoded `trace_gz` (decompress with `gzip -d` in Python/Rust to recover the JSON `TelemetryStep[]` array):

```sql
COPY (
    SELECT
        session_id,
        recipe_id,
        rlvl,
        conditions_flag,
        is_expert,
        start_step,
        step_count,
        encode(trace_gz, 'base64') AS trace_gz_b64
    FROM craft_sessions
    WHERE conditions_flag = 1011
      AND physics_residual_fail_count = 0
      AND step_count >= 5
      AND received_at >= now() - INTERVAL '30 days'
    ORDER BY received_at DESC
) TO STDOUT WITH (FORMAT csv, HEADER true);
```
