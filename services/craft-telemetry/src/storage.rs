use std::fmt;
use std::future::Future;
use std::pin::Pin;
use std::str::FromStr;

use deadpool_postgres::{Manager, ManagerConfig, Pool, RecyclingMethod, Runtime};
use tokio_postgres::NoTls;
use tokio_postgres::types::ToSql;
use uuid::Uuid;

pub const MIGRATION_001_VERSION: i32 = 1;
pub const MIGRATION_001_NAME: &str = "001_init";
pub const MIGRATION_001_SQL: &str = include_str!("../migrations/001_init.sql");

const MIGRATION_ADVISORY_LOCK_KEY: i64 = 73_241_901;

const CREATE_SCHEMA_MIGRATIONS_SQL: &str = r#"
CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    applied_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
"#;

pub const INSERT_CRAFT_SESSION_SQL: &str = r#"
INSERT INTO craft_sessions (
    session_id,
    install_id,
    session_hash,
    schema_version,
    app_version,
    platform,
    model_id,
    model_abi,
    model_sha256_prefix,
    solver_mode,
    solver_strategy,
    speed_pref,
    budget_ms,
    threads,
    cpu_isa,
    mean_step_ms,
    mean_sims_per_step,
    recipe_id,
    rlvl,
    conditions_flag,
    is_expert,
    is_collectable,
    splendorous_175,
    cosmic_steady_hand_charges,
    material_miracle_charges,
    initial_quality,
    max_progress,
    max_quality,
    max_durability,
    goal_mode,
    collectible_thresholds,
    job_id,
    crafter_level,
    craftsmanship,
    control,
    cp,
    specialist,
    available_actions_mask,
    outcome_status,
    start_step,
    final_progress,
    final_quality,
    total_steps,
    advancing_steps,
    clean_transition_count,
    user_override_count,
    step_count,
    physics_residual_fail_count,
    trace_gz
) VALUES (
    $1, $2, $3, $4, $5, $6, $7, $8, $9, $10,
    $11, $12, $13, $14, $15, $16, $17, $18, $19, $20,
    $21, $22, $23, $24, $25, $26, $27, $28, $29, $30,
    $31, $32, $33, $34, $35, $36, $37, $38, $39, $40,
    $41, $42, $43, $44, $45, $46, $47, $48, $49
)
ON CONFLICT (session_id) DO NOTHING
"#;

pub const MAX_PRUNE_BATCHES_PER_SWEEP: usize = 20;

pub const PRUNE_CRAFT_SESSIONS_BATCH_SQL: &str = r#"
DELETE FROM craft_sessions
WHERE ctid IN (
    SELECT ctid
    FROM craft_sessions
    WHERE received_at < now() - make_interval(days => $1)
    LIMIT $2
)
"#;

pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

#[derive(Debug, Clone, PartialEq)]
pub struct CraftSessionRow {
    pub session_id: Uuid,
    pub install_id: Option<Uuid>,
    pub session_hash: String,
    pub schema_version: i16,
    pub app_version: String,
    pub platform: String,
    pub model_id: String,
    pub model_abi: i16,
    pub model_sha256_prefix: String,
    pub solver_mode: String,
    pub solver_strategy: String,
    pub speed_pref: f32,
    pub budget_ms: i32,
    pub threads: i16,
    pub cpu_isa: String,
    pub mean_step_ms: f32,
    pub mean_sims_per_step: i32,
    pub recipe_id: Option<i32>,
    pub rlvl: i32,
    pub conditions_flag: i32,
    pub is_expert: bool,
    pub is_collectable: bool,
    pub splendorous_175: bool,
    pub cosmic_steady_hand_charges: i16,
    pub material_miracle_charges: i16,
    pub initial_quality: i32,
    pub max_progress: i32,
    pub max_quality: i32,
    pub max_durability: i16,
    pub goal_mode: String,
    pub collectible_thresholds: Vec<i32>,
    pub job_id: i16,
    pub crafter_level: i16,
    pub craftsmanship: i32,
    pub control: i32,
    pub cp: i32,
    pub specialist: bool,
    pub available_actions_mask: i64,
    pub outcome_status: String,
    pub start_step: i16,
    pub final_progress: i32,
    pub final_quality: i32,
    pub total_steps: i16,
    pub advancing_steps: i16,
    pub clean_transition_count: i16,
    pub user_override_count: i16,
    pub step_count: i16,
    pub physics_residual_fail_count: i16,
    pub trace_gz: Vec<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BatchInsertResult {
    pub accepted: usize,
    pub duplicates: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StorageError {
    Config(String),
    Pool(String),
    Query(String),
    Migration(String),
}

impl fmt::Display for StorageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Config(msg) => write!(f, "database config error: {msg}"),
            Self::Pool(msg) => write!(f, "database pool error: {msg}"),
            Self::Query(msg) => write!(f, "database query error: {msg}"),
            Self::Migration(msg) => write!(f, "database migration error: {msg}"),
        }
    }
}

impl std::error::Error for StorageError {}

pub trait TelemetryStorage: Send + Sync + 'static {
    fn health_check(&self) -> BoxFuture<'_, Result<(), StorageError>>;
    fn insert_batch(
        &self,
        rows: Vec<CraftSessionRow>,
    ) -> BoxFuture<'_, Result<BatchInsertResult, StorageError>>;
    fn prune_older_than_days(
        &self,
        retention_days: u32,
        batch_size: i64,
    ) -> BoxFuture<'_, Result<u64, StorageError>>;
}

/// Run up to `max_batches` bounded delete batches, stopping as soon as a batch
/// deletes fewer than `batch_size` rows.
pub async fn run_batched_prune<F, Fut>(
    batch_size: i64,
    max_batches: usize,
    mut delete_batch: F,
) -> Result<u64, StorageError>
where
    F: FnMut() -> Fut,
    Fut: Future<Output = Result<u64, StorageError>>,
{
    if batch_size <= 0 || max_batches == 0 {
        return Ok(0);
    }

    let batch_size_u64 = batch_size as u64;
    let mut total_deleted = 0u64;

    for _ in 0..max_batches {
        let deleted = delete_batch().await?;
        total_deleted = total_deleted.saturating_add(deleted);
        if deleted < batch_size_u64 {
            break;
        }
    }

    Ok(total_deleted)
}

#[derive(Clone)]
pub struct PostgresStorage {
    pool: Pool,
}

impl PostgresStorage {
    pub fn from_url(database_url: &str, max_size: usize) -> Result<Self, StorageError> {
        let pg_cfg = tokio_postgres::Config::from_str(database_url)
            .map_err(|e| StorageError::Config(e.to_string()))?;
        let mgr_cfg = ManagerConfig {
            recycling_method: RecyclingMethod::Fast,
        };
        let mgr = Manager::from_config(pg_cfg, NoTls, mgr_cfg);
        let pool = Pool::builder(mgr)
            .max_size(max_size)
            .runtime(Runtime::Tokio1)
            .build()
            .map_err(|e| StorageError::Pool(e.to_string()))?;
        Ok(Self { pool })
    }

    pub async fn run_migrations(&self) -> Result<(), StorageError> {
        let mut client = self
            .pool
            .get()
            .await
            .map_err(|e| StorageError::Pool(e.to_string()))?;

        let tx = client
            .transaction()
            .await
            .map_err(|e| StorageError::Migration(e.to_string()))?;

        tx.execute(
            "SELECT pg_advisory_xact_lock($1)",
            &[&MIGRATION_ADVISORY_LOCK_KEY],
        )
        .await
        .map_err(|e| StorageError::Migration(e.to_string()))?;

        tx.batch_execute(CREATE_SCHEMA_MIGRATIONS_SQL)
            .await
            .map_err(|e| StorageError::Migration(e.to_string()))?;

        let already_applied = tx
            .query_opt(
                "SELECT 1 FROM schema_migrations WHERE version = $1",
                &[&MIGRATION_001_VERSION],
            )
            .await
            .map_err(|e| StorageError::Migration(e.to_string()))?
            .is_some();

        if !already_applied {
            tx.batch_execute(MIGRATION_001_SQL)
                .await
                .map_err(|e| StorageError::Migration(e.to_string()))?;

            tx.execute(
                "INSERT INTO schema_migrations (version, name) VALUES ($1, $2) ON CONFLICT (version) DO NOTHING",
                &[&MIGRATION_001_VERSION, &MIGRATION_001_NAME],
            )
            .await
            .map_err(|e| StorageError::Migration(e.to_string()))?;
        }

        tx.commit()
            .await
            .map_err(|e| StorageError::Migration(e.to_string()))?;

        Ok(())
    }
}

impl TelemetryStorage for PostgresStorage {
    fn health_check(&self) -> BoxFuture<'_, Result<(), StorageError>> {
        Box::pin(async move {
            let client = self
                .pool
                .get()
                .await
                .map_err(|e| StorageError::Pool(e.to_string()))?;
            client
                .query_one("SELECT 1", &[])
                .await
                .map_err(|e| StorageError::Query(e.to_string()))?;
            Ok(())
        })
    }

    fn insert_batch(
        &self,
        rows: Vec<CraftSessionRow>,
    ) -> BoxFuture<'_, Result<BatchInsertResult, StorageError>> {
        Box::pin(async move {
            let mut client = self
                .pool
                .get()
                .await
                .map_err(|e| StorageError::Pool(e.to_string()))?;

            let tx = client
                .transaction()
                .await
                .map_err(|e| StorageError::Query(e.to_string()))?;

            let stmt = tx
                .prepare_cached(INSERT_CRAFT_SESSION_SQL)
                .await
                .map_err(|e| StorageError::Query(e.to_string()))?;

            let mut accepted = 0usize;
            let mut duplicates = 0usize;

            for row in &rows {
                let params: [&(dyn ToSql + Sync); 49] = [
                    &row.session_id,
                    &row.install_id,
                    &row.session_hash,
                    &row.schema_version,
                    &row.app_version,
                    &row.platform,
                    &row.model_id,
                    &row.model_abi,
                    &row.model_sha256_prefix,
                    &row.solver_mode,
                    &row.solver_strategy,
                    &row.speed_pref,
                    &row.budget_ms,
                    &row.threads,
                    &row.cpu_isa,
                    &row.mean_step_ms,
                    &row.mean_sims_per_step,
                    &row.recipe_id,
                    &row.rlvl,
                    &row.conditions_flag,
                    &row.is_expert,
                    &row.is_collectable,
                    &row.splendorous_175,
                    &row.cosmic_steady_hand_charges,
                    &row.material_miracle_charges,
                    &row.initial_quality,
                    &row.max_progress,
                    &row.max_quality,
                    &row.max_durability,
                    &row.goal_mode,
                    &row.collectible_thresholds,
                    &row.job_id,
                    &row.crafter_level,
                    &row.craftsmanship,
                    &row.control,
                    &row.cp,
                    &row.specialist,
                    &row.available_actions_mask,
                    &row.outcome_status,
                    &row.start_step,
                    &row.final_progress,
                    &row.final_quality,
                    &row.total_steps,
                    &row.advancing_steps,
                    &row.clean_transition_count,
                    &row.user_override_count,
                    &row.step_count,
                    &row.physics_residual_fail_count,
                    &row.trace_gz,
                ];

                let affected = tx
                    .execute(&stmt, &params)
                    .await
                    .map_err(|e| StorageError::Query(e.to_string()))?;
                if affected == 0 {
                    duplicates += 1;
                } else {
                    accepted += 1;
                }
            }

            tx.commit()
                .await
                .map_err(|e| StorageError::Query(e.to_string()))?;

            Ok(BatchInsertResult {
                accepted,
                duplicates,
            })
        })
    }

    fn prune_older_than_days(
        &self,
        retention_days: u32,
        batch_size: i64,
    ) -> BoxFuture<'_, Result<u64, StorageError>> {
        Box::pin(async move {
            if retention_days == 0 || batch_size <= 0 {
                return Ok(0);
            }

            let retention_days_i32 = i32::try_from(retention_days).unwrap_or(i32::MAX);
            let client = self
                .pool
                .get()
                .await
                .map_err(|e| StorageError::Pool(e.to_string()))?;

            let stmt = client
                .prepare_cached(PRUNE_CRAFT_SESSIONS_BATCH_SQL)
                .await
                .map_err(|e| StorageError::Query(e.to_string()))?;

            let client_ref = &client;
            let stmt_ref = &stmt;

            run_batched_prune(batch_size, MAX_PRUNE_BATCHES_PER_SWEEP, || async move {
                client_ref
                    .execute(stmt_ref, &[&retention_days_i32, &batch_size])
                    .await
                    .map_err(|e| StorageError::Query(e.to_string()))
            })
            .await
        })
    }
}
