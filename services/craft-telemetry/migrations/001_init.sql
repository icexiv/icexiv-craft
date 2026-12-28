-- PostgreSQL 19 initial schema for icexiv-craft anonymous telemetry ingestion.
-- 1 craft session = 1 row in craft_sessions with gzipped JSON steps in trace_gz.

CREATE TABLE IF NOT EXISTS craft_sessions (
    session_id UUID PRIMARY KEY,
    install_id UUID NULL,
    session_hash TEXT NOT NULL,
    received_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    schema_version SMALLINT NOT NULL,
    app_version TEXT NOT NULL,
    platform TEXT NOT NULL,
    model_id TEXT NOT NULL,
    model_abi SMALLINT NOT NULL,
    model_sha256_prefix TEXT NOT NULL,
    solver_mode TEXT NOT NULL,
    solver_strategy TEXT NOT NULL,
    speed_pref REAL NOT NULL,
    budget_ms INTEGER NOT NULL,
    threads SMALLINT NOT NULL,
    cpu_isa TEXT NOT NULL,
    mean_step_ms REAL NOT NULL,
    mean_sims_per_step INTEGER NOT NULL,
    recipe_id INTEGER NULL,
    rlvl INTEGER NOT NULL,
    conditions_flag INTEGER NOT NULL,
    is_expert BOOLEAN NOT NULL,
    is_collectable BOOLEAN NOT NULL,
    splendorous_175 BOOLEAN NOT NULL,
    cosmic_steady_hand_charges SMALLINT NOT NULL,
    material_miracle_charges SMALLINT NOT NULL,
    initial_quality INTEGER NOT NULL,
    max_progress INTEGER NOT NULL,
    max_quality INTEGER NOT NULL,
    max_durability SMALLINT NOT NULL,
    goal_mode TEXT NOT NULL,
    collectible_thresholds INTEGER[] NOT NULL,
    job_id SMALLINT NOT NULL,
    crafter_level SMALLINT NOT NULL,
    craftsmanship INTEGER NOT NULL,
    control INTEGER NOT NULL,
    cp INTEGER NOT NULL,
    specialist BOOLEAN NOT NULL,
    available_actions_mask BIGINT NOT NULL,
    outcome_status TEXT NOT NULL,
    start_step SMALLINT NOT NULL,
    final_progress INTEGER NOT NULL,
    final_quality INTEGER NOT NULL,
    total_steps SMALLINT NOT NULL,
    advancing_steps SMALLINT NOT NULL,
    clean_transition_count SMALLINT NOT NULL,
    user_override_count SMALLINT NOT NULL,
    step_count SMALLINT NOT NULL,
    physics_residual_fail_count SMALLINT NOT NULL,
    trace_gz BYTEA NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_craft_sessions_received_at
    ON craft_sessions (received_at DESC);

CREATE INDEX IF NOT EXISTS idx_craft_sessions_recipe_received
    ON craft_sessions (recipe_id, received_at DESC);

CREATE INDEX IF NOT EXISTS idx_craft_sessions_install_id
    ON craft_sessions (install_id)
    WHERE install_id IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_craft_sessions_model_received
    ON craft_sessions (model_id, received_at DESC);

CREATE INDEX IF NOT EXISTS idx_craft_sessions_conditions_received
    ON craft_sessions (conditions_flag, received_at DESC);
