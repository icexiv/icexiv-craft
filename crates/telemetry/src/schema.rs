use std::collections::HashMap;

use craft_sim::{
    CraftCondition, CraftSessionOutcome, DoHJob, ExpertAction, ExpertBuffs, ExpertCombo,
    conditions_flag_for_rlvl,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::replay::{CraftLogSession, StepSnapshotEvent};

/// Schema version for `CraftTelemetryReportV1`.
pub const TELEMETRY_REPORT_SCHEMA_VERSION: u32 = 1;

/// Minimum valid steps required to report an aborted (non-terminal) craft session.
pub const MIN_TELEMETRY_STEPS: usize = 3;

/// Forbidden PII field names that must never appear anywhere in a serialized telemetry report.
pub const FORBIDDEN_PII_KEYS: &[&str] = &[
    "character_name",
    "char_name",
    "character_id",
    "player_name",
    "world",
    "server",
    "datacenter",
    "chat",
    "chat_log",
    "file_path",
    "local_path",
    "path",
    "config_dir",
    "game_dir",
    "home_dir",
    "hostname",
    "host",
    "ip",
    "ip_address",
    "screenshot",
    "image",
    "rgba",
    "username",
    "user_name",
    "session_id",
    "recipe_name",
];

/// Solver backend mode used during the crafting session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TelemetrySolverMode {
    RlPuct,
    RlShDet,
    PureRl,
    Heuristic,
}

/// Speed/winrate trade-off strategy mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TelemetrySolverStrategy {
    Auto,
    Manual,
}

/// Terminal or aborted status of a crafting session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TelemetryOutcomeStatus {
    Completed,
    Broken,
    Aborted,
}

impl From<CraftSessionOutcome> for TelemetryOutcomeStatus {
    fn from(value: CraftSessionOutcome) -> Self {
        match value {
            CraftSessionOutcome::Completed => Self::Completed,
            CraftSessionOutcome::Failed => Self::Broken,
            CraftSessionOutcome::AbortedOrUnknown => Self::Aborted,
        }
    }
}

/// Anonymized active RL model descriptor (no local file paths).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TelemetryModelInfo {
    pub model_id: String,
    pub abi_version: u32,
    pub sha256_prefix: String,
}

impl TelemetryModelInfo {
    /// Sanitize model identifier and SHA-256 prefix so no filesystem path or arbitrary
    /// host metadata can ever leak into telemetry.
    pub fn sanitized(model_id: impl AsRef<str>, abi_version: u32, sha256: impl AsRef<str>) -> Self {
        let raw_id = model_id.as_ref().trim();
        // Strip any accidental path components and restrict to safe identifier characters.
        let tail = raw_id.rsplit(['/', '\\']).next().unwrap_or("unknown");
        let clean_id: String = tail
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
            .take(64)
            .collect();
        let clean_sha: String = sha256
            .as_ref()
            .trim()
            .chars()
            .filter(|c| c.is_ascii_hexdigit())
            .take(12)
            .map(|c| c.to_ascii_lowercase())
            .collect();
        Self {
            model_id: if clean_id.is_empty() {
                "unknown".to_string()
            } else {
                clean_id
            },
            abi_version,
            sha256_prefix: clean_sha,
        }
    }
}

/// Anonymized solver configuration summary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TelemetrySolverInfo {
    pub mode: TelemetrySolverMode,
    pub strategy: TelemetrySolverStrategy,
    pub speed_pref: f32,
    pub budget_ms: u32,
}

impl TelemetrySolverInfo {
    pub fn normalized(mut self) -> Self {
        self.speed_pref = normalize_unit_f32(self.speed_pref);
        self
    }
}

/// Anonymized numeric recipe metadata (no free-text names or localized strings).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TelemetryRecipeInfo {
    pub recipe_id: Option<u32>,
    pub rlvl: u16,
    pub conditions_flag: u16,
    pub is_expert: bool,
    pub is_collectable: bool,
    pub splendorous_175: bool,
    pub cosmic_steady_hand_charges: u8,
}

/// Anonymized crafter stats metadata (FF14 ClassJob ID 8..=15 + numeric stats only).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TelemetryCrafterInfo {
    pub job_id: u8,
    pub level: u8,
    pub craftsmanship: u16,
    pub control: u16,
    pub cp: u16,
    pub specialist: bool,
}

/// Single step in a sanitized crafting trajectory.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TelemetryStep {
    pub step: u16,
    pub condition: CraftCondition,
    pub progress: u32,
    pub quality: u32,
    pub durability: u16,
    pub cp: u16,
    pub buffs_mask: u64,
    pub recommended_action: Option<ExpertAction>,
    pub inferred_actual_action: Option<ExpertAction>,
    pub top1_winrate: Option<f32>,
    /// True strictly when simulator physics prediction matches observed state transition with zero residual.
    pub physics_residual_ok: bool,
}

impl TelemetryStep {
    fn normalized(mut self) -> Self {
        self.top1_winrate = self.top1_winrate.map(normalize_unit_f32);
        self
    }
}

/// Aggregated session outcome and transition integrity counters.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TelemetryOutcome {
    pub status: TelemetryOutcomeStatus,
    pub final_progress: u32,
    pub final_quality: u32,
    pub total_steps: u16,
    pub advancing_steps: u16,
    pub clean_transition_count: u16,
}

/// Input bundle used to construct a canonical, hashed `CraftTelemetryReportV1`.
#[derive(Debug, Clone)]
pub struct TelemetryReportInput {
    pub app_version: String,
    pub platform: String,
    pub model: TelemetryModelInfo,
    pub solver: TelemetrySolverInfo,
    pub recipe: TelemetryRecipeInfo,
    pub crafter: TelemetryCrafterInfo,
    pub steps: Vec<TelemetryStep>,
    pub status: TelemetryOutcomeStatus,
    pub final_progress: u32,
    pub final_quality: u32,
    pub total_steps: u16,
    pub advancing_steps_override: Option<u16>,
}

/// Canonical, self-describing, zero-PII crafting telemetry report (`schema_version = 1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CraftTelemetryReportV1 {
    pub schema_version: u32,
    pub session_hash: String,
    pub app_version: String,
    pub platform: String,
    pub model: TelemetryModelInfo,
    pub solver: TelemetrySolverInfo,
    pub recipe: TelemetryRecipeInfo,
    pub crafter: TelemetryCrafterInfo,
    pub steps: Vec<TelemetryStep>,
    pub outcome: TelemetryOutcome,
}

/// Splitrail-style incremental batch upload payload (`schema_version = 1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CraftTelemetryBatchV1 {
    pub schema_version: u32,
    pub reports: Vec<CraftTelemetryReportV1>,
}

#[derive(Serialize)]
struct HashableReportBody<'a> {
    schema_version: u32,
    app_version: &'a str,
    platform: &'a str,
    model: &'a TelemetryModelInfo,
    solver: &'a TelemetrySolverInfo,
    recipe: &'a TelemetryRecipeInfo,
    crafter: &'a TelemetryCrafterInfo,
    steps: &'a [TelemetryStep],
    outcome: &'a TelemetryOutcome,
}

impl CraftTelemetryReportV1 {
    /// Build a sanitized `CraftTelemetryReportV1` with deterministic SHA-256 `session_hash`
    /// and automatically computed `advancing_steps` / `clean_transition_count`.
    pub fn build(input: TelemetryReportInput) -> Self {
        let model = TelemetryModelInfo::sanitized(
            &input.model.model_id,
            input.model.abi_version,
            &input.model.sha256_prefix,
        );
        let solver = input.solver.normalized();
        let steps: Vec<TelemetryStep> = input
            .steps
            .into_iter()
            .map(TelemetryStep::normalized)
            .collect();

        let computed_advancing = count_advancing_steps(&steps);
        let advancing_steps = input.advancing_steps_override.unwrap_or(computed_advancing);
        let clean_transition_count = steps
            .iter()
            .filter(|s| s.physics_residual_ok)
            .count()
            .min(u16::MAX as usize) as u16;

        let total_steps = input
            .total_steps
            .max(steps.last().map_or(0, |s| s.step))
            .max(steps.len().min(u16::MAX as usize) as u16);

        let outcome = TelemetryOutcome {
            status: input.status,
            final_progress: input.final_progress,
            final_quality: input.final_quality,
            total_steps,
            advancing_steps,
            clean_transition_count,
        };

        let app_version = sanitize_short_token(&input.app_version, 32, "0.0.0");
        let platform = sanitize_short_token(&input.platform, 32, "unknown");

        let mut report = Self {
            schema_version: TELEMETRY_REPORT_SCHEMA_VERSION,
            session_hash: String::new(),
            app_version,
            platform,
            model,
            solver,
            recipe: input.recipe,
            crafter: input.crafter,
            steps,
            outcome,
        };
        report.session_hash = report.compute_session_hash();
        report
    }

    /// Recompute the deterministic SHA-256 content hash over all sanitized fields
    /// (excluding `session_hash` itself) for idempotent server-side deduplication.
    pub fn compute_session_hash(&self) -> String {
        let body = HashableReportBody {
            schema_version: self.schema_version,
            app_version: &self.app_version,
            platform: &self.platform,
            model: &self.model,
            solver: &self.solver,
            recipe: &self.recipe,
            crafter: &self.crafter,
            steps: &self.steps,
            outcome: &self.outcome,
        };
        let bytes = serde_json::to_vec(&body).unwrap_or_default();
        let mut hasher = Sha256::new();
        hasher.update(&bytes);
        let digest = hasher.finalize();
        hex_lower(&digest)
    }

    /// Whether this craft session meets the reporting threshold:
    /// either a terminal craft (`completed` / `broken`) with at least 1 step,
    /// or any session with at least `MIN_TELEMETRY_STEPS` (3) valid steps.
    pub fn is_eligible(&self) -> bool {
        if self.steps.is_empty() {
            return false;
        }
        matches!(
            self.outcome.status,
            TelemetryOutcomeStatus::Completed | TelemetryOutcomeStatus::Broken
        ) || self.steps.len() >= MIN_TELEMETRY_STEPS
    }

    /// Build a sanitized `CraftTelemetryReportV1` directly from a local `CraftLogSession`
    /// recorded by `solver`.
    pub fn from_craft_log_session(
        session: &CraftLogSession,
        app_version: impl Into<String>,
        platform: impl Into<String>,
        model: TelemetryModelInfo,
        solver: TelemetrySolverInfo,
        is_collectable: bool,
    ) -> Self {
        let r = &session.start.recipe;
        let conditions_flag = conditions_flag_for_rlvl(r.rlvl).unwrap_or(if r.is_expert {
            0b11_1111_0011
        } else {
            0b00_0000_1111
        });

        // Map transitions by `from_step` (preferring the first advancing transition per step).
        let mut transition_by_from_step: HashMap<u16, (Option<ExpertAction>, bool)> =
            HashMap::new();
        let mut advancing_steps: u16 = 0;
        for tr in &session.transitions {
            if tr.to_step > tr.from_step {
                advancing_steps = advancing_steps.saturating_add(1);
            }
            let residual_ok = tr
                .predicted_vs_actual_residual
                .is_some_and(|res| res.total_abs_residual == 0);
            transition_by_from_step
                .entry(tr.from_step)
                .or_insert((tr.inferred_action, residual_ok));
        }

        // Deduplicate snapshots by `(step, condition)`, keeping the latest solver output for each.
        let mut dedup_snaps: Vec<&StepSnapshotEvent> = Vec::new();
        for snap in &session.snapshots {
            let key = (snap.step, snap.solver_input.state.condition);
            if let Some(last) = dedup_snaps.last_mut()
                && (last.step, last.solver_input.state.condition) == key
            {
                *last = snap;
            } else {
                dedup_snaps.push(snap);
            }
        }

        // Track which `from_step` transition has already been attributed so CarefulObservation
        // same-step condition changes only mark the actual advancing transition once.
        let mut step_last_idx: HashMap<u16, usize> = HashMap::new();
        for (idx, snap) in dedup_snaps.iter().enumerate() {
            step_last_idx.insert(snap.step, idx);
        }

        let mut steps = Vec::with_capacity(dedup_snaps.len());
        for (idx, snap) in dedup_snaps.iter().enumerate() {
            let st = &snap.solver_input.state;
            let rec_action = snap
                .solver_output
                .as_ref()
                .and_then(|o| o.recommendations.first())
                .map(|r| r.action);
            let top1_winrate = snap.solver_output.as_ref().and_then(|o| {
                o.win_prob
                    .or_else(|| o.recommendations.first().map(|r| r.max_quality_prob))
            });

            let is_last_for_step = step_last_idx.get(&snap.step).copied() == Some(idx);
            let (inferred_actual_action, physics_residual_ok) = if is_last_for_step {
                transition_by_from_step
                    .get(&snap.step)
                    .copied()
                    .unwrap_or((None, false))
            } else {
                (None, false)
            };

            steps.push(TelemetryStep {
                step: st.step,
                condition: st.condition,
                progress: st.progress,
                quality: st.quality,
                durability: st.durability,
                cp: st.cp,
                buffs_mask: encode_buffs_mask(&st.buffs, st.steady_hand_left),
                recommended_action: rec_action,
                inferred_actual_action,
                top1_winrate,
                physics_residual_ok,
            });
        }

        let (status, final_progress, final_quality, total_steps) = match &session.end {
            Some(end) => (
                TelemetryOutcomeStatus::from(end.outcome),
                end.final_progress,
                end.final_quality,
                end.total_steps,
            ),
            None => {
                let last = steps.last();
                (
                    TelemetryOutcomeStatus::Aborted,
                    last.map_or(0, |s| s.progress),
                    last.map_or(0, |s| s.quality),
                    last.map_or(0, |s| s.step),
                )
            }
        };

        Self::build(TelemetryReportInput {
            app_version: app_version.into(),
            platform: platform.into(),
            model,
            solver,
            recipe: TelemetryRecipeInfo {
                recipe_id: r.recipe_id,
                rlvl: r.rlvl,
                conditions_flag,
                is_expert: r.is_expert,
                is_collectable,
                splendorous_175: session.start.crafter_stats.splendorous_good_bonus,
                cosmic_steady_hand_charges: r.stellar_steady_hand_charges,
            },
            crafter: TelemetryCrafterInfo {
                job_id: session.start.job.class_job_id(),
                level: session.start.level,
                craftsmanship: session.start.crafter_stats.craftsmanship,
                control: session.start.crafter_stats.control,
                cp: session.start.crafter_stats.max_cp,
                specialist: session.start.crafter_stats.specialist,
            },
            steps,
            status,
            final_progress,
            final_quality,
            total_steps,
            advancing_steps_override: Some(advancing_steps),
        })
    }
}

/// Losslessly pack crafting buff counters and flags into a compact 64-bit mask.
///
/// Bit layout (LSB -> MSB):
/// - `0..=3`   (4b): `inner_quiet` (0..=10)
/// - `4..=7`   (4b): `waste_not` (0..=10)
/// - `8..=11`  (4b): `innovation` (0..=6)
/// - `12..=15` (4b): `veneration` (0..=6)
/// - `16..=18` (3b): `great_strides` (0..=5)
/// - `19..=22` (4b): `muscle_memory` (0..=7)
/// - `23..=26` (4b): `manipulation` (0..=10)
/// - `27..=28` (2b): `combo` (`0=None`, `1=BasicTouch`, `2=StandardTouch`)
/// - `29`      (1b): `expedience`
/// - `30`      (1b): `trained_perfection_available`
/// - `31`      (1b): `trained_perfection_active`
/// - `32`      (1b): `heart_and_soul_available`
/// - `33`      (1b): `heart_and_soul_active`
/// - `34`      (1b): `quick_innovation_available`
/// - `35..=37` (3b): `careful_observation_charges` (0..=3)
/// - `38..=40` (3b): `steady_hand_left` (0..=5)
pub const fn encode_buffs_mask(buffs: &ExpertBuffs, steady_hand_left: u8) -> u64 {
    let combo_bits: u64 = match buffs.combo {
        ExpertCombo::None => 0,
        ExpertCombo::BasicTouch => 1,
        ExpertCombo::StandardTouch => 2,
    };
    let mut mask = 0u64;
    mask |= buffs.inner_quiet as u64 & 0xF;
    mask |= (buffs.waste_not as u64 & 0xF) << 4;
    mask |= (buffs.innovation as u64 & 0xF) << 8;
    mask |= (buffs.veneration as u64 & 0xF) << 12;
    mask |= (buffs.great_strides as u64 & 0x7) << 16;
    mask |= (buffs.muscle_memory as u64 & 0xF) << 19;
    mask |= (buffs.manipulation as u64 & 0xF) << 23;
    mask |= (combo_bits & 0x3) << 27;
    if buffs.expedience {
        mask |= 1u64 << 29;
    }
    if buffs.trained_perfection_available {
        mask |= 1u64 << 30;
    }
    if buffs.trained_perfection_active {
        mask |= 1u64 << 31;
    }
    if buffs.heart_and_soul_available {
        mask |= 1u64 << 32;
    }
    if buffs.heart_and_soul_active {
        mask |= 1u64 << 33;
    }
    if buffs.quick_innovation_available {
        mask |= 1u64 << 34;
    }
    mask |= (buffs.careful_observation_charges as u64 & 0x7) << 35;
    mask |= (steady_hand_left as u64 & 0x7) << 38;
    mask |= (buffs.final_appraisal as u64 & 0x7) << 41;
    mask
}

/// Unpack a `buffs_mask` created by [`encode_buffs_mask`] back into `(ExpertBuffs, steady_hand_left)`.
pub const fn decode_buffs_mask(mask: u64) -> (ExpertBuffs, u8) {
    let combo = match (mask >> 27) & 0x3 {
        1 => ExpertCombo::BasicTouch,
        2 => ExpertCombo::StandardTouch,
        _ => ExpertCombo::None,
    };
    let buffs = ExpertBuffs {
        inner_quiet: (mask & 0xF) as u8,
        waste_not: ((mask >> 4) & 0xF) as u8,
        innovation: ((mask >> 8) & 0xF) as u8,
        veneration: ((mask >> 12) & 0xF) as u8,
        great_strides: ((mask >> 16) & 0x7) as u8,
        muscle_memory: ((mask >> 19) & 0xF) as u8,
        manipulation: ((mask >> 23) & 0xF) as u8,
        final_appraisal: ((mask >> 41) & 0x7) as u8,
        combo,
        expedience: ((mask >> 29) & 1) != 0,
        trained_perfection_available: ((mask >> 30) & 1) != 0,
        trained_perfection_active: ((mask >> 31) & 1) != 0,
        heart_and_soul_available: ((mask >> 32) & 1) != 0,
        heart_and_soul_active: ((mask >> 33) & 1) != 0,
        quick_innovation_available: ((mask >> 34) & 1) != 0,
        careful_observation_charges: ((mask >> 35) & 0x7) as u8,
    };
    let steady_hand_left = ((mask >> 38) & 0x7) as u8;
    (buffs, steady_hand_left)
}

/// Return a coarse, zero-PII `<os>-<arch>` platform identifier (e.g. `linux-x86_64`).
pub fn current_platform_slug() -> String {
    format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH)
}

/// Pure function generating a real, pretty-printed `CraftTelemetryReportV1` JSON sample
/// for the Settings page preview, proving zero PII is ever included.
pub fn sample_report_preview_json(
    app_version: &str,
    model: TelemetryModelInfo,
    crafter: TelemetryCrafterInfo,
    solver: TelemetrySolverInfo,
) -> String {
    let mut buffs_s1 = ExpertBuffs {
        trained_perfection_available: true,
        heart_and_soul_available: crafter.specialist,
        quick_innovation_available: crafter.specialist,
        careful_observation_charges: if crafter.specialist { 3 } else { 0 },
        ..ExpertBuffs::default()
    };
    let mask_s1 = encode_buffs_mask(&buffs_s1, 0);

    buffs_s1.muscle_memory = 5;
    let mask_s2 = encode_buffs_mask(&buffs_s1, 0);

    buffs_s1.muscle_memory = 4;
    buffs_s1.veneration = 4;
    let mask_s3 = encode_buffs_mask(&buffs_s1, 0);

    let report = CraftTelemetryReportV1::build(TelemetryReportInput {
        app_version: app_version.to_string(),
        platform: current_platform_slug(),
        model,
        solver,
        recipe: TelemetryRecipeInfo {
            recipe_id: Some(36401),
            rlvl: 776,
            conditions_flag: conditions_flag_for_rlvl(776).unwrap_or(0b11_1111_0011),
            is_expert: true,
            is_collectable: true,
            splendorous_175: false,
            cosmic_steady_hand_charges: 0,
        },
        crafter,
        steps: vec![
            TelemetryStep {
                step: 1,
                condition: CraftCondition::Normal,
                progress: 0,
                quality: 0,
                durability: 60,
                cp: 764,
                buffs_mask: mask_s1,
                recommended_action: Some(ExpertAction::MuscleMemory),
                inferred_actual_action: Some(ExpertAction::MuscleMemory),
                top1_winrate: Some(0.892),
                physics_residual_ok: true,
            },
            TelemetryStep {
                step: 2,
                condition: CraftCondition::Malleable,
                progress: 2700,
                quality: 0,
                durability: 50,
                cp: 758,
                buffs_mask: mask_s2,
                recommended_action: Some(ExpertAction::Veneration),
                inferred_actual_action: Some(ExpertAction::Veneration),
                top1_winrate: Some(0.914),
                physics_residual_ok: true,
            },
            TelemetryStep {
                step: 3,
                condition: CraftCondition::Sturdy,
                progress: 5850,
                quality: 0,
                durability: 45,
                cp: 740,
                buffs_mask: mask_s3,
                recommended_action: Some(ExpertAction::RapidSynthesis),
                inferred_actual_action: Some(ExpertAction::RapidSynthesis),
                top1_winrate: Some(0.941),
                physics_residual_ok: true,
            },
        ],
        status: TelemetryOutcomeStatus::Completed,
        final_progress: 11250,
        final_quality: 31520,
        total_steps: 24,
        advancing_steps_override: Some(23),
    });

    serde_json::to_string_pretty(&report).unwrap_or_else(|_| "{}".to_string())
}

/// Zero-arg convenience preview using representative default model/crafter parameters.
pub fn sample_default_report_preview_json() -> String {
    sample_report_preview_json(
        env!("CARGO_PKG_VERSION"),
        TelemetryModelInfo::sanitized("craft-rl-v1", 5, "c9c7585772ba"),
        TelemetryCrafterInfo {
            job_id: DoHJob::Wvr.class_job_id(),
            level: 100,
            craftsmanship: 5634,
            control: 5629,
            cp: 764,
            specialist: true,
        },
        TelemetrySolverInfo {
            mode: TelemetrySolverMode::RlPuct,
            strategy: TelemetrySolverStrategy::Auto,
            speed_pref: 0.48,
            budget_ms: 50,
        },
    )
}

/// Inspect a serialized JSON payload and verify that it contains no forbidden PII field names
/// or filesystem path leaks. Returns `Ok(())` when clean, or `Err(violations)` otherwise.
pub fn validate_zero_pii_json(json_str: &str) -> Result<(), Vec<String>> {
    let val: serde_json::Value =
        serde_json::from_str(json_str).map_err(|e| vec![format!("invalid json: {e}")])?;
    let mut violations = Vec::new();
    walk_json_for_pii(&val, "$", &mut violations);
    if violations.is_empty() {
        Ok(())
    } else {
        Err(violations)
    }
}

fn walk_json_for_pii(val: &serde_json::Value, path: &str, violations: &mut Vec<String>) {
    match val {
        serde_json::Value::Object(map) => {
            for (k, v) in map {
                let lower = k.to_ascii_lowercase();
                if FORBIDDEN_PII_KEYS.contains(&lower.as_str()) {
                    violations.push(format!("forbidden key at {path}.{k}"));
                }
                let child = format!("{path}.{k}");
                walk_json_for_pii(v, &child, violations);
            }
        }
        serde_json::Value::Array(arr) => {
            for (idx, item) in arr.iter().enumerate() {
                let child = format!("{path}[{idx}]");
                walk_json_for_pii(item, &child, violations);
            }
        }
        serde_json::Value::String(s)
            if s.contains("/home/")
                || s.contains("/Users/")
                || s.contains("C:\\")
                || s.contains("FFXIV_CHR") =>
        {
            violations.push(format!("path/character leak in value at {path}: {s}"));
        }
        _ => {}
    }
}

fn count_advancing_steps(steps: &[TelemetryStep]) -> u16 {
    let mut count = 0u16;
    let mut prev_step: Option<u16> = None;
    for s in steps {
        if let Some(p) = prev_step {
            if s.step > p {
                count = count.saturating_add(1);
            }
        } else if s.inferred_actual_action.is_some() {
            count = count.saturating_add(1);
        }
        prev_step = Some(s.step);
    }
    count
}

fn normalize_unit_f32(v: f32) -> f32 {
    if !v.is_finite() {
        return 0.0;
    }
    let clamped = v.clamp(0.0, 1.0);
    let rounded = (clamped * 10_000.0).round() / 10_000.0;
    if rounded == 0.0 { 0.0 } else { rounded }
}

fn sanitize_short_token(raw: &str, max_len: usize, fallback: &str) -> String {
    let clean: String = raw
        .trim()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | '+'))
        .take(max_len)
        .collect();
    if clean.is_empty() {
        fallback.to_string()
    } else {
        clean
    }
}

fn hex_lower(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}
