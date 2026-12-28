#[cfg(feature = "client")]
use std::collections::HashMap;
use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use craft_sim::{
    CraftCondition, CraftSessionOutcome, DoHJob, ExpertAction, ExpertBuffs, ExpertCombo,
    ExpertState, conditions_flag_for_rlvl,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

#[cfg(feature = "client")]
use crate::replay::{CraftLogSession, StepSnapshotEvent};

/// Schema version for `CraftTelemetryReportV1` / `CraftTelemetryBatchV1`.
pub const TELEMETRY_REPORT_SCHEMA_VERSION: u32 = 1;

/// Minimum advancing steps required to upload a crafting session.
pub const MIN_TELEMETRY_STEPS: usize = 3;

/// Deterministic sample UUID v4 shown in the Settings preview when the user has not
/// yet enabled telemetry (and therefore has no generated `install_id` yet).
pub const SAMPLE_PREVIEW_INSTALL_ID: &str = "550e8400-e29b-41d4-a716-446655440000";

/// Forbidden PII field names that must never appear anywhere in a serialized telemetry report.
///
/// Note: `session_id` and `install_id` are explicitly permitted ONLY when their values are
/// strict RFC 4122 UUID v4 strings (enforced by [`validate_zero_pii_json`]).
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
    "recipe_name",
];

static UUID_SEQ: AtomicU64 = AtomicU64::new(1);

/// Generate a pure random RFC 4122 UUID v4 string (`xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx`).
///
/// Draws fresh OS CSPRNG entropy via Rust's `RandomState` (and `/dev/urandom` when available)
/// mixed through SHA-256 with a monotonic counter. Never reads hardware IDs, MAC addresses,
/// serial numbers, hostnames, or usernames, and never embeds raw timestamps.
pub fn generate_uuid_v4() -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"icexiv-craft-uuid-v4");

    // 4 independent OS-seeded RandomState hashers (backed by OS CSPRNG in Rust std).
    for i in 0u64..4 {
        let rs = RandomState::new();
        let mut h = rs.build_hasher();
        h.write_u64(i.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        hasher.update(h.finish().to_le_bytes());
    }

    // Opportunistically mix 32 bytes from /dev/urandom on Unix platforms.
    #[cfg(unix)]
    if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
        use std::io::Read as _;
        let mut buf = [0u8; 32];
        if f.read_exact(&mut buf).is_ok() {
            hasher.update(buf);
        }
    }

    // Mix monotonic sequence and high-resolution clock into SHA-256 preimage only
    // (never exposed in raw output) to guarantee intra-process uniqueness.
    let seq = UUID_SEQ.fetch_add(1, Ordering::Relaxed);
    hasher.update(seq.to_le_bytes());
    let now_ns = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    hasher.update(now_ns.to_le_bytes());
    let inst_debug = Instant::now();
    hasher.update(format!("{inst_debug:?}").as_bytes());

    let digest = hasher.finalize();
    let mut bytes = [0u8; 16];
    bytes.copy_from_slice(&digest[..16]);

    // Set RFC 4122 version 4 (0100) and variant 1 (10xx).
    bytes[6] = (bytes[6] & 0x0F) | 0x40;
    bytes[8] = (bytes[8] & 0x3F) | 0x80;

    format!(
        "{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        bytes[0],
        bytes[1],
        bytes[2],
        bytes[3],
        bytes[4],
        bytes[5],
        bytes[6],
        bytes[7],
        bytes[8],
        bytes[9],
        bytes[10],
        bytes[11],
        bytes[12],
        bytes[13],
        bytes[14],
        bytes[15],
    )
}

/// Validate that `s` is a canonical lowercase RFC 4122 UUID v4 string
/// (`xxxxxxxx-xxxx-4xxx-[89ab]xxx-xxxxxxxxxxxx`).
pub fn is_valid_uuid_v4(s: &str) -> bool {
    let b = s.as_bytes();
    if b.len() != 36 {
        return false;
    }
    for (idx, &ch) in b.iter().enumerate() {
        match idx {
            8 | 13 | 18 | 23 => {
                if ch != b'-' {
                    return false;
                }
            }
            14 => {
                if ch != b'4' {
                    return false;
                }
            }
            19 => {
                if !matches!(ch, b'8' | b'9' | b'a' | b'b') {
                    return false;
                }
            }
            _ => {
                if !matches!(ch, b'0'..=b'9' | b'a'..=b'f') {
                    return false;
                }
            }
        }
    }
    true
}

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

/// Recipe utility goal mode used by the solver for this session.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TelemetryGoalMode {
    #[default]
    StandardHq,
    MultiTier,
    TopTier,
    HardThreshold,
    PureCompletion,
}

impl TelemetryGoalMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::StandardHq => "standard_hq",
            Self::MultiTier => "multi_tier",
            Self::TopTier => "top_tier",
            Self::HardThreshold => "hard_threshold",
            Self::PureCompletion => "pure_completion",
        }
    }

    pub fn from_db_str(s: &str) -> Self {
        match s {
            "multi_tier" => Self::MultiTier,
            "top_tier" => Self::TopTier,
            "hard_threshold" => Self::HardThreshold,
            "pure_completion" => Self::PureCompletion,
            _ => Self::StandardHq,
        }
    }
}

/// Runtime-detected CPU SIMD ISA used by the neural/MCTS solver.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TelemetryCpuIsa {
    Avx512,
    Avx2,
    Sse2,
    Neon,
    #[default]
    Scalar,
}

impl TelemetryCpuIsa {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Avx512 => "avx512",
            Self::Avx2 => "avx2",
            Self::Sse2 => "sse2",
            Self::Neon => "neon",
            Self::Scalar => "scalar",
        }
    }

    pub fn from_db_str(s: &str) -> Self {
        match s {
            "avx512" => Self::Avx512,
            "avx2" => Self::Avx2,
            "sse2" => Self::Sse2,
            "neon" => Self::Neon,
            _ => Self::Scalar,
        }
    }
}

/// Confidence level of an inferred crafting action in telemetry steps.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TelemetryActionConf {
    Exact,
    Guessed,
    #[default]
    Unresolved,
}

/// Terminal or interrupted status of a crafting session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TelemetryOutcomeStatus {
    Completed,
    Broken,
    Aborted,
    OcrLost,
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

/// Anonymized solver configuration & performance summary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TelemetrySolverInfo {
    pub mode: TelemetrySolverMode,
    pub strategy: TelemetrySolverStrategy,
    pub speed_pref: f32,
    pub budget_ms: u32,
    #[serde(default)]
    pub threads: u8,
    #[serde(default)]
    pub cpu_isa: TelemetryCpuIsa,
    #[serde(default)]
    pub mean_step_ms: f32,
    #[serde(default)]
    pub mean_sims_per_step: u32,
}

impl TelemetrySolverInfo {
    pub fn normalized(mut self) -> Self {
        self.speed_pref = normalize_unit_f32(self.speed_pref);
        self.mean_step_ms = normalize_nonneg_f32_2dp(self.mean_step_ms);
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
    #[serde(default)]
    pub initial_quality: u32,
    #[serde(default)]
    pub max_progress: u32,
    #[serde(default)]
    pub max_quality: u32,
    #[serde(default)]
    pub max_durability: u16,
    #[serde(default)]
    pub goal_mode: TelemetryGoalMode,
    #[serde(default)]
    pub collectible_thresholds: [u32; 3],
    #[serde(default)]
    pub material_miracle_charges: u8,
}

/// Anonymized crafter stats metadata (FF14 ClassJob ID 8..=15 + numeric stats + action availability mask).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TelemetryCrafterInfo {
    pub job_id: u8,
    pub level: u8,
    pub craftsmanship: u16,
    pub control: u16,
    pub cp: u16,
    pub specialist: bool,
    /// Bitmask of actions available on the player's hotbar / allowed by solver
    /// (bit index = `ExpertAction::bit_index()` in `0..38`; `0` when hotbar is unmapped).
    #[serde(default)]
    pub available_actions_mask: u64,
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
    #[serde(default)]
    pub action_conf: TelemetryActionConf,
    #[serde(default)]
    pub action_succeeded: Option<bool>,
    #[serde(default)]
    pub is_terminal: bool,
    pub top1_winrate: Option<f32>,
    /// Solver root expected utility `U ∈ [0.0, 1.0]`.
    #[serde(default)]
    pub root_u: Option<f32>,
    /// Solver root expected remaining advancing steps.
    #[serde(default)]
    pub root_est_steps: Option<f32>,
    /// True strictly when simulator physics prediction matches observed state transition with zero residual.
    pub physics_residual_ok: bool,
}

impl TelemetryStep {
    fn normalized(mut self) -> Self {
        self.top1_winrate = self.top1_winrate.map(normalize_unit_f32);
        self.root_u = self.root_u.map(normalize_unit_f32);
        self.root_est_steps = self.root_est_steps.map(normalize_nonneg_f32_2dp);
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
    /// First observed in-game step (`1` = full craft observed from start; `> 1` = mid-craft join).
    #[serde(default)]
    pub start_step: u16,
    /// Number of non-terminal steps where `inferred_actual_action != recommended_action` (both `Some`).
    #[serde(default)]
    pub user_override_count: u16,
}

/// Input bundle used to construct a canonical, hashed `CraftTelemetryReportV1`.
#[derive(Debug, Clone)]
pub struct TelemetryReportInput {
    /// Per-craft pure random UUID v4 (primary server-side deduplication key).
    /// When `None` or not a valid UUID v4, a fresh UUID v4 is generated automatically.
    pub session_id: Option<String>,
    /// Anonymous per-installation pure random UUID v4 (sanitized; non-UUID values are dropped).
    pub install_id: Option<String>,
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
    /// Per-craft pure random UUID v4 (primary deduplication key).
    pub session_id: String,
    /// Optional anonymous per-installation pure random UUID v4.
    #[serde(default)]
    pub install_id: Option<String>,
    /// Secondary deterministic SHA-256 content checksum over sanitized craft payload.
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
    #[serde(default)]
    pub install_id: Option<String>,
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
    /// Build a sanitized `CraftTelemetryReportV1` with per-craft UUID v4 `session_id`,
    /// deterministic SHA-256 content checksum `session_hash`, and automatically computed
    /// `advancing_steps`, `clean_transition_count`, `start_step`, and `user_override_count`.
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
            .filter(|s| !s.is_terminal && s.physics_residual_ok)
            .count()
            .min(u16::MAX as usize) as u16;
        let start_step = steps.first().map_or(1, |s| s.step.max(1));
        let user_override_count = steps
            .iter()
            .filter(|s| {
                !s.is_terminal
                    && matches!(
                        (s.recommended_action, s.inferred_actual_action),
                        (Some(rec), Some(act)) if rec != act
                    )
            })
            .count()
            .min(u16::MAX as usize) as u16;

        let total_steps = input
            .total_steps
            .max(steps.last().map_or(0, |s| s.step))
            .max(
                steps
                    .iter()
                    .filter(|s| !s.is_terminal)
                    .count()
                    .min(u16::MAX as usize) as u16,
            );

        let outcome = TelemetryOutcome {
            status: input.status,
            final_progress: input.final_progress,
            final_quality: input.final_quality,
            total_steps,
            advancing_steps,
            clean_transition_count,
            start_step,
            user_override_count,
        };

        let app_version = sanitize_short_token(&input.app_version, 32, "0.0.0");
        let platform = sanitize_short_token(&input.platform, 32, "unknown");
        let session_id = input
            .session_id
            .filter(|id| is_valid_uuid_v4(id))
            .unwrap_or_else(generate_uuid_v4);
        let install_id = input.install_id.filter(|id| is_valid_uuid_v4(id));

        let mut report = Self {
            schema_version: TELEMETRY_REPORT_SCHEMA_VERSION,
            session_id,
            install_id,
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

    /// Recompute the deterministic SHA-256 content checksum over all sanitized craft fields
    /// (excluding `session_id`, `install_id`, and `session_hash` itself).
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
    /// requires at least `MIN_TELEMETRY_STEPS` (3) advancing observed steps across
    /// `completed`, `broken`, `aborted`, or `ocr_lost` sessions (preventing opener selection
    /// bias while excluding short mid-craft joins with < 3 observed steps).
    pub fn is_eligible(&self) -> bool {
        !self.steps.is_empty() && usize::from(self.outcome.advancing_steps) >= MIN_TELEMETRY_STEPS
    }

    /// Build a sanitized `CraftTelemetryReportV1` directly from a local `CraftLogSession`
    /// recorded by `solver`.
    #[cfg(feature = "client")]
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
        let mut transition_by_from_step: HashMap<u16, (Option<ExpertAction>, Option<bool>, bool)> =
            HashMap::new();
        let mut advancing_steps: u16 = 0;
        for tr in &session.transitions {
            if tr.to_step > tr.from_step {
                advancing_steps = advancing_steps.saturating_add(1);
            }
            let residual_ok = tr
                .predicted_vs_actual_residual
                .is_some_and(|res| res.total_abs_residual == 0);
            let succeeded = tr.inferred_action.map(|_| true);
            transition_by_from_step.entry(tr.from_step).or_insert((
                tr.inferred_action,
                succeeded,
                residual_ok,
            ));
        }

        // Deduplicate snapshots by `(step, condition)`, keeping the latest solver output for each.
        let mut dedup_snaps: Vec<&StepSnapshotEvent> = Vec::new();
        for snap in &session.snapshots {
            let key = (snap.step, snap.solver_input.state.condition);
            if let Some(last) = dedup_snaps
                .last_mut()
                .filter(|last| (last.step, last.solver_input.state.condition) == key)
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

        let initial_quality = dedup_snaps
            .first()
            .filter(|s| s.solver_input.state.step == 1)
            .map_or(0, |s| s.solver_input.state.quality);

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
            let root_u = snap.solver_output.as_ref().and_then(|o| o.win_prob);

            let is_last_for_step = step_last_idx.get(&snap.step).copied() == Some(idx);
            let (inferred_actual_action, action_succeeded, physics_residual_ok) =
                if is_last_for_step {
                    transition_by_from_step
                        .get(&snap.step)
                        .copied()
                        .unwrap_or((None, None, false))
                } else {
                    (None, None, false)
                };
            let action_conf = if inferred_actual_action.is_some() {
                if physics_residual_ok {
                    TelemetryActionConf::Exact
                } else {
                    TelemetryActionConf::Guessed
                }
            } else {
                TelemetryActionConf::Unresolved
            };

            steps.push(TelemetryStep {
                step: st.step,
                condition: st.condition,
                progress: st.progress,
                quality: st.quality,
                durability: st.durability,
                cp: st.cp,
                buffs_mask: encode_state_buffs_mask(st),
                recommended_action: rec_action,
                inferred_actual_action,
                action_conf,
                action_succeeded,
                is_terminal: false,
                top1_winrate,
                root_u,
                root_est_steps: None,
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

        let goal_mode = if r.max_quality == 0 {
            TelemetryGoalMode::PureCompletion
        } else if is_collectable {
            TelemetryGoalMode::MultiTier
        } else if r.is_expert || r.target_quality.is_some() {
            TelemetryGoalMode::HardThreshold
        } else {
            TelemetryGoalMode::StandardHq
        };
        let tq = r.target_quality.unwrap_or(r.max_quality);
        let collectible_thresholds = if r.max_quality == 0 {
            [0, 0, 0]
        } else {
            [tq, tq, tq]
        };

        Self::build(TelemetryReportInput {
            session_id: None,
            install_id: None,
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
                initial_quality,
                max_progress: r.max_progress,
                max_quality: r.max_quality,
                max_durability: r.max_durability,
                goal_mode,
                collectible_thresholds,
                material_miracle_charges: 0,
            },
            crafter: TelemetryCrafterInfo {
                job_id: session.start.job.class_job_id(),
                level: session.start.level,
                craftsmanship: session.start.crafter_stats.craftsmanship,
                control: session.start.crafter_stats.control,
                cp: session.start.crafter_stats.max_cp,
                specialist: session.start.crafter_stats.specialist,
                available_actions_mask: 0,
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

/// Extra per-step state counters packed alongside [`ExpertBuffs`] into the 64-bit `buffs_mask`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TelemetryBuffsExtras {
    /// Remaining Cosmic `StellarSteadyHand` turns (`0..=5`, stored in bits `38..=40`).
    pub steady_hand_left: u8,
    /// Remaining Cosmic `MaterialMiracle` duration (`0..=15` in bits `44..=47`, saturating at `15`;
    /// exact seconds `16..=45` also preserved losslessly in bits `58..=63`).
    pub material_miracle_left: u8,
    /// Remaining Cosmic `MaterialMiracle` charges (`0..=7`, stored in bits `48..=50`).
    pub material_miracle_charges: u8,
    /// Remaining Cosmic `StellarSteadyHand` charges (`0..=7`, stored in bits `51..=53`).
    pub steady_hand_charges: u8,
    /// Consecutive `Sturdy` orb streak (`0..=15`, stored in bits `54..=57`).
    pub sturdy_streak: u8,
}

const fn clamp_u8(v: u8, max: u8) -> u8 {
    if v > max { max } else { v }
}

/// Losslessly pack all crafting buffs and auxiliary state counters into a compact 64-bit mask.
///
/// Complete bit layout (`0..=63`, LSB -> MSB):
/// - `0..=3`   (4b): `inner_quiet` (`0..=10`)
/// - `4..=7`   (4b): `waste_not` (`0..=10`)
/// - `8..=11`  (4b): `innovation` (`0..=6`)
/// - `12..=15` (4b): `veneration` (`0..=6`)
/// - `16..=18` (3b): `great_strides` (`0..=5`)
/// - `19..=22` (4b): `muscle_memory` (`0..=7`)
/// - `23..=26` (4b): `manipulation` (`0..=10`)
/// - `27..=28` (2b): `combo` (`0=None`, `1=BasicTouch`, `2=StandardTouch`)
/// - `29`      (1b): `expedience` (`0/1`)
/// - `30`      (1b): `trained_perfection_available` (`0/1`)
/// - `31`      (1b): `trained_perfection_active` (`0/1`)
/// - `32`      (1b): `heart_and_soul_available` (`0/1`)
/// - `33`      (1b): `heart_and_soul_active` (`0/1`)
/// - `34`      (1b): `quick_innovation_available` (`0/1`)
/// - `35..=37` (3b): `careful_observation_charges` (`0..=3`)
/// - `38..=40` (3b): `steady_hand_left` (`0..=5`)
/// - `41..=43` (3b): `final_appraisal` (`0..=5`, fits `0..=7`)
/// - `44..=47` (4b): `material_miracle_left` (`0..=15`; saturates at `15` when `> 15` so 4-bit readers never wrap to `0`)
/// - `48..=50` (3b): `material_miracle_charges` (`0..=7`; FF14 7.55 uses `0..=4`)
/// - `51..=53` (3b): `steady_hand_charges` (`0..=7`; FF14 7.55 uses `0..=4`)
/// - `54..=57` (4b): `sturdy_streak` (`0..=15`)
/// - `58..=63` (6b): `material_miracle_left_ext` (`0` when `material_miracle_left <= 15`; exact seconds `16..=63` when `> 15` for lossless FF14 45s countdown encoding)
pub const fn encode_buffs_mask_full(buffs: &ExpertBuffs, extras: TelemetryBuffsExtras) -> u64 {
    let combo_bits: u64 = match buffs.combo {
        ExpertCombo::None => 0,
        ExpertCombo::BasicTouch => 1,
        ExpertCombo::StandardTouch => 2,
    };
    let mm_left = clamp_u8(extras.material_miracle_left, 63);
    let mm_lo = clamp_u8(mm_left, 15);
    let mm_ext = if mm_left > 15 { mm_left } else { 0 };

    let mut mask = 0u64;
    mask |= clamp_u8(buffs.inner_quiet, 15) as u64;
    mask |= (clamp_u8(buffs.waste_not, 15) as u64) << 4;
    mask |= (clamp_u8(buffs.innovation, 15) as u64) << 8;
    mask |= (clamp_u8(buffs.veneration, 15) as u64) << 12;
    mask |= (clamp_u8(buffs.great_strides, 7) as u64) << 16;
    mask |= (clamp_u8(buffs.muscle_memory, 15) as u64) << 19;
    mask |= (clamp_u8(buffs.manipulation, 15) as u64) << 23;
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
    mask |= (clamp_u8(buffs.careful_observation_charges, 7) as u64) << 35;
    mask |= (clamp_u8(extras.steady_hand_left, 7) as u64) << 38;
    mask |= (clamp_u8(buffs.final_appraisal, 7) as u64) << 41;
    mask |= (mm_lo as u64 & 0xF) << 44;
    mask |= (clamp_u8(extras.material_miracle_charges, 7) as u64) << 48;
    mask |= (clamp_u8(extras.steady_hand_charges, 7) as u64) << 51;
    mask |= (clamp_u8(extras.sturdy_streak, 15) as u64) << 54;
    mask |= (mm_ext as u64 & 0x3F) << 58;
    mask
}

/// Convenience helper packing all buff & auxiliary counters directly from an [`ExpertState`].
pub const fn encode_state_buffs_mask(state: &ExpertState) -> u64 {
    encode_buffs_mask_full(
        &state.buffs,
        TelemetryBuffsExtras {
            steady_hand_left: state.steady_hand_left,
            material_miracle_left: state.material_miracle_left,
            material_miracle_charges: state.material_miracle_charges,
            steady_hand_charges: state.steady_hand_charges,
            sturdy_streak: state.sturdy_streak,
        },
    )
}

/// Backwards-compatible helper encoding `ExpertBuffs` + `steady_hand_left` (zeroing bits `44..=63`).
pub const fn encode_buffs_mask(buffs: &ExpertBuffs, steady_hand_left: u8) -> u64 {
    encode_buffs_mask_full(
        buffs,
        TelemetryBuffsExtras {
            steady_hand_left,
            material_miracle_left: 0,
            material_miracle_charges: 0,
            steady_hand_charges: 0,
            sturdy_streak: 0,
        },
    )
}

/// Unpack a 64-bit `buffs_mask` created by [`encode_buffs_mask_full`] or [`encode_state_buffs_mask`]
/// back into `(ExpertBuffs, TelemetryBuffsExtras)`.
pub const fn decode_buffs_mask_full(mask: u64) -> (ExpertBuffs, TelemetryBuffsExtras) {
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
    let mm_lo = ((mask >> 44) & 0xF) as u8;
    let mm_ext = ((mask >> 58) & 0x3F) as u8;
    let material_miracle_left = if mm_ext > 0 { mm_ext } else { mm_lo };
    let extras = TelemetryBuffsExtras {
        steady_hand_left: ((mask >> 38) & 0x7) as u8,
        material_miracle_left,
        material_miracle_charges: ((mask >> 48) & 0x7) as u8,
        steady_hand_charges: ((mask >> 51) & 0x7) as u8,
        sturdy_streak: ((mask >> 54) & 0xF) as u8,
    };
    (buffs, extras)
}

/// Unpack a `buffs_mask` created by [`encode_buffs_mask`] back into `(ExpertBuffs, steady_hand_left)`.
pub const fn decode_buffs_mask(mask: u64) -> (ExpertBuffs, u8) {
    let (buffs, extras) = decode_buffs_mask_full(mask);
    (buffs, extras.steady_hand_left)
}

/// Return a coarse, zero-PII `<os>-<arch>` platform identifier (e.g. `linux-x86_64`).
pub fn current_platform_slug() -> String {
    format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH)
}

/// Pure function generating a real, pretty-printed `CraftTelemetryReportV1` JSON sample
/// for the Settings page preview, proving zero PII is ever included and transparently
/// displaying the anonymous `install_id` and per-craft `session_id` UUID v4 fields.
pub fn sample_report_preview_json(
    app_version: &str,
    install_id: Option<&str>,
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
    let mask_s1 = encode_buffs_mask_full(&buffs_s1, TelemetryBuffsExtras::default());

    buffs_s1.muscle_memory = 5;
    let mask_s2 = encode_buffs_mask_full(&buffs_s1, TelemetryBuffsExtras::default());

    buffs_s1.muscle_memory = 4;
    buffs_s1.veneration = 4;
    let mask_s3 = encode_buffs_mask_full(
        &buffs_s1,
        TelemetryBuffsExtras {
            sturdy_streak: 1,
            ..TelemetryBuffsExtras::default()
        },
    );

    let effective_install_id = install_id
        .filter(|id| is_valid_uuid_v4(id))
        .unwrap_or(SAMPLE_PREVIEW_INSTALL_ID)
        .to_string();

    let report = CraftTelemetryReportV1::build(TelemetryReportInput {
        session_id: Some("9f8c2a1b-4d7e-4c9a-9b3f-123456789abc".to_string()),
        install_id: Some(effective_install_id),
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
            initial_quality: 0,
            max_progress: 11250,
            max_quality: 31520,
            max_durability: 60,
            goal_mode: TelemetryGoalMode::HardThreshold,
            collectible_thresholds: [31500, 31500, 31500],
            material_miracle_charges: 0,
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
                action_conf: TelemetryActionConf::Exact,
                action_succeeded: Some(true),
                is_terminal: false,
                top1_winrate: Some(0.892),
                root_u: Some(0.892),
                root_est_steps: Some(23.4),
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
                action_conf: TelemetryActionConf::Exact,
                action_succeeded: Some(true),
                is_terminal: false,
                top1_winrate: Some(0.914),
                root_u: Some(0.914),
                root_est_steps: Some(21.8),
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
                action_conf: TelemetryActionConf::Exact,
                action_succeeded: Some(true),
                is_terminal: false,
                top1_winrate: Some(0.941),
                root_u: Some(0.941),
                root_est_steps: Some(19.5),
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
        Some(SAMPLE_PREVIEW_INSTALL_ID),
        TelemetryModelInfo::sanitized("craft-rl-v1", 5, "c9c7585772ba"),
        TelemetryCrafterInfo {
            job_id: DoHJob::Wvr.class_job_id(),
            level: 100,
            craftsmanship: 5634,
            control: 5629,
            cp: 764,
            specialist: true,
            available_actions_mask: 0x3F_FFFF_FFFF,
        },
        TelemetrySolverInfo {
            mode: TelemetrySolverMode::RlPuct,
            strategy: TelemetrySolverStrategy::Auto,
            speed_pref: 0.48,
            budget_ms: 50,
            threads: 4,
            cpu_isa: TelemetryCpuIsa::Avx2,
            mean_step_ms: 42.5,
            mean_sims_per_step: 4800,
        },
    )
}

/// Inspect a serialized JSON payload and verify that it contains no forbidden PII field names,
/// no filesystem path/character leaks, and that any `install_id` / `session_id` fields are
/// strictly pure RFC 4122 UUID v4 strings (never local PIDs, timestamps, or hardware IDs).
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
                if lower == "session_id" {
                    match v {
                        serde_json::Value::String(s) if is_valid_uuid_v4(s) => {}
                        _ => violations.push(format!(
                            "session_id at {path}.{k} must be a pure UUID v4 string"
                        )),
                    }
                } else if lower == "install_id" {
                    match v {
                        serde_json::Value::Null => {}
                        serde_json::Value::String(s) if is_valid_uuid_v4(s) => {}
                        _ => violations.push(format!(
                            "install_id at {path}.{k} must be null or a pure UUID v4 string"
                        )),
                    }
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
        if s.is_terminal {
            if prev_step.is_some_and(|p| s.step > p)
                && !steps
                    .iter()
                    .any(|d| !d.is_terminal && d.inferred_actual_action.is_some())
            {
                count = count.saturating_add(1);
            }
            prev_step = Some(s.step);
            continue;
        }
        let is_zero_step_action = s.inferred_actual_action.is_some_and(|a| !a.advances_step());
        if !is_zero_step_action
            && (s.inferred_actual_action.is_some() || prev_step.is_some_and(|p| s.step > p))
        {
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

fn normalize_nonneg_f32_2dp(v: f32) -> f32 {
    if !v.is_finite() || v <= 0.0 {
        return 0.0;
    }
    let rounded = (v * 100.0).round() / 100.0;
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
