//! Single-source-of-truth, purely synchronous, zero-I/O crafting session lifecycle state machine.
//!
//! Uses a clean `(s_t, a_t) -> s_{t+1}` append-only transition model:
//! - Current turn state `s_t` (with its solver `top3`/`winrate`) is held frozen in memory as
//!   `pending_state` (zero DB writes while idle / sitting on a step).
//! - When an action settles to `s_{t+1}`, `(seq, craft_step=s_t.step, s_t, top3_for_s_t, a_t, confidence)`
//!   is atomically appended (never overwriting prior steps), and `pending_state` switches to `s_{t+1}`.
//! - Terminal completion/break appends the final decision step `(s_last, a_last)` followed by a
//!   standalone `is_terminal = true` outcome entry (`s_end`, `inferred_action = None`), then finalizes.

use craft_sim::{
    ClosedInferMode, CraftCondition, CraftSessionOutcome, ExpertAction, ExpertBuffs,
    ExpertRecipeSpec, ExpertSim, ExpertState, infer_closed_session_outcome_with_mode,
    terminal_winrate,
};
use serde::{Deserialize, Serialize};

/// Consecutive closed-window frames before discarding an unstarted `Staging` window
/// or triggering immediate strong-casting close inference.
pub const SESSION_CLOSED_CLEAR_STREAK: u8 = 3;

/// Consecutive closed-window frames before transitioning `Finalized -> Idle`.
pub const SESSION_FINALIZED_CLOSE_STREAK: u8 = 2;

/// Consecutive matching frames required on reopen to confirm a strong 4-field `#1` new craft
/// (`step == 1 && progress == 0 && quality == 0 && durability == max_durability`).
pub const SESSION_REOPEN_OPENING_CONFIRM_STREAK: u8 = 2;

/// Consecutive matching frames required on reopen to confirm a recipe-limits change or
/// sustained mid-craft regression (`step / progress / quality` lower than the suspended craft).
pub const SESSION_REOPEN_CHANGE_CONFIRM_STREAK: u8 = 3;

/// Confidence level of an inferred crafting action for a single `(s_t, a_t) -> s_{t+1}` transition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActionConfidence {
    /// Clean single-step physical match (residual <= 15 with no near-tied runner-up)
    /// or high-confidence direct buff-panel confirmation of a 0-step skill.
    Exact,
    /// Medium residual (`15..=140`), tied/ambiguous candidates (e.g. failed Hasty vs Rapid),
    /// structural fallback match, or closed-window lethal-finish inference.
    Guessed,
}

/// Bitmask encoding only *active* crafting buffs (excludes static availability/charge flags
/// like `trained_perfection_available`, `heart_and_soul_available`, `quick_innovation_available`,
/// `careful_observation_charges`).
pub fn encode_active_buffs_mask(buffs: &ExpertBuffs, steady_hand_left: u8) -> u64 {
    let mut mask = 0u64;
    mask |= u64::from(buffs.inner_quiet.min(15));
    mask |= u64::from(buffs.waste_not.min(15)) << 4;
    mask |= u64::from(buffs.innovation.min(15)) << 8;
    mask |= u64::from(buffs.veneration.min(15)) << 12;
    mask |= u64::from(buffs.great_strides.min(7)) << 16;
    mask |= u64::from(buffs.muscle_memory.min(15)) << 19;
    mask |= u64::from(buffs.manipulation.min(15)) << 23;
    if buffs.trained_perfection_active {
        mask |= 1u64 << 27;
    }
    if buffs.heart_and_soul_active {
        mask |= 1u64 << 28;
    }
    if buffs.expedience {
        mask |= 1u64 << 29;
    }
    mask |= u64::from(steady_hand_left.min(7)) << 38;
    mask |= u64::from(buffs.final_appraisal.min(7)) << 41;
    mask
}

/// Authoritative phase of the single-source-of-truth crafting session state machine (4-state model).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SessionPhase {
    /// No active crafting window or session; DB guaranteed to have no `in_progress` row.
    #[default]
    Idle,
    /// Synthesis window is open and crafting is underway:
    /// - before the first observed action (`db_opened == false`), state is buffered in memory
    ///   with zero DB writes;
    /// - once the first action settles (`db_opened == true`), exactly one `in_progress` DB row
    ///   matches `session_id`;
    /// - when the 1st physically valid terminal frame is observed, `pending_terminal` is armed
    ///   awaiting 2nd-frame confirmation or immediate window close.
    Crafting,
    /// Synthesis window temporarily lost during a started craft (`db_opened == true`,
    /// `pending_terminal == None`); UI explicitly renders "挂起 · 等待制作窗 (#N)" in lockstep
    /// with DB `in_progress`.
    Suspended,
    /// Craft finalized inside an open window (or just completed); locked idempotently so
    /// repeated terminal frames can NEVER spawn a second zombie `in_progress` row.
    Finalized,
}

/// Terminal outcome emitted on finalization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SessionTerminalKind {
    Completed,
    Broken,
    Aborted,
}

impl SessionTerminalKind {
    pub const fn to_craft_outcome(self) -> CraftSessionOutcome {
        match self {
            Self::Completed => CraftSessionOutcome::Completed,
            Self::Broken => CraftSessionOutcome::Failed,
            Self::Aborted => CraftSessionOutcome::AbortedOrUnknown,
        }
    }
}

/// Top-K solver action snapshot embedded in a recorded step.
#[derive(Debug, Clone, PartialEq)]
pub struct SessionTopAction {
    pub action: ExpertAction,
    pub winrate: f32,
    pub expected_quality: u32,
    pub completion_prob: f32,
}

/// Pure domain step record (converted 1-to-1 into `telemetry::HistoryStep` at the app boundary).
#[derive(Debug, Clone, PartialEq)]
pub struct SessionStepRecord {
    /// Monotonically increasing primary key (`1, 2, 3...`).
    pub seq: u16,
    /// In-game synthesis panel step counter ("工次", `1, 1, 2, 3, 3, 4...`).
    pub step: u16,
    pub dt_ms: u32,
    pub condition: CraftCondition,
    pub progress: u32,
    pub quality: u32,
    pub durability: u16,
    pub cp: u16,
    pub buffs: ExpertBuffs,
    pub steady_hand_left: u8,
    pub steady_hand_charges: u8,
    pub material_miracle_left: u8,
    pub material_miracle_charges: u8,
    pub physics_residual_ok: bool,
    pub inferred_action: Option<ExpertAction>,
    pub inferred_action_confidence: Option<ActionConfidence>,
    pub action_succeeded: Option<bool>,
    /// True for the standalone terminal outcome entry (`s_end`, `inferred_action = None`).
    pub is_terminal: bool,
    /// True when the terminal outcome was inferred from GCD press + immediate window close.
    pub terminal_inferred: bool,
    pub mode: Option<String>,
    pub speed_pref: Option<f32>,
    pub top3: Vec<SessionTopAction>,
    pub winrate: Option<f32>,
    pub root_u: Option<f32>,
    pub root_est_steps: Option<f32>,
    pub solve_ms: Option<f32>,
    pub solve_sims: Option<u32>,
}

/// Frozen in-memory decision state `s_t` awaiting the player's action `a_t`.
#[derive(Debug, Clone, PartialEq)]
pub struct PendingDecisionState {
    pub entered_ms: u64,
    pub state: ExpertState,
    pub top3: Vec<SessionTopAction>,
    pub winrate: Option<f32>,
    pub root_u: Option<f32>,
    pub root_est_steps: Option<f32>,
    pub solve_ms: Option<f32>,
    pub solve_sims: Option<u32>,
    pub mode: Option<String>,
    pub speed_pref: Option<f32>,
}

impl PendingDecisionState {
    fn from_args(args: &OpenFrameArgs, now_ms: u64) -> Self {
        let winrate = terminal_winrate(&args.state, &args.spec)
            .or(args.winrate)
            .or_else(|| args.top3.first().map(|a| a.winrate));
        Self {
            entered_ms: now_ms,
            state: args.state,
            top3: args.top3.clone(),
            winrate,
            root_u: args.root_u,
            root_est_steps: args.root_est_steps,
            solve_ms: args.solve_ms,
            solve_sims: args.solve_sims,
            mode: args.mode.clone(),
            speed_pref: args.speed_pref,
        }
    }

    /// Refresh only solver recommendations on the already-frozen `s_t` (never mutates `state`).
    fn refresh_recommendations_if_needed(&mut self, args: &OpenFrameArgs) {
        if !args.top3.is_empty() {
            self.top3 = args.top3.clone();
            self.winrate = args
                .winrate
                .or_else(|| args.top3.first().map(|a| a.winrate));
            if args.root_u.is_some() {
                self.root_u = args.root_u;
            }
            if args.root_est_steps.is_some() {
                self.root_est_steps = args.root_est_steps;
            }
            if args.solve_ms.is_some() {
                self.solve_ms = args.solve_ms;
            }
            if args.solve_sims.is_some() {
                self.solve_sims = args.solve_sims;
            }
            self.mode = args.mode.clone();
            self.speed_pref = args.speed_pref;
        } else if self.winrate.is_none() && args.winrate.is_some() {
            self.winrate = args.winrate;
        }
    }

    pub fn top1_action(&self) -> Option<ExpertAction> {
        self.top3.first().map(|a| a.action)
    }
}

/// Baseline state captured when a synthesis window first enters `Staging`
/// (either at step `#1` or on a mid-craft join `#k`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CraftOpeningBaseline {
    pub step: u16,
    pub progress: u32,
    pub quality: u32,
    pub durability: u16,
    pub cp: u16,
    pub condition: CraftCondition,
    pub active_buffs_mask: u64,
    pub material_miracle_left: u8,
}

impl CraftOpeningBaseline {
    pub fn from_state(st: &ExpertState) -> Self {
        Self {
            step: st.step,
            progress: st.progress,
            quality: st.quality,
            durability: st.durability,
            cp: st.cp,
            condition: st.condition,
            active_buffs_mask: encode_active_buffs_mask(&st.buffs, st.steady_hand_left),
            material_miracle_left: st.material_miracle_left,
        }
    }

    pub fn sync_opening_full_cp(&mut self, st: &ExpertState, spec: &ExpertRecipeSpec) {
        if st.step <= 1 && st.cp == spec.max_cp {
            self.cp = st.cp;
        }
    }
}

/// Returns `true` iff the player has genuinely executed at least one crafting action
/// relative to `baseline` (when staged in `Staging`, either from `#1` or mid-craft `#k`),
/// or if a standalone state (`baseline == None`) already exhibits non-opening craft activity.
pub fn has_craft_action_started(
    st: &ExpertState,
    spec: &ExpertRecipeSpec,
    inferred_action: Option<ExpertAction>,
    baseline: Option<CraftOpeningBaseline>,
) -> bool {
    let active_buffs = encode_active_buffs_mask(&st.buffs, st.steady_hand_left);
    if inferred_action.is_some() {
        return true;
    }

    if let Some(base) = baseline {
        let buff_changed = active_buffs != base.active_buffs_mask
            || st.material_miracle_left != base.material_miracle_left;
        let cp_consumed = st.cp < base.cp && st.cp < spec.max_cp;

        if st.step <= base.step {
            // Same-step 0-step action (e.g. Heart & Soul, Quick Innovation, Final Appraisal,
            // Careful Observation, Material Miracle): require genuine buff, condition, or CP change.
            return buff_changed || st.condition != base.condition || cp_consumed;
        }

        // Step advanced (`st.step > base.step`): require at least one physical change relative to
        // `base` so a phantom step OCR glitch with identical stats does not open a DB session.
        return st.is_terminal(spec)
            || st.progress > base.progress
            || st.quality > base.quality
            || st.durability != base.durability
            || st.cp != base.cp
            || buff_changed
            || st.condition != base.condition;
    }

    if st.step <= 1 {
        return active_buffs != 0 || st.material_miracle_left != 0;
    }

    st.is_terminal(spec)
        || st.progress > 0
        || (spec.max_durability > 0 && st.durability < spec.max_durability)
        || active_buffs != 0
        || st.material_miracle_left != 0
}

/// Returns `true` iff the given open-window state looks like a genuine fresh craft opening
/// (`step == 1 && progress == 0 && durability == max_durability`).
pub fn is_true_opening_state(st: &ExpertState, spec: &ExpertRecipeSpec) -> bool {
    st.step <= 1
        && st.progress == 0
        && spec.max_durability > 0
        && st.durability == spec.max_durability
        && encode_active_buffs_mask(&st.buffs, st.steady_hand_left) == 0
}

/// Returns `true` iff the given open-window state matches the strong 4-field `#1` opener
/// fingerprint (`step == 1 && progress == 0 && quality == 0 && durability == max_durability`,
/// with no active buffs).
pub fn is_strong_new_craft_opener(st: &ExpertState, spec: &ExpertRecipeSpec) -> bool {
    st.step == 1
        && st.progress == 0
        && st.quality == 0
        && spec.max_durability > 0
        && st.durability == spec.max_durability
        && encode_active_buffs_mask(&st.buffs, st.steady_hand_left) == 0
}

/// Event fed into [`CraftSessionMachine::step`].
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone)]
pub enum SessionInput {
    /// A settled, non-glitched open synthesis window frame.
    FrameOpen {
        spec: ExpertRecipeSpec,
        state: ExpertState,
        /// Action inferred specifically for THIS transition `s_t -> s_{t+1}` (never recycled).
        inferred_action: Option<ExpertAction>,
        /// Confidence level for `inferred_action` (`None` whenever `inferred_action` is `None`).
        inferred_action_confidence: Option<ActionConfidence>,
        /// Whether `inferred_action` succeeded (`Some(false)` for failed Rapid/Hasty/Daring).
        inferred_action_succeeded: Option<bool>,
        physics_residual_ok: bool,
        top3: Vec<SessionTopAction>,
        winrate: Option<f32>,
        root_u: Option<f32>,
        root_est_steps: Option<f32>,
        solve_ms: Option<f32>,
        solve_sims: Option<u32>,
        mode: Option<String>,
        speed_pref: Option<f32>,
        /// True when the raw sanitized observation shows step==1, prog==0, dur==max_dur.
        is_opening_frame: bool,
        /// Explicitly indicates an action settled on this frame (e.g. post-GCD settle or
        /// 2-frame confirmed step advance). When `false`, same-step `pending_state` stays frozen
        /// with 0 DB writes.
        is_transition: bool,
    },
    /// A closed synthesis window frame.
    FrameClosed {
        had_recent_casting: bool,
        last_top1: Option<ExpertAction>,
        /// True when 2-frame debounced `RecipeNote` / `WKSRecipeNotebook` detection positively
        /// confirms that crafting has ended (mutually exclusive with `Synthesis` at engine level).
        craft_log_confirmed: bool,
    },
    /// Monitoring paused, game window disconnected, or app shutting down:
    /// immediately finalize any `Active` / `PendingTerminal` / `Suspended` session.
    Disconnect,
    /// Explicit manual reset or history clear.
    Reset,
}

/// Ordered persistence operations emitted by [`CraftSessionMachine::step`] and executed
/// verbatim by the storage layer (`HistoryDb`).
#[derive(Debug, Clone, PartialEq)]
pub enum SessionPersistOp {
    /// Open a new `in_progress` row.
    Begin {
        session_id: String,
        started_at: i64,
        spec: ExpertRecipeSpec,
        steps: Vec<SessionStepRecord>,
        final_progress: u32,
        final_quality: u32,
        total_steps: u16,
    },
    /// Persist incremental append-only step trace onto the currently active `in_progress` row.
    UpsertStep {
        session_id: String,
        steps: Vec<SessionStepRecord>,
        final_progress: u32,
        final_quality: u32,
        total_steps: u16,
    },
    /// Atomically finalize an active/suspended/pending session to `Completed` / `Broken` / `Aborted`.
    Finalize {
        session_id: String,
        outcome: SessionTerminalKind,
        ended_at: i64,
        spec: ExpertRecipeSpec,
        final_state: ExpertState,
        steps: Vec<SessionStepRecord>,
        final_progress: u32,
        final_quality: u32,
        total_steps: u16,
    },
}

/// Immutable snapshot projected directly to UI and Local API.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SessionSnapshot {
    pub phase: SessionPhase,
    /// True once at least one crafting action has settled and the DB `in_progress` row is opened
    /// (`Crafting` with `db_opened == true`, or `Suspended`).
    pub has_started: bool,
    /// True while the 1st physically valid terminal frame is awaiting 2nd-frame confirmation
    /// or immediate window close (`Crafting` with `pending_terminal.is_some()`).
    pub pending_terminal: bool,
    pub session_id: Option<String>,
    pub spec: Option<ExpertRecipeSpec>,
    pub state: Option<ExpertState>,
    pub last_terminal_outcome: Option<SessionTerminalKind>,
    pub finished_session: Option<(CraftSessionOutcome, ExpertState)>,
    pub step_count: usize,
    /// Committed append-only decision steps (plus terminal event once finalized).
    pub committed_steps: Vec<SessionStepRecord>,
    /// Current frozen in-memory turn state `s_t` awaiting the next action.
    pub pending_state: Option<PendingDecisionState>,
}

/// Output of a single deterministic transition of [`CraftSessionMachine`].
#[derive(Debug, Clone, PartialEq)]
pub struct SessionTransition {
    pub snapshot: SessionSnapshot,
    pub persist_ops: Vec<SessionPersistOp>,
    /// Whether recipe limits should be locked (`Suspended`, or `Crafting` once `db_opened == true`).
    pub lock_recipe_limits: bool,
}

#[derive(Debug, Clone)]
struct PendingTerminalCandidate {
    kind: SessionTerminalKind,
    terminal_state: ExpertState,
    inferred_action: Option<ExpertAction>,
    inferred_action_confidence: Option<ActionConfidence>,
    inferred_action_succeeded: Option<bool>,
    physics_residual_ok: bool,
    /// True when the prior decision step `(s_last, a_last)` should be appended before the
    /// standalone terminal event; false when finalizing an already-physically-terminal
    /// closed state (Priority 1) where no new decision transition occurred.
    include_decision_step: bool,
    /// True when the terminal outcome was inferred from GCD press + immediate window close.
    terminal_inferred: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReopenNewCraftCandidate {
    Opening {
        limits: (u32, u32, u16),
        streak: u8,
    },
    RecipeChanged {
        limits: (u32, u32, u16),
        streak: u8,
    },
    MidCraftRegression {
        limits: (u32, u32, u16),
        last_step: u16,
        last_progress: u32,
        last_quality: u32,
        streak: u8,
    },
}

#[derive(Debug, Clone)]
struct ActiveState {
    session_id: Option<String>,
    started_at: i64,
    started_ms: u64,
    db_opened: bool,
    spec: ExpertRecipeSpec,
    baseline: Option<CraftOpeningBaseline>,
    pending: PendingDecisionState,
    last_physics_ok: bool,
    steps: Vec<SessionStepRecord>,
    pending_terminal: Option<PendingTerminalCandidate>,
    new_craft_streak: u8,
    reopen_candidate: Option<ReopenNewCraftCandidate>,
    closed_streak: u8,
}

#[derive(Debug, Clone)]
struct FinalizedState {
    outcome: SessionTerminalKind,
    spec: ExpertRecipeSpec,
    final_state: ExpertState,
    steps: Vec<SessionStepRecord>,
    closed_streak: u8,
}

/// Pure, synchronous, single-source-of-truth crafting session state machine (4-state model).
#[derive(Debug, Clone)]
pub struct CraftSessionMachine {
    phase: SessionPhase,
    active: Option<ActiveState>,
    finalized: Option<FinalizedState>,
    session_seq: u64,
    id_prefix: String,
}

impl Default for CraftSessionMachine {
    fn default() -> Self {
        Self::new()
    }
}

impl CraftSessionMachine {
    pub fn new() -> Self {
        Self {
            phase: SessionPhase::Idle,
            active: None,
            finalized: None,
            session_seq: 0,
            id_prefix: format!("craft_{:05}", std::process::id()),
        }
    }

    pub fn phase(&self) -> SessionPhase {
        self.phase
    }

    /// Returns true once at least one crafting action has settled and the DB `in_progress` row
    /// is opened (`Suspended`, or `Crafting` with `db_opened == true`).
    pub fn has_started(&self) -> bool {
        match self.phase {
            SessionPhase::Suspended => true,
            SessionPhase::Crafting => self.active.as_ref().is_some_and(|a| a.db_opened),
            SessionPhase::Idle | SessionPhase::Finalized => false,
        }
    }

    /// Returns true while in `Crafting` with the 1st physically valid terminal frame awaiting
    /// 2nd-frame confirmation or window close.
    pub fn has_pending_terminal(&self) -> bool {
        self.phase == SessionPhase::Crafting
            && self
                .active
                .as_ref()
                .is_some_and(|a| a.pending_terminal.is_some())
    }

    /// Returns true when the session is suspended or has an active close-debounce streak
    /// (unstarted `Crafting(!db_opened)` or `Finalized` with `closed_streak > 0`).
    pub fn has_pending_close_debounce(&self) -> bool {
        match self.phase {
            SessionPhase::Suspended => true,
            SessionPhase::Crafting => self
                .active
                .as_ref()
                .is_some_and(|a| !a.db_opened && a.closed_streak > 0),
            SessionPhase::Finalized => self.finalized.as_ref().is_some_and(|f| f.closed_streak > 0),
            SessionPhase::Idle => false,
        }
    }

    /// Returns the locked recipe spec and last confirmed turn state while in `SessionPhase::Suspended`.
    pub fn suspended_craft_snapshot(&self) -> Option<(&ExpertRecipeSpec, &ExpertState)> {
        if self.phase != SessionPhase::Suspended {
            return None;
        }
        self.active.as_ref().map(|a| (&a.spec, &a.pending.state))
    }

    pub fn active_session_id(&self) -> Option<&str> {
        self.active.as_ref().and_then(|a| a.session_id.as_deref())
    }

    /// Build a read-only snapshot of the current machine state without mutating anything.
    pub fn snapshot(&self) -> SessionSnapshot {
        self.build_snapshot(None)
    }

    fn next_session_id(&mut self, now_ms: u64) -> String {
        let seq = self.session_seq;
        self.session_seq = self.session_seq.wrapping_add(1);
        format!("{}_{now_ms:013}_{seq:04}", self.id_prefix)
    }

    fn build_snapshot(
        &self,
        finished_session: Option<(CraftSessionOutcome, ExpertState)>,
    ) -> SessionSnapshot {
        match self.phase {
            SessionPhase::Idle => SessionSnapshot {
                phase: SessionPhase::Idle,
                has_started: false,
                pending_terminal: false,
                session_id: None,
                spec: None,
                state: None,
                last_terminal_outcome: None,
                finished_session,
                step_count: 0,
                committed_steps: Vec::new(),
                pending_state: None,
            },
            SessionPhase::Crafting | SessionPhase::Suspended => {
                let act = self.active.as_ref();
                let display_state = act.map(|a| {
                    a.pending_terminal
                        .as_ref()
                        .map_or(a.pending.state, |pt| pt.terminal_state)
                });
                let pending_for_display = act.map(|a| {
                    if let Some(ref pt) = a.pending_terminal {
                        PendingDecisionState {
                            entered_ms: a.pending.entered_ms,
                            state: pt.terminal_state,
                            top3: Vec::new(),
                            winrate: terminal_winrate(&pt.terminal_state, &a.spec),
                            root_u: terminal_winrate(&pt.terminal_state, &a.spec),
                            root_est_steps: Some(0.0),
                            solve_ms: None,
                            solve_sims: None,
                            mode: a.pending.mode.clone(),
                            speed_pref: a.pending.speed_pref,
                        }
                    } else {
                        a.pending.clone()
                    }
                });
                SessionSnapshot {
                    phase: self.phase,
                    has_started: act.is_some_and(|a| a.db_opened),
                    pending_terminal: act.is_some_and(|a| a.pending_terminal.is_some()),
                    session_id: act.and_then(|a| a.session_id.clone()),
                    spec: act.map(|a| a.spec.clone()),
                    state: display_state,
                    last_terminal_outcome: None,
                    finished_session,
                    step_count: act.map_or(0, |a| a.steps.len()),
                    committed_steps: act.map_or_else(Vec::new, |a| a.steps.clone()),
                    pending_state: pending_for_display,
                }
            }
            SessionPhase::Finalized => {
                let fin = self.finalized.as_ref();
                SessionSnapshot {
                    phase: SessionPhase::Finalized,
                    has_started: false,
                    pending_terminal: false,
                    session_id: None,
                    spec: fin.map(|f| f.spec.clone()),
                    state: fin.map(|f| f.final_state),
                    last_terminal_outcome: fin.map(|f| f.outcome),
                    finished_session,
                    step_count: fin.map_or(0, |f| f.steps.len()),
                    committed_steps: fin.map_or_else(Vec::new, |f| f.steps.clone()),
                    pending_state: None,
                }
            }
        }
    }

    fn make_transition(
        &self,
        persist_ops: Vec<SessionPersistOp>,
        finished_session: Option<(CraftSessionOutcome, ExpertState)>,
    ) -> SessionTransition {
        let snapshot = self.build_snapshot(finished_session);
        SessionTransition {
            lock_recipe_limits: self.has_started(),
            snapshot,
            persist_ops,
        }
    }

    /// Advance the state machine deterministically by one input event at `(now_ms, now_secs)`.
    pub fn step(&mut self, input: SessionInput, now_ms: u64, now_secs: i64) -> SessionTransition {
        match input {
            SessionInput::Reset => {
                self.phase = SessionPhase::Idle;
                self.active = None;
                self.finalized = None;
                self.make_transition(Vec::new(), None)
            }
            SessionInput::Disconnect => self.handle_disconnect(now_ms, now_secs),
            SessionInput::FrameClosed {
                had_recent_casting,
                last_top1,
                craft_log_confirmed,
            } => self.handle_frame_closed(
                had_recent_casting,
                last_top1,
                craft_log_confirmed,
                now_ms,
                now_secs,
            ),
            SessionInput::FrameOpen {
                spec,
                state,
                inferred_action,
                inferred_action_confidence,
                inferred_action_succeeded,
                physics_residual_ok,
                top3,
                winrate,
                root_u,
                root_est_steps,
                solve_ms,
                solve_sims,
                mode,
                speed_pref,
                is_opening_frame,
                is_transition,
            } => self.handle_frame_open(
                OpenFrameArgs {
                    spec,
                    state,
                    inferred_action,
                    inferred_action_confidence: inferred_action.and(inferred_action_confidence),
                    inferred_action_succeeded: inferred_action.and(inferred_action_succeeded),
                    physics_residual_ok,
                    top3,
                    winrate,
                    root_u,
                    root_est_steps,
                    solve_ms,
                    solve_sims,
                    mode,
                    speed_pref,
                    is_opening_frame,
                    is_transition,
                },
                now_ms,
                now_secs,
            ),
        }
    }

    fn handle_disconnect(&mut self, now_ms: u64, now_secs: i64) -> SessionTransition {
        self.finalized = None;
        if let Some(mut act) = self.active.take() {
            if let Some(pt) = act.pending_terminal.take() {
                let mut ops = Vec::new();
                let dt_ms = act
                    .pending
                    .entered_ms
                    .saturating_sub(act.started_ms)
                    .min(u64::from(u32::MAX)) as u32;
                append_terminal_pair(&mut act.steps, &act.pending, &act.spec, &pt, dt_ms, dt_ms);
                let session_id = act
                    .session_id
                    .unwrap_or_else(|| self.next_session_id(now_ms));
                if !act.db_opened {
                    ops.push(SessionPersistOp::Begin {
                        session_id: session_id.clone(),
                        started_at: act.started_at,
                        spec: act.spec.clone(),
                        steps: act.steps.clone(),
                        final_progress: pt.terminal_state.progress,
                        final_quality: pt.terminal_state.quality,
                        total_steps: pt.terminal_state.step,
                    });
                }
                ops.push(SessionPersistOp::Finalize {
                    session_id,
                    outcome: pt.kind,
                    ended_at: now_secs,
                    spec: act.spec,
                    final_state: pt.terminal_state,
                    steps: act.steps,
                    final_progress: pt.terminal_state.progress,
                    final_quality: pt.terminal_state.quality,
                    total_steps: pt.terminal_state.step,
                });
                self.phase = SessionPhase::Idle;
                return self
                    .make_transition(ops, Some((pt.kind.to_craft_outcome(), pt.terminal_state)));
            }

            if !act.db_opened {
                self.phase = SessionPhase::Idle;
                return self.make_transition(Vec::new(), None);
            }
            let session_id = act
                .session_id
                .unwrap_or_else(|| self.next_session_id(now_ms));
            let final_state = act.pending.state;
            let op = SessionPersistOp::Finalize {
                session_id,
                outcome: SessionTerminalKind::Aborted,
                ended_at: now_secs,
                spec: act.spec,
                final_state,
                steps: act.steps,
                final_progress: final_state.progress,
                final_quality: final_state.quality,
                total_steps: final_state.step,
            };
            self.phase = SessionPhase::Idle;
            return self.make_transition(
                vec![op],
                Some((CraftSessionOutcome::AbortedOrUnknown, final_state)),
            );
        }
        self.phase = SessionPhase::Idle;
        self.make_transition(Vec::new(), None)
    }

    fn handle_frame_closed(
        &mut self,
        had_recent_casting: bool,
        last_top1: Option<ExpertAction>,
        craft_log_confirmed: bool,
        now_ms: u64,
        now_secs: i64,
    ) -> SessionTransition {
        match self.phase {
            SessionPhase::Idle => self.make_transition(Vec::new(), None),
            SessionPhase::Finalized => {
                if craft_log_confirmed {
                    self.finalized = None;
                    self.phase = SessionPhase::Idle;
                    return self.make_transition(Vec::new(), None);
                }
                if let Some(ref mut fin) = self.finalized {
                    fin.closed_streak = fin.closed_streak.saturating_add(1);
                    if fin.closed_streak >= SESSION_FINALIZED_CLOSE_STREAK {
                        self.finalized = None;
                        self.phase = SessionPhase::Idle;
                    }
                } else {
                    self.phase = SessionPhase::Idle;
                }
                self.make_transition(Vec::new(), None)
            }
            SessionPhase::Crafting | SessionPhase::Suspended => {
                let Some(ref mut act) = self.active else {
                    self.phase = SessionPhase::Idle;
                    return self.make_transition(Vec::new(), None);
                };

                // Branch A: 1-frame physically valid terminal followed immediately by window close
                // -> commit (s_last, a_last) + standalone terminal event and finalize immediately!
                if act.pending_terminal.is_some() {
                    let mut act = self.active.take().expect("active present");
                    let pt = act
                        .pending_terminal
                        .take()
                        .expect("pending_terminal present");
                    let mut ops = Vec::new();
                    let term_dt_ms = now_ms
                        .saturating_sub(act.started_ms)
                        .min(u64::from(u32::MAX)) as u32;
                    let dec_dt_ms = act
                        .pending
                        .entered_ms
                        .saturating_sub(act.started_ms)
                        .min(u64::from(u32::MAX)) as u32;
                    append_terminal_pair(
                        &mut act.steps,
                        &act.pending,
                        &act.spec,
                        &pt,
                        dec_dt_ms,
                        term_dt_ms,
                    );
                    let session_id = act
                        .session_id
                        .unwrap_or_else(|| self.next_session_id(now_ms));
                    if !act.db_opened {
                        ops.push(SessionPersistOp::Begin {
                            session_id: session_id.clone(),
                            started_at: act.started_at,
                            spec: act.spec.clone(),
                            steps: act.steps.clone(),
                            final_progress: pt.terminal_state.progress,
                            final_quality: pt.terminal_state.quality,
                            total_steps: pt.terminal_state.step,
                        });
                    }
                    ops.push(SessionPersistOp::Finalize {
                        session_id,
                        outcome: pt.kind,
                        ended_at: now_secs,
                        spec: act.spec,
                        final_state: pt.terminal_state,
                        steps: act.steps,
                        final_progress: pt.terminal_state.progress,
                        final_quality: pt.terminal_state.quality,
                        total_steps: pt.terminal_state.step,
                    });
                    self.phase = SessionPhase::Idle;
                    return self.make_transition(
                        ops,
                        Some((pt.kind.to_craft_outcome(), pt.terminal_state)),
                    );
                }

                // Branch B: Unified closed-window settlement for Crafting (db_opened=false/true)
                // and Suspended.
                act.closed_streak = act.closed_streak.saturating_add(1);
                act.reopen_candidate = None;
                act.new_craft_streak = 0;
                let eff_top1 = last_top1.or_else(|| act.pending.top1_action());
                let db_opened = act.db_opened;

                if craft_log_confirmed {
                    // Priority 1: Physically already terminal (`progress >= max_progress` or `durability == 0`).
                    if act.spec.max_progress > 0
                        && act.pending.state.progress >= act.spec.max_progress
                    {
                        return self.finalize_active_closed_with_inference(
                            CraftSessionOutcome::Completed,
                            None,
                            None,
                            false,
                            now_ms,
                            now_secs,
                        );
                    }
                    if act.pending.state.durability == 0 {
                        return self.finalize_active_closed_with_inference(
                            CraftSessionOutcome::Failed,
                            None,
                            None,
                            false,
                            now_ms,
                            now_secs,
                        );
                    }

                    // Priority 2: With recent casting signal, run `ImmediateWithCastingSignal` FIRST
                    // so 2-frame craft log confirmation never downgrades a normal 1-hit finish/break
                    // (including 1-shot unstarted crafts!) before the 3-frame close streak completes.
                    if had_recent_casting {
                        let (outcome, inferred_st) = infer_closed_session_outcome_with_mode(
                            &act.pending.state,
                            &act.spec,
                            eff_top1,
                            ClosedInferMode::ImmediateWithCastingSignal,
                        );
                        if matches!(
                            outcome,
                            CraftSessionOutcome::Completed | CraftSessionOutcome::Failed
                        ) {
                            return self.finalize_active_closed(
                                outcome,
                                inferred_st,
                                eff_top1,
                                now_ms,
                                now_secs,
                            );
                        }
                    }

                    // Priority 3: Without recent casting signal (or ambiguous inference):
                    // if DB was opened, finalize strictly as `Aborted`; otherwise discard with 0 DB writes.
                    if db_opened {
                        return self.finalize_active_closed(
                            CraftSessionOutcome::AbortedOrUnknown,
                            None,
                            None,
                            now_ms,
                            now_secs,
                        );
                    }
                    self.active = None;
                    self.phase = SessionPhase::Idle;
                    return self.make_transition(Vec::new(), None);
                }

                // Wait for 3 consecutive closed frames before acting on strong casting signal
                // or discarding an unstarted Crafting window.
                if act.closed_streak >= SESSION_CLOSED_CLEAR_STREAK {
                    if had_recent_casting {
                        let (outcome, inferred_st) = infer_closed_session_outcome_with_mode(
                            &act.pending.state,
                            &act.spec,
                            eff_top1,
                            ClosedInferMode::ImmediateWithCastingSignal,
                        );
                        if matches!(
                            outcome,
                            CraftSessionOutcome::Completed | CraftSessionOutcome::Failed
                        ) {
                            return self.finalize_active_closed(
                                outcome,
                                inferred_st,
                                eff_top1,
                                now_ms,
                                now_secs,
                            );
                        }
                    }

                    if !db_opened {
                        self.active = None;
                        self.phase = SessionPhase::Idle;
                        return self.make_transition(Vec::new(), None);
                    }

                    self.phase = SessionPhase::Suspended;
                    return self.make_transition(Vec::new(), None);
                }

                // Fewer than 3 closed frames and no craft_log_confirmed:
                // - unstarted craft stays in `Crafting` (debounces 3 frames without flashing Suspended);
                // - started craft immediately transitions to `Suspended` (shows amber Suspended card).
                if db_opened {
                    self.phase = SessionPhase::Suspended;
                }
                self.make_transition(Vec::new(), None)
            }
        }
    }

    fn finalize_active_closed(
        &mut self,
        outcome: CraftSessionOutcome,
        inferred_st: Option<ExpertState>,
        eff_top1: Option<ExpertAction>,
        now_ms: u64,
        now_secs: i64,
    ) -> SessionTransition {
        self.finalize_active_closed_with_inference(
            outcome,
            inferred_st,
            eff_top1,
            true,
            now_ms,
            now_secs,
        )
    }

    fn finalize_active_closed_with_inference(
        &mut self,
        outcome: CraftSessionOutcome,
        inferred_st: Option<ExpertState>,
        eff_top1: Option<ExpertAction>,
        terminal_inferred: bool,
        now_ms: u64,
        now_secs: i64,
    ) -> SessionTransition {
        let Some(mut act) = self.active.take() else {
            self.phase = SessionPhase::Idle;
            return self.make_transition(Vec::new(), None);
        };
        let final_st = inferred_st.unwrap_or(act.pending.state);
        let kind = match outcome {
            CraftSessionOutcome::Completed => SessionTerminalKind::Completed,
            CraftSessionOutcome::Failed => SessionTerminalKind::Broken,
            CraftSessionOutcome::AbortedOrUnknown => SessionTerminalKind::Aborted,
        };

        if matches!(
            outcome,
            CraftSessionOutcome::Completed | CraftSessionOutcome::Failed
        ) {
            let (inferred_action, inferred_conf) = if terminal_inferred {
                infer_closed_finisher_action(&act.pending.state, &act.spec, eff_top1, outcome)
            } else {
                (None, None)
            };
            let dec_dt_ms = act
                .pending
                .entered_ms
                .saturating_sub(act.started_ms)
                .min(u64::from(u32::MAX)) as u32;
            let term_dt_ms = now_ms
                .saturating_sub(act.started_ms)
                .min(u64::from(u32::MAX)) as u32;
            let pt = PendingTerminalCandidate {
                kind,
                terminal_state: final_st,
                inferred_action,
                inferred_action_confidence: inferred_conf,
                inferred_action_succeeded: inferred_action
                    .map(|_| matches!(outcome, CraftSessionOutcome::Completed)),
                physics_residual_ok: act.last_physics_ok,
                include_decision_step: terminal_inferred,
                terminal_inferred,
            };
            append_terminal_pair(
                &mut act.steps,
                &act.pending,
                &act.spec,
                &pt,
                dec_dt_ms,
                term_dt_ms,
            );
        }

        let session_id = act
            .session_id
            .unwrap_or_else(|| self.next_session_id(now_ms));
        let mut ops = Vec::new();
        if !act.db_opened {
            ops.push(SessionPersistOp::Begin {
                session_id: session_id.clone(),
                started_at: act.started_at,
                spec: act.spec.clone(),
                steps: act.steps.clone(),
                final_progress: final_st.progress,
                final_quality: final_st.quality,
                total_steps: final_st.step,
            });
        }
        ops.push(SessionPersistOp::Finalize {
            session_id,
            outcome: kind,
            ended_at: now_secs,
            spec: act.spec,
            final_state: final_st,
            steps: act.steps,
            final_progress: final_st.progress,
            final_quality: final_st.quality,
            total_steps: final_st.step,
        });
        self.phase = SessionPhase::Idle;
        self.make_transition(ops, Some((outcome, final_st)))
    }

    fn handle_frame_open(
        &mut self,
        args: OpenFrameArgs,
        now_ms: u64,
        now_secs: i64,
    ) -> SessionTransition {
        let is_opening = args.is_opening_frame || is_true_opening_state(&args.state, &args.spec);

        match self.phase {
            SessionPhase::Finalized => {
                // Anti-zombie invariant: while staying on the finished craft's terminal frame,
                // ignore all repeated frames idempotently (ZERO DB ops!).
                // Only a genuine fresh non-terminal opening starts a new Crafting(db_opened=false).
                if is_opening && !args.state.is_terminal(&args.spec) {
                    self.finalized = None;
                    self.phase = SessionPhase::Idle;
                    return self.start_from_idle(args, now_ms, now_secs);
                }
                if let Some(ref mut fin) = self.finalized {
                    fin.closed_streak = 0;
                }
                self.make_transition(Vec::new(), None)
            }
            SessionPhase::Idle => self.start_from_idle(args, now_ms, now_secs),
            SessionPhase::Crafting | SessionPhase::Suspended => {
                self.step_crafting_or_suspended(args, is_opening, now_ms, now_secs)
            }
        }
    }

    fn start_from_idle(
        &mut self,
        args: OpenFrameArgs,
        now_ms: u64,
        now_secs: i64,
    ) -> SessionTransition {
        // Already physically terminal on arrival (0 playable steps, assistant never participated):
        // stay in `Idle` with zero DB writes so history is never polluted.
        if classify_terminal(&args.state, &args.spec, None).is_some() {
            self.active = None;
            self.phase = SessionPhase::Idle;
            return self.make_transition(Vec::new(), None);
        }

        // Unified single entry (`Idle -> Crafting(db_opened=false)`) for both `#1` openings
        // and mid-craft `#k` joins: zero DB writes until the player executes an action.
        let pending = PendingDecisionState::from_args(&args, now_ms);
        self.active = Some(ActiveState {
            session_id: None,
            started_at: now_secs,
            started_ms: now_ms,
            db_opened: false,
            spec: args.spec,
            baseline: Some(CraftOpeningBaseline::from_state(&args.state)),
            pending,
            last_physics_ok: args.physics_residual_ok,
            steps: Vec::new(),
            pending_terminal: None,
            new_craft_streak: 0,
            reopen_candidate: None,
            closed_streak: 0,
        });
        self.phase = SessionPhase::Crafting;
        self.make_transition(Vec::new(), None)
    }

    fn step_crafting_or_suspended(
        &mut self,
        args: OpenFrameArgs,
        is_opening: bool,
        now_ms: u64,
        now_secs: i64,
    ) -> SessionTransition {
        let Some(ref mut act) = self.active else {
            self.phase = SessionPhase::Idle;
            return self.start_from_idle(args, now_ms, now_secs);
        };

        let was_suspended = self.phase == SessionPhase::Suspended;
        let prior_progressed = act.pending.state.step > 1
            || act.pending.state.progress > 0
            || act.pending.state.quality > 0;
        let is_strong_opener = is_strong_new_craft_opener(&args.state, &args.spec);
        let prev_limits = (
            act.spec.max_progress,
            act.spec.max_quality,
            act.spec.max_durability,
        );
        let new_limits = (
            args.spec.max_progress,
            args.spec.max_quality,
            args.spec.max_durability,
        );

        // 1. Multi-frame confirmed new-craft detection when reopening from `Suspended`
        //    (NEVER trust a single noisy OCR frame to abort/reset a suspended craft!).
        if was_suspended {
            let recipe_limits_changed =
                new_limits.0 > 0 && new_limits.2 > 0 && new_limits != prev_limits;
            let mid_craft_regressed = args.state.step < act.pending.state.step
                || args.state.progress < act.pending.state.progress
                || args.state.quality < act.pending.state.quality;

            let confirmed_new_craft = if prior_progressed && is_strong_opener {
                let next_streak = match act.reopen_candidate {
                    Some(ReopenNewCraftCandidate::Opening { limits, streak })
                        if limits == new_limits =>
                    {
                        streak.saturating_add(1)
                    }
                    _ => 1,
                };
                act.reopen_candidate = Some(ReopenNewCraftCandidate::Opening {
                    limits: new_limits,
                    streak: next_streak,
                });
                if next_streak < SESSION_REOPEN_OPENING_CONFIRM_STREAK {
                    return self.make_transition(Vec::new(), None);
                }
                true
            } else if recipe_limits_changed {
                let next_streak = match act.reopen_candidate {
                    Some(ReopenNewCraftCandidate::RecipeChanged { limits, streak })
                        if limits == new_limits =>
                    {
                        streak.saturating_add(1)
                    }
                    _ => 1,
                };
                act.reopen_candidate = Some(ReopenNewCraftCandidate::RecipeChanged {
                    limits: new_limits,
                    streak: next_streak,
                });
                if next_streak < SESSION_REOPEN_CHANGE_CONFIRM_STREAK {
                    return self.make_transition(Vec::new(), None);
                }
                true
            } else if mid_craft_regressed {
                let consistent = match act.reopen_candidate {
                    Some(ReopenNewCraftCandidate::MidCraftRegression {
                        limits,
                        last_step,
                        last_progress,
                        last_quality,
                        ..
                    }) if limits == new_limits => {
                        args.state.step >= last_step
                            && args.state.step <= last_step.saturating_add(2)
                            && args.state.progress >= last_progress
                            && args.state.quality >= last_quality
                    }
                    _ => false,
                };
                let next_streak = if consistent {
                    match act.reopen_candidate {
                        Some(ReopenNewCraftCandidate::MidCraftRegression { streak, .. }) => {
                            streak.saturating_add(1)
                        }
                        _ => 1,
                    }
                } else {
                    1
                };
                act.reopen_candidate = Some(ReopenNewCraftCandidate::MidCraftRegression {
                    limits: new_limits,
                    last_step: args.state.step,
                    last_progress: args.state.progress,
                    last_quality: args.state.quality,
                    streak: next_streak,
                });
                if next_streak < SESSION_REOPEN_CHANGE_CONFIRM_STREAK {
                    return self.make_transition(Vec::new(), None);
                }
                true
            } else {
                act.reopen_candidate = None;
                false
            };

            if confirmed_new_craft {
                // Multi-frame confirmed new craft: cleanly finalize the prior suspended craft as
                // Aborted and start the new craft cleanly from Idle.
                let mut prev_tr = self.finalize_active_closed(
                    CraftSessionOutcome::AbortedOrUnknown,
                    None,
                    None,
                    now_ms,
                    now_secs,
                );
                let next_tr = self.start_from_idle(args, now_ms, now_secs);
                prev_tr.persist_ops.extend(next_tr.persist_ops);
                return SessionTransition {
                    snapshot: SessionSnapshot {
                        finished_session: prev_tr.snapshot.finished_session,
                        ..next_tr.snapshot
                    },
                    persist_ops: prev_tr.persist_ops,
                    lock_recipe_limits: next_tr.lock_recipe_limits,
                };
            }
        }

        act.closed_streak = 0;
        act.reopen_candidate = None;

        // 2. Unstarted `Crafting(!db_opened)`: allow in-place recipe switch or mid-craft -> #1 reset
        //    with zero DB writes, and sync full-CP opening baseline for food/potion detection.
        if !act.db_opened {
            if recipe_sig(&act.spec) != recipe_sig(&args.spec) {
                if classify_terminal(&args.state, &args.spec, None).is_some() {
                    self.active = None;
                    self.phase = SessionPhase::Idle;
                    return self.make_transition(Vec::new(), None);
                }
                act.started_at = now_secs;
                act.started_ms = now_ms;
                act.spec = args.spec.clone();
                act.baseline = Some(CraftOpeningBaseline::from_state(&args.state));
                act.pending = PendingDecisionState::from_args(&args, now_ms);
                act.last_physics_ok = args.physics_residual_ok;
                act.pending_terminal = None;
                act.new_craft_streak = 0;
                return self.make_transition(Vec::new(), None);
            }

            if is_true_opening_state(&args.state, &args.spec) && prior_progressed {
                act.started_at = now_secs;
                act.started_ms = now_ms;
                act.spec = args.spec.clone();
                act.baseline = Some(CraftOpeningBaseline::from_state(&args.state));
                act.pending = PendingDecisionState::from_args(&args, now_ms);
                act.last_physics_ok = args.physics_residual_ok;
                act.pending_terminal = None;
                act.new_craft_streak = 0;
                return self.make_transition(Vec::new(), None);
            }

            if let Some(ref mut base) = act.baseline {
                base.sync_opening_full_cp(&args.state, &args.spec);
            }
        }

        // 3. Genuine fresh `#1` new-craft opener while continuously `Crafting(db_opened=true)`:
        //    2-frame debounce -> finalize prior craft as Aborted and enter fresh `Crafting(db_opened=false)`.
        if !was_suspended && act.db_opened && (is_strong_opener || is_opening) && prior_progressed {
            act.new_craft_streak = act.new_craft_streak.saturating_add(1);
            if act.new_craft_streak >= SESSION_REOPEN_OPENING_CONFIRM_STREAK {
                let mut prev_tr = self.finalize_active_closed(
                    CraftSessionOutcome::AbortedOrUnknown,
                    None,
                    None,
                    now_ms,
                    now_secs,
                );
                let next_tr = self.start_from_idle(args, now_ms, now_secs);
                prev_tr.persist_ops.extend(next_tr.persist_ops);
                return SessionTransition {
                    snapshot: SessionSnapshot {
                        finished_session: prev_tr.snapshot.finished_session,
                        ..next_tr.snapshot
                    },
                    persist_ops: prev_tr.persist_ops,
                    lock_recipe_limits: next_tr.lock_recipe_limits,
                };
            }
            return self.make_transition(Vec::new(), None);
        } else {
            act.new_craft_streak = 0;
        }

        // 4. Keep spec & physics status synchronized (same locked limits once `db_opened == true`).
        act.spec = args.spec.clone();
        act.last_physics_ok = args.physics_residual_ok;

        let transitioned = is_state_transition(&act.pending.state, &args);
        let action_started = act.db_opened
            || has_craft_action_started(
                &args.state,
                &args.spec,
                args.inferred_action,
                act.baseline,
            );

        // 5. Unified 2-frame terminal confirmation (`pending_terminal`) for BOTH `db_opened == false`
        //    and `db_opened == true` (guarded against non-transition idle jitter while unstarted).
        let allow_terminal_check =
            act.db_opened || act.pending_terminal.is_some() || (transitioned && action_started);
        let term_kind = if allow_terminal_check {
            classify_terminal(&args.state, &args.spec, Some(&act.pending.state))
        } else {
            None
        };
        if let Some(kind) = term_kind {
            if act
                .pending_terminal
                .as_ref()
                .is_some_and(|prev| prev.kind == kind)
            {
                // 2nd confirming terminal frame -> append (s_last, a_last) + standalone terminal event,
                // emit `[Begin? (if !db_opened), Finalize(kind)]` once, and lock in `Finalized`!
                let mut finished_act = self.active.take().expect("active present");
                let mut pt = finished_act
                    .pending_terminal
                    .take()
                    .expect("pending_terminal present");
                pt.terminal_state = args.state;
                if pt.inferred_action.is_none() && args.inferred_action.is_some() {
                    pt.inferred_action = args.inferred_action;
                    pt.inferred_action_confidence = args.inferred_action_confidence;
                    pt.inferred_action_succeeded = args.inferred_action_succeeded;
                }
                let dec_dt_ms = finished_act
                    .pending
                    .entered_ms
                    .saturating_sub(finished_act.started_ms)
                    .min(u64::from(u32::MAX)) as u32;
                let term_dt_ms = now_ms
                    .saturating_sub(finished_act.started_ms)
                    .min(u64::from(u32::MAX)) as u32;
                append_terminal_pair(
                    &mut finished_act.steps,
                    &finished_act.pending,
                    &finished_act.spec,
                    &pt,
                    dec_dt_ms,
                    term_dt_ms,
                );

                let session_id = finished_act
                    .session_id
                    .unwrap_or_else(|| self.next_session_id(now_ms));
                let mut ops = Vec::new();
                if !finished_act.db_opened {
                    ops.push(SessionPersistOp::Begin {
                        session_id: session_id.clone(),
                        started_at: finished_act.started_at,
                        spec: finished_act.spec.clone(),
                        steps: finished_act.steps.clone(),
                        final_progress: args.state.progress,
                        final_quality: args.state.quality,
                        total_steps: args.state.step,
                    });
                }
                ops.push(SessionPersistOp::Finalize {
                    session_id,
                    outcome: kind,
                    ended_at: now_secs,
                    spec: finished_act.spec.clone(),
                    final_state: args.state,
                    steps: finished_act.steps.clone(),
                    final_progress: args.state.progress,
                    final_quality: args.state.quality,
                    total_steps: args.state.step,
                });
                self.finalized = Some(FinalizedState {
                    outcome: kind,
                    spec: finished_act.spec,
                    final_state: args.state,
                    steps: finished_act.steps,
                    closed_streak: 0,
                });
                self.phase = SessionPhase::Finalized;
                return self.make_transition(ops, Some((kind.to_craft_outcome(), args.state)));
            }

            // 1st physically valid terminal frame -> arm `pending_terminal` inside `Crafting` (0 DB ops!)
            act.pending_terminal = Some(PendingTerminalCandidate {
                kind,
                terminal_state: args.state,
                inferred_action: args.inferred_action,
                inferred_action_confidence: args.inferred_action_confidence,
                inferred_action_succeeded: args.inferred_action_succeeded,
                physics_residual_ok: args.physics_residual_ok,
                include_decision_step: true,
                terminal_inferred: false,
            });
            self.phase = SessionPhase::Crafting;
            return self.make_transition(Vec::new(), None);
        }

        // Non-terminal frame: clear any unconfirmed terminal glitch and ensure phase is `Crafting`.
        act.pending_terminal = None;
        self.phase = SessionPhase::Crafting;

        // 6. Freeze when idle or unstarted without genuine action delta (zero DB writes!).
        if !transitioned || !action_started {
            act.pending.refresh_recommendations_if_needed(&args);
            return self.make_transition(Vec::new(), None);
        }

        // 7. Action settled `s_t --(a_t)--> s_{t+1}`:
        //    Atomically append `(seq, step=s_t.step, s_t, top3_for_s_t, a_t, conf)` (NEVER overwrite!),
        //    switch `pending_state` to `s_{t+1}`, and emit `[Begin]` on first action or `[UpsertStep]` thereafter!
        let next_seq = (act.steps.len() + 1).min(u16::MAX as usize) as u16;
        let dec_dt_ms = act
            .pending
            .entered_ms
            .saturating_sub(act.started_ms)
            .min(u64::from(u32::MAX)) as u32;
        let committed = build_decision_step_record(
            next_seq,
            &act.pending,
            &act.spec,
            dec_dt_ms,
            args.inferred_action,
            args.inferred_action_confidence,
            args.inferred_action_succeeded,
            args.physics_residual_ok,
        );
        act.steps.push(committed);
        act.pending = PendingDecisionState::from_args(&args, now_ms);

        let op = if !act.db_opened {
            let session_id = {
                let seq = self.session_seq;
                self.session_seq = self.session_seq.wrapping_add(1);
                format!("{}_{now_ms:013}_{seq:04}", self.id_prefix)
            };
            act.session_id = Some(session_id.clone());
            act.db_opened = true;
            act.baseline = None;
            SessionPersistOp::Begin {
                session_id,
                started_at: act.started_at,
                spec: act.spec.clone(),
                steps: act.steps.clone(),
                final_progress: args.state.progress,
                final_quality: args.state.quality,
                total_steps: args.state.step,
            }
        } else {
            let session_id = act
                .session_id
                .clone()
                .expect("db_opened active session must have session_id");
            SessionPersistOp::UpsertStep {
                session_id,
                steps: act.steps.clone(),
                final_progress: args.state.progress,
                final_quality: args.state.quality,
                total_steps: args.state.step,
            }
        };
        self.make_transition(vec![op], None)
    }
}

struct OpenFrameArgs {
    spec: ExpertRecipeSpec,
    state: ExpertState,
    inferred_action: Option<ExpertAction>,
    inferred_action_confidence: Option<ActionConfidence>,
    inferred_action_succeeded: Option<bool>,
    physics_residual_ok: bool,
    top3: Vec<SessionTopAction>,
    winrate: Option<f32>,
    root_u: Option<f32>,
    root_est_steps: Option<f32>,
    solve_ms: Option<f32>,
    solve_sims: Option<u32>,
    mode: Option<String>,
    speed_pref: Option<f32>,
    is_opening_frame: bool,
    is_transition: bool,
}

fn is_state_transition(prev: &ExpertState, args: &OpenFrameArgs) -> bool {
    if args.state.step > prev.step {
        return true;
    }
    if args.is_transition && args.state.step == prev.step {
        let prev_buffs = encode_active_buffs_mask(&prev.buffs, prev.steady_hand_left);
        let cur_buffs = encode_active_buffs_mask(&args.state.buffs, args.state.steady_hand_left);
        return args.inferred_action.is_some()
            || cur_buffs != prev_buffs
            || args.state.material_miracle_left != prev.material_miracle_left
            || args.state.condition != prev.condition
            || args.state.cp != prev.cp;
    }
    false
}

fn recipe_sig(spec: &ExpertRecipeSpec) -> (Option<u32>, u32, u32, u16) {
    (
        spec.recipe_id,
        spec.max_progress,
        spec.max_quality,
        spec.max_durability,
    )
}

/// Classify a terminal state while enforcing the physical durability-drop invariant:
/// a `durability == 0` frame where `prev_dur > 20` within `<= 1` step is physically impossible
/// in FFXIV and is rejected rather than classified as `Broken`.
fn classify_terminal(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    prev: Option<&ExpertState>,
) -> Option<SessionTerminalKind> {
    if spec.max_progress > 0 && state.progress >= spec.max_progress {
        return Some(SessionTerminalKind::Completed);
    }
    if state.durability == 0 {
        if let Some(p) = prev {
            let step_diff = state.step.saturating_sub(p.step);
            let max_drop = if step_diff == 0 {
                0
            } else {
                step_diff.saturating_mul(20)
            };
            if p.durability > max_drop {
                return None;
            }
        }
        return Some(SessionTerminalKind::Broken);
    }
    None
}

fn infer_closed_finisher_action(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    last_top1: Option<ExpertAction>,
    outcome: CraftSessionOutcome,
) -> (Option<ExpertAction>, Option<ActionConfidence>) {
    match outcome {
        CraftSessionOutcome::Completed => {
            let rem_prog = spec.max_progress.saturating_sub(state.progress);
            let can_finish_with = |act: ExpertAction| -> bool {
                state.buffs.final_appraisal == 0
                    && ExpertSim::is_legal(state, spec, act)
                    && ExpertSim::progress_gain(state, spec, act) >= rem_prog
                    && ExpertSim::progress_gain(state, spec, act) > 0
            };
            let act = last_top1.filter(|&a| can_finish_with(a)).or_else(|| {
                let mut best: Option<(u8, u32, ExpertAction)> = None;
                for &cand in ExpertAction::ALL {
                    if !can_finish_with(cand) {
                        continue;
                    }
                    let rate = ExpertSim::success_rate(state, cand);
                    let gain = ExpertSim::progress_gain(state, spec, cand);
                    if best.is_none_or(|b| rate > b.0 || (rate == b.0 && gain > b.1)) {
                        best = Some((rate, gain, cand));
                    }
                }
                best.map(|(_, _, a)| a)
            });
            (act, act.map(|_| ActionConfidence::Guessed))
        }
        CraftSessionOutcome::Failed => {
            let act = last_top1.filter(|&a| {
                ExpertSim::is_legal(state, spec, a)
                    && ExpertSim::durability_cost(state, a) >= state.durability
            });
            (act, act.map(|_| ActionConfidence::Guessed))
        }
        CraftSessionOutcome::AbortedOrUnknown => (None, None),
    }
}

#[allow(clippy::too_many_arguments)]
fn build_decision_step_record(
    seq: u16,
    pending: &PendingDecisionState,
    spec: &ExpertRecipeSpec,
    dt_ms: u32,
    inferred_action: Option<ExpertAction>,
    inferred_action_confidence: Option<ActionConfidence>,
    action_succeeded: Option<bool>,
    physics_residual_ok: bool,
) -> SessionStepRecord {
    let st = &pending.state;
    let eff_win = pending
        .winrate
        .or_else(|| pending.top3.first().map(|a| a.winrate))
        .or_else(|| terminal_winrate(st, spec));
    SessionStepRecord {
        seq,
        step: st.step,
        dt_ms,
        condition: st.condition,
        progress: st.progress,
        quality: st.quality,
        durability: st.durability,
        cp: st.cp,
        buffs: st.buffs,
        steady_hand_left: st.steady_hand_left,
        steady_hand_charges: st.steady_hand_charges,
        material_miracle_left: st.material_miracle_left,
        material_miracle_charges: st.material_miracle_charges,
        physics_residual_ok,
        inferred_action,
        inferred_action_confidence: inferred_action.and(inferred_action_confidence),
        action_succeeded: inferred_action.and(action_succeeded),
        is_terminal: false,
        terminal_inferred: false,
        mode: pending.mode.clone(),
        speed_pref: pending.speed_pref,
        top3: pending.top3.clone(),
        winrate: eff_win,
        root_u: pending.root_u,
        root_est_steps: pending.root_est_steps,
        solve_ms: pending.solve_ms,
        solve_sims: pending.solve_sims,
    }
}

fn build_terminal_event_record(
    seq: u16,
    terminal_state: &ExpertState,
    spec: &ExpertRecipeSpec,
    dt_ms: u32,
    physics_residual_ok: bool,
    terminal_inferred: bool,
) -> SessionStepRecord {
    let term_u = terminal_winrate(terminal_state, spec);
    SessionStepRecord {
        seq,
        step: terminal_state.step,
        dt_ms,
        condition: terminal_state.condition,
        progress: terminal_state.progress,
        quality: terminal_state.quality,
        durability: terminal_state.durability,
        cp: terminal_state.cp,
        buffs: terminal_state.buffs,
        steady_hand_left: terminal_state.steady_hand_left,
        steady_hand_charges: terminal_state.steady_hand_charges,
        material_miracle_left: terminal_state.material_miracle_left,
        material_miracle_charges: terminal_state.material_miracle_charges,
        physics_residual_ok,
        inferred_action: None,
        inferred_action_confidence: None,
        action_succeeded: None,
        is_terminal: true,
        terminal_inferred,
        mode: None,
        speed_pref: None,
        top3: Vec::new(),
        winrate: term_u,
        root_u: term_u,
        root_est_steps: Some(0.0),
        solve_ms: None,
        solve_sims: None,
    }
}

fn append_terminal_pair(
    steps: &mut Vec<SessionStepRecord>,
    pending: &PendingDecisionState,
    spec: &ExpertRecipeSpec,
    pt: &PendingTerminalCandidate,
    dec_dt_ms: u32,
    term_dt_ms: u32,
) {
    if pt.include_decision_step {
        let dec_seq = (steps.len() + 1).min(u16::MAX as usize) as u16;
        steps.push(build_decision_step_record(
            dec_seq,
            pending,
            spec,
            dec_dt_ms,
            pt.inferred_action,
            pt.inferred_action_confidence,
            pt.inferred_action_succeeded,
            pt.physics_residual_ok,
        ));
    }
    let term_seq = (steps.len() + 1).min(u16::MAX as usize) as u16;
    steps.push(build_terminal_event_record(
        term_seq,
        &pt.terminal_state,
        spec,
        term_dt_ms,
        pt.physics_residual_ok,
        pt.terminal_inferred,
    ));
}

#[cfg(test)]
mod craft_log_tests {
    use super::*;
    use craft_sim::{CrafterProfile, damaged_waterway_component_preset};

    fn test_spec() -> ExpertRecipeSpec {
        let prof = CrafterProfile {
            level: 100,
            craftsmanship: 5634,
            control: 5629,
            cp: 764,
            manipulation: true,
            heart_and_soul: true,
            quick_innovation: true,
            food: None,
            potion: None,
            splendorous_good_bonus: false,
        };
        let mut spec = damaged_waterway_component_preset(&prof);
        spec.max_progress = 12300;
        spec.max_quality = 2500;
        spec.target_quality = Some(2500);
        spec.quality_tiers = [0, 0, 2500];
        spec.max_durability = 60;
        spec.base_progress = 1500;
        spec.base_quality = 500;
        spec
    }

    fn mk_state(
        spec: &ExpertRecipeSpec,
        step: u16,
        progress: u32,
        quality: u32,
        durability: u16,
        cp: u16,
    ) -> ExpertState {
        let mut st = ExpertState::initial(spec);
        st.step = step;
        st.progress = progress;
        st.quality = quality;
        st.durability = durability;
        st.cp = cp;
        st
    }

    fn mk_open(spec: &ExpertRecipeSpec, state: ExpertState, is_opening: bool) -> SessionInput {
        SessionInput::FrameOpen {
            spec: spec.clone(),
            state,
            inferred_action: None,
            inferred_action_confidence: None,
            inferred_action_succeeded: None,
            physics_residual_ok: true,
            top3: Vec::new(),
            winrate: None,
            root_u: None,
            root_est_steps: None,
            solve_ms: None,
            solve_sims: None,
            mode: None,
            speed_pref: None,
            is_opening_frame: is_opening,
            is_transition: false,
        }
    }

    fn activate_at(
        m: &mut CraftSessionMachine,
        spec: &ExpertRecipeSpec,
        prev_state: ExpertState,
        active_state: ExpertState,
    ) -> String {
        let tr_stg = m.step(mk_open(spec, prev_state, false), 500, 1_000);
        assert_eq!(tr_stg.snapshot.phase, SessionPhase::Crafting);
        assert!(!tr_stg.snapshot.has_started);
        assert!(tr_stg.persist_ops.is_empty());
        let tr_act = m.step(mk_open(spec, active_state, false), 1_000, 1_000);
        assert_eq!(tr_act.snapshot.phase, SessionPhase::Crafting);
        assert!(tr_act.snapshot.has_started);
        tr_act.snapshot.session_id.expect("session_id")
    }

    #[test]
    fn craft_log_confirmed_suspended_without_casting_strictly_aborts_even_in_finish_range() {
        let spec = test_spec();
        let prev = mk_state(&spec, 13, 9_500, 12_000, 20, 40);
        let pre_finish = mk_state(&spec, 14, 11_000, 12_000, 10, 40);
        assert!(ExpertSim::progress_gain(&pre_finish, &spec, ExpertAction::BasicSynthesis) >= 1300);

        let mut m = CraftSessionMachine::new();
        let sid = activate_at(&mut m, &spec, prev, pre_finish);
        assert_eq!(m.phase(), SessionPhase::Crafting);
        assert!(m.has_started());

        // 1st closed frame without craft_log_confirmed -> Suspended
        let tr_s = m.step(
            SessionInput::FrameClosed {
                had_recent_casting: false,
                last_top1: Some(ExpertAction::BasicSynthesis),
                craft_log_confirmed: false,
            },
            1_500,
            1_001,
        );
        assert_eq!(tr_s.snapshot.phase, SessionPhase::Suspended);
        assert!(tr_s.persist_ops.is_empty());

        // 2nd closed frame with craft_log_confirmed=true & had_recent_casting=false -> strictly Aborted!
        let tr_end = m.step(
            SessionInput::FrameClosed {
                had_recent_casting: false,
                last_top1: Some(ExpertAction::BasicSynthesis),
                craft_log_confirmed: true,
            },
            2_050,
            1_002,
        );
        assert_eq!(tr_end.snapshot.phase, SessionPhase::Idle);
        assert!(matches!(
            tr_end.persist_ops.as_slice(),
            [SessionPersistOp::Finalize {
                session_id,
                outcome: SessionTerminalKind::Aborted,
                ..
            }] if session_id == &sid
        ));
    }

    #[test]
    fn craft_log_confirmed_suspended_with_casting_runs_immediate_infer_before_abort() {
        let spec = test_spec();
        let prev = mk_state(&spec, 13, 9_500, 12_000, 30, 40);
        let pre_finish = mk_state(&spec, 14, 11_000, 12_000, 20, 40);
        assert!(ExpertSim::progress_gain(&pre_finish, &spec, ExpertAction::BasicSynthesis) >= 1300);

        let mut m = CraftSessionMachine::new();
        let _ = activate_at(&mut m, &spec, prev, pre_finish);

        // 1st closed frame -> Suspended (closed_streak == 1)
        let tr1 = m.step(
            SessionInput::FrameClosed {
                had_recent_casting: true,
                last_top1: Some(ExpertAction::BasicSynthesis),
                craft_log_confirmed: false,
            },
            1_500,
            1_001,
        );
        assert_eq!(tr1.snapshot.phase, SessionPhase::Suspended);

        // 2nd closed frame (closed_streak == 2 < 3!) with craft_log_confirmed=true + had_recent_casting=true
        // MUST prioritize ImmediateWithCastingSignal and settle as Completed (terminal_inferred = true)!
        let tr2 = m.step(
            SessionInput::FrameClosed {
                had_recent_casting: true,
                last_top1: Some(ExpertAction::BasicSynthesis),
                craft_log_confirmed: true,
            },
            2_050,
            1_002,
        );
        assert_eq!(tr2.snapshot.phase, SessionPhase::Idle);
        let Some(SessionPersistOp::Finalize {
            outcome,
            final_progress,
            steps,
            ..
        }) = tr2.persist_ops.first()
        else {
            panic!("expected Finalize op");
        };
        assert_eq!(*outcome, SessionTerminalKind::Completed);
        assert_eq!(*final_progress, spec.max_progress);
        assert!(
            steps
                .last()
                .is_some_and(|s| s.is_terminal && s.terminal_inferred)
        );
    }

    #[test]
    fn craft_log_confirmed_physically_terminal_in_suspended_respects_priority_one() {
        let spec = test_spec();
        let st_prev = mk_state(&spec, 13, 9_500, 12_000, 30, 40);
        let st_mid = mk_state(&spec, 14, 11_000, 12_000, 20, 40);

        // Case 1: progress >= max_progress directly in Suspended -> Completed (even without casting)
        let mut m_done = CraftSessionMachine::new();
        let _ = activate_at(&mut m_done, &spec, st_prev, st_mid);
        m_done.step(
            SessionInput::FrameClosed {
                had_recent_casting: false,
                last_top1: None,
                craft_log_confirmed: false,
            },
            1_500,
            1_001,
        );
        m_done.active.as_mut().unwrap().pending.state.progress = spec.max_progress;
        let tr_done = m_done.step(
            SessionInput::FrameClosed {
                had_recent_casting: false,
                last_top1: None,
                craft_log_confirmed: true,
            },
            2_000,
            1_002,
        );
        assert_eq!(tr_done.snapshot.phase, SessionPhase::Idle);
        assert!(matches!(
            tr_done.persist_ops.as_slice(),
            [SessionPersistOp::Finalize {
                outcome: SessionTerminalKind::Completed,
                ..
            }]
        ));

        // Case 2: durability == 0 directly in Suspended -> Broken (even without casting)
        let mut m_brk = CraftSessionMachine::new();
        let _ = activate_at(&mut m_brk, &spec, st_prev, st_mid);
        m_brk.step(
            SessionInput::FrameClosed {
                had_recent_casting: false,
                last_top1: None,
                craft_log_confirmed: false,
            },
            1_500,
            1_001,
        );
        m_brk.active.as_mut().unwrap().pending.state.durability = 0;
        let tr_brk = m_brk.step(
            SessionInput::FrameClosed {
                had_recent_casting: false,
                last_top1: None,
                craft_log_confirmed: true,
            },
            2_000,
            1_002,
        );
        assert_eq!(tr_brk.snapshot.phase, SessionPhase::Idle);
        assert!(matches!(
            tr_brk.persist_ops.as_slice(),
            [SessionPersistOp::Finalize {
                outcome: SessionTerminalKind::Broken,
                ..
            }]
        ));
    }

    #[test]
    fn craft_log_confirmed_settles_staging_finalized_and_pending_terminal_immediately() {
        let spec = test_spec();

        // 1. Unstarted Crafting(!db_opened) -> Idle immediately on 1st confirmed frame (no casting -> 0 DB ops)
        let mut m_stg = CraftSessionMachine::new();
        m_stg.step(
            mk_open(&spec, mk_state(&spec, 1, 0, 0, 60, 764), true),
            1_000,
            1_000,
        );
        assert_eq!(m_stg.phase(), SessionPhase::Crafting);
        assert!(!m_stg.has_started());
        let tr_stg = m_stg.step(
            SessionInput::FrameClosed {
                had_recent_casting: false,
                last_top1: None,
                craft_log_confirmed: true,
            },
            1_500,
            1_001,
        );
        assert_eq!(tr_stg.snapshot.phase, SessionPhase::Idle);
        assert!(tr_stg.persist_ops.is_empty());

        // 2. Finalized -> Idle immediately on 1st confirmed frame
        let mut m_fin = CraftSessionMachine::new();
        let _ = activate_at(
            &mut m_fin,
            &spec,
            mk_state(&spec, 9, 7_500, 8_000, 30, 100),
            mk_state(&spec, 10, 9_000, 8_000, 20, 100),
        );
        let done_st = mk_state(&spec, 11, spec.max_progress, 8_000, 10, 100);
        m_fin.step(mk_open(&spec, done_st, false), 2_000, 1_002);
        m_fin.step(mk_open(&spec, done_st, false), 2_200, 1_002);
        assert_eq!(m_fin.phase(), SessionPhase::Finalized);
        let tr_fin = m_fin.step(
            SessionInput::FrameClosed {
                had_recent_casting: false,
                last_top1: None,
                craft_log_confirmed: true,
            },
            2_700,
            1_003,
        );
        assert_eq!(tr_fin.snapshot.phase, SessionPhase::Idle);
        assert!(tr_fin.persist_ops.is_empty());

        // 3. Crafting(db_opened == true, pending_terminal == true) -> Finalize(pt.kind) + Idle immediately
        let mut m_pt = CraftSessionMachine::new();
        let _ = activate_at(
            &mut m_pt,
            &spec,
            mk_state(&spec, 9, 7_500, 8_000, 20, 100),
            mk_state(&spec, 10, 9_000, 8_000, 10, 100),
        );
        let brk_st = mk_state(&spec, 11, 9_000, 8_000, 0, 100);
        m_pt.step(mk_open(&spec, brk_st, false), 2_000, 1_002);
        assert_eq!(m_pt.phase(), SessionPhase::Crafting);
        assert!(m_pt.has_pending_terminal());
        let tr_pt = m_pt.step(
            SessionInput::FrameClosed {
                had_recent_casting: false,
                last_top1: None,
                craft_log_confirmed: true,
            },
            2_500,
            1_002,
        );
        assert_eq!(tr_pt.snapshot.phase, SessionPhase::Idle);
        assert!(matches!(
            tr_pt.persist_ops.as_slice(),
            [SessionPersistOp::Finalize {
                outcome: SessionTerminalKind::Broken,
                ..
            }]
        ));
    }
}
