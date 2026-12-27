//! Single-source-of-truth, purely synchronous, zero-I/O crafting session lifecycle state machine.
//!
//! Eliminates split shadow states between capture runtime, UI main thread, and SQLite `history.db`.
//! Every state transition is a pure function of `(SessionInput, now_ms, now_secs)` producing an
//! immutable [`SessionSnapshot`] (projected directly by UI) and an ordered [`Vec<SessionPersistOp>`]
//! (executed directly against `HistoryDb`).

use craft_sim::{
    ClosedInferMode, CraftCondition, CraftSessionOutcome, ExpertAction, ExpertBuffs,
    ExpertRecipeSpec, ExpertState, infer_closed_session_outcome_with_mode, terminal_winrate,
};
use serde::{Deserialize, Serialize};

/// Consecutive closed-window frames before discarding an unstarted `Staging` window
/// or triggering immediate strong-casting close inference.
pub const SESSION_CLOSED_CLEAR_STREAK: u8 = 3;

/// Consecutive closed-window frames before transitioning `Finalized -> Idle`.
pub const SESSION_FINALIZED_CLOSE_STREAK: u8 = 2;

/// Default grace period (ms) for `Suspended` state while waiting for a temporarily hidden/dragged
/// synthesis window to reappear without splitting the craft or marking it aborted prematurely.
pub const SESSION_SUSPEND_TIMEOUT_MS: u64 = 10_000;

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

/// Canonical deduplication key for recorded crafting steps.
pub type SessionStepKey = (
    u16,
    u32,
    u32,
    u16,
    u16,
    CraftCondition,
    u64,
    Option<ExpertAction>,
);

/// Authoritative phase of the single-source-of-truth crafting session state machine.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SessionPhase {
    /// No active crafting window or session; DB guaranteed to have no `in_progress` row.
    #[default]
    Idle,
    /// Synthesis window opened at step #1, player has not executed any crafting action yet
    /// (buffered in memory only; zero DB rows created).
    Staging,
    /// Craft is actively underway; exactly one `in_progress` DB row matches `session_id`.
    Active,
    /// First physically valid terminal frame observed (`progress >= max_progress` or
    /// `durability == 0 && prev_dur <= 20`); awaiting 2nd confirming frame or window close.
    PendingTerminal,
    /// Synthesis window temporarily lost during an active craft (e.g. dragging, scaling, Alt+Tab);
    /// UI explicitly renders "挂起 · 等待制作窗 (#N)" in lockstep with DB `in_progress`.
    Suspended,
    /// Craft finalized inside an open window (or just completed); locked idempotently so
    /// repeated terminal frames can NEVER spawn a second zombie `in_progress` row.
    Finalized,
}

impl SessionPhase {
    pub const fn is_active_like(self) -> bool {
        matches!(self, Self::Active | Self::PendingTerminal | Self::Suspended)
    }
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
    pub step: u16,
    pub dt_ms: u32,
    pub condition: CraftCondition,
    pub progress: u32,
    pub quality: u32,
    pub durability: u16,
    pub cp: u16,
    pub buffs: ExpertBuffs,
    pub steady_hand_left: u8,
    pub sturdy_streak: u8,
    pub physics_residual_ok: bool,
    pub inferred_action: Option<ExpertAction>,
    pub mode: Option<String>,
    pub speed_pref: Option<f32>,
    pub top3: Vec<SessionTopAction>,
    pub winrate: Option<f32>,
}

/// Opening state baseline captured when a synthesis window first appears at step #1.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CraftOpeningBaseline {
    pub progress: u32,
    pub quality: u32,
    pub durability: u16,
    pub cp: u16,
    pub active_buffs_mask: u64,
}

impl CraftOpeningBaseline {
    pub fn from_state(st: &ExpertState) -> Self {
        Self {
            progress: st.progress,
            quality: st.quality,
            durability: st.durability,
            cp: st.cp,
            active_buffs_mask: encode_active_buffs_mask(&st.buffs, st.steady_hand_left),
        }
    }

    pub fn sync_opening_full_cp(&mut self, st: &ExpertState, spec: &ExpertRecipeSpec) {
        if st.step <= 1 && st.cp == spec.max_cp {
            self.cp = st.cp;
        }
    }
}

/// Returns `true` iff the player has genuinely started crafting (executed at least one
/// crafting action, joined mid-craft at `step >= 2` with consistent non-opening state,
/// or activated a 0-step specialist buff relative to the opening baseline).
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

    if st.step <= 1 {
        if active_buffs != 0 && baseline.is_none_or(|b| active_buffs != b.active_buffs_mask) {
            return true;
        }
        return false;
    }

    if st.is_terminal(spec)
        || st.progress > 0
        || (spec.max_durability > 0 && st.durability < spec.max_durability)
        || active_buffs != 0
    {
        return true;
    }
    match baseline {
        None => true,
        Some(base) => {
            st.progress > base.progress
                || st.quality > base.quality
                || st.durability < base.durability
                || (st.cp < base.cp && st.cp < spec.max_cp)
                || active_buffs != base.active_buffs_mask
        }
    }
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

/// Event fed into [`CraftSessionMachine::step`].
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone)]
pub enum SessionInput {
    /// A settled, non-glitched open synthesis window frame.
    FrameOpen {
        spec: ExpertRecipeSpec,
        state: ExpertState,
        inferred_action: Option<ExpertAction>,
        physics_residual_ok: bool,
        top3: Vec<SessionTopAction>,
        winrate: Option<f32>,
        mode: Option<String>,
        speed_pref: Option<f32>,
        /// True when the raw sanitized observation shows step==1, prog==0, dur==max_dur.
        is_opening_frame: bool,
    },
    /// A closed synthesis window frame.
    FrameClosed {
        had_recent_casting: bool,
        last_top1: Option<ExpertAction>,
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
    /// Open a new `in_progress` row (or attempt SQLite resume first when `allow_db_resume` is true).
    Begin {
        session_id: String,
        started_at: i64,
        spec: ExpertRecipeSpec,
        steps: Vec<SessionStepRecord>,
        final_progress: u32,
        final_quality: u32,
        total_steps: u16,
        allow_db_resume: bool,
    },
    /// Persist incremental step updates onto the currently active `in_progress` row.
    UpsertStep {
        session_id: String,
        steps: Vec<SessionStepRecord>,
        final_progress: u32,
        final_quality: u32,
        total_steps: u16,
    },
    /// Explicitly reopen an existing session row by ID.
    Resume {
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
#[derive(Debug, Clone, PartialEq)]
pub struct SessionSnapshot {
    pub phase: SessionPhase,
    pub session_id: Option<String>,
    pub spec: Option<ExpertRecipeSpec>,
    pub state: Option<ExpertState>,
    pub last_terminal_outcome: Option<SessionTerminalKind>,
    pub finished_session: Option<(CraftSessionOutcome, ExpertState)>,
    pub step_count: usize,
}

impl Default for SessionSnapshot {
    fn default() -> Self {
        Self {
            phase: SessionPhase::Idle,
            session_id: None,
            spec: None,
            state: None,
            last_terminal_outcome: None,
            finished_session: None,
            step_count: 0,
        }
    }
}

/// Output of a single deterministic transition of [`CraftSessionMachine`].
#[derive(Debug, Clone, PartialEq)]
pub struct SessionTransition {
    pub snapshot: SessionSnapshot,
    pub persist_ops: Vec<SessionPersistOp>,
    /// Whether recipe limits should be locked (true while `Active` / `PendingTerminal` / `Suspended`).
    pub lock_recipe_limits: bool,
}

#[derive(Debug, Clone)]
struct StagingState {
    started_at: i64,
    started_ms: u64,
    spec: ExpertRecipeSpec,
    baseline: CraftOpeningBaseline,
    last_state: ExpertState,
    steps: Vec<SessionStepRecord>,
    last_key: Option<SessionStepKey>,
    closed_streak: u8,
}

#[derive(Debug, Clone)]
struct ActiveState {
    session_id: String,
    started_ms: u64,
    spec: ExpertRecipeSpec,
    last_state: ExpertState,
    last_top1: Option<ExpertAction>,
    last_physics_ok: bool,
    steps: Vec<SessionStepRecord>,
    last_key: Option<SessionStepKey>,
    pending_terminal: Option<(SessionTerminalKind, ExpertState, SessionStepRecord)>,
    new_craft_streak: u8,
    closed_streak: u8,
    suspended_since_ms: Option<u64>,
}

#[derive(Debug, Clone)]
struct FinalizedState {
    outcome: SessionTerminalKind,
    spec: ExpertRecipeSpec,
    final_state: ExpertState,
    step_count: usize,
    closed_streak: u8,
}

/// Pure, synchronous, single-source-of-truth crafting session state machine.
#[derive(Debug, Clone)]
pub struct CraftSessionMachine {
    phase: SessionPhase,
    staging: Option<StagingState>,
    active: Option<ActiveState>,
    finalized: Option<FinalizedState>,
    suspend_timeout_ms: u64,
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
            staging: None,
            active: None,
            finalized: None,
            suspend_timeout_ms: SESSION_SUSPEND_TIMEOUT_MS,
            session_seq: 0,
            id_prefix: format!("craft_{:05}", std::process::id()),
        }
    }

    pub fn with_suspend_timeout_ms(mut self, timeout_ms: u64) -> Self {
        self.suspend_timeout_ms = timeout_ms.max(500);
        self
    }

    pub fn phase(&self) -> SessionPhase {
        self.phase
    }

    pub fn active_session_id(&self) -> Option<&str> {
        self.active.as_ref().map(|a| a.session_id.as_str())
    }

    /// Directly restore an existing persisted session (e.g. from SQLite after restart) into `Active`.
    pub fn resume_from_persisted(
        &mut self,
        session_id: String,
        started_ms: u64,
        spec: ExpertRecipeSpec,
        state: ExpertState,
        prior_steps: Vec<SessionStepRecord>,
    ) -> SessionTransition {
        let mut steps = prior_steps;
        let step_rec = build_step_record(
            &state,
            &spec,
            0,
            None,
            true,
            Vec::new(),
            terminal_winrate(&state, &spec),
            None,
            None,
        );
        upsert_step_in_vec(&mut steps, step_rec);
        let key = make_step_key(&state, None);
        let op = SessionPersistOp::Resume {
            session_id: session_id.clone(),
            steps: steps.clone(),
            final_progress: state.progress,
            final_quality: state.quality,
            total_steps: state.step,
        };
        self.staging = None;
        self.finalized = None;
        self.active = Some(ActiveState {
            session_id,
            started_ms,
            spec,
            last_state: state,
            last_top1: None,
            last_physics_ok: true,
            steps,
            last_key: Some(key),
            pending_terminal: None,
            new_craft_streak: 0,
            closed_streak: 0,
            suspended_since_ms: None,
        });
        self.phase = SessionPhase::Active;
        self.make_transition(vec![op], None)
    }

    fn next_session_id(&mut self, now_ms: u64) -> String {
        let seq = self.session_seq;
        self.session_seq = self.session_seq.wrapping_add(1);
        format!("{}_{now_ms:013}_{seq:04}", self.id_prefix)
    }

    fn make_transition(
        &self,
        persist_ops: Vec<SessionPersistOp>,
        finished_session: Option<(CraftSessionOutcome, ExpertState)>,
    ) -> SessionTransition {
        let snapshot = match self.phase {
            SessionPhase::Idle => SessionSnapshot {
                phase: SessionPhase::Idle,
                session_id: None,
                spec: None,
                state: None,
                last_terminal_outcome: None,
                finished_session,
                step_count: 0,
            },
            SessionPhase::Staging => {
                let stg = self.staging.as_ref();
                SessionSnapshot {
                    phase: SessionPhase::Staging,
                    session_id: None,
                    spec: stg.map(|s| s.spec.clone()),
                    state: stg.map(|s| s.last_state),
                    last_terminal_outcome: None,
                    finished_session,
                    step_count: stg.map_or(0, |s| s.steps.len()),
                }
            }
            SessionPhase::Active | SessionPhase::PendingTerminal | SessionPhase::Suspended => {
                let act = self.active.as_ref();
                SessionSnapshot {
                    phase: self.phase,
                    session_id: act.map(|a| a.session_id.clone()),
                    spec: act.map(|a| a.spec.clone()),
                    state: act.map(|a| {
                        a.pending_terminal
                            .as_ref()
                            .map_or(a.last_state, |(_, st, _)| *st)
                    }),
                    last_terminal_outcome: None,
                    finished_session,
                    step_count: act.map_or(0, |a| a.steps.len()),
                }
            }
            SessionPhase::Finalized => {
                let fin = self.finalized.as_ref();
                SessionSnapshot {
                    phase: SessionPhase::Finalized,
                    session_id: None,
                    spec: fin.map(|f| f.spec.clone()),
                    state: fin.map(|f| f.final_state),
                    last_terminal_outcome: fin.map(|f| f.outcome),
                    finished_session,
                    step_count: fin.map_or(0, |f| f.step_count),
                }
            }
        };
        SessionTransition {
            lock_recipe_limits: self.phase.is_active_like(),
            snapshot,
            persist_ops,
        }
    }

    /// Advance the state machine deterministically by one input event at `(now_ms, now_secs)`.
    pub fn step(&mut self, input: SessionInput, now_ms: u64, now_secs: i64) -> SessionTransition {
        match input {
            SessionInput::Reset => {
                self.phase = SessionPhase::Idle;
                self.staging = None;
                self.active = None;
                self.finalized = None;
                self.make_transition(Vec::new(), None)
            }
            SessionInput::Disconnect => self.handle_disconnect(now_secs),
            SessionInput::FrameClosed {
                had_recent_casting,
                last_top1,
            } => self.handle_frame_closed(had_recent_casting, last_top1, now_ms, now_secs),
            SessionInput::FrameOpen {
                spec,
                state,
                inferred_action,
                physics_residual_ok,
                top3,
                winrate,
                mode,
                speed_pref,
                is_opening_frame,
            } => self.handle_frame_open(
                OpenFrameArgs {
                    spec,
                    state,
                    inferred_action,
                    physics_residual_ok,
                    top3,
                    winrate,
                    mode,
                    speed_pref,
                    is_opening_frame,
                },
                now_ms,
                now_secs,
            ),
        }
    }

    fn handle_disconnect(&mut self, now_secs: i64) -> SessionTransition {
        self.staging = None;
        self.finalized = None;
        if let Some(mut act) = self.active.take() {
            let (outcome, final_state) = if let Some((kind, st, rec)) = act.pending_terminal.take()
            {
                upsert_step_in_vec(&mut act.steps, rec);
                (kind, st)
            } else {
                (SessionTerminalKind::Aborted, act.last_state)
            };
            let op = SessionPersistOp::Finalize {
                session_id: act.session_id,
                outcome,
                ended_at: now_secs,
                spec: act.spec,
                final_state,
                steps: act.steps,
                final_progress: final_state.progress,
                final_quality: final_state.quality,
                total_steps: final_state.step,
            };
            self.phase = SessionPhase::Idle;
            return self.make_transition(vec![op], Some((outcome.to_craft_outcome(), final_state)));
        }
        self.phase = SessionPhase::Idle;
        self.make_transition(Vec::new(), None)
    }

    fn handle_frame_closed(
        &mut self,
        had_recent_casting: bool,
        last_top1: Option<ExpertAction>,
        now_ms: u64,
        now_secs: i64,
    ) -> SessionTransition {
        match self.phase {
            SessionPhase::Idle => self.make_transition(Vec::new(), None),
            SessionPhase::Staging => {
                if let Some(ref mut stg) = self.staging {
                    stg.closed_streak = stg.closed_streak.saturating_add(1);
                    if stg.closed_streak >= SESSION_CLOSED_CLEAR_STREAK {
                        self.staging = None;
                        self.phase = SessionPhase::Idle;
                    }
                } else {
                    self.phase = SessionPhase::Idle;
                }
                self.make_transition(Vec::new(), None)
            }
            SessionPhase::Finalized => {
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
            SessionPhase::PendingTerminal => {
                // 1 frame physically valid terminal followed immediately by window close ->
                // finalize immediately and return to Idle!
                if let Some(mut act) = self.active.take() {
                    let (kind, final_st, rec) = act.pending_terminal.take().unwrap_or((
                        SessionTerminalKind::Aborted,
                        act.last_state,
                        {
                            build_step_record(
                                &act.last_state,
                                &act.spec,
                                now_ms
                                    .saturating_sub(act.started_ms)
                                    .min(u64::from(u32::MAX))
                                    as u32,
                                None,
                                act.last_physics_ok,
                                Vec::new(),
                                terminal_winrate(&act.last_state, &act.spec),
                                None,
                                None,
                            )
                        },
                    ));
                    upsert_step_in_vec(&mut act.steps, rec);
                    let op = SessionPersistOp::Finalize {
                        session_id: act.session_id,
                        outcome: kind,
                        ended_at: now_secs,
                        spec: act.spec,
                        final_state: final_st,
                        steps: act.steps,
                        final_progress: final_st.progress,
                        final_quality: final_st.quality,
                        total_steps: final_st.step,
                    };
                    self.phase = SessionPhase::Idle;
                    return self
                        .make_transition(vec![op], Some((kind.to_craft_outcome(), final_st)));
                }
                self.phase = SessionPhase::Idle;
                self.make_transition(Vec::new(), None)
            }
            SessionPhase::Active | SessionPhase::Suspended => {
                let Some(ref mut act) = self.active else {
                    self.phase = SessionPhase::Idle;
                    return self.make_transition(Vec::new(), None);
                };
                act.closed_streak = act.closed_streak.saturating_add(1);
                let suspended_since = *act.suspended_since_ms.get_or_insert(now_ms);
                let elapsed_ms = now_ms.saturating_sub(suspended_since);
                let eff_top1 = last_top1.or(act.last_top1);
                self.phase = SessionPhase::Suspended;

                // Wait for 3 consecutive closed frames before acting on strong casting signal
                if act.closed_streak >= SESSION_CLOSED_CLEAR_STREAK && had_recent_casting {
                    let (outcome, inferred_st) = infer_closed_session_outcome_with_mode(
                        &act.last_state,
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

                // Wait out suspend grace window (10s default) so dragging / scaling / Alt+Tab
                // seamlessly resumes the exact same craft with zero DB split!
                if elapsed_ms < self.suspend_timeout_ms {
                    return self.make_transition(Vec::new(), None);
                }

                // Grace window expired: run AfterSuspendTimeout inference (handles 0-CP finisher
                // at lethal range without ever guessing Broken from durability <= 10).
                let (outcome, inferred_st) = infer_closed_session_outcome_with_mode(
                    &act.last_state,
                    &act.spec,
                    eff_top1,
                    ClosedInferMode::AfterSuspendTimeout,
                );
                self.finalize_active_closed(outcome, inferred_st, eff_top1, now_ms, now_secs)
            }
        }
    }

    fn finalize_active_closed(
        &mut self,
        outcome: CraftSessionOutcome,
        inferred_st: Option<ExpertState>,
        inferred_action: Option<ExpertAction>,
        now_ms: u64,
        now_secs: i64,
    ) -> SessionTransition {
        let Some(mut act) = self.active.take() else {
            self.phase = SessionPhase::Idle;
            return self.make_transition(Vec::new(), None);
        };
        let final_st = inferred_st.unwrap_or(act.last_state);
        if matches!(
            outcome,
            CraftSessionOutcome::Completed | CraftSessionOutcome::Failed
        ) {
            let need_append = act.steps.last().is_none_or(|last| {
                last.step != final_st.step
                    || last.progress != final_st.progress
                    || last.quality != final_st.quality
            });
            if need_append {
                let dt_ms = now_ms
                    .saturating_sub(act.started_ms)
                    .min(u64::from(u32::MAX)) as u32;
                let term_rec = build_step_record(
                    &final_st,
                    &act.spec,
                    dt_ms,
                    inferred_action,
                    act.last_physics_ok,
                    Vec::new(),
                    terminal_winrate(&final_st, &act.spec),
                    None,
                    None,
                );
                upsert_step_in_vec(&mut act.steps, term_rec);
            }
        }
        let kind = match outcome {
            CraftSessionOutcome::Completed => SessionTerminalKind::Completed,
            CraftSessionOutcome::Failed => SessionTerminalKind::Broken,
            CraftSessionOutcome::AbortedOrUnknown => SessionTerminalKind::Aborted,
        };
        let op = SessionPersistOp::Finalize {
            session_id: act.session_id,
            outcome: kind,
            ended_at: now_secs,
            spec: act.spec,
            final_state: final_st,
            steps: act.steps,
            final_progress: final_st.progress,
            final_quality: final_st.quality,
            total_steps: final_st.step,
        };
        self.phase = SessionPhase::Idle;
        self.make_transition(vec![op], Some((outcome, final_st)))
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
                // Key anti-zombie invariant: while staying on the finished craft's terminal frame,
                // ignore all repeated frames idempotently (ZERO DB ops!).
                // Only a genuine fresh opening (`step == 1 && prog == 0 && dur == max_dur`) starts a new Staging session.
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
            SessionPhase::Staging => self.step_staging(args, now_ms, now_secs),
            SessionPhase::Active | SessionPhase::PendingTerminal | SessionPhase::Suspended => {
                self.step_active_family(args, is_opening, now_ms, now_secs)
            }
        }
    }

    fn start_from_idle(
        &mut self,
        args: OpenFrameArgs,
        now_ms: u64,
        now_secs: i64,
    ) -> SessionTransition {
        let started = has_craft_action_started(&args.state, &args.spec, args.inferred_action, None);
        if !started {
            let step_rec = build_step_record(
                &args.state,
                &args.spec,
                0,
                args.inferred_action,
                args.physics_residual_ok,
                args.top3,
                args.winrate,
                args.mode,
                args.speed_pref,
            );
            let key = make_step_key(&args.state, args.inferred_action);
            self.staging = Some(StagingState {
                started_at: now_secs,
                started_ms: now_ms,
                spec: args.spec,
                baseline: CraftOpeningBaseline::from_state(&args.state),
                last_state: args.state,
                steps: vec![step_rec],
                last_key: Some(key),
                closed_streak: 0,
            });
            self.phase = SessionPhase::Staging;
            return self.make_transition(Vec::new(), None);
        }

        // Mid-craft join (`step >= 2` or immediate action): open Active with `allow_db_resume = true`
        // so the persistence executor can seamlessly reopen a matching recent SQLite session!
        let session_id = self.next_session_id(now_ms);
        let top1 = args.top3.first().map(|t| t.action);
        let step_rec = build_step_record(
            &args.state,
            &args.spec,
            0,
            args.inferred_action,
            args.physics_residual_ok,
            args.top3,
            args.winrate,
            args.mode,
            args.speed_pref,
        );
        let key = make_step_key(&args.state, args.inferred_action);
        let allow_db_resume = args.state.step >= 2;
        let begin_op = SessionPersistOp::Begin {
            session_id: session_id.clone(),
            started_at: now_secs,
            spec: args.spec.clone(),
            steps: vec![step_rec.clone()],
            final_progress: args.state.progress,
            final_quality: args.state.quality,
            total_steps: args.state.step,
            allow_db_resume,
        };

        let pending_term = classify_terminal(&args.state, &args.spec, None)
            .map(|kind| (kind, args.state, step_rec.clone()));
        let next_phase = if pending_term.is_some() {
            SessionPhase::PendingTerminal
        } else {
            SessionPhase::Active
        };
        self.active = Some(ActiveState {
            session_id,
            started_ms: now_ms,
            spec: args.spec,
            last_state: args.state,
            last_top1: top1,
            last_physics_ok: args.physics_residual_ok,
            steps: vec![step_rec],
            last_key: Some(key),
            pending_terminal: pending_term,
            new_craft_streak: 0,
            closed_streak: 0,
            suspended_since_ms: None,
        });
        self.phase = next_phase;
        self.make_transition(vec![begin_op], None)
    }

    fn step_staging(
        &mut self,
        args: OpenFrameArgs,
        now_ms: u64,
        now_secs: i64,
    ) -> SessionTransition {
        let Some(ref mut stg) = self.staging else {
            self.phase = SessionPhase::Idle;
            return self.start_from_idle(args, now_ms, now_secs);
        };
        stg.closed_streak = 0;

        let prev_sig = recipe_sig(&stg.spec);
        let new_sig = recipe_sig(&args.spec);
        if prev_sig != new_sig && args.state.step <= 1 {
            // Recipe changed while still in Staging (no actions yet): reset staging baseline cleanly
            stg.started_at = now_secs;
            stg.started_ms = now_ms;
            stg.spec = args.spec.clone();
            stg.baseline = CraftOpeningBaseline::from_state(&args.state);
            stg.steps.clear();
            stg.last_key = None;
        }
        stg.spec = args.spec.clone();
        stg.baseline.sync_opening_full_cp(&args.state, &args.spec);
        stg.last_state = args.state;

        let started = has_craft_action_started(
            &args.state,
            &args.spec,
            args.inferred_action,
            Some(stg.baseline),
        );
        let key = make_step_key(&args.state, args.inferred_action);
        let dt_ms = now_ms
            .saturating_sub(stg.started_ms)
            .min(u64::from(u32::MAX)) as u32;
        let top1 = args.top3.first().map(|t| t.action);
        let step_rec = build_step_record(
            &args.state,
            &args.spec,
            dt_ms,
            args.inferred_action,
            args.physics_residual_ok,
            args.top3,
            args.winrate,
            args.mode,
            args.speed_pref,
        );

        if !started {
            if stg.last_key != Some(key) {
                stg.last_key = Some(key);
                upsert_step_in_vec(&mut stg.steps, step_rec);
            }
            return self.make_transition(Vec::new(), None);
        }

        // Transition Staging -> Active (or PendingTerminal if 1-shot craft completed immediately)
        let stg = self.staging.take().expect("staging present");
        let mut steps = stg.steps;
        upsert_step_in_vec(&mut steps, step_rec.clone());

        let session_id = self.next_session_id(now_ms);
        let begin_op = SessionPersistOp::Begin {
            session_id: session_id.clone(),
            started_at: stg.started_at,
            spec: args.spec.clone(),
            steps: steps.clone(),
            final_progress: args.state.progress,
            final_quality: args.state.quality,
            total_steps: args.state.step,
            allow_db_resume: false,
        };

        let pending_term = classify_terminal(&args.state, &args.spec, Some(&stg.last_state))
            .map(|kind| (kind, args.state, step_rec));
        let next_phase = if pending_term.is_some() {
            SessionPhase::PendingTerminal
        } else {
            SessionPhase::Active
        };
        self.active = Some(ActiveState {
            session_id,
            started_ms: stg.started_ms,
            spec: args.spec,
            last_state: args.state,
            last_top1: top1,
            last_physics_ok: args.physics_residual_ok,
            steps,
            last_key: Some(key),
            pending_terminal: pending_term,
            new_craft_streak: 0,
            closed_streak: 0,
            suspended_since_ms: None,
        });
        self.phase = next_phase;
        self.make_transition(vec![begin_op], None)
    }

    fn step_active_family(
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
        act.closed_streak = 0;
        act.suspended_since_ms = None;

        // 1. Check for genuine fresh new craft opening while Active/Suspended:
        //    - From `Suspended`, a genuine fresh opening (`step==1 && prog==0 && dur==max_dur`)
        //      means the previous craft ended while hidden -> finalize previous, start Staging.
        //    - From `Active`/`PendingTerminal`, require 2 consecutive opening frames so single-frame
        //      OCR glitches never split an active craft!
        if is_opening && (act.last_state.step > 1 || act.last_state.progress > 0) {
            act.new_craft_streak = act.new_craft_streak.saturating_add(1);
            if was_suspended || act.new_craft_streak >= 2 {
                let prev_last_top1 = act.last_top1;
                let (prev_outcome, inferred_st) = if was_suspended {
                    infer_closed_session_outcome_with_mode(
                        &act.last_state,
                        &act.spec,
                        prev_last_top1,
                        ClosedInferMode::AfterSuspendTimeout,
                    )
                } else {
                    (CraftSessionOutcome::AbortedOrUnknown, None)
                };
                let mut prev_tr = self.finalize_active_closed(
                    prev_outcome,
                    inferred_st,
                    prev_last_top1,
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
            // Wait for 2nd confirming frame before accepting mid-active restart
            return self.make_transition(Vec::new(), None);
        } else {
            act.new_craft_streak = 0;
        }

        // 2. Keep active spec synchronized (same locked limits; updates calibrated base efficiency / max_cp)
        act.spec = args.spec.clone();
        act.last_physics_ok = args.physics_residual_ok;
        if let Some(t1) = args.top3.first().map(|t| t.action) {
            act.last_top1 = Some(t1);
        }

        let dt_ms = now_ms
            .saturating_sub(act.started_ms)
            .min(u64::from(u32::MAX)) as u32;
        let step_rec = build_step_record(
            &args.state,
            &args.spec,
            dt_ms,
            args.inferred_action,
            args.physics_residual_ok,
            args.top3,
            args.winrate,
            args.mode,
            args.speed_pref,
        );

        // 3. Evaluate terminal state with physical invariant + 2-frame confirmation (`PendingTerminal`)
        let term_kind = classify_terminal(&args.state, &args.spec, Some(&act.last_state));
        if let Some(kind) = term_kind {
            if self.phase == SessionPhase::PendingTerminal
                && act
                    .pending_terminal
                    .as_ref()
                    .is_some_and(|(prev_k, _, _)| *prev_k == kind)
            {
                // 2nd confirming terminal frame -> Finalize once and lock in `Finalized`!
                let mut finished_act = self.active.take().expect("active present");
                upsert_step_in_vec(&mut finished_act.steps, step_rec);
                let step_count = finished_act.steps.len();
                let op = SessionPersistOp::Finalize {
                    session_id: finished_act.session_id,
                    outcome: kind,
                    ended_at: now_secs,
                    spec: finished_act.spec.clone(),
                    final_state: args.state,
                    steps: finished_act.steps,
                    final_progress: args.state.progress,
                    final_quality: args.state.quality,
                    total_steps: args.state.step,
                };
                self.finalized = Some(FinalizedState {
                    outcome: kind,
                    spec: finished_act.spec,
                    final_state: args.state,
                    step_count,
                    closed_streak: 0,
                });
                self.phase = SessionPhase::Finalized;
                return self.make_transition(vec![op], Some((kind.to_craft_outcome(), args.state)));
            }

            // 1st physically valid terminal frame -> enter `PendingTerminal` (no Finalize yet!)
            act.pending_terminal = Some((kind, args.state, step_rec));
            self.phase = SessionPhase::PendingTerminal;
            return self.make_transition(Vec::new(), None);
        }

        // Non-terminal frame: if we were in `PendingTerminal`, discard fake terminal and resume `Active`!
        act.pending_terminal = None;
        self.phase = SessionPhase::Active;

        // Defense-in-depth: ignore physically impossible fake break durability=0 in non-terminal path
        // (already filtered above) and advance authoritative state.
        act.last_state = args.state;
        let key = make_step_key(&args.state, args.inferred_action);
        if act.last_key == Some(key) {
            return self.make_transition(Vec::new(), None);
        }
        act.last_key = Some(key);
        upsert_step_in_vec(&mut act.steps, step_rec);

        let op = SessionPersistOp::UpsertStep {
            session_id: act.session_id.clone(),
            steps: act.steps.clone(),
            final_progress: args.state.progress,
            final_quality: args.state.quality,
            total_steps: args.state.step,
        };
        self.make_transition(vec![op], None)
    }
}

struct OpenFrameArgs {
    spec: ExpertRecipeSpec,
    state: ExpertState,
    inferred_action: Option<ExpertAction>,
    physics_residual_ok: bool,
    top3: Vec<SessionTopAction>,
    winrate: Option<f32>,
    mode: Option<String>,
    speed_pref: Option<f32>,
    is_opening_frame: bool,
}

fn recipe_sig(spec: &ExpertRecipeSpec) -> (Option<u32>, u32, u32, u16) {
    (
        spec.recipe_id,
        spec.max_progress,
        spec.max_quality,
        spec.max_durability,
    )
}

fn make_step_key(st: &ExpertState, inferred_action: Option<ExpertAction>) -> SessionStepKey {
    (
        st.step,
        st.progress,
        st.quality,
        st.durability,
        st.cp,
        st.condition,
        encode_active_buffs_mask(&st.buffs, st.steady_hand_left),
        inferred_action,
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

#[allow(clippy::too_many_arguments)]
fn build_step_record(
    st: &ExpertState,
    spec: &ExpertRecipeSpec,
    dt_ms: u32,
    inferred_action: Option<ExpertAction>,
    physics_residual_ok: bool,
    top3: Vec<SessionTopAction>,
    winrate: Option<f32>,
    mode: Option<String>,
    speed_pref: Option<f32>,
) -> SessionStepRecord {
    let eff_win = terminal_winrate(st, spec)
        .or(winrate)
        .or_else(|| top3.first().map(|a| a.winrate));
    SessionStepRecord {
        step: st.step,
        dt_ms,
        condition: st.condition,
        progress: st.progress,
        quality: st.quality,
        durability: st.durability,
        cp: st.cp,
        buffs: st.buffs,
        steady_hand_left: st.steady_hand_left,
        sturdy_streak: st.sturdy_streak,
        physics_residual_ok,
        inferred_action,
        mode,
        speed_pref,
        top3,
        winrate: eff_win,
    }
}

fn upsert_step_in_vec(steps: &mut Vec<SessionStepRecord>, rec: SessionStepRecord) {
    if let Some(last) = steps.last_mut()
        && last.step == rec.step
    {
        *last = rec;
    } else {
        steps.push(rec);
    }
}
