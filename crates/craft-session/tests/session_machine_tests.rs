use craft_session::{
    CraftSessionMachine, ExpertStateTracker, LimitsDecision, RecipeLimitsStabilizer,
    SESSION_SUSPEND_TIMEOUT_MS, SessionInput, SessionPersistOp, SessionPhase, SessionStepRecord,
    SessionTerminalKind,
};
use craft_sim::{
    ClosedInferMode, CraftCondition, CraftSessionOutcome, CrafterProfile, ExpertAction,
    ExpertRecipeSpec, ExpertSim, ExpertState, damaged_waterway_component_preset,
    infer_closed_session_outcome_with_mode,
};
use vision::{ObservedCraftingBuffs, SynthesisObservation, ValuePair};

fn test_profile() -> CrafterProfile {
    CrafterProfile {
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
    }
}

fn test_spec() -> ExpertRecipeSpec {
    let mut spec = damaged_waterway_component_preset(&test_profile());
    spec.max_progress = 12300;
    spec.max_quality = 2500;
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
    st.condition = CraftCondition::Normal;
    st
}

fn frame_open(
    spec: &ExpertRecipeSpec,
    state: ExpertState,
    inferred_action: Option<ExpertAction>,
    is_opening_frame: bool,
) -> SessionInput {
    SessionInput::FrameOpen {
        spec: spec.clone(),
        state,
        inferred_action,
        physics_residual_ok: true,
        top3: Vec::new(),
        winrate: None,
        mode: Some("auto".to_string()),
        speed_pref: Some(0.5),
        is_opening_frame,
    }
}

#[test]
fn t1_double_terminal_frame_never_spawns_zombie_in_progress_row() {
    let spec = test_spec();
    let mut m = CraftSessionMachine::new();
    let mut begins = 0usize;
    let mut finalizes = Vec::new();

    // Step 1 Staging
    let tr1 = m.step(
        frame_open(&spec, mk_state(&spec, 1, 0, 0, 60, 764), None, true),
        1_000,
        1_000,
    );
    assert_eq!(tr1.snapshot.phase, SessionPhase::Staging);
    assert!(tr1.persist_ops.is_empty());

    // Step 2 Active
    let tr2 = m.step(
        frame_open(
            &spec,
            mk_state(&spec, 2, 3000, 0, 50, 758),
            Some(ExpertAction::MuscleMemory),
            false,
        ),
        2_000,
        1_001,
    );
    assert_eq!(tr2.snapshot.phase, SessionPhase::Active);
    begins += tr2
        .persist_ops
        .iter()
        .filter(|op| matches!(op, SessionPersistOp::Begin { .. }))
        .count();
    assert_eq!(begins, 1);

    // 1st terminal frame -> PendingTerminal (no Finalize yet)
    let done_st = mk_state(&spec, 12, 12300, 2500, 20, 300);
    let tr_term1 = m.step(frame_open(&spec, done_st, None, false), 10_000, 1_010);
    assert_eq!(tr_term1.snapshot.phase, SessionPhase::PendingTerminal);
    assert!(tr_term1.persist_ops.is_empty());

    // 2nd confirming terminal frame -> Finalized + single Finalize(Completed)
    let tr_term2 = m.step(frame_open(&spec, done_st, None, false), 10_220, 1_010);
    assert_eq!(tr_term2.snapshot.phase, SessionPhase::Finalized);
    assert!(matches!(
        tr_term2.snapshot.finished_session,
        Some((CraftSessionOutcome::Completed, _))
    ));
    for op in &tr_term2.persist_ops {
        if let SessionPersistOp::Finalize { outcome, .. } = op {
            finalizes.push(*outcome);
        }
    }
    assert_eq!(finalizes, vec![SessionTerminalKind::Completed]);

    // 3rd & 4th repeated terminal frames while window stays open -> MUST be idempotent (ZERO DB ops!)
    for i in 0..3u64 {
        let tr_dup = m.step(
            frame_open(&spec, done_st, None, false),
            10_440 + i * 220,
            1_011,
        );
        assert_eq!(tr_dup.snapshot.phase, SessionPhase::Finalized);
        assert!(
            tr_dup.persist_ops.is_empty(),
            "repeated terminal frame must NEVER emit Begin or Finalize"
        );
    }

    // Window closes (2 frames) -> cleanly returns to Idle with zero extra DB ops
    let tr_c1 = m.step(
        SessionInput::FrameClosed {
            had_recent_casting: false,
            last_top1: None,
        },
        11_200,
        1_012,
    );
    assert!(tr_c1.persist_ops.is_empty());
    let tr_c2 = m.step(
        SessionInput::FrameClosed {
            had_recent_casting: false,
            last_top1: None,
        },
        11_420,
        1_012,
    );
    assert_eq!(tr_c2.snapshot.phase, SessionPhase::Idle);
    assert!(tr_c2.persist_ops.is_empty());
    assert_eq!(begins, 1);
    assert_eq!(finalizes.len(), 1);
}

#[test]
fn t2_single_frame_fake_break_30_to_0_is_blocked_physically() {
    let spec = test_spec();
    let mut tracker = ExpertStateTracker::new(spec.clone());
    let mut machine = CraftSessionMachine::new();

    // Open step #1 -> step #25 at 30/60 durability
    let obs1 = SynthesisObservation {
        window_open: true,
        step: Some(1),
        durability: Some(ValuePair::new(60, 60)),
        progress: Some(ValuePair::new(0, 12300)),
        quality: Some(ValuePair::new(0, 2500)),
        cp: Some(ValuePair::new(764, 764)),
        condition: Some(CraftCondition::Normal),
        crafter_level: Some(100),
        observed_buffs: Some(ObservedCraftingBuffs::confirmed_empty()),
        confidence: 0.99,
    };
    tracker.ingest_observation(&obs1);
    machine.step(
        frame_open(&spec, *tracker.state(), None, true),
        1_000,
        1_000,
    );

    // Jump into step #25 with 30/60 durability via 2-frame jump confirmation
    let obs25 = SynthesisObservation {
        step: Some(25),
        durability: Some(ValuePair::new(30, 60)),
        progress: Some(ValuePair::new(9000, 12300)),
        quality: Some(ValuePair::new(2200, 2500)),
        cp: Some(ValuePair::new(320, 764)),
        observed_buffs: None,
        ..obs1.clone()
    };
    tracker.ingest_observation(&obs25);
    tracker.ingest_observation(&obs25);
    assert_eq!(tracker.state().step, 25);
    assert_eq!(tracker.state().durability, 30);

    let tr_act = machine.step(
        frame_open(&spec, *tracker.state(), None, false),
        2_000,
        1_002,
    );
    assert_eq!(tr_act.snapshot.phase, SessionPhase::Active);
    let sid = tr_act
        .snapshot
        .session_id
        .clone()
        .expect("active session id");
    tracker.set_session_active(true);

    // Inject 1 frame OCR misread: step #25 (or #26) reads durability 0/60!
    let obs_fake_break = SynthesisObservation {
        step: Some(25),
        durability: Some(ValuePair::new(0, 60)),
        ..obs25.clone()
    };
    tracker.ingest_observation(&obs_fake_break);
    assert_eq!(
        tracker.state().durability,
        30,
        "same-step 30/60 -> 0/60 must be physically rejected"
    );

    let obs_fake_break_next_step = SynthesisObservation {
        step: Some(26),
        durability: Some(ValuePair::new(0, 60)),
        ..obs25.clone()
    };
    tracker.ingest_observation(&obs_fake_break_next_step);
    assert_eq!(
        tracker.state().durability,
        30,
        "single-step 30/60 -> 0/60 drop (> 20) must be physically rejected"
    );

    // Even feeding raw 0/60 directly to CraftSessionMachine must be rejected by defense-in-depth!
    let raw_fake_st = mk_state(&spec, 26, 9000, 2200, 0, 320);
    let tr_fake = machine.step(frame_open(&spec, raw_fake_st, None, false), 2_220, 1_002);
    assert_eq!(tr_fake.snapshot.phase, SessionPhase::Active);
    assert_eq!(tr_fake.snapshot.session_id.as_deref(), Some(sid.as_str()));

    // Recover real 30/60 -> advance to step #27 with 20/60 -> same session_id, zero Broken split
    let obs27 = SynthesisObservation {
        step: Some(27),
        durability: Some(ValuePair::new(20, 60)),
        progress: Some(ValuePair::new(10500, 12300)),
        cp: Some(ValuePair::new(300, 764)),
        ..obs25
    };
    tracker.ingest_observation(&obs27);
    assert_eq!(tracker.state().durability, 20);
    let tr27 = machine.step(
        frame_open(&spec, *tracker.state(), None, false),
        3_000,
        1_003,
    );
    assert_eq!(tr27.snapshot.phase, SessionPhase::Active);
    assert_eq!(tr27.snapshot.session_id.as_deref(), Some(sid.as_str()));
    assert!(
        !tr27
            .persist_ops
            .iter()
            .any(|op| matches!(op, SessionPersistOp::Finalize { .. }))
    );
}

#[test]
fn t3_mid_craft_recipe_limit_jitter_12300_to_32300_is_locked() {
    let spec = test_spec();
    let mut stab = RecipeLimitsStabilizer::new();
    let mut tracker = ExpertStateTracker::new(spec.clone());

    let true_limits = (12300, 2500, 60);
    assert_eq!(
        stab.observe(Some(true_limits)),
        LimitsDecision::Switch {
            limits: true_limits,
            is_initial: true
        }
    );

    // Start craft and build a buff (Muscle Memory)
    let obs1 = SynthesisObservation {
        window_open: true,
        step: Some(1),
        durability: Some(ValuePair::new(60, 60)),
        progress: Some(ValuePair::new(0, 12300)),
        quality: Some(ValuePair::new(0, 2500)),
        cp: Some(ValuePair::new(764, 764)),
        condition: Some(CraftCondition::Normal),
        crafter_level: Some(100),
        observed_buffs: Some(ObservedCraftingBuffs::confirmed_empty()),
        confidence: 0.99,
    };
    tracker.ingest_observation(&obs1);

    let obs2 = SynthesisObservation {
        step: Some(2),
        durability: Some(ValuePair::new(50, 60)),
        progress: Some(ValuePair::new(4500, 12300)),
        cp: Some(ValuePair::new(758, 764)),
        observed_buffs: Some(ObservedCraftingBuffs {
            muscle_memory: 5,
            confidence: 0.98,
            ..Default::default()
        }),
        ..obs1.clone()
    };
    tracker.ingest_observation(&obs2);
    assert_eq!(tracker.state().buffs.muscle_memory, 5);

    // Lock active craft limits!
    stab.lock();
    tracker.set_session_active(true);

    // Feed 5 consecutive frames where OCR misreads max_progress 12300 -> 32300
    for i in 0..5 {
        let dec = stab.observe_with_opening(Some((32300, 2500, 60)), false);
        assert_eq!(
            dec,
            LimitsDecision::Keep {
                limits: true_limits
            },
            "locked stabilizer must keep true limits on jitter frame {i}"
        );
        let jitter_obs = SynthesisObservation {
            step: Some(2),
            progress: Some(ValuePair::new(4500, 32300)),
            ..obs2.clone()
        };
        let sanitized = tracker.sanitize_observation(&jitter_obs);
        assert_eq!(sanitized.progress.unwrap().max, 12300);
        tracker.ingest_observation(&jitter_obs);
        assert_eq!(tracker.spec().max_progress, 12300);
        assert_eq!(
            tracker.state().buffs.muscle_memory,
            5,
            "active buffs must NEVER be reset by recipe-limit OCR jitter"
        );
    }
}

#[test]
fn t4_step_jump_6_to_62_to_7_and_11_to_61_to_12_blocked_without_rollback() {
    let spec = test_spec();
    let mut tracker = ExpertStateTracker::new(spec);
    let base_obs = SynthesisObservation {
        window_open: true,
        step: Some(1),
        durability: Some(ValuePair::new(60, 60)),
        progress: Some(ValuePair::new(0, 12300)),
        quality: Some(ValuePair::new(0, 2500)),
        cp: Some(ValuePair::new(764, 764)),
        condition: Some(CraftCondition::Normal),
        crafter_level: Some(100),
        observed_buffs: None,
        confidence: 0.98,
    };
    tracker.ingest_observation(&base_obs);
    tracker.set_session_active(true);

    // Advance smoothly to step 6
    for s in 2..=6u16 {
        tracker.ingest_observation(&SynthesisObservation {
            step: Some(s),
            durability: Some(ValuePair::new(60 - u32::from(s - 1) * 5, 60)),
            progress: Some(ValuePair::new(u32::from(s - 1) * 1000, 12300)),
            cp: Some(ValuePair::new(764 - u32::from(s - 1) * 10, 764)),
            ..base_obs.clone()
        });
    }
    assert_eq!(tracker.state().step, 6);

    // Single-frame jump 6 -> 62 MUST be blocked!
    tracker.ingest_observation(&SynthesisObservation {
        step: Some(62),
        durability: Some(ValuePair::new(35, 60)),
        progress: Some(ValuePair::new(5000, 12300)),
        cp: Some(ValuePair::new(714, 764)),
        ..base_obs.clone()
    });
    assert_eq!(tracker.state().step, 6, "6 -> 62 single-frame jump blocked");

    // Next frame 7 advances normally without any rollback!
    tracker.ingest_observation(&SynthesisObservation {
        step: Some(7),
        durability: Some(ValuePair::new(30, 60)),
        progress: Some(ValuePair::new(6000, 12300)),
        cp: Some(ValuePair::new(704, 764)),
        ..base_obs.clone()
    });
    assert_eq!(tracker.state().step, 7);

    // Advance to step 11
    for s in 8..=11u16 {
        tracker.ingest_observation(&SynthesisObservation {
            step: Some(s),
            durability: Some(ValuePair::new(30, 60)),
            progress: Some(ValuePair::new(6000 + u32::from(s - 7) * 500, 12300)),
            cp: Some(ValuePair::new(704 - u32::from(s - 7) * 10, 764)),
            ..base_obs.clone()
        });
    }
    assert_eq!(tracker.state().step, 11);

    // Single-frame jump 11 -> 61 MUST be blocked, then 12 advances cleanly!
    tracker.ingest_observation(&SynthesisObservation {
        step: Some(61),
        durability: Some(ValuePair::new(30, 60)),
        progress: Some(ValuePair::new(8000, 12300)),
        cp: Some(ValuePair::new(664, 764)),
        ..base_obs.clone()
    });
    assert_eq!(tracker.state().step, 11);

    // Also single-frame backward glitch 11 -> 2 MUST be clamped to 11!
    tracker.ingest_observation(&SynthesisObservation {
        step: Some(2),
        durability: Some(ValuePair::new(30, 60)),
        progress: Some(ValuePair::new(8000, 12300)),
        cp: Some(ValuePair::new(664, 764)),
        ..base_obs.clone()
    });
    assert_eq!(tracker.state().step, 11);

    tracker.ingest_observation(&SynthesisObservation {
        step: Some(12),
        durability: Some(ValuePair::new(25, 60)),
        progress: Some(ValuePair::new(8500, 12300)),
        cp: Some(ValuePair::new(654, 764)),
        ..base_obs
    });
    assert_eq!(tracker.state().step, 12);
}

#[test]
fn t5_zero_cp_finisher_close_window_infers_completed_after_suspend_timeout() {
    let spec = test_spec();
    // 11000/12300: BasicSynthesis (0 CP, 100% rate) gains 1500 * 1.2 = 1800 >= 1300 remaining!
    let pre_finish = mk_state(&spec, 14, 11000, 2500, 20, 0);
    assert!(ExpertSim::is_legal(
        &pre_finish,
        &spec,
        ExpertAction::BasicSynthesis
    ));
    assert!(ExpertSim::progress_gain(&pre_finish, &spec, ExpertAction::BasicSynthesis) >= 1300);

    // Direct check: without casting signal on AfterSuspendTimeout, MUST infer Completed
    let (out, fin_st) = infer_closed_session_outcome_with_mode(
        &pre_finish,
        &spec,
        None,
        ClosedInferMode::AfterSuspendTimeout,
    );
    assert_eq!(out, CraftSessionOutcome::Completed);
    assert_eq!(fin_st.unwrap().progress, spec.max_progress);

    // Also verify: without casting signal, low durability (10) NOT in lethal finish range MUST NOT guess Failed!
    let low_dur_not_lethal = mk_state(&spec, 5, 3000, 500, 10, 200);
    let (out_low, _) = infer_closed_session_outcome_with_mode(
        &low_dur_not_lethal,
        &spec,
        None,
        ClosedInferMode::AfterSuspendTimeout,
    );
    assert_eq!(
        out_low,
        CraftSessionOutcome::AbortedOrUnknown,
        "must never guess Broken solely from durability <= 10 without casting signal"
    );

    // Full state machine path: Active at 11000/12300 -> close window with had_recent_casting=false -> timeout -> Completed!
    let mut m = CraftSessionMachine::new();
    m.step(frame_open(&spec, pre_finish, None, false), 1_000, 1_000);
    assert_eq!(m.phase(), SessionPhase::Active);

    // Closed frames during grace window stay Suspended
    for i in 0..3u64 {
        let tr = m.step(
            SessionInput::FrameClosed {
                had_recent_casting: false,
                last_top1: Some(ExpertAction::BasicSynthesis),
            },
            2_000 + i * 500,
            1_002,
        );
        assert_eq!(tr.snapshot.phase, SessionPhase::Suspended);
        assert!(tr.persist_ops.is_empty());
    }

    // Timeout at +10_000ms -> Finalize(Completed) with progress == 12300!
    let tr_done = m.step(
        SessionInput::FrameClosed {
            had_recent_casting: false,
            last_top1: Some(ExpertAction::BasicSynthesis),
        },
        2_000 + SESSION_SUSPEND_TIMEOUT_MS,
        1_012,
    );
    assert_eq!(tr_done.snapshot.phase, SessionPhase::Idle);
    assert!(matches!(
        tr_done.persist_ops.as_slice(),
        [SessionPersistOp::Finalize {
            outcome: SessionTerminalKind::Completed,
            final_progress: 12300,
            ..
        }]
    ));
}

#[test]
fn t6_window_drag_8s_suspend_and_seamless_resume_zero_split() {
    let spec = test_spec();
    let mut m = CraftSessionMachine::new();

    let tr_act = m.step(
        frame_open(&spec, mk_state(&spec, 5, 4500, 800, 40, 500), None, false),
        1_000,
        1_000,
    );
    let sid = tr_act.snapshot.session_id.expect("session_id");
    assert_eq!(tr_act.snapshot.phase, SessionPhase::Active);

    // 8 seconds of window loss (dragging / scaling): stays Suspended with zero Finalize!
    for sec in 0..=8u64 {
        let tr = m.step(
            SessionInput::FrameClosed {
                had_recent_casting: false,
                last_top1: None,
            },
            2_000 + sec * 1_000,
            1_002 + sec as i64,
        );
        assert_eq!(tr.snapshot.phase, SessionPhase::Suspended);
        assert_eq!(tr.snapshot.session_id.as_deref(), Some(sid.as_str()));
        assert!(tr.persist_ops.is_empty());
    }

    // Window reappears at 8.5s on step 6 -> seamlessly resumes exact same session_id!
    let tr_res = m.step(
        frame_open(&spec, mk_state(&spec, 6, 6000, 800, 30, 480), None, false),
        10_500,
        1_011,
    );
    assert_eq!(tr_res.snapshot.phase, SessionPhase::Active);
    assert_eq!(tr_res.snapshot.session_id.as_deref(), Some(sid.as_str()));
    assert!(matches!(
        tr_res.persist_ops.as_slice(),
        [SessionPersistOp::UpsertStep { session_id, total_steps: 6, .. }] if session_id == &sid
    ));
}

#[test]
fn t7_machine_resume_from_persisted_session_continues_without_split() {
    let spec = test_spec();
    let mut m = CraftSessionMachine::new();
    let prior = vec![SessionStepRecord {
        step: 12,
        dt_ms: 24_000,
        condition: CraftCondition::Normal,
        progress: 7500,
        quality: 1500,
        durability: 30,
        cp: 380,
        buffs: craft_sim::ExpertBuffs::default(),
        steady_hand_left: 0,
        sturdy_streak: 0,
        physics_residual_ok: true,
        inferred_action: None,
        mode: Some("auto".to_string()),
        speed_pref: Some(0.5),
        top3: Vec::new(),
        winrate: Some(0.85),
    }];
    let st15 = mk_state(&spec, 15, 9500, 2100, 20, 260);
    let tr_res = m.resume_from_persisted(
        "craft_persisted_001".to_string(),
        1_000,
        spec.clone(),
        st15,
        prior,
    );
    assert_eq!(tr_res.snapshot.phase, SessionPhase::Active);
    assert_eq!(
        tr_res.snapshot.session_id.as_deref(),
        Some("craft_persisted_001")
    );
    assert!(matches!(
        tr_res.persist_ops.as_slice(),
        [SessionPersistOp::Resume { session_id, total_steps: 15, .. }] if session_id == "craft_persisted_001"
    ));

    // Also verify cold-start mid-craft join from Idle sets `allow_db_resume: true`
    let mut m2 = CraftSessionMachine::new();
    let tr_join = m2.step(frame_open(&spec, st15, None, false), 50_000, 1_050);
    assert!(matches!(
        tr_join.persist_ops.as_slice(),
        [SessionPersistOp::Begin {
            allow_db_resume: true,
            total_steps: 15,
            ..
        }]
    ));
}

#[test]
fn t8_disconnect_finalizes_active_or_suspended_session_immediately() {
    let spec = test_spec();
    let mut m = CraftSessionMachine::new();

    let tr_act = m.step(
        frame_open(&spec, mk_state(&spec, 4, 3000, 500, 40, 600), None, false),
        1_000,
        1_000,
    );
    let sid = tr_act.snapshot.session_id.expect("sid");
    assert_eq!(m.phase(), SessionPhase::Active);

    let tr_disc = m.step(SessionInput::Disconnect, 2_000, 1_002);
    assert_eq!(tr_disc.snapshot.phase, SessionPhase::Idle);
    assert!(tr_disc.snapshot.session_id.is_none());
    assert!(matches!(
        tr_disc.persist_ops.as_slice(),
        [SessionPersistOp::Finalize {
            session_id,
            outcome: SessionTerminalKind::Aborted,
            ..
        }] if session_id == &sid
    ));
}

#[test]
fn t9_empty_open_close_craft_window_emits_zero_db_ops() {
    let spec = test_spec();
    let mut m = CraftSessionMachine::new();

    let tr1 = m.step(
        frame_open(&spec, mk_state(&spec, 1, 0, 0, 60, 764), None, true),
        1_000,
        1_000,
    );
    assert_eq!(tr1.snapshot.phase, SessionPhase::Staging);
    assert!(tr1.persist_ops.is_empty());

    for i in 0..3u64 {
        let tr = m.step(
            SessionInput::FrameClosed {
                had_recent_casting: false,
                last_top1: None,
            },
            2_000 + i * 220,
            1_002,
        );
        assert!(tr.persist_ops.is_empty());
    }
    assert_eq!(m.phase(), SessionPhase::Idle);
}
