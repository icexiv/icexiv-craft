use craft_session::{
    ActionConfidence, CraftSessionMachine, ExpertStateTracker, LimitsDecision,
    RecipeLimitsStabilizer, SessionInput, SessionPersistOp, SessionPhase, SessionTerminalKind,
    SessionTopAction,
};
use craft_sim::{
    CraftCondition, CraftSessionOutcome, CrafterProfile, ExpertAction, ExpertRecipeSpec, ExpertSim,
    ExpertState, damaged_waterway_component_preset,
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
        inferred_action_confidence: inferred_action.map(|_| ActionConfidence::Exact),
        inferred_action_succeeded: inferred_action.map(|_| true),
        physics_residual_ok: true,
        top3: Vec::new(),
        winrate: None,
        root_u: None,
        root_est_steps: None,
        solve_ms: None,
        solve_sims: None,
        mode: Some("auto".to_string()),
        speed_pref: Some(0.5),
        is_opening_frame,
        is_transition: true,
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
            craft_log_confirmed: false,
        },
        11_200,
        1_012,
    );
    assert!(tr_c1.persist_ops.is_empty());
    let tr_c2 = m.step(
        SessionInput::FrameClosed {
            had_recent_casting: false,
            last_top1: None,
            craft_log_confirmed: false,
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
fn t5_closed_window_terminal_inference_requires_gcd_casting_signal() {
    let spec = test_spec();
    // 11000/12300: BasicSynthesis (0 CP, 100% rate) gains 1500 * 1.2 = 1800 >= 1300 remaining!
    let pre_finish = mk_state(&spec, 14, 11000, 2500, 20, 0);
    assert!(ExpertSim::is_legal(
        &pre_finish,
        &spec,
        ExpertAction::BasicSynthesis
    ));
    assert!(ExpertSim::progress_gain(&pre_finish, &spec, ExpertAction::BasicSynthesis) >= 1300);

    // Case A: WITHOUT casting signal, closing window at lethal range MUST NOT blind-guess Completed
    // and MUST stay Suspended indefinitely (even at +30s / +60s) without Aborted timeout!
    let mut m_no_gcd = CraftSessionMachine::new();
    let tr_start = m_no_gcd.step(frame_open(&spec, pre_finish, None, false), 1_000, 1_000);
    let sid_no_gcd = tr_start.snapshot.session_id.expect("session_id");
    assert_eq!(m_no_gcd.phase(), SessionPhase::Active);

    for (i, ts) in [2_000u64, 2_500, 3_000, 12_000, 32_000, 62_000]
        .into_iter()
        .enumerate()
    {
        let tr = m_no_gcd.step(
            SessionInput::FrameClosed {
                had_recent_casting: false,
                last_top1: Some(ExpertAction::BasicSynthesis),
                craft_log_confirmed: false,
            },
            ts,
            1_002 + i as i64 * 10,
        );
        assert_eq!(
            tr.snapshot.phase,
            SessionPhase::Suspended,
            "without casting signal, session must remain Suspended at ts={ts}"
        );
        assert_eq!(
            tr.snapshot.session_id.as_deref(),
            Some(sid_no_gcd.as_str()),
            "session_id must remain intact while Suspended"
        );
        assert!(tr.persist_ops.is_empty());
    }

    // Explicit Disconnect cleanly finalizes the Suspended craft as Aborted -> Idle
    let tr_abort = m_no_gcd.step(SessionInput::Disconnect, 63_000, 1_063);
    assert_eq!(tr_abort.snapshot.phase, SessionPhase::Idle);
    assert!(matches!(
        tr_abort.persist_ops.as_slice(),
        [SessionPersistOp::Finalize {
            outcome: SessionTerminalKind::Aborted,
            ..
        }]
    ));

    // Case B: WITH confirmed recent GCD casting signal + 3 closed frames at lethal range ->
    // appends `(s_last, BasicSynthesis, Guessed)` + standalone `is_terminal=true, terminal_inferred=true`!
    let mut m_gcd = CraftSessionMachine::new();
    m_gcd.step(frame_open(&spec, pre_finish, None, false), 1_000, 1_000);
    for i in 0..2u64 {
        let tr = m_gcd.step(
            SessionInput::FrameClosed {
                had_recent_casting: true,
                last_top1: Some(ExpertAction::BasicSynthesis),
                craft_log_confirmed: false,
            },
            2_000 + i * 220,
            1_002,
        );
        assert_eq!(tr.snapshot.phase, SessionPhase::Suspended);
        assert!(tr.persist_ops.is_empty());
    }
    let tr_done = m_gcd.step(
        SessionInput::FrameClosed {
            had_recent_casting: true,
            last_top1: Some(ExpertAction::BasicSynthesis),
            craft_log_confirmed: false,
        },
        2_440,
        1_002,
    );
    assert_eq!(tr_done.snapshot.phase, SessionPhase::Idle);
    let Some(SessionPersistOp::Finalize {
        outcome,
        final_progress,
        steps,
        ..
    }) = tr_done.persist_ops.first()
    else {
        panic!("expected Finalize op");
    };
    assert_eq!(*outcome, SessionTerminalKind::Completed);
    assert_eq!(*final_progress, 12300);
    assert_eq!(steps.len(), 2);
    assert_eq!(steps[0].seq, 1);
    assert_eq!(steps[0].step, 14);
    assert_eq!(steps[0].inferred_action, Some(ExpertAction::BasicSynthesis));
    assert_eq!(
        steps[0].inferred_action_confidence,
        Some(ActionConfidence::Guessed)
    );
    assert!(!steps[0].is_terminal);
    assert_eq!(steps[1].seq, 2);
    assert!(steps[1].is_terminal);
    assert!(steps[1].terminal_inferred);
    assert_eq!(steps[1].inferred_action, None);
    assert_eq!(steps[1].progress, 12300);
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
                craft_log_confirmed: false,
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
fn t7_mid_craft_join_starts_clean_new_session_without_implicit_stitching() {
    let spec = test_spec();
    let st15 = mk_state(&spec, 15, 9500, 2100, 20, 260);
    let mut m = CraftSessionMachine::new();
    let tr_join = m.step(frame_open(&spec, st15, None, false), 50_000, 1_050);
    assert_eq!(tr_join.snapshot.phase, SessionPhase::Active);
    assert!(matches!(
        tr_join.persist_ops.as_slice(),
        [SessionPersistOp::Begin {
            total_steps: 15,
            steps,
            ..
        }] if steps.is_empty()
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
                craft_log_confirmed: false,
            },
            2_000 + i * 220,
            1_002,
        );
        assert!(tr.persist_ops.is_empty());
    }
    assert_eq!(m.phase(), SessionPhase::Idle);
}

#[test]
fn t10_transition_alignment_zero_step_seq_idle_freeze_and_standalone_terminal() {
    let spec = test_spec();
    let mut m = CraftSessionMachine::new();

    let mk_top = |action: ExpertAction, winrate: f32| {
        vec![SessionTopAction {
            action,
            winrate,
            expected_quality: 2500,
            completion_prob: 0.99,
        }]
    };

    // 1. Open s_1 (step=1, Normal, top3=[QuickInnovation]) -> Staging (0 DB writes)
    let s1 = mk_state(&spec, 1, 0, 0, 60, 764);
    let tr1 = m.step(
        SessionInput::FrameOpen {
            spec: spec.clone(),
            state: s1,
            inferred_action: None,
            inferred_action_confidence: None,
            inferred_action_succeeded: None,
            physics_residual_ok: true,
            top3: mk_top(ExpertAction::QuickInnovation, 0.91),
            winrate: Some(0.91),
            root_u: Some(0.91),
            root_est_steps: Some(10.0),
            solve_ms: Some(12.5),
            solve_sims: Some(1200),
            mode: Some("auto".to_string()),
            speed_pref: Some(0.5),
            is_opening_frame: true,
            is_transition: false,
        },
        1_000,
        1_000,
    );
    assert_eq!(tr1.snapshot.phase, SessionPhase::Staging);
    assert!(tr1.persist_ops.is_empty());
    assert!(tr1.snapshot.committed_steps.is_empty());
    assert_eq!(
        tr1.snapshot.pending_state.as_ref().map(|p| p.state),
        Some(s1)
    );

    // 2. Idle OCR jitter on step=1 (`is_transition: false`) -> frozen, 0 DB writes, pending_state untouched!
    let mut s1_jitter = s1;
    s1_jitter.progress = 999;
    s1_jitter.durability = 55;
    let tr_jit = m.step(
        SessionInput::FrameOpen {
            spec: spec.clone(),
            state: s1_jitter,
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
            mode: Some("auto".to_string()),
            speed_pref: Some(0.5),
            is_opening_frame: false,
            is_transition: false,
        },
        1_250,
        1_000,
    );
    assert_eq!(tr_jit.snapshot.phase, SessionPhase::Staging);
    assert!(tr_jit.persist_ops.is_empty());
    assert_eq!(
        tr_jit
            .snapshot
            .pending_state
            .as_ref()
            .map(|p| p.state.progress),
        Some(0),
        "idle jitter must NEVER mutate frozen pending_state"
    );

    // 3. 0-step QuickInnovation at step=1 -> s_1' (step=1, innovation=1, top3=[Reflect]):
    //    Commits seq=1 with (step=1, s_1, top3_for_s1=[QuickInnovation], action=QuickInnovation, Exact)
    let mut s1_qi = s1;
    s1_qi.buffs.innovation = 1;
    s1_qi.buffs.quick_innovation_available = false;
    let tr_qi = m.step(
        SessionInput::FrameOpen {
            spec: spec.clone(),
            state: s1_qi,
            inferred_action: Some(ExpertAction::QuickInnovation),
            inferred_action_confidence: Some(ActionConfidence::Exact),
            inferred_action_succeeded: Some(true),
            physics_residual_ok: true,
            top3: mk_top(ExpertAction::Reflect, 0.93),
            winrate: Some(0.93),
            root_u: Some(0.93),
            root_est_steps: Some(9.0),
            solve_ms: Some(14.0),
            solve_sims: Some(1400),
            mode: Some("auto".to_string()),
            speed_pref: Some(0.5),
            is_opening_frame: false,
            is_transition: true,
        },
        2_000,
        1_001,
    );
    assert_eq!(tr_qi.snapshot.phase, SessionPhase::Active);
    assert_eq!(tr_qi.snapshot.committed_steps.len(), 1);
    let rec1 = &tr_qi.snapshot.committed_steps[0];
    assert_eq!(rec1.seq, 1);
    assert_eq!(rec1.step, 1);
    assert_eq!(rec1.buffs.innovation, 0, "seq=1 stores pre-action s_1");
    assert_eq!(rec1.top3[0].action, ExpertAction::QuickInnovation);
    assert_eq!(rec1.inferred_action, Some(ExpertAction::QuickInnovation));
    assert_eq!(
        rec1.inferred_action_confidence,
        Some(ActionConfidence::Exact)
    );
    assert!(!rec1.is_terminal);
    assert_eq!(
        tr_qi
            .snapshot
            .pending_state
            .as_ref()
            .map(|p| p.state.buffs.innovation),
        Some(1)
    );

    // 4. Reflect advances step=1 -> step=2 (Sturdy, quality=1500):
    //    Commits seq=2 with (step=1, s_1', top3_for_s1'=[Reflect], action=Reflect, Exact) — NEVER overwrites seq=1!
    let mut s2 = mk_state(&spec, 2, 0, 1500, 50, 758);
    s2.condition = CraftCondition::Sturdy;
    let tr_ref = m.step(
        SessionInput::FrameOpen {
            spec: spec.clone(),
            state: s2,
            inferred_action: Some(ExpertAction::Reflect),
            inferred_action_confidence: Some(ActionConfidence::Exact),
            inferred_action_succeeded: Some(true),
            physics_residual_ok: true,
            top3: mk_top(ExpertAction::BasicSynthesis, 0.96),
            winrate: Some(0.96),
            root_u: Some(0.96),
            root_est_steps: Some(1.0),
            solve_ms: Some(11.0),
            solve_sims: Some(1000),
            mode: Some("auto".to_string()),
            speed_pref: Some(0.5),
            is_opening_frame: false,
            is_transition: true,
        },
        4_000,
        1_003,
    );
    assert_eq!(tr_ref.snapshot.committed_steps.len(), 2);
    assert_eq!(tr_ref.snapshot.committed_steps[0].seq, 1);
    assert_eq!(tr_ref.snapshot.committed_steps[0].step, 1);
    assert_eq!(
        tr_ref.snapshot.committed_steps[0].inferred_action,
        Some(ExpertAction::QuickInnovation)
    );
    let rec2 = &tr_ref.snapshot.committed_steps[1];
    assert_eq!(rec2.seq, 2);
    assert_eq!(
        rec2.step, 1,
        "both 0-step and advancing action share craft_step=1 without overwriting"
    );
    assert_eq!(rec2.buffs.innovation, 1);
    assert_eq!(rec2.top3[0].action, ExpertAction::Reflect);
    assert_eq!(rec2.inferred_action, Some(ExpertAction::Reflect));

    // 5. Final action reaches terminal s_end (progress=12300, quality=2500) -> 2 frames confirm!
    let s_end = mk_state(&spec, 3, 12300, 2500, 40, 758);
    let tr_t1 = m.step(
        SessionInput::FrameOpen {
            spec: spec.clone(),
            state: s_end,
            inferred_action: Some(ExpertAction::BasicSynthesis),
            inferred_action_confidence: Some(ActionConfidence::Exact),
            inferred_action_succeeded: Some(true),
            physics_residual_ok: true,
            top3: Vec::new(),
            winrate: Some(1.0),
            root_u: Some(1.0),
            root_est_steps: Some(0.0),
            solve_ms: None,
            solve_sims: None,
            mode: Some("auto".to_string()),
            speed_pref: Some(0.5),
            is_opening_frame: false,
            is_transition: true,
        },
        6_000,
        1_005,
    );
    assert_eq!(tr_t1.snapshot.phase, SessionPhase::PendingTerminal);
    assert!(tr_t1.persist_ops.is_empty());

    let tr_t2 = m.step(
        SessionInput::FrameOpen {
            spec: spec.clone(),
            state: s_end,
            inferred_action: None,
            inferred_action_confidence: None,
            inferred_action_succeeded: None,
            physics_residual_ok: true,
            top3: Vec::new(),
            winrate: Some(1.0),
            root_u: Some(1.0),
            root_est_steps: Some(0.0),
            solve_ms: None,
            solve_sims: None,
            mode: Some("auto".to_string()),
            speed_pref: Some(0.5),
            is_opening_frame: false,
            is_transition: false,
        },
        6_250,
        1_005,
    );
    assert_eq!(tr_t2.snapshot.phase, SessionPhase::Finalized);
    assert_eq!(tr_t2.snapshot.committed_steps.len(), 4);
    // seq=3 is the last decision step (s_2, Sturdy, BasicSynthesis, Exact)
    let rec3 = &tr_t2.snapshot.committed_steps[2];
    assert_eq!(rec3.seq, 3);
    assert_eq!(rec3.step, 2);
    assert_eq!(rec3.condition, CraftCondition::Sturdy);
    assert_eq!(rec3.inferred_action, Some(ExpertAction::BasicSynthesis));
    assert_eq!(
        rec3.inferred_action_confidence,
        Some(ActionConfidence::Exact)
    );
    assert!(!rec3.is_terminal);
    // seq=4 is the standalone terminal event (s_end, is_terminal=true, inferred_action=None)
    let rec4 = &tr_t2.snapshot.committed_steps[3];
    assert_eq!(rec4.seq, 4);
    assert_eq!(rec4.step, 3);
    assert_eq!(rec4.progress, 12300);
    assert_eq!(rec4.quality, 2500);
    assert!(rec4.is_terminal);
    assert_eq!(rec4.inferred_action, None);
    assert_eq!(rec4.inferred_action_confidence, None);
    assert_eq!(rec4.winrate, Some(1.0));
}

#[test]
fn t10_occlusion_60s_resume_and_multiframe_reopen_new_craft_confirmation() {
    let spec = test_spec();

    // 1. Long occlusion (60s) + reopen at same step #19 -> resumes exact same session with zero split
    let mut m = CraftSessionMachine::new();
    let s19 = mk_state(&spec, 19, 9000, 1800, 30, 260);
    let tr_start = m.step(frame_open(&spec, s19, None, false), 1_000, 1_000);
    let sid = tr_start.snapshot.session_id.clone().expect("session_id");
    assert_eq!(tr_start.snapshot.phase, SessionPhase::Active);

    for dt_ms in [2_000u64, 15_000, 35_000, 65_000] {
        let tr = m.step(
            SessionInput::FrameClosed {
                had_recent_casting: false,
                last_top1: None,
                craft_log_confirmed: false,
            },
            dt_ms,
            1_000 + (dt_ms / 1_000) as i64,
        );
        assert_eq!(tr.snapshot.phase, SessionPhase::Suspended);
        assert!(tr.persist_ops.is_empty());
    }

    // 2. Single-frame OCR glitches on reopen (1-frame #1 opener, 1-frame recipe limits change,
    //    or 1-frame step/progress regression) MUST NOT abort the suspended craft!
    let opener = mk_state(&spec, 1, 0, 0, 60, 764);
    let tr_g1 = m.step(frame_open(&spec, opener, None, true), 66_000, 1_066);
    assert_eq!(tr_g1.snapshot.phase, SessionPhase::Suspended);
    assert!(tr_g1.persist_ops.is_empty());

    let mut other_spec = spec.clone();
    other_spec.max_progress = 8800;
    other_spec.max_quality = 18000;
    other_spec.max_durability = 80;
    let other_st = mk_state(&other_spec, 4, 2000, 500, 60, 600);
    let tr_g2 = m.step(
        frame_open(&other_spec, other_st, None, false),
        66_220,
        1_066,
    );
    assert_eq!(tr_g2.snapshot.phase, SessionPhase::Suspended);
    assert!(tr_g2.persist_ops.is_empty());

    let regressed_st = mk_state(&spec, 9, 900, 1800, 30, 260);
    let tr_g3 = m.step(frame_open(&spec, regressed_st, None, false), 66_440, 1_066);
    assert_eq!(tr_g3.snapshot.phase, SessionPhase::Suspended);
    assert!(tr_g3.persist_ops.is_empty());

    // Next frame matches same craft #19 -> seamlessly resumes Suspended -> Active with same session_id!
    let tr_resume = m.step(frame_open(&spec, s19, None, false), 66_660, 1_066);
    assert_eq!(tr_resume.snapshot.phase, SessionPhase::Active);
    assert_eq!(tr_resume.snapshot.session_id.as_deref(), Some(sid.as_str()));
    assert!(tr_resume.persist_ops.is_empty());

    // 3. Re-suspend, then 2 consecutive matching frames of 4-field #1 opener -> Aborted + fresh Staging!
    let _ = m.step(
        SessionInput::FrameClosed {
            had_recent_casting: false,
            last_top1: None,
            craft_log_confirmed: false,
        },
        70_000,
        1_070,
    );
    assert_eq!(m.phase(), SessionPhase::Suspended);
    let tr_o1 = m.step(frame_open(&spec, opener, None, true), 71_000, 1_071);
    assert_eq!(tr_o1.snapshot.phase, SessionPhase::Suspended);
    assert!(tr_o1.persist_ops.is_empty());
    let tr_o2 = m.step(frame_open(&spec, opener, None, true), 71_220, 1_071);
    assert_eq!(tr_o2.snapshot.phase, SessionPhase::Staging);
    assert!(matches!(
        tr_o2.persist_ops.as_slice(),
        [SessionPersistOp::Finalize {
            session_id,
            outcome: SessionTerminalKind::Aborted,
            ..
        }] if session_id == &sid
    ));

    // 4. Recipe limits change on reopen requires 3 consecutive matching frames -> Aborted + new Active!
    let mut m_rec = CraftSessionMachine::new();
    let tr_r0 = m_rec.step(frame_open(&spec, s19, None, false), 1_000, 1_000);
    let sid_r = tr_r0.snapshot.session_id.clone().expect("sid_r");
    m_rec.step(
        SessionInput::FrameClosed {
            had_recent_casting: false,
            last_top1: None,
            craft_log_confirmed: false,
        },
        2_000,
        1_002,
    );
    for i in 0..2u64 {
        let tr = m_rec.step(
            frame_open(&other_spec, other_st, None, false),
            3_000 + i * 220,
            1_003,
        );
        assert_eq!(tr.snapshot.phase, SessionPhase::Suspended);
        assert!(tr.persist_ops.is_empty());
    }
    let tr_r3 = m_rec.step(frame_open(&other_spec, other_st, None, false), 3_440, 1_003);
    assert_eq!(tr_r3.snapshot.phase, SessionPhase::Active);
    assert_ne!(tr_r3.snapshot.session_id.as_deref(), Some(sid_r.as_str()));
    assert!(matches!(
        tr_r3.persist_ops.as_slice(),
        [
            SessionPersistOp::Finalize {
                session_id,
                outcome: SessionTerminalKind::Aborted,
                ..
            },
            SessionPersistOp::Begin { .. }
        ] if session_id == &sid_r
    ));

    // 5. Mid-craft regression on reopen (same recipe, step 4 < 19) requires 3 consecutive matching frames
    let mut m_reg = CraftSessionMachine::new();
    let tr_m0 = m_reg.step(frame_open(&spec, s19, None, false), 1_000, 1_000);
    let sid_m = tr_m0.snapshot.session_id.clone().expect("sid_m");
    m_reg.step(
        SessionInput::FrameClosed {
            had_recent_casting: false,
            last_top1: None,
            craft_log_confirmed: false,
        },
        2_000,
        1_002,
    );
    let new_mid_s4 = mk_state(&spec, 4, 2000, 500, 40, 620);
    for i in 0..2u64 {
        let tr = m_reg.step(
            frame_open(&spec, new_mid_s4, None, false),
            3_000 + i * 220,
            1_003,
        );
        assert_eq!(tr.snapshot.phase, SessionPhase::Suspended);
        assert!(tr.persist_ops.is_empty());
    }
    let tr_m3 = m_reg.step(frame_open(&spec, new_mid_s4, None, false), 3_440, 1_003);
    assert_eq!(tr_m3.snapshot.phase, SessionPhase::Active);
    assert_ne!(tr_m3.snapshot.session_id.as_deref(), Some(sid_m.as_str()));
    assert!(matches!(
        tr_m3.persist_ops.as_slice(),
        [
            SessionPersistOp::Finalize {
                session_id,
                outcome: SessionTerminalKind::Aborted,
                ..
            },
            SessionPersistOp::Begin { total_steps: 4, .. }
        ] if session_id == &sid_m
    ));
}
