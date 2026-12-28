use craft_sim::CraftCondition;
use telemetry::{
    HistoryDb, HistoryOutcome, HistoryProgressUpdate, HistoryStep, NewHistorySession,
    RetentionPolicy, TelemetryCpuIsa, TelemetryGoalMode, TelemetrySolverMode,
    TelemetrySolverStrategy, TraceCompleteness,
};

fn make_session(id: &str, started_at: i64) -> NewHistorySession {
    NewHistorySession {
        id: id.to_string(),
        report_uuid: None,
        started_at,
        recipe_id: Some(38251),
        recipe_name: "损毁的水道部件".to_string(),
        conditions_flag: 0b11_1111_0011,
        rlvl: 776,
        is_expert: true,
        is_collectable: true,
        splendorous_175: false,
        cosmic_steady_hand_charges: 0,
        material_miracle_charges: 0,
        initial_quality: 0,
        max_progress: 11250,
        max_quality: 31520,
        target_quality: Some(31500),
        max_durability: 60,
        goal_mode: TelemetryGoalMode::HardThreshold,
        collectible_thresholds: [31500, 31500, 31500],
        job_id: 13,
        job_level: 100,
        craftsmanship: 5634,
        control: 5629,
        cp: 764,
        specialist: true,
        available_actions_mask: 0x3F_FFFF_FFFF,
        model_id: "test-model".to_string(),
        model_abi: 1,
        model_sha256: "abcdef012345".to_string(),
        engine: "RL-SH".to_string(),
        solver_mode: TelemetrySolverMode::RlPuct,
        solver_strategy: TelemetrySolverStrategy::Auto,
        speed_pref: 0.5,
        budget_ms: 50,
        solver_threads: 4,
        cpu_isa: TelemetryCpuIsa::Avx2,
        app_version: "0.1.0".to_string(),
        platform: "linux-x86_64".to_string(),
    }
}

fn make_step(step: u16, progress: u32, quality: u32, durability: u16) -> HistoryStep {
    HistoryStep {
        seq: step,
        step,
        dt: u32::from(step) * 2000,
        condition: CraftCondition::Normal,
        progress,
        quality,
        durability,
        cp: 764u16.saturating_sub(step * 20),
        buffs_mask: 0,
        sturdy_streak: 0,
        physics_residual_ok: true,
        inferred_action: None,
        inferred_action_confidence: None,
        action_succeeded: None,
        is_terminal: false,
        terminal_inferred: false,
        mode: Some("auto".to_string()),
        speed_pref: Some(0.5),
        top3: Vec::new(),
        winrate: Some(0.9),
        root_u: Some(0.9),
        root_est_steps: None,
        solve_ms: None,
        solve_sims: None,
    }
}

#[test]
fn crash_recovery_marks_orphaned_in_progress_aborted_and_hides_from_visible_list() {
    let dir = tempfile::tempdir().expect("tempdir");
    let db_path = dir.path().join("history.db");
    let t0 = 1_700_000_000i64;

    // 1. Run 1: Craft reaches step 12 in_progress, then app exits/crashes without finalizing
    {
        let db = HistoryDb::open(&db_path).expect("open db 1");
        let sess = make_session("craft_crash_001", t0);
        db.begin_session(&sess).expect("begin");
        let steps: Vec<HistoryStep> = (1..=12u16)
            .map(|s| make_step(s, u32::from(s) * 600, u32::from(s) * 1500, 40))
            .collect();
        db.update_session_progress(
            &sess.id,
            &HistoryProgressUpdate {
                steps: &steps,
                final_progress: 7200,
                final_quality: 18000,
                total_steps: 12,
            },
        )
        .expect("update 12");
    }

    // 2. Run 2: HistoryDb::open recovers orphaned `in_progress` -> `aborted` (hidden from UI list)
    {
        let db = HistoryDb::open(&db_path).expect("open db 2");
        let all = db.list_recent_sessions(10).expect("list all");
        assert_eq!(all.len(), 1);
        assert_eq!(all[0].outcome, HistoryOutcome::Aborted);

        let visible = db.list_recent_visible_sessions(10).expect("list visible");
        assert!(visible.is_empty());
        assert_eq!(db.visible_storage_stats().unwrap().total_sessions, 0);
    }
}

#[test]
fn visible_history_hides_and_prunes_aborted_and_derives_honest_completeness_metadata() {
    let dir = tempfile::tempdir().expect("tempdir");
    let db_path = dir.path().join("history.db");
    let t0 = 1_750_000_000i64;
    let unlimited = RetentionPolicy {
        enabled: true,
        max_days: None,
        max_mb: None,
    };

    let db = HistoryDb::open(&db_path).expect("open");

    // 1. Complete record (step 1..=3 + visually observed terminal at step 4)
    let mut complete_steps = vec![
        make_step(1, 0, 0, 60),
        make_step(2, 4000, 10000, 50),
        make_step(3, 8000, 25000, 40),
    ];
    let mut term_ok = make_step(4, 11250, 31520, 30);
    term_ok.is_terminal = true;
    complete_steps.push(term_ok);
    db.insert_completed_session(
        &make_session("sess_complete", t0 - 1_000),
        HistoryOutcome::Completed,
        t0 - 960,
        &complete_steps,
        11250,
        31520,
        4,
        &unlimited,
    )
    .expect("insert complete");

    // 2. Incomplete record: joined mid-craft at step 8 + step gap #9..#10 + closed-window inferred terminal
    let mut partial_steps = vec![
        make_step(8, 5000, 14000, 35),
        make_step(11, 9500, 29000, 20),
    ];
    partial_steps[0].seq = 1;
    partial_steps[1].seq = 2;
    let mut term_inferred = make_step(12, 11250, 31520, 10);
    term_inferred.seq = 3;
    term_inferred.is_terminal = true;
    term_inferred.terminal_inferred = true;
    partial_steps.push(term_inferred);
    db.insert_completed_session(
        &make_session("sess_partial", t0 - 500),
        HistoryOutcome::Completed,
        t0 - 460,
        &partial_steps,
        11250,
        31520,
        12,
        &unlimited,
    )
    .expect("insert partial");

    // 3. Aborted row -> hidden from visible list & pruned once past ABORTED_PRUNE_AGE_SECS
    let aborted_steps = vec![make_step(1, 0, 0, 60), make_step(2, 3000, 4000, 50)];
    db.insert_completed_session(
        &make_session("sess_aborted", t0 - 200),
        HistoryOutcome::Aborted,
        t0 - 190,
        &aborted_steps,
        3000,
        4000,
        2,
        &unlimited,
    )
    .expect("insert aborted");

    let visible = db.list_recent_visible_sessions(20).expect("visible list");
    assert_eq!(visible.len(), 2);
    assert_eq!(visible[0].id, "sess_partial");
    assert_eq!(visible[1].id, "sess_complete");

    // Complete record has zero badges/warnings
    assert!(visible[1].completeness.is_complete());
    assert_eq!(visible[1].completeness.compact_badge_cn(), None);
    assert_eq!(visible[1].completeness.detail_summary_cn(), None);

    // Incomplete record exposes exact factual causes
    let comp = &visible[0].completeness;
    assert!(!comp.is_complete());
    assert!(comp.started_mid_craft);
    assert_eq!(comp.first_step, Some(8));
    assert!(comp.has_step_gaps);
    assert_eq!(comp.missing_ranges, vec![(9, 10)]);
    assert!(comp.terminal_inferred);
    assert_eq!(comp.compact_badge_cn(), Some("不完整"));
    assert_eq!(
        comp.detail_summary_cn().as_deref(),
        Some("部分记录：从工次 #8 接入 · 中间缺失 #9–#10 · 终局由关窗推断")
    );

    // Pure mid-craft join without gaps/inference shows compact "中途" badge
    let mid_only = TraceCompleteness::from_steps(&[
        make_step(5, 3000, 5000, 40),
        make_step(6, 6000, 10000, 30),
    ]);
    assert_eq!(mid_only.compact_badge_cn(), Some("中途"));
    assert_eq!(
        mid_only.detail_summary_cn().as_deref(),
        Some("部分记录：从工次 #5 接入")
    );

    // Normal FFXIV completed craft: contiguous step 1..=N with closed-window inferred terminal
    // (`terminal_inferred = true`) must NEVER be falsely tagged "不完整".
    let mut normal_closed_steps = vec![
        make_step(1, 0, 0, 60),
        make_step(2, 4200, 10000, 50),
        make_step(3, 8400, 26000, 40),
    ];
    let mut normal_closed_term = make_step(4, 11250, 31520, 30);
    normal_closed_term.is_terminal = true;
    normal_closed_term.terminal_inferred = true;
    normal_closed_steps.push(normal_closed_term);
    let normal_closed_comp = TraceCompleteness::from_steps(&normal_closed_steps);
    assert!(normal_closed_comp.terminal_inferred);
    assert!(!normal_closed_comp.started_mid_craft);
    assert!(!normal_closed_comp.has_step_gaps);
    assert!(normal_closed_comp.is_complete());
    assert_eq!(normal_closed_comp.compact_badge_cn(), None);
    assert_eq!(normal_closed_comp.detail_summary_cn(), None);

    // Mid-craft join without any step gaps + normal closed-window inferred terminal stays "中途"
    // (must NOT be escalated to "不完整").
    let mut mid_closed_term = make_step(87, 5622, 13919, 15);
    mid_closed_term.seq = 2;
    mid_closed_term.is_terminal = true;
    mid_closed_term.terminal_inferred = true;
    let mut mid_closed_s1 = make_step(86, 5175, 13919, 35);
    mid_closed_s1.seq = 1;
    let mid_closed_comp = TraceCompleteness::from_steps(&[mid_closed_s1, mid_closed_term]);
    assert!(!mid_closed_comp.is_complete());
    assert!(mid_closed_comp.started_mid_craft);
    assert!(!mid_closed_comp.has_step_gaps);
    assert!(mid_closed_comp.terminal_inferred);
    assert_eq!(mid_closed_comp.compact_badge_cn(), Some("中途"));
    assert_eq!(
        mid_closed_comp.detail_summary_cn().as_deref(),
        Some("部分记录：从工次 #86 接入 · 终局由关窗推断")
    );

    // Expired aborted row is pruned by retention without affecting completed rows
    let stats = db.apply_retention(&unlimited, t0).expect("prune aborted");
    assert_eq!(stats.deleted_expired_aborted, 1);
    assert!(db.load_session("sess_aborted").unwrap().is_none());
    assert_eq!(db.storage_stats().unwrap().total_sessions, 2);
}
