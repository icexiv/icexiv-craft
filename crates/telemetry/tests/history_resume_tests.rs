use craft_sim::CraftCondition;
use telemetry::{
    HistoryDb, HistoryOutcome, HistoryProgressUpdate, HistoryStep, NewHistorySession,
    ResumeSessionQuery, RetentionPolicy, TelemetrySolverMode, TelemetrySolverStrategy,
};

fn make_session(id: &str, started_at: i64) -> NewHistorySession {
    NewHistorySession {
        id: id.to_string(),
        started_at,
        recipe_id: Some(38251),
        recipe_name: "损毁的水道部件".to_string(),
        conditions_flag: 0b11_1111_0011,
        rlvl: 776,
        is_expert: true,
        is_collectable: true,
        splendorous_175: false,
        cosmic_steady_hand_charges: 0,
        max_progress: 11250,
        max_quality: 31520,
        target_quality: Some(31500),
        max_durability: 60,
        job_id: 13,
        job_level: 100,
        craftsmanship: 5634,
        control: 5629,
        cp: 764,
        specialist: true,
        model_id: "test-model".to_string(),
        model_abi: 1,
        model_sha256: "abcdef012345".to_string(),
        engine: "RL-SH".to_string(),
        solver_mode: TelemetrySolverMode::RlPuct,
        solver_strategy: TelemetrySolverStrategy::Auto,
        speed_pref: 0.5,
        budget_ms: 50,
        app_version: "0.1.0".to_string(),
        platform: "linux-x86_64".to_string(),
    }
}

fn make_step(step: u16, progress: u32, quality: u32, durability: u16) -> HistoryStep {
    HistoryStep {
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
        mode: Some("auto".to_string()),
        speed_pref: Some(0.5),
        top3: Vec::new(),
        winrate: Some(0.9),
    }
}

#[test]
fn cross_restart_30s_sqlite_resume_merges_into_single_completed_session() {
    let dir = tempfile::tempdir().expect("tempdir");
    let db_path = dir.path().join("history.db");
    let t0 = 1_700_000_000i64;

    // 1. Run 1: Craft reaches step 12 in_progress, then app exits/crashes without finalizing
    {
        let db = HistoryDb::open(&db_path).expect("open db 1");
        let sess = make_session("craft_restart_001", t0);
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

    // 2. Run 2 (30s later): HistoryDb::open recovers `in_progress` -> `aborted`,
    //    then `find_recent_resumable_session` matches at step 15 and `reopen_session` stitches it!
    {
        let db = HistoryDb::open(&db_path).expect("open db 2");
        let recent_before = db.list_recent_sessions(10).expect("list");
        assert_eq!(recent_before.len(), 1);
        assert_eq!(recent_before[0].outcome, HistoryOutcome::Aborted);

        let query = ResumeSessionQuery {
            recipe_id: Some(38251),
            max_progress: 11250,
            max_quality: 31520,
            max_durability: 60,
            step: 15,
            progress: 9000,
            quality: 24000,
            now_secs: t0 + 30,
            max_age_secs: ResumeSessionQuery::DEFAULT_MAX_AGE_SECS,
        };
        let resumed = db
            .find_recent_resumable_session(&query)
            .expect("query")
            .expect("must find recent aborted session within 30s");
        assert_eq!(resumed.id, "craft_restart_001");
        assert_eq!(resumed.steps.len(), 12);

        // Stitch steps 15 and 18 (Completed) onto the exact same DB row
        let mut merged = resumed.steps;
        merged.push(make_step(15, 9000, 24000, 30));
        db.reopen_session(
            &resumed.id,
            &HistoryProgressUpdate {
                steps: &merged,
                final_progress: 9000,
                final_quality: 24000,
                total_steps: 15,
            },
        )
        .expect("reopen");

        merged.push(make_step(18, 11250, 31520, 20));
        db.finish_session(
            &resumed.id,
            HistoryOutcome::Completed,
            t0 + 45,
            &HistoryProgressUpdate {
                steps: &merged,
                final_progress: 11250,
                final_quality: 31520,
                total_steps: 18,
            },
            &RetentionPolicy::default(),
        )
        .expect("finish");

        // Final check: strictly 1 single Completed row with continuous history!
        let final_rows = db.list_recent_sessions(10).expect("list final");
        assert_eq!(final_rows.len(), 1);
        assert_eq!(final_rows[0].id, "craft_restart_001");
        assert_eq!(final_rows[0].outcome, HistoryOutcome::Completed);
        assert_eq!(final_rows[0].total_steps, 18);

        // A Completed row must NEVER be returned as resumable
        let query_after = ResumeSessionQuery {
            step: 19,
            progress: 11250,
            quality: 31520,
            now_secs: t0 + 50,
            ..query
        };
        assert!(
            db.find_recent_resumable_session(&query_after)
                .expect("query after")
                .is_none()
        );
    }
}

#[test]
fn visible_history_hides_aborted_while_preserving_3min_resume_and_pruning_expired() {
    let dir = tempfile::tempdir().expect("tempdir");
    let db_path = dir.path().join("history.db");
    let t0 = 1_750_000_000i64;
    let unlimited = RetentionPolicy {
        enabled: true,
        max_days: None,
        max_mb: None,
    };

    let db = HistoryDb::open(&db_path).expect("open");

    // 1. Insert 1 completed, 1 broken, 1 fresh aborted (resumable), 1 expired aborted (>3min old)
    let completed_steps = vec![make_step(1, 0, 0, 60), make_step(12, 11250, 31520, 15)];
    db.insert_completed_session(
        &make_session("sess_ok", t0 - 1_000),
        HistoryOutcome::Completed,
        t0 - 960,
        &completed_steps,
        11250,
        31520,
        12,
        &unlimited,
    )
    .expect("insert completed");

    let broken_steps = vec![make_step(1, 0, 0, 60), make_step(8, 6000, 10000, 0)];
    db.insert_completed_session(
        &make_session("sess_broken", t0 - 800),
        HistoryOutcome::Broken,
        t0 - 770,
        &broken_steps,
        6000,
        10000,
        8,
        &unlimited,
    )
    .expect("insert broken");

    let aborted_old_steps = vec![make_step(1, 0, 0, 60), make_step(4, 3000, 4000, 40)];
    db.insert_completed_session(
        &make_session("sess_aborted_old", t0 - 600),
        HistoryOutcome::Aborted,
        t0 - 580,
        &aborted_old_steps,
        3000,
        4000,
        4,
        &unlimited,
    )
    .expect("insert old aborted");

    let aborted_recent_steps: Vec<HistoryStep> = (1..=6u16)
        .map(|s| make_step(s, u32::from(s) * 800, u32::from(s) * 1800, 40))
        .collect();
    db.insert_completed_session(
        &make_session("sess_aborted_recent", t0 - 60),
        HistoryOutcome::Aborted,
        t0 - 45,
        &aborted_recent_steps,
        4800,
        10800,
        6,
        &unlimited,
    )
    .expect("insert recent aborted");

    // Note: inserting `sess_aborted_recent` at ended_at = t0 - 45 already purged `sess_aborted_old` (>180s older)!
    assert!(
        db.load_session("sess_aborted_old")
            .expect("load old")
            .is_none(),
        "expired aborted row (>3 min older than next finalize) must be auto-pruned"
    );

    // 2. Visible sidebar list & total count MUST completely hide the recent aborted row
    let visible = db.list_recent_visible_sessions(20).expect("visible list");
    assert_eq!(visible.len(), 2);
    assert!(visible.iter().all(|r| r.outcome != HistoryOutcome::Aborted));
    let vis_stats = db.visible_storage_stats().expect("visible stats");
    assert_eq!(vis_stats.total_sessions, 2);

    // 3. Yet within 3 minutes (`t0`), the hidden aborted row is still resumable and completes as visible!
    let query = ResumeSessionQuery {
        recipe_id: Some(38251),
        max_progress: 11250,
        max_quality: 31520,
        max_durability: 60,
        step: 8,
        progress: 6400,
        quality: 14400,
        now_secs: t0,
        max_age_secs: ResumeSessionQuery::DEFAULT_MAX_AGE_SECS,
    };
    let resumed = db
        .find_recent_resumable_session(&query)
        .expect("resume query")
        .expect("recent hidden aborted row must remain resumable within 3 min");
    assert_eq!(resumed.id, "sess_aborted_recent");

    let mut merged = resumed.steps;
    merged.push(make_step(8, 6400, 14400, 30));
    db.reopen_session(
        &resumed.id,
        &HistoryProgressUpdate {
            steps: &merged,
            final_progress: 6400,
            final_quality: 14400,
            total_steps: 8,
        },
    )
    .expect("reopen");
    // Reopened `in_progress` row immediately becomes visible again in UI
    assert_eq!(db.visible_storage_stats().unwrap().total_sessions, 3);

    merged.push(make_step(14, 11250, 31520, 10));
    db.finish_session(
        &resumed.id,
        HistoryOutcome::Completed,
        t0 + 20,
        &HistoryProgressUpdate {
            steps: &merged,
            final_progress: 11250,
            final_quality: 31520,
            total_steps: 14,
        },
        &unlimited,
    )
    .expect("finish resumed");

    let visible_after_resume = db.list_recent_visible_sessions(20).expect("visible after");
    assert_eq!(visible_after_resume.len(), 3);
    assert_eq!(visible_after_resume[0].id, "sess_aborted_recent");
    assert_eq!(visible_after_resume[0].outcome, HistoryOutcome::Completed);
    assert!(visible_after_resume[0].reached_full_quality());

    // 4. Insert another aborted row and verify explicit `apply_retention` prunes it ONLY after >3min,
    //    without ever deleting completed/broken rows.
    db.insert_completed_session(
        &make_session("sess_aborted_expiring", t0 + 30),
        HistoryOutcome::Aborted,
        t0 + 40,
        &aborted_old_steps,
        3000,
        4000,
        4,
        &unlimited,
    )
    .expect("insert expiring aborted");
    // At +120s (within 3min), still kept in DB for resume, hidden in UI
    let s_within = db.apply_retention(&unlimited, t0 + 160).expect("within 3m");
    assert_eq!(s_within.deleted_expired_aborted, 0);
    assert!(db.load_session("sess_aborted_expiring").unwrap().is_some());
    assert_eq!(db.visible_storage_stats().unwrap().total_sessions, 3);

    // At +250s (>3min past ended_at = t0 + 40), auto-purged while 3 completed/broken remain untouched!
    let s_expired = db.apply_retention(&unlimited, t0 + 250).expect("after 3m");
    assert_eq!(s_expired.deleted_expired_aborted, 1);
    assert!(db.load_session("sess_aborted_expiring").unwrap().is_none());
    assert_eq!(db.storage_stats().unwrap().total_sessions, 3);
    assert_eq!(db.visible_storage_stats().unwrap().total_sessions, 3);
}
