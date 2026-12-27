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
