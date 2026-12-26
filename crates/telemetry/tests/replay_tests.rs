use std::collections::BTreeMap;

use craft_rl::{ExpertOnlineSolver, ExpertSolverConfig, ExpertSolverEngine};
use craft_sim::{
    CraftCondition, CraftSessionOutcome, CrafterProfile, DoHJob, ExpertAction, ExpertState,
    damaged_waterway_component_preset,
};
use telemetry::{
    CraftLogEvent, CraftLogRecord, SessionEndEvent, SessionStartEvent, StepSnapshotEvent,
    StepTransitionEvent, TELEMETRY_SCHEMA_VERSION, TelemetryCrafterStats, TelemetryObservation,
    TelemetryRecipeMeta, TelemetryRecommendation, TelemetrySolverInput, TelemetrySolverOutput,
    TransitionResidual, parse_craft_log_str, read_craft_log, replay_and_compare,
    summarize_craft_logs,
};
use vision::{SynthesisLayoutKind, ValuePair};

fn build_synthetic_jsonl() -> String {
    let profile = CrafterProfile {
        level: 100,
        craftsmanship: 5634,
        control: 5629,
        cp: 764,
        manipulation: true,
        ..CrafterProfile::default()
    };
    let spec = damaged_waterway_component_preset(&profile);
    let s1 = ExpertState::initial(&spec);

    let records = vec![
        CraftLogRecord {
            schema_version: TELEMETRY_SCHEMA_VERSION,
            event: CraftLogEvent::SessionStart(SessionStartEvent {
                ts_ms: 1_000,
                session_id: "unit_replay_1".to_string(),
                job: DoHJob::Wvr,
                level: 100,
                crafter_stats: TelemetryCrafterStats::from_profile(&profile, spec.max_cp),
                recipe: TelemetryRecipeMeta::from_spec(&spec),
                action_mask_bits: u64::MAX,
            }),
        },
        CraftLogRecord {
            schema_version: TELEMETRY_SCHEMA_VERSION,
            event: CraftLogEvent::StepSnapshot(Box::new(StepSnapshotEvent {
                ts_ms: 1_500,
                seq: 1,
                step: 1,
                observation: TelemetryObservation {
                    durability: Some(ValuePair::new(60, 60)),
                    progress: Some(ValuePair::new(0, 11250)),
                    quality: Some(ValuePair::new(0, 31520)),
                    cp: Some(ValuePair::new(764, 764)),
                    condition: Some(CraftCondition::Normal),
                    condition_confidence: Some(0.99),
                    orb_hsv: None,
                    text_match_diag: None,
                    observed_buffs: None,
                    hotbar_gcd: None,
                    layout_kind: SynthesisLayoutKind::Collectable,
                    relocation_offset: (0.0, 0.0),
                    capture_ms: 6.0,
                    read_ms: 2.0,
                },
                solver_input: TelemetrySolverInput {
                    state: s1,
                    base_progress: spec.base_progress,
                    base_quality: spec.base_quality,
                    max_cp: spec.max_cp,
                    auto_calibrated: false,
                    splendorous_good_bonus: false,
                },
                solver_output: Some(TelemetrySolverOutput {
                    elapsed_ms: 30,
                    simulations: 500,
                    in_kill_zone: false,
                    recommendations: vec![TelemetryRecommendation {
                        action: ExpertAction::MuscleMemory,
                        name_cn: ExpertAction::MuscleMemory.name_cn().to_string(),
                        score: 0.90,
                        expected_quality: 31520,
                        completion_rate: 0.99,
                        max_quality_prob: 0.90,
                        visit_count: 300,
                        tag: "opening".to_string(),
                        early_completion_warning: false,
                    }],
                    win_prob: Some(0.90),
                    engine: Some("Heuristic".to_string()),
                }),
            })),
        },
        CraftLogRecord {
            schema_version: TELEMETRY_SCHEMA_VERSION,
            event: CraftLogEvent::StepTransition(StepTransitionEvent {
                ts_ms: 3_000,
                from_step: 1,
                to_step: 2,
                from_condition: CraftCondition::Normal,
                to_condition: CraftCondition::Sturdy,
                delta_durability: -10,
                delta_progress: 945,
                delta_quality: 0,
                delta_cp: -6,
                inferred_action: Some(ExpertAction::MuscleMemory),
                inferred_succeeded: Some(true),
                matched_prev_top1: Some(true),
                top1_action: Some(ExpertAction::MuscleMemory),
                predicted_vs_actual_residual: Some(TransitionResidual {
                    delta_durability_err: 0,
                    delta_progress_err: 0,
                    delta_quality_err: 0,
                    delta_cp_err: 0,
                    total_abs_residual: 0,
                }),
            }),
        },
        CraftLogRecord {
            schema_version: TELEMETRY_SCHEMA_VERSION,
            event: CraftLogEvent::SessionEnd(SessionEndEvent {
                ts_ms: 4_000,
                outcome: CraftSessionOutcome::Completed,
                total_steps: 2,
                final_progress: 11250,
                final_quality: 31520,
                target_quality: Some(31500),
                reached_target_quality: true,
                final_durability: 50,
                final_cp: 758,
                duration_secs: 3.0,
                followed_top1_steps: 1,
                total_transition_steps: 1,
                condition_counts: BTreeMap::from([
                    ("Normal".to_string(), 1),
                    ("Sturdy".to_string(), 1),
                ]),
            }),
        },
    ];

    records
        .into_iter()
        .map(|r| serde_json::to_string(&r).expect("serialize record"))
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn craft_log_parse_summary_and_offline_replay_roundtrip() {
    let jsonl = build_synthetic_jsonl();
    let session = parse_craft_log_str(&jsonl).expect("parse jsonl");
    assert_eq!(session.start.session_id, "unit_replay_1");
    assert_eq!(session.snapshots.len(), 1);
    assert_eq!(session.transitions.len(), 1);
    assert!(session.end.is_some());

    let tmp = tempfile::tempdir().expect("tempdir");
    let log_path = tmp.path().join("craft_unit_1.jsonl");
    std::fs::write(&log_path, &jsonl).expect("write log");
    let loaded = read_craft_log(&log_path).expect("read log");
    assert_eq!(loaded.start.session_id, "unit_replay_1");

    let summary = summarize_craft_logs(std::slice::from_ref(&loaded));
    assert_eq!(summary.session_count, 1);
    assert_eq!(summary.completed_count, 1);
    assert_eq!(summary.reached_target_quality_count, 1);
    assert_eq!(summary.total_transitions, 1);
    assert_eq!(summary.residual_summary.exact_match_count, 1);

    let solver = ExpertOnlineSolver::with_engine(
        ExpertSolverEngine::HeuristicMcts,
        None,
        ExpertSolverConfig {
            budget_ms: 30,
            num_threads: 1,
            ..Default::default()
        },
    );
    let report = replay_and_compare(&loaded, |state, spec| {
        let out = solver.solve(state, spec);
        TelemetrySolverOutput {
            elapsed_ms: out.elapsed_ms,
            simulations: out.simulations,
            in_kill_zone: out.in_deterministic_kill_zone,
            recommendations: out
                .recommendations
                .iter()
                .take(3)
                .map(|r| TelemetryRecommendation {
                    action: r.action,
                    name_cn: r.name_cn.clone(),
                    score: r.completion_prob,
                    expected_quality: r.expected_quality,
                    completion_rate: r.completion_prob,
                    max_quality_prob: r.max_quality_prob,
                    visit_count: r.visits,
                    tag: r.strategy_tag.clone(),
                    early_completion_warning: false,
                })
                .collect(),
            win_prob: Some(out.win_prob),
            engine: Some(out.engine_used.short_badge().to_string()),
        }
    });
    assert_eq!(report.total_snapshots, 1);
    assert_eq!(report.steps.len(), 1);
    assert!(report.steps[0].replayed_top1.is_some());
}
