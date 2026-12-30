use std::collections::{BTreeMap, VecDeque};
use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::atomic::{AtomicBool, AtomicU16, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use craft_sim::{
    ConditionWeights, CraftCondition, CraftSessionOutcome, DoHJob, ExpertAction, ExpertBuffs,
    ExpertCombo, ExpertState, RecipeMatchSource,
};
use flate2::read::GzDecoder;
use telemetry::{
    CraftLogSession, CraftTelemetryBatchV1, CraftTelemetryReportV1, DEFAULT_TELEMETRY_ENDPOINT,
    HistoryDb, HistoryExportRecordV1, HistoryOutcome, HistoryProgressUpdate, HistoryStep,
    HistoryTopAction, NewHistorySession, RetentionPolicy, SessionEndEvent, SessionStartEvent,
    StepSnapshotEvent, StepTransitionEvent, TELEMETRY_REPORT_SCHEMA_VERSION,
    TELEMETRY_SCHEMA_VERSION, TelemetryActionConf, TelemetryBuffsExtras, TelemetryConfig,
    TelemetryCpuIsa, TelemetryCrafterInfo, TelemetryCrafterStats, TelemetryError,
    TelemetryGoalMode, TelemetryManager, TelemetryModelInfo, TelemetryObservation,
    TelemetryOutcomeStatus, TelemetryRecipeInfo, TelemetryRecipeMeta, TelemetryRecommendation,
    TelemetryReportInput, TelemetrySolverInfo, TelemetrySolverInput, TelemetrySolverMode,
    TelemetrySolverOutput, TelemetrySolverStrategy, TelemetryStep, TransitionResidual,
    decode_buffs_mask, decode_buffs_mask_full, encode_buffs_mask, encode_buffs_mask_full,
    encode_state_buffs_mask, generate_uuid_v4, is_valid_uuid_v4, resolve_telemetry_endpoint,
    sample_default_report_preview_json, validate_zero_pii_json,
};
use vision::SynthesisLayoutKind;

struct CapturedRequest {
    path: String,
    headers: BTreeMap<String, String>,
    body: Vec<u8>,
}

struct MockTelemetryServer {
    endpoint_url: String,
    status_code: Arc<AtomicU16>,
    status_queue: Arc<Mutex<VecDeque<u16>>>,
    request_count: Arc<AtomicUsize>,
    captured: Arc<Mutex<Vec<CapturedRequest>>>,
    stop: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
}

impl MockTelemetryServer {
    fn start(initial_status: u16) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock telemetry server");
        listener.set_nonblocking(true).expect("nonblocking");
        let addr = listener.local_addr().expect("local_addr");
        let status_code = Arc::new(AtomicU16::new(initial_status));
        let status_queue = Arc::new(Mutex::new(VecDeque::new()));
        let request_count = Arc::new(AtomicUsize::new(0));
        let captured = Arc::new(Mutex::new(Vec::new()));
        let stop = Arc::new(AtomicBool::new(false));

        let status_bg = Arc::clone(&status_code);
        let queue_bg = Arc::clone(&status_queue);
        let count_bg = Arc::clone(&request_count);
        let captured_bg = Arc::clone(&captured);
        let stop_bg = Arc::clone(&stop);

        let handle = thread::spawn(move || {
            while !stop_bg.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                        if let Some(req) = read_http_request(&mut stream) {
                            count_bg.fetch_add(1, Ordering::AcqRel);
                            if let Ok(mut list) = captured_bg.lock() {
                                list.push(req);
                            }
                        }
                        let code = queue_bg
                            .lock()
                            .ok()
                            .and_then(|mut q| q.pop_front())
                            .unwrap_or_else(|| status_bg.load(Ordering::Acquire));
                        let reason = match code {
                            200 => "OK",
                            202 => "Accepted",
                            400 => "Bad Request",
                            408 => "Request Timeout",
                            409 => "Conflict",
                            413 => "Payload Too Large",
                            422 => "Unprocessable Entity",
                            429 => "Too Many Requests",
                            500 => "Internal Server Error",
                            _ => "Error",
                        };
                        let resp = format!(
                            "HTTP/1.1 {code} {reason}\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok"
                        );
                        let _ = stream.write_all(resp.as_bytes());
                        let _ = stream.flush();
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });

        Self {
            endpoint_url: format!("http://{addr}/api/telemetry"),
            status_code,
            status_queue,
            request_count,
            captured,
            stop,
            handle: Some(handle),
        }
    }

    fn set_status(&self, code: u16) {
        self.status_code.store(code, Ordering::Release);
    }

    fn push_statuses(&self, codes: &[u16]) {
        if let Ok(mut q) = self.status_queue.lock() {
            for &c in codes {
                q.push_back(c);
            }
        }
    }

    fn count(&self) -> usize {
        self.request_count.load(Ordering::Acquire)
    }

    fn take_requests(&self) -> Vec<CapturedRequest> {
        self.captured
            .lock()
            .map(|mut guard| std::mem::take(&mut *guard))
            .unwrap_or_default()
    }
}

impl Drop for MockTelemetryServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn read_http_request(stream: &mut std::net::TcpStream) -> Option<CapturedRequest> {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4096];
    let header_end = loop {
        let n = stream.read(&mut chunk).ok()?;
        if n == 0 {
            return None;
        }
        buf.extend_from_slice(&chunk[..n]);
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos + 4;
        }
        if buf.len() > 1024 * 1024 {
            return None;
        }
    };

    let header_str = String::from_utf8_lossy(&buf[..header_end]);
    let mut lines = header_str.lines();
    let req_line = lines.next().unwrap_or_default();
    let path = req_line
        .split_whitespace()
        .nth(1)
        .unwrap_or("/")
        .to_string();

    let mut headers = BTreeMap::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }

    let content_len: usize = headers
        .get("content-length")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);

    let mut body = buf[header_end..].to_vec();
    while body.len() < content_len {
        let n = stream.read(&mut chunk).ok()?;
        if n == 0 {
            break;
        }
        body.extend_from_slice(&chunk[..n]);
    }
    body.truncate(content_len);

    Some(CapturedRequest {
        path,
        headers,
        body,
    })
}

fn sample_new_session(id: &str, started_at: i64, seed: u32) -> NewHistorySession {
    NewHistorySession {
        id: id.to_string(),
        report_uuid: None,
        started_at,
        recipe_id: Some(36401 + seed),
        recipe_name: format!("损毁的水道部件 #{seed}"),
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
        job_id: DoHJob::Wvr.class_job_id(),
        job_level: 100,
        craftsmanship: 5634,
        control: 5629,
        cp: 764,
        specialist: true,
        available_actions_mask: 0x3F_FFFF_FFFF,
        model_id: "/home/alice/secret/models/craft-rl-v1.bin".to_string(),
        model_abi: 5,
        model_sha256: "da869f0336bbdbd928685ce024a618de".to_string(),
        engine: "RL-PUCT".to_string(),
        solver_mode: TelemetrySolverMode::RlPuct,
        solver_strategy: TelemetrySolverStrategy::Auto,
        speed_pref: 0.48,
        budget_ms: 50,
        solver_threads: 4,
        cpu_isa: TelemetryCpuIsa::Avx2,
        app_version: "0.1.0".to_string(),
        platform: "linux-x86_64".to_string(),
    }
}

fn sample_history_steps(step_count: usize, seed: u32) -> Vec<HistoryStep> {
    (0..step_count)
        .map(|i| HistoryStep {
            seq: (i + 1) as u16,
            step: (i + 1) as u16,
            dt: (i as u32) * 2400,
            condition: if i % 3 == 0 {
                CraftCondition::Normal
            } else if i % 3 == 1 {
                CraftCondition::Sturdy
            } else {
                CraftCondition::Good
            },
            progress: (seed * 100 + (i as u32) * 1800).min(11250),
            quality: ((i as u32) * 3200).min(31520),
            durability: 60u16.saturating_sub(((i % 6) as u16) * 5),
            cp: 764u16.saturating_sub((i as u16) * 18),
            buffs_mask: encode_buffs_mask(&ExpertBuffs::default(), 0),
            physics_residual_ok: i % 2 == 0,
            inferred_action: Some(ExpertAction::PreparatoryTouch),
            inferred_action_confidence: Some(telemetry::ActionConfidence::Exact),
            action_succeeded: Some(true),
            is_terminal: false,
            terminal_inferred: false,
            mode: Some("auto".to_string()),
            speed_pref: Some(0.48),
            top3: vec![
                HistoryTopAction {
                    action: ExpertAction::PreparatoryTouch,
                    winrate: 0.9125,
                    expected_quality: 31520,
                    completion_prob: 0.985,
                },
                HistoryTopAction {
                    action: ExpertAction::PrudentTouch,
                    winrate: 0.8950,
                    expected_quality: 31100,
                    completion_prob: 0.990,
                },
            ],
            winrate: Some(0.9125),
            root_u: Some(0.9125),
            root_est_steps: Some((step_count.saturating_sub(i)) as f32),
            solve_ms: Some(36.0),
            solve_sims: Some(4000),
        })
        .collect()
}

fn sample_report(
    seed: u32,
    status: TelemetryOutcomeStatus,
    step_count: usize,
) -> CraftTelemetryReportV1 {
    let steps = (0..step_count)
        .map(|i| TelemetryStep {
            step: (i + 1) as u16,
            condition: if i % 2 == 0 {
                CraftCondition::Normal
            } else {
                CraftCondition::Sturdy
            },
            progress: seed * 100 + (i as u32) * 1800,
            quality: (i as u32) * 3200,
            durability: 60u16.saturating_sub((i as u16) * 5),
            cp: 764u16.saturating_sub((i as u16) * 18),
            buffs_mask: encode_buffs_mask(&ExpertBuffs::default(), 0),
            recommended_action: Some(ExpertAction::PreparatoryTouch),
            inferred_actual_action: Some(ExpertAction::PreparatoryTouch),
            action_conf: TelemetryActionConf::Exact,
            action_succeeded: Some(true),
            is_terminal: false,
            top1_winrate: Some(0.9125),
            root_u: Some(0.9125),
            root_est_steps: Some((step_count.saturating_sub(i)) as f32),
            physics_residual_ok: i % 2 == 0,
        })
        .collect();

    CraftTelemetryReportV1::build(TelemetryReportInput {
        session_id: None,
        install_id: Some(generate_uuid_v4()),
        app_version: "0.1.0".to_string(),
        platform: "linux-x86_64".to_string(),
        model: TelemetryModelInfo::sanitized(
            "/home/alice/secret/models/craft-rl-v1.bin",
            5,
            "da869f0336bbdbd928685ce024a618de",
        ),
        solver: TelemetrySolverInfo {
            mode: TelemetrySolverMode::RlPuct,
            strategy: TelemetrySolverStrategy::Auto,
            speed_pref: 0.48,
            budget_ms: 50,
            threads: 4,
            cpu_isa: TelemetryCpuIsa::Avx2,
            mean_step_ms: 36.0,
            mean_sims_per_step: 4000,
        },
        recipe: TelemetryRecipeInfo {
            recipe_id: Some(36401 + seed),
            rlvl: 776,
            conditions_flag: 0b11_1111_0011,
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
        crafter: TelemetryCrafterInfo {
            job_id: DoHJob::Wvr.class_job_id(),
            level: 100,
            craftsmanship: 5634,
            control: 5629,
            cp: 764,
            specialist: true,
            available_actions_mask: 0x3F_FFFF_FFFF,
        },
        steps,
        status,
        final_progress: 11250,
        final_quality: 31520,
        total_steps: step_count as u16,
        advancing_steps_override: None,
    })
}

#[test]
fn zero_pii_assertion_and_path_sanitization() {
    let report = sample_report(1, TelemetryOutcomeStatus::Completed, 4);
    assert_eq!(report.schema_version, TELEMETRY_REPORT_SCHEMA_VERSION);
    assert_eq!(report.model.model_id, "craft-rl-v1.bin");
    assert_eq!(report.model.sha256_prefix, "da869f0336bb");

    let json = serde_json::to_string_pretty(&report).expect("serialize report");
    validate_zero_pii_json(&json).expect("report json must have zero PII");
    assert!(!json.contains("alice"));
    assert!(!json.contains("/home/"));
    assert!(!json.contains("character_name"));
    assert!(!json.contains("hostname"));
    assert!(!json.contains("screenshot"));

    let preview_json = sample_default_report_preview_json();
    validate_zero_pii_json(&preview_json).expect("preview json must have zero PII");
    let parsed: CraftTelemetryReportV1 =
        serde_json::from_str(&preview_json).expect("preview json must be valid v1 schema");
    assert_eq!(parsed.schema_version, 1);
    assert_eq!(parsed.session_hash, parsed.compute_session_hash());

    assert!(validate_zero_pii_json(r#"{"character_name":"Bob","schema_version":1}"#).is_err());
    assert!(validate_zero_pii_json(r#"{"model_id":"/home/bob/model.bin"}"#).is_err());
    assert!(validate_zero_pii_json(r#"{"note":"FFXIV_CHR0000000000000001"}"#).is_err());
}

#[test]
fn buffs_mask_roundtrips_losslessly() {
    let buffs = ExpertBuffs {
        inner_quiet: 9,
        waste_not: 6,
        innovation: 4,
        veneration: 3,
        great_strides: 2,
        muscle_memory: 5,
        manipulation: 8,
        final_appraisal: 4,
        combo: ExpertCombo::StandardTouch,
        expedience: true,
        trained_perfection_available: false,
        trained_perfection_active: true,
        heart_and_soul_available: true,
        heart_and_soul_active: true,
        quick_innovation_available: true,
        careful_observation_charges: 2,
    };
    let mask = encode_buffs_mask(&buffs, 3);
    let (decoded, steady) = decode_buffs_mask(mask);
    assert_eq!(decoded, buffs);
    assert_eq!(steady, 3);
}

#[test]
fn physics_residual_ok_and_clean_transition_count_from_craft_log() {
    let mk_state = |step: u16, cond: CraftCondition, prog: u32, dur: u16, cp: u16| ExpertState {
        step,
        durability: dur,
        progress: prog,
        quality: 0,
        cp,
        condition: cond,
        buffs: ExpertBuffs::default(),
        steady_hand_left: 0,
        steady_hand_charges: 0,
        material_miracle_left: 0,
        material_miracle_charges: 0,
    };
    let mk_obs = || TelemetryObservation {
        durability: None,
        progress: None,
        quality: None,
        cp: None,
        condition: None,
        condition_confidence: None,
        orb_hsv: None,
        text_match_diag: None,
        observed_buffs: None,
        hotbar_gcd: None,
        layout_kind: SynthesisLayoutKind::Collectable,
        relocation_offset: (0.0, 0.0),
        capture_ms: 8.0,
        read_ms: 2.0,
    };
    let mk_snap = |seq: u32, st: ExpertState, act: ExpertAction, win: f32| StepSnapshotEvent {
        ts_ms: 1000 + u64::from(seq) * 1000,
        seq,
        step: st.step,
        observation: mk_obs(),
        solver_input: TelemetrySolverInput {
            state: st,
            base_progress: 400,
            base_quality: 400,
            max_cp: 764,
            auto_calibrated: false,
            splendorous_good_bonus: false,
        },
        solver_output: Some(TelemetrySolverOutput {
            elapsed_ms: 45,
            simulations: 8000,
            in_kill_zone: false,
            recommendations: vec![TelemetryRecommendation {
                action: act,
                name_cn: act.name_cn().to_string(),
                score: 0.9,
                expected_quality: 31500,
                completion_rate: 0.99,
                max_quality_prob: win,
                visit_count: 6000,
                tag: "rl".to_string(),
                early_completion_warning: false,
            }],
            win_prob: Some(win),
            engine: Some("EXPV v5".to_string()),
        }),
    };

    let s1 = mk_state(1, CraftCondition::Normal, 0, 60, 764);
    let s2 = mk_state(2, CraftCondition::Sturdy, 1200, 50, 758);
    let s3 = mk_state(3, CraftCondition::Good, 3600, 45, 740);
    let s4 = mk_state(4, CraftCondition::Normal, 11250, 35, 720);

    let session = CraftLogSession {
        path: Some("/home/secret/local/craft_log.jsonl".into()),
        schema_version: TELEMETRY_SCHEMA_VERSION,
        start: SessionStartEvent {
            ts_ms: 1000,
            session_id: "craft_120000_wvr_36401".to_string(),
            job: DoHJob::Wvr,
            level: 100,
            crafter_stats: TelemetryCrafterStats {
                craftsmanship: 5634,
                control: 5629,
                max_cp: 764,
                specialist: true,
                manipulation: true,
                food: None,
                potion: None,
                splendorous_good_bonus: true,
            },
            recipe: TelemetryRecipeMeta {
                name: "损毁的水道部件".to_string(),
                recipe_id: Some(36401),
                rlvl: 776,
                is_expert: true,
                is_collectable: false,
                max_progress: 11250,
                max_quality: 31520,
                target_quality: Some(31500),
                max_durability: 60,
                base_progress: 400,
                base_quality: 400,
                detect_source: RecipeMatchSource::ManualPreset,
                req_craftsmanship: 5000,
                stellar_steady_hand_charges: 0,
                conditions: ConditionWeights::expert_7x_default(),
            },
            action_mask_bits: u64::MAX,
        },
        snapshots: vec![
            mk_snap(1, s1, ExpertAction::MuscleMemory, 0.88),
            mk_snap(2, s2, ExpertAction::Veneration, 0.92),
            mk_snap(3, s3, ExpertAction::RapidSynthesis, 0.95),
            mk_snap(4, s4, ExpertAction::CarefulSynthesis, 1.0),
        ],
        transitions: vec![
            StepTransitionEvent {
                ts_ms: 2000,
                from_step: 1,
                to_step: 2,
                from_condition: CraftCondition::Normal,
                to_condition: CraftCondition::Sturdy,
                delta_durability: -10,
                delta_progress: 1200,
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
            },
            StepTransitionEvent {
                ts_ms: 3000,
                from_step: 2,
                to_step: 3,
                from_condition: CraftCondition::Sturdy,
                to_condition: CraftCondition::Good,
                delta_durability: -5,
                delta_progress: 2400,
                delta_quality: 0,
                delta_cp: -18,
                inferred_action: Some(ExpertAction::Veneration),
                inferred_succeeded: Some(true),
                matched_prev_top1: Some(true),
                top1_action: Some(ExpertAction::Veneration),
                predicted_vs_actual_residual: Some(TransitionResidual {
                    delta_durability_err: 0,
                    delta_progress_err: 15,
                    delta_quality_err: 0,
                    delta_cp_err: 0,
                    total_abs_residual: 15,
                }),
            },
            StepTransitionEvent {
                ts_ms: 4000,
                from_step: 3,
                to_step: 4,
                from_condition: CraftCondition::Good,
                to_condition: CraftCondition::Normal,
                delta_durability: -10,
                delta_progress: 7650,
                delta_quality: 0,
                delta_cp: -20,
                inferred_action: Some(ExpertAction::RapidSynthesis),
                inferred_succeeded: Some(true),
                matched_prev_top1: Some(true),
                top1_action: Some(ExpertAction::RapidSynthesis),
                predicted_vs_actual_residual: Some(TransitionResidual {
                    delta_durability_err: 0,
                    delta_progress_err: 0,
                    delta_quality_err: 0,
                    delta_cp_err: 0,
                    total_abs_residual: 0,
                }),
            },
        ],
        end: Some(SessionEndEvent {
            ts_ms: 5000,
            outcome: CraftSessionOutcome::Completed,
            total_steps: 4,
            final_progress: 11250,
            final_quality: 31500,
            target_quality: Some(31500),
            reached_target_quality: true,
            final_durability: 35,
            final_cp: 720,
            duration_secs: 4.0,
            followed_top1_steps: 3,
            total_transition_steps: 3,
            condition_counts: BTreeMap::new(),
        }),
    };

    let report = CraftTelemetryReportV1::from_craft_log_session(
        &session,
        "0.1.0",
        "linux-x86_64",
        TelemetryModelInfo::sanitized("craft-rl-v1", 5, "c9c7585772ba"),
        TelemetrySolverInfo {
            mode: TelemetrySolverMode::RlPuct,
            strategy: TelemetrySolverStrategy::Auto,
            speed_pref: 0.5,
            budget_ms: 50,
            threads: 4,
            cpu_isa: TelemetryCpuIsa::Avx2,
            mean_step_ms: 0.0,
            mean_sims_per_step: 0,
        },
        true,
    );

    assert_eq!(report.steps.len(), 4);
    assert!(report.steps[0].physics_residual_ok);
    assert!(!report.steps[1].physics_residual_ok);
    assert!(report.steps[2].physics_residual_ok);
    assert!(!report.steps[3].physics_residual_ok);
    assert_eq!(report.outcome.advancing_steps, 3);
    assert_eq!(report.outcome.clean_transition_count, 2);
    assert_eq!(report.outcome.status, TelemetryOutcomeStatus::Completed);
    assert!(report.recipe.splendorous_175);

    let json = serde_json::to_string(&report).expect("serialize");
    validate_zero_pii_json(&json).expect("log-derived report must have zero PII");
    assert!(!json.contains("secret"));
    assert!(!json.contains("损毁的水道部件"));
}

#[test]
fn history_db_lifecycle_crash_recovery_trace_roundtrip_and_export_jsonl() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let db_path = tmp.path().join("history.db");

    let steps_completed = sample_history_steps(6, 1);
    let steps_crashed = sample_history_steps(4, 2);

    // 1. Open DB, write one completed craft and one mid-craft `in_progress` row (simulating crash)
    {
        let db = HistoryDb::open(&db_path).expect("open history.db");
        let s1 = sample_new_session("sess_completed", 1_750_000_000, 1);
        db.begin_session(&s1).expect("begin s1");
        db.update_session_progress(
            &s1.id,
            &HistoryProgressUpdate {
                steps: &steps_completed[..3],
                final_progress: 3700,
                final_quality: 6400,
                total_steps: 3,
            },
        )
        .expect("progress s1");
        db.finish_session(
            &s1.id,
            HistoryOutcome::Completed,
            1_750_000_045,
            &HistoryProgressUpdate {
                steps: &steps_completed,
                final_progress: 11250,
                final_quality: 31520,
                total_steps: 6,
            },
            &RetentionPolicy::default(),
        )
        .expect("finish s1");

        // Second session crashes mid-craft (`in_progress`)
        let s2 = sample_new_session("sess_crashed", 1_750_000_500, 2);
        db.begin_session(&s2).expect("begin s2");
        db.update_session_progress(
            &s2.id,
            &HistoryProgressUpdate {
                steps: &steps_crashed,
                final_progress: 5600,
                final_quality: 9600,
                total_steps: 4,
            },
        )
        .expect("progress s2");

        // Third session is an empty 0-step `in_progress` stub (never wrote any steps)
        let s_empty = sample_new_session("sess_empty_stub", 1_750_000_600, 3);
        db.begin_session(&s_empty).expect("begin empty stub");
        // Drop DB without calling `finish_session` -> simulates crash
    }

    // 2. Reopen DB -> crash recovery must drop 0-step stub and turn real `in_progress` into `aborted`
    let db = HistoryDb::open(&db_path).expect("reopen history.db");
    assert!(
        db.load_session("sess_empty_stub")
            .expect("query empty stub")
            .is_none(),
        "0-step in_progress crash stub must be purged instead of becoming a phantom aborted record"
    );
    let crashed_loaded = db
        .load_session("sess_crashed")
        .expect("load crashed")
        .expect("crashed row exists");
    assert_eq!(crashed_loaded.outcome, HistoryOutcome::Aborted);
    assert_eq!(crashed_loaded.ended_at, Some(1_750_000_500));
    assert_eq!(crashed_loaded.steps, steps_crashed);

    // 3. Exact trace_gz roundtrip fidelity for completed session
    let completed_loaded = db
        .load_session("sess_completed")
        .expect("load completed")
        .expect("completed row exists");
    assert_eq!(completed_loaded.outcome, HistoryOutcome::Completed);
    assert_eq!(completed_loaded.steps, steps_completed);
    assert_eq!(completed_loaded.model_id, "craft-rl-v1.bin");
    assert!(completed_loaded.trace_bytes > 0);

    // 4. List recent sessions returns newest first
    let recent = db.list_recent_sessions(10).expect("list recent");
    assert_eq!(recent.len(), 2);
    assert_eq!(recent[0].id, "sess_crashed");
    assert_eq!(recent[1].id, "sess_completed");
    assert!(recent[1].reached_full_quality());

    // 5. Lossless zero-PII export-jsonl (all & days filter)
    let mut jsonl_buf = Vec::new();
    let exported_all = db
        .export_jsonl(None, None, &mut jsonl_buf)
        .expect("export all jsonl");
    assert_eq!(exported_all, 2);
    let jsonl_text = String::from_utf8(jsonl_buf).expect("utf8 jsonl");
    let lines: Vec<&str> = jsonl_text.lines().collect();
    assert_eq!(lines.len(), 2);
    for line in &lines {
        validate_zero_pii_json(line).expect("exported JSONL line must have zero PII");
        assert!(!line.contains("alice"));
        assert!(!line.contains("损毁的水道部件"));
        let parsed: HistoryExportRecordV1 =
            serde_json::from_str(line).expect("parse export record");
        assert_eq!(parsed.schema_version, TELEMETRY_REPORT_SCHEMA_VERSION);
        assert_eq!(parsed.session_hash.len(), 64);
        assert!(!parsed.steps.is_empty());
    }

    // Export with `--days 1` anchored at 1_750_100_000 excludes nothing since both are within 1 day;
    // anchored at 1_750_200_000 (2+ days later) excludes both.
    let mut recent_buf = Vec::new();
    let exported_none = db
        .export_jsonl(Some(1), Some(1_750_200_000), &mut recent_buf)
        .expect("export filtered");
    assert_eq!(exported_none, 0);

    // 6. Clear all removes everything and compacts DB
    let cleared = db.clear_all().expect("clear_all");
    assert_eq!(cleared, 2);
    let stats = db.storage_stats().expect("stats");
    assert_eq!(stats.total_sessions, 0);
}

#[test]
fn retention_policy_evicts_expired_days_and_enforces_size_cap() {
    let default_policy = RetentionPolicy::default();
    assert!(default_policy.enabled);
    assert_eq!(default_policy.max_days, None);
    assert_eq!(default_policy.max_mb, Some(50));

    let tmp = tempfile::tempdir().expect("tempdir");
    let db = HistoryDb::open(tmp.path().join("retention.db")).expect("open");
    let now = 1_800_000_000i64;
    let day = 86_400i64;

    let unlimited = RetentionPolicy {
        enabled: true,
        max_days: None,
        max_mb: None,
    };

    // Insert 4 sessions: 120d ago, 45d ago, 10d ago, 1d ago
    for (idx, age_days) in [(1, 120), (2, 45), (3, 10), (4, 1)] {
        let ts = now - age_days * day;
        let sess = sample_new_session(&format!("age_{idx}"), ts, idx);
        let steps = sample_history_steps(12, idx);
        db.insert_completed_session(
            &sess,
            HistoryOutcome::Completed,
            ts + 30,
            &steps,
            11250,
            31520,
            12,
            &unlimited,
        )
        .expect("insert");
    }

    // Apply max_days = 30 -> must delete age_1 (120d) and age_2 (45d), keeping age_3 and age_4
    let age_policy = RetentionPolicy {
        enabled: true,
        max_days: Some(30),
        max_mb: None,
    };
    let age_stats = db
        .apply_retention(&age_policy, now)
        .expect("apply max_days");
    assert_eq!(age_stats.deleted_by_age, 2);
    let remaining = db.list_recent_sessions(10).expect("list");
    let ids: Vec<&str> = remaining.iter().map(|s| s.id.as_str()).collect();
    assert_eq!(ids, vec!["age_4", "age_3"]);

    // Now insert 40 more sessions with large traces to test size eviction (oldest evicted first)
    for i in 0..40u32 {
        let ts = now + i64::from(i) * 10;
        let sess = sample_new_session(&format!("sz_{i:02}"), ts, 100 + i);
        let steps = sample_history_steps(45, 100 + i);
        db.insert_completed_session(
            &sess,
            HistoryOutcome::Completed,
            ts + 5,
            &steps,
            11250,
            31520,
            45,
            &unlimited,
        )
        .expect("insert size test");
    }
    let before = db.storage_stats().expect("stats before");
    assert_eq!(before.total_sessions, 42);
    assert!(before.db_bytes > 40_000);

    // Enforce a tight byte budget (~32 KB) -> oldest sessions evicted while newest survive
    let size_stats = db
        .apply_retention_with_byte_limit(None, Some(32 * 1024), now + 1000)
        .expect("apply size limit");
    assert!(
        size_stats.deleted_by_size > 0,
        "size cap must evict oldest sessions"
    );
    let after = db.storage_stats().expect("stats after");
    assert!(after.total_sessions < before.total_sessions);
    // Verify the newest session was preserved if any remain
    let left = db.list_recent_sessions(50).expect("list after size prune");
    if let Some(newest) = left.first() {
        assert_eq!(newest.id, "sz_39", "size eviction must drop oldest first");
    }
}

#[test]
fn unified_uploader_opt_in_false_sends_zero_requests() {
    let server = MockTelemetryServer::start(200);
    let tmp = tempfile::tempdir().expect("tempdir");
    let db = Arc::new(HistoryDb::open(tmp.path().join("history.db")).expect("open db"));

    let sess = sample_new_session("s_off", 1_750_000_000, 1);
    db.insert_completed_session(
        &sess,
        HistoryOutcome::Completed,
        1_750_000_020,
        &sample_history_steps(5, 1),
        11250,
        31520,
        5,
        &RetentionPolicy::default(),
    )
    .expect("insert");

    let mgr = TelemetryManager::new(
        Arc::clone(&db),
        TelemetryConfig {
            opt_in: false,
            endpoint_override: Some(server.endpoint_url.clone()),
            allow_insecure_http: true,
            ..TelemetryConfig::default()
        },
    )
    .expect("create manager");

    mgr.notify_session_finalized();
    let stats = mgr.flush_blocking();
    assert_eq!(stats.attempted, 0);
    assert_eq!(stats.uploaded, 0);
    assert_eq!(mgr.pending_count(), 1);
    assert_eq!(mgr.uploaded_count(), 0);
    assert_eq!(
        server.count(),
        0,
        "opt_in=false must send strictly 0 HTTP requests"
    );
}

#[test]
fn unified_uploader_uploads_eligible_once_marks_uploaded_at_and_prevents_duplicates() {
    let server = MockTelemetryServer::start(202);
    let tmp = tempfile::tempdir().expect("tempdir");
    let db = Arc::new(HistoryDb::open(tmp.path().join("history.db")).expect("open db"));

    // 1. In-progress session -> MUST NOT be uploaded
    let s_prog = sample_new_session("s_in_progress", 1_750_000_010, 1);
    db.begin_session(&s_prog).expect("begin");
    db.update_session_progress(
        &s_prog.id,
        &HistoryProgressUpdate {
            steps: &sample_history_steps(5, 1),
            final_progress: 3000,
            final_quality: 4000,
            total_steps: 5,
        },
    )
    .expect("progress");

    // 2. Short session (< 3 steps) -> MUST NOT be uploaded
    let s_short = sample_new_session("s_short", 1_750_000_020, 2);
    db.insert_completed_session(
        &s_short,
        HistoryOutcome::Completed,
        1_750_000_025,
        &sample_history_steps(2, 2),
        11250,
        31520,
        2,
        &RetentionPolicy::default(),
    )
    .expect("insert short");

    // 3. Two eligible completed sessions (>= 3 steps) -> MUST be uploaded once
    for (id, ts, seed) in [
        ("s_elig_1", 1_750_000_030, 3),
        ("s_elig_2", 1_750_000_040, 4),
    ] {
        let sess = sample_new_session(id, ts, seed);
        db.insert_completed_session(
            &sess,
            HistoryOutcome::Completed,
            ts + 15,
            &sample_history_steps(5, seed),
            11250,
            31520,
            5,
            &RetentionPolicy::default(),
        )
        .expect("insert eligible");
    }

    let mgr = TelemetryManager::new(
        Arc::clone(&db),
        TelemetryConfig {
            opt_in: true,
            endpoint_override: Some(server.endpoint_url.clone()),
            allow_insecure_http: true,
            ..TelemetryConfig::default()
        },
    )
    .expect("create manager");

    assert_eq!(mgr.pending_count(), 2);
    assert_eq!(mgr.uploaded_count(), 0);

    // Non-blocking notify_session_finalized triggers background flush
    mgr.notify_session_finalized();
    let deadline = Instant::now() + Duration::from_secs(5);
    while mgr.uploaded_count() < 2 && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(15));
    }

    assert_eq!(mgr.uploaded_count(), 2);
    assert_eq!(mgr.pending_count(), 0);
    assert_eq!(server.count(), 1, "both eligible sessions sent in 1 batch");

    // Verify uploaded_at is set on eligible rows and NULL on excluded rows
    assert!(
        db.load_session("s_elig_1")
            .unwrap()
            .unwrap()
            .uploaded_at
            .is_some()
    );
    assert!(
        db.load_session("s_elig_2")
            .unwrap()
            .unwrap()
            .uploaded_at
            .is_some()
    );
    assert!(
        db.load_session("s_in_progress")
            .unwrap()
            .unwrap()
            .uploaded_at
            .is_none()
    );
    assert!(
        db.load_session("s_short")
            .unwrap()
            .unwrap()
            .uploaded_at
            .is_none()
    );

    // Second poll sends strictly 0 HTTP requests (idempotent zero-duplicate!)
    let second_stats = mgr.flush_blocking();
    assert_eq!(second_stats.attempted, 0);
    assert_eq!(second_stats.uploaded, 0);
    assert_eq!(server.count(), 1);

    // Decompress gzip batch body and verify zero PII + exact schema
    let reqs = server.take_requests();
    assert_eq!(reqs.len(), 1);
    let req = &reqs[0];
    assert_eq!(req.path, "/api/telemetry");
    assert_eq!(
        req.headers.get("content-encoding").map(String::as_str),
        Some("gzip")
    );
    assert_eq!(
        req.headers.get("content-type").map(String::as_str),
        Some("application/json")
    );
    assert_eq!(
        req.headers.get("x-telemetry-schema").map(String::as_str),
        Some("1")
    );
    assert_eq!(
        req.headers.get("x-batch-size").map(String::as_str),
        Some("2")
    );

    let mut decoder = GzDecoder::new(req.body.as_slice());
    let mut json_str = String::new();
    decoder
        .read_to_string(&mut json_str)
        .expect("gunzip batch body");
    validate_zero_pii_json(&json_str).expect("uploaded batch must have zero PII");
    assert!(!json_str.contains("alice"));
    assert!(!json_str.contains("损毁的水道部件"));

    let batch: CraftTelemetryBatchV1 =
        serde_json::from_str(&json_str).expect("deserialize batch v1");
    assert_eq!(batch.schema_version, TELEMETRY_REPORT_SCHEMA_VERSION);
    assert_eq!(batch.reports.len(), 2);
    for rep in &batch.reports {
        assert_eq!(rep.session_hash, rep.compute_session_hash());
        assert_eq!(rep.steps.len(), 5);
        assert!(rep.steps[0].physics_residual_ok);
        assert!(!rep.steps[1].physics_residual_ok);
    }
}

#[test]
fn unified_uploader_500_and_offline_keep_uploaded_at_null_then_recover() {
    let server = MockTelemetryServer::start(500);
    let tmp = tempfile::tempdir().expect("tempdir");
    let db = Arc::new(HistoryDb::open(tmp.path().join("history.db")).expect("open db"));

    let sess = sample_new_session("s_retry", 1_750_000_100, 9);
    db.insert_completed_session(
        &sess,
        HistoryOutcome::Broken,
        1_750_000_130,
        &sample_history_steps(4, 9),
        6200,
        14000,
        4,
        &RetentionPolicy::default(),
    )
    .expect("insert");

    let mgr = TelemetryManager::new(
        Arc::clone(&db),
        TelemetryConfig {
            opt_in: true,
            endpoint_override: Some(server.endpoint_url.clone()),
            allow_insecure_http: true,
            connect_timeout: Duration::from_secs(1),
            request_timeout: Duration::from_secs(2),
            ..TelemetryConfig::default()
        },
    )
    .expect("create manager");

    // 500 -> uploaded_at stays NULL
    let stats_500 = mgr.flush_blocking();
    assert_eq!(stats_500.uploaded, 0);
    assert_eq!(stats_500.retained, 1);
    assert_eq!(mgr.pending_count(), 1);
    assert_eq!(mgr.uploaded_count(), 0);
    assert!(
        db.load_session("s_retry")
            .unwrap()
            .unwrap()
            .uploaded_at
            .is_none()
    );

    // Server recovers to 200 -> succeeds and sets uploaded_at
    server.set_status(200);
    let stats_200 = mgr.flush_blocking();
    assert_eq!(stats_200.uploaded, 1);
    assert_eq!(mgr.pending_count(), 0);
    assert_eq!(mgr.uploaded_count(), 1);
    assert!(
        db.load_session("s_retry")
            .unwrap()
            .unwrap()
            .uploaded_at
            .is_some()
    );

    // Offline port also retains silently
    let closed_listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral");
    let dead_port = closed_listener.local_addr().expect("addr").port();
    drop(closed_listener);

    let sess_off = sample_new_session("s_offline", 1_750_000_200, 10);
    db.insert_completed_session(
        &sess_off,
        HistoryOutcome::Completed,
        1_750_000_230,
        &sample_history_steps(4, 10),
        11250,
        31520,
        4,
        &RetentionPolicy::default(),
    )
    .expect("insert offline");

    let offline_mgr = TelemetryManager::new(
        Arc::clone(&db),
        TelemetryConfig {
            opt_in: true,
            endpoint_override: Some(format!("http://127.0.0.1:{dead_port}/v1/craft-telemetry")),
            allow_insecure_http: true,
            connect_timeout: Duration::from_millis(400),
            request_timeout: Duration::from_secs(1),
            ..TelemetryConfig::default()
        },
    )
    .expect("create offline manager");

    let stats_off = offline_mgr.flush_blocking();
    assert_eq!(stats_off.uploaded, 0);
    assert_eq!(stats_off.retained, 1);
    assert!(
        db.load_session("s_offline")
            .unwrap()
            .unwrap()
            .uploaded_at
            .is_none()
    );
}

#[test]
fn endpoint_security_rules() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let db = Arc::new(HistoryDb::open(tmp.path().join("sec.db")).expect("open"));
    let _mgr = TelemetryManager::new(
        Arc::clone(&db),
        TelemetryConfig {
            opt_in: true,
            ..TelemetryConfig::default()
        },
    )
    .expect("default https endpoint allowed");

    assert_eq!(
        resolve_telemetry_endpoint(None),
        std::env::var("ICEXIV_CRAFT_HELPER_TELEMETRY_URL")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| DEFAULT_TELEMETRY_ENDPOINT.to_string())
    );

    let err = TelemetryManager::new(
        db,
        TelemetryConfig {
            opt_in: true,
            endpoint_override: Some("http://analytics.icexiv.top/v1/craft-telemetry".to_string()),
            allow_insecure_http: false,
            ..TelemetryConfig::default()
        },
    );
    assert!(matches!(err, Err(TelemetryError::InsecureEndpoint(_))));
}

#[test]
fn telemetry_solver_mode_rl_sh_det_serde_and_sqlite_roundtrip() {
    let encoded = serde_json::to_string(&TelemetrySolverMode::RlShDet).expect("serialize");
    assert_eq!(encoded, "\"rl_sh_det\"");
    let decoded: TelemetrySolverMode = serde_json::from_str(&encoded).expect("deserialize");
    assert_eq!(decoded, TelemetrySolverMode::RlShDet);

    // Legacy modes remain 100% backward compatible.
    assert_eq!(
        serde_json::from_str::<TelemetrySolverMode>("\"rl_puct\"").unwrap(),
        TelemetrySolverMode::RlPuct
    );
    assert_eq!(
        serde_json::from_str::<TelemetrySolverMode>("\"pure_rl\"").unwrap(),
        TelemetrySolverMode::PureRl
    );
    assert_eq!(
        serde_json::from_str::<TelemetrySolverMode>("\"heuristic\"").unwrap(),
        TelemetrySolverMode::Heuristic
    );

    let tmp = tempfile::tempdir().expect("tempdir");
    let db = HistoryDb::open(tmp.path().join("sh_det.db")).expect("open");
    let mut sess = sample_new_session("s_sh_det", 1_735_100_000, 1);
    sess.engine = "RL-SH".to_string();
    sess.solver_mode = TelemetrySolverMode::RlShDet;
    db.insert_completed_session(
        &sess,
        HistoryOutcome::Completed,
        1_735_100_030,
        &sample_history_steps(3, 1),
        11250,
        31520,
        3,
        &RetentionPolicy::default(),
    )
    .expect("insert");
    let loaded = db.load_session("s_sh_det").expect("load").expect("present");
    assert_eq!(loaded.solver_mode, TelemetrySolverMode::RlShDet);
    assert_eq!(loaded.engine, "RL-SH");
}

#[test]
fn history_step_legacy_trace_gz_backward_compat_and_new_fields_roundtrip() {
    use flate2::Compression;
    use flate2::write::GzEncoder;
    use std::io::Write;
    use telemetry::{ActionConfidence, compress_trace, decompress_trace};

    // 1. Legacy JSON payload without `seq`, `inferred_action_confidence`, or `is_terminal`
    let legacy_json = r#"[
        {
            "step": 1,
            "dt": 0,
            "condition": "Normal",
            "progress": 0,
            "quality": 0,
            "durability": 60,
            "cp": 764,
            "buffs_mask": 0,
            "sturdy_streak": 0,
            "physics_residual_ok": true,
            "inferred_action": "MuscleMemory",
            "top3": [],
            "winrate": 0.92
        },
        {
            "step": 2,
            "dt": 2400,
            "condition": "Sturdy",
            "progress": 945,
            "quality": 0,
            "durability": 50,
            "cp": 758,
            "buffs_mask": 0,
            "sturdy_streak": 1,
            "physics_residual_ok": true,
            "inferred_action": null,
            "top3": []
        }
    ]"#;
    // Direct JSON deserialization leaves `seq == 0`, with `effective_seq(idx) == idx + 1`
    let raw_steps: Vec<HistoryStep> = serde_json::from_str(legacy_json).expect("legacy json");
    assert_eq!(raw_steps.len(), 2);
    assert_eq!(raw_steps[0].seq, 0);
    assert_eq!(raw_steps[0].effective_seq(0), 1);
    assert_eq!(raw_steps[1].effective_seq(1), 2);
    assert_eq!(raw_steps[0].inferred_action_confidence, None);
    assert!(!raw_steps[0].is_terminal);

    // `decompress_trace` automatically normalizes legacy `seq == 0` -> 1, 2, ...
    let mut enc = GzEncoder::new(Vec::new(), Compression::default());
    enc.write_all(legacy_json.as_bytes()).expect("write gz");
    let legacy_gz = enc.finish().expect("finish gz");
    let hydrated = decompress_trace(&legacy_gz).expect("decompress legacy trace_gz");
    assert_eq!(hydrated[0].seq, 1);
    assert_eq!(hydrated[1].seq, 2);
    assert_eq!(
        hydrated[0].inferred_action,
        Some(ExpertAction::MuscleMemory)
    );
    assert_eq!(hydrated[0].inferred_action_confidence, None);
    assert!(!hydrated[0].is_terminal);

    // 2. New format with 0-step same-craft_step rows (`seq=1,2` both `step=1`),
    //    `Exact` / `Guessed` / `None` confidence, and standalone `is_terminal` row.
    let new_steps = vec![
        HistoryStep {
            seq: 1,
            step: 1,
            dt: 0,
            condition: CraftCondition::Normal,
            progress: 0,
            quality: 0,
            durability: 60,
            cp: 764,
            buffs_mask: 0,
            physics_residual_ok: true,
            inferred_action: Some(ExpertAction::QuickInnovation),
            inferred_action_confidence: Some(telemetry::ActionConfidence::Exact),
            action_succeeded: Some(true),
            is_terminal: false,
            terminal_inferred: false,
            mode: Some("auto".to_string()),
            speed_pref: Some(0.5),
            top3: Vec::new(),
            winrate: Some(0.95),
            root_u: Some(0.95),
            root_est_steps: Some(2.0),
            solve_ms: Some(18.5),
            solve_sims: Some(2100),
        },
        HistoryStep {
            seq: 2,
            step: 1,
            dt: 1200,
            condition: CraftCondition::Normal,
            progress: 0,
            quality: 0,
            durability: 60,
            cp: 764,
            buffs_mask: 0,
            physics_residual_ok: true,
            inferred_action: Some(ExpertAction::HastyTouch),
            inferred_action_confidence: Some(ActionConfidence::Guessed),
            action_succeeded: Some(false),
            is_terminal: false,
            terminal_inferred: false,
            mode: Some("auto".to_string()),
            speed_pref: Some(0.5),
            top3: Vec::new(),
            winrate: Some(0.96),
            root_u: Some(0.96),
            root_est_steps: Some(1.0),
            solve_ms: Some(21.5),
            solve_sims: Some(2500),
        },
        HistoryStep {
            seq: 3,
            step: 2,
            dt: 3600,
            condition: CraftCondition::Normal,
            progress: 11250,
            quality: 31520,
            durability: 50,
            cp: 764,
            buffs_mask: 0,
            physics_residual_ok: true,
            inferred_action: None,
            inferred_action_confidence: None,
            action_succeeded: None,
            is_terminal: true,
            terminal_inferred: false,
            mode: None,
            speed_pref: None,
            top3: Vec::new(),
            winrate: Some(1.0),
            root_u: Some(1.0),
            root_est_steps: Some(0.0),
            solve_ms: None,
            solve_sims: None,
        },
    ];
    let gz = compress_trace(&new_steps).expect("compress");
    let decoded = decompress_trace(&gz).expect("decompress");
    assert_eq!(decoded, new_steps);
    assert_eq!(decoded[0].seq, 1);
    assert_eq!(decoded[0].step, 1);
    assert_eq!(decoded[1].seq, 2);
    assert_eq!(decoded[1].step, 1);
    assert_eq!(
        decoded[1].inferred_action_confidence,
        Some(ActionConfidence::Guessed)
    );
    assert!(decoded[2].is_terminal);
    assert_eq!(decoded[2].inferred_action, None);
}

#[test]
fn default_endpoint_and_custom_user_agent_and_uuid_v4_uniqueness() {
    assert_eq!(
        DEFAULT_TELEMETRY_ENDPOINT,
        "https://craft.icexiv.top/api/telemetry"
    );

    // Pure random UUID v4 validation & uniqueness.
    let mut seen = std::collections::HashSet::new();
    for _ in 0..64 {
        let u = generate_uuid_v4();
        assert!(is_valid_uuid_v4(&u), "invalid uuid v4: {u}");
        assert!(seen.insert(u), "duplicate uuid v4 generated");
    }
    assert!(!is_valid_uuid_v4("craft_1700000000000_12345_0001"));
    assert!(!is_valid_uuid_v4("550e8400-e29b-11d4-a716-446655440000")); // version 1, not 4
    assert!(!is_valid_uuid_v4("550e8400-e29b-41d4-c716-446655440000")); // invalid variant

    // Two identical crafts stored in SQLite must have identical session_hash yet distinct UUID v4 session_id!
    let tmp = tempfile::tempdir().expect("tempdir");
    let db = Arc::new(HistoryDb::open(tmp.path().join("dup.db")).expect("open"));
    let steps = sample_history_steps(4, 7);
    let s1 = sample_new_session("craft_dup_1", 1_750_000_001, 7);
    let s2 = sample_new_session("craft_dup_2", 1_750_000_002, 7);
    db.insert_completed_session(
        &s1,
        HistoryOutcome::Completed,
        1_750_000_010,
        &steps,
        11250,
        31520,
        4,
        &RetentionPolicy::default(),
    )
    .expect("insert 1");
    db.insert_completed_session(
        &s2,
        HistoryOutcome::Completed,
        1_750_000_020,
        &steps,
        11250,
        31520,
        4,
        &RetentionPolicy::default(),
    )
    .expect("insert 2");

    let r1 = db
        .load_session("craft_dup_1")
        .unwrap()
        .unwrap()
        .to_telemetry_report();
    let r2 = db
        .load_session("craft_dup_2")
        .unwrap()
        .unwrap()
        .to_telemetry_report();
    assert!(is_valid_uuid_v4(&r1.session_id));
    assert!(is_valid_uuid_v4(&r2.session_id));
    assert_ne!(
        r1.session_id, r2.session_id,
        "identical repeat crafts must receive distinct session_id UUID v4"
    );
    assert_eq!(
        r1.session_hash, r2.session_hash,
        "identical crafts preserve deterministic content checksum"
    );

    // Custom app build version flows into HTTP User-Agent header & X-Install-Id header.
    let server = MockTelemetryServer::start(200);
    let install_id = generate_uuid_v4();
    let mgr = TelemetryManager::new(
        Arc::clone(&db),
        TelemetryConfig {
            opt_in: true,
            install_id: Some(install_id.clone()),
            app_version: Some("0.9.42-rc1".to_string()),
            endpoint_override: Some(server.endpoint_url.clone()),
            allow_insecure_http: true,
            ..TelemetryConfig::default()
        },
    )
    .expect("mgr");
    assert_eq!(mgr.user_agent(), "icexiv-craft-helper/0.9.42-rc1");
    let stats = mgr.flush_blocking();
    assert_eq!(stats.uploaded, 2);

    let reqs = server.take_requests();
    assert_eq!(reqs.len(), 1);
    assert_eq!(
        reqs[0].headers.get("user-agent").map(String::as_str),
        Some("icexiv-craft-helper/0.9.42-rc1")
    );
    assert_eq!(
        reqs[0].headers.get("x-install-id").map(String::as_str),
        Some(install_id.as_str())
    );
    let mut decoder = GzDecoder::new(reqs[0].body.as_slice());
    let mut body = String::new();
    decoder.read_to_string(&mut body).expect("gunzip");
    validate_zero_pii_json(&body).expect("batch zero PII");
    let batch: CraftTelemetryBatchV1 = serde_json::from_str(&body).expect("parse batch");
    assert_eq!(batch.install_id.as_deref(), Some(install_id.as_str()));
    assert_eq!(batch.reports.len(), 2);
    assert_ne!(batch.reports[0].session_id, batch.reports[1].session_id);
    assert_eq!(
        batch.reports[0].install_id.as_deref(),
        Some(install_id.as_str())
    );
}

#[test]
fn buffs_mask_bits_0_to_63_roundtrip_including_material_miracle_and_legacy_compat() {
    let buffs = ExpertBuffs {
        inner_quiet: 10,
        waste_not: 8,
        innovation: 4,
        veneration: 4,
        great_strides: 3,
        muscle_memory: 5,
        manipulation: 8,
        final_appraisal: 5,
        combo: ExpertCombo::StandardTouch,
        expedience: true,
        trained_perfection_available: true,
        trained_perfection_active: true,
        heart_and_soul_available: true,
        heart_and_soul_active: true,
        quick_innovation_available: true,
        careful_observation_charges: 3,
    };

    // Case 1: material_miracle_left in 0..=15 -> stored cleanly in bits 44..=47, reserved 54..=57 == 0, bits 58..=63 == 0
    let extras_short = TelemetryBuffsExtras {
        steady_hand_left: 5,
        material_miracle_left: 12,
        material_miracle_charges: 4,
        steady_hand_charges: 3,
    };
    let mask_short = encode_buffs_mask_full(&buffs, extras_short);
    assert_eq!((mask_short >> 41) & 0x7, 5);
    assert_eq!((mask_short >> 44) & 0xF, 12);
    assert_eq!((mask_short >> 48) & 0x7, 4);
    assert_eq!((mask_short >> 51) & 0x7, 3);
    assert_eq!((mask_short >> 54) & 0xF, 0);
    assert_eq!((mask_short >> 58) & 0x3F, 0);
    let (dec_b, dec_e) = decode_buffs_mask_full(mask_short);
    assert_eq!(dec_b, buffs);
    assert_eq!(dec_e, extras_short);

    // Case 2: real FF14 7.55 45-second countdown + legacy bits 54..=57 set are ignored cleanly
    let mut st = ExpertState {
        step: 5,
        durability: 40,
        progress: 2400,
        quality: 6800,
        cp: 520,
        condition: CraftCondition::Robust,
        buffs,
        steady_hand_left: 3,
        steady_hand_charges: 2,
        material_miracle_left: 45,
        material_miracle_charges: 1,
    };
    let mask_45 = encode_state_buffs_mask(&st);
    assert_eq!((mask_45 >> 44) & 0xF, 15);
    assert_eq!((mask_45 >> 54) & 0xF, 0);
    assert_eq!((mask_45 >> 58) & 0x3F, 45);
    // Simulate legacy v0.1.0/v0.1.1 payload having bits 54..=57 populated
    let legacy_mask_45 = mask_45 | (9u64 << 54);
    let (dec_b2, dec_e2) = decode_buffs_mask_full(legacy_mask_45);
    assert_eq!(dec_b2, buffs);
    assert_eq!(dec_e2.material_miracle_left, 45);
    assert_eq!(dec_e2.material_miracle_charges, 1);
    assert_eq!(dec_e2.steady_hand_charges, 2);

    // Zero case leaves upper bits clean.
    st.material_miracle_left = 0;
    st.material_miracle_charges = 0;
    st.steady_hand_charges = 0;
    let mask_zero = encode_state_buffs_mask(&st);
    assert_eq!(mask_zero >> 44, 0);

    // Case 3: Robust condition roundtrip through HistoryStep & TelemetryStep
    let robust_step = HistoryStep {
        seq: 1,
        step: 5,
        dt: 1200,
        condition: CraftCondition::Robust,
        progress: 2400,
        quality: 6800,
        durability: 40,
        cp: 520,
        buffs_mask: mask_45,
        physics_residual_ok: true,
        inferred_action: Some(ExpertAction::PreparatoryTouch),
        inferred_action_confidence: Some(telemetry::ActionConfidence::Exact),
        action_succeeded: Some(true),
        is_terminal: false,
        terminal_inferred: false,
        mode: Some("auto".to_string()),
        speed_pref: Some(0.5),
        top3: Vec::new(),
        winrate: Some(0.95),
        root_u: Some(0.95),
        root_est_steps: Some(12.0),
        solve_ms: Some(19.0),
        solve_sims: Some(1800),
    };
    let json = serde_json::to_string(&robust_step).expect("serialize Robust HistoryStep");
    assert!(json.contains("\"Robust\""));
    let roundtrip: HistoryStep =
        serde_json::from_str(&json).expect("deserialize Robust HistoryStep");
    assert_eq!(roundtrip.condition, CraftCondition::Robust);
    assert_eq!(
        roundtrip.to_telemetry_step().condition,
        CraftCondition::Robust
    );
}

#[test]
fn permanent_400_413_422_never_head_of_line_block_newer_batches_while_408_429_500_retry() {
    let server = MockTelemetryServer::start(200);
    let tmp = tempfile::tempdir().expect("tempdir");
    let db = Arc::new(HistoryDb::open(tmp.path().join("hol.db")).expect("open"));

    for i in 1..=3u32 {
        let sess = sample_new_session(&format!("s_hol_{i}"), 1_750_000_000 + i64::from(i), i);
        db.insert_completed_session(
            &sess,
            HistoryOutcome::Completed,
            1_750_000_100 + i64::from(i),
            &sample_history_steps(4, i),
            11250,
            31520,
            4,
            &RetentionPolicy::default(),
        )
        .expect("insert");
    }

    // Batch size = 2:
    // Req 1: batch [s1, s2] -> 422 (PermanentReject -> splits to single reports)
    // Req 2: single [s1] -> 400 (PermanentReject -> marked upload_rejected_at)
    // Req 3: single [s2] -> 200 (Delivered -> marked uploaded_at)
    // Req 4: next batch [s3] -> 200 (Delivered -> NOT head-of-line blocked by s1!)
    server.push_statuses(&[422, 400, 200, 200]);

    let mgr = TelemetryManager::new(
        Arc::clone(&db),
        TelemetryConfig {
            opt_in: true,
            endpoint_override: Some(server.endpoint_url.clone()),
            batch_size: 2,
            allow_insecure_http: true,
            ..TelemetryConfig::default()
        },
    )
    .expect("mgr");

    let stats = mgr.flush_blocking();
    assert_eq!(stats.rejected, 1);
    assert_eq!(stats.uploaded, 2);
    assert_eq!(stats.retained, 0);
    assert_eq!(mgr.pending_count(), 0);
    assert_eq!(mgr.uploaded_count(), 2);

    let r1 = db.load_session("s_hol_1").unwrap().unwrap();
    let r2 = db.load_session("s_hol_2").unwrap().unwrap();
    let r3 = db.load_session("s_hol_3").unwrap().unwrap();
    assert!(r1.upload_rejected_at.is_some());
    assert!(r1.uploaded_at.is_none());
    assert!(r2.uploaded_at.is_some());
    assert!(r3.uploaded_at.is_some());

    // 408 / 429 must still be treated as RetryLater (not permanently rejected).
    let sess4 = sample_new_session("s_retry_429", 1_750_000_200, 4);
    db.insert_completed_session(
        &sess4,
        HistoryOutcome::Completed,
        1_750_000_210,
        &sample_history_steps(4, 4),
        11250,
        31520,
        4,
        &RetentionPolicy::default(),
    )
    .expect("insert 4");

    for code in [408u16, 429u16] {
        server.set_status(code);
        let st = mgr.flush_blocking();
        assert_eq!(st.rejected, 0, "status {code} must NOT permanently reject");
        assert_eq!(st.retained, 1, "status {code} must retain for retry");
        assert_eq!(mgr.pending_count(), 1);
    }

    // 409 Conflict is idempotent Delivered.
    server.set_status(409);
    let st_409 = mgr.flush_blocking();
    assert_eq!(st_409.uploaded, 1);
    assert_eq!(mgr.pending_count(), 0);
}

#[test]
fn delayed_startup_flush_drains_offline_queue_automatically() {
    let server = MockTelemetryServer::start(200);
    let tmp = tempfile::tempdir().expect("tempdir");
    let db = Arc::new(HistoryDb::open(tmp.path().join("startup.db")).expect("open"));

    let sess = sample_new_session("s_startup_queued", 1_750_000_000, 1);
    db.insert_completed_session(
        &sess,
        HistoryOutcome::Completed,
        1_750_000_020,
        &sample_history_steps(4, 1),
        11250,
        31520,
        4,
        &RetentionPolicy::default(),
    )
    .expect("insert");

    // Disabled / opt-out manager must NOT schedule startup flush.
    let off_mgr = TelemetryManager::new(
        Arc::clone(&db),
        TelemetryConfig {
            opt_in: false,
            endpoint_override: Some(server.endpoint_url.clone()),
            allow_insecure_http: true,
            ..TelemetryConfig::default()
        },
    )
    .expect("off mgr");
    assert!(!off_mgr.trigger_delayed_background_flush(Duration::from_millis(10)));

    // Opt-in manager with pending rows schedules and drains automatically.
    let on_mgr = TelemetryManager::new(
        Arc::clone(&db),
        TelemetryConfig {
            opt_in: true,
            endpoint_override: Some(server.endpoint_url.clone()),
            allow_insecure_http: true,
            ..TelemetryConfig::default()
        },
    )
    .expect("on mgr");
    assert!(on_mgr.trigger_delayed_background_flush(Duration::from_millis(20)));

    let deadline = Instant::now() + Duration::from_secs(3);
    while on_mgr.pending_count() > 0 && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(on_mgr.pending_count(), 0);
    assert_eq!(on_mgr.uploaded_count(), 1);
    assert_eq!(server.count(), 1);
}

#[test]
fn eligibility_allows_aborted_and_ocr_lost_with_3_advancing_steps_and_excludes_short_mid_joins() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let db = HistoryDb::open(tmp.path().join("elig.db")).expect("open");
    let unlimited = RetentionPolicy {
        enabled: true,
        max_days: None,
        max_mb: None,
    };

    // 1. Mid-craft join at step 15 with only 2 observed steps -> advancing_steps = 2 < 3 -> EXCLUDED!
    let mut mid_join_steps = sample_history_steps(2, 1);
    mid_join_steps[0].step = 15;
    mid_join_steps[1].step = 16;
    db.insert_completed_session(
        &sample_new_session("s_mid_short", 1_750_000_001, 1),
        HistoryOutcome::Completed,
        1_750_000_010,
        &mid_join_steps,
        11250,
        31520,
        16,
        &unlimited,
    )
    .expect("insert mid short");

    // 2. Aborted with 3 advancing steps -> ELIGIBLE!
    db.insert_completed_session(
        &sample_new_session("s_aborted_3", 1_750_000_002, 2),
        HistoryOutcome::Aborted,
        1_750_000_011,
        &sample_history_steps(3, 2),
        5000,
        8000,
        3,
        &unlimited,
    )
    .expect("insert aborted 3");

    // 3. OcrLost with 3 advancing steps -> ELIGIBLE!
    db.insert_completed_session(
        &sample_new_session("s_ocr_lost_3", 1_750_000_003, 3),
        HistoryOutcome::OcrLost,
        1_750_000_012,
        &sample_history_steps(3, 3),
        5000,
        8000,
        3,
        &unlimited,
    )
    .expect("insert ocr_lost 3");

    let pending = db.query_pending_uploads(20).expect("query");
    let ids: Vec<&str> = pending.iter().map(|r| r.id.as_str()).collect();
    assert_eq!(ids, vec!["s_aborted_3", "s_ocr_lost_3"]);
    assert_eq!(
        db.visible_storage_stats().unwrap().pending_upload_count,
        pending.len() as u64
    );
    assert_eq!(
        db.storage_stats().unwrap().pending_upload_count,
        pending.len() as u64
    );

    let rep_ocr = pending[1].to_telemetry_report();
    assert_eq!(rep_ocr.outcome.status, TelemetryOutcomeStatus::OcrLost);
    assert!(rep_ocr.is_eligible());

    let rep_short = db
        .load_session("s_mid_short")
        .unwrap()
        .unwrap()
        .to_telemetry_report();
    assert_eq!(rep_short.outcome.start_step, 15);
    assert!(!rep_short.is_eligible());
}

#[test]
fn legacy_sqlite_schema_migrates_idempotently_and_backfills_report_uuid() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let db_path = tmp.path().join("legacy_history.db");

    // Create a pre-migration legacy history.db with the original 40-column table (no report_uuid, etc.).
    {
        let conn = rusqlite::Connection::open(&db_path).expect("open raw sqlite");
        conn.execute_batch(
            "CREATE TABLE sessions (
                id TEXT PRIMARY KEY,
                started_at INTEGER NOT NULL,
                ended_at INTEGER,
                recipe_id INTEGER,
                recipe_name TEXT NOT NULL,
                conditions_flag INTEGER,
                rlvl INTEGER,
                is_expert INTEGER NOT NULL DEFAULT 0,
                is_collectable INTEGER NOT NULL DEFAULT 0,
                splendorous_175 INTEGER NOT NULL DEFAULT 0,
                cosmic_steady_hand_charges INTEGER NOT NULL DEFAULT 0,
                job_id INTEGER NOT NULL DEFAULT 0,
                job_level INTEGER NOT NULL DEFAULT 100,
                craftsmanship INTEGER NOT NULL DEFAULT 0,
                control INTEGER NOT NULL DEFAULT 0,
                cp INTEGER NOT NULL DEFAULT 0,
                specialist INTEGER NOT NULL DEFAULT 0,
                model_id TEXT,
                model_abi INTEGER,
                model_sha256 TEXT,
                engine TEXT,
                solver_mode TEXT,
                solver_strategy TEXT,
                speed_pref REAL,
                budget_ms INTEGER,
                app_version TEXT,
                platform TEXT,
                outcome TEXT NOT NULL,
                final_progress INTEGER NOT NULL DEFAULT 0,
                max_progress INTEGER NOT NULL DEFAULT 0,
                final_quality INTEGER NOT NULL DEFAULT 0,
                max_quality INTEGER NOT NULL DEFAULT 0,
                target_quality INTEGER,
                max_durability INTEGER NOT NULL DEFAULT 0,
                total_steps INTEGER NOT NULL DEFAULT 0,
                advancing_steps INTEGER NOT NULL DEFAULT 0,
                clean_transitions INTEGER NOT NULL DEFAULT 0,
                trace_gz BLOB NOT NULL,
                trace_bytes INTEGER NOT NULL DEFAULT 0,
                uploaded_at INTEGER
            );",
        )
        .expect("create legacy table");

        let trace_gz = telemetry::compress_trace(&sample_history_steps(4, 1)).expect("compress");
        conn.execute(
            "INSERT INTO sessions (
                id, started_at, ended_at, recipe_id, recipe_name, conditions_flag, rlvl,
                is_expert, is_collectable, splendorous_175, cosmic_steady_hand_charges,
                job_id, job_level, craftsmanship, control, cp, specialist,
                model_id, model_abi, model_sha256, engine,
                solver_mode, solver_strategy, speed_pref, budget_ms,
                app_version, platform, outcome,
                final_progress, max_progress, final_quality, max_quality,
                target_quality, max_durability,
                total_steps, advancing_steps, clean_transitions,
                trace_gz, trace_bytes, uploaded_at
            ) VALUES (
                'craft_legacy_001', 1750000000, 1750000050, 36401, '旧版配方', 1011, 776,
                1, 0, 0, 0,
                13, 100, 5634, 5629, 764, 1,
                'craft-rl-v1', 5, 'abcdef012345', 'RL-PUCT',
                'rl_puct', 'auto', 0.48, 50,
                '0.1.0', 'linux-x86_64', 'completed',
                11250, 11250, 31520, 31520,
                31500, 60,
                4, 4, 2,
                ?1, ?2, NULL
            )",
            rusqlite::params![trace_gz, trace_gz.len() as i64],
        )
        .expect("insert legacy row");
    }

    // Open twice to confirm migration is 100% idempotent and preserves the backfilled UUID.
    let uuid_first = {
        let db = HistoryDb::open(&db_path).expect("migrate legacy db");
        let rec = db
            .load_session("craft_legacy_001")
            .expect("load migrated")
            .expect("row preserved");
        assert!(is_valid_uuid_v4(&rec.report_uuid));
        let report = rec.to_telemetry_report();
        assert_eq!(report.session_id, rec.report_uuid);
        let json = serde_json::to_string(&report).expect("serialize");
        validate_zero_pii_json(&json).expect("migrated report zero PII");
        rec.report_uuid
    };

    let db2 = HistoryDb::open(&db_path).expect("reopen migrated db");
    let rec2 = db2
        .load_session("craft_legacy_001")
        .expect("load second")
        .expect("row preserved");
    assert_eq!(rec2.report_uuid, uuid_first);
}

#[test]
fn validate_zero_pii_rejects_non_uuid_session_id_and_install_id() {
    assert!(
        validate_zero_pii_json(
            r#"{"session_id":"craft_1700000000000_12345_0001","schema_version":1}"#
        )
        .is_err()
    );
    assert!(
        validate_zero_pii_json(
            r#"{"session_id":"550e8400-e29b-41d4-a716-446655440000","install_id":"MAC-AA-BB-CC","schema_version":1}"#
        )
        .is_err()
    );
    assert!(
        validate_zero_pii_json(
            r#"{"session_id":"550e8400-e29b-41d4-a716-446655440000","install_id":"9f8c2a1b-4d7e-4c9a-9b3f-123456789abc","schema_version":1}"#
        )
        .is_ok()
    );
}

#[test]
fn user_version_migration_from_legacy_v0_to_v2_backfills_completeness_and_is_idempotent() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let db_path = tmp.path().join("legacy_v0_to_v2.db");

    // 1. Create a raw legacy v0 database (PRAGMA user_version == 0, original 40 columns)
    //    containing a complete session, a mid-craft+gapped+inferred-terminal session,
    //    and a corrupt trace_gz row that must not abort v2 backfill.
    {
        let conn = rusqlite::Connection::open(&db_path).expect("open raw sqlite");
        let uv: u32 = conn
            .query_row("PRAGMA user_version", [], |r| r.get(0))
            .expect("query initial user_version");
        assert_eq!(uv, 0);

        conn.execute_batch(
            "CREATE TABLE sessions (
                id TEXT PRIMARY KEY,
                started_at INTEGER NOT NULL,
                ended_at INTEGER,
                recipe_id INTEGER,
                recipe_name TEXT NOT NULL,
                conditions_flag INTEGER,
                rlvl INTEGER,
                is_expert INTEGER NOT NULL DEFAULT 0,
                is_collectable INTEGER NOT NULL DEFAULT 0,
                splendorous_175 INTEGER NOT NULL DEFAULT 0,
                cosmic_steady_hand_charges INTEGER NOT NULL DEFAULT 0,
                job_id INTEGER NOT NULL DEFAULT 0,
                job_level INTEGER NOT NULL DEFAULT 100,
                craftsmanship INTEGER NOT NULL DEFAULT 0,
                control INTEGER NOT NULL DEFAULT 0,
                cp INTEGER NOT NULL DEFAULT 0,
                specialist INTEGER NOT NULL DEFAULT 0,
                model_id TEXT,
                model_abi INTEGER,
                model_sha256 TEXT,
                engine TEXT,
                solver_mode TEXT,
                solver_strategy TEXT,
                speed_pref REAL,
                budget_ms INTEGER,
                app_version TEXT,
                platform TEXT,
                outcome TEXT NOT NULL,
                final_progress INTEGER NOT NULL DEFAULT 0,
                max_progress INTEGER NOT NULL DEFAULT 0,
                final_quality INTEGER NOT NULL DEFAULT 0,
                max_quality INTEGER NOT NULL DEFAULT 0,
                target_quality INTEGER,
                max_durability INTEGER NOT NULL DEFAULT 0,
                total_steps INTEGER NOT NULL DEFAULT 0,
                advancing_steps INTEGER NOT NULL DEFAULT 0,
                clean_transitions INTEGER NOT NULL DEFAULT 0,
                trace_gz BLOB NOT NULL,
                trace_bytes INTEGER NOT NULL DEFAULT 0,
                uploaded_at INTEGER
            );",
        )
        .expect("create legacy v0 table");

        let complete_gz =
            telemetry::compress_trace(&sample_history_steps(4, 1)).expect("compress complete");

        let mut partial_steps = sample_history_steps(3, 2);
        partial_steps[0].step = 8;
        partial_steps[1].step = 11;
        partial_steps[2].step = 12;
        partial_steps[2].is_terminal = true;
        partial_steps[2].terminal_inferred = true;
        partial_steps[2].inferred_action = None;
        let partial_gz = telemetry::compress_trace(&partial_steps).expect("compress partial");

        let corrupt_gz = b"not valid gzip bytes".to_vec();

        for (id, started_at, gz) in [
            ("v0_complete", 1_750_000_000i64, complete_gz),
            ("v0_partial", 1_750_000_100i64, partial_gz),
            ("v0_corrupt_trace", 1_750_000_200i64, corrupt_gz),
        ] {
            conn.execute(
                "INSERT INTO sessions (
                    id, started_at, ended_at, recipe_id, recipe_name, conditions_flag, rlvl,
                    is_expert, is_collectable, splendorous_175, cosmic_steady_hand_charges,
                    job_id, job_level, craftsmanship, control, cp, specialist,
                    model_id, model_abi, model_sha256, engine,
                    solver_mode, solver_strategy, speed_pref, budget_ms,
                    app_version, platform, outcome,
                    final_progress, max_progress, final_quality, max_quality,
                    target_quality, max_durability,
                    total_steps, advancing_steps, clean_transitions,
                    trace_gz, trace_bytes, uploaded_at
                ) VALUES (
                    ?1, ?2, ?2 + 30, 36401, '旧版配方', 1011, 776,
                    1, 0, 0, 0,
                    13, 100, 5634, 5629, 764, 1,
                    'craft-rl-v1', 5, 'abcdef012345', 'RL-PUCT',
                    'rl_puct', 'auto', 0.48, 50,
                    '0.1.0', 'linux-x86_64', 'completed',
                    11250, 11250, 31520, 31520,
                    31500, 60,
                    4, 4, 2,
                    ?3, ?4, NULL
                )",
                rusqlite::params![id, started_at, gz, gz.len() as i64],
            )
            .expect("insert v0 row");
        }
    }

    // 2. Open with HistoryDb -> migrates v0 -> v1 -> v2 transactionally and backfills completeness.
    let db = HistoryDb::open(&db_path).expect("migrate legacy v0 db");
    assert_eq!(
        db.schema_version().expect("schema_version"),
        telemetry::HISTORY_SCHEMA_VERSION
    );

    let visible = db.list_recent_visible_sessions(10).expect("list visible");
    assert_eq!(visible.len(), 3);
    // Ordered newest first: v0_corrupt_trace, v0_partial, v0_complete
    assert_eq!(visible[0].id, "v0_corrupt_trace");
    assert!(visible[0].completeness.is_complete());

    assert_eq!(visible[1].id, "v0_partial");
    assert!(visible[1].completeness.started_mid_craft);
    assert_eq!(visible[1].completeness.first_step, Some(8));
    assert!(visible[1].completeness.has_step_gaps);
    assert_eq!(visible[1].completeness.missing_ranges, vec![(9, 10)]);
    assert!(visible[1].completeness.terminal_inferred);

    assert_eq!(visible[2].id, "v0_complete");
    assert!(visible[2].completeness.is_complete());
    assert_eq!(visible[2].completeness.first_step, None);

    let rec_complete = db
        .load_session("v0_complete")
        .expect("load complete")
        .expect("present");
    assert!(is_valid_uuid_v4(&rec_complete.report_uuid));
    drop(db);

    // 3. Verify raw SQLite user_version and cached completeness columns directly.
    {
        let conn = rusqlite::Connection::open(&db_path).expect("inspect migrated sqlite");
        let uv: u32 = conn
            .query_row("PRAGMA user_version", [], |r| r.get(0))
            .expect("user_version");
        assert_eq!(uv, 2);

        let (cached, mid, first_step, gaps, term_inf): (i64, i64, i64, i64, i64) = conn
            .query_row(
                "SELECT completeness_cached, started_mid_craft, first_step, has_step_gaps, terminal_inferred
                 FROM sessions WHERE id = 'v0_partial'",
                [],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?)),
            )
            .expect("query cached columns");
        assert_eq!((cached, mid, first_step, gaps, term_inf), (1, 1, 8, 1, 1));
    }

    // 4. Re-open is idempotent and preserves report_uuid & user_version.
    let db2 = HistoryDb::open(&db_path).expect("reopen migrated db");
    assert_eq!(db2.schema_version().expect("schema_version 2"), 2);
    assert_eq!(
        db2.load_session("v0_complete")
            .unwrap()
            .unwrap()
            .report_uuid,
        rec_complete.report_uuid
    );

    // 5. Freshly created DB also has PRAGMA auto_vacuum = INCREMENTAL (2) and user_version = 2.
    let fresh_path = tmp.path().join("fresh_v2.db");
    let fresh_db = HistoryDb::open(&fresh_path).expect("open fresh db");
    assert_eq!(fresh_db.schema_version().expect("fresh version"), 2);
    drop(fresh_db);
    let fresh_conn = rusqlite::Connection::open(&fresh_path).expect("inspect fresh");
    let auto_vacuum: i64 = fresh_conn
        .query_row("PRAGMA auto_vacuum", [], |r| r.get(0))
        .expect("auto_vacuum");
    assert_eq!(auto_vacuum, 2);
}

#[test]
fn list_recent_visible_sessions_uses_cached_completeness_without_decompressing_trace_gz() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let db_path = tmp.path().join("cached_completeness.db");
    let unlimited = RetentionPolicy {
        enabled: true,
        max_days: None,
        max_mb: None,
    };

    let db = HistoryDb::open(&db_path).expect("open");

    // 1. Insert a completed session with mid-craft + step gap + inferred terminal.
    let mut cached_steps = sample_history_steps(3, 1);
    cached_steps[0].step = 6;
    cached_steps[1].step = 9;
    cached_steps[2].step = 10;
    cached_steps[2].is_terminal = true;
    cached_steps[2].terminal_inferred = true;
    cached_steps[2].inferred_action = None;
    db.insert_completed_session(
        &sample_new_session("sess_cached", 1_760_000_100, 1),
        HistoryOutcome::Completed,
        1_760_000_140,
        &cached_steps,
        11250,
        31520,
        10,
        &unlimited,
    )
    .expect("insert cached");

    // 2. Also insert an in_progress session via begin_session + update_session_progress.
    let mut prog_steps = sample_history_steps(2, 2);
    prog_steps[0].step = 4;
    prog_steps[1].step = 5;
    let prog_sess = sample_new_session("sess_prog", 1_760_000_200, 2);
    db.begin_session(&prog_sess).expect("begin prog");
    db.update_session_progress(
        &prog_sess.id,
        &HistoryProgressUpdate {
            steps: &prog_steps,
            final_progress: 3000,
            final_quality: 5000,
            total_steps: 5,
        },
    )
    .expect("update prog");

    // 3. Insert a third session and manually reset completeness_cached = 0 to test fallback path.
    let mut fallback_steps = sample_history_steps(2, 3);
    fallback_steps[0].step = 7;
    fallback_steps[1].step = 8;
    db.insert_completed_session(
        &sample_new_session("sess_uncached_fallback", 1_760_000_050, 3),
        HistoryOutcome::Completed,
        1_760_000_080,
        &fallback_steps,
        11250,
        31520,
        8,
        &unlimited,
    )
    .expect("insert fallback");

    // Corrupt trace_gz directly in SQLite on the two cached rows (leaving completeness_cached = 1),
    // and clear completeness_cached = 0 on sess_uncached_fallback (keeping its valid trace_gz).
    {
        let raw_conn = rusqlite::Connection::open(&db_path).expect("open raw conn");
        raw_conn
            .execute(
                "UPDATE sessions SET trace_gz = X'DEADBEEF' WHERE id IN ('sess_cached', 'sess_prog')",
                [],
            )
            .expect("corrupt trace_gz on cached rows");
        raw_conn
            .execute(
                "UPDATE sessions
                 SET completeness_cached = 0, started_mid_craft = 0, first_step = 1,
                     has_step_gaps = 0, terminal_inferred = 0, completeness_missing_ranges = ''
                 WHERE id = 'sess_uncached_fallback'",
                [],
            )
            .expect("reset cache flag for fallback row");
    }

    let visible = db.list_recent_visible_sessions(10).expect("list visible");
    assert_eq!(visible.len(), 3);

    // sess_prog: read directly from cached columns despite invalid trace_gz!
    assert_eq!(visible[0].id, "sess_prog");
    assert!(visible[0].completeness.started_mid_craft);
    assert_eq!(visible[0].completeness.first_step, Some(4));
    assert!(!visible[0].completeness.has_step_gaps);

    // sess_cached: read directly from cached columns despite invalid trace_gz!
    assert_eq!(visible[1].id, "sess_cached");
    assert!(visible[1].completeness.started_mid_craft);
    assert_eq!(visible[1].completeness.first_step, Some(6));
    assert!(visible[1].completeness.has_step_gaps);
    assert_eq!(visible[1].completeness.missing_ranges, vec![(7, 8)]);
    assert!(visible[1].completeness.terminal_inferred);

    // sess_uncached_fallback: completeness_cached == 0 fell back to decompress_trace!
    assert_eq!(visible[2].id, "sess_uncached_fallback");
    assert!(visible[2].completeness.started_mid_craft);
    assert_eq!(visible[2].completeness.first_step, Some(7));
}

#[test]
fn corrupt_history_db_open_with_recovery_quarantines_sidecars_and_recreates_clean_db() {
    let tmp = tempfile::tempdir().expect("tempdir");

    // Case 1: SQLITE_NOTADB (non-SQLite garbage file + stale -wal and -shm sidecars)
    let db_path = tmp.path().join("history.db");
    let wal_path = tmp.path().join("history.db-wal");
    let shm_path = tmp.path().join("history.db-shm");
    let garbage = b"corrupted non-sqlite payload 1234567890";
    std::fs::write(&db_path, garbage).expect("write garbage db");
    std::fs::write(&wal_path, b"stale wal").expect("write stale wal");
    std::fs::write(&shm_path, b"stale shm").expect("write stale shm");

    assert!(
        HistoryDb::open(&db_path).is_err(),
        "raw HistoryDb::open must reject corrupt database"
    );

    let (db, notice_opt) =
        HistoryDb::open_with_recovery(&db_path).expect("recover corrupt history.db");
    let notice = notice_opt.expect("recovery notice must be returned");
    assert_eq!(notice.backup_path.parent(), Some(tmp.path()));
    let backup_name = notice
        .backup_path
        .file_name()
        .expect("backup filename")
        .to_string_lossy();
    assert!(
        backup_name.starts_with("history.db.corrupt."),
        "unexpected backup name: {backup_name}"
    );
    assert_eq!(
        std::fs::read(&notice.backup_path).expect("read quarantined db"),
        garbage
    );
    assert!(!notice.reason.is_empty());

    // Verify -wal and -shm sidecars were quarantined alongside the corrupt DB.
    let mut backup_wal = notice.backup_path.as_os_str().to_os_string();
    backup_wal.push("-wal");
    let mut backup_shm = notice.backup_path.as_os_str().to_os_string();
    backup_shm.push("-shm");
    assert_eq!(
        std::fs::read(std::path::PathBuf::from(backup_wal)).expect("quarantined wal"),
        b"stale wal"
    );
    assert_eq!(
        std::fs::read(std::path::PathBuf::from(backup_shm)).expect("quarantined shm"),
        b"stale shm"
    );

    // Recreated DB is healthy, on latest schema version, and writable.
    assert_eq!(
        db.schema_version().expect("schema_version"),
        telemetry::HISTORY_SCHEMA_VERSION
    );
    db.insert_completed_session(
        &sample_new_session("after_recovery", 1_760_100_000, 1),
        HistoryOutcome::Completed,
        1_760_100_030,
        &sample_history_steps(4, 1),
        11250,
        31520,
        4,
        &RetentionPolicy::default(),
    )
    .expect("insert after recovery");
    assert_eq!(db.list_recent_visible_sessions(10).unwrap().len(), 1);
    drop(db);

    // Reopening the healthy DB returns None recovery notice.
    let (_db_clean, clean_notice) =
        HistoryDb::open_with_recovery(&db_path).expect("reopen healthy db");
    assert!(clean_notice.is_none());

    // Case 2: Valid SQLite header with corrupted B-tree page (caught by PRAGMA quick_check(1))
    let btree_path = tmp.path().join("btree_corrupt.db");
    {
        let valid_db = HistoryDb::open(&btree_path).expect("create valid db");
        let unlimited = RetentionPolicy {
            enabled: true,
            max_days: None,
            max_mb: None,
        };
        for i in 0..10u32 {
            valid_db
                .insert_completed_session(
                    &sample_new_session(&format!("valid_{i}"), 1_760_200_000 + i64::from(i), i),
                    HistoryOutcome::Completed,
                    1_760_200_050 + i64::from(i),
                    &sample_history_steps(15, i),
                    11250,
                    31520,
                    15,
                    &unlimited,
                )
                .expect("insert");
        }
    }
    // Checkpoint and switch to DELETE journal mode so all B-tree pages live inside the main file,
    // then corrupt an interior B-tree page while keeping the 100-byte SQLite header intact.
    {
        let conn = rusqlite::Connection::open(&btree_path).expect("raw open");
        conn.execute_batch("PRAGMA wal_checkpoint(TRUNCATE); PRAGMA journal_mode = DELETE;")
            .expect("checkpoint");
    }
    let mut bytes = std::fs::read(&btree_path).expect("read btree db");
    assert!(bytes.len() >= 8192, "expected multi-page sqlite db");
    for b in &mut bytes[4096..8192] {
        *b = 0xFF;
    }
    std::fs::write(&btree_path, &bytes).expect("write corrupted page");

    let (recovered_db, btree_notice) =
        HistoryDb::open_with_recovery(&btree_path).expect("recover btree corrupt db");
    let btree_notice = btree_notice.expect("expected recovery notice for corrupt btree page");
    assert!(btree_notice.backup_path.exists());
    assert_eq!(recovered_db.storage_stats().unwrap().total_sessions, 0);
}

#[test]
fn hoisted_vacuum_retention_with_over_60_rows_evicts_oldest_and_compacts_footprint() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let db_path = tmp.path().join("hoisted_vacuum.db");
    let db = HistoryDb::open(&db_path).expect("open");
    let now = 1_810_000_000i64;
    let unlimited = RetentionPolicy {
        enabled: true,
        max_days: None,
        max_mb: None,
    };

    // Insert 90 sessions (>60 rows -> requires multiple DELETE LIMIT 20 batches).
    for i in 0..90u32 {
        let ts = now + i64::from(i) * 10;
        let sess = sample_new_session(&format!("hoist_{i:02}"), ts, 200 + i);
        let steps = sample_history_steps(45, 200 + i);
        db.insert_completed_session(
            &sess,
            HistoryOutcome::Completed,
            ts + 5,
            &steps,
            11250,
            31520,
            45,
            &unlimited,
        )
        .expect("insert");
    }

    let before = db.storage_stats().expect("stats before");
    assert_eq!(before.total_sessions, 90);
    assert!(before.db_bytes > 150_000);

    // Budget above SQLite's fixed 32 KiB WAL `-shm` index floor + empty DB pages (~52 KiB),
    // yet tight enough to force eviction of >60 rows across 3+ batches plus a single hoisted VACUUM.
    let limit_bytes = 96 * 1024;
    let stats = db
        .apply_retention_with_byte_limit(None, Some(limit_bytes), now + 10_000)
        .expect("apply size limit");
    assert!(
        stats.deleted_by_size >= 60,
        "expected >= 60 evicted rows across multiple batches, got {}",
        stats.deleted_by_size
    );

    let after = db.storage_stats().expect("stats after");
    assert!(after.total_sessions < before.total_sessions);
    assert!(
        after.db_bytes <= limit_bytes,
        "hoisted VACUUM must compact on-disk footprint ({}) <= limit ({})",
        after.db_bytes,
        limit_bytes
    );

    let remaining = db.list_recent_sessions(100).expect("list remaining");
    let newest = remaining
        .first()
        .expect("newest sessions must survive size retention");
    assert_eq!(newest.id, "hoist_89", "must evict oldest sessions first");
}

#[test]
fn export_jsonl_skips_corrupt_and_future_trace_rows_without_aborting() {
    use flate2::Compression;
    use flate2::write::GzEncoder;

    let tmp = tempfile::tempdir().expect("tempdir");
    let db_path = tmp.path().join("resilient_export.db");
    let db = HistoryDb::open(&db_path).expect("open");
    let unlimited = RetentionPolicy {
        enabled: true,
        max_days: None,
        max_mb: None,
    };

    for (idx, id) in [
        (1u32, "exp_ok_1"),
        (2, "exp_bad_gz"),
        (3, "exp_future_enum"),
        (4, "exp_ok_2"),
    ] {
        let ts = 1_770_000_000 + i64::from(idx) * 60;
        db.insert_completed_session(
            &sample_new_session(id, ts, idx),
            HistoryOutcome::Completed,
            ts + 20,
            &sample_history_steps(4, idx),
            11250,
            31520,
            4,
            &unlimited,
        )
        .expect("insert");
    }

    // Corrupt row #2 with invalid gzip bytes and row #3 with valid gzip containing an unknown
    // future CraftCondition variant (simulating a future-version downgrade).
    let future_json = r#"[{"seq":1,"step":1,"dt":0,"condition":"FuturePatch90SuperGood","progress":0,"quality":0,"durability":60,"cp":700,"buffs_mask":0,"sturdy_streak":0,"physics_residual_ok":true,"inferred_action":null,"top3":[]}]"#;
    let mut enc = GzEncoder::new(Vec::new(), Compression::default());
    enc.write_all(future_json.as_bytes())
        .expect("write future gz");
    let future_gz = enc.finish().expect("finish future gz");

    {
        let raw_conn = rusqlite::Connection::open(&db_path).expect("open raw");
        raw_conn
            .execute(
                "UPDATE sessions SET trace_gz = X'DEADBEEF' WHERE id = 'exp_bad_gz'",
                [],
            )
            .expect("corrupt bad_gz");
        raw_conn
            .execute(
                "UPDATE sessions SET trace_gz = ?1 WHERE id = 'exp_future_enum'",
                rusqlite::params![future_gz],
            )
            .expect("corrupt future_enum");
    }

    let mut buf = Vec::new();
    let exported = db
        .export_jsonl(None, None, &mut buf)
        .expect("export_jsonl must skip unreadable rows instead of aborting");
    assert_eq!(exported, 2);

    let text = String::from_utf8(buf).expect("utf8");
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 2);
    for line in lines {
        validate_zero_pii_json(line).expect("zero PII");
        let rec: HistoryExportRecordV1 = serde_json::from_str(line).expect("parse export row");
        assert_eq!(rec.steps.len(), 4);
    }
}

#[test]
fn dropping_telemetry_manager_never_blocks_caller_thread_while_upload_stalled() {
    let db = Arc::new(HistoryDb::open_in_memory().expect("open in-memory db"));
    let unlimited = RetentionPolicy {
        enabled: true,
        max_days: None,
        max_mb: None,
    };
    db.insert_completed_session(
        &sample_new_session("drop_nonblocking_1", 1_770_000_000, 1),
        HistoryOutcome::Completed,
        1_770_000_030,
        &sample_history_steps(3, 1),
        11250,
        31520,
        3,
        &unlimited,
    )
    .expect("insert pending session");

    // Local TCP server that accepts a connection and stalls until released so the
    // background `telemetry-sync` thread is actively blocked inside `reqwest::blocking`.
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind stall server");
    let addr = listener.local_addr().expect("local_addr");
    let accepted = Arc::new(AtomicBool::new(false));
    let release = Arc::new(AtomicBool::new(false));
    let accepted_bg = Arc::clone(&accepted);
    let release_bg = Arc::clone(&release);

    let server_handle = thread::spawn(move || {
        if let Ok((stream, _)) = listener.accept() {
            accepted_bg.store(true, Ordering::Release);
            let deadline = Instant::now() + Duration::from_secs(3);
            while !release_bg.load(Ordering::Acquire) && Instant::now() < deadline {
                thread::sleep(Duration::from_millis(10));
            }
            drop(stream);
        }
    });

    let mgr = TelemetryManager::new(
        Arc::clone(&db),
        TelemetryConfig {
            opt_in: true,
            endpoint_override: Some(format!("http://{addr}/api/telemetry")),
            allow_insecure_http: true,
            connect_timeout: Duration::from_secs(2),
            request_timeout: Duration::from_secs(5),
            ..TelemetryConfig::default()
        },
    )
    .expect("create TelemetryManager");

    mgr.trigger_background_flush();

    let wait_accept = Instant::now();
    while !accepted.load(Ordering::Acquire) && wait_accept.elapsed() < Duration::from_secs(2) {
        thread::sleep(Duration::from_millis(5));
    }
    assert!(
        accepted.load(Ordering::Acquire),
        "telemetry-sync must connect to local stall server"
    );

    // Dropping TelemetryManager on the caller thread must return immediately without joining
    // any internal reqwest/Tokio runtime thread.
    let drop_start = Instant::now();
    drop(mgr);
    let drop_elapsed = drop_start.elapsed();
    assert!(
        drop_elapsed < Duration::from_millis(200),
        "dropping TelemetryManager must be non-blocking (took {drop_elapsed:?})"
    );

    release.store(true, Ordering::Release);
    let _ = server_handle.join();
}
