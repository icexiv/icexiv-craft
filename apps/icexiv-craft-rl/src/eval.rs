#![forbid(unsafe_code)]

use std::fs;
use std::path::Path;
use std::time::Instant;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::env::{MAX_EPISODE_STEPS, sample_next_state, waterway_spec};
use crate::features::{
    EXPECTED_STEPS_SCALE, compute_auto_speed_pref, encode_features, encode_features_v5,
    ff14_hq_prob, lambda_from_u, legal_action_mask,
};
use crate::metrics::{StepCostMode, SuiteMetrics};
use crate::nn::{MlpPolicyValue, ResMlp};
use crate::puct::{GumbelConfig, PuctConfig, gumbel_puct_search_v5, puct_search_v5};
use crate::rng::FastRng;
use crate::sim::{CalibratedOrbModel, CraftCondition, ExpertAction, ExpertState};
use crate::universal::{
    BENCH_CORE_EP_SEED, BENCH_CORE_SUITE_SEED, BENCH_SPLEND_EP_SEED, BENCH_STEADY_HAND_EP_SEED,
    BenchmarkTrack, UniversalTask, build_frozen_splendorous_suite_240,
    build_frozen_track3b_steady_hand_suite_100, build_frozen_universal_benchmark_suite,
    calibrate_suite_orb_model,
};

/// Build a CPU-capped Rayon thread pool (capped at 16 threads).
pub fn build_thread_pool(num_threads: usize) -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new()
        .num_threads(num_threads.clamp(1, 16))
        .thread_name(|i| format!("icexiv-craft-rl-{i}"))
        .build()
        .expect("failed to build rayon thread pool")
}

/// Measure single-core batch=1 policy+value forward latency in microseconds.
pub fn measure_pure_policy_latency_us(model: &ResMlp, iters: usize) -> f64 {
    let spec = waterway_spec(true);
    let state = ExpertState::initial(&spec);
    let features = encode_features(&state, &spec);
    let mask = legal_action_mask(&state, &spec);
    let eval = MlpPolicyValue::new(model.clone());

    let mut sink = 0.0f32;
    for _ in 0..200 {
        let (p, v) = eval.evaluate_raw(&features, &mask);
        sink += p[0] + v[0];
    }

    let t0 = Instant::now();
    for _ in 0..iters {
        let (p, v) = eval.evaluate_raw(&features, &mask);
        sink += p[0] + v[0];
    }
    let elapsed_ns = t0.elapsed().as_nanos() as f64;
    if sink == f32::NEG_INFINITY {
        eprintln!("unreachable");
    }
    (elapsed_ns / iters.max(1) as f64) / 1000.0
}

#[derive(Debug, Clone, Default)]
struct EpisodeOutcome {
    track: Option<BenchmarkTrack>,
    completed: bool,
    full_goal: bool,
    hq_prob: f32,
    utility: f32,
    bronze: bool,
    silver: bool,
    gold: bool,
    wasted_q_after_gold: usize,
    steps: usize,
    adv_steps: usize,
    infer_us: u64,
    sims_sum: u64,
    init_ssh_charges: usize,
    ssh_casts: usize,
    ssh_primed_casts: usize,
    ssh_overlap_wastes: usize,
    ssh_covered_rapid: usize,
    ssh_covered_hasty: usize,
    ssh_covered_daring: usize,
    active_u_sum: f64,
    active_u_count: usize,
    linear_objective: f32,
    u_raw_abs_err_sum: f64,
    u_raw_bias_sum: f64,
    e_steps_abs_err_sum: f64,
    e_steps_bias_sum: f64,
    cal_samples: usize,
}

#[inline]
fn is_pure_quality_waste_action(act: ExpertAction) -> bool {
    matches!(
        act,
        ExpertAction::Reflect
            | ExpertAction::BasicTouch
            | ExpertAction::StandardTouch
            | ExpertAction::AdvancedTouch
            | ExpertAction::PrudentTouch
            | ExpertAction::PreparatoryTouch
            | ExpertAction::HastyTouch
            | ExpertAction::DaringTouch
            | ExpertAction::PreciseTouch
            | ExpertAction::RefinedTouch
            | ExpertAction::ByregotsBlessing
            | ExpertAction::TrainedFinesse
            | ExpertAction::Innovation
            | ExpertAction::GreatStrides
            | ExpertAction::QuickInnovation
    )
}

#[inline]
pub(crate) fn is_dominated_ssh_overlap(state: &ExpertState) -> bool {
    state.steady_hand_left >= 2
        || (state.steady_hand_left >= 1 && state.condition != CraftCondition::Primed)
}

#[derive(Debug, Default, Clone, Copy)]
struct SshCounters {
    casts: usize,
    primed_casts: usize,
    overlap_wastes: usize,
    covered_rapid: usize,
    covered_hasty: usize,
    covered_daring: usize,
}

impl SshCounters {
    #[inline]
    fn record(&mut self, state: &ExpertState, act: ExpertAction) {
        if act == ExpertAction::StellarSteadyHand {
            self.casts += 1;
            if state.condition == CraftCondition::Primed {
                self.primed_casts += 1;
            }
            if state.steady_hand_left > 0 {
                self.overlap_wastes += 1;
            }
        } else if state.steady_hand_left > 0 {
            match act {
                ExpertAction::RapidSynthesis => self.covered_rapid += 1,
                ExpertAction::HastyTouch => self.covered_hasty += 1,
                ExpertAction::DaringTouch => self.covered_daring += 1,
                _ => {}
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_outcome(
    task: &UniversalTask,
    final_state: &ExpertState,
    truncated: bool,
    steps: usize,
    wasted_q: usize,
    infer_us: u64,
    sims_sum: u64,
    ssh: SshCounters,
    preds_u_raw: &[f32],
    preds_e_steps: &[f32],
    step_deltas: &[i32],
    active_u_sum: f64,
    active_u_count: usize,
    eval_lambda: f32,
) -> EpisodeOutcome {
    let completed = final_state.is_completed(&task.spec) && !truncated;
    let utility = if completed {
        task.terminal_utility(final_state)
    } else {
        0.0
    };
    let full_goal = completed && task.reached_full_goal(final_state);
    let hq_prob = if completed {
        ff14_hq_prob(final_state.quality, task.spec.max_quality)
    } else {
        0.0
    };
    let bronze = completed && final_state.quality >= task.quality_tiers[0];
    let silver = completed && final_state.quality >= task.quality_tiers[1];
    let gold = completed && final_state.quality >= task.quality_tiers[2];

    let ep_len = step_deltas.len();
    let mut rem_adv = 0i32;
    let mut u_ae = 0.0f64;
    let mut u_b = 0.0f64;
    let mut s_ae = 0.0f64;
    let mut s_b = 0.0f64;
    for t in (0..ep_len).rev() {
        rem_adv += step_deltas[t];
        let du = f64::from(preds_u_raw[t]) - f64::from(utility);
        u_ae += du.abs();
        u_b += du;
        let true_rem_clamped = (rem_adv as f32).min(EXPECTED_STEPS_SCALE);
        let ds = f64::from(preds_e_steps[t]) - f64::from(true_rem_clamped);
        s_ae += ds.abs();
        s_b += ds;
    }
    let adv_steps = rem_adv.max(0) as usize;
    let linear_objective = utility - eval_lambda * (adv_steps as f32);

    EpisodeOutcome {
        track: Some(task.track),
        completed,
        full_goal,
        hq_prob,
        utility,
        bronze,
        silver,
        gold,
        wasted_q_after_gold: wasted_q,
        steps,
        adv_steps,
        infer_us,
        sims_sum,
        init_ssh_charges: usize::from(task.spec.stellar_steady_hand_charges),
        ssh_casts: ssh.casts,
        ssh_primed_casts: ssh.primed_casts,
        ssh_overlap_wastes: ssh.overlap_wastes,
        ssh_covered_rapid: ssh.covered_rapid,
        ssh_covered_hasty: ssh.covered_hasty,
        ssh_covered_daring: ssh.covered_daring,
        active_u_sum,
        active_u_count,
        linear_objective,
        u_raw_abs_err_sum: u_ae,
        u_raw_bias_sum: u_b,
        e_steps_abs_err_sum: s_ae,
        e_steps_bias_sum: s_b,
        cal_samples: ep_len,
    }
}

fn aggregate_outcomes(outcomes: &[EpisodeOutcome]) -> SuiteMetrics {
    if outcomes.is_empty() {
        return SuiteMetrics::default();
    }
    let n = outcomes.len() as f32;
    let mut comp = 0usize;
    let mut full = 0usize;
    let mut bronze = 0usize;
    let mut silver = 0usize;
    let mut gold = 0usize;
    let mut wasted_q_sum = 0usize;
    let mut wasted_q_eps = 0usize;
    let mut hq_sum = 0.0f64;
    let mut util_sum = 0.0f64;
    let mut steps_sum = 0usize;
    let mut adv_steps_sum = 0usize;
    let mut us_sum = 0u64;
    let mut sims_sum = 0u64;

    let mut init_charges_sum = 0usize;
    let mut ssh_casts_sum = 0usize;
    let mut ssh_primed_sum = 0usize;
    let mut ssh_overlap_sum = 0usize;
    let mut ssh_overlap_eps = 0usize;
    let mut ssh_rapid_sum = 0usize;
    let mut ssh_hasty_sum = 0usize;
    let mut ssh_daring_sum = 0usize;

    let mut active_u_sum = 0.0f64;
    let mut active_u_cnt = 0usize;
    let mut lin_obj_sum = 0.0f64;
    let mut u_ae_sum = 0.0f64;
    let mut u_b_sum = 0.0f64;
    let mut s_ae_sum = 0.0f64;
    let mut s_b_sum = 0.0f64;
    let mut cal_n = 0usize;

    for o in outcomes {
        if o.completed {
            comp += 1;
        }
        if o.full_goal {
            full += 1;
        }
        if o.bronze {
            bronze += 1;
        }
        if o.silver {
            silver += 1;
        }
        if o.gold {
            gold += 1;
        }
        wasted_q_sum += o.wasted_q_after_gold;
        if o.wasted_q_after_gold > 0 {
            wasted_q_eps += 1;
        }
        hq_sum += f64::from(o.hq_prob);
        util_sum += f64::from(o.utility);
        steps_sum += o.steps;
        adv_steps_sum += o.adv_steps;
        us_sum += o.infer_us;
        sims_sum += o.sims_sum;

        init_charges_sum += o.init_ssh_charges;
        ssh_casts_sum += o.ssh_casts;
        ssh_primed_sum += o.ssh_primed_casts;
        ssh_overlap_sum += o.ssh_overlap_wastes;
        if o.ssh_overlap_wastes > 0 {
            ssh_overlap_eps += 1;
        }
        ssh_rapid_sum += o.ssh_covered_rapid;
        ssh_hasty_sum += o.ssh_covered_hasty;
        ssh_daring_sum += o.ssh_covered_daring;

        active_u_sum += o.active_u_sum;
        active_u_cnt += o.active_u_count;
        lin_obj_sum += f64::from(o.linear_objective);
        u_ae_sum += o.u_raw_abs_err_sum;
        u_b_sum += o.u_raw_bias_sum;
        s_ae_sum += o.e_steps_abs_err_sum;
        s_b_sum += o.e_steps_bias_sum;
        cal_n += o.cal_samples;
    }

    let cal_denom = cal_n.max(1) as f64;
    SuiteMetrics {
        episodes: outcomes.len(),
        completion_rate: comp as f32 / n,
        full_goal_rate: full as f32 / n,
        mean_hq_prob: (hq_sum / outcomes.len() as f64) as f32,
        mean_utility: (util_sum / outcomes.len() as f64) as f32,
        bronze_rate: bronze as f32 / n,
        silver_rate: silver as f32 / n,
        gold_rate: gold as f32 / n,
        mean_wasted_q_after_gold: wasted_q_sum as f32 / n,
        wasted_q_episode_rate: wasted_q_eps as f32 / n,
        mean_steps: steps_sum as f32 / n,
        mean_step_us: us_sum as f64 / steps_sum.max(1) as f64,
        mean_ssh_casts: ssh_casts_sum as f32 / n,
        ssh_charge_usage_rate: if init_charges_sum > 0 {
            ssh_casts_sum as f32 / init_charges_sum as f32
        } else {
            0.0
        },
        mean_ssh_primed_casts: ssh_primed_sum as f32 / n,
        mean_ssh_covered_rapid: ssh_rapid_sum as f32 / n,
        mean_ssh_covered_hasty: ssh_hasty_sum as f32 / n,
        mean_ssh_covered_daring: ssh_daring_sum as f32 / n,
        mean_ssh_covered_risky: (ssh_rapid_sum + ssh_hasty_sum + ssh_daring_sum) as f32 / n,
        ssh_overlap_waste_rate: if ssh_casts_sum > 0 {
            ssh_overlap_sum as f32 / ssh_casts_sum as f32
        } else {
            0.0
        },
        ssh_overlap_episode_rate: ssh_overlap_eps as f32 / n,
        mean_adv_steps: adv_steps_sum as f32 / n,
        mean_active_u: (active_u_sum / active_u_cnt.max(1) as f64) as f32,
        mean_linear_objective: (lin_obj_sum / outcomes.len() as f64) as f32,
        u_raw_mae: (u_ae_sum / cal_denom) as f32,
        u_raw_bias: (u_b_sum / cal_denom) as f32,
        e_steps_mae: (s_ae_sum / cal_denom) as f32,
        e_steps_bias: (s_b_sum / cal_denom) as f32,
        mean_sims: (sims_sum as f64 / steps_sum.max(1) as f64) as f32,
    }
}

fn aggregate_six_track(
    outcomes: &[EpisodeOutcome],
) -> (
    SuiteMetrics,
    Vec<(BenchmarkTrack, SuiteMetrics)>,
    [SuiteMetrics; 6],
) {
    let overall = aggregate_outcomes(outcomes);
    let mut by_subtrack = Vec::new();
    for track in BenchmarkTrack::ALL {
        let sub: Vec<EpisodeOutcome> = outcomes
            .iter()
            .filter(|o| o.track == Some(track))
            .cloned()
            .collect();
        if !sub.is_empty() {
            by_subtrack.push((track, aggregate_outcomes(&sub)));
        }
    }
    let mut by_major = [
        SuiteMetrics::default(),
        SuiteMetrics::default(),
        SuiteMetrics::default(),
        SuiteMetrics::default(),
        SuiteMetrics::default(),
        SuiteMetrics::default(),
    ];
    for major_idx in 1..=6u8 {
        let sub: Vec<EpisodeOutcome> = outcomes
            .iter()
            .filter(|o| o.track.map(|t| t.major_track()) == Some(major_idx))
            .cloned()
            .collect();
        by_major[(major_idx - 1) as usize] = aggregate_outcomes(&sub);
    }
    (overall, by_subtrack, by_major)
}

/// Evaluate `ResMlp` (`EXPV v5`) Pure RL (argmax) on any `UniversalTask` slice under `StepCostMode`.
pub fn evaluate_pure(
    model: &ResMlp,
    tasks: &[UniversalTask],
    mode: StepCostMode,
    seed_base: u64,
) -> (
    SuiteMetrics,
    Vec<(BenchmarkTrack, SuiteMetrics)>,
    [SuiteMetrics; 6],
) {
    let eval = MlpPolicyValue::new(model.clone());
    let outcomes: Vec<EpisodeOutcome> = tasks
        .par_iter()
        .enumerate()
        .map(|(idx, task)| {
            let mut rng = FastRng::new(
                seed_base.wrapping_add((idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
            );
            let mut state = ExpertState::initial(&task.spec);
            let mut steps = 0usize;
            let mut wasted_q = 0usize;
            let mut ssh = SshCounters::default();
            let goal_q = task.quality_goal();
            let t0 = Instant::now();

            let mut preds_u = Vec::with_capacity(56);
            let mut preds_s = Vec::with_capacity(56);
            let mut deltas = Vec::with_capacity(56);
            let mut active_u_sum = 0.0f64;
            let mut active_u_cnt = 0usize;

            while !state.is_terminal(&task.spec) && steps < MAX_EPISODE_STEPS {
                let (act, vals, active_u) = match mode {
                    StepCostMode::Fixed(u) => {
                        let Some((a, v)) = eval.select_argmax_v5(
                            &state,
                            &task.spec,
                            task.quality_tiers,
                            task.utility_weights,
                            u,
                        ) else {
                            break;
                        };
                        (a, v, u.clamp(0.0, 1.0))
                    }
                    StepCostMode::Auto => {
                        let Some((a0, v0)) = eval.select_argmax_v5(
                            &state,
                            &task.spec,
                            task.quality_tiers,
                            task.utility_weights,
                            0.0,
                        ) else {
                            break;
                        };
                        let u_eff = compute_auto_speed_pref(v0[0]);
                        if u_eff <= 1e-4 {
                            (a0, v0, u_eff)
                        } else {
                            let Some((au, vu)) = eval.select_argmax_v5(
                                &state,
                                &task.spec,
                                task.quality_tiers,
                                task.utility_weights,
                                u_eff,
                            ) else {
                                break;
                            };
                            (au, vu, u_eff)
                        }
                    }
                };

                active_u_sum += f64::from(active_u);
                active_u_cnt += 1;
                preds_u.push(vals[0].clamp(0.0, 1.0));
                preds_s.push(vals[3].clamp(0.0, 1.0) * EXPECTED_STEPS_SCALE);
                deltas.push(if act.advances_step() { 1 } else { 0 });

                if state.quality >= goal_q && is_pure_quality_waste_action(act) {
                    wasted_q += 1;
                }
                ssh.record(&state, act);
                let Some(next) = sample_next_state(&state, &task.spec, act, &mut rng) else {
                    break;
                };
                state = next;
                steps += 1;
            }
            let truncated = !state.is_terminal(&task.spec) && steps >= MAX_EPISODE_STEPS;
            let eval_lambda = match mode {
                StepCostMode::Fixed(u) => lambda_from_u(u),
                StepCostMode::Auto => {
                    lambda_from_u((active_u_sum / active_u_cnt.max(1) as f64) as f32)
                }
            };
            build_outcome(
                task,
                &state,
                truncated,
                steps,
                wasted_q,
                t0.elapsed().as_micros() as u64,
                0,
                ssh,
                &preds_u,
                &preds_s,
                &deltas,
                active_u_sum,
                active_u_cnt,
                eval_lambda,
            )
        })
        .collect();
    aggregate_six_track(&outcomes)
}

/// Evaluate `ResMlp` (`EXPV v5`) + Chance-Node PUCT on `env_tasks` (true environment physics),
/// while PUCT and feature encoding use `search_tasks`.
pub fn evaluate_puct_dual_spec(
    model: &ResMlp,
    env_tasks: &[UniversalTask],
    search_tasks: &[UniversalTask],
    mode: StepCostMode,
    cfg: &PuctConfig,
    seed_base: u64,
) -> (
    SuiteMetrics,
    Vec<(BenchmarkTrack, SuiteMetrics)>,
    [SuiteMetrics; 6],
) {
    assert_eq!(env_tasks.len(), search_tasks.len());
    let eval = MlpPolicyValue::new(model.clone());
    let outcomes: Vec<EpisodeOutcome> = env_tasks
        .par_iter()
        .zip(search_tasks.par_iter())
        .enumerate()
        .map(|(idx, (env_task, search_task))| {
            let ep_seed = seed_base.wrapping_add((idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let mut rng = FastRng::new(ep_seed);
            let mut state = ExpertState::initial(&env_task.spec);
            let mut steps = 0usize;
            let mut wasted_q = 0usize;
            let mut ssh = SshCounters::default();
            let goal_q = env_task.quality_goal();
            let mut infer_us = 0u64;
            let mut sims_sum = 0u64;

            let mut preds_u = Vec::with_capacity(56);
            let mut preds_s = Vec::with_capacity(56);
            let mut deltas = Vec::with_capacity(56);
            let mut active_u_sum = 0.0f64;
            let mut active_u_cnt = 0usize;

            while !state.is_terminal(&env_task.spec) && steps < MAX_EPISODE_STEPS {
                let mut search_state = state;
                if !search_task.spec.conditions.tracks_sturdy_streak() {
                    search_state.sturdy_streak = 0;
                }
                let active_u = match mode {
                    StepCostMode::Fixed(u) => u.clamp(0.0, 1.0),
                    StepCostMode::Auto => {
                        let f0 = encode_features_v5(
                            &search_state,
                            &search_task.spec,
                            search_task.quality_tiers,
                            search_task.utility_weights,
                            0.0,
                        );
                        let (_, v0) = eval.model.forward_infer(&f0);
                        compute_auto_speed_pref(v0[0])
                    }
                };
                let search_seed =
                    ep_seed.wrapping_add((steps as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
                let Some(res) = puct_search_v5(
                    &search_state,
                    &search_task.spec,
                    search_task.quality_tiers,
                    search_task.utility_weights,
                    active_u,
                    &eval,
                    cfg,
                    search_seed,
                ) else {
                    break;
                };
                infer_us += res.elapsed_us;
                sims_sum += u64::from(res.simulations);
                active_u_sum += f64::from(active_u);
                active_u_cnt += 1;
                preds_u.push(res.root_nn_u_raw);
                preds_s.push(res.root_nn_steps);
                deltas.push(if res.best_action.advances_step() {
                    1
                } else {
                    0
                });

                if state.quality >= goal_q && is_pure_quality_waste_action(res.best_action) {
                    wasted_q += 1;
                }
                ssh.record(&state, res.best_action);
                let Some(next) =
                    sample_next_state(&state, &env_task.spec, res.best_action, &mut rng)
                else {
                    break;
                };
                state = next;
                steps += 1;
            }
            let truncated = !state.is_terminal(&env_task.spec) && steps >= MAX_EPISODE_STEPS;
            let eval_lambda = match mode {
                StepCostMode::Fixed(u) => lambda_from_u(u),
                StepCostMode::Auto => {
                    lambda_from_u((active_u_sum / active_u_cnt.max(1) as f64) as f32)
                }
            };
            build_outcome(
                env_task,
                &state,
                truncated,
                steps,
                wasted_q,
                infer_us,
                sims_sum,
                ssh,
                &preds_u,
                &preds_s,
                &deltas,
                active_u_sum,
                active_u_cnt,
                eval_lambda,
            )
        })
        .collect();
    aggregate_six_track(&outcomes)
}

/// Evaluate `ResMlp` (`EXPV v5`) + Chance-Node PUCT on a `UniversalTask` slice.
pub fn evaluate_puct(
    model: &ResMlp,
    tasks: &[UniversalTask],
    mode: StepCostMode,
    cfg: &PuctConfig,
    seed_base: u64,
) -> (
    SuiteMetrics,
    Vec<(BenchmarkTrack, SuiteMetrics)>,
    [SuiteMetrics; 6],
) {
    evaluate_puct_dual_spec(model, tasks, tasks, mode, cfg, seed_base)
}

/// Evaluate `ResMlp` (`EXPV v5`) + Gumbel Sequential Halving (`SH-Det`) on `env_tasks`,
/// while search and feature encoding use `search_tasks`.
pub fn evaluate_gumbel_dual_spec(
    model: &ResMlp,
    env_tasks: &[UniversalTask],
    search_tasks: &[UniversalTask],
    mode: StepCostMode,
    cfg: &GumbelConfig,
    seed_base: u64,
) -> (
    SuiteMetrics,
    Vec<(BenchmarkTrack, SuiteMetrics)>,
    [SuiteMetrics; 6],
) {
    assert_eq!(env_tasks.len(), search_tasks.len());
    let eval = MlpPolicyValue::new(model.clone());
    let outcomes: Vec<EpisodeOutcome> = env_tasks
        .par_iter()
        .zip(search_tasks.par_iter())
        .enumerate()
        .map(|(idx, (env_task, search_task))| {
            let ep_seed = seed_base.wrapping_add((idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let mut rng = FastRng::new(ep_seed);
            let mut state = ExpertState::initial(&env_task.spec);
            let mut steps = 0usize;
            let mut wasted_q = 0usize;
            let mut ssh = SshCounters::default();
            let goal_q = env_task.quality_goal();
            let mut infer_us = 0u64;
            let mut sims_sum = 0u64;

            let mut preds_u = Vec::with_capacity(56);
            let mut preds_s = Vec::with_capacity(56);
            let mut deltas = Vec::with_capacity(56);
            let mut active_u_sum = 0.0f64;
            let mut active_u_cnt = 0usize;

            while !state.is_terminal(&env_task.spec) && steps < MAX_EPISODE_STEPS {
                let mut search_state = state;
                if !search_task.spec.conditions.tracks_sturdy_streak() {
                    search_state.sturdy_streak = 0;
                }
                let active_u = match mode {
                    StepCostMode::Fixed(u) => u.clamp(0.0, 1.0),
                    StepCostMode::Auto => {
                        let f0 = encode_features_v5(
                            &search_state,
                            &search_task.spec,
                            search_task.quality_tiers,
                            search_task.utility_weights,
                            0.0,
                        );
                        let (_, v0) = eval.model.forward_infer(&f0);
                        compute_auto_speed_pref(v0[0])
                    }
                };
                let search_seed =
                    ep_seed.wrapping_add((steps as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
                let Some(gres) = gumbel_puct_search_v5(
                    &search_state,
                    &search_task.spec,
                    search_task.quality_tiers,
                    search_task.utility_weights,
                    active_u,
                    &eval,
                    cfg,
                    search_seed,
                ) else {
                    break;
                };
                let res = gres.puct;
                infer_us += res.elapsed_us;
                sims_sum += u64::from(res.simulations);
                active_u_sum += f64::from(active_u);
                active_u_cnt += 1;
                preds_u.push(res.root_nn_u_raw);
                preds_s.push(res.root_nn_steps);
                deltas.push(if res.best_action.advances_step() {
                    1
                } else {
                    0
                });

                if state.quality >= goal_q && is_pure_quality_waste_action(res.best_action) {
                    wasted_q += 1;
                }
                ssh.record(&state, res.best_action);
                let Some(next) =
                    sample_next_state(&state, &env_task.spec, res.best_action, &mut rng)
                else {
                    break;
                };
                state = next;
                steps += 1;
            }
            let truncated = !state.is_terminal(&env_task.spec) && steps >= MAX_EPISODE_STEPS;
            let eval_lambda = match mode {
                StepCostMode::Fixed(u) => lambda_from_u(u),
                StepCostMode::Auto => {
                    lambda_from_u((active_u_sum / active_u_cnt.max(1) as f64) as f32)
                }
            };
            build_outcome(
                env_task,
                &state,
                truncated,
                steps,
                wasted_q,
                infer_us,
                sims_sum,
                ssh,
                &preds_u,
                &preds_s,
                &deltas,
                active_u_sum,
                active_u_cnt,
                eval_lambda,
            )
        })
        .collect();
    aggregate_six_track(&outcomes)
}

/// Evaluate `ResMlp` (`EXPV v5`) + Gumbel Sequential Halving (`SH-Det`) on a `UniversalTask` slice.
pub fn evaluate_gumbel(
    model: &ResMlp,
    tasks: &[UniversalTask],
    mode: StepCostMode,
    cfg: &GumbelConfig,
    seed_base: u64,
) -> (
    SuiteMetrics,
    Vec<(BenchmarkTrack, SuiteMetrics)>,
    [SuiteMetrics; 6],
) {
    evaluate_gumbel_dual_spec(model, tasks, tasks, mode, cfg, seed_base)
}

/// Build the canonical 840-episode 6-track frozen universal benchmark suite (500 + 240 + 100).
pub fn build_full_840_suite() -> Vec<UniversalTask> {
    let mut tasks = build_frozen_universal_benchmark_suite(BENCH_CORE_SUITE_SEED);
    tasks.extend(build_frozen_splendorous_suite_240());
    tasks.extend(build_frozen_track3b_steady_hand_suite_100());
    assert_eq!(tasks.len(), 840);
    tasks
}

/// Single evaluation row emitted by `run_dual_env_eval`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalRow {
    pub env_name: String,
    pub model_label: String,
    pub mode_label: String,
    pub overall: SuiteMetrics,
    pub major_u: [f32; 6],
    pub t1b_u: f32,
    pub t1b_full: f32,
    pub sub_2a_full: f32,
    pub sub_2b764_full: f32,
    pub sub_2b664_full: f32,
    pub sub_2c_full: f32,
    pub sub_2d_spec_full: f32,
    pub sub_2d_nonspec_full: f32,
    pub sub_2d664_full: f32,
}

fn find_sub(sub: &[(BenchmarkTrack, SuiteMetrics)], track: BenchmarkTrack) -> SuiteMetrics {
    sub.iter()
        .find(|(t, _)| *t == track)
        .map(|(_, m)| m.clone())
        .unwrap_or_default()
}

fn build_eval_row(
    env_name: &str,
    model_label: &str,
    mode_label: &str,
    overall: SuiteMetrics,
    sub: &[(BenchmarkTrack, SuiteMetrics)],
    major: &[SuiteMetrics; 6],
) -> EvalRow {
    let t1b = find_sub(sub, BenchmarkTrack::Track1bStandardTight);
    EvalRow {
        env_name: env_name.to_string(),
        model_label: model_label.to_string(),
        mode_label: mode_label.to_string(),
        overall,
        major_u: [
            major[0].mean_utility,
            major[1].mean_utility,
            major[4].mean_utility,
            major[2].mean_utility,
            major[5].mean_utility,
            major[3].mean_utility,
        ],
        t1b_u: t1b.mean_utility,
        t1b_full: t1b.full_goal_rate,
        sub_2a_full: find_sub(sub, BenchmarkTrack::Track2aWaterway1523Spec).full_goal_rate,
        sub_2b764_full: find_sub(sub, BenchmarkTrack::Track2bWaterway1523NonSpec764).full_goal_rate,
        sub_2b664_full: find_sub(sub, BenchmarkTrack::Track2bWaterway1523NonSpec664).full_goal_rate,
        sub_2c_full: find_sub(sub, BenchmarkTrack::Track2cRealExdExperts).full_goal_rate,
        sub_2d_spec_full: find_sub(sub, BenchmarkTrack::Track2dWaterway1523SplendSpec)
            .full_goal_rate,
        sub_2d_nonspec_full: find_sub(sub, BenchmarkTrack::Track2dWaterway1523SplendNonSpec764)
            .full_goal_rate,
        sub_2d664_full: find_sub(sub, BenchmarkTrack::Track2dWaterway1523SplendNonSpec664)
            .full_goal_rate,
    }
}

/// Evaluate a 840-episode suite using the canonical 3-block episode seeds
/// (`BENCH_CORE_EP_SEED` on 0..500, `BENCH_SPLEND_EP_SEED` on 500..740,
/// `BENCH_STEADY_HAND_EP_SEED` on 740..840).
fn eval_canonical_840<F>(
    suite: &[UniversalTask],
    mut run_block: F,
) -> (
    SuiteMetrics,
    Vec<(BenchmarkTrack, SuiteMetrics)>,
    [SuiteMetrics; 6],
)
where
    F: FnMut(
        &[UniversalTask],
        u64,
    ) -> (
        SuiteMetrics,
        Vec<(BenchmarkTrack, SuiteMetrics)>,
        [SuiteMetrics; 6],
    ),
{
    assert_eq!(suite.len(), 840);
    let (ov500, sub500, maj500) = run_block(&suite[..500], BENCH_CORE_EP_SEED);
    let (ov240, sub240, maj240) = run_block(&suite[500..740], BENCH_SPLEND_EP_SEED);
    let (ov100, sub100, maj100) = run_block(&suite[740..840], BENCH_STEADY_HAND_EP_SEED);

    let w500 = 500.0f32 / 840.0;
    let w240 = 240.0f32 / 840.0;
    let w100 = 100.0f32 / 840.0;
    let mut ov = ov500.clone();
    ov.episodes = 840;
    ov.completion_rate =
        w500 * ov500.completion_rate + w240 * ov240.completion_rate + w100 * ov100.completion_rate;
    ov.full_goal_rate =
        w500 * ov500.full_goal_rate + w240 * ov240.full_goal_rate + w100 * ov100.full_goal_rate;
    ov.mean_hq_prob =
        w500 * ov500.mean_hq_prob + w240 * ov240.mean_hq_prob + w100 * ov100.mean_hq_prob;
    ov.mean_utility =
        w500 * ov500.mean_utility + w240 * ov240.mean_utility + w100 * ov100.mean_utility;
    ov.mean_steps = w500 * ov500.mean_steps + w240 * ov240.mean_steps + w100 * ov100.mean_steps;
    ov.mean_adv_steps =
        w500 * ov500.mean_adv_steps + w240 * ov240.mean_adv_steps + w100 * ov100.mean_adv_steps;
    ov.u_raw_mae = w500 * ov500.u_raw_mae + w240 * ov240.u_raw_mae + w100 * ov100.u_raw_mae;
    ov.u_raw_bias = w500 * ov500.u_raw_bias + w240 * ov240.u_raw_bias + w100 * ov100.u_raw_bias;
    ov.e_steps_mae = w500 * ov500.e_steps_mae + w240 * ov240.e_steps_mae + w100 * ov100.e_steps_mae;
    ov.e_steps_bias =
        w500 * ov500.e_steps_bias + w240 * ov240.e_steps_bias + w100 * ov100.e_steps_bias;
    ov.mean_sims = w500 * ov500.mean_sims + w240 * ov240.mean_sims + w100 * ov100.mean_sims;

    let mut sub = sub500;
    sub.extend(sub240);
    sub.extend(sub100);

    let mut maj = maj500;
    maj[4] = maj240[4].clone();
    maj[5] = maj100[5].clone();
    (ov, sub, maj)
}

/// Run dual-environment 840-episode evaluation across Pure RL, `SH-Det`, and `PUCT`.
/// Evaluates `weights_path`, and optionally compares against `baseline_path` if supplied.
pub fn run_dual_env_eval(
    weights_path: &Path,
    baseline_path: Option<&Path>,
    budget_ms: u64,
    num_threads: usize,
    out_json: Option<&Path>,
    out_md: Option<&Path>,
) -> Result<Vec<EvalRow>, String> {
    let primary = ResMlp::load_from_file(weights_path)?;
    let primary_lat = measure_pure_policy_latency_us(&primary, 3000);
    let primary_label = format!(
        "{} (H={}/{}B)",
        weights_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("model"),
        primary.hidden_dim,
        primary.blocks.len()
    );

    let baseline = match baseline_path {
        Some(p) => {
            let m = ResMlp::load_from_file(p)?;
            let lat = measure_pure_policy_latency_us(&m, 3000);
            let lbl = format!(
                "{} (H={}/{}B)",
                p.file_stem().and_then(|s| s.to_str()).unwrap_or("baseline"),
                m.hidden_dim,
                m.blocks.len()
            );
            Some((lbl, p.to_path_buf(), m, lat))
        }
        None => None,
    };

    let orig_suite = build_full_840_suite();
    let cal = CalibratedOrbModel::cn_live_755();
    let cal_suite = calibrate_suite_orb_model(&orig_suite, &cal);

    let pool = build_thread_pool(num_threads);
    let mut rows = Vec::new();

    let envs: [(&str, &[UniversalTask]); 2] = [
        ("CN-7.55-Calibrated-840", &cal_suite),
        ("Original-Frozen-840", &orig_suite),
    ];

    let mut models: Vec<(&str, &ResMlp)> = Vec::new();
    if let Some((ref bl_label, _, ref bl_model, _)) = baseline {
        models.push((bl_label.as_str(), bl_model));
    }
    models.push((primary_label.as_str(), &primary));

    println!(
        "=== Dual-Environment 840-Episode Evaluation (budget={}ms, threads={}) ===",
        budget_ms, num_threads
    );
    if let Some((ref bl_label, _, _, bl_lat)) = baseline {
        println!("  baseline: {bl_label} | pure latency: {bl_lat:.2} us");
    }
    println!("  model:    {primary_label} | pure latency: {primary_lat:.2} us");

    pool.install(|| {
        for (env_name, suite) in envs {
            println!("\n--- Environment: {env_name} ---");
            for &(mlabel, m) in &models {
                for &(mode, mstr) in &[
                    (StepCostMode::Fixed(0.0), "Pure RL [u=0.00]"),
                    (StepCostMode::Fixed(0.5), "Pure RL [u=0.50]"),
                    (StepCostMode::Fixed(0.78), "Pure RL [u=0.78]"),
                    (StepCostMode::Fixed(1.0), "Pure RL [u=1.00]"),
                    (StepCostMode::Auto, "Pure RL [Auto]"),
                ] {
                    let (ov, sub, maj) =
                        eval_canonical_840(suite, |blk, s| evaluate_pure(m, blk, mode, s));
                    let row = build_eval_row(env_name, mlabel, mstr, ov, &sub, &maj);
                    print_eval_row(&row);
                    rows.push(row);
                }
            }

            if budget_ms == 0 {
                continue;
            }

            let sh_cfg = GumbelConfig::v5_infer_with_budget_ms(budget_ms, 8, 0.10);
            let puct_cfg = PuctConfig::v5_with_budget_ms(budget_ms);

            for &(mode, ulabel) in &[
                (StepCostMode::Fixed(0.0), "u=0.00"),
                (StepCostMode::Fixed(0.5), "u=0.50"),
                (StepCostMode::Auto, "Auto"),
            ] {
                for &(mlabel, m) in &models {
                    let sh_label = format!("SH-Det {budget_ms}ms [{ulabel}]");
                    let (ov, sub, maj) = eval_canonical_840(suite, |blk, s| {
                        evaluate_gumbel(m, blk, mode, &sh_cfg, s)
                    });
                    let row = build_eval_row(env_name, mlabel, &sh_label, ov, &sub, &maj);
                    print_eval_row(&row);
                    rows.push(row);

                    let puct_label = format!("PUCT {budget_ms}ms [{ulabel}]");
                    let (ov, sub, maj) = eval_canonical_840(suite, |blk, s| {
                        evaluate_puct(m, blk, mode, &puct_cfg, s)
                    });
                    let row = build_eval_row(env_name, mlabel, &puct_label, ov, &sub, &maj);
                    print_eval_row(&row);
                    rows.push(row);
                }
            }
        }
    });

    if let Some(jp) = out_json {
        if let Some(p) = jp.parent() {
            let _ = fs::create_dir_all(p);
        }
        let body = serde_json::to_string_pretty(&rows).map_err(|e| format!("{e}"))?;
        fs::write(jp, body).map_err(|e| format!("write {}: {e}", jp.display()))?;
    }

    if let Some(mp) = out_md {
        if let Some(p) = mp.parent() {
            let _ = fs::create_dir_all(p);
        }
        let mut md = String::new();
        md.push_str("# 双环境 840 局基准评测报告\n\n");
        if let Some((ref bl_label, ref bl_path, ref bl_model, bl_lat)) = baseline {
            md.push_str(&format!(
                "- **对比基线**：`{}` (`{}`, `{} params`, 单核纯推理 `{:.2} μs`)\n",
                bl_path.display(),
                bl_label,
                bl_model.num_params(),
                bl_lat,
            ));
        }
        md.push_str(&format!(
            "- **评测模型**：`{}` (`{}`, `{} params`, 单核纯推理 `{:.2} μs`)\n\
             - **评测参数**：同二进制、同随机种子、`budget = {}ms`、`threads = {}`\n\n",
            weights_path.display(),
            primary_label,
            primary.num_params(),
            primary_lat,
            budget_ms,
            num_threads
        ));

        for env_name in ["CN-7.55-Calibrated-840", "Original-Frozen-840"] {
            md.push_str(&format!("## {env_name}\n\n"));
            md.push_str("| 模型 | 模式 | T1 U | T2 U | T2d U | T3 U | T3b U | T4 U | `P_comp` | `P_full` | **`U_raw`** | `adv_st` | `2b-664` | `2d-664` | `U_MAE / Bias` | `S_MAE` | `sims` |\n");
            md.push_str("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |\n");
            for r in rows.iter().filter(|r| r.env_name == env_name) {
                md.push_str(&format!(
                    "| {} | {} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {:.1}% | {:.1}% | **{:.4}** | {:.2} | {:.1}% | {:.1}% | {:.4} / {:+.4} | {:.2} | {:.0} |\n",
                    r.model_label,
                    r.mode_label,
                    r.major_u[0],
                    r.major_u[1],
                    r.major_u[2],
                    r.major_u[3],
                    r.major_u[4],
                    r.major_u[5],
                    r.overall.completion_rate * 100.0,
                    r.overall.full_goal_rate * 100.0,
                    r.overall.mean_utility,
                    r.overall.mean_adv_steps,
                    r.sub_2b664_full * 100.0,
                    r.sub_2d664_full * 100.0,
                    r.overall.u_raw_mae,
                    r.overall.u_raw_bias,
                    r.overall.e_steps_mae,
                    r.overall.mean_sims,
                ));
            }
            md.push('\n');
        }
        fs::write(mp, md).map_err(|e| format!("write {}: {e}", mp.display()))?;
    }

    Ok(rows)
}

fn print_eval_row(r: &EvalRow) {
    println!(
        "{:<24} {:<24} | U={:.4} (P_comp={:.1}% P_full={:.1}%) | T1={:.4} T2={:.4} T2d={:.4} T3={:.4} T3b={:.4} T4={:.4} | 2b664={:.1}% 2d664={:.1}% | st={:.2} | uMAE={:.4}({:+.4}) sMAE={:.2} | sims={:.0}",
        r.model_label,
        r.mode_label,
        r.overall.mean_utility,
        r.overall.completion_rate * 100.0,
        r.overall.full_goal_rate * 100.0,
        r.major_u[0],
        r.major_u[1],
        r.major_u[2],
        r.major_u[3],
        r.major_u[4],
        r.major_u[5],
        r.sub_2b664_full * 100.0,
        r.sub_2d664_full * 100.0,
        r.overall.mean_adv_steps,
        r.overall.u_raw_mae,
        r.overall.u_raw_bias,
        r.overall.e_steps_mae,
        r.overall.mean_sims,
    );
}
