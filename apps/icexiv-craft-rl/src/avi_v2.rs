#![forbid(unsafe_code)]

//! Single-stage pure-CPU `1-ply` exact Bellman + `TD(λ)` Approximate Value Iteration (AVI)
//! trainer for `v2-afterstate` NNUE (`367 → 256 → 32 → 32 → 2`).
//!
//! ## Key Properties
//! - Strictly reuses `curriculum_v1` zero-leakage blacklist (71 recipe IDs / 63 4-tuples,
//!   0 overlap with benchmark holdout and `val_ood_v1`).
//! - Contested 60% task selection (draws 2 tasks, picks larger `v * (1 - v)`).
//! - RandomStarts 30% (starts from reachable mid/endgame states).
//! - 35% numeric & Dirichlet orb perturbation (preserves canonical `(rlvl, P, Q, D)` 4-tuple).
//! - Exact 1-ply Afterstate Bellman backup `B_t` (0 orb sampling variance) + reverse
//!   `TD(λ: 0.95 → 0.70)` with off-policy non-greedy truncation and `MaxSteps` negative penalty.
//! - Loss: `BCE(V_craft) + 0.05 * MSE(Seconds / 75.0)` optimized via pure-Rust Adam with
//!   exponential learning-rate decay.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use craft_rl::features_v2::condition_index_v2;
use craft_rl::{
    AfterstateActivation, AfterstateBranch, AfterstateFeatureVersion, AfterstateNnue,
    AfterstateNnueGrads, AfterstateStaticContext, AfterstateV2, BROKEN_TERMINAL_PENALTY_SECONDS,
    NNUE_COND_DUEL_DIM, NNUE_H1_DIM, NNUE_H2_DIM_V21, NNUE_H3_DIM, NNUE_OUT_DIM, SparseFeature,
    afterstate_feature_blocks, apply_zero_step_free_action, encode_afterstate_dynamic_versioned,
    eval_action_1ply_with_max_steps, eval_state_1ply_best_with_max_steps,
    expand_action_afterstates_into, filter_legal_actions_into, is_zero_step_free_action,
    speed_pref_to_lambda,
};
use craft_sim::{
    CraftCondition, EXPERT_ACTION_COUNT, ExpertAction, ExpertSim, ExpertState,
    unified_terminal_reward,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::curriculum_v1::{
    CurriculumBoostConfig, CurriculumTaskV1, is_spec_bench56_holdout, is_spec_val_ood_v1_reserved,
    sample_curriculum_v1_task_with_boost,
};
use crate::rng::FastRng;
use crate::universal::perturb_conditions_dirichlet;

/// Configuration for pure-CPU AVI training (`train-v2-afterstate`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AviTrainConfig {
    pub activation: AfterstateActivation,
    pub feature_version: AfterstateFeatureVersion,
    pub h2_dim: usize,
    pub rounds: usize,
    pub warmup_rounds: usize,
    pub episodes_per_round: usize,
    pub sgd_steps_per_round: usize,
    pub batch_size: usize,
    pub buffer_capacity: usize,
    pub lr_start: f32,
    pub lr_end: f32,
    pub weight_decay: f32,
    pub lambda_start: f32,
    pub lambda_end: f32,
    pub eps_start: f32,
    pub eps_end: f32,
    pub max_steps: usize,
    pub contested_prob: f32,
    pub random_start_prob: f32,
    pub perturb_prob: f32,
    #[serde(default)]
    pub curriculum_boost: CurriculumBoostConfig,
    pub grad_clip_norm: f32,
    pub num_threads: usize,
    pub seed: u64,
    pub init_weights: Option<PathBuf>,
    pub output_path: PathBuf,
    pub metrics_path: Option<PathBuf>,
}

impl Default for AviTrainConfig {
    fn default() -> Self {
        Self {
            activation: AfterstateActivation::Relu,
            feature_version: AfterstateFeatureVersion::V2_1,
            h2_dim: NNUE_H2_DIM_V21,
            rounds: 200,
            warmup_rounds: 100,
            episodes_per_round: 256,
            sgd_steps_per_round: 64,
            batch_size: 256,
            buffer_capacity: 200_000,
            lr_start: 1.5e-3,
            lr_end: 1.0e-4,
            weight_decay: 1.0e-4,
            lambda_start: 0.95,
            lambda_end: 0.70,
            eps_start: 0.20,
            eps_end: 0.04,
            max_steps: 160,
            contested_prob: 0.60,
            random_start_prob: 0.30,
            perturb_prob: 0.35,
            curriculum_boost: CurriculumBoostConfig::default(),
            grad_clip_norm: 5.0,
            num_threads: 8,
            seed: 2026_1231,
            init_weights: None,
            output_path: PathBuf::from("artifacts/v2_afterstate/model_v2_afterstate.axv2"),
            metrics_path: Some(PathBuf::from("artifacts/v2_afterstate/train_metrics.jsonl")),
        }
    }
}

/// Per-round training telemetry logged to stdout and optional JSONL.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AviRoundMetrics {
    pub round: usize,
    pub activation: String,
    pub lr: f32,
    pub lambda: f32,
    pub epsilon: f32,
    pub episodes: usize,
    pub new_samples: usize,
    pub buffer_len: usize,
    pub loss_total: f32,
    pub loss_v: f32,
    pub loss_s: f32,
    pub grad_norm: f32,
    pub completion_rate: f32,
    pub full_goal_rate: f32,
    pub mean_utility: f32,
    pub mean_steps: f32,
    pub elapsed_secs: f64,
}

/// Summary returned upon completion of [`run_avi_train`].
#[derive(Debug, Clone)]
pub struct AviTrainSummary {
    pub model: AfterstateNnue,
    pub rounds_log: Vec<AviRoundMetrics>,
    pub total_episodes: u64,
    pub total_sgd_steps: u64,
    pub selfplay_secs: f64,
    pub sgd_secs: f64,
    pub wall_secs: f64,
}

#[derive(Debug, Clone)]
pub(crate) struct AviSample {
    pub features: Vec<SparseFeature>,
    pub target_v: f32,
    pub target_s: f32,
    /// Native 11-state condition index realized right after this Afterstate.
    pub duel_cond_idx: u8,
    /// True when this Afterstate had >= 2 stochastic orb outcomes AND a realized Bellman backup `B_{t+1}`.
    pub duel_valid: bool,
    /// Realized next-state Bellman value `B_{t+1}` for stop-grad Condition-Dueling Huber supervision.
    pub duel_next_b_v: f32,
    /// Exact orb transition distribution `p(c | τ)` for zero-mean centering.
    pub duel_orb_probs: [f32; NNUE_COND_DUEL_DIM],
}

/// Pre-allocated per-chunk gradient scratch for zero-allocation deterministic Rayon minibatch SGD.
pub(crate) struct ParallelSgdScratch {
    chunk_grads: Vec<AfterstateNnueGrads>,
}

impl ParallelSgdScratch {
    pub(crate) fn new(num_chunks: usize, model: &AfterstateNnue) -> Self {
        let cap = num_chunks.max(1);
        let chunk_grads = (0..cap)
            .map(|_| AfterstateNnueGrads::zeros_for_model(model))
            .collect();
        Self { chunk_grads }
    }

    fn ensure_capacity(&mut self, needed: usize, model: &AfterstateNnue) {
        while self.chunk_grads.len() < needed {
            self.chunk_grads
                .push(AfterstateNnueGrads::zeros_for_model(model));
        }
    }
}

/// Reference single-threaded scalar minibatch gradient accumulation.
pub(crate) fn accumulate_minibatch_grads_scalar(
    model: &AfterstateNnue,
    samples: &[AviSample],
    indices: &[usize],
    grads: &mut AfterstateNnueGrads,
) -> (f64, f64, f64) {
    grads.zero_out();
    let mut b_tot = 0.0f64;
    let mut b_v = 0.0f64;
    let mut b_s = 0.0f64;

    for &idx in indices {
        let sample = &samples[idx];
        let cache = model.forward_train_sparse(&sample.features);
        let (lt, lv, ls, d_o0, d_o1) =
            AfterstateNnue::compute_avi_loss_and_grad(cache.out, sample.target_v, sample.target_s);
        b_tot += f64::from(lt);
        b_v += f64::from(lv);
        b_s += f64::from(ls);
        model.backward_accumulate_sparse(&sample.features, &cache, d_o0, d_o1, grads);
        if model.has_condition_dueling && sample.duel_valid {
            let _ = AfterstateNnue::accumulate_condition_dueling_grad_stop_grad(
                &cache,
                usize::from(sample.duel_cond_idx),
                &sample.duel_orb_probs,
                sample.duel_next_b_v,
                grads,
            );
        }
    }
    (b_tot, b_v, b_s)
}

/// Deterministic Rayon parallel minibatch forward/backward accumulation (`fold` per fixed chunk
/// into pre-allocated scratch buffers + deterministic ordered `reduce` into `grads`).
///
/// Reuses the caller's Rayon thread pool (`--threads`), allocates zero gradient buffers in the
/// steady-state loop, is bit-for-bit reproducible across runs, and matches scalar accumulation
/// element-by-element within FP32 rounding tolerance.
pub(crate) fn accumulate_minibatch_grads_parallel(
    pool: &rayon::ThreadPool,
    num_threads: usize,
    model: &AfterstateNnue,
    samples: &[AviSample],
    indices: &[usize],
    scratch: &mut ParallelSgdScratch,
    grads: &mut AfterstateNnueGrads,
) -> (f64, f64, f64) {
    if num_threads <= 1 || indices.len() < 32 {
        return accumulate_minibatch_grads_scalar(model, samples, indices, grads);
    }

    let chunk_size = indices.len().div_ceil(num_threads).max(16);
    let active_chunks = indices.len().div_ceil(chunk_size);
    if active_chunks <= 1 {
        return accumulate_minibatch_grads_scalar(model, samples, indices, grads);
    }
    scratch.ensure_capacity(active_chunks, model);

    // Parallel per-chunk fold in fixed index order
    let losses: Vec<(f64, f64, f64)> = pool.install(|| {
        scratch.chunk_grads[..active_chunks]
            .par_iter_mut()
            .zip(indices.par_chunks(chunk_size))
            .map(|(local_g, sub)| {
                local_g.zero_out();
                let mut c_tot = 0.0f64;
                let mut c_v = 0.0f64;
                let mut c_s = 0.0f64;
                for &idx in sub {
                    let sample = &samples[idx];
                    let cache = model.forward_train_sparse(&sample.features);
                    let (lt, lv, ls, d_o0, d_o1) = AfterstateNnue::compute_avi_loss_and_grad(
                        cache.out,
                        sample.target_v,
                        sample.target_s,
                    );
                    c_tot += f64::from(lt);
                    c_v += f64::from(lv);
                    c_s += f64::from(ls);
                    model.backward_accumulate_sparse(&sample.features, &cache, d_o0, d_o1, local_g);
                    if model.has_condition_dueling && sample.duel_valid {
                        let _ = AfterstateNnue::accumulate_condition_dueling_grad_stop_grad(
                            &cache,
                            usize::from(sample.duel_cond_idx),
                            &sample.duel_orb_probs,
                            sample.duel_next_b_v,
                            local_g,
                        );
                    }
                }
                (c_tot, c_v, c_s)
            })
            .collect()
    });

    // Deterministic index-ordered reduction into `grads`
    grads.zero_out();
    let mut b_tot = 0.0f64;
    let mut b_v = 0.0f64;
    let mut b_s = 0.0f64;
    for (k, &(ct, cv, cs)) in losses.iter().enumerate() {
        grads.add_assign(&scratch.chunk_grads[k]);
        b_tot += ct;
        b_v += cv;
        b_s += cs;
    }
    (b_tot, b_v, b_s)
}

struct RingReplayBuffer {
    cap: usize,
    data: Vec<AviSample>,
    write_pos: usize,
}

impl RingReplayBuffer {
    fn new(cap: usize) -> Self {
        let c = cap.max(256);
        Self {
            cap: c,
            data: Vec::with_capacity(c.min(16_384)),
            write_pos: 0,
        }
    }

    fn push(&mut self, sample: AviSample) {
        if self.data.len() < self.cap {
            self.data.push(sample);
        } else {
            self.data[self.write_pos] = sample;
            self.write_pos = (self.write_pos + 1) % self.cap;
        }
    }

    fn len(&self) -> usize {
        self.data.len()
    }
}

pub(crate) struct AdamState {
    t: u64,
    m_w1: Vec<f32>,
    v_w1: Vec<f32>,
    m_b1: [f32; NNUE_H1_DIM],
    v_b1: [f32; NNUE_H1_DIM],
    m_w2: Vec<f32>,
    v_w2: Vec<f32>,
    m_b2: Vec<f32>,
    v_b2: Vec<f32>,
    m_w3: Vec<f32>,
    v_w3: Vec<f32>,
    m_b3: [f32; NNUE_H3_DIM],
    v_b3: [f32; NNUE_H3_DIM],
    m_w4: [f32; NNUE_H3_DIM * NNUE_OUT_DIM],
    v_w4: [f32; NNUE_H3_DIM * NNUE_OUT_DIM],
    m_b4: [f32; NNUE_OUT_DIM],
    v_b4: [f32; NNUE_OUT_DIM],
    m_w_dv: [f32; NNUE_H3_DIM * NNUE_COND_DUEL_DIM],
    v_w_dv: [f32; NNUE_H3_DIM * NNUE_COND_DUEL_DIM],
    m_b_dv: [f32; NNUE_COND_DUEL_DIM],
    v_b_dv: [f32; NNUE_COND_DUEL_DIM],
}

impl AdamState {
    pub(crate) fn new_for_model(model: &AfterstateNnue) -> Self {
        let in_dim = model.in_dim;
        let h2_dim = model.h2_dim;
        let w2_len = model.w2.len();
        Self {
            t: 0,
            m_w1: vec![0.0; in_dim * NNUE_H1_DIM],
            v_w1: vec![0.0; in_dim * NNUE_H1_DIM],
            m_b1: [0.0; NNUE_H1_DIM],
            v_b1: [0.0; NNUE_H1_DIM],
            m_w2: vec![0.0; w2_len],
            v_w2: vec![0.0; w2_len],
            m_b2: vec![0.0; h2_dim],
            v_b2: vec![0.0; h2_dim],
            m_w3: vec![0.0; h2_dim * NNUE_H3_DIM],
            v_w3: vec![0.0; h2_dim * NNUE_H3_DIM],
            m_b3: [0.0; NNUE_H3_DIM],
            v_b3: [0.0; NNUE_H3_DIM],
            m_w4: [0.0; NNUE_H3_DIM * NNUE_OUT_DIM],
            v_w4: [0.0; NNUE_H3_DIM * NNUE_OUT_DIM],
            m_b4: [0.0; NNUE_OUT_DIM],
            v_b4: [0.0; NNUE_OUT_DIM],
            m_w_dv: [0.0; NNUE_H3_DIM * NNUE_COND_DUEL_DIM],
            v_w_dv: [0.0; NNUE_H3_DIM * NNUE_COND_DUEL_DIM],
            m_b_dv: [0.0; NNUE_COND_DUEL_DIM],
            v_b_dv: [0.0; NNUE_COND_DUEL_DIM],
        }
    }

    pub(crate) fn step(
        &mut self,
        model: &mut AfterstateNnue,
        grads: &AfterstateNnueGrads,
        lr: f32,
        weight_decay: f32,
    ) {
        const BETA1: f32 = 0.9;
        const BETA2: f32 = 0.999;
        const EPS: f32 = 1e-8;
        self.t += 1;
        let bc1 = 1.0 - BETA1.powi(self.t as i32);
        let bc2 = 1.0 - BETA2.powi(self.t as i32);
        let step_size = lr * bc2.sqrt() / bc1;
        let wd_scale = if weight_decay > 0.0 {
            1.0 - lr * weight_decay
        } else {
            1.0
        };

        let update_slice =
            |p: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32], apply_wd: bool| {
                for i in 0..p.len() {
                    let gi = g[i];
                    let mi = BETA1 * m[i] + (1.0 - BETA1) * gi;
                    let vi = BETA2 * v[i] + (1.0 - BETA2) * gi * gi;
                    m[i] = mi;
                    v[i] = vi;
                    let base = if apply_wd { p[i] * wd_scale } else { p[i] };
                    p[i] = base - step_size * mi / (vi.sqrt() + EPS);
                }
            };

        update_slice(
            &mut model.w1,
            &grads.w1,
            &mut self.m_w1,
            &mut self.v_w1,
            true,
        );
        update_slice(
            &mut model.b1,
            &grads.b1,
            &mut self.m_b1,
            &mut self.v_b1,
            false,
        );
        update_slice(
            &mut model.w2,
            &grads.w2,
            &mut self.m_w2,
            &mut self.v_w2,
            true,
        );
        update_slice(
            &mut model.b2,
            &grads.b2,
            &mut self.m_b2,
            &mut self.v_b2,
            false,
        );
        update_slice(
            &mut model.w3,
            &grads.w3,
            &mut self.m_w3,
            &mut self.v_w3,
            true,
        );
        update_slice(
            &mut model.b3,
            &grads.b3,
            &mut self.m_b3,
            &mut self.v_b3,
            false,
        );
        update_slice(
            &mut model.w4,
            &grads.w4,
            &mut self.m_w4,
            &mut self.v_w4,
            true,
        );
        update_slice(
            &mut model.b4,
            &grads.b4,
            &mut self.m_b4,
            &mut self.v_b4,
            false,
        );
        if model.has_condition_dueling {
            update_slice(
                &mut model.w_dv,
                &grads.w_dv,
                &mut self.m_w_dv,
                &mut self.v_w_dv,
                true,
            );
            update_slice(
                &mut model.b_dv,
                &grads.b_dv,
                &mut self.m_b_dv,
                &mut self.v_b_dv,
                false,
            );
        }
    }
}

struct RecordedAfterstate {
    features: Vec<SparseFeature>,
    /// Exact 1-ply Bellman backup `(B^V, B^S)` at the decision state immediately following this Afterstate.
    next_b_v: f32,
    next_b_s: f32,
    has_next_b_v: bool,
    /// Whether the action taken at the decision state immediately following this Afterstate was greedy.
    next_was_greedy: bool,
    /// Animation seconds elapsed between this Afterstate and the next recorded Afterstate (or terminal).
    dt_after: f32,
    duel_cond_idx: u8,
    duel_valid: bool,
    duel_orb_probs: [f32; NNUE_COND_DUEL_DIM],
}

struct EpisodeRollout {
    samples: Vec<AviSample>,
    completed: bool,
    full_goal: bool,
    utility: f32,
    steps: usize,
}

/// Apply 35% numeric (`base_progress`, `base_quality`, `max_cp`) & Dirichlet orb perturbations
/// while keeping the canonical `(rlvl, max_progress, max_quality, max_durability)` 4-tuple
/// strictly untouched (0-leakage invariant).
fn maybe_perturb_task(task: &mut CurriculumTaskV1, perturb_prob: f32, rng: &mut FastRng) {
    if rng.next_f32() >= perturb_prob {
        return;
    }
    let bp_scale = rng.gen_range_f32(0.92, 1.08);
    let bq_scale = rng.gen_range_f32(0.92, 1.08);
    let cp_scale = rng.gen_range_f32(0.94, 1.06);
    task.spec.base_progress = ((task.spec.base_progress as f32 * bp_scale).round() as u32).max(10);
    task.spec.base_quality = ((task.spec.base_quality as f32 * bq_scale).round() as u32).max(10);
    task.spec.max_cp = ((f32::from(task.spec.max_cp) * cp_scale).round() as u16).clamp(180, 1200);
    if task.spec.is_expert && rng.next_f32() < 0.50 {
        let conc = rng.gen_range_f32(10.0, 30.0);
        task.spec.conditions = perturb_conditions_dirichlet(&task.spec.conditions, conc, 0.08, rng);
    }
    debug_assert!(!is_spec_bench56_holdout(&task.spec));
    debug_assert!(!is_spec_val_ood_v1_reserved(&task.spec));
}

/// Contested 60% task sampling: with `contested_prob`, draw 2 zero-leakage tasks and select the
/// one with larger initial `v * (1 - v)` to focus updates on contested / knife-edge recipes.
fn sample_avi_task(
    model: &AfterstateNnue,
    cfg: &AviTrainConfig,
    rng: &mut FastRng,
) -> CurriculumTaskV1 {
    let mut t1 = sample_curriculum_v1_task_with_boost(rng, &cfg.curriculum_boost);
    maybe_perturb_task(&mut t1, cfg.perturb_prob, rng);
    if rng.next_f32() >= cfg.contested_prob {
        return t1;
    }
    let mut t2 = sample_curriculum_v1_task_with_boost(rng, &cfg.curriculum_boost);
    maybe_perturb_task(&mut t2, cfg.perturb_prob, rng);

    let max_steps_u16 = cfg.max_steps.min(u16::MAX as usize).max(1) as u16;
    let score_task = |t: &CurriculumTaskV1| -> f32 {
        let ctx = AfterstateStaticContext::new(
            &t.spec,
            t.quality_tiers,
            t.utility_weights,
            t.step_cost_u,
            t.horizon_limit.is_some(),
        );
        let acc = model.prepare_static(&ctx);
        let st = ExpertState::initial(&t.spec);
        let sec_cost = speed_pref_to_lambda(t.step_cost_u) / 2.5;
        let mut leaves = 0u64;
        let (_, vp) = eval_state_1ply_best_with_max_steps(
            model,
            &acc,
            &st,
            &t.spec,
            &ctx,
            sec_cost,
            t.horizon_limit,
            0,
            max_steps_u16,
            &mut leaves,
        );
        let v = vp.v_craft.clamp(0.0, 1.0);
        // Lower-bound exploration floor: prevents collapsed hard recipes (v ≈ 0) from starving
        // under pure v*(1-v), while keeping mastered trivial recipes (v > 0.95) de-prioritized.
        v.max(0.12) * (1.0 - v)
    };

    if score_task(&t2) > score_task(&t1) {
        t2
    } else {
        t1
    }
}

/// RandomStarts 30%: advance `1..=16` valid semi-random steps from initial state to obtain a
/// physically reachable mid/endgame starting state (never returning a terminal state).
fn generate_random_start_state(
    task: &CurriculumTaskV1,
    ctx: &AfterstateStaticContext,
    rng: &mut FastRng,
) -> (ExpertState, Option<u16>) {
    let mut state = ExpertState::initial(&task.spec);
    let mut h_rem = task.horizon_limit;
    let target_k = rng.gen_range_i32(1, 16) as usize;
    let mut actions = [ExpertAction::BasicSynthesis; EXPERT_ACTION_COUNT];

    for _ in 0..target_k {
        if state.is_terminal(&task.spec) || h_rem == Some(0) {
            break;
        }
        let n = filter_legal_actions_into(&state, &task.spec, ctx, h_rem, false, &mut actions);
        if n == 0 {
            break;
        }
        let act = actions[rng.gen_usize(n)];
        let next_st = if is_zero_step_free_action(act) {
            apply_zero_step_free_action(&state, &task.spec, act)
        } else {
            let sr = f32::from(ExpertSim::success_rate(&state, act)) / 100.0;
            let succ = sr >= 1.0 || rng.next_f32() < sr;
            let next_cond =
                task.spec
                    .conditions
                    .sample_next_for_action(&state, act, rng.next_f32());
            ExpertSim::apply_step(&state, &task.spec, act, succ, next_cond).map(|o| o.next_state)
        };
        let Some(ns) = next_st else {
            break;
        };
        if ns.is_terminal(&task.spec) {
            break;
        }
        if act.advances_step() {
            h_rem = h_rem.map(|h| h.saturating_sub(1));
        }
        state = ns;
    }

    (state, h_rem)
}

#[inline]
fn combine_sparse(
    feature_version: AfterstateFeatureVersion,
    ctx: &AfterstateStaticContext,
    afterstate: &AfterstateV2,
    spec: &craft_sim::ExpertRecipeSpec,
    horizon_rem: Option<u16>,
    max_steps: u16,
) -> Vec<SparseFeature> {
    let dyn_f = encode_afterstate_dynamic_versioned(
        feature_version,
        afterstate,
        spec,
        ctx,
        horizon_rem,
        max_steps,
    );
    let st_s = ctx.static_features.as_slice();
    let dy_s = dyn_f.as_slice();
    let mut out = Vec::with_capacity(st_s.len() + dy_s.len());
    out.extend_from_slice(st_s);
    out.extend_from_slice(dy_s);
    out
}

/// Run one self-play episode collecting exact `1-ply` Bellman backups and computing reverse `TD(λ)`
/// targets (with non-greedy off-policy truncation and `MaxSteps` negative terminal penalty).
fn run_avi_episode(
    model: &AfterstateNnue,
    cfg: &AviTrainConfig,
    epsilon: f32,
    lambda: f32,
    ep_seed: u64,
) -> EpisodeRollout {
    let mut rng = FastRng::new(ep_seed);
    let task = sample_avi_task(model, cfg, &mut rng);
    let spec = &task.spec;
    let ctx = AfterstateStaticContext::new(
        spec,
        task.quality_tiers,
        task.utility_weights,
        task.step_cost_u,
        task.horizon_limit.is_some(),
    );
    let static_acc = model.prepare_static(&ctx);
    let sec_cost = speed_pref_to_lambda(task.step_cost_u) / 2.5;

    let (mut state, mut h_rem) = if rng.next_f32() < cfg.random_start_prob {
        generate_random_start_state(&task, &ctx, &mut rng)
    } else {
        (ExpertState::initial(spec), task.horizon_limit)
    };

    let mut traj: Vec<RecordedAfterstate> = Vec::with_capacity(48);
    let mut actions = [ExpertAction::BasicSynthesis; EXPERT_ACTION_COUNT];
    let mut branches = [AfterstateBranch::Terminal {
        prob: 0.0,
        succeeded: false,
        state,
    }; 2];
    let mut steps = 0usize;
    let mut zero_streak = 0u8;
    let mut leaf_evals = 0u64;
    let mut truncated = false;
    let max_steps_u16 = cfg.max_steps.min(u16::MAX as usize).max(1) as u16;

    while !state.is_terminal(spec) {
        if h_rem == Some(0) || steps >= cfg.max_steps {
            truncated = true;
            break;
        }

        // filter_legal_actions_into enforces P0/P1 hazard & dominated-action guardrails
        // (is_instant_break, is_rng_lethal_gamble, is_unsafe_low_dur_gamble, is_dominated_rl_action)
        // so 1-ply self-play trajectories never pollute the replay buffer with suicide lines.
        let n = filter_legal_actions_into(&state, spec, &ctx, h_rem, false, &mut actions);
        if n == 0 {
            truncated = true;
            break;
        }

        // Exact 1-ply Afterstate Bellman evaluation for all legal actions (0 orb variance!)
        let mut greedy_act = actions[0];
        let mut greedy_vp = craft_rl::ValuePair {
            v_craft: -1.0,
            seconds: 1e6,
        };
        let mut greedy_score = f32::NEG_INFINITY;
        let mut valid_cands = [ExpertAction::BasicSynthesis; EXPERT_ACTION_COUNT];
        let mut valid_len = 0usize;

        for &a in &actions[..n] {
            if zero_streak >= 2 && is_zero_step_free_action(a) {
                continue;
            }
            valid_cands[valid_len] = a;
            valid_len += 1;
            let vp = eval_action_1ply_with_max_steps(
                model,
                &static_acc,
                &state,
                spec,
                &ctx,
                a,
                sec_cost,
                h_rem,
                zero_streak,
                max_steps_u16,
                &mut leaf_evals,
            );
            let sc = vp.score(sec_cost);
            if sc > greedy_score {
                greedy_score = sc;
                greedy_act = a;
                greedy_vp = vp;
            }
        }
        if valid_len == 0 {
            truncated = true;
            break;
        }

        // Epsilon-greedy action selection
        let chosen = if valid_len > 1 && rng.next_f32() < epsilon {
            valid_cands[rng.gen_usize(valid_len)]
        } else {
            greedy_act
        };
        let is_greedy = chosen == greedy_act;
        let dt = f32::from(chosen.animation_seconds());

        // Attach the Bellman backup & greediness of THIS decision state to the preceding Afterstate
        if let Some(prev) = traj.last_mut()
            && prev.dt_after == 0.0
        {
            prev.next_b_v = greedy_vp.v_craft.clamp(0.0, 1.0);
            prev.next_b_s = greedy_vp.seconds.clamp(1.0, 180.0);
            prev.has_next_b_v = true;
            prev.next_was_greedy = is_greedy;
        }
        if let Some(prev) = traj.last_mut() {
            prev.dt_after += dt;
            if !is_greedy {
                prev.next_was_greedy = false;
            }
        }

        steps += 1;

        // 0-step free non-orb-rolling action: do not emit Afterstate, keep orb condition
        if is_zero_step_free_action(chosen) {
            zero_streak += 1;
            let Some(ns) = apply_zero_step_free_action(&state, spec, chosen) else {
                truncated = true;
                break;
            };
            state = ns;
            continue;
        }

        zero_streak = 0;
        if chosen.advances_step() {
            h_rem = h_rem.map(|h| h.saturating_sub(1));
        }

        // Expand exact success/failure Afterstates and sample outcome
        let bn = expand_action_afterstates_into(&state, spec, chosen, &mut branches);
        if bn == 0 {
            truncated = true;
            break;
        }
        let picked = if bn == 1 {
            branches[0]
        } else {
            let p0 = match branches[0] {
                AfterstateBranch::Terminal { prob, .. }
                | AfterstateBranch::NonTerminal { prob, .. } => prob,
            };
            if rng.next_f32() < p0 {
                branches[0]
            } else {
                branches[1]
            }
        };

        match picked {
            AfterstateBranch::Terminal { state: ts, .. } => {
                state = ts;
                break;
            }
            AfterstateBranch::NonTerminal { afterstate, .. } => {
                let feats = combine_sparse(
                    model.feature_version,
                    &ctx,
                    &afterstate,
                    spec,
                    h_rem,
                    max_steps_u16,
                );
                let mut orb_buf = [(CraftCondition::Normal, 0.0f32); NNUE_COND_DUEL_DIM];
                let orb_len = afterstate.write_orb_distribution(spec, &mut orb_buf);
                let mut duel_orb_probs = [0.0f32; NNUE_COND_DUEL_DIM];
                for &(cond, p) in &orb_buf[..orb_len] {
                    duel_orb_probs[condition_index_v2(cond)] += p.max(0.0);
                }
                let next_st = afterstate.sample_next_state(spec, rng.next_f32());
                traj.push(RecordedAfterstate {
                    features: feats,
                    next_b_v: 0.0,
                    next_b_s: BROKEN_TERMINAL_PENALTY_SECONDS,
                    has_next_b_v: false,
                    next_was_greedy: true,
                    dt_after: 0.0,
                    duel_cond_idx: condition_index_v2(next_st.condition) as u8,
                    duel_valid: orb_len >= 2,
                    duel_orb_probs,
                });
                state = next_st;
            }
        }
    }

    let completed = state.is_completed(spec) && !truncated;
    let utility = if completed {
        unified_terminal_reward(&state, spec, task.quality_tiers, task.utility_weights)
    } else {
        0.0
    };
    let full_goal = completed && task.reached_full_goal(&state);

    // Reverse TD(λ) target computation with off-policy truncation & consistent 160s penalty
    // for BOTH broken crafts and MaxSteps/horizon timeouts (matching search `terminal_value_pair`).
    let mut samples = Vec::with_capacity(traj.len());
    if !traj.is_empty() {
        let mut g_v = if completed { utility } else { 0.0 };
        let mut g_s = if completed {
            0.0
        } else {
            BROKEN_TERMINAL_PENALTY_SECONDS
        };

        for (rev_idx, rec) in traj.into_iter().rev().enumerate() {
            if rev_idx == 0 {
                if truncated {
                    // Hit MaxSteps / horizon without terminating -> 160s failure penalty
                    g_v = 0.0;
                    g_s = BROKEN_TERMINAL_PENALTY_SECONDS;
                } else if !rec.next_was_greedy {
                    // Last action before terminal was exploratory -> truncate to exact 1-ply Bellman
                    g_v = rec.next_b_v;
                    g_s = rec.next_b_s;
                } else if !completed {
                    // Greedy transition into broken terminal -> 160s failure penalty (no suicide reward!)
                    g_v = 0.0;
                    g_s = (rec.dt_after + BROKEN_TERMINAL_PENALTY_SECONDS).min(180.0);
                } else {
                    // Greedy transition straight into completed terminal state
                    g_v = utility;
                    g_s = rec.dt_after.max(1.0);
                }
            } else if !rec.next_was_greedy {
                // Off-policy non-greedy truncation
                g_v = rec.next_b_v;
                g_s = rec.next_b_s;
            } else {
                g_v = (1.0 - lambda) * rec.next_b_v + lambda * g_v;
                g_s = (1.0 - lambda) * rec.next_b_s + lambda * (rec.dt_after + g_s);
            }

            samples.push(AviSample {
                features: rec.features,
                target_v: g_v.clamp(0.0, 1.0),
                target_s: g_s.clamp(1.0, 180.0),
                duel_cond_idx: rec.duel_cond_idx,
                duel_valid: rec.duel_valid && rec.has_next_b_v,
                duel_next_b_v: rec.next_b_v.clamp(0.0, 1.0),
                duel_orb_probs: rec.duel_orb_probs,
            });
        }
        samples.reverse();
    }

    EpisodeRollout {
        samples,
        completed,
        full_goal,
        utility,
        steps,
    }
}

/// Execute single-stage pure-CPU `1-ply` exact Bellman + `TD(λ)` AVI training.
pub fn run_avi_train(cfg: &AviTrainConfig) -> Result<AviTrainSummary, String> {
    let t0 = Instant::now();
    let mut model = if let Some(init_path) = cfg.init_weights.as_deref() {
        let src = AfterstateNnue::load_from_file(init_path)?;
        let target_blocks = afterstate_feature_blocks(cfg.feature_version);
        let exact_match = src.feature_version == cfg.feature_version
            && src.in_dim == cfg.feature_version.feature_dim()
            && src.h2_dim == cfg.h2_dim
            && src.activation == cfg.activation
            && src.effective_feature_blocks() == target_blocks;
        if exact_match {
            src
        } else {
            let mut dst = AfterstateNnue::new_random_with_config(
                cfg.feature_version,
                cfg.h2_dim,
                cfg.activation,
                cfg.seed,
            );
            let rep = dst.warm_start_from_named_blocks(&src);
            println!(
                "[AVI warm-start] migrated {} ({}d h2={} act={}) -> ({}d h2={} act={}): copied_dims={} zero_init_dims={} copied_blocks={} zero_init_blocks={} downstream_copied={}",
                init_path.display(),
                src.in_dim,
                src.h2_dim,
                src.activation.name(),
                dst.in_dim,
                dst.h2_dim,
                dst.activation.name(),
                rep.copied_dims,
                rep.zero_init_dims,
                rep.copied_blocks.len(),
                rep.zero_init_blocks.len(),
                rep.downstream_copied,
            );
            dst
        }
    } else {
        AfterstateNnue::new_random_with_config(
            cfg.feature_version,
            cfg.h2_dim,
            cfg.activation,
            cfg.seed,
        )
    };

    let threads = cfg.num_threads.clamp(1, 64);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .map_err(|e| format!("build rayon pool: {e}"))?;

    let mut buffer = RingReplayBuffer::new(cfg.buffer_capacity);
    let mut adam = AdamState::new_for_model(&model);
    let mut grads = AfterstateNnueGrads::zeros_for_model(&model);
    let mut sgd_scratch = ParallelSgdScratch::new(threads, &model);
    let mut batch_indices: Vec<usize> = Vec::with_capacity(cfg.batch_size.max(16));
    let mut sgd_rng = FastRng::new(cfg.seed ^ 0xA5A5_5A5A_1234_9876);
    let mut rounds_log = Vec::with_capacity(cfg.rounds);
    let mut total_episodes = 0u64;
    let mut total_sgd_steps = 0u64;
    let mut selfplay_secs = 0.0f64;
    let mut sgd_secs = 0.0f64;

    let mut metrics_file = if let Some(mp) = cfg.metrics_path.as_deref() {
        if let Some(parent) = mp.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .map_err(|e| format!("create metrics dir {}: {e}", parent.display()))?;
        }
        Some(
            OpenOptions::new()
                .create(true)
                .append(true)
                .open(mp)
                .map_err(|e| format!("open metrics {}: {e}", mp.display()))?,
        )
    } else {
        None
    };

    let rounds = cfg.rounds.max(1);
    let eff_warmup = cfg.warmup_rounds.min(rounds / 2);
    for r in 0..rounds {
        let frac = if rounds > 1 {
            r as f32 / (rounds - 1) as f32
        } else {
            1.0
        };
        let lr = if eff_warmup > 0 && r < eff_warmup {
            let wf = (r + 1) as f32 / eff_warmup as f32;
            cfg.lr_start * (0.1 + 0.9 * wf)
        } else {
            let decay_rounds = rounds.saturating_sub(eff_warmup).max(1);
            let df = if decay_rounds > 1 {
                r.saturating_sub(eff_warmup) as f32 / (decay_rounds - 1) as f32
            } else {
                1.0
            };
            cfg.lr_start * (cfg.lr_end / cfg.lr_start.max(1e-8)).powf(df)
        };
        let lambda = cfg.lambda_start + (cfg.lambda_end - cfg.lambda_start) * frac;
        let epsilon = cfg.eps_start + (cfg.eps_end - cfg.eps_start) * frac;

        // 1. Multi-threaded CPU self-play sampling
        let t_sp = Instant::now();
        let base_seed = cfg
            .seed
            .wrapping_add((r as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let rollouts: Vec<EpisodeRollout> = pool.install(|| {
            (0..cfg.episodes_per_round)
                .into_par_iter()
                .map(|ep_i| {
                    let ep_seed = base_seed ^ (ep_i as u64 + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                    run_avi_episode(&model, cfg, epsilon, lambda, ep_seed)
                })
                .collect()
        });
        selfplay_secs += t_sp.elapsed().as_secs_f64();

        let mut new_samples = 0usize;
        let mut comp_cnt = 0usize;
        let mut full_cnt = 0usize;
        let mut util_sum = 0.0f64;
        let mut steps_sum = 0usize;
        for ro in rollouts {
            if ro.completed {
                comp_cnt += 1;
            }
            if ro.full_goal {
                full_cnt += 1;
            }
            util_sum += f64::from(ro.utility);
            steps_sum += ro.steps;
            new_samples += ro.samples.len();
            for s in ro.samples {
                buffer.push(s);
            }
        }
        total_episodes += cfg.episodes_per_round as u64;

        // 2. Deterministic Rayon-parallel AdamW SGD updates from ring replay buffer
        let t_sgd = Instant::now();
        let mut loss_total_sum = 0.0f64;
        let mut loss_v_sum = 0.0f64;
        let mut loss_s_sum = 0.0f64;
        let mut grad_norm_sum = 0.0f64;
        let mut sgd_done = 0usize;

        if buffer.len() >= 16 {
            let bs = cfg.batch_size.clamp(16, buffer.len());
            let inv_bs = 1.0 / bs as f32;

            for _ in 0..cfg.sgd_steps_per_round {
                batch_indices.clear();
                for _ in 0..bs {
                    batch_indices.push(sgd_rng.gen_usize(buffer.len()));
                }
                let (b_tot, b_v, b_s) = accumulate_minibatch_grads_parallel(
                    &pool,
                    threads,
                    &model,
                    &buffer.data,
                    &batch_indices,
                    &mut sgd_scratch,
                    &mut grads,
                );

                grads.scale(inv_bs);
                let gnorm = grads.l2_norm();
                if !gnorm.is_finite() {
                    return Err(format!(
                        "non-finite gradient norm detected at round {}",
                        r + 1
                    ));
                }
                if cfg.grad_clip_norm > 0.0 && gnorm > cfg.grad_clip_norm {
                    grads.scale(cfg.grad_clip_norm / gnorm);
                }

                adam.step(&mut model, &grads, lr, cfg.weight_decay);
                loss_total_sum += b_tot * f64::from(inv_bs);
                loss_v_sum += b_v * f64::from(inv_bs);
                loss_s_sum += b_s * f64::from(inv_bs);
                grad_norm_sum += f64::from(gnorm);
                sgd_done += 1;
                total_sgd_steps += 1;
            }
        }
        sgd_secs += t_sgd.elapsed().as_secs_f64();

        let ep_f = cfg.episodes_per_round.max(1) as f64;
        let sgd_f = sgd_done.max(1) as f64;
        let metrics = AviRoundMetrics {
            round: r + 1,
            activation: cfg.activation.name().to_string(),
            lr,
            lambda,
            epsilon,
            episodes: cfg.episodes_per_round,
            new_samples,
            buffer_len: buffer.len(),
            loss_total: (loss_total_sum / sgd_f) as f32,
            loss_v: (loss_v_sum / sgd_f) as f32,
            loss_s: (loss_s_sum / sgd_f) as f32,
            grad_norm: (grad_norm_sum / sgd_f) as f32,
            completion_rate: (comp_cnt as f64 / ep_f) as f32,
            full_goal_rate: (full_cnt as f64 / ep_f) as f32,
            mean_utility: (util_sum / ep_f) as f32,
            mean_steps: (steps_sum as f64 / ep_f) as f32,
            elapsed_secs: t0.elapsed().as_secs_f64(),
        };

        if !metrics.loss_total.is_finite() {
            return Err(format!("NaN/Inf loss at round {}", r + 1));
        }

        if let Some(f) = metrics_file.as_mut()
            && let Ok(line) = serde_json::to_string(&metrics)
        {
            let _ = writeln!(f, "{line}");
        }

        println!(
            "[AVI round {:>3}/{}] act={} lr={:.2e} lam={:.2} eps={:.2} | loss={:.4} (v={:.4} s={:.4}) gnorm={:.3} | comp={:.1}% full={:.1}% util={:.4} steps={:.1} | buf={} | {:.1}s",
            metrics.round,
            rounds,
            metrics.activation,
            metrics.lr,
            metrics.lambda,
            metrics.epsilon,
            metrics.loss_total,
            metrics.loss_v,
            metrics.loss_s,
            metrics.grad_norm,
            metrics.completion_rate * 100.0,
            metrics.full_goal_rate * 100.0,
            metrics.mean_utility,
            metrics.mean_steps,
            metrics.buffer_len,
            metrics.elapsed_secs,
        );
        rounds_log.push(metrics);
    }

    model.metadata.train_rounds = rounds;
    model.metadata.train_steps = total_sgd_steps;
    model.metadata.episodes_seen = total_episodes;
    model.metadata.seed = cfg.seed;
    model.metadata.note = format!(
        "v2-afterstate AVI ({}) rounds={} eps={} sgd={}",
        cfg.activation.name(),
        rounds,
        total_episodes,
        total_sgd_steps
    );
    model.save_to_file(&cfg.output_path)?;

    Ok(AviTrainSummary {
        model,
        rounds_log,
        total_episodes,
        total_sgd_steps,
        selfplay_secs,
        sgd_secs,
        wall_secs: t0.elapsed().as_secs_f64(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::val_ood_v2_afterstate::{ValOodV2AfterstateConfig, run_val_ood_v2_afterstate};
    use craft_rl::AfterstateSearchMode;

    #[test]
    fn avi_v2_parallel_sgd_matches_scalar_elementwise_and_is_deterministic() {
        let model = AfterstateNnue::new_random_with_config(
            AfterstateFeatureVersion::V2_1,
            NNUE_H2_DIM_V21,
            AfterstateActivation::LeakyRelu,
            7777,
        );
        let cfg = AviTrainConfig {
            activation: AfterstateActivation::LeakyRelu,
            max_steps: 40,
            ..AviTrainConfig::default()
        };
        let mut samples = Vec::new();
        for ep in 0..16u64 {
            let ro = run_avi_episode(&model, &cfg, 0.15, 0.85, 9000 + ep);
            samples.extend(ro.samples);
        }
        assert!(samples.len() >= 128);
        let bs = 256usize;
        let mut rng = FastRng::new(2027);
        let indices: Vec<usize> = (0..bs).map(|_| rng.gen_usize(samples.len())).collect();

        let mut g_scalar = AfterstateNnueGrads::zeros_for_model(&model);
        let (st, sv, ss) =
            accumulate_minibatch_grads_scalar(&model, &samples, &indices, &mut g_scalar);

        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .expect("pool");
        let mut scratch = ParallelSgdScratch::new(4, &model);
        let mut g_par1 = AfterstateNnueGrads::zeros_for_model(&model);
        let (pt1, pv1, ps1) = accumulate_minibatch_grads_parallel(
            &pool,
            4,
            &model,
            &samples,
            &indices,
            &mut scratch,
            &mut g_par1,
        );
        let mut g_par2 = AfterstateNnueGrads::zeros_for_model(&model);
        let (pt2, pv2, ps2) = accumulate_minibatch_grads_parallel(
            &pool,
            4,
            &model,
            &samples,
            &indices,
            &mut scratch,
            &mut g_par2,
        );

        assert!((st - pt1).abs() < 1e-6);
        assert!((sv - pv1).abs() < 1e-6);
        assert!((ss - ps1).abs() < 1e-6);
        assert_eq!(pt1.to_bits(), pt2.to_bits());
        assert_eq!(pv1.to_bits(), pv2.to_bits());
        assert_eq!(ps1.to_bits(), ps2.to_bits());

        let check_slice = |name: &str, a: &[f32], b: &[f32], c: &[f32]| {
            assert_eq!(a.len(), b.len());
            for i in 0..a.len() {
                assert!(
                    (a[i] - b[i]).abs() < 1e-4,
                    "scalar vs parallel mismatch in {name}[{i}]: {} vs {}",
                    a[i],
                    b[i]
                );
                assert_eq!(
                    b[i].to_bits(),
                    c[i].to_bits(),
                    "non-deterministic parallel grad in {name}[{i}]"
                );
            }
        };
        check_slice("w1", &g_scalar.w1, &g_par1.w1, &g_par2.w1);
        check_slice("b1", &g_scalar.b1, &g_par1.b1, &g_par2.b1);
        check_slice("w2", &g_scalar.w2, &g_par1.w2, &g_par2.w2);
        check_slice("b2", &g_scalar.b2, &g_par1.b2, &g_par2.b2);
        check_slice("w3", &g_scalar.w3, &g_par1.w3, &g_par2.w3);
        check_slice("b3", &g_scalar.b3, &g_par1.b3, &g_par2.b3);
        check_slice("w4", &g_scalar.w4, &g_par1.w4, &g_par2.w4);
        check_slice("b4", &g_scalar.b4, &g_par1.b4, &g_par2.b4);
        check_slice("w_dv", &g_scalar.w_dv, &g_par1.w_dv, &g_par2.w_dv);
        check_slice("b_dv", &g_scalar.b_dv, &g_par1.b_dv, &g_par2.b_dv);
    }

    #[test]
    fn avi_v2_short_training_and_dual_search_val_ood_smoke() {
        let dir = tempfile::tempdir().expect("tempdir");
        let ckpt = dir.path().join("smoke_relu.axv2");
        let metrics = dir.path().join("metrics.jsonl");
        let cfg = AviTrainConfig {
            activation: AfterstateActivation::Relu,
            rounds: 2,
            episodes_per_round: 6,
            sgd_steps_per_round: 6,
            batch_size: 16,
            buffer_capacity: 2048,
            num_threads: 2,
            seed: 12345,
            output_path: ckpt.clone(),
            metrics_path: Some(metrics),
            ..AviTrainConfig::default()
        };
        let summary = run_avi_train(&cfg).expect("short AVI training succeeds");
        assert_eq!(summary.rounds_log.len(), 2);
        for m in &summary.rounds_log {
            assert!(m.loss_total.is_finite());
            assert!(m.loss_v.is_finite());
            assert!(m.loss_s.is_finite());
        }
        assert!(ckpt.exists());

        for mode in [
            AfterstateSearchMode::Expectimax,
            AfterstateSearchMode::AfterstateDeep,
        ] {
            let rep = run_val_ood_v2_afterstate(
                &ckpt,
                &ValOodV2AfterstateConfig {
                    search_mode: mode,
                    budget_ms: 4,
                    width: 8,
                    num_threads: 1,
                    max_episodes: Some(2),
                    ..ValOodV2AfterstateConfig::default()
                },
            )
            .expect("val_ood_v2_afterstate smoke");
            assert_eq!(rep.overall.episodes, 2);
            assert!(rep.overall.mean_utility.is_finite());
        }
    }
}
