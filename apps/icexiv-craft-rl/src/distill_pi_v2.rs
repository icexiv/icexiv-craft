#![forbid(unsafe_code)]

//! Pure-CPU Route 4 Policy Distillation Trainer (`distill-pi-v2`) for [`PiTiny`]
//! (`256 → 96 → 48 → 38`, `LeakyReLU(0.01)`).
//!
//! ## Pipeline (Zero Gradient Conflict, Zero Python / GPU / External BLAS)
//! 1. Load a frozen `AfterstateNnue` value teacher (`--value-model <.axv2>`).
//! 2. Multi-threaded Rayon self-play sampling over zero-leakage `curriculum_v1`
//!    (60% Contested, 30% RandomStarts, 35% numeric & Dirichlet orb perturbation):
//!    - **75% 1-ply** exact Afterstate Q-values across all filtered legal actions;
//!    - **25% 2-ply** exact Afterstate Expectimax Q-values (`(succ/fail) × all next orbs`),
//!      teaching `PiTiny` 2-step combos & low-level survival windows;
//!    - Low-temperature masked softmax target `softmax((Q - max Q) / T)` (`T ≈ 0.03`).
//! 3. Rayon-parallel minibatch AdamW KL distillation with linear warmup + cosine LR decay,
//!    5% held-out game validation (`val_kl`, `val_top1`), JSONL epoch telemetry, and `.pxv2` export.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use craft_rl::features_v2::StaticFeatureContextV2;
use craft_rl::{
    AfterstateNnue, AfterstateStaticContext, PI_TINY_H1_DIM, PI_TINY_H2_DIM, PI_TINY_IN_DIM,
    PI_TINY_OUT_DIM, PiTiny, PiTinyGrads, action_index, apply_zero_step_free_action,
    eval_action_1ply_with_max_steps, eval_action_2ply_with_max_steps,
    eval_state_1ply_best_with_max_steps, features_v2_blocks, filter_legal_actions_into,
    is_zero_step_free_action, speed_pref_to_lambda,
};
use craft_sim::{EXPERT_ACTION_COUNT, ExpertAction, ExpertSim, ExpertState};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::curriculum_v1::{
    CurriculumBoostConfig, CurriculumTaskV1, is_spec_bench56_holdout, is_spec_val_ood_v1_reserved,
    sample_curriculum_v1_task_with_boost,
};
use crate::rng::FastRng;
use crate::universal::perturb_conditions_dirichlet;

/// Configuration for `distill-pi-v2`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DistillPiV2Config {
    pub value_model_path: PathBuf,
    pub games: usize,
    pub epochs: usize,
    pub batch_size: usize,
    pub temperature: f32,
    pub two_ply_prob: f32,
    pub explore_eps: f32,
    pub lr_start: f32,
    pub lr_end: f32,
    pub weight_decay: f32,
    pub grad_clip_norm: f32,
    pub max_steps: usize,
    pub contested_prob: f32,
    pub random_start_prob: f32,
    pub perturb_prob: f32,
    #[serde(default)]
    pub curriculum_boost: CurriculumBoostConfig,
    pub num_threads: usize,
    pub seed: u64,
    pub init_policy: Option<PathBuf>,
    pub output_path: PathBuf,
    pub metrics_path: Option<PathBuf>,
}

impl Default for DistillPiV2Config {
    fn default() -> Self {
        Self {
            value_model_path: PathBuf::from("artifacts/v2_afterstate/exp_b1_p1_leaky64_8000r.axv2"),
            games: 32_000,
            epochs: 10,
            batch_size: 512,
            temperature: 0.03,
            two_ply_prob: 0.25,
            explore_eps: 0.08,
            lr_start: 3.0e-3,
            lr_end: 1.0e-4,
            weight_decay: 1.0e-4,
            grad_clip_norm: 5.0,
            max_steps: 160,
            contested_prob: 0.60,
            random_start_prob: 0.30,
            perturb_prob: 0.35,
            curriculum_boost: CurriculumBoostConfig::default(),
            num_threads: 8,
            seed: 2027_0101,
            init_policy: None,
            output_path: PathBuf::from("artifacts/v2_hybrid/pi_tiny_v2.pxv2"),
            metrics_path: Some(PathBuf::from("artifacts/v2_hybrid/distill_metrics.jsonl")),
        }
    }
}

/// Per-epoch distillation telemetry written to stdout and optional JSONL.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DistillEpochMetrics {
    pub epoch: usize,
    pub lr: f32,
    pub train_kl: f32,
    pub train_top1: f32,
    pub val_kl: f32,
    pub val_top1: f32,
    pub grad_norm: f32,
    pub steps: usize,
    pub elapsed_secs: f64,
}

/// Summary returned upon completion of [`run_distill_pi_v2`].
#[derive(Debug, Clone)]
pub struct DistillPiV2Summary {
    pub model: PiTiny,
    pub epochs_log: Vec<DistillEpochMetrics>,
    pub games_sampled: usize,
    pub total_samples: usize,
    pub two_ply_samples: usize,
    pub sampling_secs: f64,
    pub train_secs: f64,
    pub wall_secs: f64,
}

struct DistillSampleRef {
    feat_start: u32,
    feat_len: u16,
    is_two_ply: bool,
    legal_mask_bits: u64,
    target_probs: [f32; PI_TINY_OUT_DIM],
    best_action_idx: u8,
}

struct FlatDistillDataset {
    indices: Vec<u16>,
    weights: Vec<f32>,
    samples: Vec<DistillSampleRef>,
}

impl FlatDistillDataset {
    fn new() -> Self {
        Self {
            indices: Vec::new(),
            weights: Vec::new(),
            samples: Vec::new(),
        }
    }

    fn extend_from(&mut self, mut other: Self) {
        let base = self.indices.len() as u32;
        self.indices.append(&mut other.indices);
        self.weights.append(&mut other.weights);
        for mut s in other.samples {
            s.feat_start += base;
            self.samples.push(s);
        }
    }

    #[inline]
    fn sample_features(&self, s: &DistillSampleRef) -> (&[u16], &[f32]) {
        let start = s.feat_start as usize;
        let end = start + usize::from(s.feat_len);
        (&self.indices[start..end], &self.weights[start..end])
    }
}

#[inline]
fn unpack_legal_mask(bits: u64) -> [bool; PI_TINY_OUT_DIM] {
    let mut mask = [false; PI_TINY_OUT_DIM];
    for (i, slot) in mask.iter_mut().enumerate() {
        *slot = ((bits >> i) & 1) != 0;
    }
    mask
}

struct PiAdamWState {
    t: u64,
    m_w1: Vec<f32>,
    v_w1: Vec<f32>,
    m_b1: [f32; PI_TINY_H1_DIM],
    v_b1: [f32; PI_TINY_H1_DIM],
    m_w2: Vec<f32>,
    v_w2: Vec<f32>,
    m_b2: [f32; PI_TINY_H2_DIM],
    v_b2: [f32; PI_TINY_H2_DIM],
    m_w3: Vec<f32>,
    v_w3: Vec<f32>,
    m_b3: [f32; PI_TINY_OUT_DIM],
    v_b3: [f32; PI_TINY_OUT_DIM],
}

impl PiAdamWState {
    fn new() -> Self {
        Self {
            t: 0,
            m_w1: vec![0.0; PI_TINY_IN_DIM * PI_TINY_H1_DIM],
            v_w1: vec![0.0; PI_TINY_IN_DIM * PI_TINY_H1_DIM],
            m_b1: [0.0; PI_TINY_H1_DIM],
            v_b1: [0.0; PI_TINY_H1_DIM],
            m_w2: vec![0.0; PI_TINY_H1_DIM * PI_TINY_H2_DIM],
            v_w2: vec![0.0; PI_TINY_H1_DIM * PI_TINY_H2_DIM],
            m_b2: [0.0; PI_TINY_H2_DIM],
            v_b2: [0.0; PI_TINY_H2_DIM],
            m_w3: vec![0.0; PI_TINY_H2_DIM * PI_TINY_OUT_DIM],
            v_w3: vec![0.0; PI_TINY_H2_DIM * PI_TINY_OUT_DIM],
            m_b3: [0.0; PI_TINY_OUT_DIM],
            v_b3: [0.0; PI_TINY_OUT_DIM],
        }
    }

    fn step(&mut self, model: &mut PiTiny, grads: &PiTinyGrads, lr: f32, weight_decay: f32) {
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
    }
}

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

fn sample_distill_task(
    teacher: &AfterstateNnue,
    cfg: &DistillPiV2Config,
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
        let acc = teacher.prepare_static(&ctx);
        let st = ExpertState::initial(&t.spec);
        let sec_cost = speed_pref_to_lambda(t.step_cost_u) / 2.5;
        let mut leaves = 0u64;
        let (_, vp) = eval_state_1ply_best_with_max_steps(
            teacher,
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
        v.max(0.12) * (1.0 - v)
    };

    if score_task(&t2) > score_task(&t1) {
        t2
    } else {
        t1
    }
}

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

/// Collect exact 1-ply / 2-ply Afterstate Q-distillation samples from one self-play game.
fn collect_distill_game(
    teacher: &AfterstateNnue,
    cfg: &DistillPiV2Config,
    game_seed: u64,
    out: &mut FlatDistillDataset,
) {
    let mut rng = FastRng::new(game_seed);
    let task = sample_distill_task(teacher, cfg, &mut rng);
    let spec = &task.spec;
    let v_ctx = AfterstateStaticContext::new(
        spec,
        task.quality_tiers,
        task.utility_weights,
        task.step_cost_u,
        task.horizon_limit.is_some(),
    );
    let v_acc = teacher.prepare_static(&v_ctx);
    let pi_ctx = StaticFeatureContextV2::new(
        spec,
        task.quality_tiers,
        task.utility_weights,
        task.step_cost_u,
        task.horizon_limit.is_some(),
    );
    let sec_cost = speed_pref_to_lambda(task.step_cost_u) / 2.5;
    let max_steps_u16 = cfg.max_steps.min(u16::MAX as usize).max(1) as u16;
    let temp = cfg.temperature.max(1e-3);

    let (mut state, mut h_rem) = if rng.next_f32() < cfg.random_start_prob {
        generate_random_start_state(&task, &v_ctx, &mut rng)
    } else {
        (ExpertState::initial(spec), task.horizon_limit)
    };

    let mut actions = [ExpertAction::BasicSynthesis; EXPERT_ACTION_COUNT];
    let mut valid_acts = [ExpertAction::BasicSynthesis; EXPERT_ACTION_COUNT];
    let mut q_scores = [0.0f32; EXPERT_ACTION_COUNT];
    let mut steps = 0usize;
    let mut zero_streak = 0u8;
    let mut leaf_evals = 0u64;

    while !state.is_terminal(spec) {
        if h_rem == Some(0) || steps >= cfg.max_steps {
            break;
        }
        let n = filter_legal_actions_into(&state, spec, &v_ctx, h_rem, false, &mut actions);
        if n == 0 {
            break;
        }
        let mut m = 0usize;
        for &a in &actions[..n] {
            if zero_streak >= 2 && is_zero_step_free_action(a) {
                continue;
            }
            valid_acts[m] = a;
            m += 1;
        }
        if m == 0 {
            break;
        }

        let use_two_ply = m > 1 && rng.next_f32() < cfg.two_ply_prob;
        let mut best_i = 0usize;
        let mut best_q = f32::NEG_INFINITY;

        for i in 0..m {
            let a = valid_acts[i];
            let vp = if use_two_ply {
                eval_action_2ply_with_max_steps(
                    teacher,
                    &v_acc,
                    &state,
                    spec,
                    &v_ctx,
                    a,
                    sec_cost,
                    h_rem,
                    zero_streak,
                    max_steps_u16,
                    &mut leaf_evals,
                )
            } else {
                eval_action_1ply_with_max_steps(
                    teacher,
                    &v_acc,
                    &state,
                    spec,
                    &v_ctx,
                    a,
                    sec_cost,
                    h_rem,
                    zero_streak,
                    max_steps_u16,
                    &mut leaf_evals,
                )
            };
            let sc = vp.score(sec_cost);
            q_scores[i] = sc;
            if sc > best_q {
                best_q = sc;
                best_i = i;
            }
        }

        // Record non-trivial decision states (m >= 2)
        if m >= 2 && best_q.is_finite() {
            let mut legal_bits = 0u64;
            let mut target_probs = [0.0f32; PI_TINY_OUT_DIM];
            let mut sum_e = 0.0f32;
            for i in 0..m {
                let a_idx = action_index(valid_acts[i]);
                legal_bits |= 1u64 << a_idx;
                let e = ((q_scores[i] - best_q) / temp).clamp(-40.0, 0.0).exp();
                target_probs[a_idx] = e;
                sum_e += e;
            }
            if sum_e > 1e-12 && sum_e.is_finite() {
                let inv = 1.0 / sum_e;
                for i in 0..m {
                    target_probs[action_index(valid_acts[i])] *= inv;
                }
                let sp = pi_ctx.encode_state_sparse(&state, h_rem);
                let feat_start = out.indices.len() as u32;
                out.indices.extend_from_slice(sp.indices());
                out.weights.extend_from_slice(sp.weights());
                out.samples.push(DistillSampleRef {
                    feat_start,
                    feat_len: sp.len() as u16,
                    is_two_ply: use_two_ply,
                    legal_mask_bits: legal_bits,
                    target_probs,
                    best_action_idx: action_index(valid_acts[best_i]) as u8,
                });
            }
        }

        // Rollout step: follow teacher greedy move with small epsilon exploration for state diversity
        let chosen = if m > 1 && rng.next_f32() < cfg.explore_eps {
            valid_acts[rng.gen_usize(m)]
        } else {
            valid_acts[best_i]
        };

        steps += 1;
        if is_zero_step_free_action(chosen) {
            zero_streak += 1;
            let Some(ns) = apply_zero_step_free_action(&state, spec, chosen) else {
                break;
            };
            state = ns;
            continue;
        }
        zero_streak = 0;
        if chosen.advances_step() {
            h_rem = h_rem.map(|h| h.saturating_sub(1));
        }
        let sr = f32::from(ExpertSim::success_rate(&state, chosen)) / 100.0;
        let succ = sr >= 1.0 || rng.next_f32() < sr;
        let next_cond = spec
            .conditions
            .sample_next_for_action(&state, chosen, rng.next_f32());
        let Some(ns) =
            ExpertSim::apply_step(&state, spec, chosen, succ, next_cond).map(|o| o.next_state)
        else {
            break;
        };
        state = ns;
    }
}

fn eval_dataset_kl_and_top1(
    model: &PiTiny,
    ds: &FlatDistillDataset,
    sample_idxs: &[usize],
) -> (f32, f32) {
    if sample_idxs.is_empty() {
        return (0.0, 0.0);
    }
    let (kl_sum, top1_hits) = sample_idxs
        .par_iter()
        .map(|&si| {
            let s = &ds.samples[si];
            let (f_idx, f_w) = ds.sample_features(s);
            let cache = model.forward_train_sparse(f_idx, f_w);
            let mask = unpack_legal_mask(s.legal_mask_bits);
            let (kl, _) =
                PiTiny::compute_masked_kl_loss_and_grad(&cache.logits, &mask, &s.target_probs);
            let mut pred_best = 0usize;
            let mut pred_max = f32::NEG_INFINITY;
            for (i, (&is_legal, &logit)) in mask.iter().zip(cache.logits.iter()).enumerate() {
                if is_legal && logit > pred_max {
                    pred_max = logit;
                    pred_best = i;
                }
            }
            let hit = u64::from(pred_best == usize::from(s.best_action_idx));
            (f64::from(kl), hit)
        })
        .reduce(|| (0.0f64, 0u64), |a, b| (a.0 + b.0, a.1 + b.1));
    let n = sample_idxs.len() as f64;
    ((kl_sum / n) as f32, (top1_hits as f64 / n) as f32)
}

/// Execute end-to-end pure-CPU Route 4 policy distillation (`distill-pi-v2`).
pub fn run_distill_pi_v2(cfg: &DistillPiV2Config) -> Result<DistillPiV2Summary, String> {
    let t0 = Instant::now();
    let teacher = AfterstateNnue::load_from_file(&cfg.value_model_path)?;
    let mut model = if let Some(init_path) = cfg.init_policy.as_deref() {
        let src = PiTiny::load_from_file(init_path)?;
        if src.effective_feature_blocks() == features_v2_blocks() {
            src
        } else {
            let mut dst = PiTiny::new_random(cfg.seed);
            let rep = dst.warm_start_from_named_blocks(&src);
            println!(
                "[distill-pi-v2 warm-start] migrated {} -> copied_dims={} zero_init_dims={} copied_blocks={} zero_init_blocks={}",
                init_path.display(),
                rep.copied_dims,
                rep.zero_init_dims,
                rep.copied_blocks.len(),
                rep.zero_init_blocks.len(),
            );
            dst
        }
    } else {
        PiTiny::new_random(cfg.seed)
    };

    let threads = cfg.num_threads.clamp(1, 64);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .map_err(|e| format!("build distill rayon pool: {e}"))?;

    let games = cfg.games.max(1);
    println!(
        "[distill-pi-v2] teacher={} ({}d h2={} act={}) | games={} epochs={} bs={} T={:.3} two_ply={:.0}% threads={}",
        cfg.value_model_path.display(),
        teacher.in_dim,
        teacher.h2_dim,
        teacher.activation.name(),
        games,
        cfg.epochs,
        cfg.batch_size,
        cfg.temperature,
        cfg.two_ply_prob * 100.0,
        threads,
    );

    // 1. Multi-threaded CPU sampling over zero-leakage curriculum_v1
    let t_samp = Instant::now();
    let (train_ds, val_ds) = pool.install(|| {
        (0..games)
            .into_par_iter()
            .fold(
                || (FlatDistillDataset::new(), FlatDistillDataset::new()),
                |mut acc, g_idx| {
                    let g_seed = cfg
                        .seed
                        .wrapping_add((g_idx as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                    // Deterministic 5% game-level holdout (when games >= 20)
                    let is_val = games >= 20 && (g_idx % 20 == 0);
                    let dst = if is_val { &mut acc.1 } else { &mut acc.0 };
                    collect_distill_game(&teacher, cfg, g_seed, dst);
                    acc
                },
            )
            .reduce(
                || (FlatDistillDataset::new(), FlatDistillDataset::new()),
                |mut a, b| {
                    a.0.extend_from(b.0);
                    a.1.extend_from(b.1);
                    a
                },
            )
    });
    let sampling_secs = t_samp.elapsed().as_secs_f64();

    let n_train = train_ds.samples.len();
    let n_val = val_ds.samples.len();
    let total_samples = n_train + n_val;
    if n_train == 0 {
        return Err("distill-pi-v2 collected 0 training samples".to_string());
    }
    let two_ply_samples = train_ds.samples.iter().filter(|s| s.is_two_ply).count()
        + val_ds.samples.iter().filter(|s| s.is_two_ply).count();
    println!(
        "[distill-pi-v2] sampled {} games -> {} train + {} val samples ({:.1}% 2-ply) in {:.2}s ({:.0} samples/s)",
        games,
        n_train,
        n_val,
        (two_ply_samples as f64 / total_samples.max(1) as f64) * 100.0,
        sampling_secs,
        total_samples as f64 / sampling_secs.max(1e-6),
    );

    // 2. Rayon-parallel minibatch AdamW KL training with linear warmup + cosine LR decay
    let t_train = Instant::now();
    let epochs = cfg.epochs.max(1);
    let bs = cfg.batch_size.clamp(16, n_train);
    let steps_per_epoch = n_train.div_ceil(bs);
    let total_steps = (epochs * steps_per_epoch).max(1);
    let warmup_steps = ((total_steps as f32) * 0.05).round() as usize;

    let mut adam = PiAdamWState::new();
    let mut order: Vec<usize> = (0..n_train).collect();
    let val_order: Vec<usize> = (0..n_val).collect();
    let mut shuffle_rng = FastRng::new(cfg.seed ^ 0x517C_C1B7_2722_0A95);
    let mut epochs_log = Vec::with_capacity(epochs);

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

    let mut global_step = 0usize;
    let mut last_kl = 0.0f32;

    for ep in 0..epochs {
        // Fisher-Yates shuffle
        for i in (1..order.len()).rev() {
            let j = shuffle_rng.gen_usize(i + 1);
            order.swap(i, j);
        }

        let mut ep_kl_sum = 0.0f64;
        let mut ep_top1_hits = 0u64;
        let mut ep_gnorm_sum = 0.0f64;
        let mut ep_steps = 0usize;
        let mut ep_lr = cfg.lr_start;

        for chunk in order.chunks(bs) {
            let lr = if warmup_steps > 0 && global_step < warmup_steps {
                let wf = (global_step + 1) as f32 / warmup_steps as f32;
                cfg.lr_start * (0.1 + 0.9 * wf)
            } else {
                let decay_steps = total_steps.saturating_sub(warmup_steps).max(1);
                let prog = (global_step.saturating_sub(warmup_steps) as f32 / decay_steps as f32)
                    .clamp(0.0, 1.0);
                let cos_f = 0.5 * (1.0 + (std::f32::consts::PI * prog).cos());
                cfg.lr_end + (cfg.lr_start - cfg.lr_end) * cos_f
            };
            ep_lr = lr;

            // Parallel forward + backward over minibatch using Rayon fold/reduce
            let (mut batch_grads, batch_kl, batch_hits) = pool.install(|| {
                let sub_chunk = (chunk.len() / (threads * 2).max(1)).max(16);
                chunk
                    .par_chunks(sub_chunk)
                    .fold(
                        || (PiTinyGrads::zeros(), 0.0f64, 0u64),
                        |(mut g, mut kl_s, mut hits), sub| {
                            for &si in sub {
                                let s = &train_ds.samples[si];
                                let (f_idx, f_w) = train_ds.sample_features(s);
                                let cache = model.forward_train_sparse(f_idx, f_w);
                                let mask = unpack_legal_mask(s.legal_mask_bits);
                                let (kl, d_logits) = PiTiny::compute_masked_kl_loss_and_grad(
                                    &cache.logits,
                                    &mask,
                                    &s.target_probs,
                                );
                                kl_s += f64::from(kl);
                                let mut pred_best = 0usize;
                                let mut pred_max = f32::NEG_INFINITY;
                                for (i, (&is_legal, &logit)) in
                                    mask.iter().zip(cache.logits.iter()).enumerate()
                                {
                                    if is_legal && logit > pred_max {
                                        pred_max = logit;
                                        pred_best = i;
                                    }
                                }
                                if pred_best == usize::from(s.best_action_idx) {
                                    hits += 1;
                                }
                                model.backward_accumulate_sparse(
                                    f_idx, f_w, &cache, &d_logits, &mut g,
                                );
                            }
                            (g, kl_s, hits)
                        },
                    )
                    .reduce(
                        || (PiTinyGrads::zeros(), 0.0f64, 0u64),
                        |mut a, b| {
                            a.0.add_assign(&b.0);
                            (a.0, a.1 + b.1, a.2 + b.2)
                        },
                    )
            });

            let inv_bs = 1.0 / chunk.len() as f32;
            batch_grads.scale(inv_bs);
            let gnorm = batch_grads.l2_norm();
            if !gnorm.is_finite() {
                return Err(format!(
                    "non-finite gradient norm detected at epoch {} step {}",
                    ep + 1,
                    global_step + 1
                ));
            }
            if cfg.grad_clip_norm > 0.0 && gnorm > cfg.grad_clip_norm {
                batch_grads.scale(cfg.grad_clip_norm / gnorm);
            }

            adam.step(&mut model, &batch_grads, lr, cfg.weight_decay);
            ep_kl_sum += batch_kl;
            ep_top1_hits += batch_hits;
            ep_gnorm_sum += f64::from(gnorm);
            ep_steps += 1;
            global_step += 1;
        }

        let train_kl = (ep_kl_sum / n_train as f64) as f32;
        let train_top1 = (ep_top1_hits as f64 / n_train as f64) as f32;
        let (val_kl, val_top1) = if n_val > 0 {
            pool.install(|| eval_dataset_kl_and_top1(&model, &val_ds, &val_order))
        } else {
            (train_kl, train_top1)
        };
        if !train_kl.is_finite() || !val_kl.is_finite() {
            return Err(format!("non-finite KL loss at epoch {}", ep + 1));
        }
        last_kl = val_kl;

        let metrics = DistillEpochMetrics {
            epoch: ep + 1,
            lr: ep_lr,
            train_kl,
            train_top1,
            val_kl,
            val_top1,
            grad_norm: (ep_gnorm_sum / ep_steps.max(1) as f64) as f32,
            steps: ep_steps,
            elapsed_secs: t0.elapsed().as_secs_f64(),
        };

        if let Some(f) = metrics_file.as_mut()
            && let Ok(line) = serde_json::to_string(&metrics)
        {
            let _ = writeln!(f, "{line}");
        }
        println!(
            "[distill-pi-v2 ep {:>2}/{}] lr={:.2e} | train_kl={:.4} top1={:.1}% | val_kl={:.4} top1={:.1}% | gnorm={:.3} | {:.1}s",
            metrics.epoch,
            epochs,
            metrics.lr,
            metrics.train_kl,
            metrics.train_top1 * 100.0,
            metrics.val_kl,
            metrics.val_top1 * 100.0,
            metrics.grad_norm,
            metrics.elapsed_secs,
        );
        epochs_log.push(metrics);
    }

    let train_secs = t_train.elapsed().as_secs_f64();
    model.metadata.games_sampled = games;
    model.metadata.samples_collected = total_samples;
    model.metadata.epochs = epochs;
    model.metadata.temperature = cfg.temperature;
    model.metadata.two_ply_prob = cfg.two_ply_prob;
    model.metadata.final_kl = last_kl;
    model.metadata.seed = cfg.seed;
    model.metadata.value_teacher = cfg
        .value_model_path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    model.metadata.note = format!(
        "route4-phase0 PiTiny games={} samples={} epochs={} T={:.3} two_ply={:.2}",
        games, total_samples, epochs, cfg.temperature, cfg.two_ply_prob
    );
    model.save_to_file(&cfg.output_path)?;

    Ok(DistillPiV2Summary {
        model,
        epochs_log,
        games_sampled: games,
        total_samples,
        two_ply_samples,
        sampling_secs,
        train_secs,
        wall_secs: t0.elapsed().as_secs_f64(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use craft_rl::{AfterstateActivation, AfterstateFeatureVersion, NNUE_H2_DIM_V21};

    #[test]
    fn distill_pi_v2_tiny_smoke_decreases_kl_in_tempdir() {
        let dir = tempfile::tempdir().expect("tempdir");
        let v_path = dir.path().join("teacher.axv2");
        let pi_path = dir.path().join("pi_tiny.pxv2");
        let metrics_path = dir.path().join("metrics.jsonl");

        let teacher = AfterstateNnue::new_random_with_config(
            AfterstateFeatureVersion::V2_1,
            NNUE_H2_DIM_V21,
            AfterstateActivation::LeakyRelu,
            4242,
        );
        teacher.save_to_file(&v_path).expect("save teacher");

        let cfg = DistillPiV2Config {
            value_model_path: v_path,
            games: 24,
            epochs: 4,
            batch_size: 32,
            temperature: 0.03,
            two_ply_prob: 0.25,
            num_threads: 2,
            seed: 2027,
            output_path: pi_path.clone(),
            metrics_path: Some(metrics_path.clone()),
            ..DistillPiV2Config::default()
        };

        let summary = run_distill_pi_v2(&cfg).expect("distill smoke succeeds");
        assert!(summary.total_samples > 20);
        assert!(summary.two_ply_samples > 0);
        assert_eq!(summary.epochs_log.len(), 4);
        assert!(summary.epochs_log.last().unwrap().train_kl < summary.epochs_log[0].train_kl);
        assert!(pi_path.exists());
        assert!(metrics_path.exists());

        let reloaded = PiTiny::load_from_file(&pi_path).expect("reload pxv2");
        assert_eq!(reloaded.metadata.games_sampled, 24);
        assert_eq!(reloaded.metadata.epochs, 4);
    }
}
