#![forbid(unsafe_code)]

use std::cell::RefCell;
use std::collections::VecDeque;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::env::{MAX_EPISODE_STEPS, sample_next_state};
use crate::eval::{
    build_thread_pool, evaluate_gumbel, evaluate_pure, is_dominated_ssh_overlap,
    measure_pure_policy_latency_us,
};
use crate::features::{
    EXPECTED_STEPS_SCALE, FEATURE_DIM_V5, NUM_ACTIONS, NUM_ACTIONS_V5, action_index,
    encode_features_v5, legal_action_mask,
};
use crate::metrics::{BucketSummary, StepCostMode, summarize_bucket};
use crate::nn::{
    AdamW, BatchBackwardScratch, BatchForwardCache, BatchInferScratch, MlpPolicyValue,
    NUM_VALUE_HEADS_V5, ResMlp, bce_with_logits_loss_and_grad, huber_sigmoid_loss_and_grad,
    masked_log_softmax,
};
use crate::puct::{GumbelConfig, GumbelInteriorSelection, gumbel_puct_search_v5};
use crate::rng::FastRng;
use crate::sim::{CalibratedOrbModel, ExpertAction, ExpertState};
use crate::universal::{
    BenchmarkTrack, UniversalTask, build_validation_suite, calibrate_suite_orb_model,
    maybe_calibrate_training_task, sample_distill_task, waterway_1523_spec_with_splendorous,
};

#[derive(Debug, Clone)]
pub(crate) struct AzSample {
    pub(crate) features: [f32; FEATURE_DIM_V5],
    pub(crate) mask: [bool; NUM_ACTIONS],
    pub(crate) target_policy: [f32; NUM_ACTIONS],
    pub(crate) target_u_raw: f32,
    pub(crate) target_comp: f32,
    pub(crate) target_full: f32,
    pub(crate) target_steps_norm: f32,
    pub(crate) policy_weight: f32,
    pub(crate) step_cost_u: f32,
}

#[derive(Default)]
struct TrainWorkspace {
    cache: BatchForwardCache,
    scratch: BatchBackwardScratch,
    anc_x: Vec<f32>,
    anc_pol: Vec<f32>,
    anc_val: Vec<f32>,
    anc_scratch: BatchInferScratch,
    d_policy: Vec<f32>,
    d_value: Vec<f32>,
}

thread_local! {
    static TRAIN_WS: RefCell<TrainWorkspace> = RefCell::new(TrainWorkspace::default());
}

static GRAD_POOL: Mutex<Vec<ResMlp>> = Mutex::new(Vec::new());

fn with_ws<R>(f: impl FnOnce(&mut TrainWorkspace) -> R) -> R {
    TRAIN_WS.with(|cell| f(&mut cell.borrow_mut()))
}

fn checkout_grads(model: &ResMlp, count: usize) -> Vec<ResMlp> {
    let mut slots = GRAD_POOL
        .lock()
        .map(|mut g| std::mem::take(&mut *g))
        .unwrap_or_default();
    let matches = slots.first().is_some_and(|m| {
        m.feature_dim == model.feature_dim
            && m.hidden_dim == model.hidden_dim
            && m.blocks.len() == model.blocks.len()
            && m.num_actions == model.num_actions
            && m.num_value_heads == model.num_value_heads
    });
    if !matches {
        slots.clear();
    }
    while slots.len() < count {
        slots.push(model.zeros_like());
    }
    slots
}

fn return_grads(slots: Vec<ResMlp>) {
    if let Ok(mut g) = GRAD_POOL.lock() {
        *g = slots;
    }
}

fn reduce_grads(slots: &mut [ResMlp]) {
    if slots.len() <= 1 {
        return;
    }
    if slots.len() == 2 {
        let (l, r) = slots.split_at_mut(1);
        l[0].add_assign(&r[0]);
        return;
    }
    let mid = slots.len() / 2;
    let (l, r) = slots.split_at_mut(mid);
    rayon::join(|| reduce_grads(l), || reduce_grads(r));
    l[0].add_assign(&r[0]);
}

#[inline]
fn cosine_schedule(start: f32, end: f32, step: usize, total_steps: usize) -> f32 {
    if total_steps <= 1 {
        return end;
    }
    let frac = (step as f32 / (total_steps - 1) as f32).clamp(0.0, 1.0);
    let cos = 0.5 * (1.0 + (std::f32::consts::PI * frac).cos());
    end + (start - end) * cos
}

/// Configuration for the `EXPV v5` Gumbel AlphaZero training pipeline.
///
/// Supports cold-start training from random initialization (`init_weights_path: None`)
/// as well as optional warm-start / Net2WiderNet widening from an existing `EXPV v5`
/// checkpoint (`init_weights_path: Some(path)`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainConfig {
    pub num_threads: usize,
    pub seed: u64,
    /// Optional warm-start `EXPV v5` checkpoint; `None` starts from scratch.
    pub init_weights_path: Option<PathBuf>,
    pub output_path: PathBuf,
    pub metrics_path: PathBuf,
    pub target_hidden: usize,
    pub target_blocks: usize,
    pub widen_noise: f32,
    /// Phase 1 warm-start teacher alignment (only used when `init_weights_path` is `Some`).
    pub align_episodes: usize,
    pub align_epochs: usize,
    pub align_lr_start: f32,
    pub align_lr_end: f32,
    /// Phase 2 mixed DR + Gumbel AlphaZero self-play.
    pub orb_cal_mix: f32,
    pub iters: usize,
    pub episodes_per_iter: usize,
    pub sims_start: u32,
    pub sims_end: u32,
    pub gumbel_m: usize,
    pub gumbel_c_scale: f32,
    pub lr_start: f32,
    pub lr_end: f32,
    pub sgd_steps_per_iter: usize,
    pub batch_size: usize,
    pub replay_cap: usize,
    pub anchor_kl_coef: f32,
    pub ent_start: f32,
    pub ent_end: f32,
    pub hard_replay_frac: f32,
    pub waterway_hard_frac: f32,
    pub eval_interval: usize,
    pub search_eval_sims: u32,
    /// Phase 3 frozen-trunk value head calibration episodes (`0` disables Phase 3).
    pub cal_episodes: usize,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            num_threads: 12,
            seed: 2026_1225,
            init_weights_path: None,
            output_path: PathBuf::from("artifacts/train/craft-rl.bin"),
            metrics_path: PathBuf::from("artifacts/train/train_metrics.jsonl"),
            target_hidden: 192,
            target_blocks: 3,
            widen_noise: 2e-3,
            align_episodes: 4500,
            align_epochs: 6,
            align_lr_start: 8.0e-4,
            align_lr_end: 1.0e-4,
            orb_cal_mix: 0.65,
            iters: 48,
            episodes_per_iter: 192,
            sims_start: 192,
            sims_end: 384,
            gumbel_m: 8,
            gumbel_c_scale: 0.12,
            lr_start: 3.0e-5,
            lr_end: 5.0e-6,
            sgd_steps_per_iter: 24,
            batch_size: 512,
            replay_cap: 180_000,
            anchor_kl_coef: 0.04,
            ent_start: 2.5e-4,
            ent_end: 0.0,
            hard_replay_frac: 0.08,
            waterway_hard_frac: 0.14,
            eval_interval: 4,
            search_eval_sims: 128,
            cal_episodes: 6000,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct TrainMetricRecord {
    iter: usize,
    elapsed_secs: f64,
    sp_secs: f64,
    iter_sims: u64,
    cumulative_sims: u64,
    sims_per_step: u32,
    lr: f32,
    replay_size: usize,
    policy_ce_loss: f32,
    u_raw_loss: f32,
    e_steps_loss: f32,
    entropy: f32,
    sp_comp: f32,
    sp_full: f32,
    sp_util: f32,
    sp_steps: f32,
    cal_pure_u00: f32,
    cal_pure_u05: f32,
    cal_pure_u10: f32,
    orig_pure_u00: f32,
    orig_pure_u05: f32,
    cal_sh_u00: f32,
    cal_sh_u05: f32,
    orig_sh_u05: f32,
    cal_u_mae: f32,
    cal_u_bias: f32,
    cal_s_mae: f32,
    composite_score: f32,
    used_ema: bool,
    is_new_best: bool,
}

#[inline]
fn sample_step_cost_u(rng: &mut FastRng) -> f32 {
    let p = rng.next_f32();
    if p < 0.22 {
        0.0
    } else if p < 0.42 {
        0.5
    } else if p < 0.56 {
        1.0
    } else {
        rng.next_f32()
    }
}

fn sample_waterway_hard(rng: &mut FastRng) -> UniversalTask {
    let specialist = rng.next_f32() < 0.25;
    let splend = rng.next_f32() < 0.50;
    let is_nofood = !specialist && rng.next_f32() < 0.55;
    let (cp, ctrl, track) = if is_nofood {
        let cp = rng.gen_range_i32(656, 682) as u16;
        let ctrl = rng.gen_range_i32(5480, 5580) as u16;
        let trk = if splend {
            BenchmarkTrack::Track2dWaterway1523SplendNonSpec664
        } else {
            BenchmarkTrack::Track2bWaterway1523NonSpec664
        };
        (cp, ctrl, trk)
    } else {
        let cp = rng.gen_range_i32(745, 780) as u16;
        let ctrl = rng.gen_range_i32(5580, 5680) as u16;
        let trk = match (specialist, splend) {
            (true, false) => BenchmarkTrack::Track2aWaterway1523Spec,
            (false, false) => BenchmarkTrack::Track2bWaterway1523NonSpec764,
            (true, true) => BenchmarkTrack::Track2dWaterway1523SplendSpec,
            (false, true) => BenchmarkTrack::Track2dWaterway1523SplendNonSpec764,
        };
        (cp, ctrl, trk)
    };
    let spec = waterway_1523_spec_with_splendorous(specialist, cp, ctrl, splend);
    UniversalTask {
        spec,
        quality_tiers: [31500, 31500, 31500],
        utility_weights: crate::features::UtilityWeights::hard_threshold(),
        track,
    }
}

fn collect_alignment_states(
    teacher: &ResMlp,
    num_episodes: usize,
    orb_cal_mix: f32,
    cal: &CalibratedOrbModel,
    seed: u64,
) -> Vec<([f32; FEATURE_DIM_V5], [bool; NUM_ACTIONS])> {
    let eval = MlpPolicyValue::new(teacher.clone());
    let ep_states: Vec<Vec<([f32; FEATURE_DIM_V5], [bool; NUM_ACTIONS])>> = (0..num_episodes)
        .into_par_iter()
        .map(|ep_i| {
            let mut rng =
                FastRng::new(seed.wrapping_add((ep_i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
            let raw_task = if rng.next_f32() < 0.20 {
                sample_waterway_hard(&mut rng)
            } else {
                sample_distill_task(&mut rng)
            };
            let task = maybe_calibrate_training_task(raw_task, orb_cal_mix, cal, &mut rng);
            let u_cond = sample_step_cost_u(&mut rng);
            let greedy = rng.next_f32() < 0.55;
            let mut state = ExpertState::initial(&task.spec);
            let mut out = Vec::with_capacity(52);
            let mut step = 0usize;
            while !state.is_terminal(&task.spec) && step < MAX_EPISODE_STEPS {
                let mask = legal_action_mask(&state, &task.spec);
                if !mask.iter().any(|&b| b) {
                    break;
                }
                let f = encode_features_v5(
                    &state,
                    &task.spec,
                    task.quality_tiers,
                    task.utility_weights,
                    u_cond,
                );
                let (mut logits, _) = eval.model.forward_infer(&f);
                let act_idx = if greedy {
                    let mut best_i = 0usize;
                    let mut best_l = f32::NEG_INFINITY;
                    for i in 0..NUM_ACTIONS {
                        if mask[i] && logits[i] > best_l {
                            best_l = logits[i];
                            best_i = i;
                        }
                    }
                    best_i
                } else {
                    for l in &mut logits {
                        *l /= 1.15;
                    }
                    let (probs, _) = masked_log_softmax(&logits, &mask);
                    rng.sample_categorical(&probs)
                };
                out.push((f, mask));
                let act = ExpertAction::ALL[act_idx];
                let Some(next) = sample_next_state(&state, &task.spec, act, &mut rng) else {
                    break;
                };
                state = next;
                step += 1;
            }
            out
        })
        .collect();
    let total: usize = ep_states.iter().map(Vec::len).sum();
    let mut all = Vec::with_capacity(total);
    for v in ep_states {
        all.extend(v);
    }
    all
}

fn align_chunk_grads(
    student: &ResMlp,
    teacher: &ResMlp,
    chunk: &[&([f32; FEATURE_DIM_V5], [bool; NUM_ACTIONS])],
    grads: &mut ResMlp,
) -> (f64, f64) {
    let bs = chunk.len();
    if bs == 0 {
        return (0.0, 0.0);
    }
    with_ws(|ws| {
        let d = student.feature_dim;
        let na = student.num_actions;
        let nv = student.num_value_heads;
        ws.cache
            .ensure_shape(bs, d, student.hidden_dim, student.blocks.len(), na, nv);
        ws.anc_x.resize(bs * d, 0.0);
        for (b, (f, _)) in chunk.iter().enumerate() {
            ws.cache.x[b * d..(b + 1) * d].copy_from_slice(&f[..d]);
            ws.anc_x[b * d..(b + 1) * d].copy_from_slice(&f[..d]);
        }
        student.forward_train_batch(&mut ws.cache, &mut ws.scratch);

        ws.anc_pol.resize(bs * na, 0.0);
        ws.anc_val.resize(bs * nv, 0.0);
        teacher.forward_infer_batch(
            &ws.anc_x,
            bs,
            &mut ws.anc_pol,
            &mut ws.anc_val,
            &mut ws.anc_scratch,
        );

        ws.d_policy.resize(bs * na, 0.0);
        ws.d_value.resize(bs * nv, 0.0);

        let mut kl_sum = 0.0f64;
        let mut val_sum = 0.0f64;
        for (b, (_, mask)) in chunk.iter().enumerate() {
            let mut s_logits = [f32::NEG_INFINITY; NUM_ACTIONS];
            let mut t_logits = [f32::NEG_INFINITY; NUM_ACTIONS];
            s_logits[..na].copy_from_slice(&ws.cache.policy_logits[b * na..(b + 1) * na]);
            t_logits[..na].copy_from_slice(&ws.anc_pol[b * na..(b + 1) * na]);
            let (sp, s_lp) = masked_log_softmax(&s_logits, mask);
            let (tp, t_lp) = masked_log_softmax(&t_logits, mask);

            let dp_row = &mut ws.d_policy[b * na..(b + 1) * na];
            let mut kl = 0.0f32;
            for i in 0..na {
                if mask[i] {
                    if tp[i] > 1e-12 {
                        kl += tp[i] * (t_lp[i] - s_lp[i]);
                    }
                    dp_row[i] = sp[i] - tp[i];
                } else {
                    dp_row[i] = 0.0;
                }
            }
            kl_sum += f64::from(kl.max(0.0));

            let vl = &ws.cache.value_logits[b * nv..(b + 1) * nv];
            let tv = &ws.anc_val[b * nv..(b + 1) * nv];
            let (l0, g0) = bce_with_logits_loss_and_grad(vl[0], tv[0].clamp(1e-5, 1.0 - 1e-5));
            let (_l1, g1) = bce_with_logits_loss_and_grad(vl[1], tv[1].clamp(1e-5, 1.0 - 1e-5));
            let (_l2, g2) = bce_with_logits_loss_and_grad(vl[2], tv[2].clamp(1e-5, 1.0 - 1e-5));
            let (l3, g3) = huber_sigmoid_loss_and_grad(vl[3], tv[3].clamp(0.0, 1.0), 0.10);
            val_sum += f64::from(l0 + l3);
            let dv_row = &mut ws.d_value[b * nv..(b + 1) * nv];
            dv_row[0] = 1.5 * g0;
            dv_row[1] = 0.5 * g1;
            dv_row[2] = 0.5 * g2;
            dv_row[3] = 12.0 * g3;
        }
        student.backward_batch(&ws.cache, &ws.d_policy, &ws.d_value, grads, &mut ws.scratch);
        (kl_sum, val_sum)
    })
}

fn align_minibatch_grads(
    student: &ResMlp,
    teacher: &ResMlp,
    batch: &[&([f32; FEATURE_DIM_V5], [bool; NUM_ACTIONS])],
) -> (ResMlp, f32, f32) {
    let n_threads = rayon::current_num_threads().max(1);
    let chunk_size = batch.len().div_ceil(n_threads).max(32);
    let (total_grads, kl, vl) = if batch.len() <= chunk_size || n_threads <= 1 {
        let mut grads = student.zeros_like();
        let (k, v) = align_chunk_grads(student, teacher, batch, &mut grads);
        (grads, k, v)
    } else {
        let num_chunks = batch.len().div_ceil(chunk_size);
        let mut slots = checkout_grads(student, num_chunks);
        let stats: Vec<(f64, f64)> = batch
            .par_chunks(chunk_size)
            .zip(slots[..num_chunks].par_iter_mut())
            .map(|(chunk, g)| {
                g.zero_fill();
                align_chunk_grads(student, teacher, chunk, g)
            })
            .collect();
        reduce_grads(&mut slots[..num_chunks]);
        let mut k = 0.0f64;
        let mut v = 0.0f64;
        for (dk, dv) in stats {
            k += dk;
            v += dv;
        }
        let g = slots.swap_remove(0);
        return_grads(slots);
        (g, k, v)
    };
    let n = batch.len().max(1) as f64;
    (total_grads, (kl / n) as f32, (vl / n) as f32)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn az_chunk_grads(
    model: &ResMlp,
    anchor: Option<&ResMlp>,
    anchor_kl_coef: f32,
    chunk: &[&AzSample],
    vf_u_coef: f32,
    vf_aux_coef: f32,
    vf_steps_coef: f32,
    huber_delta: f32,
    ent_coef: f32,
    grads: &mut ResMlp,
) -> (f64, f64, f64, f64) {
    let bs = chunk.len();
    if bs == 0 {
        return (0.0, 0.0, 0.0, 0.0);
    }
    with_ws(|ws| {
        let d = model.feature_dim;
        let na = model.num_actions;
        let nv = model.num_value_heads;
        ws.cache
            .ensure_shape(bs, d, model.hidden_dim, model.blocks.len(), na, nv);
        for (b, sample) in chunk.iter().enumerate() {
            ws.cache.x[b * d..(b + 1) * d].copy_from_slice(&sample.features[..d]);
        }
        model.forward_train_batch(&mut ws.cache, &mut ws.scratch);

        let use_anc = anchor.is_some() && anchor_kl_coef > 1e-6;
        let anc_na = anchor.map_or(0, |a| a.num_actions);
        if let Some(anc) = anchor
            && use_anc
        {
            let ad = anc.feature_dim;
            ws.anc_x.resize(bs * ad, 0.0);
            for (b, sample) in chunk.iter().enumerate() {
                ws.anc_x[b * ad..(b + 1) * ad].copy_from_slice(&sample.features[..ad]);
            }
            ws.anc_pol.resize(bs * anc.num_actions, 0.0);
            ws.anc_val.resize(bs * anc.num_value_heads, 0.0);
            anc.forward_infer_batch(
                &ws.anc_x,
                bs,
                &mut ws.anc_pol,
                &mut ws.anc_val,
                &mut ws.anc_scratch,
            );
        }

        ws.d_policy.resize(bs * na, 0.0);
        ws.d_value.resize(bs * nv, 0.0);

        let mut pi_loss_sum = 0.0f64;
        let mut u_loss_sum = 0.0f64;
        let mut s_loss_sum = 0.0f64;
        let mut ent_sum = 0.0f64;

        for (b, sample) in chunk.iter().enumerate() {
            let mut pol_logits = [f32::NEG_INFINITY; NUM_ACTIONS];
            pol_logits[..na].copy_from_slice(&ws.cache.policy_logits[b * na..(b + 1) * na]);
            let (probs, log_probs) = masked_log_softmax(&pol_logits, &sample.mask);

            let mut ent = 0.0f32;
            let mut ce = 0.0f32;
            for i in 0..NUM_ACTIONS {
                if sample.mask[i] {
                    let p = probs[i];
                    let q = sample.target_policy[i];
                    if q > 0.0 {
                        ce -= q * log_probs[i];
                    }
                    if p > 1e-12 {
                        ent -= p * log_probs[i];
                    }
                }
            }
            pi_loss_sum += f64::from(sample.policy_weight * ce);
            ent_sum += f64::from(ent);

            let anc_w = if use_anc && sample.policy_weight > 0.0 {
                let one_minus_u = (1.0 - sample.step_cost_u).clamp(0.0, 1.0);
                anchor_kl_coef * one_minus_u * one_minus_u
            } else {
                0.0
            };
            let anchor_probs = if anc_w > 1e-6 {
                let mut anc_logits = [f32::NEG_INFINITY; NUM_ACTIONS];
                anc_logits[..anc_na].copy_from_slice(&ws.anc_pol[b * anc_na..(b + 1) * anc_na]);
                let (ap, _) = masked_log_softmax(&anc_logits, &sample.mask);
                Some(ap)
            } else {
                None
            };

            let dp_row = &mut ws.d_policy[b * na..(b + 1) * na];
            for i in 0..na {
                if sample.mask[i] {
                    let p = probs[i];
                    let q = sample.target_policy[i];
                    let g_ent = if sample.policy_weight > 0.0 && ent_coef > 0.0 && p > 1e-12 {
                        ent_coef * p * (log_probs[i] + ent)
                    } else {
                        0.0
                    };
                    let g_anc = if let Some(ref ap) = anchor_probs {
                        anc_w * (p - ap[i])
                    } else {
                        0.0
                    };
                    dp_row[i] = sample.policy_weight * (p - q) + g_ent + g_anc;
                } else {
                    dp_row[i] = 0.0;
                }
            }

            let vl = &ws.cache.value_logits[b * nv..(b + 1) * nv];
            let (l_u, g_u) =
                bce_with_logits_loss_and_grad(vl[0], sample.target_u_raw.clamp(0.0, 1.0));
            let (_l_c, g_c) = bce_with_logits_loss_and_grad(vl[1], sample.target_comp);
            let (_l_q, g_q) = bce_with_logits_loss_and_grad(vl[2], sample.target_full);
            let (l_s, g_s) = huber_sigmoid_loss_and_grad(
                vl[3],
                sample.target_steps_norm.clamp(0.0, 1.0),
                huber_delta,
            );
            u_loss_sum += f64::from(l_u);
            s_loss_sum += f64::from(l_s);

            let dv_row = &mut ws.d_value[b * nv..(b + 1) * nv];
            dv_row[0] = vf_u_coef * g_u;
            dv_row[1] = vf_aux_coef * g_c;
            dv_row[2] = vf_aux_coef * g_q;
            dv_row[3] = vf_steps_coef * g_s;
        }

        model.backward_batch(&ws.cache, &ws.d_policy, &ws.d_value, grads, &mut ws.scratch);
        (pi_loss_sum, u_loss_sum, s_loss_sum, ent_sum)
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn az_minibatch_grads(
    model: &ResMlp,
    anchor: Option<&ResMlp>,
    anchor_kl_coef: f32,
    batch: &[&AzSample],
    vf_u_coef: f32,
    vf_aux_coef: f32,
    vf_steps_coef: f32,
    huber_delta: f32,
    ent_coef: f32,
) -> (ResMlp, f32, f32, f32, f32) {
    let n_threads = rayon::current_num_threads().max(1);
    let chunk_size = batch.len().div_ceil(n_threads).max(32);
    let (total_grads, pi_l, u_l, s_l, ent) = if batch.len() <= chunk_size || n_threads <= 1 {
        let mut grads = model.zeros_like();
        let (p, u, s, e) = az_chunk_grads(
            model,
            anchor,
            anchor_kl_coef,
            batch,
            vf_u_coef,
            vf_aux_coef,
            vf_steps_coef,
            huber_delta,
            ent_coef,
            &mut grads,
        );
        (grads, p, u, s, e)
    } else {
        let num_chunks = batch.len().div_ceil(chunk_size);
        let mut slots = checkout_grads(model, num_chunks);
        let stats: Vec<(f64, f64, f64, f64)> = batch
            .par_chunks(chunk_size)
            .zip(slots[..num_chunks].par_iter_mut())
            .map(|(chunk, g)| {
                g.zero_fill();
                az_chunk_grads(
                    model,
                    anchor,
                    anchor_kl_coef,
                    chunk,
                    vf_u_coef,
                    vf_aux_coef,
                    vf_steps_coef,
                    huber_delta,
                    ent_coef,
                    g,
                )
            })
            .collect();
        reduce_grads(&mut slots[..num_chunks]);
        let mut p = 0.0f64;
        let mut u = 0.0f64;
        let mut s = 0.0f64;
        let mut e = 0.0f64;
        for (dp, du, ds, de) in stats {
            p += dp;
            u += du;
            s += ds;
            e += de;
        }
        let g = slots.swap_remove(0);
        return_grads(slots);
        (g, p, u, s, e)
    };
    let n = batch.len().max(1) as f64;
    (
        total_grads,
        (pi_l / n) as f32,
        (u_l / n) as f32,
        (s_l / n) as f32,
        (ent / n) as f32,
    )
}

#[allow(clippy::type_complexity)]
pub(crate) fn collect_gumbel_episodes(
    actor_model: &ResMlp,
    hard_pool: &[UniversalTask],
    cfg: &TrainConfig,
    cal: &CalibratedOrbModel,
    iter_idx: usize,
    sims_per_step: u32,
) -> (Vec<AzSample>, Vec<UniversalTask>, f32, f32, f32, f32, u64) {
    let eval = MlpPolicyValue::new(actor_model.clone());
    let ep_results: Vec<(
        Vec<AzSample>,
        Option<UniversalTask>,
        bool,
        bool,
        f32,
        usize,
        u64,
    )> = (0..cfg.episodes_per_iter)
        .into_par_iter()
        .map(|ep_i| {
            let ep_seed = cfg.seed.wrapping_add(
                ((iter_idx as u64) * 131_071 + ep_i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
            );
            let mut rng = FastRng::new(ep_seed);

            let (task, is_hard) = if !hard_pool.is_empty() && rng.next_f32() < cfg.hard_replay_frac
            {
                (hard_pool[rng.gen_usize(hard_pool.len())].clone(), true)
            } else {
                let raw = if rng.next_f32() < cfg.waterway_hard_frac {
                    sample_waterway_hard(&mut rng)
                } else {
                    sample_distill_task(&mut rng)
                };
                (
                    maybe_calibrate_training_task(raw, cfg.orb_cal_mix, cal, &mut rng),
                    false,
                )
            };

            let u_cond = sample_step_cost_u(&mut rng);
            let u_search = u_cond.max(0.15);
            let mut state = ExpertState::initial(&task.spec);

            let mut traj_features = Vec::with_capacity(56);
            let mut traj_masks = Vec::with_capacity(56);
            let mut traj_policies = Vec::with_capacity(56);
            let mut traj_deltas = Vec::with_capacity(56);

            let ssh_idx = action_index(ExpertAction::StellarSteadyHand);
            let mut step_num = 0usize;
            let mut ep_sims = 0u64;

            while !state.is_terminal(&task.spec) && step_num < MAX_EPISODE_STEPS {
                let mask = legal_action_mask(&state, &task.spec);
                if !mask.iter().any(|&b| b) {
                    break;
                }
                let features = encode_features_v5(
                    &state,
                    &task.spec,
                    task.quality_tiers,
                    task.utility_weights,
                    u_cond,
                );

                let rem_steps = MAX_EPISODE_STEPS - step_num;
                let mut gcfg =
                    GumbelConfig::v5_self_play(sims_per_step, cfg.gumbel_m, cfg.gumbel_c_scale);
                gcfg.interior_selection = GumbelInteriorSelection::CompletedQVisitMatch;
                gcfg.max_depth = rem_steps.min(52);
                gcfg.horizon_limit = Some(rem_steps);
                if state.steady_hand_charges > 0 || state.steady_hand_left > 0 {
                    gcfg.max_actions_per_node = 16;
                }
                gcfg.completion_floor = if task.is_pure_step_quality() {
                    0.025
                } else {
                    0.0
                };

                let search_seed =
                    ep_seed.wrapping_add((step_num as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
                let Some(gres) = gumbel_puct_search_v5(
                    &state,
                    &task.spec,
                    task.quality_tiers,
                    task.utility_weights,
                    u_search,
                    &eval,
                    &gcfg,
                    search_seed,
                ) else {
                    break;
                };
                ep_sims += u64::from(gres.puct.simulations);

                let mut pi_target = gres.improved_policy;
                let dom_ssh = is_dominated_ssh_overlap(&state);
                if dom_ssh && pi_target[ssh_idx] > 0.0 {
                    pi_target[ssh_idx] = 0.0;
                    let s: f32 = pi_target.iter().sum();
                    if s > 1e-8 {
                        for p in &mut pi_target {
                            *p /= s;
                        }
                    } else {
                        pi_target[action_index(gres.best_action_noiseless)] = 1.0;
                    }
                }

                // Unbiased endgame execution: use root Gumbel exploration only in the opening,
                // and the deterministic Completed-Q winner in mid/endgame to keep MC targets clean.
                let rem_p = task.spec.max_progress.saturating_sub(state.progress);
                let in_endgame = step_num >= 12
                    || rem_p <= task.spec.base_progress.saturating_mul(5)
                    || state.durability <= 20
                    || state.quality >= task.quality_goal();
                let raw_act = if in_endgame {
                    gres.best_action_noiseless
                } else {
                    gres.puct.best_action
                };
                let act = if dom_ssh && raw_act == ExpertAction::StellarSteadyHand {
                    let mut best_i = action_index(gres.best_action_noiseless);
                    let mut best_p = -1.0f32;
                    for (i, &p) in pi_target.iter().enumerate() {
                        if mask[i] && i != ssh_idx && p > best_p {
                            best_p = p;
                            best_i = i;
                        }
                    }
                    ExpertAction::ALL[best_i]
                } else {
                    raw_act
                };

                traj_features.push(features);
                traj_masks.push(mask);
                traj_policies.push(pi_target);
                traj_deltas.push(if act.advances_step() { 1 } else { 0 });

                let Some(next) = sample_next_state(&state, &task.spec, act, &mut rng) else {
                    break;
                };
                state = next;
                step_num += 1;
            }

            let truncated = !state.is_terminal(&task.spec) && step_num >= MAX_EPISODE_STEPS;
            let completed = state.is_completed(&task.spec) && !truncated;
            let full_goal = completed && task.reached_full_goal(&state);
            let true_util = if completed {
                task.terminal_utility(&state)
            } else {
                0.0
            };

            let policy_weight = if truncated {
                0.0
            } else if completed {
                1.0
            } else {
                0.50
            };
            let c_tgt = if completed { 1.0 } else { 0.0 };
            let q_tgt = if full_goal { 1.0 } else { 0.0 };
            let ep_len = traj_features.len();

            let mut rem_adv = vec![0i32; ep_len];
            let mut acc_adv = 0i32;
            for t in (0..ep_len).rev() {
                acc_adv += traj_deltas[t];
                rem_adv[t] = acc_adv;
            }

            let samples: Vec<AzSample> = traj_features
                .into_iter()
                .zip(traj_masks)
                .zip(traj_policies)
                .enumerate()
                .map(|(t, ((f, m), pi))| AzSample {
                    features: f,
                    mask: m,
                    target_policy: pi,
                    target_u_raw: true_util,
                    target_comp: c_tgt,
                    target_full: q_tgt,
                    target_steps_norm: (rem_adv[t] as f32 / EXPECTED_STEPS_SCALE).clamp(0.0, 1.0),
                    policy_weight,
                    step_cost_u: u_cond,
                })
                .collect();

            let hard_case = if !is_hard && !full_goal && true_util < 0.88 && u_cond <= 0.55 {
                Some(task)
            } else {
                None
            };

            (
                samples, hard_case, completed, full_goal, true_util, step_num, ep_sims,
            )
        })
        .collect();

    let mut all_samples = Vec::with_capacity(cfg.episodes_per_iter * 48);
    let mut new_hard = Vec::new();
    let mut comp_cnt = 0usize;
    let mut full_cnt = 0usize;
    let mut util_sum = 0.0f64;
    let mut steps_sum = 0usize;
    let mut total_sims = 0u64;
    for (s, hc, comp, full, util, st, sims) in ep_results {
        all_samples.extend(s);
        if let Some(h) = hc {
            new_hard.push(h);
        }
        if comp {
            comp_cnt += 1;
        }
        if full {
            full_cnt += 1;
        }
        util_sum += f64::from(util);
        steps_sum += st;
        total_sims += sims;
    }

    let n = cfg.episodes_per_iter.max(1) as f32;
    (
        all_samples,
        new_hard,
        comp_cnt as f32 / n,
        full_cnt as f32 / n,
        (util_sum / cfg.episodes_per_iter.max(1) as f64) as f32,
        steps_sum as f32 / n,
        total_sims,
    )
}

#[allow(clippy::too_many_arguments)]
fn score_validation(
    cal_p00: &BucketSummary,
    cal_p05: &BucketSummary,
    cal_p10: &BucketSummary,
    orig_p00: &BucketSummary,
    orig_p05: &BucketSummary,
    cal_sh00: &BucketSummary,
    cal_sh05: &BucketSummary,
    orig_sh05: &BucketSummary,
) -> f32 {
    let step_drop_05 = (cal_p00.mean_adv_steps - cal_p05.mean_adv_steps).clamp(-2.0, 5.0);
    let step_drop_10 = (cal_p05.mean_adv_steps - cal_p10.mean_adv_steps).clamp(-2.0, 8.0);
    let elast = if step_drop_05 > 0.0 && step_drop_10 > 0.0 {
        0.0018 * (step_drop_05.min(4.0) + step_drop_10.min(7.0))
    } else {
        -0.012 * ((-step_drop_05).max(0.0) + (-step_drop_10).max(0.0)).min(3.0)
    };
    let cal_pure = 0.42 * cal_p00.six_track_util
        + 0.42 * cal_p05.six_track_util
        + 0.16 * cal_p10.six_track_util;
    let orig_pure = 0.50 * orig_p00.six_track_util + 0.50 * orig_p05.six_track_util;
    let cal_search = 0.42 * cal_sh00.six_track_util + 0.58 * cal_sh05.six_track_util;
    let orig_search = orig_sh05.six_track_util;
    let mae_pen =
        0.06 * (cal_p05.u_raw_mae - 0.12).max(0.0) + 0.002 * (cal_p05.e_steps_mae - 4.5).max(0.0);

    0.26 * cal_pure + 0.24 * orig_pure + 0.26 * cal_search + 0.24 * orig_search + elast - mae_pen
}

fn append_metric(path: &Path, rec: &TrainMetricRecord) {
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(path)
        && let Ok(line) = serde_json::to_string(rec)
    {
        let _ = writeln!(f, "{line}");
    }
}

/// Initialize the training model and optional anchor checkpoint from `cfg`.
///
/// - When `cfg.init_weights_path` is `None`, initializes a fresh random `EXPV v5` network
///   (`cold start`) with no KL anchor.
/// - When `cfg.init_weights_path` is `Some(path)`, loads the checkpoint (verifying `EXPV v5`),
///   widens/resizes it via Net2WiderNet if `(target_hidden, target_blocks)` differs, and returns
///   the loaded base checkpoint as the teacher/anchor.
pub fn initialize_model(cfg: &TrainConfig) -> Result<(ResMlp, Option<ResMlp>), String> {
    match &cfg.init_weights_path {
        None => {
            let model = ResMlp::new_random(cfg.target_hidden, cfg.target_blocks, cfg.seed);
            Ok((model, None))
        }
        Some(path) => {
            let base = ResMlp::load_from_file(path)?;
            if base.feature_dim != FEATURE_DIM_V5
                || base.num_actions != NUM_ACTIONS_V5
                || base.num_value_heads != NUM_VALUE_HEADS_V5
            {
                return Err(format!(
                    "init weights must be EXPV v5 (64d/35a/4h), got ({}d/{}a/{}h)",
                    base.feature_dim, base.num_actions, base.num_value_heads
                ));
            }
            let model =
                if base.hidden_dim == cfg.target_hidden && base.blocks.len() == cfg.target_blocks {
                    base.clone()
                } else {
                    base.widen_and_resize(
                        cfg.target_hidden,
                        cfg.target_blocks,
                        cfg.widen_noise,
                        cfg.seed,
                    )
                };
            Ok((model, Some(base)))
        }
    }
}

/// Run the full `EXPV v5` Gumbel AlphaZero training pipeline (cold-start by default,
/// or warm-start / widened when `cfg.init_weights_path` is set).
pub fn run_train(cfg: &TrainConfig) -> Result<ResMlp, String> {
    if let Some(parent) = cfg.output_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create output dir {}: {e}", parent.display()))?;
    }
    let _ = fs::remove_file(&cfg.metrics_path);

    let (mut model, anchor_model) = initialize_model(cfg)?;
    let cal = CalibratedOrbModel::cn_live_755();
    let pool = build_thread_pool(cfg.num_threads);
    let t_start = Instant::now();

    let init_desc = match (&cfg.init_weights_path, &anchor_model) {
        (Some(path), Some(base)) => format!(
            "warm-start {} (H={}/{}B) -> target H={}/{}B",
            path.display(),
            base.hidden_dim,
            base.blocks.len(),
            cfg.target_hidden,
            cfg.target_blocks,
        ),
        _ => format!(
            "cold-start random init (H={}/{}B)",
            cfg.target_hidden, cfg.target_blocks
        ),
    };

    println!(
        "=== icexiv-craft-rl Training ===\n\
         init={init_desc} | orb_cal_mix={:.2} | Gumbel AZ sims={}->{} m={} c_scale={:.2} | iters={}x{} | anchor_kl={:.3} | threads={}",
        cfg.orb_cal_mix,
        cfg.sims_start,
        cfg.sims_end,
        cfg.gumbel_m,
        cfg.gumbel_c_scale,
        cfg.iters,
        cfg.episodes_per_iter,
        if anchor_model.is_some() {
            cfg.anchor_kl_coef
        } else {
            0.0
        },
        cfg.num_threads,
    );

    println!(
        "[Phase 0] Model ready: EXPV v5 H={}/{}B, params={}, bytes={} ({:.1} KB)",
        model.hidden_dim,
        model.blocks.len(),
        model.num_params(),
        model.to_bytes().len(),
        model.to_bytes().len() as f64 / 1024.0
    );

    // Phase 1: Optional teacher alignment when warm-starting from a checkpoint
    if let Some(ref teacher) = anchor_model
        && cfg.align_episodes > 0
        && cfg.align_epochs > 0
    {
        pool.install(|| {
            let t_col = Instant::now();
            let states = collect_alignment_states(
                teacher,
                cfg.align_episodes,
                cfg.orb_cal_mix,
                &cal,
                cfg.seed ^ 0xA116_0001,
            );
            println!(
                "[Phase 1] Collected {} alignment states from {} rollouts in {:.2}s",
                states.len(),
                cfg.align_episodes,
                t_col.elapsed().as_secs_f64()
            );
            let mut opt = AdamW::new(model.num_params(), 1e-5, 1.0);
            let mut rng = FastRng::new(cfg.seed ^ 0xA116_0002);
            let mut indices: Vec<usize> = (0..states.len()).collect();
            let bs = cfg.batch_size;
            let total_steps = cfg.align_epochs * states.len().div_ceil(bs);
            let mut step_ctr = 0usize;

            for ep in 0..cfg.align_epochs {
                for i in (1..indices.len()).rev() {
                    let j = rng.gen_usize(i + 1);
                    indices.swap(i, j);
                }
                let mut kl_sum = 0.0f64;
                let mut vl_sum = 0.0f64;
                let mut nb = 0usize;
                for chunk_idx in indices.chunks(bs) {
                    let batch: Vec<&([f32; FEATURE_DIM_V5], [bool; NUM_ACTIONS])> =
                        chunk_idx.iter().map(|&idx| &states[idx]).collect();
                    let (grads, kl, vl) = align_minibatch_grads(&model, teacher, &batch);
                    let lr = cosine_schedule(
                        cfg.align_lr_start,
                        cfg.align_lr_end,
                        step_ctr,
                        total_steps,
                    );
                    let grad_scale = batch.len().max(1) as f32;
                    opt.step(&mut model, &grads, lr, grad_scale);
                    kl_sum += f64::from(kl);
                    vl_sum += f64::from(vl);
                    nb += 1;
                    step_ctr += 1;
                }
                println!(
                    "[Phase 1] epoch {}/{}: KL={:.6}, val_loss={:.5} ({:.1}s)",
                    ep + 1,
                    cfg.align_epochs,
                    kl_sum / nb.max(1) as f64,
                    vl_sum / nb.max(1) as f64,
                    t_start.elapsed().as_secs_f64()
                );
            }
        });
    }

    // Phase 2: Mixed DR + Gumbel AlphaZero Self-Play
    let val_suite_orig = build_validation_suite(0x7A50_CAFE_0005);
    let val_suite_cal = calibrate_suite_orb_model(&val_suite_orig, &cal);
    const VAL_EP_SEED: u64 = 0x7A50_0005_0001;

    let mut ema_model = model.clone();
    let mut best_model = model.clone();

    pool.install(|| {
        let eval_dual_val = |m: &ResMlp| {
            let (co0, _, cm0) =
                evaluate_pure(m, &val_suite_cal, StepCostMode::Fixed(0.0), VAL_EP_SEED);
            let (co5, _, cm5) =
                evaluate_pure(m, &val_suite_cal, StepCostMode::Fixed(0.5), VAL_EP_SEED);
            let (co1, _, cm1) =
                evaluate_pure(m, &val_suite_cal, StepCostMode::Fixed(1.0), VAL_EP_SEED);
            let (oo0, _, om0) =
                evaluate_pure(m, &val_suite_orig, StepCostMode::Fixed(0.0), VAL_EP_SEED);
            let (oo5, _, om5) =
                evaluate_pure(m, &val_suite_orig, StepCostMode::Fixed(0.5), VAL_EP_SEED);

            let sh_cfg = GumbelConfig::v5_infer_with_sims(cfg.search_eval_sims, cfg.gumbel_m, 0.10);
            let (cs0, _, csm0) = evaluate_gumbel(
                m,
                &val_suite_cal,
                StepCostMode::Fixed(0.0),
                &sh_cfg,
                VAL_EP_SEED,
            );
            let (cs5, _, csm5) = evaluate_gumbel(
                m,
                &val_suite_cal,
                StepCostMode::Fixed(0.5),
                &sh_cfg,
                VAL_EP_SEED,
            );
            let (os5, _, osm5) = evaluate_gumbel(
                m,
                &val_suite_orig,
                StepCostMode::Fixed(0.5),
                &sh_cfg,
                VAL_EP_SEED,
            );

            let cp00 = summarize_bucket(0.0, &co0, &cm0);
            let cp05 = summarize_bucket(0.5, &co5, &cm5);
            let cp10 = summarize_bucket(1.0, &co1, &cm1);
            let op00 = summarize_bucket(0.0, &oo0, &om0);
            let op05 = summarize_bucket(0.5, &oo5, &om5);
            let csh00 = summarize_bucket(0.0, &cs0, &csm0);
            let csh05 = summarize_bucket(0.5, &cs5, &csm5);
            let osh05 = summarize_bucket(0.5, &os5, &osm5);
            let sc = score_validation(
                &cp00, &cp05, &cp10, &op00, &op05, &csh00, &csh05, &osh05,
            );
            (cp00, cp05, cp10, op00, op05, csh00, csh05, osh05, sc)
        };

        let mut best_score = f32::NEG_INFINITY;
        if cfg.eval_interval > 0 {
            let (cp00, cp05, cp10, op00, op05, csh00, csh05, osh05, init_sc) =
                eval_dual_val(&model);
            best_score = init_sc;
            let _ = model.save_to_file(&cfg.output_path);
            println!(
                "[Phase 2 init] CalPure u00={:.4}({:.1}st) u05={:.4}({:.1}st) u10={:.4} | OrigPure u00={:.4} u05={:.4} | CalSH{} u00={:.4} u05={:.4} | OrigSH u05={:.4} | uMAE={:.4}({:+.4}) sMAE={:.2} | score={:.4}",
                cp00.six_track_util,
                cp00.mean_adv_steps,
                cp05.six_track_util,
                cp05.mean_adv_steps,
                cp10.six_track_util,
                op00.six_track_util,
                op05.six_track_util,
                cfg.search_eval_sims,
                csh00.six_track_util,
                csh05.six_track_util,
                osh05.six_track_util,
                cp05.u_raw_mae,
                cp05.u_raw_bias,
                cp05.e_steps_mae,
                init_sc,
            );
            append_metric(
                &cfg.metrics_path,
                &TrainMetricRecord {
                    iter: 0,
                    elapsed_secs: t_start.elapsed().as_secs_f64(),
                    sp_secs: 0.0,
                    iter_sims: 0,
                    cumulative_sims: 0,
                    sims_per_step: 0,
                    lr: 0.0,
                    replay_size: 0,
                    policy_ce_loss: 0.0,
                    u_raw_loss: 0.0,
                    e_steps_loss: 0.0,
                    entropy: 0.0,
                    sp_comp: 0.0,
                    sp_full: 0.0,
                    sp_util: 0.0,
                    sp_steps: 0.0,
                    cal_pure_u00: cp00.six_track_util,
                    cal_pure_u05: cp05.six_track_util,
                    cal_pure_u10: cp10.six_track_util,
                    orig_pure_u00: op00.six_track_util,
                    orig_pure_u05: op05.six_track_util,
                    cal_sh_u00: csh00.six_track_util,
                    cal_sh_u05: csh05.six_track_util,
                    orig_sh_u05: osh05.six_track_util,
                    cal_u_mae: cp05.u_raw_mae,
                    cal_u_bias: cp05.u_raw_bias,
                    cal_s_mae: cp05.e_steps_mae,
                    composite_score: init_sc,
                    used_ema: false,
                    is_new_best: true,
                },
            );
        }

        let mut opt = AdamW::new(model.num_params(), 1e-4, 1.0);
        let mut replay: VecDeque<AzSample> = VecDeque::with_capacity(cfg.replay_cap + 12_000);
        let mut hard_pools: [VecDeque<UniversalTask>; 6] = [
            VecDeque::with_capacity(80),
            VecDeque::with_capacity(140),
            VecDeque::with_capacity(80),
            VecDeque::with_capacity(80),
            VecDeque::with_capacity(100),
            VecDeque::with_capacity(140),
        ];
        const HARD_CAPS: [usize; 6] = [70, 130, 70, 70, 90, 130];

        let mut sgd_rng = FastRng::new(cfg.seed ^ 0x56D0_0001);
        let mut cumulative_sims = 0u64;

        for iter in 1..=cfg.iters {
            let frac = if cfg.iters <= 1 {
                1.0
            } else {
                (iter - 1) as f32 / (cfg.iters - 1) as f32
            };
            let sims = (cfg.sims_start as f32
                + frac * (cfg.sims_end as f32 - cfg.sims_start as f32))
                .round() as u32;
            let lr = cosine_schedule(cfg.lr_start, cfg.lr_end, iter - 1, cfg.iters);
            let ent_coef = cosine_schedule(cfg.ent_start, cfg.ent_end, iter - 1, cfg.iters);

            let mut flat_hard = Vec::new();
            for q in &hard_pools {
                flat_hard.extend(q.iter().cloned());
            }

            let t_sp = Instant::now();
            let (new_samples, new_hard, sp_comp, sp_full, sp_util, sp_steps, iter_sims) =
                collect_gumbel_episodes(&model, &flat_hard, cfg, &cal, iter, sims);
            let sp_secs = t_sp.elapsed().as_secs_f64();
            cumulative_sims += iter_sims;

            for h in new_hard {
                let slot = (h.track.major_track() as usize).saturating_sub(1).min(5);
                hard_pools[slot].push_back(h);
                while hard_pools[slot].len() > HARD_CAPS[slot] {
                    hard_pools[slot].pop_front();
                }
            }
            for s in new_samples {
                replay.push_back(s);
            }
            while replay.len() > cfg.replay_cap {
                replay.pop_front();
            }

            let buf_len = replay.len();
            let mut pi_sum = 0.0f64;
            let mut u_sum = 0.0f64;
            let mut s_sum = 0.0f64;
            let mut e_sum = 0.0f64;
            if buf_len > 0 {
                let bs = cfg.batch_size.min(buf_len).max(1);
                let mut batch_buf: Vec<&AzSample> = Vec::with_capacity(bs);

                for _ in 0..cfg.sgd_steps_per_iter {
                    batch_buf.clear();
                    for _ in 0..bs {
                        let idx = sgd_rng.gen_usize(buf_len);
                        batch_buf.push(&replay[idx]);
                    }
                    let (grads, pi_l, u_l, s_l, ent) = az_minibatch_grads(
                        &model,
                        anchor_model.as_ref(),
                        cfg.anchor_kl_coef,
                        &batch_buf,
                        1.6,
                        0.45,
                        10.0,
                        0.10,
                        ent_coef,
                    );
                    let grad_scale = bs as f32;
                    opt.step(&mut model, &grads, lr, grad_scale);
                    pi_sum += f64::from(pi_l);
                    u_sum += f64::from(u_l);
                    s_sum += f64::from(s_l);
                    e_sum += f64::from(ent);
                }
            }
            ema_model.ema_update(&model, 0.85);

            let n_sgd = cfg.sgd_steps_per_iter.max(1) as f64;
            let pi_l = (pi_sum / n_sgd) as f32;
            let u_l = (u_sum / n_sgd) as f32;
            let s_l = (s_sum / n_sgd) as f32;
            let ent = (e_sum / n_sgd) as f32;

            let do_eval = cfg.eval_interval > 0 && (iter % cfg.eval_interval == 0 || iter == cfg.iters);
            if do_eval {
                let live_res = eval_dual_val(&model);
                let ema_res = eval_dual_val(&ema_model);
                let (chosen, used_ema) = if ema_res.8 > live_res.8 {
                    (ema_res, true)
                } else {
                    (live_res, false)
                };
                let (cp00, cp05, cp10, op00, op05, csh00, csh05, osh05, sc) = chosen;
                let is_best = sc > best_score;
                if is_best {
                    best_score = sc;
                    best_model = if used_ema {
                        ema_model.clone()
                    } else {
                        model.clone()
                    };
                    let _ = best_model.save_to_file(&cfg.output_path);
                }
                println!(
                    "[iter {:>2}/{} {:>5.0}s] sims={} ({:.0}k/s) ce={:.3} H={:.3} spU={:.3} | CalPure={:.4}/{:.4}/{:.4} OrigPure={:.4}/{:.4} | CalSH={:.4}/{:.4} OrigSH={:.4} | uMAE={:.4}({:+.4}) sMAE={:.2} | sc={:.4} {}{}",
                    iter,
                    cfg.iters,
                    t_start.elapsed().as_secs_f64(),
                    sims,
                    (iter_sims as f64 / sp_secs.max(1e-3)) / 1000.0,
                    pi_l,
                    ent,
                    sp_util,
                    cp00.six_track_util,
                    cp05.six_track_util,
                    cp10.six_track_util,
                    op00.six_track_util,
                    op05.six_track_util,
                    csh00.six_track_util,
                    csh05.six_track_util,
                    osh05.six_track_util,
                    cp05.u_raw_mae,
                    cp05.u_raw_bias,
                    cp05.e_steps_mae,
                    sc,
                    if used_ema { "[EMA]" } else { "[LIVE]" },
                    if is_best { " *BEST*" } else { "" },
                );
                append_metric(
                    &cfg.metrics_path,
                    &TrainMetricRecord {
                        iter,
                        elapsed_secs: t_start.elapsed().as_secs_f64(),
                        sp_secs,
                        iter_sims,
                        cumulative_sims,
                        sims_per_step: sims,
                        lr,
                        replay_size: replay.len(),
                        policy_ce_loss: pi_l,
                        u_raw_loss: u_l,
                        e_steps_loss: s_l,
                        entropy: ent,
                        sp_comp,
                        sp_full,
                        sp_util,
                        sp_steps,
                        cal_pure_u00: cp00.six_track_util,
                        cal_pure_u05: cp05.six_track_util,
                        cal_pure_u10: cp10.six_track_util,
                        orig_pure_u00: op00.six_track_util,
                        orig_pure_u05: op05.six_track_util,
                        cal_sh_u00: csh00.six_track_util,
                        cal_sh_u05: csh05.six_track_util,
                        orig_sh_u05: osh05.six_track_util,
                        cal_u_mae: cp05.u_raw_mae,
                        cal_u_bias: cp05.u_raw_bias,
                        cal_s_mae: cp05.e_steps_mae,
                        composite_score: sc,
                        used_ema,
                        is_new_best: is_best,
                    },
                );
            } else {
                best_model = model.clone();
                let _ = best_model.save_to_file(&cfg.output_path);
                println!(
                    "[iter {:>2}/{} {:>5.0}s] sims={} ({:.0}k/s) lr={:.2e} ce={:.3} uL={:.3} sL={:.4} H={:.3} spComp={:.1}% spFull={:.1}% spU={:.4} ({:.1}st) buf={}",
                    iter,
                    cfg.iters,
                    t_start.elapsed().as_secs_f64(),
                    sims,
                    (iter_sims as f64 / sp_secs.max(1e-3)) / 1000.0,
                    lr,
                    pi_l,
                    u_l,
                    s_l,
                    ent,
                    sp_comp * 100.0,
                    sp_full * 100.0,
                    sp_util,
                    sp_steps,
                    replay.len(),
                );
            }
        }
    });

    // Phase 3: Frozen-trunk & frozen-policy 4-head value calibration
    if cfg.cal_episodes > 0 {
        pool.install(|| {
            let mut cal_model = best_model.clone();
            let t_p3 = Instant::now();
            let p3_episodes = cfg.cal_episodes;
            let eval_m = MlpPolicyValue::new(cal_model.clone());
            #[derive(Clone)]
            struct CalSample {
                f: [f32; FEATURE_DIM_V5],
                u: f32,
                c: f32,
                q: f32,
                s: f32,
            }
            let ep_vecs: Vec<Vec<CalSample>> = (0..p3_episodes)
                .into_par_iter()
                .map(|ep_i| {
                    let mut rng = FastRng::new(
                        cfg.seed
                            .wrapping_add(0xCA11_B400)
                            .wrapping_add((ep_i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                    );
                    let raw_task = sample_distill_task(&mut rng);
                    let task =
                        maybe_calibrate_training_task(raw_task, cfg.orb_cal_mix, &cal, &mut rng);
                    let u_cond = sample_step_cost_u(&mut rng);
                    let use_light_search = (ep_i % 5) == 0;
                    let light_cfg = GumbelConfig::v5_infer_with_sims(16, 4, 0.10);
                    let mut state = ExpertState::initial(&task.spec);
                    let mut feats = Vec::with_capacity(52);
                    let mut deltas = Vec::with_capacity(52);
                    let mut step = 0usize;
                    while !state.is_terminal(&task.spec) && step < MAX_EPISODE_STEPS {
                        let mask = legal_action_mask(&state, &task.spec);
                        if !mask.iter().any(|&b| b) {
                            break;
                        }
                        let f = encode_features_v5(
                            &state,
                            &task.spec,
                            task.quality_tiers,
                            task.utility_weights,
                            u_cond,
                        );
                        let act = if use_light_search {
                            let s_seed =
                                cfg.seed.wrapping_add((ep_i as u64) * 97 + step as u64);
                            gumbel_puct_search_v5(
                                &state,
                                &task.spec,
                                task.quality_tiers,
                                task.utility_weights,
                                u_cond,
                                &eval_m,
                                &light_cfg,
                                s_seed,
                            )
                            .map_or_else(
                                || {
                                    let (logits, _) = eval_m.model.forward_infer(&f);
                                    let mut best_i = 0usize;
                                    let mut best_l = f32::NEG_INFINITY;
                                    for i in 0..NUM_ACTIONS {
                                        if mask[i] && logits[i] > best_l {
                                            best_l = logits[i];
                                            best_i = i;
                                        }
                                    }
                                    ExpertAction::ALL[best_i]
                                },
                                |g| g.puct.best_action,
                            )
                        } else {
                            let (logits, _) = eval_m.model.forward_infer(&f);
                            let mut best_i = 0usize;
                            let mut best_l = f32::NEG_INFINITY;
                            for i in 0..NUM_ACTIONS {
                                if mask[i] && logits[i] > best_l {
                                    best_l = logits[i];
                                    best_i = i;
                                }
                            }
                            ExpertAction::ALL[best_i]
                        };
                        feats.push(f);
                        deltas.push(if act.advances_step() { 1i32 } else { 0i32 });
                        let Some(next) = sample_next_state(&state, &task.spec, act, &mut rng)
                        else {
                            break;
                        };
                        state = next;
                        step += 1;
                    }
                    let truncated = !state.is_terminal(&task.spec) && step >= MAX_EPISODE_STEPS;
                    let completed = state.is_completed(&task.spec) && !truncated;
                    let full_goal = completed && task.reached_full_goal(&state);
                    let util = if completed {
                        task.terminal_utility(&state)
                    } else {
                        0.0
                    };
                    let c_t = if completed { 1.0 } else { 0.0 };
                    let q_t = if full_goal { 1.0 } else { 0.0 };
                    let n = feats.len();
                    let mut rem = vec![0i32; n];
                    let mut acc = 0i32;
                    for t in (0..n).rev() {
                        acc += deltas[t];
                        rem[t] = acc;
                    }
                    feats
                        .into_iter()
                        .enumerate()
                        .map(|(t, f)| CalSample {
                            f,
                            u: util,
                            c: c_t,
                            q: q_t,
                            s: (rem[t] as f32 / EXPECTED_STEPS_SCALE).clamp(0.0, 1.0),
                        })
                        .collect()
                })
                .collect();
            let total_n: usize = ep_vecs.iter().map(Vec::len).sum();
            let mut cal_samples = Vec::with_capacity(total_n);
            for v in ep_vecs {
                cal_samples.extend(v);
            }

            let total_p = cal_model.num_params();
            let vh_p = cal_model.value_head.num_params();
            let mut scales = vec![0.0f32; total_p];
            for s in &mut scales[total_p - vh_p..] {
                *s = 1.0;
            }
            let mut opt_v = AdamW::new(total_p, 1e-5, 1.0);
            let mut rng_v = FastRng::new(cfg.seed ^ 0xCA11_B4FF);
            let mut idxs: Vec<usize> = (0..cal_samples.len()).collect();
            let bs = 1024usize;
            let epochs = 6usize;
            let total_steps = epochs * idxs.len().div_ceil(bs);
            let mut step_ctr = 0usize;
            for ep in 0..epochs {
                for i in (1..idxs.len()).rev() {
                    let j = rng_v.gen_usize(i + 1);
                    idxs.swap(i, j);
                }
                for chunk_idx in idxs.chunks(bs) {
                    let n_threads = rayon::current_num_threads().max(1);
                    let chunk_sz = chunk_idx.len().div_ceil(n_threads).max(32);
                    let num_chunks = chunk_idx.len().div_ceil(chunk_sz);
                    let mut slots = checkout_grads(&cal_model, num_chunks);
                    chunk_idx
                        .par_chunks(chunk_sz)
                        .zip(slots[..num_chunks].par_iter_mut())
                        .for_each(|(c_idx, g)| {
                            g.zero_fill();
                            with_ws(|ws| {
                                let bsz = c_idx.len();
                                let d = cal_model.feature_dim;
                                let na = cal_model.num_actions;
                                let nv = cal_model.num_value_heads;
                                ws.cache.ensure_shape(
                                    bsz,
                                    d,
                                    cal_model.hidden_dim,
                                    cal_model.blocks.len(),
                                    na,
                                    nv,
                                );
                                for (b, &si) in c_idx.iter().enumerate() {
                                    ws.cache.x[b * d..(b + 1) * d]
                                        .copy_from_slice(&cal_samples[si].f[..d]);
                                }
                                cal_model.forward_train_batch(&mut ws.cache, &mut ws.scratch);
                                ws.d_policy.resize(bsz * na, 0.0);
                                ws.d_policy.fill(0.0);
                                ws.d_value.resize(bsz * nv, 0.0);
                                for (b, &si) in c_idx.iter().enumerate() {
                                    let smp = &cal_samples[si];
                                    let vl = &ws.cache.value_logits[b * nv..(b + 1) * nv];
                                    let (_, gu) = bce_with_logits_loss_and_grad(vl[0], smp.u);
                                    let (_, gc) = bce_with_logits_loss_and_grad(vl[1], smp.c);
                                    let (_, gq) = bce_with_logits_loss_and_grad(vl[2], smp.q);
                                    let (_, gs) = huber_sigmoid_loss_and_grad(vl[3], smp.s, 0.10);
                                    let dv = &mut ws.d_value[b * nv..(b + 1) * nv];
                                    dv[0] = 1.6 * gu;
                                    dv[1] = 0.5 * gc;
                                    dv[2] = 0.5 * gq;
                                    dv[3] = 12.0 * gs;
                                }
                                cal_model.backward_batch(
                                    &ws.cache,
                                    &ws.d_policy,
                                    &ws.d_value,
                                    g,
                                    &mut ws.scratch,
                                );
                            });
                        });
                    reduce_grads(&mut slots[..num_chunks]);
                    let grads = slots.swap_remove(0);
                    return_grads(slots);
                    let lr = cosine_schedule(4.0e-4, 4.0e-5, step_ctr, total_steps);
                    opt_v.step_with_scales(
                        &mut cal_model,
                        &grads,
                        lr,
                        chunk_idx.len() as f32,
                        Some(&scales),
                    );
                    step_ctr += 1;
                }
                if ep + 1 == epochs || (ep + 1) % 3 == 0 {
                    let (o5, _, _) = evaluate_pure(
                        &cal_model,
                        &val_suite_cal,
                        StepCostMode::Fixed(0.5),
                        VAL_EP_SEED,
                    );
                    println!(
                        "[Phase 3] epoch {}/{}: CalVal u=0.50 uMAE={:.4} (bias={:+.4}), sMAE={:.2} (bias={:+.2}) ({:.1}s)",
                        ep + 1,
                        epochs,
                        o5.u_raw_mae,
                        o5.u_raw_bias,
                        o5.e_steps_mae,
                        o5.e_steps_bias,
                        t_p3.elapsed().as_secs_f64()
                    );
                }
            }

            let sh_cfg = GumbelConfig::v5_infer_with_sims(cfg.search_eval_sims, cfg.gumbel_m, 0.10);
            let (pre_c, _, pre_cm) = evaluate_gumbel(
                &best_model,
                &val_suite_cal,
                StepCostMode::Fixed(0.5),
                &sh_cfg,
                VAL_EP_SEED,
            );
            let (post_c, _, post_cm) = evaluate_gumbel(
                &cal_model,
                &val_suite_cal,
                StepCostMode::Fixed(0.5),
                &sh_cfg,
                VAL_EP_SEED,
            );
            let (pre_auto, _, _) =
                evaluate_pure(&best_model, &val_suite_cal, StepCostMode::Auto, VAL_EP_SEED);
            let (post_auto, _, _) =
                evaluate_pure(&cal_model, &val_suite_cal, StepCostMode::Auto, VAL_EP_SEED);
            let pre_u = summarize_bucket(0.5, &pre_c, &pre_cm).six_track_util;
            let post_u = summarize_bucket(0.5, &post_c, &post_cm).six_track_util;
            println!(
                "[Phase 3] CalSH{} u=0.50: pre={:.4} -> post={:.4} (uMAE {:.4}->{:.4}, bias {:+.4}->{:+.4}) | CalPure Auto: {:.4}->{:.4} (bias {:+.4}->{:+.4})",
                cfg.search_eval_sims,
                pre_u,
                post_u,
                pre_c.u_raw_mae,
                post_c.u_raw_mae,
                pre_c.u_raw_bias,
                post_c.u_raw_bias,
                pre_auto.mean_utility,
                post_auto.mean_utility,
                pre_auto.u_raw_bias,
                post_auto.u_raw_bias,
            );
            if post_u + 0.004 >= pre_u
                && post_auto.u_raw_bias.abs() < pre_auto.u_raw_bias.abs()
                && post_auto.mean_utility + 0.003 >= pre_auto.mean_utility
            {
                best_model = cal_model;
                let _ = best_model.save_to_file(&cfg.output_path);
                println!(
                    "[Phase 3] Adopted calibrated value_head -> saved {}",
                    cfg.output_path.display()
                );
            } else {
                println!(
                    "[Phase 3] Kept Phase 2 value_head (pre_u={pre_u:.4} vs post_u={post_u:.4}, pre_auto={:.4} vs post_auto={:.4})",
                    pre_auto.mean_utility, post_auto.mean_utility
                );
            }
        });
    }

    let lat_us = measure_pure_policy_latency_us(&best_model, 3000);
    println!(
        "=== Training Complete in {:.1}s | saved={} | pure_latency={:.2}us ===",
        t_start.elapsed().as_secs_f64(),
        cfg.output_path.display(),
        lat_us
    );
    Ok(best_model)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cold_start_init_requires_no_external_weights() {
        let cfg = TrainConfig::default();
        assert!(cfg.init_weights_path.is_none());
        let (model, anchor) = initialize_model(&cfg).expect("cold-start init should succeed");
        assert!(anchor.is_none());
        assert_eq!(model.feature_dim, FEATURE_DIM_V5);
        assert_eq!(model.hidden_dim, cfg.target_hidden);
        assert_eq!(model.blocks.len(), cfg.target_blocks);
        assert_eq!(model.num_actions, NUM_ACTIONS_V5);
        assert_eq!(model.num_value_heads, NUM_VALUE_HEADS_V5);
    }

    #[test]
    fn cold_start_one_iter_smoke_test() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "icexiv-craft-rl-cold-start-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp_dir);
        let out_path = tmp_dir.join("cold_start.bin");
        let metrics_path = tmp_dir.join("metrics.jsonl");

        let cfg = TrainConfig {
            num_threads: 2,
            seed: 42,
            init_weights_path: None,
            output_path: out_path.clone(),
            metrics_path,
            target_hidden: 32,
            target_blocks: 1,
            iters: 1,
            episodes_per_iter: 2,
            sims_start: 8,
            sims_end: 8,
            gumbel_m: 4,
            sgd_steps_per_iter: 2,
            batch_size: 16,
            eval_interval: 0,
            cal_episodes: 0,
            ..TrainConfig::default()
        };

        let trained = run_train(&cfg).expect("cold-start 1-iter smoke run should succeed");
        assert!(out_path.is_file());
        let reloaded = ResMlp::load_from_file(&out_path).expect("reload trained checkpoint");
        assert_eq!(reloaded.hidden_dim, 32);
        assert_eq!(reloaded.blocks.len(), 1);
        assert_eq!(reloaded.num_params(), trained.num_params());

        let _ = fs::remove_dir_all(&tmp_dir);
    }
}
