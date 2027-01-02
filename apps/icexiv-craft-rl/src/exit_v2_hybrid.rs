#![forbid(unsafe_code)]

//! Stage 3 Hybrid-MCTS Expert Iteration (`exit-v2-hybrid`) alternating fine-tuning trainer
//! for Route 4 (`AfterstateNnue` V_as + `PiTiny` π).
//!
//! ## Pipeline (Physically Decoupled Dual Networks, Pure Safe Rust CPU)
//! For each ExIt round:
//! 1. **Multi-threaded HybridMcts Self-Play** over zero-leakage `curriculum_v1`
//!    (with optional `4c_B4_NoRobust` & `Lv50-64 NoManip` boosts, 60% Contested, 30% RandomStarts,
//!    35% numeric & Dirichlet orb perturbation, deterministic `--sims-per-step` simulation cap):
//!    - Collects Afterstate trajectory records `(x', τ)` with deep-search Bellman backups
//!      `(V_root, S_root)` + reverse `TD(λ)` targets and P0 `160s` bust/timeout penalty;
//!    - Collects Pre-state `256d` decision records with HybridMcts root improved policy targets
//!      (Gumbel Completed-Q blended with root visit distribution).
//! 2. **Value Fine-Tuning (`V_as`, `.axv2`)**: low-LR warm-start AdamW reusing `avi_v2`'s
//!    deterministic Rayon-parallel minibatch SGD (`ParallelSgdScratch` + `AdamState`).
//! 3. **Policy Re-Distillation (`PiTiny`, `.pxv2`)**: warm-start Rayon-parallel minibatch AdamW
//!    masked KL divergence with cosine LR annealing.
//! 4. Writes updated `.axv2`, `.pxv2` (preserving `feature_blocks` metadata) and JSONL metrics.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use craft_rl::features_v2::{StaticFeatureContextV2, condition_index_v2};
use craft_rl::{
    AfterstateBranch, AfterstateNnue, AfterstateNnueGrads, AfterstateSearchConfig,
    AfterstateSearchMode, AfterstateSolver, AfterstateStaticContext,
    BROKEN_TERMINAL_PENALTY_SECONDS, HybridRootActionStats, NNUE_COND_DUEL_DIM, PI_TINY_H1_DIM,
    PI_TINY_H2_DIM, PI_TINY_IN_DIM, PI_TINY_OUT_DIM, PiTiny, PiTinyGrads, SparseFeature, ValuePair,
    action_index, apply_zero_step_free_action, compute_completed_q_and_policy,
    expand_action_afterstates_into, is_zero_step_free_action, speed_pref_to_lambda,
};
use craft_sim::{
    CraftCondition, EXPERT_ACTION_COUNT, ExpertAction, ExpertState, unified_terminal_reward,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::avi_v2::{
    AdamState, AviSample, ParallelSgdScratch, accumulate_minibatch_grads_parallel,
};
use crate::curriculum_v1::{
    CurriculumBoostConfig, CurriculumTaskV1, is_spec_bench56_holdout, is_spec_val_ood_v1_reserved,
    sample_curriculum_v1_task_with_boost,
};
use crate::rng::FastRng;
use crate::train_v2_rules::{
    DEFAULT_DELINEATION_COST_MAX, HS_ACTIVE_COUNTERFACTUAL_PROB, adjust_exit_root_stats_for_train,
    combine_afterstate_sparse, eval_action_1ply_train, eval_action_2ply_train,
    eval_state_1ply_best_train, filter_legal_actions_train_with_base,
    generate_random_start_state_train, is_hs_cf_eligible, make_hs_active_counterfactual_twin,
};
use crate::universal::perturb_conditions_dirichlet;

/// Configuration for Stage 3 Hybrid-MCTS ExIt 2.1 (`exit-v2-hybrid`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExitHybridConfig {
    pub value_model_path: PathBuf,
    pub policy_model_path: PathBuf,
    /// Optional explicit frozen Stage 1 `V_as` anchor path (`None` = freeze initial `value_model_path`).
    #[serde(default)]
    pub anchor_value_model_path: Option<PathBuf>,
    /// Optional explicit frozen Stage 2 `PiTiny` anchor path (`None` = freeze initial `policy_model_path`).
    #[serde(default)]
    pub anchor_policy_model_path: Option<PathBuf>,
    pub rounds: usize,
    pub games_per_round: usize,
    /// Legacy fixed simulation count alias; when PCR is active (`full_prob < 1.0`), `fast_sims`
    /// and `full_sims` govern per-step budgets.
    pub sims_per_step: u32,
    /// Fast-search simulation cap (ExIt 2.1 default `256` with `full_prob = 1.0` for 100% deep search).
    #[serde(default = "default_fast_sims")]
    pub fast_sims: u32,
    /// Full-search simulation cap for `V_as` + Completed-Q `PiTiny` targets (ExIt 2.1 default `256`).
    #[serde(default = "default_full_sims")]
    pub full_sims: u32,
    /// Probability of executing a `full_sims` search step (ExIt 2.1 default `1.0` = 100% deep search).
    #[serde(default = "default_full_prob")]
    pub full_prob: f32,
    /// Optional legacy 1-ply/T=0.03 anchor sample share (ExIt 2.1 default `0.0` = disabled to
    /// eliminate shallow 1-ply dilution on `V_as` and temperature clash on `PiTiny`).
    #[serde(default = "default_anchor_ratio")]
    pub anchor_ratio: f32,
    /// L2 weight anchor regularization coefficient pulling `V_as` gently toward frozen Stage 1
    /// `anchor_v` (`grad += value_l2_anchor * (theta - theta_anchor)`, default `1e-3`).
    #[serde(default = "default_value_l2_anchor")]
    pub value_l2_anchor: f32,
    /// Soft KL anchor regularization weight pulling `PiTiny` toward frozen Stage 2 `PiTiny` (default `0.03`).
    #[serde(default = "default_policy_anchor_kl")]
    pub policy_anchor_kl: f32,
    /// Optional Dirichlet exploration noise weight injected into root priors on `full_sims` steps
    /// (ExIt 2.1 default `0.0` for clean Stage-3-consistent priors).
    #[serde(default = "default_root_noise_eps")]
    pub root_noise_eps: f32,
    /// Enable 11-condition Dueling `ΔV(c)` child orb prior init during 256-sim ExIt self-play
    /// (default `true`: empirically lifts 256-sim teacher quality while online default inference
    /// keeps `enable_cond_duel = false`).
    #[serde(default = "default_selfplay_cond_duel")]
    pub selfplay_cond_duel: bool,
    /// Enable Neyman VoI orb selection during 256-sim ExIt self-play (default `true`, matching
    /// the empirically verified asymmetric train-ON / eval-OFF optimum).
    #[serde(default = "default_selfplay_neyman_voi")]
    pub selfplay_neyman_voi: bool,
    pub budget_ms: u64,
    pub lambda: f32,
    pub c_scale: f32,
    pub visit_blend: f32,
    pub explore_eps: f32,
    pub max_steps: usize,
    pub contested_prob: f32,
    pub random_start_prob: f32,
    pub perturb_prob: f32,
    #[serde(default = "default_exit_delin_cost")]
    pub delin_cost_max: f32,
    #[serde(default)]
    pub curriculum_boost: CurriculumBoostConfig,
    pub value_epochs: usize,
    pub value_batch_size: usize,
    pub value_lr_start: f32,
    pub value_lr_end: f32,
    pub value_weight_decay: f32,
    pub policy_epochs: usize,
    pub policy_batch_size: usize,
    pub policy_lr_start: f32,
    pub policy_lr_end: f32,
    pub policy_weight_decay: f32,
    pub grad_clip_norm: f32,
    pub num_threads: usize,
    pub seed: u64,
    pub out_value_path: PathBuf,
    pub out_policy_path: PathBuf,
    pub metrics_path: Option<PathBuf>,
}

fn default_fast_sims() -> u32 {
    256
}

fn default_full_sims() -> u32 {
    256
}

fn default_full_prob() -> f32 {
    1.0
}

fn default_anchor_ratio() -> f32 {
    0.0
}

fn default_value_l2_anchor() -> f32 {
    1.0e-3
}

fn default_policy_anchor_kl() -> f32 {
    0.03
}

fn default_root_noise_eps() -> f32 {
    0.0
}

fn default_selfplay_cond_duel() -> bool {
    true
}

fn default_selfplay_neyman_voi() -> bool {
    true
}

fn default_exit_delin_cost() -> f32 {
    DEFAULT_DELINEATION_COST_MAX
}

impl Default for ExitHybridConfig {
    fn default() -> Self {
        Self {
            value_model_path: PathBuf::from("artifacts/v2_formal/v_as_stage1_16k.axv2"),
            policy_model_path: PathBuf::from("artifacts/v2_formal/pi_tiny_stage2_48k_e12.pxv2"),
            anchor_value_model_path: None,
            anchor_policy_model_path: None,
            rounds: 3,
            games_per_round: 12_000,
            sims_per_step: 256,
            fast_sims: default_fast_sims(),
            full_sims: default_full_sims(),
            full_prob: default_full_prob(),
            anchor_ratio: default_anchor_ratio(),
            value_l2_anchor: default_value_l2_anchor(),
            policy_anchor_kl: default_policy_anchor_kl(),
            root_noise_eps: default_root_noise_eps(),
            selfplay_cond_duel: default_selfplay_cond_duel(),
            selfplay_neyman_voi: default_selfplay_neyman_voi(),
            budget_ms: 5_000,
            lambda: 0.75,
            c_scale: 0.30,
            visit_blend: 0.20,
            explore_eps: 0.05,
            max_steps: 160,
            contested_prob: 0.60,
            random_start_prob: 0.30,
            perturb_prob: 0.35,
            delin_cost_max: DEFAULT_DELINEATION_COST_MAX,
            curriculum_boost: CurriculumBoostConfig::default(),
            value_epochs: 3,
            value_batch_size: 256,
            value_lr_start: 6.0e-5,
            value_lr_end: 1.5e-5,
            value_weight_decay: 1.0e-4,
            policy_epochs: 3,
            policy_batch_size: 512,
            policy_lr_start: 5.0e-4,
            policy_lr_end: 5.0e-5,
            policy_weight_decay: 1.0e-4,
            grad_clip_norm: 5.0,
            num_threads: 8,
            seed: 2027_0301,
            out_value_path: PathBuf::from("artifacts/v2_exit21/v_as_exit21.axv2"),
            out_policy_path: PathBuf::from("artifacts/v2_exit21/pi_tiny_exit21.pxv2"),
            metrics_path: Some(PathBuf::from("artifacts/v2_exit21/exit21_metrics.jsonl")),
        }
    }
}

/// Per-round ExIt 2.1 telemetry logged to stdout and optional JSONL.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExitRoundMetrics {
    pub round: usize,
    pub games: usize,
    pub sims_per_step: u32,
    pub fast_steps: usize,
    pub full_steps: usize,
    pub anchor_value_samples: usize,
    pub anchor_policy_samples: usize,
    #[serde(default)]
    pub value_anchor_rms: f32,
    pub value_lr: f32,
    pub policy_lr: f32,
    pub completion_rate: f32,
    pub full_goal_rate: f32,
    pub mean_utility: f32,
    pub mean_steps: f32,
    pub mean_sims_per_step: f32,
    pub value_train_samples: usize,
    pub value_val_samples: usize,
    pub value_train_loss: f32,
    pub value_val_loss: f32,
    pub value_val_v_loss: f32,
    pub value_val_s_loss: f32,
    pub policy_train_samples: usize,
    pub policy_val_samples: usize,
    pub policy_train_kl: f32,
    pub policy_val_kl: f32,
    pub policy_val_top1: f32,
    pub selfplay_secs: f64,
    pub value_train_secs: f64,
    pub policy_train_secs: f64,
    pub elapsed_secs: f64,
}

/// Summary returned upon completion of [`run_exit_v2_hybrid`].
#[derive(Debug, Clone)]
pub struct ExitHybridSummary {
    pub value_model: AfterstateNnue,
    pub policy_model: PiTiny,
    pub rounds_log: Vec<ExitRoundMetrics>,
    pub total_games: usize,
    pub total_value_samples: usize,
    pub total_policy_samples: usize,
    pub wall_secs: f64,
}

struct ExitPolicySampleRef {
    feat_start: u32,
    feat_len: u16,
    legal_mask_bits: u64,
    target_probs: [f32; PI_TINY_OUT_DIM],
    best_action_idx: u8,
}

struct FlatPolicyDataset {
    indices: Vec<u16>,
    weights: Vec<f32>,
    samples: Vec<ExitPolicySampleRef>,
}

impl FlatPolicyDataset {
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
    fn sample_features(&self, s: &ExitPolicySampleRef) -> (&[u16], &[f32]) {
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

#[inline]
fn masked_softmax_logits(
    logits: &[f32; PI_TINY_OUT_DIM],
    mask: &[bool; PI_TINY_OUT_DIM],
) -> [f32; PI_TINY_OUT_DIM] {
    let mut max_l = f32::NEG_INFINITY;
    for (&m, &l) in mask.iter().zip(logits.iter()) {
        if m && l > max_l {
            max_l = l;
        }
    }
    let mut probs = [0.0f32; PI_TINY_OUT_DIM];
    let mut sum = 0.0f32;
    for (i, (&m, &l)) in mask.iter().zip(logits.iter()).enumerate() {
        if m {
            let e = (l - max_l).clamp(-40.0, 0.0).exp();
            probs[i] = e;
            sum += e;
        }
    }
    if sum > 1e-12 {
        let inv = 1.0 / sum;
        for (p, &m) in probs.iter_mut().zip(mask.iter()) {
            if m {
                *p *= inv;
            }
        }
    }
    probs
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

struct RecordedAfterstate {
    features: Vec<SparseFeature>,
    next_b_v: f32,
    next_b_s: f32,
    has_next_b_v: bool,
    next_was_greedy: bool,
    dt_after: f32,
    duel_cond_idx: u8,
    duel_valid: bool,
    duel_orb_probs: [f32; NNUE_COND_DUEL_DIM],
    hs_cf_eligible: bool,
}

struct WorkerRolloutAcc {
    val_train: Vec<AviSample>,
    val_eval: Vec<AviSample>,
    pi_train: FlatPolicyDataset,
    pi_eval: FlatPolicyDataset,
    completed: usize,
    full_goal: usize,
    util_sum: f64,
    steps_sum: usize,
    sims_sum: u64,
    search_steps: usize,
    fast_steps: usize,
    full_steps: usize,
    anchor_val_samples: usize,
    anchor_pi_samples: usize,
}

impl WorkerRolloutAcc {
    fn new() -> Self {
        Self {
            val_train: Vec::new(),
            val_eval: Vec::new(),
            pi_train: FlatPolicyDataset::new(),
            pi_eval: FlatPolicyDataset::new(),
            completed: 0,
            full_goal: 0,
            util_sum: 0.0,
            steps_sum: 0,
            sims_sum: 0,
            search_steps: 0,
            fast_steps: 0,
            full_steps: 0,
            anchor_val_samples: 0,
            anchor_pi_samples: 0,
        }
    }

    fn merge(&mut self, mut other: Self) {
        self.val_train.append(&mut other.val_train);
        self.val_eval.append(&mut other.val_eval);
        self.pi_train.extend_from(other.pi_train);
        self.pi_eval.extend_from(other.pi_eval);
        self.completed += other.completed;
        self.full_goal += other.full_goal;
        self.util_sum += other.util_sum;
        self.steps_sum += other.steps_sum;
        self.sims_sum += other.sims_sum;
        self.search_steps += other.search_steps;
        self.fast_steps += other.fast_steps;
        self.full_steps += other.full_steps;
        self.anchor_val_samples += other.anchor_val_samples;
        self.anchor_pi_samples += other.anchor_pi_samples;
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

fn sample_exit_task(
    value_model: &AfterstateNnue,
    cfg: &ExitHybridConfig,
    boost: &CurriculumBoostConfig,
    rng: &mut FastRng,
) -> CurriculumTaskV1 {
    let mut t1 = sample_curriculum_v1_task_with_boost(rng, boost);
    maybe_perturb_task(&mut t1, cfg.perturb_prob, rng);
    if rng.next_f32() >= cfg.contested_prob {
        return t1;
    }
    let mut t2 = sample_curriculum_v1_task_with_boost(rng, boost);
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
        let acc = value_model.prepare_static(&ctx);
        let st = ExpertState::initial(&t.spec);
        let sec_cost = speed_pref_to_lambda(t.step_cost_u) / 2.5;
        let mut leaves = 0u64;
        let (_, vp) = eval_state_1ply_best_train(
            value_model,
            &acc,
            &st,
            &t.spec,
            &ctx,
            sec_cost,
            t.horizon_limit,
            0,
            false,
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

/// Build an improved policy target over root legal actions combining Gumbel Completed-Q
/// (`compute_completed_q_and_policy`) with the normalized HybridMcts visit distribution.
/// `extra_legal_bits` lets JIT-HS-masked actions remain in the softmax denominator with 0.0 target
/// probability so `PiTiny` learns to suppress them online as well.
fn build_improved_root_policy_target(
    root_stats: &[HybridRootActionStats],
    extra_legal_bits: u64,
    root_v_pi: f32,
    c_scale: f32,
    visit_blend: f32,
) -> Option<(u64, [f32; PI_TINY_OUT_DIM], u8)> {
    let m = root_stats.len();
    if m == 0 {
        return None;
    }
    let mut union_bits = extra_legal_bits;
    for st in root_stats {
        union_bits |= 1u64 << action_index(st.action);
    }
    if union_bits.count_ones() < 2 {
        return None;
    }
    if m == 1 {
        let a_idx = action_index(root_stats[0].action);
        let mut target_probs = [0.0f32; PI_TINY_OUT_DIM];
        target_probs[a_idx] = 1.0;
        return Some((union_bits, target_probs, a_idx as u8));
    }

    let mut priors = [0.0f32; EXPERT_ACTION_COUNT];
    let mut log_probs = [0.0f32; EXPERT_ACTION_COUNT];
    let mut visits = [0u32; EXPERT_ACTION_COUNT];
    let mut q_vals = [0.0f32; EXPERT_ACTION_COUNT];
    let mut p_sum = 0.0f32;
    let mut v_sum = 0u64;

    for i in 0..m {
        let p = root_stats[i].prior.max(1e-6);
        priors[i] = p;
        p_sum += p;
        visits[i] = root_stats[i].visits;
        v_sum += u64::from(root_stats[i].visits);
        q_vals[i] = if root_stats[i].score.is_finite() {
            root_stats[i].score
        } else {
            root_v_pi
        };
    }
    let inv_p = if p_sum > 1e-12 {
        1.0 / p_sum
    } else {
        1.0 / m as f32
    };
    for i in 0..m {
        priors[i] *= inv_p;
        log_probs[i] = priors[i].max(1e-12).ln();
    }

    let mut out_cq = [0.0f32; EXPERT_ACTION_COUNT];
    let mut out_sigma = [0.0f32; EXPERT_ACTION_COUNT];
    let mut cq_probs = [0.0f32; EXPERT_ACTION_COUNT];
    compute_completed_q_and_policy(
        &log_probs[..m],
        &priors[..m],
        &visits[..m],
        &q_vals[..m],
        root_v_pi,
        50.0,
        c_scale.clamp(0.05, 2.0),
        true,
        &mut out_cq[..m],
        &mut out_sigma[..m],
        &mut cq_probs[..m],
    );

    let vb = if v_sum > m as u64 {
        visit_blend.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let inv_v = if v_sum > 0 { 1.0 / v_sum as f32 } else { 0.0 };

    let mut legal_bits = union_bits;
    let mut target_probs = [0.0f32; PI_TINY_OUT_DIM];
    let mut sum_t = 0.0f32;
    let mut best_idx = 0usize;
    let mut best_p = -1.0f32;

    for i in 0..m {
        let a_idx = action_index(root_stats[i].action);
        legal_bits |= 1u64 << a_idx;
        let vp = visits[i] as f32 * inv_v;
        let blended = ((1.0 - vb) * cq_probs[i] + vb * vp).max(0.0);
        target_probs[a_idx] = blended;
        sum_t += blended;
        if blended > best_p {
            best_p = blended;
            best_idx = a_idx;
        }
    }
    if sum_t <= 1e-12 || !sum_t.is_finite() {
        return None;
    }
    let inv_t = 1.0 / sum_t;
    for i in 0..m {
        target_probs[action_index(root_stats[i].action)] *= inv_t;
    }
    Some((legal_bits, target_probs, best_idx as u8))
}

/// Run one HybridMcts ExIt 2.0 self-play game with KataGo Playout-Cap Randomization (PCR):
/// - Fast steps (`fast_sims`, probability `1 - full_prob`): collect `V_as` trajectory only;
/// - Full steps (`full_sims`, probability `full_prob`): inject lightweight root prior exploration
///   noise and collect both `V_as` trajectory and pure Gumbel Completed-Q `PiTiny` policy target.
fn run_exit_game(
    value_model: &AfterstateNnue,
    policy_model: &PiTiny,
    cfg: &ExitHybridConfig,
    game_seed: u64,
    is_val: bool,
    solver: &mut AfterstateSolver,
    acc: &mut WorkerRolloutAcc,
) {
    let mut rng = FastRng::new(game_seed);
    let task = sample_exit_task(value_model, cfg, &cfg.curriculum_boost, &mut rng);
    let spec = &task.spec;
    let v_ctx = AfterstateStaticContext::new(
        spec,
        task.quality_tiers,
        task.utility_weights,
        task.step_cost_u,
        task.horizon_limit.is_some(),
    );
    let v_acc = value_model.prepare_static(&v_ctx);
    let pi_ctx = StaticFeatureContextV2::new(
        spec,
        task.quality_tiers,
        task.utility_weights,
        task.step_cost_u,
        task.horizon_limit.is_some(),
    );
    let pi_acc = policy_model.prepare_static(&pi_ctx);
    let sec_cost = speed_pref_to_lambda(task.step_cost_u) / 2.5;
    let max_steps_u16 = cfg.max_steps.min(u16::MAX as usize).max(1) as u16;
    solver.reset_search_cache();

    let (mut state, mut h_rem) = if rng.next_f32() < cfg.random_start_prob {
        generate_random_start_state_train(&task, &v_ctx, &mut rng)
    } else {
        (ExpertState::initial(spec), task.horizon_limit)
    };

    let mut traj: Vec<RecordedAfterstate> = Vec::with_capacity(48);
    let mut branches = [AfterstateBranch::Terminal {
        prob: 0.0,
        succeeded: false,
        state,
    }; 2];
    let mut steps = 0usize;
    let mut zero_streak = 0u8;
    let mut just_used_hs = false;
    let mut truncated = false;
    let full_prob = cfg.full_prob.clamp(0.0, 1.0);

    while !state.is_terminal(spec) {
        if h_rem == Some(0) || steps >= cfg.max_steps {
            truncated = true;
            break;
        }

        let is_full_step = full_prob >= 1.0 || (full_prob > 0.0 && rng.next_f32() < full_prob);
        let step_sims = if is_full_step {
            cfg.full_sims.max(8)
        } else {
            cfg.fast_sims.max(8)
        };
        let step_noise_eps = if is_full_step && !is_val {
            cfg.root_noise_eps.clamp(0.0, 0.5)
        } else {
            0.0
        };

        solver.config = AfterstateSearchConfig {
            mode: AfterstateSearchMode::HybridMcts,
            budget_ms: cfg.budget_ms.max(10),
            deep_max_iters: Some(step_sims),
            enable_adaptive_time: false,
            enable_cond_duel: cfg.selfplay_cond_duel,
            enable_neyman_voi: cfg.selfplay_neyman_voi,
            enable_jit_hs: true,
            hybrid_root_noise_eps: step_noise_eps,
            hybrid_root_noise_seed: game_seed ^ (steps as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
            step_cost_u: task.step_cost_u,
            horizon_rem: h_rem,
            max_steps: max_steps_u16,
            ..AfterstateSearchConfig::default()
        };

        let (solve_out, raw_root_stats) = solver.solve_hybrid_with_root_stats(
            value_model,
            policy_model,
            &state,
            spec,
            &v_ctx,
            &v_acc,
            &pi_ctx,
            &pi_acc,
        );
        let Some(adj_root) = adjust_exit_root_stats_for_train(
            &raw_root_stats,
            &state,
            spec,
            &v_ctx,
            h_rem,
            zero_streak,
            just_used_hs,
        ) else {
            truncated = true;
            break;
        };
        let root_stats = &adj_root.stats;

        if !solve_out.in_deterministic_kill_zone {
            acc.sims_sum += solve_out.sims;
            acc.search_steps += 1;
            if is_full_step {
                acc.full_steps += 1;
            } else {
                acc.fast_steps += 1;
            }
        }

        let root_v = adj_root.best_vp.v_craft.clamp(0.0, 1.0);
        let root_s = adj_root.best_vp.seconds.clamp(1.0, 180.0);
        let root_v_pi = root_v - sec_cost * root_s;

        // KataGo PCR policy target pruning: collect PiTiny targets strictly on full-search steps
        // (using clean un-noised root priors + Gumbel Completed-Q under JIT-HS and smooth c_delin).
        let improved_policy = if is_full_step
            && !solve_out.in_deterministic_kill_zone
            && adj_root.base_legal_bits.count_ones() >= 2
        {
            build_improved_root_policy_target(
                root_stats,
                adj_root.base_legal_bits,
                root_v_pi,
                cfg.c_scale,
                cfg.visit_blend,
            )
        } else {
            None
        };

        if let Some((legal_bits, target_probs, best_idx)) = improved_policy {
            let sp = pi_ctx.encode_state_sparse(&state, h_rem);
            let dst_pi = if is_val {
                &mut acc.pi_eval
            } else {
                &mut acc.pi_train
            };
            let feat_start = dst_pi.indices.len() as u32;
            dst_pi.indices.extend_from_slice(sp.indices());
            dst_pi.weights.extend_from_slice(sp.weights());
            dst_pi.samples.push(ExitPolicySampleRef {
                feat_start,
                feat_len: sp.len() as u16,
                legal_mask_bits: legal_bits,
                target_probs,
                best_action_idx: best_idx,
            });
        }

        // Action selection: greedy JIT-HS + c_delin action (with small exploration sampled from improved policy)
        let greedy_action = adj_root.best_action;
        let mut chosen = greedy_action;
        if let Some((_, ref target_probs, _)) = improved_policy
            && root_stats.len() > 1
            && rng.next_f32() < cfg.explore_eps
        {
            let mut u = rng.next_f32();
            for st in root_stats {
                if zero_streak >= 2 && is_zero_step_free_action(st.action) {
                    continue;
                }
                let p = target_probs[action_index(st.action)];
                if u <= p {
                    chosen = st.action;
                    break;
                }
                u -= p;
            }
        }
        if zero_streak >= 2 && is_zero_step_free_action(chosen) {
            if let Some(alt) = root_stats
                .iter()
                .find(|s| !is_zero_step_free_action(s.action))
            {
                chosen = alt.action;
            } else {
                truncated = true;
                break;
            }
        }

        let is_greedy = chosen == greedy_action;
        let dt = f32::from(chosen.animation_seconds());

        if let Some(prev) = traj.last_mut()
            && prev.dt_after == 0.0
        {
            prev.next_b_v = root_v;
            prev.next_b_s = root_s;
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

        if is_zero_step_free_action(chosen) {
            zero_streak += 1;
            just_used_hs = chosen == ExpertAction::HeartAndSoul;
            let Some(ns) = apply_zero_step_free_action(&state, spec, chosen) else {
                truncated = true;
                break;
            };
            state = ns;
            continue;
        }

        zero_streak = 0;
        just_used_hs = false;
        if chosen.advances_step() {
            h_rem = h_rem.map(|h| h.saturating_sub(1));
        }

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
                let feats = combine_afterstate_sparse(
                    value_model.feature_version,
                    &v_ctx,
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
                    hs_cf_eligible: is_hs_cf_eligible(&afterstate),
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

    if completed {
        acc.completed += 1;
    }
    if full_goal {
        acc.full_goal += 1;
    }
    acc.util_sum += f64::from(utility);
    acc.steps_sum += steps;

    // Reverse TD(λ) target computation matching `avi_v2` P0 160s bust/timeout penalty
    let lambda = cfg.lambda.clamp(0.0, 1.0);
    if !traj.is_empty() {
        let mut g_v = if completed { utility } else { 0.0 };
        let mut g_s = if completed {
            0.0
        } else {
            BROKEN_TERMINAL_PENALTY_SECONDS
        };
        let mut ep_samples = Vec::with_capacity(traj.len());
        for (rev_idx, rec) in traj.into_iter().rev().enumerate() {
            if rev_idx == 0 {
                if truncated {
                    g_v = 0.0;
                    g_s = BROKEN_TERMINAL_PENALTY_SECONDS;
                } else if !rec.next_was_greedy {
                    g_v = rec.next_b_v;
                    g_s = rec.next_b_s;
                } else if !completed {
                    g_v = 0.0;
                    g_s = (rec.dt_after + BROKEN_TERMINAL_PENALTY_SECONDS).min(180.0);
                } else {
                    g_v = utility;
                    g_s = rec.dt_after.max(1.0);
                }
            } else if !rec.next_was_greedy {
                g_v = rec.next_b_v;
                g_s = rec.next_b_s;
            } else {
                g_v = (1.0 - lambda) * rec.next_b_v + lambda * g_v;
                g_s = (1.0 - lambda) * rec.next_b_s + lambda * (rec.dt_after + g_s);
            }
            let tv = g_v.clamp(0.0, 1.0);
            let ts = g_s.clamp(1.0, 180.0);
            if !is_val
                && rec.hs_cf_eligible
                && rng.next_f32() < HS_ACTIVE_COUNTERFACTUAL_PROB
                && let Some(twin_feats) =
                    make_hs_active_counterfactual_twin(value_model.feature_version, &rec.features)
            {
                ep_samples.push(AviSample {
                    features: twin_feats,
                    target_v: tv,
                    target_s: ts,
                    duel_cond_idx: rec.duel_cond_idx,
                    duel_valid: false,
                    duel_next_b_v: 0.0,
                    duel_orb_probs: [0.0; NNUE_COND_DUEL_DIM],
                });
            }
            ep_samples.push(AviSample {
                features: rec.features,
                target_v: tv,
                target_s: ts,
                duel_cond_idx: rec.duel_cond_idx,
                duel_valid: rec.duel_valid && rec.has_next_b_v,
                duel_next_b_v: rec.next_b_v.clamp(0.0, 1.0),
                duel_orb_probs: rec.duel_orb_probs,
            });
        }
        ep_samples.reverse();
        let dst_val = if is_val {
            &mut acc.val_eval
        } else {
            &mut acc.val_train
        };
        dst_val.extend(ep_samples);
    }
}

/// Run one fast Stage 1/2 anti-forgetting anchor replay game on unbiased general `curriculum_v1`:
/// - Uses frozen Stage 1 `anchor_v` 1-ply Bellman + `TD(λ)` for general `V_as` replay samples;
/// - On a PCR-matched fraction of steps, generates exact Stage 2 1-ply (75%) / 2-ply (25%)
///   low-temperature (`T = 0.03`) masked softmax policy targets for `PiTiny` anti-forgetting.
fn run_anchor_game(
    anchor_v: &AfterstateNnue,
    cfg: &ExitHybridConfig,
    game_seed: u64,
    acc: &mut WorkerRolloutAcc,
) {
    let mut rng = FastRng::new(game_seed);
    let task = sample_exit_task(anchor_v, cfg, &CurriculumBoostConfig::none(), &mut rng);
    let spec = &task.spec;
    let v_ctx = AfterstateStaticContext::new(
        spec,
        task.quality_tiers,
        task.utility_weights,
        task.step_cost_u,
        task.horizon_limit.is_some(),
    );
    let v_acc = anchor_v.prepare_static(&v_ctx);
    let pi_ctx = StaticFeatureContextV2::new(
        spec,
        task.quality_tiers,
        task.utility_weights,
        task.step_cost_u,
        task.horizon_limit.is_some(),
    );
    let sec_cost = speed_pref_to_lambda(task.step_cost_u) / 2.5;
    let max_steps_u16 = cfg.max_steps.min(u16::MAX as usize).max(1) as u16;
    let pi_sample_prob = cfg.full_prob.clamp(0.15, 1.0);

    let (mut state, mut h_rem) = if rng.next_f32() < cfg.random_start_prob {
        generate_random_start_state_train(&task, &v_ctx, &mut rng)
    } else {
        (ExpertState::initial(spec), task.horizon_limit)
    };

    let mut traj: Vec<RecordedAfterstate> = Vec::with_capacity(48);
    let mut branches = [AfterstateBranch::Terminal {
        prob: 0.0,
        succeeded: false,
        state,
    }; 2];
    let mut actions = [ExpertAction::BasicSynthesis; EXPERT_ACTION_COUNT];
    let mut base_actions = [ExpertAction::BasicSynthesis; EXPERT_ACTION_COUNT];
    let mut vps = [ValuePair::default(); EXPERT_ACTION_COUNT];
    let mut steps = 0usize;
    let mut zero_streak = 0u8;
    let mut just_used_hs = false;
    let mut truncated = false;
    let mut leaves = 0u64;

    while !state.is_terminal(spec) {
        if h_rem == Some(0) || steps >= cfg.max_steps {
            truncated = true;
            break;
        }
        let (n, base_n) = filter_legal_actions_train_with_base(
            &state,
            spec,
            &v_ctx,
            h_rem,
            true,
            zero_streak,
            just_used_hs,
            &mut actions,
            &mut base_actions,
        );
        if n == 0 {
            truncated = true;
            break;
        }

        for i in 0..n {
            vps[i] = eval_action_1ply_train(
                anchor_v,
                &v_acc,
                &state,
                spec,
                &v_ctx,
                actions[i],
                sec_cost,
                h_rem,
                zero_streak,
                max_steps_u16,
                &mut leaves,
            );
        }

        let mut scores = [f32::NEG_INFINITY; EXPERT_ACTION_COUNT];
        let mut best_i = 0usize;
        let mut best_vp = vps[0];
        let mut best_sc = f32::NEG_INFINITY;
        for i in 0..n {
            let sc = vps[i].score(sec_cost);
            scores[i] = sc;
            if sc > best_sc {
                best_sc = sc;
                best_vp = vps[i];
                best_i = i;
            }
        }
        if !best_sc.is_finite() {
            truncated = true;
            break;
        }

        // Exact Stage 2 1-ply (75%) / 2-ply (25%) masked softmax anchor policy sample
        if base_n >= 2 && rng.next_f32() < pi_sample_prob {
            let mut q_final = scores;
            if n >= 2 && rng.next_f32() < 0.25 {
                let mut order = [0usize; EXPERT_ACTION_COUNT];
                let mut m = 0usize;
                for (i, &sc) in scores.iter().enumerate().take(n) {
                    if sc.is_finite() {
                        order[m] = i;
                        m += 1;
                    }
                }
                order[..m].sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
                let top_k = m.min(8);
                for &idx in &order[..top_k] {
                    let vp2 = eval_action_2ply_train(
                        anchor_v,
                        &v_acc,
                        &state,
                        spec,
                        &v_ctx,
                        actions[idx],
                        sec_cost,
                        h_rem,
                        zero_streak,
                        max_steps_u16,
                        &mut leaves,
                    );
                    q_final[idx] = vp2.score(sec_cost);
                }
            }

            let mut max_q = f32::NEG_INFINITY;
            let mut legal_bits = 0u64;
            for &ba in &base_actions[..base_n] {
                legal_bits |= 1u64 << action_index(ba);
            }
            let mut best_a_idx = action_index(actions[best_i]);
            for i in 0..n {
                if q_final[i].is_finite() {
                    let a_idx = action_index(actions[i]);
                    legal_bits |= 1u64 << a_idx;
                    if q_final[i] > max_q {
                        max_q = q_final[i];
                        best_a_idx = a_idx;
                    }
                }
            }
            if max_q.is_finite() && legal_bits.count_ones() >= 2 {
                const TEMP: f32 = 0.03;
                let mut target_probs = [0.0f32; PI_TINY_OUT_DIM];
                let mut sum_e = 0.0f32;
                for i in 0..n {
                    if q_final[i].is_finite() {
                        let a_idx = action_index(actions[i]);
                        let e = ((q_final[i] - max_q) / TEMP).clamp(-40.0, 0.0).exp();
                        target_probs[a_idx] = e;
                        sum_e += e;
                    }
                }
                if sum_e > 1e-12 && sum_e.is_finite() {
                    let inv = 1.0 / sum_e;
                    for i in 0..n {
                        if q_final[i].is_finite() {
                            target_probs[action_index(actions[i])] *= inv;
                        }
                    }
                    let sp = pi_ctx.encode_state_sparse(&state, h_rem);
                    let feat_start = acc.pi_train.indices.len() as u32;
                    acc.pi_train.indices.extend_from_slice(sp.indices());
                    acc.pi_train.weights.extend_from_slice(sp.weights());
                    acc.pi_train.samples.push(ExitPolicySampleRef {
                        feat_start,
                        feat_len: sp.len() as u16,
                        legal_mask_bits: legal_bits,
                        target_probs,
                        best_action_idx: best_a_idx as u8,
                    });
                    acc.anchor_pi_samples += 1;
                }
            }
        }

        let mut chosen_i = best_i;
        if n >= 2 && rng.next_f32() < 0.08 {
            let mut valid_idx = [0usize; EXPERT_ACTION_COUNT];
            let mut vn = 0usize;
            for (i, &sc) in scores.iter().enumerate().take(n) {
                if sc.is_finite() {
                    valid_idx[vn] = i;
                    vn += 1;
                }
            }
            if vn > 0 {
                chosen_i = valid_idx[rng.gen_usize(vn)];
            }
        }
        let chosen = actions[chosen_i];
        let is_greedy = chosen_i == best_i;
        let dt = f32::from(chosen.animation_seconds());
        let root_v = best_vp.v_craft.clamp(0.0, 1.0);
        let root_s = best_vp.seconds.clamp(1.0, 180.0);

        if let Some(prev) = traj.last_mut()
            && prev.dt_after == 0.0
        {
            prev.next_b_v = root_v;
            prev.next_b_s = root_s;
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
        if is_zero_step_free_action(chosen) {
            zero_streak += 1;
            just_used_hs = chosen == ExpertAction::HeartAndSoul;
            let Some(ns) = apply_zero_step_free_action(&state, spec, chosen) else {
                truncated = true;
                break;
            };
            state = ns;
            continue;
        }
        zero_streak = 0;
        just_used_hs = false;
        if chosen.advances_step() {
            h_rem = h_rem.map(|h| h.saturating_sub(1));
        }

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
                let feats = combine_afterstate_sparse(
                    anchor_v.feature_version,
                    &v_ctx,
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
                    hs_cf_eligible: is_hs_cf_eligible(&afterstate),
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
    let lambda = cfg.lambda.clamp(0.0, 1.0);
    if !traj.is_empty() {
        let mut g_v = if completed { utility } else { 0.0 };
        let mut g_s = if completed {
            0.0
        } else {
            BROKEN_TERMINAL_PENALTY_SECONDS
        };
        let mut ep_samples = Vec::with_capacity(traj.len());
        for (rev_idx, rec) in traj.into_iter().rev().enumerate() {
            if rev_idx == 0 {
                if truncated {
                    g_v = 0.0;
                    g_s = BROKEN_TERMINAL_PENALTY_SECONDS;
                } else if !rec.next_was_greedy {
                    g_v = rec.next_b_v;
                    g_s = rec.next_b_s;
                } else if !completed {
                    g_v = 0.0;
                    g_s = (rec.dt_after + BROKEN_TERMINAL_PENALTY_SECONDS).min(180.0);
                } else {
                    g_v = utility;
                    g_s = rec.dt_after.max(1.0);
                }
            } else if !rec.next_was_greedy {
                g_v = rec.next_b_v;
                g_s = rec.next_b_s;
            } else {
                g_v = (1.0 - lambda) * rec.next_b_v + lambda * g_v;
                g_s = (1.0 - lambda) * rec.next_b_s + lambda * (rec.dt_after + g_s);
            }
            let tv = g_v.clamp(0.0, 1.0);
            let ts = g_s.clamp(1.0, 180.0);
            if rec.hs_cf_eligible
                && rng.next_f32() < HS_ACTIVE_COUNTERFACTUAL_PROB
                && let Some(twin_feats) =
                    make_hs_active_counterfactual_twin(anchor_v.feature_version, &rec.features)
            {
                ep_samples.push(AviSample {
                    features: twin_feats,
                    target_v: tv,
                    target_s: ts,
                    duel_cond_idx: rec.duel_cond_idx,
                    duel_valid: false,
                    duel_next_b_v: 0.0,
                    duel_orb_probs: [0.0; NNUE_COND_DUEL_DIM],
                });
            }
            ep_samples.push(AviSample {
                features: rec.features,
                target_v: tv,
                target_s: ts,
                duel_cond_idx: rec.duel_cond_idx,
                duel_valid: rec.duel_valid && rec.has_next_b_v,
                duel_next_b_v: rec.next_b_v.clamp(0.0, 1.0),
                duel_orb_probs: rec.duel_orb_probs,
            });
        }
        ep_samples.reverse();
        acc.anchor_val_samples += ep_samples.len();
        acc.val_train.extend(ep_samples);
    }
}

fn eval_value_dataset(model: &AfterstateNnue, samples: &[AviSample]) -> (f32, f32, f32) {
    if samples.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let (lt, lv, ls) = samples
        .par_iter()
        .map(|s| {
            let cache = model.forward_train_sparse(&s.features);
            let (t, v, se, _, _) =
                AfterstateNnue::compute_avi_loss_and_grad(cache.out, s.target_v, s.target_s);
            (f64::from(t), f64::from(v), f64::from(se))
        })
        .reduce(|| (0.0, 0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2));
    let n = samples.len() as f64;
    ((lt / n) as f32, (lv / n) as f32, (ls / n) as f32)
}

fn eval_policy_dataset(model: &PiTiny, ds: &FlatPolicyDataset) -> (f32, f32) {
    if ds.samples.is_empty() {
        return (0.0, 0.0);
    }
    let (kl_sum, hits) = (0..ds.samples.len())
        .into_par_iter()
        .map(|si| {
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
            (
                f64::from(kl),
                u64::from(pred_best == usize::from(s.best_action_idx)),
            )
        })
        .reduce(|| (0.0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
    let n = ds.samples.len() as f64;
    ((kl_sum / n) as f32, (hits as f64 / n) as f32)
}

/// Add L2 weight anchor regularization gradient `lambda * (theta - theta_anchor)` onto `grads`
/// for all `AfterstateNnue` parameters to gently prevent catastrophic forgetting of Stage 1 `V_as`.
fn add_value_l2_anchor_grad(
    model: &AfterstateNnue,
    anchor: &AfterstateNnue,
    lambda: f32,
    grads: &mut AfterstateNnueGrads,
) {
    if lambda <= 0.0 {
        return;
    }
    let add_slice = |g: &mut [f32], p: &[f32], a: &[f32]| {
        for ((gi, &pi), &ai) in g.iter_mut().zip(p.iter()).zip(a.iter()) {
            *gi += lambda * (pi - ai);
        }
    };
    add_slice(&mut grads.w1, &model.w1, &anchor.w1);
    add_slice(&mut grads.b1, &model.b1, &anchor.b1);
    add_slice(&mut grads.w2, &model.w2, &anchor.w2);
    add_slice(&mut grads.b2, &model.b2, &anchor.b2);
    add_slice(&mut grads.w3, &model.w3, &anchor.w3);
    add_slice(&mut grads.b3, &model.b3, &anchor.b3);
    add_slice(&mut grads.w4, &model.w4, &anchor.w4);
    add_slice(&mut grads.b4, &model.b4, &anchor.b4);
    if model.has_condition_dueling && anchor.has_condition_dueling {
        add_slice(&mut grads.w_dv, &model.w_dv, &anchor.w_dv);
        add_slice(&mut grads.b_dv, &model.b_dv, &anchor.b_dv);
    }
}

/// Compute RMS parameter distance `sqrt(mean((theta - theta_anchor)^2))` between `model` and `anchor`.
fn compute_value_anchor_rms(model: &AfterstateNnue, anchor: &AfterstateNnue) -> f32 {
    if model.in_dim != anchor.in_dim
        || model.h2_dim != anchor.h2_dim
        || model.pairwise != anchor.pairwise
    {
        return 0.0;
    }
    let mut sum_sq = 0.0f64;
    let mut count = 0usize;
    let mut acc_slice = |p: &[f32], a: &[f32]| {
        for (&pi, &ai) in p.iter().zip(a.iter()) {
            let d = f64::from(pi - ai);
            sum_sq += d * d;
        }
        count += p.len();
    };
    acc_slice(&model.w1, &anchor.w1);
    acc_slice(&model.b1, &anchor.b1);
    acc_slice(&model.w2, &anchor.w2);
    acc_slice(&model.b2, &anchor.b2);
    acc_slice(&model.w3, &anchor.w3);
    acc_slice(&model.b3, &anchor.b3);
    acc_slice(&model.w4, &anchor.w4);
    acc_slice(&model.b4, &anchor.b4);
    if model.has_condition_dueling && anchor.has_condition_dueling {
        acc_slice(&model.w_dv, &anchor.w_dv);
        acc_slice(&model.b_dv, &anchor.b_dv);
    }
    if count == 0 {
        0.0
    } else {
        (sum_sq / count as f64).sqrt() as f32
    }
}

/// Execute Stage 3 Hybrid-MCTS ExIt 2.1 alternating fine-tuning (`exit-v2-hybrid`).
pub fn run_exit_v2_hybrid(cfg: &ExitHybridConfig) -> Result<ExitHybridSummary, String> {
    let t0 = Instant::now();
    let mut value_model = AfterstateNnue::load_from_file(&cfg.value_model_path)?;
    let mut policy_model = PiTiny::load_from_file(&cfg.policy_model_path)?;

    let anchor_v = match cfg.anchor_value_model_path.as_deref() {
        Some(p) => AfterstateNnue::load_from_file(p)?,
        None => value_model.clone(),
    };
    let anchor_pi = match cfg.anchor_policy_model_path.as_deref() {
        Some(p) => PiTiny::load_from_file(p)?,
        None => policy_model.clone(),
    };

    let value_l2_anchor = cfg.value_l2_anchor.clamp(0.0, 1.0);
    if value_l2_anchor > 0.0
        && (value_model.in_dim != anchor_v.in_dim
            || value_model.h2_dim != anchor_v.h2_dim
            || value_model.pairwise != anchor_v.pairwise)
    {
        return Err(format!(
            "exit-v2-hybrid anchor value model shape mismatch: model=({}d, h2={}, pw={}) vs anchor=({}d, h2={}, pw={})",
            value_model.in_dim,
            value_model.h2_dim,
            value_model.pairwise,
            anchor_v.in_dim,
            anchor_v.h2_dim,
            anchor_v.pairwise
        ));
    }

    let threads = cfg.num_threads.clamp(1, 64);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .map_err(|e| format!("build exit rayon pool: {e}"))?;

    let rounds = cfg.rounds.max(1);
    let games_per_round = cfg.games_per_round.max(1);
    let anchor_ratio = cfg.anchor_ratio.clamp(0.0, 0.75);
    let anchor_games = if anchor_ratio > 1e-4 {
        ((games_per_round as f32) * (anchor_ratio / (1.0 - anchor_ratio).max(0.05)))
            .round()
            .max(1.0) as usize
    } else {
        0
    };
    let policy_anchor_kl = cfg.policy_anchor_kl.clamp(0.0, 0.5);
    let eff_avg_sims = ((1.0 - cfg.full_prob.clamp(0.0, 1.0)) * cfg.fast_sims as f32
        + cfg.full_prob.clamp(0.0, 1.0) * cfg.full_sims as f32)
        .round() as u32;

    println!(
        "[exit-v2-hybrid] ExIt 2.1 | V_as={} ({}d h2={} act={}) + PiTiny={} | rounds={} games/r={} (+{} anchor) | search=({}/{} @ {:.0}% full, ~{} avg) | v_l2_anc={:.1e} kl_anc={:.3} c_scale={:.2} vb={:.2} noise={:.2} threads={} boost=(4c:{:.0}%,lv50:{:.0}%)",
        cfg.value_model_path.display(),
        value_model.in_dim,
        value_model.h2_dim,
        value_model.activation.name(),
        cfg.policy_model_path.display(),
        rounds,
        games_per_round,
        anchor_games,
        cfg.fast_sims,
        cfg.full_sims,
        cfg.full_prob * 100.0,
        eff_avg_sims,
        value_l2_anchor,
        policy_anchor_kl,
        cfg.c_scale,
        cfg.visit_blend,
        cfg.root_noise_eps,
        threads,
        cfg.curriculum_boost.b4_no_robust_boost * 100.0,
        cfg.curriculum_boost.lv50_64_no_manip_boost * 100.0,
    );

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

    let mut val_adam = AdamState::new_for_model(&value_model);
    let mut val_grads = AfterstateNnueGrads::zeros_for_model(&value_model);
    let mut val_scratch = ParallelSgdScratch::new(threads, &value_model);
    let mut pi_adam = PiAdamWState::new();
    let mut pi_chunk_grads: Vec<PiTinyGrads> = (0..threads).map(|_| PiTinyGrads::zeros()).collect();
    let mut pi_grads = PiTinyGrads::zeros();
    let mut shuffle_rng = FastRng::new(cfg.seed ^ 0xD1B5_4A32_D192_ED03);

    let mut rounds_log = Vec::with_capacity(rounds);
    let mut total_games = 0usize;
    let mut total_value_samples = 0usize;
    let mut total_policy_samples = 0usize;

    for r in 0..rounds {
        // 1. Multi-threaded HybridMcts PCR self-play + Stage 1/2 anti-forgetting anchor replay
        let t_sp = Instant::now();
        let round_seed = cfg
            .seed
            .wrapping_add((r as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mut rolled = pool.install(|| {
            (0..games_per_round)
                .into_par_iter()
                .fold(
                    || {
                        (
                            AfterstateSolver::new(AfterstateSearchConfig::default()),
                            WorkerRolloutAcc::new(),
                        )
                    },
                    |(mut solver, mut acc), g_idx| {
                        let g_seed =
                            round_seed ^ (g_idx as u64 + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                        let is_val = games_per_round >= 20 && (g_idx % 20 == 0);
                        run_exit_game(
                            &value_model,
                            &policy_model,
                            cfg,
                            g_seed,
                            is_val,
                            &mut solver,
                            &mut acc,
                        );
                        (solver, acc)
                    },
                )
                .map(|(_, acc)| acc)
                .reduce(WorkerRolloutAcc::new, |mut a, b| {
                    a.merge(b);
                    a
                })
        });

        if anchor_games > 0 {
            let anchor_seed = round_seed ^ 0xA11C_04E2_2027_0001;
            let anchor_acc = pool.install(|| {
                (0..anchor_games)
                    .into_par_iter()
                    .fold(WorkerRolloutAcc::new, |mut acc, g_idx| {
                        let g_seed =
                            anchor_seed ^ (g_idx as u64 + 1).wrapping_mul(0x94D0_49BB_1331_11EB);
                        run_anchor_game(&anchor_v, cfg, g_seed, &mut acc);
                        acc
                    })
                    .reduce(WorkerRolloutAcc::new, |mut a, b| {
                        a.merge(b);
                        a
                    })
            });
            rolled.val_train.extend(anchor_acc.val_train);
            rolled.pi_train.extend_from(anchor_acc.pi_train);
            rolled.anchor_val_samples += anchor_acc.anchor_val_samples;
            rolled.anchor_pi_samples += anchor_acc.anchor_pi_samples;
        }
        let selfplay_secs = t_sp.elapsed().as_secs_f64();

        total_games += games_per_round;
        total_value_samples += rolled.val_train.len() + rolled.val_eval.len();
        total_policy_samples += rolled.pi_train.samples.len() + rolled.pi_eval.samples.len();

        // Global multi-round cosine annealing window `[r/rounds, (r+1)/rounds]`
        let r_start_frac = r as f32 / rounds as f32;
        let r_end_frac = (r + 1) as f32 / rounds as f32;

        // 2. Value network low-LR warm-start fine-tuning (deterministic Rayon parallel SGD)
        let t_val = Instant::now();
        let mut val_train_loss = 0.0f32;
        let mut last_val_lr = cfg.value_lr_start;
        if !rolled.val_train.is_empty() && cfg.value_epochs > 0 {
            let n_v = rolled.val_train.len();
            let bs = cfg.value_batch_size.clamp(16, n_v);
            let mut order: Vec<usize> = (0..n_v).collect();
            let steps_per_ep = n_v.div_ceil(bs);
            let total_steps = (cfg.value_epochs * steps_per_ep).max(1);
            let mut step_idx = 0usize;

            for _ep in 0..cfg.value_epochs {
                for i in (1..order.len()).rev() {
                    let j = shuffle_rng.gen_usize(i + 1);
                    order.swap(i, j);
                }
                let mut ep_loss = 0.0f64;
                for chunk in order.chunks(bs) {
                    let local_prog = (step_idx as f32
                        / total_steps.saturating_sub(1).max(1) as f32)
                        .clamp(0.0, 1.0);
                    let global_prog =
                        (r_start_frac + (r_end_frac - r_start_frac) * local_prog).clamp(0.0, 1.0);
                    let cos_f = 0.5 * (1.0 + (std::f32::consts::PI * global_prog).cos());
                    let lr = cfg.value_lr_end + (cfg.value_lr_start - cfg.value_lr_end) * cos_f;
                    last_val_lr = lr;

                    let (b_tot, _, _) = accumulate_minibatch_grads_parallel(
                        &pool,
                        threads,
                        &value_model,
                        &rolled.val_train,
                        chunk,
                        &mut val_scratch,
                        &mut val_grads,
                    );
                    let inv_bs = 1.0 / chunk.len() as f32;
                    val_grads.scale(inv_bs);
                    if value_l2_anchor > 0.0 {
                        add_value_l2_anchor_grad(
                            &value_model,
                            &anchor_v,
                            value_l2_anchor,
                            &mut val_grads,
                        );
                    }
                    let gnorm = val_grads.l2_norm();
                    if !gnorm.is_finite() {
                        return Err(format!(
                            "exit-v2-hybrid non-finite V_as gradient norm at round {}",
                            r + 1
                        ));
                    }
                    if cfg.grad_clip_norm > 0.0 && gnorm > cfg.grad_clip_norm {
                        val_grads.scale(cfg.grad_clip_norm / gnorm);
                    }
                    val_adam.step(&mut value_model, &val_grads, lr, cfg.value_weight_decay);
                    ep_loss += b_tot;
                    step_idx += 1;
                }
                val_train_loss = (ep_loss / n_v as f64) as f32;
            }
        }
        let (value_val_loss, value_val_v_loss, value_val_s_loss) = if !rolled.val_eval.is_empty() {
            pool.install(|| eval_value_dataset(&value_model, &rolled.val_eval))
        } else {
            pool.install(|| eval_value_dataset(&value_model, &rolled.val_train))
        };
        let value_train_secs = t_val.elapsed().as_secs_f64();

        // 3. Policy network re-distillation from cleaned Gumbel Completed-Q + anchor KL regularization
        let t_pi = Instant::now();
        let mut policy_train_kl = 0.0f32;
        let mut last_pi_lr = cfg.policy_lr_start;
        if !rolled.pi_train.samples.is_empty() && cfg.policy_epochs > 0 {
            let n_p = rolled.pi_train.samples.len();
            let bs = cfg.policy_batch_size.clamp(16, n_p);
            let mut order: Vec<usize> = (0..n_p).collect();
            let steps_per_ep = n_p.div_ceil(bs);
            let total_steps = (cfg.policy_epochs * steps_per_ep).max(1);
            let mut step_idx = 0usize;

            for _ep in 0..cfg.policy_epochs {
                for i in (1..order.len()).rev() {
                    let j = shuffle_rng.gen_usize(i + 1);
                    order.swap(i, j);
                }
                let mut ep_kl = 0.0f64;
                for chunk in order.chunks(bs) {
                    let local_prog = (step_idx as f32
                        / total_steps.saturating_sub(1).max(1) as f32)
                        .clamp(0.0, 1.0);
                    let global_prog =
                        (r_start_frac + (r_end_frac - r_start_frac) * local_prog).clamp(0.0, 1.0);
                    let cos_f = 0.5 * (1.0 + (std::f32::consts::PI * global_prog).cos());
                    let lr = cfg.policy_lr_end + (cfg.policy_lr_start - cfg.policy_lr_end) * cos_f;
                    last_pi_lr = lr;

                    let chunk_size = chunk.len().div_ceil(threads).max(16);
                    let active_chunks = chunk.len().div_ceil(chunk_size);
                    while pi_chunk_grads.len() < active_chunks {
                        pi_chunk_grads.push(PiTinyGrads::zeros());
                    }

                    let kls: Vec<f64> = pool.install(|| {
                        pi_chunk_grads[..active_chunks]
                            .par_iter_mut()
                            .zip(chunk.par_chunks(chunk_size))
                            .map(|(local_g, sub)| {
                                local_g.zero_out();
                                let mut c_kl = 0.0f64;
                                for &si in sub {
                                    let s = &rolled.pi_train.samples[si];
                                    let (f_idx, f_w) = rolled.pi_train.sample_features(s);
                                    let cache = policy_model.forward_train_sparse(f_idx, f_w);
                                    let mask = unpack_legal_mask(s.legal_mask_bits);
                                    let (kl, mut d_logits) =
                                        PiTiny::compute_masked_kl_loss_and_grad(
                                            &cache.logits,
                                            &mask,
                                            &s.target_probs,
                                        );
                                    if policy_anchor_kl > 1e-6 {
                                        let anc_cache = anchor_pi.forward_train_sparse(f_idx, f_w);
                                        let p_anc = masked_softmax_logits(&anc_cache.logits, &mask);
                                        let (_, d_anc) = PiTiny::compute_masked_kl_loss_and_grad(
                                            &cache.logits,
                                            &mask,
                                            &p_anc,
                                        );
                                        for k in 0..PI_TINY_OUT_DIM {
                                            d_logits[k] += policy_anchor_kl * d_anc[k];
                                        }
                                    }
                                    c_kl += f64::from(kl);
                                    policy_model.backward_accumulate_sparse(
                                        f_idx, f_w, &cache, &d_logits, local_g,
                                    );
                                }
                                c_kl
                            })
                            .collect()
                    });

                    pi_grads.zero_out();
                    let mut b_kl = 0.0f64;
                    for (k, &ckl) in kls.iter().enumerate() {
                        pi_grads.add_assign(&pi_chunk_grads[k]);
                        b_kl += ckl;
                    }

                    let inv_bs = 1.0 / chunk.len() as f32;
                    pi_grads.scale(inv_bs);
                    let gnorm = pi_grads.l2_norm();
                    if !gnorm.is_finite() {
                        return Err(format!(
                            "exit-v2-hybrid non-finite PiTiny gradient norm at round {}",
                            r + 1
                        ));
                    }
                    if cfg.grad_clip_norm > 0.0 && gnorm > cfg.grad_clip_norm {
                        pi_grads.scale(cfg.grad_clip_norm / gnorm);
                    }
                    pi_adam.step(&mut policy_model, &pi_grads, lr, cfg.policy_weight_decay);
                    ep_kl += b_kl;
                    step_idx += 1;
                }
                policy_train_kl = (ep_kl / n_p as f64) as f32;
            }
        }
        let (policy_val_kl, policy_val_top1) = if !rolled.pi_eval.samples.is_empty() {
            pool.install(|| eval_policy_dataset(&policy_model, &rolled.pi_eval))
        } else {
            pool.install(|| eval_policy_dataset(&policy_model, &rolled.pi_train))
        };
        let policy_train_secs = t_pi.elapsed().as_secs_f64();

        if !val_train_loss.is_finite()
            || !value_val_loss.is_finite()
            || !policy_train_kl.is_finite()
            || !policy_val_kl.is_finite()
        {
            return Err(format!("exit-v2-hybrid non-finite loss at round {}", r + 1));
        }

        let g_f = games_per_round as f64;
        let value_anchor_rms = compute_value_anchor_rms(&value_model, &anchor_v);
        let metrics = ExitRoundMetrics {
            round: r + 1,
            games: games_per_round,
            sims_per_step: eff_avg_sims,
            fast_steps: rolled.fast_steps,
            full_steps: rolled.full_steps,
            anchor_value_samples: rolled.anchor_val_samples,
            anchor_policy_samples: rolled.anchor_pi_samples,
            value_anchor_rms,
            value_lr: last_val_lr,
            policy_lr: last_pi_lr,
            completion_rate: (rolled.completed as f64 / g_f) as f32,
            full_goal_rate: (rolled.full_goal as f64 / g_f) as f32,
            mean_utility: (rolled.util_sum / g_f) as f32,
            mean_steps: (rolled.steps_sum as f64 / g_f) as f32,
            mean_sims_per_step: (rolled.sims_sum as f64 / rolled.search_steps.max(1) as f64) as f32,
            value_train_samples: rolled.val_train.len(),
            value_val_samples: rolled.val_eval.len(),
            value_train_loss: val_train_loss,
            value_val_loss,
            value_val_v_loss,
            value_val_s_loss,
            policy_train_samples: rolled.pi_train.samples.len(),
            policy_val_samples: rolled.pi_eval.samples.len(),
            policy_train_kl,
            policy_val_kl,
            policy_val_top1,
            selfplay_secs,
            value_train_secs,
            policy_train_secs,
            elapsed_secs: t0.elapsed().as_secs_f64(),
        };

        if let Some(f) = metrics_file.as_mut()
            && let Ok(line) = serde_json::to_string(&metrics)
        {
            let _ = writeln!(f, "{line}");
        }

        println!(
            "[exit-v2-hybrid r{:>2}/{}] comp={:.1}% full={:.1}% util={:.4} steps={:.1} sims/st={:.1} (fast={} full={}) | V: tr={:.4} val={:.4} (v={:.4} s={:.4}, n={}[anc={}], rms={:.4}) lr={:.1e} | Pi: tr_kl={:.4} val_kl={:.4} top1={:.1}% (n={}[anc={}]) lr={:.1e} | sp={:.1}s v={:.1}s pi={:.1}s",
            metrics.round,
            rounds,
            metrics.completion_rate * 100.0,
            metrics.full_goal_rate * 100.0,
            metrics.mean_utility,
            metrics.mean_steps,
            metrics.mean_sims_per_step,
            metrics.fast_steps,
            metrics.full_steps,
            metrics.value_train_loss,
            metrics.value_val_loss,
            metrics.value_val_v_loss,
            metrics.value_val_s_loss,
            metrics.value_train_samples,
            metrics.anchor_value_samples,
            metrics.value_anchor_rms,
            metrics.value_lr,
            metrics.policy_train_kl,
            metrics.policy_val_kl,
            metrics.policy_val_top1 * 100.0,
            metrics.policy_train_samples,
            metrics.anchor_policy_samples,
            metrics.policy_lr,
            metrics.selfplay_secs,
            metrics.value_train_secs,
            metrics.policy_train_secs,
        );
        rounds_log.push(metrics);
    }

    value_model.metadata.episodes_seen = value_model
        .metadata
        .episodes_seen
        .saturating_add(total_games as u64);
    value_model.metadata.note = format!(
        "route4-exit2.1 rounds={} games={} sims={}/{}@{:.2} v_l2={:.1e} anc={:.2} lam={:.2}",
        rounds,
        total_games,
        cfg.fast_sims,
        cfg.full_sims,
        cfg.full_prob,
        value_l2_anchor,
        anchor_ratio,
        cfg.lambda
    );
    value_model.save_to_file(&cfg.out_value_path)?;

    policy_model.metadata.games_sampled = policy_model
        .metadata
        .games_sampled
        .saturating_add(total_games);
    policy_model.metadata.samples_collected = total_policy_samples;
    policy_model.metadata.epochs = cfg.policy_epochs;
    if let Some(last) = rounds_log.last() {
        policy_model.metadata.final_kl = last.policy_val_kl;
    }
    policy_model.metadata.note = format!(
        "route4-exit2.1 rounds={} games={} sims={}/{}@{:.2} kl_anc={:.3} cs={:.2} vb={:.2}",
        rounds,
        total_games,
        cfg.fast_sims,
        cfg.full_sims,
        cfg.full_prob,
        policy_anchor_kl,
        cfg.c_scale,
        cfg.visit_blend
    );
    policy_model.save_to_file(&cfg.out_policy_path)?;

    Ok(ExitHybridSummary {
        value_model,
        policy_model,
        rounds_log,
        total_games,
        total_value_samples,
        total_policy_samples,
        wall_secs: t0.elapsed().as_secs_f64(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use craft_rl::{AfterstateActivation, AfterstateFeatureVersion, NNUE_H2_DIM_V21};

    #[test]
    fn value_l2_anchor_grad_pulls_parameters_toward_anchor() {
        let anchor = AfterstateNnue::new_random_with_config(
            AfterstateFeatureVersion::V2_1,
            NNUE_H2_DIM_V21,
            AfterstateActivation::LeakyRelu,
            77,
        );
        let mut model = anchor.clone();
        model.w1[0] += 0.5;
        model.b4[0] -= 0.25;
        let mut grads = AfterstateNnueGrads::zeros_for_model(&model);
        add_value_l2_anchor_grad(&model, &anchor, 1.0e-3, &mut grads);
        assert!((grads.w1[0] - 5.0e-4).abs() < 1e-7);
        assert!((grads.b4[0] + 2.5e-4).abs() < 1e-7);
        assert_eq!(grads.w1[1], 0.0);
        assert!(compute_value_anchor_rms(&model, &anchor) > 0.0);
    }

    #[test]
    fn exit_v2_hybrid_tiny_smoke_produces_valid_dual_checkpoints() {
        let dir = tempfile::tempdir().expect("tempdir");
        let v_in = dir.path().join("init_v.axv2");
        let pi_in = dir.path().join("init_pi.pxv2");
        let v_out = dir.path().join("exit_v.axv2");
        let pi_out = dir.path().join("exit_pi.pxv2");
        let metrics_out = dir.path().join("exit_metrics.jsonl");

        let v0 = AfterstateNnue::new_random_with_config(
            AfterstateFeatureVersion::V2_1,
            NNUE_H2_DIM_V21,
            AfterstateActivation::LeakyRelu,
            101,
        );
        let pi0 = PiTiny::new_random(202);
        v0.save_to_file(&v_in).expect("save init v");
        pi0.save_to_file(&pi_in).expect("save init pi");

        let cfg = ExitHybridConfig {
            value_model_path: v_in,
            policy_model_path: pi_in,
            rounds: 2,
            games_per_round: 8,
            fast_sims: 24,
            full_sims: 24,
            full_prob: 1.0,
            anchor_ratio: 0.0,
            value_l2_anchor: 1.0e-3,
            policy_anchor_kl: 0.03,
            root_noise_eps: 0.0,
            c_scale: 0.30,
            visit_blend: 0.20,
            budget_ms: 2_000,
            value_epochs: 2,
            value_batch_size: 16,
            policy_epochs: 2,
            policy_batch_size: 16,
            max_steps: 45,
            num_threads: 2,
            seed: 303,
            out_value_path: v_out.clone(),
            out_policy_path: pi_out.clone(),
            metrics_path: Some(metrics_out.clone()),
            ..ExitHybridConfig::default()
        };

        let summary = run_exit_v2_hybrid(&cfg).expect("exit 2.1 smoke succeeds");
        assert_eq!(summary.rounds_log.len(), 2);
        assert!(summary.total_value_samples > 0);
        assert!(summary.total_policy_samples > 0);
        assert_eq!(summary.rounds_log[0].fast_steps, 0);
        assert!(summary.rounds_log[0].full_steps > 0);
        assert_eq!(summary.rounds_log[0].anchor_value_samples, 0);
        assert_eq!(summary.rounds_log[0].anchor_policy_samples, 0);
        assert!(summary.rounds_log[0].value_anchor_rms > 0.0);
        assert!(summary.rounds_log[0].value_train_loss.is_finite());
        assert!(summary.rounds_log[0].policy_train_kl.is_finite());
        assert!(summary.rounds_log[1].value_lr < summary.rounds_log[0].value_lr);
        assert!(v_out.exists());
        assert!(pi_out.exists());
        assert!(metrics_out.exists());

        let v_reloaded = AfterstateNnue::load_from_file(&v_out).expect("reload exit axv2");
        let pi_reloaded = PiTiny::load_from_file(&pi_out).expect("reload exit pxv2");
        assert!(!v_reloaded.metadata.feature_blocks.is_empty());
        assert!(!pi_reloaded.metadata.feature_blocks.is_empty());
    }
}
