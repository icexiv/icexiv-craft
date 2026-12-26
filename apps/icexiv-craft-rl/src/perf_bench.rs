#![forbid(unsafe_code)]

use std::hint::black_box;
use std::path::Path;
use std::time::Instant;

use rayon::prelude::*;

use crate::env::{MAX_EPISODE_STEPS, sample_next_state};
use crate::eval::build_thread_pool;
use crate::features::{FEATURE_DIM, encode_features_v5, legal_action_mask};
use crate::nn::{AdamW, MlpPolicyValue, ResMlp, masked_log_softmax};
use crate::puct::{PuctConfig, puct_search_v5};
use crate::rng::FastRng;
use crate::sim::{CalibratedOrbModel, ExpertAction, ExpertState};
use crate::train::{
    AzSample, TrainConfig, az_chunk_grads, az_minibatch_grads, collect_gumbel_episodes,
};
use crate::universal::{RecipeCatalog, UniversalTask, sample_distill_task};

/// Deterministic performance micro-benchmark covering:
/// 1. Single-core batch=1 forward latency (50,000 calls: P50 median, P95, P99, tight-loop mean)
/// 2. Batch forward + backward throughput (`samples/sec` for B=64/256/512, 1T & NT)
/// 3. PUCT self-play throughput (`steps/sec` & `sims/sec`, 32 episodes x 256 sims on NT)
/// 4. Complete short deterministic Gumbel AlphaZero training round wall-clock time on NT
pub fn run_perf_bench(weights_path: &Path, num_threads: usize) -> Result<(), String> {
    let model = ResMlp::load_from_file(weights_path)?;
    let _ = RecipeCatalog::global();

    println!(
        "=== icexiv-craft-rl perf-bench | weights={} | EXPV(in={}, H={}, B={}, A={}, VH={}, params={}) | threads={} ===",
        weights_path.display(),
        model.feature_dim,
        model.hidden_dim,
        model.blocks.len(),
        model.num_actions,
        model.num_value_heads,
        model.num_params(),
        num_threads,
    );

    // -------------------------------------------------------------------------
    // Benchmark 1: Single-core batch=1 forward latency (50,000 calls)
    // -------------------------------------------------------------------------
    let sample_features = build_diverse_feature_bank(&model, 64, 0xBEEF_0001_2026_0001);
    for i in 0..2_000usize {
        let f = &sample_features[i & 63];
        black_box(model.forward_infer(black_box(f)));
    }

    const LAT_ITERS: usize = 50_000;
    let mut lat_ns = Vec::with_capacity(LAT_ITERS);
    for i in 0..LAT_ITERS {
        let f = &sample_features[i & 63];
        let t0 = Instant::now();
        let out = model.forward_infer(black_box(f));
        let dt = t0.elapsed().as_nanos() as u64;
        black_box(out);
        lat_ns.push(dt);
    }
    lat_ns.sort_unstable();
    let p50_us = lat_ns[LAT_ITERS / 2] as f64 / 1000.0;
    let p95_us = lat_ns[(LAT_ITERS * 95) / 100] as f64 / 1000.0;
    let p99_us = lat_ns[(LAT_ITERS * 99) / 100] as f64 / 1000.0;

    let t_tight = Instant::now();
    for i in 0..LAT_ITERS {
        let f = &sample_features[i & 63];
        black_box(model.forward_infer(black_box(f)));
    }
    let tight_mean_us = t_tight.elapsed().as_nanos() as f64 / (LAT_ITERS as f64 * 1000.0);

    println!(
        "[1] Single-Core batch=1 Forward ({LAT_ITERS} calls): median={p50_us:.3} us | P95={p95_us:.3} us | P99={p99_us:.3} us | tight_mean={tight_mean_us:.3} us"
    );

    let mut max_pol_diff = 0.0f32;
    let mut max_val_diff = 0.0f32;
    let mut worst_logit = 0.0f32;
    let mut worst_action = 0usize;
    for f in &sample_features {
        let (p_fast, v_fast) = model.forward_infer(f);
        let (p_ref, v_ref) = model.forward_infer_scalar_ref(f);
        for i in 0..model.num_actions {
            let d = (p_fast[i] - p_ref[i]).abs();
            if d > max_pol_diff {
                max_pol_diff = d;
                worst_logit = p_ref[i];
                worst_action = i;
            }
        }
        for i in 0..model.num_value_heads {
            max_val_diff = max_val_diff.max((v_fast[i] - v_ref[i]).abs());
        }
    }
    println!(
        "    [equiv-check] batch=1 vs scalar_ref: max_policy_diff={max_pol_diff:.3e} (act={worst_action}, logit={worst_logit:.2}) | max_value_diff={max_val_diff:.3e}"
    );

    // -------------------------------------------------------------------------
    // Benchmark 2: AZ batch forward + backward throughput (B = 64 / 256 / 512)
    // -------------------------------------------------------------------------
    let pool = build_thread_pool(num_threads);
    let cal = CalibratedOrbModel::cn_live_755();
    let sample_cfg = TrainConfig {
        num_threads,
        seed: 0x2026_0909_CAFE_BABE,
        episodes_per_iter: 24,
        gumbel_m: 8,
        gumbel_c_scale: 0.12,
        ..TrainConfig::default()
    };

    let (az_samples, _, _, _, _, _, _) =
        pool.install(|| collect_gumbel_episodes(&model, &[], &sample_cfg, &cal, 1, 64));
    assert!(
        az_samples.len() >= 512,
        "expected >= 512 AZ samples for batch bench, got {}",
        az_samples.len()
    );

    println!("[2] AZ Batch Forward + Backward Throughput (no anchor / with anchor):");
    for &batch_size in &[64usize, 256, 512] {
        let batch: Vec<&AzSample> = az_samples.iter().take(batch_size).collect();

        // 2a. Single-core pure ResMlp forward + backward
        let reps_1t = (16_384 / batch_size).max(32);
        let mut grads_1t = model.zeros_like();
        az_chunk_grads(
            &model,
            None,
            0.0,
            &batch,
            1.6,
            0.45,
            10.0,
            0.10,
            0.002,
            &mut grads_1t,
        );
        let t_1t = Instant::now();
        for _ in 0..reps_1t {
            grads_1t.zero_fill();
            az_chunk_grads(
                &model,
                None,
                0.0,
                &batch,
                1.6,
                0.45,
                10.0,
                0.10,
                0.002,
                &mut grads_1t,
            );
            black_box(&grads_1t);
        }
        let sps_1t = (batch_size * reps_1t) as f64 / t_1t.elapsed().as_secs_f64();

        // 2b. Multi-thread (`num_threads`) `az_minibatch_grads` (no anchor)
        let reps_nt = (65_536 / batch_size).max(64);
        pool.install(|| {
            black_box(az_minibatch_grads(
                &model, None, 0.0, &batch, 1.6, 0.45, 10.0, 0.10, 0.002,
            ));
        });
        let t_nt = Instant::now();
        pool.install(|| {
            for _ in 0..reps_nt {
                let res =
                    az_minibatch_grads(&model, None, 0.0, &batch, 1.6, 0.45, 10.0, 0.10, 0.002);
                black_box(res);
            }
        });
        let sps_nt = (batch_size * reps_nt) as f64 / t_nt.elapsed().as_secs_f64();

        // 2c. Multi-thread (`num_threads`) `az_minibatch_grads` (with anchor)
        let reps_anc = (49_152 / batch_size).max(48);
        let t_anc = Instant::now();
        pool.install(|| {
            for _ in 0..reps_anc {
                let res = az_minibatch_grads(
                    &model,
                    Some(&model),
                    0.04,
                    &batch,
                    1.6,
                    0.45,
                    10.0,
                    0.10,
                    0.002,
                );
                black_box(res);
            }
        });
        let sps_anc = (batch_size * reps_anc) as f64 / t_anc.elapsed().as_secs_f64();

        println!(
            "    B={batch_size:>3} | 1T={sps_1t:>10.1} samples/s | {num_threads}T(no-anc)={sps_nt:>10.1} samples/s | {num_threads}T(w/anc)={sps_anc:>10.1} samples/s"
        );
    }

    // -------------------------------------------------------------------------
    // Benchmark 3: PUCT Self-Play Throughput (32 episodes x 256 sims on NT)
    // -------------------------------------------------------------------------
    const PUCT_EPISODES: usize = 32;
    const PUCT_SIMS: u32 = 256;
    let puct_tasks = build_fixed_puct_tasks(PUCT_EPISODES, 0x9E37_79B9_2026_0003);
    let eval = MlpPolicyValue::new(model.clone());

    let t_puct = Instant::now();
    let puct_counts: Vec<(usize, u64)> = pool.install(|| {
        puct_tasks
            .par_iter()
            .enumerate()
            .map(|(ep_i, (task, u_cond))| {
                let ep_seed = 0x50C7_0000_2026_0003u64
                    .wrapping_add((ep_i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                let mut rng = FastRng::new(ep_seed);
                let mut state = ExpertState::initial(&task.spec);
                let mut steps = 0usize;
                let mut total_sims = 0u64;

                while !state.is_terminal(&task.spec) && steps < MAX_EPISODE_STEPS {
                    let rem_steps = MAX_EPISODE_STEPS - steps;
                    let mut puct_cfg = PuctConfig::v5_self_play(PUCT_SIMS);
                    puct_cfg.c_puct = 1.35;
                    puct_cfg.max_depth = rem_steps.min(48);
                    puct_cfg.horizon_limit = Some(rem_steps);
                    puct_cfg.root_dirichlet_alpha = 0.30;
                    puct_cfg.root_dirichlet_eps = 0.25;
                    puct_cfg.root_prior_temp = 1.08;
                    puct_cfg.root_prior_floor = 0.02;
                    if state.steady_hand_charges > 0 || state.steady_hand_left > 0 {
                        puct_cfg.max_actions_per_node = 16;
                    }
                    let search_seed =
                        ep_seed.wrapping_add((steps as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
                    let Some(res) = puct_search_v5(
                        &state,
                        &task.spec,
                        task.quality_tiers,
                        task.utility_weights,
                        *u_cond,
                        &eval,
                        &puct_cfg,
                        search_seed,
                    ) else {
                        break;
                    };
                    total_sims += u64::from(res.simulations);
                    let Some(next) =
                        sample_next_state(&state, &task.spec, res.best_action, &mut rng)
                    else {
                        break;
                    };
                    state = next;
                    steps += 1;
                }
                (steps, total_sims)
            })
            .collect()
    });
    let puct_secs = t_puct.elapsed().as_secs_f64();
    let total_puct_steps: usize = puct_counts.iter().map(|&(s, _)| s).sum();
    let total_puct_sims: u64 = puct_counts.iter().map(|&(_, sim)| sim).sum();
    println!(
        "[3] PUCT Self-Play ({PUCT_EPISODES} eps x {PUCT_SIMS} sims, {num_threads}T): elapsed={puct_secs:.3}s | steps={total_puct_steps} ({:.2} steps/s) | sims={total_puct_sims} ({:.1} sims/s)",
        total_puct_steps as f64 / puct_secs,
        total_puct_sims as f64 / puct_secs,
    );

    // -------------------------------------------------------------------------
    // Benchmark 4: Short Deterministic Gumbel AlphaZero Round (32 eps x 192 sims + 16 SGD)
    // -------------------------------------------------------------------------
    let mut train_model = model.clone();
    let anchor = model.clone();
    let mut opt = AdamW::new(train_model.num_params(), 1e-4, 1.0);
    let round_cfg = TrainConfig {
        num_threads,
        seed: 0x2026_0606_BEEF_1234,
        episodes_per_iter: 32,
        ..TrainConfig::default()
    };
    let mut rng_train = FastRng::new(round_cfg.seed ^ 0x57A6_E200);

    let t_round = Instant::now();
    let (az_sp_s, az_update_s, az_n, az_updates, az_sims) = pool.install(|| {
        let t_b1 = Instant::now();
        let (samples, _, _, _, _, _, total_sims) =
            collect_gumbel_episodes(&train_model, &[], &round_cfg, &cal, 1, 192);
        let az_sp_s = t_b1.elapsed().as_secs_f64();

        let t_b2 = Instant::now();
        let mut az_updates = 0usize;
        if !samples.is_empty() {
            let bs = 512.min(samples.len());
            let mut batch_buf = Vec::with_capacity(bs);
            for _step in 0..16 {
                batch_buf.clear();
                for _ in 0..bs {
                    let k = rng_train.gen_usize(samples.len());
                    batch_buf.push(&samples[k]);
                }
                let (grads, _, _, _, _) = az_minibatch_grads(
                    &train_model,
                    Some(&anchor),
                    0.04,
                    &batch_buf,
                    1.6,
                    0.45,
                    10.0,
                    0.10,
                    0.0002,
                );
                opt.step(&mut train_model, &grads, 3.0e-5, batch_buf.len() as f32);
                az_updates += 1;
            }
        }
        let az_update_s = t_b2.elapsed().as_secs_f64();
        (az_sp_s, az_update_s, samples.len(), az_updates, total_sims)
    });
    let total_round_s = t_round.elapsed().as_secs_f64();
    black_box(&train_model);

    println!(
        "[4] Short Gumbel AZ Round ({num_threads}T): total={total_round_s:.3}s | self_play={az_sp_s:.3}s [{az_n} samples, {az_sims} sims] | sgd={az_update_s:.3}s [{az_updates} steps]"
    );

    Ok(())
}

fn build_diverse_feature_bank(model: &ResMlp, count: usize, seed: u64) -> Vec<[f32; FEATURE_DIM]> {
    let mut rng = FastRng::new(seed);
    let mut out = Vec::with_capacity(count);
    let u_vals = [0.0f32, 0.25, 0.5, 0.75, 1.0];
    while out.len() < count {
        let task = sample_distill_task(&mut rng);
        let u = u_vals[out.len() % u_vals.len()];
        let mut state = ExpertState::initial(&task.spec);
        let target_steps = rng.gen_usize(18);
        for _ in 0..target_steps {
            if state.is_terminal(&task.spec) {
                break;
            }
            let mask = legal_action_mask(&state, &task.spec);
            let f = encode_features_v5(
                &state,
                &task.spec,
                task.quality_tiers,
                task.utility_weights,
                u,
            );
            let (logits, _) = model.forward_infer(&f);
            let (probs, _) = masked_log_softmax(&logits, &mask);
            let a = ExpertAction::ALL[rng.sample_categorical(&probs)];
            let Some(next) = sample_next_state(&state, &task.spec, a, &mut rng) else {
                break;
            };
            state = next;
        }
        out.push(encode_features_v5(
            &state,
            &task.spec,
            task.quality_tiers,
            task.utility_weights,
            u,
        ));
    }
    out
}

fn build_fixed_puct_tasks(count: usize, seed: u64) -> Vec<(UniversalTask, f32)> {
    let mut rng = FastRng::new(seed);
    let u_grid = [0.0f32, 0.25, 0.50, 0.75, 1.0];
    (0..count)
        .map(|i| {
            let task = sample_distill_task(&mut rng);
            let u = u_grid[i % u_grid.len()];
            (task, u)
        })
        .collect()
}
