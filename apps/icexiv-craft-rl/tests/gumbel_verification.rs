#![forbid(unsafe_code)]

use std::path::Path;

use icexiv_craft_rl::env::waterway_spec;
use icexiv_craft_rl::features::{UtilityWeights, legal_action_mask};
use icexiv_craft_rl::nn::{MlpPolicyValue, ResMlp};
use icexiv_craft_rl::puct::{
    GumbelConfig, GumbelInteriorSelection, compute_completed_q_and_policy,
    compute_sequential_halving_schedule, gumbel_puct_search_v5, min_sims_for_sequential_halving,
    sample_gumbel,
};
use icexiv_craft_rl::rng::FastRng;
use icexiv_craft_rl::sim::ExpertState;

#[test]
fn test_sequential_halving_budget_allocation_exhaustive() {
    for num_legal in 1..=35usize {
        for max_considered in [1usize, 2, 4, 8, 12, 16, 24, 35] {
            for total_sims in [1u32, 2, 3, 5, 6, 8, 14, 15, 16, 30, 32, 64, 128, 256, 512] {
                let sched =
                    compute_sequential_halving_schedule(num_legal, max_considered, total_sims);
                assert!(
                    !sched.is_empty(),
                    "non-empty schedule required for legal={num_legal}, m={max_considered}, B={total_sims}"
                );
                let sim_sum: u32 = sched.iter().map(|&(_, s)| s).sum();
                assert_eq!(
                    sim_sum, total_sims,
                    "budget conservation violated for legal={num_legal}, m={max_considered}, B={total_sims}: {sched:?}"
                );
                for (i, &(k, s)) in sched.iter().enumerate() {
                    assert!(k >= 1 && k <= num_legal);
                    assert!(
                        s >= k as u32,
                        "phase {i} starved: active_k={k}, phase_sims={s}, sched={sched:?}"
                    );
                    if i > 0 {
                        let prev_k = sched[i - 1].0;
                        assert!(
                            k < prev_k,
                            "active_k must strictly decrease across halving phases: {sched:?}"
                        );
                        assert_eq!(k, prev_k.div_ceil(2));
                    }
                }
                let m0 = sched[0].0;
                if m0 >= 2 {
                    let expected_phases = (usize::BITS - (m0 - 1).leading_zeros()) as usize;
                    assert_eq!(
                        sched.len(),
                        expected_phases,
                        "phase count must equal ceil(log2(m0)) for m0={m0}: {sched:?}"
                    );
                    assert!(
                        min_sims_for_sequential_halving(m0) <= total_sims,
                        "m0={m0} exceeds minimum halving budget for B={total_sims}"
                    );
                }
            }
        }
    }
}

#[test]
fn test_completed_q_policy_improvement_monotonicity_theorem() {
    let mut rng = FastRng::new(0xC0DE_604B_2026_0001);

    for trial in 0..500usize {
        let n = 2 + rng.gen_usize(34); // 2..=35 legal actions
        let mut raw_logits = vec![0.0f32; n];
        let mut max_l = f32::NEG_INFINITY;
        for l in &mut raw_logits {
            *l = rng.gen_range_f32(-4.0, 4.0);
            if *l > max_l {
                max_l = *l;
            }
        }
        let mut priors = vec![0.0f32; n];
        let mut log_probs = vec![0.0f32; n];
        let mut sum_e = 0.0f32;
        for i in 0..n {
            priors[i] = (raw_logits[i] - max_l).exp();
            sum_e += priors[i];
        }
        let log_z = sum_e.ln();
        for i in 0..n {
            priors[i] /= sum_e;
            log_probs[i] = raw_logits[i] - max_l - log_z;
        }

        // Visit a random subset (at least 1 visited, often some unvisited)
        let mut visits = vec![0u32; n];
        let mut q_vals = vec![0.0f32; n];
        let num_visited = 1 + rng.gen_usize(n);
        for _ in 0..num_visited {
            let idx = rng.gen_usize(n);
            visits[idx] += 1 + rng.gen_usize(64) as u32;
            q_vals[idx] = rng.gen_range_f32(-0.5, 1.0);
        }
        let v_pi = rng.gen_range_f32(-0.2, 1.0);
        let rescale_q = trial % 2 == 1;

        let mut cq1 = vec![0.0f32; n];
        let mut sig1 = vec![0.0f32; n];
        let mut pi1 = vec![0.0f32; n];
        let v_mix = compute_completed_q_and_policy(
            &log_probs, &priors, &visits, &q_vals, v_pi, 50.0, 0.1, rescale_q, &mut cq1, &mut sig1,
            &mut pi1,
        );

        assert!(v_mix.is_finite());
        let pi_sum: f32 = pi1.iter().sum();
        assert!((pi_sum - 1.0).abs() < 1e-5, "improved policy sum={pi_sum}");
        for &p in &pi1 {
            assert!(p.is_finite() && p >= 0.0);
        }

        // 1. Exact Policy Improvement Guarantee: E_{pi'}[completedQ] >= E_{pi}[completedQ]
        let expected_before: f32 = priors.iter().zip(cq1.iter()).map(|(p, q)| p * q).sum();
        let expected_after: f32 = pi1.iter().zip(cq1.iter()).map(|(p, q)| p * q).sum();
        assert!(
            expected_after + 1e-5 >= expected_before,
            "Policy Improvement Guarantee violated on trial {trial}: before={expected_before}, after={expected_after}"
        );

        // 2. Unvisited action invariance: all unvisited actions share completedQ = v_mix
        //    and preserve their exact relative prior ratios without Dirichlet corruption.
        let unvisited: Vec<usize> = (0..n).filter(|&i| visits[i] == 0).collect();
        for &u in &unvisited {
            assert!((cq1[u] - v_mix).abs() < 1e-6);
        }
        if unvisited.len() >= 2 {
            let u0 = unvisited[0];
            let u1 = unvisited[1];
            if priors[u0] > 1e-5 && priors[u1] > 1e-5 && pi1[u0] > 1e-5 && pi1[u1] > 1e-5 {
                let ratio_before = priors[u0] / priors[u1];
                let ratio_after = pi1[u0] / pi1[u1];
                assert!(
                    (ratio_before - ratio_after).abs() / ratio_before.max(1e-6) < 1e-4,
                    "unvisited relative odds distorted: before={ratio_before}, after={ratio_after}"
                );
            }
        }

        // 3. Monotonicity in c_scale: larger c_scale yields >= expected completedQ
        let mut cq2 = vec![0.0f32; n];
        let mut sig2 = vec![0.0f32; n];
        let mut pi2 = vec![0.0f32; n];
        compute_completed_q_and_policy(
            &log_probs, &priors, &visits, &q_vals, v_pi, 50.0, 0.5, rescale_q, &mut cq2, &mut sig2,
            &mut pi2,
        );
        let expected_after_strong: f32 = pi2.iter().zip(cq2.iter()).map(|(p, q)| p * q).sum();
        assert!(
            expected_after_strong + 1e-5 >= expected_after,
            "stronger c_scale failed monotonicity on trial {trial}: weak={expected_after}, strong={expected_after_strong}"
        );
    }
}

#[test]
fn test_gumbel_distribution_moments_and_search_integration() {
    // 1. Verify sample_gumbel mean (~Euler-Mascheroni 0.5772) and variance (~pi^2/6 = 1.6449)
    let mut rng = FastRng::new(0x604B_2026_1234);
    let n = 40_000usize;
    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    for _ in 0..n {
        let g = f64::from(sample_gumbel(&mut rng));
        assert!(g.is_finite());
        sum += g;
        sum_sq += g * g;
    }
    let mean = sum / n as f64;
    let var = sum_sq / n as f64 - mean * mean;
    #[allow(clippy::approx_constant)]
    let expected_mean = 0.5772_f64;
    assert!(
        (mean - expected_mean).abs() < 0.03,
        "Gumbel(0,1) empirical mean={mean} far from 0.5772"
    );
    assert!(
        (var - 1.6449).abs() < 0.08,
        "Gumbel(0,1) empirical var={var} far from 1.6449"
    );

    // 2. End-to-end search integration with canonical EXPV v5 weights (or deterministic fallback in CI)
    let v1_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .join("artifacts/v1/craft-rl-v1.bin");
    let model = if v1_path.is_file() {
        ResMlp::load_from_file(&v1_path).expect("load craft-rl-v1 weights")
    } else {
        ResMlp::new_random(192, 3, 2026_1225)
    };
    let eval = MlpPolicyValue::new(model);
    let spec = waterway_spec(false);
    let state = ExpertState::initial(&spec);
    let mask = legal_action_mask(&state, &spec);
    let tiers = [31500, 31500, 31500];
    let weights = UtilityWeights::hard_threshold();

    for &sims in &[16u32, 32, 64, 128] {
        for &use_gumbel in &[false, true] {
            for &interior in &[
                GumbelInteriorSelection::CompletedQVisitMatch,
                GumbelInteriorSelection::DualPuct,
            ] {
                let mut cfg = GumbelConfig::v5_infer_with_sims(sims, 8, 0.1);
                cfg.use_gumbel_noise = use_gumbel;
                cfg.interior_selection = interior;
                let res =
                    gumbel_puct_search_v5(&state, &spec, tiers, weights, 0.0, &eval, &cfg, 42)
                        .expect("gumbel search result");
                assert_eq!(res.puct.simulations, sims);
                assert!(res.phases_run >= 1);
                assert!(res.root_v_mix.is_finite());
                let pi_sum: f32 = res.improved_policy.iter().sum();
                assert!((pi_sum - 1.0).abs() < 1e-4, "improved policy sum={pi_sum}");
                for (&is_legal, &prob) in mask.iter().zip(res.improved_policy.iter()) {
                    if !is_legal {
                        assert_eq!(prob, 0.0, "illegal action got mass");
                    }
                }
            }
        }
    }

    // 3. Wall-clock budget Sequential Halving with calibrated 2-turn Robust HMM + sturdy_streak
    use icexiv_craft_rl::sim::{
        CalibratedOrbModel, ConditionWeights, CraftCondition, WATERWAY_CONDITIONS_FLAG,
    };
    let cal = CalibratedOrbModel::cn_live_755();
    let mut cal_spec = waterway_spec(false);
    cal_spec.conditions =
        ConditionWeights::calibrated_from_conditions_flag(WATERWAY_CONDITIONS_FLAG, 100, 776, &cal);
    let mut cal_state = ExpertState::initial(&cal_spec);
    cal_state.condition = CraftCondition::Sturdy;
    cal_state.sturdy_streak = 1;
    let cfg_ms = GumbelConfig::v5_infer_with_budget_ms(5, 16, 0.1);
    let res_ms = gumbel_puct_search_v5(
        &cal_state, &cal_spec, tiers, weights, 0.5, &eval, &cfg_ms, 99,
    )
    .expect("gumbel time-budget calibrated result");
    assert!(res_ms.puct.simulations >= 16);
    assert!(res_ms.phases_run >= 1);
    let pi_sum: f32 = res_ms.improved_policy.iter().sum();
    assert!((pi_sum - 1.0).abs() < 1e-4);
}
