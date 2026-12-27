#![forbid(unsafe_code)]

use std::sync::Arc;

use icexiv_craft_rl::env::{sample_training_spec, terminal_reward, waterway_spec};
use icexiv_craft_rl::features::{
    CONDITION_ORDER, FEATURE_DIM, NUM_ACTIONS, action_index, condition_index, encode_features,
    encode_features_with_tiers, legal_action_mask,
};
use icexiv_craft_rl::nn::{
    BackwardScratch, ForwardCache, MlpPolicyValue, NUM_VALUE_HEADS, ResMlp,
    bce_with_logits_loss_and_grad, huber_sigmoid_loss_and_grad, masked_log_softmax,
};
use icexiv_craft_rl::puct::{PuctConfig, puct_search};
use icexiv_craft_rl::rng::FastRng;
use icexiv_craft_rl::sim::{
    ConditionWeights, CraftCondition, ExpertAction, ExpertCombo, ExpertOnlineSolver, ExpertSim,
    ExpertSolverConfig, ExpertState, PolicyValueEvaluator,
};

#[test]
fn test_action_and_condition_indexing() {
    assert_eq!(ExpertAction::ALL.len(), NUM_ACTIONS);
    for (i, &act) in ExpertAction::ALL.iter().enumerate() {
        assert_eq!(action_index(act), i);
    }
    for (i, &cond) in CONDITION_ORDER.iter().enumerate() {
        assert_eq!(condition_index(cond), i);
    }
}

#[test]
fn test_features_56d_scale_invariance_and_layout() {
    let spec = waterway_spec(true);
    let mut state = ExpertState::initial(&spec);
    state.step = 7;
    state.progress = 3200;
    state.quality = 9450;
    state.durability = 35;
    state.cp = 420;
    state.condition = CraftCondition::Pliant;
    state.buffs.inner_quiet = 6;
    state.buffs.muscle_memory = 0;
    state.buffs.veneration = 2;
    state.buffs.innovation = 3;
    state.buffs.great_strides = 1;
    state.buffs.waste_not = 4;
    state.buffs.manipulation = 5;
    state.buffs.combo = ExpertCombo::BasicTouch;
    state.buffs.expedience = true;
    state.buffs.trained_perfection_available = false;
    state.buffs.trained_perfection_active = true;
    state.buffs.heart_and_soul_available = true;
    state.buffs.heart_and_soul_active = false;
    state.buffs.quick_innovation_available = false;
    state.buffs.careful_observation_charges = 2;

    let f = encode_features(&state, &spec);
    assert_eq!(f.len(), FEATURE_DIM);

    // Check scale invariance: (P, P_req, B_P) * 2 and (Q, Q_max, Q_target, B_Q) * 3
    let mut scaled_spec = spec.clone();
    scaled_spec.max_progress *= 2;
    scaled_spec.base_progress *= 2;
    scaled_spec.max_quality *= 3;
    scaled_spec.target_quality = scaled_spec.target_quality.map(|q| q * 3);
    scaled_spec.base_quality *= 3;
    let mut scaled_state = state;
    scaled_state.progress *= 2;
    scaled_state.quality *= 3;

    let f_scaled = encode_features(&scaled_state, &scaled_spec);
    for i in 0..FEATURE_DIM {
        assert!(
            (f[i] - f_scaled[i]).abs() < 1e-6,
            "scale invariance violated at dim {i}: {} vs {}",
            f[i],
            f_scaled[i]
        );
    }

    // Single-target fills all 3 quality tier slots identically
    assert!((f[1] - f[2]).abs() < 1e-6);
    assert!((f[2] - f[3]).abs() < 1e-6);

    // Multi-tier quality slots distinct
    let f_tiers = encode_features_with_tiers(&state, &spec, [10_000, 20_000, 31_500]);
    assert!(f_tiers[1] < f_tiers[2] && f_tiers[2] < f_tiers[3]);

    // Absolute durability & CP scaling (changing max_cp preserves f[7], changes headroom f[8])
    let mut high_cp_spec = spec.clone();
    high_cp_spec.max_cp = 900;
    let f_high_cp = encode_features(&state, &high_cp_spec);
    assert!((f[7] - f_high_cp[7]).abs() < 1e-6);
    assert!((f_high_cp[8] - (900.0 - 420.0) / 800.0).abs() < 1e-6);

    // Timed buffs: (is_active, turns / max_turns)
    assert_eq!(f[10], 0.0); // muscle_memory inactive
    assert_eq!(f[11], 0.0);
    assert_eq!(f[12], 1.0); // veneration active
    assert!((f[13] - 2.0 / 4.0).abs() < 1e-6);
    assert_eq!(f[14], 1.0); // innovation active
    assert!((f[15] - 3.0 / 4.0).abs() < 1e-6);
    assert_eq!(f[16], 1.0); // great_strides active
    assert!((f[17] - 1.0 / 3.0).abs() < 1e-6);
    assert_eq!(f[18], 1.0); // waste_not active
    assert!((f[19] - 4.0 / 8.0).abs() < 1e-6);
    assert_eq!(f[20], 1.0); // manipulation active
    assert!((f[21] - 5.0 / 8.0).abs() < 1e-6);

    // Flags
    assert_eq!(f[24], 0.0); // is_step_1
    assert_eq!(f[25], 1.0); // combo==1
    assert_eq!(f[26], 0.0); // combo==2
    assert_eq!(f[28], 1.0); // expedience
    assert_eq!(f[29], 1.0); // tp_active
    assert_eq!(f[30], 1.0); // tp_used
    assert_eq!(f[31], 0.0); // hs_active
    assert_eq!(f[32], 0.0); // hs_used (still available)
    assert_eq!(f[33], 1.0); // qi_used
    assert!((f[34] - 2.0 / 3.0).abs() < 1e-6);

    // Condition one-hot
    let cond_sum: f32 = f[35..45].iter().sum();
    assert!((cond_sum - 1.0).abs() < 1e-6);
    assert_eq!(f[35 + condition_index(CraftCondition::Pliant)], 1.0);

    // Static context: specialist + p_cond simplex
    assert_eq!(f[45], 1.0);
    let p_cond_sum: f32 = f[46..56].iter().sum();
    assert!((p_cond_sum - 1.0).abs() < 1e-5);

    // Utility weights simplex (v3 60d extension)
    let w_sum: f32 = f[56..60].iter().sum();
    assert!((w_sum - 1.0).abs() < 1e-5);
}

/// Evaluate scalar loss and analytical gradients for combined Masked PPO + Entropy + Value BCE.
#[allow(clippy::too_many_arguments)]
fn eval_ppo_loss_and_grads(
    model: &ResMlp,
    features: &[f32; FEATURE_DIM],
    mask: &[bool; NUM_ACTIONS],
    action_idx: usize,
    old_log_prob: f32,
    adv: f32,
    targets: [f32; NUM_VALUE_HEADS],
    ent_coef: f32,
    vf_coef: f32,
    aux_coef: f32,
) -> (f64, ResMlp) {
    let mut cache = ForwardCache::new(model.hidden_dim, model.blocks.len());
    let mut scratch = BackwardScratch::new(model.hidden_dim);
    let mut grads = model.zeros_like();

    model.forward_train(features, &mut cache, &mut scratch);
    let (probs, log_probs) = masked_log_softmax(&cache.policy_logits, mask);

    let log_p = log_probs[action_idx];
    let ratio = (log_p - old_log_prob).exp();
    let clip_eps = 0.2f32;
    let unclipped = ratio * adv;
    let clipped = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv;
    let surr_loss = -unclipped.min(clipped);
    let is_clipped =
        (adv >= 0.0 && ratio > 1.0 + clip_eps) || (adv < 0.0 && ratio < 1.0 - clip_eps);
    let g_log_p = if is_clipped { 0.0 } else { -ratio * adv };

    let mut ent = 0.0f32;
    for i in 0..NUM_ACTIONS {
        if mask[i] && probs[i] > 1e-12 {
            ent -= probs[i] * log_probs[i];
        }
    }

    let mut d_policy = [0.0f32; NUM_ACTIONS];
    for i in 0..NUM_ACTIONS {
        if mask[i] {
            let ind = if i == action_idx { 1.0 } else { 0.0 };
            let g_ppo = g_log_p * (ind - probs[i]);
            let g_ent = if probs[i] > 1e-12 {
                ent_coef * probs[i] * (log_probs[i] + ent)
            } else {
                0.0
            };
            d_policy[i] = g_ppo + g_ent;
        }
    }

    let (l0, g0) = bce_with_logits_loss_and_grad(cache.value_logits[0], targets[0]);
    let (l1, g1) = bce_with_logits_loss_and_grad(cache.value_logits[1], targets[1]);
    let (l2, g2) = bce_with_logits_loss_and_grad(cache.value_logits[2], targets[2]);
    let (l3, g3) = huber_sigmoid_loss_and_grad(cache.value_logits[3], targets[3], 0.15);
    let steps_coef = 6.0f32;
    let d_value = [vf_coef * g0, aux_coef * g1, aux_coef * g2, steps_coef * g3];

    model.backward(&cache, &d_policy, &d_value, &mut grads, &mut scratch);

    let total_loss = f64::from(surr_loss) - f64::from(ent_coef * ent)
        + f64::from(vf_coef * l0)
        + f64::from(aux_coef * l1)
        + f64::from(aux_coef * l2)
        + f64::from(steps_coef * l3);

    (total_loss, grads)
}

#[allow(clippy::too_many_arguments)]
fn eval_ppo_loss_only(
    model: &ResMlp,
    features: &[f32; FEATURE_DIM],
    mask: &[bool; NUM_ACTIONS],
    action_idx: usize,
    old_log_prob: f32,
    adv: f32,
    targets: [f32; NUM_VALUE_HEADS],
    ent_coef: f32,
    vf_coef: f32,
    aux_coef: f32,
) -> f64 {
    let mut cache = ForwardCache::new(model.hidden_dim, model.blocks.len());
    let mut scratch = BackwardScratch::new(model.hidden_dim);
    model.forward_train(features, &mut cache, &mut scratch);
    let (probs, log_probs) = masked_log_softmax(&cache.policy_logits, mask);
    let ratio = (log_probs[action_idx] - old_log_prob).exp();
    let clip_eps = 0.2f32;
    let surr_loss = -(ratio * adv).min(ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv);
    let mut ent = 0.0f32;
    for i in 0..NUM_ACTIONS {
        if mask[i] && probs[i] > 1e-12 {
            ent -= probs[i] * log_probs[i];
        }
    }
    let (l0, _) = bce_with_logits_loss_and_grad(cache.value_logits[0], targets[0]);
    let (l1, _) = bce_with_logits_loss_and_grad(cache.value_logits[1], targets[1]);
    let (l2, _) = bce_with_logits_loss_and_grad(cache.value_logits[2], targets[2]);
    let (l3, _) = huber_sigmoid_loss_and_grad(cache.value_logits[3], targets[3], 0.15);
    let steps_coef = 6.0f32;
    f64::from(surr_loss) - f64::from(ent_coef * ent)
        + f64::from(vf_coef * l0)
        + f64::from(aux_coef * l1)
        + f64::from(aux_coef * l2)
        + f64::from(steps_coef * l3)
}

#[test]
fn test_finite_difference_gradient_check_all_params() {
    // Use compact hidden_dim=8, num_blocks=2 so EVERY SINGLE parameter across all layers is checked!
    let mut model = ResMlp::new_random(8, 2, 0x1234_5678);
    // Use non-tiny head weights so policy & value gradients have healthy magnitude across the trunk
    let mut rng = FastRng::new(0x9876_5432);
    for w in &mut model.policy_head.weight {
        *w = rng.next_normal_f32() * 0.3;
    }
    for w in &mut model.value_head.weight {
        *w = rng.next_normal_f32() * 0.3;
    }

    let spec = waterway_spec(true);
    let state = ExpertState::initial(&spec);
    let features = encode_features(&state, &spec);
    let mask = legal_action_mask(&state, &spec);
    // Pick a legal action (MuscleMemory = 0)
    assert!(mask[0]);
    // Verify at least one illegal action exists so masking gradient is tested too
    assert!(!mask[action_index(ExpertAction::ByregotsBlessing)]);

    let (init_logits, _) = model.forward_infer(&features);
    let (_, init_log_probs) = masked_log_softmax(&init_logits, &mask);
    // Slight offset so ratio is ~1.05 (well inside unclipped region [0.8, 1.2])
    let old_log_prob = init_log_probs[0] - 0.05;
    let adv = 0.73f32;
    let targets = [0.68f32, 1.0f32, 0.0f32, 0.42f32];
    let ent_coef = 0.05f32;
    let vf_coef = 0.5f32;
    let aux_coef = 0.25f32;

    let (_, ana_grads) = eval_ppo_loss_and_grads(
        &model,
        &features,
        &mask,
        0,
        old_log_prob,
        adv,
        targets,
        ent_coef,
        vf_coef,
        aux_coef,
    );

    // Flatten analytical grads
    let mut flat_ana = Vec::new();
    ana_grads.visit_params(|s, _| flat_ana.extend_from_slice(s));

    // Illegal action policy_head bias must have strictly 0 gradient
    let illegal_idx = action_index(ExpertAction::ByregotsBlessing);
    assert_eq!(ana_grads.policy_head.bias[illegal_idx], 0.0);

    // Central finite difference over EVERY parameter (f32 optimal step ~ (eps_mach)^(1/3) ≈ 3e-3)
    let eps = 3e-3f32;
    let total_params = model.num_params();
    assert_eq!(flat_ana.len(), total_params);

    let mut max_abs_err = 0.0f64;
    let mut max_rel_err = 0.0f64;

    for target_idx in 0..total_params {
        let mut orig = 0.0f32;
        let mut cursor = 0usize;
        model.visit_params_mut(|s, _| {
            if target_idx >= cursor && target_idx < cursor + s.len() {
                orig = s[target_idx - cursor];
                s[target_idx - cursor] = orig + eps;
            }
            cursor += s.len();
        });
        let loss_plus = eval_ppo_loss_only(
            &model,
            &features,
            &mask,
            0,
            old_log_prob,
            adv,
            targets,
            ent_coef,
            vf_coef,
            aux_coef,
        );

        cursor = 0;
        model.visit_params_mut(|s, _| {
            if target_idx >= cursor && target_idx < cursor + s.len() {
                s[target_idx - cursor] = orig - eps;
            }
            cursor += s.len();
        });
        let loss_minus = eval_ppo_loss_only(
            &model,
            &features,
            &mask,
            0,
            old_log_prob,
            adv,
            targets,
            ent_coef,
            vf_coef,
            aux_coef,
        );

        // Restore
        cursor = 0;
        model.visit_params_mut(|s, _| {
            if target_idx >= cursor && target_idx < cursor + s.len() {
                s[target_idx - cursor] = orig;
            }
            cursor += s.len();
        });

        let num_grad = (loss_plus - loss_minus) / (2.0 * f64::from(eps));
        let ana_grad = f64::from(flat_ana[target_idx]);
        let abs_err = (ana_grad - num_grad).abs();
        let scale = ana_grad.abs().max(num_grad.abs()).max(1e-2);
        let rel_err = abs_err / scale;

        if abs_err > max_abs_err {
            max_abs_err = abs_err;
        }
        if rel_err > max_rel_err {
            max_rel_err = rel_err;
        }
        assert!(
            abs_err < 3e-3 || rel_err < 1.5e-2,
            "grad mismatch at param {target_idx}: analytical={ana_grad:.6}, numerical={num_grad:.6}, abs={abs_err:.6}, rel={rel_err:.6}"
        );
    }

    assert!(max_abs_err < 5e-3, "max_abs_err too large: {max_abs_err}");
    assert!(max_rel_err < 2e-2, "max_rel_err too large: {max_rel_err}");
}

#[test]
fn test_weights_serialization_roundtrip_and_corruption_check() {
    let model = ResMlp::new_random(128, 2, 0xABCD_EF01);
    let bytes = model.to_bytes();
    let loaded = ResMlp::from_bytes(&bytes).expect("valid checkpoint should deserialize");

    assert_eq!(model.hidden_dim, loaded.hidden_dim);
    assert_eq!(model.blocks.len(), loaded.blocks.len());
    assert_eq!(model.num_params(), loaded.num_params());

    let spec = waterway_spec(true);
    let state = ExpertState::initial(&spec);
    let feat = encode_features(&state, &spec);
    let (l1, v1) = model.forward_infer(&feat);
    let (l2, v2) = loaded.forward_infer(&feat);
    assert_eq!(l1, l2);
    assert_eq!(v1, v2);

    // Flipping a byte must fail checksum verification
    let mut bad = bytes.clone();
    bad[42] ^= 0xFF;
    assert!(ResMlp::from_bytes(&bad).is_err());

    // Truncated buffer must fail
    assert!(ResMlp::from_bytes(&bytes[..32]).is_err());
}

#[test]
fn test_policy_value_evaluator_and_puct_integration() {
    let model = ResMlp::new_random(128, 2, 0x5555_AAAA);
    let eval = MlpPolicyValue::new(model);
    let spec = waterway_spec(true);
    let state = ExpertState::initial(&spec);
    let legal = ExpertSim::legal_actions(&state, &spec);

    let pv = eval.evaluate(&state, &spec, &legal);
    assert!((0.0..=1.0).contains(&pv.value));
    assert_eq!(pv.priors.len(), legal.len());
    let sum_p: f32 = pv.priors.iter().map(|(_, p)| *p).sum();
    assert!((sum_p - 1.0).abs() < 1e-5);

    // Plug directly into craft_solver::expert::ExpertOnlineSolver
    let online = ExpertOnlineSolver::new(
        Arc::new(eval.clone()),
        ExpertSolverConfig {
            budget_ms: 25,
            num_threads: 1,
            top_k: 3,
            ..ExpertSolverConfig::default()
        },
    );
    let out = online.solve(&state, &spec);
    assert!(!out.recommendations.is_empty());

    // Run pure neural Chance-Node PUCT
    let puct_res = puct_search(&state, &spec, &eval, &PuctConfig::with_sims(64), 42)
        .expect("puct should return an action");
    assert!(ExpertSim::is_legal(&state, &spec, puct_res.best_action));
    assert_eq!(puct_res.simulations, 64);
}

#[test]
fn test_reward_curve_and_domain_randomization() {
    let spec = waterway_spec(true);
    let mut broken = ExpertState::initial(&spec);
    broken.durability = 0;
    broken.progress = spec.max_progress - 1;
    assert_eq!(terminal_reward(&broken, &spec), 0.0);

    let mut zero_q = ExpertState::initial(&spec);
    zero_q.progress = spec.max_progress;
    zero_q.quality = 0;
    assert!((terminal_reward(&zero_q, &spec) - 0.02).abs() < 1e-6);

    let mut full_q = ExpertState::initial(&spec);
    full_q.progress = spec.max_progress;
    full_q.quality = 31_500; // target_quality
    assert!((terminal_reward(&full_q, &spec) - 1.0).abs() < 1e-6);

    // Check domain randomization produces valid Waterway, Expert, and Standard recipes
    let mut rng = FastRng::new(777);
    let mut saw_expert = false;
    let mut saw_standard = false;
    for _ in 0..100 {
        let s = sample_training_spec(&mut rng);
        let init = ExpertState::initial(&s);
        assert!(!ExpertSim::legal_actions(&init, &s).is_empty());
        if s.is_expert {
            saw_expert = true;
        } else {
            saw_standard = true;
            // Verify standard recipe includes Excellent (and ExpertSim handles Excellent->Poor)
            let next_after_exc = s.conditions.next_distribution(CraftCondition::Excellent);
            assert_eq!(next_after_exc, vec![(CraftCondition::Poor, 1.0)]);
        }
        // Standard condition weights sanity
        let _ = ConditionWeights::standard_recipe();
    }
    assert!(saw_expert && saw_standard);
}

#[test]
fn test_v2_frozen_suite_tiers_and_alphazero_puct() {
    use icexiv_craft_rl::env::{
        TaskCategory, build_frozen_generalization_suite_80, sample_training_task,
        terminal_reward_with_tiers,
    };
    use icexiv_craft_rl::puct::puct_search_with_tiers;

    // 1. Frozen 80-ep generalization suite has 20 of each of the 4 categories
    let suite = build_frozen_generalization_suite_80(0xCAFE_BABE_2026_0002);
    assert_eq!(suite.len(), 80);
    for (cat, expected) in [
        (TaskCategory::DiverseExpert, 20),
        (TaskCategory::ConditionsFlagExpert, 20),
        (TaskCategory::CosmicThreeTier, 20),
        (TaskCategory::StandardFourBall, 20),
    ] {
        let cnt = suite.iter().filter(|t| t.category == cat).count();
        assert_eq!(cnt, expected);
    }

    // 2. 3-tier cosmic reward monotonicity across bronze/silver/gold thresholds
    let cosmic = suite
        .iter()
        .find(|t| t.category == TaskCategory::CosmicThreeTier)
        .unwrap();
    assert!(cosmic.is_multi_tier());
    let [q1, q2, q3] = cosmic.quality_tiers;
    assert!(q1 < q2 && q2 < q3);
    let mut st = ExpertState::initial(&cosmic.spec);
    st.progress = cosmic.spec.max_progress;
    st.quality = q1.saturating_sub(1);
    let r0 = terminal_reward_with_tiers(&st, &cosmic.spec, cosmic.quality_tiers);
    st.quality = q1;
    let r1 = terminal_reward_with_tiers(&st, &cosmic.spec, cosmic.quality_tiers);
    st.quality = q2;
    let r2 = terminal_reward_with_tiers(&st, &cosmic.spec, cosmic.quality_tiers);
    st.quality = q3;
    let r3 = terminal_reward_with_tiers(&st, &cosmic.spec, cosmic.quality_tiers);
    assert!(r0 < r1 && r1 < r2 && r2 < r3);
    assert!((r3 - 1.0).abs() < 1e-6);

    // 3. AlphaZero PUCT with Dirichlet noise + visit_policy sums to 1.0
    let mut m1 = ResMlp::new_random(128, 2, 101);
    let m2 = ResMlp::new_random(128, 2, 202);
    m1.ema_update(&m2, 0.9);
    let eval = MlpPolicyValue::new(m1);
    let mut rng = FastRng::new(999);
    let task = sample_training_task(&mut rng);
    let init = ExpertState::initial(&task.spec);
    let pcfg = PuctConfig::self_play(48, 1.0);
    let res = puct_search_with_tiers(&init, &task.spec, task.quality_tiers, &eval, &pcfg, 77)
        .expect("self-play puct should return result");
    let pi = res.visit_policy(0.75);
    let sum_pi: f32 = pi.iter().sum();
    assert!((sum_pi - 1.0).abs() < 1e-5);
}

#[test]
fn test_v3_universal_utility_exd_conditions_and_expv_v1_v2_compat() {
    use icexiv_craft_rl::features::{
        FEATURE_DIM_V1, UtilityWeights, encode_features_v1, encode_features_v2, ff14_hq_prob,
        unified_quality_utility, unified_terminal_reward,
    };
    use icexiv_craft_rl::sim::{EXPERT_RLVL_CONDITIONS_FLAGS, WATERWAY_CONDITIONS_FLAG};
    use icexiv_craft_rl::universal::{
        BENCH_CORE_SUITE_SEED, BenchmarkTrack, RecipeCatalog,
        build_frozen_universal_benchmark_suite, perturb_conditions_dirichlet,
        resolve_exd_conditions, sample_training_task, standard_conditions_for_level,
        waterway_1523_spec,
    };

    // 1. Unified utility across all 4 modes
    assert!((ff14_hq_prob(0, 10000) - 0.01).abs() < 1e-6);
    assert!((ff14_hq_prob(10000, 10000) - 1.0).abs() < 1e-6);
    assert!((ff14_hq_prob(8000, 10000) - 0.71).abs() < 1e-6);

    // Pure completion
    let u_pure = unified_quality_utility(0, 10000, [0, 0, 0], UtilityWeights::pure_completion());
    assert!((u_pure - 1.0).abs() < 1e-6);

    // Hard threshold
    let u_miss =
        unified_quality_utility(31499, 31520, [31500; 3], UtilityWeights::hard_threshold());
    let u_hit = unified_quality_utility(31500, 31520, [31500; 3], UtilityWeights::hard_threshold());
    assert_eq!(u_miss, 0.0);
    assert!((u_hit - 1.0).abs() < 1e-6);

    // Multi-tier collectable with Q_3 < Q_max
    let w_mt = UtilityWeights::multi_tier(0.25, 0.30, 0.45);
    assert_eq!(
        unified_quality_utility(4999, 20000, [5000, 10000, 16000], w_mt),
        0.0
    );
    assert!((unified_quality_utility(5000, 20000, [5000, 10000, 16000], w_mt) - 0.25).abs() < 1e-5);
    assert!(
        (unified_quality_utility(10000, 20000, [5000, 10000, 16000], w_mt) - 0.55).abs() < 1e-5
    );
    assert!((unified_quality_utility(16000, 20000, [5000, 10000, 16000], w_mt) - 1.0).abs() < 1e-5);

    // Broken craft always yields 0.0
    let ww = waterway_1523_spec(true, 764, 5629);
    let mut broken = ExpertState::initial(&ww);
    broken.durability = 0;
    broken.progress = ww.max_progress - 1;
    assert_eq!(
        unified_terminal_reward(&broken, &ww, [31500; 3], UtilityWeights::hard_threshold()),
        0.0
    );

    // 2. Teamcraft & EXD condition rules (48 real flags + Waterway 1523 GoodOmen=0 & Sturdy~28.6%)
    let std_hi = standard_conditions_for_level(100);
    assert!((std_hi.prob_of(CraftCondition::Good) - 0.25).abs() < 1e-5);
    assert!((std_hi.prob_of(CraftCondition::Excellent) - 0.04).abs() < 1e-5);
    let std_lo = standard_conditions_for_level(50);
    assert!((std_lo.prob_of(CraftCondition::Good) - 0.20).abs() < 1e-5);

    assert_eq!(EXPERT_RLVL_CONDITIONS_FLAGS.len(), 48);
    let ww_cond = resolve_exd_conditions(776, true, 100);
    assert_eq!(ww_cond.prob_of(CraftCondition::GoodOmen), 0.0);
    assert!((ww_cond.prob_of(CraftCondition::Sturdy) - (0.32 / 1.12)).abs() < 1e-3);

    // Dirichlet perturbation preserves zero support
    let mut rng = FastRng::new(0xD181_C41E);
    let pert = perturb_conditions_dirichlet(&ww_cond, 8.0, 0.10, &mut rng);
    assert_eq!(pert.prob_of(CraftCondition::GoodOmen), 0.0);
    assert_eq!(pert.prob_of(CraftCondition::Excellent), 0.0);
    assert!(pert.prob_of(CraftCondition::Sturdy) > 0.0);
    assert!(pert.prob_of(CraftCondition::Normal) >= 0.099);

    // 3. EXPV v1 (56d), EXPV v2 (60d), & EXPV v3 (62d) roundtrip + prefix match + warm-start lifting
    let m_v1 = ResMlp::new_random_with_feature_dim(FEATURE_DIM_V1, 128, 2, 11);
    let b_v1 = m_v1.to_bytes();
    assert_eq!(u32::from_le_bytes(b_v1[4..8].try_into().unwrap()), 1);
    assert_eq!(u32::from_le_bytes(b_v1[8..12].try_into().unwrap()), 56);
    let loaded_v1 = ResMlp::from_bytes(&b_v1).expect("EXPV v1 load");
    assert_eq!(loaded_v1.feature_dim, 56);

    let m_v2 =
        ResMlp::new_random_with_feature_dim(icexiv_craft_rl::features::FEATURE_DIM_V2, 128, 2, 22);
    let b_v2 = m_v2.to_bytes();
    assert_eq!(u32::from_le_bytes(b_v2[4..8].try_into().unwrap()), 2);
    assert_eq!(u32::from_le_bytes(b_v2[8..12].try_into().unwrap()), 60);
    let loaded_v2 = ResMlp::from_bytes(&b_v2).expect("EXPV v2 load");
    assert_eq!(loaded_v2.feature_dim, 60);

    let m_v3 =
        ResMlp::new_random_with_feature_dim(icexiv_craft_rl::features::FEATURE_DIM_V3, 128, 2, 33);
    let b_v3 = m_v3.to_bytes();
    assert_eq!(u32::from_le_bytes(b_v3[4..8].try_into().unwrap()), 3);
    assert_eq!(u32::from_le_bytes(b_v3[8..12].try_into().unwrap()), 62);
    assert_eq!(u32::from_le_bytes(b_v3[20..24].try_into().unwrap()), 34);
    let loaded_v3 = ResMlp::from_bytes(&b_v3).expect("EXPV v3 load");
    assert_eq!(loaded_v3.feature_dim, 62);
    assert_eq!(loaded_v3.num_actions, 34);

    let m_v4 =
        ResMlp::new_random_with_feature_dim(icexiv_craft_rl::features::FEATURE_DIM_V4, 128, 3, 44);
    let b_v4 = m_v4.to_bytes();
    assert_eq!(u32::from_le_bytes(b_v4[4..8].try_into().unwrap()), 4);
    assert_eq!(u32::from_le_bytes(b_v4[8..12].try_into().unwrap()), 63);
    assert_eq!(u32::from_le_bytes(b_v4[20..24].try_into().unwrap()), 35);
    let loaded_v4 = ResMlp::from_bytes(&b_v4).expect("EXPV v4 load");
    assert_eq!(loaded_v4.feature_dim, 63);
    assert_eq!(loaded_v4.num_actions, 35);

    let mut ww_splend = ww.clone();
    ww_splend.splendorous_good_bonus = true;
    ww_splend.stellar_steady_hand_charges = 2;
    let init = ExpertState::initial(&ww_splend);
    let f56 = encode_features_v1(&init, &ww_splend, [31500; 3]);
    let f60 = encode_features_v2(
        &init,
        &ww_splend,
        [31500; 3],
        UtilityWeights::hard_threshold(),
    );
    let f62 = icexiv_craft_rl::features::encode_features_v3(
        &init,
        &ww_splend,
        [31500; 3],
        UtilityWeights::hard_threshold(),
    );
    let f63 = icexiv_craft_rl::features::encode_features_v4(
        &init,
        &ww_splend,
        [31500; 3],
        UtilityWeights::hard_threshold(),
    );
    assert_eq!(f56.len(), 56);
    assert_eq!(f60.len(), 60);
    assert_eq!(f62.len(), 62);
    assert_eq!(f63.len(), icexiv_craft_rl::features::FEATURE_DIM_V4);
    assert_eq!(&f60[..56], &f56[..]);
    assert_eq!(&f62[..60], &f60[..]);
    assert_eq!(&f63[..62], &f62[..]);
    assert_eq!(f63[60], 1.0);
    assert!((f63[61] - 2.0 / 3.0).abs() < 1e-6);
    assert_eq!(f63[62], 0.0);

    // 56d, 60d & 62d models run seamlessly on 63d feature slice
    assert_eq!(loaded_v1.forward_infer(&f56), loaded_v1.forward_infer(&f63));
    assert_eq!(loaded_v2.forward_infer(&f60), loaded_v2.forward_infer(&f63));
    assert_eq!(loaded_v3.forward_infer(&f62), loaded_v3.forward_infer(&f63));
    assert_eq!(loaded_v3.forward_infer(&f63).0[34], f32::NEG_INFINITY);

    // Exact function-preserving zero-init lift from 60d -> 62d
    let lifted_v3 = loaded_v2.lift_to_v3(true, 99);
    assert_eq!(lifted_v3.feature_dim, 62);
    assert_eq!(loaded_v2.forward_infer(&f60), lifted_v3.forward_infer(&f62));

    // Deepened lift from 60d (2 blocks) -> 62d (3 blocks)
    let deepened = loaded_v2.lift_and_deepen_to_v3(3, 123);
    assert_eq!(deepened.feature_dim, 62);
    assert_eq!(deepened.blocks.len(), 3);
    let (l_orig, v_orig) = loaded_v2.forward_infer(&f60);
    let (l_deep, v_deep) = deepened.forward_infer(&f62);
    assert!((v_orig[0] - v_deep[0]).abs() < 0.05);
    assert!((l_orig[0] - l_deep[0]).abs() < 0.25);

    // Verify ExpertSim 1.75x Good bonus exact floor formula vs 1.50x
    let mut good_st = ExpertState::initial(&ww);
    good_st.condition = CraftCondition::Good;
    good_st.buffs.inner_quiet = 6;
    good_st.buffs.innovation = 2;
    let q_normal_good = ExpertSim::quality_gain(&good_st, &ww, ExpertAction::PreciseTouch);
    let q_splend_good = ExpertSim::quality_gain(&good_st, &ww_splend, ExpertAction::PreciseTouch);
    assert!(q_splend_good > q_normal_good);
    // Exact ratio should be floor(base * 150 * 160 * 150 * 7 / 4_000_000) vs * 6
    let expected_splend = (u64::from(ww.base_quality) * 150 * 160 * 150 * 7 / 4_000_000) as u32;
    assert_eq!(q_splend_good, expected_splend);

    // 4. Full catalog & Two-Wing DR + Frozen 500-ep Four-Track Benchmark Suite
    let cat = RecipeCatalog::global();
    assert!(
        cat.total_recipes > 5000,
        "expected thousands of real recipes, got {}",
        cat.total_recipes
    );

    let bench = build_frozen_universal_benchmark_suite(BENCH_CORE_SUITE_SEED);
    assert_eq!(bench.len(), 500);
    assert_eq!(
        bench.iter().filter(|t| t.track.major_track() == 1).count(),
        80
    );
    assert_eq!(
        bench.iter().filter(|t| t.track.major_track() == 2).count(),
        260
    );
    assert_eq!(
        bench.iter().filter(|t| t.track.major_track() == 3).count(),
        80
    );
    assert_eq!(
        bench.iter().filter(|t| t.track.major_track() == 4).count(),
        80
    );
    assert_eq!(
        bench
            .iter()
            .filter(|t| t.track == BenchmarkTrack::Track2bWaterway1523NonSpec664)
            .count(),
        40
    );

    // 5. 1.75x Splendorous suite + Two-Wing DR training sampler
    let splend = icexiv_craft_rl::universal::build_frozen_splendorous_suite_240();
    assert_eq!(splend.len(), 240);
    assert!(splend.iter().all(|t| t.spec.splendorous_good_bonus));
    let mut saw_splend_true = false;
    let mut saw_splend_false = false;
    let mut saw_ssh_pos = false;
    for _ in 0..160 {
        let t = sample_training_task(&mut rng);
        let st = ExpertState::initial(&t.spec);
        assert!(!ExpertSim::legal_actions(&st, &t.spec).is_empty());
        let w_sum: f32 = t.utility_weights.as_array().iter().sum();
        assert!((w_sum - 1.0).abs() < 1e-5);
        if t.spec.splendorous_good_bonus {
            saw_splend_true = true;
        } else {
            saw_splend_false = true;
        }
        if t.spec.stellar_steady_hand_charges > 0 {
            saw_ssh_pos = true;
        }
    }
    assert!(saw_splend_true && saw_splend_false);
    assert!(saw_ssh_pos);
    let _ = WATERWAY_CONDITIONS_FLAG;
}

#[test]
fn test_expv_v4_binary_contract_and_steady_hand_physics() {
    use icexiv_craft_rl::env::sample_next_state;
    use icexiv_craft_rl::features::{UtilityWeights, encode_features_v4};
    use icexiv_craft_rl::puct::puct_search_universal;
    use icexiv_craft_rl::universal::waterway_1523_spec_with_splendorous;

    // 1. Export EXPV v4 (63d/35a, H=128, 3xResBlock) and verify binary header + round-trip contract
    let rl_model = ResMlp::new_random_with_feature_dim(
        icexiv_craft_rl::features::FEATURE_DIM_V4,
        128,
        3,
        0x2026_0505,
    );
    let bytes = rl_model.to_bytes();
    assert_eq!(&bytes[0..4], b"EXPV");
    assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()), 4);
    assert_eq!(u32::from_le_bytes(bytes[8..12].try_into().unwrap()), 63);
    assert_eq!(u32::from_le_bytes(bytes[12..16].try_into().unwrap()), 128);
    assert_eq!(u32::from_le_bytes(bytes[16..20].try_into().unwrap()), 3);
    assert_eq!(u32::from_le_bytes(bytes[20..24].try_into().unwrap()), 35);
    assert_eq!(u32::from_le_bytes(bytes[24..28].try_into().unwrap()), 3);

    let meta = ResMlp::inspect_bytes(&bytes).expect("EXPV v4 header metadata must validate");
    assert_eq!(meta.abi_version, 4);
    assert_eq!(meta.feature_dim, 63);
    assert_eq!(meta.num_actions, 35);
    assert_eq!(meta.hidden_dim, 128);
    assert_eq!(meta.num_res_blocks, 3);
    assert_eq!(meta.param_count, rl_model.num_params());

    let reloaded = ResMlp::from_bytes(&bytes).expect("EXPV v4 must reload cleanly");
    assert_eq!(reloaded.to_bytes(), bytes);

    // 2. Verify encode_features_v4 & forward_infer determinism across diverse states (incl. Steady Hand)
    #[allow(clippy::type_complexity)]
    let test_cases: &[(u8, u8, CraftCondition, bool, [u32; 3], [f32; 4])] = &[
        (
            0,
            0,
            CraftCondition::Normal,
            false,
            [31500, 31500, 31500],
            [0.0, 0.0, 0.0, 1.0],
        ),
        (
            1,
            0,
            CraftCondition::Primed,
            true,
            [12000, 22000, 31500],
            [0.0, 0.25, 0.30, 0.45],
        ),
        (
            2,
            3,
            CraftCondition::Good,
            true,
            [31520, 31520, 31520],
            [1.0, 0.0, 0.0, 0.0],
        ),
        (
            4,
            5,
            CraftCondition::Centered,
            false,
            [0, 0, 0],
            [0.0, 1.0, 0.0, 0.0],
        ),
        (
            3,
            1,
            CraftCondition::Pliant,
            true,
            [10000, 20000, 28000],
            [0.2, 0.2, 0.3, 0.3],
        ),
    ];

    for &(charges, left, cond, splend, tiers, w_arr) in test_cases {
        let mut spec = waterway_1523_spec_with_splendorous(true, 764, 5629, splend);
        spec.stellar_steady_hand_charges = charges;
        let mut st = ExpertState::initial(&spec);
        st.step = 9;
        st.progress = 4100;
        st.quality = 11200;
        st.durability = 40;
        st.cp = 510;
        st.condition = cond;
        st.buffs.inner_quiet = 5;
        st.buffs.innovation = 2;
        st.buffs.veneration = 3;
        st.buffs.manipulation = 4;
        st.buffs.expedience = left > 0;
        st.steady_hand_charges = charges;
        st.steady_hand_left = left;

        let rl_w = UtilityWeights::from_array(w_arr);
        let f_rl = encode_features_v4(&st, &spec, tiers, rl_w);
        assert_eq!(f_rl.len(), 63);
        assert!(f_rl.iter().all(|v| v.is_finite()));
        assert!((f_rl[60] - if splend { 1.0 } else { 0.0 }).abs() < 1e-6);
        assert!((f_rl[61] - (f32::from(charges) / 3.0).clamp(0.0, 1.0)).abs() < 1e-6);
        assert!((f_rl[62] - (f32::from(left) / 3.0).clamp(0.0, 1.0)).abs() < 1e-6);

        let (l_rl, v_rl) = rl_model.forward_infer(&f_rl);
        let (l_re, v_re) = reloaded.forward_infer(&f_rl);
        for a in 0..35 {
            assert!((l_rl[a] - l_re[a]).abs() < 1e-6);
        }
        for vh in 0..3 {
            assert!((v_rl[vh] - v_re[vh]).abs() < 1e-6);
        }
    }

    // 3. Verify Steady Hand simulation physics in sample_next_state (Primed -> 5t, 100% Rapid/Hasty/Daring)
    let mut ssh_spec = waterway_1523_spec_with_splendorous(true, 764, 5629, true);
    ssh_spec.stellar_steady_hand_charges = 3;
    let mut st = ExpertState::initial(&ssh_spec);
    assert_eq!(st.steady_hand_charges, 3);
    assert_eq!(st.steady_hand_left, 0);
    assert!(ExpertSim::is_legal(
        &st,
        &ssh_spec,
        ExpertAction::StellarSteadyHand
    ));
    st.condition = CraftCondition::Primed;
    let mut rng = FastRng::new(0x57EA_D400);
    let after_ssh = sample_next_state(&st, &ssh_spec, ExpertAction::StellarSteadyHand, &mut rng)
        .expect("StellarSteadyHand should succeed");
    assert_eq!(after_ssh.steady_hand_charges, 2);
    assert_eq!(after_ssh.steady_hand_left, 5);
    assert_eq!(after_ssh.step, 2);

    // Under steady_hand_left > 0, RapidSynthesis & HastyTouch must succeed 100% across 50 trials
    for trial in 0..50u64 {
        let mut trng = FastRng::new(0x1000 + trial);
        let mut s_rapid = after_ssh;
        s_rapid.condition = CraftCondition::Normal;
        let out_r = sample_next_state(&s_rapid, &ssh_spec, ExpertAction::RapidSynthesis, &mut trng)
            .expect("RapidSynthesis legal");
        assert!(
            out_r.progress > s_rapid.progress,
            "RapidSynthesis must be 100% under Steady Hand"
        );
        assert_eq!(out_r.steady_hand_left, 4);

        let out_h = sample_next_state(&s_rapid, &ssh_spec, ExpertAction::HastyTouch, &mut trng)
            .expect("HastyTouch legal");
        assert!(
            out_h.quality > s_rapid.quality,
            "HastyTouch must be 100% under Steady Hand"
        );
        assert!(out_h.buffs.expedience);

        let out_d = sample_next_state(&out_h, &ssh_spec, ExpertAction::DaringTouch, &mut trng)
            .expect("DaringTouch legal");
        assert!(
            out_d.quality > out_h.quality,
            "DaringTouch must be 100% under Steady Hand"
        );
    }

    // 4. Exact function-preserving lift_v3_to_v4 and 34-action PUCT masking
    let m_v3 = ResMlp::new_random_with_feature_dim(
        icexiv_craft_rl::features::FEATURE_DIM_V3,
        128,
        3,
        0x2026_0404,
    );
    assert_eq!(m_v3.feature_dim, 62);
    assert_eq!(m_v3.num_actions, 34);
    assert_eq!(m_v3.hidden_dim, 128);
    assert_eq!(m_v3.blocks.len(), 3);

    let lifted = m_v3.lift_v3_to_v4(0.25);
    assert_eq!(lifted.feature_dim, 63);
    assert_eq!(lifted.num_actions, 35);
    assert_eq!(lifted.hidden_dim, 128);
    assert_eq!(lifted.blocks.len(), 3);

    let lifted_bytes = lifted.to_bytes();
    let lifted_re = ResMlp::from_bytes(&lifted_bytes).expect("lifted EXPV v4 must reload");
    assert_eq!(lifted_re.to_bytes(), lifted_bytes);
    let ww = waterway_1523_spec_with_splendorous(true, 764, 5629, false);
    let init_ww = ExpertState::initial(&ww);
    let feat = encode_features_v4(&init_ww, &ww, [31500; 3], UtilityWeights::hard_threshold());

    let (l_v3, v_v3) = m_v3.forward_infer(&feat);
    let (l_v4, v_v4) = lifted.forward_infer(&feat);
    let (l_re, v_re) = lifted_re.forward_infer(&feat);
    assert_eq!(l_v3[34], f32::NEG_INFINITY);
    for a in 0..34 {
        assert!((l_v3[a] - l_v4[a]).abs() < 1e-6);
        assert!((l_v4[a] - l_re[a]).abs() < 1e-6);
    }
    assert!((l_v4[34] - 0.25).abs() < 1e-6);
    assert!((l_v4[34] - l_re[34]).abs() < 1e-6);
    for vh in 0..3 {
        assert!((v_v3[vh] - v_v4[vh]).abs() < 1e-6);
        assert!((v_v4[vh] - v_re[vh]).abs() < 1e-6);
    }

    // 34-action EXPV v3 model in PUCT must never select StellarSteadyHand even when charges > 0
    let eval_v3 = MlpPolicyValue::new(m_v3);
    let pcfg = PuctConfig::v2_with_sims(64, 0.993);
    let res = puct_search_universal(
        &st,
        &ssh_spec,
        [31500; 3],
        UtilityWeights::hard_threshold(),
        &eval_v3,
        &pcfg,
        42,
    )
    .expect("EXPV v3 PUCT should succeed on Steady Hand recipe");
    assert_ne!(res.best_action, ExpertAction::StellarSteadyHand);
    assert!(
        res.action_stats
            .iter()
            .all(|(a, _, _)| *a != ExpertAction::StellarSteadyHand)
    );

    // 5. Verify Track 3b frozen suite (100 eps), 6-track validation suite (320 eps), and DR samplers
    let t3b = icexiv_craft_rl::universal::build_frozen_track3b_steady_hand_suite_100();
    assert_eq!(t3b.len(), 100);
    assert!(t3b.iter().all(|t| t.spec.stellar_steady_hand_charges >= 1));
    for c in 1u8..=4 {
        assert!(
            t3b.iter().any(|t| t.spec.stellar_steady_hand_charges == c),
            "Track 3b must include missions with charges={c}"
        );
    }
    let t3b_nosh = icexiv_craft_rl::universal::disable_steady_hand_clone(&t3b);
    assert!(
        t3b_nosh
            .iter()
            .all(|t| t.spec.stellar_steady_hand_charges == 0)
    );

    let val_suite = icexiv_craft_rl::universal::build_validation_suite(0x7A50_CAFE_0005);
    assert_eq!(val_suite.len(), 320);
    assert_eq!(
        val_suite
            .iter()
            .filter(
                |t| t.track == icexiv_craft_rl::universal::BenchmarkTrack::Track3bCosmicSteadyHand
            )
            .count(),
        80
    );

    let mut saw_c = [false; 4];
    for _ in 0..240 {
        let t = icexiv_craft_rl::universal::sample_training_task(&mut rng);
        let st = ExpertState::initial(&t.spec);
        assert!(!ExpertSim::legal_actions(&st, &t.spec).is_empty());
        if (1..=4).contains(&t.spec.stellar_steady_hand_charges) {
            saw_c[usize::from(t.spec.stellar_steady_hand_charges - 1)] = true;
        }
    }
    assert!(
        saw_c.iter().all(|&b| b),
        "training DR must cover charges 1..=4: {saw_c:?}"
    );
}

#[test]
fn test_expv_v5_contract_lambda_dual_track_puct_and_auto_mode() {
    use icexiv_craft_rl::features::{
        EXPECTED_STEPS_SCALE, FEATURE_DIM_V1, FEATURE_DIM_V2, FEATURE_DIM_V3, FEATURE_DIM_V4,
        FEATURE_DIM_V5, UtilityWeights, compute_auto_speed_pref, encode_features_v5, lambda_from_u,
        u_from_lambda,
    };
    use icexiv_craft_rl::nn::{NUM_VALUE_HEADS_V5, WEIGHTS_FORMAT_VERSION_V5};
    use icexiv_craft_rl::puct::puct_search_v5;
    use icexiv_craft_rl::universal::waterway_1523_spec_with_splendorous;

    // 1. Exact lambda(u) <-> u(lambda) bidirectional mapping
    assert!((lambda_from_u(0.0) - 0.0005).abs() < 1e-8);
    assert!((lambda_from_u(0.5) - 0.0005 * 30.0_f32.sqrt()).abs() < 1e-7);
    assert!((lambda_from_u(0.78) - 0.0005 * 30.0_f32.powf(0.78)).abs() < 1e-7);
    assert!((lambda_from_u(1.0) - 0.015).abs() < 1e-7);
    for &u in &[0.0f32, 0.12, 0.25, 0.5, 0.78, 0.93, 1.0] {
        let lam = lambda_from_u(u);
        let u_back = u_from_lambda(lam);
        assert!((u - u_back).abs() < 1e-6);
    }
    assert_eq!(u_from_lambda(0.0), 0.0);
    assert_eq!(u_from_lambda(1.0), 1.0);

    // 2. EXPV v5 binary layout & header contract
    let m_v5 = ResMlp::new_random_with_feature_dim(FEATURE_DIM_V5, 128, 3, 0x2026_0606);
    assert_eq!(m_v5.feature_dim, 64);
    assert_eq!(m_v5.num_actions, 35);
    assert_eq!(m_v5.num_value_heads, NUM_VALUE_HEADS_V5);
    assert_eq!(m_v5.num_params(), 114_471);

    let bytes = m_v5.to_bytes();
    assert_eq!(&bytes[0..4], b"EXPV");
    assert_eq!(
        u32::from_le_bytes(bytes[4..8].try_into().unwrap()),
        WEIGHTS_FORMAT_VERSION_V5
    );
    assert_eq!(u32::from_le_bytes(bytes[8..12].try_into().unwrap()), 64);
    assert_eq!(u32::from_le_bytes(bytes[12..16].try_into().unwrap()), 128);
    assert_eq!(u32::from_le_bytes(bytes[16..20].try_into().unwrap()), 3);
    assert_eq!(u32::from_le_bytes(bytes[20..24].try_into().unwrap()), 35);
    assert_eq!(u32::from_le_bytes(bytes[24..28].try_into().unwrap()), 4);

    let meta_v5 = ResMlp::inspect_bytes(&bytes).expect("EXPV v5 metadata must parse");
    assert_eq!(meta_v5.abi_version, 5);
    assert_eq!(meta_v5.feature_dim, 64);
    assert_eq!(meta_v5.num_actions, 35);
    assert_eq!(meta_v5.num_value_heads, 4);
    assert_eq!(meta_v5.hidden_dim, 128);
    assert_eq!(meta_v5.num_res_blocks, 3);
    assert_eq!(meta_v5.param_count, m_v5.num_params());

    // Verify FNV-1a 64-bit checksum independently
    let payload = &bytes[..bytes.len() - 8];
    let mut fnv: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in payload {
        fnv ^= u64::from(b);
        fnv = fnv.wrapping_mul(0x0100_0000_01b3);
    }
    let stored_crc = u64::from_le_bytes(bytes[bytes.len() - 8..].try_into().unwrap());
    assert_eq!(stored_crc, fnv);
    assert_eq!(meta_v5.fnv1a_64, fnv);

    // Round-trip & corruption rejection
    let reloaded = ResMlp::from_bytes(&bytes).expect("EXPV v5 must reload cleanly");
    assert_eq!(reloaded.to_bytes(), bytes);
    let mut corrupted = bytes.clone();
    corrupted[40] ^= 0xFF;
    assert!(ResMlp::from_bytes(&corrupted).is_err());

    // 3. Backward compatibility across ALL legacy formats: v1(56/34/3), v2(60/34/3), v3(62/34/3), v4(63/35/3), v5(64/35/4)
    for &(dim, exp_ver, exp_act, exp_vh) in &[
        (FEATURE_DIM_V1, 1u32, 34usize, 3usize),
        (FEATURE_DIM_V2, 2, 34, 3),
        (FEATURE_DIM_V3, 3, 34, 3),
        (FEATURE_DIM_V4, 4, 35, 3),
        (FEATURE_DIM_V5, 5, 35, 4),
    ] {
        let m = ResMlp::new_random_with_feature_dim(dim, 32, 1, 0xABCD + dim as u64);
        let b = m.to_bytes();
        assert_eq!(u32::from_le_bytes(b[4..8].try_into().unwrap()), exp_ver);
        let r = ResMlp::from_bytes(&b).expect("legacy/v5 format must round-trip");
        assert_eq!(
            (r.feature_dim, r.num_actions, r.num_value_heads),
            (dim, exp_act, exp_vh)
        );
        assert_eq!(r.to_bytes(), b);
    }

    // 4. encode_features_v5 layout + forward_infer round-trip parity
    let spec = waterway_1523_spec_with_splendorous(true, 764, 5629, true);
    let mut st = ExpertState::initial(&spec);
    st.step = 6;
    st.progress = 2100;
    st.quality = 8400;
    st.durability = 45;
    st.cp = 520;
    st.steady_hand_charges = 2;
    st.steady_hand_left = 3;
    for &u in &[0.0f32, 0.5, 0.78, 1.0] {
        let f64_rl = encode_features_v5(
            &st,
            &spec,
            [10_000, 20_000, 31_500],
            UtilityWeights::multi_tier(0.25, 0.30, 0.45),
            u,
        );
        assert_eq!(f64_rl.len(), 64);
        assert!((f64_rl[63] - u).abs() < 1e-6);
        let (l_rl, v_rl) = m_v5.forward_infer(&f64_rl);
        let (l_re, v_re) = reloaded.forward_infer(&f64_rl);
        for a in 0..35 {
            assert!((l_rl[a] - l_re[a]).abs() < 1e-6);
        }
        for vh in 0..4 {
            assert!((v_rl[vh] - v_re[vh]).abs() < 1e-6);
            assert!((0.0..=1.0).contains(&v_rl[vh]));
        }
    }

    // 5. Exact function-preserving lift_v4_to_v5
    let m_v4 = ResMlp::new_random_with_feature_dim(FEATURE_DIM_V4, 128, 3, 0x2026_0506);
    assert_eq!(
        (m_v4.feature_dim, m_v4.num_actions, m_v4.num_value_heads),
        (63, 35, 3)
    );
    let lifted = m_v4.lift_v4_to_v5(0.40);
    assert_eq!(
        (
            lifted.feature_dim,
            lifted.num_actions,
            lifted.num_value_heads
        ),
        (64, 35, 4)
    );
    assert_eq!(lifted.num_params(), 114_471);
    let lifted_bytes = lifted.to_bytes();
    let lifted_re = ResMlp::from_bytes(&lifted_bytes).expect("lifted EXPV v5 must reload");
    assert_eq!(lifted_re.to_bytes(), lifted_bytes);
    for &u in &[0.0f32, 0.5, 1.0] {
        let feat = encode_features_v5(&st, &spec, [31500; 3], UtilityWeights::hard_threshold(), u);
        let (l_old, v_old) = m_v4.forward_infer(&feat);
        let (l_new, v_new) = lifted.forward_infer(&feat);
        let (l_re, v_re) = lifted_re.forward_infer(&feat);
        for a in 0..35 {
            assert!(
                (l_old[a] - l_new[a]).abs() < 1e-6,
                "lift changed logit[{a}] at u={u}"
            );
            assert!((l_new[a] - l_re[a]).abs() < 1e-6);
        }
        for vh in 0..3 {
            assert!(
                (v_old[vh] - v_new[vh]).abs() < 1e-6,
                "lift changed value[{vh}] at u={u}"
            );
            assert!((v_new[vh] - v_re[vh]).abs() < 1e-6);
        }
        assert!(
            (v_new[3] - 0.40).abs() < 1e-5,
            "head[3] prior must be 0.40, got {}",
            v_new[3]
        );
    }

    // 6. Dual-track unbiased PUCT check:
    // On a 1-step-to-complete pure-completion craft, verify:
    // - U_raw is strictly UNDISCOUNTED (exact 1.0 on terminal completion, not gamma^1)
    // - 1-step advancing completion has Q_steps == 1.0 -> Q_score = 1.0 - lambda(u) * 1.0
    let mut easy_spec = waterway_1523_spec_with_splendorous(true, 764, 5629, false);
    easy_spec.max_quality = 0;
    easy_spec.target_quality = Some(0);
    let mut near_done = ExpertState::initial(&easy_spec);
    near_done.step = 2;
    near_done.progress = easy_spec
        .max_progress
        .saturating_sub(easy_spec.base_progress);
    near_done.durability = 40;
    near_done.cp = 400;

    let mut const_m = ResMlp::new_random_with_feature_dim(64, 16, 1, 0x1111);
    const_m.zero_fill();
    const_m.value_head.bias[0] = 0.0; // sigmoid(0) = 0.5
    const_m.value_head.bias[3] = (0.25f32 / 0.75f32).ln(); // sigmoid = 0.25 -> 20 steps
    let eval_c = MlpPolicyValue::new(const_m);
    let pcfg = PuctConfig::v5_with_sims(128);

    let res_lo = puct_search_v5(
        &near_done,
        &easy_spec,
        [0, 0, 0],
        UtilityWeights::pure_completion(),
        0.0,
        &eval_c,
        &pcfg,
        77,
    )
    .expect("dual-track PUCT must succeed at u=0.0");
    let res_hi = puct_search_v5(
        &near_done,
        &easy_spec,
        [0, 0, 0],
        UtilityWeights::pure_completion(),
        1.0,
        &eval_c,
        &pcfg,
        77,
    )
    .expect("dual-track PUCT must succeed at u=1.0");

    let q_bs_lo = res_lo
        .action_stats
        .iter()
        .find(|(a, _, _)| *a == ExpertAction::BasicSynthesis)
        .map(|&(_, _, q)| q)
        .expect("BasicSynthesis should be evaluated");
    let q_bs_hi = res_hi
        .action_stats
        .iter()
        .find(|(a, _, _)| *a == ExpertAction::BasicSynthesis)
        .map(|&(_, _, q)| q)
        .expect("BasicSynthesis should be evaluated");
    assert!(
        (q_bs_lo - (1.0 - lambda_from_u(0.0))).abs() < 1e-5,
        "BasicSynthesis 1-step terminal Q_score at u=0.0 must be exact 1.0 - 0.0005, got {q_bs_lo}"
    );
    assert!(
        (q_bs_hi - (1.0 - lambda_from_u(1.0))).abs() < 1e-5,
        "BasicSynthesis 1-step terminal Q_score at u=1.0 must be exact 1.0 - 0.015, got {q_bs_hi}"
    );
    assert!(
        (res_lo.root_nn_steps - 0.25 * EXPECTED_STEPS_SCALE).abs() < 1e-4,
        "root_nn_steps must equal head[3] * 80.0"
    );

    // 7. Auto mode monotonic schedule contract
    let mut prev = 0.0f32;
    for &p in &[0.0f32, 0.50, 0.919, 0.92, 0.95, 0.98, 0.99, 1.0] {
        let u_rl = compute_auto_speed_pref(p);
        assert!(u_rl >= prev - 1e-7, "Auto schedule must be monotonic");
        prev = u_rl;
    }
    assert!((compute_auto_speed_pref(0.90) - 0.38).abs() < 1e-6);
    assert!((compute_auto_speed_pref(0.98) - 0.65).abs() < 1e-6);
    assert!((compute_auto_speed_pref(1.0) - 0.92).abs() < 1e-6);

    // 8. Canonical craft-rl-v1 EXPV v5 binary contract & forward sanity (or deterministic 192h/3B fallback in CI)
    let canonical_v1 = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(std::path::Path::parent)
        .expect("workspace root")
        .join("artifacts/v1/craft-rl-v1.bin");
    let raw_v1 = if canonical_v1.is_file() {
        std::fs::read(&canonical_v1).expect("read canonical craft-rl-v1 weights")
    } else {
        ResMlp::new_random(192, 3, 2026_1225).to_bytes()
    };
    let meta_v1 = ResMlp::inspect_bytes(&raw_v1).expect("inspect canonical craft-rl-v1 metadata");
    let rl_v1 = ResMlp::from_bytes(&raw_v1).expect("load canonical craft-rl-v1 weights");
    assert_eq!(meta_v1.abi_version, 5);
    assert_eq!(meta_v1.feature_dim, 64);
    assert_eq!(meta_v1.num_actions, 35);
    assert_eq!(meta_v1.num_value_heads, 4);
    assert_eq!(meta_v1.hidden_dim, 192);
    assert_eq!(meta_v1.num_res_blocks, 3);
    assert_eq!(meta_v1.param_count, 245_415);
    assert_eq!(rl_v1.to_bytes(), raw_v1);

    for &u in &[0.0f32, 0.5, 0.78, 1.0] {
        let f_rl = encode_features_v5(
            &st,
            &spec,
            [10_000, 20_000, 31_500],
            UtilityWeights::multi_tier(0.25, 0.30, 0.45),
            u,
        );
        let (l_rl, v_rl) = rl_v1.forward_infer(&f_rl);
        assert!(l_rl[..rl_v1.num_actions].iter().all(|x| x.is_finite()));
        assert!(
            l_rl[rl_v1.num_actions..]
                .iter()
                .all(|x| x.is_infinite() && x.is_sign_negative())
        );
        assert!(v_rl.iter().all(|&x| (0.0..=1.0).contains(&x)));
    }
}

#[test]
fn test_widen_and_resize_net2wider_exact_and_expv5_roundtrip() {
    use icexiv_craft_rl::env::sample_next_state;
    use icexiv_craft_rl::features::{UtilityWeights, encode_features_v5};
    use icexiv_craft_rl::universal::waterway_1523_spec_with_splendorous;

    let base = ResMlp::new_random_with_feature_dim(64, 128, 3, 0x2026_0A01);
    assert_eq!(base.hidden_dim, 128);
    assert_eq!(base.blocks.len(), 3);

    let spec = waterway_1523_spec_with_splendorous(false, 664, 5514, false);
    let mut rng = FastRng::new(0x2026_0A99);
    let mut state = ExpertState::initial(&spec);
    let mut feat_bank = Vec::new();
    for step in 0..24 {
        let u = (step as f32) / 23.0;
        feat_bank.push(encode_features_v5(
            &state,
            &spec,
            [31_500, 31_500, 31_500],
            UtilityWeights::hard_threshold(),
            u,
        ));
        let legal = ExpertSim::legal_actions(&state, &spec);
        if legal.is_empty() || state.is_terminal(&spec) {
            break;
        }
        let act = legal[rng.gen_usize(legal.len())];
        if let Some(next) = sample_next_state(&state, &spec, act, &mut rng) {
            state = next;
        } else {
            break;
        }
    }

    // 1. Exact integer-multiple widening (128/3B -> 256/3B, noise=0.0): exact function preservation!
    let w256_3b = base.widen_and_resize(256, 3, 0.0, 42);
    assert_eq!(w256_3b.hidden_dim, 256);
    assert_eq!(w256_3b.blocks.len(), 3);
    let mut max_pol_diff_2x = 0.0f32;
    let mut max_val_diff_2x = 0.0f32;
    for f in &feat_bank {
        let (p0, v0) = base.forward_infer(f);
        let (p1, v1) = w256_3b.forward_infer(f);
        for i in 0..base.num_actions {
            max_pol_diff_2x = max_pol_diff_2x.max((p0[i] - p1[i]).abs());
        }
        for i in 0..4 {
            max_val_diff_2x = max_val_diff_2x.max((v0[i] - v1[i]).abs());
        }
    }
    assert!(
        max_pol_diff_2x < 1e-4 && max_val_diff_2x < 1e-5,
        "2x Net2WiderNet must be function-preserving: pol_diff={max_pol_diff_2x:.3e}, val_diff={max_val_diff_2x:.3e}"
    );

    // 2. Non-integer widening H=192/3B: bounded perturbation + EXPV v5 roundtrip + SIMD==scalar
    let w192_3b = base.widen_and_resize(192, 3, 0.0, 43);
    assert_eq!(w192_3b.hidden_dim, 192);
    assert_eq!(w192_3b.blocks.len(), 3);
    let bytes_192 = w192_3b.to_bytes();
    let meta_192 = ResMlp::inspect_bytes(&bytes_192).expect("inspect H=192/3B");
    assert_eq!(meta_192.abi_version, 5);
    assert_eq!(meta_192.hidden_dim, 192);
    assert_eq!(meta_192.num_res_blocks, 3);
    let re_192 = ResMlp::from_bytes(&bytes_192).expect("reload H=192/3B");
    assert_eq!(re_192.to_bytes(), bytes_192);

    let mut mean_val_diff_192 = 0.0f32;
    for f in &feat_bank {
        let (_p0, v0) = base.forward_infer(f);
        let (p1, v1) = re_192.forward_infer(f);
        let (p_ref, v_ref) = re_192.forward_infer_scalar_ref(f);
        for i in 0..re_192.num_actions {
            assert!((p1[i] - p_ref[i]).abs() < 2e-4);
        }
        assert!(
            p1[re_192.num_actions..]
                .iter()
                .all(|x| x.is_infinite() && x.is_sign_negative())
        );
        for i in 0..4 {
            assert!((v1[i] - v_ref[i]).abs() < 1e-5);
            mean_val_diff_192 += (v0[i] - v1[i]).abs();
        }
    }
    mean_val_diff_192 /= (feat_bank.len() * 4) as f32;
    assert!(
        mean_val_diff_192 < 0.08,
        "H=192/3B Net2WiderNet mean value perturbation should stay small, got {mean_val_diff_192:.4}"
    );

    // 3. Wide-shallow resize H=256/2B: EXPV v5 roundtrip + SIMD==scalar + finite outputs
    let w256_2b = base.widen_and_resize(256, 2, 2e-3, 44);
    assert_eq!(w256_2b.hidden_dim, 256);
    assert_eq!(w256_2b.blocks.len(), 2);
    let bytes_256 = w256_2b.to_bytes();
    let meta_256 = ResMlp::inspect_bytes(&bytes_256).expect("inspect H=256/2B");
    assert_eq!(meta_256.abi_version, 5);
    assert_eq!(meta_256.hidden_dim, 256);
    assert_eq!(meta_256.num_res_blocks, 2);
    let re_256 = ResMlp::from_bytes(&bytes_256).expect("reload H=256/2B");
    for f in &feat_bank {
        let (p1, v1) = re_256.forward_infer(f);
        let (p_ref, v_ref) = re_256.forward_infer_scalar_ref(f);
        for i in 0..re_256.num_actions {
            assert!(p1[i].is_finite() && (p1[i] - p_ref[i]).abs() < 2e-4);
        }
        assert!(
            p1[re_256.num_actions..]
                .iter()
                .all(|x| x.is_infinite() && x.is_sign_negative())
        );
        for i in 0..4 {
            assert!((0.0..=1.0).contains(&v1[i]) && (v1[i] - v_ref[i]).abs() < 1e-5);
        }
    }
}

#[test]
fn calibrated_orb_robust_hmm_and_puct_chance_branches_verified() {
    use icexiv_craft_rl::puct::expand_chance_branches;
    use icexiv_craft_rl::rng::FastRng;
    use icexiv_craft_rl::sim::{
        CalibratedOrbModel, OrbTransitionModel, STANDARD_CONDITIONS_FLAG, WATERWAY_CONDITIONS_FLAG,
    };
    use icexiv_craft_rl::universal::{
        BENCH_CORE_SUITE_SEED, build_frozen_universal_benchmark_suite, calibrate_suite_orb_model,
        waterway_1523_spec,
    };

    let cal = CalibratedOrbModel::cn_live_755();

    // 1. Flag=1523 RobustHmm probability normalization across all streaks k=0..=10 + fresh draw
    let cw1523 =
        ConditionWeights::calibrated_from_conditions_flag(WATERWAY_CONDITIONS_FLAG, 100, 776, &cal);
    assert!(matches!(
        cw1523.transition_model,
        OrbTransitionModel::RobustHmm { .. }
    ));
    assert!(cw1523.tracks_sturdy_streak());

    let marg_sum: f32 = cw1523.entries.iter().map(|(_, p)| *p).sum();
    assert!(
        (marg_sum - 1.0).abs() < 1e-5,
        "1523 stationary marginal must sum to 1.0, got {marg_sum}"
    );
    let fresh_sum: f32 = cw1523.fresh_distribution().iter().map(|(_, p)| *p).sum();
    assert!(
        (fresh_sum - 1.0).abs() < 1e-5,
        "1523 fresh draw must sum to 1.0, got {fresh_sum}"
    );
    for cond in [
        CraftCondition::Normal,
        CraftCondition::Good,
        CraftCondition::Centered,
        CraftCondition::Sturdy,
        CraftCondition::Pliant,
        CraftCondition::Malleable,
        CraftCondition::Primed,
    ] {
        for streak in 0u8..=10 {
            let dist = cw1523.next_distribution_with_streak(cond, streak);
            let s: f32 = dist.iter().map(|(_, p)| *p).sum();
            assert!(
                (s - 1.0).abs() < 1e-5,
                "1523 next_distribution({cond:?}, k={streak}) must sum to 1.0, got {s}"
            );
            assert!(dist.iter().all(|(_, p)| *p >= 0.0 && *p <= 1.0));
        }
    }

    // Verify streak oscillation: P(S|k=0) ~ 20.0%, P(S|k=1) ~ 57.0%, P(S|k=2) ~ 26.9%
    let p_s_given = |cond: CraftCondition, k: u8| -> f32 {
        cw1523
            .next_distribution_with_streak(cond, k)
            .iter()
            .find(|(c, _)| *c == CraftCondition::Sturdy)
            .map(|(_, p)| *p)
            .unwrap_or(0.0)
    };
    let p0 = p_s_given(CraftCondition::Normal, 0);
    let p1 = p_s_given(CraftCondition::Sturdy, 1);
    let p2 = p_s_given(CraftCondition::Sturdy, 2);
    let p3 = p_s_given(CraftCondition::Sturdy, 3);
    assert!((p0 - 0.1998).abs() < 0.005, "p0={p0}");
    assert!(p1 > 0.54 && p1 < 0.60, "p1={p1}");
    assert!(p2 > 0.24 && p2 < 0.30, "p2={p2}");
    assert!(
        p3 > p2,
        "even-odd HMM oscillation requires p3 > p2: p3={p3}, p2={p2}"
    );

    // 2. Exact analytical 3-step joint trajectory equivalence:
    // Observable belief-state filter vs Oracle hidden-state 2-turn Robust HMM (error < 1e-6!)
    let ps = cal.flag1523_p_sturdy_fresh;
    let pr = cal.flag1523_p_robust_fresh;
    let pns = 1.0 - ps - pr;
    for y1 in [0usize, 1] {
        for y2 in [0usize, 1] {
            for y3 in [0usize, 1] {
                // Oracle HMM exact joint prob starting from h0=0
                let mut oracle_prob = 0.0f64;
                for h1 in [0usize, 1] {
                    let p_step1 = match (y1, h1) {
                        (0, 0) => f64::from(pns),
                        (1, 0) => f64::from(ps),
                        (1, 1) => f64::from(pr),
                        _ => 0.0,
                    };
                    if p_step1 == 0.0 {
                        continue;
                    }
                    for h2 in [0usize, 1] {
                        let p_step2 = if h1 == 1 {
                            if y2 == 1 && h2 == 0 { 1.0 } else { 0.0 }
                        } else {
                            match (y2, h2) {
                                (0, 0) => f64::from(pns),
                                (1, 0) => f64::from(ps),
                                (1, 1) => f64::from(pr),
                                _ => 0.0,
                            }
                        };
                        if p_step2 == 0.0 {
                            continue;
                        }
                        let p_step3 = if h2 == 1 {
                            if y3 == 1 { 1.0 } else { 0.0 }
                        } else if y3 == 1 {
                            f64::from(ps + pr)
                        } else {
                            f64::from(pns)
                        };
                        oracle_prob += p_step1 * p_step2 * p_step3;
                    }
                }
                // Belief-state sequential predictive prob
                let mut belief_prob = 1.0f64;
                let mut cur_cond = CraftCondition::Normal;
                let mut cur_k = 0u8;
                for y in [y1, y2, y3] {
                    let ps_next = f64::from(p_s_given(cur_cond, cur_k));
                    if y == 1 {
                        belief_prob *= ps_next;
                        cur_cond = CraftCondition::Sturdy;
                        cur_k += 1;
                    } else {
                        belief_prob *= 1.0 - ps_next;
                        cur_cond = CraftCondition::Normal;
                        cur_k = 0;
                    }
                }
                assert!(
                    (oracle_prob - belief_prob).abs() < 1e-6,
                    "3-step joint mismatch for ({y1},{y2},{y3}): oracle={oracle_prob}, belief={belief_prob}"
                );
            }
        }
    }

    // 3. Monte Carlo 80,000-step check of Flag=1523 stationary marginal & streak-1/2 conditional
    let mut rng = FastRng::new(0xD152_3000_0001);
    let mut c = CraftCondition::Normal;
    let mut k = 0u8;
    let mut sturdy_cnt = 0usize;
    let mut pliant_cnt = 0usize;
    let mut k1_s = 0usize;
    let mut k1_tot = 0usize;
    let mut k2_s = 0usize;
    let mut k2_tot = 0usize;
    let n_mc = 80_000usize;
    for _ in 0..n_mc {
        let nxt = cw1523.sample_next_with_streak(c, k, rng.next_f32());
        if k == 1 {
            k1_tot += 1;
            if nxt == CraftCondition::Sturdy {
                k1_s += 1;
            }
        } else if k == 2 {
            k2_tot += 1;
            if nxt == CraftCondition::Sturdy {
                k2_s += 1;
            }
        }
        if nxt == CraftCondition::Sturdy {
            sturdy_cnt += 1;
            k = k.saturating_add(1).min(12);
        } else {
            if nxt == CraftCondition::Pliant {
                pliant_cnt += 1;
            }
            k = 0;
        }
        c = nxt;
    }
    let emp_s = sturdy_cnt as f32 / n_mc as f32;
    let emp_pl = pliant_cnt as f32 / n_mc as f32;
    let emp_k1 = k1_s as f32 / k1_tot as f32;
    let emp_k2 = k2_s as f32 / k2_tot as f32;
    assert!(
        (emp_s - cw1523.prob_of(CraftCondition::Sturdy)).abs() < 0.008,
        "emp_s={emp_s}"
    );
    assert!(
        (emp_pl - cw1523.prob_of(CraftCondition::Pliant)).abs() < 0.006,
        "emp_pl={emp_pl}"
    );
    assert!((emp_k1 - p1).abs() < 0.015, "emp_k1={emp_k1}, p1={p1}");
    assert!((emp_k2 - p2).abs() < 0.020, "emp_k2={emp_k2}, p2={p2}");

    // 4. Standard 4-ball Lv100 calibration: Good/Poor -> Normal (100%), Excellent -> Poor (100%)
    let cw_std =
        ConditionWeights::calibrated_from_conditions_flag(STANDARD_CONDITIONS_FLAG, 100, 770, &cal);
    assert!(matches!(
        cw_std.transition_model,
        OrbTransitionModel::StandardMarkov { .. }
    ));
    assert_eq!(
        cw_std.next_distribution(CraftCondition::Good),
        vec![(CraftCondition::Normal, 1.0)]
    );
    assert_eq!(
        cw_std.next_distribution(CraftCondition::Poor),
        vec![(CraftCondition::Normal, 1.0)]
    );
    assert_eq!(
        cw_std.next_distribution(CraftCondition::Excellent),
        vec![(CraftCondition::Poor, 1.0)]
    );
    let from_n = cw_std.next_distribution(CraftCondition::Normal);
    let from_n_sum: f32 = from_n.iter().map(|(_, p)| *p).sum();
    assert!((from_n_sum - 1.0).abs() < 1e-5);
    let p_good_n = from_n
        .iter()
        .find(|(c, _)| *c == CraftCondition::Good)
        .map(|(_, p)| *p)
        .unwrap();
    assert!(
        (p_good_n - 0.1204).abs() < 0.002,
        "Lv100 P(Good|Normal)={p_good_n}"
    );

    // 5. PUCT Chance-Node branch expansion uses calibrated conditional transition weights
    let mut cal_spec = waterway_1523_spec(true, 764, 5629);
    cal_spec.conditions = cw1523.clone();
    let mut st1 = ExpertState::initial(&cal_spec);
    st1.step = 5;
    st1.condition = CraftCondition::Sturdy;
    st1.sturdy_streak = 1;
    let br1 = expand_chance_branches(&st1, &cal_spec, ExpertAction::BasicTouch);
    let sum1: f32 = br1.iter().map(|b| b.prob).sum();
    assert!(
        (sum1 - 1.0).abs() < 1e-5,
        "PUCT branches must sum to 1.0, got {sum1}"
    );
    let br1_s = br1
        .iter()
        .find(|b| b.state.condition == CraftCondition::Sturdy)
        .expect("must include Sturdy branch");
    assert!(
        (br1_s.prob - p1).abs() < 1e-5,
        "streak=1 branch prob must equal p1"
    );
    assert_eq!(br1_s.state.sturdy_streak, 2);

    // Probabilistic action (RapidSynthesis = 50% on Sturdy) splits success/fail cleanly & sums to 1.0
    let br_rapid = expand_chance_branches(&st1, &cal_spec, ExpertAction::RapidSynthesis);
    let sum_rapid: f32 = br_rapid.iter().map(|b| b.prob).sum();
    assert!((sum_rapid - 1.0).abs() < 1e-5);
    let rapid_s_prob: f32 = br_rapid
        .iter()
        .filter(|b| b.state.condition == CraftCondition::Sturdy)
        .map(|b| b.prob)
        .sum();
    assert!((rapid_s_prob - p1).abs() < 1e-5);

    // CarefulObservation draws from h=0 fresh distribution & resets streak to 1 if Sturdy else 0
    let br_co = expand_chance_branches(&st1, &cal_spec, ExpertAction::CarefulObservation);
    let sum_co: f32 = br_co.iter().map(|b| b.prob).sum();
    assert!((sum_co - 1.0).abs() < 1e-5);
    let co_s = br_co
        .iter()
        .find(|b| b.state.condition == CraftCondition::Sturdy)
        .expect("CarefulObservation must include Sturdy");
    assert!(
        (co_s.prob - p0).abs() < 1e-5,
        "CarefulObservation must use fresh prob p0"
    );
    assert_eq!(co_s.state.sturdy_streak, 1);

    // 6. Anti-overfitting check: non-Robust EXD flags stay LegacyIid; Robust-only flag 1491 gives P(S|k=1)=1.0
    for &non_rob_flag in &[115u16, 499, 627, 995] {
        let orig = ConditionWeights::from_conditions_flag(non_rob_flag);
        let cal_f = ConditionWeights::calibrated_from_conditions_flag(non_rob_flag, 100, 774, &cal);
        assert_eq!(
            orig, cal_f,
            "non-Robust EXD flag {non_rob_flag} must not be overwritten"
        );
    }
    let cw1491 = ConditionWeights::calibrated_from_conditions_flag(1491, 100, 772, &cal);
    let p1_1491 = cw1491
        .next_distribution_with_streak(CraftCondition::Sturdy, 1)
        .iter()
        .find(|(c, _)| *c == CraftCondition::Sturdy)
        .map(|(_, p)| *p)
        .unwrap_or(0.0);
    assert!(
        (p1_1491 - 1.0).abs() < 1e-5,
        "Robust-only flag 1491 (no bit 5 Sturdy) must guarantee 100% Sturdy on streak=1, got {p1_1491}"
    );

    // 7. Frozen 500-ep suite remains 100% LegacyIid, while calibrated clone upgrades T1/T2/Robust only
    let frozen = build_frozen_universal_benchmark_suite(BENCH_CORE_SUITE_SEED);
    assert!(frozen.iter().all(|t| matches!(
        t.spec.conditions.transition_model,
        OrbTransitionModel::LegacyIid
    )));
    let cal_suite = calibrate_suite_orb_model(&frozen, &cal);
    let n_std_mk = cal_suite
        .iter()
        .filter(|t| {
            matches!(
                t.spec.conditions.transition_model,
                OrbTransitionModel::StandardMarkov { .. }
            )
        })
        .count();
    let n_rob_hmm = cal_suite
        .iter()
        .filter(|t| {
            matches!(
                t.spec.conditions.transition_model,
                OrbTransitionModel::RobustHmm { .. }
            )
        })
        .count();
    assert!(
        n_std_mk >= 80,
        "expected >=80 StandardMarkov tasks in calibrated 500-ep, got {n_std_mk}"
    );
    assert!(
        n_rob_hmm >= 200,
        "expected >=200 RobustHmm tasks in calibrated 500-ep, got {n_rob_hmm}"
    );
}

#[test]
fn test_bench_solvers_all_six_paradigms_smoke() {
    use icexiv_craft_rl::bench_solvers::{
        CraftimizerMctsSolver, HeuristicExpertSolver, PureRlSolver,
        RaphaelDeterministicMacroSolver, RlPuctSolver, RlShDetSolver, Solver,
        build_bench_solvers_suite,
    };
    use icexiv_craft_rl::metrics::StepCostMode;

    let v1_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(std::path::Path::parent)
        .expect("workspace root")
        .join("artifacts/v1/craft-rl-v1.bin");
    let model = if v1_path.is_file() {
        ResMlp::load_from_file(&v1_path).expect("load craft-rl-v1")
    } else {
        ResMlp::new_random(192, 3, 2026_1225)
    };

    let suite = build_bench_solvers_suite(true, true);
    let t1_task = suite
        .iter()
        .find(|t| !t.spec.is_expert && t.track.major_track() == 1)
        .expect("t1 task");
    let t2_task = suite
        .iter()
        .find(|t| t.spec.is_expert && t.track.major_track() == 2)
        .expect("t2 task");

    let solvers: Vec<Box<dyn Solver>> = vec![
        Box::new(PureRlSolver::new(
            "Pure RL",
            model.clone(),
            StepCostMode::Auto,
        )),
        Box::new(RlShDetSolver::new(
            "RL+SH-Det",
            model.clone(),
            StepCostMode::Auto,
            2,
            8,
        )),
        Box::new(RlPuctSolver::new("RL+PUCT", model, StepCostMode::Auto, 2)),
        Box::new(CraftimizerMctsSolver::new(2)),
        Box::new(HeuristicExpertSolver::new(2)),
        Box::new(RaphaelDeterministicMacroSolver::new(256)),
    ];

    for s in &solvers {
        assert!(s.supports_task(t1_task));
        let plan = s.prepare_episode(t1_task, 42).map(|(p, _, _)| p);
        let st1 = ExpertState::initial(&t1_task.spec);
        let dec1 = s
            .choose_action(&st1, t1_task, 0, plan.as_deref(), 42)
            .expect("t1 decision");
        assert!(ExpertSim::is_legal(&st1, &t1_task.spec, dec1.action));

        if s.name().contains("Raphaël") {
            assert!(!s.supports_task(t2_task));
        } else {
            assert!(s.supports_task(t2_task));
            let st2 = ExpertState::initial(&t2_task.spec);
            let dec2 = s
                .choose_action(&st2, t2_task, 0, None, 43)
                .expect("t2 decision");
            assert!(ExpertSim::is_legal(&st2, &t2_task.spec, dec2.action));
        }
    }
}
