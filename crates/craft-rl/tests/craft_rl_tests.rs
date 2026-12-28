use std::sync::Arc;

use craft_rl::{
    BackboneId, BlockParams, CraftStateExtView, ExpertOnlineSolver, ExpertSolverConfig,
    ExpertSolverEngine, GumbelInteriorSelection, HeadKind, HeadSpec, HeadSpecEntry, HeadTransform,
    HeuristicEvaluator, ICXV_ABI_VERSION_V1, ICXV_DEFAULT_FEATURE_MASK_HI,
    ICXV_DEFAULT_FEATURE_MASK_LO, ICXV_FEATURE_DIM_V1, ICXV_FLAG_HAS_HEAD_ACT, ICXV_HEADER_SIZE,
    IcxvCheckpoint, IcxvHeader, IcxvWeights, LayerNormParams, LinearParams,
    MlpPolicyValueEvaluator, RL_NUM_ACTIONS, ShDetConfig, WeightDtype, canonical_action_table_v1,
    canonical_feature_schema_v1, compute_completed_q_and_policy,
    compute_sequential_halving_schedule, detect_deterministic_kill_zone,
    encode_icxv_features_v1_from_spec, legal_action_mask, min_sims_for_sequential_halving,
    model_version_from_release_tag, release_tag_from_model_version, validate_model_release_tag,
};
use craft_sim::{
    ConditionWeights, CraftCondition, CrafterProfile, ExpertAction, ExpertRecipeSpec, ExpertSim,
    ExpertState, UtilityWeights, damaged_waterway_component_preset, handle_material_preset,
};

fn make_zero_icxv_evaluator(hidden: usize, num_blocks: usize) -> Arc<MlpPolicyValueEvaluator> {
    let f_dim = ICXV_FEATURE_DIM_V1;
    let num_actions = RL_NUM_ACTIONS;
    let head_spec = HeadSpec {
        entries: vec![
            HeadSpecEntry {
                head_kind: HeadKind::URaw,
                offset: 0,
                dim: 1,
                transform: HeadTransform::Sigmoid,
                flags: 1,
                range_min: 0.0,
                range_max: 1.0,
            },
            HeadSpecEntry {
                head_kind: HeadKind::ESteps,
                offset: 1,
                dim: 1,
                transform: HeadTransform::Sigmoid,
                flags: 1,
                range_min: 0.0,
                range_max: 80.0,
            },
            HeadSpecEntry {
                head_kind: HeadKind::PComp,
                offset: 2,
                dim: 1,
                transform: HeadTransform::Sigmoid,
                flags: 1,
                range_min: 0.0,
                range_max: 1.0,
            },
            HeadSpecEntry {
                head_kind: HeadKind::PFull,
                offset: 3,
                dim: 1,
                transform: HeadTransform::Sigmoid,
                flags: 1,
                range_min: 0.0,
                range_max: 1.0,
            },
            HeadSpecEntry {
                head_kind: HeadKind::EQualityRatio,
                offset: 4,
                dim: 1,
                transform: HeadTransform::Sigmoid,
                flags: 1,
                range_min: 0.0,
                range_max: 1.0,
            },
            HeadSpecEntry {
                head_kind: HeadKind::PTier1,
                offset: 5,
                dim: 1,
                transform: HeadTransform::Sigmoid,
                flags: 1,
                range_min: 0.0,
                range_max: 1.0,
            },
            HeadSpecEntry {
                head_kind: HeadKind::PTier2,
                offset: 6,
                dim: 1,
                transform: HeadTransform::Sigmoid,
                flags: 1,
                range_min: 0.0,
                range_max: 1.0,
            },
            HeadSpecEntry {
                head_kind: HeadKind::PTier3,
                offset: 7,
                dim: 1,
                transform: HeadTransform::Sigmoid,
                flags: 1,
                range_min: 0.0,
                range_max: 1.0,
            },
        ],
    };
    let ckpt = IcxvCheckpoint {
        header: IcxvHeader {
            abi_version: ICXV_ABI_VERSION_V1,
            header_size: ICXV_HEADER_SIZE as u16,
            tlv_count: 3,
            flags: ICXV_FLAG_HAS_HEAD_ACT,
            weight_dtype: WeightDtype::Fp16,
            backbone_id: BackboneId::PreLnSilu,
            reserved0: 0,
            feature_dim: f_dim as u16,
            hidden_dim: hidden as u16,
            ff_dim: hidden as u16,
            num_blocks: num_blocks as u16,
            num_actions: num_actions as u16,
            num_value_logits: 8,
            reserved1: 0,
            feature_mask_lo: ICXV_DEFAULT_FEATURE_MASK_LO,
            feature_mask_hi: ICXV_DEFAULT_FEATURE_MASK_HI,
            tensor_offset: 0,
            tensor_bytes: 0,
        },
        action_table: canonical_action_table_v1(),
        feature_schema: canonical_feature_schema_v1(),
        head_spec,
        film_spec: None,
        metadata_json: None,
        weights: IcxvWeights {
            stem: LinearParams::zeros(hidden, f_dim),
            film: None,
            blocks: (0..num_blocks)
                .map(|_| BlockParams::PreLnSilu {
                    ln: LayerNormParams::identity(hidden),
                    fc1: LinearParams::zeros(hidden, hidden),
                    fc2: LinearParams::zeros(hidden, hidden),
                })
                .collect(),
            head_ln: LayerNormParams::identity(hidden),
            policy: LinearParams::zeros(num_actions, hidden),
            value: LinearParams::zeros(8, hidden),
        },
        fnv1a_64: 0,
        sha256: [0u8; 32],
    };
    let bytes = ckpt.to_bytes().expect("serialize synthetic ICXV");
    Arc::new(MlpPolicyValueEvaluator::from_bytes(&bytes).expect("load synthetic ICXV"))
}

fn owner_wvr_profile() -> CrafterProfile {
    CrafterProfile {
        level: 100,
        craftsmanship: 5634,
        control: 5629,
        cp: 764,
        manipulation: true,
        heart_and_soul: true,
        quick_innovation: true,
        food: None,
        potion: None,
        splendorous_good_bonus: false,
    }
}

#[test]
fn deterministic_kill_zone_detects_guaranteed_finish() {
    let profile = owner_wvr_profile();
    let spec = damaged_waterway_component_preset(&profile);

    let mut state = ExpertState::initial(&spec);
    state.step = 20;
    state.durability = 30;
    state.progress = 10800;
    state.quality = 27500;
    state.cp = 160;
    state.buffs.inner_quiet = 10;
    state.buffs.innovation = 3;
    state.buffs.great_strides = 2;

    let (act, steps) =
        detect_deterministic_kill_zone(&state, &spec).expect("must detect kill zone");
    assert!(ExpertSim::is_legal(&state, &spec, act));
    assert!(steps <= 4);

    let solver = ExpertOnlineSolver::new(
        Arc::new(HeuristicEvaluator),
        ExpertSolverConfig {
            budget_ms: 80,
            num_threads: 2,
            ..Default::default()
        },
    );
    let out = solver.solve(&state, &spec);
    assert!(out.in_deterministic_kill_zone);
    assert_eq!(out.recommendations[0].action, act);
    assert_eq!(out.recommendations[0].strategy_tag, "斩杀收尾");
    assert_eq!(out.recommendations[0].expected_quality, spec.max_quality);
}

#[test]
fn daring_touch_mutual_exclusion_and_low_durability_guardrails() {
    let profile = owner_wvr_profile();
    let spec = damaged_waterway_component_preset(&profile);

    let mut s = ExpertState::initial(&spec);
    s.step = 18;
    s.durability = 40;
    s.progress = 10900;
    s.quality = 12000;
    s.cp = 220;
    s.buffs.inner_quiet = 8;
    s.buffs.innovation = 3;
    assert!(ExpertSim::is_legal(&s, &spec, ExpertAction::HastyTouch));
    assert!(!ExpertSim::is_legal(&s, &spec, ExpertAction::DaringTouch));

    let exp_state = ExpertSim::apply_step(
        &s,
        &spec,
        ExpertAction::HastyTouch,
        true,
        CraftCondition::Centered,
    )
    .expect("HastyTouch")
    .next_state;
    assert!(exp_state.buffs.expedience);
    assert!(!ExpertSim::is_legal(
        &exp_state,
        &spec,
        ExpertAction::HastyTouch
    ));
    assert!(ExpertSim::is_legal(
        &exp_state,
        &spec,
        ExpertAction::DaringTouch
    ));

    let solver = ExpertOnlineSolver::new(
        Arc::new(HeuristicEvaluator),
        ExpertSolverConfig {
            budget_ms: 100,
            num_threads: 2,
            ..Default::default()
        },
    );
    let out = solver.solve(&exp_state, &spec);
    assert!(
        out.recommendations
            .iter()
            .all(|r| r.action != ExpertAction::HastyTouch)
    );
    assert_eq!(out.recommendations[0].action, ExpertAction::DaringTouch);

    // dur=5, cp=2 with expedience must finish safely with BasicSynthesis
    let mut h_spec = handle_material_preset(&profile);
    h_spec.base_progress = 300;
    h_spec.base_quality = 538;
    h_spec.target_quality = Some(14200);
    let mut end_st = ExpertState::initial(&h_spec);
    end_st.step = 28;
    end_st.durability = 5;
    end_st.progress = 5400;
    end_st.quality = 13920;
    end_st.cp = 2;
    end_st.buffs.inner_quiet = 5;
    end_st.buffs.innovation = 2;
    end_st.buffs.expedience = true;
    end_st.buffs.trained_perfection_available = false;
    end_st.buffs.heart_and_soul_available = false;
    end_st.buffs.quick_innovation_available = false;
    end_st.buffs.careful_observation_charges = 0;

    let out_end = solver.solve(&end_st, &h_spec);
    assert_eq!(
        out_end.recommendations[0].action,
        ExpertAction::BasicSynthesis
    );
    assert!(out_end.recommendations[0].completion_prob >= 0.99);
}

#[test]
fn icxv_v1_sh_det_conservation_and_specialist_blocking() {
    assert_eq!(
        ExpertSolverEngine::default_for_weights(true),
        ExpertSolverEngine::RlPuct
    );
    assert_eq!(
        ExpertSolverEngine::default_for_weights(false),
        ExpertSolverEngine::HeuristicMcts
    );

    for num_legal in [1usize, 4, 12, 38] {
        for total_sims in [1u32, 8, 32, 64] {
            let sched = compute_sequential_halving_schedule(num_legal, 16, total_sims);
            let sum: u32 = sched.iter().map(|&(_, s)| s).sum();
            assert_eq!(sum, total_sims);
            if sched[0].0 >= 2 {
                assert!(min_sims_for_sequential_halving(sched[0].0) <= total_sims);
            }
        }
    }

    let priors = [0.5f32, 0.3, 0.2];
    let log_probs = priors.map(f32::ln);
    let visits = [10u32, 4, 0];
    let q_vals = [0.70f32, 0.85, 0.0];
    let mut cq = [0.0f32; 3];
    let mut sig = [0.0f32; 3];
    let mut pi_imp = [0.0f32; 3];
    let v_mix = compute_completed_q_and_policy(
        &log_probs,
        &priors,
        &visits,
        &q_vals,
        0.65,
        50.0,
        0.10,
        false,
        &mut cq,
        &mut sig,
        &mut pi_imp,
    );
    assert!(v_mix.is_finite());
    assert!((pi_imp.iter().sum::<f32>() - 1.0).abs() < 1e-5);
    let e_before: f32 = priors.iter().zip(cq.iter()).map(|(p, q)| p * q).sum();
    let e_after: f32 = pi_imp.iter().zip(cq.iter()).map(|(p, q)| p * q).sum();
    assert!(e_after + 1e-5 >= e_before);

    let default_prof = CrafterProfile::default();
    let spec = damaged_waterway_component_preset(&default_prof);
    let init = ExpertState::initial(&spec);

    let net = make_zero_icxv_evaluator(16, 1);
    let sh_solver = ExpertOnlineSolver::rl_sh_det(
        net,
        ExpertSolverConfig {
            budget_ms: 40,
            num_threads: 1,
            top_k: 3,
            ..Default::default()
        },
    )
    .with_sh_det_config(ShDetConfig {
        max_considered_actions: 8,
        c_visit: 50.0,
        c_scale: 0.10,
        rescale_q: false,
        interior_selection: GumbelInteriorSelection::CompletedQVisitMatch,
        max_sims: Some(32),
    });
    let out = sh_solver.solve(&init, &spec);
    assert_eq!(out.engine_used, ExpertSolverEngine::RlShDet);
    assert_eq!(out.simulations, 32);
    for rec in &out.recommendations {
        assert!(!matches!(
            rec.action,
            ExpertAction::QuickInnovation
                | ExpertAction::HeartAndSoul
                | ExpertAction::CarefulObservation
        ));
    }

    assert!(validate_model_release_tag("model-v1").is_ok());
    assert_eq!(
        model_version_from_release_tag("model-v1-1230").unwrap(),
        "v1-1230"
    );
    assert_eq!(
        release_tag_from_model_version("v1.1").unwrap(),
        "model-v1.1"
    );
}

#[test]
fn set_seed_with_reset_search_cache_replays_deterministically() {
    let default_prof = CrafterProfile::default();
    let spec = damaged_waterway_component_preset(&default_prof);
    let mut state = ExpertState::initial(&spec);
    state.step = 3;
    state.durability = 50;
    state.cp = 580;

    let net = make_zero_icxv_evaluator(16, 1);
    let mut solver = ExpertOnlineSolver::rl_sh_det(
        net,
        ExpertSolverConfig {
            budget_ms: 40,
            num_threads: 1,
            top_k: 5,
            seed: 1001,
            enable_tree_reuse: true,
            ..Default::default()
        },
    )
    .with_sh_det_config(ShDetConfig {
        max_considered_actions: 8,
        c_visit: 50.0,
        c_scale: 0.10,
        rescale_q: false,
        interior_selection: GumbelInteriorSelection::DualPuct,
        max_sims: Some(48),
    });

    let out_a1 = solver.solve(&state, &spec);

    solver.reset_search_cache();
    solver.set_seed(2002);
    assert_eq!(solver.config().seed, 2002);
    let _out_b = solver.solve(&state, &spec);

    solver.reset_search_cache();
    solver.set_seed(1001);
    assert_eq!(solver.config().seed, 1001);
    let out_a2 = solver.solve(&state, &spec);

    assert_eq!(out_a1.simulations, 48);
    assert_eq!(out_a1.simulations, out_a2.simulations);
    assert_eq!(out_a1.recommendations.len(), out_a2.recommendations.len());
    for (r1, r2) in out_a1
        .recommendations
        .iter()
        .zip(out_a2.recommendations.iter())
    {
        assert_eq!(r1.action, r2.action);
        assert_eq!(r1.visits, r2.visits);
        assert_eq!(r1.expected_quality, r2.expected_quality);
        assert_eq!(r1.max_quality_prob.to_bits(), r2.max_quality_prob.to_bits());
        assert_eq!(r1.completion_prob.to_bits(), r2.completion_prob.to_bits());
        assert_eq!(
            r1.policy_prior.map(f32::to_bits),
            r2.policy_prior.map(f32::to_bits)
        );
    }
}

#[test]
fn icxv_v1_38_action_model_evaluates_all_three_extended_actions() {
    assert_eq!(RL_NUM_ACTIONS, 38);

    let prof = CrafterProfile {
        level: 100,
        craftsmanship: 5600,
        control: 5500,
        cp: 700,
        manipulation: true,
        heart_and_soul: true,
        quick_innovation: true,
        food: None,
        potion: None,
        splendorous_good_bonus: false,
    };
    let mut spec = handle_material_preset(&prof);
    spec.is_expert = false;
    spec.recipe_job_level = 80;
    spec.material_miracle_charges = 2;
    let init = ExpertState::initial(&spec);

    assert!(ExpertSim::is_legal(
        &init,
        &spec,
        ExpertAction::FinalAppraisal
    ));
    assert!(ExpertSim::is_legal(&init, &spec, ExpertAction::TrainedEye));
    assert!(ExpertSim::is_legal(
        &init,
        &spec,
        ExpertAction::MaterialMiracle
    ));

    let evaluator = make_zero_icxv_evaluator(32, 1);
    let feat = encode_icxv_features_v1_from_spec(CraftStateExtView::from_state(&init), &spec, 0.5);
    let mask = legal_action_mask(&init, &spec);
    assert!(mask[35] && mask[36] && mask[37]);
    let (probs, vp) = evaluator.evaluate_raw_full(&feat, &mask);
    assert!(probs[35] > 0.0 && probs[36] > 0.0 && probs[37] > 0.0);
    assert!((probs.iter().sum::<f32>() - 1.0).abs() < 1e-5);
    assert!(vp.value.is_finite());

    let puct_solver = ExpertOnlineSolver::rl_puct(
        evaluator.clone(),
        ExpertSolverConfig {
            budget_ms: 20,
            num_threads: 1,
            top_k: 5,
            seed: 42,
            ..Default::default()
        },
    );
    let out_puct = puct_solver.solve(&init, &spec);
    assert!(!out_puct.recommendations.is_empty());

    let pure_solver = ExpertOnlineSolver::pure_rl(
        evaluator,
        ExpertSolverConfig {
            budget_ms: 20,
            num_threads: 1,
            top_k: 38,
            seed: 42,
            ..Default::default()
        },
    );
    let out_pure = pure_solver.solve(&init, &spec);
    assert_eq!(out_pure.engine_used, ExpertSolverEngine::PureRl);
    assert!(
        out_pure
            .recommendations
            .iter()
            .any(|r| r.action == ExpertAction::TrainedEye)
    );
    assert!(
        out_pure
            .recommendations
            .iter()
            .any(|r| r.action == ExpertAction::MaterialMiracle)
    );
}

#[test]
fn final_appraisal_active_prevents_false_one_step_finish_and_premature_completion() {
    let prof = CrafterProfile {
        level: 100,
        craftsmanship: 5600,
        control: 5500,
        cp: 700,
        manipulation: true,
        heart_and_soul: false,
        quick_innovation: false,
        food: None,
        potion: None,
        splendorous_good_bonus: false,
    };
    let mut spec = handle_material_preset(&prof);
    spec.max_progress = 1000;
    spec.max_quality = 10000;
    spec.target_quality = Some(10000);
    spec.quality_tiers = [10000, 10000, 10000];
    spec.base_progress = 600;
    spec.max_durability = 60;

    let mut st = ExpertState::initial(&spec);
    st.step = 5;
    st.progress = 500;
    st.quality = 0;
    st.durability = 40;
    st.cp = 400;
    st.condition = CraftCondition::Normal;
    st.buffs.final_appraisal = 3;

    let net = make_zero_icxv_evaluator(16, 1);
    let pure_solver = ExpertOnlineSolver::pure_rl(
        net,
        ExpertSolverConfig {
            budget_ms: 20,
            num_threads: 1,
            top_k: 38,
            seed: 7,
            ..Default::default()
        },
    );
    let out_pure = pure_solver.solve(&st, &spec);
    let bs_rec = out_pure
        .recommendations
        .iter()
        .find(|r| r.action == ExpertAction::BasicSynthesis)
        .expect("BasicSynthesis must be evaluated in PureRl");
    assert!(
        bs_rec.completion_prob < 0.999,
        "BasicSynthesis under FinalAppraisal must NOT report 1.0 one-step completion_prob, got {}",
        bs_rec.completion_prob
    );
    assert!(
        !bs_rec.strategy_tag.contains("提前完工") && !bs_rec.strategy_tag.contains("满品收尾"),
        "BasicSynthesis under FinalAppraisal must NOT be tagged as finishing, got {}",
        bs_rec.strategy_tag
    );

    let heur_solver = ExpertOnlineSolver::heuristic(ExpertSolverConfig {
        budget_ms: 25,
        num_threads: 1,
        top_k: 5,
        seed: 7,
        ..Default::default()
    });
    let out_heur = heur_solver.solve(&st, &spec);
    assert!(!out_heur.recommendations.is_empty());
    assert!(!out_heur.in_deterministic_kill_zone);
    let step_out = ExpertSim::apply_step(
        &st,
        &spec,
        ExpertAction::BasicSynthesis,
        true,
        CraftCondition::Normal,
    )
    .expect("BasicSynthesis legal");
    assert_eq!(step_out.next_state.progress, 999);
    assert!(!step_out.next_state.is_completed(&spec));
}

fn make_lv100_on_lv80_non_expert_spec(
    cp: u16,
    max_progress: u32,
    max_quality: u32,
    max_durability: u16,
    base_progress: u32,
    base_quality: u32,
) -> ExpertRecipeSpec {
    let prof = CrafterProfile {
        level: 100,
        craftsmanship: 5600,
        control: 5500,
        cp,
        manipulation: true,
        heart_and_soul: false,
        quick_innovation: false,
        food: None,
        potion: None,
        splendorous_good_bonus: false,
    };
    let mut spec = handle_material_preset(&prof);
    spec.is_expert = false;
    spec.job_level = 100;
    spec.recipe_job_level = 80;
    spec.max_progress = max_progress;
    spec.max_quality = max_quality;
    spec.target_quality = Some(max_quality);
    spec.quality_tiers = [max_quality, max_quality, max_quality];
    spec.utility_weights = UtilityWeights::hq_with_full_bonus(0.25);
    spec.max_durability = max_durability;
    spec.max_cp = cp;
    spec.base_progress = base_progress;
    spec.base_quality = base_quality;
    spec.conditions = ConditionWeights::standard_recipe();
    spec.material_miracle_charges = 0;
    spec
}

#[test]
fn trained_eye_kill_zone_selected_at_step_one_for_lv100_on_lv80_recipe() {
    let net = make_zero_icxv_evaluator(16, 1);

    // Case A: 2-step optimal (TrainedEye + Groundwork: 600 * 360% = 2160 >= 2000; DelicateSynthesis gives 900 prog / 500 qual)
    let spec_2step = make_lv100_on_lv80_non_expert_spec(650, 2000, 7000, 80, 600, 500);
    let init_2step = ExpertState::initial(&spec_2step);
    assert!(ExpertSim::is_legal(
        &init_2step,
        &spec_2step,
        ExpertAction::TrainedEye
    ));
    assert_eq!(
        detect_deterministic_kill_zone(&init_2step, &spec_2step),
        Some((ExpertAction::TrainedEye, 2))
    );

    let cfg = ExpertSolverConfig {
        budget_ms: 40,
        num_threads: 1,
        top_k: 5,
        seed: 101,
        ..Default::default()
    };
    let sh_det = ExpertOnlineSolver::rl_sh_det(net.clone(), cfg.clone());
    let puct = ExpertOnlineSolver::rl_puct(net.clone(), cfg.clone());
    let heur = ExpertOnlineSolver::heuristic(cfg.clone());

    for solver in [&sh_det, &puct, &heur] {
        let out = solver.solve(&init_2step, &spec_2step);
        assert!(out.in_deterministic_kill_zone);
        assert_eq!(out.recommendations[0].action, ExpertAction::TrainedEye);
        assert_eq!(out.recommendations[0].strategy_tag, "斩杀收尾");
        assert_eq!(out.recommendations[0].expected_remaining_steps, Some(2.0));
        if out.engine_used != ExpertSolverEngine::HeuristicMcts {
            assert_eq!(out.expected_remaining_steps, Some(2.0));
        }
    }

    // Case B: 3-step optimal (TrainedEye + Groundwork + Groundwork: 2 * 2160 = 4320 >= 3500)
    let spec_3step = make_lv100_on_lv80_non_expert_spec(650, 3500, 7000, 80, 600, 500);
    let init_3step = ExpertState::initial(&spec_3step);
    assert_eq!(
        detect_deterministic_kill_zone(&init_3step, &spec_3step),
        Some((ExpertAction::TrainedEye, 3))
    );
    for solver in [&sh_det, &puct, &heur] {
        let out = solver.solve(&init_3step, &spec_3step);
        assert!(out.in_deterministic_kill_zone);
        assert_eq!(out.recommendations[0].action, ExpertAction::TrainedEye);
        assert_eq!(out.recommendations[0].expected_remaining_steps, Some(3.0));
    }

    // Case C: MultiTier collectible target quality still hits TrainedEye fast path
    let mut spec_collectible = make_lv100_on_lv80_non_expert_spec(650, 2000, 7000, 80, 600, 500);
    spec_collectible.quality_tiers = [3500, 5000, 7000];
    spec_collectible.utility_weights = UtilityWeights::multi_tier(0.25, 0.30, 0.45);
    let init_collectible = ExpertState::initial(&spec_collectible);
    for solver in [&sh_det, &puct] {
        let out = solver.solve(&init_collectible, &spec_collectible);
        assert!(out.in_deterministic_kill_zone);
        assert_eq!(out.recommendations[0].action, ExpertAction::TrainedEye);
        assert_eq!(out.expected_remaining_steps, Some(2.0));
    }
}

#[test]
fn trained_eye_kill_zone_prefers_strictly_shorter_one_step_delicate_synthesis() {
    // Low-level recipe where TrainedEye is legal (2 steps) but 1-step DelicateSynthesis
    // immediately satisfies both progress (500 * 150% = 750 >= 300) and quality (500 * 100% = 500 >= 400).
    let mut spec = make_lv100_on_lv80_non_expert_spec(600, 300, 400, 40, 500, 500);
    spec.recipe_job_level = 10;
    let init = ExpertState::initial(&spec);

    assert!(ExpertSim::is_legal(&init, &spec, ExpertAction::TrainedEye));
    assert_eq!(
        detect_deterministic_kill_zone(&init, &spec),
        Some((ExpertAction::DelicateSynthesis, 1))
    );

    let net = make_zero_icxv_evaluator(16, 1);
    let cfg = ExpertSolverConfig {
        budget_ms: 40,
        num_threads: 1,
        top_k: 5,
        seed: 202,
        ..Default::default()
    };
    let sh_det = ExpertOnlineSolver::rl_sh_det(net.clone(), cfg.clone());
    let puct = ExpertOnlineSolver::rl_puct(net, cfg.clone());
    let heur = ExpertOnlineSolver::heuristic(cfg);

    for solver in [&sh_det, &puct, &heur] {
        let out = solver.solve(&init, &spec);
        assert!(out.in_deterministic_kill_zone);
        assert_eq!(
            out.recommendations[0].action,
            ExpertAction::DelicateSynthesis
        );
        assert_eq!(out.recommendations[0].expected_remaining_steps, Some(1.0));
    }
}

#[test]
fn trained_eye_kill_zone_falls_back_safely_when_remaining_cp_cannot_finish() {
    // CP = 255 allows TrainedEye (250 CP), leaving only 5 CP and 30 durability.
    // With 5 CP + TrainedPerfection + 30 dur, max deterministic progress is 4 * BasicSynthesis (4 * 600 = 2400 < 2600),
    // so post-TrainedEye cannot deterministically finish!
    let spec_fallback_kz = make_lv100_on_lv80_non_expert_spec(255, 2600, 2000, 30, 500, 800);
    let init_kz = ExpertState::initial(&spec_fallback_kz);
    assert!(ExpertSim::is_legal(
        &init_kz,
        &spec_fallback_kz,
        ExpertAction::TrainedEye
    ));

    let after_te = ExpertSim::apply_step(
        &init_kz,
        &spec_fallback_kz,
        ExpertAction::TrainedEye,
        true,
        CraftCondition::Normal,
    )
    .expect("TrainedEye is legal")
    .next_state;
    assert_eq!(after_te.cp, 5);
    assert!(
        detect_deterministic_kill_zone(&after_te, &spec_fallback_kz).is_none(),
        "post-TrainedEye state with only 5 CP must not have a deterministic finish"
    );

    // Without TrainedEye, beam search still finds a safe deterministic kill zone (e.g. Innovation + PrepTouch + TP + Veneration + Groundwork)
    let (kz_act, _kz_steps) = detect_deterministic_kill_zone(&init_kz, &spec_fallback_kz)
        .expect("must fall back to beam search kill zone when TrainedEye leaves insufficient CP");
    assert_ne!(kz_act, ExpertAction::TrainedEye);

    let net = make_zero_icxv_evaluator(16, 1);
    let cfg = ExpertSolverConfig {
        budget_ms: 40,
        num_threads: 1,
        top_k: 5,
        seed: 303,
        ..Default::default()
    };
    let sh_det = ExpertOnlineSolver::rl_sh_det(net.clone(), cfg.clone());
    let puct = ExpertOnlineSolver::rl_puct(net.clone(), cfg.clone());
    let heur = ExpertOnlineSolver::heuristic(cfg.clone());

    for solver in [&sh_det, &puct, &heur] {
        let out = solver.solve(&init_kz, &spec_fallback_kz);
        assert!(out.in_deterministic_kill_zone);
        assert_ne!(out.recommendations[0].action, ExpertAction::TrainedEye);
        let step_out = ExpertSim::apply_step(
            &init_kz,
            &spec_fallback_kz,
            out.recommendations[0].action,
            true,
            CraftCondition::Normal,
        )
        .expect("recommended action must be legal");
        assert!(!step_out.next_state.is_broken(&spec_fallback_kz));
    }

    // Harder quality target where neither TrainedEye nor beam search can deterministically kill:
    // kill-zone must cleanly return None and solvers still produce a legal non-breaking action.
    let spec_no_kz = make_lv100_on_lv80_non_expert_spec(255, 2600, 12000, 30, 500, 500);
    let init_no_kz = ExpertState::initial(&spec_no_kz);
    assert!(ExpertSim::is_legal(
        &init_no_kz,
        &spec_no_kz,
        ExpertAction::TrainedEye
    ));
    assert!(detect_deterministic_kill_zone(&init_no_kz, &spec_no_kz).is_none());

    for solver in [&sh_det, &puct, &heur] {
        let out = solver.solve(&init_no_kz, &spec_no_kz);
        assert!(!out.in_deterministic_kill_zone);
        assert!(!out.recommendations.is_empty());
        let first = out.recommendations[0].action;
        assert!(ExpertSim::is_legal(&init_no_kz, &spec_no_kz, first));
        let step_out = ExpertSim::apply_step(
            &init_no_kz,
            &spec_no_kz,
            first,
            true,
            CraftCondition::Normal,
        )
        .expect("recommended action must be legal");
        assert!(!step_out.next_state.is_broken(&spec_no_kz));
    }
}

#[test]
fn trained_eye_kill_zone_respects_ineligibility_boundaries() {
    let base_spec = make_lv100_on_lv80_non_expert_spec(650, 2000, 7000, 80, 600, 500);
    let base_init = ExpertState::initial(&base_spec);
    assert_eq!(
        detect_deterministic_kill_zone(&base_init, &base_spec),
        Some((ExpertAction::TrainedEye, 2))
    );

    // 1. Expert recipe
    let mut expert_spec = base_spec.clone();
    expert_spec.is_expert = true;
    let expert_init = ExpertState::initial(&expert_spec);

    // 2. job_level < recipe_job_level + 10 (100 < 91 + 10)
    let mut level_gap_spec = base_spec.clone();
    level_gap_spec.recipe_job_level = 91;
    let level_gap_init = ExpertState::initial(&level_gap_spec);

    // 3. Unknown recipe_job_level == 0
    let mut unknown_lv_spec = base_spec.clone();
    unknown_lv_spec.recipe_job_level = 0;
    let unknown_lv_init = ExpertState::initial(&unknown_lv_spec);

    // 4. step > 1
    let mut step2_state = base_init;
    step2_state.step = 2;

    let net = make_zero_icxv_evaluator(16, 1);
    let cfg = ExpertSolverConfig {
        budget_ms: 40,
        num_threads: 1,
        top_k: 5,
        seed: 404,
        ..Default::default()
    };
    let sh_det = ExpertOnlineSolver::rl_sh_det(net.clone(), cfg.clone());
    let puct = ExpertOnlineSolver::rl_puct(net, cfg.clone());
    let heur = ExpertOnlineSolver::heuristic(cfg);

    let cases: [(&str, ExpertState, ExpertRecipeSpec); 4] = [
        ("is_expert=true", expert_init, expert_spec),
        (
            "job_level < recipe_job_level + 10",
            level_gap_init,
            level_gap_spec,
        ),
        ("recipe_job_level == 0", unknown_lv_init, unknown_lv_spec),
        ("step > 1", step2_state, base_spec),
    ];

    for (label, st, spec) in &cases {
        assert!(
            !ExpertSim::is_legal(st, spec, ExpertAction::TrainedEye),
            "{label}: TrainedEye must be illegal"
        );
        if let Some((act, _)) = detect_deterministic_kill_zone(st, spec) {
            assert_ne!(
                act,
                ExpertAction::TrainedEye,
                "{label}: kill zone must never pick TrainedEye"
            );
        }
        for solver in [&sh_det, &puct, &heur] {
            let out = solver.solve(st, spec);
            assert!(
                out.recommendations
                    .iter()
                    .all(|r| r.action != ExpertAction::TrainedEye),
                "{label}: solver {:?} must never recommend TrainedEye",
                out.engine_used
            );
        }
    }
}
