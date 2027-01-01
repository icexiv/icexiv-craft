#![forbid(unsafe_code)]

use craft_rl::features_v2::{
    ICXV_FEATURE_DIM_V2, SparseFeatureVecV2, StaticFeatureContextV2, TENT_CP_KNOTS,
    TENT_DURABILITY_KNOTS, TENT_MATERIAL_MIRACLE_KNOTS, TENT_REM_PROGRESS_KNOTS,
    TENT_REM_QUALITY_KNOTS, UNLOCK_LEVEL_MILESTONES_V2, UNLOCK_MANIPULATION_INDEX_V2,
    V2_DIM_ORB_CURRENT, V2_DIM_ORB_NEXT, V2_DIM_ORB_STATIC, V2_DIM_SKILL_PREVIEW_G11,
    V2_DIM_TENT_CP, V2_DIM_TENT_DURABILITY, V2_DIM_TENT_MM, V2_DIM_TENT_REM_PROGRESS,
    V2_DIM_TENT_REM_QUALITY, V2_DIM_UNLOCK_LEVELS, V2_IDX_SPLENDOROUS_GOOD_BONUS,
    V2_OFF_DENSE_CONTEXT, V2_OFF_ENDGAME_G9, V2_OFF_ENDGAME_G10, V2_OFF_GS_AND_INNO,
    V2_OFF_ORB_CURRENT, V2_OFF_ORB_NEXT, V2_OFF_ORB_STATIC, V2_OFF_SKILL_PREVIEW_G11,
    V2_OFF_TENT_CP, V2_OFF_TENT_DURABILITY, V2_OFF_TENT_MM, V2_OFF_TENT_REM_PROGRESS,
    V2_OFF_TENT_REM_QUALITY, V2_OFF_UNLOCK_LEVELS, condition_index_v2, orb_static_index_v2,
    push_tent_basis,
};
use craft_rl::{
    AfterstateActivation, AfterstateFeatureVersion, AfterstateNnue, AfterstateSearchConfig,
    AfterstateSearchMode, AfterstateSolver, AfterstateStaticContext, CraftStateExtView,
    NNUE_H2_DIM_V21, PiTiny, StaticFeatureContextV1, UtilityWeights,
    eval_action_2ply_with_max_steps,
};
use craft_sim::{
    CraftCondition, CrafterProfile, ExpertAction, ExpertSim, ExpertState,
    damaged_waterway_component_preset,
};

#[test]
fn features_v2_tent_basis_bounds_and_unit_sum() {
    let grids: &[(&str, &[f32])] = &[
        ("rem_quality", &TENT_REM_QUALITY_KNOTS),
        ("rem_progress", &TENT_REM_PROGRESS_KNOTS),
        ("durability", &TENT_DURABILITY_KNOTS),
        ("cp", &TENT_CP_KNOTS),
        ("material_miracle", &TENT_MATERIAL_MIRACLE_KNOTS),
    ];

    for &(name, knots) in grids {
        for w in knots.windows(2) {
            assert!(w[1] > w[0], "{name} knots must be strictly ascending");
        }
        let max_k = *knots.last().unwrap();
        let probes = [
            -10.0f32,
            0.0,
            knots[0],
            0.5 * (knots[0] + knots[1]),
            knots[1],
            0.25 * knots[knots.len() / 2] + 0.75 * knots[knots.len() / 2 + 1],
            max_k - 0.1,
            max_k,
            max_k + 500.0,
            f32::NAN,
        ];
        for &val in &probes {
            let mut sp = SparseFeatureVecV2::new();
            push_tent_basis(&mut sp, 0, knots, val);
            assert!(sp.len() == 1 || sp.len() == 2);
            if sp.len() == 2 {
                assert_eq!(sp.indices()[0] + 1, sp.indices()[1]);
            }
            let sum: f32 = sp.weights().iter().sum();
            assert!((sum - 1.0).abs() < 1e-6);
            assert!(sp.weights().iter().all(|&w| (0.0..=1.0).contains(&w)));
        }
    }

    let spec = damaged_waterway_component_preset(&CrafterProfile::default());
    let mut state = ExpertState::initial(&spec);
    state.progress = 3700;
    state.quality = 14200;
    state.durability = 37;
    state.cp = 253;
    state.material_miracle_left = 0;

    let ctx = StaticFeatureContextV2::from_spec(&spec, 0.5, false);
    let dense_inactive = ctx.encode_state_dense(&state, None);
    for (off, dim) in [
        (V2_OFF_TENT_REM_QUALITY, V2_DIM_TENT_REM_QUALITY),
        (V2_OFF_TENT_REM_PROGRESS, V2_DIM_TENT_REM_PROGRESS),
        (V2_OFF_TENT_DURABILITY, V2_DIM_TENT_DURABILITY),
        (V2_OFF_TENT_CP, V2_DIM_TENT_CP),
    ] {
        let s: f32 = dense_inactive[off..off + dim].iter().sum();
        assert!((s - 1.0).abs() < 1e-6);
    }
    let mm_sum_inactive: f32 = dense_inactive[V2_OFF_TENT_MM..V2_OFF_TENT_MM + V2_DIM_TENT_MM]
        .iter()
        .sum();
    assert_eq!(mm_sum_inactive, 0.0);

    state.material_miracle_left = 17;
    let dense_active = ctx.encode_state_dense(&state, None);
    let mm_sum_active: f32 = dense_active[V2_OFF_TENT_MM..V2_OFF_TENT_MM + V2_DIM_TENT_MM]
        .iter()
        .sum();
    assert!((mm_sum_active - 1.0).abs() < 1e-6);
}

#[test]
fn features_v2_unlock_levels_and_native_11_orb_g9_g10_g11_parity() {
    assert_eq!(ICXV_FEATURE_DIM_V2, 272);
    assert_eq!(UNLOCK_LEVEL_MILESTONES_V2.len(), 17);
    assert_eq!(UNLOCK_LEVEL_MILESTONES_V2[UNLOCK_MANIPULATION_INDEX_V2], 65);

    let mut spec = damaged_waterway_component_preset(&CrafterProfile::default());
    spec.splendorous_good_bonus = true;
    spec.job_level = 100;
    spec.manipulation_unlocked = true;

    let mut spec_no_manip = spec.clone();
    spec_no_manip.manipulation_unlocked = false;

    let ctx_v2 = StaticFeatureContextV2::from_spec(&spec, 0.35, true);
    let ctx_v1 = StaticFeatureContextV1::from_spec(&spec, 0.35, true);

    let st_init = ExpertState::initial(&spec);
    let f_nm = StaticFeatureContextV2::from_spec(&spec_no_manip, 0.35, true)
        .encode_state_dense(&st_init, None);
    let u_nm = &f_nm[V2_OFF_UNLOCK_LEVELS..V2_OFF_UNLOCK_LEVELS + V2_DIM_UNLOCK_LEVELS];
    for (i, &v) in u_nm.iter().enumerate() {
        if i == UNLOCK_MANIPULATION_INDEX_V2 {
            assert_eq!(v, 0.0);
        } else {
            assert_eq!(v, 1.0);
        }
    }

    let mut st_robust = st_init;
    st_robust.condition = CraftCondition::Robust;
    st_robust.durability = 35;
    st_robust.cp = 310;
    st_robust.buffs.inner_quiet = 7;
    st_robust.buffs.great_strides = 5;
    st_robust.buffs.innovation = 6;
    st_robust.steady_hand_left = 5;

    let f_robust = ctx_v2.encode_state_dense(&st_robust, Some(40));
    let cur_r = &f_robust[V2_OFF_ORB_CURRENT..V2_OFF_ORB_CURRENT + V2_DIM_ORB_CURRENT];
    assert_eq!(condition_index_v2(CraftCondition::Sturdy), 5);
    assert_eq!(condition_index_v2(CraftCondition::Robust), 10);
    assert_eq!(cur_r[5], 0.0);
    assert_eq!(cur_r[10], 1.0);

    let next_r = &f_robust[V2_OFF_ORB_NEXT..V2_OFF_ORB_NEXT + V2_DIM_ORB_NEXT];
    assert!((next_r[5] - 1.0).abs() < 1e-6);

    let stat = &f_robust[V2_OFF_ORB_STATIC..V2_OFF_ORB_STATIC + V2_DIM_ORB_STATIC];
    assert!(orb_static_index_v2(CraftCondition::Poor).is_none());
    let stat_sum: f32 = stat.iter().sum();
    assert!((stat_sum - 1.0).abs() < 1e-5);
    assert_eq!(f_robust[V2_IDX_SPLENDOROUS_GOOD_BONUS], 1.0);
    assert_eq!(f_robust[V2_OFF_GS_AND_INNO + 5], 1.0);
    assert_eq!(f_robust[V2_OFF_GS_AND_INNO + 12], 1.0);
    assert_eq!(f_robust[V2_OFF_GS_AND_INNO + 13], 1.0);

    // G9/G10/G11 parity with features_v1
    let f_v1 = ctx_v1.encode_state(&st_robust, Some(40));
    for k in 0..6 {
        assert_eq!(f_robust[V2_OFF_ENDGAME_G9 + k], f_v1[97 + k]);
        assert_eq!(f_robust[V2_OFF_ENDGAME_G10 + k], f_v1[103 + k]);
    }
    for k in 0..V2_DIM_SKILL_PREVIEW_G11 {
        assert_eq!(f_robust[V2_OFF_SKILL_PREVIEW_G11 + k], f_v1[109 + k]);
    }
    let dc = V2_OFF_DENSE_CONTEXT + 6;
    assert!((f_robust[dc + 12] - f_v1[16]).abs() < 1e-6);
    assert!((f_robust[dc + 15] - f_v1[20]).abs() < 1e-6);
    assert!((f_robust[dc + 16] - f_v1[25]).abs() < 1e-6);

    // Static + dynamic sparse are strictly disjoint and match full dense
    let view = CraftStateExtView::from_state_and_spec(&st_robust, &spec).with_horizon(Some(40));
    let dyn_sp = ctx_v2.encode_dynamic_sparse(view);
    let stat_sp = ctx_v2.static_sparse();
    let mut combined = [0.0f32; ICXV_FEATURE_DIM_V2];
    for (&i, &w) in stat_sp.indices().iter().zip(stat_sp.weights().iter()) {
        combined[usize::from(i)] += w;
    }
    for (&i, &w) in dyn_sp.indices().iter().zip(dyn_sp.weights().iter()) {
        assert!(
            !stat_sp.indices().contains(&i),
            "overlapping static/dynamic feature idx {i}"
        );
        combined[usize::from(i)] += w;
    }
    for i in 0..ICXV_FEATURE_DIM_V2 {
        assert!((combined[i] - f_robust[i]).abs() < 1e-6);
    }
}

#[test]
fn hybrid_mcts_runs_cleanly_expands_more_nodes_and_preserves_guardrails() {
    let v_model = AfterstateNnue::new_random_with_config(
        AfterstateFeatureVersion::V2_1,
        NNUE_H2_DIM_V21,
        AfterstateActivation::LeakyRelu,
        101,
    );
    let pi_model = PiTiny::new_random(202);

    let spec = damaged_waterway_component_preset(&CrafterProfile::default());
    let tiers = spec.effective_quality_tiers();
    let weights = spec.effective_utility_weights();
    let v_ctx = AfterstateStaticContext::new(&spec, tiers, weights, 0.5, false);
    let v_acc = v_model.prepare_static(&v_ctx);
    let pi_ctx = StaticFeatureContextV2::new(&spec, tiers, weights, 0.5, false);
    let pi_acc = pi_model.prepare_static(&pi_ctx);

    let st = ExpertState::initial(&spec);

    // Deterministic fixed-iteration HybridMcts solve
    let mut solver = AfterstateSolver::new(AfterstateSearchConfig {
        mode: AfterstateSearchMode::HybridMcts,
        budget_ms: 500,
        deep_max_iters: Some(256),
        step_cost_u: 0.5,
        ..AfterstateSearchConfig::default()
    });
    let out = solver.solve_hybrid(
        &v_model, &pi_model, &st, &spec, &v_ctx, &v_acc, &pi_ctx, &pi_acc,
    );
    assert_eq!(out.mode_used, AfterstateSearchMode::HybridMcts);
    assert!(ExpertSim::is_legal(&st, &spec, out.action));
    assert!(out.v_craft.is_finite() && out.seconds.is_finite());
    assert_eq!(out.sims, 256);
    assert!(out.expanded_decision_nodes > 20);
    assert!(!out.top_actions.is_empty());

    // Exact 2-ply helper is finite & handles both regular and zero-step actions
    let mut leaves = 0u64;
    let vp2_mm = eval_action_2ply_with_max_steps(
        &v_model,
        &v_acc,
        &st,
        &spec,
        &v_ctx,
        ExpertAction::MuscleMemory,
        0.002,
        None,
        0,
        85,
        &mut leaves,
    );
    assert!(vp2_mm.v_craft.is_finite() && vp2_mm.seconds.is_finite() && leaves > 1);

    let mut st_zero = st;
    st_zero.step = 2;
    let vp2_fa = eval_action_2ply_with_max_steps(
        &v_model,
        &v_acc,
        &st_zero,
        &spec,
        &v_ctx,
        ExpertAction::FinalAppraisal,
        0.002,
        None,
        0,
        85,
        &mut leaves,
    );
    assert!(vp2_fa.v_craft.is_finite() && vp2_fa.seconds.is_finite());

    // Guardrail parity: strict reqQ > 0 must block premature completion when quality < reqQ
    let mut req_spec = spec.clone();
    req_spec.is_collectable = false;
    req_spec.quality_tiers = [12_000, 12_000, 12_000];
    req_spec.utility_weights = UtilityWeights {
        w_hq: 0.0,
        w_tiers: [1.0, 0.0, 0.0],
    };
    let mut st_near_finish = ExpertState::initial(&req_spec);
    st_near_finish.step = 10;
    st_near_finish.progress = req_spec.max_progress.saturating_sub(100);
    st_near_finish.quality = 5_000;
    st_near_finish.durability = 40;
    st_near_finish.cp = 300;
    let req_v_ctx = AfterstateStaticContext::new(
        &req_spec,
        req_spec.quality_tiers,
        req_spec.utility_weights,
        0.5,
        false,
    );
    let req_v_acc = v_model.prepare_static(&req_v_ctx);
    let req_pi_ctx = StaticFeatureContextV2::new(
        &req_spec,
        req_spec.quality_tiers,
        req_spec.utility_weights,
        0.5,
        false,
    );
    let req_pi_acc = pi_model.prepare_static(&req_pi_ctx);
    let out_req = solver.solve_hybrid(
        &v_model,
        &pi_model,
        &st_near_finish,
        &req_spec,
        &req_v_ctx,
        &req_v_acc,
        &req_pi_ctx,
        &req_pi_acc,
    );
    assert!(
        st_near_finish.progress
            + ExpertSim::progress_gain(&st_near_finish, &req_spec, out_req.action)
            < req_spec.max_progress
            || st_near_finish.quality
                + ExpertSim::quality_gain(&st_near_finish, &req_spec, out_req.action)
                >= 12_000,
        "HybridMcts must not prematurely finish strict reqQ > 0 craft below threshold: {:?}",
        out_req.action
    );
}

#[test]
fn hybrid_mcts_exits_early_when_tree_saturates_without_empty_spinning() {
    let v_model = AfterstateNnue::new_random_with_config(
        AfterstateFeatureVersion::V2_1,
        NNUE_H2_DIM_V21,
        AfterstateActivation::LeakyRelu,
        303,
    );
    let pi_model = PiTiny::new_random(404);
    let spec = damaged_waterway_component_preset(&CrafterProfile::default());
    let tiers = spec.effective_quality_tiers();
    let weights = spec.effective_utility_weights();
    let v_ctx = AfterstateStaticContext::new(&spec, tiers, weights, 0.5, true);
    let v_acc = v_model.prepare_static(&v_ctx);
    let pi_ctx = StaticFeatureContextV2::new(&spec, tiers, weights, 0.5, true);
    let pi_acc = pi_model.prepare_static(&pi_ctx);

    // 1 advancing step left before horizon: every orb-rolling action immediately saturates!
    let mut st = ExpertState::initial(&spec);
    st.step = 20;
    st.durability = 20;
    st.cp = 50;

    let mut solver = AfterstateSolver::new(AfterstateSearchConfig {
        mode: AfterstateSearchMode::HybridMcts,
        budget_ms: 200,
        deep_max_iters: Some(10_000),
        horizon_rem: Some(1),
        step_cost_u: 0.5,
        ..AfterstateSearchConfig::default()
    });
    let out = solver.solve_hybrid(
        &v_model, &pi_model, &st, &spec, &v_ctx, &v_acc, &pi_ctx, &pi_acc,
    );
    assert!(
        out.sims < 200,
        "saturated 1-step-horizon tree must exit early instead of empty-spinning (got {} sims)",
        out.sims
    );
    assert!(out.v_craft.is_finite() && out.seconds.is_finite());
}
