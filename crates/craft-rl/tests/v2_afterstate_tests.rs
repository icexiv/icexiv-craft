#![forbid(unsafe_code)]

use std::collections::HashMap;

use craft_rl::{
    AFTERSTATE_FEATURE_DIM, AFTERSTATE_FEATURE_DIM_V21, AXV2_FORMAT_VERSION,
    AXV2_FORMAT_VERSION_V21, AXV2_MAGIC, AfterstateActivation, AfterstateBranch,
    AfterstateFeatureVersion, AfterstateNnue, AfterstateNnueGrads, AfterstateSearchConfig,
    AfterstateSearchMode, AfterstateSolver, AfterstateStaticContext, AfterstateV2,
    BROKEN_TERMINAL_PENALTY_SECONDS, HARD_THRESHOLD_COMPLETION_EPS, INITIAL_SECONDS_BIAS,
    NNUE_FP32_BYTES, NNUE_FP32_BYTES_V21, NNUE_H2_DIM_V21, NNUE_PARAM_COUNT, NNUE_PARAM_COUNT_V21,
    NextOrbMode, OFF_DYN_SENTINELS, OFF_V21_G9_FINISH, OFF_V21_G10_QUALITY_UB,
    OFF_V21_G11_PREVIEWS, OFF_V21_HQ_ECONOMY, OFF_V21_STEP_CLOCK, PESSIMISTIC_VALUE_BIAS,
    SparseFeature, StaticHiddenAcc, UNLOCK_LEVEL_MANIP_INDEX, apply_zero_step_free_action,
    encode_afterstate_dense, encode_afterstate_dense_v21, encode_afterstate_dynamic,
    encode_afterstate_dynamic_v21, eval_action_1ply, expand_action_afterstates_into,
    filter_legal_actions_into, hard_threshold_required_quality, is_dominated_rl_action,
    is_instant_break, is_rng_lethal_gamble, is_under_req_q_early_finish, is_unsafe_low_dur_gamble,
    is_zero_step_free_action,
};
use craft_sim::{
    CalibratedOrbModel, ConditionWeights, CraftCondition, EXPERT_ACTION_COUNT, ExpertAction,
    ExpertRecipeSpec, ExpertSim, ExpertState, RecipeMatchSource, UtilityWeights,
    WATERWAY_CONDITIONS_FLAG,
};

fn make_expert_11state_spec() -> ExpertRecipeSpec {
    let cal = CalibratedOrbModel::cn_live_755();
    let conds =
        ConditionWeights::calibrated_from_conditions_flag(WATERWAY_CONDITIONS_FLAG, 100, 776, &cal);
    ExpertRecipeSpec {
        name_cn: "Test_Expert_11State".to_string(),
        recipe_level: 776,
        max_progress: 9600,
        max_quality: 26000,
        max_durability: 60,
        base_progress: 290,
        base_quality: 330,
        req_craftsmanship: 0,
        job_level: 100,
        max_cp: 720,
        is_expert: true,
        is_collectable: false,
        manipulation_unlocked: true,
        specialist: true,
        conditions: conds,
        recipe_id: None,
        target_quality: Some(26000),
        recipe_job_level: 100,
        stellar_steady_hand_charges: 2,
        material_miracle_charges: 2,
        match_source: RecipeMatchSource::ManualPreset,
        splendorous_good_bonus: true,
        quality_tiers: [26000, 26000, 26000],
        utility_weights: UtilityWeights::hard_threshold(),
    }
}

fn make_standard_markov_spec() -> ExpertRecipeSpec {
    let cal = CalibratedOrbModel::cn_live_755();
    let conds = ConditionWeights::calibrated_standard_for_level(100, 690, &cal);
    ExpertRecipeSpec {
        name_cn: "Test_Standard_Markov".to_string(),
        recipe_level: 690,
        max_progress: 4800,
        max_quality: 12000,
        max_durability: 70,
        base_progress: 340,
        base_quality: 380,
        req_craftsmanship: 0,
        job_level: 100,
        max_cp: 680,
        is_expert: false,
        is_collectable: false,
        manipulation_unlocked: true,
        specialist: true,
        conditions: conds,
        recipe_id: None,
        target_quality: None,
        recipe_job_level: 85,
        stellar_steady_hand_charges: 0,
        material_miracle_charges: 0,
        match_source: RecipeMatchSource::ManualPreset,
        splendorous_good_bonus: false,
        quality_tiers: [12000, 12000, 12000],
        utility_weights: UtilityWeights::continuous_hq(),
    }
}

#[test]
fn afterstate_physics_sentinels_and_exact_branch_parity_with_craft_sim() {
    let expert_spec = make_expert_11state_spec();
    let std_spec = make_standard_markov_spec();

    // 1. Verify all 4 deterministic next-orb sentinels + FreshStatic + MaterialMiracle
    let mut s_exp = ExpertState::initial(&expert_spec);
    s_exp.step = 2;
    let ctx_exp = AfterstateStaticContext::from_spec(&expert_spec, 0.5, false);

    // Robust -> Sturdy (sentinel 0)
    s_exp.condition = CraftCondition::Robust;
    let m_robust = NextOrbMode::from_action_transition(&s_exp, &expert_spec, ExpertAction::Observe);
    assert_eq!(m_robust, NextOrbMode::ForcedSturdy);
    assert_eq!(m_robust.deterministic_sentinel_index(), Some(0));
    let mut branches = [AfterstateBranch::Terminal {
        prob: 0.0,
        succeeded: false,
        state: s_exp,
    }; 2];
    let n =
        expand_action_afterstates_into(&s_exp, &expert_spec, ExpertAction::Observe, &mut branches);
    assert_eq!(n, 1);
    let AfterstateBranch::NonTerminal { afterstate, .. } = branches[0] else {
        panic!("expected NonTerminal afterstate");
    };
    let dense = encode_afterstate_dense(&afterstate, &expert_spec, &ctx_exp, None);
    assert_eq!(dense[OFF_DYN_SENTINELS], 1.0);
    assert_eq!(dense[OFF_DYN_SENTINELS + 1], 0.0);
    assert_eq!(dense[OFF_DYN_SENTINELS + 2], 0.0);
    assert_eq!(dense[OFF_DYN_SENTINELS + 3], 0.0);

    // GoodOmen -> Good (sentinel 1)
    s_exp.condition = CraftCondition::GoodOmen;
    let m_go = NextOrbMode::from_action_transition(&s_exp, &expert_spec, ExpertAction::Observe);
    assert_eq!(m_go, NextOrbMode::ForcedGood);
    assert_eq!(m_go.deterministic_sentinel_index(), Some(1));

    // Excellent -> Poor (sentinel 2)
    s_exp.condition = CraftCondition::Excellent;
    let m_ex = NextOrbMode::from_action_transition(&s_exp, &expert_spec, ExpertAction::Observe);
    assert_eq!(m_ex, NextOrbMode::ForcedPoor);
    assert_eq!(m_ex.deterministic_sentinel_index(), Some(2));

    // StandardMarkov Good/Poor -> Normal (sentinel 3)
    let mut s_std = ExpertState::initial(&std_spec);
    s_std.step = 2;
    s_std.condition = CraftCondition::Good;
    let m_gn = NextOrbMode::from_action_transition(&s_std, &std_spec, ExpertAction::Observe);
    assert_eq!(m_gn, NextOrbMode::ForcedNormal);
    assert_eq!(m_gn.deterministic_sentinel_index(), Some(3));
    s_std.condition = CraftCondition::Poor;
    let m_pn = NextOrbMode::from_action_transition(&s_std, &std_spec, ExpertAction::Observe);
    assert_eq!(m_pn, NextOrbMode::ForcedNormal);
    assert_eq!(m_pn.deterministic_sentinel_index(), Some(3));

    // Normal -> FreshStatic (all 4 sentinels 0)
    s_std.condition = CraftCondition::Normal;
    let m_fresh = NextOrbMode::from_action_transition(&s_std, &std_spec, ExpertAction::Observe);
    assert_eq!(m_fresh, NextOrbMode::FreshStatic);
    assert_eq!(m_fresh.deterministic_sentinel_index(), None);

    // CarefulObservation redraws from fresh static even on Robust/GoodOmen/Excellent
    s_exp.condition = CraftCondition::Robust;
    let m_cobs =
        NextOrbMode::from_action_transition(&s_exp, &expert_spec, ExpertAction::CarefulObservation);
    assert_eq!(m_cobs, NextOrbMode::FreshStatic);

    // MaterialMiracle switches next orb distribution to 6-ball MATERIAL_MIRACLE_DIST
    let m_mm =
        NextOrbMode::from_action_transition(&s_exp, &expert_spec, ExpertAction::MaterialMiracle);
    assert_eq!(m_mm, NextOrbMode::MaterialMiracle);
    let mut orb_buf = [(CraftCondition::Normal, 0.0f32); 11];
    let orb_len = m_mm.write_distribution(&expert_spec, &mut orb_buf);
    assert_eq!(orb_len, 6);
    let prob_sum: f32 = orb_buf[..orb_len].iter().map(|(_, p)| *p).sum();
    assert!((prob_sum - 1.0).abs() < 1e-6);

    // 2. Exact branch parity: Afterstate expansion + orb reveal == ExpertSim::expand_chance_branches
    for spec in [&expert_spec, &std_spec] {
        for &cond in &CraftCondition::ALL {
            let mut st = ExpertState::initial(spec);
            st.step = 2;
            st.condition = cond;
            st.buffs.inner_quiet = 4;
            for &act in &[
                ExpertAction::BasicSynthesis,
                ExpertAction::RapidSynthesis,
                ExpertAction::HastyTouch,
                ExpertAction::Observe,
                ExpertAction::CarefulObservation,
                ExpertAction::MaterialMiracle,
            ] {
                if !ExpertSim::is_legal(&st, spec, act) {
                    continue;
                }
                let mut ref_buf = [craft_sim::StepBranch {
                    prob: 0.0,
                    succeeded: false,
                    state: st,
                }; 22];
                let ref_n = ExpertSim::expand_chance_branches_into(&st, spec, act, &mut ref_buf);
                let mut ref_map: HashMap<(ExpertState, bool), f32> = HashMap::new();
                for b in &ref_buf[..ref_n] {
                    *ref_map.entry((b.state, b.succeeded)).or_insert(0.0) += b.prob;
                }

                let mut as_buf = [AfterstateBranch::Terminal {
                    prob: 0.0,
                    succeeded: false,
                    state: st,
                }; 2];
                let as_n = expand_action_afterstates_into(&st, spec, act, &mut as_buf);
                let mut got_map: HashMap<(ExpertState, bool), f32> = HashMap::new();
                for b in &as_buf[..as_n] {
                    match b {
                        AfterstateBranch::Terminal {
                            prob,
                            succeeded,
                            state,
                        } => {
                            *got_map.entry((*state, *succeeded)).or_insert(0.0) += *prob;
                        }
                        AfterstateBranch::NonTerminal {
                            prob,
                            succeeded,
                            afterstate,
                        } => {
                            let mut ob = [(CraftCondition::Normal, 0.0f32); 11];
                            let on = afterstate.write_orb_distribution(spec, &mut ob);
                            for &(nc, cp) in &ob[..on] {
                                let revealed = afterstate.reveal_condition(nc);
                                *got_map.entry((revealed, *succeeded)).or_insert(0.0) += prob * cp;
                            }
                        }
                    }
                }

                assert_eq!(
                    ref_map.len(),
                    got_map.len(),
                    "branch count mismatch for {act:?}/{cond:?}"
                );
                for (k, &rp) in &ref_map {
                    let gp = got_map.get(k).copied().unwrap_or(0.0);
                    assert!(
                        (rp - gp).abs() < 1e-6,
                        "prob mismatch for {act:?}/{cond:?}: ref={rp} got={gp}"
                    );
                }
            }
        }
    }
}

#[test]
fn zero_step_free_actions_do_not_cut_afterstate_or_consume_ply() {
    assert!(is_zero_step_free_action(ExpertAction::FinalAppraisal));
    assert!(is_zero_step_free_action(ExpertAction::HeartAndSoul));
    assert!(is_zero_step_free_action(ExpertAction::QuickInnovation));
    assert!(!is_zero_step_free_action(ExpertAction::CarefulObservation));
    assert!(!is_zero_step_free_action(ExpertAction::MaterialMiracle));
    assert!(!is_zero_step_free_action(ExpertAction::BasicSynthesis));

    let spec = make_expert_11state_spec();
    let mut st = ExpertState::initial(&spec);
    st.step = 2;
    st.condition = CraftCondition::Good;
    let ctx = AfterstateStaticContext::from_spec(&spec, 0.5, false);
    let model = AfterstateNnue::new_random(AfterstateActivation::Relu, 42);
    let acc = model.prepare_static(&ctx);

    // Zero-step action must preserve step & orb condition, and eval_action_1ply must still
    // recurse into legal successor actions (producing non-zero leaf evaluations!)
    for free_act in [
        ExpertAction::FinalAppraisal,
        ExpertAction::HeartAndSoul,
        ExpertAction::QuickInnovation,
    ] {
        let next = apply_zero_step_free_action(&st, &spec, free_act).expect("free action legal");
        assert_eq!(next.step, st.step);
        assert_eq!(next.condition, st.condition);

        let mut leaves = 0u64;
        let vp = eval_action_1ply(
            &model,
            &acc,
            &st,
            &spec,
            &ctx,
            free_act,
            0.001,
            None,
            0,
            &mut leaves,
        );
        assert!(
            leaves > 0,
            "0-step free action {free_act:?} must recursively evaluate post-state actions without consuming ply"
        );
        assert!(vp.v_craft.is_finite() && vp.seconds >= f32::from(free_act.animation_seconds()));
    }
}

#[test]
fn static_preacc_plus_dynamic_sparse_matches_full_dense_within_1e5() {
    assert_eq!(std::mem::size_of::<StaticHiddenAcc>(), 1024);
    const {
        assert!(
            NNUE_FP32_BYTES < 450 * 1024,
            "FP32 weights should fit well inside 512 KiB L2"
        );
    }
    assert_eq!(NNUE_PARAM_COUNT, 103_554);

    let spec = make_expert_11state_spec();
    let ctx = AfterstateStaticContext::from_spec(&spec, 0.35, true);

    // Check UnlockLevels Lv65 Manipulation gating
    let mut no_manip_spec = spec.clone();
    no_manip_spec.manipulation_unlocked = false;
    let ctx_no_manip = AfterstateStaticContext::from_spec(&no_manip_spec, 0.35, false);
    let as_dummy = AfterstateV2 {
        state: ExpertState::initial(&spec),
        next_orb_mode: NextOrbMode::FreshStatic,
    };
    let d_with = encode_afterstate_dense(&as_dummy, &spec, &ctx, Some(20));
    let d_without = encode_afterstate_dense(&as_dummy, &no_manip_spec, &ctx_no_manip, None);
    let manip_feat_idx =
        craft_rl::features_v2_afterstate::OFF_STATIC_UNLOCK_LEVELS + UNLOCK_LEVEL_MANIP_INDEX;
    assert_eq!(d_with[manip_feat_idx], 1.0);
    assert_eq!(d_without[manip_feat_idx], 0.0);

    for act in [AfterstateActivation::Relu, AfterstateActivation::Screlu] {
        let model = AfterstateNnue::new_random(act, 0x1234_5678);
        assert!((model.b4[0] - PESSIMISTIC_VALUE_BIAS).abs() < 1e-6);
        assert!((model.b4[1] - INITIAL_SECONDS_BIAS).abs() < 1e-6);

        let static_acc = model.prepare_static(&ctx);

        for (step_idx, mode) in [
            NextOrbMode::FreshStatic,
            NextOrbMode::ForcedSturdy,
            NextOrbMode::ForcedGood,
            NextOrbMode::ForcedPoor,
            NextOrbMode::ForcedNormal,
            NextOrbMode::MaterialMiracle,
        ]
        .into_iter()
        .enumerate()
        {
            let mut st = ExpertState::initial(&spec);
            st.step = 3 + step_idx as u16;
            st.progress = 1200 * (step_idx as u32 + 1);
            st.quality = 3100 * (step_idx as u32 + 1);
            st.durability = 45 - (step_idx as u16 * 5);
            st.cp = 520 - (step_idx as u16 * 60);
            st.buffs.inner_quiet = (step_idx as u8 + 3).min(10);
            st.buffs.great_strides = (step_idx as u8) % 4;
            st.buffs.innovation = (step_idx as u8 + 1) % 5;
            st.buffs.veneration = (step_idx as u8) % 3;
            st.buffs.manipulation = 5;
            st.material_miracle_left = if mode == NextOrbMode::MaterialMiracle {
                27
            } else {
                0
            };

            let afterstate = AfterstateV2 {
                state: st,
                next_orb_mode: mode,
            };
            let dyn_f = encode_afterstate_dynamic(&afterstate, &spec, &ctx, Some(25));
            let dense = encode_afterstate_dense(&afterstate, &spec, &ctx, Some(25));

            let out_sparse = model.eval_sparse(&static_acc, &dyn_f);
            let out_dense = model.eval_dense(&dense);

            assert!(
                (out_sparse.raw_v_logit - out_dense.raw_v_logit).abs() < 1e-5,
                "v_logit mismatch ({act:?}, {mode:?}): sparse={} dense={}",
                out_sparse.raw_v_logit,
                out_dense.raw_v_logit
            );
            assert!(
                (out_sparse.raw_s_norm - out_dense.raw_s_norm).abs() < 1e-5,
                "s_norm mismatch ({act:?}, {mode:?}): sparse={} dense={}",
                out_sparse.raw_s_norm,
                out_dense.raw_s_norm
            );
            assert!((out_sparse.v_craft - out_dense.v_craft).abs() < 1e-5);
            assert!((out_sparse.seconds - out_dense.seconds).abs() < 1e-4);
        }
    }
}

#[test]
fn relu_and_screlu_backward_gradients_match_finite_differences() {
    let spec = make_expert_11state_spec();
    let ctx = AfterstateStaticContext::from_spec(&spec, 0.5, false);
    let mut st = ExpertState::initial(&spec);
    st.step = 4;
    st.progress = 2400;
    st.quality = 6200;
    st.durability = 35;
    st.cp = 410;
    st.buffs.inner_quiet = 6;
    st.buffs.innovation = 3;
    st.buffs.great_strides = 2;
    let afterstate = AfterstateV2 {
        state: st,
        next_orb_mode: NextOrbMode::ForcedSturdy,
    };
    let dyn_f = encode_afterstate_dynamic(&afterstate, &spec, &ctx, None);
    let mut feats: Vec<SparseFeature> = Vec::new();
    feats.extend_from_slice(ctx.static_features.as_slice());
    feats.extend_from_slice(dyn_f.as_slice());

    let target_v = 0.73f32;
    let target_s = 32.0f32;
    let eps = 2e-3f32;

    for act in [AfterstateActivation::Relu, AfterstateActivation::Screlu] {
        // Use larger non-trivial init so activations stay well away from kinks (0.0 and 1.0)
        let mut model = AfterstateNnue::new_random(act, 0xCAFE_BABE);
        model.b4 = [0.25, 0.45];

        let cache = model.forward_train_sparse(&feats);
        let (_, _, _, d_o0, d_o1) =
            AfterstateNnue::compute_avi_loss_and_grad(cache.out, target_v, target_s);
        let mut grads = AfterstateNnueGrads::zeros();
        model.backward_accumulate_sparse(&feats, &cache, d_o0, d_o1, &mut grads);

        let eval_loss = |m: &AfterstateNnue| -> f32 {
            let c = m.forward_train_sparse(&feats);
            AfterstateNnue::compute_avi_loss_and_grad(c.out, target_v, target_s).0
        };

        // Check b4, w4, b3, w3, b2, w2, b1, and active w1 weights against central finite diff
        let check_fd = |label: &str,
                        m: &mut AfterstateNnue,
                        analytic: f32,
                        perturb: &dyn Fn(&mut AfterstateNnue, f32)| {
            perturb(m, eps);
            let lp = eval_loss(m);
            perturb(m, -2.0 * eps);
            let lm = eval_loss(m);
            perturb(m, eps);
            let fd = (lp - lm) / (2.0 * eps);
            let tol = 1e-3 + 2e-2 * analytic.abs().max(fd.abs());
            assert!(
                (analytic - fd).abs() <= tol,
                "[{act:?}] {label} grad mismatch: analytic={analytic:.6} fd={fd:.6} diff={:.6}",
                (analytic - fd).abs()
            );
        };

        for k in 0..2 {
            check_fd("b4", &mut model, grads.b4[k], &|m, d| m.b4[k] += d);
        }
        for k in [0usize, 7, 19, 31, 48, 63] {
            check_fd("w4", &mut model, grads.w4[k], &|m, d| m.w4[k] += d);
        }
        for k in [0usize, 5, 13, 27] {
            // Skip near non-differentiable kinks at 0.0 / 1.0
            if cache.z3[k].abs() > 0.02 && (cache.z3[k] - 1.0).abs() > 0.02 {
                check_fd("b3", &mut model, grads.b3[k], &|m, d| m.b3[k] += d);
            }
        }
        for k in [0usize, 100, 512, 999] {
            let out_j = k % 32;
            if cache.z3[out_j].abs() > 0.02 && (cache.z3[out_j] - 1.0).abs() > 0.02 {
                check_fd("w3", &mut model, grads.w3[k], &|m, d| m.w3[k] += d);
            }
        }
        for k in [0usize, 8, 17, 29] {
            if cache.z2[k].abs() > 0.02 && (cache.z2[k] - 1.0).abs() > 0.02 {
                check_fd("b2", &mut model, grads.b2[k], &|m, d| m.b2[k] += d);
            }
        }
        for k in [0usize, 123, 2048, 6001] {
            let out_j = k % 32;
            if cache.z2[out_j].abs() > 0.02 && (cache.z2[out_j] - 1.0).abs() > 0.02 {
                check_fd("w2", &mut model, grads.w2[k], &|m, d| m.w2[k] += d);
            }
        }
        let active_feat = usize::from(feats[0].idx);
        for h in [0usize, 33, 127, 211] {
            if cache.z1[h].abs() > 0.02 && (cache.z1[h] - 1.0).abs() > 0.02 {
                let w_idx = active_feat * 256 + h;
                check_fd("w1", &mut model, grads.w1[w_idx], &|m, d| m.w1[w_idx] += d);
                check_fd("b1", &mut model, grads.b1[h], &|m, d| m.b1[h] += d);
            }
        }
    }
}

#[test]
fn hard_req_q_prunes_premature_completion_and_preserves_standard_and_final_appraisal() {
    let spec = make_expert_11state_spec();
    let ctx = AfterstateStaticContext::from_spec(&spec, 0.5, false);

    let hard_req = hard_threshold_required_quality(&spec, ctx.quality_tiers, ctx.utility_weights);
    assert_eq!(hard_req, Some(26000));

    // State 1 step away from completing progress, but quality < reqQ (unmet hard threshold)
    let mut st = ExpertState::initial(&spec);
    st.step = 10;
    st.progress = spec.max_progress - 200; // BasicSynthesis (~348) would finish immediately!
    st.quality = 10_000;
    st.durability = 30;
    st.cp = 200;

    assert!(is_under_req_q_early_finish(
        &st,
        &spec,
        ExpertAction::BasicSynthesis,
        hard_req
    ));
    assert!(!is_under_req_q_early_finish(
        &st,
        &spec,
        ExpertAction::BasicTouch,
        hard_req
    ));

    let mut filtered = [ExpertAction::BasicSynthesis; EXPERT_ACTION_COUNT];
    let n = filter_legal_actions_into(&st, &spec, &ctx, None, true, &mut filtered);
    let kept = &filtered[..n];
    assert!(
        !kept.contains(&ExpertAction::BasicSynthesis),
        "BasicSynthesis must be pruned when reqQ > 0 is unmet"
    );
    assert!(
        !kept.contains(&ExpertAction::CarefulSynthesis),
        "CarefulSynthesis must be pruned when reqQ > 0 is unmet"
    );
    assert!(
        kept.contains(&ExpertAction::BasicTouch),
        "quality actions must remain legal"
    );

    // With FinalAppraisal active, BasicSynthesis caps progress at max_progress - 1 -> MUST be allowed
    let mut st_fa = st;
    st_fa.buffs.final_appraisal = 3;
    assert!(!is_under_req_q_early_finish(
        &st_fa,
        &spec,
        ExpertAction::BasicSynthesis,
        hard_req
    ));

    // Once quality >= reqQ, BasicSynthesis MUST be allowed again
    let mut st_met = st;
    st_met.quality = 26_000;
    assert!(!is_under_req_q_early_finish(
        &st_met,
        &spec,
        ExpertAction::BasicSynthesis,
        hard_req
    ));

    // Standard HQ (reqQ == 0) must NOT be treated as hard threshold
    let std_spec = make_standard_markov_spec();
    let std_ctx = AfterstateStaticContext::from_spec(&std_spec, 0.5, false);
    assert_eq!(
        hard_threshold_required_quality(&std_spec, std_ctx.quality_tiers, std_ctx.utility_weights),
        None
    );

    // TrainedEye step-1 fast-path check on over-leveled standard craft
    let te_state = ExpertState::initial(&std_spec);
    assert!(ExpertSim::is_legal(
        &te_state,
        &std_spec,
        ExpertAction::TrainedEye
    ));
    let model = AfterstateNnue::new_random(AfterstateActivation::Relu, 99);
    let std_acc = model.prepare_static(&std_ctx);
    let mut solver = AfterstateSolver::new(AfterstateSearchConfig {
        mode: AfterstateSearchMode::Expectimax,
        budget_ms: 10,
        ..AfterstateSearchConfig::default()
    });
    let out = solver.solve(&model, &te_state, &std_spec, &std_ctx, &std_acc);
    assert!(out.in_deterministic_kill_zone);
    assert_eq!(out.action, ExpertAction::TrainedEye);
}

#[test]
fn axv2_checkpoint_roundtrip_and_dual_search_end_to_end_no_panic() {
    for act in [AfterstateActivation::Relu, AfterstateActivation::Screlu] {
        let mut model = AfterstateNnue::new_random(act, 0x7777_8888);
        model.metadata.train_rounds = 12;
        model.metadata.train_steps = 768;
        model.metadata.note = "roundtrip-test".to_string();

        let bytes = model.to_bytes().expect("serialize AXV2");
        assert_eq!(&bytes[0..4], &AXV2_MAGIC);
        let loaded = AfterstateNnue::from_bytes(&bytes).expect("deserialize AXV2");
        assert_eq!(loaded.activation, act);
        assert_eq!(loaded.w1, model.w1);
        assert_eq!(loaded.b1, model.b1);
        assert_eq!(loaded.w2, model.w2);
        assert_eq!(loaded.b2, model.b2);
        assert_eq!(loaded.w3, model.w3);
        assert_eq!(loaded.b3, model.b3);
        assert_eq!(loaded.w4, model.w4);
        assert_eq!(loaded.b4, model.b4);
        assert_eq!(loaded.metadata, model.metadata);

        // Tamper 1 byte -> SHA-256 verification must reject
        let mut bad = bytes.clone();
        let mid = bad.len() / 2;
        bad[mid] ^= 0xFF;
        assert!(AfterstateNnue::from_bytes(&bad).is_err());

        // File save/load roundtrip inside OS temp_dir (never touches ~/.config or ~/.local/share)
        let tmp_path = std::env::temp_dir().join(format!(
            "icexiv_v2_afterstate_test_{}_{}.axv2",
            std::process::id(),
            act.name()
        ));
        model.save_to_file(&tmp_path).expect("save file");
        let loaded_f = AfterstateNnue::load_from_file(&tmp_path).expect("load file");
        let _ = std::fs::remove_file(&tmp_path);
        assert_eq!(loaded_f.b4, model.b4);
        assert_eq!(loaded_f.activation, act);
    }

    // End-to-end single-episode rollout with BOTH B-Expectimax and B-Deep on expert & standard specs
    let model = AfterstateNnue::new_random(AfterstateActivation::Screlu, 2026);
    for spec in [make_expert_11state_spec(), make_standard_markov_spec()] {
        let ctx = AfterstateStaticContext::from_spec(&spec, 0.5, false);
        let static_acc = model.prepare_static(&ctx);

        for mode in [
            AfterstateSearchMode::Expectimax,
            AfterstateSearchMode::AfterstateDeep,
        ] {
            let mut solver = AfterstateSolver::new(AfterstateSearchConfig {
                mode,
                budget_ms: 4,
                width: 8,
                selective_top_k: 2,
                deep_interior_width: 6,
                deep_max_iters: Some(32),
                step_cost_u: 0.5,
                ..AfterstateSearchConfig::default()
            });
            let mut state = ExpertState::initial(&spec);
            let mut steps = 0usize;
            while !state.is_terminal(&spec) && steps < 40 {
                let out = solver.solve(&model, &state, &spec, &ctx, &static_acc);
                assert!(out.v_craft.is_finite());
                assert!(out.seconds.is_finite());
                assert!(ExpertSim::is_legal(&state, &spec, out.action));

                let next = if is_zero_step_free_action(out.action) {
                    apply_zero_step_free_action(&state, &spec, out.action)
                } else {
                    let nc = spec
                        .conditions
                        .sample_next_for_action(&state, out.action, 0.37);
                    ExpertSim::apply_step(&state, &spec, out.action, true, nc).map(|o| o.next_state)
                };
                let Some(ns) = next else {
                    break;
                };
                state = ns;
                steps += 1;
            }
            assert!(
                steps > 0,
                "episode with {mode:?} must execute at least 1 step"
            );
        }
    }

    assert_eq!(AFTERSTATE_FEATURE_DIM, 367);
}

#[test]
fn hybrid_search_routes_low_entropy_to_expectimax_and_high_entropy_to_deep() {
    assert_eq!(
        AfterstateSearchMode::parse("hybrid").expect("parse hybrid"),
        AfterstateSearchMode::Hybrid
    );
    assert_eq!(AfterstateSearchMode::Hybrid.name(), "hybrid");

    let std_spec = make_standard_markov_spec(); // K = 3 <= 4
    let exp_spec = make_expert_11state_spec(); // K = 8 >= 5

    assert_eq!(
        AfterstateSearchMode::Hybrid.resolve_for_spec(&std_spec),
        AfterstateSearchMode::Expectimax
    );
    assert_eq!(
        AfterstateSearchMode::Hybrid.resolve_for_spec(&exp_spec),
        AfterstateSearchMode::AfterstateDeep
    );

    // Boundary K = 4 -> Expectimax, K = 5 -> AfterstateDeep
    let mut k4_spec = exp_spec.clone();
    k4_spec.conditions = ConditionWeights::from_entries(vec![
        (CraftCondition::Normal, 0.4),
        (CraftCondition::Good, 0.2),
        (CraftCondition::Centered, 0.2),
        (CraftCondition::Pliant, 0.2),
    ]);
    assert_eq!(
        AfterstateSearchMode::Hybrid.resolve_for_spec(&k4_spec),
        AfterstateSearchMode::Expectimax
    );
    let mut k5_spec = exp_spec.clone();
    k5_spec.conditions = ConditionWeights::from_entries(vec![
        (CraftCondition::Normal, 0.2),
        (CraftCondition::Good, 0.2),
        (CraftCondition::Centered, 0.2),
        (CraftCondition::Pliant, 0.2),
        (CraftCondition::Sturdy, 0.2),
    ]);
    assert_eq!(
        AfterstateSearchMode::Hybrid.resolve_for_spec(&k5_spec),
        AfterstateSearchMode::AfterstateDeep
    );

    // Verify end-to-end solver.solve reports resolved engine in mode_used
    let model = AfterstateNnue::new_random(AfterstateActivation::Relu, 2026);
    let mut solver = AfterstateSolver::new(AfterstateSearchConfig {
        mode: AfterstateSearchMode::Hybrid,
        budget_ms: 4,
        width: 8,
        deep_max_iters: Some(16),
        ..AfterstateSearchConfig::default()
    });

    // Step 2 on std_spec avoids step-1 TrainedEye kill so actual search executes
    let mut std_st = ExpertState::initial(&std_spec);
    std_st.step = 2;
    let std_ctx = AfterstateStaticContext::from_spec(&std_spec, 0.5, false);
    let std_acc = model.prepare_static(&std_ctx);
    let std_out = solver.solve(&model, &std_st, &std_spec, &std_ctx, &std_acc);
    assert_eq!(std_out.mode_used, AfterstateSearchMode::Expectimax);
    assert!(ExpertSim::is_legal(&std_st, &std_spec, std_out.action));

    let exp_st = ExpertState::initial(&exp_spec);
    let exp_ctx = AfterstateStaticContext::from_spec(&exp_spec, 0.5, false);
    let exp_acc = model.prepare_static(&exp_ctx);
    let exp_out = solver.solve(&model, &exp_st, &exp_spec, &exp_ctx, &exp_acc);
    assert_eq!(exp_out.mode_used, AfterstateSearchMode::AfterstateDeep);
    assert!(ExpertSim::is_legal(&exp_st, &exp_spec, exp_out.action));
}

#[test]
fn test_p0_broken_terminal_penalty_and_deep_terminal_s_sum() {
    let spec = make_expert_11state_spec();
    let ctx = AfterstateStaticContext::from_spec(&spec, 0.5, false);
    let mut model = AfterstateNnue::new_random(AfterstateActivation::Relu, 42);
    // Pessimistic value head simulating low-win-rate state that previously triggered suicide arbitrage
    model.b4 = [-10.0, 0.5];
    let static_acc = model.prepare_static(&ctx);

    // 1. Instant-break action must yield v_craft = 0.0 and seconds >= 160.0 + dt
    let mut brk_st = ExpertState::initial(&spec);
    brk_st.step = 5;
    brk_st.durability = 10;
    brk_st.progress = 0;
    brk_st.quality = 0;
    brk_st.cp = 500;
    assert!(is_instant_break(
        &brk_st,
        &spec,
        ExpertAction::BasicSynthesis
    ));
    let mut leaves = 0u64;
    let brk_vp = eval_action_1ply(
        &model,
        &static_acc,
        &brk_st,
        &spec,
        &ctx,
        ExpertAction::BasicSynthesis,
        0.002,
        None,
        0,
        &mut leaves,
    );
    assert_eq!(brk_vp.v_craft, 0.0);
    assert!(
        brk_vp.seconds >= BROKEN_TERMINAL_PENALTY_SECONDS,
        "broken terminal must carry >=160s penalty, got {}",
        brk_vp.seconds
    );

    // 2. Unmet reqQ > 0 completed craft gets HARD_THRESHOLD_COMPLETION_EPS (1e-4) and 0 terminal penalty
    let mut fin_st = brk_st;
    fin_st.progress = spec.max_progress - 50;
    fin_st.quality = 0;
    let fin_vp = eval_action_1ply(
        &model,
        &static_acc,
        &fin_st,
        &spec,
        &ctx,
        ExpertAction::BasicSynthesis,
        0.002,
        None,
        0,
        &mut leaves,
    );
    assert!(
        (fin_vp.v_craft - HARD_THRESHOLD_COMPLETION_EPS).abs() < 1e-7,
        "unmet reqQ completion should get HARD_THRESHOLD_COMPLETION_EPS, got {}",
        fin_vp.v_craft
    );
    assert!(
        fin_vp.seconds <= 10.0,
        "completed craft should not have broken penalty, got {}",
        fin_vp.seconds
    );
    assert!(fin_vp.score(0.002) > brk_vp.score(0.002));

    // 3. B-Deep must propagate terminal_s_sum on forced instant-break fallback AND avoid suicide when safe actions exist
    let mut solver = AfterstateSolver::new(AfterstateSearchConfig {
        mode: AfterstateSearchMode::AfterstateDeep,
        budget_ms: 10,
        deep_max_iters: Some(32),
        step_cost_u: 0.9,
        ..AfterstateSearchConfig::default()
    });
    let safe_out = solver.solve(&model, &brk_st, &spec, &ctx, &static_acc);
    assert!(
        !is_instant_break(&brk_st, &spec, safe_out.action),
        "B-Deep must never choose instant-break when safe actions exist, chose {:?}",
        safe_out.action
    );

    // Forced-break state (durability=5, cp=0, progress=0): all legal actions break -> B-Deep must report seconds >= 160
    let mut forced_brk = brk_st;
    forced_brk.durability = 5;
    forced_brk.cp = 0;
    forced_brk.buffs.careful_observation_charges = 0;
    forced_brk.buffs.heart_and_soul_available = false;
    forced_brk.buffs.quick_innovation_available = false;
    forced_brk.buffs.trained_perfection_available = false;
    forced_brk.steady_hand_charges = 0;
    forced_brk.material_miracle_charges = 0;
    let forced_out = solver.solve(&model, &forced_brk, &spec, &ctx, &static_acc);
    assert!(
        forced_out.seconds >= BROKEN_TERMINAL_PENALTY_SECONDS,
        "B-Deep DeepActionEdge must accumulate terminal_s_sum >= 160s on broken terminal, got {}",
        forced_out.seconds
    );
}

#[test]
fn test_p0_hazard_and_dominated_action_guardrails() {
    // Part A: Strict reqQ > 0 recipe — instant break and lethal RNG gamble blocked even on interior nodes
    let req_spec = make_expert_11state_spec();
    let req_ctx = AfterstateStaticContext::from_spec(&req_spec, 0.38, false);
    let mut st = ExpertState::initial(&req_spec);
    st.step = 10;
    st.durability = 10;
    st.progress = 0;
    st.quality = 0;
    st.cp = 500;

    let mut filtered = [ExpertAction::BasicSynthesis; EXPERT_ACTION_COUNT];
    let n = filter_legal_actions_into(&st, &req_spec, &req_ctx, None, false, &mut filtered);
    let slice = &filtered[..n];
    assert!(n > 0);
    assert!(!slice.contains(&ExpertAction::BasicSynthesis));
    assert!(!slice.contains(&ExpertAction::Groundwork));
    assert!(!slice.contains(&ExpertAction::PreparatoryTouch));
    assert!(!slice.contains(&ExpertAction::RapidSynthesis));
    assert!(!slice.contains(&ExpertAction::HastyTouch));
    assert!(slice.contains(&ExpertAction::ImmaculateMend));
    assert!(slice.contains(&ExpertAction::MasterMend));

    // On unmet reqQ > 0 at durability=15 (non-lethal 10-dur gamble), HastyTouch/RapidSynth are allowed
    st.durability = 15;
    assert!(!is_rng_lethal_gamble(&st, ExpertAction::RapidSynthesis));
    assert!(!is_unsafe_low_dur_gamble(
        &st,
        &req_spec,
        ExpertAction::RapidSynthesis,
        true
    ));
    let n15 = filter_legal_actions_into(&st, &req_spec, &req_ctx, None, false, &mut filtered);
    assert!(filtered[..n15].contains(&ExpertAction::RapidSynthesis));

    // Part B: Non-reqQ recipe at durability=15 with recovery available -> unsafe low-dur gamble blocked
    let std_spec = make_standard_markov_spec();
    let std_ctx = AfterstateStaticContext::from_spec(&std_spec, 0.45, false);
    let mut std_st = ExpertState::initial(&std_spec);
    std_st.step = 6;
    std_st.durability = 15;
    std_st.cp = 400;
    assert!(is_unsafe_low_dur_gamble(
        &std_st,
        &std_spec,
        ExpertAction::RapidSynthesis,
        false
    ));
    let ns = filter_legal_actions_into(&std_st, &std_spec, &std_ctx, None, false, &mut filtered);
    assert!(!filtered[..ns].contains(&ExpertAction::RapidSynthesis));
    assert!(!filtered[..ns].contains(&ExpertAction::HastyTouch));
    assert!(filtered[..ns].contains(&ExpertAction::MasterMend));

    // Part C: Dominated RL actions (full-dur mend, full-stack buffs, redundant FA/TrainedEye)
    let mut dom_st = ExpertState::initial(&std_spec);
    dom_st.step = 1;
    dom_st.durability = std_spec.max_durability;
    dom_st.quality = std_spec.max_quality;
    dom_st.buffs.veneration = 4;
    dom_st.buffs.innovation = 4;
    dom_st.buffs.great_strides = 3;
    dom_st.buffs.waste_not = 4;
    dom_st.buffs.final_appraisal = 2;
    assert!(is_dominated_rl_action(
        &dom_st,
        &std_spec,
        ExpertAction::MasterMend
    ));
    assert!(is_dominated_rl_action(
        &dom_st,
        &std_spec,
        ExpertAction::ImmaculateMend
    ));
    assert!(is_dominated_rl_action(
        &dom_st,
        &std_spec,
        ExpertAction::Veneration
    ));
    assert!(is_dominated_rl_action(
        &dom_st,
        &std_spec,
        ExpertAction::Innovation
    ));
    assert!(is_dominated_rl_action(
        &dom_st,
        &std_spec,
        ExpertAction::GreatStrides
    ));
    assert!(is_dominated_rl_action(
        &dom_st,
        &std_spec,
        ExpertAction::WasteNot
    ));
    assert!(is_dominated_rl_action(
        &dom_st,
        &std_spec,
        ExpertAction::FinalAppraisal
    ));
    assert!(is_dominated_rl_action(
        &dom_st,
        &std_spec,
        ExpertAction::TrainedEye
    ));

    // Primed allows refreshing Veneration(4) -> 6, so must NOT be flagged as dominated on Primed
    dom_st.condition = CraftCondition::Primed;
    assert!(!is_dominated_rl_action(
        &dom_st,
        &std_spec,
        ExpertAction::Veneration
    ));
    dom_st.buffs.veneration = 6;
    assert!(is_dominated_rl_action(
        &dom_st,
        &std_spec,
        ExpertAction::Veneration
    ));

    // Part D: Never return `[FinalAppraisal]` alone when every step-advancing action is a hazard
    let mut fa_only = ExpertState::initial(&std_spec);
    fa_only.step = 10;
    fa_only.durability = 5;
    fa_only.cp = 1;
    fa_only.progress = 0;
    fa_only.buffs.final_appraisal = 0;
    fa_only.buffs.careful_observation_charges = 0;
    let nf = filter_legal_actions_into(&fa_only, &std_spec, &std_ctx, None, false, &mut filtered);
    assert!(nf > 0);
    assert!(
        !(nf == 1 && filtered[0] == ExpertAction::FinalAppraisal),
        "filter_legal_actions_into must never return [FinalAppraisal] alone"
    );
}

#[test]
fn test_p0_max_steps_hard_truncation_blocks_observe_loop() {
    let spec = make_standard_markov_spec();
    let ctx = AfterstateStaticContext::from_spec(&spec, 0.25, false);
    // Artificially optimistic NNUE (v ≈ 0.98) that would otherwise keep fishing with Observe
    let mut model = AfterstateNnue::new_random(AfterstateActivation::Relu, 99);
    model.b4 = [4.0, 0.2];
    let static_acc = model.prepare_static(&ctx);

    let mut st = ExpertState::initial(&spec);
    st.step = 84;
    st.durability = 40;
    st.cp = 300;
    st.progress = spec.max_progress.saturating_sub(100);
    st.quality = 0; // Low HQ (1%) — without max_steps=85 truncation, optimistic NNUE prefers Observe/CarefulObservation!

    for mode in [
        AfterstateSearchMode::Expectimax,
        AfterstateSearchMode::AfterstateDeep,
    ] {
        let mut solver = AfterstateSolver::new(AfterstateSearchConfig {
            mode,
            budget_ms: 15,
            width: 10,
            deep_max_iters: Some(64),
            step_cost_u: 0.25,
            max_steps: 85,
            ..AfterstateSearchConfig::default()
        });
        let out = solver.solve(&model, &st, &spec, &ctx, &static_acc);
        let p_gain = ExpertSim::progress_gain(&st, &spec, out.action);
        assert!(
            st.progress.saturating_add(p_gain) >= spec.max_progress,
            "mode {:?} at step=84 (max_steps=85) must finish craft instead of choosing {:?}",
            mode,
            out.action
        );
    }
}

#[test]
fn test_p1_v21_sparse_vs_dense_parity_and_analytic_features() {
    assert_eq!(AFTERSTATE_FEATURE_DIM_V21, 296);
    assert_eq!(NNUE_PARAM_COUNT_V21, 94_626);
    const {
        assert!(
            NNUE_FP32_BYTES_V21 < 400 * 1024,
            "v2.1 296->256->64->32->2 must stay comfortably inside 512 KiB L2"
        );
    }

    let specs = [make_expert_11state_spec(), make_standard_markov_spec()];
    for act in [
        AfterstateActivation::Relu,
        AfterstateActivation::Screlu,
        AfterstateActivation::LeakyRelu,
    ] {
        let model = AfterstateNnue::new_random_v21(NNUE_H2_DIM_V21, act, 7777);
        assert_eq!(model.feature_version, AfterstateFeatureVersion::V2_1);
        assert_eq!(model.in_dim, AFTERSTATE_FEATURE_DIM_V21);
        assert_eq!(model.h2_dim, 64);

        for spec in &specs {
            let ctx = AfterstateStaticContext::from_spec(spec, 0.35, false);
            let static_acc = model.prepare_static(&ctx);

            let mut st = ExpertState::initial(spec);
            st.step = 25;
            st.durability = 35;
            st.cp = 340;
            st.progress = spec.max_progress / 2;
            st.quality = spec.max_quality * 2 / 3;
            st.buffs.inner_quiet = 7;
            st.buffs.great_strides = 2;
            st.buffs.innovation = 3;
            st.buffs.veneration = 2;

            let asv = AfterstateV2 {
                state: st,
                next_orb_mode: NextOrbMode::ForcedGood,
            };
            let dyn_f = encode_afterstate_dynamic_v21(&asv, spec, &ctx, None, 160);
            let dense = encode_afterstate_dense_v21(&asv, spec, &ctx, None, 160);

            // Verify P1 high-leverage features are populated and finite (160-step default scale)
            for &v in &dense {
                assert!(v.is_finite());
            }
            assert_eq!(craft_rl::DEFAULT_SEARCH_MAX_STEPS, 160);
            assert!((dense[OFF_V21_STEP_CLOCK] - 25.0 / 160.0).abs() < 1e-5);
            assert!((dense[OFF_V21_STEP_CLOCK + 1] - 1.0).abs() < 1e-5);
            let mut st85 = st;
            st85.step = 85;
            let dense85 = encode_afterstate_dense_v21(
                &AfterstateV2 {
                    state: st85,
                    next_orb_mode: NextOrbMode::ForcedGood,
                },
                spec,
                &ctx,
                None,
                160,
            );
            assert!((dense85[OFF_V21_STEP_CLOCK] - 85.0 / 160.0).abs() < 1e-5);
            assert!((dense85[OFF_V21_STEP_CLOCK + 1] - 1.0).abs() < 1e-5);
            assert!(dense[OFF_V21_HQ_ECONOMY] > 0.0); // ff14_hq_prob
            assert!(dense[OFF_V21_HQ_ECONOMY + 2] > 0.0); // cp_per_rem_work
            assert!(dense[OFF_V21_HQ_ECONOMY + 3] > 0.0); // missing_dur
            assert!(dense[OFF_V21_G9_FINISH] > 0.0); // can_finish_ub
            assert!(dense[OFF_V21_G10_QUALITY_UB] > 0.0); // q_ub_white ratio
            assert!(dense[OFF_V21_G10_QUALITY_UB + 5] > 0.0); // byregot_now
            assert!(dense[OFF_V21_G11_PREVIEWS] > 0.0); // BasicSynthesis preview
            assert!(dense[OFF_V21_G11_PREVIEWS + 8] > 0.0); // Byregot ratio preview
            assert!(dense[OFF_V21_G11_PREVIEWS + 9] > 0.0); // best_repair preview

            let out_sparse = model.eval_sparse(&static_acc, &dyn_f);
            let out_dense = model.eval_dense(&dense);
            assert!(
                (out_sparse.raw_v_logit - out_dense.raw_v_logit).abs() < 1e-5,
                "v2.1 {:?} sparse vs dense v_logit diff: {} vs {}",
                act,
                out_sparse.raw_v_logit,
                out_dense.raw_v_logit
            );
            assert!(
                (out_sparse.raw_s_norm - out_dense.raw_s_norm).abs() < 1e-5,
                "v2.1 {:?} sparse vs dense s_norm diff: {} vs {}",
                act,
                out_sparse.raw_s_norm,
                out_dense.raw_s_norm
            );
        }
    }
}

#[test]
fn test_p1_leaky_relu_h2_64_backward_finite_diff_gradients() {
    let spec = make_expert_11state_spec();
    let ctx = AfterstateStaticContext::from_spec(&spec, 0.4, false);
    let mut st = ExpertState::initial(&spec);
    st.step = 12;
    st.durability = 40;
    st.cp = 420;
    st.progress = 2400;
    st.quality = 6200;
    st.buffs.inner_quiet = 5;
    st.buffs.innovation = 2;
    let asv = AfterstateV2 {
        state: st,
        next_orb_mode: NextOrbMode::FreshStatic,
    };
    let dyn_f = encode_afterstate_dynamic_v21(&asv, &spec, &ctx, None, 85);
    let mut sparse = Vec::new();
    sparse.extend_from_slice(ctx.static_features.as_slice());
    sparse.extend_from_slice(dyn_f.as_slice());

    let mut model =
        AfterstateNnue::new_random_v21(NNUE_H2_DIM_V21, AfterstateActivation::LeakyRelu, 20261231);
    let target_v = 0.72f32;
    let target_s = 58.0f32;

    let cache = model.forward_train_sparse(&sparse);
    let (_, _, _, d_o0, d_o1) =
        AfterstateNnue::compute_avi_loss_and_grad(cache.out, target_v, target_s);
    let mut grads = AfterstateNnueGrads::zeros_for_model(&model);
    model.backward_accumulate_sparse(&sparse, &cache, d_o0, d_o1, &mut grads);

    let eps = 2e-3f32;
    let eval_loss = |m: &AfterstateNnue| -> f32 {
        let c = m.forward_train_sparse(&sparse);
        AfterstateNnue::compute_avi_loss_and_grad(c.out, target_v, target_s).0
    };

    // Spot-check finite differences across all 8 parameter tensors (including negative pre-activations!)
    let active_idx = usize::from(sparse[0].idx);
    for &(label, analytic, mut_ref_kind, idx) in &[
        (
            "w1",
            grads.w1[active_idx * 256 + 7],
            0usize,
            active_idx * 256 + 7,
        ),
        ("b1", grads.b1[13], 1, 13),
        ("w2", grads.w2[5 * 64 + 41], 2, 5 * 64 + 41),
        ("b2", grads.b2[41], 3, 41),
        ("w3", grads.w3[41 * 32 + 9], 4, 41 * 32 + 9),
        ("b3", grads.b3[9], 5, 9),
        ("w4", grads.w4[9 * 2], 6, 9 * 2),
        ("b4_v", grads.b4[0], 7, 0),
        ("b4_s", grads.b4[1], 7, 1),
    ] {
        fn get_mut(m: &mut AfterstateNnue, mut_ref_kind: usize, idx: usize) -> &mut f32 {
            match mut_ref_kind {
                0 => &mut m.w1[idx],
                1 => &mut m.b1[idx],
                2 => &mut m.w2[idx],
                3 => &mut m.b2[idx],
                4 => &mut m.w3[idx],
                5 => &mut m.b3[idx],
                6 => &mut m.w4[idx],
                _ => &mut m.b4[idx],
            }
        }
        let orig = *get_mut(&mut model, mut_ref_kind, idx);
        *get_mut(&mut model, mut_ref_kind, idx) = orig + eps;
        let lp = eval_loss(&model);
        *get_mut(&mut model, mut_ref_kind, idx) = orig - eps;
        let lm = eval_loss(&model);
        *get_mut(&mut model, mut_ref_kind, idx) = orig;
        let fd = (lp - lm) / (2.0 * eps);
        let diff = (analytic - fd).abs();
        let tol = 3e-3 + 2e-2 * analytic.abs().max(fd.abs());
        assert!(
            diff <= tol,
            "LeakyRelu h2=64 grad mismatch on {label}: analytic={analytic} fd={fd} diff={diff}"
        );
    }
}

#[test]
fn test_p1_axv2_v20_and_v21_coexistence_roundtrip() {
    let spec = make_expert_11state_spec();
    let ctx = AfterstateStaticContext::from_spec(&spec, 0.38, false);
    let st = ExpertState::initial(&spec);

    // 1. Legacy v2.0 (367d / h2=32 / Relu) -> writes AXV2 v1 header and reloads cleanly
    let m20 = AfterstateNnue::new_random(AfterstateActivation::Relu, 111);
    let bytes20 = m20.to_bytes().expect("serialize v2.0");
    assert_eq!(
        u32::from_le_bytes([bytes20[4], bytes20[5], bytes20[6], bytes20[7]]),
        AXV2_FORMAT_VERSION
    );
    let r20 = AfterstateNnue::from_bytes(&bytes20).expect("deserialize v2.0");
    assert_eq!(r20.feature_version, AfterstateFeatureVersion::V2_0);
    assert_eq!(r20.in_dim, AFTERSTATE_FEATURE_DIM);
    assert_eq!(r20.h2_dim, 32);
    assert_eq!(r20.activation, AfterstateActivation::Relu);

    // 2. Legacy non-pairwise v2.1 (296d / h2=64 / LeakyRelu) -> writes AXV2 v2 header
    let m21 = AfterstateNnue::new_random_with_arch(
        AfterstateFeatureVersion::V2_1,
        NNUE_H2_DIM_V21,
        AfterstateActivation::LeakyRelu,
        false,
        false,
        222,
    );
    let bytes21 = m21.to_bytes().expect("serialize v2.1");
    assert_eq!(
        u32::from_le_bytes([bytes21[4], bytes21[5], bytes21[6], bytes21[7]]),
        AXV2_FORMAT_VERSION_V21
    );
    let r21 = AfterstateNnue::from_bytes(&bytes21).expect("deserialize v2.1");
    assert_eq!(r21.feature_version, AfterstateFeatureVersion::V2_1);
    assert_eq!(r21.in_dim, AFTERSTATE_FEATURE_DIM_V21);
    assert_eq!(r21.h2_dim, 64);
    assert!(!r21.pairwise && !r21.has_condition_dueling);
    assert_eq!(r21.activation, AfterstateActivation::LeakyRelu);

    // 3. New v2.2 Pairwise + Condition-Dueling (296d -> 256 -> PW128 -> 64 -> 32 -> 2+11D) -> AXV2 v3
    let m22 = AfterstateNnue::new_random_v21(NNUE_H2_DIM_V21, AfterstateActivation::LeakyRelu, 333);
    let bytes22 = m22.to_bytes().expect("serialize v2.2");
    assert_eq!(
        u32::from_le_bytes([bytes22[4], bytes22[5], bytes22[6], bytes22[7]]),
        craft_rl::AXV2_FORMAT_VERSION_V22
    );
    let r22 = AfterstateNnue::from_bytes(&bytes22).expect("deserialize v2.2");
    assert_eq!(r22.feature_version, AfterstateFeatureVersion::V2_1);
    assert_eq!(r22.in_dim, AFTERSTATE_FEATURE_DIM_V21);
    assert_eq!(r22.h2_dim, 64);
    assert!(r22.pairwise && r22.has_condition_dueling);

    // 4. All three (v2.0, v2.1, v2.2) run seamlessly through AfterstateSolver (Expectimax & B-Deep)
    for model in [&r20, &r21, &r22] {
        let acc = model.prepare_static(&ctx);
        for mode in [
            AfterstateSearchMode::Expectimax,
            AfterstateSearchMode::AfterstateDeep,
        ] {
            let mut solver = AfterstateSolver::new(AfterstateSearchConfig {
                mode,
                budget_ms: 4,
                width: 8,
                deep_max_iters: Some(16),
                ..AfterstateSearchConfig::default()
            });
            let out = solver.solve(model, &st, &spec, &ctx, &acc);
            assert!(ExpertSim::is_legal(&st, &spec, out.action));
            assert!(out.v_craft.is_finite() && out.seconds.is_finite());
        }
    }
}
