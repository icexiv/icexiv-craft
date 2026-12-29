use craft_sim::{
    CalibratedOrbModel, ConditionWeights, CraftActionMask, CraftCondition, CrafterProfile,
    CrafterProfileSet, DoHJob, EXPERT_ACTION_COUNT, ExpertAction, ExpertCombo, ExpertSim,
    ExpertState, MATERIAL_MIRACLE_DIST, OrbTransitionModel, STANDARD_CONDITIONS_FLAG,
    UtilityWeights, WATERWAY_CONDITIONS_FLAG, conditions_flag_for_rlvl,
    damaged_waterway_component_preset, ff14_hq_prob, handle_material_preset,
};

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
fn all_expert_conditions_and_buff_mechanics() {
    let profile = owner_wvr_profile();
    let spec = damaged_waterway_component_preset(&profile);
    assert_eq!(spec.max_progress, 11250);
    assert_eq!(spec.max_quality, 31520);
    assert_eq!(spec.max_durability, 60);
    assert_eq!(spec.base_progress, 315);
    assert_eq!(spec.base_quality, 347);

    // GoodOmen -> Good (100%), Excellent -> Poor (100%), Robust -> Sturdy (100%)
    assert_eq!(
        spec.conditions.next_distribution(CraftCondition::GoodOmen),
        vec![(CraftCondition::Good, 1.0)]
    );
    assert_eq!(
        spec.conditions.next_distribution(CraftCondition::Excellent),
        vec![(CraftCondition::Poor, 1.0)]
    );
    assert_eq!(
        spec.conditions.next_distribution(CraftCondition::Robust),
        vec![(CraftCondition::Sturdy, 1.0)]
    );
    assert_eq!(CraftCondition::ALL.len(), 11);
    assert_eq!(CraftCondition::Robust.name_cn(), "强韧");
    assert_eq!(CraftCondition::Robust.conditions_flag_bit(), 1024);

    // Primed -> +2 buff duration
    let mut s = ExpertState::initial(&spec);
    s.step = 2;
    s.condition = CraftCondition::Primed;
    let out_manip = ExpertSim::apply_step(
        &s,
        &spec,
        ExpertAction::Manipulation,
        true,
        CraftCondition::Normal,
    )
    .expect("Manipulation on Primed");
    assert_eq!(out_manip.next_state.buffs.manipulation, 10);

    let out_vene = ExpertSim::apply_step(
        &s,
        &spec,
        ExpertAction::Veneration,
        true,
        CraftCondition::Normal,
    )
    .expect("Veneration on Primed");
    assert_eq!(out_vene.next_state.buffs.veneration, 6);

    let out_gs = ExpertSim::apply_step(
        &s,
        &spec,
        ExpertAction::GreatStrides,
        true,
        CraftCondition::Normal,
    )
    .expect("GreatStrides on Primed");
    assert_eq!(out_gs.next_state.buffs.great_strides, 5);

    // Pliant -> half CP cost rounded up
    s.condition = CraftCondition::Pliant;
    assert_eq!(ExpertSim::cp_cost(&s, ExpertAction::Manipulation), 48);
    assert_eq!(ExpertSim::cp_cost(&s, ExpertAction::ImmaculateMend), 56);
    assert_eq!(ExpertSim::cp_cost(&s, ExpertAction::Observe), 4);
    assert_eq!(ExpertSim::cp_cost(&s, ExpertAction::PrudentTouch), 13);

    // Sturdy & Robust -> half durability cost rounded up, stacks with Waste Not, overridden by Trained Perfection
    for cond in [CraftCondition::Sturdy, CraftCondition::Robust] {
        s.condition = cond;
        s.buffs.waste_not = 0;
        assert_eq!(ExpertSim::durability_cost(&s, ExpertAction::Groundwork), 10);
        assert_eq!(ExpertSim::durability_cost(&s, ExpertAction::BasicTouch), 5);
        assert_eq!(
            ExpertSim::durability_cost(&s, ExpertAction::PrudentTouch),
            3
        );

        s.buffs.waste_not = 4;
        assert_eq!(ExpertSim::durability_cost(&s, ExpertAction::Groundwork), 5);
        assert_eq!(ExpertSim::durability_cost(&s, ExpertAction::BasicTouch), 3);

        s.buffs.trained_perfection_active = true;
        assert_eq!(ExpertSim::durability_cost(&s, ExpertAction::Groundwork), 0);
        s.buffs.trained_perfection_active = false;
        s.buffs.waste_not = 0;
    }

    // Centered -> +25% success rate
    assert_eq!(
        ExpertAction::RapidSynthesis.success_rate(CraftCondition::Normal),
        50
    );
    assert_eq!(
        ExpertAction::RapidSynthesis.success_rate(CraftCondition::Centered),
        75
    );
    assert_eq!(
        ExpertAction::HastyTouch.success_rate(CraftCondition::Centered),
        85
    );
    assert_eq!(
        ExpertAction::DaringTouch.success_rate(CraftCondition::Centered),
        85
    );

    // Malleable -> 1.5x progress; Good -> 1.5x quality + Tricks/Precise legal
    s.condition = CraftCondition::Normal;
    let p_norm = ExpertSim::progress_gain(&s, &spec, ExpertAction::Groundwork);
    s.condition = CraftCondition::Malleable;
    assert_eq!(
        ExpertSim::progress_gain(&s, &spec, ExpertAction::Groundwork),
        p_norm * 3 / 2
    );

    s.condition = CraftCondition::Normal;
    let q_norm = ExpertSim::quality_gain(&s, &spec, ExpertAction::BasicTouch);
    s.condition = CraftCondition::Good;
    assert_eq!(
        ExpertSim::quality_gain(&s, &spec, ExpertAction::BasicTouch),
        q_norm * 3 / 2
    );
    assert!(ExpertSim::is_legal(
        &s,
        &spec,
        ExpertAction::TricksOfTheTrade
    ));
    assert!(ExpertSim::is_legal(&s, &spec, ExpertAction::PreciseTouch));
}

#[test]
fn durability_zero_breaks_before_manipulation_and_steady_hand_mechanics() {
    let profile = owner_wvr_profile();
    let mut spec = damaged_waterway_component_preset(&profile);
    spec.stellar_steady_hand_charges = 2;

    // 1. Durability reaching 0 breaks immediately BEFORE Manipulation heals +5
    let mut s = ExpertState::initial(&spec);
    s.step = 5;
    s.durability = 10;
    s.progress = 2000;
    s.cp = 300;
    s.buffs.manipulation = 5;
    let out = ExpertSim::apply_step(
        &s,
        &spec,
        ExpertAction::BasicTouch,
        true,
        CraftCondition::Normal,
    )
    .expect("BasicTouch at dur=10");
    assert_eq!(
        out.next_state.durability, 0,
        "dur=10 -> -10 must stay at 0 (broken) and NOT be revived by Manipulation"
    );
    assert!(out.next_state.is_failed(&spec));
    assert!(out.next_state.is_terminal(&spec));

    // 2. StellarSteadyHand advances step by 1, grants 3 turns, boosts success rate by +30% (capped at 100%)
    let mut s_sh = ExpertState::initial(&spec);
    s_sh.step = 2;
    assert_eq!(s_sh.steady_hand_charges, 2);
    assert_eq!(s_sh.steady_hand_left, 0);
    assert!(ExpertSim::is_legal(
        &s_sh,
        &spec,
        ExpertAction::StellarSteadyHand
    ));
    let after_sh = ExpertSim::apply_step(
        &s_sh,
        &spec,
        ExpertAction::StellarSteadyHand,
        true,
        CraftCondition::Normal,
    )
    .expect("StellarSteadyHand");
    assert_eq!(after_sh.next_state.step, 3);
    assert_eq!(after_sh.next_state.steady_hand_charges, 1);
    assert_eq!(after_sh.next_state.steady_hand_left, 3);
    assert_eq!(
        ExpertSim::success_rate(&after_sh.next_state, ExpertAction::RapidSynthesis),
        100
    );
    assert_eq!(
        ExpertSim::success_rate(&after_sh.next_state, ExpertAction::HastyTouch),
        100
    );

    // 3. Splendorous 1.75x Good bonus
    let mut splend_spec = spec.clone();
    splend_spec.splendorous_good_bonus = true;
    let mut s_good = ExpertState::initial(&splend_spec);
    s_good.step = 4;
    s_good.condition = CraftCondition::Good;
    let q_std = ExpertSim::quality_gain(&s_good, &spec, ExpertAction::PreciseTouch);
    let q_spl = ExpertSim::quality_gain(&s_good, &splend_spec, ExpertAction::PreciseTouch);
    assert!(q_spl > q_std, "splendorous Good bonus must boost quality");
}

#[test]
fn calibrated_orb_model_cn_live_755_and_11state_robust_transitions() {
    let cal = CalibratedOrbModel::cn_live_755();
    assert!(cal.enabled);

    let std100 =
        ConditionWeights::calibrated_from_conditions_flag(STANDARD_CONDITIONS_FLAG, 100, 770, &cal);
    assert!(matches!(
        std100.transition_model,
        OrbTransitionModel::StandardMarkov { .. }
    ));
    assert_eq!(
        std100.next_distribution(CraftCondition::Good),
        vec![(CraftCondition::Normal, 1.0)]
    );

    let cw1523 =
        ConditionWeights::calibrated_from_conditions_flag(WATERWAY_CONDITIONS_FLAG, 100, 776, &cal);
    assert!(matches!(
        cw1523.transition_model,
        OrbTransitionModel::LegacyIid
    ));
    assert_eq!(
        conditions_flag_for_rlvl(776),
        Some(WATERWAY_CONDITIONS_FLAG)
    );

    // Flag=1523 emits separate calibrated Sturdy (~0.1074) and Robust (~0.0924) fresh weights
    assert!((cw1523.prob_of(CraftCondition::Sturdy) - 0.1074).abs() < 0.001);
    assert!((cw1523.prob_of(CraftCondition::Robust) - 0.0924).abs() < 0.001);
    assert_eq!(cw1523.prob_of(CraftCondition::GoodOmen), 0.0);

    // Robust -> deterministic 100% Sturdy; Sturdy -> normal fresh distribution
    assert_eq!(
        cw1523.next_distribution(CraftCondition::Robust),
        vec![(CraftCondition::Sturdy, 1.0)]
    );
    assert_eq!(
        cw1523.next_distribution(CraftCondition::Sturdy),
        cw1523.fresh_distribution()
    );
    assert_eq!(
        cw1523.next_distribution(CraftCondition::Normal),
        cw1523.fresh_distribution()
    );

    // Stationary marginal accounts for Robust -> Sturdy 2-turn occupancy:
    // pi(Sturdy) + pi(Robust) == (p_S + 2*p_R) / (1 + p_R) ~= 0.2675
    let mut stat_buf = [(CraftCondition::Normal, 0.0f32); 11];
    let stat_len = cw1523.write_stationary_distribution(&mut stat_buf);
    let stat_sum: f32 = stat_buf[..stat_len].iter().map(|(_, p)| *p).sum();
    assert!((stat_sum - 1.0).abs() < 1e-5);
    let pi_s: f32 = stat_buf[..stat_len]
        .iter()
        .find(|(c, _)| *c == CraftCondition::Sturdy)
        .map(|(_, p)| *p)
        .unwrap_or(0.0);
    let pi_r: f32 = stat_buf[..stat_len]
        .iter()
        .find(|(c, _)| *c == CraftCondition::Robust)
        .map(|(_, p)| *p)
        .unwrap_or(0.0);
    assert!(((pi_s + pi_r) - (0.1074 + 2.0 * 0.0924) / (1.0 + 0.0924)).abs() < 1e-3);

    // Flags 1363 & 1491: bit 10 Robust set WITHOUT bit 5 Sturdy => p_S = 0.0, p_R > 0,
    // yet Sturdy is still legally observable as Robust's deterministic next turn!
    for flag in [1363u16, 1491u16] {
        let cw = ConditionWeights::calibrated_from_conditions_flag(flag, 100, 729, &cal);
        assert_eq!(cw.prob_of(CraftCondition::Sturdy), 0.0);
        assert!(cw.prob_of(CraftCondition::Robust) > 0.05);
        assert_eq!(
            cw.next_distribution(CraftCondition::Robust),
            vec![(CraftCondition::Sturdy, 1.0)]
        );
        assert!(CraftCondition::Robust.is_observable_under_flag(flag));
        assert!(CraftCondition::Sturdy.is_observable_under_flag(flag));
    }
    // Flag 1459: both bit 5 and bit 10 set
    let cw1459 = ConditionWeights::calibrated_from_conditions_flag(1459, 100, 757, &cal);
    assert!(cw1459.prob_of(CraftCondition::Sturdy) > 0.05);
    assert!(cw1459.prob_of(CraftCondition::Robust) > 0.05);
    assert!(!CraftCondition::GoodOmen.is_observable_under_flag(1523));

    let default_prof = CrafterProfile::default();
    assert!(!default_prof.is_specialist());
    let profile_set = CrafterProfileSet::default();
    for job in DoHJob::ALL {
        assert!(!profile_set.get(job).is_specialist());
    }
    assert!((ff14_hq_prob(0, 1000) - 0.01).abs() < 1e-6);
    assert!((ff14_hq_prob(1000, 1000) - 1.0).abs() < 1e-6);
    let _ = UtilityWeights::default();

    // Verify zero-alloc stack distribution helpers match Vec helpers bit-for-bit
    let mut buf = [(CraftCondition::Normal, 0.0f32); 11];
    for cw in [&std100, &cw1523] {
        let flen = cw.write_fresh_distribution(&mut buf);
        assert_eq!(&buf[..flen], cw.fresh_distribution().as_slice());
        for cond in CraftCondition::ALL {
            let nlen = cw.write_next_distribution(cond, &mut buf);
            assert_eq!(&buf[..nlen], cw.next_distribution(cond).as_slice());
        }
    }
}

#[test]
fn cross_level_special_buff_specialist_and_ssh_legality_boundaries() {
    let mut spec = damaged_waterway_component_preset(&owner_wvr_profile());
    spec.max_progress = 4000;
    spec.max_quality = 10000;
    spec.max_durability = 60;
    spec.max_cp = 600;
    spec.base_progress = 200;
    spec.base_quality = 200;
    spec.is_expert = true;

    // 1. Level gating at Lv50
    spec.job_level = 50;
    spec.specialist = true;
    spec.manipulation_unlocked = true;
    spec.stellar_steady_hand_charges = 2;
    let st50 = ExpertState::initial(&spec);
    assert!(!st50.buffs.trained_perfection_available);
    assert!(!st50.buffs.heart_and_soul_available);
    assert!(!st50.buffs.quick_innovation_available);
    assert_eq!(st50.buffs.careful_observation_charges, 0);
    for act in [
        ExpertAction::MuscleMemory,
        ExpertAction::CarefulObservation,
        ExpertAction::Manipulation,
        ExpertAction::Groundwork,
        ExpertAction::HeartAndSoul,
        ExpertAction::TrainedFinesse,
        ExpertAction::StellarSteadyHand,
        ExpertAction::DaringTouch,
        ExpertAction::QuickInnovation,
        ExpertAction::ImmaculateMend,
        ExpertAction::TrainedPerfection,
    ] {
        assert!(
            !ExpertSim::is_legal(&st50, &spec, act),
            "Lv50 must reject {act:?}"
        );
    }

    // 2. Lv100 non-specialist & no Manipulation & no SSH charges
    spec.job_level = 100;
    spec.specialist = false;
    spec.manipulation_unlocked = false;
    spec.stellar_steady_hand_charges = 0;
    let mut st100 = ExpertState::initial(&spec);
    st100.step = 2;
    assert!(st100.buffs.trained_perfection_available);
    assert!(!ExpertSim::is_legal(
        &st100,
        &spec,
        ExpertAction::Manipulation
    ));
    assert!(!ExpertSim::is_legal(
        &st100,
        &spec,
        ExpertAction::MuscleMemory
    ));
    assert!(!ExpertSim::is_legal(&st100, &spec, ExpertAction::Reflect));
    assert!(!ExpertSim::is_legal(
        &st100,
        &spec,
        ExpertAction::HeartAndSoul
    ));
    assert!(!ExpertSim::is_legal(
        &st100,
        &spec,
        ExpertAction::QuickInnovation
    ));
    assert!(!ExpertSim::is_legal(
        &st100,
        &spec,
        ExpertAction::CarefulObservation
    ));
    assert!(!ExpertSim::is_legal(
        &st100,
        &spec,
        ExpertAction::StellarSteadyHand
    ));

    // 3. Buff mutual exclusions & preconditions
    spec.specialist = true;
    spec.stellar_steady_hand_charges = 1;
    let mut st_b = ExpertState::initial(&spec);
    st_b.step = 4;
    st_b.buffs.waste_not = 2;
    st_b.buffs.expedience = true;
    st_b.buffs.innovation = 2;
    st_b.buffs.inner_quiet = 0;
    st_b.buffs.combo = ExpertCombo::None;
    assert!(!ExpertSim::is_legal(
        &st_b,
        &spec,
        ExpertAction::PrudentTouch
    ));
    assert!(!ExpertSim::is_legal(
        &st_b,
        &spec,
        ExpertAction::PrudentSynthesis
    ));
    assert!(!ExpertSim::is_legal(&st_b, &spec, ExpertAction::HastyTouch));
    assert!(ExpertSim::is_legal(&st_b, &spec, ExpertAction::DaringTouch));
    assert!(!ExpertSim::is_legal(
        &st_b,
        &spec,
        ExpertAction::ByregotsBlessing
    ));
    assert!(!ExpertSim::is_legal(
        &st_b,
        &spec,
        ExpertAction::TrainedFinesse
    ));
    assert!(!ExpertSim::is_legal(
        &st_b,
        &spec,
        ExpertAction::RefinedTouch
    ));
    assert!(!ExpertSim::is_legal(
        &st_b,
        &spec,
        ExpertAction::QuickInnovation
    ));
    assert!(ExpertSim::is_legal(
        &st_b,
        &spec,
        ExpertAction::StellarSteadyHand
    ));

    st_b.buffs.innovation = 0;
    st_b.buffs.inner_quiet = 10;
    st_b.buffs.combo = ExpertCombo::BasicTouch;
    st_b.buffs.heart_and_soul_active = true;
    assert!(ExpertSim::is_legal(
        &st_b,
        &spec,
        ExpertAction::QuickInnovation
    ));
    assert!(ExpertSim::is_legal(
        &st_b,
        &spec,
        ExpertAction::TrainedFinesse
    ));
    assert!(ExpertSim::is_legal(
        &st_b,
        &spec,
        ExpertAction::RefinedTouch
    ));
    assert!(ExpertSim::is_legal(
        &st_b,
        &spec,
        ExpertAction::IntensiveSynthesis
    ));
    assert!(ExpertSim::is_legal(
        &st_b,
        &spec,
        ExpertAction::PreciseTouch
    ));
    assert!(ExpertSim::is_legal(
        &st_b,
        &spec,
        ExpertAction::TricksOfTheTrade
    ));
}

#[test]
fn failed_progress_and_quality_actions_preserve_muscle_memory_and_great_strides() {
    let spec = damaged_waterway_component_preset(&owner_wvr_profile());
    let mut base = ExpertState::initial(&spec);
    base.step = 2;

    // 1. RapidSynthesis failure preserves MuscleMemory and only decrements it by 1 at turn end.
    let mut mm_state = base;
    mm_state.buffs.muscle_memory = 5;
    let rapid_fail = ExpertSim::apply_step(
        &mm_state,
        &spec,
        ExpertAction::RapidSynthesis,
        false,
        CraftCondition::Normal,
    )
    .expect("failed RapidSynthesis must be legal");
    assert_eq!(rapid_fail.progress_gain, 0);
    assert_eq!(rapid_fail.next_state.buffs.muscle_memory, 4);

    let mut mm_last_turn = base;
    mm_last_turn.buffs.muscle_memory = 1;
    let rapid_fail_last = ExpertSim::apply_step(
        &mm_last_turn,
        &spec,
        ExpertAction::RapidSynthesis,
        false,
        CraftCondition::Normal,
    )
    .expect("failed RapidSynthesis on last turn of MuscleMemory");
    assert_eq!(rapid_fail_last.next_state.buffs.muscle_memory, 0);

    // Succeeded RapidSynthesis clears MuscleMemory immediately.
    let rapid_ok = ExpertSim::apply_step(
        &mm_state,
        &spec,
        ExpertAction::RapidSynthesis,
        true,
        CraftCondition::Normal,
    )
    .expect("succeeded RapidSynthesis must be legal");
    assert!(rapid_ok.progress_gain > 0);
    assert_eq!(rapid_ok.next_state.buffs.muscle_memory, 0);

    // 2. HastyTouch failure preserves GreatStrides and only decrements it by 1 at turn end.
    let mut gs_state = base;
    gs_state.buffs.great_strides = 3;
    let hasty_fail = ExpertSim::apply_step(
        &gs_state,
        &spec,
        ExpertAction::HastyTouch,
        false,
        CraftCondition::Normal,
    )
    .expect("failed HastyTouch must be legal");
    assert_eq!(hasty_fail.quality_gain, 0);
    assert_eq!(hasty_fail.next_state.buffs.great_strides, 2);

    // Succeeded HastyTouch clears GreatStrides immediately.
    let hasty_ok = ExpertSim::apply_step(
        &gs_state,
        &spec,
        ExpertAction::HastyTouch,
        true,
        CraftCondition::Normal,
    )
    .expect("succeeded HastyTouch must be legal");
    assert!(hasty_ok.quality_gain > 0);
    assert_eq!(hasty_ok.next_state.buffs.great_strides, 0);

    // 3. DaringTouch failure preserves GreatStrides and only decrements it by 1 at turn end.
    let mut daring_state = base;
    daring_state.buffs.great_strides = 3;
    daring_state.buffs.expedience = true;
    let daring_fail = ExpertSim::apply_step(
        &daring_state,
        &spec,
        ExpertAction::DaringTouch,
        false,
        CraftCondition::Normal,
    )
    .expect("failed DaringTouch must be legal");
    assert_eq!(daring_fail.quality_gain, 0);
    assert_eq!(daring_fail.next_state.buffs.great_strides, 2);
    assert!(!daring_fail.next_state.buffs.expedience);

    // Succeeded DaringTouch clears GreatStrides immediately.
    let daring_ok = ExpertSim::apply_step(
        &daring_state,
        &spec,
        ExpertAction::DaringTouch,
        true,
        CraftCondition::Normal,
    )
    .expect("succeeded DaringTouch must be legal");
    assert!(daring_ok.quality_gain > 0);
    assert_eq!(daring_ok.next_state.buffs.great_strides, 0);
}

#[test]
fn all_38_actions_append_only_indices_and_canonical_name_roundtrip_locked() {
    const EXPECTED: [(u32, ExpertAction, &str); 38] = [
        (0, ExpertAction::MuscleMemory, "MuscleMemory"),
        (1, ExpertAction::Reflect, "Reflect"),
        (2, ExpertAction::BasicSynthesis, "BasicSynthesis"),
        (3, ExpertAction::CarefulSynthesis, "CarefulSynthesis"),
        (4, ExpertAction::Groundwork, "Groundwork"),
        (5, ExpertAction::RapidSynthesis, "RapidSynthesis"),
        (6, ExpertAction::IntensiveSynthesis, "IntensiveSynthesis"),
        (7, ExpertAction::PrudentSynthesis, "PrudentSynthesis"),
        (8, ExpertAction::BasicTouch, "BasicTouch"),
        (9, ExpertAction::StandardTouch, "StandardTouch"),
        (10, ExpertAction::AdvancedTouch, "AdvancedTouch"),
        (11, ExpertAction::PrudentTouch, "PrudentTouch"),
        (12, ExpertAction::PreparatoryTouch, "PreparatoryTouch"),
        (13, ExpertAction::HastyTouch, "HastyTouch"),
        (14, ExpertAction::DaringTouch, "DaringTouch"),
        (15, ExpertAction::PreciseTouch, "PreciseTouch"),
        (16, ExpertAction::RefinedTouch, "RefinedTouch"),
        (17, ExpertAction::ByregotsBlessing, "ByregotsBlessing"),
        (18, ExpertAction::TrainedFinesse, "TrainedFinesse"),
        (19, ExpertAction::DelicateSynthesis, "DelicateSynthesis"),
        (20, ExpertAction::Veneration, "Veneration"),
        (21, ExpertAction::Innovation, "Innovation"),
        (22, ExpertAction::GreatStrides, "GreatStrides"),
        (23, ExpertAction::Manipulation, "Manipulation"),
        (24, ExpertAction::WasteNot, "WasteNot"),
        (25, ExpertAction::WasteNot2, "WasteNot2"),
        (26, ExpertAction::MasterMend, "MasterMend"),
        (27, ExpertAction::ImmaculateMend, "ImmaculateMend"),
        (28, ExpertAction::Observe, "Observe"),
        (29, ExpertAction::TricksOfTheTrade, "TricksOfTheTrade"),
        (30, ExpertAction::HeartAndSoul, "HeartAndSoul"),
        (31, ExpertAction::CarefulObservation, "CarefulObservation"),
        (32, ExpertAction::TrainedPerfection, "TrainedPerfection"),
        (33, ExpertAction::QuickInnovation, "QuickInnovation"),
        (34, ExpertAction::StellarSteadyHand, "StellarSteadyHand"),
        (35, ExpertAction::FinalAppraisal, "FinalAppraisal"),
        (36, ExpertAction::TrainedEye, "TrainedEye"),
        (37, ExpertAction::MaterialMiracle, "MaterialMiracle"),
    ];

    assert_eq!(EXPERT_ACTION_COUNT, 38);
    assert_eq!(ExpertAction::ALL.len(), 38);
    assert_eq!(CraftActionMask::all().count(), 38);

    for (idx, action, canonical) in EXPECTED {
        assert_eq!(ExpertAction::ALL[idx as usize], action);
        assert_eq!(action.bit_index(), idx);
        assert_eq!(action.canonical_name(), canonical);
        assert_eq!(ExpertAction::from_canonical_name(canonical), Some(action));
    }
    assert_eq!(ExpertAction::from_canonical_name("UnknownAction"), None);
    assert_eq!(ExpertAction::from_canonical_name(""), None);
}

#[test]
fn final_appraisal_rules_primed_clamping_and_zero_durability_break() {
    let mut spec = damaged_waterway_component_preset(&owner_wvr_profile());
    spec.max_progress = 1000;
    spec.base_progress = 600;
    spec.job_level = 41;

    // Level 41 cannot use FinalAppraisal (requires Lv42)
    let st_low = ExpertState::initial(&spec);
    assert!(!ExpertSim::is_legal(
        &st_low,
        &spec,
        ExpertAction::FinalAppraisal
    ));

    spec.job_level = 100;
    let mut st = ExpertState::initial(&spec);
    st.step = 2;
    st.buffs.combo = ExpertCombo::BasicTouch;
    st.condition = CraftCondition::Pliant;
    assert_eq!(ExpertSim::cp_cost(&st, ExpertAction::FinalAppraisal), 1);
    assert_eq!(
        ExpertSim::durability_cost(&st, ExpertAction::FinalAppraisal),
        0
    );
    assert!(!ExpertAction::FinalAppraisal.advances_step());
    assert!(!ExpertAction::FinalAppraisal.rolls_condition());
    assert_eq!(ExpertAction::FinalAppraisal.animation_seconds(), 2);

    // Primed gives 7 turns, does not advance step or roll condition, clears combo
    st.condition = CraftCondition::Primed;
    let cp_before = st.cp;
    let out_fa = ExpertSim::apply_step(
        &st,
        &spec,
        ExpertAction::FinalAppraisal,
        true,
        CraftCondition::Good,
    )
    .expect("FinalAppraisal legal");
    assert_eq!(out_fa.next_state.step, 2);
    assert_eq!(out_fa.next_state.cp, cp_before - 1);
    assert_eq!(out_fa.next_state.condition, CraftCondition::Primed);
    assert_eq!(out_fa.next_state.buffs.final_appraisal, 7);
    assert_eq!(out_fa.next_state.buffs.combo, ExpertCombo::None);

    // Advancing step without overflow ticks final_appraisal down by 1
    let out_obs = ExpertSim::apply_step(
        &out_fa.next_state,
        &spec,
        ExpertAction::Observe,
        true,
        CraftCondition::Normal,
    )
    .expect("Observe legal");
    assert_eq!(out_obs.next_state.buffs.final_appraisal, 6);

    // Progress overflow clamps to max_progress - 1 and immediately consumes buff
    let mut near_done = out_obs.next_state;
    near_done.progress = 500;
    near_done.durability = 20;
    let out_clamp = ExpertSim::apply_step(
        &near_done,
        &spec,
        ExpertAction::BasicSynthesis,
        true,
        CraftCondition::Normal,
    )
    .expect("BasicSynthesis legal");
    assert_eq!(out_clamp.next_state.progress, 999);
    assert_eq!(out_clamp.next_state.buffs.final_appraisal, 0);
    assert!(!out_clamp.next_state.is_completed(&spec));
    assert!(!out_clamp.next_state.is_failed(&spec));

    // Same-turn durability == 0 with FinalAppraisal clamp still breaks the craft
    let mut lethal_fa = near_done;
    lethal_fa.durability = 10;
    let out_break = ExpertSim::apply_step(
        &lethal_fa,
        &spec,
        ExpertAction::BasicSynthesis,
        true,
        CraftCondition::Normal,
    )
    .expect("BasicSynthesis legal");
    assert_eq!(out_break.next_state.progress, 999);
    assert_eq!(out_break.next_state.durability, 0);
    assert_eq!(out_break.next_state.buffs.final_appraisal, 0);
    assert!(out_break.next_state.is_failed(&spec));
    assert!(out_break.next_state.is_terminal(&spec));
}

#[test]
fn trained_eye_rules_zero_inner_quiet_and_preserves_trained_perfection() {
    let mut spec = handle_material_preset(&owner_wvr_profile());
    spec.is_expert = false;
    spec.job_level = 90;
    spec.recipe_job_level = 80;
    spec.max_quality = 14204;

    let mut st = ExpertState::initial(&spec);
    assert_eq!(ExpertSim::cp_cost(&st, ExpertAction::TrainedEye), 250);
    st.condition = CraftCondition::Pliant;
    assert_eq!(ExpertSim::cp_cost(&st, ExpertAction::TrainedEye), 125);
    st.condition = CraftCondition::Normal;
    assert_eq!(ExpertSim::durability_cost(&st, ExpertAction::TrainedEye), 0);
    assert!(ExpertAction::TrainedEye.advances_step());
    assert!(ExpertAction::TrainedEye.rolls_condition());
    assert_eq!(ExpertAction::TrainedEye.animation_seconds(), 3);

    // Legal when step == 1 && !is_expert && job_level >= 80 && job_level >= recipe_job_level + 10
    assert!(ExpertSim::is_legal(&st, &spec, ExpertAction::TrainedEye));

    // Illegal if recipe_job_level == 0 (unknown legacy snapshot/config default must NOT falsely unlock TrainedEye)
    let mut spec_unknown_lv = spec.clone();
    spec_unknown_lv.recipe_job_level = 0;
    assert!(!ExpertSim::is_legal(
        &st,
        &spec_unknown_lv,
        ExpertAction::TrainedEye
    ));

    // Illegal if level diff < 10
    let mut spec_close = spec.clone();
    spec_close.recipe_job_level = 81;
    assert!(!ExpertSim::is_legal(
        &st,
        &spec_close,
        ExpertAction::TrainedEye
    ));

    // Illegal on expert recipe
    let mut spec_exp = spec.clone();
    spec_exp.is_expert = true;
    assert!(!ExpertSim::is_legal(
        &st,
        &spec_exp,
        ExpertAction::TrainedEye
    ));

    // Illegal after step 1
    let mut st_step2 = st;
    st_step2.step = 2;
    assert!(!ExpertSim::is_legal(
        &st_step2,
        &spec,
        ExpertAction::TrainedEye
    ));

    // Execute TrainedEye with TrainedPerfection active: quality=max, inner_quiet stays 0, TP preserved!
    st.buffs.trained_perfection_active = true;
    st.buffs.combo = ExpertCombo::BasicTouch;
    let out = ExpertSim::apply_step(
        &st,
        &spec,
        ExpertAction::TrainedEye,
        true,
        CraftCondition::Good,
    )
    .expect("TrainedEye must succeed");
    assert_eq!(out.next_state.step, 2);
    assert_eq!(out.next_state.quality, spec.max_quality);
    assert_eq!(
        out.next_state.buffs.inner_quiet, 0,
        "TrainedEye must NEVER add InnerQuiet"
    );
    assert!(
        out.next_state.buffs.trained_perfection_active,
        "TrainedEye (0 dur) must NOT consume TrainedPerfection"
    );
    assert_eq!(out.next_state.buffs.combo, ExpertCombo::None);
    assert_eq!(out.next_state.condition, CraftCondition::Good);
}

#[test]
fn material_miracle_timer_6orb_distribution_and_zero_heap_stack_writer() {
    let mut spec = damaged_waterway_component_preset(&owner_wvr_profile());
    spec.material_miracle_charges = 2;
    let mut st = ExpertState::initial(&spec);
    st.step = 3;
    st.condition = CraftCondition::Robust;
    st.buffs.combo = ExpertCombo::BasicTouch;

    assert!(ExpertSim::is_legal(
        &st,
        &spec,
        ExpertAction::MaterialMiracle
    ));
    assert_eq!(ExpertSim::cp_cost(&st, ExpertAction::MaterialMiracle), 0);
    assert!(!ExpertAction::MaterialMiracle.advances_step());
    assert!(ExpertAction::MaterialMiracle.rolls_condition());
    assert_eq!(ExpertAction::MaterialMiracle.animation_seconds(), 2);

    // Zero-heap stack writer emits exact 6-orb MATERIAL_MIRACLE_DIST (overriding Robust -> Sturdy)
    let mut buf = [(CraftCondition::Normal, 0.0f32); 11];
    let n = spec.conditions.write_action_condition_distribution(
        &st,
        ExpertAction::MaterialMiracle,
        &mut buf,
    );
    assert_eq!(n, 6);
    assert_eq!(&buf[..n], &MATERIAL_MIRACLE_DIST);
    let n2 = spec.conditions.write_next_distribution_with_miracle(
        CraftCondition::Robust,
        true,
        &mut buf,
    );
    assert_eq!(n2, 6);
    assert_eq!(&buf[..n2], &MATERIAL_MIRACLE_DIST);

    // Cast MaterialMiracle: charges 2->1, left=45, step unchanged, combo cleared
    let out_mm = ExpertSim::apply_step(
        &st,
        &spec,
        ExpertAction::MaterialMiracle,
        true,
        CraftCondition::Sturdy,
    )
    .expect("MaterialMiracle legal");
    assert_eq!(out_mm.next_state.step, 3);
    assert_eq!(out_mm.next_state.material_miracle_charges, 1);
    assert_eq!(out_mm.next_state.material_miracle_left, 45);
    assert_eq!(out_mm.next_state.buffs.combo, ExpertCombo::None);
    assert_eq!(out_mm.next_state.condition, CraftCondition::Sturdy);

    // Cannot recast while active (left > 0)
    assert!(!ExpertSim::is_legal(
        &out_mm.next_state,
        &spec,
        ExpertAction::MaterialMiracle
    ));

    // Buff action ticks -2s, synthesis action ticks -3s
    let out_ven = ExpertSim::apply_step(
        &out_mm.next_state,
        &spec,
        ExpertAction::Veneration,
        true,
        CraftCondition::Sturdy,
    )
    .expect("Veneration legal");
    assert_eq!(out_ven.next_state.material_miracle_left, 43);

    let out_syn = ExpertSim::apply_step(
        &out_ven.next_state,
        &spec,
        ExpertAction::BasicSynthesis,
        true,
        CraftCondition::Sturdy,
    )
    .expect("BasicSynthesis legal");
    assert_eq!(out_syn.next_state.material_miracle_left, 40);

    // While active, write_action_condition_distribution for advancing action uses 6-orb miracle dist
    let n3 = spec.conditions.write_action_condition_distribution(
        &out_syn.next_state,
        ExpertAction::BasicTouch,
        &mut buf,
    );
    assert_eq!(n3, 6);
    assert_eq!(&buf[..n3], &MATERIAL_MIRACLE_DIST);
}
