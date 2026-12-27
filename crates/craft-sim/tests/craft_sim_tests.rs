use craft_sim::{
    CalibratedOrbModel, ConditionWeights, CraftCondition, CrafterProfile, CrafterProfileSet,
    DoHJob, ExpertAction, ExpertCombo, ExpertSim, ExpertState, OrbTransitionModel,
    STANDARD_CONDITIONS_FLAG, UtilityWeights, WATERWAY_CONDITIONS_FLAG, conditions_flag_for_rlvl,
    damaged_waterway_component_preset, ff14_hq_prob,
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

    // GoodOmen -> Good (100%), Excellent -> Poor (100%)
    assert_eq!(
        spec.conditions.next_distribution(CraftCondition::GoodOmen),
        vec![(CraftCondition::Good, 1.0)]
    );
    assert_eq!(
        spec.conditions.next_distribution(CraftCondition::Excellent),
        vec![(CraftCondition::Poor, 1.0)]
    );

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

    // Sturdy -> half durability cost rounded up, stacks with Waste Not, overridden by Trained Perfection
    s.condition = CraftCondition::Sturdy;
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
fn calibrated_orb_model_cn_live_755_and_robust_hmm_equivalence() {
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
    assert!(cw1523.tracks_sturdy_streak());
    assert!(matches!(
        cw1523.transition_model,
        OrbTransitionModel::RobustHmm { .. }
    ));
    assert_eq!(
        conditions_flag_for_rlvl(776),
        Some(WATERWAY_CONDITIONS_FLAG)
    );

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
    assert!((p0 - 0.1998).abs() < 0.005);
    assert!(p1 > 0.54 && p1 < 0.60);
    assert!(p2 > 0.24 && p2 < 0.30);
    assert!(p3 > p2);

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
    let mut buf = [(CraftCondition::Normal, 0.0f32); 10];
    for cw in [&std100, &cw1523] {
        let flen = cw.write_fresh_distribution(&mut buf);
        assert_eq!(&buf[..flen], cw.fresh_distribution().as_slice());
        for cond in [
            CraftCondition::Normal,
            CraftCondition::Good,
            CraftCondition::Excellent,
            CraftCondition::Poor,
            CraftCondition::Sturdy,
            CraftCondition::GoodOmen,
        ] {
            for streak in 0..=3u8 {
                let nlen = cw.write_next_distribution_with_streak(cond, streak, &mut buf);
                assert_eq!(
                    &buf[..nlen],
                    cw.next_distribution_with_streak(cond, streak).as_slice()
                );
            }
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
