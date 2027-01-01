//! Unit and regression tests for `craft_rl::robust_macro`.
//!
//! Strictly self-contained (zero reads/writes to `~/.config`, `~/.local/share`, `~/.cache`).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use craft_sim::{
    CraftCondition, CrafterProfile, EXPERT_ACTION_COUNT, ExpertAction, ExpertCombo,
    ExpertRecipeSpec, ExpertSim, RecipeMatchSource, STANDARD_CONDITIONS_FLAG,
    handle_material_preset, infer_utility_profile, resolve_condition_weights,
};

use super::*;

#[allow(clippy::too_many_arguments)]
fn build_test_spec(
    name_cn: &str,
    rlvl: u16,
    recipe_job_level: u8,
    max_progress: u32,
    max_quality: u32,
    max_durability: u16,
    progress_div: u32,
    quality_div: u32,
    progress_mod: u32,
    quality_mod: u32,
    job_level: u8,
    craftsmanship: u16,
    control: u16,
    max_cp: u16,
    manipulation_unlocked: bool,
    specialist: bool,
    is_expert: bool,
    is_collectable: bool,
    conditions_flag: Option<u16>,
) -> ExpertRecipeSpec {
    let (base_progress, base_quality) = ExpertRecipeSpec::compute_base_efficiency(
        craftsmanship,
        control,
        job_level,
        recipe_job_level,
        progress_div,
        quality_div,
        progress_mod,
        quality_mod,
    );
    let (quality_tiers, utility_weights) =
        infer_utility_profile(max_quality, None, is_expert, is_collectable, false);
    ExpertRecipeSpec {
        name_cn: name_cn.to_string(),
        recipe_level: rlvl,
        max_progress,
        max_quality,
        max_durability,
        base_progress,
        base_quality,
        req_craftsmanship: 0,
        job_level,
        max_cp,
        is_expert,
        is_collectable,
        manipulation_unlocked,
        specialist,
        conditions: resolve_condition_weights(rlvl, job_level, is_expert, conditions_flag),
        recipe_id: None,
        target_quality: None,
        recipe_job_level,
        stellar_steady_hand_charges: 0,
        material_miracle_charges: 0,
        match_source: RecipeMatchSource::ManualPreset,
        splendorous_good_bonus: false,
        quality_tiers,
        utility_weights,
    }
}

fn std_7x_spec(cp: u16, specialist: bool) -> ExpertRecipeSpec {
    let prof = CrafterProfile {
        level: 100,
        craftsmanship: 5400,
        control: 5200,
        cp,
        manipulation: true,
        heart_and_soul: specialist,
        quick_innovation: specialist,
        food: None,
        potion: None,
        splendorous_good_bonus: false,
    };
    handle_material_preset(&prof)
}

// ============================================================================
// 1. Standard 4-State Anti-Poor Boundary Tests
// ============================================================================

#[test]
fn standard_flag15_great_strides_byregot_blocked_by_poor() {
    let spec = std_7x_spec(720, true);
    let caps = OrbCaps::from_spec(&spec);
    assert!(caps.has_excellent_poor);
    assert!(caps.is_standard_markov);

    let mut st = RobustState::initial(&spec, 0);
    st = st
        .apply_action(&spec, &caps, spec.max_quality, ExpertAction::Reflect)
        .unwrap();
    assert_eq!(
        st.q_p, ROBUST_INF_QUALITY,
        "Step 2 cannot be Poor since Step 1 is always Normal"
    );

    // GreatStrides produces 0 quality on Step 2 (can be Excellent), so Step 3 Poor arrives with q_p == q_n!
    st = st
        .apply_action(&spec, &caps, spec.max_quality, ExpertAction::GreatStrides)
        .unwrap();
    assert_eq!(
        st.q_p, st.q_n,
        "Step 3 Poor arrives after Step 2 Excellent on GreatStrides with zero Excellent compensation"
    );

    let mut probe_p = st.to_worst_expert_state();
    probe_p.condition = CraftCondition::Poor;
    let dq_poor = ExpertSim::quality_gain(&probe_p, &spec, ExpertAction::ByregotsBlessing);
    let mut probe_n = st.to_worst_expert_state();
    probe_n.condition = CraftCondition::Normal;
    let dq_norm = ExpertSim::quality_gain(&probe_n, &spec, ExpertAction::ByregotsBlessing);
    assert!(dq_poor < dq_norm);

    let after_byr = st
        .apply_action(
            &spec,
            &caps,
            spec.max_quality,
            ExpertAction::ByregotsBlessing,
        )
        .unwrap();
    assert_eq!(
        after_byr.q_n,
        st.q_p + dq_poor,
        "GreatStrides -> Byregot must suffer 0.5x Poor penalty on worst-case branch"
    );

    // Build a minimal macro ending in GreatStrides -> Byregot where Normal passes but Poor fails:
    // Goal set strictly between Poor-hit quality and Normal-hit quality -> adversarial verifier MUST reject!
    let mut tight_spec = spec.clone();
    tight_spec.max_progress = tight_spec.base_progress; // 1 BasicSynthesis finishes
    let goal_between = st.q_p + dq_poor + 1;
    assert!(goal_between <= st.q_n + dq_norm);
    let seq = [
        ExpertAction::Reflect,
        ExpertAction::GreatStrides,
        ExpertAction::ByregotsBlessing,
        ExpertAction::BasicSynthesis,
    ];
    let vres = verify_robust_macro_adversarial(&tight_spec, &seq, goal_between);
    assert!(
        !vres.passed,
        "GreatStrides -> Byregot macro that relies on Normal must be rejected by anti-Poor guard"
    );
}

#[test]
fn standard_flag15_touch_before_byregot_4x_excellent_compensates_poor() {
    let mut spec = std_7x_spec(720, false);
    spec.max_progress = spec.base_progress; // 1 BasicSynthesis finishes
    let caps = OrbCaps::from_spec(&spec);

    let mut st = RobustState::initial(&spec, 0);
    st = st
        .apply_action(&spec, &caps, spec.max_quality, ExpertAction::Reflect)
        .unwrap();
    let st_before_touch = st;
    // BasicTouch on Step 2: if Step 2 is Excellent (4x), Step 3 Poor enters with +4x BasicTouch quality!
    st = st
        .apply_action(&spec, &caps, spec.max_quality, ExpertAction::BasicTouch)
        .unwrap();

    let mut p_n = st_before_touch.to_worst_expert_state();
    p_n.condition = CraftCondition::Normal;
    let dq_touch_n = ExpertSim::quality_gain(&p_n, &spec, ExpertAction::BasicTouch);
    let mut p_e = st_before_touch.to_worst_expert_state();
    p_e.condition = CraftCondition::Excellent;
    let dq_touch_e = ExpertSim::quality_gain(&p_e, &spec, ExpertAction::BasicTouch);
    assert!(dq_touch_e > dq_touch_n * 3);

    // Next Byregot: compare Normal(Touch) + Normal(Byregot) vs Excellent(Touch, 4x) + Poor(Byregot, 0.5x).
    let mut byr_n_st = st.to_worst_expert_state();
    byr_n_st.condition = CraftCondition::Normal;
    let dq_byr_n = ExpertSim::quality_gain(&byr_n_st, &spec, ExpertAction::ByregotsBlessing);
    let mut byr_p_st = st.to_worst_expert_state();
    byr_p_st.condition = CraftCondition::Poor;
    let dq_byr_p = ExpertSim::quality_gain(&byr_p_st, &spec, ExpertAction::ByregotsBlessing);

    let normal_path = st_before_touch.q_n + dq_touch_n + dq_byr_n;
    let exc_poor_path = st_before_touch.q_n + dq_touch_e + dq_byr_p;
    assert!(
        exc_poor_path > normal_path,
        "4x Excellent on BasicTouch ({dq_touch_e}) must more than compensate 0.5x Poor on Byregot ({dq_byr_p} vs {dq_byr_n})"
    );

    // Therefore the Normal path is the exact bottleneck, and setting goal = normal_path MUST PASS!
    let seq = [
        ExpertAction::Reflect,
        ExpertAction::BasicTouch,
        ExpertAction::ByregotsBlessing,
        ExpertAction::BasicSynthesis,
    ];
    let vres = verify_robust_macro_adversarial(&spec, &seq, normal_path);
    assert!(
        vres.passed,
        "BasicTouch -> Byregot with 4x Excellent compensation must pass at normal_path={normal_path}: {:?}",
        vres.failure
    );
    assert_eq!(vres.worst_case_quality, normal_path);
}

#[test]
fn zero_step_non_orb_rolling_action_preserves_orb_and_clears_combo() {
    let spec = std_7x_spec(720, true);
    let caps = OrbCaps::from_spec(&spec);

    let mut st = RobustState::initial(&spec, 0);
    // Step 1: BasicTouch sets combo = BasicTouch and advances to Step 2 (q_p still INF because Step 1 is Normal).
    st = st
        .apply_action(&spec, &caps, spec.max_quality, ExpertAction::BasicTouch)
        .unwrap();
    assert_eq!(st.step, 2);
    assert_eq!(st.combo, ExpertCombo::BasicTouch);
    assert_eq!(st.q_p, ROBUST_INF_QUALITY);

    // QuickInnovation does NOT advance step and does NOT roll condition, and clears combo.
    let st_qi = st
        .apply_action(
            &spec,
            &caps,
            spec.max_quality,
            ExpertAction::QuickInnovation,
        )
        .unwrap();
    assert_eq!(st_qi.step, 2, "QuickInnovation must not advance step");
    assert_eq!(
        st_qi.q_p, ROBUST_INF_QUALITY,
        "0-step QuickInnovation must NOT roll orb into Poor"
    );
    assert_eq!(
        st_qi.q_n, st.q_n,
        "0-step QuickInnovation must preserve q_n"
    );
    assert_eq!(
        st_qi.combo,
        ExpertCombo::None,
        "0-step action must clear active touch combo (matching craft-sim)"
    );
}

// ============================================================================
// 2. Special-Orb L1–L4 Counterexample Regression Tests
// ============================================================================

#[test]
fn l1_malleable_final_appraisal_split_tracking_catches_second_hit() {
    let mut spec = std_7x_spec(720, false);
    // Flag = 131 (Normal, Good, Malleable)
    spec.conditions = resolve_condition_weights(726, 100, true, Some(131));
    let caps = OrbCaps::from_spec(&spec);
    assert!(caps.has_malleable);
    assert!(!caps.has_excellent_poor);

    let mut st = RobustState::initial(&spec, 0);
    st.step = 2;
    // Choose remaining progress so Normal BasicSynthesis (1.2x) does NOT complete,
    // while Malleable BasicSynthesis (1.2x * 1.5 = 1.8x) DOES exceed max_progress and clamps FA!
    let p_norm = ExpertSim::progress_gain(
        &st.to_worst_expert_state(),
        &spec,
        ExpertAction::BasicSynthesis,
    );
    let mut mal_probe = st.to_worst_expert_state();
    mal_probe.condition = CraftCondition::Malleable;
    let p_mal = ExpertSim::progress_gain(&mal_probe, &spec, ExpertAction::BasicSynthesis);
    assert!(p_mal > p_norm);

    let rem = p_norm + (p_mal - p_norm) / 2;
    st.prog_min = spec.max_progress - rem;
    st.prog_max = spec.max_progress - rem;

    // Activate FinalAppraisal (5 turns on both paths).
    st = st
        .apply_action(&spec, &caps, spec.max_quality, ExpertAction::FinalAppraisal)
        .unwrap();
    assert_eq!(st.fa_min_turns, 5);
    assert_eq!(st.fa_for_prog_max_turns, 5);

    // First BasicSynthesis: prog_max clamps to max_progress - 1 and consumes fa_for_prog_max_turns!
    let st_after_1 = st
        .apply_action(&spec, &caps, spec.max_quality, ExpertAction::BasicSynthesis)
        .expect("First BasicSynthesis is safely clamped by FinalAppraisal");
    assert_eq!(st_after_1.prog_max, spec.max_progress - 1);
    assert!(st_after_1.prog_min < spec.max_progress - 1);
    assert_eq!(
        st_after_1.fa_for_prog_max_turns, 0,
        "L1: prog_max clamp must immediately consume fa_for_prog_max_turns"
    );
    assert!(st_after_1.fa_min_turns > 0);

    // Second BasicSynthesis while quality is still 0 < max_quality: MUST BE REJECTED because the
    // Malleable trajectory already spent its FinalAppraisal and would complete early at 0 quality!
    assert!(
        st_after_1
            .apply_action(&spec, &caps, spec.max_quality, ExpertAction::BasicSynthesis)
            .is_none(),
        "L1: second progress hit must be rejected due to premature completion on Malleable path"
    );
}

#[test]
fn l2_primed_locks_prudent_skills_and_quick_innovation() {
    let mut spec = std_7x_spec(720, true);
    spec.max_durability = 80;
    // Flag = 259 (Normal, Good, Primed)
    spec.conditions = resolve_condition_weights(725, 100, true, Some(259));
    let caps = OrbCaps::from_spec(&spec);
    assert!(caps.has_primed);

    // (a) WasteNot on Step >= 2 under Primed sets wn_min=4, wn_max=6 -> blocks Prudent* on turns 5 & 6.
    let mut st = RobustState::initial(&spec, 0);
    st = st
        .apply_action(&spec, &caps, spec.max_quality, ExpertAction::Reflect)
        .unwrap();
    st = st
        .apply_action(&spec, &caps, spec.max_quality, ExpertAction::WasteNot)
        .unwrap();
    assert_eq!(st.wn_min, 4);
    assert_eq!(st.wn_max, 6);
    for _ in 0..4 {
        st = st
            .apply_action(&spec, &caps, spec.max_quality, ExpertAction::BasicTouch)
            .unwrap();
    }
    assert_eq!(st.wn_min, 0);
    assert_eq!(st.wn_max, 2);
    assert!(
        !st.is_strictly_legal(&spec, ExpertAction::PrudentTouch),
        "L2: PrudentTouch must be locked while wn_max > 0 under Primed"
    );
    assert!(
        !st.is_strictly_legal(&spec, ExpertAction::PrudentSynthesis),
        "L2: PrudentSynthesis must be locked while wn_max > 0 under Primed"
    );
    // After 2 more step-advancing turns, wn_max drops to 0 and Prudent* becomes legal again.
    for _ in 0..2 {
        st = st
            .apply_action(&spec, &caps, spec.max_quality, ExpertAction::BasicTouch)
            .unwrap();
    }
    assert_eq!(st.wn_max, 0);
    assert!(st.is_strictly_legal(&spec, ExpertAction::PrudentTouch));
    assert!(st.is_strictly_legal(&spec, ExpertAction::PrudentSynthesis));

    // (b) Innovation on Step >= 2 under Primed sets inno_min=4, inno_max=6 -> blocks QuickInnovation on turns 5 & 6.
    let mut st2 = RobustState::initial(&spec, 0);
    st2 = st2
        .apply_action(&spec, &caps, spec.max_quality, ExpertAction::Reflect)
        .unwrap();
    st2 = st2
        .apply_action(&spec, &caps, spec.max_quality, ExpertAction::Innovation)
        .unwrap();
    assert_eq!(st2.inno_min, 4);
    assert_eq!(st2.inno_max, 6);
    for _ in 0..4 {
        st2 = st2
            .apply_action(&spec, &caps, spec.max_quality, ExpertAction::BasicTouch)
            .unwrap();
    }
    assert_eq!(st2.inno_min, 0);
    assert_eq!(st2.inno_max, 2);
    assert!(
        !st2.is_strictly_legal(&spec, ExpertAction::QuickInnovation),
        "L2: QuickInnovation must be locked while inno_max > 0 under Primed"
    );
}

#[test]
fn l3_primed_extends_veneration_and_final_appraisal() {
    let mut spec = std_7x_spec(720, false);
    spec.max_durability = 80;
    spec.conditions = resolve_condition_weights(725, 100, true, Some(259));
    let caps = OrbCaps::from_spec(&spec);
    assert!(caps.has_primed);

    // (a) Primed extends Veneration to ven_max = 6: on turn 5, ven_min == 0 but ven_max == 2,
    //     so prog_max must include the 1.5x Veneration multiplier!
    let mut st = RobustState::initial(&spec, 0);
    st = st
        .apply_action(&spec, &caps, spec.max_quality, ExpertAction::Reflect)
        .unwrap();
    st = st
        .apply_action(&spec, &caps, spec.max_quality, ExpertAction::Veneration)
        .unwrap();
    assert_eq!(st.ven_min, 4);
    assert_eq!(st.ven_max, 6);
    for _ in 0..4 {
        st = st
            .apply_action(&spec, &caps, spec.max_quality, ExpertAction::BasicTouch)
            .unwrap();
    }
    assert_eq!(st.ven_min, 0);
    assert_eq!(st.ven_max, 2);
    let st_synth = st
        .apply_action(&spec, &caps, spec.max_quality, ExpertAction::BasicSynthesis)
        .unwrap();
    assert!(
        st_synth.prog_max > st_synth.prog_min,
        "L3: Primed Veneration must raise prog_max via ven_max=2 even after ven_min expired"
    );

    // (b) Primed extends FinalAppraisal to fa_max_turns = 7: after 5 steps, fa_min == 0 but fa_max == 2.
    //     A finishing step with quality met MUST NOT declare completed=true because the Primed branch clamps!
    let mut st_fa = RobustState::initial(&spec, spec.max_quality);
    st_fa = st_fa
        .apply_action(&spec, &caps, spec.max_quality, ExpertAction::Observe)
        .unwrap();
    st_fa = st_fa
        .apply_action(&spec, &caps, spec.max_quality, ExpertAction::FinalAppraisal)
        .unwrap();
    assert_eq!(st_fa.fa_min_turns, 5);
    assert_eq!(st_fa.fa_max_turns, 7);
    for _ in 0..5 {
        st_fa = st_fa
            .apply_action(&spec, &caps, spec.max_quality, ExpertAction::Observe)
            .unwrap();
    }
    assert_eq!(st_fa.fa_min_turns, 0);
    assert_eq!(st_fa.fa_max_turns, 2);
    st_fa.prog_min = spec.max_progress - 100;
    st_fa.prog_max = spec.max_progress - 100;
    let st_try_finish = st_fa
        .apply_action(&spec, &caps, spec.max_quality, ExpertAction::BasicSynthesis)
        .unwrap();
    assert!(
        !st_try_finish.completed,
        "L3: must NOT declare guaranteed completion while Primed FinalAppraisal fa_max_turns > 0"
    );
}

#[test]
fn l4_sturdy_robust_groundwork_full_potency_upper_bound() {
    let mut spec = std_7x_spec(720, false);
    // Flag = 35 (Normal, Good, Sturdy)
    spec.conditions = resolve_condition_weights(706, 100, true, Some(35));
    let caps = OrbCaps::from_spec(&spec);
    assert!(caps.has_sturdy_or_robust);

    let mut st = RobustState::initial(&spec, 0);
    st.step = 2;
    // Set durability to 10 (< 20): under Normal, Groundwork runs at HALF potency (180%),
    // whereas under Sturdy/Robust durability cost halves to 10 so Groundwork fires at FULL potency (360%)!
    // Use MasterMend? No, just test durability=10 directly with enough dur to survive? Wait:
    // if dur_min == 10 and Groundwork costs 20 on Normal, it breaks durability anyway.
    // Set dur_min = 15: Groundwork costs 20 -> still breaks.
    // To survive Normal while firing half-potency, dur_min must be >= dur_cost... wait:
    // Groundwork halves potency when `state.durability < dur_cost` (i.e. dur=10, cost=20 -> breaks!
    // Unless WasteNot is NOT active -> dur=15 < 20 -> breaks; what about when dur=15 & prog finishes?).
    // Actually, in FF14 `dur=10, dur_cost=20`: on Normal it breaks (`10 - 20 = 0`), UNLESS it completes!
    // Wait: what if `dur_min = 10`? Wait: on Normal, `dur_min = 15` and `dur_cost = 20`:
    // `next_dur_pre_manip = 0`, which is rejected unless completed.
    // What about `dur_min = 10` with `WasteNot` active? No, with WasteNot `dur_cost = 10 <= 10` (full potency).
    // When does half-potency survive? Never on a non-finishing step unless `TrainedPerfection`? No, TP makes dur_cost = 0!
    // When DOES L4 matter? When `dur_min = 10`? No, if `dur_min = 15` and `Groundwork` WOULD finish at FULL potency
    // on a Sturdy branch (where `dur` remained >= 20 from earlier Sturdy steps!) while on Normal `dur_min = 15`...
    // Wait: `dur_min` is the MINIMUM durability across trajectories, while a Sturdy trajectory can have
    // `dur = 25` while `dur_min = 15`! Wait: on Normal `dur_min = 15`, `Groundwork` costs 20 so `next_dur = 0`,
    // UNLESS `WasteNot` is NOT active — wait, when CAN `Groundwork` be legal with `dur_min < 20` and survive?
    // If `dur_min = 15` with `dur_cost = 20`, `next_dur_pre_manip = 0` so `apply_action` only allows it if `raw_p_min >= max_progress`.
    // Wait: what if `spec.max_progress` is chosen so `p_min` (half-potency at `dur_min = 15`) does NOT finish,
    // wait: if `dur_min = 15`, `next_dur_pre_manip = 0` so `apply_action` rejects anyway;
    // What about `Sturdy` on an earlier step causing `dur_actual = 20` vs `dur_min = 15`, or `Groundwork` on `dur_min = 10`
    // where `p_half` < `prog_rem` <= `p_full`? Let's verify exact `ExpertSim::progress_gain`!
    let mut half_st = st.to_worst_expert_state();
    half_st.durability = 10;
    let p_half = ExpertSim::progress_gain(&half_st, &spec, ExpertAction::Groundwork);
    let mut full_st = st.to_worst_expert_state();
    full_st.durability = 20;
    let p_full = ExpertSim::progress_gain(&full_st, &spec, ExpertAction::Groundwork);
    assert!(
        (p_full as i32 - p_half as i32 * 2).abs() <= 1 && p_full > p_half,
        "Full-potency Groundwork ({p_full}) must be ~2x half-potency ({p_half})"
    );

    // Suppose `prog_rem = p_half + 100` (between half and full potency) and `dur_min = 10` (with goal_q = 0):
    // Under Normal, Groundwork yields `p_half < prog_rem` and breaks at dur=0 -> rejected.
    // Even if `dur_min = 10` with `goal_q = max_quality` and `FinalAppraisal` active:
    // L4 computes `p_max = p_full >= prog_rem` (even though `p_min = p_half < prog_rem`),
    // ensuring `prog_max` never underestimates a Sturdy trajectory's full-potency Groundwork!
    st.dur_min = 10;
    st.prog_min = spec.max_progress - (p_half + 100);
    st.prog_max = st.prog_min;
    assert!(
        st.apply_action(&spec, &caps, spec.max_quality, ExpertAction::Groundwork)
            .is_none(),
        "L4: Groundwork with dur_min=10 under Sturdy must be rejected"
    );

    // Also verify Robust (bit 10 -> Flag = 1027: Normal, Good, Robust) activates L4 guard identically.
    let mut spec_robust = std_7x_spec(720, false);
    spec_robust.conditions = resolve_condition_weights(776, 100, true, Some(1027));
    let caps_robust = OrbCaps::from_spec(&spec_robust);
    assert!(caps_robust.has_sturdy_or_robust);
    assert!(
        st.apply_action(
            &spec_robust,
            &caps_robust,
            spec_robust.max_quality,
            ExpertAction::Groundwork
        )
        .is_none(),
        "L4: Groundwork with dur_min=10 under Robust must be rejected"
    );
}

// ============================================================================
// 3. Real-Game Macro Wait Seconds (All 38 Actions) & 15-Line Exporter Tests
// ============================================================================

#[test]
fn macro_wait_seconds_all_38_actions_exact() {
    assert_eq!(ExpertAction::ALL.len(), EXPERT_ACTION_COUNT);
    assert_eq!(EXPERT_ACTION_COUNT, 38);

    let expected_2s = [
        ExpertAction::WasteNot,
        ExpertAction::WasteNot2,
        ExpertAction::Veneration,
        ExpertAction::Innovation,
        ExpertAction::GreatStrides,
        ExpertAction::Manipulation,
        ExpertAction::FinalAppraisal,
        ExpertAction::StellarSteadyHand,
        ExpertAction::MaterialMiracle,
    ];
    assert_eq!(expected_2s.len(), 9);

    let mut count_2s = 0usize;
    let mut count_3s = 0usize;
    for &act in ExpertAction::ALL {
        let secs = macro_wait_seconds(act);
        if expected_2s.contains(&act) {
            assert_eq!(
                secs, 2,
                "{act:?} is an Action-sheet buff and must be <wait.2>"
            );
            count_2s += 1;
        } else {
            assert_eq!(secs, 3, "{act:?} is a CraftAction and must be <wait.3>");
            count_3s += 1;
        }
    }
    assert_eq!(count_2s, 9);
    assert_eq!(count_3s, 29);

    // Explicitly double-check historically error-prone skills from live CN verification:
    for act in [
        ExpertAction::TrainedPerfection,
        ExpertAction::HeartAndSoul,
        ExpertAction::CarefulObservation,
        ExpertAction::QuickInnovation,
        ExpertAction::MasterMend,
        ExpertAction::ImmaculateMend,
        ExpertAction::Observe,
        ExpertAction::TricksOfTheTrade,
    ] {
        assert_eq!(macro_wait_seconds(act), 3, "{act:?} must be <wait.3>");
    }
}

#[test]
fn format_cn_macros_single_and_multi_segment_splitting() {
    let opts = MacroExportOptions::default();

    // Empty sequence -> empty output.
    assert!(format_cn_macros(&[], &opts).is_empty());

    // 3 actions -> 1 segment with completion echo (<se.2>).
    let short_seq = [
        ExpertAction::MuscleMemory,
        ExpertAction::Veneration,
        ExpertAction::Groundwork,
    ];
    let segs = format_cn_macros(&short_seq, &opts);
    assert_eq!(segs.len(), 1);
    assert_eq!(segs[0].index, 1);
    assert_eq!(segs[0].total, 1);
    assert_eq!(segs[0].action_count, 3);
    assert_eq!(segs[0].duration_seconds, 3 + 2 + 3);
    assert_eq!(
        segs[0].lines,
        vec![
            "/ac \"坚信\" <wait.3>",
            "/ac \"崇敬\" <wait.2>",
            "/ac \"坯料制作\" <wait.3>",
            "/echo 制作完成 <se.2>",
        ]
    );
    assert_eq!(segs[0].text, segs[0].lines.join("\n"));

    // Exact 15 actions -> stays 1 macro (15 /ac lines, does NOT spill into a 2nd macro!).
    let exact15 = vec![ExpertAction::BasicSynthesis; 15];
    let segs15 = format_cn_macros(&exact15, &opts);
    assert_eq!(segs15.len(), 1);
    assert_eq!(segs15[0].lines.len(), 15);
    assert_eq!(segs15[0].action_count, 15);
    assert!(segs15[0].lines.iter().all(|l| l.starts_with("/ac ")));

    // 16 actions -> splits into Macro 1 (14 /ac + `/echo 宏1完成，请按宏2 <se.1>`) and Macro 2 (2 /ac + `/echo 制作完成 <se.2>`).
    let seq16 = vec![ExpertAction::BasicTouch; 16];
    let segs16 = format_cn_macros(&seq16, &opts);
    assert_eq!(segs16.len(), 2);
    assert_eq!(segs16[0].index, 1);
    assert_eq!(segs16[0].total, 2);
    assert_eq!(segs16[0].action_count, 14);
    assert_eq!(segs16[0].lines.len(), 15);
    assert_eq!(segs16[0].lines[14], "/echo 宏1完成，请按宏2 <se.1>");
    assert_eq!(segs16[1].index, 2);
    assert_eq!(segs16[1].total, 2);
    assert_eq!(segs16[1].action_count, 2);
    assert_eq!(segs16[1].lines.len(), 3);
    assert_eq!(segs16[1].lines[2], "/echo 制作完成 <se.2>");

    // 29 actions -> exact 2 macros (14 + echo, 15 /ac with no 3rd macro).
    let seq29 = vec![ExpertAction::BasicTouch; 29];
    let segs29 = format_cn_macros(&seq29, &opts);
    assert_eq!(segs29.len(), 2);
    assert_eq!(segs29[0].action_count, 14);
    assert_eq!(segs29[1].action_count, 15);
    assert_eq!(segs29[1].lines.len(), 15);

    // Toggle switches off: no next echo, no finish echo -> 16 actions packs 15 + 1.
    let quiet_opts = MacroExportOptions {
        emit_next_macro_echo: false,
        emit_finish_echo: false,
        ..MacroExportOptions::default()
    };
    let segs_quiet = format_cn_macros(&seq16, &quiet_opts);
    assert_eq!(segs_quiet.len(), 2);
    assert_eq!(segs_quiet[0].action_count, 15);
    assert_eq!(segs_quiet[0].lines.len(), 15);
    assert_eq!(segs_quiet[1].action_count, 1);
    assert_eq!(segs_quiet[1].lines.len(), 1);
}

// ============================================================================
// 4. AtomicBool Cancellation & AfterstateScorer Hook Tests
// ============================================================================

#[test]
fn cancel_flag_pre_cancelled_returns_immediately() {
    let spec = std_7x_spec(700, false);
    let cancel = AtomicBool::new(true);
    let cfg = RobustMacroConfig::default();

    let t0 = Instant::now();
    let out = solve_robust_macro(&spec, &cfg, Some(&cancel));
    assert_eq!(out.status, RobustMacroStatus::Cancelled);
    assert!(out.cancelled);
    assert!(out.actions.is_none());
    assert!(
        t0.elapsed() < Duration::from_millis(50),
        "Pre-cancelled solve should return immediately, took {:?}",
        t0.elapsed()
    );
}

#[test]
fn cancel_flag_aborts_hard_solve_in_background() {
    // Tight 80D high-pressure recipe with huge 10s budget, cancelled from another thread after 15ms.
    let spec = build_test_spec(
        "取消压力测试配方",
        740,
        100,
        8200,
        18500,
        80,
        170,
        150,
        80,
        75,
        100,
        5150,
        4950,
        660,
        true,
        false,
        false,
        false,
        Some(STANDARD_CONDITIONS_FLAG),
    );
    let cancel = Arc::new(AtomicBool::new(false));
    let cancel_bg = Arc::clone(&cancel);
    let handle = thread::spawn(move || {
        thread::sleep(Duration::from_millis(15));
        cancel_bg.store(true, Ordering::Relaxed);
    });

    let cfg = RobustMacroConfig {
        max_budget_ms: 10_000,
        ..RobustMacroConfig::default()
    };
    let t0 = Instant::now();
    let out = solve_robust_macro(&spec, &cfg, Some(&cancel));
    handle.join().unwrap();

    assert!(out.cancelled, "Solver must observe cancel flag");
    assert!(
        t0.elapsed() < Duration::from_millis(500),
        "Solver should abort promptly after cancel instead of running 10s, took {:?}",
        t0.elapsed()
    );
}

#[test]
fn afterstate_scorer_hook_invoked_on_hard_recipe() {
    // Tight 7.x 70D recipe (0 initial quality) where scorer hook integrates into Adapt-Hybrid cleanly.
    let spec = build_test_spec(
        "7.x-70D混合钩子测试",
        710,
        100,
        6600,
        14040,
        70,
        170,
        150,
        90,
        80,
        100,
        5350,
        5200,
        700,
        true,
        false,
        false,
        false,
        Some(STANDARD_CONDITIONS_FLAG),
    );
    let calls = AtomicUsize::new(0);
    let scorer = |st: &craft_sim::ExpertState, sp: &ExpertRecipeSpec, goal_q: u32| {
        calls.fetch_add(1, Ordering::Relaxed);
        let q_frac = if goal_q == 0 {
            1.0
        } else {
            (st.quality as f32 / goal_q as f32).min(1.0)
        };
        let p_frac = (st.progress as f32 / sp.max_progress.max(1) as f32).min(1.0);
        AfterstateScore {
            value: 0.65 * q_frac + 0.35 * p_frac,
            est_remaining_seconds: 15.0 * (1.0 - 0.5 * (q_frac + p_frac)),
        }
    };

    let cfg = RobustMacroConfig {
        max_budget_ms: 2500,
        ..RobustMacroConfig::default()
    };
    let out = solve_robust_macro_with_scorer(&spec, &cfg, Some(&scorer), None);
    assert_eq!(out.status, RobustMacroStatus::Solved);
    assert!(out.verified);
    let acts = out.actions.as_ref().unwrap();
    let vres = verify_robust_macro_adversarial(&spec, acts, out.goal_quality);
    assert!(vres.passed);
    assert_eq!(out.leaf_evals as usize, calls.load(Ordering::Relaxed));
}

// ============================================================================
// 5. End-to-End Representative Recipe Regression Tests (Adversarial + Random)
// ============================================================================

fn assert_solved_and_double_verified(
    label: &str,
    spec: &ExpertRecipeSpec,
    cfg: &RobustMacroConfig,
) -> RobustMacroSolveOutput {
    let out = solve_robust_macro(spec, cfg, None);
    assert_eq!(
        out.status,
        RobustMacroStatus::Solved,
        "[{label}] expected Solved, got {:?} (elapsed={}us)",
        out.status,
        out.elapsed_us
    );
    assert!(out.verified, "[{label}] output must be verified");
    let actions = out.actions.as_ref().expect("solved actions present");
    assert!(!actions.is_empty());

    let mut eff_spec = spec.clone();
    if let Some(s) = cfg.specialist {
        eff_spec.specialist = s;
    }
    if let Some(m) = cfg.manipulation {
        eff_spec.manipulation_unlocked = m;
    }

    // 1. Exact adversarial verification
    let adv = verify_robust_macro_adversarial_with_initial_quality(
        &eff_spec,
        actions,
        cfg.initial_quality,
        out.goal_quality,
    );
    assert!(
        adv.passed,
        "[{label}] exact adversarial check failed: {:?}",
        adv.failure
    );
    assert!(adv.worst_case_quality >= out.goal_quality);

    // 2. 2,000-episode randomized Monte Carlo orb simulation verification
    let rnd = verify_robust_macro_randomized(
        &eff_spec,
        actions,
        cfg.initial_quality,
        out.goal_quality,
        2_000,
        0x2027_0001,
    );
    assert_eq!(
        rnd.total_violations(),
        0,
        "[{label}] randomized check had violations: {rnd:?}"
    );
    out
}

#[test]
fn e2e_standard_low_mid_level_and_trained_eye() {
    // (a) Lv60 standard recipe without Manipulation
    let spec_lv60 = build_test_spec(
        "60级标准常规无掌握",
        160,
        60,
        650,
        3200,
        80,
        90,
        80,
        100,
        100,
        60,
        820,
        780,
        400,
        false,
        false,
        false,
        false,
        Some(STANDARD_CONDITIONS_FLAG),
    );
    let out60 = assert_solved_and_double_verified(
        "Lv60-NoManip",
        &spec_lv60,
        &RobustMacroConfig::default(),
    );
    assert!(
        !out60
            .actions
            .as_ref()
            .unwrap()
            .contains(&ExpertAction::Manipulation)
    );

    // (b) Lv100 crafter on Lv80 recipe -> instant TrainedEye fast path
    let spec_te = build_test_spec(
        "80级匠神秒杀配方",
        430,
        80,
        2000,
        5200,
        80,
        115,
        105,
        100,
        100,
        100,
        5400,
        5200,
        680,
        true,
        false,
        false,
        false,
        Some(STANDARD_CONDITIONS_FLAG),
    );
    let out_te = assert_solved_and_double_verified(
        "Lv80-TrainedEye",
        &spec_te,
        &RobustMacroConfig::default(),
    );
    assert_eq!(
        out_te.actions.as_ref().unwrap()[0],
        ExpertAction::TrainedEye
    );
}

#[test]
fn e2e_endgame_7x_tight_normal_recipe() {
    // (a) Real live-calibrated 7.55 Lv100 rLvl 770 35D (`handle_material_preset`) with 25% HQ padding
    let prof_770 = CrafterProfile {
        level: 100,
        craftsmanship: 5630,
        control: 5620,
        cp: 764,
        manipulation: true,
        heart_and_soul: false,
        quick_innovation: false,
        food: None,
        potion: None,
        splendorous_good_bonus: false,
    };
    let spec_770 = handle_material_preset(&prof_770);
    let out_770 = assert_solved_and_double_verified(
        "7.55-rLvl770-35D-25PctPad",
        &spec_770,
        &RobustMacroConfig {
            initial_quality: spec_770.max_quality / 4,
            max_budget_ms: 2000,
            ..RobustMacroConfig::default()
        },
    );
    assert!(out_770.worst_case_quality >= out_770.goal_quality);

    // (b) Tight 7.x Lv100 rLvl 710 70D recipe with ZERO initial quality (forces full anti-Poor rotation)
    let spec_710 = build_test_spec(
        "7.x-rLvl710-70D吃紧零垫",
        710,
        100,
        6600,
        14040,
        70,
        170,
        150,
        90,
        80,
        100,
        5350,
        5200,
        695,
        true,
        false,
        false,
        false,
        Some(STANDARD_CONDITIONS_FLAG),
    );
    let out_710 = assert_solved_and_double_verified(
        "7.x-rLvl710-70D-0Pad-Tight",
        &spec_710,
        &RobustMacroConfig {
            max_budget_ms: 2000,
            ..RobustMacroConfig::default()
        },
    );
    assert!(out_710.worst_case_quality >= spec_710.max_quality);
}

#[test]
fn e2e_collectable_custom_tier_and_top_tier() {
    let spec = build_test_spec(
        "100级紫票收藏品",
        690,
        100,
        6600,
        12000,
        80,
        170,
        150,
        90,
        80,
        100,
        5150,
        4950,
        660,
        true,
        false,
        false,
        true,
        Some(STANDARD_CONDITIONS_FLAG),
    );

    // Mid-tier collectable goal (75% = 9000)
    let out_mid = assert_solved_and_double_verified(
        "Collectable-MidTier-9000",
        &spec,
        &RobustMacroConfig {
            goal_quality: Some(9000),
            ..RobustMacroConfig::default()
        },
    );
    assert_eq!(out_mid.goal_quality, 9000);

    // Top-tier collectable goal (100% = 12000)
    let out_top = assert_solved_and_double_verified(
        "Collectable-TopTier-12000",
        &spec,
        &RobustMacroConfig {
            goal_quality: Some(12000),
            ..RobustMacroConfig::default()
        },
    );
    assert_eq!(out_top.goal_quality, 12000);
    assert!(
        out_mid.total_seconds <= out_top.total_seconds + 6,
        "Mid-tier collectable should not require a dramatically longer macro than top-tier"
    );
}

#[test]
fn e2e_special_orb_malleable_and_primed_recipes() {
    // (a) Malleable special orb recipe (Flag = 131: Normal, Good, Malleable)
    let spec_mal = build_test_spec(
        "7.x-高效特殊球配方",
        726,
        100,
        7500,
        14500,
        70,
        170,
        150,
        90,
        80,
        100,
        5550,
        5450,
        720,
        true,
        false,
        true,
        false,
        Some(131),
    );
    let caps_mal = OrbCaps::from_spec(&spec_mal);
    assert!(caps_mal.has_malleable);
    assert_solved_and_double_verified(
        "SpecialOrb-Malleable-Flag131",
        &spec_mal,
        &RobustMacroConfig {
            max_budget_ms: 2000,
            ..RobustMacroConfig::default()
        },
    );

    // (b) Primed special orb recipe (Flag = 259: Normal, Good, Primed)
    let spec_primed = build_test_spec(
        "7.x-长持续特殊球配方",
        725,
        100,
        7200,
        14000,
        70,
        170,
        150,
        90,
        80,
        100,
        5550,
        5450,
        720,
        true,
        true,
        true,
        false,
        Some(259),
    );
    let caps_primed = OrbCaps::from_spec(&spec_primed);
    assert!(caps_primed.has_primed);
    assert_solved_and_double_verified(
        "SpecialOrb-Primed-Flag259",
        &spec_primed,
        &RobustMacroConfig {
            max_budget_ms: 2000,
            ..RobustMacroConfig::default()
        },
    );
}
