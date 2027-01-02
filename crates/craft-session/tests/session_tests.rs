use craft_rl::{ExpertOnlineSolver, ExpertSolverConfig, ExpertSolverEngine};
use craft_session::{
    ActionConfidence, ExpertStateTracker, LimitsDecision, RecipeDatabase, RecipeLimitsStabilizer,
    identify_recipe_from_limits, identify_recipe_from_limits_with_layout, recipe_spec_from_id,
    recipe_spec_from_observation,
};
use craft_sim::{
    CraftCondition, CrafterProfile, DoHJob, ExpertAction, ExpertRecipePreset, ExpertSim,
    ExpertState, LowWinrateSeverity, RecipeMatchSource, damaged_waterway_component_preset,
    evaluate_low_winrate_alert, handle_material_preset,
};
use vision::{
    BuffSlotLayout, CraftingBuffKind, ObservedBuffSlot, ObservedCraftingBuffs,
    SynthesisObservation, ValuePair,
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
fn state_tracker_matches_steps_failures_and_live_frame_jump() {
    let profile = owner_wvr_profile();
    let spec = handle_material_preset(&profile);

    let obs_f1 = SynthesisObservation {
        window_open: true,
        step: Some(2),
        durability: Some(ValuePair::new(25, 35)),
        progress: Some(ValuePair::new(900, 5622)),
        quality: Some(ValuePair::new(0, 14204)),
        cp: Some(ValuePair::new(758, 764)),
        condition: Some(CraftCondition::Normal),
        crafter_level: Some(100),
        observed_buffs: None,
        confidence: 0.92,
    };
    let auto_spec = recipe_spec_from_observation(&obs_f1, &profile, Some(DoHJob::Wvr), true)
        .expect("auto spec from obs");
    assert_eq!(auto_spec.max_progress, 5622);
    assert_eq!(auto_spec.max_quality, 14204);
    assert_eq!(auto_spec.max_durability, 35);

    let mut tracker = ExpertStateTracker::new(spec);
    let obs_open = SynthesisObservation {
        window_open: true,
        step: Some(1),
        durability: Some(ValuePair::new(35, 35)),
        progress: Some(ValuePair::new(0, 5622)),
        quality: Some(ValuePair::new(0, 14204)),
        cp: Some(ValuePair::new(764, 764)),
        condition: Some(CraftCondition::Normal),
        crafter_level: Some(100),
        observed_buffs: None,
        confidence: 0.95,
    };
    assert!(tracker.ingest_observation(&obs_open));
    assert_eq!(tracker.last_transition_action(), None);
    assert!(tracker.ingest_observation(&obs_f1));
    assert_eq!(
        tracker.last_transition_action(),
        Some((ExpertAction::MuscleMemory, ActionConfidence::Exact))
    );
    assert_eq!(
        tracker.history().last().unwrap().action,
        ExpertAction::MuscleMemory
    );
    assert_eq!(tracker.state().buffs.muscle_memory, 5);

    // Jumping >= 2 craft steps (`2 -> 4`) MUST NOT blind-guess 2-step combos: strictly returns None!
    let obs_f2 = SynthesisObservation {
        window_open: true,
        step: Some(4),
        durability: Some(ValuePair::new(30, 35)),
        progress: Some(ValuePair::new(900, 5622)),
        quality: Some(ValuePair::new(0, 14204)),
        cp: Some(ValuePair::new(644, 764)),
        condition: Some(CraftCondition::Normal),
        crafter_level: Some(100),
        observed_buffs: None,
        confidence: 0.93,
    };
    assert!(tracker.ingest_observation(&obs_f2));
    assert_eq!(
        tracker.last_transition_action(),
        None,
        "step_diff >= 2 must strictly yield None instead of blind two-step guessing"
    );
    assert_eq!(tracker.state().buffs.muscle_memory, 3);
    assert_eq!(tracker.state().buffs.manipulation, 0);
    assert_eq!(tracker.state().buffs.veneration, 0);

    // Tied failure candidates (failed RapidSynthesis vs failed HastyTouch: both 0 CP, -10 dur, 0 prog, 0 qual)
    // MUST be classified as `ActionConfidence::Guessed`, never `Exact`!
    let obs_fail_rapid = SynthesisObservation {
        window_open: true,
        step: Some(5),
        durability: Some(ValuePair::new(20, 35)),
        progress: Some(ValuePair::new(900, 5622)),
        quality: Some(ValuePair::new(0, 14204)),
        cp: Some(ValuePair::new(644, 764)),
        condition: Some(CraftCondition::Normal),
        crafter_level: Some(100),
        observed_buffs: None,
        confidence: 0.94,
    };
    assert!(tracker.ingest_observation(&obs_fail_rapid));
    let (fail_act, fail_conf) = tracker
        .last_transition_action()
        .expect("failed 0-cp action inferred");
    assert_eq!(
        fail_conf,
        ActionConfidence::Guessed,
        "tied failed HastyTouch vs RapidSynthesis must be marked Guessed"
    );
    assert!(matches!(
        fail_act,
        ExpertAction::RapidSynthesis | ExpertAction::HastyTouch
    ));
    let last = tracker.history().last().unwrap();
    assert!(!last.succeeded);
    assert_eq!(last.confidence, ActionConfidence::Guessed);

    // Idle same-step re-ingest MUST reset `last_transition_action` to None (never recycle old action)
    let _ = tracker.ingest_observation(&obs_fail_rapid);
    assert_eq!(tracker.last_transition_action(), None);
}

#[test]
fn auto_reverse_lookup_identifies_expert_standard_cosmic_and_collectable_layout() {
    let profile = owner_wvr_profile();
    assert_eq!(
        ExpertRecipePreset::default(),
        ExpertRecipePreset::AutoFromObservation
    );

    // 1. Expert waterway recipe
    let waterway = identify_recipe_from_limits(
        (11250, 31520, 60),
        &profile,
        Some(DoHJob::Wvr),
        Some(ValuePair::new(634, 764)),
        Some(CraftCondition::Sturdy),
        true,
    )
    .expect("11250/31520/60 must match");
    assert_eq!(waterway.recipe_level, 776);
    assert!(waterway.is_expert);
    assert_eq!(waterway.base_progress, 315);
    assert_eq!(waterway.base_quality, 347);
    assert!(waterway.name_cn.contains("损毁的水道部件"));
    assert!(matches!(
        waterway.match_source,
        RecipeMatchSource::AutoExactJob {
            recipe_id: Some(38251),
            ..
        }
    ));

    // 2. Cosmic level-synced recipe 37506
    let cosmic_by_id = recipe_spec_from_id(37506, &profile).expect("recipe 37506");
    let cosmic_limits = (
        cosmic_by_id.max_progress,
        cosmic_by_id.max_quality,
        cosmic_by_id.max_durability,
    );
    let cosmic_auto = identify_recipe_from_limits(
        cosmic_limits,
        &profile,
        Some(DoHJob::Crp),
        Some(ValuePair::new(764, 764)),
        Some(CraftCondition::Normal),
        true,
    )
    .expect("cosmic synced recipe must match");
    assert_eq!(cosmic_auto.recipe_level, cosmic_by_id.recipe_level);
    assert!(cosmic_auto.source_badge_cn().contains("宇宙同步 Lv.100"));

    // 3. Collectable layout disambiguation on GSM (5622, 14204, 35)
    let spec_col = identify_recipe_from_limits_with_layout(
        (5622, 14204, 35),
        &profile,
        Some(DoHJob::Gsm),
        Some(ValuePair::new(764, 764)),
        Some(CraftCondition::Normal),
        true,
        Some(true),
    )
    .expect("collectable match");
    assert!(spec_col.name_cn.contains("强化菜刀用的合金"));
    assert_eq!(spec_col.target_quality, Some(14200));

    let spec_hq = identify_recipe_from_limits_with_layout(
        (5622, 14204, 35),
        &profile,
        Some(DoHJob::Gsm),
        Some(ValuePair::new(764, 764)),
        Some(CraftCondition::Normal),
        true,
        Some(false),
    )
    .expect("normal hq match");
    assert_eq!(spec_hq.target_quality, None);

    // 4. Fallback + low-winrate alert
    let fallback = identify_recipe_from_limits(
        (12345, 34567, 65),
        &profile,
        Some(DoHJob::Wvr),
        Some(ValuePair::new(764, 764)),
        Some(CraftCondition::Sturdy),
        false,
    )
    .expect("fallback spec");
    assert!(fallback.is_expert);
    assert!(matches!(
        fallback.match_source,
        RecipeMatchSource::AutoFallbackEstimated { .. }
    ));

    let open_alert = evaluate_low_winrate_alert(1, true, false, 0.0, 0.37).expect("alert");
    assert_eq!(open_alert.severity, LowWinrateSeverity::OpeningCritical);
}

#[test]
fn recipe_limits_stabilizer_and_efficiency_calibration_5pct_threshold() {
    let mut stab = RecipeLimitsStabilizer::new();
    let recipe_a = (11250, 31520, 60);
    let glitch = (1125, 31520, 60);
    let recipe_b = (5622, 14204, 35);

    assert_eq!(
        stab.observe(Some(recipe_a)),
        LimitsDecision::Switch {
            limits: recipe_a,
            is_initial: true
        }
    );
    assert_eq!(
        stab.observe(Some(glitch)),
        LimitsDecision::IgnoreGlitch {
            committed: recipe_a
        }
    );
    assert_eq!(
        stab.observe(Some(recipe_a)),
        LimitsDecision::Keep { limits: recipe_a }
    );
    assert_eq!(
        stab.observe(Some(recipe_b)),
        LimitsDecision::IgnoreGlitch {
            committed: recipe_a
        }
    );
    assert_eq!(
        stab.observe(Some(recipe_b)),
        LimitsDecision::Switch {
            limits: recipe_b,
            is_initial: false
        }
    );

    // 5% efficiency calibration threshold catches 4900 -> 5634 profile mismatch
    let default_profile = CrafterProfile::default();
    let spec = identify_recipe_from_limits(
        (11250, 31520, 60),
        &default_profile,
        Some(DoHJob::Wvr),
        Some(ValuePair::new(764, 764)),
        Some(CraftCondition::Normal),
        true,
    )
    .expect("identify waterway");
    assert_eq!(spec.base_progress, 274);

    let mut tracker = ExpertStateTracker::new(spec);
    let obs1 = SynthesisObservation {
        window_open: true,
        step: Some(1),
        durability: Some(ValuePair::new(60, 60)),
        progress: Some(ValuePair::new(0, 11250)),
        quality: Some(ValuePair::new(0, 31520)),
        cp: Some(ValuePair::new(764, 764)),
        condition: Some(CraftCondition::Normal),
        crafter_level: Some(100),
        observed_buffs: None,
        confidence: 0.96,
    };
    assert!(tracker.ingest_observation(&obs1));

    let obs2 = SynthesisObservation {
        window_open: true,
        step: Some(2),
        durability: Some(ValuePair::new(50, 60)),
        progress: Some(ValuePair::new(945, 11250)),
        quality: Some(ValuePair::new(0, 31520)),
        cp: Some(ValuePair::new(758, 764)),
        condition: Some(CraftCondition::Normal),
        crafter_level: Some(100),
        observed_buffs: None,
        confidence: 0.96,
    };
    assert!(tracker.ingest_observation(&obs2));
    let alert = tracker
        .efficiency_alert()
        .expect("+14.96% mismatch must trigger efficiency_alert warning");
    assert!(
        !alert.auto_calibrated,
        "must NEVER implicitly mutate base_progress/base_quality"
    );
    assert!(
        alert
            .warning_cn
            .as_deref()
            .is_some_and(|w| w.contains("修正"))
    );
    assert_eq!(
        tracker.spec().base_progress,
        274,
        "tracker must NOT silently overwrite spec.base_progress"
    );
    assert_eq!(alert.observed_base_progress, Some(315));

    // Manual fix via set_spec (higher OR lower stats / CP) unconditionally overwrites spec and clears alert!
    let mut fixed_spec = tracker.spec().clone();
    fixed_spec.base_progress = 315;
    fixed_spec.max_cp = 600; // lower than initial 764 — must NOT be blocked by monotonic-only lock!
    tracker.set_spec(fixed_spec);
    assert_eq!(tracker.spec().base_progress, 315);
    assert_eq!(tracker.spec().max_cp, 600);
    assert!(
        tracker.efficiency_alert().is_none(),
        "manual spec fix must clear efficiency_alert"
    );
}

#[test]
fn tracker_buff_sync_robust_transition_and_zero_step_specialist_consumption() {
    let mut prof = owner_wvr_profile();
    prof.set_specialist(true);
    let spec = damaged_waterway_component_preset(&prof);
    let mut tracker = ExpertStateTracker::new(spec.clone());

    let obs_step1 = SynthesisObservation {
        window_open: true,
        step: Some(1),
        durability: Some(ValuePair::new(60, 60)),
        progress: Some(ValuePair::new(0, spec.max_progress)),
        quality: Some(ValuePair::new(0, spec.max_quality)),
        cp: Some(ValuePair::new(
            u32::from(spec.max_cp),
            u32::from(spec.max_cp),
        )),
        condition: Some(CraftCondition::Normal),
        crafter_level: Some(100),
        observed_buffs: Some(ObservedCraftingBuffs::confirmed_empty()),
        confidence: 0.99,
    };
    assert!(tracker.ingest_observation(&obs_step1));
    assert!(tracker.state().buffs.quick_innovation_available);

    // Same-step QuickInnovation permanently consumes availability
    let obs_qi = SynthesisObservation {
        observed_buffs: Some(ObservedCraftingBuffs {
            innovation: 1,
            confidence: 0.96,
            ..Default::default()
        }),
        ..obs_step1.clone()
    };
    assert!(tracker.ingest_observation(&obs_qi));
    assert_eq!(tracker.state().buffs.innovation, 1);
    assert!(!tracker.state().buffs.quick_innovation_available);

    // Next step with observable Robust -> tracked directly with halved durability cost
    let reflect_out = ExpertSim::apply_step(
        tracker.state(),
        tracker.spec(),
        ExpertAction::Reflect,
        true,
        CraftCondition::Robust,
    )
    .expect("reflect");
    let obs_step2 = SynthesisObservation {
        window_open: true,
        step: Some(2),
        durability: Some(ValuePair::new(
            u32::from(reflect_out.next_state.durability),
            60,
        )),
        progress: Some(ValuePair::new(
            reflect_out.next_state.progress,
            spec.max_progress,
        )),
        quality: Some(ValuePair::new(
            reflect_out.next_state.quality,
            spec.max_quality,
        )),
        cp: Some(ValuePair::new(
            u32::from(reflect_out.next_state.cp),
            u32::from(spec.max_cp),
        )),
        condition: Some(CraftCondition::Robust),
        crafter_level: Some(100),
        observed_buffs: Some(ObservedCraftingBuffs {
            inner_quiet: 2,
            innovation: 0,
            confidence: 0.96,
            ..Default::default()
        }),
        confidence: 0.99,
    };
    assert!(tracker.ingest_observation(&obs_step2));
    assert_eq!(tracker.state().condition, CraftCondition::Robust);
    assert!(!tracker.state().buffs.quick_innovation_available);

    let solver = ExpertOnlineSolver::with_engine(
        ExpertSolverEngine::HeuristicMcts,
        None,
        ExpertSolverConfig {
            budget_ms: 40,
            num_threads: 1,
            ..Default::default()
        },
    );
    let out = solver.solve(tracker.state(), tracker.spec());
    assert!(
        out.recommendations
            .iter()
            .all(|r| r.action != ExpertAction::QuickInnovation)
    );
}

#[test]
fn embedded_icexiv_data_recipe_database_counts_and_gzip_roundtrip() {
    let db = RecipeDatabase::embedded();
    assert_eq!(db.recipes().len(), 13_892);
    assert_eq!(db.rlvls().len(), 800);
    assert!(!db.items().is_empty());
    let cosmic = db.recipes().iter().filter(|r| r.is_cosmic).count();
    let cosmic_ssh = db
        .recipes()
        .iter()
        .filter(|r| r.stellar_steady_hand_charges > 0)
        .count();
    assert_eq!(cosmic, 1_584);
    assert_eq!(cosmic_ssh, 184);

    let r38251 = db.recipe(38251).expect("waterway recipe 38251");
    assert!(r38251.is_expert);
    assert_eq!(r38251.recipe_level, 776);
    assert_eq!(db.item_name(r38251.item_id), Some("损毁的水道部件"));
    assert!(
        db.recipe_icon_id(38251).is_some_and(|id| id > 0),
        "waterway recipe 38251 must carry a real Item.Icon ID"
    );
    assert_eq!(
        db.icon_id_by_item_name("损毁的水道部件"),
        db.recipe_icon_id(38251)
    );

    let gz = db.to_gzip_bytes().expect("encode gzip");
    let decoded = RecipeDatabase::from_gzip_bytes(&gz).expect("decode gzip");
    assert_eq!(decoded.recipes().len(), db.recipes().len());
    assert_eq!(decoded.rlvls().len(), db.rlvls().len());
    assert_eq!(decoded.items().len(), db.items().len());
    assert_eq!(decoded.recipe_icon_id(38251), db.recipe_icon_id(38251));
}

#[test]
fn cosmic_rope_recipe_4500_10500_80_matches_and_step21_not_terminal_and_cp12_not_locked() {
    let db = RecipeDatabase::embedded();
    let rec = db.recipe(38124).expect("cosmic rope recipe 38124");
    assert!(rec.is_cosmic, "38124 must be marked is_cosmic");
    assert_eq!(db.item_name(rec.item_id), Some("统一规格的强化绳索"));

    let profile = CrafterProfile {
        level: 100,
        craftsmanship: 5300,
        control: 5100,
        cp: 664,
        manipulation: true,
        heart_and_soul: false,
        quick_innovation: false,
        food: None,
        potion: None,
        splendorous_good_bonus: false,
    };

    let matched = identify_recipe_from_limits_with_layout(
        (4500, 10500, 80),
        &profile,
        Some(DoHJob::Wvr),
        None,
        Some(CraftCondition::Normal),
        false,
        Some(false),
    )
    .expect("4500/10500/80 WVR Normal HQ must match cosmic rope recipe");
    assert_eq!(matched.recipe_id, Some(38124));
    assert!(
        matched.name_cn.starts_with("统一规格的强化绳索"),
        "expected name starting with 统一规格的强化绳索, got: {}",
        matched.name_cn
    );
    assert_eq!(matched.recipe_level, 701);
    assert!(!matched.is_expert);

    let spec = recipe_spec_from_id(38124, &profile).expect("build spec for 38124");
    assert_eq!(spec.max_progress, 4500);
    assert_eq!(spec.max_quality, 10500);
    assert_eq!(spec.max_durability, 80);
    assert_eq!(spec.max_cp, 664);

    // Opening frame with corrupted CP=12/12 must NOT lock spec.max_cp down to 12!
    let mut tracker = ExpertStateTracker::new(spec);
    assert!(tracker.ingest_observation(&SynthesisObservation {
        window_open: true,
        step: Some(1),
        durability: Some(ValuePair::new(80, 80)),
        progress: Some(ValuePair::new(0, 4500)),
        quality: Some(ValuePair::new(0, 10500)),
        cp: Some(ValuePair::new(12, 12)),
        condition: Some(CraftCondition::Normal),
        crafter_level: Some(100),
        observed_buffs: None,
        confidence: 0.90,
    }));
    assert_eq!(
        tracker.spec().max_cp,
        664,
        "opening OCR noise CP=12/12 must never overwrite max_cp=664"
    );

    // Step 21 (2430/4500 progress, 10500/10500 quality, 30/80 durability) must NOT be falsely terminal!
    assert!(tracker.ingest_observation(&SynthesisObservation {
        window_open: true,
        step: Some(21),
        durability: Some(ValuePair::new(30, 80)),
        progress: Some(ValuePair::new(2430, 4500)),
        quality: Some(ValuePair::new(10500, 10500)),
        cp: Some(ValuePair::new(210, 664)),
        condition: Some(CraftCondition::Normal),
        crafter_level: Some(100),
        observed_buffs: None,
        confidence: 0.95,
    }));
    assert!(!tracker.state().is_completed(tracker.spec()));
    assert!(!tracker.state().is_terminal(tracker.spec()));
    assert_eq!(tracker.state().progress, 2430);
    assert_eq!(tracker.state().quality, 10500);
}

#[test]
fn identify_recipe_from_pq_uniquely_resolves_35_durability_and_rejects_ambiguous_pq() {
    let profile = CrafterProfile {
        craftsmanship: 5380,
        control: 5100,
        cp: 664,
        level: 100,
        manipulation: true,
        heart_and_soul: false,
        quick_innovation: false,
        food: None,
        potion: None,
        splendorous_good_bonus: false,
    };

    // (5622, 14204) is uniquely 35-durability 「附加属性用的部件」 across the recipe DB
    let spec = craft_session::identify_recipe_from_pq_with_layout(
        (5622, 14204),
        &profile,
        Some(DoHJob::Wvr),
        Some(ValuePair::new(664, 664)),
        Some(CraftCondition::Normal),
        true,
        Some(false),
    )
    .expect("(5622, 14204) must uniquely resolve to 35-durability recipe");
    assert_eq!(spec.max_durability, 35);
    assert_eq!(spec.max_progress, 5622);
    assert_eq!(spec.max_quality, 14204);
    assert_eq!(spec.recipe_level, 770);
    assert!(!spec.is_expert);

    // Find a real (p, q) pair in the DB that maps to >= 2 distinct durabilities for the same job/global
    let db = RecipeDatabase::global();
    let mut by_pq: std::collections::HashMap<(u32, u32), std::collections::HashSet<u16>> =
        std::collections::HashMap::new();
    for r in db.recipes() {
        if r.max_level_scaling != 0 {
            continue;
        }
        let Some(rlvl) = db.rlvl(r.recipe_level) else {
            continue;
        };
        let p = rlvl.max_progress * u32::from(r.progress_factor) / 100;
        let q = rlvl.max_quality * u32::from(r.quality_factor) / 100;
        let d = (u32::from(rlvl.max_durability) * u32::from(r.durability_factor) / 100) as u16;
        if p > 0 && d > 0 && d <= 120 {
            by_pq.entry((p, q)).or_default().insert(d);
        }
    }
    if let Some((&(amb_p, amb_q), _)) = by_pq.iter().find(|(_, durs)| durs.len() >= 2) {
        assert!(
            craft_session::identify_recipe_from_pq_with_layout(
                (amb_p, amb_q),
                &profile,
                None,
                None,
                None,
                true,
                None,
            )
            .is_none(),
            "ambiguous (p={amb_p}, q={amb_q}) with multiple durabilities must return None"
        );
    }

    // Unknown (p, q) must never guess or return a fallback
    assert!(
        craft_session::identify_recipe_from_pq_with_layout(
            (999_999, 888_888),
            &profile,
            Some(DoHJob::Wvr),
            None,
            None,
            true,
            None,
        )
        .is_none()
    );
}

#[test]
fn recipe_db_populates_recipe_job_level_and_roundtrips_material_miracle_charges() {
    use craft_session::MATERIAL_MIRACLE_ACTION_ID;

    assert_eq!(MATERIAL_MIRACLE_ACTION_ID, 41_269);

    let db = RecipeDatabase::embedded();
    // Embedded offline database resolves real ClassJobLevel for TrainedEye checks
    assert_eq!(db.recipe_job_level(38251), Some(100));
    assert_eq!(db.recipe_job_level(38124), Some(100));

    let low_recipe = db
        .recipes()
        .iter()
        .find(|r| !r.is_expert && db.rlvl(r.recipe_level).is_some_and(|rl| rl.job_level <= 70))
        .expect("embedded db contains Lv<=70 non-expert recipes");
    let expected_job_lv = db.rlvl(low_recipe.recipe_level).unwrap().job_level;
    let profile = CrafterProfile {
        level: 100,
        craftsmanship: 5300,
        control: 5100,
        cp: 664,
        manipulation: true,
        heart_and_soul: false,
        quick_innovation: false,
        food: None,
        potion: None,
        splendorous_good_bonus: false,
    };
    let spec = recipe_spec_from_id(low_recipe.id, &profile).expect("build spec");
    assert_eq!(spec.recipe_job_level, expected_job_lv);
    let init = ExpertState::initial(&spec);
    assert!(
        ExpertSim::is_legal(&init, &spec, ExpertAction::TrainedEye),
        "Lv100 crafter on Lv{expected_job_lv} non-expert recipe must unlock TrainedEye"
    );

    // Embedded v3 snapshot decodes real non-zero material_miracle_charges on cosmic Material Miracle recipes
    // and preserves them across v3 gzip roundtrips.
    let mm_recipes: Vec<_> = db
        .recipes()
        .iter()
        .filter(|r| r.material_miracle_charges > 0)
        .collect();
    assert!(
        !mm_recipes.is_empty(),
        "embedded v3 recipes.icexiv.gz must contain cosmic recipes with material_miracle_charges > 0"
    );
    let sample_mm = mm_recipes[0];
    let mm_spec = recipe_spec_from_id(sample_mm.id, &profile).expect("build mm spec");
    assert_eq!(
        mm_spec.material_miracle_charges,
        sample_mm.material_miracle_charges
    );
    let gz_v3 = db.to_gzip_bytes().expect("encode v3 gzip");
    let decoded = RecipeDatabase::from_gzip_bytes(&gz_v3).expect("decode v3 gzip");
    assert_eq!(
        decoded
            .recipe(sample_mm.id)
            .unwrap()
            .material_miracle_charges,
        sample_mm.material_miracle_charges
    );
    assert_eq!(decoded.recipe_job_level(38251), Some(100));
}

#[test]
fn tracker_syncs_material_miracle_and_final_appraisal_without_misattributing_careful_observation() {
    use craft_sim::{ClosedInferMode, CraftSessionOutcome, infer_closed_session_outcome_with_mode};
    use vision::ObservedCraftingBuffs;

    let profile = CrafterProfile {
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
    let mut spec = craft_sim::damaged_waterway_component_preset(&profile);
    spec.material_miracle_charges = 2;

    let mut tracker = ExpertStateTracker::new(spec.clone());
    // Step 1 initial observation
    assert!(tracker.ingest_observation(&SynthesisObservation {
        window_open: true,
        step: Some(1),
        durability: Some(ValuePair::new(
            spec.max_durability as u32,
            spec.max_durability as u32
        )),
        progress: Some(ValuePair::new(0, spec.max_progress)),
        quality: Some(ValuePair::new(0, spec.max_quality)),
        cp: Some(ValuePair::new(700, 700)),
        condition: Some(CraftCondition::Normal),
        crafter_level: Some(100),
        observed_buffs: Some(ObservedCraftingBuffs::confirmed_empty()),
        confidence: 0.95,
    }));
    assert_eq!(tracker.state().material_miracle_charges, 2);
    assert_eq!(tracker.state().buffs.careful_observation_charges, 3);

    // Same-step activation of MaterialMiracle changes orb to Sturdy:
    // MUST attribute to MaterialMiracle (charges 2->1, left=45, sturdy_streak=0) and NOT CarefulObservation!
    let mut mm_buffs = ObservedCraftingBuffs::confirmed_empty();
    mm_buffs.material_miracle = 45;
    mm_buffs.confidence = 0.95;
    assert!(tracker.ingest_observation(&SynthesisObservation {
        window_open: true,
        step: Some(1),
        durability: Some(ValuePair::new(
            spec.max_durability as u32,
            spec.max_durability as u32
        )),
        progress: Some(ValuePair::new(0, spec.max_progress)),
        quality: Some(ValuePair::new(0, spec.max_quality)),
        cp: Some(ValuePair::new(700, 700)),
        condition: Some(CraftCondition::Sturdy),
        crafter_level: Some(100),
        observed_buffs: Some(mm_buffs),
        confidence: 0.95,
    }));
    assert_eq!(tracker.state().material_miracle_left, 45);
    assert_eq!(tracker.state().material_miracle_charges, 1);
    assert_eq!(
        tracker.state().buffs.careful_observation_charges,
        3,
        "MaterialMiracle orb refresh must NOT consume CarefulObservation charges"
    );
    assert_eq!(
        tracker.history().last().map(|h| h.action),
        Some(ExpertAction::MaterialMiracle)
    );

    // Same-step FinalAppraisal activation (1 CP)
    let mut fa_buffs = ObservedCraftingBuffs::confirmed_empty();
    fa_buffs.material_miracle = 43;
    fa_buffs.final_appraisal = 5;
    fa_buffs.confidence = 0.95;
    assert!(tracker.ingest_observation(&SynthesisObservation {
        window_open: true,
        step: Some(1),
        durability: Some(ValuePair::new(
            spec.max_durability as u32,
            spec.max_durability as u32
        )),
        progress: Some(ValuePair::new(0, spec.max_progress)),
        quality: Some(ValuePair::new(0, spec.max_quality)),
        cp: Some(ValuePair::new(699, 700)),
        condition: Some(CraftCondition::Sturdy),
        crafter_level: Some(100),
        observed_buffs: Some(fa_buffs),
        confidence: 0.95,
    }));
    assert_eq!(tracker.state().buffs.final_appraisal, 5);
    assert_eq!(
        tracker.history().last().map(|h| h.action),
        Some(ExpertAction::FinalAppraisal)
    );

    // Closed-session inference with FinalAppraisal active + lethal 10 dur on Normal orb must NOT report Completed
    let mut lethal_fa_state = *tracker.state();
    lethal_fa_state.step = 15;
    lethal_fa_state.condition = CraftCondition::Normal;
    lethal_fa_state.progress = spec.max_progress.saturating_sub(100);
    lethal_fa_state.durability = 10;
    lethal_fa_state.buffs.final_appraisal = 3;
    let (outcome, _) = infer_closed_session_outcome_with_mode(
        &lethal_fa_state,
        &spec,
        Some(ExpertAction::BasicSynthesis),
        ClosedInferMode::ImmediateWithCastingSignal,
    );
    assert_eq!(
        outcome,
        CraftSessionOutcome::Failed,
        "FinalAppraisal + lethal durability must infer Failed, not Completed"
    );

    // Mid-craft attach with obs.step == None but progress > 0 must set step >= 2 to prevent step-1 openers
    let mut non_expert_spec = spec;
    non_expert_spec.is_expert = false;
    non_expert_spec.recipe_job_level = 80;
    let mut mid_tracker = ExpertStateTracker::new(non_expert_spec.clone());
    assert!(mid_tracker.ingest_observation(&SynthesisObservation {
        window_open: true,
        step: None,
        durability: Some(ValuePair::new(40, non_expert_spec.max_durability as u32)),
        progress: Some(ValuePair::new(1500, non_expert_spec.max_progress)),
        quality: Some(ValuePair::new(3000, non_expert_spec.max_quality)),
        cp: Some(ValuePair::new(450, 700)),
        condition: Some(CraftCondition::Normal),
        crafter_level: Some(100),
        observed_buffs: None,
        confidence: 0.9,
    }));
    assert!(mid_tracker.state().step >= 2);
    assert!(!ExpertSim::is_legal(
        mid_tracker.state(),
        &non_expert_spec,
        ExpertAction::TrainedEye
    ));
}

#[test]
fn required_quality_recipes_37805_38243_are_not_collectables_while_true_collectables_are() {
    use craft_rl::CollectibleGoalMode;
    use craft_sim::{UtilityWeights, terminal_winrate};

    let db = RecipeDatabase::embedded();
    let profile = owner_wvr_profile();

    // 1. Direct recipe_spec_from_id for 37805 (附加属性用的部件) & 38243 (强化菜刀用的握柄材料):
    //    always_collectable == false && required_quality == 14200 -> hard threshold, NOT collectable!
    for (rid, expected_name) in [
        (37805u32, "附加属性用的部件"),
        (38243u32, "强化菜刀用的握柄材料"),
    ] {
        let rec = db.recipe(rid).expect("recipe must exist in embedded DB");
        assert!(
            !db.is_item_collectable(rec.item_id),
            "recipe {rid} must have always_collectable=false in DB"
        );
        assert_eq!(rec.required_quality, 14_200);

        let spec = recipe_spec_from_id(rid, &profile).expect("spec from id");
        assert_eq!(spec.name_cn, expected_name);
        assert_eq!(
            (spec.max_progress, spec.max_quality, spec.max_durability),
            (5622, 14_204, 35)
        );
        assert!(
            !spec.is_collectable,
            "recipe {rid} must NOT be marked is_collectable"
        );
        assert!(!spec.is_expert);
        assert_eq!(spec.target_quality, Some(14_200));
        assert_eq!(spec.quality_tiers, [14_200, 14_200, 14_200]);
        assert_eq!(spec.utility_weights, UtilityWeights::hard_threshold());

        // Solver hard-threshold failure check: quality 14199 -> 0.0, quality 14200 -> 1.0
        let mut st_miss = ExpertState::initial(&spec);
        st_miss.progress = spec.max_progress;
        st_miss.quality = 14_199;
        assert_eq!(terminal_winrate(&st_miss, &spec), Some(0.0));

        let mut st_hit = st_miss;
        st_hit.quality = 14_200;
        assert_eq!(terminal_winrate(&st_hit, &spec), Some(1.0));

        // CollectibleGoalMode must leave single hard-threshold required_quality specs untouched
        assert_eq!(
            CollectibleGoalMode::MultiTier.apply_to_spec(&spec),
            spec,
            "MultiTier mode must not turn required_quality recipe {rid} into 3-tier"
        );
        assert_eq!(
            CollectibleGoalMode::TopTier.apply_to_spec(&spec),
            spec,
            "TopTier mode must preserve required_quality recipe {rid}"
        );
    }

    // 2. Builtin preset handle_material_preset (38243) must also have is_collectable == false
    let preset = handle_material_preset(&profile);
    assert_eq!(preset.recipe_id, Some(38243));
    assert!(!preset.is_collectable);
    assert_eq!(preset.target_quality, Some(14_200));
    assert_eq!(preset.quality_tiers, [14_200, 14_200, 14_200]);
    assert_eq!(preset.utility_weights, UtilityWeights::hard_threshold());

    // 3. Real live lookup with orange compact layout (`is_collectable_layout = Some(true)`)
    //    on WVR (5622/14204/35): must disambiguate to 38243/37805 with reqQ=14200 and is_collectable=false!
    let live_req_q = identify_recipe_from_limits_with_layout(
        (5622, 14_204, 35),
        &profile,
        Some(DoHJob::Wvr),
        Some(ValuePair::new(664, 664)),
        Some(CraftCondition::Normal),
        true,
        Some(true),
    )
    .expect("live (5622/14204/35) WVR compact layout must match");
    assert!(
        !live_req_q.is_collectable,
        "shared orange-box layout on 5622/14204/35 must NOT flip is_collectable to true"
    );
    assert_eq!(live_req_q.target_quality, Some(14_200));
    assert_eq!(live_req_q.quality_tiers, [14_200, 14_200, 14_200]);
    assert_eq!(live_req_q.utility_weights, UtilityWeights::hard_threshold());

    // 4. Same (5622/14204/35) with Normal HQ layout (`Some(false)`) matches normal HQ (37813 奥阔亚麻布)
    let live_hq = identify_recipe_from_limits_with_layout(
        (5622, 14_204, 35),
        &profile,
        Some(DoHJob::Wvr),
        Some(ValuePair::new(664, 664)),
        Some(CraftCondition::Normal),
        true,
        Some(false),
    )
    .expect("live (5622/14204/35) WVR Normal HQ layout must match");
    assert!(!live_hq.is_collectable);
    assert_eq!(live_hq.target_quality, None);
    assert!(live_hq.utility_weights.w_hq > 0.0);

    // 5. True collectable (`always_collectable == true`, non-expert, non-cosmic):
    //    must keep `is_collectable == true` and 3-tier multi_tier utility profile!
    let true_coll_rec = db
        .recipes()
        .iter()
        .find(|r| {
            !r.is_expert
                && !r.is_cosmic
                && r.max_level_scaling == 0
                && db.is_item_collectable(r.item_id)
                && db.rlvl(r.recipe_level).is_some_and(|rl| rl.job_level >= 90)
        })
        .expect("embedded DB must contain Lv90+ true collectable recipes");
    let true_coll_spec =
        recipe_spec_from_id(true_coll_rec.id, &profile).expect("true collectable spec");
    assert!(true_coll_spec.is_collectable);
    assert_eq!(true_coll_spec.target_quality, None);
    assert!(
        true_coll_spec.quality_tiers[0] < true_coll_spec.quality_tiers[2],
        "true collectable must keep 3-tier thresholds: {:?}",
        true_coll_spec.quality_tiers
    );
    assert_eq!(true_coll_spec.utility_weights.w_hq, 0.0);
    assert!(true_coll_spec.utility_weights.w_tiers[0] > 0.0);

    let true_coll_job = DoHJob::from_job_index(true_coll_rec.job_id).expect("valid job");
    let live_true_coll = identify_recipe_from_limits_with_layout(
        (
            true_coll_spec.max_progress,
            true_coll_spec.max_quality,
            true_coll_spec.max_durability,
        ),
        &profile,
        Some(true_coll_job),
        Some(ValuePair::new(764, 764)),
        Some(CraftCondition::Normal),
        true,
        Some(true),
    )
    .expect("live lookup for true collectable must match");
    assert!(live_true_coll.is_collectable);
    assert!(live_true_coll.quality_tiers[0] < live_true_coll.quality_tiers[2]);

    // 6. Cosmic Normal HQ recipe (38124, `!is_collectable && can_be_hq && required_quality == 0`)
    //    must use standard HQ probability utility, while a true Cosmic collectable (37984, U1392
    //    `refin_thresholds = [50, 60, 85]`) uses real 3-tier `[mid%, high%, 100%]` multi-tier utility!
    let cosmic_hq_spec = recipe_spec_from_id(38124, &profile).expect("cosmic HQ recipe 38124");
    assert!(!cosmic_hq_spec.is_collectable);
    assert_eq!(cosmic_hq_spec.target_quality, None);
    assert_eq!(
        cosmic_hq_spec.quality_tiers,
        [
            cosmic_hq_spec.max_quality,
            cosmic_hq_spec.max_quality,
            cosmic_hq_spec.max_quality
        ]
    );
    assert!(cosmic_hq_spec.utility_weights.w_hq > 0.0);

    let cosmic_coll_spec = recipe_spec_from_id(37984, &profile).expect("cosmic collectable 37984");
    assert!(cosmic_coll_spec.is_collectable);
    assert!(cosmic_coll_spec.quality_tiers[0] < cosmic_coll_spec.quality_tiers[1]);
    assert!(cosmic_coll_spec.quality_tiers[1] < cosmic_coll_spec.quality_tiers[2]);
    assert_eq!(
        cosmic_coll_spec.quality_tiers[2],
        cosmic_coll_spec.max_quality
    );
    assert_eq!(cosmic_coll_spec.utility_weights.w_hq, 0.0);
    assert_eq!(
        cosmic_coll_spec.utility_weights,
        UtilityWeights::multi_tier(0.30, 0.40, 0.30)
    );
}

#[test]
fn effective_max_cp_ignores_transient_none_miss_and_preserves_manual_edits() {
    use craft_session::{
        ObservedCpDebouncer, identify_recipe_from_limits_with_layout_and_cp_floor,
        reset_observed_cp_debounce, resolve_effective_max_cp_with_floor,
    };

    reset_observed_cp_debounce();

    // Base profile CP = 620 (no food/potion configured), live food CP = 764
    let mut profile = CrafterProfile {
        level: 100,
        craftsmanship: 5634,
        control: 5629,
        cp: 620,
        manipulation: true,
        heart_and_soul: true,
        quick_innovation: true,
        food: None,
        potion: None,
        splendorous_good_bonus: false,
    };
    let limits = (11250, 31520, 60);

    // Frame 1: OCR sees food CP = 764 -> effective_max_cp = 764
    let spec1 = identify_recipe_from_limits_with_layout(
        limits,
        &profile,
        Some(DoHJob::Wvr),
        Some(ValuePair::new(764, 764)),
        Some(CraftCondition::Normal),
        true,
        None,
    )
    .expect("frame 1 match");
    assert_eq!(spec1.max_cp, 764);

    // Frame 2: transient OCR miss (`obs_cp == None`) -> MUST stay 764 (never drop back to 620!)
    let spec2 = identify_recipe_from_limits_with_layout(
        limits,
        &profile,
        Some(DoHJob::Wvr),
        None,
        Some(CraftCondition::Normal),
        true,
        None,
    )
    .expect("frame 2 match");
    assert_eq!(
        spec2.max_cp, 764,
        "transient obs_cp==None must not drop food CP 764 back to base profile CP 620"
    );
    assert_eq!(
        spec1, spec2,
        "spec must remain bit-for-bit identical across transient obs_cp==None miss"
    );

    // Frame 3: mid-craft partial CP read (500/500) -> MUST stay 764
    let spec3 = identify_recipe_from_limits_with_layout(
        limits,
        &profile,
        Some(DoHJob::Wvr),
        Some(ValuePair::new(500, 500)),
        Some(CraftCondition::Normal),
        true,
        None,
    )
    .expect("frame 3 match");
    assert_eq!(spec3.max_cp, 764);

    // Manual edit (Item 816): user explicitly lowers profile CP from 620 -> 600 with obs_cp == None
    profile.cp = 600;
    let spec_manual_lower = identify_recipe_from_limits_with_layout(
        limits,
        &profile,
        Some(DoHJob::Wvr),
        None,
        Some(CraftCondition::Normal),
        true,
        None,
    )
    .expect("manual lower cp match");
    assert_eq!(
        spec_manual_lower.max_cp, 600,
        "explicit manual profile CP edit must immediately reset observed CP floor"
    );

    // Explicit reset clears cached floor even on unchanged profile
    let _ = identify_recipe_from_limits_with_layout(
        limits,
        &profile,
        Some(DoHJob::Wvr),
        Some(ValuePair::new(764, 764)),
        Some(CraftCondition::Normal),
        true,
        None,
    );
    reset_observed_cp_debounce();
    let spec_after_reset = identify_recipe_from_limits_with_layout(
        limits,
        &profile,
        Some(DoHJob::Wvr),
        None,
        Some(CraftCondition::Normal),
        true,
        None,
    )
    .expect("post-reset match");
    assert_eq!(spec_after_reset.max_cp, 600);

    // Stateless additive APIs work cleanly without relying on TLS
    assert_eq!(
        resolve_effective_max_cp_with_floor(620, None, Some(764)),
        764
    );
    let stateless = identify_recipe_from_limits_with_layout_and_cp_floor(
        limits,
        &profile,
        Some(DoHJob::Wvr),
        None,
        Some(740),
        Some(CraftCondition::Normal),
        true,
        None,
    )
    .expect("stateless floor match");
    assert_eq!(stateless.max_cp, 740);

    let mut debouncer = ObservedCpDebouncer::new();
    assert_eq!(
        debouncer.resolve(
            limits,
            &profile,
            Some(DoHJob::Wvr),
            Some(ValuePair::new(720, 720))
        ),
        720
    );
    assert_eq!(
        debouncer.resolve(limits, &profile, Some(DoHJob::Wvr), None),
        720
    );
    // Different recipe limits resets debouncer immediately
    assert_eq!(
        debouncer.resolve((5622, 14204, 35), &profile, Some(DoHJob::Wvr), None),
        600
    );
}

#[test]
fn tracker_set_spec_is_strict_noop_when_unchanged() {
    let default_profile = CrafterProfile::default();
    let spec = identify_recipe_from_limits(
        (11250, 31520, 60),
        &default_profile,
        Some(DoHJob::Wvr),
        Some(ValuePair::new(764, 764)),
        Some(CraftCondition::Normal),
        true,
    )
    .expect("identify waterway");
    let mut tracker = ExpertStateTracker::new(spec.clone());

    let obs1 = SynthesisObservation {
        window_open: true,
        step: Some(1),
        durability: Some(ValuePair::new(60, 60)),
        progress: Some(ValuePair::new(0, 11250)),
        quality: Some(ValuePair::new(0, 31520)),
        cp: Some(ValuePair::new(764, 764)),
        condition: Some(CraftCondition::Normal),
        crafter_level: Some(100),
        observed_buffs: None,
        confidence: 0.96,
    };
    assert!(tracker.ingest_observation(&obs1));
    let obs2 = SynthesisObservation {
        window_open: true,
        step: Some(2),
        durability: Some(ValuePair::new(50, 60)),
        progress: Some(ValuePair::new(945, 11250)),
        quality: Some(ValuePair::new(0, 31520)),
        cp: Some(ValuePair::new(758, 764)),
        condition: Some(CraftCondition::Normal),
        crafter_level: Some(100),
        observed_buffs: None,
        confidence: 0.96,
    };
    assert!(tracker.ingest_observation(&obs2));
    assert!(tracker.efficiency_alert().is_some());

    let state_before = *tracker.state();
    let history_len_before = tracker.history().len();
    let alert_before = tracker.efficiency_alert().cloned();

    // Passing logically identical spec is a strict no-op: returns false, mutates nothing
    assert!(
        !tracker.set_spec_if_changed(spec.clone()),
        "identical spec must be a strict no-op"
    );
    assert_eq!(*tracker.state(), state_before);
    assert_eq!(tracker.history().len(), history_len_before);
    assert_eq!(tracker.efficiency_alert().cloned(), alert_before);

    // Changing a logical field (e.g. manual lower CP / updated base_progress) applies immediately
    let mut edited = spec;
    edited.base_progress = 315;
    edited.max_cp = 600;
    assert!(tracker.set_spec_if_changed(edited));
    assert_eq!(tracker.spec().base_progress, 315);
    assert_eq!(tracker.spec().max_cp, 600);
    assert!(tracker.efficiency_alert().is_none());
}

#[test]
fn tracker_same_step_tricks_divergence_syncs_condition_cp_and_iq_without_corrupting_history() {
    let mut prof = owner_wvr_profile();
    prof.cp = 668;
    prof.set_specialist(true);
    let spec = damaged_waterway_component_preset(&prof);
    let mut tracker = ExpertStateTracker::new(spec.clone());

    // Join mid-craft at Step #54 Good with drifted InnerQuiet = 4
    let obs_step54_good = SynthesisObservation {
        window_open: true,
        step: Some(54),
        durability: Some(ValuePair::new(15, 60)),
        progress: Some(ValuePair::new(2740, spec.max_progress)),
        quality: Some(ValuePair::new(4975, spec.max_quality)),
        cp: Some(ValuePair::new(466, 668)),
        condition: Some(CraftCondition::Good),
        crafter_level: Some(100),
        observed_buffs: Some(ObservedCraftingBuffs {
            inner_quiet: 4,
            confidence: 0.94,
            ..Default::default()
        }),
        confidence: 0.96,
    };
    assert!(tracker.ingest_confirmed_observation(&obs_step54_good));
    assert_eq!(tracker.state().step, 54);
    assert_eq!(tracker.state().condition, CraftCondition::Good);
    assert_eq!(tracker.state().cp, 466);
    assert_eq!(tracker.state().buffs.inner_quiet, 4);
    assert_eq!(tracker.state().buffs.careful_observation_charges, 3);
    assert!(tracker.history().is_empty());

    // Player casts TricksOfTheTrade (+20 CP, Good -> Sturdy, P/Q/D unchanged) while raw_step stays clamped at 54,
    // and high-confidence observed_buffs shows true InnerQuiet = 8.
    let obs_tricks_clamped = SynthesisObservation {
        window_open: true,
        step: Some(54),
        durability: Some(ValuePair::new(15, 60)),
        progress: Some(ValuePair::new(2740, spec.max_progress)),
        quality: Some(ValuePair::new(4975, spec.max_quality)),
        cp: Some(ValuePair::new(486, 668)),
        condition: Some(CraftCondition::Sturdy),
        crafter_level: Some(100),
        observed_buffs: Some(ObservedCraftingBuffs {
            inner_quiet: 8,
            confidence: 0.95,
            ..Default::default()
        }),
        confidence: 0.96,
    };
    assert!(tracker.ingest_confirmed_observation(&obs_tricks_clamped));
    assert_eq!(tracker.state().condition, CraftCondition::Sturdy);
    assert_eq!(tracker.state().cp, 486);
    assert_eq!(
        tracker.state().buffs.inner_quiet,
        8,
        "high-confidence observed_buffs must self-heal drifted InnerQuiet 4 -> 8"
    );
    assert_eq!(
        tracker.state().buffs.careful_observation_charges,
        3,
        "TricksOfTheTrade (+20 CP) on clamped step must NOT consume CarefulObservation charges"
    );
    assert!(
        tracker.history().is_empty(),
        "clamped-step TricksOfTheTrade sync must NOT push a bogus CarefulObservation into history"
    );

    // Same-step condition change (Sturdy -> Centered) MUST immediately sync state.condition so
    // the solver reacts to the new orb, WITHOUT guessing or deducting CarefulObservation charges
    // (availability is driven exclusively by stateless bright=3/dim=0 hotbar dim detection).
    let obs_careful = SynthesisObservation {
        condition: Some(CraftCondition::Centered),
        ..obs_tricks_clamped.clone()
    };
    assert!(tracker.ingest_confirmed_observation(&obs_careful));
    assert_eq!(tracker.state().condition, CraftCondition::Centered);
    assert_eq!(
        tracker.state().buffs.careful_observation_charges,
        3,
        "same-step condition change must NOT deduct CarefulObservation charges in tracker"
    );
    assert!(
        tracker.history().is_empty(),
        "same-step condition change must NOT push a guessed CarefulObservation into history"
    );

    // Unconfirmed single-frame sanitize_observation keeps durability clamped on same step (max_drop = 0),
    // while confirmed 2-frame same-step P/Q/D movement syncs plausible durability drop (<= 20) + progress!
    let obs_pqd_clamped = SynthesisObservation {
        window_open: true,
        step: Some(54),
        durability: Some(ValuePair::new(5, 60)),
        progress: Some(ValuePair::new(3500, spec.max_progress)),
        quality: Some(ValuePair::new(4975, spec.max_quality)),
        cp: Some(ValuePair::new(486, 668)),
        condition: Some(CraftCondition::Normal),
        crafter_level: Some(100),
        observed_buffs: Some(ObservedCraftingBuffs {
            inner_quiet: 8,
            confidence: 0.95,
            ..Default::default()
        }),
        confidence: 0.96,
    };
    let preview = tracker.sanitize_observation(&obs_pqd_clamped);
    assert_eq!(
        preview.durability.map(|d| d.current),
        Some(15),
        "single-frame unconfirmed preview must still clamp same-step durability drops"
    );
    assert!(tracker.ingest_confirmed_observation(&obs_pqd_clamped));
    assert_eq!(tracker.state().progress, 3500);
    assert_eq!(tracker.state().durability, 5);
    assert_eq!(tracker.state().condition, CraftCondition::Normal);
    assert_eq!(
        tracker.state().buffs.careful_observation_charges,
        3,
        "clamped-step P/Q/D movement must NOT steal CarefulObservation charges"
    );
}

#[test]
fn tracker_step_alternatives_continuity_tie_breaker_rescues_clamped_and_implausible_steps() {
    let mut prof = owner_wvr_profile();
    prof.cp = 668;
    prof.set_specialist(true);
    let spec = damaged_waterway_component_preset(&prof);
    let mut tracker = ExpertStateTracker::new(spec.clone());

    // Lock mid-craft at Step #53
    let obs_s53 = SynthesisObservation {
        window_open: true,
        step: Some(53),
        durability: Some(ValuePair::new(25, 60)),
        progress: Some(ValuePair::new(2740, spec.max_progress)),
        quality: Some(ValuePair::new(4000, spec.max_quality)),
        cp: Some(ValuePair::new(480, 668)),
        condition: Some(CraftCondition::Normal),
        crafter_level: Some(100),
        observed_buffs: None,
        confidence: 0.95,
    };
    assert!(tracker.ingest_observation(&obs_s53));
    assert_eq!(tracker.state().step, 53);

    // Case 1: Regression (raw step clipped to 5) with step_alternatives containing both prev (53) and prev+1 (54) -> prefers prev+1 (54).
    let obs_clipped_to_5 = SynthesisObservation {
        step: Some(5),
        durability: Some(ValuePair::new(15, 60)),
        quality: Some(ValuePair::new(4975, spec.max_quality)),
        cp: Some(ValuePair::new(462, 668)),
        ..obs_s53.clone()
    };
    let san_regress_next =
        tracker.sanitize_observation_with_step_alternatives(&obs_clipped_to_5, &[53, 54]);
    assert_eq!(
        san_regress_next.step,
        Some(54),
        "regression must prefer prev_step + 1 over prev_step in step_alternatives"
    );

    // Case 2: Regression with only prev_step (53) in step_alternatives -> keeps prev_step (53).
    let san_regress_prev =
        tracker.sanitize_observation_with_step_alternatives(&obs_clipped_to_5, &[53]);
    assert_eq!(san_regress_prev.step, Some(53));

    // Case 3: Implausible forward jump (> +2, e.g. 53 -> 84) with prev_step + 1 (54) in step_alternatives -> rescues to 54.
    let obs_jump_84 = SynthesisObservation {
        step: Some(84),
        durability: Some(ValuePair::new(15, 60)),
        quality: Some(ValuePair::new(4975, spec.max_quality)),
        cp: Some(ValuePair::new(462, 668)),
        ..obs_s53.clone()
    };
    let san_jump = tracker.sanitize_observation_with_step_alternatives(&obs_jump_84, &[54]);
    assert_eq!(
        san_jump.step,
        Some(54),
        "implausible jump > +2 must rescue to prev_step + 1 when present in step_alternatives"
    );

    // Case 4: Missing primary step (None) with prev_step + 1 (54) in step_alternatives -> rescues to 54.
    let obs_none_step = SynthesisObservation {
        step: None,
        durability: Some(ValuePair::new(15, 60)),
        quality: Some(ValuePair::new(4975, spec.max_quality)),
        cp: Some(ValuePair::new(462, 668)),
        ..obs_s53.clone()
    };
    let san_none = tracker.sanitize_observation_with_step_alternatives(&obs_none_step, &[54]);
    assert_eq!(san_none.step, Some(54));

    // Case 5: Full ingest_observation_with_step_alternatives advances tracker cleanly from 53 -> 54 without arming a bogus jump.
    assert!(tracker.ingest_observation_with_step_alternatives(&obs_clipped_to_5, &[54]));
    assert_eq!(tracker.state().step, 54);
    assert_eq!(tracker.state().durability, 15);
    assert_eq!(tracker.state().quality, 4975);
}

#[test]
fn tracker_inner_quiet_self_heal_uses_slot_confidence_despite_unrecognized_slots() {
    let mut prof = owner_wvr_profile();
    prof.cp = 668;
    prof.set_specialist(true);
    let spec = damaged_waterway_component_preset(&prof);
    let mut tracker = ExpertStateTracker::new(spec.clone());

    let obs_open = SynthesisObservation {
        window_open: true,
        step: Some(20),
        durability: Some(ValuePair::new(30, 60)),
        progress: Some(ValuePair::new(2000, spec.max_progress)),
        quality: Some(ValuePair::new(4000, spec.max_quality)),
        cp: Some(ValuePair::new(500, 668)),
        condition: Some(CraftCondition::Normal),
        crafter_level: Some(100),
        observed_buffs: Some(ObservedCraftingBuffs {
            inner_quiet: 4,
            confidence: 0.92,
            ..Default::default()
        }),
        confidence: 0.95,
    };
    assert!(tracker.ingest_confirmed_observation(&obs_open));
    assert_eq!(tracker.state().buffs.inner_quiet, 4);

    // Unrelated buff slot is unrecognized (unrecognized_slots == 1, overall panel confidence == 0.42 < 0.58),
    // so `is_high_confidence()` is FALSE, while InnerQuiet slot itself is confident (`has_confident_inner_quiet() == true`).
    let mut partial_confident_iq = ObservedCraftingBuffs {
        inner_quiet: 8,
        unrecognized_slots: 1,
        confidence: 0.42,
        slots: vec![ObservedBuffSlot {
            row: 0,
            col: 0,
            kind: CraftingBuffKind::InnerQuiet,
            label_cn: "内静".to_string(),
            value: Some(8),
            name_score: 0.80,
            value_confidence: 0.78,
            layout: BuffSlotLayout::default_at(0, 0),
        }],
        ..Default::default()
    };
    assert!(!partial_confident_iq.is_high_confidence());
    assert!(partial_confident_iq.has_confident_inner_quiet());

    let obs_iq8 = SynthesisObservation {
        observed_buffs: Some(partial_confident_iq.clone()),
        ..obs_open.clone()
    };
    assert!(tracker.ingest_confirmed_observation(&obs_iq8));
    assert_eq!(
        tracker.state().buffs.inner_quiet,
        8,
        "confident InnerQuiet slot must self-heal even when unrelated buff slots lower overall panel confidence"
    );

    // Conversely, a low-confidence noisy InnerQuiet digit on an unconfident panel must NOT overwrite IQ!
    partial_confident_iq.inner_quiet = 3;
    partial_confident_iq.slots[0].value = Some(3);
    partial_confident_iq.slots[0].name_score = 0.56;
    partial_confident_iq.slots[0].value_confidence = 0.20;
    assert!(!partial_confident_iq.is_high_confidence());
    assert!(!partial_confident_iq.has_confident_inner_quiet());

    let obs_noisy_iq3 = SynthesisObservation {
        observed_buffs: Some(partial_confident_iq),
        ..obs_open
    };
    let _ = tracker.ingest_confirmed_observation(&obs_noisy_iq3);
    assert_eq!(
        tracker.state().buffs.inner_quiet,
        8,
        "low-confidence InnerQuiet digit must NOT overwrite tracked InnerQuiet"
    );
}

#[test]
fn embedded_recipe_db_v4_contains_all_136_good_175_tools_and_928_doh_main_hands() {
    use flate2::Compression;
    use flate2::write::GzEncoder;
    use std::io::Write;

    let db = RecipeDatabase::embedded();
    assert_eq!(
        db.good_175_tool_ids().len(),
        136,
        "CN 7.55 GathererCrafterTool (col[0]==1 && col[1]==25) must contain all 136 DoH 1.75x tools"
    );
    assert_eq!(
        db.doh_main_hand_tools().len(),
        928,
        "CN 7.55 Item DoH MainHand metadata must contain all 928 MainHand tools"
    );
    assert!(db.good_175_tool_ids().windows(2).all(|w| w[0] < w[1]));
    assert!(
        db.doh_main_hand_tools()
            .windows(2)
            .all(|w| w[0].item_id < w[1].item_id)
    );

    // 6.x Splendorous Stages 3..=7 & 7.x Cosmic Stages 9..=20 -> 1.75x (including HQ/Collectable normalization)
    for id in [38737u32, 41191, 45679, 49153, 51785] {
        assert!(db.is_good_175_tool(id), "tool {id} must be 1.75x");
        assert!(
            db.is_good_175_tool(id + 1_000_000),
            "HQ-offset tool {id} must normalize and match 1.75x"
        );
        assert!(
            db.is_good_175_tool(id + 500_000),
            "Collectable-offset tool {id} must normalize and match 1.75x"
        );
        let meta = db
            .doh_main_hand_tool(id)
            .unwrap_or_else(|| panic!("missing DoH tool metadata for {id}"));
        assert!(!meta.name.is_empty());
        assert!(meta.icon_id > 0);
    }

    // 5.5 Resplendent (33154), Splendorous Stg 1 (38715), Cosmic Stg 1 (45591) -> NOT 1.75x,
    // yet MUST still have localized name & icon_id in doh_main_hand_tools.
    for id in [33154u32, 38715, 45591] {
        assert!(!db.is_good_175_tool(id), "tool {id} must NOT be 1.75x");
        let meta = db
            .doh_main_hand_tool(id)
            .unwrap_or_else(|| panic!("missing 1.50x DoH tool metadata for {id}"));
        assert!(!meta.name.is_empty());
        assert!(meta.icon_id > 0);
    }
    assert!(!db.is_good_175_tool(0));
    assert!(db.doh_main_hand_tool(0).is_none());

    // Deterministic v4 gzip round-trip preserves both tables identically
    let bytes = db.to_gzip_bytes().expect("encode v4 snapshot");
    let roundtrip = RecipeDatabase::from_gzip_bytes(&bytes).expect("decode v4 snapshot");
    assert_eq!(roundtrip.good_175_tool_ids(), db.good_175_tool_ids());
    assert_eq!(roundtrip.doh_main_hand_tools(), db.doh_main_hand_tools());

    // Backward-compatible deserialization of a minimal v3 snapshot (no v4 sections)
    let mut raw_v3 = Vec::new();
    raw_v3.extend_from_slice(b"ICXR");
    raw_v3.extend_from_slice(&3u32.to_le_bytes());
    let ver = b"test-v3";
    raw_v3.extend_from_slice(&(ver.len() as u16).to_le_bytes());
    raw_v3.extend_from_slice(ver);
    for _ in 0..4 {
        raw_v3.extend_from_slice(&0u32.to_le_bytes()); // rlvls, level_adjust, recipes, items
    }
    let mut enc = GzEncoder::new(Vec::new(), Compression::default());
    enc.write_all(&raw_v3).expect("write v3");
    let gz_v3 = enc.finish().expect("finish v3");
    let parsed_v3 = RecipeDatabase::from_gzip_bytes(&gz_v3).expect("decode legacy v3");
    assert_eq!(parsed_v3.game_version(), "test-v3");
    assert!(parsed_v3.good_175_tool_ids().is_empty());
    assert!(parsed_v3.doh_main_hand_tools().is_empty());
}

#[test]
fn tracker_specialist_setters_clamp_by_specialist_level_and_active_state() {
    let mut prof = owner_wvr_profile();
    prof.set_specialist(true);
    let mut spec = damaged_waterway_component_preset(&prof);
    spec.job_level = 100;
    let mut tracker = ExpertStateTracker::new(spec.clone());

    // Initial specialist state: co=3, hs=true, qi=true
    assert_eq!(tracker.state().buffs.careful_observation_charges, 3);
    assert!(tracker.state().buffs.heart_and_soul_available);
    assert!(tracker.state().buffs.quick_innovation_available);

    // CarefulObservation clamping (upper bound 3) and change detection
    assert!(!tracker.set_careful_observation_charges(5));
    assert_eq!(tracker.state().buffs.careful_observation_charges, 3);
    assert!(tracker.set_careful_observation_charges(1));
    assert_eq!(tracker.state().buffs.careful_observation_charges, 1);
    assert!(!tracker.set_careful_observation_charges(1));
    assert!(tracker.set_careful_observation_charges(0));
    assert_eq!(tracker.state().buffs.careful_observation_charges, 0);
    assert!(tracker.set_careful_observation_charges(1));
    assert_eq!(tracker.state().buffs.careful_observation_charges, 1);

    // HeartAndSoul: active flag forces available -> false
    assert!(tracker.set_heart_and_soul_available(false));
    assert!(!tracker.state().buffs.heart_and_soul_available);
    assert!(!tracker.set_heart_and_soul_available(false));
    assert!(tracker.set_heart_and_soul_available(true));
    assert!(tracker.state().buffs.heart_and_soul_available);
    tracker.buffs_mut().heart_and_soul_active = true;
    assert!(tracker.set_heart_and_soul_available(true));
    assert!(!tracker.state().buffs.heart_and_soul_available);
    assert!(!tracker.set_heart_and_soul_available(true));

    // QuickInnovation toggle
    assert!(tracker.set_quick_innovation_available(false));
    assert!(!tracker.state().buffs.quick_innovation_available);
    assert!(tracker.set_quick_innovation_available(true));
    assert!(tracker.state().buffs.quick_innovation_available);

    // Non-specialist always clamps to 0 / false
    let mut non_spec = spec.clone();
    non_spec.specialist = false;
    let mut non_spec_tracker = ExpertStateTracker::new(non_spec);
    assert!(!non_spec_tracker.set_careful_observation_charges(1));
    assert!(!non_spec_tracker.set_heart_and_soul_available(true));
    assert!(!non_spec_tracker.set_quick_innovation_available(true));
    assert_eq!(
        non_spec_tracker.state().buffs.careful_observation_charges,
        0
    );
    assert!(!non_spec_tracker.state().buffs.heart_and_soul_available);
    assert!(!non_spec_tracker.state().buffs.quick_innovation_available);

    // Low job levels clamp per-skill unlock thresholds (55 / 86 / 96)
    let mut lv50 = spec.clone();
    lv50.job_level = 50;
    let mut t50 = ExpertStateTracker::new(lv50);
    assert!(!t50.set_careful_observation_charges(1));
    assert!(!t50.set_heart_and_soul_available(true));
    assert!(!t50.set_quick_innovation_available(true));

    let mut lv85 = spec;
    lv85.job_level = 85;
    let mut t85 = ExpertStateTracker::new(lv85);
    assert!(t85.set_careful_observation_charges(1));
    assert_eq!(t85.state().buffs.careful_observation_charges, 1);
    assert!(!t85.set_heart_and_soul_available(true));
    assert!(!t85.set_quick_innovation_available(true));
}

#[test]
fn tracker_trained_perfection_setter_guards_level_and_active_buff_independent_of_specialist() {
    // 1. Non-specialist Lv.100: starts available, toggles cleanly, and clamps to false while active
    let mut prof = owner_wvr_profile();
    prof.set_specialist(false);
    let mut spec = damaged_waterway_component_preset(&prof);
    spec.job_level = 100;
    spec.specialist = false;
    let mut tracker = ExpertStateTracker::new(spec.clone());

    assert!(tracker.state().buffs.trained_perfection_available);
    assert!(!tracker.state().buffs.trained_perfection_active);
    assert!(!tracker.set_trained_perfection_available(true));
    assert!(tracker.set_trained_perfection_available(false));
    assert!(!tracker.state().buffs.trained_perfection_available);
    assert!(!tracker.set_trained_perfection_available(false));
    assert!(tracker.set_trained_perfection_available(true));
    assert!(tracker.state().buffs.trained_perfection_available);

    // Active buff guard: never re-enable while `trained_perfection_active` is up
    tracker.buffs_mut().trained_perfection_active = true;
    assert!(tracker.set_trained_perfection_available(true));
    assert!(!tracker.state().buffs.trained_perfection_available);
    assert!(!tracker.set_trained_perfection_available(true));
    assert!(!tracker.state().buffs.trained_perfection_available);

    // Once active buff is consumed, can be re-enabled only when !active
    tracker.buffs_mut().trained_perfection_active = false;
    assert!(tracker.set_trained_perfection_available(true));
    assert!(tracker.state().buffs.trained_perfection_available);

    // 2. Lv.<100 guard (even when specialist == true): always clamps to false
    let mut lv99 = spec;
    lv99.job_level = 99;
    lv99.specialist = true;
    let mut t99 = ExpertStateTracker::new(lv99);
    assert!(!t99.state().buffs.trained_perfection_available);
    assert!(!t99.set_trained_perfection_available(true));
    assert!(!t99.state().buffs.trained_perfection_available);
    assert!(!t99.set_trained_perfection_available(false));
}

#[test]
fn tracker_same_step_condition_change_updates_condition_without_deducting_careful_observation() {
    use vision::ObservedCraftingBuffs;

    let mut prof = owner_wvr_profile();
    prof.set_specialist(true);
    let mut spec = damaged_waterway_component_preset(&prof);
    spec.material_miracle_charges = 2;
    let mut tracker = ExpertStateTracker::new(spec.clone());

    let obs_step1 = SynthesisObservation {
        window_open: true,
        step: Some(1),
        durability: Some(ValuePair::new(
            u32::from(spec.max_durability),
            u32::from(spec.max_durability),
        )),
        progress: Some(ValuePair::new(0, spec.max_progress)),
        quality: Some(ValuePair::new(0, spec.max_quality)),
        cp: Some(ValuePair::new(
            u32::from(spec.max_cp),
            u32::from(spec.max_cp),
        )),
        condition: Some(CraftCondition::Normal),
        crafter_level: Some(100),
        observed_buffs: Some(ObservedCraftingBuffs::confirmed_empty()),
        confidence: 0.98,
    };
    assert!(tracker.ingest_observation(&obs_step1));
    assert_eq!(tracker.state().buffs.careful_observation_charges, 3);

    // Same-step condition change (Normal -> Good) must update condition & return true,
    // while preserving careful_observation_charges == 3 (no count drift or flicker).
    let obs_good = SynthesisObservation {
        condition: Some(CraftCondition::Good),
        ..obs_step1.clone()
    };
    assert!(tracker.ingest_observation(&obs_good));
    assert_eq!(tracker.state().condition, CraftCondition::Good);
    assert_eq!(tracker.state().buffs.careful_observation_charges, 3);

    // Same-step condition change during active MaterialMiracle 45s also updates condition cleanly
    // without touching careful_observation_charges.
    let mut mm_buffs = ObservedCraftingBuffs::confirmed_empty();
    mm_buffs.material_miracle = 45;
    mm_buffs.confidence = 0.96;
    let obs_mm = SynthesisObservation {
        condition: Some(CraftCondition::Sturdy),
        observed_buffs: Some(mm_buffs.clone()),
        ..obs_step1.clone()
    };
    assert!(tracker.ingest_observation(&obs_mm));
    assert_eq!(tracker.state().material_miracle_left, 45);
    assert_eq!(tracker.state().buffs.careful_observation_charges, 3);

    let mut mm_later = mm_buffs;
    mm_later.material_miracle = 42;
    let obs_mm_orb = SynthesisObservation {
        condition: Some(CraftCondition::Pliant),
        observed_buffs: Some(mm_later),
        ..obs_step1
    };
    assert!(tracker.ingest_observation(&obs_mm_orb));
    assert_eq!(tracker.state().condition, CraftCondition::Pliant);
    assert_eq!(tracker.state().buffs.careful_observation_charges, 3);
}

#[test]
fn tracker_sync_observed_buffs_handles_primed_quick_innovation_without_hurting_regular_innovation()
{
    use vision::{CraftingBuffKind, ObservedBuffSlot, ObservedCraftingBuffs};

    let mut prof = owner_wvr_profile();
    prof.set_specialist(true);
    let spec = damaged_waterway_component_preset(&prof);

    // Case 1: Primed QuickInnovation -> innovation == 3 with 0 CP drop consumes quick_innovation_available
    // (even via sync_observed_buffs when step advances with 0 CP drop, e.g. step OCR catch-up).
    let mut tracker_qi = ExpertStateTracker::new(spec.clone());
    let obs_s1 = SynthesisObservation {
        window_open: true,
        step: Some(1),
        durability: Some(ValuePair::new(60, 60)),
        progress: Some(ValuePair::new(0, spec.max_progress)),
        quality: Some(ValuePair::new(0, spec.max_quality)),
        cp: Some(ValuePair::new(
            u32::from(spec.max_cp),
            u32::from(spec.max_cp),
        )),
        condition: Some(CraftCondition::Normal),
        crafter_level: Some(100),
        observed_buffs: Some(ObservedCraftingBuffs::confirmed_empty()),
        confidence: 0.98,
    };
    assert!(tracker_qi.ingest_observation(&obs_s1));
    // Advance to step 2 (Observe / MuscleMemory) with Primed orb so step > 1
    let mm_out = ExpertSim::apply_step(
        tracker_qi.state(),
        tracker_qi.spec(),
        ExpertAction::MuscleMemory,
        true,
        CraftCondition::Primed,
    )
    .expect("muscle memory");
    let obs_s2_primed = SynthesisObservation {
        step: Some(2),
        durability: Some(ValuePair::new(u32::from(mm_out.next_state.durability), 60)),
        progress: Some(ValuePair::new(
            mm_out.next_state.progress,
            spec.max_progress,
        )),
        quality: Some(ValuePair::new(0, spec.max_quality)),
        cp: Some(ValuePair::new(
            u32::from(mm_out.next_state.cp),
            u32::from(spec.max_cp),
        )),
        condition: Some(CraftCondition::Primed),
        observed_buffs: Some(ObservedCraftingBuffs {
            muscle_memory: 5,
            confidence: 0.96,
            ..Default::default()
        }),
        ..obs_s1.clone()
    };
    assert!(tracker_qi.ingest_observation(&obs_s2_primed));
    assert!(tracker_qi.state().buffs.quick_innovation_available);

    // Trigger sync_observed_buffs directly on step 2 -> 3 jump (no CP drop, innovation = 3 from Primed QI)
    let obs_qi_primed_sync = SynthesisObservation {
        step: Some(3),
        observed_buffs: Some(ObservedCraftingBuffs {
            muscle_memory: 4,
            innovation: 3,
            confidence: 0.96,
            ..Default::default()
        }),
        ..obs_s2_primed.clone()
    };
    assert!(tracker_qi.ingest_observation(&obs_qi_primed_sync));
    assert_eq!(tracker_qi.state().buffs.innovation, 3);
    assert!(
        !tracker_qi.state().buffs.quick_innovation_available,
        "Primed QuickInnovation (0 CP drop -> innovation=3) must consume quick_innovation_available"
    );

    // Case 2: Partial-occlusion slot path also catches Primed QuickInnovation (0 CP drop -> innovation=3)
    let mut tracker_partial = ExpertStateTracker::new(spec.clone());
    assert!(tracker_partial.ingest_observation(&obs_s1));
    assert!(tracker_partial.ingest_observation(&obs_s2_primed));
    let partial_qi = SynthesisObservation {
        step: Some(3),
        observed_buffs: Some(ObservedCraftingBuffs {
            innovation: 3,
            confidence: 0.40,
            unrecognized_slots: 1,
            slots: vec![ObservedBuffSlot {
                row: 0,
                col: 0,
                kind: CraftingBuffKind::Innovation,
                label_cn: "改革".to_string(),
                value: Some(3),
                name_score: 0.90,
                value_confidence: 0.92,
                layout: vision::BuffSlotLayout::default_at(0, 0),
            }],
            ..Default::default()
        }),
        ..obs_s2_primed.clone()
    };
    assert!(tracker_partial.ingest_observation(&partial_qi));
    assert_eq!(tracker_partial.state().buffs.innovation, 3);
    assert!(!tracker_partial.state().buffs.quick_innovation_available);

    // Case 3: Regular 18 CP Innovation on Normal (4 turns) and Primed (6 turns) MUST NOT consume quick_innovation_available
    for (cond, expected_inno) in [(CraftCondition::Normal, 4u8), (CraftCondition::Primed, 6u8)] {
        let mut tracker_reg = ExpertStateTracker::new(spec.clone());
        assert!(tracker_reg.ingest_observation(&obs_s1));
        let mut s2 = obs_s2_primed.clone();
        s2.condition = Some(cond);
        assert!(tracker_reg.ingest_observation(&s2));
        let inno_out = ExpertSim::apply_step(
            tracker_reg.state(),
            tracker_reg.spec(),
            ExpertAction::Innovation,
            true,
            CraftCondition::Normal,
        )
        .expect("regular innovation");
        assert_eq!(inno_out.next_state.buffs.innovation, expected_inno);
        let obs_reg_inno = SynthesisObservation {
            step: Some(3),
            durability: Some(ValuePair::new(
                u32::from(inno_out.next_state.durability),
                60,
            )),
            progress: Some(ValuePair::new(
                inno_out.next_state.progress,
                spec.max_progress,
            )),
            quality: Some(ValuePair::new(
                inno_out.next_state.quality,
                spec.max_quality,
            )),
            cp: Some(ValuePair::new(
                u32::from(inno_out.next_state.cp),
                u32::from(spec.max_cp),
            )),
            condition: Some(CraftCondition::Normal),
            observed_buffs: Some(ObservedCraftingBuffs {
                muscle_memory: 4,
                innovation: expected_inno,
                confidence: 0.96,
                ..Default::default()
            }),
            ..obs_s1.clone()
        };
        assert!(tracker_reg.ingest_observation(&obs_reg_inno));
        assert!(
            tracker_reg.state().buffs.quick_innovation_available,
            "regular 18 CP Innovation ({cond:?} -> {expected_inno}) must NOT consume quick_innovation_available"
        );
    }

    // Case 4: Frame skip over regular 18 CP Innovation (4 turns) + BasicTouch (18 CP -> innovation=3)
    // drops CP by 36 -> must NOT falsely consume quick_innovation_available!
    let mut tracker_skip = ExpertStateTracker::new(spec.clone());
    assert!(tracker_skip.ingest_observation(&obs_s1));
    assert!(tracker_skip.ingest_observation(&obs_s2_primed));
    let obs_skip_inno3 = SynthesisObservation {
        step: Some(4),
        durability: Some(ValuePair::new(40, 60)),
        progress: Some(ValuePair::new(
            mm_out.next_state.progress,
            spec.max_progress,
        )),
        quality: Some(ValuePair::new(600, spec.max_quality)),
        cp: Some(ValuePair::new(
            u32::from(mm_out.next_state.cp - 36),
            u32::from(spec.max_cp),
        )),
        condition: Some(CraftCondition::Normal),
        observed_buffs: Some(ObservedCraftingBuffs {
            inner_quiet: 1,
            muscle_memory: 3,
            innovation: 3,
            confidence: 0.96,
            ..Default::default()
        }),
        ..obs_s1
    };
    assert!(tracker_skip.ingest_confirmed_observation(&obs_skip_inno3));
    assert_eq!(tracker_skip.state().buffs.innovation, 3);
    assert!(
        tracker_skip.state().buffs.quick_innovation_available,
        "regular Innovation + 1 step (CP dropped by 36, innovation=3) must NOT consume quick_innovation_available"
    );
}

#[test]
fn tracker_occlusion_same_craft_resume_preserves_limited_use_flags_and_history() {
    let mut prof = owner_wvr_profile();
    prof.set_specialist(true);
    let mut spec = damaged_waterway_component_preset(&prof);
    spec.stellar_steady_hand_charges = 2;
    let mut tracker = ExpertStateTracker::new(spec.clone());

    let obs_s1 = SynthesisObservation {
        window_open: true,
        step: Some(1),
        durability: Some(ValuePair::new(60, 60)),
        progress: Some(ValuePair::new(0, spec.max_progress)),
        quality: Some(ValuePair::new(0, spec.max_quality)),
        cp: Some(ValuePair::new(
            u32::from(spec.max_cp),
            u32::from(spec.max_cp),
        )),
        condition: Some(CraftCondition::Normal),
        crafter_level: Some(100),
        observed_buffs: Some(ObservedCraftingBuffs::confirmed_empty()),
        confidence: 0.99,
    };
    assert!(tracker.ingest_observation(&obs_s1));

    // Step 2: TrainedPerfection (consumes trained_perfection_available -> false)
    let mut tp_buffs = ObservedCraftingBuffs::confirmed_empty();
    tp_buffs.trained_perfection_active = true;
    tp_buffs.confidence = 0.99;
    let obs_s2_tp = SynthesisObservation {
        step: Some(2),
        observed_buffs: Some(tp_buffs),
        ..obs_s1.clone()
    };
    assert!(tracker.ingest_observation(&obs_s2_tp));
    assert!(!tracker.state().buffs.trained_perfection_available);
    assert!(tracker.state().buffs.trained_perfection_active);
    assert_eq!(
        tracker.last_transition_action().map(|(a, _)| a),
        Some(ExpertAction::TrainedPerfection)
    );

    // Simulate reaching step #19 with consumed specialist & duty charges
    tracker.set_careful_observation_charges(1);
    tracker.set_heart_and_soul_available(false);
    tracker.set_quick_innovation_available(false);
    tracker.set_steady_hand_charges(1);
    let obs_s19 = SynthesisObservation {
        step: Some(19),
        durability: Some(ValuePair::new(30, 60)),
        progress: Some(ValuePair::new(8000, spec.max_progress)),
        quality: Some(ValuePair::new(15000, spec.max_quality)),
        cp: Some(ValuePair::new(300, u32::from(spec.max_cp))),
        observed_buffs: Some(ObservedCraftingBuffs::confirmed_empty()),
        ..obs_s1.clone()
    };
    assert!(tracker.ingest_confirmed_observation(&obs_s19));
    tracker.set_session_active(true);
    let history_len_before = tracker.history().len();
    assert_eq!(tracker.state().step, 19);
    assert!(!tracker.state().buffs.trained_perfection_available);

    // Window closes (occluded / hidden) -> last_window_open becomes false
    let closed_obs = SynthesisObservation {
        window_open: false,
        ..Default::default()
    };
    assert!(tracker.ingest_observation(&closed_obs));

    // Reopen SAME craft at step #19: MUST NOT reset tracker!
    assert!(tracker.ingest_observation(&obs_s19));
    assert_eq!(tracker.state().step, 19);
    assert!(
        !tracker.state().buffs.trained_perfection_available,
        "reopening same suspended craft must preserve trained_perfection_available == false"
    );
    assert_eq!(tracker.state().buffs.careful_observation_charges, 1);
    assert!(!tracker.state().buffs.heart_and_soul_available);
    assert!(!tracker.state().buffs.quick_innovation_available);
    assert_eq!(tracker.state().steady_hand_charges, 1);
    assert_eq!(tracker.history().len(), history_len_before);

    // Close again, then reopen at step #20 (progressed 1 step while occluded): still preserves all flags!
    assert!(tracker.ingest_observation(&closed_obs));
    let next_out = ExpertSim::apply_step(
        tracker.state(),
        tracker.spec(),
        ExpertAction::BasicSynthesis,
        true,
        CraftCondition::Normal,
    )
    .expect("basic synthesis");
    let obs_s20 = SynthesisObservation {
        step: Some(20),
        durability: Some(ValuePair::new(
            u32::from(next_out.next_state.durability),
            60,
        )),
        progress: Some(ValuePair::new(
            next_out.next_state.progress,
            spec.max_progress,
        )),
        quality: Some(ValuePair::new(
            next_out.next_state.quality,
            spec.max_quality,
        )),
        cp: Some(ValuePair::new(
            u32::from(next_out.next_state.cp),
            u32::from(spec.max_cp),
        )),
        observed_buffs: Some(ObservedCraftingBuffs::confirmed_empty()),
        ..obs_s1
    };
    assert!(tracker.ingest_observation(&obs_s20));
    assert_eq!(tracker.state().step, 20);
    assert_eq!(
        tracker.last_transition_action().map(|(a, _)| a),
        Some(ExpertAction::BasicSynthesis)
    );
    assert!(!tracker.state().buffs.trained_perfection_available);
    assert_eq!(tracker.state().buffs.careful_observation_charges, 1);
    assert!(!tracker.state().buffs.heart_and_soul_available);
    assert!(!tracker.state().buffs.quick_innovation_available);
    assert_eq!(tracker.state().steady_hand_charges, 1);
}

#[test]
fn tracker_fallback_advance_ticks_clears_stale_basic_touch_combo() {
    use craft_sim::ExpertCombo;

    let prof = owner_wvr_profile();
    let spec = damaged_waterway_component_preset(&prof);
    let mut tracker = ExpertStateTracker::new(spec.clone());

    let obs_s1 = SynthesisObservation {
        window_open: true,
        step: Some(1),
        durability: Some(ValuePair::new(60, 60)),
        progress: Some(ValuePair::new(0, spec.max_progress)),
        quality: Some(ValuePair::new(0, spec.max_quality)),
        cp: Some(ValuePair::new(
            u32::from(spec.max_cp),
            u32::from(spec.max_cp),
        )),
        condition: Some(CraftCondition::Normal),
        crafter_level: Some(100),
        observed_buffs: Some(ObservedCraftingBuffs::confirmed_empty()),
        confidence: 0.99,
    };
    assert!(tracker.ingest_observation(&obs_s1));

    // Step 2: BasicTouch -> sets buffs.combo = ExpertCombo::BasicTouch (unlocks RefinedTouch)
    let bt_out = ExpertSim::apply_step(
        tracker.state(),
        tracker.spec(),
        ExpertAction::BasicTouch,
        true,
        CraftCondition::Normal,
    )
    .expect("basic touch");
    assert_eq!(bt_out.next_state.buffs.combo, ExpertCombo::BasicTouch);
    let obs_s2 = SynthesisObservation {
        step: Some(2),
        durability: Some(ValuePair::new(u32::from(bt_out.next_state.durability), 60)),
        progress: Some(ValuePair::new(
            bt_out.next_state.progress,
            spec.max_progress,
        )),
        quality: Some(ValuePair::new(bt_out.next_state.quality, spec.max_quality)),
        cp: Some(ValuePair::new(
            u32::from(bt_out.next_state.cp),
            u32::from(spec.max_cp),
        )),
        observed_buffs: Some(ObservedCraftingBuffs {
            inner_quiet: 1,
            confidence: 0.99,
            ..Default::default()
        }),
        ..obs_s1.clone()
    };
    assert!(tracker.ingest_observation(&obs_s2));
    assert_eq!(tracker.state().buffs.combo, ExpertCombo::BasicTouch);
    assert!(ExpertSim::is_legal(
        tracker.state(),
        tracker.spec(),
        ExpertAction::RefinedTouch
    ));

    // Multi-step jump `2 -> 4` triggers `fallback_advance_ticks(2)` -> MUST clear combo to None!
    let obs_s4 = SynthesisObservation {
        step: Some(4),
        durability: Some(ValuePair::new(30, 60)),
        progress: Some(ValuePair::new(1000, spec.max_progress)),
        quality: Some(ValuePair::new(bt_out.next_state.quality, spec.max_quality)),
        cp: Some(ValuePair::new(
            u32::from(bt_out.next_state.cp.saturating_sub(20)),
            u32::from(spec.max_cp),
        )),
        observed_buffs: Some(ObservedCraftingBuffs {
            inner_quiet: 1,
            confidence: 0.99,
            ..Default::default()
        }),
        ..obs_s1
    };
    assert!(tracker.ingest_confirmed_observation(&obs_s4));
    assert_eq!(tracker.state().step, 4);
    assert_eq!(
        tracker.state().buffs.combo,
        ExpertCombo::None,
        "fallback_advance_ticks must clear stale BasicTouch combo so RefinedTouch is never unlocked falsely"
    );
    assert!(!ExpertSim::is_legal(
        tracker.state(),
        tracker.spec(),
        ExpertAction::RefinedTouch
    ));
}

#[test]
fn tracker_match_single_step_accepts_buff_confirmed_trained_perfection_with_unrelated_buff_mismatch()
 {
    let prof = owner_wvr_profile();
    let spec = damaged_waterway_component_preset(&prof);
    let mut tracker = ExpertStateTracker::new(spec.clone());

    let obs_s1 = SynthesisObservation {
        window_open: true,
        step: Some(1),
        durability: Some(ValuePair::new(60, 60)),
        progress: Some(ValuePair::new(0, spec.max_progress)),
        quality: Some(ValuePair::new(0, spec.max_quality)),
        cp: Some(ValuePair::new(
            u32::from(spec.max_cp),
            u32::from(spec.max_cp),
        )),
        condition: Some(CraftCondition::Normal),
        crafter_level: Some(100),
        observed_buffs: Some(ObservedCraftingBuffs::confirmed_empty()),
        confidence: 0.99,
    };
    assert!(tracker.ingest_observation(&obs_s1));

    // Seed tracker with `veneration = 3` (1 turn off from real panel's `veneration = 1` after step)
    tracker.buffs_mut().veneration = 3;
    assert!(tracker.state().buffs.trained_perfection_available);

    // Step 2: Player casts TrainedPerfection (0 CP, 0 dur); observed_buffs directly confirms
    // `trained_perfection_active == true`, while unrelated `veneration` reads 1 instead of 2 (res = 40 != 0).
    let obs_s2_tp = SynthesisObservation {
        step: Some(2),
        observed_buffs: Some(ObservedCraftingBuffs {
            veneration: 1,
            trained_perfection_active: true,
            confidence: 0.98,
            ..Default::default()
        }),
        ..obs_s1.clone()
    };
    assert!(tracker.ingest_observation(&obs_s2_tp));
    assert_eq!(
        tracker.last_transition_action().map(|(a, _)| a),
        Some(ExpertAction::TrainedPerfection),
        "buff-confirmed TrainedPerfection must match despite unrelated 1-turn buff mismatch"
    );
    assert!(tracker.state().buffs.trained_perfection_active);
    assert!(!tracker.state().buffs.trained_perfection_available);

    // Conversely, when high-confidence buff panel denies `trained_perfection_active` (false),
    // tracker MUST NOT guess TrainedPerfection even on a 0-CP/0-dur step advance!
    let mut tracker_denied = ExpertStateTracker::new(spec);
    assert!(tracker_denied.ingest_observation(&obs_s1));
    let mm_out = ExpertSim::apply_step(
        tracker_denied.state(),
        tracker_denied.spec(),
        ExpertAction::MuscleMemory,
        true,
        CraftCondition::Normal,
    )
    .expect("muscle memory");
    let obs_s2_mm = SynthesisObservation {
        step: Some(2),
        durability: Some(ValuePair::new(u32::from(mm_out.next_state.durability), 60)),
        progress: Some(ValuePair::new(
            mm_out.next_state.progress,
            tracker_denied.spec().max_progress,
        )),
        cp: Some(ValuePair::new(
            u32::from(mm_out.next_state.cp),
            u32::from(tracker_denied.spec().max_cp),
        )),
        observed_buffs: Some(ObservedCraftingBuffs {
            muscle_memory: 5,
            confidence: 0.99,
            ..Default::default()
        }),
        ..obs_s1.clone()
    };
    assert!(tracker_denied.ingest_observation(&obs_s2_mm));
    let obs_s3_denied = SynthesisObservation {
        step: Some(3),
        observed_buffs: Some(ObservedCraftingBuffs {
            muscle_memory: 4,
            trained_perfection_active: false,
            confidence: 0.99,
            ..Default::default()
        }),
        ..obs_s2_mm
    };
    assert!(tracker_denied.ingest_observation(&obs_s3_denied));
    assert_ne!(
        tracker_denied.last_transition_action().map(|(a, _)| a),
        Some(ExpertAction::TrainedPerfection),
        "high-confidence buff panel without TrainedPerfection must deny guessing TrainedPerfection"
    );
    assert!(tracker_denied.state().buffs.trained_perfection_available);
}

#[test]
fn exhaustive_three_way_disambiguation_resolves_100pct_cosmic_expert_and_duty_action_recipes() {
    use craft_session::{
        CandidateDutyActionVariant, DutyActionDisambiguationHint, RecipeDatabase,
        RecipeDisambiguationHints, identify_recipe_detailed, reset_observed_cp_debounce,
    };
    use craft_sim::{CrafterProfile, DoHJob, ExpertAction};
    use vision::DutyActionIconKind;

    reset_observed_cp_debounce();
    let db = RecipeDatabase::embedded();
    let profile = CrafterProfile {
        level: 100,
        craftsmanship: 5400,
        control: 5000,
        cp: 640,
        manipulation: true,
        heart_and_soul: true,
        quick_innovation: true,
        splendorous_good_bonus: false,
        ..CrafterProfile::default()
    };

    type RecipeKey = (DoHJob, (u32, u32, u16), bool, String);
    let compute_recipe_key = |r: &craft_session::RecipeRecord| -> Option<RecipeKey> {
        let job = DoHJob::from_job_index(r.job_id)?;
        let (eff_rlvl, base_dur) = if r.max_level_scaling != 0 {
            let synced = profile.level.min(r.max_level_scaling);
            (db.level_adjust(synced)?, 80u16)
        } else {
            let rec = db.rlvl(r.recipe_level)?;
            (r.recipe_level, rec.max_durability)
        };
        let rlvl = db.rlvl(eff_rlvl)?;
        let p = rlvl.max_progress * u32::from(r.progress_factor) / 100;
        let q = rlvl.max_quality * u32::from(r.quality_factor) / 100;
        let d = (u32::from(base_dur) * u32::from(r.durability_factor) / 100) as u16;
        if p == 0 || d == 0 {
            return None;
        }
        let compact = db.is_item_collectable(r.item_id) || r.required_quality > 0;
        let name = db.item_name(r.item_id)?.to_string();
        Some((job, (p, q, d), compact, name))
    };

    let duty_hint_for = |r: &craft_session::RecipeRecord| -> DutyActionDisambiguationHint {
        if r.stellar_steady_hand_charges > 0 {
            DutyActionDisambiguationHint::DualSlot {
                kind: Some(DutyActionIconKind::StellarSteadyHand),
                max_charges: Some(r.stellar_steady_hand_charges),
            }
        } else if r.material_miracle_charges > 0 {
            DutyActionDisambiguationHint::DualSlot {
                kind: Some(DutyActionIconKind::MaterialMiracle),
                max_charges: Some(r.material_miracle_charges),
            }
        } else {
            DutyActionDisambiguationHint::SingleSlotNoDutyAction
        }
    };

    // 1. Exhaustive verification: 432/432 (100%) Cosmic Expert recipes resolve to unique recipe_id
    let mut cosmic_expert_total = 0usize;
    let mut cosmic_expert_unique = 0usize;
    for r in db.recipes().iter().filter(|r| r.is_cosmic && r.is_expert) {
        cosmic_expert_total += 1;
        let (job, limits, compact, name) =
            compute_recipe_key(r).expect("valid cosmic expert recipe key");
        let hints = RecipeDisambiguationHints {
            matched_recipe_name: Some(&name),
            duty_action: Some(duty_hint_for(r)),
        };
        let res = identify_recipe_detailed(
            limits,
            &profile,
            Some(job),
            None,
            None,
            true,
            Some(compact),
            &hints,
        )
        .unwrap_or_else(|| panic!("lookup failed for cosmic expert recipe {}", r.id));
        assert_eq!(
            res.spec.recipe_id,
            Some(r.id),
            "cosmic expert recipe {} ({name}) misidentified as {:?}",
            r.id,
            res.spec.recipe_id
        );
        assert_eq!(
            res.collision.matched_count, 1,
            "cosmic expert recipe {} ({name}) still had {} matches",
            r.id, res.collision.matched_count
        );
        assert_eq!(res.spec.name_cn, name);
        cosmic_expert_unique += 1;
    }
    assert_eq!(
        cosmic_expert_total, 432,
        "expected 432 Cosmic Expert recipes in ICXR"
    );
    assert_eq!(cosmic_expert_unique, 432);

    // 2. Exhaustive verification: 608/608 (100%) duty-action Cosmic recipes resolve to unique recipe_id
    let mut duty_cosmic_total = 0usize;
    let mut duty_cosmic_unique = 0usize;
    for r in db.recipes().iter().filter(|r| {
        r.is_cosmic && (r.stellar_steady_hand_charges > 0 || r.material_miracle_charges > 0)
    }) {
        duty_cosmic_total += 1;
        let (job, limits, compact, name) =
            compute_recipe_key(r).expect("valid cosmic duty recipe key");
        let hints = RecipeDisambiguationHints {
            matched_recipe_name: Some(&name),
            duty_action: Some(duty_hint_for(r)),
        };
        let res = identify_recipe_detailed(
            limits,
            &profile,
            Some(job),
            None,
            None,
            true,
            Some(compact),
            &hints,
        )
        .unwrap_or_else(|| panic!("lookup failed for cosmic duty recipe {}", r.id));
        assert_eq!(
            res.spec.recipe_id,
            Some(r.id),
            "cosmic duty recipe {} ({name}) misidentified as {:?}",
            r.id,
            res.spec.recipe_id
        );
        assert_eq!(res.collision.matched_count, 1);
        assert_eq!(res.spec.name_cn, name);
        duty_cosmic_unique += 1;
    }
    assert_eq!(
        duty_cosmic_total, 608,
        "expected 608 duty-action Cosmic recipes in ICXR"
    );
    assert_eq!(duty_cosmic_unique, 608);

    // 3. Explicit verification of all 5 Cosmic Expert rlvl=742 identical-name pairs (MM x1 vs 无技能)
    let rlvl742_pairs: [(DoHJob, u32, u32); 5] = [
        (DoHJob::Crp, 36205, 36207),
        (DoHJob::Ltw, 36457, 36459),
        (DoHJob::Wvr, 36520, 36522),
        (DoHJob::Alc, 36583, 36585),
        (DoHJob::Cul, 36646, 36648),
    ];
    for (job, mm_rid, none_rid) in rlvl742_pairs {
        let base = identify_recipe_detailed(
            (4700, 14900, 20),
            &profile,
            Some(job),
            None,
            None,
            true,
            Some(true),
            &RecipeDisambiguationHints::default(),
        )
        .expect("rlvl 742 pair lookup");
        assert_eq!(base.collision.matched_count, 2);
        assert!(base.collision.any_candidate_has_duty_charges);
        assert!(base.collision.has_duty_action_ambiguity);
        assert!(
            base.collision
                .candidate_duty_variants
                .contains(&CandidateDutyActionVariant {
                    action: ExpertAction::MaterialMiracle,
                    max_charges: 1,
                })
        );
        // Even with icon kind Unknown, DualSlot { kind: None, max_charges: Some(1) } uniquely resolves mm_rid!
        let dual_res = identify_recipe_detailed(
            (4700, 14900, 20),
            &profile,
            Some(job),
            None,
            None,
            true,
            Some(true),
            &RecipeDisambiguationHints {
                matched_recipe_name: None,
                duty_action: Some(DutyActionDisambiguationHint::DualSlot {
                    kind: None,
                    max_charges: Some(1),
                }),
            },
        )
        .expect("dual disambiguation");
        assert_eq!(dual_res.spec.recipe_id, Some(mm_rid));
        assert_eq!(dual_res.spec.material_miracle_charges, 1);
        assert_eq!(dual_res.collision.matched_count, 1);
        assert!(!dual_res.spec.name_cn.contains("同参配方"));

        // SingleSlotNoDutyAction uniquely resolves none_rid!
        let single_res = identify_recipe_detailed(
            (4700, 14900, 20),
            &profile,
            Some(job),
            None,
            None,
            true,
            Some(true),
            &RecipeDisambiguationHints {
                matched_recipe_name: None,
                duty_action: Some(DutyActionDisambiguationHint::SingleSlotNoDutyAction),
            },
        )
        .expect("single disambiguation");
        assert_eq!(single_res.spec.recipe_id, Some(none_rid));
        assert_eq!(single_res.spec.material_miracle_charges, 0);
        assert_eq!(single_res.collision.matched_count, 1);
        assert!(!single_res.spec.name_cn.contains("同参配方"));
    }

    // 4. Explicit verification of non-expert (CRP, 7128/960/25, compact=false) multi-action collision group
    let base_7128 = identify_recipe_detailed(
        (7128, 960, 25),
        &profile,
        Some(DoHJob::Crp),
        None,
        None,
        true,
        Some(false),
        &RecipeDisambiguationHints::default(),
    )
    .expect("7128/960/25 group");
    assert!(base_7128.collision.matched_count >= 6);
    assert!(base_7128.collision.any_candidate_has_duty_charges);
    assert!(base_7128.collision.has_duty_action_ambiguity);
    assert!(
        base_7128
            .collision
            .candidate_duty_variants
            .contains(&CandidateDutyActionVariant {
                action: ExpertAction::MaterialMiracle,
                max_charges: 1,
            })
    );
    assert!(
        base_7128
            .collision
            .candidate_duty_variants
            .contains(&CandidateDutyActionVariant {
                action: ExpertAction::StellarSteadyHand,
                max_charges: 2,
            })
    );
    // Duty hint DualSlot(MM, 1) uniquely isolates 36975 even without recipe name!
    let mm_7128 = identify_recipe_detailed(
        (7128, 960, 25),
        &profile,
        Some(DoHJob::Crp),
        None,
        None,
        true,
        Some(false),
        &RecipeDisambiguationHints {
            matched_recipe_name: None,
            duty_action: Some(DutyActionDisambiguationHint::DualSlot {
                kind: Some(DutyActionIconKind::MaterialMiracle),
                max_charges: Some(1),
            }),
        },
    )
    .expect("7128 MM disambiguation");
    assert_eq!(mm_7128.spec.recipe_id, Some(36975));
    assert_eq!(mm_7128.spec.material_miracle_charges, 1);
    assert_eq!(mm_7128.spec.stellar_steady_hand_charges, 0);
    assert_eq!(mm_7128.collision.matched_count, 1);

    // SingleSlotNoDutyAction filters out all SSH/MM recipes in 7128/960/25
    let single_7128 = identify_recipe_detailed(
        (7128, 960, 25),
        &profile,
        Some(DoHJob::Crp),
        None,
        None,
        true,
        Some(false),
        &RecipeDisambiguationHints {
            matched_recipe_name: None,
            duty_action: Some(DutyActionDisambiguationHint::SingleSlotNoDutyAction),
        },
    )
    .expect("7128 single disambiguation");
    assert_eq!(single_7128.spec.stellar_steady_hand_charges, 0);
    assert_eq!(single_7128.spec.material_miracle_charges, 0);
}

#[test]
fn tracker_set_spec_if_changed_upgrades_unused_duty_charges_without_clobbering_mid_craft_state() {
    use craft_session::ExpertStateTracker;
    use craft_sim::{CraftCondition, CrafterProfile, damaged_waterway_component_preset};
    use vision::{ObservedCraftingBuffs, SynthesisObservation, ValuePair};

    let mut base_spec = damaged_waterway_component_preset(&CrafterProfile::default());
    base_spec.stellar_steady_hand_charges = 1;
    base_spec.material_miracle_charges = 0;

    let mut tracker = ExpertStateTracker::new(base_spec.clone());
    // Establish mid-craft state (step 3 with active buffs, progress, quality, CP)
    tracker.ingest_observation(&SynthesisObservation {
        window_open: true,
        step: Some(1),
        durability: Some(ValuePair::new(
            u32::from(base_spec.max_durability),
            u32::from(base_spec.max_durability),
        )),
        progress: Some(ValuePair::new(0, base_spec.max_progress)),
        quality: Some(ValuePair::new(0, base_spec.max_quality)),
        cp: Some(ValuePair::new(
            u32::from(base_spec.max_cp),
            u32::from(base_spec.max_cp),
        )),
        condition: Some(CraftCondition::Normal),
        crafter_level: Some(100),
        observed_buffs: Some(ObservedCraftingBuffs::confirmed_empty()),
        confidence: 0.99,
    });
    tracker.ingest_observation(&SynthesisObservation {
        window_open: true,
        step: Some(3),
        durability: Some(ValuePair::new(
            u32::from(base_spec.max_durability.saturating_sub(15)),
            u32::from(base_spec.max_durability),
        )),
        progress: Some(ValuePair::new(1_200, base_spec.max_progress)),
        quality: Some(ValuePair::new(2_400, base_spec.max_quality)),
        cp: Some(ValuePair::new(
            u32::from(base_spec.max_cp.saturating_sub(88)),
            u32::from(base_spec.max_cp),
        )),
        condition: Some(CraftCondition::Normal),
        crafter_level: Some(100),
        observed_buffs: Some(ObservedCraftingBuffs {
            inner_quiet: 3,
            waste_not: 4,
            veneration: 2,
            confidence: 0.99,
            ..Default::default()
        }),
        confidence: 0.99,
    });
    assert_eq!(tracker.state().step, 3);
    assert_eq!(tracker.state().steady_hand_charges, 1);

    // 1 -> 2 upgrade while unused (state == prev_charges_spec): must lift to 2 without clobbering craft state!
    let mut upgraded = base_spec.clone();
    upgraded.stellar_steady_hand_charges = 2;
    assert!(tracker.set_spec_if_changed(upgraded));
    assert_eq!(tracker.state().steady_hand_charges, 2);
    assert_eq!(tracker.state().step, 3);
    assert_eq!(tracker.state().progress, 1_200);
    assert_eq!(tracker.state().quality, 2_400);
    assert_eq!(tracker.state().buffs.inner_quiet, 3);
    assert_eq!(tracker.state().buffs.waste_not, 4);
    assert_eq!(tracker.state().buffs.veneration, 2);

    // Simulate spending 1 charge (2 -> 1), then disambiguation lowers spec to 0: must clamp to 0 while keeping craft state!
    tracker.set_steady_hand_charges(1);
    let mut cleared = base_spec.clone();
    cleared.stellar_steady_hand_charges = 0;
    cleared.material_miracle_charges = 1;
    assert!(tracker.set_spec_if_changed(cleared));
    assert_eq!(tracker.state().steady_hand_charges, 0);
    assert_eq!(tracker.state().material_miracle_charges, 1);
    assert_eq!(tracker.state().step, 3);
    assert_eq!(tracker.state().progress, 1_200);
    assert_eq!(tracker.state().buffs.inner_quiet, 3);
}

#[test]
fn tracker_per_slot_buff_fault_tolerance_distinguishes_innovation_from_veneration_with_unrecognized_slots()
 {
    let prof = owner_wvr_profile();
    let spec = damaged_waterway_component_preset(&prof);
    let mut tracker = ExpertStateTracker::new(spec.clone());

    let obs_s1 = SynthesisObservation {
        window_open: true,
        step: Some(1),
        durability: Some(ValuePair::new(
            u32::from(spec.max_durability),
            u32::from(spec.max_durability),
        )),
        progress: Some(ValuePair::new(0, spec.max_progress)),
        quality: Some(ValuePair::new(0, spec.max_quality)),
        cp: Some(ValuePair::new(
            u32::from(spec.max_cp),
            u32::from(spec.max_cp),
        )),
        condition: Some(CraftCondition::Normal),
        crafter_level: Some(100),
        observed_buffs: Some(ObservedCraftingBuffs::confirmed_empty()),
        confidence: 0.99,
    };
    assert!(tracker.ingest_observation(&obs_s1));

    // Step 2: player casts Innovation (18 CP), while another buff slot is unrecognized (unrecognized_slots = 1)
    let mut partial_inno = ObservedCraftingBuffs {
        unrecognized_slots: 1,
        confidence: 0.78,
        ..Default::default()
    };
    partial_inno.apply_slot(vision::ObservedBuffSlot {
        row: 0,
        col: 0,
        kind: vision::CraftingBuffKind::Innovation,
        label_cn: "改革".to_string(),
        value: Some(4),
        name_score: 0.85,
        value_confidence: 0.92,
        layout: vision::BuffSlotLayout::default_at(0, 0),
    });
    assert!(!partial_inno.is_high_confidence());

    let obs_s2 = SynthesisObservation {
        step: Some(2),
        cp: Some(ValuePair::new(
            u32::from(spec.max_cp - 18),
            u32::from(spec.max_cp),
        )),
        observed_buffs: Some(partial_inno),
        ..obs_s1
    };
    assert!(tracker.ingest_observation(&obs_s2));
    assert_eq!(
        tracker.last_transition_action().map(|(a, _)| a),
        Some(ExpertAction::Innovation),
        "confident Innovation slot must beat Veneration even when another slot is unrecognized"
    );
    assert_eq!(tracker.state().buffs.innovation, 4);
    assert_eq!(tracker.state().buffs.veneration, 0);
}

#[test]
fn tracker_tie_breaks_innovation_vs_veneration_by_hint_and_phase_context_without_buff_ocr() {
    let prof = owner_wvr_profile();
    let spec = damaged_waterway_component_preset(&prof);

    // Case 1: Solver recommended Innovation -> tie-breaker selects Innovation when observed_buffs is None
    {
        let mut tracker = ExpertStateTracker::new(spec.clone());
        let obs1 = SynthesisObservation {
            window_open: true,
            step: Some(1),
            durability: Some(ValuePair::new(
                u32::from(spec.max_durability),
                u32::from(spec.max_durability),
            )),
            progress: Some(ValuePair::new(0, spec.max_progress)),
            quality: Some(ValuePair::new(0, spec.max_quality)),
            cp: Some(ValuePair::new(
                u32::from(spec.max_cp),
                u32::from(spec.max_cp),
            )),
            condition: Some(CraftCondition::Normal),
            crafter_level: Some(100),
            observed_buffs: None,
            confidence: 0.95,
        };
        assert!(tracker.ingest_observation(&obs1));
        tracker.set_expected_action_hint(Some(ExpertAction::Innovation));

        let obs2 = SynthesisObservation {
            step: Some(2),
            cp: Some(ValuePair::new(
                u32::from(spec.max_cp - 18),
                u32::from(spec.max_cp),
            )),
            observed_buffs: None,
            ..obs1
        };
        assert!(tracker.ingest_observation(&obs2));
        assert_eq!(
            tracker.last_transition_action().map(|(a, _)| a),
            Some(ExpertAction::Innovation)
        );
        assert_eq!(tracker.state().buffs.innovation, 4);
        assert_eq!(tracker.state().buffs.veneration, 0);
        // Hint must be consumed after the step advances
        assert_eq!(tracker.expected_action_hint(), None);
    }

    // Case 2: No hint, but InnerQuiet > 0 (quality phase) -> prefers Innovation over Veneration
    {
        let mut tracker = ExpertStateTracker::new(spec.clone());
        let s1 = ExpertState::initial(&spec);
        let refl = ExpertSim::apply_step(
            &s1,
            &spec,
            ExpertAction::Reflect,
            true,
            CraftCondition::Normal,
        )
        .unwrap()
        .next_state;
        let obs1 = SynthesisObservation {
            window_open: true,
            step: Some(1),
            durability: Some(ValuePair::new(
                u32::from(s1.durability),
                u32::from(spec.max_durability),
            )),
            progress: Some(ValuePair::new(s1.progress, spec.max_progress)),
            quality: Some(ValuePair::new(s1.quality, spec.max_quality)),
            cp: Some(ValuePair::new(u32::from(s1.cp), u32::from(spec.max_cp))),
            condition: Some(CraftCondition::Normal),
            crafter_level: Some(100),
            observed_buffs: None,
            confidence: 0.95,
        };
        assert!(tracker.ingest_observation(&obs1));
        let obs2_reflect = SynthesisObservation {
            step: Some(refl.step),
            durability: Some(ValuePair::new(
                u32::from(refl.durability),
                u32::from(spec.max_durability),
            )),
            quality: Some(ValuePair::new(refl.quality, spec.max_quality)),
            cp: Some(ValuePair::new(u32::from(refl.cp), u32::from(spec.max_cp))),
            observed_buffs: None,
            ..obs1.clone()
        };
        assert!(tracker.ingest_observation(&obs2_reflect));
        assert_eq!(tracker.state().buffs.inner_quiet, 2);

        let obs3_18cp = SynthesisObservation {
            step: Some(refl.step + 1),
            cp: Some(ValuePair::new(
                u32::from(refl.cp - 18),
                u32::from(spec.max_cp),
            )),
            observed_buffs: None,
            ..obs2_reflect
        };
        assert!(tracker.ingest_observation(&obs3_18cp));
        assert_eq!(
            tracker.last_transition_action().map(|(a, _)| a),
            Some(ExpertAction::Innovation),
            "after Reflect (InnerQuiet > 0), 18-CP buff without OCR must prefer Innovation over Veneration"
        );
        assert_eq!(tracker.state().buffs.innovation, 4);
        assert_eq!(tracker.state().buffs.veneration, 0);
    }

    // Case 3: No hint, MuscleMemory active (progress opening) -> prefers Veneration
    {
        let mut tracker = ExpertStateTracker::new(spec.clone());
        let s1 = ExpertState::initial(&spec);
        let mm = ExpertSim::apply_step(
            &s1,
            &spec,
            ExpertAction::MuscleMemory,
            true,
            CraftCondition::Normal,
        )
        .unwrap()
        .next_state;
        let obs1 = SynthesisObservation {
            window_open: true,
            step: Some(1),
            durability: Some(ValuePair::new(
                u32::from(s1.durability),
                u32::from(spec.max_durability),
            )),
            progress: Some(ValuePair::new(0, spec.max_progress)),
            quality: Some(ValuePair::new(0, spec.max_quality)),
            cp: Some(ValuePair::new(u32::from(s1.cp), u32::from(spec.max_cp))),
            condition: Some(CraftCondition::Normal),
            crafter_level: Some(100),
            observed_buffs: None,
            confidence: 0.95,
        };
        assert!(tracker.ingest_observation(&obs1));
        let obs2_mm = SynthesisObservation {
            step: Some(mm.step),
            durability: Some(ValuePair::new(
                u32::from(mm.durability),
                u32::from(spec.max_durability),
            )),
            progress: Some(ValuePair::new(mm.progress, spec.max_progress)),
            cp: Some(ValuePair::new(u32::from(mm.cp), u32::from(spec.max_cp))),
            observed_buffs: None,
            ..obs1.clone()
        };
        assert!(tracker.ingest_observation(&obs2_mm));
        assert!(tracker.state().buffs.muscle_memory > 0);

        let obs3_18cp = SynthesisObservation {
            step: Some(mm.step + 1),
            cp: Some(ValuePair::new(
                u32::from(mm.cp - 18),
                u32::from(spec.max_cp),
            )),
            observed_buffs: None,
            ..obs2_mm
        };
        assert!(tracker.ingest_observation(&obs3_18cp));
        assert_eq!(
            tracker.last_transition_action().map(|(a, _)| a),
            Some(ExpertAction::Veneration)
        );
        assert_eq!(tracker.state().buffs.veneration, 4);
        assert_eq!(tracker.state().buffs.innovation, 0);
    }
}

#[test]
fn tracker_retroactively_self_heals_ambiguous_innovation_vs_veneration_on_next_distinguishing_step()
{
    let prof = owner_wvr_profile();
    let spec = damaged_waterway_component_preset(&prof);

    // Simulate a blind step-1 Innovation cast with NO buff OCR and NO hint (where tie defaults to Veneration),
    // followed by GreatStrides (non-distinguishing) and then BasicTouch (distinguishing 1.5x quality!).
    let s1 = ExpertState::initial(&spec);
    let s2 = ExpertSim::apply_step(
        &s1,
        &spec,
        ExpertAction::Innovation,
        true,
        CraftCondition::Normal,
    )
    .unwrap()
    .next_state;
    let s3 = ExpertSim::apply_step(
        &s2,
        &spec,
        ExpertAction::GreatStrides,
        true,
        CraftCondition::Normal,
    )
    .unwrap()
    .next_state;
    let s4 = ExpertSim::apply_step(
        &s3,
        &spec,
        ExpertAction::BasicTouch,
        true,
        CraftCondition::Normal,
    )
    .unwrap()
    .next_state;

    let to_obs_no_buffs = |st: &ExpertState| SynthesisObservation {
        window_open: true,
        step: Some(st.step),
        durability: Some(ValuePair::new(
            u32::from(st.durability),
            u32::from(spec.max_durability),
        )),
        progress: Some(ValuePair::new(st.progress, spec.max_progress)),
        quality: Some(ValuePair::new(st.quality, spec.max_quality)),
        cp: Some(ValuePair::new(u32::from(st.cp), u32::from(spec.max_cp))),
        condition: Some(st.condition),
        crafter_level: Some(100),
        observed_buffs: None,
        confidence: 0.95,
    };

    let mut tracker = ExpertStateTracker::new(spec.clone());
    assert!(tracker.ingest_observation(&to_obs_no_buffs(&s1)));
    assert!(tracker.ingest_observation(&to_obs_no_buffs(&s2)));
    // Even if step 1->2 guessed Veneration initially, step 2->3 (GreatStrides) preserves the parallel branch,
    // and step 3->4 (BasicTouch with 1.5x Innovation quality gain) MUST backtrack and self-heal!
    assert!(tracker.ingest_observation(&to_obs_no_buffs(&s3)));
    assert!(tracker.ingest_observation(&to_obs_no_buffs(&s4)));

    assert_eq!(
        tracker.state().buffs.innovation,
        s4.buffs.innovation,
        "tracker must retroactively recover active Innovation turns after BasicTouch reveals 1.5x quality"
    );
    assert_eq!(
        tracker.state().buffs.veneration,
        0,
        "tracker must clear false Veneration after backtracking"
    );
    assert_eq!(
        tracker.history()[0].action,
        ExpertAction::Innovation,
        "history must patch the initial tied step from Veneration to Innovation"
    );
    assert_eq!(
        tracker.last_transition_action().map(|(a, _)| a),
        Some(ExpertAction::BasicTouch)
    );
    assert!(
        tracker.efficiency_alert().is_none(),
        "backtracked Innovation must NOT trigger a bogus +50% quality deviation alert: {:?}",
        tracker.efficiency_alert()
    );
    assert!(
        tracker.state().buffs.quick_innovation_available,
        "backtracked Innovation must NOT falsely consume quick_innovation_available via folded fallback"
    );
}

#[test]
fn complete_identities_with_missing_inner_quiet_value_clears_sticky_heart_and_soul_and_preserves_iq()
 {
    let mut prof = owner_wvr_profile();
    prof.cp = 664;
    prof.set_specialist(true);
    let spec = damaged_waterway_component_preset(&prof);

    // Helper: buff panel with only InnerQuiet identity known (name_score=0.85) but unreadable stack digit (value=None)
    let make_iq_identity_only_buffs = || {
        let mut ob = ObservedCraftingBuffs {
            unrecognized_slots: 0,
            confidence: 0.55,
            ..Default::default()
        };
        ob.apply_slot(ObservedBuffSlot {
            row: 0,
            col: 0,
            kind: CraftingBuffKind::InnerQuiet,
            label_cn: "内静".to_string(),
            value: None,
            name_score: 0.85,
            value_confidence: 0.0,
            layout: BuffSlotLayout::default_at(0, 0),
        });
        assert!(!ob.is_high_confidence());
        assert!(ob.has_complete_identities());
        ob
    };

    // Case 1: #9 -> #10 TricksOfTheTrade on Normal orb with lagged CP (496) and IQ-only (value=None) buff panel
    let mut tracker = ExpertStateTracker::new(spec.clone());
    let mut s9 = ExpertState::initial(&spec);
    s9.step = 9;
    s9.progress = 3200;
    s9.quality = 1276;
    s9.durability = 55;
    s9.cp = 496;
    s9.condition = CraftCondition::Normal;
    s9.buffs.inner_quiet = 3;
    s9.buffs.heart_and_soul_active = true;
    s9.buffs.heart_and_soul_available = false;
    tracker.sync_from_snapshot(spec.clone(), s9, Vec::new(), true, None);

    let obs_s10_lagged_cp = SynthesisObservation {
        window_open: true,
        step: Some(10),
        durability: Some(ValuePair::new(55, u32::from(spec.max_durability))),
        progress: Some(ValuePair::new(3200, spec.max_progress)),
        quality: Some(ValuePair::new(1276, spec.max_quality)),
        cp: Some(ValuePair::new(496, u32::from(spec.max_cp))),
        condition: Some(CraftCondition::Normal),
        crafter_level: Some(100),
        observed_buffs: Some(make_iq_identity_only_buffs()),
        confidence: 0.95,
    };
    assert!(tracker.ingest_observation(&obs_s10_lagged_cp));
    assert_eq!(
        tracker.last_transition_action().map(|(a, _)| a),
        Some(ExpertAction::TricksOfTheTrade),
        "TricksOfTheTrade must be matched via HeartAndSoul disappearance even when CP lags 1 frame"
    );
    assert!(
        !tracker.state().buffs.heart_and_soul_active,
        "heart_and_soul_active must be cleared after TricksOfTheTrade"
    );
    assert_eq!(
        tracker.state().buffs.inner_quiet,
        3,
        "missing InnerQuiet digit must preserve tracked inner_quiet=3"
    );

    // Case 2: Same-step settled frame with sticky heart_and_soul_active=true and IQ-only (value=None) panel
    let mut tracker2 = ExpertStateTracker::new(spec.clone());
    let mut s10_sticky = s9;
    s10_sticky.step = 10;
    tracker2.sync_from_snapshot(spec.clone(), s10_sticky, Vec::new(), true, None);
    assert!(tracker2.ingest_observation(&obs_s10_lagged_cp));
    assert!(
        !tracker2.state().buffs.heart_and_soul_active,
        "has_complete_identities() must clear sticky heart_and_soul_active even when !is_high_confidence()"
    );
    assert_eq!(
        tracker2.state().buffs.inner_quiet,
        3,
        "same-step identity-only sync must preserve inner_quiet=3"
    );
}

#[test]
fn tricks_of_the_trade_delayed_cp_rollback_from_fallback_clears_heart_and_soul() {
    let mut prof = owner_wvr_profile();
    prof.cp = 664;
    prof.set_specialist(true);
    let spec = damaged_waterway_component_preset(&prof);

    // Case 1: TrainedPerfection & StellarSteadyHand unavailable, CP lags/glitches -> fallback_advance_ticks(1),
    // then same-step +20 CP arrival rolls back fallback and matches TricksOfTheTrade + clears heart_and_soul_active.
    let mut tracker = ExpertStateTracker::new(spec.clone());
    let mut s9 = ExpertState::initial(&spec);
    s9.step = 9;
    s9.progress = 3200;
    s9.quality = 1276;
    s9.durability = 55;
    s9.cp = 496;
    s9.condition = CraftCondition::Normal;
    s9.buffs.inner_quiet = 3;
    s9.buffs.heart_and_soul_active = true;
    s9.buffs.heart_and_soul_available = false;
    s9.buffs.trained_perfection_available = false;
    s9.steady_hand_charges = 0;
    tracker.sync_from_snapshot(spec.clone(), s9, Vec::new(), true, None);

    // Frame 1 (#9 -> #10): P/Q/D unchanged, CP=495 (1pt OCR jitter pushes RapidSynthesis(fail) > 140 -> pure fallback)
    let obs_s10_fallback = SynthesisObservation {
        window_open: true,
        step: Some(10),
        durability: Some(ValuePair::new(55, u32::from(spec.max_durability))),
        progress: Some(ValuePair::new(3200, spec.max_progress)),
        quality: Some(ValuePair::new(1276, spec.max_quality)),
        cp: Some(ValuePair::new(495, u32::from(spec.max_cp))),
        condition: Some(CraftCondition::Normal),
        crafter_level: Some(100),
        observed_buffs: None,
        confidence: 0.95,
    };
    assert!(tracker.ingest_observation(&obs_s10_fallback));
    assert_eq!(tracker.state().step, 10);
    assert!(tracker.last_transition_action().is_none());
    assert!(tracker.state().buffs.heart_and_soul_active);

    // Frame 2 (same step #10): CP HUD catches up -> 516 (+20) -> rollback & rematch TricksOfTheTrade!
    let obs_s10_cp_settled = SynthesisObservation {
        cp: Some(ValuePair::new(516, u32::from(spec.max_cp))),
        ..obs_s10_fallback.clone()
    };
    assert!(tracker.ingest_observation(&obs_s10_cp_settled));
    assert_eq!(
        tracker.last_transition_action().map(|(a, _)| a),
        Some(ExpertAction::TricksOfTheTrade),
        "delayed +20 CP settlement must roll back fallback and match TricksOfTheTrade"
    );
    assert_eq!(tracker.state().cp, 516);
    assert!(
        !tracker.state().buffs.heart_and_soul_active,
        "rolled-back TricksOfTheTrade must clear heart_and_soul_active"
    );
    assert_eq!(tracker.state().buffs.inner_quiet, 3);

    // Case 2: Exact lagged CP=496 with TrainedPerfection unavailable (high-residual RapidSynthesis(fail) guess)
    // still rolls back cleanly when CP settles to 516!
    let mut tracker_hi_res = ExpertStateTracker::new(spec.clone());
    tracker_hi_res.sync_from_snapshot(spec.clone(), s9, Vec::new(), true, None);
    let obs_s10_lag = SynthesisObservation {
        cp: Some(ValuePair::new(496, u32::from(spec.max_cp))),
        ..obs_s10_fallback
    };
    assert!(tracker_hi_res.ingest_observation(&obs_s10_lag));
    assert!(tracker_hi_res.ingest_observation(&obs_s10_cp_settled));
    assert_eq!(
        tracker_hi_res.last_transition_action().map(|(a, _)| a),
        Some(ExpertAction::TricksOfTheTrade)
    );
    assert!(!tracker_hi_res.state().buffs.heart_and_soul_active);

    // Case 3: TrainedPerfection still available -> Frame 1 speculatively guesses TrainedPerfection,
    // Frame 2 (+20 CP) rolls back TrainedPerfection (restoring available=true) and matches TricksOfTheTrade!
    let mut tracker2 = ExpertStateTracker::new(spec.clone());
    let mut s9_tp = s9;
    s9_tp.buffs.trained_perfection_available = true;
    tracker2.sync_from_snapshot(spec.clone(), s9_tp, Vec::new(), true, None);

    assert!(tracker2.ingest_observation(&obs_s10_lag));
    assert_eq!(
        tracker2.last_transition_action().map(|(a, _)| a),
        Some(ExpertAction::TrainedPerfection)
    );
    assert!(tracker2.ingest_observation(&obs_s10_cp_settled));
    assert_eq!(
        tracker2.last_transition_action().map(|(a, _)| a),
        Some(ExpertAction::TricksOfTheTrade)
    );
    assert!(!tracker2.state().buffs.heart_and_soul_active);
    assert!(!tracker2.state().buffs.trained_perfection_active);
    assert!(tracker2.state().buffs.trained_perfection_available);
}
