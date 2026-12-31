use craft_session::{
    COSMIC_MISSION_IDLE_TIMEOUT_MS, CosmicCraftOutcome, CosmicFallbackReason,
    CosmicMissionArchetype, CosmicMissionInput, CosmicMissionMachine, CosmicMissionRecipeEntry,
    CosmicMissionRecord, CosmicMissionState, CosmicNotebookObservation, CosmicRecipeRole,
    CosmicStarTier, RecipeDatabase, build_collectable_deficit_goal, classify_mission_archetype,
    min_quality_for_collectable_score, min_quality_for_target_score,
};
use craft_sim::UtilityWeights;

fn db() -> std::sync::Arc<RecipeDatabase> {
    RecipeDatabase::embedded()
}

fn find_mission_recipe_max_q(db: &RecipeDatabase, recipe_id: u32) -> u32 {
    let r = db.recipe(recipe_id).expect("recipe exists");
    let rl = db.rlvl(r.recipe_level).expect("rlvl exists");
    (rl.max_quality * u32::from(r.quality_factor)) / 100
}

#[test]
fn embedded_db_covers_all_9_cosmic_archetypes() {
    let db = db();
    let mut seen = std::collections::HashSet::new();
    for m in db.cosmic_missions() {
        seen.insert(m.archetype());
    }
    for expected in [
        CosmicMissionArchetype::ZeroRetryChain,
        CosmicMissionArchetype::SpareRetryChain,
        CosmicMissionArchetype::DualBoxGold1000,
        CosmicMissionArchetype::FixedZeroSpareMulti,
        CosmicMissionArchetype::Mastery3Stage,
        CosmicMissionArchetype::SpareSingleOrMulti,
        CosmicMissionArchetype::DualClass,
        CosmicMissionArchetype::Emergency,
    ] {
        assert!(
            seen.contains(&expected),
            "expected archetype {expected:?} in embedded RecipeDatabase"
        );
    }
    // Also verify the 9th fallback archetype (`StandardSingle`) on a 1-box 1-deliverable mission
    let single = CosmicMissionRecord {
        mission_id: 9999,
        name_cn: "单炉测试任务".to_string(),
        primary_job: 9,
        todo_mode: 3,
        supply_count: 1,
        gold_score: 800,
        recipes: vec![CosmicMissionRecipeEntry {
            recipe_id: 99999,
            role: CosmicRecipeRole::Final,
            item_id: 99999,
            amount_result: 1,
            can_be_hq: true,
            is_collectable: false,
            material_quality_factor: 0,
            required_quality: 0,
            eval_category: 4,
            refin_thresholds: None,
        }],
        ..Default::default()
    };
    assert_eq!(
        classify_mission_archetype(&single),
        CosmicMissionArchetype::StandardSingle
    );
}

#[test]
fn u1060_dual_box_one_shot_gold_and_two_craft_makeup_target_quality() {
    let db = db();
    let m1060 = db.cosmic_mission(1060).expect("U1060 exists");
    assert_eq!(m1060.archetype(), CosmicMissionArchetype::DualBoxGold1000);
    let r_entry = m1060.recipes[0];
    let rid = r_entry.recipe_id;
    let max_q = find_mission_recipe_max_q(&db, rid);

    // Branch A: Armed from WKSMission -> Craft #1 100% -> 1000 pts -> immediate Completed (Gold)
    let mut sm = CosmicMissionMachine::new();
    sm.handle_input(
        CosmicMissionInput::MissionBoardClosed { now_ms: 1_000 },
        &db,
    );
    assert!(matches!(
        sm.state(),
        CosmicMissionState::ArmedFromMissionBoard { .. }
    ));

    sm.handle_input(
        CosmicMissionInput::CraftOpened {
            recipe_id: rid,
            max_quality: max_q,
            is_opening_step1: true,
            observed_duty_charges: Some(m1060.duty_action_charges),
            now_ms: 5_000,
        },
        &db,
    );
    let d1 = sm.craft_directive(rid, max_q);
    assert!(d1.active);
    assert!(d1.allow_duty_action());
    assert_eq!(
        (d1.b_low, d1.b_high),
        (0, 1),
        "U1060 Craft #1 compares 0 vs 1 charge via DualBox"
    );
    assert_eq!(d1.display_target_quality(), None);

    sm.handle_input(
        CosmicMissionInput::CraftFinished {
            recipe_id: rid,
            outcome: CosmicCraftOutcome::Completed,
            final_quality: max_q,
            max_quality: max_q,
            duty_uses: 1,
            steps: 18,
            duration_ms: 42_000,
            observed_pool_remaining: Some(0),
            session_id: Some("s1".to_string()),
            now_ms: 47_000,
        },
        &db,
    );
    match sm.state() {
        CosmicMissionState::Completed(done) => {
            assert_eq!(done.mission_id, 1060);
            assert_eq!(done.estimated_score, 1_000);
            assert_eq!(done.star_tier, CosmicStarTier::Gold);
            assert_eq!(done.crafts.len(), 1);
        }
        other => panic!("expected Completed(Gold), got {other:?}"),
    }

    // Branch B: Craft #1 lands at 88% (760 pts) -> Craft #2 gets dynamic makeup target_quality_override
    let mut sm2 = CosmicMissionMachine::new();
    sm2.handle_input(
        CosmicMissionInput::NotebookObserved {
            obs: CosmicNotebookObservation {
                mission_id: 1060,
                recipe_id: rid,
                craftable_count: 2,
                held_nq: 0,
                held_hq_or_collectable: 0,
                material_req_per_craft: Some(1),
                material_owned_nq: Some(2),
                material_owned_hq: Some(0),
                material_self_consistent: true,
                observed_duty_charges: Some(1),
            },
            now_ms: 1_000,
        },
        &db,
    );
    assert!(sm2.state().is_active());

    sm2.handle_input(
        CosmicMissionInput::CraftOpened {
            recipe_id: rid,
            max_quality: max_q,
            is_opening_step1: true,
            observed_duty_charges: Some(1),
            now_ms: 2_000,
        },
        &db,
    );
    let q88 = (max_q * 88) / 100 + 1; // 88% -> 700 + (88-85)*20 = 760 pts
    sm2.handle_input(
        CosmicMissionInput::CraftFinished {
            recipe_id: rid,
            outcome: CosmicCraftOutcome::Completed,
            final_quality: q88,
            max_quality: max_q,
            duty_uses: 1,
            steps: 19,
            duration_ms: 45_000,
            observed_pool_remaining: Some(0),
            session_id: Some("s2a".to_string()),
            now_ms: 47_000,
        },
        &db,
    );
    let active = sm2.state().active().expect("still active after 760/1000");
    assert_eq!(active.estimated_score, 760);
    assert_eq!(active.crates_left, 1);
    assert_eq!(active.duty_charges_left, 0);

    // Craft #2 opens: gap is 240 pts -> exact CN 7.55 inverse = 60% (300 pts) with multi-tier safety floor
    sm2.handle_input(
        CosmicMissionInput::CraftOpened {
            recipe_id: rid,
            max_quality: max_q,
            is_opening_step1: true,
            observed_duty_charges: Some(0),
            now_ms: 50_000,
        },
        &db,
    );
    let d2 = sm2.craft_directive(rid, max_q);
    assert!(d2.active);
    assert!(!d2.allow_duty_action());
    assert_eq!((d2.b_low, d2.b_high), (0, 0));
    let expected_tq = min_quality_for_target_score(max_q, &r_entry, 100, 240).expect("min q");
    assert_eq!(d2.display_target_quality(), Some(expected_tq));
    assert!(expected_tq < max_q);
    let g2 = d2.quality_goal.expect("makeup multi-tier goal");
    assert!(
        g2.utility_weights[1] > 0.0 && g2.utility_weights[3] > 0.5,
        "makeup craft must keep lower-tier safety weight instead of pure cliff, got {:?}",
        g2.utility_weights
    );

    // Finish Craft #2 at expected_tq (63% -> 300 pts) -> 760 + 300 = 1060 >= 1000 Gold!
    sm2.handle_input(
        CosmicMissionInput::CraftFinished {
            recipe_id: rid,
            outcome: CosmicCraftOutcome::Completed,
            final_quality: expected_tq,
            max_quality: max_q,
            duty_uses: 0,
            steps: 10,
            duration_ms: 25_000,
            observed_pool_remaining: Some(0),
            session_id: Some("s2b".to_string()),
            now_ms: 75_000,
        },
        &db,
    );
    match sm2.state() {
        CosmicMissionState::Completed(done) => {
            assert_eq!(done.estimated_score, 1_060);
            assert_eq!(done.star_tier, CosmicStarTier::Gold);
            assert_eq!(done.crafts.len(), 2);
        }
        other => panic!("expected Completed(Gold), got {other:?}"),
    }
}

#[test]
fn u1067_zero_retry_chain_conserves_on_intermediate_and_releases_on_final() {
    let db = db();
    let m1067 = db.cosmic_mission(1067).expect("U1067 exists");
    assert_eq!(m1067.archetype(), CosmicMissionArchetype::ZeroRetryChain);
    let inter = m1067
        .recipes
        .iter()
        .find(|r| r.role == CosmicRecipeRole::Intermediate)
        .expect("intermediate");
    let fin = m1067
        .recipes
        .iter()
        .find(|r| r.role == CosmicRecipeRole::Final)
        .expect("final");
    let inter_q = find_mission_recipe_max_q(&db, inter.recipe_id);
    let fin_q = find_mission_recipe_max_q(&db, fin.recipe_id);

    let mut sm = CosmicMissionMachine::new();
    sm.handle_input(
        CosmicMissionInput::MissionBoardClosed { now_ms: 1_000 },
        &db,
    );
    sm.handle_input(
        CosmicMissionInput::CraftOpened {
            recipe_id: inter.recipe_id,
            max_quality: inter_q,
            is_opening_step1: true,
            observed_duty_charges: Some(1),
            now_ms: 3_000,
        },
        &db,
    );

    // Craft #1 (Intermediate): 1 charge shared with harder Final -> DualBox (0, 1) + chain Bellman!
    let d_inter = sm.craft_directive(inter.recipe_id, inter_q);
    assert!(d_inter.active);
    assert!(d_inter.allow_duty_action());
    assert_eq!((d_inter.b_low, d_inter.b_high), (0, 1));
    assert!(d_inter.use_chain_bellman);
    assert_eq!(d_inter.chain_final_recipe_id, Some(fin.recipe_id));
    assert!(!d_inter.chain_final_is_normal_hq);

    // Finish Intermediate cleanly without spending SSH (+80 pts)
    sm.handle_input(
        CosmicMissionInput::CraftFinished {
            recipe_id: inter.recipe_id,
            outcome: CosmicCraftOutcome::Completed,
            final_quality: inter_q,
            max_quality: inter_q,
            duty_uses: 0,
            steps: 14,
            duration_ms: 32_000,
            observed_pool_remaining: Some(1),
            session_id: Some("c1".to_string()),
            now_ms: 35_000,
        },
        &db,
    );
    let active = sm.state().active().expect("active between chain crafts");
    assert_eq!(active.estimated_score, 80);
    assert_eq!(active.crates_left, 0);
    assert_eq!(active.total_intermediates_held(), 1);
    assert_eq!(active.duty_charges_left, 1);

    // Craft #2 (Final): last craft -> release all remaining charges `(1, 1)`!
    sm.handle_input(
        CosmicMissionInput::CraftOpened {
            recipe_id: fin.recipe_id,
            max_quality: fin_q,
            is_opening_step1: true,
            observed_duty_charges: Some(1),
            now_ms: 38_000,
        },
        &db,
    );
    let d_fin = sm.craft_directive(fin.recipe_id, fin_q);
    assert!(d_fin.active);
    assert!(d_fin.allow_duty_action());
    assert_eq!((d_fin.b_low, d_fin.b_high), (1, 1));
    assert!(!d_fin.use_chain_bellman);

    sm.handle_input(
        CosmicMissionInput::CraftFinished {
            recipe_id: fin.recipe_id,
            outcome: CosmicCraftOutcome::Completed,
            final_quality: fin_q,
            max_quality: fin_q,
            duty_uses: 1,
            steps: 22,
            duration_ms: 52_000,
            observed_pool_remaining: Some(0),
            session_id: Some("c2".to_string()),
            now_ms: 90_000,
        },
        &db,
    );
    match sm.state() {
        CosmicMissionState::Completed(done) => {
            assert_eq!(done.estimated_score, 1_080);
            assert_eq!(done.star_tier, CosmicStarTier::Gold);
            assert_eq!(done.crafts.len(), 2);
        }
        other => panic!("expected Completed(1080 Gold), got {other:?}"),
    }
}

#[test]
fn u1396_mastery_3stage_recovery_refill_and_stage3_timer_policy() {
    let db = db();
    let m1396 = db.cosmic_mission(1396).expect("U1396 exists");
    assert_eq!(m1396.archetype(), CosmicMissionArchetype::Mastery3Stage);
    let rid = m1396.recipes[0].recipe_id;
    let max_q = find_mission_recipe_max_q(&db, rid);

    let mut sm = CosmicMissionMachine::new();
    sm.handle_input(
        CosmicMissionInput::MissionBoardClosed { now_ms: 1_000 },
        &db,
    );
    sm.handle_input(
        CosmicMissionInput::CraftOpened {
            recipe_id: rid,
            max_quality: max_q,
            is_opening_step1: true,
            observed_duty_charges: Some(4),
            now_ms: 2_000,
        },
        &db,
    );

    // Stage 1 (1.0x): timeless DualBox directive (no countdown / no rough time)
    let d_s1 = sm.craft_directive(rid, max_q);
    assert!(d_s1.active);
    assert_eq!(d_s1.mastery_stage_idx, Some(0));
    assert_eq!(d_s1.pool_charges_at_craft_start, 4);
    assert!(d_s1.b_low < d_s1.b_high);

    // Clear Stage 1 with 100% quality (+1000) spending 2 charges -> triggers Stage 1 recovery (+180s, +2 SSH)!
    sm.handle_input(
        CosmicMissionInput::CraftFinished {
            recipe_id: rid,
            outcome: CosmicCraftOutcome::Completed,
            final_quality: max_q,
            max_quality: max_q,
            duty_uses: 2,
            steps: 20,
            duration_ms: 50_000,
            observed_pool_remaining: Some(2),
            session_id: None,
            now_ms: 52_000,
        },
        &db,
    );
    let a1 = sm.state().active().expect("active in Stage 2");
    assert_eq!(a1.stage_idx, 1);
    assert_eq!(a1.stage_multiplier_pct, 150);
    assert_eq!(a1.estimated_score, 1_000);
    assert_eq!(a1.total_recovered_time_secs, 180);
    assert_eq!(a1.total_recovered_charges, 2);
    assert_eq!(a1.duty_charges_left, 4); // 4 - 2 + 2 = 4
    assert!(a1.just_refilled);

    // Observing `_ActionContents` jump back up to 4 MUST NOT trigger mismatch/fallback!
    sm.handle_input(
        CosmicMissionInput::ActionContentsObserved {
            remaining_charges: 4,
            max_charges: 4,
            dimmed_exhausted: false,
            now_ms: 53_000,
        },
        &db,
    );
    assert!(sm.state().is_active());

    // Stage 2 (1.5x): gate craft -> 0 reserve penalty; 100% quality adds 1500 -> 2500 -> Stage 3 (+360s, +6 SSH)!
    sm.handle_input(
        CosmicMissionInput::CraftOpened {
            recipe_id: rid,
            max_quality: max_q,
            is_opening_step1: true,
            observed_duty_charges: Some(4),
            now_ms: 55_000,
        },
        &db,
    );
    let d_s2 = sm.craft_directive(rid, max_q);
    assert_eq!(d_s2.mastery_stage_idx, Some(1));
    assert_eq!(d_s2.pool_charges_at_craft_start, 4);
    assert!(d_s2.b_low < d_s2.b_high);

    sm.handle_input(
        CosmicMissionInput::CraftFinished {
            recipe_id: rid,
            outcome: CosmicCraftOutcome::Completed,
            final_quality: max_q,
            max_quality: max_q,
            duty_uses: 2,
            steps: 20,
            duration_ms: 50_000,
            observed_pool_remaining: Some(2),
            session_id: None,
            now_ms: 105_000,
        },
        &db,
    );
    let a2 = sm.state().active().expect("active in Stage 3");
    assert_eq!(a2.stage_idx, 2);
    assert_eq!(a2.stage_multiplier_pct, 200);
    assert_eq!(a2.estimated_score, 2_500);
    assert_eq!(a2.total_recovered_time_secs, 540); // 180 + 360
    assert_eq!(a2.total_recovered_charges, 8); // 2 + 6
    assert_eq!(a2.duty_charges_left, 8); // 4 - 2 + 6 = 8

    // Stage 3 (2.0x): purely timeless DualBox directive — independent of elapsed clock
    sm.handle_input(
        CosmicMissionInput::CraftOpened {
            recipe_id: rid,
            max_quality: max_q,
            is_opening_step1: true,
            observed_duty_charges: Some(8),
            now_ms: 106_000,
        },
        &db,
    );
    let d_s3 = sm.craft_directive(rid, max_q);
    assert!(d_s3.active);
    assert_eq!(d_s3.mastery_stage_idx, Some(2));
    assert_eq!(d_s3.pool_charges_at_craft_start, 8);
    assert_eq!((d_s3.b_low, d_s3.b_high), (1, 1));
    // Verify `effective_step_bracket` properly subtracts `used_this_craft` for an NN-refined `(1, 2)` bracket:
    assert_eq!(d_s3.effective_step_bracket(Some((1, 2)), 0, 8), (1, 2));
    assert_eq!(d_s3.effective_step_bracket(Some((1, 2)), 1, 7), (0, 1));
    assert_eq!(d_s3.effective_step_bracket(Some((1, 2)), 2, 6), (0, 0));
}

#[test]
fn u1392_fixed_zero_spare_multi_caps_craft1_protects_silver_and_downgrades_craft2_deficit() {
    let db = db();
    let m1392 = db.cosmic_mission(1392).expect("U1392 exists");
    assert_eq!(
        m1392.archetype(),
        CosmicMissionArchetype::FixedZeroSpareMulti
    );
    let rid = m1392.recipes[0].recipe_id;
    let max_q = find_mission_recipe_max_q(&db, rid);

    let mut sm = CosmicMissionMachine::new();
    sm.handle_input(
        CosmicMissionInput::MissionBoardClosed { now_ms: 1_000 },
        &db,
    );
    sm.handle_input(
        CosmicMissionInput::CraftOpened {
            recipe_id: rid,
            max_quality: max_q,
            is_opening_step1: true,
            observed_duty_charges: Some(2),
            now_ms: 2_000,
        },
        &db,
    );
    let d1 = sm.craft_directive(rid, max_q);
    assert!(d1.active);
    assert_eq!((d1.b_low, d1.b_high), (0, 1));
    // After Craft #1 uses 1 SSH, remaining bracket MUST drop to (0, 0) so Craft #1 never steals Craft #2's SSH!
    assert_eq!(d1.effective_step_bracket(None, 0, 2), (0, 1));
    assert_eq!(d1.effective_step_bracket(None, 1, 1), (0, 0));
    let g1 = d1.quality_goal.expect("Craft #1 Silver-protecting goal");
    assert_eq!(
        g1.utility_weights,
        UtilityWeights::multi_tier(0.15, 0.0, 0.85).as_array()
    );
    assert_eq!(g1.quality_tiers[2], max_q);
    assert!(g1.quality_tiers[0] < max_q && g1.quality_tiers[0] > (max_q * 85) / 100);

    // Craft #1 finishes at 95% (900 pts) -> Gold 2000 unreachable, Craft #2 downgrades precisely to Silver 1800 (900 pts = 95%)
    let q95 = min_quality_for_collectable_score(900, max_q, [50, 60, 85]).expect("q95");
    sm.handle_input(
        CosmicMissionInput::CraftFinished {
            recipe_id: rid,
            outcome: CosmicCraftOutcome::Completed,
            final_quality: q95,
            max_quality: max_q,
            duty_uses: 1,
            steps: 18,
            duration_ms: 40_000,
            observed_pool_remaining: Some(1),
            session_id: None,
            now_ms: 42_000,
        },
        &db,
    );
    sm.handle_input(
        CosmicMissionInput::CraftOpened {
            recipe_id: rid,
            max_quality: max_q,
            is_opening_step1: true,
            observed_duty_charges: Some(1),
            now_ms: 45_000,
        },
        &db,
    );
    let d2 = sm.craft_directive(rid, max_q);
    assert!(d2.active);
    assert_eq!((d2.b_low, d2.b_high), (1, 1));
    assert_eq!(d2.display_target_quality(), Some(q95));

    // Also verify build_collectable_deficit_goal pure completion when neither Gold nor Silver is reachable
    let g_unreach = build_collectable_deficit_goal(max_q, [50, 60, 85], 700, 0, 1800, 2000);
    assert_eq!(g_unreach.target_quality, None);
    assert_eq!(
        g_unreach.utility_weights,
        UtilityWeights::pure_completion().as_array()
    );
    assert_eq!(g_unreach.display_target_quality, Some(0));
}

#[test]
fn mid_craft_join_and_ledger_mismatch_fallback_and_auto_recover_on_next_clean_start() {
    let db = db();
    let m1060 = db.cosmic_mission(1060).expect("U1060 exists");
    let rid = m1060.recipes[0].recipe_id;
    let max_q = find_mission_recipe_max_q(&db, rid);

    // 1. Mid-craft join directly in Idle (no WKSMission armed, no full notebook) -> FallbackSingleCraft
    let mut sm = CosmicMissionMachine::new();
    sm.handle_input(
        CosmicMissionInput::CraftOpened {
            recipe_id: rid,
            max_quality: max_q,
            is_opening_step1: false,
            observed_duty_charges: Some(1),
            now_ms: 10_000,
        },
        &db,
    );
    assert!(matches!(
        sm.state(),
        CosmicMissionState::FallbackSingleCraft {
            mission_id: Some(1060),
            reason: CosmicFallbackReason::MidCraftJoin,
            ..
        }
    ));
    let d_fb = sm.craft_directive(rid, max_q);
    assert!(!d_fb.active);
    assert_eq!((d_fb.b_low, d_fb.b_high), (0, 0));
    assert_eq!(d_fb.display_target_quality(), None);

    // 2. Cancelling ArmedFromMissionBoard via ManualFinish returns to Idle, so opening a craft
    //    without re-arming or full notebook falls back cleanly.
    sm.handle_input(
        CosmicMissionInput::MissionBoardClosed { now_ms: 20_000 },
        &db,
    );
    sm.handle_input(CosmicMissionInput::ManualFinish { now_ms: 21_000 }, &db);
    assert_eq!(*sm.state(), CosmicMissionState::Idle);
    sm.handle_input(
        CosmicMissionInput::CraftOpened {
            recipe_id: rid,
            max_quality: max_q,
            is_opening_step1: true,
            observed_duty_charges: Some(1),
            now_ms: 22_000,
        },
        &db,
    );
    assert!(sm.state().is_fallback());

    // 3. Auto-recovers cleanly to Active when the next mission begins cleanly via MissionBoardClosed
    //    (even after a long prep delay with no TTL expiration)!
    let recover_board_ms = 30_000;
    sm.handle_input(
        CosmicMissionInput::MissionBoardClosed {
            now_ms: recover_board_ms,
        },
        &db,
    );
    let long_prep_ms = recover_board_ms + 10 * 60_000;
    sm.handle_input(
        CosmicMissionInput::Tick {
            now_ms: long_prep_ms,
        },
        &db,
    );
    sm.handle_input(
        CosmicMissionInput::CraftOpened {
            recipe_id: rid,
            max_quality: max_q,
            is_opening_step1: true,
            observed_duty_charges: Some(1),
            now_ms: long_prep_ms + 1_000,
        },
        &db,
    );
    assert!(sm.state().is_active());

    // 4. Unexpected `_ActionContents` drop while out of craft -> DutyChargeMismatch fallback
    sm.handle_input(
        CosmicMissionInput::CraftFinished {
            recipe_id: rid,
            outcome: CosmicCraftOutcome::Completed,
            final_quality: (max_q * 60) / 100 + 1,
            max_quality: max_q,
            duty_uses: 0,
            steps: 10,
            duration_ms: 20_000,
            observed_pool_remaining: Some(1),
            session_id: None,
            now_ms: long_prep_ms + 25_000,
        },
        &db,
    );
    assert!(sm.state().is_active());
    sm.handle_input(
        CosmicMissionInput::ActionContentsObserved {
            remaining_charges: 0,
            max_charges: 1,
            dimmed_exhausted: true,
            now_ms: long_prep_ms + 27_000,
        },
        &db,
    );
    assert!(matches!(
        sm.state(),
        CosmicMissionState::FallbackSingleCraft {
            reason: CosmicFallbackReason::DutyChargeMismatch,
            ..
        }
    ));
}

#[test]
fn armed_mission_board_survives_unstarted_chain_final_notebook_glimpse() {
    let db = db();
    let m1067 = db.cosmic_mission(1067).expect("U1067 chain mission exists");
    let inter = m1067
        .recipes
        .iter()
        .find(|r| r.role == CosmicRecipeRole::Intermediate)
        .expect("intermediate");
    let fin = m1067
        .recipes
        .iter()
        .find(|r| r.role == CosmicRecipeRole::Final)
        .expect("final");
    let inter_q = find_mission_recipe_max_q(&db, inter.recipe_id);

    let mut sm = CosmicMissionMachine::new();
    sm.handle_input(
        CosmicMissionInput::MissionBoardClosed { now_ms: 1_000 },
        &db,
    );
    // Player opens WKSRecipeNotebook and cursor briefly sits on the Final recipe (0 craftable, 0 held).
    sm.handle_input(
        CosmicMissionInput::NotebookObserved {
            obs: CosmicNotebookObservation {
                mission_id: 1067,
                recipe_id: fin.recipe_id,
                craftable_count: 0,
                held_nq: 0,
                held_hq_or_collectable: 0,
                material_req_per_craft: Some(1),
                material_owned_nq: Some(0),
                material_owned_hq: Some(0),
                material_self_consistent: true,
                observed_duty_charges: Some(m1067.duty_action_charges),
            },
            now_ms: 3_000,
        },
        &db,
    );
    assert!(
        matches!(sm.state(), CosmicMissionState::ArmedFromMissionBoard { .. }),
        "glimpsing unstarted chain Final recipe must not clobber ArmedFromMissionBoard"
    );

    // Player then starts the Intermediate recipe at Step #1 -> enters Active cleanly!
    sm.handle_input(
        CosmicMissionInput::CraftOpened {
            recipe_id: inter.recipe_id,
            max_quality: inter_q,
            is_opening_step1: true,
            observed_duty_charges: Some(m1067.duty_action_charges),
            now_ms: 5_000,
        },
        &db,
    );
    assert!(sm.state().is_active());
}

#[test]
fn abandon_and_reaccept_zero_duty_mission_splits_cleanly() {
    let db = db();
    // U580 is a zero-duty-action DualBoxGold1000 mission
    let m580 = db.cosmic_mission(580).expect("U580 exists");
    assert_eq!(m580.duty_action_charges, 0);
    let rid = m580.recipes[0].recipe_id;
    let max_q = find_mission_recipe_max_q(&db, rid);

    let mut sm = CosmicMissionMachine::new();
    sm.handle_input(
        CosmicMissionInput::MissionBoardClosed { now_ms: 1_000 },
        &db,
    );
    sm.handle_input(
        CosmicMissionInput::CraftOpened {
            recipe_id: rid,
            max_quality: max_q,
            is_opening_step1: true,
            observed_duty_charges: None,
            now_ms: 2_000,
        },
        &db,
    );
    let first_instance = sm.state().active().unwrap().instance_id;
    sm.handle_input(
        CosmicMissionInput::CraftFinished {
            recipe_id: rid,
            outcome: CosmicCraftOutcome::Completed,
            final_quality: (max_q * 60) / 100 + 1, // 300 pts
            max_quality: max_q,
            duty_uses: 0,
            steps: 12,
            duration_ms: 24_000,
            observed_pool_remaining: None,
            session_id: None,
            now_ms: 26_000,
        },
        &db,
    );
    assert_eq!(sm.state().active().unwrap().estimated_score, 300);

    // Player abandons and re-accepts the SAME zero-duty mission -> notebook shows full 2 crates & 0 held!
    sm.handle_input(
        CosmicMissionInput::NotebookObserved {
            obs: CosmicNotebookObservation {
                mission_id: 580,
                recipe_id: rid,
                craftable_count: 2,
                held_nq: 0,
                held_hq_or_collectable: 0,
                material_req_per_craft: Some(1),
                material_owned_nq: Some(2),
                material_owned_hq: Some(0),
                material_self_consistent: true,
                observed_duty_charges: None,
            },
            now_ms: 35_000,
        },
        &db,
    );
    let second = sm
        .state()
        .active()
        .expect("restarted cleanly as new Active");
    assert_ne!(second.instance_id, first_instance);
    assert_eq!(second.estimated_score, 0);
    assert_eq!(second.crates_left, 2);
    assert_eq!(
        sm.history().len(),
        1,
        "previous aborted mission archived in history"
    );
}

#[test]
fn normal_hq_partial_quality_reconciles_via_notebook_n36_held_hq() {
    let db = db();
    // U31: 2-recipe SpareRetryChain where Final is Normal HQ (NQ=200, HQ=800), S=560, G=880
    let m31 = db.cosmic_mission(31).expect("U31 exists");
    assert_eq!(m31.archetype(), CosmicMissionArchetype::SpareRetryChain);
    let inter = m31
        .recipes
        .iter()
        .find(|r| r.role == CosmicRecipeRole::Intermediate)
        .expect("inter");
    let fin = m31
        .recipes
        .iter()
        .find(|r| r.role == CosmicRecipeRole::Final)
        .expect("final");
    assert!(fin.can_be_hq && !fin.is_collectable);
    let inter_q = find_mission_recipe_max_q(&db, inter.recipe_id);
    let fin_q = find_mission_recipe_max_q(&db, fin.recipe_id);

    let mut sm = CosmicMissionMachine::new();
    sm.handle_input(
        CosmicMissionInput::MissionBoardClosed { now_ms: 1_000 },
        &db,
    );
    sm.handle_input(
        CosmicMissionInput::CraftOpened {
            recipe_id: inter.recipe_id,
            max_quality: inter_q,
            is_opening_step1: true,
            observed_duty_charges: Some(1),
            now_ms: 2_000,
        },
        &db,
    );
    sm.handle_input(
        CosmicMissionInput::CraftFinished {
            recipe_id: inter.recipe_id,
            outcome: CosmicCraftOutcome::Completed,
            final_quality: inter_q,
            max_quality: inter_q,
            duty_uses: 0,
            steps: 10,
            duration_ms: 20_000,
            observed_pool_remaining: Some(1),
            session_id: None,
            now_ms: 22_000,
        },
        &db,
    );
    // Final finishes at 85% quality (non-100% Normal HQ -> provisionally 200 NQ, total 280)
    sm.handle_input(
        CosmicMissionInput::CraftOpened {
            recipe_id: fin.recipe_id,
            max_quality: fin_q,
            is_opening_step1: true,
            observed_duty_charges: Some(1),
            now_ms: 24_000,
        },
        &db,
    );
    sm.handle_input(
        CosmicMissionInput::CraftFinished {
            recipe_id: fin.recipe_id,
            outcome: CosmicCraftOutcome::Completed,
            final_quality: (fin_q * 85) / 100,
            max_quality: fin_q,
            duty_uses: 0,
            steps: 14,
            duration_ms: 30_000,
            observed_pool_remaining: Some(1),
            session_id: None,
            now_ms: 54_000,
        },
        &db,
    );
    assert_eq!(sm.state().active().unwrap().estimated_score, 280);

    // WKSRecipeNotebook N36 confirms 1 HQ landed -> retroactively upgrades +600 -> 880 Gold -> Completed!
    sm.handle_input(
        CosmicMissionInput::NotebookObserved {
            obs: CosmicNotebookObservation {
                mission_id: 31,
                recipe_id: fin.recipe_id,
                craftable_count: 0,
                held_nq: 0,
                held_hq_or_collectable: 1,
                material_req_per_craft: Some(1),
                material_owned_nq: Some(0),
                material_owned_hq: Some(0),
                material_self_consistent: true,
                observed_duty_charges: Some(1),
            },
            now_ms: 56_000,
        },
        &db,
    );
    match sm.state() {
        CosmicMissionState::Completed(done) => {
            assert_eq!(done.estimated_score, 880);
            assert_eq!(done.star_tier, CosmicStarTier::Gold);
            assert_eq!(done.crafts[1].is_hq, Some(true));
            assert_eq!(done.crafts[1].score_delta, 800);
        }
        other => panic!("expected Completed(880 Gold) after N36 HQ confirmation, got {other:?}"),
    }
}

#[test]
fn three_recipe_parallel_mission_tracks_all_three_recipes() {
    let db = db();
    // U30: 3-recipe parallel zero-spare collectables (S=2800, G=3000)
    let m30 = db.cosmic_mission(30).expect("U30 exists");
    assert_eq!(m30.recipes.len(), 3);
    assert_eq!(m30.archetype(), CosmicMissionArchetype::FixedZeroSpareMulti);

    let mut sm = CosmicMissionMachine::new();
    sm.handle_input(
        CosmicMissionInput::MissionBoardClosed { now_ms: 1_000 },
        &db,
    );

    for (idx, r) in m30.recipes.iter().enumerate() {
        let max_q = find_mission_recipe_max_q(&db, r.recipe_id);
        let t = 2_000 + (idx as u64) * 40_000;
        sm.handle_input(
            CosmicMissionInput::CraftOpened {
                recipe_id: r.recipe_id,
                max_quality: max_q,
                is_opening_step1: true,
                observed_duty_charges: None,
                now_ms: t,
            },
            &db,
        );
        sm.handle_input(
            CosmicMissionInput::CraftFinished {
                recipe_id: r.recipe_id,
                outcome: CosmicCraftOutcome::Completed,
                final_quality: max_q,
                max_quality: max_q,
                duty_uses: 0,
                steps: 15,
                duration_ms: 30_000,
                observed_pool_remaining: None,
                session_id: None,
                now_ms: t + 30_000,
            },
            &db,
        );
    }

    match sm.state() {
        CosmicMissionState::Completed(done) => {
            assert_eq!(done.estimated_score, 3_000);
            assert_eq!(done.star_tier, CosmicStarTier::Gold);
            assert_eq!(done.crafts.len(), 3);
        }
        other => panic!("expected Completed(3000 Gold), got {other:?}"),
    }
}

#[test]
fn armed_from_mission_board_shows_strip_and_never_expires_on_long_tick() {
    let db = db();
    let mut sm = CosmicMissionMachine::new();
    assert!(!sm.state().should_show_strip());

    let long_idle_ms = COSMIC_MISSION_IDLE_TIMEOUT_MS + 60 * 60 * 1_000;

    // 1. Opening WKSMission from Idle immediately enters ArmedFromMissionBoard { board_open: true }
    //    and never expires on Tick.
    sm.handle_input(
        CosmicMissionInput::MissionBoardOpened { now_ms: 2_000 },
        &db,
    );
    assert_eq!(
        *sm.state(),
        CosmicMissionState::ArmedFromMissionBoard {
            board_open: true,
            armed_at_ms: 2_000,
        }
    );
    assert!(sm.state().should_show_strip());
    sm.handle_input(
        CosmicMissionInput::Tick {
            now_ms: 2_000 + long_idle_ms,
        },
        &db,
    );
    assert_eq!(
        *sm.state(),
        CosmicMissionState::ArmedFromMissionBoard {
            board_open: true,
            armed_at_ms: 2_000,
        },
        "Tick must NOT expire ArmedFromMissionBoard while board_open == true"
    );

    // 2. Closing WKSMission transitions smoothly to board_open == false and ALSO stays armed
    //    indefinitely across arbitrary long Ticks (no TTL/countdown).
    sm.handle_input(
        CosmicMissionInput::MissionBoardClosed { now_ms: 10_000 },
        &db,
    );
    assert_eq!(
        *sm.state(),
        CosmicMissionState::ArmedFromMissionBoard {
            board_open: false,
            armed_at_ms: 10_000,
        }
    );
    assert!(sm.state().should_show_strip());
    sm.handle_input(
        CosmicMissionInput::Tick {
            now_ms: 10_000 + long_idle_ms,
        },
        &db,
    );
    assert_eq!(
        *sm.state(),
        CosmicMissionState::ArmedFromMissionBoard {
            board_open: false,
            armed_at_ms: 10_000,
        },
        "Tick must NOT expire ArmedFromMissionBoard even when board_open == false"
    );

    // 3. Reopening WKSMission transitions back to board_open == true and never expires.
    sm.handle_input(
        CosmicMissionInput::MissionBoardOpened { now_ms: 20_000 },
        &db,
    );
    assert_eq!(
        *sm.state(),
        CosmicMissionState::ArmedFromMissionBoard {
            board_open: true,
            armed_at_ms: 20_000,
        }
    );
    assert!(sm.state().should_show_strip());
    sm.handle_input(
        CosmicMissionInput::Tick {
            now_ms: 20_000 + long_idle_ms,
        },
        &db,
    );
    assert_eq!(
        *sm.state(),
        CosmicMissionState::ArmedFromMissionBoard {
            board_open: true,
            armed_at_ms: 20_000,
        }
    );

    // 4. CraftOpened works seamlessly directly from board_open == true (even after long idle),
    //    and opening WKSMission while Active must NOT clear Active.
    let max_q = find_mission_recipe_max_q(&db, 37_520);
    sm.handle_input(
        CosmicMissionInput::CraftOpened {
            recipe_id: 37_520,
            max_quality: max_q,
            is_opening_step1: true,
            observed_duty_charges: Some(1),
            now_ms: 20_000 + long_idle_ms + 5_000,
        },
        &db,
    );
    assert!(sm.state().is_active());
    sm.handle_input(
        CosmicMissionInput::MissionBoardOpened {
            now_ms: 20_000 + long_idle_ms + 10_000,
        },
        &db,
    );
    assert!(sm.state().is_active());

    // 5. NotebookObserved works seamlessly from board_open == true (both unstarted chain Final
    //    preservation and full-stock entry activation).
    let m1067 = db.cosmic_mission(1067).expect("U1067 exists");
    let fin = m1067
        .recipes
        .iter()
        .find(|r| r.role == CosmicRecipeRole::Final)
        .expect("final");
    let mut sm_nb = CosmicMissionMachine::new();
    sm_nb.handle_input(
        CosmicMissionInput::MissionBoardOpened { now_ms: 1_000 },
        &db,
    );
    sm_nb.handle_input(
        CosmicMissionInput::NotebookObserved {
            obs: CosmicNotebookObservation {
                mission_id: 1067,
                recipe_id: fin.recipe_id,
                craftable_count: 0,
                held_nq: 0,
                held_hq_or_collectable: 0,
                material_req_per_craft: Some(1),
                material_owned_nq: Some(0),
                material_owned_hq: Some(0),
                material_self_consistent: true,
                observed_duty_charges: Some(m1067.duty_action_charges),
            },
            now_ms: 1_000 + long_idle_ms,
        },
        &db,
    );
    assert_eq!(
        *sm_nb.state(),
        CosmicMissionState::ArmedFromMissionBoard {
            board_open: true,
            armed_at_ms: 1_000,
        },
        "unstarted chain Final glimpse must preserve ArmedFromMissionBoard(board_open=true)"
    );
    let m1060 = db.cosmic_mission(1060).expect("U1060 exists");
    sm_nb.handle_input(
        CosmicMissionInput::NotebookObserved {
            obs: CosmicNotebookObservation {
                mission_id: 1060,
                recipe_id: m1060.recipes[0].recipe_id,
                craftable_count: 2,
                held_nq: 0,
                held_hq_or_collectable: 0,
                material_req_per_craft: Some(1),
                material_owned_nq: Some(2),
                material_owned_hq: Some(0),
                material_self_consistent: true,
                observed_duty_charges: Some(m1060.duty_action_charges),
            },
            now_ms: 1_000 + long_idle_ms + 5_000,
        },
        &db,
    );
    assert!(sm_nb.state().is_active());

    // 6. Closed ArmedFromMissionBoard survives long Tick and enters Active on CraftOpened,
    //    and clears cleanly on ManualFinish, NonCosmicCraftOpened, or Reset.
    let mut sm_closed = CosmicMissionMachine::new();
    sm_closed.handle_input(
        CosmicMissionInput::MissionBoardClosed { now_ms: 1_000 },
        &db,
    );
    sm_closed.handle_input(
        CosmicMissionInput::Tick {
            now_ms: 1_000 + long_idle_ms,
        },
        &db,
    );
    assert_eq!(
        *sm_closed.state(),
        CosmicMissionState::ArmedFromMissionBoard {
            board_open: false,
            armed_at_ms: 1_000,
        }
    );
    sm_closed.handle_input(
        CosmicMissionInput::CraftOpened {
            recipe_id: 37_520,
            max_quality: max_q,
            is_opening_step1: true,
            observed_duty_charges: Some(1),
            now_ms: 1_000 + long_idle_ms + 1_000,
        },
        &db,
    );
    assert!(sm_closed.state().is_active());

    for clear_event in [
        CosmicMissionInput::ManualFinish { now_ms: 5_000 },
        CosmicMissionInput::NonCosmicCraftOpened { now_ms: 5_000 },
        CosmicMissionInput::Reset,
    ] {
        let mut sm_clear = CosmicMissionMachine::new();
        sm_clear.handle_input(
            CosmicMissionInput::MissionBoardClosed { now_ms: 1_000 },
            &db,
        );
        sm_clear.handle_input(clear_event, &db);
        assert_eq!(*sm_clear.state(), CosmicMissionState::Idle);
    }
}

#[test]
fn mission_board_opened_clears_fallback_and_completed_and_immediately_arms_open_ready() {
    let db = db();
    let m1060 = db.cosmic_mission(1060).expect("U1060 exists");
    let rid = m1060.recipes[0].recipe_id;
    let max_q = find_mission_recipe_max_q(&db, rid);

    // 1. FallbackSingleCraft -> MissionBoardOpened -> ArmedFromMissionBoard(open)
    //    -> MissionBoardClosed -> ArmedFromMissionBoard(closed)
    let mut sm = CosmicMissionMachine::new();
    sm.handle_input(
        CosmicMissionInput::CraftOpened {
            recipe_id: rid,
            max_quality: max_q,
            is_opening_step1: false,
            observed_duty_charges: Some(m1060.duty_action_charges),
            now_ms: 1_000,
        },
        &db,
    );
    assert!(matches!(
        sm.state(),
        CosmicMissionState::FallbackSingleCraft {
            mission_id: Some(1060),
            reason: CosmicFallbackReason::MidCraftJoin,
            ..
        }
    ));
    assert!(sm.state().should_show_strip());

    sm.handle_input(
        CosmicMissionInput::MissionBoardOpened { now_ms: 3_000 },
        &db,
    );
    assert_eq!(
        *sm.state(),
        CosmicMissionState::ArmedFromMissionBoard {
            board_open: true,
            armed_at_ms: 3_000,
        }
    );
    assert!(sm.state().should_show_strip());

    sm.handle_input(
        CosmicMissionInput::MissionBoardClosed { now_ms: 5_000 },
        &db,
    );
    assert_eq!(
        *sm.state(),
        CosmicMissionState::ArmedFromMissionBoard {
            board_open: false,
            armed_at_ms: 5_000,
        }
    );
    assert!(sm.state().should_show_strip());

    // 2. Completed -> MissionBoardOpened -> ArmedFromMissionBoard(open)
    //    -> MissionBoardClosed -> ArmedFromMissionBoard(closed)
    sm.handle_input(
        CosmicMissionInput::CraftOpened {
            recipe_id: rid,
            max_quality: max_q,
            is_opening_step1: true,
            observed_duty_charges: Some(m1060.duty_action_charges),
            now_ms: 7_000,
        },
        &db,
    );
    sm.handle_input(
        CosmicMissionInput::CraftFinished {
            recipe_id: rid,
            outcome: CosmicCraftOutcome::Completed,
            final_quality: max_q,
            max_quality: max_q,
            duty_uses: 1,
            steps: 16,
            duration_ms: 30_000,
            observed_pool_remaining: Some(0),
            session_id: Some("done-1".to_string()),
            now_ms: 37_000,
        },
        &db,
    );
    assert!(matches!(sm.state(), CosmicMissionState::Completed(_)));
    assert!(sm.state().should_show_strip());

    sm.handle_input(
        CosmicMissionInput::MissionBoardOpened { now_ms: 40_000 },
        &db,
    );
    assert_eq!(
        *sm.state(),
        CosmicMissionState::ArmedFromMissionBoard {
            board_open: true,
            armed_at_ms: 40_000,
        }
    );
    assert!(sm.state().should_show_strip());

    sm.handle_input(
        CosmicMissionInput::MissionBoardClosed { now_ms: 42_000 },
        &db,
    );
    assert_eq!(
        *sm.state(),
        CosmicMissionState::ArmedFromMissionBoard {
            board_open: false,
            armed_at_ms: 42_000,
        }
    );
}
