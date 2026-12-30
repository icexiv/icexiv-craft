use std::collections::{BTreeMap, HashSet};

use craft_session::{
    CosmicMissionArchetype, CosmicMissionRecipeEntry, CosmicRecipeRole, MATERIAL_MIRACLE_ACTION_ID,
    RecipeDatabase, STELLAR_STEADY_HAND_ACTION_ID, apply_stage_multiplier,
    classify_mission_archetype, expected_single_craft_score, identify_recipe_detailed,
    max_single_craft_score, min_quality_for_target_score, score_collectable, score_collectable_pct,
    score_normal_hq, score_required_quality, score_single_craft,
    score_single_craft_with_multiplier,
};
use craft_sim::{CraftCondition, CrafterProfile, DoHJob};
use vision::ValuePair;

#[test]
fn embedded_icxr_v5_exhaustive_cosmic_mission_integrity() {
    let db = RecipeDatabase::embedded();
    assert_eq!(db.game_version(), "2026.11.03.0000.0000");

    let missions = db.cosmic_missions();
    assert_eq!(
        missions.len(),
        1_240,
        "CN 7.55 must decode all 1,240 crafting WKSMissionUnit rows (1,224 single-job + 16 dual-class)"
    );

    let single_job = missions.iter().filter(|m| !m.is_dual_class()).count();
    let dual_class = missions.iter().filter(|m| m.is_dual_class()).count();
    assert_eq!(single_job, 1_224);
    assert_eq!(dual_class, 16);

    // Every mission ID is strictly increasing and O(1) lookup returns exact match.
    let mut prev_id = 0u16;
    let mut mapped_recipe_ids: HashSet<u32> = HashSet::new();
    for m in missions {
        assert!(m.mission_id > prev_id, "cosmic_missions must be sorted");
        prev_id = m.mission_id;
        assert!(!m.name_cn.is_empty());
        assert_eq!(db.cosmic_mission(m.mission_id), Some(m));
        assert!(
            m.doh_job().is_some(),
            "U{} must map to a DoH job",
            m.mission_id
        );
        assert!(
            !m.recipes.is_empty(),
            "U{} must link at least one valid crafting recipe",
            m.mission_id
        );

        for entry in &m.recipes {
            assert!(
                mapped_recipe_ids.insert(entry.recipe_id),
                "recipe {} mapped to multiple missions",
                entry.recipe_id
            );
            assert_eq!(db.cosmic_mission_for_recipe(entry.recipe_id), Some(m));
            assert_eq!(db.cosmic_recipe_entry(entry.recipe_id), Some((m, entry)));
            let rec = db
                .recipe(entry.recipe_id)
                .expect("mission recipe must exist in RecipeDatabase::recipes");
            assert!(rec.is_cosmic);
            assert_eq!(rec.cosmic_mission_id, Some(m.mission_id));
            assert_eq!(rec.item_id, entry.item_id);
            assert_eq!(rec.required_quality, entry.required_quality);
            assert_eq!(entry.amount_result, 1);
            assert!(
                matches!(entry.eval_category, 3 | 4),
                "U{} r{} unexpected eval_category {}",
                m.mission_id,
                entry.recipe_id,
                entry.eval_category
            );
        }
    }

    // 1,584 / 1,584 valid Cosmic recipes mapped 1:1; 432 / 432 Cosmic Expert recipes mapped 1:1.
    assert_eq!(mapped_recipe_ids.len(), 1_584);
    let cosmic_recipes: Vec<_> = db.recipes().iter().filter(|r| r.is_cosmic).collect();
    assert_eq!(cosmic_recipes.len(), 1_584);
    for r in &cosmic_recipes {
        let mid = r
            .cosmic_mission_id
            .expect("every cosmic RecipeRecord must carry cosmic_mission_id");
        let m = db
            .cosmic_mission(mid)
            .expect("cosmic_mission_id must resolve via O(1) lookup");
        assert!(m.recipe_entry(r.id).is_some());
        assert_eq!(db.cosmic_mission_for_recipe(r.id), Some(m));
    }
    let non_cosmic_with_mid = db
        .recipes()
        .iter()
        .filter(|r| !r.is_cosmic && r.cosmic_mission_id.is_some())
        .count();
    assert_eq!(non_cosmic_with_mid, 0);

    let cosmic_expert_recipes: Vec<_> = cosmic_recipes.iter().filter(|r| r.is_expert).collect();
    assert_eq!(cosmic_expert_recipes.len(), 432);
    for r in &cosmic_expert_recipes {
        assert!(db.cosmic_mission_for_recipe(r.id).is_some());
    }

    // 24 / 24 3-stage mastery missions have exact multipliers [100, 150, 200] and recovery specs.
    let mastery: Vec<_> = missions.iter().filter(|m| m.is_mastery_3stage).collect();
    assert_eq!(mastery.len(), 24);
    for m in &mastery {
        assert_eq!(m.archetype(), CosmicMissionArchetype::Mastery3Stage);
        assert_eq!(m.stages.len(), 3, "U{} must have 3 stages", m.mission_id);
        let mults: Vec<u16> = m.stages.iter().map(|s| s.score_multiplier_pct).collect();
        assert_eq!(mults, vec![100, 150, 200]);
        assert_eq!(m.stages[2].target_score, 0);
        assert_eq!(m.stages[2].recover_time_secs, 0);
        assert_eq!(m.stages[2].recover_charges, 0);
    }

    // Exact recovery checks for U1395 / U1396 / U1397
    let u1395 = db.cosmic_mission(1395).expect("U1395");
    assert_eq!(u1395.stages[0].target_score, 1000);
    assert_eq!(u1395.stages[0].recover_time_secs, 180);
    assert_eq!(u1395.stages[0].recover_charges, 2);
    assert_eq!(u1395.stages[1].target_score, 2500);
    assert_eq!(u1395.stages[1].recover_time_secs, 300);
    assert_eq!(u1395.stages[1].recover_charges, 2);

    let u1396 = db.cosmic_mission(1396).expect("U1396");
    assert_eq!(u1396.stages[0].target_score, 1000);
    assert_eq!(u1396.stages[0].recover_time_secs, 180);
    assert_eq!(u1396.stages[0].recover_charges, 2);
    assert_eq!(u1396.stages[1].target_score, 2500);
    assert_eq!(u1396.stages[1].recover_time_secs, 360);
    assert_eq!(u1396.stages[1].recover_charges, 6);

    let u1397 = db.cosmic_mission(1397).expect("U1397");
    assert_eq!(u1397.stages[0].target_score, 2000);
    assert_eq!(u1397.stages[0].recover_time_secs, 150);
    assert_eq!(u1397.stages[0].recover_charges, 1);
    assert_eq!(u1397.stages[1].target_score, 3500);
    assert_eq!(u1397.stages[1].recover_time_secs, 330);
    assert_eq!(u1397.stages[1].recover_charges, 3);

    // Dual-class FSH+DoH missions (U508..U511) resolve crafting supply_count=20 (not 999 bait).
    for mid in 508..=511u16 {
        let m = db.cosmic_mission(mid).expect("dual-class FSH+DoH mission");
        assert_eq!(m.archetype(), CosmicMissionArchetype::DualClass);
        assert_eq!(m.primary_job, 19);
        assert!((9..=16).contains(&m.secondary_job));
        assert_eq!(m.supply_count, 20);
    }

    // U583 anomaly check: Normal HQ (can_be_hq=true, is_collectable=false) must NOT get collectable refin.
    let u583 = db.cosmic_mission(583).expect("U583");
    assert_eq!(u583.recipes.len(), 1);
    assert!(u583.recipes[0].can_be_hq);
    assert!(!u583.recipes[0].is_collectable);
    assert_eq!(u583.recipes[0].refin_thresholds, None);
    assert_eq!(max_single_craft_score(&u583.recipes[0]), 800);

    // Exhaustive archetype distribution across all 1,240 missions
    let mut by_arch: BTreeMap<&'static str, usize> = BTreeMap::new();
    for m in missions {
        let label = match m.archetype() {
            CosmicMissionArchetype::ZeroRetryChain => "ZeroRetryChain",
            CosmicMissionArchetype::SpareRetryChain => "SpareRetryChain",
            CosmicMissionArchetype::DualBoxGold1000 => "DualBoxGold1000",
            CosmicMissionArchetype::FixedZeroSpareMulti => "FixedZeroSpareMulti",
            CosmicMissionArchetype::Mastery3Stage => "Mastery3Stage",
            CosmicMissionArchetype::SpareSingleOrMulti => "SpareSingleOrMulti",
            CosmicMissionArchetype::DualClass => "DualClass",
            CosmicMissionArchetype::Emergency => "Emergency",
            CosmicMissionArchetype::StandardSingle => "StandardSingle",
        };
        *by_arch.entry(label).or_default() += 1;
    }
    assert_eq!(by_arch.get("Emergency").copied(), Some(80));
    assert_eq!(by_arch.get("Mastery3Stage").copied(), Some(24));
    assert_eq!(by_arch.get("DualClass").copied(), Some(16));
    assert_eq!(by_arch.get("ZeroRetryChain").copied(), Some(48));
    assert_eq!(by_arch.get("SpareRetryChain").copied(), Some(232));
    assert_eq!(by_arch.get("DualBoxGold1000").copied(), Some(56));
    assert_eq!(by_arch.get("FixedZeroSpareMulti").copied(), Some(280));
    assert_eq!(by_arch.get("SpareSingleOrMulti").copied(), Some(504));
    assert_eq!(by_arch.values().sum::<usize>(), 1_240);
}

#[test]
fn embedded_icxr_v5_spot_checks_representative_missions() {
    let db = RecipeDatabase::embedded();

    // U24: single expert collectable [40, 55, 70], sup=2, deliv=1, S/G=700/1000
    let u24 = db.cosmic_mission(24).expect("U24");
    assert_eq!(u24.primary_job, 9);
    assert_eq!(u24.secondary_job, 0);
    assert_eq!(u24.todo_mode, 3);
    assert_eq!(u24.supply_count, 2);
    assert_eq!((u24.silver_score, u24.gold_score), (700, 1000));
    assert_eq!(u24.duty_action_id, 0);
    assert_eq!(u24.deliverables.len(), 1);
    assert_eq!(u24.deliverables[0].required_qty, 1);
    assert_eq!(u24.recipes.len(), 1);
    assert_eq!(u24.recipes[0].recipe_id, 36194);
    assert_eq!(u24.recipes[0].role, CosmicRecipeRole::Final);
    assert!(u24.recipes[0].is_collectable);
    assert_eq!(u24.recipes[0].refin_thresholds, Some([40, 55, 70]));
    assert_eq!(u24.archetype(), CosmicMissionArchetype::SpareSingleOrMulti);

    // U31: 2-recipe expert chain (reqQ intermediate -> HQ final), sup=2, MM x1, S/G=560/880
    let u31 = db.cosmic_mission(31).expect("U31");
    assert_eq!(u31.todo_mode, 3);
    assert_eq!(u31.time_limit_secs, 420);
    assert_eq!(u31.supply_count, 2);
    assert_eq!((u31.silver_score, u31.gold_score), (560, 880));
    assert_eq!(u31.duty_action_id, MATERIAL_MIRACLE_ACTION_ID);
    assert_eq!(u31.duty_action_charges, 1);
    assert_eq!(u31.recipes.len(), 2);
    assert_eq!(u31.recipes[0].recipe_id, 36205);
    assert_eq!(u31.recipes[0].role, CosmicRecipeRole::Intermediate);
    assert_eq!(u31.recipes[0].eval_category, 3);
    assert_eq!(u31.recipes[0].required_quality, 14900);
    assert_eq!(u31.recipes[1].recipe_id, 36206);
    assert_eq!(u31.recipes[1].role, CosmicRecipeRole::Final);
    assert_eq!(u31.recipes[1].eval_category, 4);
    assert!(u31.recipes[1].can_be_hq);
    assert_eq!(u31.recipes[1].material_quality_factor, 0);
    assert_eq!(u31.archetype(), CosmicMissionArchetype::SpareRetryChain);

    // U43: top-tier [60, 70, 90] refin preset spot check
    let u43 = db.cosmic_mission(43).expect("U43");
    assert_eq!(u43.recipes.len(), 2);
    assert_eq!(u43.recipes[1].refin_thresholds, Some([60, 70, 90]));
    assert_eq!(u43.archetype(), CosmicMissionArchetype::SpareRetryChain);

    // U586: zero-retry reqQ -> reqQ chain, sup=1, MM x1, S/G=1000/1080
    let u586 = db.cosmic_mission(586).expect("U586");
    assert_eq!(u586.supply_count, 1);
    assert_eq!(u586.time_limit_secs, 450);
    assert_eq!((u586.silver_score, u586.gold_score), (1000, 1080));
    assert_eq!(u586.duty_action_id, MATERIAL_MIRACLE_ACTION_ID);
    assert_eq!(u586.duty_action_charges, 1);
    assert_eq!(u586.recipes[0].role, CosmicRecipeRole::Intermediate);
    assert_eq!(u586.recipes[0].required_quality, 23000);
    assert_eq!(u586.recipes[1].role, CosmicRecipeRole::Final);
    assert_eq!(u586.recipes[1].required_quality, 32300);
    assert_eq!(u586.archetype(), CosmicMissionArchetype::ZeroRetryChain);

    // U1060 & U1390: DualBoxGold1000 (mode=4, sup=2, B/S/G=400/800/1000, SSH x1, refin [50,60,85])
    for &(mid, rid) in &[(1060u16, 37520u32), (1390u16, 37982u32)] {
        let m = db.cosmic_mission(mid).expect("U1060/U1390");
        assert_eq!(m.todo_mode, 4);
        assert_eq!(m.supply_count, 2);
        assert_eq!(
            (m.bronze_score, m.silver_score, m.gold_score),
            (400, 800, 1000)
        );
        assert_eq!(m.duty_action_id, STELLAR_STEADY_HAND_ACTION_ID);
        assert_eq!(m.duty_action_charges, 1);
        assert!(m.deliverables.is_empty());
        assert_eq!(m.recipes.len(), 1);
        assert_eq!(m.recipes[0].recipe_id, rid);
        assert_eq!(m.recipes[0].role, CosmicRecipeRole::Repeatable);
        assert_eq!(m.recipes[0].refin_thresholds, Some([50, 60, 85]));
        assert_eq!(m.archetype(), CosmicMissionArchetype::DualBoxGold1000);
    }

    // U1065 & U1066: SpareRetryChain (reqQ -> collectable [50,60,85], sup=2, SSH x1, S/G=980/1080)
    for &(mid, inter_rid, final_rid, lim) in &[
        (1065u16, 37526u32, 37527u32, 0u16),
        (1066u16, 37528u32, 37529u32, 600u16),
    ] {
        let m = db.cosmic_mission(mid).expect("U1065/U1066");
        assert_eq!(m.todo_mode, 3);
        assert_eq!(m.time_limit_secs, lim);
        assert_eq!(m.supply_count, 2);
        assert_eq!((m.silver_score, m.gold_score), (980, 1080));
        assert_eq!(m.duty_action_id, STELLAR_STEADY_HAND_ACTION_ID);
        assert_eq!(m.duty_action_charges, 1);
        assert_eq!(m.recipes.len(), 2);
        assert_eq!(m.recipes[0].recipe_id, inter_rid);
        assert_eq!(m.recipes[0].role, CosmicRecipeRole::Intermediate);
        assert_eq!(m.recipes[0].eval_category, 3);
        assert!(m.recipes[0].required_quality > 0);
        assert_eq!(m.recipes[1].recipe_id, final_rid);
        assert_eq!(m.recipes[1].role, CosmicRecipeRole::Final);
        assert_eq!(m.recipes[1].eval_category, 4);
        assert!(m.recipes[1].is_collectable);
        assert_eq!(m.recipes[1].refin_thresholds, Some([50, 60, 85]));
        assert_eq!(m.archetype(), CosmicMissionArchetype::SpareRetryChain);
    }

    // U1067: ZeroRetryChain (reqQ -> reqQ, sup=1, SSH x1, S/G=1000/1080, 480s)
    let u1067 = db.cosmic_mission(1067).expect("U1067");
    assert_eq!(u1067.supply_count, 1);
    assert_eq!(u1067.time_limit_secs, 480);
    assert_eq!((u1067.silver_score, u1067.gold_score), (1000, 1080));
    assert_eq!(u1067.duty_action_id, STELLAR_STEADY_HAND_ACTION_ID);
    assert_eq!(u1067.duty_action_charges, 1);
    assert_eq!(u1067.recipes[0].recipe_id, 37530);
    assert_eq!(u1067.recipes[0].required_quality, 23000);
    assert_eq!(u1067.recipes[1].recipe_id, 37531);
    assert_eq!(u1067.recipes[1].required_quality, 33500);
    assert_eq!(u1067.archetype(), CosmicMissionArchetype::ZeroRetryChain);

    // U1392: FixedZeroSpareMulti (deliv=2, sup=2, SSH x2, collectable [50,60,85], S/G=1800/2000)
    let u1392 = db.cosmic_mission(1392).expect("U1392");
    assert_eq!(u1392.todo_mode, 3);
    assert_eq!(u1392.supply_count, 2);
    assert_eq!(u1392.total_deliverable_qty(), 2);
    assert_eq!((u1392.silver_score, u1392.gold_score), (1800, 2000));
    assert_eq!(u1392.duty_action_id, STELLAR_STEADY_HAND_ACTION_ID);
    assert_eq!(u1392.duty_action_charges, 2);
    assert_eq!(u1392.recipes[0].recipe_id, 37984);
    assert_eq!(u1392.recipes[0].refin_thresholds, Some([50, 60, 85]));
    assert_eq!(
        u1392.archetype(),
        CosmicMissionArchetype::FixedZeroSpareMulti
    );

    // U1395 / U1396 / U1397: Mastery3Stage
    let u1395 = db.cosmic_mission(1395).expect("U1395");
    assert_eq!(u1395.time_limit_secs, 300);
    assert_eq!(u1395.supply_count, 999);
    assert_eq!(u1395.duty_action_id, MATERIAL_MIRACLE_ACTION_ID);
    assert_eq!(u1395.duty_action_charges, 2);
    assert_eq!(u1395.recipes[0].role, CosmicRecipeRole::Repeatable);
    assert_eq!(u1395.recipes[0].refin_thresholds, Some([50, 60, 85]));

    let u1396 = db.cosmic_mission(1396).expect("U1396");
    assert_eq!(u1396.time_limit_secs, 240);
    assert_eq!(u1396.supply_count, 999);
    assert_eq!(u1396.duty_action_id, STELLAR_STEADY_HAND_ACTION_ID);
    assert_eq!(u1396.duty_action_charges, 4);
    assert_eq!(u1396.recipes[0].recipe_id, 38199);

    let u1397 = db.cosmic_mission(1397).expect("U1397");
    assert_eq!(u1397.time_limit_secs, 420);
    assert_eq!(u1397.supply_count, 999);
    assert_eq!(u1397.duty_action_id, MATERIAL_MIRACLE_ACTION_ID);
    assert_eq!(u1397.duty_action_charges, 4);
    assert_eq!(u1397.recipes[0].recipe_id, 38200);

    // U1523 & U1527: FixedZeroSpareMulti WVR Normal HQ (deliv=2, sup=2, S/G=1000/1600)
    let u1523 = db.cosmic_mission(1523).expect("U1523");
    assert_eq!(u1523.primary_job, 14);
    assert_eq!(u1523.doh_job(), Some(DoHJob::Wvr));
    assert_eq!(u1523.supply_count, 2);
    assert_eq!(u1523.total_deliverable_qty(), 2);
    assert_eq!((u1523.silver_score, u1523.gold_score), (1000, 1600));
    assert_eq!(u1523.duty_action_id, 0);
    assert!(u1523.recipes[0].can_be_hq);
    assert!(!u1523.recipes[0].is_collectable);
    assert_eq!(
        u1523.archetype(),
        CosmicMissionArchetype::FixedZeroSpareMulti
    );

    let u1527 = db.cosmic_mission(1527).expect("U1527");
    assert_eq!(u1527.primary_job, 14);
    assert_eq!(u1527.time_limit_secs, 1200);
    assert_eq!(u1527.supply_count, 2);
    assert_eq!((u1527.silver_score, u1527.gold_score), (1000, 1600));
    assert_eq!(u1527.duty_action_id, MATERIAL_MIRACLE_ACTION_ID);
    assert_eq!(u1527.duty_action_charges, 2);
    assert!(u1527.recipes[0].can_be_hq);
    assert_eq!(
        u1527.archetype(),
        CosmicMissionArchetype::FixedZeroSpareMulti
    );
}

#[test]
fn cosmic_scoring_matches_live_samples_all_refin_presets_chains_hq_and_multipliers() {
    // 1. Live-verified collectable samples: 2287/2470 -> 840, 2185/2470 -> 760, total = 1600
    let refin_50_60_85 = [50, 60, 85];
    let s1 = score_collectable(2287, 2470, refin_50_60_85);
    let s2 = score_collectable(2185, 2470, refin_50_60_85);
    assert_eq!(s1, 840);
    assert_eq!(s2, 760);
    assert_eq!(s1 + s2, 1600);

    // 2. All 5 official CN 7.55 collectable refin presets & exact step sizes
    let presets: [([u16; 3], u32); 5] = [
        ([20, 40, 70], 10),
        ([30, 50, 70], 10),
        ([40, 55, 70], 10),
        ([50, 60, 85], 20),
        ([60, 70, 90], 30),
    ];
    for (refin, step) in presets {
        let [low, mid, high] = refin;
        assert_eq!(score_collectable_pct(0, refin), 0);
        assert_eq!(score_collectable_pct(u32::from(low) - 1, refin), 0);
        assert_eq!(score_collectable_pct(u32::from(low), refin), 100);
        assert_eq!(score_collectable_pct(u32::from(mid) - 1, refin), 100);
        assert_eq!(score_collectable_pct(u32::from(mid), refin), 300);
        assert_eq!(score_collectable_pct(u32::from(high) - 1, refin), 300);
        assert_eq!(score_collectable_pct(u32::from(high), refin), 700);
        for pct in u32::from(high)..=100 {
            let expected = 700 + (pct - u32::from(high)) * step;
            assert_eq!(
                score_collectable_pct(pct, refin),
                expected,
                "refin={refin:?} pct={pct}"
            );
        }
        assert_eq!(score_collectable_pct(100, refin), 1000);
    }

    // 3. Expert reqQ chains directly from embedded DB: U1065 (80 + 1000 = 1080), U31 (80 + 800 = 880)
    let db = RecipeDatabase::embedded();
    let u1065 = db.cosmic_mission(1065).expect("U1065");
    let u1065_inter = &u1065.recipes[0];
    let u1065_final = &u1065.recipes[1];
    assert_eq!(
        score_single_craft(u1065_inter, 21000, 20999, true, false),
        0,
        "below reqQ must score 0"
    );
    assert_eq!(
        score_single_craft(u1065_inter, 21000, 21000, false, false),
        0,
        "uncompleted craft must score 0"
    );
    let u1065_inter_pts = score_single_craft(u1065_inter, 21000, 21000, true, false);
    let u1065_final_pts = score_single_craft(u1065_final, 27900, 27900, true, false);
    assert_eq!(u1065_inter_pts, 80);
    assert_eq!(u1065_final_pts, 1000);
    assert_eq!(u1065_inter_pts + u1065_final_pts, u1065.gold_score);

    let u31 = db.cosmic_mission(31).expect("U31");
    let u31_inter_pts = score_single_craft(&u31.recipes[0], 14900, 14900, true, false);
    let u31_final_nq = score_single_craft(&u31.recipes[1], 24000, 0, true, false);
    let u31_final_hq = score_single_craft(&u31.recipes[1], 24000, 24000, true, true);
    assert_eq!(u31_inter_pts, 80);
    assert_eq!(u31_final_nq, 200);
    assert_eq!(u31_final_hq, 800);
    assert_eq!(u31_inter_pts + u31_final_hq, u31.gold_score);
    assert_eq!(2 * (u31_inter_pts + u31_final_nq), u31.silver_score);

    // U1067 reqQ -> reqQ chain (80 + 1000 = 1080)
    let u1067 = db.cosmic_mission(1067).expect("U1067");
    assert_eq!(
        score_required_quality(3, 23000, 23000, true)
            + score_required_quality(4, 33500, 33500, true),
        u1067.gold_score
    );

    // 4. Normal HQ intermediate (80/250) and final (200/800) + expected score
    assert_eq!(score_normal_hq(3, false), 80);
    assert_eq!(score_normal_hq(3, true), 250);
    assert_eq!(score_normal_hq(4, false), 200);
    assert_eq!(score_normal_hq(4, true), 800);
    let u1527_entry = &db.cosmic_mission(1527).unwrap().recipes[0];
    assert!((expected_single_craft_score(u1527_entry, 9200, 9200, true) - 800.0).abs() < 1e-6);
    assert!((expected_single_craft_score(u1527_entry, 9200, 0, true) - 206.0).abs() < 1e-6);

    // 5. 3-stage multipliers (100% / 150% / 200%)
    let u1396_entry = &db.cosmic_mission(1396).unwrap().recipes[0];
    assert_eq!(apply_stage_multiplier(1000, 100), 1000);
    assert_eq!(apply_stage_multiplier(1000, 150), 1500);
    assert_eq!(apply_stage_multiplier(1000, 200), 2000);
    assert_eq!(
        score_single_craft_with_multiplier(u1396_entry, 2470, 2287, true, false, 150),
        1260
    );
    assert_eq!(
        score_single_craft_with_multiplier(u1396_entry, 2470, 2185, true, false, 200),
        1520
    );
}

#[test]
fn cosmic_min_quality_for_target_score_exact_inverse_boundaries() {
    let db = RecipeDatabase::embedded();

    // 1. Collectable exact boundary invariant across all 5 refin presets and multiple max_quality values
    let presets = [
        [20, 40, 70],
        [30, 50, 70],
        [40, 55, 70],
        [50, 60, 85],
        [60, 70, 90],
    ];
    for refin in presets {
        let entry = CosmicMissionRecipeEntry {
            recipe_id: 1,
            role: CosmicRecipeRole::Repeatable,
            item_id: 1,
            amount_result: 1,
            can_be_hq: false,
            is_collectable: true,
            material_quality_factor: 0,
            required_quality: 0,
            eval_category: 4,
            refin_thresholds: Some(refin),
        };
        for max_q in [2470u32, 17300, 22100] {
            for mult in [100u16, 150, 200] {
                assert_eq!(
                    min_quality_for_target_score(max_q, &entry, mult, 0),
                    Some(0)
                );
                assert_eq!(
                    min_quality_for_target_score(
                        max_q,
                        &entry,
                        mult,
                        apply_stage_multiplier(1000, mult) + 1
                    ),
                    None
                );
                for target in [
                    1u32, 100, 101, 300, 301, 700, 760, 840, 900, 1000, 1260, 1500, 2000,
                ] {
                    let max_possible = apply_stage_multiplier(1000, mult);
                    let res = min_quality_for_target_score(max_q, &entry, mult, target);
                    if target > max_possible {
                        assert_eq!(res, None);
                    } else {
                        let q = res.expect("achievable target must return Some(q)");
                        assert!(q <= max_q);
                        let achieved =
                            score_single_craft_with_multiplier(&entry, max_q, q, true, false, mult);
                        assert!(
                            achieved >= target,
                            "refin={refin:?} max_q={max_q} mult={mult} target={target} q={q} achieved={achieved}"
                        );
                        if q > 0 {
                            let below = score_single_craft_with_multiplier(
                                &entry,
                                max_q,
                                q - 1,
                                true,
                                false,
                                mult,
                            );
                            assert!(
                                below < target,
                                "q={q} not minimal for refin={refin:?} max_q={max_q} mult={mult} target={target}: q-1 gave {below}"
                            );
                        }
                    }
                }
            }
        }
    }

    // Specific live-sample inverse checks on max_q = 2470, [50, 60, 85]:
    let u1396_entry = &db.cosmic_mission(1396).unwrap().recipes[0];
    assert_eq!(
        min_quality_for_target_score(2470, u1396_entry, 100, 840),
        Some(2273)
    );
    assert_eq!(
        min_quality_for_target_score(2470, u1396_entry, 100, 760),
        Some(2174)
    );
    assert_eq!(
        min_quality_for_target_score(2470, u1396_entry, 150, 1500),
        Some(2470)
    );

    // 2. Hard-gate reqQ intermediate & final
    let u1067 = db.cosmic_mission(1067).unwrap();
    let req_inter = &u1067.recipes[0];
    let req_final = &u1067.recipes[1];
    assert_eq!(
        min_quality_for_target_score(23000, req_inter, 100, 80),
        Some(23000)
    );
    assert_eq!(
        min_quality_for_target_score(23000, req_inter, 100, 81),
        None
    );
    assert_eq!(
        min_quality_for_target_score(33500, req_final, 100, 1000),
        Some(33500)
    );
    assert_eq!(
        min_quality_for_target_score(33500, req_final, 100, 1001),
        None
    );

    // 3. Normal HQ final & intermediate
    let u1527_entry = &db.cosmic_mission(1527).unwrap().recipes[0];
    assert_eq!(
        min_quality_for_target_score(9200, u1527_entry, 100, 200),
        Some(0)
    );
    assert_eq!(
        min_quality_for_target_score(9200, u1527_entry, 100, 201),
        Some(9200)
    );
    assert_eq!(
        min_quality_for_target_score(9200, u1527_entry, 100, 800),
        Some(9200)
    );
    assert_eq!(
        min_quality_for_target_score(9200, u1527_entry, 100, 801),
        None
    );

    let hq_inter = CosmicMissionRecipeEntry {
        recipe_id: 2,
        role: CosmicRecipeRole::Intermediate,
        item_id: 2,
        amount_result: 1,
        can_be_hq: true,
        is_collectable: false,
        material_quality_factor: 0,
        required_quality: 0,
        eval_category: 3,
        refin_thresholds: None,
    };
    assert_eq!(
        min_quality_for_target_score(5000, &hq_inter, 100, 80),
        Some(0)
    );
    assert_eq!(
        min_quality_for_target_score(5000, &hq_inter, 100, 81),
        Some(5000)
    );
    assert_eq!(
        min_quality_for_target_score(5000, &hq_inter, 100, 250),
        Some(5000)
    );
    assert_eq!(
        min_quality_for_target_score(5000, &hq_inter, 100, 251),
        None
    );
}

#[test]
fn icxr_v5_binary_encode_decode_roundtrip_preserves_all_cosmic_missions() {
    let db = RecipeDatabase::embedded();
    let gz = db.to_gzip_bytes().expect("encode ICXR v5");
    let decoded = RecipeDatabase::from_gzip_bytes(&gz).expect("decode ICXR v5");

    assert_eq!(decoded.game_version(), db.game_version());
    assert_eq!(decoded.recipes(), db.recipes());
    assert_eq!(decoded.rlvls(), db.rlvls());
    assert_eq!(decoded.items(), db.items());
    assert_eq!(decoded.good_175_tool_ids(), db.good_175_tool_ids());
    assert_eq!(decoded.doh_main_hand_tools(), db.doh_main_hand_tools());
    assert_eq!(decoded.cosmic_missions(), db.cosmic_missions());

    for m in decoded.cosmic_missions() {
        assert_eq!(decoded.cosmic_mission(m.mission_id), Some(m));
        assert_eq!(classify_mission_archetype(m), m.archetype());
        for entry in &m.recipes {
            assert_eq!(decoded.cosmic_mission_for_recipe(entry.recipe_id), Some(m));
        }
    }
}

#[test]
fn recipe_lookup_result_exposes_cosmic_mission_lookup() {
    let profile = CrafterProfile {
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
    };

    // 1. Cosmic recipe U1396 (CRP r38199: 6900 / 22100 / 45, expert collectable)
    let u1396_res = identify_recipe_detailed(
        (6900, 22100, 45),
        &profile,
        Some(DoHJob::Crp),
        Some(ValuePair::new(764, 764)),
        Some(CraftCondition::Sturdy),
        true,
        Some(true),
        &Default::default(),
    )
    .expect("U1396 must identify");
    assert_eq!(u1396_res.spec.recipe_id, Some(38199));
    assert_eq!(u1396_res.cosmic_mission_id, Some(1396));
    let u1396_meta = u1396_res.cosmic_mission().expect("U1396 CosmicMissionMeta");
    assert_eq!(u1396_meta.mission_id, 1396);
    assert_eq!(
        u1396_meta.archetype(),
        CosmicMissionArchetype::Mastery3Stage
    );
    assert_eq!(u1396_meta.duty_action_charges, 4);

    // 2. Non-Cosmic recipe (WVR waterway 38251: 11250 / 31520 / 60) -> cosmic_mission_id == None
    let waterway_res = identify_recipe_detailed(
        (11250, 31520, 60),
        &profile,
        Some(DoHJob::Wvr),
        Some(ValuePair::new(764, 764)),
        Some(CraftCondition::Sturdy),
        true,
        None,
        &Default::default(),
    )
    .expect("waterway must identify");
    assert_eq!(waterway_res.spec.recipe_id, Some(38251));
    assert_eq!(waterway_res.cosmic_mission_id, None);
    assert!(waterway_res.cosmic_mission().is_none());
}
