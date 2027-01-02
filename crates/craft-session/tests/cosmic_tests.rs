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

#[test]
fn cosmic_duty_single_craft_limit_model_and_binary_lit_as_1_projection() {
    use craft_session::{
        COSMIC_DUTY_LIMIT_DEFAULT, COSMIC_DUTY_LIMIT_MAX, CosmicDeliverable, CosmicDutyActionKind,
        CosmicDutyCraftState, CosmicMissionRecord,
    };

    let db = RecipeDatabase::embedded();

    // Keep structural single-craft classifier sanity checks on CosmicMissionRecord
    let u1392 = db.cosmic_mission(1392).expect("U1392");
    assert!(!u1392.is_strictly_single_craft());
    for mid in [31u16, 586, 1060, 1065, 1067, 1390, 1395, 1396, 1397] {
        let m = db.cosmic_mission(mid).expect("mission");
        assert!(!m.is_strictly_single_craft());
    }
    let strict_single = CosmicMissionRecord {
        mission_id: 9002,
        name_cn: "严格单炉测试".to_string(),
        primary_job: 9,
        todo_mode: 3,
        supply_count: 1,
        duty_action_id: STELLAR_STEADY_HAND_ACTION_ID,
        duty_action_charges: 2,
        deliverables: vec![CosmicDeliverable {
            item_id: 10,
            required_qty: 1,
        }],
        recipes: vec![CosmicMissionRecipeEntry {
            recipe_id: 200,
            role: CosmicRecipeRole::Final,
            item_id: 10,
            amount_result: 1,
            can_be_hq: false,
            is_collectable: true,
            material_quality_factor: 0,
            required_quality: 0,
            eval_category: 4,
            refin_thresholds: Some([50, 60, 85]),
        }],
        ..CosmicMissionRecord::default()
    };
    assert!(strict_single.is_strictly_single_craft());

    // Default state checks
    let def = CosmicDutyCraftState::default();
    assert_eq!(def.action_kind, None);
    assert_eq!(def.recipe_max_charges, 0);
    assert!(def.limit_enabled);
    assert_eq!(def.per_craft_limit, COSMIC_DUTY_LIMIT_DEFAULT);
    assert_eq!(def.used_this_craft, 0);
    assert!(!def.action_contents_exhausted);
    assert_eq!(def.effective_limit(), 0);
    assert_eq!(def.effective_remaining(), 0);
    assert!(!def.effective_usable());

    // StellarSteadyHand binary 0/1 projection across limit_enabled, per_craft_limit (0..=99), and dimming
    let mut spec = craft_sim::damaged_waterway_component_preset(&CrafterProfile::default());
    spec.stellar_steady_hand_charges = 3;
    spec.material_miracle_charges = 0;
    let base_st = craft_sim::ExpertState::initial(&spec);

    for (enabled, limit, expected_eff_limit, expected_lit) in [
        (true, 0u8, 0u8, 0u8),
        (true, 1, 1, 1),
        (true, 2, 2, 1),
        (true, 5, 3, 1),   // capped by physical recipe_max_charges (3)
        (true, 99, 3, 1),  // max UI stepper value still physically capped
        (true, 250, 3, 1), // clamped to 99 then capped by 3
        (false, 0, 3, 1),  // limit disabled ignores per_craft_limit=0, uses recipe_max_charges=3
        (false, 1, 3, 1),
    ] {
        let mut cs = CosmicDutyCraftState::for_spec(&spec, enabled, limit);
        assert_eq!(
            cs.action_kind,
            Some(CosmicDutyActionKind::StellarSteadyHand)
        );
        assert_eq!(cs.limit_enabled, enabled);
        assert_eq!(cs.per_craft_limit, limit.min(COSMIC_DUTY_LIMIT_MAX));
        assert_eq!(cs.effective_limit(), expected_eff_limit);
        assert_eq!(cs.effective_remaining(), expected_eff_limit);
        assert_eq!(cs.effective_usable(), expected_lit > 0);
        let solver_st = cs.apply_lit_as_1_to_solver_state(base_st);
        assert_eq!(solver_st.steady_hand_charges, expected_lit);
        assert_eq!(solver_st.material_miracle_charges, 0);

        // When _ActionContents dims -> effective_remaining & effective_usable become 0 / false
        assert!(cs.set_action_contents_exhausted(true));
        assert_eq!(cs.effective_remaining(), 0);
        assert!(!cs.effective_usable());
        assert_eq!(
            cs.apply_lit_as_1_to_solver_state(base_st)
                .steady_hand_charges,
            0
        );

        // Repeated dimming is a no-op
        assert!(!cs.set_action_contents_exhausted(true));

        // Bright recovery restores cleanly
        assert!(cs.set_action_contents_exhausted(false));
        assert_eq!(cs.effective_remaining(), expected_eff_limit);
        assert_eq!(
            cs.apply_lit_as_1_to_solver_state(base_st)
                .steady_hand_charges,
            expected_lit
        );
    }

    // MaterialMiracle binary 0/1 projection
    let mut mm_spec = craft_sim::damaged_waterway_component_preset(&CrafterProfile::default());
    mm_spec.stellar_steady_hand_charges = 0;
    mm_spec.material_miracle_charges = 4;
    let mm_st = craft_sim::ExpertState::initial(&mm_spec);
    let cs_mm = CosmicDutyCraftState::for_spec(&mm_spec, false, 1);
    assert_eq!(
        cs_mm.action_kind,
        Some(CosmicDutyActionKind::MaterialMiracle)
    );
    assert_eq!(cs_mm.effective_limit(), 4);
    assert_eq!(cs_mm.effective_remaining(), 4);
    let solver_mm = cs_mm.apply_lit_as_1_to_solver_state(mm_st);
    assert_eq!(solver_mm.material_miracle_charges, 1);
    assert_eq!(solver_mm.steady_hand_charges, 0);
}

#[test]
fn tracker_duty_uses_single_decrement_rollback_recovery_and_manual_use_at_zero_budget() {
    use craft_session::{CosmicDutyActionKind, CosmicDutyCraftState, ExpertStateTracker};
    use craft_sim::ExpertAction;
    use vision::{ObservedCraftingBuffs, SynthesisObservation};

    let prof = CrafterProfile {
        level: 100,
        craftsmanship: 5634,
        control: 5629,
        cp: 664,
        manipulation: true,
        ..CrafterProfile::default()
    };
    let mut spec = craft_sim::damaged_waterway_component_preset(&prof);
    spec.recipe_id = Some(37984);
    spec.max_progress = 6900;
    spec.max_quality = 22100;
    spec.max_durability = 45;
    spec.max_cp = 664;
    spec.stellar_steady_hand_charges = 2;
    spec.material_miracle_charges = 0;

    let mut tracker = ExpertStateTracker::new(spec.clone());
    let mut budget = CosmicDutyCraftState::for_spec(&spec, true, 1);
    assert_eq!(budget.effective_limit(), 1);
    assert_eq!(budget.effective_remaining(), 1);

    // Step 1 open
    let obs1 = SynthesisObservation {
        window_open: true,
        step: Some(1),
        durability: Some(ValuePair::new(45, 45)),
        progress: Some(ValuePair::new(0, 6900)),
        quality: Some(ValuePair::new(0, 22100)),
        cp: Some(ValuePair::new(664, 664)),
        condition: Some(CraftCondition::Normal),
        crafter_level: Some(100),
        observed_buffs: Some(ObservedCraftingBuffs::confirmed_empty()),
        confidence: 0.99,
    };
    assert!(tracker.ingest_confirmed_observation(&obs1));
    assert_eq!(
        tracker.duty_action_uses_this_craft(CosmicDutyActionKind::StellarSteadyHand),
        0
    );

    // Step 2: with TrainedPerfection already spent, delayed CP refresh causes speculative
    // zero-CP StellarSteadyHand inference (no buff yet)
    tracker.buffs_mut().trained_perfection_available = false;
    let obs2_delayed_cp = SynthesisObservation {
        step: Some(2),
        cp: Some(ValuePair::new(664, 664)),
        observed_buffs: None,
        ..obs1.clone()
    };
    assert!(tracker.ingest_confirmed_observation(&obs2_delayed_cp));
    assert_eq!(
        tracker.last_transition_action().map(|(a, _)| a),
        Some(ExpertAction::StellarSteadyHand)
    );
    assert_eq!(
        tracker.duty_action_uses_this_craft(CosmicDutyActionKind::StellarSteadyHand),
        1
    );
    assert!(budget.sync_uses_this_craft(1));
    assert_eq!(budget.used_this_craft, 1);
    assert_eq!(budget.effective_remaining(), 0);

    // Same Step 2: CP drops by 18 -> speculative rollback to Veneration! Uses & remaining MUST restore cleanly!
    let obs2_cp_arrived = SynthesisObservation {
        step: Some(2),
        cp: Some(ValuePair::new(646, 664)),
        observed_buffs: Some(ObservedCraftingBuffs {
            veneration: 4,
            confidence: 0.99,
            ..Default::default()
        }),
        ..obs1.clone()
    };
    assert!(tracker.ingest_confirmed_observation(&obs2_cp_arrived));
    assert_eq!(
        tracker.duty_action_uses_this_craft(CosmicDutyActionKind::StellarSteadyHand),
        0,
        "speculative zero-CP rollback must restore steady_hand_uses_this_craft to 0"
    );
    assert!(budget.sync_uses_this_craft(0));
    assert_eq!(budget.used_this_craft, 0);
    assert_eq!(
        budget.effective_remaining(),
        1,
        "speculative zero-CP rollback must restore effective_remaining to 1"
    );

    // Step 3: genuine StellarSteadyHand cast (buff panel confirms 3 turns) -> increments used ONCE
    let obs3_ssh = SynthesisObservation {
        step: Some(3),
        cp: Some(ValuePair::new(646, 664)),
        observed_buffs: Some(ObservedCraftingBuffs {
            veneration: 3,
            cosmic_steady_hand: 3,
            confidence: 0.99,
            ..Default::default()
        }),
        ..obs1.clone()
    };
    assert!(tracker.ingest_confirmed_observation(&obs3_ssh));
    assert_eq!(
        tracker.last_transition_action().map(|(a, _)| a),
        Some(ExpertAction::StellarSteadyHand)
    );
    assert_eq!(
        tracker.duty_action_uses_this_craft(CosmicDutyActionKind::StellarSteadyHand),
        1
    );
    assert!(budget.sync_uses_this_craft(1));
    assert_eq!(budget.used_this_craft, 1);
    assert_eq!(budget.effective_remaining(), 0);
    assert!(!budget.effective_usable());

    // Repeated frame on Step 3 MUST NOT double-count
    let _ = tracker.ingest_confirmed_observation(&obs3_ssh);
    assert_eq!(
        tracker.duty_action_uses_this_craft(CosmicDutyActionKind::StellarSteadyHand),
        1
    );
    assert!(!budget.sync_uses_this_craft(1));
    assert_eq!(budget.effective_remaining(), 0);

    // Step 4: Even though limit=1 is exhausted (solver gets 0), player manually casts a 2nd
    // StellarSteadyHand in-game -> tracker MUST still legally recognize & infer it with zero breakage!
    assert_eq!(
        budget
            .apply_lit_as_1_to_solver_state(*tracker.state())
            .steady_hand_charges,
        0
    );
    assert_eq!(
        tracker.state().steady_hand_charges,
        1,
        "tracker must retain remaining in-game legal charges even when per-craft limit is reached"
    );
    let obs4_manual_ssh = SynthesisObservation {
        step: Some(4),
        cp: Some(ValuePair::new(646, 664)),
        observed_buffs: Some(ObservedCraftingBuffs {
            veneration: 2,
            cosmic_steady_hand: 3,
            confidence: 0.99,
            ..Default::default()
        }),
        ..obs1.clone()
    };
    assert!(tracker.ingest_confirmed_observation(&obs4_manual_ssh));
    assert_eq!(
        tracker.last_transition_action().map(|(a, _)| a),
        Some(ExpertAction::StellarSteadyHand),
        "manual in-game StellarSteadyHand while remaining == 0 must still infer cleanly"
    );
    assert!(tracker.efficiency_alert().is_none());
    assert_eq!(
        tracker.duty_action_uses_this_craft(CosmicDutyActionKind::StellarSteadyHand),
        2
    );
    assert!(budget.sync_uses_this_craft(2));
    assert_eq!(budget.used_this_craft, 2);
    assert_eq!(budget.effective_remaining(), 0);
}

#[test]
fn cosmic_duty_mid_craft_stepper_and_unlimited_enforce_physical_charge_ceiling() {
    use craft_session::{CosmicDutyActionKind, CosmicDutyCraftState};

    let mut spec = craft_sim::damaged_waterway_component_preset(&CrafterProfile::default());
    spec.stellar_steady_hand_charges = 2;
    spec.material_miracle_charges = 0;
    let base_st = craft_sim::ExpertState::initial(&spec);

    // 1. limit_enabled = true, default limit = 1 -> spend 1 -> unusable -> mid-craft `+` to 2 -> immediately usable!
    let mut cs = CosmicDutyCraftState::for_spec(&spec, true, 1);
    assert_eq!(
        cs.action_kind,
        Some(CosmicDutyActionKind::StellarSteadyHand)
    );
    assert_eq!(cs.effective_limit(), 1);
    assert_eq!(cs.effective_remaining(), 1);
    assert!(cs.effective_usable());

    assert!(cs.sync_uses_this_craft(1));
    assert_eq!(cs.effective_remaining(), 0);
    assert!(!cs.effective_usable());
    assert_eq!(
        cs.apply_lit_as_1_to_solver_state(base_st)
            .steady_hand_charges,
        0
    );

    // Mid-craft bump limit 1 -> 2 immediately unlocks the 2nd physical charge
    assert!(cs.sync_limit_config(true, 2));
    assert_eq!(cs.effective_limit(), 2);
    assert_eq!(cs.effective_remaining(), 1);
    assert!(cs.effective_usable());
    assert_eq!(
        cs.apply_lit_as_1_to_solver_state(base_st)
            .steady_hand_charges,
        1
    );

    // Mid-craft bump limit above recipe_max_charges (e.g. 5 or 99): still physically capped at 2!
    assert!(cs.sync_limit_config(true, 5));
    assert_eq!(cs.per_craft_limit, 5);
    assert_eq!(cs.effective_limit(), 2);
    assert_eq!(cs.effective_remaining(), 1);

    // Spending the 2nd charge hits physical ceiling even with per_craft_limit = 5 (no phantom charge!)
    assert!(cs.sync_uses_this_craft(2));
    assert_eq!(cs.effective_remaining(), 0);
    assert!(!cs.effective_usable());
    let mut exhausted_tracker_st = base_st;
    exhausted_tracker_st.steady_hand_charges = 0;
    assert_eq!(
        cs.apply_lit_as_1_to_solver_state(exhausted_tracker_st)
            .steady_hand_charges,
        0,
        "per_craft_limit > recipe_max_charges must never emit phantom 1 once physical charges are spent"
    );

    // 2. limit_enabled = false (unchecked) ignores per_craft_limit (even 0),
    //    but STILL obeys both `used < recipe_max_charges` and `action_contents_exhausted`!
    let mut cs_off = CosmicDutyCraftState::for_spec(&spec, false, 0);
    assert_eq!(cs_off.effective_limit(), 2);
    assert_eq!(cs_off.effective_remaining(), 2);
    assert!(cs_off.effective_usable());

    assert!(cs_off.sync_uses_this_craft(1));
    assert_eq!(cs_off.effective_remaining(), 1);
    assert!(cs_off.effective_usable());

    // _ActionContents dimming overrides even when limit_enabled = false
    assert!(cs_off.set_action_contents_exhausted(true));
    assert_eq!(cs_off.effective_remaining(), 0);
    assert!(!cs_off.effective_usable());
    assert!(cs_off.set_action_contents_exhausted(false));
    assert_eq!(cs_off.effective_remaining(), 1);
    assert!(cs_off.effective_usable());

    // Spending 2nd charge with _ActionContents occluded (exhausted == false) still stops at physical ceiling
    assert!(cs_off.sync_uses_this_craft(2));
    assert!(!cs_off.action_contents_exhausted);
    assert_eq!(cs_off.effective_remaining(), 0);
    assert!(!cs_off.effective_usable());
    assert_eq!(
        cs_off
            .apply_lit_as_1_to_solver_state(exhausted_tracker_st)
            .steady_hand_charges,
        0
    );
}

#[test]
fn cosmic_utility_profile_uses_real_refin_thresholds_hq_and_req_q_exhaustively() {
    use craft_session::{RecipeDisambiguationHints, identify_recipe_detailed, recipe_spec_from_id};
    use craft_sim::{UtilityWeights, infer_cosmic_utility_profile};

    let db = RecipeDatabase::embedded();
    let profile = CrafterProfile {
        level: 100,
        craftsmanship: 5634,
        control: 5629,
        cp: 664,
        manipulation: true,
        ..CrafterProfile::default()
    };

    // 1. Representative Cosmic collectables covering all 5 CN 7.55 refin_thresholds presets:
    //    [20, 40, 70], [30, 50, 70], [40, 55, 70] (U24), [50, 60, 85] (U1060/U1392/U1395), [60, 70, 90] (U43)
    let expected_weights = UtilityWeights::multi_tier(0.30, 0.40, 0.30);
    for refin in [
        [20u16, 40, 70],
        [30, 50, 70],
        [40, 55, 70],
        [50, 60, 85],
        [60, 70, 90],
    ] {
        let mission_entry = db
            .cosmic_missions()
            .iter()
            .flat_map(|m| m.recipes.iter())
            .find(|e| e.is_collectable && e.refin_thresholds == Some(refin))
            .unwrap_or_else(|| panic!("embedded DB must contain refin {refin:?}"));
        let spec =
            recipe_spec_from_id(mission_entry.recipe_id, &profile).expect("collectable spec");
        let q3 = spec.max_quality;
        let q1 = ((u64::from(refin[1]) * u64::from(q3)).div_ceil(100) as u32).clamp(1, q3);
        let q2 = ((u64::from(refin[2]) * u64::from(q3)).div_ceil(100) as u32).clamp(q1, q3);
        assert!(spec.is_collectable);
        assert_eq!(
            spec.quality_tiers,
            [q1, q2, q3],
            "refin={refin:?} r{} must map to [mid%, high%, 100%]",
            mission_entry.recipe_id
        );
        assert_eq!(spec.utility_weights, expected_weights);
        assert!(
            score_collectable(q1, q3, refin) >= 300,
            "q1 must cross 300-pt mid threshold"
        );
        assert!(
            score_collectable(q2, q3, refin) >= 700,
            "q2 must cross 700-pt high threshold"
        );
        assert_eq!(score_collectable(q3, q3, refin), 1000);
    }

    // Spot check specific missions named in spec: U24 ([40,55,70]), U43 ([60,70,90]), U1392 ([50,60,85])
    for &(mid, expected_refin) in &[
        (24u16, [40u16, 55, 70]),
        (43, [60, 70, 90]),
        (1392, [50, 60, 85]),
    ] {
        let m = db.cosmic_mission(mid).expect("mission");
        let entry = m
            .recipes
            .iter()
            .find(|e| e.refin_thresholds == Some(expected_refin))
            .expect("collectable entry");
        let spec = recipe_spec_from_id(entry.recipe_id, &profile).expect("spec");
        let q3 = spec.max_quality;
        let q1 = ((u64::from(expected_refin[1]) * u64::from(q3)).div_ceil(100) as u32).clamp(1, q3);
        let q2 =
            ((u64::from(expected_refin[2]) * u64::from(q3)).div_ceil(100) as u32).clamp(q1, q3);
        assert_eq!(spec.quality_tiers, [q1, q2, q3]);
        assert_eq!(spec.utility_weights, expected_weights);
    }

    // Live lookup path (`build_matched_spec` via `identify_recipe_detailed`) for U1392 (r37984)
    let r37984_spec = recipe_spec_from_id(37984, &profile).expect("r37984");
    let u1392_job = db.cosmic_mission(1392).unwrap().doh_job().unwrap();
    let live_u1392 = identify_recipe_detailed(
        (
            r37984_spec.max_progress,
            r37984_spec.max_quality,
            r37984_spec.max_durability,
        ),
        &profile,
        Some(u1392_job),
        Some(ValuePair::new(664, 664)),
        Some(CraftCondition::Normal),
        false,
        Some(true),
        &RecipeDisambiguationHints {
            matched_recipe_name: Some(&r37984_spec.name_cn),
            duty_action: None,
        },
    )
    .expect("live lookup U1392");
    assert_eq!(live_u1392.spec.recipe_id, Some(37984));
    assert_eq!(live_u1392.spec.quality_tiers, r37984_spec.quality_tiers);
    assert_eq!(live_u1392.spec.utility_weights, expected_weights);

    // 2. Non-collectable Cosmic Normal HQ recipes (U583, U1523, U1527, 38124, and Expert Normal HQ U31 final 36206):
    //    must use standard HQ probability utility instead of 3-tier collectable!
    let hq_rids = [
        db.cosmic_mission(583).unwrap().recipes[0].recipe_id,
        db.cosmic_mission(1523).unwrap().recipes[0].recipe_id,
        db.cosmic_mission(1527).unwrap().recipes[0].recipe_id,
        db.cosmic_mission(31).unwrap().recipes[1].recipe_id, // 36206 (Expert Normal HQ!)
        38124,
    ];
    for rid in hq_rids {
        let spec = recipe_spec_from_id(rid, &profile).expect("cosmic HQ spec");
        assert!(
            !spec.is_collectable,
            "cosmic HQ recipe {rid} must not be collectable"
        );
        assert_eq!(spec.target_quality, None);
        assert_eq!(
            spec.quality_tiers,
            [spec.max_quality, spec.max_quality, spec.max_quality],
            "cosmic HQ recipe {rid} must have [max_q; 3]"
        );
        assert_eq!(
            spec.utility_weights,
            UtilityWeights::hq_with_full_bonus(0.25),
            "cosmic HQ recipe {rid} must use standard HQ utility"
        );
    }

    // 3. Hard-quality-gate Cosmic recipes (`required_quality > 0`): U31 inter (36205), U586, U1067 (37530, 37531)
    for rid in [36205u32, 37530, 37531] {
        let rec = db.recipe(rid).expect("reqQ recipe");
        assert!(rec.required_quality > 0);
        let spec = recipe_spec_from_id(rid, &profile).expect("reqQ spec");
        assert!(!spec.is_collectable);
        assert_eq!(spec.target_quality, Some(rec.required_quality));
        assert_eq!(
            spec.quality_tiers,
            [
                rec.required_quality,
                rec.required_quality,
                rec.required_quality
            ]
        );
        assert_eq!(spec.utility_weights, UtilityWeights::hard_threshold());
    }

    // 4. Exhaustive check across ALL 1,584 Cosmic recipes in embedded DB
    for m in db.cosmic_missions() {
        for entry in &m.recipes {
            let spec = recipe_spec_from_id(entry.recipe_id, &profile)
                .unwrap_or_else(|| panic!("r{} must build spec", entry.recipe_id));
            let (exp_tiers, exp_weights) = infer_cosmic_utility_profile(
                spec.max_quality,
                (entry.required_quality > 0).then_some(entry.required_quality),
                spec.is_expert,
                entry.is_collectable,
                entry.can_be_hq,
                entry.refin_thresholds,
            );
            assert_eq!(
                spec.quality_tiers, exp_tiers,
                "U{} r{} tiers mismatch",
                m.mission_id, entry.recipe_id
            );
            assert_eq!(
                spec.utility_weights, exp_weights,
                "U{} r{} weights mismatch",
                m.mission_id, entry.recipe_id
            );
        }
    }
}

#[test]
fn cosmic_duty_xy_diff_primary_monotonic_pool_remaining_and_fallback_scenarios() {
    use craft_session::CosmicDutyCraftState;

    let mut spec4 = craft_sim::damaged_waterway_component_preset(&CrafterProfile::default());
    spec4.stellar_steady_hand_charges = 4;
    spec4.material_miracle_charges = 0;

    // 1. Primary x/y diff: start_x = 4 -> 3 -> 2 => used = 0 -> 1 -> 2, strict monotonic non-increasing
    let mut cs = CosmicDutyCraftState::for_spec(&spec4, true, 2);
    assert!(cs.sync_observed_pool_charges(4));
    assert_eq!(cs.start_charges_observed, Some(4));
    assert_eq!(cs.observed_pool_remaining, Some(4));
    assert_eq!(cs.used_this_craft, 0);
    assert_eq!(cs.pool_remaining(), 4);
    assert_eq!(cs.budget_remaining(), 2);
    assert_eq!(cs.effective_remaining(), 2);
    assert!(cs.effective_usable());

    // Tracker increment while x/y is still anchored at 4/4 (e.g. missed 3/4 OCR read)
    // enforces lower bound `used = max(start - cur, tracker_used)` and clamps pool_remaining;
    // rolling back a false-positive 0-CP tracker increment restores 0 uses cleanly!
    assert!(cs.sync_uses_this_craft(1));
    assert_eq!(cs.tracker_used_this_craft, 1);
    assert_eq!(cs.used_this_craft, 1);
    assert_eq!(cs.pool_remaining(), 3);
    assert_eq!(cs.effective_remaining(), 1);
    assert!(cs.sync_uses_this_craft(0));
    assert_eq!(cs.tracker_used_this_craft, 0);
    assert_eq!(cs.used_this_craft, 0);
    assert_eq!(cs.pool_remaining(), 4);
    assert_eq!(cs.effective_remaining(), 2);

    // Real cast: x/y drops 4 -> 3 => used = 1, budget = 1, pool = 3, effective = 1
    assert!(cs.sync_observed_pool_charges(3));
    assert_eq!(cs.used_this_craft, 1);
    assert_eq!(cs.pool_remaining(), 3);
    assert_eq!(cs.budget_remaining(), 1);
    assert_eq!(cs.effective_remaining(), 1);

    // Upward OCR glitch (3 -> 4) MUST be ignored (no downward regression on used_this_craft)
    assert!(!cs.sync_observed_pool_charges(4));
    assert_eq!(cs.observed_pool_remaining, Some(3));
    assert_eq!(cs.used_this_craft, 1);

    // Second cast: 3 -> 2 => used = 2, budget = 0, pool = 2, effective = 0
    assert!(cs.sync_observed_pool_charges(2));
    assert_eq!(cs.used_this_craft, 2);
    assert_eq!(cs.pool_remaining(), 2);
    assert_eq!(cs.budget_remaining(), 0);
    assert_eq!(cs.effective_remaining(), 0);
    assert!(!cs.effective_usable());

    // Upward glitch (2 -> 3) ignored; raising limit 2 -> 3 immediately unlocks effective = 1 (min(1, 2))
    assert!(!cs.sync_observed_pool_charges(3));
    assert!(cs.sync_limit_config(true, 3));
    assert_eq!(cs.budget_remaining(), 1);
    assert_eq!(cs.pool_remaining(), 2);
    assert_eq!(cs.effective_remaining(), 1);
    assert!(cs.effective_usable());

    // 2. Core pain-point scenario: 2nd craft starts with limit=1, pool=0/4 (both OCR 0/4 and Disabled dimming)
    let mut cs_zero_ocr = CosmicDutyCraftState::for_spec(&spec4, true, 1);
    assert!(cs_zero_ocr.sync_observed_pool_charges(0));
    assert_eq!(cs_zero_ocr.start_charges_observed, Some(0));
    assert_eq!(cs_zero_ocr.observed_pool_remaining, Some(0));
    assert_eq!(cs_zero_ocr.used_this_craft, 0);
    assert!(cs_zero_ocr.action_contents_exhausted);
    assert_eq!(cs_zero_ocr.budget_remaining(), 1);
    assert_eq!(cs_zero_ocr.pool_remaining(), 0);
    assert_eq!(cs_zero_ocr.effective_remaining(), 0);
    assert!(!cs_zero_ocr.effective_usable());
    // Confirmed 0/4 OCR must NOT drift back up on a spurious Bright signal or upward OCR glitch
    assert!(!cs_zero_ocr.set_action_contents_exhausted(false));
    assert!(!cs_zero_ocr.sync_observed_pool_charges(1));
    assert!(cs_zero_ocr.action_contents_exhausted);
    assert_eq!(cs_zero_ocr.effective_remaining(), 0);

    let mut cs_zero_dim = CosmicDutyCraftState::for_spec(&spec4, true, 1);
    assert!(cs_zero_dim.set_action_contents_exhausted(true));
    assert_eq!(cs_zero_dim.start_charges_observed, Some(0));
    assert_eq!(cs_zero_dim.observed_pool_remaining, Some(0));
    assert_eq!(cs_zero_dim.used_this_craft, 0);
    assert_eq!(cs_zero_dim.pool_remaining(), 0);
    assert_eq!(cs_zero_dim.effective_remaining(), 0);
    assert!(!cs_zero_dim.effective_usable());
    // Unanchored false dimming CAN recover cleanly if icon returns Bright & reads 2/4
    assert!(cs_zero_dim.set_action_contents_exhausted(false));
    assert_eq!(cs_zero_dim.start_charges_observed, None);
    assert_eq!(cs_zero_dim.observed_pool_remaining, None);
    assert!(cs_zero_dim.sync_observed_pool_charges(2));
    assert_eq!(cs_zero_dim.start_charges_observed, Some(2));
    assert_eq!(cs_zero_dim.observed_pool_remaining, Some(2));
    assert_eq!(cs_zero_dim.used_this_craft, 0);
    assert_eq!(cs_zero_dim.effective_remaining(), 1);

    // 3. Budget > pool: limit = 2, used = 0, cur_x = 1 => effective_remaining = min(2, 1) = 1
    let mut spec2 = spec4.clone();
    spec2.stellar_steady_hand_charges = 2;
    let mut cs_pool_cap = CosmicDutyCraftState::for_spec(&spec2, true, 2);
    assert!(cs_pool_cap.sync_observed_pool_charges(1));
    assert_eq!(cs_pool_cap.used_this_craft, 0);
    assert_eq!(cs_pool_cap.budget_remaining(), 2);
    assert_eq!(cs_pool_cap.pool_remaining(), 1);
    assert_eq!(cs_pool_cap.effective_remaining(), 1);

    // 4. Limit disabled: limit_enabled = false, start_x = 4, cur_x = 3 => used = 1, effective_remaining = 3
    let mut cs_unlim = CosmicDutyCraftState::for_spec(&spec4, false, 1);
    assert!(cs_unlim.sync_observed_pool_charges(4));
    assert!(cs_unlim.sync_observed_pool_charges(3));
    assert_eq!(cs_unlim.used_this_craft, 1);
    assert_eq!(cs_unlim.pool_remaining(), 3);
    assert_eq!(cs_unlim.budget_remaining(), 3);
    assert_eq!(cs_unlim.effective_remaining(), 3);
    assert!(cs_unlim.effective_usable());

    // 5. Occlusion fallback + late anchoring never regresses `used_this_craft`
    let mut cs_occ = CosmicDutyCraftState::for_spec(&spec2, true, 2);
    assert!(cs_occ.sync_uses_this_craft(1));
    assert_eq!(cs_occ.start_charges_observed, None);
    assert_eq!(cs_occ.observed_pool_remaining, None);
    assert_eq!(cs_occ.used_this_craft, 1);
    assert_eq!(cs_occ.pool_remaining(), 1);
    assert_eq!(cs_occ.effective_remaining(), 1);

    // Occlusion clears and first x/y reads 1/2 -> anchors start = min(1+1, 2) = 2, cur = 1, used stays 1!
    assert!(cs_occ.sync_observed_pool_charges(1));
    assert_eq!(cs_occ.start_charges_observed, Some(2));
    assert_eq!(cs_occ.observed_pool_remaining, Some(1));
    assert_eq!(cs_occ.used_this_craft, 1);
    assert_eq!(cs_occ.effective_remaining(), 1);

    // Subsequent cast drops 1/2 -> 0/2 => used = 2, exhausted = true, effective = 0
    assert!(cs_occ.sync_observed_pool_charges(0));
    assert_eq!(cs_occ.used_this_craft, 2);
    assert!(cs_occ.action_contents_exhausted);
    assert_eq!(cs_occ.effective_remaining(), 0);
}

#[test]
fn cosmic_duty_pool_display_reports_observed_unknown_exhausted_and_denominator_priority() {
    use craft_session::CosmicDutyCraftState;

    // 1. Non-cosmic craft => (None, 0)
    assert_eq!(CosmicDutyCraftState::default().pool_display(), (None, 0));

    let mut spec2 = craft_sim::damaged_waterway_component_preset(&CrafterProfile::default());
    spec2.stellar_steady_hand_charges = 2;
    spec2.material_miracle_charges = 0;

    // 2. Occluded / unread `_ActionContents`: MUST return `(None, 2)`, never fabricate a number
    //    even after tracker-based fallback usage increments.
    let mut cs = CosmicDutyCraftState::for_spec(&spec2, true, 1);
    assert_eq!(cs.pool_display(), (None, 2));
    assert!(cs.sync_uses_this_craft(1));
    assert_eq!(cs.pool_display(), (None, 2));

    // 3. Observed `_ActionContents` `2/2` and `1/2` => `Some(rem)` with recipe / observed denominator
    let mut cs_obs = CosmicDutyCraftState::for_spec(&spec2, true, 1);
    assert!(cs_obs.sync_observed_pool_fraction(2, 2));
    assert_eq!(cs_obs.pool_display(), (Some(2), 2));
    assert!(cs_obs.sync_observed_pool_fraction(1, 2));
    assert_eq!(cs_obs.pool_display(), (Some(1), 2));

    // 4. Exhausted via OCR `0/2` => `(Some(0), 2)`
    assert!(cs_obs.sync_observed_pool_fraction(0, 2));
    assert_eq!(cs_obs.pool_display(), (Some(0), 2));

    // 5. Exhausted via dimming fallback (`Disabled`) => `(Some(0), 2)`, recovering unanchored -> `(None, 2)`
    let mut cs_dim = CosmicDutyCraftState::for_spec(&spec2, true, 1);
    assert!(cs_dim.set_action_contents_exhausted(true));
    assert_eq!(cs_dim.pool_display(), (Some(0), 2));
    assert!(cs_dim.set_action_contents_exhausted(false));
    assert_eq!(cs_dim.pool_display(), (None, 2));

    // 6. Observed denominator takes priority over `recipe_max_charges` when present
    let mut cs_denom = CosmicDutyCraftState::for_spec(&spec2, true, 1);
    assert!(cs_denom.sync_observed_pool_fraction(1, 3));
    assert_eq!(cs_denom.pool_display(), (Some(1), 3));
    // Solver gating still respects `recipe_max_charges` & `per_craft_limit`
    assert_eq!(cs_denom.effective_remaining(), 1);

    // 7. Anchored at `2/2` with `limit = 1`, then `1/2` OCR misses while tracker confirms 1 use:
    //    `used_this_craft == 1`, `effective_usable() == false`, and `pool_remaining()`/`pool_display()`
    //    clamp stale `2/2` down to `1/2`; a next-frame tracker 0-CP false-positive rollback restores
    //    `used_this_craft == 0`, `effective_usable() == true`, and `(Some(2), 2)` losslessly.
    let mut cs_stale = CosmicDutyCraftState::for_spec(&spec2, true, 1);
    assert!(cs_stale.sync_observed_pool_fraction(2, 2));
    assert_eq!(cs_stale.used_this_craft, 0);
    assert_eq!(cs_stale.pool_remaining(), 2);
    assert_eq!(cs_stale.pool_display(), (Some(2), 2));
    assert!(cs_stale.effective_usable());

    assert!(cs_stale.sync_uses_this_craft(1));
    assert_eq!(cs_stale.used_this_craft, 1);
    assert_eq!(cs_stale.budget_remaining(), 0);
    assert_eq!(cs_stale.pool_remaining(), 1);
    assert_eq!(cs_stale.pool_display(), (Some(1), 2));
    assert_eq!(cs_stale.effective_remaining(), 0);
    assert!(!cs_stale.effective_usable());

    // 0-CP false-positive rollback on next frame restores state cleanly
    assert!(cs_stale.sync_uses_this_craft(0));
    assert_eq!(cs_stale.used_this_craft, 0);
    assert_eq!(cs_stale.budget_remaining(), 1);
    assert_eq!(cs_stale.pool_remaining(), 2);
    assert_eq!(cs_stale.pool_display(), (Some(2), 2));
    assert_eq!(cs_stale.effective_remaining(), 1);
    assert!(cs_stale.effective_usable());
}
