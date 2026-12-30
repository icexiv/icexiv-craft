#![forbid(unsafe_code)]

//! Independent frozen 530-episode unseen OOD validation suite (`val_ood_v1`).
//!
//! Strictly disjoint from both the benchmark holdout (`BENCH56_HOLDOUT_*`, covering 45 single-craft,
//! 14 cosmic exploration mission recipes, and legacy 56/57th) AND `curriculum_v1` (both Wing A EXD
//! and Wing B Synthetic) via canonical `(rlvl, P, Q, D)` 4-tuple hashing
//! ([`is_val_ood_v1_reserved_key`]).
//!
//! ## 11 Buckets (`530` episodes total)
//! 1. `Lv50To64NoManip` (`60`): Lv50–64 without Manipulation boundary
//! 2. `Lv65To89Historical` (`60`): Lv65–89 historical normal + expert
//! 3. `Lv90Expert` (`40`): Independent Lv90 Endwalker expert (hard-threshold `reqQ > 0` + collectable)
//! 4. `UndergearedFourBallSpecial` (`60`): Under-geared 4-ball + Rapid / FinalAppraisal boundary
//! 5. `B4RobustPlusSturdy` (`30`): Diverse experts with 11-state `Robust+Sturdy` (`1459 / 1523`)
//! 6. `B4RobustOnlyPS0` (`30`): Diverse experts with 11-state pure `Robust` (`p_S = 0`, `1363 / 1491`)
//! 7. `B4NoRobust` (`30`): Diverse non-Robust experts (`p_R = 0`)
//! 8. `FragileDurability` (`60`): Fragile durability `D ∈ {20, 25, 30, 35, 40, 45}`
//! 9. `CosmicDualDutyActions` (`60`): Cosmic dual duty actions SSH (`1..=4`) & MM (`1..=4`)
//! 10. `MultiTierVsTopTierElasticity` (`60`): 30 paired same-seed contrasts (MultiTier vs TopTier + `u` elasticity)
//! 11. `Ext80Lv110` (`40`): 8.0 numeric extrapolation (`Lv110`, `CP 900–1150`, `D90–D100`)

use std::collections::HashSet;
use std::fmt::Write as _;

use serde::{Deserialize, Serialize};

use crate::curriculum_v1::{
    CleanCatalogEntry, CleanExdCatalog, CurriculumTaskV1, CurriculumWing, LevelTier, MechanicTags,
    UtilityCorner, instantiate_clean_exd_entry, is_spec_bench56_holdout,
    is_spec_val_ood_v1_reserved, sample_continuous_robust_orb_dynamics,
    sample_standard_orb_dynamics, sanitize_val_ood_synthetic_key,
};
use crate::features::UtilityWeights;
use crate::rng::FastRng;
use crate::sim::{
    ConditionWeights, CraftCondition, EXPERT_RLVL_CONDITIONS_FLAGS, ExpertRecipeSpec,
    OrbTransitionModel, RecipeMatchSource, WATERWAY_CONDITIONS_FLAG,
};
use crate::universal::perturb_conditions_dirichlet;

/// Frozen deterministic master seed for building `val_ood_v1` (strictly disjoint from training).
pub const VAL_OOD_V1_SEED: u64 = 0x00D1_4800_2026_7711;
/// Frozen episode rollout base seed for `val_ood_v1`.
pub const VAL_OOD_V1_EP_SEED: u64 = 0xE901_4800_2026_9933;
/// Total frozen validation episodes in `val_ood_v1`.
pub const VAL_OOD_V1_TOTAL_EPISODES: usize = 530;

/// The 11 independent unseen OOD validation buckets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ValOodBucket {
    /// 1) Lv50–64 without Manipulation boundary (60)
    Lv50To64NoManip,
    /// 2) Lv65–89 historical normal + expert (60)
    Lv65To89Historical,
    /// 2b) Independent Lv90 Endwalker expert: hard-threshold `reqQ > 0` + collectable (40)
    Lv90Expert,
    /// 3) Under-geared 4-ball + Rapid/FinalAppraisal boundary (60)
    UndergearedFourBallSpecial,
    /// 4a) B4_RobustPlusSturdy: 11-state `Robust+Sturdy` (`1459 / 1523`, `p_S > 0, p_R > 0`) (30)
    B4RobustPlusSturdy,
    /// 4b) B4_RobustOnly_pS0: 11-state pure `Robust` (`1363 / 1491`, `p_S == 0, p_R > 0`) (30)
    B4RobustOnlyPS0,
    /// 4c) B4_NoRobust: diverse non-Robust expert flags (`p_R == 0`) (30)
    B4NoRobust,
    /// 5) Fragile durability D20–D45 (60)
    FragileDurability,
    /// 6) Cosmic dual duty actions SSH / MM (60)
    CosmicDualDutyActions,
    /// 7) Paired same-seed MultiTier vs TopTier + u elasticity contrast (60)
    MultiTierVsTopTierElasticity,
    /// 8) 8.0 numeric extrapolation Lv110 / CP 900–1150 / D90–100 (40)
    Ext80Lv110,
}

impl ValOodBucket {
    pub const ALL: [Self; 11] = [
        Self::Lv50To64NoManip,
        Self::Lv65To89Historical,
        Self::Lv90Expert,
        Self::UndergearedFourBallSpecial,
        Self::B4RobustPlusSturdy,
        Self::B4RobustOnlyPS0,
        Self::B4NoRobust,
        Self::FragileDurability,
        Self::CosmicDualDutyActions,
        Self::MultiTierVsTopTierElasticity,
        Self::Ext80Lv110,
    ];

    pub const fn index(self) -> usize {
        match self {
            Self::Lv50To64NoManip => 0,
            Self::Lv65To89Historical => 1,
            Self::Lv90Expert => 2,
            Self::UndergearedFourBallSpecial => 3,
            Self::B4RobustPlusSturdy => 4,
            Self::B4RobustOnlyPS0 => 5,
            Self::B4NoRobust => 6,
            Self::FragileDurability => 7,
            Self::CosmicDualDutyActions => 8,
            Self::MultiTierVsTopTierElasticity => 9,
            Self::Ext80Lv110 => 10,
        }
    }

    pub const fn expected_count(self) -> usize {
        match self {
            Self::Lv50To64NoManip => 60,
            Self::Lv65To89Historical => 60,
            Self::Lv90Expert => 40,
            Self::UndergearedFourBallSpecial => 60,
            Self::B4RobustPlusSturdy => 30,
            Self::B4RobustOnlyPS0 => 30,
            Self::B4NoRobust => 30,
            Self::FragileDurability => 60,
            Self::CosmicDualDutyActions => 60,
            Self::MultiTierVsTopTierElasticity => 60,
            Self::Ext80Lv110 => 40,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Lv50To64NoManip => "1_Lv50-64无掌握边界",
            Self::Lv65To89Historical => "2_Lv65-89历史普通+高难",
            Self::Lv90Expert => "2b_Lv90高难(硬门槛+收藏)",
            Self::UndergearedFourBallSpecial => "3_压装等4球+神速/最终确认",
            Self::B4RobustPlusSturdy => "4a_B4_RobustPlusSturdy",
            Self::B4RobustOnlyPS0 => "4b_B4_RobustOnly_pS0",
            Self::B4NoRobust => "4c_B4_NoRobust",
            Self::FragileDurability => "5_脆耐D20-D45",
            Self::CosmicDualDutyActions => "6_宇宙双任务技SSH/MM",
            Self::MultiTierVsTopTierElasticity => "7_MultiTier/TopTier+u对照",
            Self::Ext80Lv110 => "8_8.0外推Lv110/D90-100",
        }
    }
}

/// One frozen episode in `val_ood_v1`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ValOodCase {
    pub case_index: usize,
    pub bucket: ValOodBucket,
    pub index_in_bucket: usize,
    /// Optional pairing key for Bucket 7 same-seed contrast episodes.
    pub pair_id: Option<u16>,
    /// Deterministic rollout seed for environment transitions (shared by Bucket 7 pairs).
    pub episode_seed: u64,
    pub task: CurriculumTaskV1,
}

fn mix_ep_seed(base: u64, salt: u64) -> u64 {
    let mut z = base ^ salt.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn shuffled_indices(len: usize, rng: &mut FastRng) -> Vec<usize> {
    let mut idxs: Vec<usize> = (0..len).collect();
    rng.shuffle(&mut idxs);
    idxs
}

fn take_next_unique_exd<'a>(
    pool: &'a [CleanCatalogEntry],
    order: &[usize],
    cursor: &mut usize,
) -> Option<&'a CleanCatalogEntry> {
    if *cursor >= order.len() {
        return None;
    }
    let entry = &pool[order[*cursor]];
    *cursor += 1;
    Some(entry)
}

#[allow(clippy::too_many_arguments)]
fn make_synthetic_spec(
    name_cn: String,
    recipe_level: u16,
    max_progress: u32,
    max_quality: u32,
    max_durability: u16,
    base_progress: u32,
    base_quality: u32,
    job_level: u8,
    max_cp: u16,
    is_expert: bool,
    manipulation_unlocked: bool,
    conditions: ConditionWeights,
    quality_tiers: [u32; 3],
    utility_weights: UtilityWeights,
    mechanics: MechanicTags,
) -> ExpertRecipeSpec {
    let safe_p =
        sanitize_val_ood_synthetic_key(recipe_level, max_progress, max_quality, max_durability);
    let recipe_job_level = if mechanics.trained_eye_eligible {
        job_level.saturating_sub(15).max(1)
    } else {
        job_level
    };
    let spec = ExpertRecipeSpec {
        name_cn,
        recipe_level,
        max_progress: safe_p,
        max_quality,
        max_durability,
        base_progress,
        base_quality,
        req_craftsmanship: 0,
        job_level,
        max_cp,
        is_expert,
        is_collectable: false,
        manipulation_unlocked,
        specialist: mechanics.specialist,
        conditions,
        recipe_id: None,
        target_quality: if utility_weights.w_hq < 1e-5 && quality_tiers[2] > 0 {
            Some(quality_tiers[2])
        } else {
            None
        },
        recipe_job_level,
        stellar_steady_hand_charges: mechanics.ssh_charges,
        material_miracle_charges: mechanics.material_miracle_charges,
        match_source: RecipeMatchSource::ManualPreset,
        splendorous_good_bonus: mechanics.splendorous_good_bonus,
        quality_tiers,
        utility_weights,
    };
    debug_assert!(!is_spec_bench56_holdout(&spec));
    debug_assert!(is_spec_val_ood_v1_reserved(&spec));
    spec
}

/// Build the complete frozen deterministic 530-episode unseen OOD validation suite (`val_ood_v1`).
pub fn build_frozen_val_ood_v1() -> Vec<ValOodCase> {
    build_frozen_val_ood_v1_with_seed(VAL_OOD_V1_SEED, VAL_OOD_V1_EP_SEED)
}

/// Build `val_ood_v1` with explicit suite & episode seeds (100% deterministic).
pub fn build_frozen_val_ood_v1_with_seed(suite_seed: u64, ep_seed_base: u64) -> Vec<ValOodCase> {
    let cat = CleanExdCatalog::global();
    let mut rng = FastRng::new(suite_seed);
    let mut cases = Vec::with_capacity(VAL_OOD_V1_TOTAL_EPISODES);

    let mut push_case = |bucket: ValOodBucket,
                         idx: usize,
                         pair_id: Option<u16>,
                         ep_seed: u64,
                         task: CurriculumTaskV1| {
        debug_assert!(!is_spec_bench56_holdout(&task.spec));
        let case_index = cases.len();
        cases.push(ValOodCase {
            case_index,
            bucket,
            index_in_bucket: idx,
            pair_id,
            episode_seed: ep_seed,
            task,
        });
    };

    // ── Bucket 1 (60): Lv50–64 without Manipulation boundary ──
    let b1_exd_order = shuffled_indices(cat.val_lv50_64.len(), &mut rng);
    let mut b1_exd_cur = 0usize;
    let mut b1_used_keys: HashSet<(u16, u32, u32, u16)> = HashSet::new();
    for idx in 0..60usize {
        let ep_seed = mix_ep_seed(ep_seed_base, 1000 + idx as u64);
        let exd_task = if idx < 28 {
            let mut found = None;
            while let Some(entry) =
                take_next_unique_exd(&cat.val_lv50_64, &b1_exd_order, &mut b1_exd_cur)
            {
                if let Some(mut t) =
                    instantiate_clean_exd_entry(entry, LevelTier::Lv50To64, true, &mut rng)
                {
                    let key = (
                        t.spec.recipe_level,
                        t.spec.max_progress,
                        t.spec.max_quality,
                        t.spec.max_durability,
                    );
                    if b1_used_keys.insert(key) {
                        t.spec.manipulation_unlocked = false;
                        t.mechanics.trained_eye_eligible = false;
                        t.step_cost_u = if idx % 3 == 0 { 0.25 } else { 0.50 };
                        found = Some(t);
                        break;
                    }
                }
            }
            found
        } else {
            None
        };
        let task = if let Some(t) = exd_task {
            t
        } else {
            let lv = match idx % 3 {
                0 => rng.gen_range_i32(50, 53) as u8, // no MuscleMemory / PreciseTouch
                1 => rng.gen_range_i32(54, 61) as u8, // no CarefulSynthesis
                _ => rng.gen_range_i32(62, 64) as u8, // CarefulSynthesis unlocked, still no Manipulation
            };
            let max_dur = [40u16, 60, 70, 80][idx % 4];
            let bp = rng.gen_range_i32(50, 125) as u32;
            let bq = rng.gen_range_i32(80, 210) as u32;
            let mut max_p = (rng.gen_range_f32(8.0, 20.0) * bp as f32).round() as u32;
            let max_q = (rng.gen_range_f32(22.0, 52.0) * bq as f32).round() as u32;
            let max_cp = rng.gen_range_i32(310, 460) as u16;
            let rlvl = (u16::from(lv) * 3 + 27).min(249);
            loop {
                max_p = sanitize_val_ood_synthetic_key(rlvl, max_p, max_q, max_dur);
                if b1_used_keys.insert((rlvl, max_p, max_q, max_dur)) {
                    break;
                }
                max_p = max_p.saturating_add(1);
            }
            let conds = sample_standard_orb_dynamics(lv, rlvl, &mut rng);
            let weights = UtilityWeights::continuous_hq();
            let tiers = [max_q, max_q, max_q];
            let mechanics = MechanicTags {
                specialist: lv >= 55 && idx % 2 == 0,
                splendorous_good_bonus: idx % 5 == 0,
                ..MechanicTags::default()
            };
            let spec = make_synthetic_spec(
                format!("Val1_Lv{lv}_NoManip_D{max_dur}"),
                rlvl,
                max_p,
                max_q,
                max_dur,
                bp,
                bq,
                lv,
                max_cp,
                false,
                false,
                conds,
                tiers,
                weights,
                mechanics,
            );
            CurriculumTaskV1 {
                spec,
                quality_tiers: tiers,
                utility_weights: weights,
                step_cost_u: 0.45,
                horizon_limit: None,
                mechanics,
                wing: CurriculumWing::WingBSynthetic,
                level_tier: LevelTier::Lv50To64,
                utility_corner: UtilityCorner::StandardHq,
            }
        };
        push_case(ValOodBucket::Lv50To64NoManip, idx, None, ep_seed, task);
    }

    // ── Bucket 2 (60): Lv65–89 historical normal + expert (each 4-tuple distinct!) ──
    let b2_std_order = shuffled_indices(cat.val_lv65_89_std.len(), &mut rng);
    let mut b2_std_cur = 0usize;
    let b2_exp_order = shuffled_indices(cat.val_lv65_89_expert.len(), &mut rng);
    let mut b2_exp_cur = 0usize;
    let mut b2_used_keys: HashSet<(u16, u32, u32, u16)> = HashSet::new();
    for idx in 0..60usize {
        let ep_seed = mix_ep_seed(ep_seed_base, 2000 + idx as u64);
        let is_expert = idx >= 30;
        let exd_task = if !is_expert && idx < 18 {
            let mut found = None;
            while let Some(entry) =
                take_next_unique_exd(&cat.val_lv65_89_std, &b2_std_order, &mut b2_std_cur)
            {
                let tier = if entry.rlvl_job_level < 80 {
                    LevelTier::Lv65To79
                } else {
                    LevelTier::Lv80To90
                };
                if let Some(mut t) = instantiate_clean_exd_entry(entry, tier, true, &mut rng) {
                    let key = (
                        t.spec.recipe_level,
                        t.spec.max_progress,
                        t.spec.max_quality,
                        t.spec.max_durability,
                    );
                    if b2_used_keys.insert(key) {
                        t.spec.job_level = t.spec.job_level.clamp(65, 89);
                        // Clear Lv90+ cosmic duty charges after clamping job_level <= 89
                        t.spec.stellar_steady_hand_charges = 0;
                        t.spec.material_miracle_charges = 0;
                        t.mechanics.ssh_charges = 0;
                        t.mechanics.material_miracle_charges = 0;
                        // Recompute trained_eye_eligible strictly after final job_level clamp
                        t.mechanics.trained_eye_eligible = t.mechanics.trained_eye_eligible
                            && !t.spec.is_expert
                            && t.spec.max_quality > 0
                            && t.spec.job_level >= 80
                            && t.spec.job_level >= entry.rlvl_job_level.saturating_add(10);
                        t.step_cost_u = 0.50;
                        found = Some(t);
                        break;
                    }
                }
            }
            found
        } else if is_expert && idx < 42 {
            let mut found = None;
            while let Some(entry) =
                take_next_unique_exd(&cat.val_lv65_89_expert, &b2_exp_order, &mut b2_exp_cur)
            {
                if let Some(mut t) =
                    instantiate_clean_exd_entry(entry, LevelTier::Lv80To90, true, &mut rng)
                {
                    let key = (
                        t.spec.recipe_level,
                        t.spec.max_progress,
                        t.spec.max_quality,
                        t.spec.max_durability,
                    );
                    if b2_used_keys.insert(key) {
                        t.spec.job_level = t.spec.job_level.clamp(80, 89);
                        // Clear Lv90+ cosmic duty charges after clamping job_level <= 89
                        t.spec.stellar_steady_hand_charges = 0;
                        t.spec.material_miracle_charges = 0;
                        t.mechanics.ssh_charges = 0;
                        t.mechanics.material_miracle_charges = 0;
                        t.mechanics.trained_eye_eligible = false;
                        t.step_cost_u = 0.35;
                        found = Some(t);
                        break;
                    }
                }
            }
            found
        } else {
            None
        };
        let task = if let Some(t) = exd_task {
            t
        } else {
            let lv = if is_expert {
                if idx % 3 == 0 {
                    80
                } else {
                    rng.gen_range_i32(80, 89) as u8
                }
            } else {
                rng.gen_range_i32(65, 89) as u8
            };
            let max_dur = if is_expert {
                [50u16, 55, 60, 70][idx % 4]
            } else {
                [40u16, 70, 80][idx % 3]
            };
            let bp = rng.gen_range_i32(120, 260) as u32;
            let bq = rng.gen_range_i32(150, 320) as u32;
            let mut max_p = (rng.gen_range_f32(
                if is_expert { 20.0 } else { 12.0 },
                if is_expert { 36.0 } else { 26.0 },
            ) * bp as f32)
                .round() as u32;
            let max_q = (rng.gen_range_f32(
                if is_expert { 55.0 } else { 32.0 },
                if is_expert { 92.0 } else { 70.0 },
            ) * bq as f32)
                .round() as u32;
            let max_cp = if lv < 80 {
                rng.gen_range_i32(460, 580) as u16
            } else {
                rng.gen_range_i32(560, 675) as u16
            };
            let rlvl = if is_expert {
                rng.gen_range_i32(482, 519) as u16
            } else {
                rng.gen_range_i32(280, 505) as u16
            };
            loop {
                max_p = sanitize_val_ood_synthetic_key(rlvl, max_p, max_q, max_dur);
                if b2_used_keys.insert((rlvl, max_p, max_q, max_dur)) {
                    break;
                }
                max_p = max_p.saturating_add(1);
            }
            let conds = if is_expert {
                let flag = [115u16, 483, 499, 243][idx % 4];
                perturb_conditions_dirichlet(
                    &ConditionWeights::from_conditions_flag(flag),
                    14.0,
                    0.12,
                    &mut rng,
                )
            } else {
                sample_standard_orb_dynamics(lv, rlvl, &mut rng)
            };
            let (tiers, weights, corner) = if is_expert {
                let q1 = (max_q as f32 * 0.48).round() as u32;
                let q2 = (max_q as f32 * 0.74).round() as u32;
                (
                    [q1, q2, max_q],
                    UtilityWeights::multi_tier(0.20, 0.30, 0.50),
                    UtilityCorner::MultiTier,
                )
            } else {
                (
                    [max_q, max_q, max_q],
                    UtilityWeights::continuous_hq(),
                    UtilityCorner::StandardHq,
                )
            };
            let mechanics = MechanicTags {
                specialist: idx % 2 == 0,
                splendorous_good_bonus: idx % 3 == 0,
                ..MechanicTags::default()
            };
            let spec = make_synthetic_spec(
                format!(
                    "Val2_Lv{lv}_{}_D{max_dur}",
                    if is_expert { "Expert" } else { "Std" }
                ),
                rlvl,
                max_p,
                max_q,
                max_dur,
                bp,
                bq,
                lv,
                max_cp,
                is_expert,
                true,
                conds,
                tiers,
                weights,
                mechanics,
            );
            CurriculumTaskV1 {
                spec,
                quality_tiers: tiers,
                utility_weights: weights,
                step_cost_u: if is_expert { 0.35 } else { 0.55 },
                horizon_limit: None,
                mechanics,
                wing: CurriculumWing::WingBSynthetic,
                level_tier: if lv < 80 {
                    LevelTier::Lv65To79
                } else {
                    LevelTier::Lv80To90
                },
                utility_corner: corner,
            }
        };
        push_case(ValOodBucket::Lv65To89Historical, idx, None, ep_seed, task);
    }

    // ── Bucket 2b (40): Independent Lv90 Endwalker Expert (24 hard-threshold reqQ > 0 + 16 collectable) ──
    let b2_lv90_order = shuffled_indices(cat.val_lv90_expert.len(), &mut rng);
    let mut b2_lv90_cur = 0usize;
    let mut b2_lv90_used_keys: HashSet<(u16, u32, u32, u16)> = HashSet::new();
    for idx in 0..40usize {
        let ep_seed = mix_ep_seed(ep_seed_base, 2500 + idx as u64);
        let is_hard = idx < 24;
        let exd_task = if idx < 16 {
            let mut found = None;
            while let Some(entry) =
                take_next_unique_exd(&cat.val_lv90_expert, &b2_lv90_order, &mut b2_lv90_cur)
            {
                if let Some(mut t) =
                    instantiate_clean_exd_entry(entry, LevelTier::Lv80To90, true, &mut rng)
                {
                    let key = (
                        t.spec.recipe_level,
                        t.spec.max_progress,
                        t.spec.max_quality,
                        t.spec.max_durability,
                    );
                    if t.spec.job_level == 90
                        && t.spec.is_expert
                        && t.spec.max_quality > 0
                        && b2_lv90_used_keys.insert(key)
                    {
                        t.spec.stellar_steady_hand_charges = 0;
                        t.spec.material_miracle_charges = 0;
                        t.mechanics.ssh_charges = 0;
                        t.mechanics.material_miracle_charges = 0;
                        t.mechanics.trained_eye_eligible = false;
                        let mq = t.spec.max_quality;
                        if is_hard {
                            t.quality_tiers = [mq, mq, mq];
                            t.utility_weights = UtilityWeights::hard_threshold();
                            t.utility_corner = UtilityCorner::HardThreshold;
                            t.spec.quality_tiers = t.quality_tiers;
                            t.spec.utility_weights = t.utility_weights;
                            t.spec.target_quality = Some(mq);
                        } else {
                            let q1 = ((mq as f32 * 0.50).round() as u32).max(1);
                            let q2 = ((mq as f32 * 0.75).round() as u32).max(q1 + 1);
                            t.quality_tiers = [q1, q2, mq];
                            t.utility_weights = UtilityWeights::multi_tier(0.20, 0.30, 0.50);
                            t.utility_corner = UtilityCorner::MultiTier;
                            t.spec.quality_tiers = t.quality_tiers;
                            t.spec.utility_weights = t.utility_weights;
                            t.spec.target_quality = Some(mq);
                            t.spec.is_collectable = true;
                        }
                        t.horizon_limit = None;
                        t.step_cost_u = 0.30;
                        found = Some(t);
                        break;
                    }
                }
            }
            found
        } else {
            None
        };
        let task = if let Some(t) = exd_task {
            t
        } else {
            let max_dur = [55u16, 60, 65, 70][idx % 4];
            let bp = rng.gen_range_i32(205, 300) as u32;
            let bq = rng.gen_range_i32(230, 345) as u32;
            let max_cp = if idx % 3 == 0 {
                rng.gen_range_i32(645, 685) as u16
            } else {
                rng.gen_range_i32(685, 730) as u16
            };
            // Calibrate synthetic Lv90 expert upper tail jointly with (D/60, CP/700) into the
            // real 6.x solvable envelope (tq in [55, 82]; hardest real 6.x is D70/CP705/tq=77.2).
            let dur_scale = (f32::from(max_dur) / 60.0).clamp(0.88, 1.18);
            let cp_scale = (f32::from(max_cp) / 700.0).clamp(0.90, 1.06);
            let budget_scale = (dur_scale * cp_scale).sqrt();
            let tilde_p = (rng.gen_range_f32(20.0, 33.0) * budget_scale).clamp(18.0, 36.0);
            let tilde_q = (rng.gen_range_f32(55.0, 76.0) * budget_scale).clamp(55.0, 82.0);
            let mut max_p = (tilde_p * bp as f32).round() as u32;
            let max_q = (tilde_q * bq as f32).round() as u32;
            let rlvl = [611u16, 621, 641, 642, 643, 644][idx % 6];
            loop {
                max_p = sanitize_val_ood_synthetic_key(rlvl, max_p, max_q, max_dur);
                if b2_lv90_used_keys.insert((rlvl, max_p, max_q, max_dur)) {
                    break;
                }
                max_p = max_p.saturating_add(1);
            }
            let flag = [435u16, 499, 627, 995, 1011][idx % 5];
            let conds = perturb_conditions_dirichlet(
                &ConditionWeights::from_conditions_flag(flag),
                12.0,
                0.12,
                &mut rng,
            );
            let (tiers, weights, corner) = if is_hard {
                (
                    [max_q, max_q, max_q],
                    UtilityWeights::hard_threshold(),
                    UtilityCorner::HardThreshold,
                )
            } else {
                let q1 = (max_q as f32 * 0.48).round() as u32;
                let q2 = (max_q as f32 * 0.74).round() as u32;
                (
                    [q1, q2, max_q],
                    UtilityWeights::multi_tier(0.20, 0.30, 0.50),
                    UtilityCorner::MultiTier,
                )
            };
            let mechanics = MechanicTags {
                specialist: idx % 2 == 0,
                splendorous_good_bonus: idx % 3 == 0,
                ..MechanicTags::default()
            };
            let mut spec = make_synthetic_spec(
                format!(
                    "Val2b_Lv90Expert_{}_D{max_dur}",
                    if is_hard { "HardReqQ" } else { "Collect" }
                ),
                rlvl,
                max_p,
                max_q,
                max_dur,
                bp,
                bq,
                90,
                max_cp,
                true,
                true,
                conds,
                tiers,
                weights,
                mechanics,
            );
            spec.is_collectable = !is_hard;
            CurriculumTaskV1 {
                spec,
                quality_tiers: tiers,
                utility_weights: weights,
                step_cost_u: 0.30,
                horizon_limit: None,
                mechanics,
                wing: CurriculumWing::WingBSynthetic,
                level_tier: LevelTier::Lv80To90,
                utility_corner: corner,
            }
        };
        push_case(ValOodBucket::Lv90Expert, idx, None, ep_seed, task);
    }

    // ── Bucket 3 (60): Under-geared 4-ball + Rapid / FinalAppraisal boundary ──
    for idx in 0..60usize {
        let ep_seed = mix_ep_seed(ep_seed_base, 3000 + idx as u64);
        let is_fa_boundary = idx >= 30;
        let lv = [80u8, 90, 100][idx % 3];
        let max_dur = [35u16, 40, 70, 80][idx % 4];
        let bp = rng.gen_range_i32(180, 320) as u32;
        let bq = rng.gen_range_i32(190, 330) as u32;
        let (max_p, max_q, max_cp) = if is_fa_boundary {
            // FinalAppraisal boundary: low progress threshold relative to bp so progress easily overshoots!
            let p = (rng.gen_range_f32(3.8, 8.2) * bp as f32).round() as u32;
            let q = (rng.gen_range_f32(36.0, 68.0) * bq as f32).round() as u32;
            let cp = rng.gen_range_i32(470, 620) as u16;
            (p, q, cp)
        } else {
            // Tight under-geared 4-ball: white-ball falls short, Good/Excellent + Rapid matter!
            let p = (rng.gen_range_f32(22.0, 34.0) * bp as f32).round() as u32;
            let q = (rng.gen_range_f32(62.0, 92.0) * bq as f32).round() as u32;
            let cp = rng.gen_range_i32(480, 610) as u16;
            (p, q, cp)
        };
        let rlvl = if lv == 100 {
            741
        } else if lv == 90 {
            611
        } else {
            482
        };
        let conds = sample_standard_orb_dynamics(lv, rlvl, &mut rng);
        let tiers = [max_q, max_q, max_q];
        let weights = UtilityWeights::continuous_hq();
        let mechanics = MechanicTags {
            final_appraisal_scenario: is_fa_boundary,
            trained_eye_eligible: idx >= 45,
            specialist: idx % 2 == 0,
            splendorous_good_bonus: idx % 3 == 0,
            ..MechanicTags::default()
        };
        let spec = make_synthetic_spec(
            format!(
                "Val3_Tight4Ball_{}_D{max_dur}",
                if is_fa_boundary { "FA" } else { "Rapid" }
            ),
            rlvl,
            max_p,
            max_q,
            max_dur,
            bp,
            bq,
            lv,
            max_cp,
            false,
            true,
            conds,
            tiers,
            weights,
            mechanics,
        );
        let task = CurriculumTaskV1 {
            spec,
            quality_tiers: tiers,
            utility_weights: weights,
            step_cost_u: if is_fa_boundary { 0.45 } else { 0.25 },
            horizon_limit: if idx % 5 == 0 { Some(32) } else { None },
            mechanics,
            wing: CurriculumWing::WingBSynthetic,
            level_tier: if lv == 100 {
                LevelTier::Lv91To100
            } else {
                LevelTier::Lv80To90
            },
            utility_corner: UtilityCorner::StandardHq,
        };
        push_case(
            ValOodBucket::UndergearedFourBallSpecial,
            idx,
            None,
            ep_seed,
            task,
        );
    }

    // ── Bucket 4a (30): B4_RobustPlusSturdy (1459 / 1523, p_S > 0, p_R > 0) ──
    for idx in 0..30usize {
        let ep_seed = mix_ep_seed(ep_seed_base, 4000 + idx as u64);
        let max_dur = [50u16, 55, 60, 65, 70, 80][idx % 6];
        let bp = rng.gen_range_i32(250, 390) as u32;
        let bq = rng.gen_range_i32(280, 440) as u32;
        let max_p = (rng.gen_range_f32(22.0, 38.0) * bp as f32).round() as u32;
        let max_q = (rng.gen_range_f32(64.0, 102.0) * bq as f32).round() as u32;
        let max_cp = if idx % 3 == 0 {
            rng.gen_range_i32(635, 685) as u16
        } else {
            rng.gen_range_i32(710, 805) as u16
        };
        let flag = if idx % 2 == 0 {
            WATERWAY_CONDITIONS_FLAG // 1523
        } else {
            1459u16
        };
        let conds = sample_continuous_robust_orb_dynamics(Some(flag), &mut rng);
        debug_assert!(conds.prob_of(CraftCondition::Robust) > 1e-6);
        debug_assert!(conds.prob_of(CraftCondition::Sturdy) > 1e-6);
        let rlvl = 762 + (idx % 12) as u16;
        let tiers = [max_q, max_q, max_q];
        let weights = UtilityWeights::hard_threshold();
        let mechanics = MechanicTags {
            specialist: idx % 2 == 0,
            splendorous_good_bonus: idx % 3 == 0,
            ..MechanicTags::default()
        };
        let spec = make_synthetic_spec(
            format!("Val4a_B4_RobustPlusSturdy_f{flag}_D{max_dur}"),
            rlvl,
            max_p,
            max_q,
            max_dur,
            bp,
            bq,
            100,
            max_cp,
            true,
            true,
            conds,
            tiers,
            weights,
            mechanics,
        );
        let task = CurriculumTaskV1 {
            spec,
            quality_tiers: tiers,
            utility_weights: weights,
            step_cost_u: 0.38,
            horizon_limit: None,
            mechanics,
            wing: CurriculumWing::WingBSynthetic,
            level_tier: LevelTier::Lv91To100,
            utility_corner: UtilityCorner::HardThreshold,
        };
        push_case(ValOodBucket::B4RobustPlusSturdy, idx, None, ep_seed, task);
    }

    // ── Bucket 4b (30): B4_RobustOnly_pS0 (1363 / 1491, p_S == 0, p_R > 0) ──
    for idx in 0..30usize {
        let ep_seed = mix_ep_seed(ep_seed_base, 4100 + idx as u64);
        let max_dur = [50u16, 55, 60, 65, 70, 80][idx % 6];
        let bp = rng.gen_range_i32(250, 390) as u32;
        let bq = rng.gen_range_i32(280, 440) as u32;
        let max_p = (rng.gen_range_f32(22.0, 38.0) * bp as f32).round() as u32;
        let max_q = (rng.gen_range_f32(64.0, 102.0) * bq as f32).round() as u32;
        let max_cp = if idx % 3 == 0 {
            rng.gen_range_i32(635, 685) as u16
        } else {
            rng.gen_range_i32(710, 805) as u16
        };
        let flag = if idx % 2 == 0 { 1491u16 } else { 1363u16 };
        let conds = sample_continuous_robust_orb_dynamics(Some(flag), &mut rng);
        debug_assert!(conds.prob_of(CraftCondition::Robust) > 1e-6);
        debug_assert!(conds.prob_of(CraftCondition::Sturdy) <= 1e-6);
        let rlvl = 756 + (idx % 12) as u16;
        let tiers = [max_q, max_q, max_q];
        let weights = UtilityWeights::hard_threshold();
        let mechanics = MechanicTags {
            specialist: idx % 2 == 0,
            splendorous_good_bonus: idx % 3 == 0,
            ..MechanicTags::default()
        };
        let spec = make_synthetic_spec(
            format!("Val4b_B4_RobustOnly_pS0_f{flag}_D{max_dur}"),
            rlvl,
            max_p,
            max_q,
            max_dur,
            bp,
            bq,
            100,
            max_cp,
            true,
            true,
            conds,
            tiers,
            weights,
            mechanics,
        );
        let task = CurriculumTaskV1 {
            spec,
            quality_tiers: tiers,
            utility_weights: weights,
            step_cost_u: 0.38,
            horizon_limit: None,
            mechanics,
            wing: CurriculumWing::WingBSynthetic,
            level_tier: LevelTier::Lv91To100,
            utility_corner: UtilityCorner::HardThreshold,
        };
        push_case(ValOodBucket::B4RobustOnlyPS0, idx, None, ep_seed, task);
    }

    // ── Bucket 4c (30): B4_NoRobust (diverse non-Robust EXD flags, p_R == 0) ──
    for idx in 0..30usize {
        let ep_seed = mix_ep_seed(ep_seed_base, 4200 + idx as u64);
        let max_dur = [50u16, 55, 60, 65, 70, 80][idx % 6];
        let bp = rng.gen_range_i32(250, 390) as u32;
        let bq = rng.gen_range_i32(280, 440) as u32;
        let max_p = (rng.gen_range_f32(22.0, 38.0) * bp as f32).round() as u32;
        let max_q = (rng.gen_range_f32(64.0, 102.0) * bq as f32).round() as u32;
        let max_cp = if idx % 3 == 0 {
            rng.gen_range_i32(635, 685) as u16
        } else {
            rng.gen_range_i32(710, 805) as u16
        };
        let (_, flag) =
            EXPERT_RLVL_CONDITIONS_FLAGS[(idx * 5) % EXPERT_RLVL_CONDITIONS_FLAGS.len()];
        let base = ConditionWeights::from_conditions_flag(flag & !(1 << 10));
        let conds =
            perturb_conditions_dirichlet(&base, rng.gen_range_f32(5.0, 22.0), 0.10, &mut rng);
        debug_assert!(matches!(
            conds.transition_model,
            OrbTransitionModel::LegacyIid
        ));
        debug_assert!(conds.prob_of(CraftCondition::Robust) <= 1e-6);
        let rlvl = 762 + (idx % 12) as u16;
        let tiers = [max_q, max_q, max_q];
        let weights = UtilityWeights::hard_threshold();
        let mechanics = MechanicTags {
            specialist: idx % 2 == 0,
            splendorous_good_bonus: idx % 3 == 0,
            ..MechanicTags::default()
        };
        let spec = make_synthetic_spec(
            format!("Val4c_B4_NoRobust_D{max_dur}"),
            rlvl,
            max_p,
            max_q,
            max_dur,
            bp,
            bq,
            100,
            max_cp,
            true,
            true,
            conds,
            tiers,
            weights,
            mechanics,
        );
        let task = CurriculumTaskV1 {
            spec,
            quality_tiers: tiers,
            utility_weights: weights,
            step_cost_u: 0.38,
            horizon_limit: None,
            mechanics,
            wing: CurriculumWing::WingBSynthetic,
            level_tier: LevelTier::Lv91To100,
            utility_corner: UtilityCorner::HardThreshold,
        };
        push_case(ValOodBucket::B4NoRobust, idx, None, ep_seed, task);
    }

    // ── Bucket 5 (60): Fragile durability D ∈ {20, 25, 30, 35, 40, 45} ──
    const FRAGILE_DURS: [u16; 6] = [20, 25, 30, 35, 40, 45];
    for idx in 0..60usize {
        let ep_seed = mix_ep_seed(ep_seed_base, 5000 + idx as u64);
        let max_dur = FRAGILE_DURS[idx % FRAGILE_DURS.len()];
        let is_expert = idx % 2 == 0;
        let bp = rng.gen_range_i32(250, 390) as u32;
        let bq = rng.gen_range_i32(280, 430) as u32;
        let dur_f = f32::from(max_dur) / 35.0;
        let max_p = (rng.gen_range_f32(11.0, 21.0) * dur_f.sqrt() * bp as f32).round() as u32;
        let max_q = (rng.gen_range_f32(34.0, 62.0) * dur_f.sqrt() * bq as f32).round() as u32;
        let max_cp = rng.gen_range_i32(590, 760) as u16;
        let rlvl = 743 + (idx % 16) as u16;
        let conds = if is_expert {
            if idx % 4 == 0 {
                sample_continuous_robust_orb_dynamics(None, &mut rng)
            } else {
                let flag = [995u16, 499, 435, 1011][(idx / 2) % 4];
                perturb_conditions_dirichlet(
                    &ConditionWeights::from_conditions_flag(flag),
                    12.0,
                    0.12,
                    &mut rng,
                )
            }
        } else {
            sample_standard_orb_dynamics(100, rlvl, &mut rng)
        };
        let tiers = [max_q, max_q, max_q];
        let weights = if is_expert {
            UtilityWeights::hard_threshold()
        } else {
            UtilityWeights::continuous_hq()
        };
        let mechanics = MechanicTags {
            specialist: idx % 2 == 1,
            splendorous_good_bonus: idx % 3 == 0,
            ..MechanicTags::default()
        };
        let spec = make_synthetic_spec(
            format!("Val5_Fragile_D{max_dur}"),
            rlvl,
            max_p,
            max_q,
            max_dur,
            bp,
            bq,
            100,
            max_cp,
            is_expert,
            true,
            conds,
            tiers,
            weights,
            mechanics,
        );
        let task = CurriculumTaskV1 {
            spec,
            quality_tiers: tiers,
            utility_weights: weights,
            step_cost_u: 0.35,
            horizon_limit: if idx % 4 == 0 { Some(24) } else { None },
            mechanics,
            wing: CurriculumWing::WingBSynthetic,
            level_tier: LevelTier::Lv91To100,
            utility_corner: if is_expert {
                UtilityCorner::HardThreshold
            } else {
                UtilityCorner::StandardHq
            },
        };
        push_case(ValOodBucket::FragileDurability, idx, None, ep_seed, task);
    }

    // ── Bucket 6 (60): Cosmic dual duty actions SSH (1..4) / MM (1..4) ──
    for idx in 0..60usize {
        let ep_seed = mix_ep_seed(ep_seed_base, 6000 + idx as u64);
        let (ssh_charges, mm_charges) = if idx < 20 {
            ((idx % 4 + 1) as u8, 0u8)
        } else if idx < 40 {
            (0u8, (idx % 4 + 1) as u8)
        } else {
            (((idx % 4) + 1) as u8, (((idx / 4) % 4) + 1) as u8)
        };
        let is_expert = idx % 3 != 0;
        let max_dur = [35u16, 45, 55, 65, 70, 80][idx % 6];
        let bp = rng.gen_range_i32(270, 410) as u32;
        let bq = rng.gen_range_i32(300, 460) as u32;
        let max_p = (rng.gen_range_f32(18.0, 34.0) * bp as f32).round() as u32;
        let max_q = (rng.gen_range_f32(54.0, 92.0) * bq as f32).round() as u32;
        let max_cp = rng.gen_range_i32(660, 790) as u16;
        let rlvl = 772 + (idx % 8) as u16;
        let conds = if is_expert {
            let flag = [995u16, 515, 499, 1011, 1523][idx % 5];
            if flag == 1523 {
                sample_continuous_robust_orb_dynamics(Some(flag), &mut rng)
            } else {
                ConditionWeights::from_conditions_flag(flag)
            }
        } else {
            sample_standard_orb_dynamics(100, rlvl, &mut rng)
        };
        let q3 = if idx % 2 == 0 {
            ((max_q as f32 * 0.85).round() as u32).max(10)
        } else {
            max_q
        };
        let q1 = ((q3 as f32 * 0.45).round() as u32).max(1);
        let q2 = ((q3 as f32 * 0.72).round() as u32).max(q1 + 1);
        let tiers = [q1, q2, q3];
        let weights = UtilityWeights::multi_tier(0.20, 0.30, 0.50);
        let mechanics = MechanicTags {
            ssh_charges,
            material_miracle_charges: mm_charges,
            splendorous_good_bonus: idx % 2 == 0,
            specialist: idx % 2 == 1,
            ..MechanicTags::default()
        };
        let spec = make_synthetic_spec(
            format!("Val6_Cosmic_SSH{ssh_charges}_MM{mm_charges}_D{max_dur}"),
            rlvl,
            max_p,
            max_q,
            max_dur,
            bp,
            bq,
            100,
            max_cp,
            is_expert,
            true,
            conds,
            tiers,
            weights,
            mechanics,
        );
        let task = CurriculumTaskV1 {
            spec,
            quality_tiers: tiers,
            utility_weights: weights,
            step_cost_u: 0.40,
            horizon_limit: None,
            mechanics,
            wing: CurriculumWing::WingBSynthetic,
            level_tier: LevelTier::Lv91To100,
            utility_corner: UtilityCorner::MultiTier,
        };
        push_case(
            ValOodBucket::CosmicDualDutyActions,
            idx,
            None,
            ep_seed,
            task,
        );
    }

    // ── Bucket 7 (60 = 30 matched pairs): MultiTier vs TopTier + u elasticity same-seed contrast ──
    for pair in 0..30usize {
        let shared_ep_seed = mix_ep_seed(ep_seed_base, 7000 + pair as u64);
        let is_expert = pair % 2 == 0;
        let max_dur = [50u16, 60, 70, 80][pair % 4];
        let bp = rng.gen_range_i32(260, 390) as u32;
        let bq = rng.gen_range_i32(290, 440) as u32;
        let max_p = (rng.gen_range_f32(18.0, 32.0) * bp as f32).round() as u32;
        let max_q = (rng.gen_range_f32(58.0, 92.0) * bq as f32).round() as u32;
        let max_cp = rng.gen_range_i32(650, 780) as u16;
        let rlvl = 752 + (pair % 12) as u16;
        let conds = if is_expert {
            let flag = [995u16, 499, 1011][pair % 3];
            ConditionWeights::from_conditions_flag(flag)
        } else {
            sample_standard_orb_dynamics(100, rlvl, &mut rng)
        };
        // Half have Q_3 < Q_max to test early quality stop!
        let q3 = if pair % 2 == 0 {
            ((max_q as f32 * 0.84).round() as u32).max(10)
        } else {
            max_q
        };
        let q1 = ((q3 as f32 * 0.44).round() as u32).max(1);
        let q2 = ((q3 as f32 * 0.72).round() as u32).max(q1 + 1);
        let tiers = [q1, q2, q3];
        let mechanics = MechanicTags {
            specialist: pair % 2 == 0,
            splendorous_good_bonus: pair % 3 == 0,
            ..MechanicTags::default()
        };

        let (w_a, corner_a, u_a, tag_a, w_b, corner_b, u_b, tag_b) = if pair < 15 {
            // Pairs 0..15: MultiTier vs TopTier at identical seed & u=0.35
            (
                UtilityWeights::multi_tier(0.25, 0.30, 0.45),
                UtilityCorner::MultiTier,
                0.35f32,
                "MultiTier",
                UtilityWeights::hard_threshold(),
                UtilityCorner::TopTier,
                0.35f32,
                "TopTier",
            )
        } else {
            // Pairs 15..30: Step-cost u elasticity contrast (u=0.05 steady vs u=0.95 fast)
            let w = if pair % 2 == 0 {
                UtilityWeights::multi_tier(0.25, 0.30, 0.45)
            } else {
                UtilityWeights::hard_threshold()
            };
            let c = if pair % 2 == 0 {
                UtilityCorner::MultiTier
            } else {
                UtilityCorner::TopTier
            };
            (w, c, 0.05f32, "u005", w, c, 0.95f32, "u095")
        };

        let spec_a = make_synthetic_spec(
            format!("Val7_Pair{pair:02}_{tag_a}"),
            rlvl,
            max_p,
            max_q,
            max_dur,
            bp,
            bq,
            100,
            max_cp,
            is_expert,
            true,
            conds.clone(),
            tiers,
            w_a,
            mechanics,
        );
        let spec_b = make_synthetic_spec(
            format!("Val7_Pair{pair:02}_{tag_b}"),
            rlvl,
            max_p,
            max_q,
            max_dur,
            bp,
            bq,
            100,
            max_cp,
            is_expert,
            true,
            conds,
            tiers,
            w_b,
            mechanics,
        );

        let task_a = CurriculumTaskV1 {
            spec: spec_a,
            quality_tiers: tiers,
            utility_weights: w_a,
            step_cost_u: u_a,
            horizon_limit: None,
            mechanics,
            wing: CurriculumWing::WingBSynthetic,
            level_tier: LevelTier::Lv91To100,
            utility_corner: corner_a,
        };
        let task_b = CurriculumTaskV1 {
            spec: spec_b,
            quality_tiers: tiers,
            utility_weights: w_b,
            step_cost_u: u_b,
            horizon_limit: None,
            mechanics,
            wing: CurriculumWing::WingBSynthetic,
            level_tier: LevelTier::Lv91To100,
            utility_corner: corner_b,
        };

        push_case(
            ValOodBucket::MultiTierVsTopTierElasticity,
            pair * 2,
            Some(pair as u16),
            shared_ep_seed,
            task_a,
        );
        push_case(
            ValOodBucket::MultiTierVsTopTierElasticity,
            pair * 2 + 1,
            Some(pair as u16),
            shared_ep_seed,
            task_b,
        );
    }

    // ── Bucket 8 (40): 8.0 numeric extrapolation Lv110 / CP 900–1150 / D90–100 ──
    for idx in 0..40usize {
        let ep_seed = mix_ep_seed(ep_seed_base, 8000 + idx as u64);
        let max_dur = if idx % 2 == 0 { 90 } else { 100 };
        let is_expert = idx < 28;
        let bp = rng.gen_range_i32(420, 680) as u32;
        let bq = rng.gen_range_i32(460, 760) as u32;
        let max_p = (rng.gen_range_f32(24.0, 44.0) * bp as f32).round() as u32;
        let max_q = (rng.gen_range_f32(72.0, 120.0) * bq as f32).round() as u32;
        let max_cp = rng.gen_range_i32(900, 1150) as u16;
        let rlvl = 820 + (idx as u16) * 2;
        let conds = if is_expert {
            if idx % 2 == 0 {
                sample_continuous_robust_orb_dynamics(None, &mut rng)
            } else {
                let flag = [1011u16, 995, 1491, 499][idx % 4];
                perturb_conditions_dirichlet(
                    &ConditionWeights::from_conditions_flag(flag),
                    12.0,
                    0.10,
                    &mut rng,
                )
            }
        } else {
            sample_standard_orb_dynamics(110, rlvl, &mut rng)
        };
        let (tiers, weights, corner) = if is_expert && idx % 3 == 0 {
            let q3 = ((max_q as f32 * 0.88).round() as u32).max(10);
            let q1 = ((q3 as f32 * 0.45).round() as u32).max(1);
            let q2 = ((q3 as f32 * 0.72).round() as u32).max(q1 + 1);
            (
                [q1, q2, q3],
                UtilityWeights::multi_tier(0.20, 0.30, 0.50),
                UtilityCorner::MultiTier,
            )
        } else if is_expert {
            (
                [max_q, max_q, max_q],
                UtilityWeights::hard_threshold(),
                UtilityCorner::HardThreshold,
            )
        } else {
            (
                [max_q, max_q, max_q],
                UtilityWeights::continuous_hq(),
                UtilityCorner::StandardHq,
            )
        };
        let mechanics = MechanicTags {
            ssh_charges: if idx % 4 == 0 { 2 } else { 0 },
            material_miracle_charges: if idx % 5 == 0 { 2 } else { 0 },
            splendorous_good_bonus: idx % 2 == 0,
            specialist: idx % 2 == 1,
            ..MechanicTags::default()
        };
        let spec = make_synthetic_spec(
            format!("Val8_Ext80_Lv110_CP{max_cp}_D{max_dur}"),
            rlvl,
            max_p,
            max_q,
            max_dur,
            bp,
            bq,
            110,
            max_cp,
            is_expert,
            true,
            conds,
            tiers,
            weights,
            mechanics,
        );
        let task = CurriculumTaskV1 {
            spec,
            quality_tiers: tiers,
            utility_weights: weights,
            step_cost_u: 0.40,
            horizon_limit: None,
            mechanics,
            wing: CurriculumWing::WingBSynthetic,
            level_tier: LevelTier::Ext80Lv110,
            utility_corner: corner,
        };
        push_case(ValOodBucket::Ext80Lv110, idx, None, ep_seed, task);
    }

    debug_assert_eq!(cases.len(), VAL_OOD_V1_TOTAL_EPISODES);
    cases
}

/// Read current process peak RSS (`VmHWM`) in MiB from `/proc/self/status` on Linux
/// (pure safe Rust, zero unsafe code; returns `0.0` if unavailable).
pub fn read_peak_rss_mib() -> f64 {
    let Ok(status) = std::fs::read_to_string("/proc/self/status") else {
        return 0.0;
    };
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            let kib = rest
                .split_whitespace()
                .next()
                .and_then(|tok| tok.parse::<f64>().ok())
                .unwrap_or(0.0);
            return kib / 1024.0;
        }
    }
    0.0
}

/// Per-episode evaluation outcome collected on `val_ood_v1`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ValOodEpisodeOutcome {
    pub case_index: usize,
    pub bucket: ValOodBucket,
    pub completed: bool,
    #[serde(default)]
    pub broken: bool,
    #[serde(default)]
    pub truncated: bool,
    pub full_goal: bool,
    pub utility: f32,
    pub steps: usize,
    pub adv_steps: usize,
    pub sims_total: u64,
    /// Whole-episode wall-clock duration in microseconds.
    pub elapsed_us: u64,
    /// Cumulative solver-reported per-step inference/search duration in microseconds.
    #[serde(default)]
    pub solve_elapsed_us: u64,
    pub u_raw_abs_err_sum: f64,
    pub e_steps_abs_err_sum: f64,
    pub cal_samples: usize,
    /// Number of steps with finite predicted remaining steps (defaults to `cal_samples` if 0).
    #[serde(default)]
    pub e_steps_cal_samples: usize,
    /// Number of decisions made at 0-based `step >= 50`.
    #[serde(default)]
    pub step50_steps: usize,
    /// Sum of signed `(pred_u - true_utility)` over `step >= 50`.
    #[serde(default)]
    pub step50_u_signed_err_sum: f64,
    /// Number of `step >= 50` value predictions contributing to `step50_u_signed_err_sum`.
    #[serde(default)]
    pub step50_u_cal_samples: usize,
    /// Count of `Observe` actions taken at `step >= 50`.
    #[serde(default)]
    pub step50_observe_steps: usize,
    /// Count of `CarefulObservation` actions taken at `step >= 50`.
    #[serde(default)]
    pub step50_careful_obs_steps: usize,
    /// Whether this episode is a hard-threshold `reqQ > 0` recipe.
    #[serde(default)]
    pub req_q_episode: bool,
    /// On `reqQ > 0` episodes: whether `ByregotsBlessing` was cast while `quality < reqQ`
    /// and left `quality < reqQ` after clearing Inner Quiet.
    #[serde(default)]
    pub premature_byregot: bool,
}

/// Aggregated metrics for a single bucket or the entire 530-episode suite.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ValOodBucketMetrics {
    pub label: String,
    pub episodes: usize,
    pub completion_rate: f32,
    pub full_goal_rate: f32,
    #[serde(default)]
    pub breaks: usize,
    #[serde(default)]
    pub break_rate: f32,
    #[serde(default)]
    pub timeouts: usize,
    #[serde(default)]
    pub timeout_rate: f32,
    pub mean_steps: f32,
    pub mean_adv_steps: f32,
    pub mean_utility: f32,
    pub u_raw_mae: f32,
    pub e_steps_mae: f32,
    pub mean_sims_per_step: f32,
    /// Mean solver-reported milliseconds per step (`solve_elapsed_us / (steps * 1000)`).
    #[serde(default)]
    pub mean_ms_per_step: f32,
    /// Total decisions made at 0-based `step >= 50`.
    #[serde(default)]
    pub step50_steps: usize,
    /// Signed mean `(pred_u - true_utility)` at `step >= 50`.
    #[serde(default)]
    pub step50_u_bias: f32,
    /// Share of `Observe` actions at `step >= 50`.
    #[serde(default)]
    pub step50_obs_rate: f32,
    /// Share of `CarefulObservation` actions at `step >= 50`.
    #[serde(default)]
    pub step50_careful_obs_rate: f32,
    /// Number of hard-threshold `reqQ > 0` episodes in this bucket.
    #[serde(default)]
    pub req_q_episodes: usize,
    /// Number of `reqQ > 0` episodes with premature `ByregotsBlessing`.
    #[serde(default)]
    pub premature_byregot_episodes: usize,
    /// `premature_byregot_episodes / req_q_episodes` (0.0 when `req_q_episodes == 0`).
    #[serde(default)]
    pub premature_byregot_rate: f32,
}

/// Complete per-bucket + overall `val_ood_v1` evaluation report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ValOodReport {
    pub overall: ValOodBucketMetrics,
    pub buckets: Vec<ValOodBucketMetrics>,
    pub total_sims: u64,
    pub wall_secs: f64,
    pub sims_per_sec: f64,
    /// Process peak RSS (`VmHWM`) in MiB captured at report aggregation time.
    #[serde(default)]
    pub peak_rss_mib: f64,
    /// Per-episode outcomes sorted by `case_index` for exact same-seed Paired W/L analysis.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub outcomes: Vec<ValOodEpisodeOutcome>,
}

fn aggregate_slice(label: &str, items: &[&ValOodEpisodeOutcome]) -> ValOodBucketMetrics {
    let n = items.len();
    if n == 0 {
        return ValOodBucketMetrics {
            label: label.to_string(),
            ..Default::default()
        };
    }
    let nf = n as f64;
    let comp = items.iter().filter(|e| e.completed).count() as f64;
    let full = items.iter().filter(|e| e.full_goal).count() as f64;
    let breaks = items.iter().filter(|e| e.broken).count();
    let timeouts = items.iter().filter(|e| e.truncated).count();
    let steps_sum: usize = items.iter().map(|e| e.steps).sum();
    let adv_sum: usize = items.iter().map(|e| e.adv_steps).sum();
    let util_sum: f64 = items.iter().map(|e| f64::from(e.utility)).sum();
    let sims_sum: u64 = items.iter().map(|e| e.sims_total).sum();
    let solve_us_sum: u64 = items
        .iter()
        .map(|e| {
            if e.solve_elapsed_us > 0 {
                e.solve_elapsed_us
            } else {
                e.elapsed_us
            }
        })
        .sum();
    let u_err_sum: f64 = items.iter().map(|e| e.u_raw_abs_err_sum).sum();
    let s_err_sum: f64 = items.iter().map(|e| e.e_steps_abs_err_sum).sum();
    let cal_n: usize = items.iter().map(|e| e.cal_samples).sum();
    let s_cal_n: usize = items
        .iter()
        .map(|e| {
            if e.e_steps_cal_samples > 0 {
                e.e_steps_cal_samples
            } else if e.e_steps_abs_err_sum > 0.0 {
                e.cal_samples
            } else {
                0
            }
        })
        .sum();
    let step50_steps: usize = items.iter().map(|e| e.step50_steps).sum();
    let step50_u_bias_sum: f64 = items.iter().map(|e| e.step50_u_signed_err_sum).sum();
    let step50_u_cal_n: usize = items.iter().map(|e| e.step50_u_cal_samples).sum();
    let step50_obs_sum: usize = items.iter().map(|e| e.step50_observe_steps).sum();
    let step50_cobs_sum: usize = items.iter().map(|e| e.step50_careful_obs_steps).sum();
    let req_q_episodes = items.iter().filter(|e| e.req_q_episode).count();
    let premature_byregot_episodes = items
        .iter()
        .filter(|e| e.req_q_episode && e.premature_byregot)
        .count();

    ValOodBucketMetrics {
        label: label.to_string(),
        episodes: n,
        completion_rate: (comp / nf) as f32,
        full_goal_rate: (full / nf) as f32,
        breaks,
        break_rate: (breaks as f64 / nf) as f32,
        timeouts,
        timeout_rate: (timeouts as f64 / nf) as f32,
        mean_steps: (steps_sum as f64 / nf) as f32,
        mean_adv_steps: (adv_sum as f64 / nf) as f32,
        mean_utility: (util_sum / nf) as f32,
        u_raw_mae: if cal_n > 0 {
            (u_err_sum / cal_n as f64) as f32
        } else {
            0.0
        },
        e_steps_mae: if s_cal_n > 0 {
            (s_err_sum / s_cal_n as f64) as f32
        } else {
            0.0
        },
        mean_sims_per_step: if steps_sum > 0 {
            (sims_sum as f64 / steps_sum as f64) as f32
        } else {
            0.0
        },
        mean_ms_per_step: if steps_sum > 0 {
            (solve_us_sum as f64 / (steps_sum as f64 * 1000.0)) as f32
        } else {
            0.0
        },
        step50_steps,
        step50_u_bias: if step50_u_cal_n > 0 {
            (step50_u_bias_sum / step50_u_cal_n as f64) as f32
        } else {
            0.0
        },
        step50_obs_rate: if step50_steps > 0 {
            (step50_obs_sum as f64 / step50_steps as f64) as f32
        } else {
            0.0
        },
        step50_careful_obs_rate: if step50_steps > 0 {
            (step50_cobs_sum as f64 / step50_steps as f64) as f32
        } else {
            0.0
        },
        req_q_episodes,
        premature_byregot_episodes,
        premature_byregot_rate: if req_q_episodes > 0 {
            (premature_byregot_episodes as f64 / req_q_episodes as f64) as f32
        } else {
            0.0
        },
    }
}

/// Aggregate per-episode `val_ood_v1` outcomes into per-bucket and overall summaries.
pub fn aggregate_val_ood_report(outcomes: &[ValOodEpisodeOutcome], wall_secs: f64) -> ValOodReport {
    let all_refs: Vec<&ValOodEpisodeOutcome> = outcomes.iter().collect();
    let overall_label = format!("OVERALL ({VAL_OOD_V1_TOTAL_EPISODES})");
    let overall = aggregate_slice(&overall_label, &all_refs);
    let mut buckets = Vec::with_capacity(ValOodBucket::ALL.len());
    for b in ValOodBucket::ALL {
        let sub: Vec<&ValOodEpisodeOutcome> = outcomes.iter().filter(|e| e.bucket == b).collect();
        buckets.push(aggregate_slice(b.label(), &sub));
    }
    let total_sims: u64 = outcomes.iter().map(|e| e.sims_total).sum();
    let sims_per_sec = if wall_secs > 1e-6 {
        total_sims as f64 / wall_secs
    } else {
        0.0
    };
    let peak_rss_mib = read_peak_rss_mib();
    let mut sorted_outcomes = outcomes.to_vec();
    sorted_outcomes.sort_by_key(|o| o.case_index);
    ValOodReport {
        overall,
        buckets,
        total_sims,
        wall_secs,
        sims_per_sec,
        peak_rss_mib,
        outcomes: sorted_outcomes,
    }
}

impl ValOodReport {
    /// Render a readable per-bucket summary table (completion / full-goal / breaks / timeouts /
    /// steps / utility / ms/step / U_MAE / S_MAE / step>=50 bias & Observe / premature Byregot).
    pub fn format_table(&self) -> String {
        let mut s = String::new();
        let _ = writeln!(
            s,
            "{:<30} | {:>4} | {:>7} | {:>7} | {:>3} | {:>3} | {:>6} | {:>7} | {:>6} | {:>7} | {:>6} | {:>7} | {:>7} | {:>6}",
            "Bucket",
            "Eps",
            "Comp%",
            "Full%",
            "Brk",
            "TO",
            "Steps",
            "Util",
            "ms/st",
            "U_MAE",
            "S_MAE",
            "s50Bias",
            "s50Obs%",
            "PreByr"
        );
        let _ = writeln!(s, "{}", "-".repeat(144));
        for b in &self.buckets {
            let _ = writeln!(
                s,
                "{:<30} | {:>4} | {:>6.2}% | {:>6.2}% | {:>3} | {:>3} | {:>6.2} | {:>7.4} | {:>6.2} | {:>7.4} | {:>6.2} | {:>+7.4} | {:>6.2}% | {:>2}/{:<3}",
                b.label,
                b.episodes,
                b.completion_rate * 100.0,
                b.full_goal_rate * 100.0,
                b.breaks,
                b.timeouts,
                b.mean_steps,
                b.mean_utility,
                b.mean_ms_per_step,
                b.u_raw_mae,
                b.e_steps_mae,
                b.step50_u_bias,
                b.step50_obs_rate * 100.0,
                b.premature_byregot_episodes,
                b.req_q_episodes,
            );
        }
        let _ = writeln!(s, "{}", "-".repeat(144));
        let o = &self.overall;
        let _ = writeln!(
            s,
            "{:<30} | {:>4} | {:>6.2}% | {:>6.2}% | {:>3} | {:>3} | {:>6.2} | {:>7.4} | {:>6.2} | {:>7.4} | {:>6.2} | {:>+7.4} | {:>6.2}% | {:>2}/{:<3}",
            o.label,
            o.episodes,
            o.completion_rate * 100.0,
            o.full_goal_rate * 100.0,
            o.breaks,
            o.timeouts,
            o.mean_steps,
            o.mean_utility,
            o.mean_ms_per_step,
            o.u_raw_mae,
            o.e_steps_mae,
            o.step50_u_bias,
            o.step50_obs_rate * 100.0,
            o.premature_byregot_episodes,
            o.req_q_episodes,
        );
        let _ = writeln!(
            s,
            "Total sims: {} | Wall: {:.2}s | Throughput: {:.0} sims/s | Peak RSS: {:.2} MiB",
            self.total_sims, self.wall_secs, self.sims_per_sec, self.peak_rss_mib
        );
        s
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;
    use crate::curriculum_v1::{is_spec_val_ood_v1_reserved, sample_curriculum_v1_task};

    #[test]
    fn val_ood_v1_exact_530_counts_zero_leakage_and_100pct_deterministic() {
        let suite_a = build_frozen_val_ood_v1();
        let suite_b = build_frozen_val_ood_v1();
        assert_eq!(suite_a.len(), VAL_OOD_V1_TOTAL_EPISODES);
        assert_eq!(suite_b.len(), VAL_OOD_V1_TOTAL_EPISODES);

        // 100% deterministic reproducibility check
        for (a, b) in suite_a.iter().zip(suite_b.iter()) {
            assert_eq!(a.case_index, b.case_index);
            assert_eq!(a.bucket, b.bucket);
            assert_eq!(a.pair_id, b.pair_id);
            assert_eq!(a.episode_seed, b.episode_seed);
            assert_eq!(a.task.spec.recipe_id, b.task.spec.recipe_id);
            assert_eq!(a.task.spec.recipe_level, b.task.spec.recipe_level);
            assert_eq!(a.task.spec.max_progress, b.task.spec.max_progress);
            assert_eq!(a.task.spec.max_quality, b.task.spec.max_quality);
            assert_eq!(a.task.spec.max_durability, b.task.spec.max_durability);
            assert_eq!(a.task.spec.max_cp, b.task.spec.max_cp);
            assert_eq!(a.task.quality_tiers, b.task.quality_tiers);
            assert_eq!(a.task.utility_weights, b.task.utility_weights);
            assert_eq!(a.task.step_cost_u.to_bits(), b.task.step_cost_u.to_bits());
        }

        // Exact per-bucket counts
        for bucket in ValOodBucket::ALL {
            let cnt = suite_a.iter().filter(|c| c.bucket == bucket).count();
            assert_eq!(
                cnt,
                bucket.expected_count(),
                "bucket {:?} expected {} got {}",
                bucket,
                bucket.expected_count(),
                cnt
            );
        }

        // Strict 0 intersection with 56-recipe benchmark AND training Wing A+B recipe IDs & 4-tuples
        let mut val_recipe_ids = HashSet::new();
        let mut val_keys = HashSet::new();
        let mut b1_keys = HashSet::new();
        let mut b2_keys = HashSet::new();
        for c in &suite_a {
            let s = &c.task.spec;
            assert!(
                !is_spec_bench56_holdout(s),
                "val_ood_v1 leaked BENCH56 on case {}: id={:?} key=({}, {}, {}, {})",
                c.case_index,
                s.recipe_id,
                s.recipe_level,
                s.max_progress,
                s.max_quality,
                s.max_durability
            );
            assert!(
                is_spec_val_ood_v1_reserved(s),
                "val_ood_v1 case {} not in reserved 4-tuple partition",
                c.case_index
            );
            if c.task.mechanics.trained_eye_eligible {
                assert!(
                    !s.is_expert
                        && s.max_quality > 0
                        && s.job_level >= 80
                        && s.recipe_job_level > 0
                        && s.job_level >= s.recipe_job_level + 10,
                    "inconsistent trained_eye_eligible on case {}",
                    c.case_index
                );
                let init_st = crate::sim::ExpertState::initial(s);
                assert!(
                    crate::sim::ExpertSim::is_legal(
                        &init_st,
                        s,
                        crate::sim::ExpertAction::TrainedEye
                    ),
                    "TrainedEye must be legal on case {}",
                    c.case_index
                );
            }
            assert_eq!(
                s.material_miracle_charges, c.task.mechanics.material_miracle_charges,
                "spec.material_miracle_charges must match mechanics tag on case {}",
                c.case_index
            );
            if s.job_level < 90 {
                assert_eq!(
                    s.stellar_steady_hand_charges, 0,
                    "Lv<90 case {} must not carry SSH charges",
                    c.case_index
                );
                assert_eq!(
                    s.material_miracle_charges, 0,
                    "Lv<90 case {} must not carry MaterialMiracle charges",
                    c.case_index
                );
                assert_eq!(c.task.mechanics.ssh_charges, 0);
                assert_eq!(c.task.mechanics.material_miracle_charges, 0);
            }
            if s.material_miracle_charges > 0 {
                let init_st = crate::sim::ExpertState::initial(s);
                assert!(
                    crate::sim::ExpertSim::is_legal(
                        &init_st,
                        s,
                        crate::sim::ExpertAction::MaterialMiracle
                    ),
                    "MaterialMiracle must be legal on case {}",
                    c.case_index
                );
            }
            if let Some(id) = s.recipe_id {
                val_recipe_ids.insert(id);
            }
            let key4 = (
                s.recipe_level,
                s.max_progress,
                s.max_quality,
                s.max_durability,
            );
            val_keys.insert(key4);
            if c.bucket == ValOodBucket::Lv50To64NoManip {
                b1_keys.insert(key4);
            }
            if c.bucket == ValOodBucket::Lv65To89Historical {
                b2_keys.insert(key4);
            }
        }
        // Bucket 1 and Bucket 2 must contain 60 unique 4-tuples (no repeating the same recipe 12x!)
        assert_eq!(b1_keys.len(), 60, "Bucket 1 must have 60 distinct 4-tuples");
        assert_eq!(b2_keys.len(), 60, "Bucket 2 must have 60 distinct 4-tuples");

        // Verify 0 recipe_id AND 0 (rlvl, P, Q, D) 4-tuple overlap against 10,000 curriculum_v1 tasks
        let mut rng = FastRng::new(0x1234_5678_ABCD_EF01);
        for _ in 0..10_000 {
            let t = sample_curriculum_v1_task(&mut rng);
            let s = &t.spec;
            if let Some(id) = s.recipe_id {
                assert!(
                    !val_recipe_ids.contains(&id),
                    "training recipe_id {id} overlapped with val_ood_v1"
                );
            }
            let key4 = (
                s.recipe_level,
                s.max_progress,
                s.max_quality,
                s.max_durability,
            );
            assert!(
                !val_keys.contains(&key4),
                "training 4-tuple {key4:?} overlapped with val_ood_v1"
            );
        }

        // Verify Bucket 1..11 domain invariants (including Lv90Expert & B4 3-way split)
        let mut lv90_hard_cnt = 0usize;
        for c in &suite_a {
            let s = &c.task.spec;
            match c.bucket {
                ValOodBucket::Lv50To64NoManip => {
                    assert!((50..=64).contains(&s.job_level));
                    assert!(!s.manipulation_unlocked);
                }
                ValOodBucket::Lv65To89Historical => {
                    assert!((65..=89).contains(&s.job_level));
                }
                ValOodBucket::Lv90Expert => {
                    assert_eq!(s.job_level, 90);
                    assert!(s.is_expert);
                    assert_eq!(s.stellar_steady_hand_charges, 0);
                    assert_eq!(s.material_miracle_charges, 0);
                    if c.task.is_hard_step_quality() {
                        lv90_hard_cnt += 1;
                    }
                }
                ValOodBucket::B4RobustPlusSturdy => {
                    assert!(s.is_expert);
                    assert!(s.conditions.prob_of(CraftCondition::Robust) > 1e-6);
                    assert!(s.conditions.prob_of(CraftCondition::Sturdy) > 1e-6);
                    assert!(matches!(s.conditions.source_flag, Some(1459 | 1523)));
                }
                ValOodBucket::B4RobustOnlyPS0 => {
                    assert!(s.is_expert);
                    assert!(s.conditions.prob_of(CraftCondition::Robust) > 1e-6);
                    assert!(s.conditions.prob_of(CraftCondition::Sturdy) <= 1e-6);
                    assert!(matches!(s.conditions.source_flag, Some(1363 | 1491)));
                }
                ValOodBucket::B4NoRobust => {
                    assert!(s.is_expert);
                    assert!(s.conditions.prob_of(CraftCondition::Robust) <= 1e-6);
                }
                ValOodBucket::FragileDurability => {
                    assert!((20..=45).contains(&s.max_durability));
                }
                ValOodBucket::CosmicDualDutyActions => {
                    assert!(
                        c.task.mechanics.ssh_charges > 0
                            || c.task.mechanics.material_miracle_charges > 0
                    );
                    assert_eq!(s.stellar_steady_hand_charges, c.task.mechanics.ssh_charges);
                    assert_eq!(
                        s.material_miracle_charges,
                        c.task.mechanics.material_miracle_charges
                    );
                }
                ValOodBucket::Ext80Lv110 => {
                    assert_eq!(s.job_level, 110);
                    assert!((900..=1150).contains(&s.max_cp));
                    assert!(s.max_durability == 90 || s.max_durability == 100);
                }
                _ => {}
            }
        }
        assert_eq!(
            lv90_hard_cnt, 24,
            "Lv90Expert must include 24 hard-threshold reqQ > 0 cases"
        );
        // Synthetic Lv90 expert upper tail must stay inside real 6.x solvable envelope (tq <= 82.5)
        for c in suite_a
            .iter()
            .filter(|c| c.bucket == ValOodBucket::Lv90Expert)
        {
            if c.task.wing == crate::curriculum_v1::CurriculumWing::WingBSynthetic {
                let tq = c.task.spec.max_quality as f32 / c.task.spec.base_quality.max(1) as f32;
                assert!(
                    (54.0..=82.5).contains(&tq),
                    "Lv90Expert synthetic tq={tq:.2} out of calibrated 6.x envelope [54.0, 82.5]"
                );
            }
        }

        // Verify Bucket 7 has 30 paired same-seed contrast episodes
        let b7: Vec<&ValOodCase> = suite_a
            .iter()
            .filter(|c| c.bucket == ValOodBucket::MultiTierVsTopTierElasticity)
            .collect();
        assert_eq!(b7.len(), 60);
        for pair in 0..30usize {
            let a = b7[pair * 2];
            let b = b7[pair * 2 + 1];
            assert_eq!(a.pair_id, Some(pair as u16));
            assert_eq!(b.pair_id, Some(pair as u16));
            assert_eq!(a.episode_seed, b.episode_seed);
            assert_eq!(a.task.spec.max_progress, b.task.spec.max_progress);
            assert_eq!(a.task.spec.max_quality, b.task.spec.max_quality);
        }
    }

    #[test]
    fn val_ood_report_aggregation_and_formatting() {
        let outcomes = vec![
            ValOodEpisodeOutcome {
                case_index: 0,
                bucket: ValOodBucket::Lv90Expert,
                completed: true,
                broken: false,
                truncated: false,
                full_goal: true,
                utility: 1.0,
                steps: 14,
                adv_steps: 14,
                sims_total: 1400,
                elapsed_us: 1000,
                solve_elapsed_us: 14_000,
                u_raw_abs_err_sum: 1.4,
                e_steps_abs_err_sum: 28.0,
                cal_samples: 14,
                e_steps_cal_samples: 14,
                step50_steps: 0,
                step50_u_signed_err_sum: 0.0,
                step50_u_cal_samples: 0,
                step50_observe_steps: 0,
                step50_careful_obs_steps: 0,
                req_q_episode: true,
                premature_byregot: false,
            },
            ValOodEpisodeOutcome {
                case_index: 1,
                bucket: ValOodBucket::Lv90Expert,
                completed: false,
                broken: true,
                truncated: false,
                full_goal: false,
                utility: 0.0,
                steps: 55,
                adv_steps: 52,
                sims_total: 5500,
                elapsed_us: 2000,
                solve_elapsed_us: 110_000,
                u_raw_abs_err_sum: 11.0,
                e_steps_abs_err_sum: 55.0,
                cal_samples: 55,
                e_steps_cal_samples: 55,
                step50_steps: 5,
                step50_u_signed_err_sum: 1.25,
                step50_u_cal_samples: 5,
                step50_observe_steps: 2,
                step50_careful_obs_steps: 1,
                req_q_episode: true,
                premature_byregot: true,
            },
            ValOodEpisodeOutcome {
                case_index: 2,
                bucket: ValOodBucket::Ext80Lv110,
                completed: false,
                broken: false,
                truncated: true,
                full_goal: false,
                utility: 0.0,
                steps: 85,
                adv_steps: 80,
                sims_total: 8500,
                elapsed_us: 3000,
                solve_elapsed_us: 170_000,
                u_raw_abs_err_sum: 17.0,
                e_steps_abs_err_sum: 85.0,
                cal_samples: 85,
                e_steps_cal_samples: 85,
                step50_steps: 35,
                step50_u_signed_err_sum: 3.5,
                step50_u_cal_samples: 35,
                step50_observe_steps: 7,
                step50_careful_obs_steps: 0,
                req_q_episode: false,
                premature_byregot: false,
            },
        ];
        let rep = aggregate_val_ood_report(&outcomes, 0.5);
        assert_eq!(rep.overall.episodes, 3);
        assert_eq!(rep.overall.breaks, 1);
        assert_eq!(rep.overall.timeouts, 1);
        assert!((rep.overall.break_rate - 1.0 / 3.0).abs() < 1e-5);
        assert!((rep.overall.timeout_rate - 1.0 / 3.0).abs() < 1e-5);
        // solve_elapsed_us_sum = 294_000 us over 154 steps => 1.90909 ms/step
        assert!((rep.overall.mean_ms_per_step - (294.0 / 154.0)).abs() < 1e-4);
        assert_eq!(rep.overall.step50_steps, 40);
        assert!((rep.overall.step50_u_bias - (4.75 / 40.0)).abs() < 1e-5);
        assert!((rep.overall.step50_obs_rate - (9.0 / 40.0)).abs() < 1e-5);
        assert!((rep.overall.step50_careful_obs_rate - (1.0 / 40.0)).abs() < 1e-5);
        assert_eq!(rep.overall.req_q_episodes, 2);
        assert_eq!(rep.overall.premature_byregot_episodes, 1);
        assert!((rep.overall.premature_byregot_rate - 0.5).abs() < 1e-5);
        assert_eq!(rep.total_sims, 15_400);
        #[cfg(target_os = "linux")]
        assert!(rep.peak_rss_mib > 0.0);
        let table = rep.format_table();
        assert!(table.contains("OVERALL (530)"));
        assert!(table.contains("Peak RSS:"));
        assert!(table.contains("PreByr"));
    }
}
