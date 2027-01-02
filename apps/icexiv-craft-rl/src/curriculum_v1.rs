#![forbid(unsafe_code)]

//! Strict zero-leakage 2.0–8.0+ universal procedural curriculum generator (`curriculum_v1`).
//!
//! ## Anti-Leakage Guarantee
//! - Static constant holdout tables [`BENCH56_HOLDOUT_RECIPE_IDS`] (all 56 benchmark `recipe_id`s
//!   plus all 8 DoH job Waterway 7.55 equivalents `38246..=38253`) and [`BENCH56_HOLDOUT_KEYS`]
//!   (all 55 unique `(rlvl, max_progress, max_quality, max_durability)` 4-tuples from the 56-recipe
//!   2.0–7.55 benchmark) are compiled directly into the binary.
//! - [`is_bench56_holdout`] intercepts BOTH Wing A (real EXD recipes from embedded `recipes.icexiv.gz`)
//!   and Wing B (procedural synthesis), guaranteeing **strictly 0** overlap with the 56-recipe
//!   benchmark across `recipe_id` and `(rlvl, P, Q, D)`.
//! - Train EXD/Synthetic vs `val_ood_v1` are partitioned strictly by canonical 4-tuple hash
//!   [`is_val_ood_v1_reserved_key`] so all 8 DoH jobs sharing a `(rlvl, P, Q, D)` tuple stay on
//!   the exact same side of the Train/Val boundary (strictly 0 cross-boundary 4-tuple leakage).

use std::collections::HashSet;
use std::sync::OnceLock;

use craft_session::recipe_db::{RecipeDatabase, RecipeRecord};
use serde::{Deserialize, Serialize};

use crate::features::UtilityWeights;
use crate::puct::sample_gamma;
use crate::rng::FastRng;
use crate::sim::{
    CalibratedOrbModel, ConditionWeights, CraftCondition, EXPERT_RLVL_CONDITIONS_FLAGS,
    ExpertRecipeSpec, OrbTransitionModel, RecipeMatchSource, STANDARD_CONDITIONS_FLAG,
    conditions_flag_for_rlvl,
};
use crate::universal::{perturb_conditions_dirichlet, standard_conditions_for_level};

/// Sorted static blacklist of all benchmark `recipe_id`s from
/// `craft-solver-bench/dataset/recipes_2x_to_7x.json` (45 single-craft) +
/// `craft-solver-bench/dataset/cosmic_missions_7x.json` (10 WKSMissionUnit missions / 14 recipes) +
/// legacy 56/57th recipe (`37986`, `flag=1491`) + all 8 DoH job Waterway 7.55 equivalents
/// (`38246..=38253`), totaling `71` unique recipe IDs.
pub const BENCH56_HOLDOUT_RECIPE_IDS: &[u32] = &[
    1395, 1436, 1506, 3498, 3558, 4376, 5166, 6118, 30266, 30887, 30977, 31095, 31165, 31347,
    31866, 31987, 32339, 32555, 33073, 33379, 33753, 33801, 34415, 34473, 34481, 34603, 34611,
    34619, 34800, 35026, 35409, 35491, 35499, 35608, 35683, 35691, 35699, 35829, 35830, 35959,
    36088, 36193, 36205, 36206, 36227, 36992, 36999, 37002, 37005, 37006, 37430, 37520, 37526,
    37527, 37530, 37531, 37834, 37984, 37986, 38198, 38199, 38200, 38243, 38246, 38247, 38248,
    38249, 38250, 38251, 38252, 38253,
];

/// Sorted static blacklist of all `(rlvl, max_progress, max_quality, max_durability)` 4-tuples
/// present across the 45-recipe single-craft benchmark, 14-recipe cosmic exploration mission
/// benchmark, and legacy 56/57th benchmark (`63` unique tuples).
pub const BENCH56_HOLDOUT_KEYS: &[(u16, u32, u32, u16)] = &[
    (50, 180, 2000, 80),
    (55, 210, 2200, 80),
    (70, 250, 2500, 80),
    (90, 420, 2750, 80),
    (110, 480, 2900, 80),
    (150, 580, 2700, 70),
    (160, 660, 2800, 70),
    (180, 740, 2900, 70),
    (210, 880, 3300, 70),
    (220, 900, 3390, 70),
    (250, 1000, 3800, 70),
    (290, 1080, 3600, 80),
    (300, 1140, 4200, 70),
    (320, 1200, 4800, 70),
    (350, 1350, 5200, 70),
    (380, 1500, 6100, 70),
    (430, 1780, 4600, 80),
    (450, 2050, 7900, 70),
    (480, 2800, 8500, 70),
    (481, 3856, 12323, 60),
    (510, 3600, 9500, 70),
    (511, 4672, 15656, 50),
    (513, 5059, 15474, 55),
    (514, 5077, 14321, 55),
    (515, 5095, 14854, 55),
    (516, 5470, 16156, 60),
    (560, 3500, 7200, 80),
    (580, 3900, 10920, 70),
    (580, 3900, 11154, 60),
    (610, 5060, 12628, 70),
    (621, 7920, 17240, 60),
    (625, 5280, 13050, 60),
    (640, 6600, 14040, 70),
    (642, 6600, 15368, 60),
    (643, 7040, 16308, 60),
    (644, 9240, 20066, 70),
    (690, 6600, 12000, 80),
    (701, 8500, 14000, 80),
    (710, 7500, 16500, 70),
    (720, 8050, 17600, 70),
    (723, 4200, 14600, 65),
    (728, 9700, 17300, 70),
    (740, 9000, 18700, 70),
    (742, 4700, 14900, 20),
    (743, 9500, 24000, 60),
    (748, 11400, 29800, 70),
    (750, 10080, 19000, 70),
    (751, 7200, 24100, 80),
    (753, 10200, 27900, 55),
    (755, 8900, 23000, 40),
    (755, 12000, 32300, 65),
    (757, 7500, 21000, 35),
    (757, 9800, 27900, 50),
    (759, 9000, 23000, 50),
    (759, 12500, 33500, 70),
    (770, 5622, 14204, 35),
    (770, 10040, 21200, 70),
    (771, 7600, 21100, 55),
    (772, 7700, 26000, 50),
    (773, 7800, 25100, 60),
    (774, 6900, 22100, 45),
    (775, 7400, 26300, 80),
    (776, 11250, 31520, 60),
];

/// Full durability coverage pool across 2.0–8.0+ (including fragile D20–D35 and 8.0 D90–D100).
pub const CURRICULUM_DURABILITY_POOL: &[u16] =
    &[20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 80, 90, 100];

/// Returns `true` if `recipe_id` OR `(rlvl, max_progress, max_quality, max_durability)` matches
/// any of the 56 benchmark holdout recipes or their same-parameter equivalents.
#[inline]
pub fn is_bench56_holdout(
    recipe_id: Option<u32>,
    rlvl: u16,
    max_progress: u32,
    max_quality: u32,
    max_durability: u16,
) -> bool {
    if let Some(id) = recipe_id
        && BENCH56_HOLDOUT_RECIPE_IDS.binary_search(&id).is_ok()
    {
        return true;
    }
    BENCH56_HOLDOUT_KEYS
        .binary_search(&(rlvl, max_progress, max_quality, max_durability))
        .is_ok()
}

/// Convenience holdout interceptor directly on an [`ExpertRecipeSpec`].
#[inline]
pub fn is_spec_bench56_holdout(spec: &ExpertRecipeSpec) -> bool {
    is_bench56_holdout(
        spec.recipe_id,
        spec.recipe_level,
        spec.max_progress,
        spec.max_quality,
        spec.max_durability,
    )
}

/// Deterministic canonical 4-tuple partition separating `val_ood_v1` (`true`) from `curriculum_v1`
/// (`false`).
///
/// Because FFXIV's 8 DoH jobs share identical `(rlvl, max_progress, max_quality, max_durability)`
/// 4-tuples, partitioning strictly by canonical 4-tuple hash guarantees that all 8 job variants
/// of a recipe stay on the same side of the Train/Val split with **0** cross-boundary 4-tuple
/// leakage (both for real EXD and procedural synthesis).
#[inline]
pub const fn is_val_ood_v1_reserved_key(
    rlvl: u16,
    max_progress: u32,
    max_quality: u32,
    max_durability: u16,
) -> bool {
    let mut h: u64 = 0x517C_C1B7_2722_0A95;
    h ^= rlvl as u64;
    h = h.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h ^= max_progress as u64;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= max_quality as u64;
    h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= max_durability as u64;
    h ^= h >> 33;
    h = h.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    h ^= h >> 33;
    (h % 13) == 5
}

/// Convenience helper checking whether an [`ExpertRecipeSpec`]'s canonical 4-tuple belongs to
/// the `val_ood_v1` partition.
#[inline]
pub fn is_spec_val_ood_v1_reserved(spec: &ExpertRecipeSpec) -> bool {
    is_val_ood_v1_reserved_key(
        spec.recipe_level,
        spec.max_progress,
        spec.max_quality,
        spec.max_durability,
    )
}

/// Level-tier stratification of `curriculum_v1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LevelTier {
    /// 12%: Lv50–64 (`manipulation_unlocked = false`, includes no MuscleMemory/CarefulSynthesis)
    Lv50To64,
    /// 10%: Lv65–79
    Lv65To79,
    /// 18%: Lv80–90 (closes 5.x/5.51 Lv80 blind spot & covers EW Lv90)
    Lv80To90,
    /// 52%: Lv91–100 (DT endgame, experts, cosmic exploration, standard 4-ball)
    Lv91To100,
    /// 8%: 8.0 numeric extrapolation (`Lv110`, `CP 850–1150`, `D90–D100`)
    Ext80Lv110,
}

/// Task source wing (`WingAExd` = 45% real non-holdout EXD, `WingBSynthetic` = 55% procedural).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CurriculumWing {
    WingAExd,
    WingBSynthetic,
}

/// Utility regime sampled from the 5 corners + Dirichlet interior of `Delta^3`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum UtilityCorner {
    PureCompletion,
    StandardHq,
    HardThreshold,
    MultiTier,
    TopTier,
    DirichletInterior,
}

/// Clean mechanic-tag extension struct reserved for M1 38-action integration
/// (`MaterialMiracle`, `FinalAppraisal`, `TrainedEye`) alongside active sim flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct MechanicTags {
    /// Cosmic Stellar Steady Hand charges (`0` or `1..=4`; ~14% nonzero across curriculum).
    pub ssh_charges: u8,
    /// Cosmic Material Miracle charges (`0` or `1..=4`; ~14% nonzero; reserved for M1 38-action sim).
    pub material_miracle_charges: u8,
    /// Final Appraisal trigger/boundary scenario (~8% across curriculum; reserved for M1 38-action sim).
    pub final_appraisal_scenario: bool,
    /// Trained Eye over-leveled non-expert scenario (~4% across curriculum; reserved for M1 38-action sim).
    pub trained_eye_eligible: bool,
    /// Splendorous / Cosmic mainhand `1.75x` Good bonus (45% random).
    pub splendorous_good_bonus: bool,
    /// Specialist soul crystal enabled (45% random).
    pub specialist: bool,
}

/// Complete task produced by `curriculum_v1` (and consumed by `val_ood_v1` / `actor_v1`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CurriculumTaskV1 {
    pub spec: ExpertRecipeSpec,
    pub quality_tiers: [u32; 3],
    pub utility_weights: UtilityWeights,
    pub step_cost_u: f32,
    pub horizon_limit: Option<u16>,
    pub mechanics: MechanicTags,
    pub wing: CurriculumWing,
    pub level_tier: LevelTier,
    pub utility_corner: UtilityCorner,
}

impl CurriculumTaskV1 {
    #[inline]
    pub fn terminal_utility(&self, state: &crate::sim::ExpertState) -> f32 {
        crate::features::unified_terminal_reward(
            state,
            &self.spec,
            self.quality_tiers,
            self.utility_weights,
        )
    }

    #[inline]
    pub fn reached_full_goal(&self, state: &crate::sim::ExpertState) -> bool {
        if !state.is_completed(&self.spec) {
            return false;
        }
        let goal_q = self
            .utility_weights
            .effective_max_quality_goal(&self.spec, self.quality_tiers);
        state.quality >= goal_q
    }

    /// True when this task is a pure hard-threshold / TopTier step-function task
    /// (`w = (0, 0, 0, 1)` with positive quality goal; covers both `HardThreshold` and `TopTier`).
    #[inline]
    pub fn is_hard_step_quality(&self) -> bool {
        self.utility_weights.w_hq < 1e-5
            && self.utility_weights.w_tiers[0] < 1e-5
            && self.utility_weights.w_tiers[1] < 1e-5
            && self.utility_weights.w_tiers[2] > 1e-5
            && self
                .utility_weights
                .effective_max_quality_goal(&self.spec, self.quality_tiers)
                > 0
    }

    /// True when this task is a pure step-function (no continuous HQ) with positive quality goal.
    #[inline]
    pub fn is_pure_step_quality(&self) -> bool {
        self.utility_weights.w_hq < 1e-5
            && self
                .utility_weights
                .effective_max_quality_goal(&self.spec, self.quality_tiers)
                > 0
    }

    #[inline]
    pub fn quality_goal(&self) -> u32 {
        self.utility_weights
            .effective_max_quality_goal(&self.spec, self.quality_tiers)
    }
}

#[derive(Debug, Clone)]
pub(crate) struct CleanCatalogEntry {
    pub recipe_id: u32,
    pub recipe: RecipeRecord,
    pub name_cn: String,
    pub rlvl_job_level: u8,
    pub max_quality: u32,
    pub conditions_flag: Option<u16>,
}

/// Zero-leakage stratified catalog of real EXD recipes (excludes all 56 benchmark holdout IDs &
/// `(rlvl, P, Q, D)` 4-tuples, and partitions Train EXD vs Val EXD strictly by canonical 4-tuple
/// hash so zero 4-tuples cross the Train/Val boundary).
pub(crate) struct CleanExdCatalog {
    pub train_lv50_64: Vec<CleanCatalogEntry>,
    pub train_lv65_79: Vec<CleanCatalogEntry>,
    pub train_lv80_90: Vec<CleanCatalogEntry>,
    pub train_lv80_89_expert: Vec<CleanCatalogEntry>,
    pub train_lv90_expert: Vec<CleanCatalogEntry>,
    pub train_lv80_90_expert: Vec<CleanCatalogEntry>,
    pub train_lv91_100: Vec<CleanCatalogEntry>,
    pub train_lv91_100_expert: Vec<CleanCatalogEntry>,
    pub train_lv91_100_cosmic: Vec<CleanCatalogEntry>,
    /// Real non-holdout EXD cosmic/expert recipes with `bit 10 Robust` set and `bit 5 Sturdy`
    /// clear (`flag = 1363 / 1491`, `p_S = 0` pure-Robust -> Sturdy).
    pub train_lv91_100_robust_ps0: Vec<CleanCatalogEntry>,
    pub train_zero_quality: Vec<CleanCatalogEntry>,
    /// Deduplicated by canonical `(rlvl, max_progress, max_quality, max_durability)` 4-tuple.
    pub val_lv50_64: Vec<CleanCatalogEntry>,
    /// Deduplicated by canonical `(rlvl, max_progress, max_quality, max_durability)` 4-tuple.
    pub val_lv65_89_std: Vec<CleanCatalogEntry>,
    /// Deduplicated by canonical `(rlvl, max_progress, max_quality, max_durability)` 4-tuple.
    pub val_lv65_89_expert: Vec<CleanCatalogEntry>,
    /// Deduplicated real unseen Lv90 EXD expert entries in the `val_ood_v1` reserved partition.
    pub val_lv90_expert: Vec<CleanCatalogEntry>,
}

impl CleanExdCatalog {
    pub fn global() -> &'static Self {
        static CATALOG: OnceLock<CleanExdCatalog> = OnceLock::new();
        CATALOG.get_or_init(Self::build)
    }

    fn build() -> Self {
        let mut cat = Self {
            train_lv50_64: Vec::new(),
            train_lv65_79: Vec::new(),
            train_lv80_90: Vec::new(),
            train_lv80_89_expert: Vec::new(),
            train_lv90_expert: Vec::new(),
            train_lv80_90_expert: Vec::new(),
            train_lv91_100: Vec::new(),
            train_lv91_100_expert: Vec::new(),
            train_lv91_100_cosmic: Vec::new(),
            train_lv91_100_robust_ps0: Vec::new(),
            train_zero_quality: Vec::new(),
            val_lv50_64: Vec::new(),
            val_lv65_89_std: Vec::new(),
            val_lv65_89_expert: Vec::new(),
            val_lv90_expert: Vec::new(),
        };
        let mut seen_val_keys: HashSet<(u16, u32, u32, u16)> = HashSet::new();

        let db = RecipeDatabase::global();
        for &r in db.recipes() {
            let (eff_rlvl, base_dur) = if r.max_level_scaling != 0 {
                let lv = r.max_level_scaling.min(100);
                let Some(rlvl_id) = db.level_adjust(lv) else {
                    continue;
                };
                (rlvl_id, 80u16)
            } else {
                let Some(rr) = db.rlvl(r.recipe_level) else {
                    continue;
                };
                (r.recipe_level, rr.max_durability)
            };
            let Some(rr) = db.rlvl(eff_rlvl) else {
                continue;
            };
            let max_progress = rr.max_progress * u32::from(r.progress_factor) / 100;
            let max_quality = rr.max_quality * u32::from(r.quality_factor) / 100;
            let max_durability =
                (u32::from(base_dur) * u32::from(r.durability_factor) / 100) as u16;
            if max_progress == 0 || max_durability < 20 {
                continue;
            }
            if is_bench56_holdout(
                Some(r.id),
                eff_rlvl,
                max_progress,
                max_quality,
                max_durability,
            ) {
                continue;
            }
            if rr.job_level < 50 {
                continue;
            }

            let name_cn = db.item_name(r.item_id).unwrap_or("配方").to_string();
            let conditions_flag = (rr.conditions_flag != 0 && rr.conditions_flag != 15)
                .then_some(rr.conditions_flag)
                .or_else(|| conditions_flag_for_rlvl(eff_rlvl));

            let entry = CleanCatalogEntry {
                recipe_id: r.id,
                recipe: r,
                name_cn,
                rlvl_job_level: rr.job_level,
                max_quality,
                conditions_flag,
            };

            let key = (eff_rlvl, max_progress, max_quality, max_durability);
            if is_val_ood_v1_reserved_key(eff_rlvl, max_progress, max_quality, max_durability) {
                // Keep at most one representative per canonical 4-tuple for Val EXD diversity
                if seen_val_keys.insert(key) {
                    if rr.job_level <= 64 {
                        cat.val_lv50_64.push(entry);
                    } else if rr.job_level <= 89 {
                        if r.is_expert {
                            cat.val_lv65_89_expert.push(entry);
                        } else {
                            cat.val_lv65_89_std.push(entry);
                        }
                    } else if rr.job_level == 90 && r.is_expert {
                        cat.val_lv90_expert.push(entry);
                    }
                }
                continue;
            }

            if max_quality == 0 {
                cat.train_zero_quality.push(entry.clone());
            }
            match rr.job_level {
                50..=64 => cat.train_lv50_64.push(entry),
                65..=79 => cat.train_lv65_79.push(entry),
                80..=90 => {
                    if r.is_expert {
                        if rr.job_level == 90 {
                            cat.train_lv90_expert.push(entry.clone());
                        } else {
                            cat.train_lv80_89_expert.push(entry.clone());
                        }
                        cat.train_lv80_90_expert.push(entry.clone());
                    }
                    cat.train_lv80_90.push(entry);
                }
                _ => {
                    let is_robust_ps0 = conditions_flag
                        .is_some_and(|f| (f & (1 << 10)) != 0 && (f & (1 << 5)) == 0);
                    if is_robust_ps0 {
                        cat.train_lv91_100_robust_ps0.push(entry.clone());
                    }
                    if r.is_cosmic {
                        cat.train_lv91_100_cosmic.push(entry.clone());
                    }
                    if r.is_expert {
                        cat.train_lv91_100_expert.push(entry.clone());
                    }
                    cat.train_lv91_100.push(entry);
                }
            }
        }

        cat
    }
}

/// Sample a `StandardMarkov` (Community 71/25/4, 76/20/4, CN Live 86/12/2, + Dirichlet) or
/// `LegacyIid` 4-ball condition distribution.
pub fn sample_standard_orb_dynamics(
    job_level: u8,
    recipe_level: u16,
    rng: &mut FastRng,
) -> ConditionWeights {
    let roll = rng.next_f32();
    let cal = CalibratedOrbModel::cn_live_755();
    let base = if roll < 0.30 {
        // Community 71/25/4 (Lv>=63) or 76/20/4 (Lv<63) wrapped in exact StandardMarkov
        let raw = if job_level >= 63 {
            [0.71f32, 0.25, 0.04]
        } else {
            [0.76f32, 0.20, 0.04]
        };
        let marg = 1.0 + raw[1] + raw[2];
        ConditionWeights {
            entries: vec![
                (CraftCondition::Normal, 1.0 / marg),
                (CraftCondition::Good, raw[1] / marg),
                (CraftCondition::Excellent, raw[2] / marg),
            ],
            transition_model: OrbTransitionModel::StandardMarkov {
                from_normal: vec![
                    (CraftCondition::Normal, raw[0]),
                    (CraftCondition::Good, raw[1]),
                    (CraftCondition::Excellent, raw[2]),
                ],
            },
            source_flag: Some(STANDARD_CONDITIONS_FLAG),
        }
    } else if roll < 0.62 {
        // CN Live 86/12/2 (for endgame) / calibrated StandardMarkov
        let eff_rlvl = if job_level >= 90 {
            recipe_level.max(560)
        } else {
            recipe_level
        };
        ConditionWeights::calibrated_standard_for_level(job_level, eff_rlvl, &cal)
    } else if roll < 0.84 {
        // Explicitly test CN 86/12/2 StandardMarkov with Dirichlet perturbation
        let raw = match rng.gen_usize(3) {
            0 => [0.86f32, 0.12, 0.02],
            1 => [0.71f32, 0.25, 0.04],
            _ => [0.76f32, 0.20, 0.04],
        };
        let marg = 1.0 + raw[1] + raw[2];
        let base_mk = ConditionWeights {
            entries: vec![
                (CraftCondition::Normal, 1.0 / marg),
                (CraftCondition::Good, raw[1] / marg),
                (CraftCondition::Excellent, raw[2] / marg),
            ],
            transition_model: OrbTransitionModel::StandardMarkov {
                from_normal: vec![
                    (CraftCondition::Normal, raw[0]),
                    (CraftCondition::Good, raw[1]),
                    (CraftCondition::Excellent, raw[2]),
                ],
            },
            source_flag: Some(STANDARD_CONDITIONS_FLAG),
        };
        return perturb_conditions_dirichlet(&base_mk, rng.gen_range_f32(8.0, 32.0), 0.50, rng);
    } else {
        // LegacyIid 4-ball (optionally Dirichlet perturbed)
        let base_iid = standard_conditions_for_level(job_level);
        return if rng.next_f32() < 0.50 {
            base_iid
        } else {
            perturb_conditions_dirichlet(&base_iid, rng.gen_range_f32(10.0, 30.0), 0.50, rng)
        };
    };

    if rng.next_f32() < 0.40 {
        perturb_conditions_dirichlet(&base, rng.gen_range_f32(10.0, 36.0), 0.50, rng)
    } else {
        base
    }
}

/// Sample a continuous 11-state expert distribution with explicit `(Sturdy, Robust)` fresh weights
/// over diverse non-sturdy expert condition pools (never hardcoded to a single flag like `1523`).
///
/// Strictly supports BOTH `Robust+Sturdy` (`p_S > 0, p_R > 0`, e.g. `1459 / 1523`) AND
/// `RobustOnly_pS0` (`p_S == 0, p_R > 0`, e.g. `1363 / 1491` cosmic experts where bit 5 is 0
/// and `Sturdy` arises solely from deterministic `Robust -> Sturdy`).
pub fn sample_continuous_robust_orb_dynamics(
    source_flag: Option<u16>,
    rng: &mut FastRng,
) -> ConditionWeights {
    const NON_STURDY_POOL: [CraftCondition; 6] = [
        CraftCondition::Good,
        CraftCondition::Centered,
        CraftCondition::Pliant,
        CraftCondition::Malleable,
        CraftCondition::Primed,
        CraftCondition::GoodOmen,
    ];

    let has_sturdy_bit = match source_flag {
        Some(f) => (f & (1 << 5)) != 0,
        None => rng.next_f32() >= 0.40,
    };
    let (p_sturdy_fresh, p_robust_fresh) = if has_sturdy_bit {
        (rng.gen_range_f32(0.03, 0.19), rng.gen_range_f32(0.04, 0.17))
    } else {
        (0.0, rng.gen_range_f32(0.06, 0.22))
    };
    let rem = (1.0 - p_sturdy_fresh - p_robust_fresh).max(0.45);

    let mut chosen = Vec::with_capacity(9);
    if let Some(flag) = source_flag {
        const BITS: &[(u16, CraftCondition, f32)] = &[
            (1 << 1, CraftCondition::Good, 0.13),
            (1 << 4, CraftCondition::Centered, 0.13),
            (1 << 6, CraftCondition::Pliant, 0.13),
            (1 << 7, CraftCondition::Malleable, 0.11),
            (1 << 8, CraftCondition::Primed, 0.12),
            (1 << 9, CraftCondition::GoodOmen, 0.10),
        ];
        chosen.push((CraftCondition::Normal, rng.gen_range_f32(0.14, 0.30)));
        for &(bit, cond, base_w) in BITS {
            if flag & bit != 0 {
                let g = sample_gamma((14.0 * base_w).max(0.5), rng).max(0.02);
                chosen.push((cond, g));
            }
        }
    } else {
        let mut idxs = [0usize, 1, 2, 3, 4, 5];
        rng.shuffle(&mut idxs);
        let k = 3 + rng.gen_usize(4); // 3..=6 active special non-sturdy conditions
        chosen.push((CraftCondition::Normal, rng.gen_range_f32(0.14, 0.30)));
        for &idx in &idxs[..k] {
            chosen.push((NON_STURDY_POOL[idx], rng.gen_range_f32(0.06, 0.22)));
        }
    }

    let raw_sum: f32 = chosen.iter().map(|(_, w)| *w).sum::<f32>().max(1e-6);
    for (_, w) in &mut chosen {
        *w = (*w / raw_sum) * rem;
    }
    if p_sturdy_fresh > 1e-6 {
        chosen.push((CraftCondition::Sturdy, p_sturdy_fresh));
    }
    chosen.push((CraftCondition::Robust, p_robust_fresh));

    let mut cw = ConditionWeights::from_entries(chosen);
    cw.source_flag = source_flag;
    cw
}

/// Sample full-spectrum 11-state expert orb dynamics (`LegacyIid` across all EXD flags + sparse
/// masks + Dirichlet, AND continuous 11-state `Robust` covering both `Robust+Sturdy` (`1459/1523`)
/// and `RobustOnly_pS0` (`1363/1491`)).
pub fn sample_expert_orb_dynamics(
    preferred_flag: Option<u16>,
    rng: &mut FastRng,
) -> ConditionWeights {
    sample_expert_orb_dynamics_with_robust_prob(preferred_flag, 0.16, rng)
}

fn sample_expert_orb_dynamics_with_robust_prob(
    preferred_flag: Option<u16>,
    rewrite_robust_prob: f32,
    rng: &mut FastRng,
) -> ConditionWeights {
    // When an EXD recipe carries an authentic bit-10 Robust flag (1363/1491/1459/1523), preserve
    // its exact bitmask support (so p_S=0 recipes like 1363/1491 always stay p_S=0!).
    if let Some(pf) = preferred_flag
        && (pf & (1 << 10)) != 0
    {
        return if rng.next_f32() < 0.55 {
            sample_continuous_robust_orb_dynamics(Some(pf), rng)
        } else {
            let base = ConditionWeights::from_conditions_flag(pf);
            if rng.next_f32() < 0.72 {
                perturb_conditions_dirichlet(&base, rng.gen_range_f32(4.0, 28.0), 0.08, rng)
            } else {
                base
            }
        };
    }

    let is_frozen_val = (rewrite_robust_prob - 0.44).abs() < 1e-6;
    let mode = rng.next_f32();
    if mode < rewrite_robust_prob {
        // Continuous 11-state Robust covering explicit p_S=0 (1363/1491), Robust+Sturdy (1459/1523),
        // and random subsets (40% p_S=0, 60% p_S>0). In training mode (non-frozen-val), EXD pools
        // already supply authentic p_S=0 recipes, so bias synthetic rewrites slightly toward 1459/1523
        // to keep overall p_S=0 in [5.0%, 6.5%] and Robust+Sturdy in [6.5%, 8.0%].
        let (ps0_cut, std_cut) = if is_frozen_val {
            (0.30, 0.60)
        } else {
            (0.15, 0.65)
        };
        let r = rng.next_f32();
        let flag = if r < ps0_cut {
            Some(if rng.next_f32() < 0.50 {
                1363u16
            } else {
                1491u16
            })
        } else if r < std_cut {
            Some(if rng.next_f32() < 0.50 {
                1459u16
            } else {
                1523u16
            })
        } else {
            None
        };
        return sample_continuous_robust_orb_dynamics(flag, rng);
    }

    // Non-Robust expert flags across official EXD flags + sparse random masks + Dirichlet perturbation
    let non_rob_exd_cut = if is_frozen_val {
        0.80
    } else {
        rewrite_robust_prob + 0.643 * (1.0 - rewrite_robust_prob)
    };
    let base = if mode < non_rob_exd_cut {
        let flag = preferred_flag.unwrap_or_else(|| {
            let (_, f) =
                EXPERT_RLVL_CONDITIONS_FLAGS[rng.gen_usize(EXPERT_RLVL_CONDITIONS_FLAGS.len())];
            f & !(1 << 10)
        });
        ConditionWeights::from_conditions_flag(flag)
    } else {
        const POOL: [CraftCondition; 7] = [
            CraftCondition::Good,
            CraftCondition::Centered,
            CraftCondition::Sturdy,
            CraftCondition::Pliant,
            CraftCondition::Malleable,
            CraftCondition::Primed,
            CraftCondition::GoodOmen,
        ];
        let mut idxs = [0usize, 1, 2, 3, 4, 5, 6];
        rng.shuffle(&mut idxs);
        let k = 2 + rng.gen_usize(6); // 2..=7 active special conditions
        let mut entries = Vec::with_capacity(k + 1);
        entries.push((CraftCondition::Normal, rng.gen_range_f32(0.14, 0.38)));
        for &idx in &idxs[..k] {
            entries.push((POOL[idx], rng.gen_range_f32(0.06, 0.26)));
        }
        ConditionWeights::from_entries(entries)
    };

    if rng.next_f32() < 0.72 {
        perturb_conditions_dirichlet(&base, rng.gen_range_f32(4.0, 28.0), 0.08, rng)
    } else {
        base
    }
}

/// Sample utility weights + 3 quality tiers covering all 5 corners + Dirichlet interior of `Delta^3`.
/// For MultiTier and TopTier, strictly 50% sample `Q_3 < Q_max` so early stop-quality is exercised.
pub fn sample_utility_and_tiers(
    max_quality: u32,
    is_expert: bool,
    rng: &mut FastRng,
) -> ([u32; 3], UtilityWeights, UtilityCorner) {
    if max_quality == 0 {
        return (
            [0, 0, 0],
            UtilityWeights::pure_completion(),
            UtilityCorner::PureCompletion,
        );
    }

    let qm = max_quality.max(10);
    let r = rng.next_f32();

    // 1) Pure completion corner (12%)
    if r < 0.12 {
        return (
            [0, 0, 0],
            UtilityWeights::pure_completion(),
            UtilityCorner::PureCompletion,
        );
    }

    // 2) Standard / Continuous HQ corner (24% non-expert, 10% expert)
    let hq_cutoff = if is_expert { 0.22 } else { 0.38 };
    if r < hq_cutoff {
        let w = if rng.next_f32() < 0.65 {
            UtilityWeights::continuous_hq()
        } else {
            UtilityWeights::hq_with_full_bonus(rng.gen_range_f32(0.15, 0.45))
        };
        return ([qm, qm, qm], w, UtilityCorner::StandardHq);
    }

    // 3) Hard threshold corner
    let hard_cutoff = if is_expert { 0.54 } else { 0.50 };
    if r < hard_cutoff {
        let q_req = if rng.next_f32() < 0.25 {
            ((qm as f32 * rng.gen_range_f32(0.82, 0.99)).round() as u32).clamp(1, qm)
        } else {
            qm
        };
        return (
            [q_req, q_req, q_req],
            UtilityWeights::hard_threshold(),
            UtilityCorner::HardThreshold,
        );
    }

    // 4) MultiTier corner (50% Q_3 < Q_max)
    if r < 0.72 {
        let q3 = if rng.next_f32() < 0.50 {
            ((qm as f32 * rng.gen_range_f32(0.75, 0.94)).round() as u32).clamp(3, qm - 1)
        } else {
            qm
        };
        let q1 = ((q3 as f32 * rng.gen_range_f32(0.38, 0.54)).round() as u32).clamp(1, q3 - 2);
        let q2 = ((q3 as f32 * rng.gen_range_f32(0.66, 0.82)).round() as u32).clamp(q1 + 1, q3 - 1);
        let w = UtilityWeights::multi_tier(
            sample_gamma(2.0, rng),
            sample_gamma(2.5, rng),
            sample_gamma(3.8, rng),
        );
        return ([q1, q2, q3], w, UtilityCorner::MultiTier);
    }

    // 5) TopTier corner (w = (0, 0, 0, 1) on multi-tier thresholds; 50% Q_3 < Q_max)
    if r < 0.86 {
        let q3 = if rng.next_f32() < 0.50 {
            ((qm as f32 * rng.gen_range_f32(0.75, 0.94)).round() as u32).clamp(3, qm - 1)
        } else {
            qm
        };
        let q1 = ((q3 as f32 * rng.gen_range_f32(0.38, 0.54)).round() as u32).clamp(1, q3 - 2);
        let q2 = ((q3 as f32 * rng.gen_range_f32(0.66, 0.82)).round() as u32).clamp(q1 + 1, q3 - 1);
        return (
            [q1, q2, q3],
            UtilityWeights::hard_threshold(),
            UtilityCorner::TopTier,
        );
    }

    // 6) Continuous Dirichlet interior of Delta^3
    let q3 = if rng.next_f32() < 0.40 {
        ((qm as f32 * rng.gen_range_f32(0.78, 0.95)).round() as u32).clamp(3, qm - 1)
    } else {
        qm
    };
    let q1 = ((q3 as f32 * rng.gen_range_f32(0.35, 0.52)).round() as u32).clamp(1, q3 - 2);
    let q2 = ((q3 as f32 * rng.gen_range_f32(0.62, 0.80)).round() as u32).clamp(q1 + 1, q3 - 1);
    let w = UtilityWeights::from_array([
        sample_gamma(1.1, rng),
        sample_gamma(1.0, rng),
        sample_gamma(1.0, rng),
        sample_gamma(1.3, rng),
    ]);
    ([q1, q2, q3], w, UtilityCorner::DirichletInterior)
}

fn sample_level_tier(rng: &mut FastRng) -> LevelTier {
    let r = rng.next_f32();
    if r < 0.115 {
        LevelTier::Lv50To64
    } else if r < 0.200 {
        LevelTier::Lv65To79
    } else if r < 0.415 {
        LevelTier::Lv80To90
    } else if r < 0.920 {
        LevelTier::Lv91To100
    } else {
        LevelTier::Ext80Lv110
    }
}

fn sample_durability_for_tier(tier: LevelTier, rng: &mut FastRng) -> u16 {
    if tier == LevelTier::Ext80Lv110 {
        return if rng.next_f32() < 0.50 { 90 } else { 100 };
    }
    let r = rng.next_f32();
    if r < 0.34 {
        // Reinforce fragile durability D20-D35
        const FRAGILE: [u16; 4] = [20, 25, 30, 35];
        FRAGILE[rng.gen_usize(FRAGILE.len())]
    } else if r < 0.86 {
        const MID: [u16; 8] = [40, 45, 50, 55, 60, 65, 70, 80];
        MID[rng.gen_usize(MID.len())]
    } else {
        const HIGH: [u16; 2] = [90, 100];
        HIGH[rng.gen_usize(HIGH.len())]
    }
}

fn sample_mechanics_for_task_inner(
    job_level: u8,
    is_expert: bool,
    max_quality: u32,
    entry_ssh_charges: u8,
    entry_mm_charges: u8,
    compensate_b4_share: bool,
    rng: &mut FastRng,
) -> MechanicTags {
    let splendorous_good_bonus = rng.next_f32() < 0.45;
    let specialist = rng.next_f32() < 0.45;

    // Target ~14% overall SSH and ~14% overall MaterialMiracle across the full curriculum.
    // When `compensate_b4_share` is true (training tasks outside the ~18% Bucket-4 + ~8% TopTier
    // slices where SSH/MM=0), raise the conditional probability on remaining Lv90+ tasks.
    let ssh_prob = if compensate_b4_share { 0.39 } else { 0.21 };
    let mm_prob = if compensate_b4_share { 0.40 } else { 0.22 };
    let ssh_charges = if entry_ssh_charges > 0 && job_level >= 90 {
        entry_ssh_charges.min(4)
    } else if job_level >= 90 && rng.next_f32() < ssh_prob {
        (1 + rng.gen_usize(4)) as u8
    } else {
        0
    };
    let material_miracle_charges = if entry_mm_charges > 0 && job_level >= 90 {
        entry_mm_charges.min(4)
    } else if job_level >= 90 && rng.next_f32() < mm_prob {
        (1 + rng.gen_usize(4)) as u8
    } else {
        0
    };

    // ~8% Final Appraisal trigger scenarios (positive quality target)
    let fa_prob = if compensate_b4_share { 0.115 } else { 0.085 };
    let final_appraisal_scenario = max_quality > 0 && rng.next_f32() < fa_prob;

    // ~4% Trained Eye over-leveled non-expert scenarios (Lv>=80, !is_expert, Q>0)
    let te_prob = if compensate_b4_share { 0.24 } else { 0.11 };
    let trained_eye_eligible =
        !is_expert && max_quality > 0 && job_level >= 80 && rng.next_f32() < te_prob;

    MechanicTags {
        ssh_charges,
        material_miracle_charges,
        final_appraisal_scenario,
        trained_eye_eligible,
        splendorous_good_bonus,
        specialist,
    }
}

fn sample_step_cost_u(rng: &mut FastRng) -> f32 {
    let r = rng.next_f32();
    if r < 0.12 {
        0.0
    } else if r < 0.24 {
        1.0
    } else {
        rng.next_f32()
    }
}

/// Task-aware step-cost sampler for training (`max_steps = 160`):
/// - Strictly ONLY finite-horizon / timed tasks (`has_horizon == true`) tilt smoothly toward
///   higher speed preference `u ∈ [0.55, 1.0]` so `V_as` and `PiTiny` sharpen the time-vs-quality
///   trade-off slope in timed cosmic missions without hurting low-CP unlimited hard crafts;
/// - Unlimited tasks (and all frozen `val_ood_v1` tasks) use exact baseline [`sample_step_cost_u`].
fn sample_step_cost_u_for_train(has_horizon: bool, rng: &mut FastRng) -> f32 {
    if has_horizon {
        let r = rng.next_f32();
        if r < 0.05 {
            0.0
        } else if r < 0.30 {
            1.0
        } else if r < 0.75 {
            rng.gen_range_f32(0.55, 1.0)
        } else {
            rng.gen_range_f32(0.0, 0.55)
        }
    } else {
        sample_step_cost_u(rng)
    }
}

fn sample_horizon_limit_with_prob(
    max_durability: u16,
    is_expert: bool,
    prob: f32,
    rng: &mut FastRng,
) -> Option<u16> {
    if rng.next_f32() >= prob {
        return None;
    }
    let (lo, hi) = if max_durability <= 35 {
        (12, 28)
    } else if is_expert {
        (22, 52)
    } else {
        (14, 38)
    };
    Some(rng.gen_range_i32(lo, hi) as u16)
}

/// Ensure a training synthetic `(rlvl, max_progress, max_quality, max_durability)` 4-tuple NEVER
/// collides with `BENCH56_HOLDOUT_KEYS` OR the `val_ood_v1` reserved 4-tuple partition.
#[inline]
pub(crate) fn sanitize_synthetic_key(
    rlvl: u16,
    mut max_progress: u32,
    max_quality: u32,
    max_durability: u16,
) -> u32 {
    while is_bench56_holdout(None, rlvl, max_progress, max_quality, max_durability)
        || is_val_ood_v1_reserved_key(rlvl, max_progress, max_quality, max_durability)
    {
        max_progress = max_progress.saturating_add(1);
    }
    max_progress
}

/// Ensure a `val_ood_v1` synthetic `(rlvl, max_progress, max_quality, max_durability)` 4-tuple
/// sits strictly inside the `val_ood_v1` reserved partition and never collides with `BENCH56`.
#[inline]
pub(crate) fn sanitize_val_ood_synthetic_key(
    rlvl: u16,
    mut max_progress: u32,
    max_quality: u32,
    max_durability: u16,
) -> u32 {
    while is_bench56_holdout(None, rlvl, max_progress, max_quality, max_durability)
        || !is_val_ood_v1_reserved_key(rlvl, max_progress, max_quality, max_durability)
    {
        max_progress = max_progress.saturating_add(1);
    }
    max_progress
}

/// Instantiate a real non-holdout EXD entry into a complete [`CurriculumTaskV1`].
/// When `for_val_ood` is `false` (Wing A training), rejects any entry whose dynamically scaled
/// 4-tuple lands in the `val_ood_v1` partition; when `true`, requires it to land in the
/// `val_ood_v1` partition.
pub(crate) fn instantiate_clean_exd_entry(
    entry: &CleanCatalogEntry,
    tier: LevelTier,
    for_val_ood: bool,
    rng: &mut FastRng,
) -> Option<CurriculumTaskV1> {
    let db = RecipeDatabase::global();
    let r = entry.recipe;

    // Choose realistic crafter job_level strictly within the requested tier
    let job_level = match tier {
        LevelTier::Lv50To64 => entry.rlvl_job_level.clamp(50, 64),
        LevelTier::Lv65To79 => entry.rlvl_job_level.clamp(65, 79),
        LevelTier::Lv80To90 => {
            if entry.rlvl_job_level <= 80
                && !r.is_expert
                && entry.max_quality > 0
                && rng.next_f32() < 0.25
            {
                90
            } else {
                entry.rlvl_job_level.clamp(80, 90)
            }
        }
        LevelTier::Lv91To100 => {
            if entry.rlvl_job_level <= 90 {
                100
            } else {
                entry.rlvl_job_level.clamp(91, 100)
            }
        }
        LevelTier::Ext80Lv110 => 110,
    };

    let (eff_rlvl, base_dur) = if r.max_level_scaling != 0 {
        let synced = job_level.min(r.max_level_scaling).min(100);
        let rlvl_id = db.level_adjust(synced).unwrap_or(r.recipe_level);
        (rlvl_id, 80u16)
    } else {
        let rlvl_id = r.recipe_level;
        let bd = db.rlvl(rlvl_id).map(|x| x.max_durability).unwrap_or(80);
        (rlvl_id, bd)
    };
    let rr = db.rlvl(eff_rlvl)?;
    let max_progress = (rr.max_progress * u32::from(r.progress_factor) / 100).max(1);
    let max_quality = rr.max_quality * u32::from(r.quality_factor) / 100;
    let max_durability =
        ((u32::from(base_dur) * u32::from(r.durability_factor) / 100) as u16).max(20);

    // Double-check after dynamic level scaling so 0-leakage is strictly guaranteed!
    if is_bench56_holdout(
        Some(entry.recipe_id),
        eff_rlvl,
        max_progress,
        max_quality,
        max_durability,
    ) {
        return None;
    }
    let in_val_partition =
        is_val_ood_v1_reserved_key(eff_rlvl, max_progress, max_quality, max_durability);
    if in_val_partition != for_val_ood {
        return None;
    }

    let mut mechanics = sample_mechanics_for_task_inner(
        job_level,
        r.is_expert,
        max_quality,
        r.stellar_steady_hand_charges,
        r.material_miracle_charges,
        !for_val_ood,
        rng,
    );
    if rr.job_level == 0 || job_level < rr.job_level.saturating_add(10) {
        mechanics.trained_eye_eligible = false;
    }

    let gear_tier = rng.next_f32();
    let tight_budget = rng.next_f32() < 0.28;
    let (target_tp, target_tq) = if mechanics.final_appraisal_scenario {
        // High progress-per-action ratio so single synthesis can overshoot without FinalAppraisal
        (rng.gen_range_f32(3.5, 10.0), rng.gen_range_f32(28.0, 68.0))
    } else if r.is_expert {
        (
            (38.0 - gear_tier * 13.0 + rng.gen_range_f32(-3.0, 3.0)).clamp(15.0, 46.0),
            (102.0 - gear_tier * 28.0 + rng.gen_range_f32(-6.0, 6.0)).clamp(44.0, 112.0),
        )
    } else if max_durability <= 40 {
        (
            (20.0 - gear_tier * 9.0 + rng.gen_range_f32(-2.0, 2.5)).clamp(4.0, 30.0),
            (62.0 - gear_tier * 26.0 + rng.gen_range_f32(-5.0, 5.0)).clamp(14.0, 88.0),
        )
    } else {
        (
            (28.0 - gear_tier * 12.0 + rng.gen_range_f32(-2.5, 2.5)).clamp(5.0, 38.0),
            (82.0 - gear_tier * 34.0 + rng.gen_range_f32(-6.0, 6.0)).clamp(18.0, 104.0),
        )
    };

    let p_mod = if job_level <= rr.job_level {
        rr.progress_mod.max(1) as f32 / 100.0
    } else {
        1.0
    };
    let q_mod = if job_level <= rr.job_level {
        rr.quality_mod.max(1) as f32 / 100.0
    } else {
        1.0
    };
    let desired_bp = (max_progress as f32 / target_tp / p_mod).max(12.0);
    let desired_bq = if max_quality > 0 {
        (max_quality as f32 / target_tq / q_mod).max(16.0)
    } else {
        100.0
    };
    let craftsmanship = (((desired_bp - 2.0).max(5.0)) * rr.progress_div as f32 / 10.0)
        .max(f32::from(r.req_craftsmanship))
        .clamp(120.0, 6200.0) as u16;
    let control = (((desired_bq - 35.0).max(5.0)) * rr.quality_div as f32 / 10.0)
        .max(f32::from(r.req_control))
        .clamp(100.0, 6100.0) as u16;

    let base_cp = match job_level {
        50..=64 => 320.0 + f32::from(job_level - 50) * 9.0 + gear_tier * 65.0,
        65..=79 => 440.0 + f32::from(job_level - 65) * 8.5 + gear_tier * 75.0,
        80..=90 => 540.0 + f32::from(job_level - 80) * 10.0 + gear_tier * 85.0,
        _ => 630.0 + gear_tier * 140.0,
    };
    let cp_jitter = if tight_budget {
        rng.gen_range_f32(-95.0, -15.0)
    } else {
        rng.gen_range_f32(-45.0, 55.0)
    };
    let max_cp = (base_cp + cp_jitter).clamp(240.0, 840.0) as u16;

    let (base_progress, base_quality) = ExpertRecipeSpec::compute_base_efficiency(
        craftsmanship,
        control,
        job_level,
        rr.job_level,
        rr.progress_div,
        rr.quality_div,
        rr.progress_mod,
        rr.quality_mod,
    );

    let conditions = if r.is_expert || entry.conditions_flag.is_some() {
        if for_val_ood {
            // Keep frozen val_ood_v1 530-episode orb sampling bit-identical to Stage 2 baselines
            sample_expert_orb_dynamics_with_robust_prob(entry.conditions_flag, 0.44, rng)
        } else {
            sample_expert_orb_dynamics(entry.conditions_flag, rng)
        }
    } else {
        sample_standard_orb_dynamics(job_level, eff_rlvl, rng)
    };

    let (quality_tiers, utility_weights, utility_corner) =
        sample_utility_and_tiers(max_quality, r.is_expert, rng);
    let manipulation_unlocked = job_level >= 65 && (job_level >= 72 || rng.next_f32() < 0.80);

    let spec = ExpertRecipeSpec {
        name_cn: entry.name_cn.clone(),
        recipe_level: eff_rlvl,
        max_progress,
        max_quality,
        max_durability,
        base_progress,
        base_quality,
        req_craftsmanship: r.req_craftsmanship,
        job_level,
        max_cp,
        is_expert: r.is_expert,
        is_collectable: db.is_item_collectable(r.item_id),
        manipulation_unlocked,
        specialist: mechanics.specialist,
        conditions,
        recipe_id: Some(entry.recipe_id),
        target_quality: if utility_weights.w_hq < 1e-5 && quality_tiers[2] > 0 {
            Some(quality_tiers[2])
        } else {
            None
        },
        recipe_job_level: rr.job_level,
        stellar_steady_hand_charges: mechanics.ssh_charges,
        material_miracle_charges: mechanics.material_miracle_charges,
        match_source: RecipeMatchSource::ManualPreset,
        splendorous_good_bonus: mechanics.splendorous_good_bonus,
        quality_tiers,
        utility_weights,
    };

    let horizon_prob = if for_val_ood { 0.20 } else { 0.27 };
    let horizon_limit =
        sample_horizon_limit_with_prob(max_durability, r.is_expert, horizon_prob, rng);
    let step_cost_u = if for_val_ood {
        sample_step_cost_u(rng)
    } else {
        sample_step_cost_u_for_train(horizon_limit.is_some(), rng)
    };
    Some(CurriculumTaskV1 {
        spec,
        quality_tiers,
        utility_weights,
        step_cost_u,
        horizon_limit,
        mechanics,
        wing: CurriculumWing::WingAExd,
        level_tier: tier,
        utility_corner,
    })
}

/// Sample Wing A (45% overall): real non-holdout EXD recipes across Lv50–100.
fn sample_wing_a_task(tier: LevelTier, rng: &mut FastRng) -> Option<CurriculumTaskV1> {
    let cat = CleanExdCatalog::global();
    let pool: &[CleanCatalogEntry] = match tier {
        LevelTier::Lv50To64 => &cat.train_lv50_64,
        LevelTier::Lv65To79 => &cat.train_lv65_79,
        LevelTier::Lv80To90 => {
            let roll = rng.next_f32();
            if roll < 0.25 && !cat.train_lv90_expert.is_empty() {
                &cat.train_lv90_expert
            } else if roll < 0.50 && !cat.train_lv80_89_expert.is_empty() {
                &cat.train_lv80_89_expert
            } else {
                &cat.train_lv80_90
            }
        }
        LevelTier::Lv91To100 => {
            let roll = rng.next_f32();
            if roll < 0.06 && !cat.train_zero_quality.is_empty() {
                &cat.train_zero_quality
            } else if roll < 0.14 && !cat.train_lv80_90.is_empty() {
                // Over-leveled Lv100 crafting Lv80-90 recipe (TrainedEye eligible)
                &cat.train_lv80_90
            } else if roll < 0.18 && !cat.train_lv91_100_robust_ps0.is_empty() {
                // Balanced 4% coverage of real EXD p_S=0 pure-Robust (flag=1363/1491) cosmic experts
                &cat.train_lv91_100_robust_ps0
            } else if roll < 0.42 && !cat.train_lv91_100_expert.is_empty() {
                &cat.train_lv91_100_expert
            } else if roll < 0.60 && !cat.train_lv91_100_cosmic.is_empty() {
                &cat.train_lv91_100_cosmic
            } else {
                &cat.train_lv91_100
            }
        }
        LevelTier::Ext80Lv110 => return None,
    };

    if pool.is_empty() {
        return None;
    }
    for _ in 0..8 {
        let entry = &pool[rng.gen_usize(pool.len())];
        if let Some(task) = instantiate_clean_exd_entry(entry, tier, false, rng) {
            return Some(task);
        }
    }
    None
}

/// Sample Wing B (55% overall): full-dimension procedural synthesis across 2.0–8.0+.
pub fn sample_wing_b_task(tier: LevelTier, rng: &mut FastRng) -> CurriculumTaskV1 {
    let max_durability = sample_durability_for_tier(tier, rng);
    let (job_level, recipe_level, base_progress, base_quality, max_cp, expert_prob) = match tier {
        LevelTier::Lv50To64 => {
            // Explicitly cover Lv50-53 (no MuscleMemory/PreciseTouch), Lv54-61 (no CarefulSynth), Lv62-64 (no Manip)
            let lv = match rng.gen_usize(3) {
                0 => rng.gen_range_i32(50, 53) as u8,
                1 => rng.gen_range_i32(54, 61) as u8,
                _ => rng.gen_range_i32(62, 64) as u8,
            };
            let rlvl = rng.gen_range_i32(50, 250) as u16;
            let bp = rng.gen_range_i32(45, 130) as u32;
            let bq = rng.gen_range_i32(75, 220) as u32;
            let cp = rng.gen_range_i32(280, 485) as u16;
            (lv, rlvl, bp, bq, cp, 0.08f32)
        }
        LevelTier::Lv65To79 => {
            let lv = rng.gen_range_i32(65, 79) as u8;
            let rlvl = rng.gen_range_i32(260, 420) as u16;
            let bp = rng.gen_range_i32(95, 210) as u32;
            let bq = rng.gen_range_i32(140, 290) as u32;
            let cp = rng.gen_range_i32(410, 590) as u16;
            (lv, rlvl, bp, bq, cp, 0.18f32)
        }
        LevelTier::Lv80To90 => {
            let lv_roll = rng.next_f32();
            let lv = if lv_roll < 0.45 {
                80 // 5.x/5.51 Lv80 Ishgard & Resplendent coverage
            } else if lv_roll < 0.65 {
                rng.gen_range_i32(81, 89) as u8
            } else {
                90 // 6.x Endwalker Lv90 coverage
            };
            let rlvl = if lv == 80 {
                rng.gen_range_i32(430, 518) as u16
            } else if lv == 90 {
                rng.gen_range_i32(560, 648) as u16
            } else {
                rng.gen_range_i32(520, 610) as u16
            };
            let bp = rng.gen_range_i32(150, 290) as u32;
            let bq = rng.gen_range_i32(180, 360) as u32;
            let cp = rng.gen_range_i32(490, 735) as u16;
            (lv, rlvl, bp, bq, cp, 0.52f32)
        }
        LevelTier::Lv91To100 => {
            let lv = if rng.next_f32() < 0.78 {
                100
            } else {
                rng.gen_range_i32(91, 99) as u8
            };
            let rlvl = rng.gen_range_i32(650, 785) as u16;
            let bp = rng.gen_range_i32(220, 420) as u32;
            let bq = rng.gen_range_i32(250, 480) as u32;
            let cp = if rng.next_f32() < 0.35 {
                // Reinforce tight low-CP budgets
                rng.gen_range_i32(520, 680) as u16
            } else {
                rng.gen_range_i32(680, 845) as u16
            };
            (lv, rlvl, bp, bq, cp, 0.58f32)
        }
        LevelTier::Ext80Lv110 => {
            // 8.0 numeric extrapolation: Lv110, CP 850-1150, D90-100
            let lv = 110u8;
            let rlvl = rng.gen_range_i32(810, 910) as u16;
            let bp = rng.gen_range_i32(380, 680) as u32;
            let bq = rng.gen_range_i32(420, 780) as u32;
            let cp = rng.gen_range_i32(850, 1150) as u16;
            (lv, rlvl, bp, bq, cp, 0.65f32)
        }
    };

    let is_expert = rng.next_f32() < expert_prob;
    let zero_quality = rng.next_f32() < 0.06;

    // Sample dimensionless difficulty (tilde_p0, tilde_q0) scaled sensibly to durability & CP
    let dur_scale = (f32::from(max_durability) / 60.0).clamp(0.42, 1.55);
    let cp_scale = (f32::from(max_cp) / 700.0).clamp(0.55, 1.55);
    let mut tilde_p0 = if is_expert {
        rng.gen_range_f32(14.0, 42.0) * dur_scale.sqrt()
    } else {
        rng.gen_range_f32(6.0, 32.0) * dur_scale.sqrt()
    };
    let tilde_q0 = if zero_quality {
        0.0
    } else if is_expert {
        rng.gen_range_f32(44.0, 108.0) * (dur_scale * cp_scale).sqrt().clamp(0.65, 1.45)
    } else {
        rng.gen_range_f32(22.0, 86.0) * (dur_scale * cp_scale).sqrt().clamp(0.60, 1.40)
    };

    let raw_max_quality = if zero_quality {
        0
    } else {
        ((tilde_q0 * base_quality as f32).round() as u32).max(base_quality * 8)
    };

    let mechanics =
        sample_mechanics_for_task_inner(job_level, is_expert, raw_max_quality, 0, 0, true, rng);
    if mechanics.final_appraisal_scenario {
        tilde_p0 = rng.gen_range_f32(3.5, 9.5);
    }

    let raw_max_progress =
        ((tilde_p0 * base_progress as f32).round() as u32).max(base_progress * 2);
    let max_progress = sanitize_synthetic_key(
        recipe_level,
        raw_max_progress,
        raw_max_quality,
        max_durability,
    );

    let effective_rlvl = if mechanics.trained_eye_eligible {
        // Ensure recipe is >= 10 job levels below crafter level
        (u16::from(job_level.saturating_sub(15)) * 4).clamp(50, 560)
    } else {
        recipe_level
    };
    let max_progress = sanitize_synthetic_key(
        effective_rlvl,
        max_progress,
        raw_max_quality,
        max_durability,
    );

    let conditions = if is_expert {
        sample_expert_orb_dynamics(None, rng)
    } else {
        sample_standard_orb_dynamics(job_level, effective_rlvl, rng)
    };

    let (quality_tiers, utility_weights, utility_corner) =
        sample_utility_and_tiers(raw_max_quality, is_expert, rng);
    let manipulation_unlocked = job_level >= 65 && (job_level >= 72 || rng.next_f32() < 0.80);

    let recipe_job_level = if mechanics.trained_eye_eligible {
        job_level.saturating_sub(15).max(1)
    } else {
        job_level
    };

    let spec = ExpertRecipeSpec {
        name_cn: format!(
            "课程v1(Lv{job_level},D{max_durability},CP{max_cp}{})",
            if is_expert { ",高难" } else { "" }
        ),
        recipe_level: effective_rlvl,
        max_progress,
        max_quality: raw_max_quality,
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

    let horizon_limit = sample_horizon_limit_with_prob(max_durability, is_expert, 0.27, rng);
    CurriculumTaskV1 {
        spec,
        quality_tiers,
        utility_weights,
        step_cost_u: sample_step_cost_u_for_train(horizon_limit.is_some(), rng),
        horizon_limit,
        mechanics,
        wing: CurriculumWing::WingBSynthetic,
        level_tier: tier,
        utility_corner,
    }
}

/// Returns `true` when `t` matches the Bucket-4 hard endgame expert profile:
/// `Lv91..=100`, `is_expert = true`, `HardThreshold w=(0,0,0,1)`, no cosmic duty actions
/// (`ssh == 0 && mm == 0`), `D ∈ {50, 55, 60, 65, 70, 80}`, and unlimited step horizon.
#[inline]
pub fn is_bucket4_hard_expert_task(t: &CurriculumTaskV1) -> bool {
    let s = &t.spec;
    t.level_tier == LevelTier::Lv91To100
        && s.is_expert
        && s.max_quality > 0
        && t.utility_corner == UtilityCorner::HardThreshold
        && t.utility_weights.w_hq < 1e-5
        && t.utility_weights.w_tiers[0] < 1e-5
        && t.utility_weights.w_tiers[1] < 1e-5
        && (t.utility_weights.w_tiers[2] - 1.0).abs() < 1e-4
        && s.stellar_steady_hand_charges == 0
        && s.material_miracle_charges == 0
        && matches!(s.max_durability, 50 | 55 | 60 | 65 | 70 | 80)
        && t.horizon_limit.is_none()
}

/// Returns `true` when `t` matches the standard 4-ball `TopTier` (`Q_3 == Q_max`) hard-threshold
/// profile that was under-represented in Bucket 7 (`is_expert = false`, `StandardMarkov` 4-ball,
/// `Q_3 == max_quality`, `w = (0, 0, 0, 1)`).
#[inline]
pub fn is_normal_four_ball_top_tier_task(t: &CurriculumTaskV1) -> bool {
    let s = &t.spec;
    !s.is_expert
        && s.max_quality > 0
        && t.quality_tiers[2] == s.max_quality
        && t.is_hard_step_quality()
        && matches!(
            s.conditions.transition_model,
            OrbTransitionModel::StandardMarkov { .. }
        )
}

/// Dedicated Wing B procedural sampler for Lv100 Bucket-4 hard-threshold experts
/// (`D ∈ {50, 55, 60, 65, 70, 80}`, `HardThreshold w=(0,0,0,1)`, no cosmic duty actions,
/// unlimited horizon, balanced ~50% continuous 11-state `Robust` + ~50% diverse non-Robust flags).
/// Uses purely procedural synthesis (never oversampling the tiny Wing-A EXD expert pool).
fn sample_wing_b_bucket4_hard_expert(rng: &mut FastRng) -> CurriculumTaskV1 {
    const B4_DURS: [u16; 6] = [50, 55, 60, 65, 70, 80];
    let max_durability = B4_DURS[rng.gen_usize(B4_DURS.len())];
    let job_level = 100u8;
    let recipe_level = rng.gen_range_i32(680, 785) as u16;
    let base_progress = rng.gen_range_i32(230, 410) as u32;
    let base_quality = rng.gen_range_i32(250, 470) as u32;
    let cp_roll = rng.next_f32();
    let (max_cp, low_cp_tail) = if cp_roll < 0.15 {
        (rng.gen_range_i32(530, 580) as u16, true)
    } else if cp_roll < 0.40 {
        (rng.gen_range_i32(580, 680) as u16, false)
    } else {
        (rng.gen_range_i32(680, 840) as u16, false)
    };

    let dur_scale = (f32::from(max_durability) / 60.0).clamp(0.75, 1.35);
    let cp_scale = (f32::from(max_cp) / 700.0).clamp(0.75, 1.25);
    let tilde_p0 = rng.gen_range_f32(18.0, 42.0) * dur_scale.sqrt();
    let tilde_q0 = if low_cp_tail {
        rng.gen_range_f32(80.0, 115.0)
    } else {
        rng.gen_range_f32(52.0, 108.0) * (dur_scale * cp_scale).sqrt().clamp(0.75, 1.35)
    };

    let max_quality = ((tilde_q0 * base_quality as f32).round() as u32).max(base_quality * 16);
    let raw_max_progress =
        ((tilde_p0 * base_progress as f32).round() as u32).max(base_progress * 6);
    let max_progress =
        sanitize_synthetic_key(recipe_level, raw_max_progress, max_quality, max_durability);

    let mechanics = MechanicTags {
        ssh_charges: 0,
        material_miracle_charges: 0,
        final_appraisal_scenario: false,
        trained_eye_eligible: false,
        splendorous_good_bonus: rng.next_f32() < 0.45,
        specialist: rng.next_f32() < 0.45,
    };
    // Rebalanced 3-regime 11-state coverage protecting non-Robust endgame expert capacity:
    // ~20% RobustPlusSturdy (1459/1523 or random p_S>0), ~16% RobustOnly_pS0 (1363/1491), ~64% NoRobust
    let orb_roll = rng.next_f32();
    let conditions = if orb_roll < 0.20 {
        let flag = if rng.next_f32() < 0.70 {
            Some(if rng.next_f32() < 0.50 {
                1459u16
            } else {
                1523u16
            })
        } else {
            // Force a Robust+Sturdy flag (bit 10 & bit 5 set)
            let (_, f) =
                EXPERT_RLVL_CONDITIONS_FLAGS[rng.gen_usize(EXPERT_RLVL_CONDITIONS_FLAGS.len())];
            Some(f | (1 << 10) | (1 << 5))
        };
        sample_continuous_robust_orb_dynamics(flag, rng)
    } else if orb_roll < 0.36 {
        let flag = if rng.next_f32() < 0.75 {
            Some(if rng.next_f32() < 0.50 {
                1363u16
            } else {
                1491u16
            })
        } else {
            // Random non-sturdy flag with bit 10 Robust set and bit 5 Sturdy strictly cleared
            let (_, f) =
                EXPERT_RLVL_CONDITIONS_FLAGS[rng.gen_usize(EXPERT_RLVL_CONDITIONS_FLAGS.len())];
            Some((f | (1 << 10)) & !(1 << 5))
        };
        sample_continuous_robust_orb_dynamics(flag, rng)
    } else {
        let base = if rng.next_f32() < 0.72 {
            let (_, f) =
                EXPERT_RLVL_CONDITIONS_FLAGS[rng.gen_usize(EXPERT_RLVL_CONDITIONS_FLAGS.len())];
            ConditionWeights::from_conditions_flag(f & !(1 << 10))
        } else {
            const POOL: [CraftCondition; 7] = [
                CraftCondition::Good,
                CraftCondition::Centered,
                CraftCondition::Sturdy,
                CraftCondition::Pliant,
                CraftCondition::Malleable,
                CraftCondition::Primed,
                CraftCondition::GoodOmen,
            ];
            let mut idxs = [0usize, 1, 2, 3, 4, 5, 6];
            rng.shuffle(&mut idxs);
            let k = 2 + rng.gen_usize(6);
            let mut entries = Vec::with_capacity(k + 1);
            entries.push((CraftCondition::Normal, rng.gen_range_f32(0.14, 0.38)));
            for &idx in &idxs[..k] {
                entries.push((POOL[idx], rng.gen_range_f32(0.06, 0.26)));
            }
            ConditionWeights::from_entries(entries)
        };
        if rng.next_f32() < 0.72 {
            perturb_conditions_dirichlet(&base, rng.gen_range_f32(4.0, 28.0), 0.08, rng)
        } else {
            base
        }
    };
    let quality_tiers = [max_quality, max_quality, max_quality];
    let utility_weights = UtilityWeights::hard_threshold();

    let spec = ExpertRecipeSpec {
        name_cn: format!("课程v1高难硬门槛(Lv100,D{max_durability},CP{max_cp})"),
        recipe_level,
        max_progress,
        max_quality,
        max_durability,
        base_progress,
        base_quality,
        req_craftsmanship: 0,
        job_level,
        max_cp,
        is_expert: true,
        is_collectable: false,
        manipulation_unlocked: true,
        specialist: mechanics.specialist,
        conditions,
        recipe_id: None,
        target_quality: Some(max_quality),
        recipe_job_level: job_level,
        stellar_steady_hand_charges: 0,
        material_miracle_charges: 0,
        match_source: RecipeMatchSource::ManualPreset,
        splendorous_good_bonus: mechanics.splendorous_good_bonus,
        quality_tiers,
        utility_weights,
    };

    debug_assert!(!is_spec_bench56_holdout(&spec));
    debug_assert!(!is_spec_val_ood_v1_reserved(&spec));

    CurriculumTaskV1 {
        spec,
        quality_tiers,
        utility_weights,
        step_cost_u: sample_step_cost_u_for_train(false, rng),
        horizon_limit: None,
        mechanics,
        wing: CurriculumWing::WingBSynthetic,
        level_tier: LevelTier::Lv91To100,
        utility_corner: UtilityCorner::HardThreshold,
    }
}

/// Dedicated Wing B procedural sampler for Lv100 single-charge Stellar Steady Hand (`SSH = 1`)
/// experts across `D ∈ [35, 70]`, `CP ∈ [530, 820]`, both `reqQ > 0` (`HardThreshold`) and
/// `reqQ = 0` (`MultiTier`/`StandardHq`), with strong `Robust+Sturdy` (~48%) coverage.
fn sample_wing_b_lv100_ssh1_expert(rng: &mut FastRng) -> CurriculumTaskV1 {
    const SSH1_DURS: [u16; 8] = [35, 40, 45, 50, 55, 60, 65, 70];
    let max_durability = SSH1_DURS[rng.gen_usize(SSH1_DURS.len())];
    let job_level = 100u8;
    let recipe_level = rng.gen_range_i32(685, 785) as u16;
    let base_progress = rng.gen_range_i32(230, 410) as u32;
    let base_quality = rng.gen_range_i32(250, 470) as u32;
    let cp_roll = rng.next_f32();
    let (max_cp, low_cp_tail) = if cp_roll < 0.20 {
        (rng.gen_range_i32(530, 580) as u16, true)
    } else if cp_roll < 0.50 {
        (rng.gen_range_i32(580, 680) as u16, false)
    } else {
        (rng.gen_range_i32(680, 820) as u16, false)
    };

    let dur_scale = (f32::from(max_durability) / 60.0).clamp(0.65, 1.25);
    let cp_scale = (f32::from(max_cp) / 700.0).clamp(0.75, 1.20);
    let tilde_p0 = rng.gen_range_f32(16.0, 42.0) * dur_scale.sqrt();
    let tilde_q0 = if low_cp_tail {
        rng.gen_range_f32(76.0, 114.0)
    } else {
        rng.gen_range_f32(52.0, 108.0) * (dur_scale * cp_scale).sqrt().clamp(0.72, 1.32)
    };

    let max_quality = ((tilde_q0 * base_quality as f32).round() as u32).max(base_quality * 16);
    let raw_max_progress =
        ((tilde_p0 * base_progress as f32).round() as u32).max(base_progress * 5);
    let max_progress =
        sanitize_synthetic_key(recipe_level, raw_max_progress, max_quality, max_durability);

    let orb_roll = rng.next_f32();
    let conditions = if orb_roll < 0.62 {
        let flag = if rng.next_f32() < 0.72 {
            Some(if rng.next_f32() < 0.50 {
                1459u16
            } else {
                1523u16
            })
        } else {
            let (_, f) =
                EXPERT_RLVL_CONDITIONS_FLAGS[rng.gen_usize(EXPERT_RLVL_CONDITIONS_FLAGS.len())];
            Some(f | (1 << 10) | (1 << 5))
        };
        sample_continuous_robust_orb_dynamics(flag, rng)
    } else if orb_roll < 0.72 {
        let flag = if rng.next_f32() < 0.75 {
            Some(if rng.next_f32() < 0.50 {
                1363u16
            } else {
                1491u16
            })
        } else {
            let (_, f) =
                EXPERT_RLVL_CONDITIONS_FLAGS[rng.gen_usize(EXPERT_RLVL_CONDITIONS_FLAGS.len())];
            Some((f | (1 << 10)) & !(1 << 5))
        };
        sample_continuous_robust_orb_dynamics(flag, rng)
    } else {
        let (_, f) =
            EXPERT_RLVL_CONDITIONS_FLAGS[rng.gen_usize(EXPERT_RLVL_CONDITIONS_FLAGS.len())];
        let base = ConditionWeights::from_conditions_flag(f & !(1 << 10));
        if rng.next_f32() < 0.72 {
            perturb_conditions_dirichlet(&base, rng.gen_range_f32(4.0, 28.0), 0.08, rng)
        } else {
            base
        }
    };

    let goal_roll = rng.next_f32();
    let (quality_tiers, utility_weights, utility_corner, is_collectable, target_quality) =
        if goal_roll < 0.50 {
            (
                [max_quality, max_quality, max_quality],
                UtilityWeights::hard_threshold(),
                UtilityCorner::HardThreshold,
                false,
                Some(max_quality),
            )
        } else if goal_roll < 0.80 {
            let q3 = if rng.next_f32() < 0.35 {
                ((max_quality as f32 * rng.gen_range_f32(0.84, 0.96)).round() as u32)
                    .clamp(3, max_quality.saturating_sub(1).max(3))
            } else {
                max_quality
            };
            let q1 = ((q3 as f32 * rng.gen_range_f32(0.42, 0.54)).round() as u32)
                .clamp(1, q3.saturating_sub(2).max(1));
            let q2 = ((q3 as f32 * rng.gen_range_f32(0.68, 0.80)).round() as u32)
                .clamp(q1 + 1, q3.saturating_sub(1).max(q1 + 1));
            (
                [q1, q2, q3],
                UtilityWeights::multi_tier(0.20, 0.30, 0.50),
                UtilityCorner::MultiTier,
                true,
                Some(q3),
            )
        } else {
            let w = if rng.next_f32() < 0.55 {
                UtilityWeights::continuous_hq()
            } else {
                UtilityWeights::hq_with_full_bonus(rng.gen_range_f32(0.15, 0.45))
            };
            (
                [max_quality, max_quality, max_quality],
                w,
                UtilityCorner::StandardHq,
                false,
                None,
            )
        };

    let mechanics = MechanicTags {
        ssh_charges: 1,
        material_miracle_charges: 0,
        final_appraisal_scenario: false,
        trained_eye_eligible: false,
        splendorous_good_bonus: rng.next_f32() < 0.45,
        specialist: rng.next_f32() < 0.45,
    };

    let spec = ExpertRecipeSpec {
        name_cn: format!("课程v1_Lv100单SSH高难(D{max_durability},CP{max_cp})"),
        recipe_level,
        max_progress,
        max_quality,
        max_durability,
        base_progress,
        base_quality,
        req_craftsmanship: 0,
        job_level,
        max_cp,
        is_expert: true,
        is_collectable,
        manipulation_unlocked: true,
        specialist: mechanics.specialist,
        conditions,
        recipe_id: None,
        target_quality,
        recipe_job_level: job_level,
        stellar_steady_hand_charges: 1,
        material_miracle_charges: 0,
        match_source: RecipeMatchSource::ManualPreset,
        splendorous_good_bonus: mechanics.splendorous_good_bonus,
        quality_tiers,
        utility_weights,
    };
    debug_assert!(!is_spec_bench56_holdout(&spec));
    debug_assert!(!is_spec_val_ood_v1_reserved(&spec));

    let horizon_limit = sample_horizon_limit_with_prob(max_durability, true, 0.14, rng);
    CurriculumTaskV1 {
        spec,
        quality_tiers,
        utility_weights,
        step_cost_u: sample_step_cost_u_for_train(horizon_limit.is_some(), rng),
        horizon_limit,
        mechanics,
        wing: CurriculumWing::WingBSynthetic,
        level_tier: LevelTier::Lv91To100,
        utility_corner,
    }
}

/// Dedicated sampler for standard 4-ball `TopTier` (`is_expert = false`, `StandardMarkov` 4-ball,
/// `Q_3 == Q_max`, `UtilityWeights::hard_threshold()`) and high-pressure 4-ball + `SSH ∈ {1, 2}`
/// (`D ∈ {50, 55, 60}`, `TopTier` or `MultiTier`).
fn sample_normal_four_ball_top_tier_task(use_wing_a: bool, rng: &mut FastRng) -> CurriculumTaskV1 {
    let inject_ssh = rng.next_f32() < 0.40;
    let ssh_charges: u8 = if inject_ssh {
        if rng.next_f32() < 0.40 { 1 } else { 2 }
    } else {
        0
    };
    if use_wing_a {
        let cat = CleanExdCatalog::global();
        let pool = &cat.train_lv91_100;
        if !pool.is_empty() {
            for _ in 0..8 {
                let entry = &pool[rng.gen_usize(pool.len())];
                if entry.recipe.is_expert || entry.max_quality == 0 {
                    continue;
                }
                let Some(mut task) =
                    instantiate_clean_exd_entry(entry, LevelTier::Lv91To100, false, rng)
                else {
                    continue;
                };
                if task.spec.max_quality == 0 || task.spec.is_expert {
                    continue;
                }
                // Preserve `job_level` / `base_progress` / `base_quality` consistency (lumpfish P2-4)!
                let mq = task.spec.max_quality;
                let mp = task.spec.max_progress;
                if ssh_charges > 0 {
                    let target_tp = rng.gen_range_f32(18.0, 34.0);
                    let target_tq = rng.gen_range_f32(66.0, 96.0);
                    task.spec.base_progress = ((mp as f32 / target_tp).round() as u32).max(40);
                    task.spec.base_quality = ((mq as f32 / target_tq).round() as u32).max(40);
                    task.spec.max_cp = rng.gen_range_i32(540, 680) as u16;
                }
                let q1 = ((mq as f32 * rng.gen_range_f32(0.40, 0.52)).round() as u32)
                    .clamp(1, mq.saturating_sub(2).max(1));
                let q2 = ((mq as f32 * rng.gen_range_f32(0.68, 0.80)).round() as u32)
                    .clamp(q1 + 1, mq.saturating_sub(1).max(q1 + 1));
                let tiers = [q1, q2, mq];
                let cal = CalibratedOrbModel::cn_live_755();
                task.spec.conditions = ConditionWeights::calibrated_standard_for_level(
                    task.spec.job_level,
                    task.spec.recipe_level.max(560),
                    &cal,
                );
                let use_multi_tier = ssh_charges > 0 && rng.next_f32() < 0.45;
                let (w, corner, is_col) = if use_multi_tier {
                    (
                        UtilityWeights::multi_tier(0.20, 0.30, 0.50),
                        UtilityCorner::MultiTier,
                        true,
                    )
                } else {
                    (
                        UtilityWeights::hard_threshold(),
                        UtilityCorner::TopTier,
                        false,
                    )
                };
                task.spec.quality_tiers = tiers;
                task.spec.utility_weights = w;
                task.spec.is_collectable = is_col;
                task.spec.target_quality = Some(mq);
                task.spec.stellar_steady_hand_charges = ssh_charges;
                task.spec.material_miracle_charges = 0;
                task.quality_tiers = tiers;
                task.utility_weights = w;
                task.utility_corner = corner;
                task.horizon_limit = None;
                task.mechanics.ssh_charges = ssh_charges;
                task.mechanics.material_miracle_charges = 0;
                task.mechanics.final_appraisal_scenario = false;
                task.mechanics.trained_eye_eligible = false;
                return task;
            }
        }
    }

    const STD_DURS: [u16; 5] = [50, 55, 60, 70, 80];
    const HIGH_P_SSH_DURS: [u16; 3] = [50, 55, 60];
    let max_durability = if ssh_charges > 0 {
        HIGH_P_SSH_DURS[rng.gen_usize(HIGH_P_SSH_DURS.len())]
    } else {
        STD_DURS[rng.gen_usize(STD_DURS.len())]
    };
    let job_level = if ssh_charges > 0 || rng.next_f32() < 0.78 {
        100u8
    } else {
        rng.gen_range_i32(91, 99) as u8
    };
    let recipe_level = rng.gen_range_i32(650, 775) as u16;
    let base_progress = rng.gen_range_i32(240, 420) as u32;
    let base_quality = rng.gen_range_i32(260, 480) as u32;
    let (max_cp, tilde_p0, tilde_q0) = if ssh_charges > 0 {
        (
            rng.gen_range_i32(540, 680) as u16,
            rng.gen_range_f32(18.0, 34.0),
            rng.gen_range_f32(66.0, 96.0),
        )
    } else {
        (
            rng.gen_range_i32(600, 820) as u16,
            rng.gen_range_f32(14.0, 34.0),
            rng.gen_range_f32(42.0, 92.0),
        )
    };
    let max_quality = ((tilde_q0 * base_quality as f32).round() as u32).max(base_quality * 12);
    let raw_max_progress =
        ((tilde_p0 * base_progress as f32).round() as u32).max(base_progress * 4);
    let max_progress =
        sanitize_synthetic_key(recipe_level, raw_max_progress, max_quality, max_durability);

    let q1 = ((max_quality as f32 * rng.gen_range_f32(0.40, 0.52)).round() as u32)
        .clamp(1, max_quality.saturating_sub(2).max(1));
    let q2 = ((max_quality as f32 * rng.gen_range_f32(0.68, 0.80)).round() as u32)
        .clamp(q1 + 1, max_quality.saturating_sub(1).max(q1 + 1));
    let quality_tiers = [q1, q2, max_quality];
    let use_multi_tier = ssh_charges > 0 && rng.next_f32() < 0.45;
    let (utility_weights, utility_corner, is_collectable) = if use_multi_tier {
        (
            UtilityWeights::multi_tier(0.20, 0.30, 0.50),
            UtilityCorner::MultiTier,
            true,
        )
    } else {
        (
            UtilityWeights::hard_threshold(),
            UtilityCorner::TopTier,
            false,
        )
    };
    let cal = CalibratedOrbModel::cn_live_755();
    let base_cond = if rng.next_f32() < 0.50 {
        ConditionWeights::calibrated_standard_for_level(job_level, recipe_level.max(560), &cal)
    } else {
        let raw = [0.71f32, 0.25, 0.04];
        let marg = 1.0 + raw[1] + raw[2];
        ConditionWeights {
            entries: vec![
                (CraftCondition::Normal, 1.0 / marg),
                (CraftCondition::Good, raw[1] / marg),
                (CraftCondition::Excellent, raw[2] / marg),
            ],
            transition_model: OrbTransitionModel::StandardMarkov {
                from_normal: vec![
                    (CraftCondition::Normal, raw[0]),
                    (CraftCondition::Good, raw[1]),
                    (CraftCondition::Excellent, raw[2]),
                ],
            },
            source_flag: Some(STANDARD_CONDITIONS_FLAG),
        }
    };
    let conditions = if rng.next_f32() < 0.35 {
        perturb_conditions_dirichlet(&base_cond, rng.gen_range_f32(12.0, 32.0), 0.50, rng)
    } else {
        base_cond
    };
    let mechanics = MechanicTags {
        ssh_charges,
        material_miracle_charges: 0,
        final_appraisal_scenario: false,
        trained_eye_eligible: false,
        splendorous_good_bonus: rng.next_f32() < 0.45,
        specialist: rng.next_f32() < 0.45,
    };

    let spec = ExpertRecipeSpec {
        name_cn: format!(
            "课程v1常规4球TopTier(Lv{job_level},D{max_durability},CP{max_cp},SSH{ssh_charges})"
        ),
        recipe_level,
        max_progress,
        max_quality,
        max_durability,
        base_progress,
        base_quality,
        req_craftsmanship: 0,
        job_level,
        max_cp,
        is_expert: false,
        is_collectable,
        manipulation_unlocked: true,
        specialist: mechanics.specialist,
        conditions,
        recipe_id: None,
        target_quality: Some(max_quality),
        recipe_job_level: job_level,
        stellar_steady_hand_charges: ssh_charges,
        material_miracle_charges: 0,
        match_source: RecipeMatchSource::ManualPreset,
        splendorous_good_bonus: mechanics.splendorous_good_bonus,
        quality_tiers,
        utility_weights,
    };
    debug_assert!(!is_spec_bench56_holdout(&spec));
    debug_assert!(!is_spec_val_ood_v1_reserved(&spec));

    CurriculumTaskV1 {
        spec,
        quality_tiers,
        utility_weights,
        step_cost_u: sample_step_cost_u(rng),
        horizon_limit: None,
        mechanics,
        wing: CurriculumWing::WingBSynthetic,
        level_tier: LevelTier::Lv91To100,
        utility_corner,
    }
}

/// Returns `true` when `t` matches the Bucket-2 Lv80–89 historical expert profile
/// (`is_expert = true`, `80 <= job_level <= 89`, covering 5.x/5.51 Ishgard & Resplendent).
pub fn is_b2_lv80_89_historical_expert_task(t: &CurriculumTaskV1) -> bool {
    t.spec.is_expert && (80..=89).contains(&t.spec.job_level)
}

/// Returns `true` when `t` matches the expanded Bucket-2 Lv80–90 historical expert profile
/// (`is_expert = true`, `80 <= job_level <= 90`, covering 5.x Ishgard/Resplendent + 6.x Endwalker).
pub fn is_b2_lv80_90_historical_expert_task(t: &CurriculumTaskV1) -> bool {
    t.spec.is_expert && (80..=90).contains(&t.spec.job_level)
}

/// Returns `true` when `t` is a Lv90 expert task (`is_expert = true`, `job_level == 90`).
pub fn is_lv90_expert_task(t: &CurriculumTaskV1) -> bool {
    t.spec.is_expert && t.spec.job_level == 90
}

/// Returns `true` when `t` is a Lv90 hard-threshold (`reqQ > 0`) expert task.
pub fn is_lv90_hard_threshold_expert_task(t: &CurriculumTaskV1) -> bool {
    is_lv90_expert_task(t) && t.is_hard_step_quality() && t.spec.max_quality > 0
}

/// Returns `true` when `t` is a Lv90 MultiTier collectable expert task.
pub fn is_lv90_multi_tier_expert_task(t: &CurriculumTaskV1) -> bool {
    is_lv90_expert_task(t) && t.utility_corner == UtilityCorner::MultiTier && t.spec.max_quality > 0
}

/// Returns `true` when `t` is a high-pressure standard 4-ball task with `SSH >= 1`
/// (`!is_expert`, `StandardMarkov`, `tq0 >= 65`, `max_cp <= 680`, `ssh_charges >= 1`).
pub fn is_high_pressure_four_ball_ssh_task(t: &CurriculumTaskV1) -> bool {
    let s = &t.spec;
    !s.is_expert
        && s.max_quality > 0
        && s.stellar_steady_hand_charges >= 1
        && s.max_cp <= 680
        && matches!(
            s.conditions.transition_model,
            OrbTransitionModel::StandardMarkov { .. }
        )
        && (s.max_quality as f32 / s.base_quality.max(1) as f32) >= 65.0
}

/// Returns `true` when `t` is a Lv100 single-charge `SSH = 1` expert task.
pub fn is_lv100_ssh1_expert_task(t: &CurriculumTaskV1) -> bool {
    t.spec.is_expert && t.spec.job_level == 100 && t.spec.stellar_steady_hand_charges == 1
}

/// Returns `true` when `t` is a Lv100 low-CP (`<= 580`) expert task.
pub fn is_lv100_low_cp_expert_task(t: &CurriculumTaskV1) -> bool {
    t.spec.is_expert && t.spec.job_level == 100 && t.spec.max_cp <= 580
}

/// Returns `true` when `t` matches the Bucket-3 tight-CP 4-ball `StandardHq` profile
/// (`is_expert = false`, `StandardMarkov` 4-ball, `StandardHq`, `max_quality > 0`,
/// tight CP `<= 690` and challenging quality ratio `max_quality / base_quality >= 52`).
pub fn is_b3_tight_cp_four_ball_standard_hq_task(t: &CurriculumTaskV1) -> bool {
    !t.spec.is_expert
        && t.spec.max_quality > 0
        && t.utility_corner == UtilityCorner::StandardHq
        && matches!(
            t.spec.conditions.transition_model,
            OrbTransitionModel::StandardMarkov { .. }
        )
        && t.spec.max_cp <= 690
        && (t.spec.max_quality as f32 / t.spec.base_quality.max(1) as f32) >= 52.0
}

/// Dedicated sampler for expanded Bucket-2 Lv80–90 historical experts:
/// - ~55% Lv80–89 (5.x/5.51 Ishgard & Resplendent)
/// - ~45% Lv90 (6.x Endwalker hard-threshold `reqQ > 0` + collectable experts)
///
/// Uses non-holdout EXD Lv80–90 expert recipes (Wing A) or procedural Lv80–90 synthesis (Wing B)
/// with strictly zero leakage against `BENCH56` and `val_ood_v1`.
fn sample_b2_lv80_90_historical_expert_task(
    use_wing_a: bool,
    rng: &mut FastRng,
) -> CurriculumTaskV1 {
    let want_lv90 = rng.next_f32() < 0.56;
    if use_wing_a {
        let cat = CleanExdCatalog::global();
        let pool = if want_lv90 && !cat.train_lv90_expert.is_empty() {
            &cat.train_lv90_expert
        } else {
            &cat.train_lv80_89_expert
        };
        if !pool.is_empty() {
            for _ in 0..16 {
                let entry = &pool[rng.gen_usize(pool.len())];
                let lv_ok = if want_lv90 {
                    entry.rlvl_job_level == 90
                } else {
                    (80..=89).contains(&entry.rlvl_job_level)
                };
                if !entry.recipe.is_expert || !lv_ok {
                    continue;
                }
                if let Some(mut task) =
                    instantiate_clean_exd_entry(entry, LevelTier::Lv80To90, false, rng)
                    && is_b2_lv80_90_historical_expert_task(&task)
                {
                    // 6.x Lv90 & 5.x Lv80-89 historical experts do not carry 7.x cosmic duty actions.
                    task.spec.stellar_steady_hand_charges = 0;
                    task.spec.material_miracle_charges = 0;
                    task.mechanics.ssh_charges = 0;
                    task.mechanics.material_miracle_charges = 0;
                    if want_lv90 && task.spec.max_quality > 0 {
                        // Balance Lv90 hard-threshold (reqQ > 0) ~50% vs collectable/multi-tier ~50%
                        // (since the lone non-holdout EXD Lv90 expert has required_quality > 0,
                        // do not force 100% of Wing A draws into HardThreshold).
                        let mq = task.spec.max_quality;
                        if rng.next_f32() < 0.48 {
                            let q_req = if entry.recipe.required_quality > 0 {
                                entry.recipe.required_quality.min(mq)
                            } else {
                                mq
                            };
                            task.quality_tiers = [q_req, q_req, q_req];
                            task.utility_weights = UtilityWeights::hard_threshold();
                            task.utility_corner = UtilityCorner::HardThreshold;
                            task.spec.quality_tiers = task.quality_tiers;
                            task.spec.utility_weights = task.utility_weights;
                            task.spec.target_quality = Some(q_req);
                        } else {
                            let q1 = ((mq as f32 * 0.50).round() as u32)
                                .clamp(1, mq.saturating_sub(2).max(1));
                            let q2 = ((mq as f32 * 0.75).round() as u32)
                                .clamp(q1 + 1, mq.saturating_sub(1).max(q1 + 1));
                            task.quality_tiers = [q1, q2, mq];
                            task.utility_weights = UtilityWeights::multi_tier(0.20, 0.30, 0.50);
                            task.utility_corner = UtilityCorner::MultiTier;
                            task.spec.quality_tiers = task.quality_tiers;
                            task.spec.utility_weights = task.utility_weights;
                            task.spec.target_quality = Some(mq);
                            task.spec.is_collectable = true;
                        }
                    }
                    return task;
                }
            }
        }
    }

    if want_lv90 {
        const LV90_EXP_DURS: [u16; 4] = [55, 60, 65, 70];
        const LV90_EXP_FLAGS: [u16; 5] = [435, 499, 627, 995, 1011];
        let max_durability = LV90_EXP_DURS[rng.gen_usize(LV90_EXP_DURS.len())];
        let job_level = 90u8;
        let recipe_level = rng.gen_range_i32(611, 648) as u16;
        let base_progress = rng.gen_range_i32(190, 310) as u32;
        let base_quality = rng.gen_range_i32(215, 360) as u32;
        let max_cp = rng.gen_range_i32(635, 735) as u16;
        // Calibrate synthetic Lv90 expert upper tail jointly with (D/60, CP/700) into the
        // expanded 6.x solvable envelope (tp0 up to 44.0 covering long-progress Lv90 experts,
        // tq0 in [52.0, 86.0]).
        let dur_scale = (f32::from(max_durability) / 60.0).clamp(0.88, 1.18);
        let cp_scale = (f32::from(max_cp) / 700.0).clamp(0.90, 1.06);
        let budget_scale = (dur_scale * cp_scale).sqrt();
        let tilde_p0 = (rng.gen_range_f32(18.0, 41.0) * budget_scale).clamp(16.0, 44.0);
        let tilde_q0 = (rng.gen_range_f32(52.0, 82.0) * budget_scale).clamp(52.0, 86.0);
        let max_quality = ((tilde_q0 * base_quality as f32).round() as u32).max(base_quality * 14);
        let raw_max_progress =
            ((tilde_p0 * base_progress as f32).round() as u32).max(base_progress * 5);
        let max_progress =
            sanitize_synthetic_key(recipe_level, raw_max_progress, max_quality, max_durability);

        let is_hard = rng.next_f32() < 0.48;
        let (quality_tiers, utility_weights, utility_corner, is_collectable) = if is_hard {
            let q_req = if rng.next_f32() < 0.25 {
                ((max_quality as f32 * rng.gen_range_f32(0.90, 0.99)).round() as u32)
                    .clamp(1, max_quality)
            } else {
                max_quality
            };
            (
                [q_req, q_req, q_req],
                UtilityWeights::hard_threshold(),
                UtilityCorner::HardThreshold,
                false,
            )
        } else {
            let q3 = if rng.next_f32() < 0.35 {
                ((max_quality as f32 * rng.gen_range_f32(0.82, 0.95)).round() as u32)
                    .clamp(3, max_quality.saturating_sub(1).max(3))
            } else {
                max_quality
            };
            let q1 = ((q3 as f32 * rng.gen_range_f32(0.42, 0.54)).round() as u32)
                .clamp(1, q3.saturating_sub(2).max(1));
            let q2 = ((q3 as f32 * rng.gen_range_f32(0.68, 0.80)).round() as u32)
                .clamp(q1 + 1, q3.saturating_sub(1).max(q1 + 1));
            (
                [q1, q2, q3],
                UtilityWeights::multi_tier(0.20, 0.30, 0.50),
                UtilityCorner::MultiTier,
                true,
            )
        };
        let flag = LV90_EXP_FLAGS[rng.gen_usize(LV90_EXP_FLAGS.len())];
        let conditions = if rng.next_f32() < 0.75 {
            let base = ConditionWeights::from_conditions_flag(flag);
            if rng.next_f32() < 0.70 {
                perturb_conditions_dirichlet(&base, rng.gen_range_f32(6.0, 26.0), 0.10, rng)
            } else {
                base
            }
        } else {
            sample_expert_orb_dynamics(None, rng)
        };
        let mechanics = MechanicTags {
            ssh_charges: 0,
            material_miracle_charges: 0,
            final_appraisal_scenario: rng.next_f32() < 0.06,
            trained_eye_eligible: false,
            splendorous_good_bonus: rng.next_f32() < 0.45,
            specialist: rng.next_f32() < 0.45,
        };
        let spec = ExpertRecipeSpec {
            name_cn: format!(
                "课程v1_Lv90高难B2({},D{max_durability},CP{max_cp})",
                if is_hard { "硬门槛" } else { "收藏" }
            ),
            recipe_level,
            max_progress,
            max_quality,
            max_durability,
            base_progress,
            base_quality,
            req_craftsmanship: 0,
            job_level,
            max_cp,
            is_expert: true,
            is_collectable,
            manipulation_unlocked: true,
            specialist: mechanics.specialist,
            conditions,
            recipe_id: None,
            target_quality: Some(quality_tiers[2]),
            recipe_job_level: job_level,
            stellar_steady_hand_charges: 0,
            material_miracle_charges: 0,
            match_source: RecipeMatchSource::ManualPreset,
            splendorous_good_bonus: mechanics.splendorous_good_bonus,
            quality_tiers,
            utility_weights,
        };
        debug_assert!(!is_spec_bench56_holdout(&spec));
        debug_assert!(!is_spec_val_ood_v1_reserved(&spec));

        return CurriculumTaskV1 {
            spec,
            quality_tiers,
            utility_weights,
            step_cost_u: sample_step_cost_u(rng),
            horizon_limit: sample_horizon_limit_with_prob(max_durability, true, 0.15, rng),
            mechanics,
            wing: CurriculumWing::WingBSynthetic,
            level_tier: LevelTier::Lv80To90,
            utility_corner,
        };
    }

    const B2_EXP_DURS: [u16; 6] = [50, 55, 60, 65, 70, 80];
    let max_durability = B2_EXP_DURS[rng.gen_usize(B2_EXP_DURS.len())];
    let job_level = if rng.next_f32() < 0.72 {
        80u8
    } else {
        rng.gen_range_i32(81, 89) as u8
    };
    let recipe_level = if job_level == 80 {
        rng.gen_range_i32(430, 518) as u16
    } else {
        rng.gen_range_i32(520, 610) as u16
    };
    let base_progress = rng.gen_range_i32(150, 275) as u32;
    let base_quality = rng.gen_range_i32(180, 340) as u32;
    let max_cp = rng.gen_range_i32(490, 695) as u16;
    let dur_scale = (f32::from(max_durability) / 60.0).clamp(0.75, 1.35);
    let cp_scale = (f32::from(max_cp) / 620.0).clamp(0.75, 1.20);
    let tilde_p0 = rng.gen_range_f32(16.0, 38.0) * dur_scale.sqrt();
    let tilde_q0 = rng.gen_range_f32(48.0, 102.0) * (dur_scale * cp_scale).sqrt().clamp(0.75, 1.30);
    let max_quality = ((tilde_q0 * base_quality as f32).round() as u32).max(base_quality * 12);
    let raw_max_progress =
        ((tilde_p0 * base_progress as f32).round() as u32).max(base_progress * 4);
    let max_progress =
        sanitize_synthetic_key(recipe_level, raw_max_progress, max_quality, max_durability);

    let (quality_tiers, utility_weights, utility_corner, is_collectable) = if rng.next_f32() < 0.50
    {
        let q3 = if rng.next_f32() < 0.35 {
            ((max_quality as f32 * rng.gen_range_f32(0.82, 0.95)).round() as u32)
                .clamp(3, max_quality.saturating_sub(1).max(3))
        } else {
            max_quality
        };
        let q1 = ((q3 as f32 * rng.gen_range_f32(0.42, 0.54)).round() as u32)
            .clamp(1, q3.saturating_sub(2).max(1));
        let q2 = ((q3 as f32 * rng.gen_range_f32(0.68, 0.80)).round() as u32)
            .clamp(q1 + 1, q3.saturating_sub(1).max(q1 + 1));
        (
            [q1, q2, q3],
            UtilityWeights::multi_tier(0.20, 0.30, 0.50),
            UtilityCorner::MultiTier,
            true,
        )
    } else {
        let (qt, uw, uc) = sample_utility_and_tiers(max_quality, true, rng);
        (qt, uw, uc, false)
    };
    const LV80_89_EXP_FLAGS: [u16; 3] = [115, 483, 499];
    let conditions = if rng.next_f32() < 0.78 {
        let flag = LV80_89_EXP_FLAGS[rng.gen_usize(LV80_89_EXP_FLAGS.len())];
        let base = ConditionWeights::from_conditions_flag(flag);
        if rng.next_f32() < 0.55 {
            perturb_conditions_dirichlet(&base, rng.gen_range_f32(6.0, 26.0), 0.10, rng)
        } else {
            base
        }
    } else {
        sample_expert_orb_dynamics(None, rng)
    };
    let mechanics = MechanicTags {
        ssh_charges: 0,
        material_miracle_charges: 0,
        final_appraisal_scenario: rng.next_f32() < 0.08,
        trained_eye_eligible: false,
        splendorous_good_bonus: rng.next_f32() < 0.45,
        specialist: rng.next_f32() < 0.45,
    };

    let spec = ExpertRecipeSpec {
        name_cn: format!("课程v1历史高难B2(Lv{job_level},D{max_durability},CP{max_cp})"),
        recipe_level,
        max_progress,
        max_quality,
        max_durability,
        base_progress,
        base_quality,
        req_craftsmanship: 0,
        job_level,
        max_cp,
        is_expert: true,
        is_collectable,
        manipulation_unlocked: true,
        specialist: mechanics.specialist,
        conditions,
        recipe_id: None,
        target_quality: if utility_weights.w_hq < 1e-5 && quality_tiers[2] > 0 {
            Some(quality_tiers[2])
        } else {
            None
        },
        recipe_job_level: job_level,
        stellar_steady_hand_charges: 0,
        material_miracle_charges: 0,
        match_source: RecipeMatchSource::ManualPreset,
        splendorous_good_bonus: mechanics.splendorous_good_bonus,
        quality_tiers,
        utility_weights,
    };
    debug_assert!(!is_spec_bench56_holdout(&spec));
    debug_assert!(!is_spec_val_ood_v1_reserved(&spec));

    CurriculumTaskV1 {
        spec,
        quality_tiers,
        utility_weights,
        step_cost_u: sample_step_cost_u(rng),
        horizon_limit: sample_horizon_limit_with_prob(max_durability, true, 0.22, rng),
        mechanics,
        wing: CurriculumWing::WingBSynthetic,
        level_tier: LevelTier::Lv80To90,
        utility_corner,
    }
}

/// Dedicated sampler for Bucket-3 tight-CP 4-ball `StandardHq` (`gear 0.03..0.28`, non-expert
/// `StandardMarkov` 4-ball, tight CP `<= 690`) closing the Bucket-3 under-trained sub-bucket.
fn sample_b3_tight_cp_four_ball_standard_hq_task(
    use_wing_a: bool,
    rng: &mut FastRng,
) -> CurriculumTaskV1 {
    let inject_ssh = rng.next_f32() < 0.42;
    let ssh_charges: u8 = if inject_ssh {
        if rng.next_f32() < 0.40 { 1 } else { 2 }
    } else {
        0
    };
    if use_wing_a {
        let cat = CleanExdCatalog::global();
        let pool = &cat.train_lv91_100;
        if !pool.is_empty() {
            for _ in 0..12 {
                let entry = &pool[rng.gen_usize(pool.len())];
                if entry.recipe.is_expert || entry.max_quality == 0 {
                    continue;
                }
                let Some(mut task) =
                    instantiate_clean_exd_entry(entry, LevelTier::Lv91To100, false, rng)
                else {
                    continue;
                };
                if task.spec.max_quality == 0 || task.spec.is_expert {
                    continue;
                }
                // Tight-gear (0.03..0.28) tight-CP StandardHq / MultiTier+SSH profile matching Bucket 3
                let gear_tier = rng.gen_range_f32(0.03, 0.28);
                let target_tp =
                    (28.0 - gear_tier * 12.0 + rng.gen_range_f32(-2.0, 2.0)).clamp(16.0, 34.0);
                let target_tq = if ssh_charges > 0 {
                    (86.0 - gear_tier * 24.0 + rng.gen_range_f32(-4.0, 4.0)).clamp(66.0, 96.0)
                } else {
                    (84.0 - gear_tier * 32.0 + rng.gen_range_f32(-4.0, 4.0)).clamp(58.0, 96.0)
                };
                let mq = task.spec.max_quality;
                let mp = task.spec.max_progress;
                task.spec.base_progress = ((mp as f32 / target_tp).round() as u32).max(40);
                task.spec.base_quality = ((mq as f32 / target_tq).round() as u32).max(40);
                task.spec.max_cp = (530.0 + gear_tier * 400.0 + rng.gen_range_f32(-30.0, 30.0))
                    .clamp(500.0, 680.0) as u16;
                let cal = CalibratedOrbModel::cn_live_755();
                task.spec.conditions = ConditionWeights::calibrated_standard_for_level(
                    task.spec.job_level,
                    task.spec.recipe_level.max(560),
                    &cal,
                );
                let use_multi_tier = ssh_charges > 0 && rng.next_f32() < 0.35;
                let (tiers, w, corner, is_col, target_q) = if use_multi_tier {
                    let q1 = ((mq as f32 * rng.gen_range_f32(0.42, 0.54)).round() as u32)
                        .clamp(1, mq.saturating_sub(2).max(1));
                    let q2 = ((mq as f32 * rng.gen_range_f32(0.68, 0.80)).round() as u32)
                        .clamp(q1 + 1, mq.saturating_sub(1).max(q1 + 1));
                    (
                        [q1, q2, mq],
                        UtilityWeights::multi_tier(0.20, 0.30, 0.50),
                        UtilityCorner::MultiTier,
                        true,
                        Some(mq),
                    )
                } else {
                    let w = if rng.next_f32() < 0.65 {
                        UtilityWeights::continuous_hq()
                    } else {
                        UtilityWeights::hq_with_full_bonus(rng.gen_range_f32(0.15, 0.45))
                    };
                    ([mq, mq, mq], w, UtilityCorner::StandardHq, false, None)
                };
                task.spec.quality_tiers = tiers;
                task.spec.utility_weights = w;
                task.spec.is_collectable = is_col;
                task.spec.target_quality = target_q;
                task.spec.stellar_steady_hand_charges = ssh_charges;
                task.spec.material_miracle_charges = 0;
                task.quality_tiers = tiers;
                task.utility_weights = w;
                task.utility_corner = corner;
                task.mechanics.ssh_charges = ssh_charges;
                task.mechanics.material_miracle_charges = 0;
                task.mechanics.trained_eye_eligible = false;
                if use_multi_tier || is_b3_tight_cp_four_ball_standard_hq_task(&task) {
                    return task;
                }
            }
        }
    }

    const B3_DURS: [u16; 7] = [35, 40, 50, 55, 60, 70, 80];
    const B3_SSH_DURS: [u16; 3] = [50, 55, 60];
    let max_durability = if ssh_charges > 0 {
        B3_SSH_DURS[rng.gen_usize(B3_SSH_DURS.len())]
    } else {
        B3_DURS[rng.gen_usize(B3_DURS.len())]
    };
    let job_level = if ssh_charges > 0 || rng.next_f32() < 0.78 {
        100u8
    } else {
        rng.gen_range_i32(91, 99) as u8
    };
    let recipe_level = rng.gen_range_i32(650, 775) as u16;
    let gear_tier = rng.gen_range_f32(0.03, 0.28);
    let base_progress = rng.gen_range_i32(210, 340) as u32;
    let base_quality = rng.gen_range_i32(230, 380) as u32;
    let max_cp =
        (530.0 + gear_tier * 400.0 + rng.gen_range_f32(-30.0, 30.0)).clamp(500.0, 680.0) as u16;
    let dur_scale = (f32::from(max_durability) / 70.0).clamp(0.60, 1.15);
    let final_appraisal_scenario = ssh_charges == 0 && rng.next_f32() < 0.16;
    let tilde_p0 = if final_appraisal_scenario {
        rng.gen_range_f32(4.5, 9.5)
    } else {
        (28.0 - gear_tier * 12.0 + rng.gen_range_f32(-2.0, 2.0)) * dur_scale.sqrt()
    };
    let tilde_q0 = if ssh_charges > 0 {
        rng.gen_range_f32(66.0, 96.0)
    } else {
        ((82.0 - gear_tier * 28.0 + rng.gen_range_f32(-4.0, 4.0)) * dur_scale.sqrt())
            .clamp(56.0, 96.0)
    };
    let max_quality = ((tilde_q0 * base_quality as f32).round() as u32).max(base_quality * 55);
    let raw_max_progress =
        ((tilde_p0 * base_progress as f32).round() as u32).max(base_progress * 3);
    let max_progress =
        sanitize_synthetic_key(recipe_level, raw_max_progress, max_quality, max_durability);

    let use_multi_tier = ssh_charges > 0 && rng.next_f32() < 0.35;
    let (quality_tiers, utility_weights, utility_corner, is_collectable, target_quality) =
        if use_multi_tier {
            let q1 = ((max_quality as f32 * rng.gen_range_f32(0.42, 0.54)).round() as u32)
                .clamp(1, max_quality.saturating_sub(2).max(1));
            let q2 = ((max_quality as f32 * rng.gen_range_f32(0.68, 0.80)).round() as u32)
                .clamp(q1 + 1, max_quality.saturating_sub(1).max(q1 + 1));
            (
                [q1, q2, max_quality],
                UtilityWeights::multi_tier(0.20, 0.30, 0.50),
                UtilityCorner::MultiTier,
                true,
                Some(max_quality),
            )
        } else {
            let w = if rng.next_f32() < 0.65 {
                UtilityWeights::continuous_hq()
            } else {
                UtilityWeights::hq_with_full_bonus(rng.gen_range_f32(0.15, 0.45))
            };
            (
                [max_quality, max_quality, max_quality],
                w,
                UtilityCorner::StandardHq,
                false,
                None,
            )
        };
    let cal = CalibratedOrbModel::cn_live_755();
    let base_cond =
        ConditionWeights::calibrated_standard_for_level(job_level, recipe_level.max(560), &cal);
    let conditions = if rng.next_f32() < 0.35 {
        perturb_conditions_dirichlet(&base_cond, rng.gen_range_f32(12.0, 32.0), 0.50, rng)
    } else {
        base_cond
    };
    let mechanics = MechanicTags {
        ssh_charges,
        material_miracle_charges: 0,
        final_appraisal_scenario,
        trained_eye_eligible: false,
        splendorous_good_bonus: rng.next_f32() < 0.45,
        specialist: rng.next_f32() < 0.45,
    };

    let spec = ExpertRecipeSpec {
        name_cn: format!(
            "课程v1紧CP4球StdHQ(Lv{job_level},D{max_durability},CP{max_cp},SSH{ssh_charges})"
        ),
        recipe_level,
        max_progress,
        max_quality,
        max_durability,
        base_progress,
        base_quality,
        req_craftsmanship: 0,
        job_level,
        max_cp,
        is_expert: false,
        is_collectable,
        manipulation_unlocked: true,
        specialist: mechanics.specialist,
        conditions,
        recipe_id: None,
        target_quality,
        recipe_job_level: job_level,
        stellar_steady_hand_charges: ssh_charges,
        material_miracle_charges: 0,
        match_source: RecipeMatchSource::ManualPreset,
        splendorous_good_bonus: mechanics.splendorous_good_bonus,
        quality_tiers,
        utility_weights,
    };
    debug_assert!(!is_spec_bench56_holdout(&spec));
    debug_assert!(!is_spec_val_ood_v1_reserved(&spec));

    let horizon_limit = sample_horizon_limit_with_prob(max_durability, false, 0.22, rng);
    CurriculumTaskV1 {
        spec,
        quality_tiers,
        utility_weights,
        step_cost_u: sample_step_cost_u_for_train(horizon_limit.is_some(), rng),
        horizon_limit,
        mechanics,
        wing: CurriculumWing::WingBSynthetic,
        level_tier: LevelTier::Lv91To100,
        utility_corner,
    }
}

/// Sample one universal 2.0–8.0+ zero-leakage training task:
/// - **45% Wing A** (remaining non-holdout real EXD recipes) + **55% Wing B** (procedural synthesis)
/// - **Level distribution**: 11.5% Lv50–64, 9.0% Lv65–79, 19.5% Lv80–90 (expanded B2 Lv80–90
///   covering both 5.x Lv80–89 and 6.x Lv90 hard-threshold + collectable experts), 52.0% Lv91–100
///   (with ~18% Bucket-4 hard-threshold endgame expert [22% Robust+Sturdy / 18% RobustOnly_pS0 /
///   60% NoRobust], ~9% normal 4-ball `TopTier` `Q_3=Q_max`, and ~8% B3 tight-CP 4-ball
///   `StandardHq` `gear 0.03..0.28`), 8.0% 8.0 Lv110
/// - **Strictly 0 overlap** with `BENCH56_HOLDOUT_RECIPE_IDS` and `BENCH56_HOLDOUT_KEYS`.
pub fn sample_curriculum_v1_task(rng: &mut FastRng) -> CurriculumTaskV1 {
    let tier = sample_level_tier(rng);
    const LV91_100_BUCKET4_WING_B_PROB: f32 = 0.340;
    const LV91_100_SSH1_EXPERT_PROB: f32 = 0.072;
    const LV91_100_NORMAL_TOP_TIER_PROB: f32 = 0.095;
    const LV91_100_B3_TIGHT_STD_HQ_PROB: f32 = 0.125;
    const LV80_90_HISTORICAL_EXPERT_PROB: f32 = 0.600;
    const WING_A_PROB_NON_B4_NON_EXT80: f32 = 0.45 / 0.720;

    let task = if tier == LevelTier::Lv91To100 {
        let sub = rng.next_f32();
        if sub < LV91_100_BUCKET4_WING_B_PROB {
            sample_wing_b_bucket4_hard_expert(rng)
        } else if sub < LV91_100_BUCKET4_WING_B_PROB + LV91_100_SSH1_EXPERT_PROB {
            sample_wing_b_lv100_ssh1_expert(rng)
        } else if sub
            < LV91_100_BUCKET4_WING_B_PROB
                + LV91_100_SSH1_EXPERT_PROB
                + LV91_100_NORMAL_TOP_TIER_PROB
        {
            sample_normal_four_ball_top_tier_task(
                rng.next_f32() < WING_A_PROB_NON_B4_NON_EXT80,
                rng,
            )
        } else if sub
            < LV91_100_BUCKET4_WING_B_PROB
                + LV91_100_SSH1_EXPERT_PROB
                + LV91_100_NORMAL_TOP_TIER_PROB
                + LV91_100_B3_TIGHT_STD_HQ_PROB
        {
            sample_b3_tight_cp_four_ball_standard_hq_task(
                rng.next_f32() < WING_A_PROB_NON_B4_NON_EXT80,
                rng,
            )
        } else if rng.next_f32() < WING_A_PROB_NON_B4_NON_EXT80 {
            sample_wing_a_task(tier, rng).unwrap_or_else(|| sample_wing_b_task(tier, rng))
        } else {
            sample_wing_b_task(tier, rng)
        }
    } else if tier == LevelTier::Lv80To90 && rng.next_f32() < LV80_90_HISTORICAL_EXPERT_PROB {
        sample_b2_lv80_90_historical_expert_task(rng.next_f32() < WING_A_PROB_NON_B4_NON_EXT80, rng)
    } else if tier != LevelTier::Ext80Lv110 && rng.next_f32() < WING_A_PROB_NON_B4_NON_EXT80 {
        sample_wing_a_task(tier, rng).unwrap_or_else(|| sample_wing_b_task(tier, rng))
    } else {
        sample_wing_b_task(tier, rng)
    };
    debug_assert!(!is_spec_bench56_holdout(&task.spec));
    task
}

/// Configurable targeted reinforcement for Phase-0 weak regimes, preserving the ~13.2%
/// authentic 11-state `Robust` share, `Lv90` expert coverage, and strict 0-leakage guarantees
/// against `BENCH56` (71 recipe IDs / 63 4-tuples) and `val_ood_v1`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CurriculumBoostConfig {
    /// Additional target share routed to Lv100 Bucket-4 non-Robust hard-threshold experts
    /// (`4c_B4_NoRobust`), drawn exclusively from the non-protected general pool.
    /// Default `0.05` (`+5.0 pp`, lifting `4c_B4_NoRobust` from ~10.8% to ~15.8%).
    pub b4_no_robust_boost: f32,
    /// Additional target share routed to `Lv50–64` no-Manipulation boundary crafts,
    /// drawn exclusively from the non-protected general pool.
    /// Default `0.03` (`+3.0 pp`, lifting `Lv50–64 NoManip` from ~11.5% to ~14.5%).
    pub lv50_64_no_manip_boost: f32,
}

impl Default for CurriculumBoostConfig {
    fn default() -> Self {
        Self {
            b4_no_robust_boost: 0.05,
            lv50_64_no_manip_boost: 0.03,
        }
    }
}

impl CurriculumBoostConfig {
    /// Disable all targeted boosts (bit-identical to baseline `sample_curriculum_v1_task`).
    #[inline]
    pub const fn none() -> Self {
        Self {
            b4_no_robust_boost: 0.0,
            lv50_64_no_manip_boost: 0.0,
        }
    }

    #[inline]
    pub fn is_zero(&self) -> bool {
        self.b4_no_robust_boost <= 1e-6 && self.lv50_64_no_manip_boost <= 1e-6
    }
}

/// Returns `true` when `t` matches the Bucket-4 non-Robust hard-threshold expert profile
/// (`4c_B4_NoRobust`: `is_bucket4_hard_expert_task(t)` and `p_Robust == 0`).
#[inline]
pub fn is_b4_no_robust_hard_expert_task(t: &CurriculumTaskV1) -> bool {
    is_bucket4_hard_expert_task(t) && t.spec.conditions.prob_of(CraftCondition::Robust) <= 1e-6
}

/// Returns `true` when `t` is a `Lv50–64` no-Manipulation boundary craft.
#[inline]
pub fn is_lv50_64_no_manip_task(t: &CurriculumTaskV1) -> bool {
    t.level_tier == LevelTier::Lv50To64
        && (50..=64).contains(&t.spec.job_level)
        && !t.spec.manipulation_unlocked
}

/// Returns `true` when `t` is a `Lv80–89` Expert craft (including `Lv80–89 Expert MultiTier`,
/// protected from boost dilution in ExIt 2.0).
#[inline]
pub fn is_lv80_89_expert_task(t: &CurriculumTaskV1) -> bool {
    (80..=89).contains(&t.spec.job_level) && t.spec.is_expert
}

/// Dedicated Wing-B procedural sampler strictly generating `4c_B4_NoRobust` Lv100 hard-threshold
/// experts (zero `Robust`, diverse non-Robust flags + Dirichlet perturbations, zero leakage).
fn sample_wing_b_bucket4_no_robust_hard_expert(rng: &mut FastRng) -> CurriculumTaskV1 {
    const B4_DURS: [u16; 6] = [50, 55, 60, 65, 70, 80];
    let max_durability = B4_DURS[rng.gen_usize(B4_DURS.len())];
    let job_level = 100u8;
    let recipe_level = rng.gen_range_i32(680, 785) as u16;
    let base_progress = rng.gen_range_i32(230, 410) as u32;
    let base_quality = rng.gen_range_i32(250, 470) as u32;
    let cp_roll = rng.next_f32();
    let (max_cp, low_cp_tail) = if cp_roll < 0.15 {
        (rng.gen_range_i32(530, 580) as u16, true)
    } else if cp_roll < 0.40 {
        (rng.gen_range_i32(580, 680) as u16, false)
    } else {
        (rng.gen_range_i32(680, 840) as u16, false)
    };

    let dur_scale = (f32::from(max_durability) / 60.0).clamp(0.75, 1.35);
    let cp_scale = (f32::from(max_cp) / 700.0).clamp(0.75, 1.25);
    let tilde_p0 = rng.gen_range_f32(18.0, 42.0) * dur_scale.sqrt();
    let tilde_q0 = if low_cp_tail {
        rng.gen_range_f32(80.0, 115.0)
    } else {
        rng.gen_range_f32(52.0, 108.0) * (dur_scale * cp_scale).sqrt().clamp(0.75, 1.35)
    };

    let max_quality = ((tilde_q0 * base_quality as f32).round() as u32).max(base_quality * 16);
    let raw_max_progress =
        ((tilde_p0 * base_progress as f32).round() as u32).max(base_progress * 6);
    let max_progress =
        sanitize_synthetic_key(recipe_level, raw_max_progress, max_quality, max_durability);

    let mechanics = MechanicTags {
        ssh_charges: 0,
        material_miracle_charges: 0,
        final_appraisal_scenario: false,
        trained_eye_eligible: false,
        splendorous_good_bonus: rng.next_f32() < 0.45,
        specialist: rng.next_f32() < 0.45,
    };

    let base = if rng.next_f32() < 0.72 {
        let (_, f) =
            EXPERT_RLVL_CONDITIONS_FLAGS[rng.gen_usize(EXPERT_RLVL_CONDITIONS_FLAGS.len())];
        ConditionWeights::from_conditions_flag(f & !(1 << 10))
    } else {
        const POOL: [CraftCondition; 7] = [
            CraftCondition::Good,
            CraftCondition::Centered,
            CraftCondition::Sturdy,
            CraftCondition::Pliant,
            CraftCondition::Malleable,
            CraftCondition::Primed,
            CraftCondition::GoodOmen,
        ];
        let mut idxs = [0usize, 1, 2, 3, 4, 5, 6];
        rng.shuffle(&mut idxs);
        let k = 2 + rng.gen_usize(6);
        let mut entries = Vec::with_capacity(k + 1);
        entries.push((CraftCondition::Normal, rng.gen_range_f32(0.14, 0.38)));
        for &idx in &idxs[..k] {
            entries.push((POOL[idx], rng.gen_range_f32(0.06, 0.26)));
        }
        ConditionWeights::from_entries(entries)
    };
    let conditions = if rng.next_f32() < 0.72 {
        perturb_conditions_dirichlet(&base, rng.gen_range_f32(4.0, 28.0), 0.08, rng)
    } else {
        base
    };
    let quality_tiers = [max_quality, max_quality, max_quality];
    let utility_weights = UtilityWeights::hard_threshold();

    let spec = ExpertRecipeSpec {
        name_cn: format!("课程v1无强韧高难4c(Lv100,D{max_durability},CP{max_cp})"),
        recipe_level,
        max_progress,
        max_quality,
        max_durability,
        base_progress,
        base_quality,
        req_craftsmanship: 0,
        job_level,
        max_cp,
        is_expert: true,
        is_collectable: false,
        manipulation_unlocked: true,
        specialist: mechanics.specialist,
        conditions,
        recipe_id: None,
        target_quality: Some(max_quality),
        recipe_job_level: job_level,
        stellar_steady_hand_charges: 0,
        material_miracle_charges: 0,
        match_source: RecipeMatchSource::ManualPreset,
        splendorous_good_bonus: mechanics.splendorous_good_bonus,
        quality_tiers,
        utility_weights,
    };

    debug_assert!(!is_spec_bench56_holdout(&spec));
    debug_assert!(!is_spec_val_ood_v1_reserved(&spec));

    CurriculumTaskV1 {
        spec,
        quality_tiers,
        utility_weights,
        step_cost_u: sample_step_cost_u_for_train(false, rng),
        horizon_limit: None,
        mechanics,
        wing: CurriculumWing::WingBSynthetic,
        level_tier: LevelTier::Lv91To100,
        utility_corner: UtilityCorner::HardThreshold,
    }
}

/// Dedicated sampler for `Lv50–64` no-Manipulation boundary crafts (45% Wing A real EXD,
/// 55% Wing B procedural covering Lv50–53 no-MM/Precise, Lv54–61 no-Careful, Lv62–64 no-Manip).
fn sample_lv50_64_no_manip_task(rng: &mut FastRng) -> CurriculumTaskV1 {
    let task = if rng.next_f32() < 0.45 {
        sample_wing_a_task(LevelTier::Lv50To64, rng)
            .unwrap_or_else(|| sample_wing_b_task(LevelTier::Lv50To64, rng))
    } else {
        sample_wing_b_task(LevelTier::Lv50To64, rng)
    };
    debug_assert!(is_lv50_64_no_manip_task(&task));
    debug_assert!(!is_spec_bench56_holdout(&task.spec));
    debug_assert!(!is_spec_val_ood_v1_reserved(&task.spec));
    task
}

/// Sample one zero-leakage `curriculum_v1` task with optional targeted boosts for
/// `4c_B4_NoRobust` and `Lv50–64` no-Manipulation boundary crafts.
///
/// Reallocates boost probability exclusively from the non-protected general pool so the
/// authentic ~13.2% 11-state `Robust` share and `Lv90` expert coverage remain strictly intact.
pub fn sample_curriculum_v1_task_with_boost(
    rng: &mut FastRng,
    boost: &CurriculumBoostConfig,
) -> CurriculumTaskV1 {
    let task = sample_curriculum_v1_task(rng);
    if boost.is_zero() {
        return task;
    }

    // Protected regimes that must never be diluted by boosts:
    // - authentic 11-state Robust (~12-15%)
    // - 8.0 OOD extrapolation Ext80Lv110 (~8.0%, >= 7.5%)
    // - Lv90 recipes (incl. Lv90 hard-threshold ~4.5% & MultiTier ~3.5%)
    // - Lv80-89 Expert (incl. MultiTier)
    // - High-pressure 4-ball + SSH (~3.5-4.5%) & Lv100 SSH=1 Expert (~3.5%)
    // - FinalAppraisal boundary scenarios
    // - existing 4c_B4_NoRobust & existing Lv50-64
    let is_protected = task.spec.conditions.prob_of(CraftCondition::Robust) > 1e-6
        || task.level_tier == LevelTier::Ext80Lv110
        || task.spec.job_level == 90
        || is_lv80_89_expert_task(&task)
        || is_high_pressure_four_ball_ssh_task(&task)
        || is_lv100_ssh1_expert_task(&task)
        || task.mechanics.final_appraisal_scenario
        || is_b4_no_robust_hard_expert_task(&task)
        || is_lv50_64_no_manip_task(&task);
    if is_protected {
        return task;
    }

    // Remaining unprotected pool accounts for ~32% of baseline draws; rescale conditional
    // trigger probs so overall additive lift matches `b4_no_robust_boost` and `lv50_64_no_manip_boost`.
    const UNPROTECTED_POOL_SHARE: f32 = 0.320;
    let p_b4 = (boost.b4_no_robust_boost.clamp(0.0, 0.25) / UNPROTECTED_POOL_SHARE).min(0.55);
    let p_lv50 = (boost.lv50_64_no_manip_boost.clamp(0.0, 0.25) / UNPROTECTED_POOL_SHARE).min(0.45);
    let roll = rng.next_f32();
    if roll < p_b4 {
        sample_wing_b_bucket4_no_robust_hard_expert(rng)
    } else if roll < p_b4 + p_lv50 {
        sample_lv50_64_no_manip_task(rng)
    } else {
        task
    }
}

/// Helper for deterministic batch sampling of `n` curriculum tasks.
pub fn sample_curriculum_v1_batch(n: usize, seed: u64) -> Vec<CurriculumTaskV1> {
    let mut rng = FastRng::new(seed);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        out.push(sample_curriculum_v1_task(&mut rng));
    }
    out
}

#[cfg(test)]
mod tests {
    use std::collections::{HashMap, HashSet};

    use super::*;
    use crate::sim::WATERWAY_CONDITIONS_FLAG;

    #[test]
    fn holdout_tables_are_strictly_sorted_and_cover_all_bench_and_cosmic_recipes() {
        assert_eq!(BENCH56_HOLDOUT_RECIPE_IDS.len(), 71);
        assert_eq!(BENCH56_HOLDOUT_KEYS.len(), 63);
        for w in BENCH56_HOLDOUT_RECIPE_IDS.windows(2) {
            assert!(
                w[0] < w[1],
                "BENCH56_HOLDOUT_RECIPE_IDS must be strictly sorted"
            );
        }
        for w in BENCH56_HOLDOUT_KEYS.windows(2) {
            assert!(w[0] < w[1], "BENCH56_HOLDOUT_KEYS must be strictly sorted");
        }
        // All 8 DoH job Waterway 7.55 IDs explicitly blocked
        for id in 38246u32..=38253 {
            assert!(is_bench56_holdout(Some(id), 1, 1, 1, 20));
        }
        // 57th recipe (37986, flag=1491) & all 7 additional cosmic mission recipes explicitly blocked
        for &id in &[36206u32, 36999, 37005, 37526, 37527, 37530, 37986, 38198] {
            assert!(is_bench56_holdout(Some(id), 1, 1, 1, 20));
        }
        assert!(is_bench56_holdout(None, 772, 7700, 26000, 50));
        assert!(is_bench56_holdout(None, 773, 7800, 25100, 60));
        // Waterway 1523 4-tuple must be intercepted even without recipe_id
        assert!(is_bench56_holdout(None, 776, 11250, 31520, 60));
        // Unrelated synthetic key must pass
        assert!(!is_bench56_holdout(None, 888, 12345, 54321, 90));

        // Exact parity check against `training/bench56_holdout.json` when present in workspace
        let json_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../training/bench56_holdout.json");
        if json_path.exists() {
            let raw = std::fs::read_to_string(&json_path).expect("read bench56_holdout.json");
            let doc: serde_json::Value =
                serde_json::from_str(&raw).expect("parse bench56_holdout.json");
            let json_ids: HashSet<u32> = doc["excluded_recipe_ids"]
                .as_array()
                .expect("excluded_recipe_ids array")
                .iter()
                .map(|v| v.as_u64().expect("u64 id") as u32)
                .collect();
            let rust_ids: HashSet<u32> = BENCH56_HOLDOUT_RECIPE_IDS.iter().copied().collect();
            assert_eq!(
                rust_ids, json_ids,
                "Rust BENCH56_HOLDOUT_RECIPE_IDS drifted from training/bench56_holdout.json"
            );
            let json_keys: HashSet<(u16, u32, u32, u16)> = doc["excluded_param_tuples"]
                .as_array()
                .expect("excluded_param_tuples array")
                .iter()
                .map(|arr| {
                    let a = arr.as_array().expect("4-tuple");
                    (
                        a[0].as_u64().unwrap() as u16,
                        a[1].as_u64().unwrap() as u32,
                        a[2].as_u64().unwrap() as u32,
                        a[3].as_u64().unwrap() as u16,
                    )
                })
                .collect();
            let rust_keys: HashSet<(u16, u32, u32, u16)> =
                BENCH56_HOLDOUT_KEYS.iter().copied().collect();
            assert_eq!(
                rust_keys, json_keys,
                "Rust BENCH56_HOLDOUT_KEYS drifted from training/bench56_holdout.json"
            );
        }
    }

    #[test]
    fn strict_zero_leakage_and_full_coverage_over_50000_sampled_tasks() {
        let val_suite = crate::val_ood_v1::build_frozen_val_ood_v1();
        let val_ids: HashSet<u32> = val_suite
            .iter()
            .filter_map(|c| c.task.spec.recipe_id)
            .collect();
        let val_keys: HashSet<(u16, u32, u32, u16)> = val_suite
            .iter()
            .map(|c| {
                let s = &c.task.spec;
                (
                    s.recipe_level,
                    s.max_progress,
                    s.max_quality,
                    s.max_durability,
                )
            })
            .collect();

        let mut rng = FastRng::new(0xC0BB_1C01_2026_5000);
        let total = 50_000usize;

        let mut wing_a = 0usize;
        let mut tier_counts: HashMap<LevelTier, usize> = HashMap::new();
        let mut dur_seen: HashSet<u16> = HashSet::new();
        let mut ssh_nonzero = 0usize;
        let mut mm_nonzero = 0usize;
        let mut fa_count = 0usize;
        let mut te_count = 0usize;
        let mut splend_count = 0usize;
        let mut spec_count = 0usize;
        let mut finite_horizon = 0usize;
        let mut orb_std_mk = 0usize;
        let mut orb_no_robust = 0usize;
        let mut orb_robust_plus_sturdy = 0usize;
        let mut orb_robust_only_ps0 = 0usize;
        let mut robust_non_1523 = 0usize;
        let mut corners_seen: HashSet<UtilityCorner> = HashSet::new();
        let mut multi_tier_lt_qmax = 0usize;
        let mut multi_tier_total = 0usize;
        let mut lv50_64_no_manip = 0usize;
        let mut lv50_64_no_mm = 0usize;
        let mut ext80_valid = 0usize;
        let mut bucket4_hard_expert = 0usize;
        let mut bucket4_robust_plus_sturdy = 0usize;
        let mut bucket4_robust_ps0 = 0usize;
        let mut bucket4_no_robust = 0usize;
        let mut normal_four_ball_top_tier = 0usize;
        let mut b2_lv80_89_hist_expert = 0usize;
        let mut b2_lv80_90_hist_expert = 0usize;
        let mut lv90_expert = 0usize;
        let mut lv90_hard_expert = 0usize;
        let mut b3_tight_cp_4ball_std_hq = 0usize;

        for _ in 0..total {
            let t = sample_curriculum_v1_task(&mut rng);
            let s = &t.spec;

            // Strict 0-leakage assertions on BOTH recipe_id and (rlvl, P, Q, D) 4-tuple against BENCH56 AND val_ood_v1!
            assert!(
                !is_spec_bench56_holdout(s),
                "BENCH56 LEAKAGE DETECTED: recipe_id={:?}, key=({}, {}, {}, {})",
                s.recipe_id,
                s.recipe_level,
                s.max_progress,
                s.max_quality,
                s.max_durability
            );
            assert!(
                !is_spec_val_ood_v1_reserved(s),
                "VAL PARTITION LEAKAGE DETECTED: recipe_id={:?}, key=({}, {}, {}, {})",
                s.recipe_id,
                s.recipe_level,
                s.max_progress,
                s.max_quality,
                s.max_durability
            );
            if let Some(id) = s.recipe_id {
                assert!(
                    !val_ids.contains(&id),
                    "training Wing A leaked val_ood_v1 recipe_id {id}"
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
                "training leaked val_ood_v1 4-tuple {key4:?} (wing={:?}, recipe_id={:?})",
                t.wing,
                s.recipe_id
            );

            if t.wing == CurriculumWing::WingAExd {
                wing_a += 1;
            }
            *tier_counts.entry(t.level_tier).or_insert(0) += 1;
            dur_seen.insert(s.max_durability);

            if t.mechanics.ssh_charges > 0 {
                ssh_nonzero += 1;
                assert!(t.mechanics.ssh_charges <= 4);
            }
            if t.mechanics.material_miracle_charges > 0 {
                mm_nonzero += 1;
                assert!(t.mechanics.material_miracle_charges <= 4);
                assert_eq!(
                    s.material_miracle_charges,
                    t.mechanics.material_miracle_charges
                );
                let init_st = crate::sim::ExpertState::initial(s);
                assert!(crate::sim::ExpertSim::is_legal(
                    &init_st,
                    s,
                    crate::sim::ExpertAction::MaterialMiracle
                ));
            }
            if t.mechanics.final_appraisal_scenario {
                fa_count += 1;
            }
            if t.mechanics.trained_eye_eligible {
                te_count += 1;
                assert!(!s.is_expert);
                assert!(s.recipe_job_level > 0 && s.job_level >= s.recipe_job_level + 10);
                let init_st = crate::sim::ExpertState::initial(s);
                assert!(crate::sim::ExpertSim::is_legal(
                    &init_st,
                    s,
                    crate::sim::ExpertAction::TrainedEye
                ));
            }
            if t.mechanics.splendorous_good_bonus {
                splend_count += 1;
            }
            if t.mechanics.specialist {
                spec_count += 1;
            }
            if t.horizon_limit.is_some() {
                finite_horizon += 1;
            }

            let p_r = s.conditions.prob_of(CraftCondition::Robust);
            let p_s = s.conditions.prob_of(CraftCondition::Sturdy);
            match &s.conditions.transition_model {
                OrbTransitionModel::StandardMarkov { .. } => orb_std_mk += 1,
                OrbTransitionModel::LegacyIid => {
                    if p_r > 1e-6 {
                        if p_s > 1e-6 {
                            orb_robust_plus_sturdy += 1;
                        } else {
                            orb_robust_only_ps0 += 1;
                        }
                        if s.conditions.source_flag != Some(WATERWAY_CONDITIONS_FLAG) {
                            robust_non_1523 += 1;
                        }
                    } else {
                        orb_no_robust += 1;
                    }
                }
            }

            corners_seen.insert(t.utility_corner);
            if t.utility_corner == UtilityCorner::MultiTier {
                multi_tier_total += 1;
                if t.quality_tiers[2] < s.max_quality {
                    multi_tier_lt_qmax += 1;
                }
            }
            if is_normal_four_ball_top_tier_task(&t) {
                normal_four_ball_top_tier += 1;
            }
            if is_b2_lv80_89_historical_expert_task(&t) {
                b2_lv80_89_hist_expert += 1;
            }
            if is_b2_lv80_90_historical_expert_task(&t) {
                b2_lv80_90_hist_expert += 1;
            }
            if is_lv90_expert_task(&t) {
                lv90_expert += 1;
            }
            if is_lv90_hard_threshold_expert_task(&t) {
                lv90_hard_expert += 1;
            }
            if is_b3_tight_cp_four_ball_standard_hq_task(&t) {
                b3_tight_cp_4ball_std_hq += 1;
            }

            if t.level_tier == LevelTier::Lv50To64 {
                if !s.manipulation_unlocked {
                    lv50_64_no_manip += 1;
                }
                if s.job_level < 54 {
                    lv50_64_no_mm += 1;
                }
            }
            if is_bucket4_hard_expert_task(&t) {
                bucket4_hard_expert += 1;
                if p_r > 1e-6 {
                    if p_s > 1e-6 {
                        bucket4_robust_plus_sturdy += 1;
                    } else {
                        bucket4_robust_ps0 += 1;
                    }
                } else {
                    bucket4_no_robust += 1;
                }
            }
            if t.level_tier == LevelTier::Ext80Lv110 {
                assert_eq!(s.job_level, 110);
                assert!((850..=1150).contains(&s.max_cp));
                assert!(s.max_durability == 90 || s.max_durability == 100);
                ext80_valid += 1;
            }
        }

        let frac = |c: usize| c as f64 / total as f64;
        assert!(
            (frac(wing_a) - 0.42).abs() < 0.05,
            "wing_a={}",
            frac(wing_a)
        );
        assert!(
            (frac(tier_counts[&LevelTier::Lv50To64]) - 0.115).abs() < 0.015,
            "lv50-64"
        );
        assert!(
            (frac(tier_counts[&LevelTier::Lv65To79]) - 0.085).abs() < 0.015,
            "lv65-79"
        );
        assert!(
            (frac(tier_counts[&LevelTier::Lv80To90]) - 0.215).abs() < 0.015,
            "lv80-90"
        );
        assert!(
            (frac(tier_counts[&LevelTier::Lv91To100]) - 0.505).abs() < 0.02,
            "lv91-100"
        );
        assert!(
            frac(tier_counts[&LevelTier::Ext80Lv110]) >= 0.075,
            "ext80 must stay >= 7.5%, got {:.2}%",
            frac(tier_counts[&LevelTier::Ext80Lv110]) * 100.0
        );
        assert_eq!(ext80_valid, tier_counts[&LevelTier::Ext80Lv110]);
        assert_eq!(lv50_64_no_manip, tier_counts[&LevelTier::Lv50To64]);
        assert!(
            lv50_64_no_mm > 500,
            "must cover Lv50-53 without MuscleMemory"
        );

        let b4_frac = frac(bucket4_hard_expert);
        let n4t_frac = frac(normal_four_ball_top_tier);
        let b2_89_frac = frac(b2_lv80_89_hist_expert);
        let b2_90_frac = frac(b2_lv80_90_hist_expert);
        let lv90_exp_frac = frac(lv90_expert);
        let lv90_hard_frac = frac(lv90_hard_expert);
        let b3_tight_frac = frac(b3_tight_cp_4ball_std_hq);
        let cat = CleanExdCatalog::global();
        println!(
            "EXD catalog counts: train_robust_ps0={} train_lv90_exp={} val_lv90_exp={}",
            cat.train_lv91_100_robust_ps0.len(),
            cat.train_lv90_expert.len(),
            cat.val_lv90_expert.len(),
        );
        println!(
            "curriculum_v1 50k stats: wing_a={:.2}% lv50_64={:.2}% lv65_79={:.2}% lv80_90={:.2}% lv91_100={:.2}% ext80={:.2}% | b4={:.2}% (rob+std={} [{:.2}%], rob_ps0={} [{:.2}%], no_rob={} [{:.2}%]) | orb_rob_ps0={:.2}% orb_rob_std={:.2}% | b7_n4t={:.2}% | b2_lv80_90_exp={:.2}% (lv80_89={:.2}%, lv90_exp={:.2}% [hard={:.2}%]) | b3_tight_4ball_stdhq={:.2}% | ssh={:.2}% mm={:.2}% fa={:.2}% te={:.2}% horizon={:.2}%",
            frac(wing_a) * 100.0,
            frac(tier_counts[&LevelTier::Lv50To64]) * 100.0,
            frac(tier_counts[&LevelTier::Lv65To79]) * 100.0,
            frac(tier_counts[&LevelTier::Lv80To90]) * 100.0,
            frac(tier_counts[&LevelTier::Lv91To100]) * 100.0,
            frac(tier_counts[&LevelTier::Ext80Lv110]) * 100.0,
            b4_frac * 100.0,
            bucket4_robust_plus_sturdy,
            frac(bucket4_robust_plus_sturdy) * 100.0,
            bucket4_robust_ps0,
            frac(bucket4_robust_ps0) * 100.0,
            bucket4_no_robust,
            frac(bucket4_no_robust) * 100.0,
            frac(orb_robust_only_ps0) * 100.0,
            frac(orb_robust_plus_sturdy) * 100.0,
            n4t_frac * 100.0,
            b2_90_frac * 100.0,
            b2_89_frac * 100.0,
            lv90_exp_frac * 100.0,
            lv90_hard_frac * 100.0,
            b3_tight_frac * 100.0,
            frac(ssh_nonzero) * 100.0,
            frac(mm_nonzero) * 100.0,
            frac(fa_count) * 100.0,
            frac(te_count) * 100.0,
            frac(finite_horizon) * 100.0,
        );
        assert!(
            (0.16..=0.21).contains(&b4_frac),
            "Bucket-4 hard-expert share must be in [16%, 21%], got {:.2}%",
            b4_frac * 100.0,
        );
        let b4_no_rob_frac = frac(bucket4_no_robust);
        let orb_rob_ps0_frac = frac(orb_robust_only_ps0);
        let orb_rob_std_frac = frac(orb_robust_plus_sturdy);
        let total_rob_frac = orb_rob_ps0_frac + orb_rob_std_frac;
        assert!(
            bucket4_robust_plus_sturdy > 1600
                && bucket4_robust_ps0 > 1300
                && b4_no_rob_frac >= 0.105,
            "Bucket-4 slice must protect B4_NoRobust >= 10.5% (got rob+std={bucket4_robust_plus_sturdy}, rob_ps0={bucket4_robust_ps0}, no_rob={:.2}%)",
            b4_no_rob_frac * 100.0
        );
        assert!(
            (0.060..=0.115).contains(&n4t_frac),
            "Normal 4-ball TopTier share must be in [6.0%, 11.5%], got {:.2}%",
            n4t_frac * 100.0
        );
        assert!(
            (0.060..=0.12).contains(&b2_89_frac),
            "Lv80-89 historical expert share must stay preserved in [6.0%, 12%], got {:.2}%",
            b2_89_frac * 100.0
        );
        assert!(
            (0.075..=0.105).contains(&lv90_exp_frac) && lv90_hard_frac >= 0.040,
            "Lv90 expert share must stay in [7.5%, 10.5%] with hard >= 4.0% (got lv90_exp={:.2}%, lv90_hard={:.2}%)",
            lv90_exp_frac * 100.0,
            lv90_hard_frac * 100.0
        );
        assert!(
            (0.065..=0.105).contains(&b3_tight_frac),
            "Bucket-3 tight-CP 4-ball StandardHq share must be in [6.5%, 10.5%], got {:.2}%",
            b3_tight_frac * 100.0
        );

        // All 14 durabilities in CURRICULUM_DURABILITY_POOL must be covered
        for &d in CURRICULUM_DURABILITY_POOL {
            assert!(dur_seen.contains(&d), "missing durability D={d}");
        }

        // Mechanic tag coverage
        assert!(
            (frac(ssh_nonzero) - 0.16).abs() < 0.055,
            "ssh={}",
            frac(ssh_nonzero)
        );
        assert!(
            (frac(mm_nonzero) - 0.12).abs() < 0.055,
            "mm={}",
            frac(mm_nonzero)
        );
        assert!(
            (frac(fa_count) - 0.07).abs() < 0.035,
            "fa={}",
            frac(fa_count)
        );
        assert!(
            (frac(te_count) - 0.04).abs() < 0.030,
            "te={}",
            frac(te_count)
        );
        assert!(
            (frac(splend_count) - 0.45).abs() < 0.02,
            "splend={}",
            frac(splend_count)
        );
        assert!(
            (frac(spec_count) - 0.45).abs() < 0.02,
            "spec={}",
            frac(spec_count)
        );
        assert!(
            (frac(finite_horizon) - 0.18).abs() < 0.04,
            "horizon={}",
            frac(finite_horizon)
        );

        // Orb dynamics coverage (rebalanced Robust share: total 12-15%, p_S=0 4.5-6.5%, rob+std 7.0-9.5%)
        assert!(orb_std_mk > 5000);
        assert!(orb_no_robust > 5000);
        assert!(
            (0.120..=0.150).contains(&total_rob_frac),
            "Total Robust share must be in [12.0%, 15.0%], got {:.2}% (pS0={:.2}%, rob+std={:.2}%)",
            total_rob_frac * 100.0,
            orb_rob_ps0_frac * 100.0,
            orb_rob_std_frac * 100.0
        );
        assert!(
            (0.045..=0.065).contains(&orb_rob_ps0_frac),
            "p_S=0 pure-Robust share must be in [4.5%, 6.5%], got {:.2}%",
            orb_rob_ps0_frac * 100.0
        );
        assert!(
            (0.070..=0.095).contains(&orb_rob_std_frac),
            "Robust+Sturdy share must be in [7.0%, 9.5%], got {:.2}%",
            orb_rob_std_frac * 100.0
        );
        assert!(
            robust_non_1523 > 3000,
            "11-state Robust tasks must not be hardcoded to Flag 1523"
        );
        assert!(
            !cat.train_lv91_100_robust_ps0.is_empty(),
            "EXD catalog must contain non-holdout p_S=0 (1363/1491) cosmic experts"
        );

        // Utility simplex corners + Q_3 < Q_max coverage on multi-tier
        assert_eq!(corners_seen.len(), 6);
        let lt_ratio = multi_tier_lt_qmax as f64 / multi_tier_total.max(1) as f64;
        assert!(
            (0.25..=0.55).contains(&lt_ratio),
            "Q_3 < Q_max ratio = {lt_ratio}"
        );
    }

    #[test]
    fn curriculum_v1_boosted_sampling_lifts_weak_regimes_with_zero_leakage() {
        let boost = CurriculumBoostConfig::default();
        assert!((boost.b4_no_robust_boost - 0.05).abs() < 1e-6);
        assert!((boost.lv50_64_no_manip_boost - 0.03).abs() < 1e-6);

        let mut rng = FastRng::new(0xB005_7C00_2027_0001);
        let total = 20_000usize;
        let mut b4_no_rob = 0usize;
        let mut lv50_64_no_manip = 0usize;
        let mut total_rob = 0usize;
        let mut ext80_lv110 = 0usize;
        let mut lv90_exp = 0usize;
        let mut lv90_hard = 0usize;
        let mut lv90_mt = 0usize;
        let mut lv90_tp0_gt38 = 0usize;
        let mut lv90_tq0_min = f32::INFINITY;
        let mut lv90_tq0_max = 0.0f32;
        let mut lv90_tp0_max = 0.0f32;
        let mut lv80_89_exp = 0usize;
        let mut lv80_89_f115 = 0usize;
        let mut lv80_89_f483 = 0usize;
        let mut lv80_89_f499 = 0usize;
        let mut high_p_4ball_ssh = 0usize;
        let mut high_p_4ball_ssh_mt = 0usize;
        let mut high_p_4ball_ssh_d50_60 = 0usize;
        let mut lv100_ssh1_exp = 0usize;
        let mut lv100_ssh1_rob_std = 0usize;
        let mut lv100_ssh1_req0 = 0usize;
        let mut lv100_ssh1_req_pos = 0usize;
        let mut lv100_ssh1_durs: HashSet<u16> = HashSet::new();
        let mut b4_low_cp = 0usize;
        let mut b4_low_cp_high_tq = 0usize;
        let mut b4_total = 0usize;
        let mut final_app = 0usize;

        let mut base_rng = FastRng::new(0xB005_7C00_2027_0001);
        let mut base_lv80_89_exp = 0usize;
        let mut base_final_app = 0usize;
        for _ in 0..total {
            let b = sample_curriculum_v1_task(&mut base_rng);
            if is_lv80_89_expert_task(&b) {
                base_lv80_89_exp += 1;
            }
            if b.mechanics.final_appraisal_scenario {
                base_final_app += 1;
            }
        }

        for _ in 0..total {
            let t = sample_curriculum_v1_task_with_boost(&mut rng, &boost);
            assert!(!is_spec_bench56_holdout(&t.spec));
            assert!(!is_spec_val_ood_v1_reserved(&t.spec));
            if is_bucket4_hard_expert_task(&t) {
                b4_total += 1;
                if (530..=580).contains(&t.spec.max_cp) {
                    b4_low_cp += 1;
                    let tq0 = t.spec.max_quality as f32 / t.spec.base_quality.max(1) as f32;
                    if (80.0..=116.0).contains(&tq0) {
                        b4_low_cp_high_tq += 1;
                    }
                }
            }
            if is_b4_no_robust_hard_expert_task(&t) {
                b4_no_rob += 1;
            }
            if is_lv50_64_no_manip_task(&t) {
                lv50_64_no_manip += 1;
            }
            if t.spec.conditions.prob_of(CraftCondition::Robust) > 1e-6 {
                total_rob += 1;
            }
            if t.level_tier == LevelTier::Ext80Lv110 {
                ext80_lv110 += 1;
            }
            if is_lv90_expert_task(&t) {
                lv90_exp += 1;
                let tp0 = t.spec.max_progress as f32 / t.spec.base_progress.max(1) as f32;
                let tq0 = t.spec.max_quality as f32 / t.spec.base_quality.max(1) as f32;
                if t.wing == CurriculumWing::WingBSynthetic {
                    if tp0 > 38.0 {
                        lv90_tp0_gt38 += 1;
                    }
                    lv90_tp0_max = lv90_tp0_max.max(tp0);
                    if tq0 > 0.0 {
                        lv90_tq0_min = lv90_tq0_min.min(tq0);
                        lv90_tq0_max = lv90_tq0_max.max(tq0);
                    }
                }
            }
            if is_lv90_hard_threshold_expert_task(&t) {
                lv90_hard += 1;
            }
            if is_lv90_multi_tier_expert_task(&t) {
                lv90_mt += 1;
            }
            if is_lv80_89_expert_task(&t) {
                lv80_89_exp += 1;
                if t.wing == CurriculumWing::WingBSynthetic {
                    match t.spec.conditions.source_flag {
                        Some(115) => lv80_89_f115 += 1,
                        Some(483) => lv80_89_f483 += 1,
                        Some(499) => lv80_89_f499 += 1,
                        _ => {}
                    }
                }
            }
            if is_high_pressure_four_ball_ssh_task(&t) {
                high_p_4ball_ssh += 1;
                if t.utility_corner == UtilityCorner::MultiTier {
                    high_p_4ball_ssh_mt += 1;
                }
                if matches!(t.spec.max_durability, 50 | 55 | 60) {
                    high_p_4ball_ssh_d50_60 += 1;
                }
            }
            if is_lv100_ssh1_expert_task(&t) {
                lv100_ssh1_exp += 1;
                if t.spec.conditions.prob_of(CraftCondition::Robust) > 1e-6
                    && t.spec.conditions.prob_of(CraftCondition::Sturdy) > 1e-6
                {
                    lv100_ssh1_rob_std += 1;
                }
                if t.is_hard_step_quality() {
                    lv100_ssh1_req_pos += 1;
                } else {
                    lv100_ssh1_req0 += 1;
                }
                lv100_ssh1_durs.insert(t.spec.max_durability);
            }
            if t.mechanics.final_appraisal_scenario {
                final_app += 1;
            }
        }

        let f = |c: usize| c as f64 / total as f64;
        println!(
            "curriculum_v1 20k boosted stats: ext80={:.2}% | rob={:.2}% | 4c_no_rob={:.2}% | lv50_64={:.2}% | highP_4ball_SSH={:.2}% (MT={}, D50-60={}) | lv90_exp={:.2}% (hard={:.2}%, MT={:.2}%, tp0>38={}, tp0_max={:.1}, tq0=[{:.1},{:.1}]) | lv80_89_exp={:.2}% (WingB f115={}, f483={}, f499={}) | lv100_SSH1_exp={:.2}% (rob+std={:.2}%, reqQ>0={}, reqQ=0={}) | b4_lowCP530_580={:.2}% ({:.1}% of B4, tq80_115={:.2}%)",
            f(ext80_lv110) * 100.0,
            f(total_rob) * 100.0,
            f(b4_no_rob) * 100.0,
            f(lv50_64_no_manip) * 100.0,
            f(high_p_4ball_ssh) * 100.0,
            high_p_4ball_ssh_mt,
            high_p_4ball_ssh_d50_60,
            f(lv90_exp) * 100.0,
            f(lv90_hard) * 100.0,
            f(lv90_mt) * 100.0,
            lv90_tp0_gt38,
            lv90_tp0_max,
            lv90_tq0_min,
            lv90_tq0_max,
            f(lv80_89_exp) * 100.0,
            lv80_89_f115,
            lv80_89_f483,
            lv80_89_f499,
            f(lv100_ssh1_exp) * 100.0,
            f(lv100_ssh1_rob_std) * 100.0,
            lv100_ssh1_req_pos,
            lv100_ssh1_req0,
            f(b4_low_cp) * 100.0,
            b4_low_cp as f64 / b4_total.max(1) as f64 * 100.0,
            f(b4_low_cp_high_tq) * 100.0,
        );

        assert!(
            f(ext80_lv110) >= 0.075,
            "Ext80Lv110 (8.0 OOD) must stay >= 7.5%, got {:.2}%",
            f(ext80_lv110) * 100.0
        );
        assert!(
            (0.120..=0.150).contains(&f(total_rob)),
            "expected preserved 11-state Robust share in [12.0%, 15.0%], got {:.2}%",
            f(total_rob) * 100.0
        );
        assert!(
            (0.048..=0.064).contains(&f(high_p_4ball_ssh)),
            "high-pressure 4-ball + SSH must be ~5.5% ([4.8%, 6.4%]), got {:.2}%",
            f(high_p_4ball_ssh) * 100.0
        );
        assert!(high_p_4ball_ssh_mt >= 100 && high_p_4ball_ssh_d50_60 >= 250);
        assert!(
            (0.038..=0.052).contains(&f(lv90_hard)),
            "Lv90 hard-threshold expert must stay in [3.8%, 5.2%], got {:.2}%",
            f(lv90_hard) * 100.0
        );
        assert!(
            (0.035..=0.048).contains(&f(lv90_mt)),
            "Lv90 MultiTier collectable must be ~4.0% ([3.5%, 4.8%]), got {:.2}%",
            f(lv90_mt) * 100.0
        );
        assert!(
            lv90_tp0_gt38 >= 50 && lv90_tp0_max >= 42.0 && lv90_tq0_max >= 83.0,
            "Lv90 Wing B envelope must cover tp0 up to 44 and tq0 up to 86"
        );
        assert!(
            lv80_89_f115 >= 40 && lv80_89_f483 >= 40 && lv80_89_f499 >= 40,
            "Lv80-89 Expert Wing B must cover flags 115/483/499 evenly (got {}, {}, {})",
            lv80_89_f115,
            lv80_89_f483,
            lv80_89_f499
        );
        assert!(
            (0.040..=0.056).contains(&f(lv100_ssh1_exp)),
            "Lv100 Expert + SSH=1 must be ~4.6% ([4.0%, 5.6%]), got {:.2}%",
            f(lv100_ssh1_exp) * 100.0
        );
        assert!(
            (0.020..=0.032).contains(&f(lv100_ssh1_rob_std)),
            "Lv100 Expert + SSH=1 + Robust+Sturdy must be ~2.5% ([2.0%, 3.2%]), got {:.2}%",
            f(lv100_ssh1_rob_std) * 100.0
        );
        assert!(lv100_ssh1_req_pos >= 150 && lv100_ssh1_req0 >= 150);
        for d in [35u16, 40, 45, 50, 55, 60, 65, 70] {
            assert!(
                lv100_ssh1_durs.contains(&d),
                "Lv100 SSH=1 expert missing D={d}"
            );
        }
        let b4_low_cp_ratio = b4_low_cp as f64 / b4_total.max(1) as f64;
        assert!(
            (0.11..=0.20).contains(&b4_low_cp_ratio) && f(b4_low_cp_high_tq) >= 0.020,
            "B4 low-CP [530,580] + tq0 [80,115] target ~15% of B4 (got {:.1}% of B4, {:.2}% overall)",
            b4_low_cp_ratio * 100.0,
            f(b4_low_cp_high_tq) * 100.0
        );
        assert!(
            f(b4_no_rob) >= 0.145,
            "expected boosted 4c_B4_NoRobust >= 14.5%, got {:.2}%",
            f(b4_no_rob) * 100.0
        );
        assert!(
            f(lv50_64_no_manip) >= 0.135,
            "expected boosted Lv50-64 NoManip >= 13.5%, got {:.2}%",
            f(lv50_64_no_manip) * 100.0
        );
        assert!(
            f(lv80_89_exp) >= f(base_lv80_89_exp) - 0.008,
            "Lv80-89 Expert must not be diluted by boosts: boosted={:.2}% vs base={:.2}%",
            f(lv80_89_exp) * 100.0,
            f(base_lv80_89_exp) * 100.0
        );
        assert!(
            f(final_app) >= f(base_final_app) - 0.008,
            "FinalAppraisal boundary must not be diluted by boosts: boosted={:.2}% vs base={:.2}%",
            f(final_app) * 100.0,
            f(base_final_app) * 100.0
        );

        // Zero-boost mode must remain bit-identical to baseline `sample_curriculum_v1_task`
        let mut r1 = FastRng::new(42);
        let mut r2 = FastRng::new(42);
        for _ in 0..32 {
            let a = sample_curriculum_v1_task(&mut r1);
            let b = sample_curriculum_v1_task_with_boost(&mut r2, &CurriculumBoostConfig::none());
            assert_eq!(a.spec.name_cn, b.spec.name_cn);
            assert_eq!(a.spec.max_progress, b.spec.max_progress);
            assert_eq!(a.spec.max_quality, b.spec.max_quality);
            assert_eq!(a.spec.max_cp, b.spec.max_cp);
        }
    }
}
