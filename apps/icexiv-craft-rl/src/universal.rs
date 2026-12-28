#![forbid(unsafe_code)]

use std::sync::OnceLock;

use crate::sim::CraftCondition;
use crate::sim::CrafterProfile;
use crate::sim::{
    CalibratedOrbModel, ConditionWeights, EXPERT_PRESETS, EXPERT_RLVL_CONDITIONS_FLAGS,
    ExpertRecipeSpec, OrbTransitionModel, RecipeMatchSource, STANDARD_CONDITIONS_FLAG,
    WATERWAY_CONDITIONS_FLAG, conditions_flag_for_rlvl, damaged_waterway_component_preset,
};
use craft_session::recipe_db::{RecipeDatabase, RecipeRecord};
use serde::{Deserialize, Serialize};

use crate::features::{UtilityWeights, unified_terminal_reward};
use crate::puct::sample_gamma;
use crate::rng::FastRng;

/// Four-Track Universal Benchmark Suite category & subtrack tags.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BenchmarkTrack {
    /// Track 1a-HQ: Standard 4-ball full-gear HQ speedrun
    Track1aStandardSpeedrunHq,
    /// Track 1a-Pure: Pure completion (w=(0,1,0,0), Q_k=0) speedrun
    Track1aPureCompletion,
    /// Track 1b: Standard 4-ball tight/under-geared (dynamic Good/Excellent exploitation)
    Track1bStandardTight,
    /// Track 2a: Real EXD Flag=1523 Waterway Specialist (764 CP)
    Track2aWaterway1523Spec,
    /// Track 2b-764: Real EXD Flag=1523 Waterway Non-Specialist (764 CP, food)
    Track2bWaterway1523NonSpec764,
    /// Track 2b-664: Real EXD Flag=1523 Waterway Non-Specialist (664 CP, no food)
    Track2bWaterway1523NonSpec664,
    /// Track 2c: Diverse real EXD Expert recipes across all 48 ConditionsFlag mappings
    Track2cRealExdExperts,
    /// Track 2d-Spec: Real EXD Flag=1523 Waterway Specialist (764 CP, Splendorous 1.75x Good)
    Track2dWaterway1523SplendSpec,
    /// Track 2d-NonSpec-764: Real EXD Flag=1523 Waterway Non-Specialist (764 CP, Splendorous 1.75x Good)
    Track2dWaterway1523SplendNonSpec764,
    /// Track 2d-NonSpec-664: Real EXD Flag=1523 Waterway Non-Specialist (664 CP no-food, Splendorous 1.75x Good)
    Track2dWaterway1523SplendNonSpec664,
    /// Track 3: Multi-tier Collectable / Cosmic Exploration (bronze/silver/gold)
    Track3CollectableCosmic,
    /// Track 3b: Cosmic Exploration with native Stellar Steady Hand (`charges in 1..=4`)
    Track3bCosmicSteadyHand,
    /// Track 4: Unseen OOD extreme Dirichlet conditions + unconventional D/CP + mixed utility
    Track4OodRandom,
}

impl BenchmarkTrack {
    pub const ALL: [Self; 13] = [
        Self::Track1aStandardSpeedrunHq,
        Self::Track1aPureCompletion,
        Self::Track1bStandardTight,
        Self::Track2aWaterway1523Spec,
        Self::Track2bWaterway1523NonSpec764,
        Self::Track2bWaterway1523NonSpec664,
        Self::Track2cRealExdExperts,
        Self::Track2dWaterway1523SplendSpec,
        Self::Track2dWaterway1523SplendNonSpec764,
        Self::Track2dWaterway1523SplendNonSpec664,
        Self::Track3CollectableCosmic,
        Self::Track3bCosmicSteadyHand,
        Self::Track4OodRandom,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Track1aStandardSpeedrunHq => "1a 常规4球·满配速通HQ",
            Self::Track1aPureCompletion => "1a 纯完工极速(w_1=1,Q=0)",
            Self::Track1bStandardTight => "1b 常规4球·压装等吃红彩球",
            Self::Track2aWaterway1523Spec => "2a 水道(1523) 专精 764CP",
            Self::Track2bWaterway1523NonSpec764 => "2b 水道(1523) 非专精 764CP",
            Self::Track2bWaterway1523NonSpec664 => "2b 水道(1523) 非专精 664CP(无食)",
            Self::Track2cRealExdExperts => "2c 多样真实EXD高难(48表)",
            Self::Track2dWaterway1523SplendSpec => "2d 水道(1523) 1.75x主手 专精 764CP",
            Self::Track2dWaterway1523SplendNonSpec764 => "2d 水道(1523) 1.75x主手 非专精 764CP",
            Self::Track2dWaterway1523SplendNonSpec664 => {
                "2d 水道(1523) 1.75x主手 非专精 664CP(无食)"
            }
            Self::Track3CollectableCosmic => "3 多档收藏品/宇宙探索",
            Self::Track3bCosmicSteadyHand => "3b 宇宙探索带稳手(charges=1..4)",
            Self::Track4OodRandom => "4 未见OOD极端分布",
        }
    }

    pub const fn major_track(self) -> u8 {
        match self {
            Self::Track1aStandardSpeedrunHq
            | Self::Track1aPureCompletion
            | Self::Track1bStandardTight => 1,
            Self::Track2aWaterway1523Spec
            | Self::Track2bWaterway1523NonSpec764
            | Self::Track2bWaterway1523NonSpec664
            | Self::Track2cRealExdExperts => 2,
            Self::Track2dWaterway1523SplendSpec
            | Self::Track2dWaterway1523SplendNonSpec764
            | Self::Track2dWaterway1523SplendNonSpec664 => 5,
            Self::Track3CollectableCosmic => 3,
            Self::Track3bCosmicSteadyHand => 6,
            Self::Track4OodRandom => 4,
        }
    }
}

/// Complete universal crafting task carrying unified utility weights `w = (w_hq, w_1, w_2, w_3)`.
#[derive(Debug, Clone)]
pub struct UniversalTask {
    pub spec: ExpertRecipeSpec,
    pub quality_tiers: [u32; 3],
    pub utility_weights: UtilityWeights,
    pub track: BenchmarkTrack,
}

impl UniversalTask {
    #[inline]
    pub fn terminal_utility(&self, state: &crate::sim::ExpertState) -> f32 {
        unified_terminal_reward(state, &self.spec, self.quality_tiers, self.utility_weights)
    }

    /// Whether the craft achieved its primary target goal (completion + max-weighted quality goal).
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

    /// True when this task is a pure step-function (no continuous HQ) with positive quality goal.
    #[inline]
    pub fn is_pure_step_quality(&self) -> bool {
        self.utility_weights.w_hq < 1e-5
            && self
                .utility_weights
                .effective_max_quality_goal(&self.spec, self.quality_tiers)
                > 0
    }

    /// Effective highest quality goal for diagnostics/shaping.
    #[inline]
    pub fn quality_goal(&self) -> u32 {
        self.utility_weights
            .effective_max_quality_goal(&self.spec, self.quality_tiers)
    }
}

/// Teamcraft / FFXIV real standard 4-ball condition distribution:
/// - `job_level >= 63` (Quality Assurance trait): Good = 25%, Excellent = 4%, Normal = 71%
/// - `job_level < 63`: Good = 20%, Excellent = 4%, Normal = 76%
///
/// (`Excellent -> Poor` 100% deterministic transition is handled by `ConditionWeights::sample_next`.)
pub fn standard_conditions_for_level(job_level: u8) -> ConditionWeights {
    let good = if job_level >= 63 { 0.25 } else { 0.20 };
    let exc = 0.04;
    let normal = 1.0 - good - exc;
    ConditionWeights {
        entries: vec![
            (CraftCondition::Normal, normal),
            (CraftCondition::Good, good),
            (CraftCondition::Excellent, exc),
        ],
        transition_model: OrbTransitionModel::LegacyIid,
        source_flag: Some(STANDARD_CONDITIONS_FLAG),
    }
}

/// Resolve authentic FFXIV EXD / Teamcraft condition probabilities for a given `(rlvl, is_expert, job_level)`:
/// - Reuses all 48 official EXD non-standard `ConditionsFlag` mappings from `craft-solver`
///   (including `rLvl=776 -> flag=1523` with 0% GoodOmen & ~28.6% Sturdy via Robust bit 10).
/// - Standard recipes use Teamcraft's level-accurate 4-ball probabilities.
pub fn resolve_exd_conditions(rlvl: u16, is_expert: bool, job_level: u8) -> ConditionWeights {
    if let Some(flag) = conditions_flag_for_rlvl(rlvl) {
        ConditionWeights::from_conditions_flag(flag)
    } else if is_expert {
        ConditionWeights::from_conditions_flag(WATERWAY_CONDITIONS_FLAG)
    } else {
        standard_conditions_for_level(job_level)
    }
}

/// Apply continuous Dirichlet perturbation strictly on the active (non-zero) support of `base`.
/// Forbidden conditions remain strictly 0.0; `Normal` is floored at `min_normal`.
/// Preserves `StandardMarkov` and `RobustHmm` transition structures when perturbing calibrated tables.
pub fn perturb_conditions_dirichlet(
    base: &ConditionWeights,
    concentration: f32,
    min_normal: f32,
    rng: &mut FastRng,
) -> ConditionWeights {
    match &base.transition_model {
        OrbTransitionModel::StandardMarkov { from_normal } => {
            let kappa = concentration.max(2.0);
            let mut perturbed = Vec::with_capacity(from_normal.len());
            let mut sum = 0.0f32;
            for &(cond, w) in from_normal {
                if w <= 0.0 {
                    continue;
                }
                let alpha = (kappa * w + 0.12).max(0.15);
                let g = sample_gamma(alpha, rng).max(1e-4);
                perturbed.push((cond, g));
                sum += g;
            }
            if sum <= 1e-6 {
                return base.clone();
            }
            for (_, w) in &mut perturbed {
                *w /= sum;
            }
            let p_g = perturbed
                .iter()
                .find(|(c, _)| *c == CraftCondition::Good)
                .map(|(_, w)| *w)
                .unwrap_or(0.0);
            let p_e = perturbed
                .iter()
                .find(|(c, _)| *c == CraftCondition::Excellent)
                .map(|(_, w)| *w)
                .unwrap_or(0.0);
            let marg_denom = 1.0 + p_g + p_e;
            return ConditionWeights {
                entries: vec![
                    (CraftCondition::Normal, 1.0 / marg_denom),
                    (CraftCondition::Good, p_g / marg_denom),
                    (CraftCondition::Excellent, p_e / marg_denom),
                ],
                transition_model: OrbTransitionModel::StandardMarkov {
                    from_normal: perturbed,
                },
                source_flag: base.source_flag,
            };
        }
        OrbTransitionModel::RobustHmm {
            p_sturdy_fresh,
            p_robust_fresh,
            fresh_non_sturdy,
        } => {
            let kappa = concentration.max(2.0);
            let ps_g = if *p_sturdy_fresh > 1e-6 {
                sample_gamma((kappa * p_sturdy_fresh + 0.12).max(0.15), rng).max(1e-4)
            } else {
                0.0
            };
            let pr_g = if *p_robust_fresh > 1e-6 {
                sample_gamma((kappa * p_robust_fresh + 0.12).max(0.15), rng).max(1e-4)
            } else {
                0.0
            };
            let mut ns_g = Vec::with_capacity(fresh_non_sturdy.len());
            for &(cond, w) in fresh_non_sturdy {
                if w <= 0.0 {
                    continue;
                }
                let g = sample_gamma((kappa * w + 0.12).max(0.15), rng).max(1e-4);
                ns_g.push((cond, g));
            }
            return ConditionWeights::from_robust_hmm(ps_g, pr_g, ns_g, base.source_flag);
        }
        OrbTransitionModel::LegacyIid => {}
    }

    if base.entries.len() <= 1 {
        return base.clone();
    }
    let kappa = concentration.max(1.0);
    let mut entries = Vec::with_capacity(base.entries.len());
    let mut sum = 0.0f32;
    for &(cond, w) in &base.entries {
        if w <= 0.0 {
            continue;
        }
        let alpha = (kappa * w + 0.12).max(0.15);
        let g = sample_gamma(alpha, rng).max(1e-4);
        entries.push((cond, g));
        sum += g;
    }
    if sum <= 1e-6 {
        return base.clone();
    }
    for (_, w) in &mut entries {
        *w /= sum;
    }
    if min_normal > 0.0
        && let Some(pos) = entries
            .iter()
            .position(|(c, _)| *c == CraftCondition::Normal)
        && entries[pos].1 < min_normal
    {
        let deficit = min_normal - entries[pos].1;
        let other_sum: f32 = entries
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != pos)
            .map(|(_, (_, w))| *w)
            .sum();
        if other_sum > 1e-6 {
            let scale = ((other_sum - deficit) / other_sum).max(0.05);
            for (i, (_, w)) in entries.iter_mut().enumerate() {
                if i == pos {
                    *w = min_normal;
                } else {
                    *w *= scale;
                }
            }
        }
    }
    ConditionWeights::from_entries(entries)
}

/// Real EXD `ConditionsFlag=1523` Waterway specification (764 CP food or 664 CP no-food).
pub fn waterway_1523_spec(specialist: bool, cp: u16, control: u16) -> ExpertRecipeSpec {
    waterway_1523_spec_with_splendorous(specialist, cp, control, false)
}

/// Real EXD `ConditionsFlag=1523` Waterway specification with explicit `splendorous_good_bonus` (`1.75x` Good).
pub fn waterway_1523_spec_with_splendorous(
    specialist: bool,
    cp: u16,
    control: u16,
    splendorous_good_bonus: bool,
) -> ExpertRecipeSpec {
    let profile = CrafterProfile {
        level: 100,
        craftsmanship: 5634,
        control,
        cp,
        manipulation: true,
        heart_and_soul: specialist,
        quick_innovation: specialist,
        food: None,
        potion: None,
        splendorous_good_bonus,
    };
    let mut spec = damaged_waterway_component_preset(&profile);
    spec.conditions = ConditionWeights::from_conditions_flag(WATERWAY_CONDITIONS_FLAG);
    spec
}

#[derive(Debug, Clone)]
struct CatalogEntry {
    recipe_id: u32,
    recipe: RecipeRecord,
    name_cn: String,
    rlvl_job_level: u8,
    conditions_flag: Option<u16>,
    stellar_steady_hand_charges: u8,
}

/// Stratified index over all ~13,892 real FFXIV recipes decoded via `icexiv-data`.
pub struct RecipeCatalog {
    pub total_recipes: usize,
    zero_quality: Vec<CatalogEntry>,
    standard_low: Vec<CatalogEntry>,     // Lv.1..=62
    standard_mid: Vec<CatalogEntry>,     // Lv.63..=89
    standard_endgame: Vec<CatalogEntry>, // Lv.90..=100
    collectables: Vec<CatalogEntry>,     // always_collectable (non-expert)
    cosmic_standard: Vec<CatalogEntry>,  // Stellar Mission non-expert
    cosmic_expert: Vec<CatalogEntry>,    // Stellar Mission expert
    real_experts: Vec<CatalogEntry>,     // All non-cosmic is_expert + EXPERT_PRESETS
    /// Real Cosmic Exploration recipes strictly carrying `stellar_steady_hand_charges > 0`
    cosmic_ssh_standard: Vec<CatalogEntry>,
    cosmic_ssh_expert: Vec<CatalogEntry>,
    /// Grouped by `(charges - 1).min(3)` for `charges in {1, 2, 3, 4}`
    cosmic_ssh_by_charge: [Vec<CatalogEntry>; 4],
}

impl RecipeCatalog {
    pub fn global() -> &'static Self {
        static CATALOG: OnceLock<RecipeCatalog> = OnceLock::new();
        CATALOG.get_or_init(Self::build)
    }

    pub fn counts_summary(&self) -> String {
        format!(
            "total={}, zero_q={}, std(low={}, mid={}, end={}), collect={}, cosmic(std={}, exp={}), expert={}, cosmic_ssh(std={}, exp={}, c1={}, c2={}, c3={}, c4={})",
            self.total_recipes,
            self.zero_quality.len(),
            self.standard_low.len(),
            self.standard_mid.len(),
            self.standard_endgame.len(),
            self.collectables.len(),
            self.cosmic_standard.len(),
            self.cosmic_expert.len(),
            self.real_experts.len(),
            self.cosmic_ssh_standard.len(),
            self.cosmic_ssh_expert.len(),
            self.cosmic_ssh_by_charge[0].len(),
            self.cosmic_ssh_by_charge[1].len(),
            self.cosmic_ssh_by_charge[2].len(),
            self.cosmic_ssh_by_charge[3].len(),
        )
    }

    fn build() -> Self {
        let mut zero_quality = Vec::new();
        let mut standard_low = Vec::new();
        let mut standard_mid = Vec::new();
        let mut standard_endgame = Vec::new();
        let mut collectables = Vec::new();
        let mut cosmic_standard = Vec::new();
        let mut cosmic_expert = Vec::new();
        let mut real_experts = Vec::new();
        let mut cosmic_ssh_standard = Vec::new();
        let mut cosmic_ssh_expert = Vec::new();
        let mut cosmic_ssh_by_charge: [Vec<CatalogEntry>; 4] =
            [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        let mut total_recipes = 0usize;

        let db = RecipeDatabase::global();
        for &r in db.recipes() {
            let rid = r.id;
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
            total_recipes += 1;

            let is_collectable = db.is_item_collectable(r.item_id);
            let is_cosmic = r.is_cosmic;
            let stellar_steady_hand_charges = r.stellar_steady_hand_charges;
            let name_cn = db.item_name(r.item_id).unwrap_or("配方").to_string();
            let conditions_flag = (rr.conditions_flag != 0 && rr.conditions_flag != 15)
                .then_some(rr.conditions_flag)
                .or_else(|| conditions_flag_for_rlvl(eff_rlvl));

            let entry = CatalogEntry {
                recipe_id: rid,
                recipe: r,
                name_cn,
                rlvl_job_level: rr.job_level,
                conditions_flag,
                stellar_steady_hand_charges,
            };

            if max_quality > 0 && stellar_steady_hand_charges > 0 {
                let slot = usize::from(stellar_steady_hand_charges - 1).min(3);
                cosmic_ssh_by_charge[slot].push(entry.clone());
                if r.is_expert {
                    cosmic_ssh_expert.push(entry.clone());
                } else {
                    cosmic_ssh_standard.push(entry.clone());
                }
            }

            if max_quality == 0 {
                zero_quality.push(entry);
            } else if r.is_expert {
                if is_cosmic {
                    cosmic_expert.push(entry);
                } else {
                    real_experts.push(entry);
                }
            } else if is_cosmic {
                cosmic_standard.push(entry);
            } else if is_collectable {
                collectables.push(entry);
            } else if rr.job_level <= 62 {
                standard_low.push(entry);
            } else if rr.job_level <= 89 {
                standard_mid.push(entry);
            } else {
                standard_endgame.push(entry);
            }
        }

        Self {
            total_recipes,
            zero_quality,
            standard_low,
            standard_mid,
            standard_endgame,
            collectables,
            cosmic_standard,
            cosmic_expert,
            real_experts,
            cosmic_ssh_standard,
            cosmic_ssh_expert,
            cosmic_ssh_by_charge,
        }
    }
}

/// Build an `ExpertRecipeSpec` from a real `CatalogEntry` with realistic crafter stats for `crafter_level`.
/// `gear_tier` in `0.0..=1.0` controls stat tightness (0.0 = tight/under-geared, 0.5 = on-patch, 1.0 = full BiS).
fn instantiate_catalog_entry(
    entry: &CatalogEntry,
    crafter_level: u8,
    gear_tier: f32,
    specialist: bool,
    cp_override: Option<u16>,
    perturb_dirichlet: bool,
    rng: &mut FastRng,
) -> ExpertRecipeSpec {
    let db = RecipeDatabase::global();
    let r = entry.recipe;
    let lv = crafter_level.clamp(1, 100);
    let (eff_rlvl, base_dur) = if r.max_level_scaling != 0 {
        let synced = lv.min(r.max_level_scaling);
        let rlvl_id = db.level_adjust(synced).unwrap_or(r.recipe_level);
        (rlvl_id, 80u16)
    } else {
        let rlvl_id = r.recipe_level;
        let bd = db.rlvl(rlvl_id).map(|x| x.max_durability).unwrap_or(80);
        (rlvl_id, bd)
    };
    let rr = db.rlvl(eff_rlvl).expect("effective rlvl must exist");
    let max_progress = (rr.max_progress * u32::from(r.progress_factor) / 100).max(1);
    let max_quality = rr.max_quality * u32::from(r.quality_factor) / 100;
    let max_durability =
        ((u32::from(base_dur) * u32::from(r.durability_factor) / 100) as u16).max(20);

    // Derive physically realistic (craftsmanship, control) anchored to `rr.progress_div/quality_div`
    // so that `tilde_p0` and `tilde_q0` match real FFXIV gameplay across Lv.1..100!
    let (craftsmanship, control, default_cp) = if eff_rlvl >= 740 && lv >= 100 {
        // Authentic Dawntrail Lv.100 7.x stats
        let craft = (4700.0 + gear_tier * 1150.0 + rng.gen_range_f32(-120.0, 120.0))
            .max(f32::from(r.req_craftsmanship))
            .clamp(4500.0, 6100.0) as u16;
        let ctrl = (4000.0 + gear_tier * 1750.0 + rng.gen_range_f32(-140.0, 140.0))
            .max(f32::from(r.req_control))
            .clamp(3600.0, 6000.0) as u16;
        let cp = if rng.next_f32() < 0.35 {
            // No-food realistic Lv.100 CP band (630..695, covering 664 CP)
            rng.gen_range_i32(630, 695) as u16
        } else {
            // Standard food / pentameld band (695..815, covering 764 CP)
            rng.gen_range_i32(695, 815) as u16
        };
        (craft, ctrl, cp)
    } else {
        // General Lv.1..100 stat calibration via target base efficiency relative to recipe demands
        let (target_tp, target_tq) = if r.is_expert {
            let tp = 38.0 - gear_tier * 12.0 + rng.gen_range_f32(-3.0, 3.0);
            let tq = 102.0 - gear_tier * 28.0 + rng.gen_range_f32(-6.0, 6.0);
            (tp.clamp(16.0, 44.0), tq.clamp(45.0, 110.0))
        } else if lv < 50 {
            let tp = 10.0 - gear_tier * 5.0 + rng.gen_range_f32(-1.5, 2.0);
            let tq = 28.0 - gear_tier * 12.0 + rng.gen_range_f32(-4.0, 4.0);
            (tp.clamp(2.5, 16.0), tq.clamp(8.0, 45.0))
        } else {
            let tp = if max_durability <= 40 {
                20.0 - gear_tier * 9.0
            } else {
                28.0 - gear_tier * 12.0
            };
            let tq = if max_durability <= 40 {
                64.0 - gear_tier * 28.0
            } else {
                84.0 - gear_tier * 36.0
            };
            (
                (tp + rng.gen_range_f32(-2.5, 2.5)).clamp(4.0, 36.0),
                (tq + rng.gen_range_f32(-6.0, 6.0)).clamp(15.0, 100.0),
            )
        };
        let p_mod = if lv <= rr.job_level {
            rr.progress_mod.max(1) as f32 / 100.0
        } else {
            1.0
        };
        let q_mod = if lv <= rr.job_level {
            rr.quality_mod.max(1) as f32 / 100.0
        } else {
            1.0
        };
        let desired_bp = (max_progress as f32 / target_tp / p_mod).max(15.0);
        let desired_bq = if max_quality > 0 {
            (max_quality as f32 / target_tq / q_mod).max(20.0)
        } else {
            100.0
        };
        let craft = (((desired_bp - 2.0).max(5.0)) * rr.progress_div as f32 / 10.0)
            .max(f32::from(r.req_craftsmanship))
            .clamp(80.0, 6100.0) as u16;
        let ctrl = (((desired_bq - 35.0).max(5.0)) * rr.quality_div as f32 / 10.0)
            .max(f32::from(r.req_control))
            .clamp(60.0, 6000.0) as u16;
        let base_cp = 180.0 + f32::from(lv) * 5.2 + gear_tier * 85.0;
        let cp = (base_cp + rng.gen_range_f32(-55.0, 55.0)).clamp(180.0, 820.0) as u16;
        (craft, ctrl, cp)
    };

    let max_cp = cp_override.unwrap_or(default_cp);
    let (base_progress, base_quality) = ExpertRecipeSpec::compute_base_efficiency(
        craftsmanship,
        control,
        lv,
        rr.job_level,
        rr.progress_div,
        rr.quality_div,
        rr.progress_mod,
        rr.quality_mod,
    );

    let mut conditions = if let Some(flag) = entry
        .conditions_flag
        .or_else(|| conditions_flag_for_rlvl(eff_rlvl))
    {
        ConditionWeights::from_conditions_flag(flag)
    } else if r.is_expert {
        ConditionWeights::from_conditions_flag(WATERWAY_CONDITIONS_FLAG)
    } else {
        standard_conditions_for_level(lv)
    };
    if perturb_dirichlet && (r.is_expert || entry.conditions_flag.is_some()) {
        let kappa = rng.gen_range_f32(8.0, 30.0);
        conditions = perturb_conditions_dirichlet(&conditions, kappa, 0.10, rng);
    }

    let stellar_steady_hand_charges = entry.stellar_steady_hand_charges;

    ExpertRecipeSpec {
        name_cn: entry.name_cn.clone(),
        recipe_level: eff_rlvl,
        max_progress,
        max_quality,
        max_durability,
        base_progress,
        base_quality,
        req_craftsmanship: r.req_craftsmanship,
        job_level: lv,
        max_cp,
        is_expert: r.is_expert,
        is_collectable: db.is_item_collectable(r.item_id),
        manipulation_unlocked: lv >= 65 && (lv >= 80 || rng.next_f32() < 0.85),
        specialist: specialist && lv >= 55,
        conditions,
        recipe_id: Some(entry.recipe_id),
        target_quality: None,
        recipe_job_level: rr.job_level,
        stellar_steady_hand_charges,
        material_miracle_charges: 0,
        match_source: RecipeMatchSource::ManualPreset,
        splendorous_good_bonus: false,
        quality_tiers: [0, 0, 0],
        utility_weights: crate::features::UtilityWeights::default(),
    }
}

/// Sample a random 3-tier threshold triple `[Q_1, Q_2, Q_3]` and simplex weights `w = (0, w_1, w_2, w_3)`.
/// Half of the time sets `Q_3 < max_quality` (e.g., `0.78..0.94 * Q_max`) so the agent learns
/// to stop raising quality and immediately finish progress upon hitting `Q_3`!
fn sample_three_tier_goal(max_quality: u32, rng: &mut FastRng) -> ([u32; 3], UtilityWeights) {
    let cap_below_max = rng.next_f32() < 0.50;
    let q3 = if cap_below_max {
        ((max_quality as f32 * rng.gen_range_f32(0.76, 0.94)).round() as u32).clamp(3, max_quality)
    } else {
        max_quality.max(3)
    };
    let q1 = ((q3 as f32 * rng.gen_range_f32(0.38, 0.54)).round() as u32).clamp(1, q3 - 2);
    let q2 = ((q3 as f32 * rng.gen_range_f32(0.66, 0.82)).round() as u32).clamp(q1 + 1, q3 - 1);

    let g1 = sample_gamma(2.0, rng);
    let g2 = sample_gamma(2.5, rng);
    let g3 = sample_gamma(3.8, rng);
    let weights = UtilityWeights::multi_tier(g1, g2, g3);
    ([q1, q2, q3], weights)
}

/// Sample a synthetic condition distribution covering standard 4-ball, all 48 EXD flags,
/// hard sparse subsets, and Dirichlet continuous perturbation.
fn sample_synthetic_conditions(
    is_expert: bool,
    job_level: u8,
    rng: &mut FastRng,
) -> ConditionWeights {
    if !is_expert {
        let base = standard_conditions_for_level(job_level);
        return if rng.next_f32() < 0.65 {
            base
        } else {
            perturb_conditions_dirichlet(&base, rng.gen_range_f32(12.0, 35.0), 0.45, rng)
        };
    }

    let mode = rng.next_f32();
    let base = if mode < 0.55 {
        // Direct from all 48 real EXD ConditionsFlag mappings
        let (_, flag) =
            EXPERT_RLVL_CONDITIONS_FLAGS[rng.gen_usize(EXPERT_RLVL_CONDITIONS_FLAGS.len())];
        ConditionWeights::from_conditions_flag(flag)
    } else if mode < 0.72 {
        // Explicitly emphasize 1523 (no GoodOmen + high Sturdy via Robust) & no-Pliant hard flags
        const KEY_FLAGS: &[u16] = &[
            WATERWAY_CONDITIONS_FLAG, // 1523: no GoodOmen, Robust+Sturdy
            1491,                     // Robust + GoodOmen + no Centered
            1011,                     // full 7.x with GoodOmen
            995,                      // no Centered
            499,                      // no GoodOmen, no Robust
            435,                      // no Pliant
            243,                      // no Primed, no GoodOmen
            115,                      // classic Ishgard 5-ball
            515,                      // Good + GoodOmen only
        ];
        let flag = KEY_FLAGS[rng.gen_usize(KEY_FLAGS.len())];
        ConditionWeights::from_conditions_flag(flag)
    } else {
        // Random sparse subset of the 6 expert conditions + Good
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
            entries.push((POOL[idx], rng.gen_range_f32(0.06, 0.28)));
        }
        ConditionWeights::from_entries(entries)
    };

    // Apply continuous Dirichlet perturbation 75% of the time in Wing B
    if rng.next_f32() < 0.75 {
        let kappa = rng.gen_range_f32(4.0, 26.0);
        perturb_conditions_dirichlet(&base, kappa, 0.08, rng)
    } else {
        base
    }
}

/// Sample Wing B (Continuous dimensionless synthetic space + Dirichlet perturbation).
pub fn sample_wing_b_synthetic_task(rng: &mut FastRng) -> UniversalTask {
    const DURS: &[u16] = &[35, 40, 50, 60, 70, 80];
    let max_durability = DURS[rng.gen_usize(DURS.len())];
    let job_level = if rng.next_f32() < 0.85 {
        100
    } else {
        rng.gen_range_i32(55, 99) as u8
    };
    let specialist = job_level >= 55 && rng.next_f32() < 0.50;
    let base_progress = rng.gen_range_i32(220, 420) as u32;
    let base_quality = rng.gen_range_i32(250, 480) as u32;
    let max_cp = if job_level < 80 {
        rng.gen_range_i32(420, 640) as u16
    } else if rng.next_f32() < 0.35 {
        rng.gen_range_i32(610, 695) as u16
    } else {
        rng.gen_range_i32(695, 840) as u16
    };

    let u = rng.next_f32();

    // 13.3% of Wing B (~6% total): Synthetic Pure Completion
    if u < 0.133 {
        let is_expert = rng.next_f32() < 0.30;
        let tilde_p0 = if max_durability <= 40 {
            rng.gen_range_f32(5.0, 24.0)
        } else {
            rng.gen_range_f32(8.0, 40.0)
        };
        let max_progress =
            ((tilde_p0 * base_progress as f32).round() as u32).max(base_progress * 3);
        let max_quality = if rng.next_f32() < 0.50 {
            0
        } else {
            (rng.gen_range_f32(20.0, 80.0) * base_quality as f32).round() as u32
        };
        let spec = ExpertRecipeSpec {
            name_cn: format!("合成纯完工(D{max_durability})"),
            recipe_level: 770,
            max_progress,
            max_quality,
            max_durability,
            base_progress,
            base_quality,
            req_craftsmanship: 0,
            job_level,
            max_cp,
            is_expert,
            is_collectable: false,
            manipulation_unlocked: job_level >= 65,
            specialist,
            conditions: sample_synthetic_conditions(is_expert, job_level, rng),
            recipe_id: None,
            target_quality: None,
            recipe_job_level: job_level,
            stellar_steady_hand_charges: 0,
            material_miracle_charges: 0,
            match_source: RecipeMatchSource::ManualPreset,
            splendorous_good_bonus: false,
            quality_tiers: [0, 0, 0],
            utility_weights: crate::features::UtilityWeights::pure_completion(),
        };
        return UniversalTask {
            spec,
            quality_tiers: [0, 0, 0],
            utility_weights: UtilityWeights::pure_completion(),
            track: BenchmarkTrack::Track1aPureCompletion,
        };
    }

    // 22.2% of Wing B (~10% total): Synthetic Continuous HQ (standard 4-ball & perturbed)
    if u < 0.355 {
        let (p_lo, p_hi, q_lo, q_hi) = if max_durability <= 40 {
            (10.0, 24.0, 32.0, 74.0)
        } else {
            (14.0, 36.0, 46.0, 98.0)
        };
        let max_progress = (rng.gen_range_f32(p_lo, p_hi) * base_progress as f32).round() as u32;
        let max_quality = (rng.gen_range_f32(q_lo, q_hi) * base_quality as f32).round() as u32;
        let spec = ExpertRecipeSpec {
            name_cn: format!("合成常规HQ(D{max_durability})"),
            recipe_level: 770,
            max_progress,
            max_quality,
            max_durability,
            base_progress,
            base_quality,
            req_craftsmanship: 0,
            job_level,
            max_cp,
            is_expert: false,
            is_collectable: false,
            manipulation_unlocked: job_level >= 65,
            specialist,
            conditions: sample_synthetic_conditions(false, job_level, rng),
            recipe_id: None,
            target_quality: None,
            recipe_job_level: job_level,
            stellar_steady_hand_charges: 0,
            material_miracle_charges: 0,
            match_source: RecipeMatchSource::ManualPreset,
            splendorous_good_bonus: false,
            quality_tiers: [max_quality, max_quality, max_quality],
            utility_weights: crate::features::UtilityWeights::continuous_hq(),
        };
        let weights = if rng.next_f32() < 0.72 {
            UtilityWeights::continuous_hq()
        } else {
            UtilityWeights::hq_with_full_bonus(rng.gen_range_f32(0.15, 0.45))
        };
        return UniversalTask {
            spec,
            quality_tiers: [max_quality, max_quality, max_quality],
            utility_weights: weights,
            track: BenchmarkTrack::Track1bStandardTight,
        };
    }

    // 31.1% of Wing B (~14% total): Synthetic Hard-Threshold Expert + Dirichlet conditions
    if u < 0.666 {
        let conditions = sample_synthetic_conditions(true, job_level, rng);
        let has_pliant = conditions.prob_of(CraftCondition::Pliant) > 1e-4;
        let (p_lo, p_hi, q_lo, q_hi) = match (max_durability <= 40, has_pliant) {
            (true, false) => (15.0, 32.0, 44.0, 78.0),
            (true, true) => (16.0, 36.0, 50.0, 88.0),
            (false, false) => (18.0, 40.0, 52.0, 92.0),
            (false, true) => (20.0, 44.0, 58.0, 108.0),
        };
        let cp_adj = if max_cp < 680 { 0.88 } else { 1.0 };
        let max_progress = (rng.gen_range_f32(p_lo, p_hi) * base_progress as f32).round() as u32;
        let max_quality =
            (rng.gen_range_f32(q_lo, q_hi) * cp_adj * base_quality as f32).round() as u32;
        let spec = ExpertRecipeSpec {
            name_cn: format!("合成硬门槛高难(D{max_durability})"),
            recipe_level: 776,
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
            manipulation_unlocked: job_level >= 65,
            specialist,
            conditions,
            recipe_id: None,
            target_quality: Some(max_quality),
            recipe_job_level: job_level,
            stellar_steady_hand_charges: 0,
            material_miracle_charges: 0,
            match_source: RecipeMatchSource::ManualPreset,
            splendorous_good_bonus: false,
            quality_tiers: [max_quality, max_quality, max_quality],
            utility_weights: crate::features::UtilityWeights::hard_threshold(),
        };
        return UniversalTask {
            spec,
            quality_tiers: [max_quality, max_quality, max_quality],
            utility_weights: UtilityWeights::hard_threshold(),
            track: BenchmarkTrack::Track2cRealExdExperts,
        };
    }

    // 24.4% of Wing B (~11% total): Synthetic Multi-Tier Collectable / Cosmic
    if u < 0.910 {
        let is_expert = rng.next_f32() < 0.65;
        let conditions = sample_synthetic_conditions(is_expert, job_level, rng);
        let (p_lo, p_hi, q_lo, q_hi) = if max_durability <= 40 {
            (14.0, 32.0, 46.0, 84.0)
        } else {
            (18.0, 40.0, 56.0, 104.0)
        };
        let max_progress = (rng.gen_range_f32(p_lo, p_hi) * base_progress as f32).round() as u32;
        let max_quality = (rng.gen_range_f32(q_lo, q_hi) * base_quality as f32).round() as u32;
        let (tiers, weights) = sample_three_tier_goal(max_quality, rng);
        let spec = ExpertRecipeSpec {
            name_cn: format!("合成多档收藏(D{max_durability})"),
            recipe_level: if is_expert { 776 } else { 770 },
            max_progress,
            max_quality,
            max_durability,
            base_progress,
            base_quality,
            req_craftsmanship: 0,
            job_level,
            max_cp,
            is_expert,
            is_collectable: true,
            manipulation_unlocked: job_level >= 65,
            specialist,
            conditions,
            recipe_id: None,
            target_quality: Some(tiers[2]),
            recipe_job_level: job_level,
            stellar_steady_hand_charges: 0,
            material_miracle_charges: 0,
            match_source: RecipeMatchSource::ManualPreset,
            splendorous_good_bonus: false,
            quality_tiers: tiers,
            utility_weights: crate::features::UtilityWeights::from_array(weights.as_array()),
        };
        return UniversalTask {
            spec,
            quality_tiers: tiers,
            utility_weights: weights,
            track: BenchmarkTrack::Track3CollectableCosmic,
        };
    }

    // 9.0% of Wing B (~4% total): Synthetic Mixed OOD Utility & Extreme Dirichlet conditions
    let is_expert = rng.next_f32() < 0.80;
    let conditions = sample_synthetic_conditions(is_expert, job_level, rng);
    let max_progress = (rng.gen_range_f32(14.0, 38.0) * base_progress as f32).round() as u32;
    let max_quality = (rng.gen_range_f32(42.0, 96.0) * base_quality as f32).round() as u32;
    let q1 = ((max_quality as f32 * rng.gen_range_f32(0.35, 0.52)).round() as u32).max(1);
    let q2 = ((max_quality as f32 * rng.gen_range_f32(0.62, 0.80)).round() as u32).max(q1 + 1);
    let q3 = max_quality.max(q2 + 1);
    let weights = UtilityWeights::from_array([
        sample_gamma(1.0, rng),
        sample_gamma(1.0, rng),
        sample_gamma(1.0, rng),
        sample_gamma(1.2, rng),
    ]);
    let spec = ExpertRecipeSpec {
        name_cn: format!("合成混合效用OOD(D{max_durability})"),
        recipe_level: if is_expert { 776 } else { 770 },
        max_progress,
        max_quality,
        max_durability,
        base_progress,
        base_quality,
        req_craftsmanship: 0,
        job_level,
        max_cp,
        is_expert,
        is_collectable: false,
        manipulation_unlocked: job_level >= 65,
        specialist,
        conditions,
        recipe_id: None,
        target_quality: Some(q3),
        recipe_job_level: job_level,
        stellar_steady_hand_charges: 0,
        material_miracle_charges: 0,
        match_source: RecipeMatchSource::ManualPreset,
        splendorous_good_bonus: false,
        quality_tiers: [q1, q2, q3],
        utility_weights: crate::features::UtilityWeights::from_array(weights.as_array()),
    };
    UniversalTask {
        spec,
        quality_tiers: [q1, q2, q3],
        utility_weights: weights,
        track: BenchmarkTrack::Track4OodRandom,
    }
}

/// Build an unseen Track 4 OOD task (strictly disjoint extreme Dirichlet & unusual durabilities).
fn sample_ood_benchmark_task(rng: &mut FastRng) -> UniversalTask {
    const OOD_DURS: &[u16] = &[30, 45, 50, 65, 75];
    let max_durability = OOD_DURS[rng.gen_usize(OOD_DURS.len())];
    let specialist = rng.next_f32() < 0.50;
    let base_progress = rng.gen_range_i32(230, 390) as u32;
    let base_quality = rng.gen_range_i32(260, 440) as u32;
    let max_cp = rng.gen_range_i32(580, 860) as u16;

    // Extreme unseen Dirichlet condition tables (kappa = 2.2) over unusual sparse masks
    const OOD_MASKS: &[&[CraftCondition]] = &[
        &[
            CraftCondition::Normal,
            CraftCondition::Good,
            CraftCondition::Sturdy,
            CraftCondition::Malleable,
        ],
        &[
            CraftCondition::Normal,
            CraftCondition::Good,
            CraftCondition::Centered,
            CraftCondition::Primed,
        ],
        &[
            CraftCondition::Normal,
            CraftCondition::Sturdy,
            CraftCondition::Pliant,
            CraftCondition::GoodOmen,
        ],
        &[
            CraftCondition::Normal,
            CraftCondition::Good,
            CraftCondition::Sturdy,
            CraftCondition::Pliant,
            CraftCondition::Primed,
        ],
        &[
            CraftCondition::Normal,
            CraftCondition::Good,
            CraftCondition::Centered,
            CraftCondition::Malleable,
            CraftCondition::GoodOmen,
        ],
        &[
            CraftCondition::Normal,
            CraftCondition::Good,
            CraftCondition::Excellent,
            CraftCondition::Sturdy,
        ],
    ];
    let mask = OOD_MASKS[rng.gen_usize(OOD_MASKS.len())];
    let mut base_entries = Vec::with_capacity(mask.len());
    let u_w = 1.0 / mask.len() as f32;
    for &c in mask {
        base_entries.push((c, u_w));
    }
    let base_cw = ConditionWeights::from_entries(base_entries);
    let conditions = perturb_conditions_dirichlet(&base_cw, 2.2, 0.12, rng);

    let (p_hi, q_hi) = if max_durability <= 45 {
        (26.0, 68.0)
    } else {
        (36.0, 88.0)
    };
    let max_progress = (rng.gen_range_f32(14.0, p_hi) * base_progress as f32).round() as u32;
    let max_quality = (rng.gen_range_f32(42.0, q_hi) * base_quality as f32).round() as u32;

    let (tiers, weights) = match rng.gen_usize(4) {
        0 => {
            // Mixed continuous HQ + 3-tier hybrid
            let q1 = (max_quality as f32 * 0.45).round() as u32;
            let q2 = (max_quality as f32 * 0.72).round() as u32;
            let w = UtilityWeights::from_array([
                sample_gamma(1.5, rng),
                sample_gamma(1.0, rng),
                sample_gamma(1.0, rng),
                sample_gamma(1.5, rng),
            ]);
            ([q1, q2, max_quality], w)
        }
        1 => (
            [max_quality, max_quality, max_quality],
            UtilityWeights::hard_threshold(),
        ),
        2 => sample_three_tier_goal(max_quality, rng),
        _ => (
            [max_quality, max_quality, max_quality],
            UtilityWeights::continuous_hq(),
        ),
    };

    let spec = ExpertRecipeSpec {
        name_cn: format!("OOD极端(D{max_durability},CP{max_cp})"),
        recipe_level: 776,
        max_progress,
        max_quality,
        max_durability,
        base_progress,
        base_quality,
        req_craftsmanship: 0,
        job_level: 100,
        max_cp,
        is_expert: true,
        is_collectable: false,
        manipulation_unlocked: true,
        specialist,
        conditions,
        recipe_id: None,
        target_quality: Some(tiers[2]),
        recipe_job_level: 100,
        stellar_steady_hand_charges: 0,
        material_miracle_charges: 0,
        match_source: RecipeMatchSource::ManualPreset,
        splendorous_good_bonus: false,
        quality_tiers: tiers,
        utility_weights: crate::features::UtilityWeights::from_array(weights.as_array()),
    };

    UniversalTask {
        spec,
        quality_tiers: tiers,
        utility_weights: weights,
        track: BenchmarkTrack::Track4OodRandom,
    }
}

/// Frozen seed constants for the Four-Track Universal Benchmark Suite (strictly disjoint from training & val).
pub const BENCH_CORE_SUITE_SEED: u64 = 0xFA04_7BAC_2026_0003;
pub const BENCH_CORE_EP_SEED: u64 = 0x51EC_0003_0000_0001;

/// Build the frozen, deterministic Four-Track Universal Benchmark Suite (500 episodes total):
/// - Track 1 (80 eps): 30 Full-Gear HQ Speedrun + 10 Pure Completion + 40 Tight Under-Geared 4-Ball
/// - Track 2 (260 eps): 100 Waterway 1523 Spec + 60 Waterway 1523 NonSpec 764CP + 40 NonSpec 664CP + 60 Diverse Real EXD Experts
/// - Track 3 (80 eps): 80 Multi-Tier Collectables / Cosmic Exploration (40 `Q_3 < Q_max` + 40 `Q_3 = Q_max`)
/// - Track 4 (80 eps): 80 Unseen OOD Extreme Dirichlet + Unconventional D/CP + Mixed Utility
pub fn build_frozen_universal_benchmark_suite(seed: u64) -> Vec<UniversalTask> {
    let cat = RecipeCatalog::global();
    let mut rng = FastRng::new(seed);
    let mut tasks = Vec::with_capacity(500);

    // ── Track 1a-HQ (30 eps): Real Lv.90-100 Standard 4-Ball Full-Gear Speedrun ──
    for _ in 0..30 {
        let entry = &cat.standard_endgame[rng.gen_usize(cat.standard_endgame.len())];
        let spec = instantiate_catalog_entry(entry, 100, 0.95, true, Some(764), false, &mut rng);
        let qm = spec.max_quality;
        tasks.push(UniversalTask {
            spec,
            quality_tiers: [qm, qm, qm],
            utility_weights: UtilityWeights::continuous_hq(),
            track: BenchmarkTrack::Track1aStandardSpeedrunHq,
        });
    }

    // ── Track 1a-Pure (10 eps): Real Pure Completion Speedrun (w=(0,1,0,0), Q_k=0) ──
    for i in 0..10 {
        let entry = if i < 6 && !cat.zero_quality.is_empty() {
            &cat.zero_quality[rng.gen_usize(cat.zero_quality.len())]
        } else {
            &cat.standard_endgame[rng.gen_usize(cat.standard_endgame.len())]
        };
        let spec = instantiate_catalog_entry(entry, 100, 0.85, false, Some(700), false, &mut rng);
        tasks.push(UniversalTask {
            spec,
            quality_tiers: [0, 0, 0],
            utility_weights: UtilityWeights::pure_completion(),
            track: BenchmarkTrack::Track1aPureCompletion,
        });
    }

    // ── Track 1b-Tight (40 eps): Real Standard 4-Ball Under-Geared (Exploit Good/Excellent!) ──
    for _ in 0..40 {
        let pool = if rng.next_f32() < 0.70 {
            &cat.standard_endgame
        } else {
            &cat.standard_mid
        };
        let entry = &pool[rng.gen_usize(pool.len())];
        let lv = if entry.rlvl_job_level < 90 {
            entry.rlvl_job_level
        } else {
            100
        };
        let cp = if lv < 90 {
            rng.gen_range_i32(460, 560) as u16
        } else {
            rng.gen_range_i32(540, 650) as u16
        };
        // Tight gear (0.04..0.24) so pure white-ball falls short of 100% and Good/Excellent matter!
        let spec = instantiate_catalog_entry(
            entry,
            lv,
            rng.gen_range_f32(0.04, 0.24),
            rng.next_f32() < 0.35,
            Some(cp),
            false,
            &mut rng,
        );
        let qm = spec.max_quality;
        tasks.push(UniversalTask {
            spec,
            quality_tiers: [qm, qm, qm],
            utility_weights: UtilityWeights::continuous_hq(),
            track: BenchmarkTrack::Track1bStandardTight,
        });
    }

    // ── Track 2a (100 eps): Real EXD Flag=1523 Waterway Specialist (5634/5629/764) ──
    let ww_spec_764 = waterway_1523_spec(true, 764, 5629);
    for _ in 0..100 {
        tasks.push(UniversalTask {
            spec: ww_spec_764.clone(),
            quality_tiers: [31500, 31500, 31500],
            utility_weights: UtilityWeights::hard_threshold(),
            track: BenchmarkTrack::Track2aWaterway1523Spec,
        });
    }

    // ── Track 2b (100 eps = 60 x 764CP + 40 x 664CP no-food): Waterway 1523 Non-Specialist ──
    let ww_non_764 = waterway_1523_spec(false, 764, 5629);
    for _ in 0..60 {
        tasks.push(UniversalTask {
            spec: ww_non_764.clone(),
            quality_tiers: [31500, 31500, 31500],
            utility_weights: UtilityWeights::hard_threshold(),
            track: BenchmarkTrack::Track2bWaterway1523NonSpec764,
        });
    }
    let ww_non_664 = waterway_1523_spec(false, 664, 5514);
    for _ in 0..40 {
        tasks.push(UniversalTask {
            spec: ww_non_664.clone(),
            quality_tiers: [31500, 31500, 31500],
            utility_weights: UtilityWeights::hard_threshold(),
            track: BenchmarkTrack::Track2bWaterway1523NonSpec664,
        });
    }

    // ── Track 2c (60 eps): Diverse Real EXD Expert Recipes across all 48 ConditionsFlags ──
    for i in 0..60 {
        let pool = if !cat.cosmic_expert.is_empty() && i % 2 == 0 {
            &cat.cosmic_expert
        } else {
            &cat.real_experts
        };
        let entry = &pool[rng.gen_usize(pool.len())];
        let specialist = i % 2 == 0;
        let cp = if i % 3 == 0 {
            664
        } else {
            rng.gen_range_i32(710, 780) as u16
        };
        let mut spec = instantiate_catalog_entry(
            entry,
            100,
            rng.gen_range_f32(0.42, 0.82),
            specialist,
            Some(cp),
            false,
            &mut rng,
        );
        // Guarantee diverse coverage across the 48 real EXD flags
        let (_, flag) = EXPERT_RLVL_CONDITIONS_FLAGS
            [(i * 7 + rng.gen_usize(5)) % EXPERT_RLVL_CONDITIONS_FLAGS.len()];
        if entry.conditions_flag.is_none() {
            spec.conditions = ConditionWeights::from_conditions_flag(flag);
        }
        let qt = spec.max_quality;
        tasks.push(UniversalTask {
            spec,
            quality_tiers: [qt, qt, qt],
            utility_weights: UtilityWeights::hard_threshold(),
            track: BenchmarkTrack::Track2cRealExdExperts,
        });
    }

    // ── Track 3 (80 eps): Multi-Tier Collectables / Cosmic (40 Q_3 < Q_max + 40 Q_3 = Q_max) ──
    for i in 0..80 {
        let entry = if i % 3 == 0 && !cat.collectables.is_empty() {
            &cat.collectables[rng.gen_usize(cat.collectables.len())]
        } else if i % 3 == 1 && !cat.cosmic_standard.is_empty() {
            &cat.cosmic_standard[rng.gen_usize(cat.cosmic_standard.len())]
        } else if !cat.cosmic_expert.is_empty() {
            &cat.cosmic_expert[rng.gen_usize(cat.cosmic_expert.len())]
        } else {
            &cat.collectables[rng.gen_usize(cat.collectables.len())]
        };
        let specialist = i % 2 == 0;
        let cp = rng.gen_range_i32(664, 780) as u16;
        let spec = instantiate_catalog_entry(
            entry,
            100,
            rng.gen_range_f32(0.40, 0.85),
            specialist,
            Some(cp),
            false,
            &mut rng,
        );
        let qm = spec.max_quality.max(10);
        // First 40 strictly have Q_3 < Q_max to test stopping quality immediately after Gold!
        let q3 = if i < 40 {
            ((qm as f32 * rng.gen_range_f32(0.78, 0.90)).round() as u32).clamp(3, qm - 1)
        } else {
            qm
        };
        let q1 = ((q3 as f32 * 0.45).round() as u32).clamp(1, q3 - 2);
        let q2 = ((q3 as f32 * 0.72).round() as u32).clamp(q1 + 1, q3 - 1);
        let weights = UtilityWeights::multi_tier(0.25, 0.30, 0.45);
        tasks.push(UniversalTask {
            spec,
            quality_tiers: [q1, q2, q3],
            utility_weights: weights,
            track: BenchmarkTrack::Track3CollectableCosmic,
        });
    }

    // ── Track 4 (80 eps): Unseen OOD Extreme Dirichlet + Unconventional D/CP + Mixed Utility ──
    for _ in 0..80 {
        tasks.push(sample_ood_benchmark_task(&mut rng));
    }

    // Touch EXPERT_PRESETS to ensure it's linked/consistent with Waterway 1523
    debug_assert!(!EXPERT_PRESETS.is_empty());

    tasks
}

/// Frozen seed for Track 2d Splendorous/Cosmic `1.75x` Good subgroup (240 episodes).
pub const BENCH_SPLEND_EP_SEED: u64 = 0x51EC_0004_1750_0001;

/// Build Track 2d — Splendorous / Cosmic mainhand `1.75x` Good benchmark subgroup (240 episodes):
/// - 100 Waterway 1523 Specialist (5634 / 5629 / 764 CP, `splendorous_good_bonus = true`)
/// - 100 Waterway 1523 Non-Specialist (5634 / 5629 / 764 CP, `splendorous_good_bonus = true`)
/// -  40 Waterway 1523 Non-Specialist (5634 / 5514 / 664 CP no-food, `splendorous_good_bonus = true`)
pub fn build_frozen_splendorous_suite_240() -> Vec<UniversalTask> {
    let mut tasks = Vec::with_capacity(240);
    let ww_s = waterway_1523_spec_with_splendorous(true, 764, 5629, true);
    for _ in 0..100 {
        tasks.push(UniversalTask {
            spec: ww_s.clone(),
            quality_tiers: [31500, 31500, 31500],
            utility_weights: UtilityWeights::hard_threshold(),
            track: BenchmarkTrack::Track2dWaterway1523SplendSpec,
        });
    }
    let ww_n764 = waterway_1523_spec_with_splendorous(false, 764, 5629, true);
    for _ in 0..100 {
        tasks.push(UniversalTask {
            spec: ww_n764.clone(),
            quality_tiers: [31500, 31500, 31500],
            utility_weights: UtilityWeights::hard_threshold(),
            track: BenchmarkTrack::Track2dWaterway1523SplendNonSpec764,
        });
    }
    let ww_n664 = waterway_1523_spec_with_splendorous(false, 664, 5514, true);
    for _ in 0..40 {
        tasks.push(UniversalTask {
            spec: ww_n664.clone(),
            quality_tiers: [31500, 31500, 31500],
            utility_weights: UtilityWeights::hard_threshold(),
            track: BenchmarkTrack::Track2dWaterway1523SplendNonSpec664,
        });
    }
    tasks
}

/// Helper: choose hard-threshold utility weights, mixing 20% explicit tiny completion floor
/// `w = (0, 0.02, 0, 0.98)` with `tiers = [0, Q_req, Q_req]` alongside 80% standard `(0, 0, 0, 1)`.
#[inline]
fn sample_hard_threshold_goal(q_req: u32, rng: &mut FastRng) -> ([u32; 3], UtilityWeights) {
    if rng.next_f32() < 0.20 {
        (
            [0, q_req, q_req],
            UtilityWeights::from_array([0.0, 0.02, 0.0, 0.98]),
        )
    } else {
        ([q_req, q_req, q_req], UtilityWeights::hard_threshold())
    }
}

/// Wing A sampler: real full-catalog `RecipeDatabase` (`icexiv-data`) + 48 EXD `ConditionsFlag`s,
/// upgraded with:
/// - `splendorous_good_bonus` (`1.75x` Good) randomized at 45% across non-pure-completion tasks;
/// - real `stellar_steady_hand_charges` from `STELLAR_MISSIONS`;
/// - strengthened hard buckets (EXD 1523 non-spec 664/764 CP, diverse 48-flag EXD experts, tight 4-ball).
pub fn sample_wing_a_real_task(rng: &mut FastRng) -> UniversalTask {
    let cat = RecipeCatalog::global();
    let u = rng.next_f32();

    // 1) 11% of Wing A (~6.0% total): Pure Completion speedrun
    if u < 0.11 {
        let entry = if !cat.zero_quality.is_empty() && rng.next_f32() < 0.55 {
            &cat.zero_quality[rng.gen_usize(cat.zero_quality.len())]
        } else {
            let pool = match rng.gen_usize(3) {
                0 if !cat.standard_low.is_empty() => &cat.standard_low,
                1 if !cat.standard_mid.is_empty() => &cat.standard_mid,
                _ => &cat.standard_endgame,
            };
            &pool[rng.gen_usize(pool.len())]
        };
        let lv = if entry.rlvl_job_level <= 90 && rng.next_f32() < 0.40 {
            entry.rlvl_job_level.max(10)
        } else {
            100
        };
        let gear = rng.gen_range_f32(0.25, 0.95);
        let mut spec =
            instantiate_catalog_entry(entry, lv, gear, rng.next_f32() < 0.50, None, false, rng);
        spec.splendorous_good_bonus = rng.next_f32() < 0.30;
        return UniversalTask {
            spec,
            quality_tiers: [0, 0, 0],
            utility_weights: UtilityWeights::pure_completion(),
            track: BenchmarkTrack::Track1aPureCompletion,
        };
    }

    // 2) 25% of Wing A (~13.8% total): Standard 4-Ball HQ (62% tight under-geared, 38% full-gear speedrun)
    if u < 0.36 {
        let r_bucket = rng.next_f32();
        let entry = if r_bucket < 0.10 && !cat.standard_low.is_empty() {
            &cat.standard_low[rng.gen_usize(cat.standard_low.len())]
        } else if r_bucket < 0.34 && !cat.standard_mid.is_empty() {
            &cat.standard_mid[rng.gen_usize(cat.standard_mid.len())]
        } else {
            &cat.standard_endgame[rng.gen_usize(cat.standard_endgame.len())]
        };
        let lv = if entry.rlvl_job_level < 90 && rng.next_f32() < 0.55 {
            (entry.rlvl_job_level + rng.gen_range_i32(0, 5) as u8).min(100)
        } else {
            100
        };
        let is_tight = rng.next_f32() < 0.62;
        let (gear, cp_override) = if is_tight {
            let g = rng.gen_range_f32(0.03, 0.30);
            let cp = if lv < 90 {
                rng.gen_range_i32(450, 570) as u16
            } else {
                rng.gen_range_i32(525, 665) as u16
            };
            (g, Some(cp))
        } else {
            (rng.gen_range_f32(0.68, 1.00), None)
        };
        let mut spec = instantiate_catalog_entry(
            entry,
            lv,
            gear,
            rng.next_f32() < 0.45,
            cp_override,
            false,
            rng,
        );
        spec.splendorous_good_bonus = rng.next_f32() < 0.45;
        let weights = if rng.next_f32() < 0.75 {
            UtilityWeights::continuous_hq()
        } else {
            UtilityWeights::hq_with_full_bonus(rng.gen_range_f32(0.15, 0.35))
        };
        let qm = spec.max_quality;
        return UniversalTask {
            spec,
            quality_tiers: [qm, qm, qm],
            utility_weights: weights,
            track: if is_tight {
                BenchmarkTrack::Track1bStandardTight
            } else {
                BenchmarkTrack::Track1aStandardSpeedrunHq
            },
        };
    }

    // 3) 24% of Wing A (~13.2% total): Real Collectables & Cosmic Exploration (3-tier)
    if u < 0.60 {
        let r_kind = rng.next_f32();
        let entry = if r_kind < 0.34 && !cat.collectables.is_empty() {
            &cat.collectables[rng.gen_usize(cat.collectables.len())]
        } else if r_kind < 0.64 && !cat.cosmic_standard.is_empty() {
            &cat.cosmic_standard[rng.gen_usize(cat.cosmic_standard.len())]
        } else if !cat.cosmic_expert.is_empty() {
            &cat.cosmic_expert[rng.gen_usize(cat.cosmic_expert.len())]
        } else {
            &cat.collectables[rng.gen_usize(cat.collectables.len())]
        };
        let lv = if entry.recipe.max_level_scaling != 0 && rng.next_f32() < 0.25 {
            rng.gen_range_i32(50, 100) as u8
        } else if entry.rlvl_job_level < 90 && rng.next_f32() < 0.30 {
            entry.rlvl_job_level
        } else {
            100
        };
        let gear = rng.gen_range_f32(0.32, 0.88);
        let mut spec = instantiate_catalog_entry(
            entry,
            lv,
            gear,
            rng.next_f32() < 0.50,
            None,
            rng.next_f32() < 0.35,
            rng,
        );
        spec.splendorous_good_bonus = rng.next_f32() < 0.45;
        let (tiers, weights) = sample_three_tier_goal(spec.max_quality, rng);
        return UniversalTask {
            spec,
            quality_tiers: tiers,
            utility_weights: weights,
            track: BenchmarkTrack::Track3CollectableCosmic,
        };
    }

    // 4) 40% of Wing A (~22.0% total): Real EXD Experts (46% Waterway 1523 + 54% Diverse 48-Flag EXD)
    if rng.next_f32() < 0.46 {
        // Strengthened Waterway 1523 bucket (~10.9% total): 65% Non-Spec (heavy 664 & 764 CP), 35% Spec
        let specialist = rng.next_f32() < 0.35;
        let splendorous = rng.next_f32() < 0.48;
        let (cp, ctrl) = if !specialist && rng.next_f32() < 0.50 {
            // 664 CP no-food hard band
            (
                rng.gen_range_i32(648, 692) as u16,
                (5514 + rng.gen_range_i32(-180, 180)).clamp(5200, 5900) as u16,
            )
        } else {
            // 764 CP food band
            (
                rng.gen_range_i32(710, 810) as u16,
                (5629 + rng.gen_range_i32(-200, 200)).clamp(5250, 6050) as u16,
            )
        };
        let craft = (5634 + rng.gen_range_i32(-180, 180)).clamp(5300, 6050) as u16;
        let profile = CrafterProfile {
            level: 100,
            craftsmanship: craft,
            control: ctrl,
            cp,
            manipulation: true,
            heart_and_soul: specialist,
            quick_innovation: specialist,
            food: None,
            potion: None,
            splendorous_good_bonus: splendorous,
        };
        let mut spec = damaged_waterway_component_preset(&profile);
        let base_cond = ConditionWeights::from_conditions_flag(WATERWAY_CONDITIONS_FLAG);
        spec.conditions = if rng.next_f32() < 0.65 {
            base_cond
        } else {
            perturb_conditions_dirichlet(&base_cond, rng.gen_range_f32(12.0, 32.0), 0.10, rng)
        };
        let (tiers, weights) = sample_hard_threshold_goal(31500, rng);
        let track = match (splendorous, specialist, cp <= 692) {
            (true, true, _) => BenchmarkTrack::Track2dWaterway1523SplendSpec,
            (true, false, true) => BenchmarkTrack::Track2dWaterway1523SplendNonSpec664,
            (true, false, false) => BenchmarkTrack::Track2dWaterway1523SplendNonSpec764,
            (false, true, _) => BenchmarkTrack::Track2aWaterway1523Spec,
            (false, false, true) => BenchmarkTrack::Track2bWaterway1523NonSpec664,
            (false, false, false) => BenchmarkTrack::Track2bWaterway1523NonSpec764,
        };
        return UniversalTask {
            spec,
            quality_tiers: tiers,
            utility_weights: weights,
            track,
        };
    }

    // Diverse real EXD 48-flag experts (~13.3% total)
    let specialist = rng.next_f32() < 0.45;
    let pool = if !cat.cosmic_expert.is_empty() && rng.next_f32() < 0.45 {
        &cat.cosmic_expert
    } else if !cat.real_experts.is_empty() {
        &cat.real_experts
    } else {
        &cat.standard_endgame
    };
    let entry = &pool[rng.gen_usize(pool.len())];
    let lv = if entry.rlvl_job_level < 100 && rng.next_f32() < 0.20 {
        entry.rlvl_job_level.max(80)
    } else {
        100
    };
    let gear = rng.gen_range_f32(0.35, 0.85);
    let cp = if rng.next_f32() < 0.38 {
        rng.gen_range_i32(650, 695) as u16
    } else {
        rng.gen_range_i32(700, 795) as u16
    };
    let mut spec = instantiate_catalog_entry(
        entry,
        lv,
        gear,
        specialist,
        Some(cp),
        rng.next_f32() < 0.40,
        rng,
    );
    spec.splendorous_good_bonus = rng.next_f32() < 0.45;
    if entry.conditions_flag.is_none() || rng.next_f32() < 0.30 {
        let (_, flag) =
            EXPERT_RLVL_CONDITIONS_FLAGS[rng.gen_usize(EXPERT_RLVL_CONDITIONS_FLAGS.len())];
        let base_cw = ConditionWeights::from_conditions_flag(flag);
        spec.conditions = if rng.next_f32() < 0.55 {
            base_cw
        } else {
            perturb_conditions_dirichlet(&base_cw, rng.gen_range_f32(8.0, 28.0), 0.10, rng)
        };
    }
    let qt = spec.max_quality;
    let (tiers, weights) = sample_hard_threshold_goal(qt, rng);
    UniversalTask {
        spec,
        quality_tiers: tiers,
        utility_weights: weights,
        track: BenchmarkTrack::Track2cRealExdExperts,
    }
}

/// Wing B sampler: continuous dimensionless synthetic space + Dirichlet perturbation,
/// upgraded with `splendorous_good_bonus` (`45%`), cosmic `stellar_steady_hand_charges` (`0..=3`),
/// and stronger coverage of hard EXD / tight 4-ball regimes.
pub fn sample_wing_b_task(rng: &mut FastRng) -> UniversalTask {
    let mut task = sample_wing_b_synthetic_task(rng);
    // Inject 45% splendorous_good_bonus across synthetic space
    task.spec.splendorous_good_bonus = rng.next_f32() < 0.45;
    // Exercise f[61] = stellar_steady_hand_charges / 3.0 on cosmic / multi-tier / OOD tasks
    if matches!(
        task.track,
        BenchmarkTrack::Track3CollectableCosmic | BenchmarkTrack::Track4OodRandom
    ) && rng.next_f32() < 0.40
    {
        task.spec.stellar_steady_hand_charges = (1 + rng.gen_usize(3)) as u8; // 1..=3
    }
    // Mix 20% explicit tiny completion floor on synthetic hard-threshold tasks
    if task.track == BenchmarkTrack::Track2cRealExdExperts && rng.next_f32() < 0.20 {
        let qt = task.spec.max_quality;
        task.quality_tiers = [0, qt, qt];
        task.utility_weights = UtilityWeights::from_array([0.0, 0.02, 0.0, 0.98]);
    }
    task
}

/// Base Two-Wing Universal Domain Randomization sampler (55% Wing A real + 45% Wing B synthetic).
fn sample_base_training_task(rng: &mut FastRng) -> UniversalTask {
    if rng.next_f32() < 0.55 {
        sample_wing_a_real_task(rng)
    } else {
        sample_wing_b_task(rng)
    }
}

/// Base high-sim distillation sampler: keeps 100% of all 4 tracks + OOD represented
/// (zero forgetting) while focusing high-sim PUCT compute on the highest-leverage decision regimes:
/// - 18% Waterway 1523 1.50x (heavy non-spec 664 & 764 CP + spec)
/// - 16% Waterway 1523 1.75x (Splendorous/Cosmic mainhand across spec, 764 CP, 664 CP)
/// - 18% Diverse real EXD 48-flag experts (1.50x & 1.75x)
/// - 16% Tight under-geared 4-ball HQ (mid & endgame, gear 0.03..0.28) + 6% speedrun HQ & pure comp
/// - 14% Multi-tier Collectable & Cosmic (50% Q_3 < Q_max, real stellar_steady_hand_charges)
/// - 12% Wing B synthetic Dirichlet + OOD mixed utility (45% 1.75x, cosmic charges 0..=3)
fn sample_base_distill_task(rng: &mut FastRng) -> UniversalTask {
    let cat = RecipeCatalog::global();
    let u = rng.next_f32();

    // 1) 6% Speedrun HQ & Pure Completion (prevents any forgetting on Track 1a)
    if u < 0.06 {
        if rng.next_f32() < 0.45 {
            let entry = if !cat.zero_quality.is_empty() && rng.next_f32() < 0.50 {
                &cat.zero_quality[rng.gen_usize(cat.zero_quality.len())]
            } else {
                &cat.standard_endgame[rng.gen_usize(cat.standard_endgame.len())]
            };
            let spec = instantiate_catalog_entry(
                entry,
                100,
                rng.gen_range_f32(0.45, 0.95),
                false,
                None,
                false,
                rng,
            );
            return UniversalTask {
                spec,
                quality_tiers: [0, 0, 0],
                utility_weights: UtilityWeights::pure_completion(),
                track: BenchmarkTrack::Track1aPureCompletion,
            };
        } else {
            let entry = &cat.standard_endgame[rng.gen_usize(cat.standard_endgame.len())];
            let mut spec = instantiate_catalog_entry(
                entry,
                100,
                rng.gen_range_f32(0.75, 1.00),
                true,
                Some(764),
                false,
                rng,
            );
            spec.splendorous_good_bonus = rng.next_f32() < 0.40;
            let qm = spec.max_quality;
            return UniversalTask {
                spec,
                quality_tiers: [qm, qm, qm],
                utility_weights: UtilityWeights::continuous_hq(),
                track: BenchmarkTrack::Track1aStandardSpeedrunHq,
            };
        }
    }

    // 2) 20% Tight Under-Geared Standard 4-Ball (mid + endgame, matching Track 1b closely)
    if u < 0.26 {
        let pool = if rng.next_f32() < 0.68 {
            &cat.standard_endgame
        } else {
            &cat.standard_mid
        };
        let entry = &pool[rng.gen_usize(pool.len())];
        let lv = if entry.rlvl_job_level < 90 {
            entry.rlvl_job_level
        } else {
            100
        };
        let cp = if lv < 90 {
            rng.gen_range_i32(455, 565) as u16
        } else {
            rng.gen_range_i32(530, 655) as u16
        };
        let mut spec = instantiate_catalog_entry(
            entry,
            lv,
            rng.gen_range_f32(0.03, 0.26),
            rng.next_f32() < 0.35,
            Some(cp),
            false,
            rng,
        );
        spec.splendorous_good_bonus = rng.next_f32() < 0.35;
        let weights = if rng.next_f32() < 0.80 {
            UtilityWeights::continuous_hq()
        } else {
            UtilityWeights::hq_with_full_bonus(0.25)
        };
        let qm = spec.max_quality;
        return UniversalTask {
            spec,
            quality_tiers: [qm, qm, qm],
            utility_weights: weights,
            track: BenchmarkTrack::Track1bStandardTight,
        };
    }

    // 3) 30% Waterway 1523 (15% 1.50x + 15% 1.75x) across Spec, NonSpec 764 CP, NonSpec 664 CP
    if u < 0.56 {
        let splendorous = u >= 0.41; // 15% false, 15% true
        let bucket = rng.next_f32();
        let (specialist, cp, ctrl) = if bucket < 0.28 {
            // Specialist 764 CP
            (
                true,
                rng.gen_range_i32(720, 800) as u16,
                (5629 + rng.gen_range_i32(-140, 140)).clamp(5350, 5950) as u16,
            )
        } else if bucket < 0.66 {
            // Non-Specialist 764 CP
            (
                false,
                rng.gen_range_i32(720, 800) as u16,
                (5629 + rng.gen_range_i32(-160, 160)).clamp(5350, 5950) as u16,
            )
        } else {
            // Non-Specialist 664 CP no-food
            (
                false,
                rng.gen_range_i32(650, 685) as u16,
                (5514 + rng.gen_range_i32(-140, 140)).clamp(5280, 5800) as u16,
            )
        };
        let craft = (5634 + rng.gen_range_i32(-140, 140)).clamp(5350, 5950) as u16;
        let profile = CrafterProfile {
            level: 100,
            craftsmanship: craft,
            control: ctrl,
            cp,
            manipulation: true,
            heart_and_soul: specialist,
            quick_innovation: specialist,
            food: None,
            potion: None,
            splendorous_good_bonus: splendorous,
        };
        let mut spec = damaged_waterway_component_preset(&profile);
        let base_cond = ConditionWeights::from_conditions_flag(WATERWAY_CONDITIONS_FLAG);
        spec.conditions = if rng.next_f32() < 0.78 {
            base_cond
        } else {
            perturb_conditions_dirichlet(&base_cond, rng.gen_range_f32(14.0, 32.0), 0.10, rng)
        };
        let track = match (splendorous, specialist, cp <= 690) {
            (true, true, _) => BenchmarkTrack::Track2dWaterway1523SplendSpec,
            (true, false, true) => BenchmarkTrack::Track2dWaterway1523SplendNonSpec664,
            (true, false, false) => BenchmarkTrack::Track2dWaterway1523SplendNonSpec764,
            (false, true, _) => BenchmarkTrack::Track2aWaterway1523Spec,
            (false, false, true) => BenchmarkTrack::Track2bWaterway1523NonSpec664,
            (false, false, false) => BenchmarkTrack::Track2bWaterway1523NonSpec764,
        };
        return UniversalTask {
            spec,
            quality_tiers: [31500, 31500, 31500],
            utility_weights: UtilityWeights::hard_threshold(),
            track,
        };
    }

    // 4) 20% Diverse Real EXD 48-Flag Experts
    if u < 0.76 {
        let specialist = rng.next_f32() < 0.45;
        let pool = if !cat.cosmic_expert.is_empty() && rng.next_f32() < 0.50 {
            &cat.cosmic_expert
        } else if !cat.real_experts.is_empty() {
            &cat.real_experts
        } else {
            &cat.standard_endgame
        };
        let entry = &pool[rng.gen_usize(pool.len())];
        let cp = if rng.next_f32() < 0.35 {
            rng.gen_range_i32(655, 690) as u16
        } else {
            rng.gen_range_i32(705, 785) as u16
        };
        let mut spec = instantiate_catalog_entry(
            entry,
            100,
            rng.gen_range_f32(0.38, 0.84),
            specialist,
            Some(cp),
            rng.next_f32() < 0.30,
            rng,
        );
        spec.splendorous_good_bonus = rng.next_f32() < 0.45;
        if entry.conditions_flag.is_none() || rng.next_f32() < 0.28 {
            let (_, flag) =
                EXPERT_RLVL_CONDITIONS_FLAGS[rng.gen_usize(EXPERT_RLVL_CONDITIONS_FLAGS.len())];
            spec.conditions = ConditionWeights::from_conditions_flag(flag);
        }
        let qt = spec.max_quality;
        return UniversalTask {
            spec,
            quality_tiers: [qt, qt, qt],
            utility_weights: UtilityWeights::hard_threshold(),
            track: BenchmarkTrack::Track2cRealExdExperts,
        };
    }

    // 5) 16% Multi-Tier Collectables / Cosmic Exploration (50% Q_3 < Q_max)
    if u < 0.92 {
        let r_kind = rng.next_f32();
        let entry = if r_kind < 0.34 && !cat.collectables.is_empty() {
            &cat.collectables[rng.gen_usize(cat.collectables.len())]
        } else if r_kind < 0.66 && !cat.cosmic_standard.is_empty() {
            &cat.cosmic_standard[rng.gen_usize(cat.cosmic_standard.len())]
        } else {
            &cat.cosmic_expert[rng.gen_usize(cat.cosmic_expert.len())]
        };
        let mut spec = instantiate_catalog_entry(
            entry,
            100,
            rng.gen_range_f32(0.38, 0.86),
            rng.next_f32() < 0.50,
            Some(rng.gen_range_i32(664, 780) as u16),
            false,
            rng,
        );
        spec.splendorous_good_bonus = rng.next_f32() < 0.45;
        let (tiers, weights) = sample_three_tier_goal(spec.max_quality, rng);
        return UniversalTask {
            spec,
            quality_tiers: tiers,
            utility_weights: weights,
            track: BenchmarkTrack::Track3CollectableCosmic,
        };
    }

    // 6) 12% Wing B Synthetic Dirichlet + OOD Mixed Utility
    sample_wing_b_task(rng)
}

// ═══════════════════════════════════════════════════════════════════════════
// Native Cosmic Stellar Steady Hand DR & Track 3b
// ═══════════════════════════════════════════════════════════════════════════

/// Frozen seeds for Track 3b — Cosmic Exploration with Stellar Steady Hand (`charges in 1..=4`, 100 eps).
pub const BENCH_STEADY_HAND_SUITE_SEED: u64 = 0xFA05_3B55_2026_0005;
pub const BENCH_STEADY_HAND_EP_SEED: u64 = 0x51EC_0005_3B00_0001;

/// Clone a benchmark task slice with `stellar_steady_hand_charges = 0` for exact same-seed
/// counterfactual ablation (quantifying the marginal gain of native Steady Hand).
pub fn disable_steady_hand_clone(tasks: &[UniversalTask]) -> Vec<UniversalTask> {
    tasks
        .iter()
        .cloned()
        .map(|mut t| {
            t.spec.stellar_steady_hand_charges = 0;
            t
        })
        .collect()
}

/// Pick a real `STELLAR_MISSIONS` recipe entry that carries `stellar_steady_hand_charges in 1..=4`.
fn pick_real_ssh_entry<'a>(
    cat: &'a RecipeCatalog,
    prefer_expert: Option<bool>,
    charge_slot: Option<usize>,
    rng: &mut FastRng,
) -> &'a CatalogEntry {
    if let Some(slot) = charge_slot {
        let bucket = &cat.cosmic_ssh_by_charge[slot.min(3)];
        if !bucket.is_empty() {
            if let Some(exp) = prefer_expert {
                let matching: Vec<&CatalogEntry> = bucket
                    .iter()
                    .filter(|e| e.recipe.is_expert == exp)
                    .collect();
                if !matching.is_empty() {
                    return matching[rng.gen_usize(matching.len())];
                }
            }
            return &bucket[rng.gen_usize(bucket.len())];
        }
    }
    match prefer_expert {
        Some(true) if !cat.cosmic_ssh_expert.is_empty() => {
            &cat.cosmic_ssh_expert[rng.gen_usize(cat.cosmic_ssh_expert.len())]
        }
        Some(false) if !cat.cosmic_ssh_standard.is_empty() => {
            &cat.cosmic_ssh_standard[rng.gen_usize(cat.cosmic_ssh_standard.len())]
        }
        _ => {
            let total = cat.cosmic_ssh_standard.len() + cat.cosmic_ssh_expert.len();
            let idx = rng.gen_usize(total.max(1));
            if idx < cat.cosmic_ssh_standard.len() {
                &cat.cosmic_ssh_standard[idx]
            } else {
                &cat.cosmic_ssh_expert[idx - cat.cosmic_ssh_standard.len()]
            }
        }
    }
}

/// Build the frozen, deterministic Track 3b — Cosmic Exploration with Stellar Steady Hand suite (100 eps):
/// - 50 eps: Real `STELLAR_MISSIONS` Cosmic 3-Tier (`charges in {1, 2, 3, 4}`, half `Q_3 < Q_max`, half `Q_3 = Q_max`)
/// - 50 eps: Real `STELLAR_MISSIONS` Cosmic Hard-Threshold Expert (`charges in {1, 2, 3, 4}`, `[Q_max; 3]`)
///
/// Realistic moderate-to-tight CP (`610..764`) and gear tiers (`0.16..0.64`) so Steady Hand's
/// 100% `RapidSynthesis` / `HastyTouch` / `DaringTouch` & `Primed` 5-turn bursts are genuinely decisive.
pub fn build_frozen_track3b_steady_hand_suite_100() -> Vec<UniversalTask> {
    let cat = RecipeCatalog::global();
    let mut rng = FastRng::new(BENCH_STEADY_HAND_SUITE_SEED);
    let mut tasks = Vec::with_capacity(100);

    // Charge stratification across {1, 2, 3, 4} (proportional to real game missions while ensuring all 4 charge levels appear strongly)
    const CHARGE_PATTERN: [usize; 10] = [0, 0, 1, 1, 1, 1, 2, 2, 3, 3]; // c1:20%, c2:40%, c3:20%, c4:20%

    // 1) 50 eps: Cosmic 3-Tier with Stellar Steady Hand (25 Q_3 < Q_max + 25 Q_3 = Q_max)
    for i in 0..50 {
        let c_slot = CHARGE_PATTERN[i % CHARGE_PATTERN.len()];
        let prefer_exp = Some(i % 2 == 1);
        let entry = pick_real_ssh_entry(cat, prefer_exp, Some(c_slot), &mut rng);
        let specialist = i % 2 == 0;
        let cp = rng.gen_range_i32(615, 764) as u16;
        let gear = rng.gen_range_f32(0.16, 0.62);
        let mut spec =
            instantiate_catalog_entry(entry, 100, gear, specialist, Some(cp), false, &mut rng);
        debug_assert!(spec.stellar_steady_hand_charges >= 1);
        spec.splendorous_good_bonus = i % 2 == 0;
        let qm = spec.max_quality.max(10);
        let q3 = if i < 25 {
            ((qm as f32 * rng.gen_range_f32(0.78, 0.92)).round() as u32).clamp(3, qm - 1)
        } else {
            qm
        };
        let q1 = ((q3 as f32 * 0.45).round() as u32).clamp(1, q3 - 2);
        let q2 = ((q3 as f32 * 0.72).round() as u32).clamp(q1 + 1, q3 - 1);
        let weights = UtilityWeights::multi_tier(0.25, 0.30, 0.45);
        spec.quality_tiers = [q1, q2, q3];
        spec.utility_weights = crate::features::UtilityWeights::from_array(weights.as_array());
        tasks.push(UniversalTask {
            spec,
            quality_tiers: [q1, q2, q3],
            utility_weights: weights,
            track: BenchmarkTrack::Track3bCosmicSteadyHand,
        });
    }

    // 2) 50 eps: Cosmic Hard-Threshold Expert with Stellar Steady Hand
    for i in 0..50 {
        let c_slot = CHARGE_PATTERN[i % CHARGE_PATTERN.len()];
        let entry = pick_real_ssh_entry(cat, Some(true), Some(c_slot), &mut rng);
        let specialist = i % 2 == 0;
        let cp = rng.gen_range_i32(610, 764) as u16;
        let gear = rng.gen_range_f32(0.18, 0.64);
        let mut spec =
            instantiate_catalog_entry(entry, 100, gear, specialist, Some(cp), false, &mut rng);
        debug_assert!(spec.stellar_steady_hand_charges >= 1);
        spec.splendorous_good_bonus = i % 2 == 1;
        let qt = spec.max_quality.max(10);
        spec.target_quality = Some(qt);
        spec.quality_tiers = [qt, qt, qt];
        spec.utility_weights = crate::features::UtilityWeights::hard_threshold();
        tasks.push(UniversalTask {
            spec,
            quality_tiers: [qt, qt, qt],
            utility_weights: UtilityWeights::hard_threshold(),
            track: BenchmarkTrack::Track3bCosmicSteadyHand,
        });
    }

    tasks
}

/// Sample a dedicated Cosmic Steady Hand task (`charges in 1..=4`) across Wing A (real `STELLAR_MISSIONS`)
/// and Wing B (synthetic dimensionless space with Dirichlet condition perturbations).
pub fn sample_steady_hand_task(rng: &mut FastRng) -> UniversalTask {
    let cat = RecipeCatalog::global();
    // 65% Wing A: Real STELLAR_MISSIONS with authentic steady hand charges (1..=4)
    if rng.next_f32() < 0.65 {
        let r_slot = rng.next_f32();
        let c_slot = if r_slot < 0.22 {
            0 // charges = 1
        } else if r_slot < 0.58 {
            1 // charges = 2
        } else if r_slot < 0.80 {
            2 // charges = 3
        } else {
            3 // charges = 4
        };
        let is_three_tier = rng.next_f32() < 0.50;
        let prefer_exp = if is_three_tier {
            Some(rng.next_f32() < 0.55)
        } else {
            Some(true)
        };
        let entry = pick_real_ssh_entry(cat, prefer_exp, Some(c_slot), rng);
        let specialist = rng.next_f32() < 0.45;
        let is_tight_ssh = rng.next_f32() < 0.55;
        let (gear, cp) = if is_tight_ssh {
            // Tight-CP / high-demand regime where every Steady Hand charge (0-CP 100% Rapid/Hasty/Daring)
            // is decisive and overlapping charges directly loses the craft!
            (
                rng.gen_range_f32(0.05, 0.42),
                rng.gen_range_i32(470, 615) as u16,
            )
        } else {
            (
                rng.gen_range_f32(0.35, 0.78),
                rng.gen_range_i32(615, 764) as u16,
            )
        };
        let lv = if entry.recipe.max_level_scaling != 0 && rng.next_f32() < 0.12 {
            rng.gen_range_i32(90, 100) as u8 // StellarSteadyHand requires Lv.90
        } else {
            100
        };
        let mut spec = instantiate_catalog_entry(
            entry,
            lv,
            gear,
            specialist,
            Some(cp),
            rng.next_f32() < 0.40,
            rng,
        );
        spec.splendorous_good_bonus = rng.next_f32() < 0.48;
        // Occasionally inject Primed-rich or diverse EXD flags so agent masters Primed 5-turn Steady Hand
        if spec.is_expert && rng.next_f32() < 0.25 {
            let (_, flag) =
                EXPERT_RLVL_CONDITIONS_FLAGS[rng.gen_usize(EXPERT_RLVL_CONDITIONS_FLAGS.len())];
            let base_cw = ConditionWeights::from_conditions_flag(flag);
            spec.conditions = if rng.next_f32() < 0.50 {
                base_cw
            } else {
                perturb_conditions_dirichlet(&base_cw, rng.gen_range_f32(6.0, 24.0), 0.10, rng)
            };
        }
        if is_three_tier {
            let (tiers, weights) = sample_three_tier_goal(spec.max_quality.max(10), rng);
            spec.quality_tiers = tiers;
            spec.utility_weights = crate::features::UtilityWeights::from_array(weights.as_array());
            return UniversalTask {
                spec,
                quality_tiers: tiers,
                utility_weights: weights,
                track: BenchmarkTrack::Track3bCosmicSteadyHand,
            };
        } else {
            let qt = spec.max_quality.max(10);
            let (tiers, weights) = sample_hard_threshold_goal(qt, rng);
            spec.target_quality = Some(qt);
            spec.quality_tiers = tiers;
            spec.utility_weights = crate::features::UtilityWeights::from_array(weights.as_array());
            return UniversalTask {
                spec,
                quality_tiers: tiers,
                utility_weights: weights,
                track: BenchmarkTrack::Track3bCosmicSteadyHand,
            };
        }
    }

    // 35% Wing B: Synthetic dimensionless recipes with charges in 1..=4 + Dirichlet condition perturbation
    const DURS: &[u16] = &[35, 40, 50, 60, 70, 80];
    let max_durability = DURS[rng.gen_usize(DURS.len())];
    let job_level = if rng.next_f32() < 0.90 {
        100
    } else {
        rng.gen_range_i32(90, 99) as u8
    };
    let specialist = rng.next_f32() < 0.45;
    let is_expert = rng.next_f32() < 0.72;
    let charges = (1 + rng.gen_usize(4)) as u8; // 1..=4
    let base_progress = rng.gen_range_i32(220, 410) as u32;
    let base_quality = rng.gen_range_i32(250, 460) as u32;
    let max_cp = if rng.next_f32() < 0.55 {
        rng.gen_range_i32(450, 600) as u16
    } else {
        rng.gen_range_i32(600, 764) as u16
    };
    let conditions = sample_synthetic_conditions(is_expert, job_level, rng);
    // High progress/quality demands on Steady Hand recipes so spacing all charges across
    // 0-CP 100% RapidSynthesis / HastyTouch / DaringTouch bursts is genuinely decisive!
    let (p_lo, p_hi, q_lo, q_hi) = if max_durability <= 40 {
        (18.0, 38.0, 52.0, 96.0)
    } else {
        (24.0, 52.0, 68.0, 124.0)
    };
    let max_progress = (rng.gen_range_f32(p_lo, p_hi) * base_progress as f32).round() as u32;
    let max_quality = (rng.gen_range_f32(q_lo, q_hi) * base_quality as f32).round() as u32;
    let (tiers, weights) = match rng.gen_usize(3) {
        0 => sample_three_tier_goal(max_quality.max(10), rng),
        1 => sample_hard_threshold_goal(max_quality.max(10), rng),
        _ => (
            [max_quality, max_quality, max_quality],
            if rng.next_f32() < 0.70 {
                UtilityWeights::continuous_hq()
            } else {
                UtilityWeights::hq_with_full_bonus(0.25)
            },
        ),
    };
    let spec = ExpertRecipeSpec {
        name_cn: format!("合成宇宙稳手(c{charges},D{max_durability})"),
        recipe_level: if is_expert { 776 } else { 770 },
        max_progress,
        max_quality,
        max_durability,
        base_progress,
        base_quality,
        req_craftsmanship: 0,
        job_level,
        max_cp,
        is_expert,
        is_collectable: false,
        manipulation_unlocked: true,
        specialist,
        conditions,
        recipe_id: None,
        target_quality: Some(tiers[2]),
        recipe_job_level: job_level,
        stellar_steady_hand_charges: charges,
        material_miracle_charges: 0,
        match_source: RecipeMatchSource::ManualPreset,
        splendorous_good_bonus: rng.next_f32() < 0.45,
        quality_tiers: tiers,
        utility_weights: crate::features::UtilityWeights::from_array(weights.as_array()),
    };
    UniversalTask {
        spec,
        quality_tiers: tiers,
        utility_weights: weights,
        track: BenchmarkTrack::Track3bCosmicSteadyHand,
    }
}

/// Two-Wing Domain Randomization training sampler:
/// - 26% Native Cosmic Steady Hand (`charges in 1..=4`, 65% real `STELLAR_MISSIONS` + 35% Wing B synthetic)
/// - 16% Diverse Real EXD 48-Flag Experts (modestly strengthened Track 2c!)
/// - 58% Base Two-Wing Universal Distribution (zero forgetting across Tracks 1, 2a/2b/2d, 3, 4)
pub fn sample_training_task(rng: &mut FastRng) -> UniversalTask {
    let u = rng.next_f32();
    if u < 0.26 {
        return sample_steady_hand_task(rng);
    }
    if u < 0.36 {
        // Extra Track 2c real EXD 48-flag diversity boost (non-Steady-Hand and cosmic experts)
        let cat = RecipeCatalog::global();
        let specialist = rng.next_f32() < 0.45;
        let pool = if !cat.cosmic_expert.is_empty() && rng.next_f32() < 0.45 {
            &cat.cosmic_expert
        } else {
            &cat.real_experts
        };
        let entry = &pool[rng.gen_usize(pool.len())];
        let cp = if rng.next_f32() < 0.35 {
            rng.gen_range_i32(650, 695) as u16
        } else {
            rng.gen_range_i32(700, 790) as u16
        };
        let mut spec = instantiate_catalog_entry(
            entry,
            100,
            rng.gen_range_f32(0.36, 0.84),
            specialist,
            Some(cp),
            rng.next_f32() < 0.35,
            rng,
        );
        spec.splendorous_good_bonus = rng.next_f32() < 0.45;
        if entry.conditions_flag.is_none() || rng.next_f32() < 0.35 {
            let (_, flag) =
                EXPERT_RLVL_CONDITIONS_FLAGS[rng.gen_usize(EXPERT_RLVL_CONDITIONS_FLAGS.len())];
            let base_cw = ConditionWeights::from_conditions_flag(flag);
            spec.conditions = if rng.next_f32() < 0.55 {
                base_cw
            } else {
                perturb_conditions_dirichlet(&base_cw, rng.gen_range_f32(8.0, 26.0), 0.10, rng)
            };
        }
        let qt = spec.max_quality;
        let (tiers, weights) = sample_hard_threshold_goal(qt, rng);
        return UniversalTask {
            spec,
            quality_tiers: tiers,
            utility_weights: weights,
            track: BenchmarkTrack::Track2cRealExdExperts,
        };
    }
    let mut task = sample_base_training_task(rng);
    // Allow synthetic Wing B OOD/Cosmic tasks to also sample charges=4
    if task.spec.stellar_steady_hand_charges == 3 && rng.next_f32() < 0.35 {
        task.spec.stellar_steady_hand_charges = 4;
    }
    task
}

/// High-sim self-play and distillation sampler:
/// - 26% Native Cosmic Steady Hand (`charges in 1..=4`, real + synthetic)
/// - 12% Extra Diverse Real EXD 48-Flag Experts (Track 2c boost)
/// - 62% Base High-Sim Distillation Distribution (zero forgetting across all 740-ep tracks!)
pub fn sample_distill_task(rng: &mut FastRng) -> UniversalTask {
    let u = rng.next_f32();
    if u < 0.26 {
        return sample_steady_hand_task(rng);
    }
    if u < 0.34 {
        let cat = RecipeCatalog::global();
        let specialist = rng.next_f32() < 0.45;
        let pool = if !cat.cosmic_expert.is_empty() && rng.next_f32() < 0.50 {
            &cat.cosmic_expert
        } else {
            &cat.real_experts
        };
        let entry = &pool[rng.gen_usize(pool.len())];
        let cp = if rng.next_f32() < 0.35 {
            rng.gen_range_i32(655, 690) as u16
        } else {
            rng.gen_range_i32(705, 785) as u16
        };
        let mut spec = instantiate_catalog_entry(
            entry,
            100,
            rng.gen_range_f32(0.38, 0.84),
            specialist,
            Some(cp),
            rng.next_f32() < 0.30,
            rng,
        );
        spec.splendorous_good_bonus = rng.next_f32() < 0.45;
        if entry.conditions_flag.is_none() || rng.next_f32() < 0.30 {
            let (_, flag) =
                EXPERT_RLVL_CONDITIONS_FLAGS[rng.gen_usize(EXPERT_RLVL_CONDITIONS_FLAGS.len())];
            spec.conditions = ConditionWeights::from_conditions_flag(flag);
        }
        let qt = spec.max_quality;
        return UniversalTask {
            spec,
            quality_tiers: [qt, qt, qt],
            utility_weights: UtilityWeights::hard_threshold(),
            track: BenchmarkTrack::Track2cRealExdExperts,
        };
    }
    let mut task = sample_base_distill_task(rng);
    if task.spec.stellar_steady_hand_charges == 3 && rng.next_f32() < 0.35 {
        task.spec.stellar_steady_hand_charges = 4;
    }
    task
}

/// Build the disjoint 6-track validation suite (320 episodes total, strictly disjoint from
/// both the 740-ep frozen benchmark and Track 3b 100-ep benchmark):
/// - Track 1 (40 eps): 10 speedrun HQ + 6 pure comp + 24 tight 4-ball
/// - Track 2 (80 eps, 1.50x): 20 WW-Spec + 20 WW-NonSpec-764 + 20 WW-NonSpec-664 + 20 EXD 48-flag
/// - Track 2d (48 eps, 1.75x): 16 WW-Spec + 16 WW-NonSpec-764 + 16 WW-NonSpec-664
/// - Track 3 (40 eps): 20 Q_3 < Q_max + 20 Q_3 = Q_max
/// - Track 4 (32 eps): OOD
/// - Track 3b (80 eps): 40 Cosmic 3-tier SSH + 40 Cosmic Expert SSH (`charges in 1..=4`)
pub fn build_validation_suite(seed: u64) -> Vec<UniversalTask> {
    let cat = RecipeCatalog::global();
    let mut rng = FastRng::new(seed);
    let mut tasks = Vec::with_capacity(320);

    // Track 1 (40 eps)
    for _ in 0..10 {
        let entry = &cat.standard_endgame[rng.gen_usize(cat.standard_endgame.len())];
        let spec = instantiate_catalog_entry(entry, 100, 0.92, true, Some(764), false, &mut rng);
        let qm = spec.max_quality;
        tasks.push(UniversalTask {
            spec,
            quality_tiers: [qm, qm, qm],
            utility_weights: UtilityWeights::continuous_hq(),
            track: BenchmarkTrack::Track1aStandardSpeedrunHq,
        });
    }
    for i in 0..6 {
        let entry = if i < 3 {
            &cat.standard_mid[rng.gen_usize(cat.standard_mid.len())]
        } else {
            &cat.standard_endgame[rng.gen_usize(cat.standard_endgame.len())]
        };
        let spec = instantiate_catalog_entry(entry, 100, 0.85, false, Some(700), false, &mut rng);
        tasks.push(UniversalTask {
            spec,
            quality_tiers: [0, 0, 0],
            utility_weights: UtilityWeights::pure_completion(),
            track: BenchmarkTrack::Track1aPureCompletion,
        });
    }
    for i in 0..24 {
        let pool = if i % 3 == 0 {
            &cat.standard_mid
        } else {
            &cat.standard_endgame
        };
        let entry = &pool[rng.gen_usize(pool.len())];
        let lv = if entry.rlvl_job_level < 90 {
            entry.rlvl_job_level
        } else {
            100
        };
        let cp = if lv < 90 {
            rng.gen_range_i32(460, 560) as u16
        } else {
            rng.gen_range_i32(540, 650) as u16
        };
        let mut spec = instantiate_catalog_entry(
            entry,
            lv,
            rng.gen_range_f32(0.04, 0.24),
            i % 3 == 0,
            Some(cp),
            false,
            &mut rng,
        );
        spec.splendorous_good_bonus = i % 4 == 0;
        let qm = spec.max_quality;
        tasks.push(UniversalTask {
            spec,
            quality_tiers: [qm, qm, qm],
            utility_weights: UtilityWeights::continuous_hq(),
            track: BenchmarkTrack::Track1bStandardTight,
        });
    }

    // Track 2 (80 eps, 1.50x)
    let ww_s = waterway_1523_spec(true, 764, 5629);
    for _ in 0..20 {
        tasks.push(UniversalTask {
            spec: ww_s.clone(),
            quality_tiers: [31500, 31500, 31500],
            utility_weights: UtilityWeights::hard_threshold(),
            track: BenchmarkTrack::Track2aWaterway1523Spec,
        });
    }
    let ww_n764 = waterway_1523_spec(false, 764, 5629);
    for _ in 0..20 {
        tasks.push(UniversalTask {
            spec: ww_n764.clone(),
            quality_tiers: [31500, 31500, 31500],
            utility_weights: UtilityWeights::hard_threshold(),
            track: BenchmarkTrack::Track2bWaterway1523NonSpec764,
        });
    }
    let ww_n664 = waterway_1523_spec(false, 664, 5514);
    for _ in 0..20 {
        tasks.push(UniversalTask {
            spec: ww_n664.clone(),
            quality_tiers: [31500, 31500, 31500],
            utility_weights: UtilityWeights::hard_threshold(),
            track: BenchmarkTrack::Track2bWaterway1523NonSpec664,
        });
    }
    for i in 0..20 {
        let pool = if !cat.cosmic_expert.is_empty() && i % 2 == 0 {
            &cat.cosmic_expert
        } else {
            &cat.real_experts
        };
        let entry = &pool[rng.gen_usize(pool.len())];
        let spec = instantiate_catalog_entry(
            entry,
            100,
            rng.gen_range_f32(0.42, 0.82),
            i % 2 == 0,
            Some(if i % 3 == 0 {
                664
            } else {
                rng.gen_range_i32(710, 780) as u16
            }),
            false,
            &mut rng,
        );
        let qt = spec.max_quality;
        tasks.push(UniversalTask {
            spec,
            quality_tiers: [qt, qt, qt],
            utility_weights: UtilityWeights::hard_threshold(),
            track: BenchmarkTrack::Track2cRealExdExperts,
        });
    }

    // Track 2d (48 eps, 1.75x)
    let ww_s_sp = waterway_1523_spec_with_splendorous(true, 764, 5629, true);
    for _ in 0..16 {
        tasks.push(UniversalTask {
            spec: ww_s_sp.clone(),
            quality_tiers: [31500, 31500, 31500],
            utility_weights: UtilityWeights::hard_threshold(),
            track: BenchmarkTrack::Track2dWaterway1523SplendSpec,
        });
    }
    let ww_n764_sp = waterway_1523_spec_with_splendorous(false, 764, 5629, true);
    for _ in 0..16 {
        tasks.push(UniversalTask {
            spec: ww_n764_sp.clone(),
            quality_tiers: [31500, 31500, 31500],
            utility_weights: UtilityWeights::hard_threshold(),
            track: BenchmarkTrack::Track2dWaterway1523SplendNonSpec764,
        });
    }
    let ww_n664_sp = waterway_1523_spec_with_splendorous(false, 664, 5514, true);
    for _ in 0..16 {
        tasks.push(UniversalTask {
            spec: ww_n664_sp.clone(),
            quality_tiers: [31500, 31500, 31500],
            utility_weights: UtilityWeights::hard_threshold(),
            track: BenchmarkTrack::Track2dWaterway1523SplendNonSpec664,
        });
    }

    // Track 3 (40 eps)
    for i in 0..40 {
        let entry = if i % 3 == 0 && !cat.collectables.is_empty() {
            &cat.collectables[rng.gen_usize(cat.collectables.len())]
        } else if i % 3 == 1 && !cat.cosmic_standard.is_empty() {
            &cat.cosmic_standard[rng.gen_usize(cat.cosmic_standard.len())]
        } else {
            &cat.cosmic_expert[rng.gen_usize(cat.cosmic_expert.len())]
        };
        let mut spec = instantiate_catalog_entry(
            entry,
            100,
            rng.gen_range_f32(0.40, 0.85),
            i % 2 == 0,
            Some(rng.gen_range_i32(664, 780) as u16),
            false,
            &mut rng,
        );
        spec.splendorous_good_bonus = i % 3 == 0;
        let qm = spec.max_quality.max(10);
        let q3 = if i < 20 {
            ((qm as f32 * rng.gen_range_f32(0.78, 0.90)).round() as u32).clamp(3, qm - 1)
        } else {
            qm
        };
        let q1 = ((q3 as f32 * 0.45).round() as u32).clamp(1, q3 - 2);
        let q2 = ((q3 as f32 * 0.72).round() as u32).clamp(q1 + 1, q3 - 1);
        tasks.push(UniversalTask {
            spec,
            quality_tiers: [q1, q2, q3],
            utility_weights: UtilityWeights::multi_tier(0.25, 0.30, 0.45),
            track: BenchmarkTrack::Track3CollectableCosmic,
        });
    }

    // Track 4 (32 eps: OOD)
    for i in 0..32 {
        let mut t = sample_ood_benchmark_task(&mut rng);
        t.spec.splendorous_good_bonus = i % 2 == 0;
        tasks.push(t);
    }

    // Track 3b-Val (80 eps: 40 Cosmic 3-Tier SSH + 40 Cosmic Expert SSH, charges in 1..=4)
    const VAL_CHARGE_PAT: [usize; 8] = [0, 0, 1, 1, 1, 2, 2, 3];
    for i in 0..40 {
        let c_slot = VAL_CHARGE_PAT[i % VAL_CHARGE_PAT.len()];
        let entry = pick_real_ssh_entry(cat, Some(i % 2 == 1), Some(c_slot), &mut rng);
        let mut spec = instantiate_catalog_entry(
            entry,
            100,
            rng.gen_range_f32(0.18, 0.64),
            i % 2 == 0,
            Some(rng.gen_range_i32(615, 764) as u16),
            false,
            &mut rng,
        );
        spec.splendorous_good_bonus = i % 2 == 0;
        let qm = spec.max_quality.max(10);
        let q3 = if i < 20 {
            ((qm as f32 * rng.gen_range_f32(0.78, 0.92)).round() as u32).clamp(3, qm - 1)
        } else {
            qm
        };
        let q1 = ((q3 as f32 * 0.45).round() as u32).clamp(1, q3 - 2);
        let q2 = ((q3 as f32 * 0.72).round() as u32).clamp(q1 + 1, q3 - 1);
        tasks.push(UniversalTask {
            spec,
            quality_tiers: [q1, q2, q3],
            utility_weights: UtilityWeights::multi_tier(0.25, 0.30, 0.45),
            track: BenchmarkTrack::Track3bCosmicSteadyHand,
        });
    }
    for i in 0..40 {
        let c_slot = VAL_CHARGE_PAT[i % VAL_CHARGE_PAT.len()];
        let entry = pick_real_ssh_entry(cat, Some(true), Some(c_slot), &mut rng);
        let mut spec = instantiate_catalog_entry(
            entry,
            100,
            rng.gen_range_f32(0.18, 0.64),
            i % 2 == 1,
            Some(rng.gen_range_i32(610, 764) as u16),
            false,
            &mut rng,
        );
        spec.splendorous_good_bonus = i % 2 == 1;
        let qt = spec.max_quality.max(10);
        tasks.push(UniversalTask {
            spec,
            quality_tiers: [qt, qt, qt],
            utility_weights: UtilityWeights::hard_threshold(),
            track: BenchmarkTrack::Track3bCosmicSteadyHand,
        });
    }

    tasks
}

/// Apply real-machine CN 7.55 calibrated orb physics (`CalibratedOrbModel`) to a `UniversalTask`
/// without mutating the original frozen suite definitions:
/// - Standard 4-ball recipes (`source_flag == Some(15)` or non-OOD standard 4-ball):
///   `StandardMarkov` (`Good/Poor -> Normal` 100%, `Excellent -> Poor` 100%, Lv90-100 Bayesian `86.0/12.0/2.0%`).
/// - `Flag=1523` Waterway & high-difficulty recipes: Bayesian-shrunk `Flag=1523` + exact 2-turn `RobustHmm`.
/// - Other EXD flags with `bit 10 Robust` (`1363`, `1459`, `1491`): structural EXD `RobustHmm` (zero 1523 leakage).
/// - All other 39 EXD flags without `bit 10` & Track 4 OOD Dirichlet tasks: preserved untouched (zero overfitting).
pub fn calibrate_task_orb_model(task: &UniversalTask, cal: &CalibratedOrbModel) -> UniversalTask {
    if !cal.enabled {
        return task.clone();
    }
    let mut out = task.clone();
    if let Some(flag) = out.spec.conditions.source_flag {
        out.spec.conditions = ConditionWeights::calibrated_from_conditions_flag(
            flag,
            out.spec.job_level,
            out.spec.recipe_level,
            cal,
        );
    } else if out.track != BenchmarkTrack::Track4OodRandom {
        if let Some(flag) = conditions_flag_for_rlvl(out.spec.recipe_level) {
            out.spec.conditions = ConditionWeights::calibrated_from_conditions_flag(
                flag,
                out.spec.job_level,
                out.spec.recipe_level,
                cal,
            );
        } else if !out.spec.is_expert
            && out.spec.conditions.prob_of(CraftCondition::Sturdy) == 0.0
            && out.spec.conditions.prob_of(CraftCondition::Pliant) == 0.0
        {
            out.spec.conditions = ConditionWeights::calibrated_standard_for_level(
                out.spec.job_level,
                out.spec.recipe_level,
                cal,
            );
        }
    }
    out
}

/// Apply `calibrate_task_orb_model` to an entire benchmark/validation suite.
pub fn calibrate_suite_orb_model(
    tasks: &[UniversalTask],
    cal: &CalibratedOrbModel,
) -> Vec<UniversalTask> {
    tasks
        .iter()
        .map(|t| calibrate_task_orb_model(t, cal))
        .collect()
}

/// Mixed-distribution Domain Randomization helper for Direction D fine-tuning:
/// with probability `calibrated_prob`, maps `task` onto the real-machine calibrated orb dynamics
/// (with optional light Dirichlet perturbation 20% of the time for smoothness), while retaining
/// `1 - calibrated_prob` original EXD 48-table coverage to prevent catastrophic forgetting.
pub fn maybe_calibrate_training_task(
    task: UniversalTask,
    calibrated_prob: f32,
    cal: &CalibratedOrbModel,
    rng: &mut FastRng,
) -> UniversalTask {
    if !cal.enabled || calibrated_prob <= 0.0 || rng.next_f32() >= calibrated_prob {
        return task;
    }
    let mut cal_task = calibrate_task_orb_model(&task, cal);
    if !matches!(
        cal_task.spec.conditions.transition_model,
        OrbTransitionModel::LegacyIid
    ) && rng.next_f32() < 0.20
    {
        let kappa = rng.gen_range_f32(18.0, 48.0);
        cal_task.spec.conditions =
            perturb_conditions_dirichlet(&cal_task.spec.conditions, kappa, 0.08, rng);
    }
    cal_task
}
