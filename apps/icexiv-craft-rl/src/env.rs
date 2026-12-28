#![forbid(unsafe_code)]

use crate::sim::CraftCondition;
use crate::sim::CrafterProfile;
use crate::sim::{
    ConditionWeights, ExpertAction, ExpertRecipeSpec, ExpertSim, ExpertState, RecipeMatchSource,
    damaged_waterway_component_preset, handle_material_preset,
};

use crate::features::effective_target_quality;
use crate::rng::FastRng;

/// Hard cap on steps per episode (prevents infinite stalling loops).
pub const MAX_EPISODE_STEPS: usize = 85;

/// Benchmark/curriculum category for stratified reporting and domain randomization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TaskCategory {
    WaterwaySpec,
    WaterwayNonSpec,
    DiverseExpert,
    ConditionsFlagExpert,
    CosmicThreeTier,
    StandardFourBall,
}

impl TaskCategory {
    pub const fn label(self) -> &'static str {
        match self {
            Self::WaterwaySpec => "Waterway(专精)",
            Self::WaterwayNonSpec => "Waterway(非专精)",
            Self::DiverseExpert => "多样高难",
            Self::ConditionsFlagExpert => "ConditionsFlag子集",
            Self::CosmicThreeTier => "宇宙探索三档",
            Self::StandardFourBall => "常规4球",
        }
    }
}

/// Complete crafting task specification including 3-tier quality thresholds `(Q_1, Q_2, Q_3)`.
/// Single-target recipes set `quality_tiers = [Q_target; 3]`.
#[derive(Debug, Clone)]
pub struct CraftTask {
    pub spec: ExpertRecipeSpec,
    pub quality_tiers: [u32; 3],
    pub category: TaskCategory,
}

impl CraftTask {
    pub fn single_target(spec: ExpertRecipeSpec, category: TaskCategory) -> Self {
        let qt = effective_target_quality(&spec);
        Self {
            spec,
            quality_tiers: [qt, qt, qt],
            category,
        }
    }

    pub fn cosmic_three_tier(mut spec: ExpertRecipeSpec, quality_tiers: [u32; 3]) -> Self {
        spec.target_quality = Some(quality_tiers[2]);
        Self {
            spec,
            quality_tiers,
            category: TaskCategory::CosmicThreeTier,
        }
    }

    #[inline]
    pub fn is_multi_tier(&self) -> bool {
        self.quality_tiers[0] < self.quality_tiers[2]
    }
}

/// Default crafter stats for 「损毁的水道部件」 benchmarks (5634 / 5629 / 764, Lv.100).
pub fn waterway_profile(specialist: bool) -> CrafterProfile {
    CrafterProfile {
        level: 100,
        craftsmanship: 5634,
        control: 5629,
        cp: 764,
        manipulation: true,
        heart_and_soul: specialist,
        quick_innovation: specialist,
        food: None,
        potion: None,
        splendorous_good_bonus: false,
    }
}

/// Canonical 「损毁的水道部件」 specification (specialist or non-specialist, legacy i.i.d. orbs).
pub fn waterway_spec(specialist: bool) -> ExpertRecipeSpec {
    let mut spec = damaged_waterway_component_preset(&waterway_profile(specialist));
    spec.conditions = ConditionWeights::from_conditions_flag(crate::sim::WATERWAY_CONDITIONS_FLAG);
    spec
}

/// Terminal reward aligned with crafting objectives:
/// - Broken (`dur == 0 && prog < max_prog`) or truncated: `0.0`
/// - Completed (`prog >= max_prog`):
///   `0.02 + 0.68 * (q / q_target)^3 + 0.30 * I[q >= q_target]` (capped at `1.0`).
#[inline]
pub fn terminal_reward(state: &ExpertState, spec: &ExpertRecipeSpec) -> f32 {
    if !state.is_completed(spec) {
        return 0.0;
    }
    let q_target = effective_target_quality(spec);
    if q_target == 0 {
        return 1.0;
    }
    let q_ratio = (state.quality as f32 / q_target as f32).clamp(0.0, 1.0);
    let hit_bonus = if state.quality >= q_target { 0.30 } else { 0.0 };
    (0.02 + 0.68 * q_ratio * q_ratio * q_ratio + hit_bonus).min(1.0)
}

/// Whether `state` completed the craft AND reached the target quality threshold.
#[inline]
pub fn reached_target_quality(state: &ExpertState, spec: &ExpertRecipeSpec) -> bool {
    state.is_completed(spec) && state.quality >= effective_target_quality(spec)
}

/// Terminal reward for single-target or 3-tier cosmic exploration tasks.
/// - Single-target (`tiers[0] == tiers[2]`): exact `terminal_reward(state, spec)`.
/// - 3-tier (`tiers[0] < tiers[2]`):
///   `0.0` if broken; otherwise `0.02 + 0.53 * (q / Q_3)^2 + 0.10*I[q>=Q_1] + 0.15*I[q>=Q_2] + 0.20*I[q>=Q_3]`.
#[inline]
pub fn terminal_reward_with_tiers(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    tiers: [u32; 3],
) -> f32 {
    if tiers[0] >= tiers[2] {
        return terminal_reward(state, spec);
    }
    if !state.is_completed(spec) {
        return 0.0;
    }
    let q_gold = tiers[2].max(1);
    let q_ratio = (state.quality as f32 / q_gold as f32).clamp(0.0, 1.0);
    let b1 = if state.quality >= tiers[0] { 0.10 } else { 0.0 };
    let b2 = if state.quality >= tiers[1] { 0.15 } else { 0.0 };
    let b3 = if state.quality >= tiers[2] { 0.20 } else { 0.0 };
    (0.02 + 0.53 * q_ratio * q_ratio + b1 + b2 + b3).min(1.0)
}

/// Count how many of the 3 quality tiers `(Q_1, Q_2, Q_3)` were reached upon completion (`0..=3`).
#[inline]
pub fn tiers_reached(state: &ExpertState, spec: &ExpertRecipeSpec, tiers: [u32; 3]) -> u8 {
    if !state.is_completed(spec) {
        return 0;
    }
    let mut hits = 0u8;
    for &t in &tiers {
        if state.quality >= t {
            hits += 1;
        }
    }
    hits
}

/// Stochastic single-step transition using `ExpertSim`.
#[inline]
pub fn sample_next_state(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    action: ExpertAction,
    rng: &mut FastRng,
) -> Option<ExpertState> {
    let succ_rate = ExpertSim::success_rate(state, action);
    let succeeded = succ_rate >= 100 || (rng.next_f32() * 100.0) < f32::from(succ_rate);
    let next_cond = spec
        .conditions
        .sample_next_for_action(state, action, rng.next_f32());
    ExpertSim::apply_step(state, spec, action, succeeded, next_cond).map(|o| o.next_state)
}

/// Sample perturbed expert condition weights around 7.x default.
fn sample_waterway_conditions(rng: &mut FastRng) -> ConditionWeights {
    if rng.next_f32() < 0.70 {
        return ConditionWeights::expert_7x_default();
    }
    let mut cw = ConditionWeights::expert_7x_default();
    for (_, w) in &mut cw.entries {
        let factor = rng.gen_range_f32(0.70, 1.35);
        *w *= factor;
    }
    cw.normalize();
    cw
}

/// Sample a randomized expert recipe condition weight table.
fn sample_random_expert_conditions(rng: &mut FastRng) -> ConditionWeights {
    const EXPERT_POOL: [CraftCondition; 7] = [
        CraftCondition::Good,
        CraftCondition::Centered,
        CraftCondition::Sturdy,
        CraftCondition::Pliant,
        CraftCondition::Malleable,
        CraftCondition::Primed,
        CraftCondition::GoodOmen,
    ];
    let mut indices = [0usize, 1, 2, 3, 4, 5, 6];
    rng.shuffle(&mut indices);
    let count = 4 + rng.gen_usize(4); // 4..=7 active special conditions

    let mut entries = Vec::with_capacity(count + 1);
    entries.push((CraftCondition::Normal, rng.gen_range_f32(0.14, 0.34)));
    for &idx in &indices[..count] {
        entries.push((EXPERT_POOL[idx], rng.gen_range_f32(0.07, 0.20)));
    }
    ConditionWeights::from_entries(entries)
}

/// Sample a 「损毁的水道部件」 domain-randomized variant (50% of training distribution).
pub fn sample_waterway_variant(rng: &mut FastRng) -> ExpertRecipeSpec {
    let specialist = rng.next_f32() < 0.50;
    let mut profile = waterway_profile(specialist);
    // Keep exact benchmark stats 30% of the time, perturb stats 70% of the time.
    if rng.next_f32() >= 0.30 {
        profile.craftsmanship = (5634 + rng.gen_range_i32(-180, 180)).clamp(5300, 6100) as u16;
        profile.control = (5629 + rng.gen_range_i32(-180, 180)).clamp(5200, 6100) as u16;
        profile.cp = (764 + rng.gen_range_i32(-45, 55)).clamp(680, 860) as u16;
    }
    let mut spec = damaged_waterway_component_preset(&profile);
    spec.conditions = sample_waterway_conditions(rng);
    spec
}

/// Sample a random expert recipe (35% of training distribution):
/// `D_max in {40, 60, 70, 80}`, `tilde_p0 in [20, 45]`, `tilde_q0 in [60, 110]`.
pub fn sample_random_expert_spec(rng: &mut FastRng) -> ExpertRecipeSpec {
    const DURS: [u16; 4] = [40, 60, 70, 80];
    let max_durability = DURS[rng.gen_usize(DURS.len())];
    let specialist = rng.next_f32() < 0.50;
    let base_progress = rng.gen_range_i32(250, 380) as u32;
    let base_quality = rng.gen_range_i32(290, 460) as u32;

    let tilde_p0 = rng.gen_range_f32(20.0, 45.0);
    let tilde_q0 = rng.gen_range_f32(60.0, 110.0);
    let max_progress = ((tilde_p0 * base_progress as f32).round() as u32).max(base_progress * 10);
    let max_quality = ((tilde_q0 * base_quality as f32).round() as u32).max(base_quality * 20);
    let max_cp = rng.gen_range_i32(640, 820) as u16;

    ExpertRecipeSpec {
        name_cn: format!("随机高难(D{max_durability})"),
        recipe_level: 776,
        max_progress,
        max_quality,
        max_durability,
        base_progress,
        base_quality,
        req_craftsmanship: 5000,
        job_level: 100,
        max_cp,
        is_expert: true,
        is_collectable: false,
        manipulation_unlocked: true,
        specialist,
        conditions: sample_random_expert_conditions(rng),
        recipe_id: None,
        target_quality: None,
        recipe_job_level: 100,
        stellar_steady_hand_charges: 0,
        material_miracle_charges: 0,
        match_source: RecipeMatchSource::ManualPreset,
        splendorous_good_bonus: false,
        quality_tiers: [max_quality, max_quality, max_quality],
        utility_weights: crate::features::UtilityWeights::hard_threshold(),
    }
}

/// Sample a standard 4-condition recipe (`{Normal, Good, Excellent, Poor}`, 15% of training).
pub fn sample_standard_spec(rng: &mut FastRng) -> ExpertRecipeSpec {
    let specialist = rng.next_f32() < 0.50;
    if rng.next_f32() < 0.30 {
        let mut profile = waterway_profile(specialist);
        profile.craftsmanship = (5634 + rng.gen_range_i32(-200, 200)).clamp(5100, 6100) as u16;
        profile.control = (5629 + rng.gen_range_i32(-200, 200)).clamp(5000, 6100) as u16;
        profile.cp = (764 + rng.gen_range_i32(-80, 40)).clamp(600, 820) as u16;
        let mut spec = handle_material_preset(&profile);
        spec.conditions = ConditionWeights::standard_recipe();
        return spec;
    }

    const DURS: [u16; 4] = [35, 40, 70, 80];
    let max_durability = DURS[rng.gen_usize(DURS.len())];
    let base_progress = rng.gen_range_i32(250, 420) as u32;
    let base_quality = rng.gen_range_i32(290, 480) as u32;
    let (p_lo, p_hi, q_lo, q_hi) = if max_durability <= 40 {
        (12.0, 24.0, 35.0, 60.0)
    } else {
        (18.0, 34.0, 50.0, 88.0)
    };
    let max_progress = (rng.gen_range_f32(p_lo, p_hi) * base_progress as f32).round() as u32;
    let max_quality = (rng.gen_range_f32(q_lo, q_hi) * base_quality as f32).round() as u32;
    let max_cp = rng.gen_range_i32(600, 800) as u16;

    ExpertRecipeSpec {
        name_cn: format!("随机常规(D{max_durability})"),
        recipe_level: 770,
        max_progress,
        max_quality,
        max_durability,
        base_progress,
        base_quality,
        req_craftsmanship: 5000,
        job_level: 100,
        max_cp,
        is_expert: false,
        is_collectable: false,
        manipulation_unlocked: true,
        specialist,
        conditions: ConditionWeights::standard_recipe(),
        recipe_id: None,
        target_quality: None,
        recipe_job_level: 100,
        stellar_steady_hand_charges: 0,
        material_miracle_charges: 0,
        match_source: RecipeMatchSource::ManualPreset,
        splendorous_good_bonus: false,
        quality_tiers: [max_quality, max_quality, max_quality],
        utility_weights: crate::features::UtilityWeights::hq_with_full_bonus(0.25),
    }
}

/// Sample a training recipe according to the Domain Randomization mix:
/// - 50% 「损毁的水道部件」 variants
/// - 35% Random expert recipes
/// - 15% Standard 4-condition recipes
pub fn sample_training_spec(rng: &mut FastRng) -> ExpertRecipeSpec {
    let u = rng.next_f32();
    if u < 0.50 {
        sample_waterway_variant(rng)
    } else if u < 0.85 {
        sample_random_expert_spec(rng)
    } else {
        sample_standard_spec(rng)
    }
}

/// Curated FFXIV `ConditionsFlag` bitmasks covering real 6.x/7.x expert & cosmic condition subsets.
pub const CURATED_CONDITIONS_FLAGS: &[(&str, u16)] = &[
    // Classic 5-ball: Normal, Good, Centered, Sturdy, Pliant
    ("5球经典", (1 << 1) | (1 << 4) | (1 << 5) | (1 << 6)),
    // No-Pliant 6-ball: CP-tight (tests non-Pliant recovery without Observe deadlock)
    (
        "无高效6球",
        (1 << 1) | (1 << 4) | (1 << 5) | (1 << 7) | (1 << 8) | (1 << 9),
    ),
    // No-Sturdy 6-ball: Durability-tight
    (
        "无结实6球",
        (1 << 1) | (1 << 4) | (1 << 6) | (1 << 7) | (1 << 8) | (1 << 9),
    ),
    // No-Centered 6-ball: Low-RNG / deterministic favored
    (
        "无安定6球",
        (1 << 1) | (1 << 5) | (1 << 6) | (1 << 7) | (1 << 8) | (1 << 9),
    ),
    // No-Pliant & No-GoodOmen 5-ball
    (
        "无高效无良兆",
        (1 << 1) | (1 << 4) | (1 << 5) | (1 << 7) | (1 << 8),
    ),
    // Buff & CP focused 5-ball (no Centered, no Sturdy)
    (
        "高效长持续",
        (1 << 1) | (1 << 6) | (1 << 7) | (1 << 8) | (1 << 9),
    ),
    // Durability & RNG focused 5-ball (no Pliant, no Malleable)
    (
        "结实安定良兆",
        (1 << 1) | (1 << 4) | (1 << 5) | (1 << 8) | (1 << 9),
    ),
    // Full 7.x 8-ball expert
    (
        "满8球高难",
        (1 << 1) | (1 << 4) | (1 << 5) | (1 << 6) | (1 << 7) | (1 << 8) | (1 << 9),
    ),
];

/// Sample an expert recipe parameterized by one of the curated `ConditionsFlag` subsets.
pub fn sample_conditions_flag_expert_task(rng: &mut FastRng) -> CraftTask {
    const DURS: [u16; 4] = [40, 60, 70, 80];
    let max_durability = DURS[rng.gen_usize(DURS.len())];
    let specialist = rng.next_f32() < 0.50;
    let (flag_name, flag_bits) =
        CURATED_CONDITIONS_FLAGS[rng.gen_usize(CURATED_CONDITIONS_FLAGS.len())];
    let base_progress = rng.gen_range_i32(250, 380) as u32;
    let base_quality = rng.gen_range_i32(290, 460) as u32;

    // Slightly tighter feasible difficulty on D40 or no-Pliant recipes so tasks stay realistic
    let has_pliant = (flag_bits & (1 << 6)) != 0;
    let (q_lo, q_hi) = match (max_durability <= 40, has_pliant) {
        (true, false) => (48.0, 78.0),
        (true, true) => (54.0, 90.0),
        (false, false) => (55.0, 92.0),
        (false, true) => (60.0, 106.0),
    };
    let tilde_p0 = rng.gen_range_f32(19.0, 42.0);
    let tilde_q0 = rng.gen_range_f32(q_lo, q_hi);
    let max_progress = ((tilde_p0 * base_progress as f32).round() as u32).max(base_progress * 10);
    let max_quality = ((tilde_q0 * base_quality as f32).round() as u32).max(base_quality * 20);
    let max_cp = rng.gen_range_i32(660, 820) as u16;

    let spec = ExpertRecipeSpec {
        name_cn: format!("条件集高难({flag_name},D{max_durability})"),
        recipe_level: 776,
        max_progress,
        max_quality,
        max_durability,
        base_progress,
        base_quality,
        req_craftsmanship: 5000,
        job_level: 100,
        max_cp,
        is_expert: true,
        is_collectable: false,
        manipulation_unlocked: true,
        specialist,
        conditions: ConditionWeights::from_conditions_flag(flag_bits),
        recipe_id: None,
        target_quality: None,
        recipe_job_level: 100,
        stellar_steady_hand_charges: 0,
        material_miracle_charges: 0,
        match_source: RecipeMatchSource::ManualPreset,
        splendorous_good_bonus: false,
        quality_tiers: [max_quality, max_quality, max_quality],
        utility_weights: crate::features::UtilityWeights::hard_threshold(),
    };
    CraftTask::single_target(spec, TaskCategory::ConditionsFlagExpert)
}

/// Sample a cosmic exploration 3-tier quality threshold recipe (`[Q_1, Q_2, Q_3]` bronze/silver/gold).
pub fn sample_cosmic_three_tier_task(rng: &mut FastRng) -> CraftTask {
    const DURS: [u16; 4] = [40, 60, 70, 80];
    let max_durability = DURS[rng.gen_usize(DURS.len())];
    let specialist = rng.next_f32() < 0.50;
    let base_progress = rng.gen_range_i32(255, 385) as u32;
    let base_quality = rng.gen_range_i32(295, 465) as u32;

    let tilde_p0 = rng.gen_range_f32(18.0, 40.0);
    let tilde_q_gold = if max_durability <= 40 {
        rng.gen_range_f32(50.0, 88.0)
    } else {
        rng.gen_range_f32(60.0, 105.0)
    };
    let max_progress = ((tilde_p0 * base_progress as f32).round() as u32).max(base_progress * 10);
    let max_quality = ((tilde_q_gold * base_quality as f32).round() as u32).max(base_quality * 20);
    let max_cp = rng.gen_range_i32(660, 820) as u16;

    let q1 = ((max_quality as f32 * rng.gen_range_f32(0.45, 0.55)).round() as u32).max(1);
    let q2 = ((max_quality as f32 * rng.gen_range_f32(0.70, 0.80)).round() as u32).max(q1 + 1);
    let q3 = max_quality;

    let conditions = if rng.next_f32() < 0.45 {
        ConditionWeights::expert_7x_default()
    } else {
        let (_, flag_bits) =
            CURATED_CONDITIONS_FLAGS[rng.gen_usize(CURATED_CONDITIONS_FLAGS.len())];
        ConditionWeights::from_conditions_flag(flag_bits)
    };

    let spec = ExpertRecipeSpec {
        name_cn: format!("宇宙三档高难(D{max_durability})"),
        recipe_level: 776,
        max_progress,
        max_quality,
        max_durability,
        base_progress,
        base_quality,
        req_craftsmanship: 5000,
        job_level: 100,
        max_cp,
        is_expert: true,
        is_collectable: false,
        manipulation_unlocked: true,
        specialist,
        conditions,
        recipe_id: None,
        target_quality: Some(q3),
        recipe_job_level: 100,
        stellar_steady_hand_charges: 0,
        material_miracle_charges: 0,
        match_source: RecipeMatchSource::ManualPreset,
        splendorous_good_bonus: false,
        quality_tiers: [q1, q2, q3],
        utility_weights: crate::features::UtilityWeights::multi_tier(0.25, 0.30, 0.45),
    };
    CraftTask::cosmic_three_tier(spec, [q1, q2, q3])
}

/// Sample a curriculum training task across all recipe families:
/// - 38% 「损毁的水道部件」 variants (spec & non-spec, including tough stats)
/// - 18% Diverse random expert recipes
/// - 18% Curated `ConditionsFlag` subset expert recipes (including no-Pliant / no-Sturdy / no-Centered)
/// - 14% Cosmic exploration 3-tier quality threshold recipes `[Q_1, Q_2, Q_3]`
/// - 12% Standard 4-condition recipes
pub fn sample_training_task(rng: &mut FastRng) -> CraftTask {
    let u = rng.next_f32();
    if u < 0.38 {
        let spec = sample_waterway_variant(rng);
        let cat = if spec.specialist {
            TaskCategory::WaterwaySpec
        } else {
            TaskCategory::WaterwayNonSpec
        };
        CraftTask::single_target(spec, cat)
    } else if u < 0.56 {
        CraftTask::single_target(sample_random_expert_spec(rng), TaskCategory::DiverseExpert)
    } else if u < 0.74 {
        sample_conditions_flag_expert_task(rng)
    } else if u < 0.88 {
        sample_cosmic_three_tier_task(rng)
    } else {
        CraftTask::single_target(sample_standard_spec(rng), TaskCategory::StandardFourBall)
    }
}

/// Build the frozen deterministic 80-episode cross-recipe generalization benchmark suite:
/// - 20 Diverse Random Expert recipes
/// - 20 Curated `ConditionsFlag` subset Expert recipes
/// - 20 Cosmic Exploration 3-Tier Quality Threshold recipes
/// - 20 Standard 4-Condition recipes
pub fn build_frozen_generalization_suite_80(seed: u64) -> Vec<CraftTask> {
    let mut rng = FastRng::new(seed);
    let mut tasks = Vec::with_capacity(80);
    for _ in 0..20 {
        tasks.push(CraftTask::single_target(
            sample_random_expert_spec(&mut rng),
            TaskCategory::DiverseExpert,
        ));
    }
    for _ in 0..20 {
        tasks.push(sample_conditions_flag_expert_task(&mut rng));
    }
    for _ in 0..20 {
        tasks.push(sample_cosmic_three_tier_task(&mut rng));
    }
    for _ in 0..20 {
        tasks.push(CraftTask::single_target(
            sample_standard_spec(&mut rng),
            TaskCategory::StandardFourBall,
        ));
    }
    tasks
}

/// Build a fixed deterministic generalization benchmark suite (20 expert + 10 standard = 30).
pub fn build_generalization_suite(
    seed: u64,
    num_expert: usize,
    num_standard: usize,
) -> Vec<ExpertRecipeSpec> {
    let mut rng = FastRng::new(seed);
    let mut specs = Vec::with_capacity(num_expert + num_standard);
    for _ in 0..num_expert {
        specs.push(sample_random_expert_spec(&mut rng));
    }
    for _ in 0..num_standard {
        specs.push(sample_standard_spec(&mut rng));
    }
    specs
}

#[cfg(test)]
mod tests {
    use super::*;
    use craft_sim::MATERIAL_MIRACLE_DIST;

    #[test]
    fn sample_next_state_uses_material_miracle_6orb_distribution() {
        let mut spec = waterway_spec(false);
        // Deterministic Normal base table proves MaterialMiracle overrides the base condition model
        spec.conditions = ConditionWeights::from_entries(vec![(CraftCondition::Normal, 1.0)]);
        spec.material_miracle_charges = 2;
        let init = ExpertState::initial(&spec);

        let mut rng = FastRng::new(0x5A11_2026);
        let allowed = |c: CraftCondition| MATERIAL_MIRACLE_DIST.iter().any(|&(mc, _)| mc == c);

        let mut seen_distinct = std::collections::HashSet::new();
        for _ in 0..120 {
            let after_mm = sample_next_state(&init, &spec, ExpertAction::MaterialMiracle, &mut rng)
                .expect("MaterialMiracle legal");
            assert_eq!(after_mm.material_miracle_left, 45);
            assert_eq!(after_mm.material_miracle_charges, 1);
            assert_eq!(after_mm.sturdy_streak, 0);
            assert!(
                allowed(after_mm.condition),
                "MaterialMiracle cast must roll 6-orb dist, got {:?}",
                after_mm.condition
            );
            seen_distinct.insert(after_mm.condition);

            // Subsequent step while MaterialMiracle is active must also roll 6-orb dist and tick timer
            let after_obs = sample_next_state(&after_mm, &spec, ExpertAction::Observe, &mut rng)
                .expect("Observe legal");
            assert_eq!(after_obs.material_miracle_left, 43);
            assert!(
                allowed(after_obs.condition),
                "Active MaterialMiracle step must roll 6-orb dist, got {:?}",
                after_obs.condition
            );
        }
        assert!(
            seen_distinct.len() >= 5,
            "expected diverse MaterialMiracle orbs, got {seen_distinct:?}"
        );
    }
}
