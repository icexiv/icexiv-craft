#![forbid(unsafe_code)]

//! Legacy `EXPV v1..v5` physics-invariant feature encoding (retained inside `icexiv-craft-rl`
//! for compatibility with legacy trainer/actor code) and re-exports of canonical utility
//! weights and step-cost conditioning from [`craft_sim`] and [`craft_rl`].

use craft_sim::{ExpertCombo, ExpertRecipeSpec, ExpertState};

pub use craft_rl::neural::{
    CONDITION_ORDER, DEFAULT_STEP_COST_U, EXPECTED_STEPS_SCALE, LAMBDA_RATIO,
    RL_NUM_ACTIONS as NUM_ACTIONS, RL_NUM_CONDITIONS as NUM_CONDITIONS,
    STEP_COST_LAMBDA_MAX as LAMBDA_MAX, STEP_COST_LAMBDA_MIN as LAMBDA_MIN, action_canonical_name,
    action_index, condition_index, encode_condition_probs, lambda_to_speed_pref as u_from_lambda,
    legal_action_mask, mask_from_slice, speed_pref_to_lambda as lambda_from_u,
};
pub use craft_rl::solver::{AUTO_SPEED_PREF_CEIL, AUTO_SPEED_PREF_FLOOR, compute_auto_speed_pref};
pub use craft_sim::{
    UtilityWeights, effective_target_quality, ff14_hq_prob, unified_quality_utility,
    unified_terminal_reward,
};

pub const FEATURE_DIM_V1: usize = 56;
pub const FEATURE_DIM_V2: usize = 60;
pub const FEATURE_DIM_V3: usize = 62;
pub const FEATURE_DIM_V4: usize = 63;
pub const FEATURE_DIM_V5: usize = 64;
pub const FEATURE_DIM: usize = FEATURE_DIM_V5;

pub const NUM_ACTIONS_LEGACY: usize = 34;
pub const NUM_ACTIONS_V4: usize = 35;
pub const NUM_ACTIONS_V5: usize = 35;

pub fn encode_features_v2(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    quality_tiers: [u32; 3],
    weights: UtilityWeights,
) -> [f32; FEATURE_DIM_V2] {
    const INV_80: f32 = 1.0 / 80.0;
    const INV_800: f32 = 1.0 / 800.0;
    const INV_10: f32 = 0.1;
    const INV_8: f32 = 0.125;
    const INV_5: f32 = 0.2;
    const INV_4: f32 = 0.25;
    const INV_3: f32 = 1.0 / 3.0;

    let mut f = [0.0f32; FEATURE_DIM_V2];

    let bp = spec.base_progress.max(1) as f32;
    let bq = spec.base_quality.max(1) as f32;
    let inv_bp_20 = 1.0 / (bp * 20.0);
    let inv_bq_40 = 1.0 / (bq * 40.0);

    let rem_p = spec.max_progress.saturating_sub(state.progress) as f32;
    f[0] = rem_p * inv_bp_20;

    for (k, &tier_q) in quality_tiers.iter().enumerate() {
        let rem_q = tier_q.saturating_sub(state.quality) as f32;
        f[1 + k] = rem_q * inv_bq_40;
    }

    let tier_max = quality_tiers[0].max(quality_tiers[1]).max(quality_tiers[2]);
    let q_ref = if weights.w_hq > 1e-6 {
        spec.max_quality.max(tier_max)
    } else {
        tier_max
    };
    f[4] = (q_ref as f32) * inv_bq_40;

    let eff_max_dur = spec.max_durability.max(state.durability);
    let eff_max_cp = spec.max_cp.max(state.cp);
    f[5] = f32::from(state.durability) * INV_80;
    f[6] = f32::from(eff_max_dur.saturating_sub(state.durability)) * INV_80;
    f[7] = f32::from(state.cp) * INV_800;
    f[8] = f32::from(eff_max_cp.saturating_sub(state.cp)) * INV_800;
    f[9] = f32::from(state.buffs.inner_quiet) * INV_10;

    let b = &state.buffs;
    if b.muscle_memory > 0 {
        f[10] = 1.0;
        f[11] = f32::from(b.muscle_memory) * INV_5;
    }
    if b.veneration > 0 {
        f[12] = 1.0;
        f[13] = f32::from(b.veneration) * INV_4;
    }
    if b.innovation > 0 {
        f[14] = 1.0;
        f[15] = f32::from(b.innovation) * INV_4;
    }
    if b.great_strides > 0 {
        f[16] = 1.0;
        f[17] = f32::from(b.great_strides) * INV_3;
    }
    if b.waste_not > 0 {
        f[18] = 1.0;
        f[19] = f32::from(b.waste_not) * INV_8;
    }
    if b.manipulation > 0 {
        f[20] = 1.0;
        f[21] = f32::from(b.manipulation) * INV_8;
    }

    if state.step == 1 {
        f[24] = 1.0;
    }
    match b.combo {
        ExpertCombo::BasicTouch => f[25] = 1.0,
        ExpertCombo::StandardTouch => f[26] = 1.0,
        ExpertCombo::None => {}
    }
    if b.expedience {
        f[28] = 1.0;
    }
    if b.trained_perfection_active {
        f[29] = 1.0;
    }
    if !b.trained_perfection_available {
        f[30] = 1.0;
    }
    if b.heart_and_soul_active {
        f[31] = 1.0;
    }
    if !b.heart_and_soul_available {
        f[32] = 1.0;
    }
    if !b.quick_innovation_available {
        f[33] = 1.0;
    }
    if b.careful_observation_charges > 0 {
        f[34] = f32::from(b.careful_observation_charges) * INV_3;
    }

    f[35 + condition_index(state.condition)] = 1.0;

    f[45] = if spec.specialist { 1.0 } else { 0.0 };
    let cond_probs = encode_condition_probs(spec);
    f[46..56].copy_from_slice(&cond_probs);

    f[56] = weights.w_hq;
    f[57] = weights.w_tiers[0];
    f[58] = weights.w_tiers[1];
    f[59] = weights.w_tiers[2];

    f
}

pub fn encode_features_v3_with_charges(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    quality_tiers: [u32; 3],
    weights: UtilityWeights,
    stellar_steady_hand_charges: u8,
) -> [f32; FEATURE_DIM_V3] {
    const INV_3: f32 = 1.0 / 3.0;
    let base = encode_features_v2(state, spec, quality_tiers, weights);
    let mut f = [0.0f32; FEATURE_DIM_V3];
    f[..FEATURE_DIM_V2].copy_from_slice(&base);
    f[60] = if spec.splendorous_good_bonus {
        1.0
    } else {
        0.0
    };
    f[61] = (f32::from(stellar_steady_hand_charges) * INV_3).clamp(0.0, 1.0);
    f
}

pub fn encode_features_v3(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    quality_tiers: [u32; 3],
    weights: UtilityWeights,
) -> [f32; FEATURE_DIM_V3] {
    let charges = if state.steady_hand_charges > 0 {
        state.steady_hand_charges
    } else if state.step <= 1 {
        spec.stellar_steady_hand_charges
    } else {
        0
    };
    encode_features_v3_with_charges(state, spec, quality_tiers, weights, charges)
}

pub fn encode_features_v4(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    quality_tiers: [u32; 3],
    weights: UtilityWeights,
) -> [f32; FEATURE_DIM_V4] {
    const INV_3: f32 = 1.0 / 3.0;
    let base = encode_features_v2(state, spec, quality_tiers, weights);
    let mut f = [0.0f32; FEATURE_DIM_V4];
    f[..FEATURE_DIM_V2].copy_from_slice(&base);
    f[60] = if spec.splendorous_good_bonus {
        1.0
    } else {
        0.0
    };
    if state.steady_hand_charges > 0 {
        f[61] = (f32::from(state.steady_hand_charges) * INV_3).clamp(0.0, 1.0);
    }
    if state.steady_hand_left > 0 {
        f[62] = (f32::from(state.steady_hand_left) * INV_3).clamp(0.0, 1.0);
    }
    f
}

pub fn encode_features_v5(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    quality_tiers: [u32; 3],
    weights: UtilityWeights,
    speed_pref_u: f32,
) -> [f32; FEATURE_DIM_V5] {
    let base = encode_features_v4(state, spec, quality_tiers, weights);
    let mut f = [0.0f32; FEATURE_DIM_V5];
    f[..FEATURE_DIM_V4].copy_from_slice(&base);
    f[63] = if speed_pref_u.is_finite() {
        speed_pref_u.clamp(0.0, 1.0)
    } else {
        0.0
    };
    f
}

pub fn encode_features_v1(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    quality_tiers: [u32; 3],
) -> [f32; FEATURE_DIM_V1] {
    let full = encode_features_v2(state, spec, quality_tiers, UtilityWeights::hard_threshold());
    let mut out = [0.0f32; FEATURE_DIM_V1];
    out.copy_from_slice(&full[..FEATURE_DIM_V1]);
    out
}

/// Encode `(state, spec)` into the 64-dim `EXPV v5` feature vector using inferred default
/// utility weights, `effective_target_quality(spec)` single-target tiers, and balanced
/// default `step_cost_u = 0.5`.
pub fn encode_features(state: &ExpertState, spec: &ExpertRecipeSpec) -> [f32; FEATURE_DIM] {
    let weights = UtilityWeights::default_for_spec(spec);
    let tiers = if spec.max_quality == 0 {
        [0, 0, 0]
    } else {
        let qt = effective_target_quality(spec);
        [qt, qt, qt]
    };
    encode_features_v5(state, spec, tiers, weights, DEFAULT_STEP_COST_U)
}

/// Encode `(state, spec)` with explicit 3-tier quality thresholds `(Q_1, Q_2, Q_3)` into 64 dims
/// (infers multi-tier weights when `tiers[0] < tiers[2]`, otherwise default, with `u = 0.5`).
pub fn encode_features_with_tiers(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    quality_tiers: [u32; 3],
) -> [f32; FEATURE_DIM] {
    let weights = if quality_tiers[2] == 0 {
        UtilityWeights::pure_completion()
    } else if quality_tiers[0] < quality_tiers[2] {
        UtilityWeights::multi_tier(0.25, 0.30, 0.45)
    } else {
        UtilityWeights::default_for_spec(spec)
    };
    encode_features_v5(state, spec, quality_tiers, weights, DEFAULT_STEP_COST_U)
}

#[derive(Debug, Clone, Copy)]
pub struct StaticFeatureContextV5 {
    template: [f32; FEATURE_DIM_V5],
    inv_bp_20: f32,
    inv_bq_40: f32,
    max_progress: u32,
    quality_tiers: [u32; 3],
    max_durability: u16,
    max_cp: u16,
}

impl StaticFeatureContextV5 {
    #[inline]
    pub fn new(
        spec: &ExpertRecipeSpec,
        quality_tiers: [u32; 3],
        weights: UtilityWeights,
        speed_pref_u: f32,
    ) -> Self {
        let mut template = [0.0f32; FEATURE_DIM_V5];
        let bp = spec.base_progress.max(1) as f32;
        let bq = spec.base_quality.max(1) as f32;
        let inv_bp_20 = 1.0 / (bp * 20.0);
        let inv_bq_40 = 1.0 / (bq * 40.0);

        let tier_max = quality_tiers[0].max(quality_tiers[1]).max(quality_tiers[2]);
        let q_ref = if weights.w_hq > 1e-6 {
            spec.max_quality.max(tier_max)
        } else {
            tier_max
        };
        template[4] = (q_ref as f32) * inv_bq_40;
        template[45] = if spec.specialist { 1.0 } else { 0.0 };
        let cond_probs = encode_condition_probs(spec);
        template[46..56].copy_from_slice(&cond_probs);
        template[56] = weights.w_hq;
        template[57] = weights.w_tiers[0];
        template[58] = weights.w_tiers[1];
        template[59] = weights.w_tiers[2];
        template[60] = if spec.splendorous_good_bonus {
            1.0
        } else {
            0.0
        };
        template[63] = if speed_pref_u.is_finite() {
            speed_pref_u.clamp(0.0, 1.0)
        } else {
            0.0
        };

        Self {
            template,
            inv_bp_20,
            inv_bq_40,
            max_progress: spec.max_progress,
            quality_tiers,
            max_durability: spec.max_durability,
            max_cp: spec.max_cp,
        }
    }

    #[inline]
    pub fn encode(&self, state: &ExpertState) -> [f32; FEATURE_DIM_V5] {
        const INV_80: f32 = 1.0 / 80.0;
        const INV_800: f32 = 1.0 / 800.0;
        const INV_10: f32 = 0.1;
        const INV_8: f32 = 0.125;
        const INV_5: f32 = 0.2;
        const INV_4: f32 = 0.25;
        const INV_3: f32 = 1.0 / 3.0;

        let mut f = self.template;
        let rem_p = self.max_progress.saturating_sub(state.progress) as f32;
        f[0] = rem_p * self.inv_bp_20;
        f[1] = (self.quality_tiers[0].saturating_sub(state.quality) as f32) * self.inv_bq_40;
        f[2] = (self.quality_tiers[1].saturating_sub(state.quality) as f32) * self.inv_bq_40;
        f[3] = (self.quality_tiers[2].saturating_sub(state.quality) as f32) * self.inv_bq_40;

        let eff_max_dur = self.max_durability.max(state.durability);
        let eff_max_cp = self.max_cp.max(state.cp);
        f[5] = f32::from(state.durability) * INV_80;
        f[6] = f32::from(eff_max_dur.saturating_sub(state.durability)) * INV_80;
        f[7] = f32::from(state.cp) * INV_800;
        f[8] = f32::from(eff_max_cp.saturating_sub(state.cp)) * INV_800;
        f[9] = f32::from(state.buffs.inner_quiet) * INV_10;

        let b = &state.buffs;
        if b.muscle_memory > 0 {
            f[10] = 1.0;
            f[11] = f32::from(b.muscle_memory) * INV_5;
        }
        if b.veneration > 0 {
            f[12] = 1.0;
            f[13] = f32::from(b.veneration) * INV_4;
        }
        if b.innovation > 0 {
            f[14] = 1.0;
            f[15] = f32::from(b.innovation) * INV_4;
        }
        if b.great_strides > 0 {
            f[16] = 1.0;
            f[17] = f32::from(b.great_strides) * INV_3;
        }
        if b.waste_not > 0 {
            f[18] = 1.0;
            f[19] = f32::from(b.waste_not) * INV_8;
        }
        if b.manipulation > 0 {
            f[20] = 1.0;
            f[21] = f32::from(b.manipulation) * INV_8;
        }
        if state.step == 1 {
            f[24] = 1.0;
        }
        match b.combo {
            ExpertCombo::BasicTouch => f[25] = 1.0,
            ExpertCombo::StandardTouch => f[26] = 1.0,
            ExpertCombo::None => {}
        }
        if b.expedience {
            f[28] = 1.0;
        }
        if b.trained_perfection_active {
            f[29] = 1.0;
        }
        if !b.trained_perfection_available {
            f[30] = 1.0;
        }
        if b.heart_and_soul_active {
            f[31] = 1.0;
        }
        if !b.heart_and_soul_available {
            f[32] = 1.0;
        }
        if !b.quick_innovation_available {
            f[33] = 1.0;
        }
        if b.careful_observation_charges > 0 {
            f[34] = f32::from(b.careful_observation_charges) * INV_3;
        }
        f[35 + condition_index(state.condition)] = 1.0;
        if state.steady_hand_charges > 0 {
            f[61] = (f32::from(state.steady_hand_charges) * INV_3).clamp(0.0, 1.0);
        }
        if state.steady_hand_left > 0 {
            f[62] = (f32::from(state.steady_hand_left) * INV_3).clamp(0.0, 1.0);
        }
        f
    }
}
