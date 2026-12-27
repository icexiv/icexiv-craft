#![forbid(unsafe_code)]

//! Re-exports canonical `EXPV v1..v5` physics-invariant feature encoding, unified utility
//! weights, and step-cost conditioning from [`craft_sim`] and [`craft_rl`].

use craft_sim::{ExpertRecipeSpec, ExpertState};

pub use craft_rl::neural::{
    CONDITION_ORDER, DEFAULT_STEP_COST_U, EXPECTED_STEPS_SCALE, LAMBDA_RATIO,
    RL_ACTION_DIM_LEGACY as NUM_ACTIONS_LEGACY, RL_ACTION_DIM_V4 as NUM_ACTIONS_V4,
    RL_ACTION_DIM_V5 as NUM_ACTIONS_V5, RL_FEATURE_DIM as FEATURE_DIM,
    RL_FEATURE_DIM_V1 as FEATURE_DIM_V1, RL_FEATURE_DIM_V2 as FEATURE_DIM_V2,
    RL_FEATURE_DIM_V3 as FEATURE_DIM_V3, RL_FEATURE_DIM_V4 as FEATURE_DIM_V4,
    RL_FEATURE_DIM_V5 as FEATURE_DIM_V5, RL_NUM_ACTIONS as NUM_ACTIONS,
    RL_NUM_CONDITIONS as NUM_CONDITIONS, STEP_COST_LAMBDA_MAX as LAMBDA_MAX,
    STEP_COST_LAMBDA_MIN as LAMBDA_MIN, StaticFeatureContext as StaticFeatureContextV5,
    action_canonical_name, action_index, condition_index, encode_condition_probs,
    encode_features_v1, encode_features_v2, encode_features_v3, encode_features_v3_with_charges,
    encode_features_v4, encode_features_v5, lambda_to_speed_pref as u_from_lambda,
    legal_action_mask, mask_from_slice, speed_pref_to_lambda as lambda_from_u,
};
pub use craft_rl::solver::{AUTO_SPEED_PREF_CEIL, AUTO_SPEED_PREF_FLOOR, compute_auto_speed_pref};
pub use craft_sim::{
    UtilityWeights, effective_target_quality, ff14_hq_prob, unified_quality_utility,
    unified_terminal_reward,
};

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
