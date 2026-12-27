#![forbid(unsafe_code)]

//! RL inference, online search, and model manifest schema built on top of [`craft_sim`]:
//! - `EXPV v1..v5` feature encoding & stack-allocated SIMD ResMLP inference ([`ResMlpModel`], [`MlpPolicyValueEvaluator`])
//! - Online `SH-Det` & `PUCT` search solver ([`ExpertOnlineSolver`])
//! - Pure `ModelManifest` v1 schema, `v*` model version & `model-*` release tag validation, and UTC timestamp sorting

pub mod finish_oracle;
pub mod manifest;
pub mod neural;
pub mod simd_ops;
pub mod solver;

pub use finish_oracle::{
    FINISH_CACHE_SLOTS, ProgressFinishOracle, SafeActionMaskResult, UNLIMITED_FINISH_HORIZON,
    is_low_margin_for_finish, with_tls_finish_oracle,
};

pub use craft_sim::{
    UtilityWeights, effective_target_quality, ff14_hq_prob, terminal_winrate,
    unified_quality_utility, unified_terminal_reward,
};
pub use manifest::{
    APP_MAX_ABI, BaseMirrors, CANONICAL_FORMAT, CompatibilityStatus, DEFAULT_CN_CDN_BASE,
    DEFAULT_GITHUB_RELEASE_BASE, MANIFEST_SCHEMA_VERSION, MAX_MANIFEST_BYTES, MAX_MODEL_BYTES,
    MODEL_RELEASE_TAG_PREFIX, ManifestValidationError, ModelArch, ModelBenchmarks,
    ModelCapabilities, ModelCapability, ModelEntry, ModelManifest, ModelUrls,
    compare_models_by_released_at_desc, is_safe_token, is_valid_sha256,
    model_version_from_release_tag, parse_rfc3339_utc, release_tag_from_model_version,
    validate_model_release_tag, validate_model_version,
};
pub use neural::{
    CONDITION_ORDER, DEFAULT_STEP_COST_U, EXPECTED_STEPS_SCALE, ExpvMetadata, LAMBDA_RATIO,
    MlpPolicyValueEvaluator, NeuralEvalOutput, RL_ACTION_DIM_LEGACY, RL_ACTION_DIM_V4,
    RL_ACTION_DIM_V5, RL_FEATURE_DIM, RL_FEATURE_DIM_V1, RL_FEATURE_DIM_V2, RL_FEATURE_DIM_V3,
    RL_FEATURE_DIM_V4, RL_FEATURE_DIM_V5, RL_MAX_STACK_HIDDEN, RL_MAX_SUPPORTED_HIDDEN,
    RL_NUM_ACTIONS, RL_NUM_CONDITIONS, RL_NUM_VALUE_HEADS, RL_VALUE_HEADS_V5, ResMlpModel,
    RlModelMetadata, STEP_COST_LAMBDA_MAX, STEP_COST_LAMBDA_MIN, StaticFeatureContext,
    ValuePrediction, WEIGHTS_FORMAT_VERSION_V1, WEIGHTS_FORMAT_VERSION_V2,
    WEIGHTS_FORMAT_VERSION_V3, WEIGHTS_FORMAT_VERSION_V4, WEIGHTS_FORMAT_VERSION_V5,
    action_canonical_name, action_index, canonical_action_list_csv, condition_index,
    encode_condition_probs, encode_features, encode_features_v1, encode_features_v2,
    encode_features_v3, encode_features_v3_with_charges, encode_features_v4, encode_features_v5,
    encode_features_with_speed, encode_features_with_tiers, fnv1a_64, lambda_to_speed_pref,
    legal_action_mask, mask_from_slice, masked_log_softmax, masked_softmax, rl_terminal_reward,
    speed_pref_to_lambda,
};
pub use solver::{
    AUTO_SPEED_PREF_CEIL, AUTO_SPEED_PREF_FLOOR, AUTO_UNMET_QUALITY_SPEED_CEIL,
    ActionRecommendation, CollectibleGoalMode, DEFAULT_RL_DISCOUNT_GAMMA,
    DEFAULT_RL_DISCOUNT_GAMMA_V1, DEFAULT_RL_DISCOUNT_GAMMA_V2, DecisionBackupMode,
    ExpertOnlineSolver, ExpertSolveOutput, ExpertSolverConfig, ExpertSolverEngine,
    GumbelInteriorSelection, HeuristicEvaluator, PolicyValue, PolicyValueEvaluator, ShDetConfig,
    SpeedPreferenceMode, clear_tls_search_cache, compute_auto_speed_pref,
    compute_auto_speed_pref_for_state, compute_completed_q_and_policy,
    compute_sequential_halving_schedule, detect_deterministic_kill_zone,
    detect_deterministic_kill_zone_with_horizon, min_sims_for_sequential_halving,
    root_safety_floor, root_safety_floor_for_goal,
};
