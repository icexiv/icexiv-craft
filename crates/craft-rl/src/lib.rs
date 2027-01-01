#![forbid(unsafe_code)]

//! RL inference, online search, and model manifest schema built on top of [`craft_sim`]:
//! - Self-describing `ICXV abi=1` 128-dim feature encoding & SIMD inference ([`IcxvModel`], [`MlpPolicyValueEvaluator`])
//! - Online `SH-Det` & `PUCT` search solver ([`ExpertOnlineSolver`])
//! - Pure `ModelManifest` v1 schema, tiered `vX` / `vX-MMDD` / `vX.Y` / `vX.Y-MMDD` version & `model-*` tag validation

pub mod dualbox;
pub mod features_v1;
pub mod finish_oracle;
pub mod icxv;
pub mod manifest;
pub mod model_v1;
pub mod neural;
pub mod robust_macro;
pub mod simd_ops;
pub mod solver;

pub use dualbox::{
    CHAIN_BELLMAN_MARGIN, DEFAULT_DUALBOX_SAVE_RATIO, DEFAULT_DUALBOX_TAU, DualBoxCalibKey,
    DualBoxDutyAction, DualBoxSolveOutput, DualBoxSolverPool, clone_spec_with_duty_charges,
    clone_state_with_duty_charges, decide_dual_slot_choice, derive_dualbox_slot_seed,
    estimate_recipe_nn_zero_shot, refine_mastery3_bracket_from_probs, set_spec_duty_charges,
};
pub use finish_oracle::{
    FINISH_CACHE_SLOTS, ProgressFinishOracle, SafeActionMaskResult, UNLIMITED_FINISH_HORIZON,
    is_low_margin_for_finish, with_tls_finish_oracle,
};

pub use craft_sim::{
    UtilityWeights, effective_target_quality, ff14_hq_prob, terminal_winrate,
    unified_quality_utility, unified_terminal_reward,
};
pub use features_v1::{
    CraftStateExtView, ICXV_COND_GROUP_DIM, ICXV_COND_GROUP_OFFSET, ICXV_FEATURE_DIM_V1,
    StaticFeatureContextV1, encode_features_v1 as encode_icxv_features_v1,
    encode_features_v1_from_spec as encode_icxv_features_v1_from_spec,
    encode_features_v1_state as encode_icxv_features_v1_state,
};
pub use icxv::{
    BackboneId, BlockParams, FEATURE_GROUP_FLAG_REQUIRED, FeatureGroupEntry, FeatureSchema,
    FilmParams, FilmSpec, HeadKind, HeadSpec, HeadSpecEntry, HeadTransform, ICXV_ABI_VERSION_V1,
    ICXV_DEFAULT_FEATURE_MASK_HI, ICXV_DEFAULT_FEATURE_MASK_LO, ICXV_FLAG_HAS_FILM,
    ICXV_FLAG_HAS_HEAD_ACT, ICXV_HEADER_SIZE, ICXV_MAGIC, ICXV_MAX_BLOCKS, ICXV_MAX_FILM_HIDDEN,
    ICXV_MAX_KNOWN_FEATURE_GROUP_ID, ICXV_TRAILER_SIZE, IcxvCheckpoint, IcxvError, IcxvHeader,
    IcxvWeights, LayerNormParams, LinearParams, RawTlv, TLV_FLAG_REQUIRED, TLV_TAG_ACTION_TABLE,
    TLV_TAG_FEATURE_SCHEMA, TLV_TAG_FILM_SPEC, TLV_TAG_HEAD_SPEC, TLV_TAG_METADATA_JSON,
    WeightDtype, canonical_action_table_v1, canonical_feature_schema_v1, canonical_film_spec_v1,
    canonical_head_spec_v1, decode_f16_le_slice, decode_f32_le_slice, expected_tensor_bytes,
    f16_to_f32, f32_to_f16,
};
pub use manifest::{
    APP_MAX_ABI, BaseMirrors, CANONICAL_FORMAT, CompatibilityStatus, DEFAULT_CN_CDN_BASE,
    DEFAULT_GITHUB_RELEASE_BASE, ICXV_FORMAT, ICXV_MAX_ABI, MANIFEST_SCHEMA_VERSION,
    MAX_MANIFEST_BYTES, MAX_MODEL_BYTES, MODEL_RELEASE_TAG_PREFIX, ManifestValidationError,
    ModelArch, ModelBenchmarks, ModelCapabilities, ModelCapability, ModelEntry, ModelManifest,
    ModelUrls, ModelVersion, check_icxv_version_abi_gate, compare_models_by_released_at_desc,
    compare_models_by_version_desc, is_safe_token, is_valid_sha256, model_version_from_release_tag,
    parse_model_release_tag, parse_model_version, parse_rfc3339_utc,
    release_tag_from_model_version, validate_model_release_tag, validate_model_version,
};
pub use model_v1::{
    FastSearchOutput, ICXV_MAX_STACK_BUF, IcxvModel, IcxvRootContext, ModelOutput,
    SIM_ACTION_COUNT, decode_head_slice, decode_hl_gauss_uniform,
};
pub use neural::{
    CONDITION_ORDER, DEFAULT_STEP_COST_U, EXPECTED_STEPS_SCALE, LAMBDA_RATIO,
    MlpPolicyValueEvaluator, NeuralEvalOutput, RL_NUM_ACTIONS, RL_NUM_CONDITIONS, RlModel,
    RlModelMetadata, STEP_COST_LAMBDA_MAX, STEP_COST_LAMBDA_MIN, ValuePrediction,
    action_canonical_name, action_index, condition_index, encode_condition_probs, fnv1a_64,
    lambda_to_speed_pref, legal_action_mask, mask_from_slice, masked_log_softmax, masked_softmax,
    rl_terminal_reward, speed_pref_to_lambda,
};
pub use robust_macro::{
    AdversarialVerifyFailure, AdversarialVerifyResult, AfterstateScore, AfterstateScorer,
    DEFAULT_MACRO_MAX_LINES, DEFAULT_MAX_MACRO_ACTIONS, DEFAULT_ROBUST_MACRO_BUDGET_MS, JointPqDp,
    MACRO_CANDIDATE_ACTIONS, MacroExportOptions, MacroSegment, OrbCaps, ROBUST_INF_QUALITY,
    RandomizedVerifyResult, RobustMacroConfig, RobustMacroSolveOutput, RobustMacroStatus,
    RobustState, format_cn_macros, macro_total_seconds, macro_wait_seconds, solve_robust_macro,
    solve_robust_macro_with_oracle, solve_robust_macro_with_scorer,
    verify_robust_macro_adversarial, verify_robust_macro_adversarial_with_initial_quality,
    verify_robust_macro_randomized,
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
