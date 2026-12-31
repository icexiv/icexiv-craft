#![forbid(unsafe_code)]

//! Live crafting session layer and FFXIV recipe catalog backed by `icexiv-data`:
//! - Direct FFXIV SqPack Excel decoding + compact offline recipe database ([`RecipeDatabase`])
//! - Incremental visual state tracking and online efficiency calibration ([`ExpertStateTracker`])
//! - Recipe limit glitch stabilization ([`RecipeLimitsStabilizer`])
//! - Offline/local FFXIV recipe reverse-lookup from observed `(max_progress, max_quality, max_durability)`

pub mod cosmic;
pub mod cosmic_mission;
pub mod recipe_db;
#[cfg(feature = "vision")]
pub mod recipe_lookup;
pub mod session_machine;
#[cfg(feature = "vision")]
pub mod tracker;

pub use cosmic::{
    COSMIC_DUTY_LIMIT_DEFAULT, COSMIC_DUTY_LIMIT_MAX, CosmicDeliverable, CosmicDutyActionKind,
    CosmicDutyCraftState, CosmicMissionArchetype, CosmicMissionMeta, CosmicMissionRecipeEntry,
    CosmicMissionRecord, CosmicMissionStage, CosmicRecipeRole, apply_stage_multiplier,
    class_job_id_to_doh, classify_mission_archetype, expected_single_craft_score,
    max_single_craft_score, min_quality_for_target_score, score_collectable, score_collectable_pct,
    score_normal_hq, score_required_quality, score_single_craft,
    score_single_craft_with_multiplier,
};
pub use cosmic_mission::{
    ActiveCosmicMission, COSMIC_DUALBOX_DEFAULT_TAU, COSMIC_MISSION_HISTORY_LIMIT,
    COSMIC_MISSION_IDLE_TIMEOUT_MS, CompletedCosmicMission, CosmicActiveCraftStub,
    CosmicCraftDirective, CosmicCraftOutcome, CosmicFallbackReason, CosmicMissionCraftRecord,
    CosmicMissionInput, CosmicMissionMachine, CosmicMissionState, CosmicMissionUiSnapshot,
    CosmicNotebookObservation, CosmicQualityGoal, CosmicRecipeProgress, CosmicStarTier,
    build_collectable_deficit_goal, min_quality_for_collectable_score,
};
pub use recipe_db::{
    DohToolRecord, ItemRecord, MATERIAL_MIRACLE_ACTION_ID, RecipeDatabase, RecipeDbError,
    RecipeLevelRecord, RecipeRecord, SQPACK_DIR_ENV_VAR, STELLAR_STEADY_HAND_ACTION_ID,
};
#[cfg(feature = "vision")]
pub use recipe_lookup::{
    CandidateDutyActionVariant, DutyActionDisambiguationHint, ObservedCpDebouncer,
    RecipeCollisionInfo, RecipeDisambiguationHints, RecipeIdentificationResult, RecipeLookupResult,
    base_efficiency_for_rlvl, identify_recipe_detailed, identify_recipe_detailed_with_cp_floor,
    identify_recipe_from_limits, identify_recipe_from_limits_with_hints,
    identify_recipe_from_limits_with_layout, identify_recipe_from_limits_with_layout_and_cp_floor,
    identify_recipe_from_pq_detailed, identify_recipe_from_pq_with_layout,
    normal_750_recipe_preset, recipe_spec_from_id, recipe_spec_from_observation,
    recipe_spec_from_observation_with_layout, reset_observed_cp_debounce,
    resolve_effective_max_cp_with_floor,
};
pub use session_machine::{
    ActionConfidence, CraftOpeningBaseline, CraftSessionMachine, PendingDecisionState,
    SESSION_CLOSED_CLEAR_STREAK, SESSION_FINALIZED_CLOSE_STREAK,
    SESSION_REOPEN_CHANGE_CONFIRM_STREAK, SESSION_REOPEN_OPENING_CONFIRM_STREAK, SessionInput,
    SessionPersistOp, SessionPhase, SessionSnapshot, SessionStepRecord, SessionTerminalKind,
    SessionTopAction, SessionTransition, encode_active_buffs_mask, has_craft_action_started,
    is_strong_new_craft_opener, is_true_opening_state,
};
#[cfg(feature = "vision")]
pub use tracker::{
    EfficiencyCalibrationAlert, ExpertStateTracker, InferredStep, LimitsDecision, RecipeLimits,
    RecipeLimitsStabilizer, SPLENDOROUS_GOOD_DETECTED_HINT_CN,
};
