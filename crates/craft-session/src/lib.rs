#![forbid(unsafe_code)]

//! Live crafting session layer and FFXIV recipe catalog backed by `icexiv-data`:
//! - Direct FFXIV SqPack Excel decoding + compact offline recipe database ([`RecipeDatabase`])
//! - Incremental visual state tracking and online efficiency calibration ([`ExpertStateTracker`])
//! - Recipe limit glitch stabilization ([`RecipeLimitsStabilizer`])
//! - Offline/local FFXIV recipe reverse-lookup from observed `(max_progress, max_quality, max_durability)`

pub mod recipe_db;
#[cfg(feature = "vision")]
pub mod recipe_lookup;
#[cfg(feature = "vision")]
pub mod tracker;

pub use recipe_db::{
    ItemRecord, RecipeDatabase, RecipeDbError, RecipeLevelRecord, RecipeRecord, SQPACK_DIR_ENV_VAR,
    STELLAR_STEADY_HAND_ACTION_ID,
};
#[cfg(feature = "vision")]
pub use recipe_lookup::{
    base_efficiency_for_rlvl, identify_recipe_from_limits, identify_recipe_from_limits_with_layout,
    normal_750_recipe_preset, recipe_spec_from_id, recipe_spec_from_observation,
    recipe_spec_from_observation_with_layout,
};
#[cfg(feature = "vision")]
pub use tracker::{
    EfficiencyCalibrationAlert, ExpertStateTracker, InferredStep, LimitsDecision, RecipeLimits,
    RecipeLimitsStabilizer, SPLENDOROUS_GOOD_DETECTED_HINT_CN,
};
