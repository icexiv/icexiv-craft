#![forbid(unsafe_code)]

//! Pure FFXIV crafting rules, physics simulator, calibrated 11-orb transition model,
//! recipe presets, quality/HQ utility functions, and crafter profiles.
//!
//! Zero RL, solver, GUI, or external recipe-table dependencies.

pub mod presets;
pub mod profile;
pub mod sim;
pub mod types;
pub mod utility;

pub use presets::{
    BuiltinExpertPresetEntry, EXPERT_PRESETS, EXPERT_RLVL_CONDITIONS_FLAGS, ExpertRecipePreset,
    LowWinrateAlert, LowWinrateSeverity, STANDARD_CONDITIONS_FLAG, WATERWAY_CONDITIONS_FLAG,
    conditions_flag_for_rlvl, damaged_waterway_component_preset, evaluate_low_winrate_alert,
    handle_material_preset, infer_cosmic_utility_profile, infer_utility_profile,
    resolve_condition_weights,
};
pub use profile::{ConsumableSelection, CrafterProfile, CrafterProfileSet};
pub use sim::{
    ActionOutcome, CalibratedOrbModel, ClosedInferMode, ConditionWeights, EXPERT_ACTION_COUNT,
    ExpertAction, ExpertBuffs, ExpertCombo, ExpertRecipeSpec, ExpertSim, ExpertState,
    MATERIAL_MIRACLE_DIST, OrbTransitionModel, RecipeMatchSource, StepBranch,
    infer_closed_session_outcome, infer_closed_session_outcome_with_mode,
};
pub use types::{CraftActionMask, CraftCondition, CraftSessionOutcome, DoHJob};
pub use utility::{
    UtilityWeights, effective_target_quality, ff14_hq_prob, terminal_winrate,
    unified_quality_utility, unified_terminal_reward,
};
