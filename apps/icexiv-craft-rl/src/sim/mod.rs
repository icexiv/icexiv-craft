//! Re-exports the canonical pure crafting simulator, presets, profile types,
//! and online solver from [`craft_sim`] and [`craft_rl`].

pub use craft_rl::solver;
pub use craft_sim::presets;
pub use craft_sim::sim as physics;

pub use craft_rl::solver::{
    ActionRecommendation, DEFAULT_RL_DISCOUNT_GAMMA, DEFAULT_RL_DISCOUNT_GAMMA_V1,
    DEFAULT_RL_DISCOUNT_GAMMA_V2, ExpertOnlineSolver, ExpertSolveOutput, ExpertSolverConfig,
    ExpertSolverEngine, HeuristicEvaluator, PolicyValue, PolicyValueEvaluator, ShDetConfig,
    SpeedPreferenceMode, detect_deterministic_kill_zone,
};
pub use craft_sim::presets::{
    BuiltinExpertPresetEntry, EXPERT_PRESETS, EXPERT_RLVL_CONDITIONS_FLAGS, ExpertRecipePreset,
    LowWinrateAlert, LowWinrateSeverity, STANDARD_CONDITIONS_FLAG, WATERWAY_CONDITIONS_FLAG,
    conditions_flag_for_rlvl, damaged_waterway_component_preset, evaluate_low_winrate_alert,
    handle_material_preset, infer_utility_profile, resolve_condition_weights,
};
pub use craft_sim::profile::{ConsumableSelection, CrafterProfile, CrafterProfileSet};
pub use craft_sim::sim::{
    ActionOutcome, CalibratedOrbModel, ConditionWeights, EXPERT_ACTION_COUNT, ExpertAction,
    ExpertBuffs, ExpertCombo, ExpertRecipeSpec, ExpertSim, ExpertState, OrbTransitionModel,
    RecipeMatchSource, StepBranch, infer_closed_session_outcome,
};
pub use craft_sim::types::{CraftActionMask, CraftCondition, CraftSessionOutcome, DoHJob};
