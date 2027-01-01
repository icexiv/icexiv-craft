//! Deterministic 0-violation robust crafting macro solver, exact worst-case state machine,
//! CN in-game macro exporter, and adversarial verifier.
//!
//! Zero `raphael-*` dependencies, `#![forbid(unsafe_code)]`, and zero model weights required
//! for the default `Adapt-JPQ` mode (`solve_robust_macro`). An optional [`AfterstateScorer`]
//! hook allows attaching `model-v2` `V_as` evaluators cleanly to form `Adapt-Hybrid`.

pub mod export;
pub mod jpq_dp;
pub mod solver;
pub mod state;
pub mod verify;

#[cfg(test)]
mod tests;

pub use export::{
    DEFAULT_MACRO_MAX_LINES, MacroExportOptions, MacroSegment, format_cn_macros,
    macro_total_seconds, macro_wait_seconds,
};
pub use jpq_dp::JointPqDp;
pub use solver::{
    AfterstateScore, AfterstateScorer, DEFAULT_MAX_MACRO_ACTIONS, DEFAULT_ROBUST_MACRO_BUDGET_MS,
    RobustMacroConfig, RobustMacroSolveOutput, RobustMacroStatus, solve_robust_macro,
    solve_robust_macro_with_oracle, solve_robust_macro_with_scorer,
};
pub use state::{MACRO_CANDIDATE_ACTIONS, OrbCaps, ROBUST_INF_QUALITY, RobustState};
pub use verify::{
    AdversarialVerifyFailure, AdversarialVerifyResult, RandomizedVerifyResult,
    verify_robust_macro_adversarial, verify_robust_macro_adversarial_with_initial_quality,
    verify_robust_macro_randomized,
};
