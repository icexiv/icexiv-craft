#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

use crate::features::lambda_from_u;

/// Step-cost conditioning mode for `EXPV v5` evaluation and inference.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum StepCostMode {
    /// Fixed conditioning slider `u in [0.0, 1.0]` (`lambda(u) = 0.0005 * 30^u`).
    Fixed(f32),
    /// Adaptive `u` driven by calibrated `U_raw` with anti-chatter hysteresis.
    Auto,
}

impl StepCostMode {
    pub fn label(self) -> String {
        match self {
            Self::Fixed(u) => format!("u={u:.2} (λ={:.5})", lambda_from_u(u)),
            Self::Auto => "Auto".to_string(),
        }
    }
}

/// Evaluation metrics across a slice of `UniversalTask` episodes, including
/// completion/quality rates, Steady Hand telemetry, advancing step counts, and
/// undiscounted value/step calibration (`U_raw MAE/Bias`, `E_steps MAE/Bias`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SuiteMetrics {
    pub episodes: usize,
    pub completion_rate: f32,
    pub full_goal_rate: f32,
    pub mean_hq_prob: f32,
    pub mean_utility: f32,
    pub bronze_rate: f32,
    pub silver_rate: f32,
    pub gold_rate: f32,
    /// Average number of quality-raising actions taken after `state.quality >= Q_3`.
    pub mean_wasted_q_after_gold: f32,
    /// Fraction of episodes that wasted >= 1 quality step after reaching `Q_3`.
    pub wasted_q_episode_rate: f32,
    pub mean_steps: f32,
    pub mean_step_us: f64,

    /// Mean `StellarSteadyHand` casts per episode.
    pub mean_ssh_casts: f32,
    /// Total `StellarSteadyHand` casts divided by total initial charges.
    pub ssh_charge_usage_rate: f32,
    /// Mean `StellarSteadyHand` casts triggered on `CraftCondition::Primed`.
    pub mean_ssh_primed_casts: f32,
    /// Mean `RapidSynthesis` casts executed while `steady_hand_left > 0`.
    pub mean_ssh_covered_rapid: f32,
    /// Mean `HastyTouch` casts executed while `steady_hand_left > 0`.
    pub mean_ssh_covered_hasty: f32,
    /// Mean `DaringTouch` casts executed while `steady_hand_left > 0`.
    pub mean_ssh_covered_daring: f32,
    /// Mean total `RapidSynthesis + HastyTouch + DaringTouch` casts under Steady Hand.
    pub mean_ssh_covered_risky: f32,
    /// Fraction of `StellarSteadyHand` casts executed while `steady_hand_left > 0`.
    pub ssh_overlap_waste_rate: f32,
    /// Fraction of episodes with >= 1 overlap-wasted Steady Hand cast.
    pub ssh_overlap_episode_rate: f32,

    /// Mean advancing steps (`sum delta(a)`, excluding 0-step specialist skills) per episode.
    pub mean_adv_steps: f32,
    /// Mean active step-cost slider `u` across steps.
    pub mean_active_u: f32,
    /// Mean linear objective `E[R_T - lambda(u_eff) * adv_steps]`.
    pub mean_linear_objective: f32,
    /// Undiscounted `head[0]` (`U_raw`) Mean Absolute Error vs true `R_T`.
    pub u_raw_mae: f32,
    /// Undiscounted `head[0]` (`U_raw`) signed Bias (`pred - true`).
    pub u_raw_bias: f32,
    /// Undiscounted `head[3] * 80.0` (`E_steps`) Mean Absolute Error (in real steps).
    pub e_steps_mae: f32,
    /// Undiscounted `head[3] * 80.0` (`E_steps`) signed Bias (`pred - true`, in real steps).
    pub e_steps_bias: f32,
    /// Mean tree-search simulations executed per step (`0.0` for Pure RL).
    #[serde(default)]
    pub mean_sims: f32,
}

/// Compact validation bucket summary for a fixed `u` slice.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BucketSummary {
    pub u: f32,
    pub six_track_util: f32,
    pub completion_rate: f32,
    pub full_goal_rate: f32,
    pub mean_steps: f32,
    pub mean_adv_steps: f32,
    pub mean_linear_obj: f32,
    pub u_raw_mae: f32,
    pub u_raw_bias: f32,
    pub e_steps_mae: f32,
    pub e_steps_bias: f32,
    pub track_utils: [f32; 6],
    pub track_steps: [f32; 6],
}

#[inline]
pub fn weighted_six_track_util(major: &[SuiteMetrics; 6]) -> f32 {
    0.15 * major[0].mean_utility
        + 0.24 * major[1].mean_utility
        + 0.17 * major[4].mean_utility
        + 0.15 * major[2].mean_utility
        + 0.13 * major[3].mean_utility
        + 0.16 * major[5].mean_utility
}

#[inline]
pub fn weighted_six_track_linear_obj(major: &[SuiteMetrics; 6]) -> f32 {
    0.15 * major[0].mean_linear_objective
        + 0.24 * major[1].mean_linear_objective
        + 0.17 * major[4].mean_linear_objective
        + 0.15 * major[2].mean_linear_objective
        + 0.13 * major[3].mean_linear_objective
        + 0.16 * major[5].mean_linear_objective
}

pub fn summarize_bucket(
    u: f32,
    overall: &SuiteMetrics,
    major: &[SuiteMetrics; 6],
) -> BucketSummary {
    BucketSummary {
        u,
        six_track_util: weighted_six_track_util(major),
        completion_rate: overall.completion_rate,
        full_goal_rate: overall.full_goal_rate,
        mean_steps: overall.mean_steps,
        mean_adv_steps: overall.mean_adv_steps,
        mean_linear_obj: weighted_six_track_linear_obj(major),
        u_raw_mae: overall.u_raw_mae,
        u_raw_bias: overall.u_raw_bias,
        e_steps_mae: overall.e_steps_mae,
        e_steps_bias: overall.e_steps_bias,
        track_utils: [
            major[0].mean_utility,
            major[1].mean_utility,
            major[4].mean_utility,
            major[2].mean_utility,
            major[3].mean_utility,
            major[5].mean_utility,
        ],
        track_steps: [
            major[0].mean_adv_steps,
            major[1].mean_adv_steps,
            major[4].mean_adv_steps,
            major[2].mean_adv_steps,
            major[3].mean_adv_steps,
            major[5].mean_adv_steps,
        ],
    }
}
