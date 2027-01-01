#![forbid(unsafe_code)]

//! Unified Route 4 Hybrid inference handle (`RlModelHandle`), `< 50 us` 1-ply zero-shot NN
//! calibration, `ExpertSolveOutput` contract bridge, and DualBox 35%/65% counterfactual two-slot
//! solver pool (`HybridDualBoxPool`).
//!
//! Designed to align 1-to-1 with `main:crates/craft-rl/src/dualbox.rs` so merging `AzurIce/v2-hybrid`
//! into `main` only requires plugging `RlModelHandle` into `DualBoxSolverPool` and `ActiveModelStore`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Instant, UNIX_EPOCH};

use craft_sim::{ExpertAction, ExpertRecipeSpec, ExpertSim, ExpertState, UtilityWeights};

use crate::afterstate_search::{
    AfterstateSearchConfig, AfterstateSearchMode, AfterstateSolveOutput, AfterstateSolver,
    DEFAULT_SEARCH_MAX_STEPS, eval_state_1ply_best_with_max_steps,
};
use crate::features_v2::StaticFeatureContextV2;
use crate::features_v2_afterstate::AfterstateStaticContext;
use crate::icxv::{
    AnyIcxvCheckpoint, HybridSearchDefaults, ICXV_ABI_VERSION_V1, ICXV_ABI_VERSION_V2,
    IcxvCheckpointV2,
};
use crate::model_v1::IcxvModel;
use crate::neural::{MlpPolicyValueEvaluator, RlModelMetadata, speed_pref_to_lambda};
use crate::nnue_v2::{AfterstateNnue, StaticHiddenAcc};
use crate::policy_v2_tiny::{PiTiny, PiTinyStaticAcc};
use crate::solver::{
    ActionRecommendation, CollectibleGoalMode, ExpertSolveOutput, ExpertSolverEngine,
    SpeedPreferenceMode, compute_auto_speed_pref_for_state,
};

/// Default DualBox fraction of per-step `budget_ms` allocated to `slot 0` (`b_low` save branch).
/// Remainder (`65%`, plus any unspent time from `slot 0` early-stop) goes to `slot 1` (`b_high`).
pub const DEFAULT_HYBRID_DUALBOX_SAVE_RATIO: f32 = 0.35;

/// Default DualBox value-gain threshold `tau` on `V(b_high) - V(b_low)`.
pub const DEFAULT_HYBRID_DUALBOX_TAU: f32 = 0.12;

/// Multiplicative Bellman margin on chain intermediates (`P_inter(hi) * F_final(0) > P_inter(lo) * F_final(1) + 0.01`).
pub const HYBRID_CHAIN_BELLMAN_MARGIN: f32 = 0.01;

/// Cosmic duty action kind for DualBox charge injection (aligned 1-to-1 with `main:dualbox.rs`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum HybridDutyAction {
    StellarSteadyHand,
    MaterialMiracle,
    #[default]
    None,
}

impl HybridDutyAction {
    #[inline]
    pub const fn from_action(action: Option<ExpertAction>) -> Self {
        match action {
            Some(ExpertAction::StellarSteadyHand) => Self::StellarSteadyHand,
            Some(ExpertAction::MaterialMiracle) => Self::MaterialMiracle,
            _ => Self::None,
        }
    }

    #[inline]
    pub const fn from_spec(spec: &ExpertRecipeSpec) -> Self {
        if spec.stellar_steady_hand_charges > 0 {
            Self::StellarSteadyHand
        } else if spec.material_miracle_charges > 0 {
            Self::MaterialMiracle
        } else {
            Self::None
        }
    }
}

/// Complete zero-shot NN calibration cache key (aligned 1-to-1 with `main:dualbox.rs`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HybridDualBoxCalibKey {
    pub recipe_id: u32,
    pub duty_action: HybridDutyAction,
    pub base_progress: u32,
    pub base_quality: u32,
    pub max_cp: u16,
    pub specialist: bool,
    pub splendorous_good_bonus: bool,
    pub quality_tiers: [u32; 3],
    pub utility_w_hq_bits: u32,
    pub utility_w_tiers_bits: [u32; 3],
    pub charges: u8,
    pub model_ptr: usize,
}

impl HybridDualBoxCalibKey {
    pub fn from_spec(
        spec: &ExpertRecipeSpec,
        duty_action: HybridDutyAction,
        charges: u8,
        model_ptr: usize,
    ) -> Self {
        let uw = spec.effective_utility_weights();
        Self {
            recipe_id: spec.recipe_id.unwrap_or(0),
            duty_action,
            base_progress: spec.base_progress,
            base_quality: spec.base_quality,
            max_cp: spec.max_cp,
            specialist: spec.specialist,
            splendorous_good_bonus: spec.splendorous_good_bonus,
            quality_tiers: spec.effective_quality_tiers(),
            utility_w_hq_bits: uw.w_hq.to_bits(),
            utility_w_tiers_bits: [
                uw.w_tiers[0].to_bits(),
                uw.w_tiers[1].to_bits(),
                uw.w_tiers[2].to_bits(),
            ],
            charges,
            model_ptr,
        }
    }
}

/// Loaded Route 4 Hybrid model bundle (`V_as` + `PiTiny` + default search hyperparams).
#[derive(Debug, Clone)]
pub struct HybridV2Model {
    pub value: AfterstateNnue,
    pub policy: PiTiny,
    pub search_defaults: HybridSearchDefaults,
    pub metadata: RlModelMetadata,
}

fn build_hybrid_metadata(
    path: PathBuf,
    file_name: String,
    value: &AfterstateNnue,
    file_size_bytes: u64,
) -> RlModelMetadata {
    RlModelMetadata {
        path,
        file_name,
        format_version: u32::from(ICXV_ABI_VERSION_V2),
        feature_dim: value.in_dim,
        num_actions: crate::policy_v2_tiny::PI_TINY_OUT_DIM,
        num_value_heads: crate::nnue_v2::NNUE_OUT_DIM,
        hidden_dim: crate::nnue_v2::NNUE_H1_DIM,
        num_res_blocks: 0,
        num_params: value.instance_param_count() + PiTiny::param_count(),
        file_size_bytes,
        modified_unix_ms: None,
    }
}

impl HybridV2Model {
    /// Load a unified single-file `ICXV abi=2` checkpoint (`.icxv`) into FP32 L2-resident memory.
    pub fn from_icxv_v2(ckpt: IcxvCheckpointV2) -> Result<Self, String> {
        let policy = ckpt.policy_model.ok_or_else(|| {
            "ICXV abi=2 checkpoint does not bundle a PiTiny policy network".to_string()
        })?;
        let file_size = ckpt.header.tensor_offset + ckpt.header.tensor_bytes + 40;
        let metadata = build_hybrid_metadata(
            PathBuf::new(),
            "craft-rl-v2.icxv".to_string(),
            &ckpt.value_model,
            file_size,
        );
        Ok(Self {
            value: ckpt.value_model,
            policy,
            search_defaults: ckpt.hybrid_spec.search_defaults,
            metadata,
        })
    }

    /// Construct from separate `.axv2` + `.pxv2` files (development / training bridge).
    pub fn from_axv2_and_pxv2(value_path: &Path, policy_path: &Path) -> Result<Self, String> {
        let value = AfterstateNnue::load_from_file(value_path)?;
        let policy = PiTiny::load_from_file(policy_path)?;
        let file_name = value_path
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "craft-rl-v2.icxv".to_string());
        let file_size = std::fs::metadata(value_path).map(|m| m.len()).unwrap_or(0)
            + std::fs::metadata(policy_path).map(|m| m.len()).unwrap_or(0);
        let metadata =
            build_hybrid_metadata(value_path.to_path_buf(), file_name, &value, file_size);
        Ok(Self {
            value,
            policy,
            search_defaults: HybridSearchDefaults::default(),
            metadata,
        })
    }

    /// Load directly from a single-file `ICXV abi=2` `.icxv` path.
    pub fn load_icxv_file(path: &Path) -> Result<Self, String> {
        let ckpt = IcxvCheckpointV2::load_from_file(path)?;
        let mut model = Self::from_icxv_v2(ckpt)?;
        model.metadata.path = path.to_path_buf();
        if let Some(name) = path.file_name() {
            model.metadata.file_name = name.to_string_lossy().into_owned();
        }
        Ok(model)
    }
}

/// Unified client/adapter RL model handle transparently dispatching `ICXV abi=1` (`v1`) and
/// `ICXV abi=2` (`v2-hybrid`).
#[derive(Clone)]
pub enum RlModelHandle {
    V1(Arc<MlpPolicyValueEvaluator>),
    V2Hybrid(Arc<HybridV2Model>),
}

impl RlModelHandle {
    /// Load any `ICXV` checkpoint (`abi=1` or `abi=2`) from raw bytes via auto-dispatch.
    pub fn from_icxv_bytes(bytes: &[u8]) -> Result<Self, String> {
        match AnyIcxvCheckpoint::from_bytes(bytes).map_err(|e| e.to_string())? {
            AnyIcxvCheckpoint::V1(ckpt) => {
                let model = IcxvModel::try_from_checkpoint(*ckpt).map_err(|e| e.to_string())?;
                Ok(Self::V1(Arc::new(MlpPolicyValueEvaluator::from_icxv(
                    model, None,
                ))))
            }
            AnyIcxvCheckpoint::V2(ckpt) => Ok(Self::V2Hybrid(Arc::new(
                HybridV2Model::from_icxv_v2(*ckpt)?,
            ))),
        }
    }

    /// Load any `ICXV` checkpoint (`abi=1` or `abi=2`) from a file path, populating file metadata.
    pub fn load_icxv_file(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let modified_unix_ms = std::fs::metadata(path)
            .ok()
            .and_then(|m| m.modified().ok())
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_millis() as u64);
        let file_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("model.icxv")
            .to_string();
        match AnyIcxvCheckpoint::from_bytes(&bytes).map_err(|e| e.to_string())? {
            AnyIcxvCheckpoint::V1(ckpt) => {
                let model = IcxvModel::try_from_checkpoint(*ckpt).map_err(|e| e.to_string())?;
                let h = model.header();
                let meta = RlModelMetadata {
                    path: path.to_path_buf(),
                    file_name,
                    format_version: u32::from(h.abi_version),
                    feature_dim: usize::from(h.feature_dim),
                    num_actions: usize::from(h.num_actions),
                    num_value_heads: usize::from(h.num_value_logits),
                    hidden_dim: usize::from(h.hidden_dim),
                    num_res_blocks: usize::from(h.num_blocks),
                    num_params: model.num_params(),
                    file_size_bytes: bytes.len() as u64,
                    modified_unix_ms,
                };
                Ok(Self::V1(Arc::new(MlpPolicyValueEvaluator::from_icxv(
                    model,
                    Some(meta),
                ))))
            }
            AnyIcxvCheckpoint::V2(ckpt) => {
                let mut hybrid = HybridV2Model::from_icxv_v2(*ckpt)?;
                hybrid.metadata.path = path.to_path_buf();
                hybrid.metadata.file_name = file_name;
                hybrid.metadata.file_size_bytes = bytes.len() as u64;
                hybrid.metadata.modified_unix_ms = modified_unix_ms;
                Ok(Self::V2Hybrid(Arc::new(hybrid)))
            }
        }
    }

    #[inline]
    pub fn abi_version(&self) -> u16 {
        match self {
            Self::V1(_) => ICXV_ABI_VERSION_V1,
            Self::V2Hybrid(_) => ICXV_ABI_VERSION_V2,
        }
    }

    #[inline]
    pub fn model_ptr(&self) -> usize {
        match self {
            Self::V1(m) => Arc::as_ptr(m) as usize,
            Self::V2Hybrid(m) => Arc::as_ptr(m) as usize,
        }
    }
}

#[inline]
pub fn clone_spec_with_hybrid_duty_charges(
    spec: &ExpertRecipeSpec,
    duty_action: HybridDutyAction,
    charges: u8,
) -> ExpertRecipeSpec {
    let mut s = spec.clone();
    match duty_action {
        HybridDutyAction::StellarSteadyHand => {
            s.stellar_steady_hand_charges = charges;
            s.material_miracle_charges = 0;
        }
        HybridDutyAction::MaterialMiracle => {
            s.material_miracle_charges = charges;
            s.stellar_steady_hand_charges = 0;
        }
        HybridDutyAction::None => {}
    }
    s
}

#[inline]
pub fn clone_state_with_hybrid_duty_charges(
    state: &ExpertState,
    duty_action: HybridDutyAction,
    charges: u8,
) -> ExpertState {
    let mut st = *state;
    match duty_action {
        HybridDutyAction::StellarSteadyHand => {
            st.steady_hand_charges = charges;
            st.material_miracle_charges = 0;
        }
        HybridDutyAction::MaterialMiracle => {
            st.material_miracle_charges = charges;
            st.steady_hand_charges = 0;
        }
        HybridDutyAction::None => {}
    }
    st
}

/// `< 20 us` zero-shot 1-ply Afterstate NN calibration at `ExpertState::initial(&spec)` with
/// `charges` of `duty_action`, returning `(v_craft_prob, expected_steps)` aligned 1-to-1 with
/// `main:dualbox::estimate_recipe_nn_zero_shot`.
///
/// Evaluates all step-1 opening actions (~8–14 leaves × ~0.8–1.2 us) so `StellarSteadyHand` /
/// `MaterialMiracle` opening value is reflected accurately within `< 50 us` even for chained pairs.
pub fn estimate_recipe_hybrid_zero_shot(
    base_spec: &ExpertRecipeSpec,
    duty_action: HybridDutyAction,
    charges: u8,
    value_model: &AfterstateNnue,
) -> (f32, f32) {
    let spec_c = clone_spec_with_hybrid_duty_charges(base_spec, duty_action, charges);
    let tiers = spec_c.effective_quality_tiers();
    let weights = spec_c.effective_utility_weights();
    let v_ctx = AfterstateStaticContext::new(&spec_c, tiers, weights, 0.0, false);
    let v_acc = value_model.prepare_static(&v_ctx);
    let init_state = ExpertState::initial(&spec_c);
    let mut leaves = 0u64;
    let (_, vp) = eval_state_1ply_best_with_max_steps(
        value_model,
        &v_acc,
        &init_state,
        &spec_c,
        &v_ctx,
        0.0,
        None,
        0,
        DEFAULT_SEARCH_MAX_STEPS,
        &mut leaves,
    );
    (
        vp.v_craft.clamp(0.0, 1.0),
        (vp.seconds / 2.5).clamp(8.0, 70.0),
    )
}

/// Unified `< 50 us` zero-shot NN calibration dispatching either `V1` (1 leaf) or `V2Hybrid` (1-ply).
pub fn estimate_recipe_zero_shot_handle(
    base_spec: &ExpertRecipeSpec,
    duty_action: HybridDutyAction,
    charges: u8,
    handle: &RlModelHandle,
) -> (f32, f32) {
    match handle {
        RlModelHandle::V1(neural) => {
            let spec_c = clone_spec_with_hybrid_duty_charges(base_spec, duty_action, charges);
            let init_state = ExpertState::initial(&spec_c);
            let legal = ExpertSim::legal_actions(&init_state, &spec_c);
            let eval = neural.evaluate_detailed_with_speed(&init_state, &spec_c, &legal, 0.0);
            (
                eval.max_quality_prob.clamp(0.0, 1.0),
                eval.expected_steps.unwrap_or(30.0).clamp(8.0, 70.0),
            )
        }
        RlModelHandle::V2Hybrid(bundle) => {
            estimate_recipe_hybrid_zero_shot(base_spec, duty_action, charges, &bundle.value)
        }
    }
}

/// Convert [`AfterstateSolveOutput`] into production [`ExpertSolveOutput`] for drop-in
/// `icexiv-craft-helper` UI / overlay / telemetry / `craft-solver-bench` compatibility.
pub fn afterstate_output_to_expert_output(
    out: &AfterstateSolveOutput,
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    u_eff: f32,
) -> ExpertSolveOutput {
    let recommendations: Vec<ActionRecommendation> = out
        .top_actions
        .iter()
        .map(|a| {
            let p = a.v_craft.clamp(0.0, 1.0);
            let cp_cost = ExpertSim::cp_cost(state, a.action) as i32;
            let delta_cp = if a.action == ExpertAction::TricksOfTheTrade {
                20
            } else {
                -cp_cost
            };
            let delta_dur = -(ExpertSim::durability_cost(state, a.action) as i32);
            ActionRecommendation {
                action: a.action,
                name_cn: a.action.name_cn().to_string(),
                expected_quality: ((p * spec.max_quality as f32).round() as u32)
                    .min(spec.max_quality),
                max_quality_prob: p,
                completion_prob: p,
                visits: u64::from(a.visits),
                delta_cp,
                delta_durability: delta_dur,
                strategy_tag: if out.in_deterministic_kill_zone {
                    "斩杀收尾".to_string()
                } else {
                    "Hybrid-v2".to_string()
                },
                policy_prior: None,
                expected_remaining_steps: Some((a.seconds / 2.5).max(1.0)),
            }
        })
        .collect();
    let p_best = out.v_craft.clamp(0.0, 1.0);
    ExpertSolveOutput {
        recommendations,
        simulations: out.sims,
        elapsed_ms: out.elapsed_us / 1000,
        in_deterministic_kill_zone: out.in_deterministic_kill_zone,
        engine_used: ExpertSolverEngine::RlPuct,
        elapsed_us: out.elapsed_us,
        win_prob: p_best,
        predicted_completion_prob: p_best,
        predicted_max_quality_prob: p_best,
        expected_remaining_steps: Some(out.expected_remaining_steps),
        effective_speed_pref: u_eff,
        effective_lambda: speed_pref_to_lambda(u_eff),
        auto_stance_label: "Hybrid-MCTS v2".to_string(),
    }
}

/// Decide whether `b_high` should be chosen over `b_low` from two counterfactual solve outputs
/// (aligned 1-to-1 with `main:dualbox::decide_dual_slot_choice`).
#[inline]
pub fn decide_hybrid_dual_slot_choice(
    out_low: &ExpertSolveOutput,
    out_high: &ExpertSolveOutput,
    dualbox_tau: f32,
    chain_future_final_probs: Option<(f32, f32)>,
) -> bool {
    if let Some((f_final_0, f_final_1)) = chain_future_final_probs {
        let p_low = out_low.predicted_max_quality_prob.clamp(0.0, 1.0);
        let p_high = out_high.predicted_max_quality_prob.clamp(0.0, 1.0);
        return p_high * f_final_0 > p_low * f_final_1 + HYBRID_CHAIN_BELLMAN_MARGIN;
    }
    let v_low = out_low.predicted_max_quality_prob.max(out_low.win_prob);
    let v_high = out_high.predicted_max_quality_prob.max(out_high.win_prob);
    (v_high - v_low) >= dualbox_tau
}

/// Output of one [`HybridDualBoxPool`] step.
#[derive(Debug, Clone)]
pub struct HybridDualBoxSolveOutput {
    pub output: ExpertSolveOutput,
    pub used_dual_box: bool,
    pub chosen_charges: u8,
    pub v_low: Option<f32>,
    pub v_high: Option<f32>,
    pub tree_reused: bool,
}

struct CachedStaticEntry {
    spec_sig: u64,
    u_eff: f32,
    v_ctx: AfterstateStaticContext,
    v_acc: StaticHiddenAcc,
    pi_ctx: StaticFeatureContextV2,
    pi_acc: PiTinyStaticAcc,
}

struct HybridSlot {
    solver: AfterstateSolver,
    static_cache: Option<CachedStaticEntry>,
}

impl HybridSlot {
    fn new() -> Self {
        Self {
            solver: AfterstateSolver::new(AfterstateSearchConfig {
                mode: AfterstateSearchMode::HybridMcts,
                ..AfterstateSearchConfig::default()
            }),
            static_cache: None,
        }
    }

    fn reset(&mut self) {
        self.solver.reset_search_cache();
        self.static_cache = None;
    }
}

/// Persistent two-slot Route 4 HybridMcts DualBox solver pool (`slot 0 = b_low` save branch,
/// `slot 1 = b_high` spend branch) with 35%/65% budget split, slot-0 early-stop remainder
/// transfer to slot 1, independent per-slot Root Advancement trees, and `< 50 us` calibration cache.
pub struct HybridDualBoxPool {
    slots: [HybridSlot; 2],
    calib_cache: HashMap<HybridDualBoxCalibKey, (f32, f32)>,
}

impl Default for HybridDualBoxPool {
    fn default() -> Self {
        Self::new()
    }
}

impl HybridDualBoxPool {
    pub fn new() -> Self {
        Self {
            slots: [HybridSlot::new(), HybridSlot::new()],
            calib_cache: HashMap::new(),
        }
    }

    /// Clear both persistent slot trees and ATM banks at a craft boundary.
    pub fn reset_search_cache(&mut self) {
        for slot in &mut self.slots {
            slot.reset();
        }
    }

    /// Cached `< 20 us` zero-shot 1-ply NN calibration (`0 us` on hit).
    pub fn estimate_recipe_nn(
        &mut self,
        base_spec: &ExpertRecipeSpec,
        duty_action: HybridDutyAction,
        charges: u8,
        model: &Arc<HybridV2Model>,
    ) -> (f32, f32) {
        let model_ptr = Arc::as_ptr(model) as usize;
        let key = HybridDualBoxCalibKey::from_spec(base_spec, duty_action, charges, model_ptr);
        if let Some(&cached) = self.calib_cache.get(&key) {
            return cached;
        }
        let res = estimate_recipe_hybrid_zero_shot(base_spec, duty_action, charges, &model.value);
        if self.calib_cache.len() >= 256 {
            self.calib_cache.clear();
        }
        self.calib_cache.insert(key, res);
        res
    }

    /// Cached chain Final probabilities `(F_final(0), F_final(1))` in `< 50 us`.
    pub fn calibrate_chain_final_probs(
        &mut self,
        final_spec: &ExpertRecipeSpec,
        duty_action: HybridDutyAction,
        is_normal_hq_final: bool,
        model: &Arc<HybridV2Model>,
    ) -> (f32, f32) {
        let mut eval_spec = final_spec.clone();
        if is_normal_hq_final {
            eval_spec.target_quality = None;
            eval_spec.quality_tiers = [eval_spec.max_quality; 3];
            eval_spec.utility_weights = UtilityWeights::hq_with_full_bonus(0.25);
        }
        let (f0, _) = self.estimate_recipe_nn(&eval_spec, duty_action, 0, model);
        let (f1, _) = self.estimate_recipe_nn(&eval_spec, duty_action, 1, model);
        let f0 = f0.max(0.01);
        let f1 = f1.max(f0);
        (f0, f1)
    }

    /// Refine a `Mastery3Stage` craft's `(b_low, b_high, tau)` using cached `< 20 us` 1-ply
    /// zero-shot `V_as` calibration (aligned 1-to-1 with `DualBoxSolverPool::refine_mastery3_bracket`).
    pub fn refine_mastery3_bracket(
        &mut self,
        stage_idx: u8,
        pool_at_start: u8,
        base_spec: &ExpertRecipeSpec,
        duty_action: HybridDutyAction,
        model: &Arc<HybridV2Model>,
    ) -> (u8, u8, f32) {
        if pool_at_start == 0 {
            return (0, 0, DEFAULT_HYBRID_DUALBOX_TAU);
        }
        if pool_at_start == 1 {
            return (1, 1, DEFAULT_HYBRID_DUALBOX_TAU);
        }
        let (p1, _) = self.estimate_recipe_nn(base_spec, duty_action, 1, model);
        let p2 = if pool_at_start >= 3 && p1 < 0.91 {
            Some(self.estimate_recipe_nn(base_spec, duty_action, 2, model).0)
        } else {
            None
        };
        crate::dualbox::refine_mastery3_bracket_from_probs(stage_idx, pool_at_start, p1, p2)
    }

    /// Execute a single-craft (or Cosmic `cap1-litas1`) step on `slot 0` using `HybridMcts`
    /// with frozen Plan B defaults (`tree_reuse=true, atm=true, closeout_cert=true,
    /// enable_cond_duel=false, enable_neyman_voi=false, max_steps=160`).
    #[allow(clippy::too_many_arguments)]
    pub fn solve_single_step(
        &mut self,
        model: &HybridV2Model,
        state: &ExpertState,
        spec: &ExpertRecipeSpec,
        budget_ms: u64,
        speed_preference: SpeedPreferenceMode,
        collectible_goal_mode: CollectibleGoalMode,
        cancel_flag: Option<&AtomicBool>,
    ) -> ExpertSolveOutput {
        let out = self.solve_slot(
            0,
            model,
            state,
            spec,
            budget_ms,
            true,
            speed_preference,
            collectible_goal_mode,
            cancel_flag,
        );
        let u_eff = self.slots[0].solver.config.step_cost_u;
        afterstate_output_to_expert_output(&out, state, spec, u_eff)
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_slot(
        &mut self,
        slot_id: usize,
        model: &HybridV2Model,
        state: &ExpertState,
        spec: &ExpertRecipeSpec,
        budget_ms: u64,
        allow_atm_extension: bool,
        speed_preference: SpeedPreferenceMode,
        collectible_goal_mode: CollectibleGoalMode,
        cancel_flag: Option<&AtomicBool>,
    ) -> AfterstateSolveOutput {
        let slot = &mut self.slots[slot_id.min(1)];
        let eff_spec = match collectible_goal_mode {
            CollectibleGoalMode::MultiTier => spec.clone(),
            CollectibleGoalMode::TopTier => {
                let mut s = spec.clone();
                if s.is_collectable && s.max_quality > 0 {
                    let q3 = s.effective_quality_tiers()[2];
                    s.quality_tiers = [q3, q3, q3];
                    s.utility_weights = UtilityWeights::hard_threshold();
                    s.target_quality = Some(q3);
                }
                s
            }
        };
        let tiers = eff_spec.effective_quality_tiers();
        let weights = eff_spec.effective_utility_weights();
        let goal_q = weights.effective_max_quality_goal(&eff_spec, tiers);
        let quality_met = goal_q == 0 || state.quality >= goal_q;
        let u_eff = match speed_preference.normalized() {
            SpeedPreferenceMode::Auto => {
                let (p_est, _) = estimate_recipe_hybrid_zero_shot(
                    &eff_spec,
                    HybridDutyAction::None,
                    0,
                    &model.value,
                );
                compute_auto_speed_pref_for_state(p_est, quality_met)
            }
            SpeedPreferenceMode::Manual(v) => v.clamp(0.0, 1.0),
        };
        let uw_arr = weights.as_array();
        let mut sig = 0xCBF2_9CE4_8422_2325u64;
        for v in [
            u64::from(eff_spec.recipe_level),
            u64::from(eff_spec.max_progress),
            u64::from(eff_spec.max_quality),
            u64::from(eff_spec.max_durability),
            u64::from(eff_spec.base_progress),
            u64::from(eff_spec.base_quality),
            u64::from(eff_spec.max_cp),
            u64::from(eff_spec.job_level),
            u64::from(eff_spec.recipe_job_level),
            u64::from(eff_spec.stellar_steady_hand_charges),
            u64::from(eff_spec.material_miracle_charges),
            u64::from(eff_spec.is_expert),
            u64::from(eff_spec.is_collectable),
            u64::from(eff_spec.specialist),
            u64::from(eff_spec.splendorous_good_bonus),
            u64::from(eff_spec.conditions.source_flag.unwrap_or(0)),
            u64::from(tiers[0]),
            u64::from(tiers[1]),
            u64::from(tiers[2]),
            u64::from(uw_arr[0].to_bits()),
            u64::from(uw_arr[1].to_bits()),
            u64::from(uw_arr[2].to_bits()),
            u64::from(uw_arr[3].to_bits()),
            std::ptr::from_ref(model) as u64,
        ] {
            sig ^= v;
            sig = sig.wrapping_mul(0x0000_0100_0000_01B3);
        }

        let need_static = !matches!(
            &slot.static_cache,
            Some(c) if c.spec_sig == sig && (c.u_eff - u_eff).abs() <= 0.01
        );
        if need_static {
            let v_ctx = AfterstateStaticContext::new(&eff_spec, tiers, weights, u_eff, false);
            let v_acc = model.value.prepare_static(&v_ctx);
            let pi_ctx = StaticFeatureContextV2::new(&eff_spec, tiers, weights, u_eff, false);
            let pi_acc = model.policy.prepare_static(&pi_ctx);
            slot.static_cache = Some(CachedStaticEntry {
                spec_sig: sig,
                u_eff,
                v_ctx,
                v_acc,
                pi_ctx,
                pi_acc,
            });
        }
        let sc = slot.static_cache.as_ref().expect("static cache ready");
        let _ = speed_pref_to_lambda(u_eff);

        slot.solver.config = AfterstateSearchConfig {
            mode: AfterstateSearchMode::HybridMcts,
            budget_ms: budget_ms.max(1),
            hybrid_c_puct: model.search_defaults.c_puct,
            hybrid_fpu_reduction: model.search_defaults.fpu_reduction,
            hybrid_root_1ply_blend: model.search_defaults.root_1ply_blend,
            hybrid_max_mix: model.search_defaults.max_mix,
            enable_tree_reuse: true,
            enable_adaptive_time: true,
            enable_closeout_cert: true,
            enable_cond_duel: false,
            enable_neyman_voi: false,
            step_cost_u: u_eff,
            horizon_rem: None,
            max_steps: DEFAULT_SEARCH_MAX_STEPS,
            ..AfterstateSearchConfig::default()
        };
        if !allow_atm_extension {
            // Keep bank at 0 so ATM can early-stop cleanly without exceeding the DualBox slice cap!
            slot.solver.set_time_bank_ms(0.0);
        }

        slot.solver
            .solve_hybrid_with_cancel_and_root_stats(
                &model.value,
                &model.policy,
                state,
                &eff_spec,
                &sc.v_ctx,
                &sc.v_acc,
                &sc.pi_ctx,
                &sc.pi_acc,
                cancel_flag,
            )
            .0
    }

    /// Execute one DualBox step comparing `rem_low` (`slot 0`, 35% budget) vs `rem_high`
    /// (`slot 1`, 65% budget + any unspent time banked by `slot 0` early-stop).
    ///
    /// Automatically collapses to full single-slot `budget_ms` with ATM extension when
    /// `duty_action == None`, `rem_low == rem_high`, `goal_already_met`, or `budget_ms <= 1`.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_dualbox_step(
        &mut self,
        state: &ExpertState,
        spec: &ExpertRecipeSpec,
        duty_action: HybridDutyAction,
        rem_low: u8,
        rem_high: u8,
        dualbox_tau: f32,
        chain_future_final_probs: Option<(f32, f32)>,
        model: &HybridV2Model,
        budget_ms: u64,
        speed_preference: SpeedPreferenceMode,
        collectible_goal_mode: CollectibleGoalMode,
        cancel_flag: Option<&AtomicBool>,
    ) -> HybridDualBoxSolveOutput {
        let lo = rem_low.min(rem_high);
        let hi = rem_high;
        let goal_q = spec
            .effective_utility_weights()
            .effective_max_quality_goal(spec, spec.effective_quality_tiers());
        let goal_already_met = goal_q == 0 || state.quality >= goal_q;

        if duty_action == HybridDutyAction::None || lo == hi || goal_already_met || budget_ms <= 1 {
            let b = if goal_already_met { lo } else { hi };
            let st_b = clone_state_with_hybrid_duty_charges(state, duty_action, b);
            let sp_b = clone_spec_with_hybrid_duty_charges(spec, duty_action, b);
            let out = self.solve_slot(
                0,
                model,
                &st_b,
                &sp_b,
                budget_ms,
                true,
                speed_preference,
                collectible_goal_mode,
                cancel_flag,
            );
            let u_eff = self.slots[0].solver.config.step_cost_u;
            return HybridDualBoxSolveOutput {
                output: afterstate_output_to_expert_output(&out, &st_b, &sp_b, u_eff),
                used_dual_box: false,
                chosen_charges: b,
                v_low: None,
                v_high: None,
                tree_reused: out.tree_reused,
            };
        }

        // Strict 35% / 65% split (e.g. 20ms -> 7ms + 13ms), donating slot-0 early-stop savings to slot 1!
        let step_t0 = Instant::now();
        let save_ms = (((budget_ms as f32) * DEFAULT_HYBRID_DUALBOX_SAVE_RATIO).round() as u64)
            .clamp(1, budget_ms.saturating_sub(1).max(1));

        let st_low = clone_state_with_hybrid_duty_charges(state, duty_action, lo);
        let sp_low = clone_spec_with_hybrid_duty_charges(spec, duty_action, lo);
        let raw_low = self.solve_slot(
            0,
            model,
            &st_low,
            &sp_low,
            save_ms,
            false,
            speed_preference,
            collectible_goal_mode,
            cancel_flag,
        );
        if cancel_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
            let out_low = afterstate_output_to_expert_output(
                &raw_low,
                &st_low,
                &sp_low,
                self.slots[0].solver.config.step_cost_u,
            );
            return HybridDualBoxSolveOutput {
                output: out_low,
                used_dual_box: false,
                chosen_charges: lo,
                v_low: None,
                v_high: None,
                tree_reused: raw_low.tree_reused,
            };
        }
        let elapsed_low_ms = step_t0.elapsed().as_millis() as u64;
        let spend_ms = budget_ms.saturating_sub(elapsed_low_ms).max(1);

        let st_high = clone_state_with_hybrid_duty_charges(state, duty_action, hi);
        let sp_high = clone_spec_with_hybrid_duty_charges(spec, duty_action, hi);
        let raw_high = self.solve_slot(
            1,
            model,
            &st_high,
            &sp_high,
            spend_ms,
            false,
            speed_preference,
            collectible_goal_mode,
            cancel_flag,
        );

        let out_low = afterstate_output_to_expert_output(
            &raw_low,
            &st_low,
            &sp_low,
            self.slots[0].solver.config.step_cost_u,
        );
        let out_high = afterstate_output_to_expert_output(
            &raw_high,
            &st_high,
            &sp_high,
            self.slots[1].solver.config.step_cost_u,
        );
        let total_sims = out_low.simulations.saturating_add(out_high.simulations);
        let total_ms = out_low.elapsed_ms.saturating_add(out_high.elapsed_ms);
        let total_us = out_low.elapsed_us.saturating_add(out_high.elapsed_us);
        let pick_high = decide_hybrid_dual_slot_choice(
            &out_low,
            &out_high,
            dualbox_tau,
            chain_future_final_probs,
        );
        let v_low = out_low.predicted_max_quality_prob.max(out_low.win_prob);
        let v_high = out_high.predicted_max_quality_prob.max(out_high.win_prob);

        let (mut chosen, chosen_charges, tree_reused) = if pick_high {
            (out_high, hi, raw_high.tree_reused)
        } else {
            (out_low, lo, raw_low.tree_reused)
        };
        chosen.simulations = total_sims;
        chosen.elapsed_ms = total_ms;
        chosen.elapsed_us = total_us;

        HybridDualBoxSolveOutput {
            output: chosen,
            used_dual_box: true,
            chosen_charges,
            v_low: Some(v_low),
            v_high: Some(v_high),
            tree_reused,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::features_v2_afterstate::AfterstateFeatureVersion;
    use crate::nnue_v2::{AfterstateActivation, NNUE_H2_DIM_V21};
    use craft_sim::{CrafterProfile, damaged_waterway_component_preset};

    fn make_dummy_bundle() -> Arc<HybridV2Model> {
        let value = AfterstateNnue::new_random_with_config(
            AfterstateFeatureVersion::V2_1,
            NNUE_H2_DIM_V21,
            AfterstateActivation::LeakyRelu,
            7001,
        );
        let policy = PiTiny::new_random(7002);
        let metadata =
            build_hybrid_metadata(PathBuf::new(), "dummy-v2.icxv".to_string(), &value, 0);
        Arc::new(HybridV2Model {
            value,
            policy,
            search_defaults: HybridSearchDefaults::default(),
            metadata,
        })
    }

    #[test]
    fn hybrid_zero_shot_calibration_and_dualbox_35_65_split_work_cleanly() {
        let bundle = make_dummy_bundle();
        let mut spec = damaged_waterway_component_preset(&CrafterProfile::default());
        spec.stellar_steady_hand_charges = 2;

        // 1) Zero-shot 1-ply calibration returns valid (prob, steps) and caches cleanly
        let mut pool = HybridDualBoxPool::new();
        let (f0, f1) = pool.calibrate_chain_final_probs(
            &spec,
            HybridDutyAction::StellarSteadyHand,
            false,
            &bundle,
        );
        assert!((0.0..=1.0).contains(&f0));
        assert!((0.0..=1.0).contains(&f1));

        // 2) DualBox active split (rem_low=0, rem_high=1) evaluates both slots within budget
        let st = ExpertState::initial(&spec);
        let res = pool.solve_dualbox_step(
            &st,
            &spec,
            HybridDutyAction::StellarSteadyHand,
            0,
            1,
            DEFAULT_HYBRID_DUALBOX_TAU,
            None,
            &bundle,
            10,
            SpeedPreferenceMode::Auto,
            CollectibleGoalMode::MultiTier,
            None,
        );
        assert!(res.used_dual_box);
        assert!(res.v_low.is_some() && res.v_high.is_some());
        assert!(!res.output.recommendations.is_empty());

        // 3) Single-slot collapse when rem_low == rem_high or goal already met
        let res_single = pool.solve_dualbox_step(
            &st,
            &spec,
            HybridDutyAction::StellarSteadyHand,
            1,
            1,
            DEFAULT_HYBRID_DUALBOX_TAU,
            None,
            &bundle,
            8,
            SpeedPreferenceMode::Manual(0.5),
            CollectibleGoalMode::MultiTier,
            None,
        );
        assert!(!res_single.used_dual_box);
        assert_eq!(res_single.chosen_charges, 1);

        let mut st_met = st;
        st_met.quality = spec.max_quality;
        let res_met = pool.solve_dualbox_step(
            &st_met,
            &spec,
            HybridDutyAction::StellarSteadyHand,
            0,
            2,
            DEFAULT_HYBRID_DUALBOX_TAU,
            None,
            &bundle,
            8,
            SpeedPreferenceMode::Auto,
            CollectibleGoalMode::MultiTier,
            None,
        );
        assert!(!res_met.used_dual_box);
        assert_eq!(res_met.chosen_charges, 0);
    }
}
