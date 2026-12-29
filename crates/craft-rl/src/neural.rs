use std::fs;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use serde::{Deserialize, Serialize};

use crate::features_v1::{CraftStateExtView, ICXV_FEATURE_DIM_V1, StaticFeatureContextV1};
use crate::icxv::{ICXV_ABI_VERSION_V1, ICXV_MAGIC};
use crate::model_v1::{IcxvModel, SIM_ACTION_COUNT};
use crate::solver::{PolicyValue, PolicyValueEvaluator};
use craft_sim::{CraftCondition, ExpertAction, ExpertRecipeSpec, ExpertSim, ExpertState};
pub use craft_sim::{
    UtilityWeights, effective_target_quality, ff14_hq_prob, terminal_winrate,
    unified_quality_utility, unified_terminal_reward,
};

/// `ExpertAction::ALL` 动作空间维数（38：35 核心 + 3 扩展动作）
pub const RL_NUM_ACTIONS: usize = craft_sim::EXPERT_ACTION_COUNT;

/// 制作状态球总数（4 标准 + 6 高难）
pub const RL_NUM_CONDITIONS: usize = 10;

/// 预计剩余步数归一化尺度（`expected_steps = sigmoid(logit) * 80.0`）
pub const EXPECTED_STEPS_SCALE: f32 = 80.0;

/// 步数成本汇率 λ 下限（对应 `u = 0.0` 极限稳健：每步约 0.05% 效用）
pub const STEP_COST_LAMBDA_MIN: f32 = 0.0005;

/// 对数线性步数成本倍率跨度（`λ_max / λ_min = 30.0`，故 `λ(1.0) = 0.015`）
pub const LAMBDA_RATIO: f32 = 30.0;

/// 步数成本汇率 λ 上限（对应 `u = 1.0` 极速省步：每步约 1.50% 效用）
pub const STEP_COST_LAMBDA_MAX: f32 = STEP_COST_LAMBDA_MIN * LAMBDA_RATIO;

/// 默认均衡步数条件化锚点（`u = 0.5 -> λ ≈ 0.00274`）
pub const DEFAULT_STEP_COST_U: f32 = 0.5;

/// 将稳健↔省步偏好 `u ∈ [0.0, 1.0]` 对数线性映射为步数成本汇率 `λ ∈ [0.0005, 0.015]`：
/// `λ(u) = 0.0005 * 30^u`
#[inline]
pub fn speed_pref_to_lambda(u: f32) -> f32 {
    let clamped = if u.is_finite() {
        u.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let ratio = STEP_COST_LAMBDA_MAX / STEP_COST_LAMBDA_MIN;
    STEP_COST_LAMBDA_MIN * ratio.powf(clamped)
}

/// 将步数成本汇率 `λ ∈ [0.0005, 0.015]` 逆映射为稳健↔省步偏好 `u ∈ [0.0, 1.0]`：
/// `u(λ) = clamp(ln(λ / 0.0005) / ln(30), 0, 1)`
#[inline]
pub fn lambda_to_speed_pref(lambda: f32) -> f32 {
    if !lambda.is_finite() || lambda <= STEP_COST_LAMBDA_MIN {
        return 0.0;
    }
    let ratio = STEP_COST_LAMBDA_MAX / STEP_COST_LAMBDA_MIN;
    ((lambda / STEP_COST_LAMBDA_MIN).ln() / ratio.ln()).clamp(0.0, 1.0)
}

const _: () = assert!(ExpertAction::ALL.len() == RL_NUM_ACTIONS);

/// 10 种状态球规范索引序
pub const CONDITION_ORDER: [CraftCondition; RL_NUM_CONDITIONS] = [
    CraftCondition::Normal,
    CraftCondition::Good,
    CraftCondition::Excellent,
    CraftCondition::Poor,
    CraftCondition::Centered,
    CraftCondition::Sturdy,
    CraftCondition::Pliant,
    CraftCondition::Malleable,
    CraftCondition::Primed,
    CraftCondition::GoodOmen,
];

/// 状态球规范下标 `[0..10)`（`ICXV abi=1` 10 维兼容映射：`Robust` 与 `Sturdy` 当步耐久物理完全一致，共享槽位 5）
#[inline]
pub const fn condition_index(cond: CraftCondition) -> usize {
    match cond {
        CraftCondition::Normal => 0,
        CraftCondition::Good => 1,
        CraftCondition::Excellent => 2,
        CraftCondition::Poor => 3,
        CraftCondition::Centered => 4,
        CraftCondition::Sturdy | CraftCondition::Robust => 5,
        CraftCondition::Pliant => 6,
        CraftCondition::Malleable => 7,
        CraftCondition::Primed => 8,
        CraftCondition::GoodOmen => 9,
    }
}

/// 动作规范下标 `[0..38)`，与 `ExpertAction::ALL` 严格一致
#[inline]
pub const fn action_index(action: ExpertAction) -> usize {
    match action {
        ExpertAction::MuscleMemory => 0,
        ExpertAction::Reflect => 1,
        ExpertAction::BasicSynthesis => 2,
        ExpertAction::CarefulSynthesis => 3,
        ExpertAction::Groundwork => 4,
        ExpertAction::RapidSynthesis => 5,
        ExpertAction::IntensiveSynthesis => 6,
        ExpertAction::PrudentSynthesis => 7,
        ExpertAction::BasicTouch => 8,
        ExpertAction::StandardTouch => 9,
        ExpertAction::AdvancedTouch => 10,
        ExpertAction::PrudentTouch => 11,
        ExpertAction::PreparatoryTouch => 12,
        ExpertAction::HastyTouch => 13,
        ExpertAction::DaringTouch => 14,
        ExpertAction::PreciseTouch => 15,
        ExpertAction::RefinedTouch => 16,
        ExpertAction::ByregotsBlessing => 17,
        ExpertAction::TrainedFinesse => 18,
        ExpertAction::DelicateSynthesis => 19,
        ExpertAction::Veneration => 20,
        ExpertAction::Innovation => 21,
        ExpertAction::GreatStrides => 22,
        ExpertAction::Manipulation => 23,
        ExpertAction::WasteNot => 24,
        ExpertAction::WasteNot2 => 25,
        ExpertAction::MasterMend => 26,
        ExpertAction::ImmaculateMend => 27,
        ExpertAction::Observe => 28,
        ExpertAction::TricksOfTheTrade => 29,
        ExpertAction::HeartAndSoul => 30,
        ExpertAction::CarefulObservation => 31,
        ExpertAction::TrainedPerfection => 32,
        ExpertAction::QuickInnovation => 33,
        ExpertAction::StellarSteadyHand => 34,
        ExpertAction::FinalAppraisal => 35,
        ExpertAction::TrainedEye => 36,
        ExpertAction::MaterialMiracle => 37,
    }
}

/// Checkpoint 头校验使用的稳定 ASCII 动作名
pub const fn action_canonical_name(action: ExpertAction) -> &'static str {
    action.canonical_name()
}

/// 终局参考奖励（`[0.0, 1.0]`）
#[inline]
pub fn rl_terminal_reward(state: &ExpertState, spec: &ExpertRecipeSpec) -> f32 {
    if !state.is_completed(spec) {
        return 0.0;
    }
    let q_target = effective_target_quality(spec);
    if q_target == 0 {
        return 1.0;
    }
    let q_ratio = (state.quality as f32 / q_target as f32).clamp(0.0, 1.0);
    let hit_bonus = if state.quality >= q_target { 0.30 } else { 0.0 };
    (0.02 + 0.68 * q_ratio * q_ratio * q_ratio + hit_bonus).min(1.0)
}

/// 编码归一化静态平稳球态分布 `p_cond in Delta^9`（11 态平稳边际映射到 10 维：`pi(Sturdy) + pi(Robust) -> slot 5`）
#[inline]
pub fn encode_condition_probs(spec: &ExpertRecipeSpec) -> [f32; RL_NUM_CONDITIONS] {
    let mut probs = [0.0f32; RL_NUM_CONDITIONS];
    let mut stat_buf = [(CraftCondition::Normal, 0.0f32); 11];
    let stat_len = spec.conditions.write_stationary_distribution(&mut stat_buf);
    let mut sum = 0.0f32;
    for &(cond, w) in &stat_buf[..stat_len] {
        let clamped = w.max(0.0);
        probs[condition_index(cond)] += clamped;
        sum += clamped;
    }
    if sum > 1e-6 {
        for p in &mut probs {
            *p /= sum;
        }
    } else {
        probs[condition_index(CraftCondition::Normal)] = 1.0;
    }
    probs
}

/// 从显式合法动作切片构建 38 维布尔掩码
#[inline]
pub fn mask_from_slice(legal_actions: &[ExpertAction]) -> [bool; RL_NUM_ACTIONS] {
    let mut mask = [false; RL_NUM_ACTIONS];
    for &act in legal_actions {
        mask[action_index(act)] = true;
    }
    mask
}

/// 从当前状态构建 38 维合法动作掩码
#[inline]
pub fn legal_action_mask(state: &ExpertState, spec: &ExpertRecipeSpec) -> [bool; RL_NUM_ACTIONS] {
    let mut mask = [false; RL_NUM_ACTIONS];
    for (i, &act) in ExpertAction::ALL.iter().enumerate() {
        mask[i] = ExpertSim::is_legal(state, spec, act);
    }
    mask
}

/// 对合法动作做数值稳定掩码 Softmax 与 Log-Softmax（非法动作概率为 `0.0`，对数概率为 `-inf`）
#[inline]
pub fn masked_log_softmax(
    logits: &[f32; RL_NUM_ACTIONS],
    mask: &[bool; RL_NUM_ACTIONS],
) -> ([f32; RL_NUM_ACTIONS], [f32; RL_NUM_ACTIONS]) {
    let mut max_l = f32::NEG_INFINITY;
    for i in 0..RL_NUM_ACTIONS {
        if mask[i] && logits[i].is_finite() && logits[i] > max_l {
            max_l = logits[i];
        }
    }
    let mut probs = [0.0f32; RL_NUM_ACTIONS];
    let mut log_probs = [f32::NEG_INFINITY; RL_NUM_ACTIONS];
    if !max_l.is_finite() {
        let legal_cnt = mask.iter().filter(|&&m| m).count();
        if legal_cnt > 0 {
            let u = 1.0 / legal_cnt as f32;
            let lu = u.ln();
            for i in 0..RL_NUM_ACTIONS {
                if mask[i] {
                    probs[i] = u;
                    log_probs[i] = lu;
                }
            }
        }
        return (probs, log_probs);
    }
    let mut sum_exp = 0.0f32;
    for i in 0..RL_NUM_ACTIONS {
        if mask[i] && logits[i].is_finite() {
            let e = (logits[i] - max_l).exp();
            probs[i] = e;
            sum_exp += e;
        }
    }
    if sum_exp > 0.0 {
        let inv = 1.0 / sum_exp;
        let log_z = max_l + sum_exp.ln();
        for i in 0..RL_NUM_ACTIONS {
            if mask[i] && logits[i].is_finite() {
                probs[i] *= inv;
                log_probs[i] = logits[i] - log_z;
            }
        }
    }
    (probs, log_probs)
}

/// 对合法动作做数值稳定掩码 Softmax（非法动作概率恒为 0）
#[inline]
pub fn masked_softmax(
    logits: &[f32; RL_NUM_ACTIONS],
    mask: &[bool; RL_NUM_ACTIONS],
) -> [f32; RL_NUM_ACTIONS] {
    masked_log_softmax(logits, mask).0
}

/// 神经网络完整价值头输出（包含期望效用、完工率、满品率与预计剩余步数）
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ValuePrediction {
    pub value: f32,
    pub p_complete: f32,
    pub p_full_quality: f32,
    pub expected_steps: Option<f32>,
}

pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

/// 已加载 RL 权重文件的元信息（用于 UI 展示和变更签名）
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RlModelMetadata {
    pub path: PathBuf,
    pub file_name: String,
    #[serde(default = "default_meta_version")]
    pub format_version: u32,
    #[serde(default = "default_meta_feature_dim")]
    pub feature_dim: usize,
    #[serde(default = "default_meta_num_actions")]
    pub num_actions: usize,
    #[serde(default = "default_meta_num_value_heads")]
    pub num_value_heads: usize,
    pub hidden_dim: usize,
    pub num_res_blocks: usize,
    pub num_params: usize,
    pub file_size_bytes: u64,
    pub modified_unix_ms: Option<u64>,
}

const fn default_meta_version() -> u32 {
    ICXV_ABI_VERSION_V1 as u32
}

const fn default_meta_feature_dim() -> usize {
    ICXV_FEATURE_DIM_V1
}

const fn default_meta_num_actions() -> usize {
    SIM_ACTION_COUNT
}

const fn default_meta_num_value_heads() -> usize {
    8
}

impl RlModelMetadata {
    /// 紧凑结构摘要（如 `ICXV v1 (128d/38a/8v) · H=192×3B · 509KB`）
    pub fn compact_summary(&self) -> String {
        let size_kb = self.file_size_bytes / 1024;
        format!(
            "ICXV v{} ({}d/{}a/{}v) · H={}×{}B · {}KB",
            self.format_version,
            self.feature_dim,
            self.num_actions,
            self.num_value_heads,
            self.hidden_dim,
            self.num_res_blocks,
            size_kb
        )
    }
}

/// 神经网络详细推理结果（包含合法动作先验、期望终局得分、完工率、满品率、可选期望品质比及预计剩余步数）
#[derive(Debug, Clone)]
pub struct NeuralEvalOutput {
    pub value: f32,
    pub completion_prob: f32,
    pub max_quality_prob: f32,
    pub q_ratio: Option<f32>,
    pub expected_steps: Option<f32>,
    pub priors: Vec<(ExpertAction, f32)>,
}

/// 纯 `ICXV abi=1` 神经网络权重容器
#[derive(Debug, Clone)]
pub enum RlModel {
    Icxv(IcxvModel),
}

impl RlModel {
    /// 加载并严格校验 `ICXV abi=1` 二进制权重（明确拒绝已废弃的旧 `EXPV` 文件）
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 4 {
            return Err("权重文件过短（不足 4 字节魔数）".to_string());
        }
        if bytes[..4] == ICXV_MAGIC {
            IcxvModel::from_bytes(bytes)
                .map(Self::Icxv)
                .map_err(|e| format!("ICXV v1 模型解析失败: {e}"))
        } else if &bytes[..4] == b"EXPV" {
            Err("检测到旧版 EXPV 权重，当前版本仅支持 ICXV v1 模型，请重新下载".to_string())
        } else {
            Err(format!("未知模型魔数: {:?}（仅支持 ICXV）", &bytes[..4]))
        }
    }

    #[inline]
    pub fn is_icxv(&self) -> bool {
        true
    }

    #[inline]
    pub fn as_icxv(&self) -> &IcxvModel {
        match self {
            Self::Icxv(m) => m,
        }
    }

    /// 原生 `ICXV` ABI 版本号（`1`）
    #[inline]
    pub fn format_version(&self) -> u32 {
        u32::from(self.as_icxv().header().abi_version)
    }

    #[inline]
    pub fn feature_dim(&self) -> usize {
        usize::from(self.as_icxv().header().feature_dim)
    }

    #[inline]
    pub fn num_actions(&self) -> usize {
        SIM_ACTION_COUNT
    }

    #[inline]
    pub fn num_value_heads(&self) -> usize {
        usize::from(self.as_icxv().header().num_value_logits)
    }

    #[inline]
    pub fn hidden_dim(&self) -> usize {
        usize::from(self.as_icxv().header().hidden_dim)
    }

    #[inline]
    pub fn num_res_blocks(&self) -> usize {
        usize::from(self.as_icxv().header().num_blocks)
    }

    #[inline]
    pub fn num_params(&self) -> usize {
        self.as_icxv().num_params()
    }
}

/// 实现 `PolicyValueEvaluator` 的纯 Rust `ICXV abi=1` 策略-价值神经网络评估器
#[derive(Debug, Clone)]
pub struct MlpPolicyValueEvaluator {
    model: RlModel,
    metadata: Option<RlModelMetadata>,
}

impl MlpPolicyValueEvaluator {
    pub fn from_icxv(model: IcxvModel, metadata: Option<RlModelMetadata>) -> Self {
        Self {
            model: RlModel::Icxv(model),
            metadata,
        }
    }

    pub fn from_rl_model(model: RlModel, metadata: Option<RlModelMetadata>) -> Self {
        Self { model, metadata }
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let model = RlModel::from_bytes(bytes)?;
        Ok(Self {
            model,
            metadata: None,
        })
    }

    pub fn load_from_file(path: &Path) -> Result<Self, String> {
        let bytes =
            fs::read(path).map_err(|e| format!("读取权重文件失败 ({}): {e}", path.display()))?;
        let model = RlModel::from_bytes(&bytes)?;
        let fs_meta = fs::metadata(path).ok();
        let modified_unix_ms = fs_meta
            .as_ref()
            .and_then(|m| m.modified().ok())
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_millis() as u64);
        let file_name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("craft-rl-v1.icxv")
            .to_string();
        let metadata = RlModelMetadata {
            path: path.to_path_buf(),
            file_name,
            format_version: model.format_version(),
            feature_dim: model.feature_dim(),
            num_actions: model.num_actions(),
            num_value_heads: model.num_value_heads(),
            hidden_dim: model.hidden_dim(),
            num_res_blocks: model.num_res_blocks(),
            num_params: model.num_params(),
            file_size_bytes: bytes.len() as u64,
            modified_unix_ms,
        };
        Ok(Self {
            model,
            metadata: Some(metadata),
        })
    }

    pub fn model(&self) -> &RlModel {
        &self.model
    }

    pub fn icxv_model(&self) -> &IcxvModel {
        self.model.as_icxv()
    }

    pub fn metadata(&self) -> Option<&RlModelMetadata> {
        self.metadata.as_ref()
    }

    /// 零分配快速原始推理（`ICXV` 128 维输入），返回 `(masked_probs, [U(s), P(complete), P(full_quality)])`
    #[inline]
    pub fn evaluate_raw(
        &self,
        features: &[f32],
        mask: &[bool; RL_NUM_ACTIONS],
    ) -> ([f32; RL_NUM_ACTIONS], [f32; 3]) {
        let m = self.model.as_icxv();
        let root_ctx = m.prepare_root_from_features(features);
        let out = m.infer_for_search(&root_ctx, features, mask);
        let mut probs = [0.0f32; RL_NUM_ACTIONS];
        for i in 0..RL_NUM_ACTIONS {
            let lp = out.policy_log_probs[i];
            if mask[i] && lp.is_finite() {
                probs[i] = lp.exp();
            }
        }
        (probs, [out.u_mean.clamp(0.0, 1.0), out.p_comp, out.p_full])
    }

    /// 零分配完整原始推理（含 `expected_steps`）
    #[inline]
    pub fn evaluate_raw_full(
        &self,
        features: &[f32],
        mask: &[bool; RL_NUM_ACTIONS],
    ) -> ([f32; RL_NUM_ACTIONS], ValuePrediction) {
        let m = self.model.as_icxv();
        let root_ctx = m.prepare_root_from_features(features);
        let out = m.infer_for_search(&root_ctx, features, mask);
        let mut probs = [0.0f32; RL_NUM_ACTIONS];
        for i in 0..RL_NUM_ACTIONS {
            let lp = out.policy_log_probs[i];
            if mask[i] && lp.is_finite() {
                probs[i] = lp.exp();
            }
        }
        (
            probs,
            ValuePrediction {
                value: out.u_mean.clamp(0.0, 1.0),
                p_complete: out.p_comp,
                p_full_quality: out.p_full,
                expected_steps: Some(out.steps_mean.max(0.0)),
            },
        )
    }

    /// 详细评估当前状态（指定稳健↔省步条件化偏好 `speed_pref_u ∈ [0, 1]` 与可选步数截断上限）
    pub fn evaluate_detailed_with_speed_and_horizon(
        &self,
        state: &ExpertState,
        spec: &ExpertRecipeSpec,
        legal_actions: &[ExpertAction],
        speed_pref_u: f32,
        max_steps_limit: Option<u16>,
    ) -> NeuralEvalOutput {
        if legal_actions.is_empty() {
            return NeuralEvalOutput {
                value: 0.0,
                completion_prob: 0.0,
                max_quality_prob: 0.0,
                q_ratio: None,
                expected_steps: None,
                priors: Vec::new(),
            };
        }
        let mask = mask_from_slice(legal_actions);
        let icxv = self.model.as_icxv();
        let horizon_rem = max_steps_limit.map(|lim| {
            let elapsed = state.step.saturating_sub(1);
            lim.saturating_sub(elapsed)
        });
        let feat_ctx = StaticFeatureContextV1::new(
            spec,
            spec.effective_quality_tiers(),
            spec.effective_utility_weights(),
            speed_pref_u,
            max_steps_limit.is_some(),
        );
        let root_ctx = icxv.prepare_root_from_features(feat_ctx.root_template());
        let features =
            feat_ctx.encode(CraftStateExtView::from_state(state).with_horizon(horizon_rem));
        let out = icxv.infer(&root_ctx, &features, &mask);
        let priors = legal_actions
            .iter()
            .map(|&act| {
                let lp = out.policy_log_probs[action_index(act)];
                (act, if lp.is_finite() { lp.exp() } else { 0.0 })
            })
            .collect();
        NeuralEvalOutput {
            value: out.u_mean.clamp(0.0, 1.0),
            completion_prob: out.p_comp.clamp(0.0, 1.0),
            max_quality_prob: out.p_full.clamp(0.0, 1.0),
            q_ratio: out.q_ratio.map(|x| x.clamp(0.0, 1.0)),
            expected_steps: Some(out.steps_mean.max(0.0)),
            priors,
        }
    }

    /// 详细评估当前状态（指定稳健↔省步条件化偏好 `speed_pref_u ∈ [0, 1]`）
    pub fn evaluate_detailed_with_speed(
        &self,
        state: &ExpertState,
        spec: &ExpertRecipeSpec,
        legal_actions: &[ExpertAction],
        speed_pref_u: f32,
    ) -> NeuralEvalOutput {
        self.evaluate_detailed_with_speed_and_horizon(
            state,
            spec,
            legal_actions,
            speed_pref_u,
            None,
        )
    }

    /// 详细评估当前状态（默认 `speed_pref_u = 0.0` 保守基准）
    pub fn evaluate_detailed(
        &self,
        state: &ExpertState,
        spec: &ExpertRecipeSpec,
        legal_actions: &[ExpertAction],
    ) -> NeuralEvalOutput {
        self.evaluate_detailed_with_speed(state, spec, legal_actions, 0.0)
    }
}

impl PolicyValueEvaluator for MlpPolicyValueEvaluator {
    fn evaluate(
        &self,
        state: &ExpertState,
        spec: &ExpertRecipeSpec,
        legal_actions: &[ExpertAction],
    ) -> PolicyValue {
        let out = self.evaluate_detailed(state, spec, legal_actions);
        PolicyValue {
            value: out.value,
            priors: out.priors,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rl_model_rejects_legacy_expv_magic_with_clear_message() {
        let err = RlModel::from_bytes(b"EXPV\x05\x00\x00\x00").unwrap_err();
        assert!(err.contains("EXPV"), "unexpected error: {err}");
        assert!(err.contains("ICXV"), "unexpected error: {err}");
    }

    #[test]
    fn metadata_compact_summary_formats_native_icxv_abi() {
        let meta = RlModelMetadata {
            path: PathBuf::from("craft-rl-v1.icxv"),
            file_name: "craft-rl-v1.icxv".to_string(),
            format_version: 1,
            feature_dim: 128,
            num_actions: 38,
            num_value_heads: 8,
            hidden_dim: 192,
            num_res_blocks: 3,
            num_params: 257_518,
            file_size_bytes: 522_032,
            modified_unix_ms: None,
        };
        assert_eq!(
            meta.compact_summary(),
            "ICXV v1 (128d/38a/8v) · H=192×3B · 509KB"
        );
    }

    #[test]
    fn speed_pref_and_lambda_roundtrip() {
        for &u in &[0.0f32, 0.25, 0.5, 0.75, 1.0] {
            let lam = speed_pref_to_lambda(u);
            let back = lambda_to_speed_pref(lam);
            assert!((back - u).abs() < 1e-5, "u={u} lam={lam} back={back}");
        }
    }
}
