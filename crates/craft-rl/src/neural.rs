use std::fs;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use serde::{Deserialize, Serialize};

use crate::features_v1::{CraftStateExtView, StaticFeatureContextV1};
use crate::icxv::ICXV_MAGIC;
use crate::model_v1::{IcxvModel, SIM_ACTION_COUNT};
use crate::simd_ops::{
    layer_norm_add_infer_simd, layer_norm_silu_infer_simd, linear_forward_vec,
    linear_forward_vec_aligned, sigmoid_scalar,
};
use crate::solver::{PolicyValue, PolicyValueEvaluator};
use craft_sim::{
    CraftCondition, ExpertAction, ExpertCombo, ExpertRecipeSpec, ExpertSim, ExpertState,
};
pub use craft_sim::{
    UtilityWeights, effective_target_quality, ff14_hq_prob, terminal_winrate,
    unified_quality_utility, unified_terminal_reward,
};

/// 旧版 `EXPV v1` 物理不变特征维数 `phi_v1(s_t, psi) in R^56`
pub const RL_FEATURE_DIM_V1: usize = 56;

/// 通用 `EXPV v2` 物理不变特征维数 `phi_v2(s_t, psi) in R^60`
/// （在 `[0..56]` 尾部追加 4 维统一效用权重 `w = [w_hq, w_1, w_2, w_3]`）
pub const RL_FEATURE_DIM_V2: usize = 60;

/// 通用 `EXPV v3` 物理不变特征维数 `phi_v3(s_t, psi) in R^62`
/// （在 `[0..60]` 尾部追加 `f[60] = splendorous_good_bonus`、`f[61] = steady_hand_charges / 3.0`）
pub const RL_FEATURE_DIM_V3: usize = 62;

/// 通用 `EXPV v4` 物理不变特征维数 `phi_v4(s_t, psi) in R^63`
/// （在 `[0..62]` 尾部追加 `f[62] = (steady_hand_left / 3.0).clamp(0.0, 1.0)`）
pub const RL_FEATURE_DIM_V4: usize = 63;

/// 条件化 `EXPV v5` 物理不变特征维数 `phi_v5(s_t, psi, u) in R^64`
/// （在 `[0..63]` 尾部追加 `f[63] = speed_pref_u.clamp(0.0, 1.0)`）
pub const RL_FEATURE_DIM_V5: usize = 64;

/// 当前默认编码特征维数（`EXPV v5` 64 维；`EXPV v1..v4` 推理时自动前向切片 `&features[..feature_dim]`）
pub const RL_FEATURE_DIM: usize = RL_FEATURE_DIM_V5;

/// 历史 `EXPV v1/v2/v3` 权重动作空间维数（不含 `StellarSteadyHand`）
pub const RL_ACTION_DIM_LEGACY: usize = 34;

/// `EXPV v4` 权重动作空间维数（含第 35 动作 `StellarSteadyHand`）
pub const RL_ACTION_DIM_V4: usize = 35;

/// `EXPV v5` 权重动作空间维数（含第 35 动作 `StellarSteadyHand`）
pub const RL_ACTION_DIM_V5: usize = 35;

/// `ExpertAction::ALL` 动作空间维数（38：35 核心 + 3 扩展动作）
pub const RL_NUM_ACTIONS: usize = craft_sim::EXPERT_ACTION_COUNT;

/// 制作状态球总数（4 标准 + 6 高难）
pub const RL_NUM_CONDITIONS: usize = 10;

/// 传统 `EXPV v1..v4` 三头价值输出维数：`[0] = V(s)`, `[1] = P(完工)`, `[2] = P(满品/达标品质)`
pub const RL_NUM_VALUE_HEADS: usize = 3;

/// 条件化 `EXPV v5` 四头价值输出维数：`[0] = U_raw(s)`, `[1] = P(完工)`, `[2] = P(满品/达标品质)`, `[3] = E_steps(s) / 80.0`
pub const RL_VALUE_HEADS_V5: usize = 4;

/// `EXPV v5` 第四头预计剩余步数归一化尺度（`expected_steps = sigmoid(head[3]) * 80.0`）
pub const EXPECTED_STEPS_SCALE: f32 = 80.0;

/// 步数成本汇率 λ 下限（对应 `u = 0.0` 极限稳健：每步约 0.05% 效用）
pub const STEP_COST_LAMBDA_MIN: f32 = 0.0005;

/// 对数线性步数成本倍率跨度（`λ_max / λ_min = 30.0`，故 `λ(1.0) = 0.015`）
pub const LAMBDA_RATIO: f32 = 30.0;

/// 步数成本汇率 λ 上限（对应 `u = 1.0` 极速省步：每步约 1.50% 效用）
pub const STEP_COST_LAMBDA_MAX: f32 = STEP_COST_LAMBDA_MIN * LAMBDA_RATIO;

/// 默认均衡步数条件化锚点（`u = 0.5 -> λ ≈ 0.00274`）
pub const DEFAULT_STEP_COST_U: f32 = 0.5;

/// 零堆分配栈上推理快速路径支持的最大隐藏宽度（兼容 H=128/192/256/384/512）
pub const RL_MAX_STACK_HIDDEN: usize = 512;

/// 动态堆缓冲兜底支持的最大隐藏宽度（兼容未来更大网络）
pub const RL_MAX_SUPPORTED_HIDDEN: usize = 2048;

/// `EXPV v1` 权重格式版本号（56 维输入 / 34 动作 / 3 价值头）
pub const WEIGHTS_FORMAT_VERSION_V1: u32 = 1;

/// `EXPV v2` 权重格式版本号（60 维通用输入 / 34 动作 / 3 价值头）
pub const WEIGHTS_FORMAT_VERSION_V2: u32 = 2;

/// `EXPV v3` 权重格式版本号（62 维通用输入 / 34 动作 / 3 价值头）
pub const WEIGHTS_FORMAT_VERSION_V3: u32 = 3;

/// `EXPV v4` 权重格式版本号（63 维通用输入 / 35 动作 / 3 价值头，含宇宙稳手剩余充能与剩余回合）
pub const WEIGHTS_FORMAT_VERSION_V4: u32 = 4;

/// `EXPV v5` 权重格式版本号（64 维条件化输入 / 35 动作 / 4 价值头，含 `U_raw + E_steps` 与 `λ` 步数汇率）
pub const WEIGHTS_FORMAT_VERSION_V5: u32 = 5;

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

#[cfg(test)]
const LAYER_NORM_EPS: f32 = 1e-5;
const WEIGHTS_MAGIC: [u8; 4] = *b"EXPV";
const MAX_RES_BLOCKS: usize = 32;

const _: () = assert!(ExpertAction::ALL.len() == RL_NUM_ACTIONS);

/// 10 种状态球规范索引序（`EXPV` 特征编码规范）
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

/// 状态球规范下标 `[0..10)`
#[inline]
pub const fn condition_index(cond: CraftCondition) -> usize {
    match cond {
        CraftCondition::Normal => 0,
        CraftCondition::Good => 1,
        CraftCondition::Excellent => 2,
        CraftCondition::Poor => 3,
        CraftCondition::Centered => 4,
        CraftCondition::Sturdy => 5,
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

/// 兼容 `EXPV v1` 的终局奖励（`[0.0, 1.0]`）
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

/// 编码归一化静态球态分布 `p_cond in Delta^9`
#[inline]
pub fn encode_condition_probs(spec: &ExpertRecipeSpec) -> [f32; RL_NUM_CONDITIONS] {
    let mut probs = [0.0f32; RL_NUM_CONDITIONS];
    let mut sum = 0.0f32;
    for &(cond, w) in &spec.conditions.entries {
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

/// 将 `(state, spec, quality_tiers, weights)` 编码为 `EXPV v2` 60 维特征向量 `phi_v2(s_t, psi)`：
/// - `[0..5]`   进展与三档品质剩余工量 + 参考品质规模（当 `w_hq > 1e-6` 时 `f[4] = max(max_quality, Q_max_tier) / B_Q / 40`）
/// - `[5..10]`  资源与余量（固定绝对物理尺度）
/// - `[10..24]` 7 个计时 Buff `(is_active, turns / max_turns)`
/// - `[24..35]` 离散触发 / 连击 / 限次标记
/// - `[35..45]` 当前状态球 one-hot（10 维）
/// - `[45..56]` 静态上下文：专精标志 + 静态球态分布（11 维）
/// - `[56..60]` 统一四维效用权重 `[w_hq, w_1, w_2, w_3]`
pub fn encode_features_v2(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    quality_tiers: [u32; 3],
    weights: UtilityWeights,
) -> [f32; RL_FEATURE_DIM_V2] {
    const INV_80: f32 = 1.0 / 80.0;
    const INV_800: f32 = 1.0 / 800.0;
    const INV_10: f32 = 0.1;
    const INV_8: f32 = 0.125;
    const INV_5: f32 = 0.2;
    const INV_4: f32 = 0.25;
    const INV_3: f32 = 1.0 / 3.0;

    let mut f = [0.0f32; RL_FEATURE_DIM_V2];

    let bp = spec.base_progress.max(1) as f32;
    let bq = spec.base_quality.max(1) as f32;
    let inv_bp_20 = 1.0 / (bp * 20.0);
    let inv_bq_40 = 1.0 / (bq * 40.0);

    // 1. 进展与品质（5 维）
    let rem_p = spec.max_progress.saturating_sub(state.progress) as f32;
    f[0] = rem_p * inv_bp_20;

    for (k, &tier_q) in quality_tiers.iter().enumerate() {
        let rem_q = tier_q.saturating_sub(state.quality) as f32;
        f[1 + k] = rem_q * inv_bq_40;
    }

    let tier_max = quality_tiers[0].max(quality_tiers[1]).max(quality_tiers[2]);
    let q_ref = if weights.w_hq > 1e-6 {
        spec.max_quality.max(tier_max)
    } else {
        tier_max
    };
    f[4] = (q_ref as f32) * inv_bq_40;

    // 2. 资源与余量（5 维，固定物理尺度）
    let eff_max_dur = spec.max_durability.max(state.durability);
    let eff_max_cp = spec.max_cp.max(state.cp);
    f[5] = f32::from(state.durability) * INV_80;
    f[6] = f32::from(eff_max_dur.saturating_sub(state.durability)) * INV_80;
    f[7] = f32::from(state.cp) * INV_800;
    f[8] = f32::from(eff_max_cp.saturating_sub(state.cp)) * INV_800;
    f[9] = f32::from(state.buffs.inner_quiet) * INV_10;

    // 3. 7 个计时 Buff：(is_active, turns * inv_max_turns)（14 维，保留跳过分支避免空槽写入）
    let b = &state.buffs;
    if b.muscle_memory > 0 {
        f[10] = 1.0;
        f[11] = f32::from(b.muscle_memory) * INV_5;
    }
    if b.veneration > 0 {
        f[12] = 1.0;
        f[13] = f32::from(b.veneration) * INV_4;
    }
    if b.innovation > 0 {
        f[14] = 1.0;
        f[15] = f32::from(b.innovation) * INV_4;
    }
    if b.great_strides > 0 {
        f[16] = 1.0;
        f[17] = f32::from(b.great_strides) * INV_3;
    }
    if b.waste_not > 0 {
        f[18] = 1.0;
        f[19] = f32::from(b.waste_not) * INV_8;
    }
    if b.manipulation > 0 {
        f[20] = 1.0;
        f[21] = f32::from(b.manipulation) * INV_8;
    }

    // 4. 离散触发 / 连击 / 限次标记（11 维）
    if state.step == 1 {
        f[24] = 1.0;
    }
    match b.combo {
        ExpertCombo::BasicTouch => f[25] = 1.0,
        ExpertCombo::StandardTouch => f[26] = 1.0,
        ExpertCombo::None => {}
    }
    // f[27] = 0.0 (Observed 预留槽位)
    if b.expedience {
        f[28] = 1.0;
    }
    if b.trained_perfection_active {
        f[29] = 1.0;
    }
    if !b.trained_perfection_available {
        f[30] = 1.0;
    }
    if b.heart_and_soul_active {
        f[31] = 1.0;
    }
    if !b.heart_and_soul_available {
        f[32] = 1.0;
    }
    if !b.quick_innovation_available {
        f[33] = 1.0;
    }
    if b.careful_observation_charges > 0 {
        f[34] = f32::from(b.careful_observation_charges) * INV_3;
    }

    // 5. 当前状态球 one-hot（10 维）
    f[35 + condition_index(state.condition)] = 1.0;

    // 6. 静态上下文（11 维）：专精标志 + 静态球态分布
    f[45] = if spec.specialist { 1.0 } else { 0.0 };
    let cond_probs = encode_condition_probs(spec);
    f[46..56].copy_from_slice(&cond_probs);

    // 7. 统一四维效用权重（4 维）：w = [w_hq, w_1, w_2, w_3]
    f[56] = weights.w_hq;
    f[57] = weights.w_tiers[0];
    f[58] = weights.w_tiers[1];
    f[59] = weights.w_tiers[2];

    f
}

/// 将 `(state, spec, quality_tiers, weights, stellar_steady_hand_charges)` 编码为 `EXPV v3` 62 维特征向量
pub fn encode_features_v3_with_charges(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    quality_tiers: [u32; 3],
    weights: UtilityWeights,
    stellar_steady_hand_charges: u8,
) -> [f32; RL_FEATURE_DIM_V3] {
    const INV_3: f32 = 1.0 / 3.0;
    let base = encode_features_v2(state, spec, quality_tiers, weights);
    let mut f = [0.0f32; RL_FEATURE_DIM_V3];
    f[..RL_FEATURE_DIM_V2].copy_from_slice(&base);
    f[60] = if spec.splendorous_good_bonus {
        1.0
    } else {
        0.0
    };
    f[61] = (f32::from(stellar_steady_hand_charges) * INV_3).clamp(0.0, 1.0);
    f
}

/// 将 `(state, spec, quality_tiers, weights)` 编码为 `EXPV v3` 62 维特征向量 `phi_v3(s_t, psi)`：
/// - `[0..60]` 复用 `encode_features_v2`
/// - `f[60]`   肝武 / 宇宙工具高品质 1.75× 标志 (`splendorous_good_bonus`)
/// - `f[61]`   宇宙稳手剩余次数归一化 `(steady_hand_charges / 3.0).clamp(0.0, 1.0)`
pub fn encode_features_v3(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    quality_tiers: [u32; 3],
    weights: UtilityWeights,
) -> [f32; RL_FEATURE_DIM_V3] {
    let charges = if state.steady_hand_charges > 0 {
        state.steady_hand_charges
    } else if state.step <= 1 {
        spec.stellar_steady_hand_charges
    } else {
        0
    };
    encode_features_v3_with_charges(state, spec, quality_tiers, weights, charges)
}

/// 将 `(state, spec, quality_tiers, weights)` 编码为与 `EXPV v4` 对齐的 63 维特征向量 `phi_v4(s_t, psi)`：
/// - `[0..60]` 复用 `encode_features_v2`
/// - `f[60]`   肝武 / 宇宙工具高品质 1.75× 标志 (`spec.splendorous_good_bonus`)
/// - `f[61]`   当前剩余宇宙稳手充能归一化 `(state.steady_hand_charges / 3.0).clamp(0.0, 1.0)`
/// - `f[62]`   当前宇宙稳手 Buff 剩余回合归一化 `(state.steady_hand_left / 3.0).clamp(0.0, 1.0)`
pub fn encode_features_v4(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    quality_tiers: [u32; 3],
    weights: UtilityWeights,
) -> [f32; RL_FEATURE_DIM_V4] {
    const INV_3: f32 = 1.0 / 3.0;
    let base = encode_features_v2(state, spec, quality_tiers, weights);
    let mut f = [0.0f32; RL_FEATURE_DIM_V4];
    f[..RL_FEATURE_DIM_V2].copy_from_slice(&base);
    f[60] = if spec.splendorous_good_bonus {
        1.0
    } else {
        0.0
    };
    if state.steady_hand_charges > 0 {
        f[61] = (f32::from(state.steady_hand_charges) * INV_3).clamp(0.0, 1.0);
    }
    if state.steady_hand_left > 0 {
        f[62] = (f32::from(state.steady_hand_left) * INV_3).clamp(0.0, 1.0);
    }
    f
}

/// 将 `(state, spec, quality_tiers, weights, speed_pref_u)` 编码为与 `EXPV v5` 对齐的 64 维条件化特征向量 `phi_v5`：
/// - `[0..63]` 复用 `encode_features_v4`
/// - `f[63]`   稳健↔省步速度偏好 `speed_pref_u.clamp(0.0, 1.0)`
pub fn encode_features_v5(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    quality_tiers: [u32; 3],
    weights: UtilityWeights,
    speed_pref_u: f32,
) -> [f32; RL_FEATURE_DIM_V5] {
    let base = encode_features_v4(state, spec, quality_tiers, weights);
    let mut f = [0.0f32; RL_FEATURE_DIM_V5];
    f[..RL_FEATURE_DIM_V4].copy_from_slice(&base);
    f[63] = if speed_pref_u.is_finite() {
        speed_pref_u.clamp(0.0, 1.0)
    } else {
        0.0
    };
    f
}

/// 兼容 `EXPV v1` 的 56 维特征编码（与 `encode_features_v2` 的 `[0..56]` 前缀逐位一致）
pub fn encode_features_v1(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    quality_tiers: [u32; 3],
) -> [f32; RL_FEATURE_DIM_V1] {
    let full = encode_features_v2(state, spec, quality_tiers, UtilityWeights::hard_threshold());
    let mut out = [0.0f32; RL_FEATURE_DIM_V1];
    out.copy_from_slice(&full[..RL_FEATURE_DIM_V1]);
    out
}

/// 将 `(state, spec, speed_pref_u)` 编码为 64 维条件化特征向量（旧 `v1..v4` 模型自动按前向切片兼容）
pub fn encode_features_with_speed(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    speed_pref_u: f32,
) -> [f32; RL_FEATURE_DIM] {
    let tiers = spec.effective_quality_tiers();
    let weights = spec.effective_utility_weights();
    encode_features_v5(state, spec, tiers, weights, speed_pref_u)
}

/// 将 `(state, spec)` 编码为 64 维通用物理不变特征向量（默认 `speed_pref_u = 0.0` 保守基准）
pub fn encode_features(state: &ExpertState, spec: &ExpertRecipeSpec) -> [f32; RL_FEATURE_DIM] {
    encode_features_with_speed(state, spec, 0.0)
}

/// 带显式 3 档品质门槛 `(Q_1, Q_2, Q_3)` 的 64 维特征编码（默认 `speed_pref_u = 0.0`）
pub fn encode_features_with_tiers(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    quality_tiers: [u32; 3],
) -> [f32; RL_FEATURE_DIM] {
    let weights = if quality_tiers[2] == 0 {
        UtilityWeights::pure_completion()
    } else if quality_tiers[0] < quality_tiers[2] {
        UtilityWeights::multi_tier(0.25, 0.30, 0.45)
    } else {
        UtilityWeights::default_for_spec(spec)
    };
    encode_features_v5(state, spec, quality_tiers, weights, 0.0)
}

/// 预计算的配方 / 效用权重 / 速度偏好静态特征模板：
/// 在单次 PUCT 搜索入口构建一次，展开数百上千个叶子节点时仅写入动态状态字段，
/// 使用预计算倒数乘法并保留 `if buff > 0` 跳过分支，消除重复除法与静态切片计算。
#[derive(Debug, Clone, Copy)]
pub struct StaticFeatureContext {
    template: [f32; RL_FEATURE_DIM_V5],
    inv_bp_20: f32,
    inv_bq_40: f32,
    max_progress: u32,
    quality_tiers: [u32; 3],
    max_durability: u16,
    max_cp: u16,
}

impl StaticFeatureContext {
    #[inline]
    pub fn new(
        spec: &ExpertRecipeSpec,
        quality_tiers: [u32; 3],
        weights: UtilityWeights,
        speed_pref_u: f32,
    ) -> Self {
        let mut template = [0.0f32; RL_FEATURE_DIM_V5];
        let bp = spec.base_progress.max(1) as f32;
        let bq = spec.base_quality.max(1) as f32;
        let inv_bp_20 = 1.0 / (bp * 20.0);
        let inv_bq_40 = 1.0 / (bq * 40.0);

        let tier_max = quality_tiers[0].max(quality_tiers[1]).max(quality_tiers[2]);
        let q_ref = if weights.w_hq > 1e-6 {
            spec.max_quality.max(tier_max)
        } else {
            tier_max
        };
        template[4] = (q_ref as f32) * inv_bq_40;

        template[45] = if spec.specialist { 1.0 } else { 0.0 };
        let cond_probs = encode_condition_probs(spec);
        template[46..56].copy_from_slice(&cond_probs);
        template[56] = weights.w_hq;
        template[57] = weights.w_tiers[0];
        template[58] = weights.w_tiers[1];
        template[59] = weights.w_tiers[2];
        template[60] = if spec.splendorous_good_bonus {
            1.0
        } else {
            0.0
        };
        template[63] = if speed_pref_u.is_finite() {
            speed_pref_u.clamp(0.0, 1.0)
        } else {
            0.0
        };

        Self {
            template,
            inv_bp_20,
            inv_bq_40,
            max_progress: spec.max_progress,
            quality_tiers,
            max_durability: spec.max_durability,
            max_cp: spec.max_cp,
        }
    }

    #[inline]
    pub fn from_spec(spec: &ExpertRecipeSpec, speed_pref_u: f32) -> Self {
        Self::new(
            spec,
            spec.effective_quality_tiers(),
            spec.effective_utility_weights(),
            speed_pref_u,
        )
    }

    /// 编码动态 `ExpertState` 为 64 维特征向量（与 `encode_features_v5` 逐位等价，旧 `v1..v4` 模型前向自动切片）
    #[inline]
    pub fn encode(&self, state: &ExpertState) -> [f32; RL_FEATURE_DIM_V5] {
        const INV_80: f32 = 1.0 / 80.0;
        const INV_800: f32 = 1.0 / 800.0;
        const INV_10: f32 = 0.1;
        const INV_8: f32 = 0.125;
        const INV_5: f32 = 0.2;
        const INV_4: f32 = 0.25;
        const INV_3: f32 = 1.0 / 3.0;

        let mut f = self.template;

        let rem_p = self.max_progress.saturating_sub(state.progress) as f32;
        f[0] = rem_p * self.inv_bp_20;
        f[1] = (self.quality_tiers[0].saturating_sub(state.quality) as f32) * self.inv_bq_40;
        f[2] = (self.quality_tiers[1].saturating_sub(state.quality) as f32) * self.inv_bq_40;
        f[3] = (self.quality_tiers[2].saturating_sub(state.quality) as f32) * self.inv_bq_40;

        let eff_max_dur = self.max_durability.max(state.durability);
        let eff_max_cp = self.max_cp.max(state.cp);
        f[5] = f32::from(state.durability) * INV_80;
        f[6] = f32::from(eff_max_dur.saturating_sub(state.durability)) * INV_80;
        f[7] = f32::from(state.cp) * INV_800;
        f[8] = f32::from(eff_max_cp.saturating_sub(state.cp)) * INV_800;
        f[9] = f32::from(state.buffs.inner_quiet) * INV_10;

        let b = &state.buffs;
        if b.muscle_memory > 0 {
            f[10] = 1.0;
            f[11] = f32::from(b.muscle_memory) * INV_5;
        }
        if b.veneration > 0 {
            f[12] = 1.0;
            f[13] = f32::from(b.veneration) * INV_4;
        }
        if b.innovation > 0 {
            f[14] = 1.0;
            f[15] = f32::from(b.innovation) * INV_4;
        }
        if b.great_strides > 0 {
            f[16] = 1.0;
            f[17] = f32::from(b.great_strides) * INV_3;
        }
        if b.waste_not > 0 {
            f[18] = 1.0;
            f[19] = f32::from(b.waste_not) * INV_8;
        }
        if b.manipulation > 0 {
            f[20] = 1.0;
            f[21] = f32::from(b.manipulation) * INV_8;
        }

        if state.step == 1 {
            f[24] = 1.0;
        }
        match b.combo {
            ExpertCombo::BasicTouch => f[25] = 1.0,
            ExpertCombo::StandardTouch => f[26] = 1.0,
            ExpertCombo::None => {}
        }
        if b.expedience {
            f[28] = 1.0;
        }
        if b.trained_perfection_active {
            f[29] = 1.0;
        }
        if !b.trained_perfection_available {
            f[30] = 1.0;
        }
        if b.heart_and_soul_active {
            f[31] = 1.0;
        }
        if !b.heart_and_soul_available {
            f[32] = 1.0;
        }
        if !b.quick_innovation_available {
            f[33] = 1.0;
        }
        if b.careful_observation_charges > 0 {
            f[34] = f32::from(b.careful_observation_charges) * INV_3;
        }

        f[35 + condition_index(state.condition)] = 1.0;

        if state.steady_hand_charges > 0 {
            f[61] = (f32::from(state.steady_hand_charges) * INV_3).clamp(0.0, 1.0);
        }
        if state.steady_hand_left > 0 {
            f[62] = (f32::from(state.steady_hand_left) * INV_3).clamp(0.0, 1.0);
        }

        f
    }
}

/// 从显式合法动作切片构建 35 维布尔掩码
#[inline]
pub fn mask_from_slice(legal_actions: &[ExpertAction]) -> [bool; RL_NUM_ACTIONS] {
    let mut mask = [false; RL_NUM_ACTIONS];
    for &act in legal_actions {
        mask[action_index(act)] = true;
    }
    mask
}

/// 从当前状态构建 34 维合法动作掩码
#[inline]
pub fn legal_action_mask(state: &ExpertState, spec: &ExpertRecipeSpec) -> [bool; RL_NUM_ACTIONS] {
    let mut mask = [false; RL_NUM_ACTIONS];
    for (i, &act) in ExpertAction::ALL.iter().enumerate() {
        mask[i] = ExpertSim::is_legal(state, spec, act);
    }
    mask
}

#[cfg(test)]
#[inline]
fn apply_silu_scalar(input: &[f32], output: &mut [f32]) {
    for (o, &x) in output.iter_mut().zip(input.iter()) {
        *o = x * sigmoid_scalar(x);
    }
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

#[derive(Debug, Clone)]
struct LinearLayer {
    in_dim: usize,
    padded_in_dim: usize,
    out_dim: usize,
    weight: Vec<f32>,
    /// 当 `in_dim % 16 != 0`（如 `EXPV v1..v4` 的 `56/60/62/63` 或非 16 倍数隐藏层）时，
    /// 在加载期一次性构造的 16 宽零填充行对齐权重视图（不改变磁盘 `EXPV` 格式与 `to_bytes()` 往返字节）。
    weight_padded: Vec<f32>,
    bias: Vec<f32>,
}

impl LinearLayer {
    fn zeros(in_dim: usize, out_dim: usize) -> Self {
        let padded_in_dim = in_dim.div_ceil(16) * 16;
        let weight_padded = if padded_in_dim == in_dim {
            Vec::new()
        } else {
            vec![0.0; padded_in_dim * out_dim]
        };
        Self {
            in_dim,
            padded_in_dim,
            out_dim,
            weight: vec![0.0; in_dim * out_dim],
            weight_padded,
            bias: vec![0.0; out_dim],
        }
    }

    fn rebuild_simd_view(&mut self) {
        if self.padded_in_dim == self.in_dim {
            self.weight_padded.clear();
            return;
        }
        self.weight_padded
            .resize(self.padded_in_dim * self.out_dim, 0.0);
        self.weight_padded.fill(0.0);
        for o in 0..self.out_dim {
            let src = &self.weight[o * self.in_dim..(o + 1) * self.in_dim];
            let dst = &mut self.weight_padded
                [o * self.padded_in_dim..o * self.padded_in_dim + self.in_dim];
            dst.copy_from_slice(src);
        }
    }

    fn num_params(&self) -> usize {
        self.weight.len() + self.bias.len()
    }

    #[inline]
    fn forward(&self, input: &[f32], output: &mut [f32]) {
        debug_assert_eq!(input.len(), self.in_dim);
        debug_assert_eq!(output.len(), self.out_dim);
        if self.padded_in_dim == self.in_dim {
            linear_forward_vec_aligned(
                &self.weight,
                &self.bias,
                input,
                output,
                self.in_dim,
                self.out_dim,
            );
        } else if self.padded_in_dim <= RL_MAX_STACK_HIDDEN {
            let mut x_pad = [0.0f32; RL_MAX_STACK_HIDDEN];
            x_pad[..self.in_dim].copy_from_slice(input);
            linear_forward_vec_aligned(
                &self.weight_padded,
                &self.bias,
                &x_pad[..self.padded_in_dim],
                output,
                self.padded_in_dim,
                self.out_dim,
            );
        } else {
            linear_forward_vec(
                &self.weight,
                &self.bias,
                input,
                output,
                self.in_dim,
                self.out_dim,
            );
        }
    }

    #[cfg(test)]
    #[inline]
    fn forward_scalar(&self, input: &[f32], output: &mut [f32]) {
        debug_assert_eq!(input.len(), self.in_dim);
        debug_assert_eq!(output.len(), self.out_dim);
        for (o, out_val) in output.iter_mut().enumerate() {
            let row = &self.weight[o * self.in_dim..(o + 1) * self.in_dim];
            let mut acc = self.bias[o];
            for (w, x) in row.iter().zip(input.iter()) {
                acc += w * x;
            }
            *out_val = acc;
        }
    }
}

#[derive(Debug, Clone)]
struct LayerNorm {
    #[cfg(test)]
    dim: usize,
    gamma: Vec<f32>,
    beta: Vec<f32>,
}

impl LayerNorm {
    fn zeros(dim: usize) -> Self {
        Self {
            #[cfg(test)]
            dim,
            gamma: vec![0.0; dim],
            beta: vec![0.0; dim],
        }
    }

    fn num_params(&self) -> usize {
        self.gamma.len() + self.beta.len()
    }

    #[cfg(test)]
    #[inline]
    fn forward_infer_scalar(&self, input: &[f32], output: &mut [f32]) {
        debug_assert_eq!(input.len(), self.dim);
        debug_assert_eq!(output.len(), self.dim);
        let inv_n = 1.0 / self.dim as f32;
        let mut mean = 0.0f32;
        for &x in input {
            mean += x;
        }
        mean *= inv_n;
        let mut var = 0.0f32;
        for &x in input {
            let d = x - mean;
            var += d * d;
        }
        var *= inv_n;
        let inv_std = (var + LAYER_NORM_EPS).sqrt().recip();
        for i in 0..self.dim {
            let x_hat = (input[i] - mean) * inv_std;
            output[i] = self.gamma[i] * x_hat + self.beta[i];
        }
    }
}

#[derive(Debug, Clone)]
struct ResBlock {
    linear1: LinearLayer,
    ln1: LayerNorm,
    linear2: LinearLayer,
    ln2: LayerNorm,
}

impl ResBlock {
    fn zeros(hidden_dim: usize) -> Self {
        Self {
            linear1: LinearLayer::zeros(hidden_dim, hidden_dim),
            ln1: LayerNorm::zeros(hidden_dim),
            linear2: LinearLayer::zeros(hidden_dim, hidden_dim),
            ln2: LayerNorm::zeros(hidden_dim),
        }
    }

    fn num_params(&self) -> usize {
        self.linear1.num_params()
            + self.ln1.num_params()
            + self.linear2.num_params()
            + self.ln2.num_params()
    }
}

/// 价值头统一推理输出（兼容 3 头 `EXPV v1..v4` 与 4 头 `EXPV v5`）：
/// - `EXPV v5`（4 头）：`value = head[0]` (`U_raw`)、`p_complete = head[1]`、`p_full_quality = head[2]`、`expected_steps = Some(head[3] * 80.0)`
/// - `EXPV v1..v4`（3 头）：`expected_steps = None`
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ValuePrediction {
    pub value: f32,
    pub p_complete: f32,
    pub p_full_quality: f32,
    pub expected_steps: Option<f32>,
}

/// 纯 Rust 残差 MLP 策略-价值网络（动态适配 `EXPV v1` 56d/34a/3h、`v2` 60d/34a/3h、`v3` 62d/34a/3h、`v4` 63d/35a/3h、`v5` 64d/35a/4h 以及任意 `hidden_dim` / `num_res_blocks`）
#[derive(Debug, Clone)]
pub struct ResMlpModel {
    version: u32,
    feature_dim: usize,
    num_actions: usize,
    num_value_heads: usize,
    hidden_dim: usize,
    stem_linear: LinearLayer,
    stem_ln: LayerNorm,
    blocks: Vec<ResBlock>,
    head_ln: LayerNorm,
    policy_head: LinearLayer,
    value_head: LinearLayer,
}

impl ResMlpModel {
    /// 构造默认 `EXPV v5`（64 维 / 35 动作 / 4 价值头）的零权重模型（用于测试与自描述格式往返验证）
    pub fn zeros(hidden_dim: usize, num_blocks: usize) -> Self {
        Self::zeros_with_version(WEIGHTS_FORMAT_VERSION_V5, hidden_dim, num_blocks)
    }

    /// 按指定格式版本构造零权重模型（`v1`->56d/34a/3h、`v2`->60d/34a/3h、`v3`->62d/34a/3h、`v4`->63d/35a/3h、`v5`->64d/35a/4h）
    pub fn zeros_with_version(version: u32, hidden_dim: usize, num_blocks: usize) -> Self {
        let (feature_dim, num_actions, num_value_heads) = match version {
            WEIGHTS_FORMAT_VERSION_V1 => {
                (RL_FEATURE_DIM_V1, RL_ACTION_DIM_LEGACY, RL_NUM_VALUE_HEADS)
            }
            WEIGHTS_FORMAT_VERSION_V2 => {
                (RL_FEATURE_DIM_V2, RL_ACTION_DIM_LEGACY, RL_NUM_VALUE_HEADS)
            }
            WEIGHTS_FORMAT_VERSION_V3 => {
                (RL_FEATURE_DIM_V3, RL_ACTION_DIM_LEGACY, RL_NUM_VALUE_HEADS)
            }
            WEIGHTS_FORMAT_VERSION_V4 => (RL_FEATURE_DIM_V4, RL_ACTION_DIM_V4, RL_NUM_VALUE_HEADS),
            WEIGHTS_FORMAT_VERSION_V5 => (RL_FEATURE_DIM_V5, RL_ACTION_DIM_V5, RL_VALUE_HEADS_V5),
            _ => panic!("unsupported EXPV format version {version} (expected 1, 2, 3, 4, or 5)"),
        };
        assert!((1..=RL_MAX_SUPPORTED_HIDDEN).contains(&hidden_dim));
        assert!(num_blocks <= MAX_RES_BLOCKS);
        let mut stem_ln = LayerNorm::zeros(hidden_dim);
        stem_ln.gamma.fill(1.0);
        let mut head_ln = LayerNorm::zeros(hidden_dim);
        head_ln.gamma.fill(1.0);
        let blocks = (0..num_blocks)
            .map(|_| {
                let mut b = ResBlock::zeros(hidden_dim);
                b.ln1.gamma.fill(1.0);
                b.ln2.gamma.fill(1.0);
                b
            })
            .collect();
        Self {
            version,
            feature_dim,
            num_actions,
            num_value_heads,
            hidden_dim,
            stem_linear: LinearLayer::zeros(feature_dim, hidden_dim),
            stem_ln,
            blocks,
            head_ln,
            policy_head: LinearLayer::zeros(hidden_dim, num_actions),
            value_head: LinearLayer::zeros(hidden_dim, num_value_heads),
        }
    }

    pub fn format_version(&self) -> u32 {
        self.version
    }

    pub fn feature_dim(&self) -> usize {
        self.feature_dim
    }

    pub fn num_actions(&self) -> usize {
        self.num_actions
    }

    pub fn num_value_heads(&self) -> usize {
        self.num_value_heads
    }

    pub fn is_universal_v2(&self) -> bool {
        self.version >= WEIGHTS_FORMAT_VERSION_V2 && self.feature_dim >= RL_FEATURE_DIM_V2
    }

    /// 是否为 `EXPV v5` 条件化 4 头模型（`U_raw + E_steps` 双不打折头 + 64 维 `u` 条件化输入）
    pub fn is_conditioned_v5(&self) -> bool {
        self.version >= WEIGHTS_FORMAT_VERSION_V5
            && self.num_value_heads >= RL_VALUE_HEADS_V5
            && self.feature_dim >= RL_FEATURE_DIM_V5
    }

    pub fn hidden_dim(&self) -> usize {
        self.hidden_dim
    }

    pub fn num_res_blocks(&self) -> usize {
        self.blocks.len()
    }

    pub fn num_params(&self) -> usize {
        self.stem_linear.num_params()
            + self.stem_ln.num_params()
            + self.blocks.iter().map(ResBlock::num_params).sum::<usize>()
            + self.head_ln.num_params()
            + self.policy_head.num_params()
            + self.value_head.num_params()
    }

    fn visit_params<F>(&self, mut f: F)
    where
        F: FnMut(&[f32]),
    {
        f(&self.stem_linear.weight);
        f(&self.stem_linear.bias);
        f(&self.stem_ln.gamma);
        f(&self.stem_ln.beta);
        for b in &self.blocks {
            f(&b.linear1.weight);
            f(&b.linear1.bias);
            f(&b.ln1.gamma);
            f(&b.ln1.beta);
            f(&b.linear2.weight);
            f(&b.linear2.bias);
            f(&b.ln2.gamma);
            f(&b.ln2.beta);
        }
        f(&self.head_ln.gamma);
        f(&self.head_ln.beta);
        f(&self.policy_head.weight);
        f(&self.policy_head.bias);
        f(&self.value_head.weight);
        f(&self.value_head.bias);
    }

    fn visit_params_mut<F>(&mut self, mut f: F)
    where
        F: FnMut(&mut [f32]),
    {
        f(&mut self.stem_linear.weight);
        f(&mut self.stem_linear.bias);
        f(&mut self.stem_ln.gamma);
        f(&mut self.stem_ln.beta);
        for b in &mut self.blocks {
            f(&mut b.linear1.weight);
            f(&mut b.linear1.bias);
            f(&mut b.ln1.gamma);
            f(&mut b.ln1.beta);
            f(&mut b.linear2.weight);
            f(&mut b.linear2.bias);
            f(&mut b.ln2.gamma);
            f(&mut b.ln2.beta);
        }
        f(&mut self.head_ln.gamma);
        f(&mut self.head_ln.beta);
        f(&mut self.policy_head.weight);
        f(&mut self.policy_head.bias);
        f(&mut self.value_head.weight);
        f(&mut self.value_head.bias);
    }

    /// 序列化为标准 `EXPV` 二进制 checkpoint（自动写出 `v1..v5`）
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.num_params() * 4 + 1024);
        out.extend_from_slice(&WEIGHTS_MAGIC);
        out.extend_from_slice(&self.version.to_le_bytes());
        out.extend_from_slice(&(self.feature_dim as u32).to_le_bytes());
        out.extend_from_slice(&(self.hidden_dim as u32).to_le_bytes());
        out.extend_from_slice(&(self.blocks.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.num_actions as u32).to_le_bytes());
        out.extend_from_slice(&(self.num_value_heads as u32).to_le_bytes());

        let action_csv = canonical_action_list_csv(self.num_actions);
        out.extend_from_slice(&(action_csv.len() as u32).to_le_bytes());
        out.extend_from_slice(action_csv.as_bytes());

        self.visit_params(|slice| {
            for &v in slice {
                out.extend_from_slice(&v.to_le_bytes());
            }
        });

        let checksum = fnv1a_64(&out);
        out.extend_from_slice(&checksum.to_le_bytes());
        out
    }

    /// 严格校验并反序列化 `EXPV` 二进制 checkpoint（同时支持 `v1/56d/34a`、`v2/60d/34a`、`v3/62d/34a` 与 `v4/63d/35a`）
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 40 {
            return Err("权重文件过短，疑似写入未完成或已损坏".to_string());
        }
        let payload = &bytes[..bytes.len() - 8];
        let expected_crc = u64::from_le_bytes(
            bytes[bytes.len() - 8..]
                .try_into()
                .map_err(|_| "校验和切片异常".to_string())?,
        );
        let actual_crc = fnv1a_64(payload);
        if expected_crc != actual_crc {
            return Err(format!(
                "权重校验和不匹配（期望 {expected_crc:#x}，实际 {actual_crc:#x}）"
            ));
        }

        let mut cur = 0usize;
        let read_u32 = |pos: &mut usize| -> Result<u32, String> {
            if *pos + 4 > payload.len() {
                return Err("读取头部字段时意外到达文件末尾".to_string());
            }
            let v = u32::from_le_bytes(
                payload[*pos..*pos + 4]
                    .try_into()
                    .map_err(|_| "u32 转换失败".to_string())?,
            );
            *pos += 4;
            Ok(v)
        };

        if payload[0..4] != WEIGHTS_MAGIC {
            return Err("无效权重文件魔数（期望 EXPV）".to_string());
        }
        cur += 4;

        let version = read_u32(&mut cur)?;
        let feature_dim = read_u32(&mut cur)? as usize;
        let hidden_dim = read_u32(&mut cur)? as usize;
        let num_blocks = read_u32(&mut cur)? as usize;
        let num_actions = read_u32(&mut cur)? as usize;
        let num_value_heads = read_u32(&mut cur)? as usize;

        match (version, feature_dim, num_actions, num_value_heads) {
            (
                WEIGHTS_FORMAT_VERSION_V1,
                RL_FEATURE_DIM_V1,
                RL_ACTION_DIM_LEGACY,
                RL_NUM_VALUE_HEADS,
            )
            | (
                WEIGHTS_FORMAT_VERSION_V2,
                RL_FEATURE_DIM_V2,
                RL_ACTION_DIM_LEGACY,
                RL_NUM_VALUE_HEADS,
            )
            | (
                WEIGHTS_FORMAT_VERSION_V3,
                RL_FEATURE_DIM_V3,
                RL_ACTION_DIM_LEGACY,
                RL_NUM_VALUE_HEADS,
            )
            | (
                WEIGHTS_FORMAT_VERSION_V4,
                RL_FEATURE_DIM_V4,
                RL_ACTION_DIM_V4,
                RL_NUM_VALUE_HEADS,
            )
            | (WEIGHTS_FORMAT_VERSION_V5, RL_FEATURE_DIM_V5, RL_ACTION_DIM_V5, RL_VALUE_HEADS_V5) =>
                {}
            _ => {
                return Err(format!(
                    "不支持的权重格式/维数：v{version}, feature_dim={feature_dim}, num_actions={num_actions}, num_value_heads={num_value_heads}（支持 v1:56/34/3、v2:60/34/3、v3:62/34/3、v4:63/35/3 或 v5:64/35/4）"
                ));
            }
        }
        if hidden_dim == 0 || hidden_dim > RL_MAX_SUPPORTED_HIDDEN {
            return Err(format!(
                "不支持的隐藏层宽度 {hidden_dim}（允许 1..={RL_MAX_SUPPORTED_HIDDEN}）"
            ));
        }
        if num_blocks > MAX_RES_BLOCKS {
            return Err(format!("残差块数量 {num_blocks} 超出上限 {MAX_RES_BLOCKS}"));
        }

        let csv_len = read_u32(&mut cur)? as usize;
        if cur + csv_len > payload.len() {
            return Err("动作表长度越界".to_string());
        }
        let file_csv = std::str::from_utf8(&payload[cur..cur + csv_len])
            .map_err(|e| format!("动作表 UTF-8 解码失败: {e}"))?;
        cur += csv_len;
        let expected_csv = canonical_action_list_csv(num_actions);
        if file_csv != expected_csv {
            return Err("权重动作表与 ExpertAction::ALL 不一致".to_string());
        }

        let mut model = Self {
            version,
            feature_dim,
            num_actions,
            num_value_heads,
            hidden_dim,
            stem_linear: LinearLayer::zeros(feature_dim, hidden_dim),
            stem_ln: LayerNorm::zeros(hidden_dim),
            blocks: (0..num_blocks)
                .map(|_| ResBlock::zeros(hidden_dim))
                .collect(),
            head_ln: LayerNorm::zeros(hidden_dim),
            policy_head: LinearLayer::zeros(hidden_dim, num_actions),
            value_head: LinearLayer::zeros(hidden_dim, num_value_heads),
        };

        let expected_payload_bytes = model.num_params() * 4;
        if payload.len() - cur != expected_payload_bytes {
            return Err(format!(
                "参数字节数不匹配：实际 {}，期望 {expected_payload_bytes}",
                payload.len() - cur
            ));
        }

        let mut non_finite = false;
        model.visit_params_mut(|slice| {
            for v in slice.iter_mut() {
                let bytes_f: [u8; 4] = [
                    payload[cur],
                    payload[cur + 1],
                    payload[cur + 2],
                    payload[cur + 3],
                ];
                let val = f32::from_le_bytes(bytes_f);
                if !val.is_finite() {
                    non_finite = true;
                }
                *v = val;
                cur += 4;
            }
        });
        if non_finite {
            return Err("权重包含 NaN/Inf 非有限数值".to_string());
        }
        model.rebuild_simd_views();

        Ok(model)
    }

    fn rebuild_simd_views(&mut self) {
        self.stem_linear.rebuild_simd_view();
        for b in &mut self.blocks {
            b.linear1.rebuild_simd_view();
            b.linear2.rebuild_simd_view();
        }
        self.policy_head.rebuild_simd_view();
        self.value_head.rebuild_simd_view();
    }

    /// 纯 CPU 推理前向传播（返回兼容 3 头 `[V, P(comp), P(fullQ)]`，内部统一走 `forward_infer_full`）。
    /// 接受任意长度 `>= self.feature_dim` 的特征切片并自动前向切片 `&features[..self.feature_dim]`。
    #[inline]
    pub fn forward_infer(
        &self,
        features: &[f32],
    ) -> ([f32; RL_NUM_ACTIONS], [f32; RL_NUM_VALUE_HEADS]) {
        let (logits, vp) = self.forward_infer_full(features);
        (logits, [vp.value, vp.p_complete, vp.p_full_quality])
    }

    /// 纯 CPU 推理完整前向传播（同时支持 3 头 `EXPV v1..v4` 与 4 头 `EXPV v5` 含 `expected_steps`）
    #[inline]
    pub fn forward_infer_full(&self, features: &[f32]) -> ([f32; RL_NUM_ACTIONS], ValuePrediction) {
        assert!(
            features.len() >= self.feature_dim,
            "特征维数不足：输入={}，模型要求至少={}",
            features.len(),
            self.feature_dim
        );
        let feat = &features[..self.feature_dim];
        let h = self.hidden_dim;
        if h <= RL_MAX_STACK_HIDDEN {
            let mut cur = [0.0f32; RL_MAX_STACK_HIDDEN];
            let mut buf1 = [0.0f32; RL_MAX_STACK_HIDDEN];
            let mut buf2 = [0.0f32; RL_MAX_STACK_HIDDEN];
            self.forward_with_buffers(feat, &mut cur[..h], &mut buf1[..h], &mut buf2[..h])
        } else {
            let mut cur = vec![0.0f32; h];
            let mut buf1 = vec![0.0f32; h];
            let mut buf2 = vec![0.0f32; h];
            self.forward_with_buffers(feat, &mut cur, &mut buf1, &mut buf2)
        }
    }

    #[inline]
    fn forward_with_buffers(
        &self,
        features: &[f32],
        cur: &mut [f32],
        buf1: &mut [f32],
        buf2: &mut [f32],
    ) -> ([f32; RL_NUM_ACTIONS], ValuePrediction) {
        // Stem: Linear -> Fused (LN + SiLU)
        self.stem_linear.forward(features, buf1);
        layer_norm_silu_infer_simd(buf1, &self.stem_ln.gamma, &self.stem_ln.beta, cur);

        // N × ResBlock: Linear1 -> Fused (LN1 + SiLU) -> Linear2 -> Fused (LN2 + Residual Add)
        for block in &self.blocks {
            block.linear1.forward(cur, buf1);
            layer_norm_silu_infer_simd(buf1, &block.ln1.gamma, &block.ln1.beta, buf2);
            block.linear2.forward(buf2, buf1);
            layer_norm_add_infer_simd(buf1, &block.ln2.gamma, &block.ln2.beta, cur);
        }

        // Head: Fused (LN + SiLU) -> Policy & Value Heads
        layer_norm_silu_infer_simd(cur, &self.head_ln.gamma, &self.head_ln.beta, buf1);

        let mut policy_logits = [f32::NEG_INFINITY; RL_NUM_ACTIONS];
        let mut value_logits = [0.0f32; RL_VALUE_HEADS_V5];
        self.policy_head
            .forward(buf1, &mut policy_logits[..self.num_actions]);
        self.value_head
            .forward(buf1, &mut value_logits[..self.num_value_heads]);

        let expected_steps = (self.num_value_heads >= RL_VALUE_HEADS_V5)
            .then(|| sigmoid_scalar(value_logits[3]).clamp(0.0, 1.0) * EXPECTED_STEPS_SCALE);
        let vp = ValuePrediction {
            value: sigmoid_scalar(value_logits[0]).clamp(0.0, 1.0),
            p_complete: sigmoid_scalar(value_logits[1]).clamp(0.0, 1.0),
            p_full_quality: sigmoid_scalar(value_logits[2]).clamp(0.0, 1.0),
            expected_steps,
        };
        (policy_logits, vp)
    }

    /// 纯标量参考前向传播（仅用于 `#[cfg(test)]` 与 SIMD 快速路径逐输出数值对照）
    #[cfg(test)]
    pub(crate) fn forward_infer_full_scalar(
        &self,
        features: &[f32],
    ) -> ([f32; RL_NUM_ACTIONS], ValuePrediction) {
        assert!(features.len() >= self.feature_dim);
        let feat = &features[..self.feature_dim];
        let h = self.hidden_dim;
        let mut cur = vec![0.0f32; h];
        let mut buf1 = vec![0.0f32; h];
        let mut buf2 = vec![0.0f32; h];

        self.stem_linear.forward_scalar(feat, &mut buf1);
        self.stem_ln.forward_infer_scalar(&buf1, &mut buf2);
        apply_silu_scalar(&buf2, &mut cur);

        for block in &self.blocks {
            block.linear1.forward_scalar(&cur, &mut buf1);
            block.ln1.forward_infer_scalar(&buf1, &mut buf2);
            apply_silu_scalar(&buf2, &mut buf1);
            block.linear2.forward_scalar(&buf1, &mut buf2);
            block.ln2.forward_infer_scalar(&buf2, &mut buf1);
            for i in 0..h {
                cur[i] += buf1[i];
            }
        }

        self.head_ln.forward_infer_scalar(&cur, &mut buf1);
        apply_silu_scalar(&buf1, &mut buf2);

        let mut policy_logits = [f32::NEG_INFINITY; RL_NUM_ACTIONS];
        let mut value_logits = [0.0f32; RL_VALUE_HEADS_V5];
        self.policy_head
            .forward_scalar(&buf2, &mut policy_logits[..self.num_actions]);
        self.value_head
            .forward_scalar(&buf2, &mut value_logits[..self.num_value_heads]);

        let expected_steps = (self.num_value_heads >= RL_VALUE_HEADS_V5)
            .then(|| sigmoid_scalar(value_logits[3]).clamp(0.0, 1.0) * EXPECTED_STEPS_SCALE);
        let vp = ValuePrediction {
            value: sigmoid_scalar(value_logits[0]).clamp(0.0, 1.0),
            p_complete: sigmoid_scalar(value_logits[1]).clamp(0.0, 1.0),
            p_full_quality: sigmoid_scalar(value_logits[2]).clamp(0.0, 1.0),
            expected_steps,
        };
        (policy_logits, vp)
    }

    /// 校验并解析原始 `EXPV` 二进制缓冲区，返回已验证的头部维度、参数量、字节大小与尾部 FNV-1a 64 校验和。
    pub fn inspect_bytes(bytes: &[u8]) -> Result<ExpvMetadata, String> {
        let model = Self::from_bytes(bytes)?;
        let fnv1a = u64::from_le_bytes(
            bytes[bytes.len() - 8..]
                .try_into()
                .map_err(|_| "校验和切片异常".to_string())?,
        );
        Ok(ExpvMetadata {
            abi_version: model.version,
            feature_dim: model.feature_dim,
            hidden_dim: model.hidden_dim,
            num_res_blocks: model.blocks.len(),
            num_actions: model.num_actions,
            num_value_heads: model.num_value_heads,
            param_count: model.num_params(),
            size_bytes: bytes.len() as u64,
            fnv1a_64: fnv1a,
        })
    }

    /// 读取并严格校验磁盘上的 `EXPV` 权重文件元数据。
    pub fn inspect_file(path: &Path) -> Result<ExpvMetadata, String> {
        let bytes =
            fs::read(path).map_err(|e| format!("读取权重文件失败 ({}): {e}", path.display()))?;
        Self::inspect_bytes(&bytes)
    }
}

/// 从原始 `EXPV` 二进制权重解析并校验后的头部元数据。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpvMetadata {
    pub abi_version: u32,
    pub feature_dim: usize,
    pub hidden_dim: usize,
    pub num_res_blocks: usize,
    pub num_actions: usize,
    pub num_value_heads: usize,
    pub param_count: usize,
    pub size_bytes: u64,
    pub fnv1a_64: u64,
}

pub fn canonical_action_list_csv(num_actions: usize) -> String {
    ExpertAction::ALL[..num_actions]
        .iter()
        .map(|&a| action_canonical_name(a))
        .collect::<Vec<_>>()
        .join(",")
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
    WEIGHTS_FORMAT_VERSION_V1
}

const fn default_meta_feature_dim() -> usize {
    RL_FEATURE_DIM_V1
}

const fn default_meta_num_actions() -> usize {
    RL_ACTION_DIM_LEGACY
}

const fn default_meta_num_value_heads() -> usize {
    RL_NUM_VALUE_HEADS
}

impl RlModelMetadata {
    /// 紧凑结构摘要（如 `ICXV v1 (128d/38a/38v) · H=256×4B · 1477KB` 或 `EXPV v5 (64d/35a/4h) · H=128×3B · 448KB`）
    pub fn compact_summary(&self) -> String {
        let size_kb = self.file_size_bytes / 1024;
        if self.format_version >= 100 {
            let abi = self.format_version - 100;
            format!(
                "ICXV v{} ({}d/{}a/{}v) · H={}×{}B · {}KB",
                abi,
                self.feature_dim,
                self.num_actions,
                self.num_value_heads,
                self.hidden_dim,
                self.num_res_blocks,
                size_kb
            )
        } else if self.num_value_heads > RL_NUM_VALUE_HEADS {
            format!(
                "EXPV v{} ({}d/{}a/{}h) · H={}×{}B · {}KB",
                self.format_version,
                self.feature_dim,
                self.num_actions,
                self.num_value_heads,
                self.hidden_dim,
                self.num_res_blocks,
                size_kb
            )
        } else {
            format!(
                "EXPV v{} ({}d/{}a) · H={}×{}B · {}KB",
                self.format_version,
                self.feature_dim,
                self.num_actions,
                self.hidden_dim,
                self.num_res_blocks,
                size_kb
            )
        }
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

/// 统一两代神经网络权重枚举：兼容旧版 `EXPV v1..v5` 与新版 `ICXV abi=1`
#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub enum RlModel {
    Expv(ResMlpModel),
    Icxv(IcxvModel),
}

impl RlModel {
    /// 按文件前 4 字节魔数（`b"ICXV"` vs `b"EXPV"`）自动加载对应代模型
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 4 {
            return Err("权重文件过短（不足 4 字节魔数）".to_string());
        }
        if bytes[..4] == ICXV_MAGIC {
            IcxvModel::from_bytes(bytes)
                .map(Self::Icxv)
                .map_err(|e| format!("ICXV v1 模型解析失败: {e}"))
        } else if bytes[..4] == WEIGHTS_MAGIC {
            ResMlpModel::from_bytes(bytes).map(Self::Expv)
        } else {
            Err(format!(
                "未知模型魔数: {:?}（仅支持 EXPV 与 ICXV）",
                &bytes[..4]
            ))
        }
    }

    #[inline]
    pub fn is_icxv(&self) -> bool {
        matches!(self, Self::Icxv(_))
    }

    #[inline]
    pub fn as_expv(&self) -> Option<&ResMlpModel> {
        match self {
            Self::Expv(m) => Some(m),
            Self::Icxv(_) => None,
        }
    }

    #[inline]
    pub fn as_icxv(&self) -> Option<&IcxvModel> {
        match self {
            Self::Icxv(m) => Some(m),
            Self::Expv(_) => None,
        }
    }

    /// 统一版本号：`EXPV` 返回 `1..=5`，`ICXV` 返回 `100 + abi_version`（例如 `101`）
    #[inline]
    pub fn format_version(&self) -> u32 {
        match self {
            Self::Expv(m) => m.format_version(),
            Self::Icxv(m) => 100 + u32::from(m.header().abi_version),
        }
    }

    #[inline]
    pub fn is_universal_v2(&self) -> bool {
        match self {
            Self::Expv(m) => m.is_universal_v2(),
            Self::Icxv(_) => true,
        }
    }

    #[inline]
    pub fn is_conditioned_v5(&self) -> bool {
        match self {
            Self::Expv(m) => m.is_conditioned_v5(),
            Self::Icxv(_) => true,
        }
    }

    #[inline]
    pub fn feature_dim(&self) -> usize {
        match self {
            Self::Expv(m) => m.feature_dim(),
            Self::Icxv(m) => usize::from(m.header().feature_dim),
        }
    }

    #[inline]
    pub fn num_actions(&self) -> usize {
        match self {
            Self::Expv(m) => m.num_actions(),
            Self::Icxv(_) => SIM_ACTION_COUNT,
        }
    }

    #[inline]
    pub fn num_value_heads(&self) -> usize {
        match self {
            Self::Expv(m) => m.num_value_heads(),
            Self::Icxv(m) => usize::from(m.header().num_value_logits),
        }
    }

    #[inline]
    pub fn hidden_dim(&self) -> usize {
        match self {
            Self::Expv(m) => m.hidden_dim(),
            Self::Icxv(m) => usize::from(m.header().hidden_dim),
        }
    }

    #[inline]
    pub fn num_res_blocks(&self) -> usize {
        match self {
            Self::Expv(m) => m.num_res_blocks(),
            Self::Icxv(m) => usize::from(m.header().num_blocks),
        }
    }

    #[inline]
    pub fn num_params(&self) -> usize {
        match self {
            Self::Expv(m) => m.num_params(),
            Self::Icxv(m) => m.num_params(),
        }
    }
}

/// 实现 `PolicyValueEvaluator` 的纯 Rust 策略-价值神经网络评估器（透明支持 `EXPV v1..v5` 与 `ICXV abi=1`）
#[derive(Debug, Clone)]
pub struct MlpPolicyValueEvaluator {
    model: RlModel,
    metadata: Option<RlModelMetadata>,
}

impl MlpPolicyValueEvaluator {
    pub fn new(model: ResMlpModel, metadata: Option<RlModelMetadata>) -> Self {
        Self {
            model: RlModel::Expv(model),
            metadata,
        }
    }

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
            .unwrap_or("expert_pv_best.bin")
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

    pub fn expv_model(&self) -> Option<&ResMlpModel> {
        self.model.as_expv()
    }

    pub fn icxv_model(&self) -> Option<&IcxvModel> {
        self.model.as_icxv()
    }

    pub fn metadata(&self) -> Option<&RlModelMetadata> {
        self.metadata.as_ref()
    }

    /// 零分配快速原始推理（`EXPV` 专用），返回 `(masked_probs, [V(s), P(complete), P(target_quality)])`
    #[inline]
    pub fn evaluate_raw(
        &self,
        features: &[f32],
        mask: &[bool; RL_NUM_ACTIONS],
    ) -> ([f32; RL_NUM_ACTIONS], [f32; RL_NUM_VALUE_HEADS]) {
        match &self.model {
            RlModel::Expv(m) => {
                let (logits, values) = m.forward_infer(features);
                let probs = masked_softmax(&logits, mask);
                (probs, values)
            }
            RlModel::Icxv(m) => {
                let root_ctx = m.prepare_root_from_features(features);
                let out = m.infer(&root_ctx, features, mask);
                let mut probs = [0.0f32; RL_NUM_ACTIONS];
                for i in 0..RL_NUM_ACTIONS {
                    let lp = out.policy_log_probs[i];
                    if mask[i] && lp.is_finite() {
                        probs[i] = lp.exp();
                    }
                }
                (probs, [out.u_mean.clamp(0.0, 1.0), out.p_comp, out.p_full])
            }
        }
    }

    /// 零分配完整原始推理（含 `EXPV v5` 第四头 `expected_steps` / `ICXV` 解码值）
    #[inline]
    pub fn evaluate_raw_full(
        &self,
        features: &[f32],
        mask: &[bool; RL_NUM_ACTIONS],
    ) -> ([f32; RL_NUM_ACTIONS], ValuePrediction) {
        match &self.model {
            RlModel::Expv(m) => {
                let (logits, vp) = m.forward_infer_full(features);
                let probs = masked_softmax(&logits, mask);
                (probs, vp)
            }
            RlModel::Icxv(m) => {
                let root_ctx = m.prepare_root_from_features(features);
                let out = m.infer(&root_ctx, features, mask);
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
        }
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
        match &self.model {
            RlModel::Expv(_) => {
                let features = encode_features_with_speed(state, spec, speed_pref_u);
                let (probs, vp) = self.evaluate_raw_full(&features, &mask);
                let priors = legal_actions
                    .iter()
                    .map(|&act| (act, probs[action_index(act)]))
                    .collect();
                NeuralEvalOutput {
                    value: vp.value.clamp(0.0, 1.0),
                    completion_prob: vp.p_complete.clamp(0.0, 1.0),
                    max_quality_prob: vp.p_full_quality.clamp(0.0, 1.0),
                    q_ratio: None,
                    expected_steps: vp.expected_steps,
                    priors,
                }
            }
            RlModel::Icxv(icxv) => {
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
    use craft_sim::{CrafterProfile, damaged_waterway_component_preset};

    fn build_50_diverse_cases()
    -> Vec<(ExpertRecipeSpec, ExpertState, [u32; 3], UtilityWeights, f32)> {
        let mut prof_175 = CrafterProfile {
            level: 100,
            craftsmanship: 5634,
            control: 5629,
            cp: 764,
            manipulation: true,
            heart_and_soul: true,
            quick_innovation: true,
            food: None,
            potion: None,
            splendorous_good_bonus: true,
        };
        let spec_ww_175 = damaged_waterway_component_preset(&prof_175);

        prof_175.splendorous_good_bonus = false;
        prof_175.heart_and_soul = false;
        prof_175.quick_innovation = false;
        let spec_ww_150 = damaged_waterway_component_preset(&prof_175);

        let mut spec_cosmic = spec_ww_150.clone();
        spec_cosmic.max_progress = 6800;
        spec_cosmic.max_quality = 7800;
        spec_cosmic.target_quality = Some(7800);
        spec_cosmic.quality_tiers = [3900, 5850, 7800];
        spec_cosmic.utility_weights = UtilityWeights::multi_tier(0.20, 0.30, 0.50);
        spec_cosmic.stellar_steady_hand_charges = 3;
        spec_cosmic.max_durability = 50;

        let mut spec_hq = spec_ww_150.clone();
        spec_hq.is_expert = false;
        spec_hq.max_progress = 5622;
        spec_hq.max_quality = 14204;
        spec_hq.target_quality = None;
        spec_hq.quality_tiers = [14204, 14204, 14204];
        spec_hq.utility_weights = UtilityWeights::hq_with_full_bonus(0.25);
        spec_hq.max_durability = 35;

        let mut spec_pure = spec_hq.clone();
        spec_pure.max_quality = 0;
        spec_pure.quality_tiers = [0, 0, 0];
        spec_pure.utility_weights = UtilityWeights::pure_completion();

        let specs = [spec_ww_175, spec_ww_150, spec_cosmic, spec_hq, spec_pure];
        let u_vals = [0.0f32, 0.25, 0.38, 0.50, 0.72, 0.92, 1.0];

        let mut cases = Vec::with_capacity(50);
        for i in 0..50usize {
            let spec = specs[i % specs.len()].clone();
            let mut st = ExpertState::initial(&spec);
            st.step = ((i * 2) % 45 + 1) as u16;
            st.progress = ((spec.max_progress as usize * ((i * 7) % 90)) / 100) as u32;
            st.quality = ((spec.max_quality as usize * ((i * 11) % 95)) / 100) as u32;
            st.durability = (10
                + ((i * 5) % (spec.max_durability.saturating_sub(10).max(5) as usize)))
                .min(spec.max_durability as usize) as u16;
            st.cp = (60 + ((i * 37) % (spec.max_cp.saturating_sub(60).max(1) as usize))) as u16;
            st.condition = CONDITION_ORDER[i % CONDITION_ORDER.len()];
            st.buffs.inner_quiet = (i % 11) as u8;
            st.buffs.muscle_memory = if st.step <= 5 { (6 - st.step) as u8 } else { 0 };
            if i % 3 == 0 {
                st.buffs.veneration = ((i % 4) + 1) as u8;
            } else if i % 3 == 1 {
                st.buffs.innovation = ((i % 4) + 1) as u8;
            }
            if i % 5 == 0 {
                st.buffs.great_strides = ((i % 3) + 1) as u8;
            }
            if i % 4 == 0 {
                st.buffs.waste_not = ((i % 8) + 1) as u8;
            } else if i % 2 == 0 {
                st.buffs.manipulation = ((i % 8) + 1) as u8;
            }
            st.buffs.combo = match i % 4 {
                1 => ExpertCombo::BasicTouch,
                2 => ExpertCombo::StandardTouch,
                _ => ExpertCombo::None,
            };
            st.buffs.expedience = i % 7 == 1;
            st.buffs.trained_perfection_active = i % 9 == 2;
            st.buffs.trained_perfection_available = i % 2 == 0;
            st.buffs.heart_and_soul_active = spec.specialist && i % 8 == 3;
            st.buffs.heart_and_soul_available = spec.specialist && i % 3 != 0;
            st.buffs.quick_innovation_available = spec.specialist && i % 2 == 1;
            st.buffs.careful_observation_charges = if spec.specialist { (i % 4) as u8 } else { 0 };
            if spec.stellar_steady_hand_charges > 0 {
                st.steady_hand_charges = (i % 4) as u8;
                st.steady_hand_left = ((i / 4) % 4) as u8;
            }

            let tiers = spec.effective_quality_tiers();
            let weights = spec.effective_utility_weights();
            let u = u_vals[i % u_vals.len()];
            cases.push((spec, st, tiers, weights, u));
        }
        cases
    }

    #[test]
    fn simd_forward_and_static_feature_ctx_match_scalar_reference_within_1e5() {
        let cases = build_50_diverse_cases();
        assert_eq!(cases.len(), 50);

        // 1. 验证 StaticFeatureContext::encode 与 encode_features_v5 逐位一致
        for (idx, (spec, st, tiers, weights, u)) in cases.iter().enumerate() {
            let direct = encode_features_v5(st, spec, *tiers, *weights, *u);
            let ctx = StaticFeatureContext::new(spec, *tiers, *weights, *u);
            let fast = ctx.encode(st);
            for d in 0..RL_FEATURE_DIM_V5 {
                assert_eq!(
                    fast[d].to_bits(),
                    direct[d].to_bits(),
                    "case {idx} dim {d} StaticFeatureContext 与 encode_features_v5 不一致"
                );
            }
        }

        // 2. 构造非 16 倍数隐藏层 (H=24, 2×ResBlock) 的合成权重验证任意维度零填充对齐视图
        let mut synth = ResMlpModel::zeros_with_version(WEIGHTS_FORMAT_VERSION_V5, 24, 2);
        let mut seed = 0x51ED_1234_ABCD_9876u64;
        synth.visit_params_mut(|slice| {
            for v in slice.iter_mut() {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((seed >> 40) as f32) / ((1u32 << 24) as f32);
                *v = (u - 0.5) * 0.4;
            }
        });
        let synth_bytes = synth.to_bytes();
        let synth_loaded = ResMlpModel::from_bytes(&synth_bytes).expect("reload H=24 synth model");
        assert_eq!(
            synth_loaded.to_bytes(),
            synth_bytes,
            "零填充 SIMD 视图不得影响 to_bytes() 往返字节"
        );

        let mut models: Vec<(&str, ResMlpModel)> = vec![("synth-v5-H24", synth_loaded)];
        if let Some(rl_dir) = std::env::var_os("ICEXIV_CRAFT_RL_DIR").filter(|v| !v.is_empty()) {
            let root = PathBuf::from(rl_dir);
            let real_paths = [
                ("EXPV-v1-56d", "artifacts/expert_pv_best.bin"),
                ("EXPV-v2-60d", "artifacts/v3/expert_pv_v3_universal.bin"),
                ("EXPV-v3-62d", "artifacts/v4/expert_pv_v4_universal.bin"),
                ("EXPV-v4-63d", "artifacts/v5/expert_pv_v5_universal.bin"),
                ("EXPV-v5-64d", "artifacts/v1/craft-rl-v1.bin"),
            ];
            for (name, rel) in real_paths {
                let p = root.join(rel);
                if p.is_file() {
                    let raw = fs::read(&p).expect("read real weights");
                    let m = ResMlpModel::from_bytes(&raw).expect("parse real weights");
                    assert_eq!(
                        m.to_bytes(),
                        raw,
                        "{name}: 加载并构建 SIMD 视图后 to_bytes() 必须与磁盘字节逐位一致"
                    );
                    models.push((name, m));
                }
            }
        }

        // 3. 逐模型 × 50 组状态对照 SIMD 前向 vs 纯标量参考前向
        for (name, model) in &models {
            let mut max_logit_err = 0.0f32;
            let mut max_logit_rel_err = 0.0f32;
            let mut max_prob_err = 0.0f32;
            let mut max_val_err = 0.0f32;
            for (idx, (spec, st, tiers, weights, u)) in cases.iter().enumerate() {
                let feat = StaticFeatureContext::new(spec, *tiers, *weights, *u).encode(st);
                let (simd_logits, simd_vp) = model.forward_infer_full(&feat);
                let (ref_logits, ref_vp) = model.forward_infer_full_scalar(&feat);

                for a in 0..model.num_actions() {
                    let err = (simd_logits[a] - ref_logits[a]).abs();
                    let rel = err / ref_logits[a].abs().max(1.0);
                    max_logit_err = max_logit_err.max(err);
                    max_logit_rel_err = max_logit_rel_err.max(rel);
                    assert!(
                        rel < 2e-5 && err < 2e-5,
                        "{name} case {idx} action {a}: simd={} ref={} err={err} rel={rel}",
                        simd_logits[a],
                        ref_logits[a]
                    );
                }
                for &logit in &simd_logits[model.num_actions()..RL_NUM_ACTIONS] {
                    assert!(logit.is_infinite() && logit.is_sign_negative());
                }

                let mask = legal_action_mask(st, spec);
                let simd_probs = masked_softmax(&simd_logits, &mask);
                let ref_probs = masked_softmax(&ref_logits, &mask);
                for a in 0..RL_NUM_ACTIONS {
                    let p_err = (simd_probs[a] - ref_probs[a]).abs();
                    max_prob_err = max_prob_err.max(p_err);
                    assert!(
                        p_err < 1e-5,
                        "{name} case {idx} action {a}: prob err {p_err} >= 1e-5"
                    );
                }

                let v_err = (simd_vp.value - ref_vp.value).abs();
                let c_err = (simd_vp.p_complete - ref_vp.p_complete).abs();
                let q_err = (simd_vp.p_full_quality - ref_vp.p_full_quality).abs();
                let s_err = match (simd_vp.expected_steps, ref_vp.expected_steps) {
                    (Some(a), Some(b)) => (a - b).abs() / EXPECTED_STEPS_SCALE,
                    (None, None) => 0.0,
                    _ => panic!("{name}: expected_steps 存在性不一致"),
                };
                max_val_err = max_val_err.max(v_err).max(c_err).max(q_err).max(s_err);
                assert!(
                    v_err < 1e-5 && c_err < 1e-5 && q_err < 1e-5 && s_err < 1e-5,
                    "{name} case {idx}: value head err too large: v={v_err} c={c_err} q={q_err} s={s_err}"
                );
            }
            println!(
                "[SIMD-EQ] {name}: 50 cases max_logit_abs={max_logit_err:.3e} max_logit_rel={max_logit_rel_err:.3e} max_prob_err={max_prob_err:.3e} max_val_err={max_val_err:.3e}"
            );
        }
    }

    #[test]
    fn expv_v5_h192_3resblock_stack_simd_roundtrip_and_equivalence() {
        const { assert!(RL_MAX_STACK_HIDDEN >= 256) };
        const { assert!(192 <= RL_MAX_STACK_HIDDEN) };

        let mut model = ResMlpModel::zeros_with_version(WEIGHTS_FORMAT_VERSION_V5, 192, 3);
        let mut seed = 0x192B_3000_5EED_0001u64;
        let mut next_f32 = || -> f32 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((seed >> 40) as f32) / ((1u32 << 24) as f32);
            (u - 0.5) * 0.25
        };

        for w in &mut model.stem_linear.weight {
            *w = next_f32();
        }
        for b in &mut model.stem_linear.bias {
            *b = next_f32();
        }
        for blk in &mut model.blocks {
            for w in &mut blk.linear1.weight {
                *w = next_f32();
            }
            for b in &mut blk.linear1.bias {
                *b = next_f32();
            }
            for w in &mut blk.linear2.weight {
                *w = next_f32();
            }
            for b in &mut blk.linear2.bias {
                *b = next_f32();
            }
        }
        for w in &mut model.policy_head.weight {
            *w = next_f32();
        }
        for b in &mut model.policy_head.bias {
            *b = next_f32();
        }
        for w in &mut model.value_head.weight {
            *w = next_f32();
        }
        for b in &mut model.value_head.bias {
            *b = next_f32();
        }
        model.rebuild_simd_views();

        let bytes = model.to_bytes();
        let reloaded = ResMlpModel::from_bytes(&bytes).expect("EXPV v5 H=192/3B roundtrip");
        assert_eq!(reloaded.format_version(), WEIGHTS_FORMAT_VERSION_V5);
        assert_eq!(reloaded.feature_dim(), RL_FEATURE_DIM_V5);
        assert_eq!(reloaded.hidden_dim(), 192);
        assert_eq!(reloaded.num_res_blocks(), 3);
        assert_eq!(reloaded.num_actions(), RL_ACTION_DIM_V5);
        assert_eq!(reloaded.num_value_heads(), RL_VALUE_HEADS_V5);
        assert_eq!(reloaded.to_bytes(), bytes);

        let mut feat = [0.0f32; RL_FEATURE_DIM_V5];
        for f in &mut feat {
            *f = next_f32() * 4.0;
        }
        let (simd_logits, simd_vp) = reloaded.forward_infer_full(&feat);
        let (ref_logits, ref_vp) = reloaded.forward_infer_full_scalar(&feat);
        for a in 0..RL_ACTION_DIM_V5 {
            assert!(
                (simd_logits[a] - ref_logits[a]).abs() < 2e-5,
                "H=192/3B logit[{a}] mismatch: simd={} ref={}",
                simd_logits[a],
                ref_logits[a]
            );
        }
        assert!((simd_vp.value - ref_vp.value).abs() < 1e-5);
        assert!((simd_vp.p_complete - ref_vp.p_complete).abs() < 1e-5);
        assert!((simd_vp.p_full_quality - ref_vp.p_full_quality).abs() < 1e-5);
        let s_simd = simd_vp.expected_steps.expect("v5 expected_steps");
        let s_ref = ref_vp.expected_steps.expect("v5 expected_steps");
        assert!((s_simd - s_ref).abs() < 1e-3);
    }

    #[test]
    fn expv_v5_h384_4resblock_zero_heap_stack_path_equivalence() {
        const { assert!(RL_MAX_STACK_HIDDEN >= 512) };
        const { assert!(384 <= RL_MAX_STACK_HIDDEN) };

        let mut model = ResMlpModel::zeros_with_version(WEIGHTS_FORMAT_VERSION_V5, 384, 4);
        let mut seed = 0x384B_4000_5EED_0001u64;
        let mut next_f32 = || -> f32 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((seed >> 40) as f32) / ((1u32 << 24) as f32);
            (u - 0.5) * 0.2
        };
        model.visit_params_mut(|slice| {
            for v in slice.iter_mut() {
                *v = next_f32();
            }
        });
        model.rebuild_simd_views();

        let mut feat = [0.0f32; RL_FEATURE_DIM_V5];
        for f in &mut feat {
            *f = next_f32() * 4.0;
        }
        let (simd_logits, simd_vp) = model.forward_infer_full(&feat);
        let (ref_logits, ref_vp) = model.forward_infer_full_scalar(&feat);
        for a in 0..RL_ACTION_DIM_V5 {
            assert!(
                (simd_logits[a] - ref_logits[a]).abs() < 2e-5,
                "H=384/4B logit[{a}] mismatch: simd={} ref={}",
                simd_logits[a],
                ref_logits[a]
            );
        }
        assert!((simd_vp.value - ref_vp.value).abs() < 1e-5);
        assert!((simd_vp.p_complete - ref_vp.p_complete).abs() < 1e-5);
        assert!((simd_vp.p_full_quality - ref_vp.p_full_quality).abs() < 1e-5);
        let s_simd = simd_vp.expected_steps.expect("v5 expected_steps");
        let s_ref = ref_vp.expected_steps.expect("v5 expected_steps");
        assert!((s_simd - s_ref).abs() < 1e-3);
    }
}
