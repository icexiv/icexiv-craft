use std::cell::RefCell;
use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::features_v1::{CraftStateExtView, StaticFeatureContextV1};
use crate::finish_oracle::{
    UNLIMITED_FINISH_HORIZON, is_low_margin_for_finish, with_tls_finish_oracle,
};
use crate::model_v1::{IcxvModel, IcxvRootContext};
use crate::neural::{
    MlpPolicyValueEvaluator, RL_NUM_ACTIONS, RlModel, UtilityWeights, action_index,
    effective_target_quality, masked_log_softmax, rl_terminal_reward, speed_pref_to_lambda,
    terminal_winrate, unified_terminal_reward,
};
use craft_sim::{
    CraftCondition, ExpertAction, ExpertCombo, ExpertRecipeSpec, ExpertSim, ExpertState,
};

/// 高难/通用在线求解引擎模式
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ExpertSolverEngine {
    /// RL 策略价值网 + Time-Adaptive Sequential Halving (`SH-Det`, Top-12, `DualPuct` 内部选择, 对数封顶 `sigma(q)`) + 显式 Chance Node
    RlShDet,
    /// RL 策略价值网 + 显式 Chance-Node DAG PUCT + 跨步树复用 + 确定性斩杀 + 低耐生存护栏（有权重时默认优先）
    RlPuct,
    /// 零搜索 RL 策略 Argmax + ProgressFinishOracle 安全掩码（< 50μs 极速响应）
    PureRl,
    /// 启发式 Expecti-MCTS（无权重时自动平滑回退）
    #[default]
    HeuristicMcts,
}

impl ExpertSolverEngine {
    pub const ALL: [Self; 4] = [
        Self::RlPuct,
        Self::RlShDet,
        Self::PureRl,
        Self::HeuristicMcts,
    ];

    pub const fn default_for_weights(has_rl_weights: bool) -> Self {
        if has_rl_weights {
            Self::RlPuct
        } else {
            Self::HeuristicMcts
        }
    }

    pub const fn name_cn(self) -> &'static str {
        match self {
            Self::RlShDet => "RL + SH-Det",
            Self::RlPuct => "RL + PUCT",
            Self::PureRl => "纯 RL 极速",
            Self::HeuristicMcts => "启发式 MCTS",
        }
    }

    pub const fn short_badge(self) -> &'static str {
        match self {
            Self::RlShDet => "RL-SH",
            Self::RlPuct => "RL-PUCT",
            Self::PureRl => "Pure-RL",
            Self::HeuristicMcts => "Heuristic",
        }
    }

    pub const fn description_cn(self) -> &'static str {
        match self {
            Self::RlPuct => {
                "策略价值网 + 显式 Chance-Node DAG PUCT + 跨步树复用 + 斩杀线与低耐护栏（20~50ms 推荐默认）"
            }
            Self::RlShDet => {
                "策略价值网 + 时间自适应 Sequential Halving (SH-Det) + 内部 PUCT（50~150ms 宽预算稳健备选）"
            }
            Self::PureRl => "零搜索策略 Argmax + 确定性收尾安全掩码（< 50μs 极速响应）",
            Self::HeuristicMcts => "纯启发式 Expecti-MCTS（无 RL 权重时自动回退）",
        }
    }

    pub const fn requires_rl_weights(self) -> bool {
        matches!(self, Self::RlShDet | Self::RlPuct | Self::PureRl)
    }
}

/// `SH-Det`（Gumbel AlphaZero / Sequential Halving）内部非根节点动作选择策略
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GumbelInteriorSelection {
    /// Danihelka et al. (ICLR 2022) Eq. 14 确定性 Completed-Q 访问匹配：
    /// `argmax_a [ pi_improved(a) - N(a) / (1 + sum_b N(b)) ]`
    CompletedQVisitMatch,
    /// 双轨无偏 Chance-Node PUCT 内部节点选择（默认推荐：「根 Sequential Halving + 内部 PUCT」）：
    /// `Q(a) + c_puct * P(a) * sqrt(N) / (1 + N(a))`
    #[default]
    DualPuct,
}

/// Time-Adaptive Sequential Halving (`SH-Det`) 超参数配置
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ShDetConfig {
    /// 根节点 Sequential Halving 初始候选动作数上限 `m`（默认 `12`）
    pub max_considered_actions: usize,
    /// `sigma(q)` 中的访问偏置 `c_visit`（默认 `50.0`）
    pub c_visit: f32,
    /// `sigma(q)` 中的价值缩放 `c_scale`（默认 `1.0`，配合对数封顶 `eff_visits` 消除线性爆炸同时消除先验偏置导致的步数拖沓）
    pub c_scale: f32,
    /// 是否在计算 `sigma(q)` 前将 `completedQ` 做 min-max 归一化到 `[0, 1]`（默认 `false`）
    pub rescale_q: bool,
    /// 非根节点（内部决策节点）选择策略（默认 `DualPuct`）
    pub interior_selection: GumbelInteriorSelection,
    /// 可选固定模拟预算（`Some(B)` 走精确固定预算 Sequential Halving，`None` 走时间自适应分阶段 Halving）
    pub max_sims: Option<u32>,
}

impl Default for ShDetConfig {
    fn default() -> Self {
        Self {
            max_considered_actions: 12,
            c_visit: 50.0,
            c_scale: 1.0,
            rescale_q: false,
            interior_selection: GumbelInteriorSelection::DualPuct,
            max_sims: None,
        }
    }
}

/// Sequential Halving 对 `m` 个候选动作执行完整减半（`m -> ceil(m/2) -> ... -> 2`）且每阶段每动作至少 1 次访问所需的最小模拟数
#[inline]
pub fn min_sims_for_sequential_halving(m: usize) -> u32 {
    if m <= 1 {
        return 0;
    }
    let mut k = m;
    let mut total = 0u32;
    while k > 1 {
        total += k as u32;
        k = if k == 2 { 1 } else { k.div_ceil(2) };
    }
    total
}

/// 为固定总模拟预算 `total_sims` 计算精确 Sequential Halving 阶段排期 `(active_k, sims_in_phase)`。
///
/// 保证：
/// - 有效 `m <= min(num_legal, max_considered)` 自动收紧，使每阶段至少给每个活跃候选分配 1 次模拟；
/// - 各阶段 `sims_in_phase` 之和严格等于 `total_sims`（零预算浪费）；
/// - 当 `m >= 2` 时阶段数严格等于 `ceil(log2(m))`。
pub fn compute_sequential_halving_schedule(
    num_legal: usize,
    max_considered: usize,
    total_sims: u32,
) -> Vec<(usize, u32)> {
    if num_legal == 0 || total_sims == 0 {
        return Vec::new();
    }
    if num_legal == 1 {
        return vec![(1, total_sims)];
    }

    let mut m = num_legal.min(max_considered.max(1));
    while m > 2 && min_sims_for_sequential_halving(m) > total_sims {
        m -= 1;
    }
    if m <= 1 || (m == 2 && total_sims < 2) {
        return vec![(1, total_sims)];
    }

    let mut ks = Vec::with_capacity(6);
    let mut k = m;
    while k > 1 {
        ks.push(k);
        k = if k == 2 { 1 } else { k.div_ceil(2) };
    }

    let num_phases = ks.len();
    let mut schedule = Vec::with_capacity(num_phases);
    let mut rem_sims = total_sims;
    for (p_idx, &active_k) in ks.iter().enumerate() {
        let rem_phases = (num_phases - p_idx) as u32;
        let phase_sims = if rem_phases == 1 {
            rem_sims
        } else {
            let extra = (rem_sims / (rem_phases * active_k as u32)).max(1);
            extra * active_k as u32
        };
        rem_sims = rem_sims.saturating_sub(phase_sims);
        schedule.push((active_k, phase_sims));
    }
    schedule
}

/// 零堆分配 Completed-Q + 单调 `sigma(q)` + 严格策略改进分布 `pi_improved` 计算
/// （Danihelka et al., ICLR 2022, Sections 3.3 & 4）：
///
/// - `v_mix = (v_pi + N_tot * sum_{b: N(b)>0} pi(b) q(b) / sum_{b: N(b)>0} pi(b)) / (1 + N_tot)`
/// - `completedQ(a) = q(a)` if `N(a) > 0` else `v_mix`
/// - `sigma(q) = (c_visit + max_b N(b)) * c_scale * q_eff`
/// - `pi_improved(a) = softmax(log_prob(a) + sigma(completedQ(a)))`
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn compute_completed_q_and_policy(
    log_probs: &[f32],
    priors: &[f32],
    visits: &[u32],
    q_vals: &[f32],
    v_pi: f32,
    c_visit: f32,
    c_scale: f32,
    rescale_q: bool,
    out_completed_q: &mut [f32],
    out_sigma: &mut [f32],
    out_improved_probs: &mut [f32],
) -> f32 {
    let n = log_probs.len();
    debug_assert_eq!(priors.len(), n);
    debug_assert_eq!(visits.len(), n);
    debug_assert_eq!(q_vals.len(), n);
    debug_assert_eq!(out_completed_q.len(), n);
    debug_assert_eq!(out_sigma.len(), n);
    debug_assert_eq!(out_improved_probs.len(), n);
    if n == 0 {
        return v_pi;
    }

    let mut total_visits = 0u32;
    let mut max_visits = 0u32;
    let mut sum_pi_vis = 0.0f32;
    let mut sum_pi_q = 0.0f32;
    let mut sum_v_q = 0.0f32;
    for i in 0..n {
        let v = visits[i];
        if v > 0 {
            total_visits = total_visits.saturating_add(v);
            if v > max_visits {
                max_visits = v;
            }
            let q = q_vals[i];
            sum_pi_vis += priors[i];
            sum_pi_q += priors[i] * q;
            sum_v_q += (v as f32) * q;
        }
    }

    let v_mix = if total_visits == 0 {
        v_pi
    } else {
        let q_bar = if sum_pi_vis > 1e-7 {
            sum_pi_q / sum_pi_vis
        } else {
            sum_v_q / (total_visits as f32)
        };
        let tv = total_visits as f32;
        (v_pi + tv * q_bar) / (1.0 + tv)
    };

    for i in 0..n {
        out_completed_q[i] = if visits[i] > 0 { q_vals[i] } else { v_mix };
    }

    // 对数封顶压缩访问缩放：低模拟数（max_visits <= c_visit）与 Danihelka (2022) 保持一致，
    // 高模拟数墙钟预算下严格有界，防止 sigma(q) 线性爆炸，同时保持足够的 Q/步数区分度消除先验拖沓。
    let mv = max_visits as f32;
    let eff_visits = if c_visit > 0.0 && mv > c_visit {
        (c_visit + c_visit * (1.0 + (mv - c_visit) / c_visit).ln()).min(6.0 * c_visit)
    } else {
        mv
    };
    let scale = (c_visit + eff_visits) * c_scale;
    if rescale_q {
        let mut q_min = v_pi;
        let mut q_max = v_pi;
        for &cq in out_completed_q.iter() {
            if cq < q_min {
                q_min = cq;
            }
            if cq > q_max {
                q_max = cq;
            }
        }
        let inv_span = 1.0 / (q_max - q_min).max(1e-6);
        for i in 0..n {
            out_sigma[i] = scale * ((out_completed_q[i] - q_min) * inv_span);
        }
    } else {
        for i in 0..n {
            out_sigma[i] = scale * out_completed_q[i];
        }
    }

    let mut max_logit = f32::NEG_INFINITY;
    for i in 0..n {
        let l = log_probs[i] + out_sigma[i];
        if l > max_logit {
            max_logit = l;
        }
    }
    let mut sum_exp = 0.0f32;
    for i in 0..n {
        let e = (log_probs[i] + out_sigma[i] - max_logit).exp();
        out_improved_probs[i] = e;
        sum_exp += e;
    }
    if sum_exp > 1e-12 {
        let inv = 1.0 / sum_exp;
        for p in out_improved_probs.iter_mut() {
            *p *= inv;
        }
    } else {
        let unif = 1.0 / n as f32;
        for p in out_improved_probs.iter_mut() {
            *p = unif;
        }
    }

    v_mix
}

/// 策略/价值评估器输出（`value ∈ [0.0, 1.0]`，`priors` 为合法动作先验概率分布）
#[derive(Debug, Clone)]
pub struct PolicyValue {
    pub value: f32,
    pub priors: Vec<(ExpertAction, f32)>,
}

/// 策略/价值评估器抽象插槽：
/// 默认实现为 [`HeuristicEvaluator`]，未来可直接挂载轻量级神经网络推理器（零重构）。
pub trait PolicyValueEvaluator: Send + Sync {
    fn evaluate(
        &self,
        state: &ExpertState,
        spec: &ExpertRecipeSpec,
        legal_actions: &[ExpertAction],
    ) -> PolicyValue;
}

/// `EXPV v1`（56 维）RL-PUCT 树回传默认 Bellman 折扣因子
pub const DEFAULT_RL_DISCOUNT_GAMMA_V1: f32 = 0.992;

/// `EXPV v2`（60 维通用基座 v3）RL-PUCT 树回传默认 Bellman 折扣因子
pub const DEFAULT_RL_DISCOUNT_GAMMA_V2: f32 = 0.993;

/// RL-PUCT 树回传默认 Bellman 折扣因子（保持 `0.992` 配置默认；对 `EXPV v2` 模型自动匹配 `0.993`）
pub const DEFAULT_RL_DISCOUNT_GAMMA: f32 = DEFAULT_RL_DISCOUNT_GAMMA_V1;

#[inline]
const fn default_rl_discount_gamma() -> f32 {
    DEFAULT_RL_DISCOUNT_GAMMA
}

/// 求解器「稳健 ↔ 省步」策略调度模式（支持持久化到配置文件）
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(tag = "mode", content = "value", rename_all = "snake_case")]
pub enum SpeedPreferenceMode {
    /// 自动动态调节：逆风严守胜率（u=0），大优顺风自动提速，并叠加根节点硬安全线护栏
    #[default]
    Auto,
    /// 手动指定稳健↔省步偏好 `u ∈ [0.0, 1.0]`（0.0 = 极限稳健，0.5 = 均衡，1.0 = 极速省步）
    Manual(f32),
}

impl SpeedPreferenceMode {
    #[inline]
    pub fn normalized(self) -> Self {
        match self {
            Self::Auto => Self::Auto,
            Self::Manual(u) => Self::Manual(if u.is_finite() {
                u.clamp(0.0, 1.0)
            } else {
                0.5
            }),
        }
    }

    #[inline]
    pub const fn is_auto(self) -> bool {
        matches!(self, Self::Auto)
    }

    #[inline]
    pub fn manual_u(self) -> Option<f32> {
        match self {
            Self::Auto => None,
            Self::Manual(u) => Some(if u.is_finite() {
                u.clamp(0.0, 1.0)
            } else {
                0.5
            }),
        }
    }

    /// 面向 UI 与 Overlay HUD 的紧凑姿态简标
    #[inline]
    pub fn stance_label_cn(self, effective_u: f32) -> &'static str {
        let u = if effective_u.is_finite() {
            effective_u.clamp(0.0, 1.0)
        } else {
            0.38
        };
        match self {
            Self::Auto => {
                if u <= 0.42 {
                    "自动·求稳"
                } else if u <= 0.72 {
                    "自动·均衡"
                } else {
                    "自动·提速"
                }
            }
            Self::Manual(_) => {
                if u < 0.20 {
                    "手动·求稳"
                } else if u < 0.70 {
                    "手动·均衡"
                } else {
                    "手动·省步"
                }
            }
        }
    }

    /// 稳定哈希签名（用于判断 UI 滑条/开关是否变化以触发实时重算）
    #[inline]
    pub fn signature_bits(self) -> (bool, u32) {
        match self.normalized() {
            Self::Auto => (true, 0),
            Self::Manual(u) => (false, (u * 1000.0).round() as u32),
        }
    }
}

/// Auto 调度逆风区稳健下限（840 局实测：u=0.38 / λ≈0.0018 兼顾最高满品率与杜绝极限长局 Observe 钓球超时）
pub const AUTO_SPEED_PREF_FLOOR: f32 = 0.38;
/// Auto 调度大顺风上限（保留安全裕度，Manual 滑条仍开放完整 0.0..=1.0）
pub const AUTO_SPEED_PREF_CEIL: f32 = 0.92;

/// 防抖单调自动调度公式：由保守前向评估的安全基线 `p_cur ∈ [0, 1]` 映射为有效速度偏好 `u_eff ∈ [0.38, 0.92]`：
/// - `p_cur < 0.92` → `0.38`（λ ≈ 0.0018，稳健推进并杜绝无意义钓球超时）
/// - `0.92 <= p_cur < 0.98` → 平滑线性从 `0.38` 过渡至 `0.65`
/// - `0.98 <= p_cur <= 1.00` → 平滑线性从 `0.65` 过渡至 `0.92`
#[inline]
pub fn compute_auto_speed_pref(p_cur: f32) -> f32 {
    if !p_cur.is_finite() || p_cur < 0.92 {
        AUTO_SPEED_PREF_FLOOR
    } else if p_cur >= 1.0 - 1e-6 {
        AUTO_SPEED_PREF_CEIL
    } else if p_cur < 0.98 {
        (AUTO_SPEED_PREF_FLOOR + ((p_cur - 0.92) / 0.06) * (0.65 - AUTO_SPEED_PREF_FLOOR))
            .clamp(AUTO_SPEED_PREF_FLOOR, 0.65)
    } else {
        (0.65 + ((p_cur - 0.98) / 0.02).clamp(0.0, 1.0) * (AUTO_SPEED_PREF_CEIL - 0.65))
            .clamp(0.65, AUTO_SPEED_PREF_CEIL)
    }
}

/// 根节点硬安全线护栏阈值（防止为了省步把优势局贪进逆风）：
/// - `u_best < 0.95` → `u_best - 0.002`（仅允许同胜率破平局）
/// - `0.95 <= u_best < 0.98` → `max(0.95, u_best - 0.005)`
/// - `u_best >= 0.98` → `max(0.975, u_best - 0.008)`
#[inline]
pub fn root_safety_floor(u_best: f32) -> f32 {
    if !u_best.is_finite() || u_best <= 0.0 {
        return 0.0;
    }
    let ub = u_best.clamp(0.0, 1.0);
    if ub < 0.95 {
        (ub - 0.002).max(0.0)
    } else if ub < 0.98 {
        0.95_f32.max(ub - 0.005)
    } else {
        0.975_f32.max(ub - 0.008)
    }
}

/// Auto 调度在尚未达到目标品质时的速度偏好上限（避免在未满品时拉满 0.92 激进提速过早停手）
pub const AUTO_UNMET_QUALITY_SPEED_CEIL: f32 = 0.72;

#[inline]
const fn default_tree_reuse() -> bool {
    true
}

const fn default_adaptive_time() -> bool {
    true
}

/// 多档收藏 / 宇宙探索三档配方目标预设（默认 `MultiTier` 保底权重，可切换 `TopTier` 冲最高档）
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CollectibleGoalMode {
    /// 默认多档阶梯保底权重（保留配方原有三档权重，如 `(0.25, 0.30, 0.45)`）
    #[default]
    MultiTier,
    /// 冲最高档模式：将多档收藏/宇宙三档效用切换为单最高档硬门槛 `w = (0, 0, 0, 1)`
    TopTier,
}

impl CollectibleGoalMode {
    #[inline]
    pub const fn name_cn(self) -> &'static str {
        match self {
            Self::MultiTier => "多档保底",
            Self::TopTier => "冲最高档",
        }
    }

    /// 按所选目标模式调整配方效用配置（仅对区分多档的收藏/宇宙配方生效，不影响常规 HQ 或纯完工配方）
    pub fn apply_to_spec(self, spec: &ExpertRecipeSpec) -> ExpertRecipeSpec {
        let mut out = spec.clone();
        if self == Self::TopTier {
            let tiers = spec.effective_quality_tiers();
            let weights = spec.effective_utility_weights();
            if weights.w_hq <= 1e-5 && tiers[2] > 0 && tiers[0] < tiers[2] {
                let top_q = tiers[2];
                out.target_quality = Some(top_q);
                out.quality_tiers = [top_q, top_q, top_q];
                out.utility_weights = UtilityWeights::hard_threshold();
            }
        }
        out
    }
}

/// 决策节点回传聚合模式（支持标准访问加权均值 `SampleMean` 与混合 Bellman 备份 `HybridBellman(beta)`；
/// 经 OOD 高难深树消融，默认保留无最大化偏置的 `SampleMean`）
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(tag = "mode", content = "max_weight", rename_all = "snake_case")]
pub enum DecisionBackupMode {
    /// 标准访问加权均值回传（默认，避免长局高难深树的 Bellman 最大化偏置）
    #[default]
    SampleMean,
    /// 混合 Bellman 回传：`(1 - beta) * visit_mean + beta * best_edge_q`
    HybridBellman(f32),
}

/// 针对当前品质是否已达目标的 Auto 速度偏好映射：
/// - 若目标品质已满足（`quality_met == true`），放开完整 `AUTO_SPEED_PREF_CEIL = 0.92`；
/// - 若尚未达到目标品质（`quality_met == false`），收紧上限至 `AUTO_UNMET_QUALITY_SPEED_CEIL = 0.72`，
///   防止在未满品时为省 1-2 步过早停手。
#[inline]
pub fn compute_auto_speed_pref_for_state(p_cur: f32, quality_met: bool) -> f32 {
    let raw = compute_auto_speed_pref(p_cur);
    if quality_met {
        raw
    } else {
        let t = ((raw - AUTO_SPEED_PREF_FLOOR)
            / (AUTO_SPEED_PREF_CEIL - AUTO_SPEED_PREF_FLOOR).max(1e-6))
        .clamp(0.0, 1.0);
        AUTO_SPEED_PREF_FLOOR + t * (AUTO_UNMET_QUALITY_SPEED_CEIL - AUTO_SPEED_PREF_FLOOR)
    }
}

/// 针对当前品质是否已达目标的根节点硬安全线护栏：
/// - `quality_met == true`：沿用标准三段护栏 `root_safety_floor(u_best)`；
/// - `quality_met == false`：在高胜率区适度收紧容差防止为省步牺牲满品率，低胜率区保持 `ub - 0.002` 防噪声钓球。
#[inline]
pub fn root_safety_floor_for_goal(u_best: f32, quality_met: bool) -> f32 {
    if quality_met {
        return root_safety_floor(u_best);
    }
    if !u_best.is_finite() || u_best <= 0.0 {
        return 0.0;
    }
    let ub = u_best.clamp(0.0, 1.0);
    if ub < 0.95 {
        (ub - 0.002).max(0.0)
    } else if ub < 0.98 {
        0.95_f32.max(ub - 0.004)
    } else {
        0.975_f32.max(ub - 0.005)
    }
}

/// 实时求解配置
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExpertSolverConfig {
    /// 单次求解时间预算（毫秒，默认 300ms）
    pub budget_ms: u64,
    /// 并行根搜索线程数（默认 1，单线程零后台线程池开销；可显式配置多线程）
    pub num_threads: usize,
    /// PUCT 探索系数
    pub c_puct: f32,
    /// 叶节点快速引导展开最大步数（覆盖完整 100 级高难 40-55 步流程）
    pub rollout_depth: u8,
    /// 返回 Top-K 推荐条数（默认 3）
    pub top_k: usize,
    /// 随机种子基准（保证离线单测可复现）
    pub seed: u64,
    /// RL-PUCT 树回传 Bellman 折扣因子 γ（仅作用于神经 `RlPuct` 路径，默认 0.992；设为 1.0 关闭折扣）
    #[serde(default = "default_rl_discount_gamma")]
    pub rl_discount_gamma: f32,
    /// 「稳健 ↔ 省步」实时策略调度模式（默认 `Auto`）
    #[serde(default)]
    pub speed_preference: SpeedPreferenceMode,
    /// 可选单炉步数上限（默认 `None`，与真实游戏一致不设人工步数截断）
    #[serde(default)]
    pub max_steps_limit: Option<u16>,
    /// 多档收藏 / 宇宙探索目标模式（默认 `MultiTier`）
    #[serde(default)]
    pub collectible_goal_mode: CollectibleGoalMode,
    /// 是否启用单制作会话内跨步搜索树复用与有界 DAG 置换表（默认 `true`）
    #[serde(default = "default_tree_reuse")]
    pub enable_tree_reuse: bool,
    /// 决策节点回传聚合模式（默认 `SampleMean`）
    #[serde(default)]
    pub decision_backup_mode: DecisionBackupMode,
    /// 是否启用零负债动态单步时间预算分配（ATM：强迫/压倒优势/必胜步早停，并将省时结转给中盘胶着分叉步，默认 `true`）
    #[serde(default = "default_adaptive_time")]
    pub enable_adaptive_time: bool,
    /// 可选宇宙探索任务技能单次保留代价（默认 `0.0`，为 `0.0` 时与原版位级等价）。
    /// 当 `> 0.0` 时，本炉每消耗 1 次 `StellarSteadyHand` / `MaterialMiracle`，在节点/终点价值评估中扣除该保留代价，
    /// 使求解器自动权衡“本炉顺手就省给后续炉次 vs 本炉要翻车时果断交技能救场”。
    #[serde(default)]
    pub duty_action_reserve_penalty: f32,
}

impl Default for ExpertSolverConfig {
    fn default() -> Self {
        Self {
            budget_ms: 300,
            num_threads: 1,
            c_puct: 1.25,
            rollout_depth: 56,
            top_k: 3,
            seed: 0x5EED_CAFE_1234_5678,
            rl_discount_gamma: DEFAULT_RL_DISCOUNT_GAMMA,
            speed_preference: SpeedPreferenceMode::Auto,
            max_steps_limit: None,
            collectible_goal_mode: CollectibleGoalMode::MultiTier,
            enable_tree_reuse: true,
            decision_backup_mode: DecisionBackupMode::SampleMean,
            enable_adaptive_time: true,
            duty_action_reserve_penalty: 0.0,
        }
    }
}

#[inline]
fn sanitize_duty_reserve_penalty(raw: f32) -> f32 {
    if raw.is_finite() && raw > 0.0 {
        raw.min(1.0)
    } else {
        0.0
    }
}

#[inline]
const fn is_cosmic_duty_action(action: ExpertAction) -> bool {
    matches!(
        action,
        ExpertAction::StellarSteadyHand | ExpertAction::MaterialMiracle
    )
}

/// 单条推荐动作详情
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActionRecommendation {
    pub action: ExpertAction,
    pub name_cn: String,
    /// 期望最终品质
    pub expected_quality: u32,
    /// 预计满品质达标概率（0.0..=1.0）
    pub max_quality_prob: f32,
    /// 预计成功完工（不炸炉）概率（0.0..=1.0）
    pub completion_prob: f32,
    /// MCTS 访问次数
    pub visits: u64,
    /// 预计本步 CP 净变化（消耗为负，秘诀回蓝为正）
    pub delta_cp: i32,
    /// 预计本步耐久净变化（消耗为负，精修/掌握回复为正）
    pub delta_durability: i32,
    /// 简明策略标签（如「斩杀收尾」「高效省蓝」「良兆预铺」「安定赌高速」）
    pub strategy_tag: String,
    /// 可选：RL 策略网络原始合法动作先验概率 `π_θ(a|s)`（`0.0..=1.0`）
    #[serde(default)]
    pub policy_prior: Option<f32>,
    /// 可选：选择该动作后预计剩余推进步数（`EXPV v5` 四头预测 / 确定性斩杀 / 收尾树样本）
    #[serde(default)]
    pub expected_remaining_steps: Option<f32>,
}

/// 实时在线求解输出
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExpertSolveOutput {
    pub recommendations: Vec<ActionRecommendation>,
    pub simulations: u64,
    pub elapsed_ms: u64,
    pub in_deterministic_kill_zone: bool,
    /// 本次求解实际生效的引擎模式（若无 RL 权重会自动回退为 `HeuristicMcts`）
    #[serde(default)]
    pub engine_used: ExpertSolverEngine,
    /// 本次求解精细耗时（微秒），便于展示 `PureRl` 的 `< 50μs` 响应速度
    #[serde(default)]
    pub elapsed_us: u64,
    /// 综合预估胜率 / 满品达标概率（`0.0..=1.0`，供围棋风胜率曲线与 Overlay Sparkline 使用）
    #[serde(default)]
    pub win_prob: f32,
    /// 预测顺利完工（不炸炉）概率（`0.0..=1.0`）
    #[serde(default)]
    pub predicted_completion_prob: f32,
    /// 预测达到满品/目标品质概率（`0.0..=1.0`）
    #[serde(default)]
    pub predicted_max_quality_prob: f32,
    /// 可选：当前局面 Top-1 路线预计剩余推进步数（`EXPV v5` 或确定性斩杀/终局树样本）
    #[serde(default)]
    pub expected_remaining_steps: Option<f32>,
    /// 本次求解实际生效的速度偏好 `u_eff ∈ [0.0, 1.0]`
    #[serde(default)]
    pub effective_speed_pref: f32,
    /// 本次求解实际生效的步数汇率 `λ = speed_pref_to_lambda(u_eff)`
    #[serde(default)]
    pub effective_lambda: f32,
    /// 本次求解策略姿态简标（如 `自动·求稳` / `自动·均衡` / `自动·提速` / `手动·省步`）
    #[serde(default)]
    pub auto_stance_label: String,
}

/// 默认启发式策略/价值评估器（针对 FF14 100 级高难全状态球深度调优）
#[derive(Debug, Default, Clone, Copy)]
pub struct HeuristicEvaluator;

impl PolicyValueEvaluator for HeuristicEvaluator {
    fn evaluate(
        &self,
        state: &ExpertState,
        spec: &ExpertRecipeSpec,
        legal_actions: &[ExpertAction],
    ) -> PolicyValue {
        let value = estimate_state_value(state, spec);
        let priors = compute_action_priors(state, spec, legal_actions);
        PolicyValue { value, priors }
    }
}

// ═══════════════════════════════════════════════════════════
// 确定性收尾预留、禁止过早低品完工与非线性品质奖励核心
// ═══════════════════════════════════════════════════════════

/// 收尾剩余进展所需的确定性最小资源预留（按最坏白球估计）
#[derive(Debug, Clone, Copy)]
struct FinishReserve {
    /// 启动收尾链所需的最小当前耐久（含最后一步 >= 1 耐久及坯料满威力的耐久要求）
    min_dur: u16,
    /// 确定性收尾所需最小 CP
    min_cp: u16,
    /// 至少需要的进度步数
    min_steps: u8,
}

#[inline]
fn base_normal_synth_potencies(spec: &ExpertRecipeSpec) -> (u32, u32, u32) {
    let bp = spec.base_progress.max(1);
    let basic_pot = if spec.job_level < 31 { 100 } else { 120 };
    let p_basic = bp * basic_pot / 100;
    let p_careful = if spec.job_level >= ExpertAction::CarefulSynthesis.level_requirement() {
        let careful_pot = if spec.job_level < 82 { 150 } else { 180 };
        bp * careful_pot / 100
    } else {
        0
    };
    let p_ground = if spec.job_level >= ExpertAction::Groundwork.level_requirement() {
        let ground_pot = if spec.job_level < 86 { 300 } else { 360 };
        bp * ground_pot / 100
    } else {
        0
    };
    (p_basic, p_careful, p_ground)
}

/// 计算当前状态在「后续全白球 + 100% 确定性动作」下收尾剩余进展的最少耐久与 CP 预留
fn compute_finish_reserve(state: &ExpertState, spec: &ExpertRecipeSpec) -> FinishReserve {
    let prog_rem = spec.max_progress.saturating_sub(state.progress);
    if prog_rem == 0 {
        return FinishReserve {
            min_dur: 0,
            min_cp: 0,
            min_steps: 0,
        };
    }

    let has_veneration = spec.job_level >= ExpertAction::Veneration.level_requirement();
    let has_careful = spec.job_level >= ExpertAction::CarefulSynthesis.level_requirement();
    let has_groundwork = spec.job_level >= ExpertAction::Groundwork.level_requirement();

    let (p_basic, p_careful, p_ground) = base_normal_synth_potencies(spec);
    let p_vene_basic = (p_basic * 150) / 100;
    let p_vene_careful = (p_careful * 150) / 100;
    let p_vene_ground = (p_ground * 150) / 100;

    // 1. 1 步 0CP 制作即可完工
    if prog_rem <= p_basic {
        return FinishReserve {
            min_dur: 1,
            min_cp: 0,
            min_steps: 1,
        };
    }
    // 2. 1 步模范制作 (7 CP) 或已有崇敬下 1 步制作 (0 CP)
    if state.buffs.veneration >= 1 && prog_rem <= p_vene_basic {
        return FinishReserve {
            min_dur: 1,
            min_cp: 0,
            min_steps: 1,
        };
    }
    if has_careful && prog_rem <= p_careful {
        return FinishReserve {
            min_dur: 1,
            min_cp: 7,
            min_steps: 1,
        };
    }
    // 3. 2 步制作 (0 CP, 11 dur) 或 已有崇敬+模范 (7 CP, 1 dur)
    if prog_rem <= p_basic * 2 {
        let can_one_step_vene_careful =
            has_careful && state.buffs.veneration >= 1 && prog_rem <= p_vene_careful;
        return FinishReserve {
            min_dur: if can_one_step_vene_careful {
                1
            } else if state.buffs.waste_not >= 1 {
                6
            } else {
                11
            },
            min_cp: if can_one_step_vene_careful { 7 } else { 0 },
            min_steps: 2,
        };
    }
    // 4. 崇敬+模范 (1 步耐久)
    if has_careful && (state.buffs.veneration >= 1 || has_veneration) && prog_rem <= p_vene_careful
    {
        let cp = if state.buffs.veneration >= 1 { 7 } else { 25 };
        return FinishReserve {
            min_dur: 1,
            min_cp: cp,
            min_steps: if state.buffs.veneration >= 1 { 1 } else { 2 },
        };
    }
    // 5. 2 步模范制作 (14 CP, 11 dur) — 等同于满威力坯料但更省耐久和 CP
    if has_careful && prog_rem <= p_careful * 2 {
        return FinishReserve {
            min_dur: if state.buffs.waste_not >= 1 { 6 } else { 11 },
            min_cp: 14,
            min_steps: 2,
        };
    }
    // 6. 崇敬 + 坯料制作 或 崇敬 + 2 步模范
    if has_veneration
        && (has_groundwork || has_careful)
        && prog_rem <= p_vene_ground.max(p_vene_careful * 2)
    {
        let vene_cp = if state.buffs.veneration >= 2 { 0 } else { 18 };
        if has_careful && prog_rem <= p_vene_careful * 2 {
            return FinishReserve {
                min_dur: if state.buffs.waste_not >= 2 { 6 } else { 11 },
                min_cp: vene_cp + 14,
                min_steps: 3,
            };
        }
        if has_groundwork {
            return FinishReserve {
                min_dur: if state.buffs.trained_perfection_active {
                    1
                } else if state.buffs.waste_not >= 1 {
                    10
                } else {
                    20
                },
                min_cp: vene_cp + 18,
                min_steps: 2,
            };
        }
    }

    // 7. 较大剩余进展：按当前等级已解锁的最优确定性作业组合估算收尾资源
    if has_groundwork && has_veneration {
        let unit_p = p_vene_ground.max(1);
        let gw_steps = prog_rem.div_ceil(unit_p).min(12) as u16;
        let vene_casts = gw_steps.div_ceil(4);
        let vene_cp = if state.buffs.veneration >= 2 {
            vene_casts.saturating_sub(1) * 18
        } else {
            vene_casts * 18
        };
        let min_dur = (gw_steps * 20).saturating_sub(if state.buffs.trained_perfection_active {
            20
        } else {
            0
        });
        let min_cp = vene_cp + gw_steps * 18;
        return FinishReserve {
            min_dur: min_dur.max(1),
            min_cp,
            min_steps: (gw_steps + vene_casts).min(20) as u8,
        };
    }

    if has_careful && has_veneration {
        let unit_p = p_vene_careful.max(1);
        let synth_steps = prog_rem.div_ceil(unit_p).min(60) as u16;
        let vene_casts = synth_steps
            .saturating_sub(u16::from(state.buffs.veneration))
            .div_ceil(4);
        let eff_wn = state
            .buffs
            .waste_not
            .saturating_sub(vene_casts.min(u16::from(u8::MAX)) as u8);
        let pre_steps = synth_steps.saturating_sub(1);
        let wn_cover = pre_steps.min(u16::from(eff_wn));
        let min_dur = (pre_steps - wn_cover) * 10 + wn_cover * 5 + 1;
        let min_cp = vene_casts * 18 + synth_steps * 7;
        return FinishReserve {
            min_dur: min_dur.max(1),
            min_cp,
            min_steps: (synth_steps + vene_casts).min(20) as u8,
        };
    }

    if has_veneration {
        let unit_p = p_vene_basic.max(1);
        let synth_steps = prog_rem.div_ceil(unit_p).min(60) as u16;
        let vene_casts = synth_steps
            .saturating_sub(u16::from(state.buffs.veneration))
            .div_ceil(4);
        let eff_wn = state
            .buffs
            .waste_not
            .saturating_sub(vene_casts.min(u16::from(u8::MAX)) as u8);
        let pre_steps = synth_steps.saturating_sub(1);
        let wn_cover = pre_steps.min(u16::from(eff_wn));
        let min_dur = (pre_steps - wn_cover) * 10 + wn_cover * 5 + 1;
        let min_cp = vene_casts * 18;
        return FinishReserve {
            min_dur: min_dur.max(1),
            min_cp,
            min_steps: (synth_steps + vene_casts).min(20) as u8,
        };
    }

    // Lv < 15：仅解锁 0 CP 制作（无崇敬、无模范制作、无坯料制作）
    let basic_steps = prog_rem.div_ceil(p_basic.max(1)).min(60) as u16;
    let pre_steps = basic_steps.saturating_sub(1);
    let wn_cover = pre_steps.min(u16::from(state.buffs.waste_not));
    let min_dur = (pre_steps - wn_cover) * 10 + wn_cover * 5 + 1;
    FinishReserve {
        min_dur: min_dur.max(1),
        min_cp: 0,
        min_steps: basic_steps.min(20) as u8,
    }
}

/// 判断给定状态是否仍可在后续全白球下以确定性动作稳妥完工（允许包含精修/巧夺天工/掌握回耐）
fn can_finish_deterministically(state: &ExpertState, spec: &ExpertRecipeSpec) -> bool {
    if state.is_completed(spec) {
        return true;
    }
    if state.durability == 0 {
        return false;
    }

    let prog_rem = spec.max_progress.saturating_sub(state.progress);
    let has_veneration = spec.job_level >= ExpertAction::Veneration.level_requirement();
    let has_careful = spec.job_level >= ExpertAction::CarefulSynthesis.level_requirement();
    let has_groundwork = spec.job_level >= ExpertAction::Groundwork.level_requirement();
    let has_master_mend = spec.job_level >= ExpertAction::MasterMend.level_requirement();
    let has_manipulation = spec.job_level >= ExpertAction::Manipulation.level_requirement()
        && spec.manipulation_unlocked;
    let has_immaculate = spec.job_level >= ExpertAction::ImmaculateMend.level_requirement();
    let has_tp = spec.job_level >= ExpertAction::TrainedPerfection.level_requirement();

    let (p_basic, p_careful, p_ground) = base_normal_synth_potencies(spec);
    let p_vene_basic = (p_basic * 150) / 100;
    let p_vene_careful = (p_careful * 150) / 100;
    let p_vene_ground = (p_ground * 150) / 100;

    // 立即一步确定性完工检查
    if prog_rem <= p_basic {
        return true;
    }
    if has_careful && prog_rem <= p_careful && state.cp >= 7 {
        return true;
    }
    if state.buffs.veneration >= 1 && prog_rem <= p_vene_basic {
        return true;
    }
    if !has_groundwork && has_veneration && prog_rem <= p_vene_basic && state.cp >= 18 {
        return true;
    }
    if has_careful && state.buffs.veneration >= 1 && prog_rem <= p_vene_careful && state.cp >= 7 {
        return true;
    }
    if has_careful && has_veneration && prog_rem <= p_vene_careful && state.cp >= 25 {
        return true;
    }
    if has_groundwork
        && prog_rem <= p_ground
        && state.cp >= 18
        && (state.durability >= ExpertSim::durability_cost(state, ExpertAction::Groundwork)
            || (has_tp && state.buffs.trained_perfection_available))
    {
        return true;
    }

    // 计入现有持续回复与可用回耐技能后的有效耐久和剩余 CP
    let res = compute_finish_reserve(state, spec);
    let manip_dur = if state.durability > 10 {
        u16::from(state.buffs.manipulation).min(u16::from(res.min_steps)) * 5
    } else {
        0
    };
    let tp_dur = if state.buffs.trained_perfection_active
        || (has_tp && state.buffs.trained_perfection_available)
    {
        20
    } else {
        0
    };
    let direct_dur = state
        .durability
        .saturating_add(manip_dur)
        .saturating_add(tp_dur);
    if direct_dur >= res.min_dur && state.cp >= res.min_cp {
        return true;
    }

    // 低等级（未解锁坯料制作）低 CP 场景：校验纯 0 CP 制作链（允许当前耐久或已解锁精修/掌握补耐完成）
    if !has_groundwork && res.min_cp > 0 {
        let basic_steps = prog_rem.div_ceil(p_basic.max(1)).min(60) as u16;
        let pre_steps = basic_steps.saturating_sub(1);
        let wn_cover = pre_steps.min(u16::from(state.buffs.waste_not));
        let basic_min_dur = ((pre_steps - wn_cover) * 10 + wn_cover * 5 + 1).max(1);
        let basic_manip_dur = if state.durability > 10 {
            u16::from(state.buffs.manipulation).min(basic_steps) * 5
        } else {
            0
        };
        let basic_direct_dur = state.durability.saturating_add(basic_manip_dur);
        if basic_direct_dur >= basic_min_dur {
            return true;
        }
        let need_extra = basic_min_dur.saturating_sub(basic_direct_dur);
        let mut rem_cp = state.cp;
        let mut gained = 0u16;
        while gained < need_extra {
            if has_master_mend && rem_cp >= 88 {
                rem_cp -= 88;
                gained = gained.saturating_add(30);
            } else if has_manipulation && state.durability > 10 && rem_cp >= 96 {
                rem_cp -= 96;
                gained = gained.saturating_add(35);
            } else {
                break;
            }
        }
        if gained >= need_extra {
            return true;
        }
    }

    // 尝试用巧夺天工 / 精修 / 掌握补足收尾耐久
    let need_extra_dur = res.min_dur.saturating_sub(direct_dur);
    let mut rem_cp = state.cp;
    let mut gained_dur = 0u16;
    while gained_dur < need_extra_dur {
        if has_immaculate && spec.max_durability >= 40 && rem_cp >= 112 + res.min_cp {
            rem_cp -= 112;
            gained_dur = gained_dur.saturating_add(spec.max_durability.saturating_sub(10).max(25));
        } else if has_master_mend && rem_cp >= 88 + res.min_cp {
            rem_cp -= 88;
            gained_dur = gained_dur.saturating_add(30);
        } else if has_manipulation && state.durability > 10 && rem_cp >= 96 + res.min_cp {
            rem_cp -= 96;
            gained_dur = gained_dur.saturating_add(35);
        } else {
            break;
        }
    }
    if gained_dur >= need_extra_dur && rem_cp >= res.min_cp {
        return true;
    }

    // 补充检查：崇敬+坯料直接收尾
    if has_groundwork
        && has_veneration
        && prog_rem <= p_vene_ground
        && state.cp >= 36
        && direct_dur >= 20
    {
        return true;
    }

    false
}

/// 检查给定状态是否能安全执行至少一步「直接提升品质」的动作且之后仍能确定性完工
fn can_do_direct_quality_step_safely(state: &ExpertState, spec: &ExpertRecipeSpec) -> bool {
    if state.quality >= spec.max_quality || state.is_terminal(spec) {
        return false;
    }
    const DIRECT_QUAL_ACTIONS: &[ExpertAction] = &[
        ExpertAction::ByregotsBlessing,
        ExpertAction::TrainedFinesse,
        ExpertAction::PreciseTouch,
        ExpertAction::RefinedTouch,
        ExpertAction::AdvancedTouch,
        ExpertAction::StandardTouch,
        ExpertAction::BasicTouch,
        ExpertAction::PrudentTouch,
        ExpertAction::PreparatoryTouch,
        ExpertAction::DaringTouch,
        ExpertAction::HastyTouch,
        ExpertAction::Reflect,
    ];
    for &act in DIRECT_QUAL_ACTIONS {
        if !ExpertSim::is_legal(state, spec, act) {
            continue;
        }
        // 对于有失败概率的仓促/冒进，必须保证失败后也不炸炉且依然能稳妥完工
        let Some(ok_out) = ExpertSim::apply_step(state, spec, act, true, CraftCondition::Normal)
        else {
            continue;
        };
        if ok_out.next_state.is_broken(spec) {
            continue;
        }
        if !can_finish_deterministically(&ok_out.next_state, spec) {
            continue;
        }
        if ExpertSim::success_rate(state, act) < 100 {
            let Some(fail_out) =
                ExpertSim::apply_step(state, spec, act, false, CraftCondition::Normal)
            else {
                continue;
            };
            if fail_out.next_state.is_broken(spec)
                || !can_finish_deterministically(&fail_out.next_state, spec)
            {
                continue;
            }
        }
        return true;
    }
    false
}

/// 判断当前状态在品质未满时，是否仍存在「不提前完工、可继续安全推品质/续航并最终完工」的可行路径
fn has_safe_quality_continuation(state: &ExpertState, spec: &ExpertRecipeSpec) -> bool {
    if state.quality >= spec.max_quality || state.is_terminal(spec) {
        return false;
    }
    // 1. 直接就能安全打一步品质技能并保持可完工
    if can_do_direct_quality_step_safely(state, spec) {
        return true;
    }

    // 2. 通过补耐久/回蓝/省耐/绝技/专心等续航动作打开新的安全推品质空间
    const ENABLERS: &[ExpertAction] = &[
        ExpertAction::ImmaculateMend,
        ExpertAction::MasterMend,
        ExpertAction::Manipulation,
        ExpertAction::TrainedPerfection,
        ExpertAction::TricksOfTheTrade,
        ExpertAction::WasteNot,
        ExpertAction::WasteNot2,
        ExpertAction::HeartAndSoul,
    ];
    for &act in ENABLERS {
        if !ExpertSim::is_legal(state, spec, act) {
            continue;
        }
        // 避免把满耐久/满蓝无意义空放算作有效延续
        match act {
            ExpertAction::ImmaculateMend | ExpertAction::MasterMend
                if state.durability >= spec.max_durability =>
            {
                continue;
            }
            ExpertAction::Manipulation if state.buffs.manipulation >= 2 => continue,
            ExpertAction::WasteNot | ExpertAction::WasteNot2 if state.buffs.waste_not >= 2 => {
                continue;
            }
            ExpertAction::TricksOfTheTrade if state.cp >= spec.max_cp => continue,
            _ => {}
        }
        let Some(out) = ExpertSim::apply_step(state, spec, act, true, CraftCondition::Normal)
        else {
            continue;
        };
        let ns = out.next_state;
        if !ns.is_terminal(spec) && can_do_direct_quality_step_safely(&ns, spec) {
            return true;
        }
    }

    false
}

/// 判断某个动作是否属于「品质仍未满且明明还能继续推品质/续航，却直接把进展推满提前结束制作」
fn is_premature_completion(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    action: ExpertAction,
) -> bool {
    if state.buffs.final_appraisal > 0 {
        return false;
    }
    let p_gain = ExpertSim::progress_gain(state, spec, action);
    if p_gain == 0 || state.progress.saturating_add(p_gain) < spec.max_progress {
        return false;
    }
    let q_gain = ExpertSim::quality_gain(state, spec, action);
    if state.quality.saturating_add(q_gain) >= spec.max_quality {
        return false;
    }
    has_safe_quality_continuation(state, spec)
}

/// 返回严格硬门槛（`RequiredQuality > 0`）配方的最低合格品质门槛 `Some(req_q)`：
/// 在这类配方中，进展满但 `quality < req_q` 时制作直接失败（终局效用严格为 `0.0`，与炸炉完全等价）。
///
/// 对所有 `reqQ == 0` 配方一律返回 `None`，确保常规 HQ、纯完工及收藏品（含 `MultiTier` 与 `TopTier`）
/// 完整保留原有的低耐久防炸炉完工安全护栏：
/// - `spec.is_collectable == true`（收藏品无论目标档位均可低品质保底完工）
/// - `weights.w_hq > 1e-5`（常规可 HQ 配方，NQ 完工仍保有正价值）
/// - `max_quality == 0` 或多档阶梯（`positive_tiers != 1 || tiers[0] < tiers[2]`）
#[inline]
fn hard_threshold_required_quality(spec: &ExpertRecipeSpec) -> Option<u32> {
    if spec.is_collectable || spec.max_quality == 0 {
        return None;
    }
    let weights = spec.effective_utility_weights();
    if weights.w_hq > 1e-5 {
        return None;
    }
    let tiers = spec.effective_quality_tiers();
    let positive_tiers = weights.w_tiers.iter().filter(|&&w| w > 1e-5).count();
    if positive_tiers != 1 || tiers[0] < tiers[2] {
        return None;
    }
    let req_q = weights.effective_max_quality_goal(spec, tiers);
    (req_q > 0).then_some(req_q.min(spec.max_quality))
}

/// 当前是否处于「严格 `reqQ > 0` 硬门槛配方且品质尚未达标（`quality < reqQ`）」区间：
/// 此区间内任何未达标完工效用恒为 `0`，不应触发「保完工」安全护栏。
#[inline]
fn is_unmet_hard_req_q(state: &ExpertState, spec: &ExpertRecipeSpec) -> bool {
    hard_threshold_required_quality(spec).is_some_and(|req_q| state.quality < req_q)
}

/// 判断动作在 `reqQ > 0 && quality < reqQ` 下是否会直接推满进展导致未达标失败（终局效用恒为 `0`）：
/// - 对 100% 确定性作业/精密动作：必然以 `quality + q_gain < reqQ` 立刻失败（若 `DelicateSynthesis` 同回合刚好达标则返回 `false`）；
/// - 对带失败率的作业动作（如 `RapidSynthesis`）：成功即未达标失败（0 收益）、失手则空耗耐久（0 正期望），严格劣于任何非完工生存/提品分支；
/// - 若 `final_appraisal > 0` 则进展封顶在 `max_progress - 1`，不会触发提前失败。
#[inline]
fn is_under_req_q_early_finish(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    action: ExpertAction,
) -> bool {
    let Some(req_q) = hard_threshold_required_quality(spec) else {
        return false;
    };
    if state.quality >= req_q || state.buffs.final_appraisal > 0 {
        return false;
    }
    let p_gain = ExpertSim::progress_gain(state, spec, action);
    if p_gain == 0 || state.progress.saturating_add(p_gain) < spec.max_progress {
        return false;
    }
    let q_gain = ExpertSim::quality_gain(state, spec, action);
    state.quality.saturating_add(q_gain) < req_q
}

/// 判断动作是否属于「当前同类 Buff 仍有剩余回合，无意义重复刷新浪费回合与 CP」的退化操作
#[inline]
fn is_redundant_buff_refresh(state: &ExpertState, action: ExpertAction) -> bool {
    let special_buff_window = matches!(
        state.condition,
        CraftCondition::Primed | CraftCondition::Pliant
    );
    match action {
        // 崇敬 / 改革：剩余 >= 2 回合绝不重开；剩余 == 1 回合时，非长持续/高效球重开必亏 1 回合增益与 18 CP
        ExpertAction::Veneration => {
            state.buffs.veneration >= 2 || (state.buffs.veneration >= 1 && !special_buff_window)
        }
        ExpertAction::Innovation => {
            state.buffs.innovation >= 2 || (state.buffs.innovation >= 1 && !special_buff_window)
        }
        // 阔步：剩余 >= 2 绝不重开；剩余 == 1 仅「良兆」保底延续给下回合红球时有意义
        ExpertAction::GreatStrides => {
            state.buffs.great_strides >= 2
                || (state.buffs.great_strides >= 1 && state.condition != CraftCondition::GoodOmen)
        }
        // 掌握：剩余 >= 3 绝不重开（且重开当回合不会触发旧掌握 +5 回耐）
        ExpertAction::Manipulation => {
            state.buffs.manipulation >= 3 || (state.buffs.manipulation >= 2 && !special_buff_window)
        }
        // 俭约 / 长期俭约：剩余 >= 2~3 回合绝不重开
        ExpertAction::WasteNot => {
            state.buffs.waste_not >= 2 || (state.buffs.waste_not >= 1 && !special_buff_window)
        }
        ExpertAction::WasteNot2 => {
            state.buffs.waste_not >= 3 || (state.buffs.waste_not >= 2 && !special_buff_window)
        }
        // 宇宙稳手：剩余 >= 2 回合绝不重开；剩余 == 1 仅在 Primed 延长至 5 回合时允许考虑
        ExpertAction::StellarSteadyHand => {
            state.steady_hand_left >= 2
                || (state.steady_hand_left >= 1 && state.condition != CraftCondition::Primed)
        }
        // 最终确认：已激活时绝不重复刷新（避免 0 步 1 CP 无限空转）
        ExpertAction::FinalAppraisal => state.buffs.final_appraisal > 0,
        _ => false,
    }
}

/// 判断动作是否会在当前回合确定性导致耐久归零炸炉
#[inline]
fn is_instant_break(state: &ExpertState, spec: &ExpertRecipeSpec, action: ExpertAction) -> bool {
    let d_cost = ExpertSim::durability_cost(state, action);
    if d_cost == 0 || d_cost < state.durability {
        return false;
    }
    let p_gain = ExpertSim::progress_gain(state, spec, action);
    state.buffs.final_appraisal > 0 || state.progress.saturating_add(p_gain) < spec.max_progress
}

/// 判断动作是否属于「带失败概率（<100%）且一旦失手立即耐久归零炸炉」的赌命动作
/// （例如 dur<=10 时的 50%/75% 高速制作，即便成功可能完工，失手就是 100% 炸炉！）
#[inline]
fn is_rng_lethal_gamble(
    state: &ExpertState,
    _spec: &ExpertRecipeSpec,
    action: ExpertAction,
) -> bool {
    if ExpertSim::success_rate(state, action) >= 100 {
        return false;
    }
    let d_cost = ExpertSim::durability_cost(state, action);
    d_cost > 0 && d_cost >= state.durability
}

/// 判断动作是否属于低耐久下会把耐久压进极危线（剩余 <= 5）的高风险随机动作
#[inline]
fn is_low_dur_rng_hazard(state: &ExpertState, action: ExpertAction) -> bool {
    if ExpertSim::success_rate(state, action) >= 100 {
        return false;
    }
    let d_cost = ExpertSim::durability_cost(state, action);
    d_cost > 0 && state.durability.saturating_sub(d_cost) <= 5
}

/// 判断当前状态是否具备可用的安全修耐/续航手段（精修回满 / 精修 / 绝技 / 安全耐久下的掌握）
#[inline]
fn has_safe_durability_recovery(state: &ExpertState, spec: &ExpertRecipeSpec) -> bool {
    if state.durability >= spec.max_durability {
        return false;
    }
    if ExpertSim::is_legal(state, spec, ExpertAction::ImmaculateMend)
        || ExpertSim::is_legal(state, spec, ExpertAction::MasterMend)
    {
        return true;
    }
    if state.durability <= 15 && ExpertSim::is_legal(state, spec, ExpertAction::TrainedPerfection) {
        return true;
    }
    state.durability > 10
        && state.buffs.manipulation <= 1
        && ExpertSim::is_legal(state, spec, ExpertAction::Manipulation)
}

/// 判断动作是否属于「当前可安全修耐时仍低耐久（<=15）硬赌随机耗耐动作（高速/仓促/冒进）」
///
/// 对 `reqQ > 0 && quality < reqQ` 硬门槛配方，未达标保完工无意义，仅拦截失败即炸炉的致命赌命
/// （`is_rng_lethal_gamble`），放开非致命低耐久正期望提品/推进赌招（如结实/安定球 5 耐仓促/冒进）。
#[inline]
fn is_unsafe_low_dur_gamble(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    action: ExpertAction,
) -> bool {
    if is_rng_lethal_gamble(state, spec, action) {
        return true;
    }
    if is_unmet_hard_req_q(state, spec) {
        return false;
    }
    if ExpertSim::success_rate(state, action) >= 100 {
        return false;
    }
    let d_cost = ExpertSim::durability_cost(state, action);
    d_cost > 0 && state.durability <= 15 && has_safe_durability_recovery(state, spec)
}

/// 检查是否存在「100% 确定性一步完工」的动作（用于区分真正安全的最后一步收尾与低耐久赌命）
#[inline]
fn has_deterministic_one_step_finish(state: &ExpertState, spec: &ExpertRecipeSpec) -> bool {
    if state.buffs.final_appraisal > 0 {
        return false;
    }
    const DET_FINISHERS: &[ExpertAction] = &[
        ExpertAction::BasicSynthesis,
        ExpertAction::CarefulSynthesis,
        ExpertAction::IntensiveSynthesis,
        ExpertAction::PrudentSynthesis,
        ExpertAction::Groundwork,
        ExpertAction::DelicateSynthesis,
        ExpertAction::RapidSynthesis,
    ];
    DET_FINISHERS.iter().any(|&a| {
        ExpertSim::is_legal(state, spec, a)
            && ExpertSim::success_rate(state, a) >= 100
            && state
                .progress
                .saturating_add(ExpertSim::progress_gain(state, spec, a))
                >= spec.max_progress
    })
}

/// 强非线性完工价值曲线：
/// - 0 品质提前完工仅得极低保底分（0.02），绝不会高于“保留进展继续推品质”的中间态评估；
/// - 品质越高边际回报越陡峭（高难 `q^2.2`），达到满品质额外跃升至 `1.0`。
#[inline]
fn completed_quality_value(quality: u32, max_quality: u32, is_expert: bool) -> f32 {
    if max_quality == 0 {
        return 1.0;
    }
    let q = (quality as f32 / max_quality as f32).clamp(0.0, 1.0);
    let full_bonus = if quality >= max_quality { 0.14 } else { 0.0 };
    if is_expert {
        (0.02 + 0.84 * q.powf(2.2) + full_bonus).min(1.0)
    } else {
        (0.05 + 0.81 * q.powf(1.8) + full_bonus).min(1.0)
    }
}

/// 计算剩余步数上限（`None` 表示真实游戏无步数截断，使用 `UNLIMITED_FINISH_HORIZON` 作为纯进展查找上界）
/// 若设置了显式单炉步数上限，返回 `Some(rem)`（`step > limit` 或 `Some(0)` 统一映射为 `Some(0)`），否则返回 `None`
#[inline]
fn remaining_steps_horizon(state: &ExpertState, max_steps_limit: Option<u16>) -> u8 {
    match max_steps_limit {
        None => UNLIMITED_FINISH_HORIZON,
        Some(limit) => limit
            .saturating_sub(state.step.saturating_sub(1))
            .min(UNLIMITED_FINISH_HORIZON as u16) as u8,
    }
}

/// 若设置了显式单炉步数上限，返回 `Some(rem)`（`step > limit` 或 `Some(0)` 统一映射为 `Some(0)` 且 `horizon_active = true`），否则返回 `None`
#[inline]
fn explicit_remaining_steps(state: &ExpertState, max_steps_limit: Option<u16>) -> Option<u8> {
    max_steps_limit.map(|limit| {
        limit
            .saturating_sub(state.step.saturating_sub(1))
            .min(UNLIMITED_FINISH_HORIZON as u16) as u8
    })
}

/// 检查常规 4 球配方（可出 `Excellent -> Poor`）下候选斩杀序列是否具备最坏黑球免疫性：
/// 对序列中每一个可能令下一步掷出 `Excellent`（从而令再下一步必吃 `Poor` 0.5x 品质）的时机，
/// 校验「按原计划硬吃 Poor 仍满品完工」或「遇到 Excellent 当场转打确定性品质技满品且可确定性完工」。
fn is_kill_zone_poor_safe(
    start_state: &ExpertState,
    spec: &ExpertRecipeSpec,
    seq: &[ExpertAction],
    horizon: u8,
) -> bool {
    if spec.is_expert || seq.len() <= 1 {
        return true;
    }
    let can_roll_excellent = spec
        .conditions
        .fresh_distribution()
        .iter()
        .any(|&(c, p)| c == CraftCondition::Excellent && p > 1e-6);
    if !can_roll_excellent {
        return true;
    }

    const PIVOT_QUALITY_ACTIONS: [ExpertAction; 10] = [
        ExpertAction::ByregotsBlessing,
        ExpertAction::PreparatoryTouch,
        ExpertAction::AdvancedTouch,
        ExpertAction::StandardTouch,
        ExpertAction::BasicTouch,
        ExpertAction::PrudentTouch,
        ExpertAction::RefinedTouch,
        ExpertAction::TrainedFinesse,
        ExpertAction::PreciseTouch,
        ExpertAction::DelicateSynthesis,
    ];

    let mut cur = *start_state;
    let mut adv_used = 0u8;

    for idx in 0..seq.len() {
        let act = seq[idx];
        let can_roll_exc_next = act.advances_step()
            && cur.condition != CraftCondition::GoodOmen
            && cur.condition != CraftCondition::Excellent;
        let nominal_next_cond = match cur.condition {
            CraftCondition::GoodOmen => CraftCondition::Good,
            CraftCondition::Excellent => CraftCondition::Poor,
            _ => CraftCondition::Normal,
        };

        if can_roll_exc_next && idx + 1 < seq.len() {
            // 模拟在 seq[idx] 之后意外掷出 Excellent（从而 seq[idx+1] 面对 Excellent，seq[idx+2] 必吃 Poor）
            if let Some(exc_out) =
                ExpertSim::apply_step(&cur, spec, act, true, CraftCondition::Excellent)
            {
                let exc_state = exc_out.next_state;
                if !exc_state.is_terminal(spec) {
                    let rem_after_idx = horizon.saturating_sub(adv_used + 1);

                    // 策略 A：沿原计划继续（seq[idx+1] 吃 Excellent，seq[idx+2] 硬吃 Poor）仍满品完工
                    let mut sim_st = exc_state;
                    let mut plan_survives = true;
                    for &rem_act in &seq[idx + 1..] {
                        if !ExpertSim::is_legal(&sim_st, spec, rem_act) {
                            plan_survives = false;
                            break;
                        }
                        let nc = match sim_st.condition {
                            CraftCondition::GoodOmen => CraftCondition::Good,
                            CraftCondition::Excellent => CraftCondition::Poor,
                            _ => CraftCondition::Normal,
                        };
                        let Some(out) = ExpertSim::apply_step(&sim_st, spec, rem_act, true, nc)
                        else {
                            plan_survives = false;
                            break;
                        };
                        sim_st = out.next_state;
                        if sim_st.is_broken(spec) {
                            plan_survives = false;
                            break;
                        }
                        if sim_st.is_completed(spec) {
                            break;
                        }
                    }
                    let plan_ok = plan_survives
                        && sim_st.is_completed(spec)
                        && sim_st.quality >= spec.max_quality;

                    if !plan_ok {
                        // 策略 B：在 Excellent 当回合立刻转打确定性品质技满品且剩余资源可确定性完工
                        let mut pivot_ok = false;
                        for &qa in &PIVOT_QUALITY_ACTIONS {
                            if !ExpertSim::is_legal(&exc_state, spec, qa)
                                || ExpertSim::success_rate(&exc_state, qa) < 100
                            {
                                continue;
                            }
                            let Some(p_out) = ExpertSim::apply_step(
                                &exc_state,
                                spec,
                                qa,
                                true,
                                CraftCondition::Poor,
                            ) else {
                                continue;
                            };
                            let ns = p_out.next_state;
                            if ns.is_broken(spec) || ns.quality < spec.max_quality {
                                continue;
                            }
                            let rem_after_pivot = if qa.advances_step() {
                                rem_after_idx.saturating_sub(1)
                            } else {
                                rem_after_idx
                            };
                            if ns.is_completed(spec)
                                || with_tls_finish_oracle(|o| {
                                    o.can_finish(&ns, spec, rem_after_pivot)
                                })
                            {
                                pivot_ok = true;
                                break;
                            }
                        }
                        if !pivot_ok {
                            return false;
                        }
                    }
                }
            }
        }

        let Some(step_out) = ExpertSim::apply_step(&cur, spec, act, true, nominal_next_cond) else {
            return false;
        };
        if act.advances_step() {
            adv_used = adv_used.saturating_add(1);
        }
        cur = step_out.next_state;
        if cur.is_terminal(spec) {
            break;
        }
    }

    true
}

/// 快速确定性斩杀检测器：
/// 判断当前状态在「后续全白球 + 100% 确定性动作」下是否已可稳保满品质收尾（含常规 4 球防黑球校验）。
/// 若在斩杀线内，返回 `(首步稳健动作, 预计收尾步数)`。
pub fn detect_deterministic_kill_zone(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
) -> Option<(ExpertAction, usize)> {
    detect_deterministic_kill_zone_with_horizon(state, spec, None)
}

/// 带可选剩余步数上限的确定性斩杀检测器：
/// 1. 若品质已达目标（`state.quality >= spec.max_quality`），直接调用 `ProgressFinishOracle::find_min_step_finish_sequence` 零延迟返回最短确定性收尾；
/// 2. 若首步可合法施放「工匠的神速技巧」（`TrainedEye`）且剩余资源可由纯进展 Oracle 确定性完工，记录该天然 Poor-safe 快速方案，并仅在严格更短深度内搜索更优解；
/// 3. 否则在 `min(12, horizon)` 深度内束搜索，并对常规 4 球配方施加最坏 `Excellent -> Poor` 安全校验。
pub fn detect_deterministic_kill_zone_with_horizon(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    max_steps_rem: Option<u8>,
) -> Option<(ExpertAction, usize)> {
    if state.is_terminal(spec) {
        return None;
    }
    let horizon = max_steps_rem
        .unwrap_or(UNLIMITED_FINISH_HORIZON)
        .min(UNLIMITED_FINISH_HORIZON);
    if horizon == 0 {
        return None;
    }

    // 品质已达目标：直接走独立纯进展 Oracle 最短步数确定性收尾（零延迟压缩尾盘步数与风险）
    if state.quality >= spec.max_quality {
        if let Some(seq) =
            with_tls_finish_oracle(|o| o.find_min_step_finish_sequence(state, spec, horizon))
            && let Some(&first_act) = seq.first()
        {
            let adv_steps = seq.iter().filter(|a| a.advances_step()).count().max(1);
            return Some((first_act, adv_steps));
        }
        return None;
    }

    // 1.5 首步「工匠的神速技巧」确定性满品 + 纯进展最短收尾快速通道：
    // TrainedEye 100% 成功一步满品，后续纯进展收尾天然免疫 Good/Excellent/Poor 球色波动；
    // 若存在严格更短步数（如极低级配方 1 步 DelicateSynthesis 直接满品完工），下方束搜索仅需搜索 < te_steps 的深度。
    let trained_eye_hit: Option<(ExpertAction, usize)> = if horizon >= 2
        && ExpertSim::is_legal(state, spec, ExpertAction::TrainedEye)
    {
        ExpertSim::apply_step(
            state,
            spec,
            ExpertAction::TrainedEye,
            true,
            CraftCondition::Normal,
        )
        .filter(|out| !out.next_state.is_broken(spec) && out.next_state.quality >= spec.max_quality)
        .and_then(|out| {
            with_tls_finish_oracle(|o| {
                o.find_min_step_finish_sequence(&out.next_state, spec, horizon.saturating_sub(1))
            })
        })
        .map(|seq| {
            let fin_adv = seq.iter().filter(|a| a.advances_step()).count().max(1);
            (ExpertAction::TrainedEye, 1 + fin_adv)
        })
    } else {
        None
    };

    // 限制步数与节点数，保证耗时 < 3ms
    const MAX_DEPTH: usize = 12;
    const BEAM_WIDTH: usize = 40;
    let depth_limit = MAX_DEPTH
        .min(usize::from(horizon))
        .min(trained_eye_hit.map_or(usize::MAX, |(_, s)| s.saturating_sub(1)));
    if depth_limit == 0 {
        return trained_eye_hit;
    }

    // 若当前品质差距远超剩余 CP/耐久可产生的上限，快速剪枝退出
    let qual_rem = spec.max_quality.saturating_sub(state.quality);
    if qual_rem > 0 && estimate_max_reachable_quality(state, spec) < spec.max_quality {
        return trained_eye_hit;
    }

    // 仅使用 100% 成功率的收尾相关动作
    const FINISH_ACTIONS: &[ExpertAction] = &[
        ExpertAction::ByregotsBlessing,
        ExpertAction::GreatStrides,
        ExpertAction::Innovation,
        ExpertAction::QuickInnovation,
        ExpertAction::TrainedFinesse,
        ExpertAction::BasicTouch,
        ExpertAction::StandardTouch,
        ExpertAction::AdvancedTouch,
        ExpertAction::PrudentTouch,
        ExpertAction::PreparatoryTouch,
        ExpertAction::PreciseTouch,
        ExpertAction::RefinedTouch,
        ExpertAction::DelicateSynthesis,
        ExpertAction::Veneration,
        ExpertAction::Groundwork,
        ExpertAction::CarefulSynthesis,
        ExpertAction::BasicSynthesis,
        ExpertAction::PrudentSynthesis,
        ExpertAction::IntensiveSynthesis,
        ExpertAction::MasterMend,
        ExpertAction::ImmaculateMend,
        ExpertAction::TrainedPerfection,
        ExpertAction::TricksOfTheTrade,
        ExpertAction::HeartAndSoul,
        ExpertAction::Observe,
        ExpertAction::StellarSteadyHand,
        ExpertAction::RapidSynthesis,
        ExpertAction::HastyTouch,
        ExpertAction::DaringTouch,
    ];

    type KillBeamKey = (u16, u32, u32, u16, u8, u8, u8, u8, u8);
    #[derive(Clone, Copy)]
    struct KillBeamNode {
        state: ExpertState,
        seq: [ExpertAction; MAX_DEPTH],
        seq_len: u8,
        score: f32,
    }
    let mut frontier: Vec<KillBeamNode> = vec![KillBeamNode {
        state: *state,
        seq: [ExpertAction::BasicSynthesis; MAX_DEPTH],
        seq_len: 0,
        score: 0.0,
    }];

    for depth in 1..=depth_limit {
        let mut next_layer: Vec<KillBeamNode> = Vec::new();
        let mut seen: HashMap<KillBeamKey, usize> = HashMap::new();

        for node in &frontier {
            let cur = &node.state;
            let cond_next = match cur.condition {
                CraftCondition::GoodOmen => CraftCondition::Good,
                CraftCondition::Excellent => CraftCondition::Poor,
                _ => CraftCondition::Normal,
            };
            for &act in FINISH_ACTIONS {
                if !ExpertSim::is_legal(cur, spec, act)
                    || ExpertSim::success_rate(cur, act) < 100
                    || is_redundant_buff_refresh(cur, act)
                {
                    continue;
                }
                let Some(out) = ExpertSim::apply_step(cur, spec, act, true, cond_next) else {
                    continue;
                };
                let ns = out.next_state;
                let mut next_seq = node.seq;
                let next_len = usize::from(node.seq_len);
                next_seq[next_len] = act;
                let next_len_u8 = node.seq_len + 1;

                if ns.is_completed(spec) {
                    if ns.quality >= spec.max_quality
                        && is_kill_zone_poor_safe(
                            state,
                            spec,
                            &next_seq[..usize::from(next_len_u8)],
                            horizon,
                        )
                    {
                        return Some((next_seq[0], depth));
                    }
                    continue;
                }
                if ns.is_broken(spec) {
                    continue;
                }

                // 快速剪枝：若当前分支已无可能满品质则丢弃
                if ns.quality < spec.max_quality
                    && estimate_max_reachable_quality(&ns, spec) < spec.max_quality
                {
                    continue;
                }

                let key = (
                    ns.durability,
                    ns.progress / 32,
                    ns.quality / 64,
                    ns.cp,
                    ns.buffs.inner_quiet,
                    ns.buffs.innovation,
                    ns.buffs.great_strides,
                    ns.buffs.veneration,
                    ns.steady_hand_left,
                );
                if seen.contains_key(&key) {
                    continue;
                }
                seen.insert(key, next_layer.len());

                let q_ratio = if spec.max_quality == 0 {
                    1.0
                } else {
                    ns.quality as f32 / spec.max_quality as f32
                };
                let p_ratio = ns.progress as f32 / spec.max_progress.max(1) as f32;
                let score = q_ratio * 2.2
                    + p_ratio * 0.9
                    + f32::from(ns.cp) * 0.0015
                    + f32::from(ns.durability) * 0.008
                    + if ns.buffs.great_strides > 0 && ns.buffs.inner_quiet >= 6 {
                        0.18
                    } else {
                        0.0
                    }
                    + if ns.buffs.innovation > 0 && ns.quality < spec.max_quality {
                        0.12
                    } else {
                        0.0
                    };
                next_layer.push(KillBeamNode {
                    state: ns,
                    seq: next_seq,
                    seq_len: next_len_u8,
                    score,
                });
            }
        }

        if next_layer.is_empty() {
            break;
        }
        next_layer.sort_by(|a, b| b.score.total_cmp(&a.score));
        next_layer.truncate(BEAM_WIDTH);
        frontier = next_layer;
    }

    trained_eye_hit
}

/// 快速上界估计：当前状态在剩余 CP 与耐久下最多还可获得多少品质（用于斩杀线剪枝）
fn estimate_max_reachable_quality(state: &ExpertState, spec: &ExpertRecipeSpec) -> u32 {
    if state.quality >= spec.max_quality {
        return spec.max_quality;
    }
    let has_tp = spec.job_level >= ExpertAction::TrainedPerfection.level_requirement();
    let has_immaculate = spec.job_level >= ExpertAction::ImmaculateMend.level_requirement();
    let has_manipulation = spec.job_level >= ExpertAction::Manipulation.level_requirement()
        && spec.manipulation_unlocked;
    let has_master_mend = spec.job_level >= ExpertAction::MasterMend.level_requirement();
    let eff_dur = u32::from(state.durability)
        + u32::from(state.buffs.manipulation) * 5
        + if state.buffs.trained_perfection_active
            || (has_tp && state.buffs.trained_perfection_available)
        {
            20
        } else {
            0
        }
        + if has_immaculate && state.cp >= 112 {
            u32::from(spec.max_durability)
        } else if has_manipulation && state.cp >= 96 {
            40
        } else if has_master_mend && state.cp >= 88 {
            30
        } else {
            0
        };
    let iq = u32::from(state.buffs.inner_quiet).min(10);
    let best_iq = (iq + (eff_dur / 10).min(4)).min(10);
    let byregot_pot = 100 + 20 * best_iq;
    let byregot_cap = (u64::from(spec.base_quality)
        * u64::from(byregot_pot)
        * u64::from(100 + 10 * best_iq)
        * 250
        / 1_000_000) as u32;
    let extra_touches = (u32::from(state.cp) / 18).min(eff_dur / 5 + 2);
    let touch_cap = extra_touches * spec.base_quality * 3;
    state
        .quality
        .saturating_add(byregot_cap)
        .saturating_add(touch_cap)
}

/// 多线程 Chance-Node Expecti-MCTS / RL-SH-Det / RL-PUCT / Pure-RL 实时在线高难求解器
pub struct ExpertOnlineSolver {
    evaluator: Arc<dyn PolicyValueEvaluator>,
    neural: Option<Arc<MlpPolicyValueEvaluator>>,
    engine: ExpertSolverEngine,
    config: ExpertSolverConfig,
    sh_det: ShDetConfig,
    sh_det_explicit: bool,
    /// 单制作会话内跨步复用的有界 DAG 搜索树（按需懒初始化，0ms 冷启动）
    search_cache: Mutex<Option<PersistentRlTree>>,
    /// 懒初始化的持久化多线程共享 DAG 搜索池（`num_threads - 1` 工作线程，Drop 优雅退出）
    par_pool: Mutex<Option<PersistentSearchPool>>,
    reset_epoch: Arc<AtomicU64>,
}

impl Default for ExpertOnlineSolver {
    fn default() -> Self {
        Self::new(Arc::new(HeuristicEvaluator), ExpertSolverConfig::default())
    }
}

impl ExpertOnlineSolver {
    pub fn new(evaluator: Arc<dyn PolicyValueEvaluator>, config: ExpertSolverConfig) -> Self {
        Self {
            evaluator,
            neural: None,
            engine: ExpertSolverEngine::HeuristicMcts,
            config,
            sh_det: ShDetConfig::default(),
            sh_det_explicit: false,
            search_cache: Mutex::new(None),
            par_pool: Mutex::new(None),
            reset_epoch: Arc::new(AtomicU64::new(0)),
        }
    }

    /// 构造指定引擎模式的求解器；当选择 RL 模式但未提供权重时，自动平滑回退到 `HeuristicMcts`
    pub fn with_engine(
        engine: ExpertSolverEngine,
        neural: Option<Arc<MlpPolicyValueEvaluator>>,
        config: ExpertSolverConfig,
    ) -> Self {
        let evaluator: Arc<dyn PolicyValueEvaluator> = Arc::new(HeuristicEvaluator);
        Self {
            evaluator,
            neural,
            engine,
            config,
            sh_det: ShDetConfig::default(),
            sh_det_explicit: false,
            search_cache: Mutex::new(None),
            par_pool: Mutex::new(None),
            reset_epoch: Arc::new(AtomicU64::new(0)),
        }
    }

    /// 构造默认优先的 Time-Adaptive Sequential Halving (`SH-Det`) 实时求解器
    pub fn rl_sh_det(neural: Arc<MlpPolicyValueEvaluator>, config: ExpertSolverConfig) -> Self {
        Self::with_engine(ExpertSolverEngine::RlShDet, Some(neural), config)
    }

    pub fn rl_puct(neural: Arc<MlpPolicyValueEvaluator>, config: ExpertSolverConfig) -> Self {
        Self::with_engine(ExpertSolverEngine::RlPuct, Some(neural), config)
    }

    pub fn pure_rl(neural: Arc<MlpPolicyValueEvaluator>, config: ExpertSolverConfig) -> Self {
        Self::with_engine(ExpertSolverEngine::PureRl, Some(neural), config)
    }

    /// 直接以已加载的 `ICXV abi=1` 模型构造在线求解器（支持 `PureRl` / `RlPuct` / `RlShDet`）
    pub fn from_icxv(
        model: IcxvModel,
        engine: ExpertSolverEngine,
        config: ExpertSolverConfig,
    ) -> Self {
        Self::with_engine(
            engine,
            Some(Arc::new(MlpPolicyValueEvaluator::from_icxv(model, None))),
            config,
        )
    }

    /// 按前 4 字节魔数（`b"ICXV"` vs `b"EXPV"`）透明加载两代权重并构造求解器
    pub fn from_bytes(
        bytes: &[u8],
        engine: ExpertSolverEngine,
        config: ExpertSolverConfig,
    ) -> Result<Self, String> {
        let eval = Arc::new(MlpPolicyValueEvaluator::from_bytes(bytes)?);
        Ok(Self::with_engine(engine, Some(eval), config))
    }

    /// 从文件路径按魔数透明加载 `EXPV v1..v5` 或 `ICXV abi=1` 权重并构造求解器
    pub fn from_file(
        path: &Path,
        engine: ExpertSolverEngine,
        config: ExpertSolverConfig,
    ) -> Result<Self, String> {
        let eval = Arc::new(MlpPolicyValueEvaluator::load_from_file(path)?);
        Ok(Self::with_engine(engine, Some(eval), config))
    }

    pub fn heuristic(config: ExpertSolverConfig) -> Self {
        Self::with_engine(ExpertSolverEngine::HeuristicMcts, None, config)
    }

    /// 返回当前实际生效的求解引擎（RL 权重缺失时自动回退至 `HeuristicMcts`）
    pub fn effective_engine(&self) -> ExpertSolverEngine {
        match self.engine {
            ExpertSolverEngine::RlShDet if self.neural.is_some() => ExpertSolverEngine::RlShDet,
            ExpertSolverEngine::RlPuct if self.neural.is_some() => ExpertSolverEngine::RlPuct,
            ExpertSolverEngine::PureRl if self.neural.is_some() => ExpertSolverEngine::PureRl,
            _ => ExpertSolverEngine::HeuristicMcts,
        }
    }

    pub fn with_sh_det_config(mut self, sh_det: ShDetConfig) -> Self {
        self.sh_det = sh_det;
        self.sh_det_explicit = true;
        self
    }

    pub fn sh_det_config(&self) -> &ShDetConfig {
        &self.sh_det
    }

    /// 返回当前加载模型实际生效的 `ShDetConfig`：
    /// 若调用方未显式调用 `with_sh_det_config`，`ICXV abi=1` 自动使用与自博弈/Gumbel AZ 对齐的
    /// `c_scale = 0.30`，`EXPV v1..v5` 严格保持 `c_scale = 1.0` 零回归。
    #[inline]
    pub fn effective_sh_det_config(&self) -> ShDetConfig {
        let is_icxv = self.neural.as_ref().is_some_and(|n| n.model().is_icxv());
        let mut cfg = self.sh_det;
        if is_icxv && !self.sh_det_explicit {
            cfg.c_scale = 0.30;
        }
        cfg
    }

    pub fn with_budget_ms(mut self, budget_ms: u64) -> Self {
        self.config.budget_ms = budget_ms.max(1);
        self
    }

    pub fn with_rl_discount_gamma(mut self, gamma: f32) -> Self {
        if gamma.is_finite() {
            self.config.rl_discount_gamma = gamma.clamp(0.0, 1.0);
        }
        self
    }

    pub fn with_speed_preference(mut self, mode: SpeedPreferenceMode) -> Self {
        self.config.speed_preference = mode.normalized();
        self
    }

    pub fn with_max_steps_limit(mut self, max_steps_limit: Option<u16>) -> Self {
        self.config.max_steps_limit = max_steps_limit.filter(|&v| v > 0);
        self
    }

    pub fn with_collectible_goal_mode(mut self, mode: CollectibleGoalMode) -> Self {
        self.config.collectible_goal_mode = mode;
        self
    }

    pub fn with_tree_reuse(mut self, enabled: bool) -> Self {
        self.config.enable_tree_reuse = enabled;
        self
    }

    pub fn with_decision_backup_mode(mut self, mode: DecisionBackupMode) -> Self {
        self.config.decision_backup_mode = mode;
        self
    }

    pub fn with_adaptive_time(mut self, enabled: bool) -> Self {
        self.config.enable_adaptive_time = enabled;
        self
    }

    /// 显式清空并释放本求解器实例持有的跨步搜索树与置换表内存
    pub fn clear_search_cache(&self) {
        self.reset_epoch.fetch_add(1, Ordering::AcqRel);
        if let Ok(mut guard) = self.search_cache.lock() {
            *guard = None;
        }
        if let Ok(mut pool_guard) = self.par_pool.lock()
            && let Some(ref mut pool) = *pool_guard
            && let Ok(mut tree) = pool.shared_vl_tree.lock()
        {
            tree.initialized = false;
            tree.time_bank_ms = 0.0;
            tree.arena.release_memory();
        }
    }

    /// 跨局清空搜索树内容但保留已分配的固定容量底层缓冲（零堆抖动、防 glibc 碎片）
    pub fn reset_search_cache(&self) {
        self.reset_epoch.fetch_add(1, Ordering::AcqRel);
        if let Ok(mut guard) = self.search_cache.lock()
            && let Some(ref mut tree) = *guard
        {
            tree.initialized = false;
            tree.time_bank_ms = 0.0;
            tree.arena.reset(0, 48);
        }
        if let Ok(mut pool_guard) = self.par_pool.lock()
            && let Some(ref mut pool) = *pool_guard
            && let Ok(mut tree) = pool.shared_vl_tree.lock()
        {
            tree.initialized = false;
            tree.time_bank_ms = 0.0;
            tree.arena.reset(0, 48);
        }
    }

    /// 更新搜索 RNG 种子并同步清空持久化搜索缓存（1T `search_cache` + 4T `par_pool.shared_vl_tree`），
    /// 杜绝跨局复用旧随机流或同配方 step 1 误命中旧 TT 节点。
    pub fn set_seed(&mut self, seed: u64) {
        if self.config.seed != seed {
            self.config.seed = seed;
            self.reset_search_cache();
        }
    }

    pub fn config(&self) -> &ExpertSolverConfig {
        &self.config
    }

    /// 在配置的时间预算内实时求解当前高难状态，返回 Top-K 最优推荐动作与统计指标
    pub fn solve(&self, state: &ExpertState, spec: &ExpertRecipeSpec) -> ExpertSolveOutput {
        self.solve_with_cancel(state, spec, None)
    }

    /// 同 [`Self::solve`]，额外支持协作式取消标志 `cancel`：
    /// 当 `cancel` 变为 `true` 时，正在进行的 MCTS / PUCT / SH-Det 搜索将在数毫秒内安全中止并返回当前已探索的最佳结果。
    pub fn solve_with_cancel(
        &self,
        state: &ExpertState,
        spec: &ExpertRecipeSpec,
        cancel: Option<&AtomicBool>,
    ) -> ExpertSolveOutput {
        // 应用多档目标预设并防御性对齐上限：当画面实测 CP/耐久高于 profile 默认上限时，
        // 自动放宽局部求解规格上限，避免秘诀截断或非法状态导致求解异常。
        let mut eff_spec = self.config.collectible_goal_mode.apply_to_spec(spec);
        eff_spec.max_cp = eff_spec.max_cp.max(state.cp);
        eff_spec.max_durability = eff_spec.max_durability.max(state.durability);

        match self.effective_engine() {
            ExpertSolverEngine::RlShDet => {
                if let Some(ref neural) = self.neural {
                    return self.solve_rl_sh_det(state, &eff_spec, neural, cancel);
                }
            }
            ExpertSolverEngine::PureRl => {
                if let Some(ref neural) = self.neural {
                    return self.solve_pure_rl(state, &eff_spec, neural.as_ref());
                }
            }
            ExpertSolverEngine::RlPuct => {
                if let Some(ref neural) = self.neural {
                    return self.solve_rl_puct(state, &eff_spec, neural, cancel);
                }
            }
            ExpertSolverEngine::HeuristicMcts => {}
        }

        self.solve_heuristic_mcts(state, &eff_spec, cancel)
    }

    /// 模式 2：纯 RL 策略 Argmax + ProgressFinishOracle 达标确定性最短收尾与安全掩码（零搜索，极速响应）
    fn solve_pure_rl(
        &self,
        state: &ExpertState,
        spec: &ExpertRecipeSpec,
        neural: &MlpPolicyValueEvaluator,
    ) -> ExpertSolveOutput {
        let start = Instant::now();
        let legal = ExpertSim::legal_actions(state, spec);
        let tiers = spec.effective_quality_tiers();
        let weights = spec.effective_utility_weights();
        let target_q = weights.effective_max_quality_goal(spec, tiers);
        let quality_met = target_q == 0 || state.quality >= target_q;
        let horizon = remaining_steps_horizon(state, self.config.max_steps_limit);
        if legal.is_empty() {
            let elapsed_us = start.elapsed().as_micros() as u64;
            let completed = state.is_completed(spec);
            let term_win = terminal_winrate(state, spec).unwrap_or(0.0);
            let (u_eff, lambda_eff, stance_label) = resolve_effective_speed_schedule_for_goal(
                self.config.speed_preference,
                term_win,
                quality_met,
            );
            return ExpertSolveOutput {
                recommendations: Vec::new(),
                simulations: 0,
                elapsed_ms: elapsed_us / 1000,
                in_deterministic_kill_zone: false,
                engine_used: ExpertSolverEngine::PureRl,
                elapsed_us,
                win_prob: term_win,
                predicted_completion_prob: if completed { 1.0 } else { 0.0 },
                predicted_max_quality_prob: term_win,
                expected_remaining_steps: completed.then_some(0.0),
                effective_speed_pref: u_eff,
                effective_lambda: lambda_eff,
                auto_stance_label: stance_label,
            };
        }

        // 1. 品质已达配方最高目标：零延迟返回纯进展最短确定性收尾序列
        if quality_met
            && let Some(seq) =
                with_tls_finish_oracle(|o| o.find_min_step_finish_sequence(state, spec, horizon))
            && let Some(&fin_act) = seq.first()
            && !is_instant_break(state, spec, fin_act)
        {
            let fin_steps = seq.iter().filter(|a| a.advances_step()).count().max(1);
            let (u_eff, lambda_eff, stance_label) =
                resolve_effective_speed_schedule_for_goal(self.config.speed_preference, 1.0, true);
            let (delta_cp, delta_dur) = expected_immediate_deltas(state, spec, fin_act);
            let elapsed_us = start.elapsed().as_micros() as u64;
            return ExpertSolveOutput {
                recommendations: vec![ActionRecommendation {
                    action: fin_act,
                    name_cn: fin_act.name_cn().to_string(),
                    expected_quality: state.quality.min(spec.max_quality),
                    max_quality_prob: 1.0,
                    completion_prob: 1.0,
                    visits: 0,
                    delta_cp,
                    delta_durability: delta_dur,
                    strategy_tag: "斩杀收尾".to_string(),
                    policy_prior: Some(1.0),
                    expected_remaining_steps: Some(fin_steps as f32),
                }],
                simulations: 0,
                elapsed_ms: elapsed_us / 1000,
                in_deterministic_kill_zone: true,
                engine_used: ExpertSolverEngine::PureRl,
                elapsed_us,
                win_prob: 1.0,
                predicted_completion_prob: 1.0,
                predicted_max_quality_prob: 1.0,
                expected_remaining_steps: Some(fin_steps as f32),
                effective_speed_pref: u_eff,
                effective_lambda: lambda_eff,
                auto_stance_label: stance_label,
            };
        }

        let probe_u = if self.config.speed_preference.is_auto() {
            AUTO_SPEED_PREF_FLOOR
        } else {
            0.0
        };
        let cons_eval = neural.evaluate_detailed_with_speed_and_horizon(
            state,
            spec,
            &legal,
            probe_u,
            self.config.max_steps_limit,
        );
        let p_cur = cons_eval.value;
        let (u_eff, lambda_eff, stance_label) = resolve_effective_speed_schedule_for_goal(
            self.config.speed_preference,
            p_cur,
            quality_met,
        );
        let eval = if (u_eff - probe_u).abs() > 1e-4 {
            neural.evaluate_detailed_with_speed_and_horizon(
                state,
                spec,
                &legal,
                u_eff,
                self.config.max_steps_limit,
            )
        } else {
            cons_eval
        };
        let has_recovery = has_safe_durability_recovery(state, spec);
        let safe_continuation = target_q > 0 && has_safe_quality_continuation(state, spec);
        let explicit_rem = explicit_remaining_steps(state, self.config.max_steps_limit);
        let unmet_hard_req_q = is_unmet_hard_req_q(state, spec);
        let oracle_safe =
            if !unmet_hard_req_q && is_low_margin_for_finish(state, spec, explicit_rem) {
                Some(with_tls_finish_oracle(|o| {
                    o.safe_action_mask(state, spec, horizon)
                }))
            } else {
                None
            };

        // 对所有合法动作按低裕度 ProgressFinishOracle 确定性完工安全掩码 + 低耐生存护栏 + 严格劣势动作分级
        // 注意：满耐回耐与重复最终确认作为独立 `dominated` 键排在有效动作之后，不标为 `is_hazard` 避免 UI 期望品质误归零
        let duty_pen = sanitize_duty_reserve_penalty(self.config.duty_action_reserve_penalty);
        let mut ranked: Vec<(bool, bool, bool, bool, f32, f32, ExpertAction)> = eval
            .priors
            .iter()
            .map(|&(action, prior)| {
                let oracle_unsafe = oracle_safe
                    .as_ref()
                    .is_some_and(|os| !os.mask[action.bit_index() as usize]);
                let lethal_or_gamble = is_rl_guarded_hazard(state, spec, action, has_recovery);
                let dominated = is_dominated_rl_action(state, spec, action);
                let p_gain = ExpertSim::progress_gain(state, spec, action);
                let q_gain = ExpertSim::quality_gain(state, spec, action);
                let det_finish = state.buffs.final_appraisal == 0
                    && ExpertSim::success_rate(state, action) >= 100
                    && p_gain > 0
                    && state.progress.saturating_add(p_gain) >= spec.max_progress;
                let premature = safe_continuation
                    && det_finish
                    && state.quality.saturating_add(q_gain) < target_q;
                let rank_score = if duty_pen > 0.0 && is_cosmic_duty_action(action) {
                    (prior - duty_pen).max(0.0)
                } else {
                    prior
                };
                (
                    oracle_unsafe,
                    lethal_or_gamble,
                    dominated,
                    premature,
                    rank_score,
                    prior,
                    action,
                )
            })
            .collect();

        ranked.sort_by(|a, b| {
            a.0.cmp(&b.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
                .then_with(|| a.3.cmp(&b.3))
                .then_with(|| b.4.total_cmp(&a.4))
        });

        let expected_q_base = estimate_expected_quality_from_rl(
            state,
            spec,
            eval.value,
            eval.max_quality_prob,
            eval.q_ratio,
        );
        let recs: Vec<ActionRecommendation> = ranked
            .into_iter()
            .take(self.config.top_k.max(1))
            .map(
                |(oracle_unsafe, lethal, _dominated, _, _rank_score, prior, action)| {
                    let is_hazard = lethal
                        || (oracle_safe
                            .as_ref()
                            .is_some_and(|os| os.has_guaranteed_safe)
                            && oracle_unsafe);
                    let (delta_cp, delta_dur) = expected_immediate_deltas(state, spec, action);
                    let p_gain = ExpertSim::progress_gain(state, spec, action);
                    let q_gain = ExpertSim::quality_gain(state, spec, action);
                    let det_finish = state.buffs.final_appraisal == 0
                        && ExpertSim::success_rate(state, action) >= 100
                        && p_gain > 0
                        && state.progress.saturating_add(p_gain) >= spec.max_progress;
                    let expected_quality = if is_hazard {
                        0
                    } else if det_finish {
                        state.quality.saturating_add(q_gain).min(spec.max_quality)
                    } else {
                        expected_q_base
                    };
                    let completion_prob = if is_hazard {
                        0.0
                    } else if det_finish {
                        1.0
                    } else {
                        eval.completion_prob
                    };
                    let max_quality_prob = if is_hazard {
                        0.0
                    } else if det_finish {
                        if expected_quality >= target_q {
                            1.0
                        } else {
                            0.0
                        }
                    } else {
                        eval.max_quality_prob
                    };
                    let expected_remaining_steps = if det_finish {
                        Some(1.0)
                    } else {
                        eval.expected_steps
                    };
                    ActionRecommendation {
                        action,
                        name_cn: action.name_cn().to_string(),
                        expected_quality,
                        max_quality_prob,
                        completion_prob,
                        visits: 0,
                        delta_cp,
                        delta_durability: delta_dur,
                        strategy_tag: classify_strategy_tag_with_ctx(
                            state,
                            spec,
                            action,
                            safe_continuation,
                        )
                        .to_string(),
                        policy_prior: Some(prior),
                        expected_remaining_steps,
                    }
                },
            )
            .collect();

        let elapsed_us = start.elapsed().as_micros() as u64;
        let win_prob = if target_q > 0 {
            eval.max_quality_prob
        } else {
            eval.completion_prob
        };
        let top_steps = recs
            .first()
            .and_then(|r| r.expected_remaining_steps)
            .or(eval.expected_steps);
        ExpertSolveOutput {
            recommendations: recs,
            simulations: 0,
            elapsed_ms: elapsed_us / 1000,
            in_deterministic_kill_zone: false,
            engine_used: ExpertSolverEngine::PureRl,
            elapsed_us,
            win_prob,
            predicted_completion_prob: eval.completion_prob,
            predicted_max_quality_prob: eval.max_quality_prob,
            expected_remaining_steps: top_steps,
            effective_speed_pref: u_eff,
            effective_lambda: lambda_eff,
            auto_stance_label: stance_label,
        }
    }

    /// 模式 0（默认推荐）：RL 策略价值网 + Time-Adaptive Sequential Halving (`SH-Det`) + Completed-Q + 校准 HMM 转移先验
    fn solve_rl_sh_det(
        &self,
        state: &ExpertState,
        spec: &ExpertRecipeSpec,
        neural: &Arc<MlpPolicyValueEvaluator>,
        cancel: Option<&AtomicBool>,
    ) -> ExpertSolveOutput {
        let start = Instant::now();
        let legal = ExpertSim::legal_actions(state, spec);
        if legal.is_empty() {
            let elapsed_us = start.elapsed().as_micros() as u64;
            let completed = state.is_completed(spec);
            let term_win = terminal_winrate(state, spec).unwrap_or(0.0);
            let (u_eff, lambda_eff, stance_label) =
                resolve_effective_speed_schedule(self.config.speed_preference, term_win);
            return ExpertSolveOutput {
                recommendations: Vec::new(),
                simulations: 0,
                elapsed_ms: elapsed_us / 1000,
                in_deterministic_kill_zone: false,
                engine_used: ExpertSolverEngine::RlShDet,
                elapsed_us,
                win_prob: term_win,
                predicted_completion_prob: if completed { 1.0 } else { 0.0 },
                predicted_max_quality_prob: term_win,
                expected_remaining_steps: completed.then_some(0.0),
                effective_speed_pref: u_eff,
                effective_lambda: lambda_eff,
                auto_stance_label: stance_label,
            };
        }

        let tiers = spec.effective_quality_tiers();
        let weights = spec.effective_utility_weights();
        let target_q = weights.effective_max_quality_goal(spec, tiers);
        let quality_met = target_q == 0 || state.quality >= target_q;
        let explicit_rem = explicit_remaining_steps(state, self.config.max_steps_limit);
        let horizon = remaining_steps_horizon(state, self.config.max_steps_limit);
        let safe_continuation = target_q > 0 && has_safe_quality_continuation(state, spec);
        let has_recovery = has_safe_durability_recovery(state, spec);
        let is_conditioned_v5 = true;

        // 1. 极速确定性满品斩杀检测器（含已满品纯进展最短收尾 + 常规 4 球防黑球校验）
        let mut kz_spec = spec.clone();
        kz_spec.max_quality = target_q;
        let kill_hit = detect_deterministic_kill_zone_with_horizon(state, &kz_spec, explicit_rem)
            .filter(|&(act, _)| !is_instant_break(state, spec, act));
        if let Some((kill_act, kill_steps)) = kill_hit {
            let (u_eff, lambda_eff, stance_label) =
                resolve_effective_speed_schedule_for_goal(self.config.speed_preference, 1.0, true);
            let kz_legal = legal.clone();
            let eval = neural.evaluate_detailed_with_speed_and_horizon(
                state,
                spec,
                &kz_legal,
                u_eff,
                self.config.max_steps_limit,
            );
            let prior_map: HashMap<ExpertAction, f32> = eval.priors.iter().copied().collect();
            let mut recs = Vec::with_capacity(self.config.top_k.max(1));
            let (dcp, ddur) = expected_immediate_deltas(state, spec, kill_act);
            recs.push(ActionRecommendation {
                action: kill_act,
                name_cn: kill_act.name_cn().to_string(),
                expected_quality: state.quality.max(target_q).min(spec.max_quality),
                max_quality_prob: 1.0,
                completion_prob: 1.0,
                visits: 1,
                delta_cp: dcp,
                delta_durability: ddur,
                strategy_tag: "斩杀收尾".to_string(),
                policy_prior: prior_map.get(&kill_act).copied(),
                expected_remaining_steps: Some(kill_steps as f32),
            });

            let mut alts: Vec<(bool, f32, ExpertAction)> = eval
                .priors
                .into_iter()
                .filter(|(a, _)| *a != kill_act)
                .map(|(a, p)| (is_rl_guarded_hazard(state, spec, a, has_recovery), p, a))
                .collect();
            alts.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.total_cmp(&a.1)));
            let expected_q_base = estimate_expected_quality_from_rl(
                state,
                spec,
                eval.value,
                eval.max_quality_prob,
                eval.q_ratio,
            );
            for (lethal, prior, act) in alts.into_iter().take(self.config.top_k.saturating_sub(1)) {
                let (adcp, addur) = expected_immediate_deltas(state, spec, act);
                recs.push(ActionRecommendation {
                    action: act,
                    name_cn: act.name_cn().to_string(),
                    expected_quality: if lethal { 0 } else { expected_q_base },
                    max_quality_prob: if lethal { 0.0 } else { eval.max_quality_prob },
                    completion_prob: if lethal { 0.0 } else { eval.completion_prob },
                    visits: 0,
                    delta_cp: adcp,
                    delta_durability: addur,
                    strategy_tag: classify_strategy_tag_with_ctx(
                        state,
                        spec,
                        act,
                        safe_continuation,
                    )
                    .to_string(),
                    policy_prior: Some(prior),
                    expected_remaining_steps: eval.expected_steps,
                });
            }

            let elapsed_us = start.elapsed().as_micros() as u64;
            return ExpertSolveOutput {
                recommendations: recs,
                simulations: 1,
                elapsed_ms: elapsed_us / 1000,
                in_deterministic_kill_zone: true,
                engine_used: ExpertSolverEngine::RlShDet,
                elapsed_us,
                win_prob: 1.0,
                predicted_completion_prob: 1.0,
                predicted_max_quality_prob: 1.0,
                expected_remaining_steps: Some(kill_steps as f32),
                effective_speed_pref: u_eff,
                effective_lambda: lambda_eff,
                auto_stance_label: stance_label,
            };
        }

        let probe_u = if is_conditioned_v5 && self.config.speed_preference.is_auto() {
            AUTO_SPEED_PREF_FLOOR
        } else {
            0.0
        };
        let conservative_eval = neural.evaluate_detailed_with_speed_and_horizon(
            state,
            spec,
            &legal,
            probe_u,
            self.config.max_steps_limit,
        );
        let p_cur = if is_conditioned_v5 {
            conservative_eval.value
        } else if target_q > 0 {
            conservative_eval.max_quality_prob
        } else {
            conservative_eval.completion_prob
        };
        let (u_eff, lambda_eff, stance_label) = resolve_effective_speed_schedule_for_goal(
            self.config.speed_preference,
            p_cur,
            quality_met,
        );

        if legal.len() == 1 {
            let act = legal[0];
            let eval = if is_conditioned_v5 && (u_eff - probe_u).abs() > 1e-4 {
                neural.evaluate_detailed_with_speed_and_horizon(
                    state,
                    spec,
                    &legal,
                    u_eff,
                    self.config.max_steps_limit,
                )
            } else {
                conservative_eval
            };
            let (dcp, ddur) = expected_immediate_deltas(state, spec, act);
            let expected_q = estimate_expected_quality_from_rl(
                state,
                spec,
                eval.value,
                eval.max_quality_prob,
                eval.q_ratio,
            );
            let elapsed_us = start.elapsed().as_micros() as u64;
            return ExpertSolveOutput {
                recommendations: vec![ActionRecommendation {
                    action: act,
                    name_cn: act.name_cn().to_string(),
                    expected_quality: expected_q,
                    max_quality_prob: eval.max_quality_prob,
                    completion_prob: eval.completion_prob,
                    visits: 1,
                    delta_cp: dcp,
                    delta_durability: ddur,
                    strategy_tag: classify_strategy_tag_with_ctx(
                        state,
                        spec,
                        act,
                        safe_continuation,
                    )
                    .to_string(),
                    policy_prior: Some(1.0),
                    expected_remaining_steps: eval.expected_steps,
                }],
                simulations: 1,
                elapsed_ms: elapsed_us / 1000,
                in_deterministic_kill_zone: false,
                engine_used: ExpertSolverEngine::RlShDet,
                elapsed_us,
                win_prob: if target_q > 0 {
                    eval.max_quality_prob
                } else {
                    eval.completion_prob
                },
                predicted_completion_prob: eval.completion_prob,
                predicted_max_quality_prob: eval.max_quality_prob,
                expected_remaining_steps: eval.expected_steps,
                effective_speed_pref: u_eff,
                effective_lambda: lambda_eff,
                auto_stance_label: stance_label,
            };
        }

        // 2. 多线程根并行 Time-Adaptive Sequential Halving (`SH-Det`) + 显式 Chance Node + 跨步 DAG 树复用
        // 树搜索自带多步随机球色前瞻：仅在已满品 / 极危耐久（<=10）/ 显式步数截断临近时施加最坏全白球确定性硬掩码，
        // 避免在中盘错误封杀高难必需的比尔格/高速制作/仓促高期望线路。
        // 注意：对 `reqQ > 0 && quality < reqQ` 硬门槛配方，未达标完工效用恒为 0，禁用纯进展白球完工硬掩码。
        let hard_req_q = hard_threshold_required_quality(spec);
        let unmet_hard_req_q = hard_req_q.is_some_and(|req_q| state.quality < req_q);
        let comp_eps = if hard_req_q.is_some() {
            0.0f64
        } else {
            f64::from(HARD_THRESHOLD_COMPLETION_EPS)
        };
        let use_root_oracle = !unmet_hard_req_q
            && (quality_met || state.durability <= 10 || explicit_rem.is_some_and(|r| r <= 8));
        let oracle_safe_stack = use_root_oracle.then(|| {
            with_tls_finish_oracle(|o| {
                let (_, _, mask, has_safe) = o.safe_action_mask_stack(state, spec, horizon);
                (mask, has_safe)
            })
        });
        let root_safe_mask = oracle_safe_stack
            .as_ref()
            .filter(|(_, has_safe)| *has_safe)
            .map(|(mask, _)| mask);
        let eff_sh_det = self.effective_sh_det_config();
        let root_q_ratio = conservative_eval.q_ratio;
        let effective_budget_ms = self.config.budget_ms.max(1);
        let deadline = start + Duration::from_millis(effective_budget_ms);
        let num_threads = if eff_sh_det.max_sims.is_some() {
            1
        } else {
            self.config.num_threads.clamp(1, 4)
        };

        let mut merged: HashMap<ExpertAction, RlRootActionStats> = HashMap::new();
        let mut total_sims = 0u64;
        let mut root_val_sum = 0.0f64;
        let mut root_comp_sum = 0.0f64;
        let mut root_mq_sum = 0.0f64;
        let mut root_steps_sum = 0.0f64;
        let mut root_visits_total = 0u64;
        let mut root_v_pi_sum = 0.0f64;
        let mut worker_cnt = 0u64;

        let run_primary =
            |root_state: ExpertState, internal_stop: Option<&AtomicBool>| -> RlPuctWorkerResult {
                if self.config.enable_tree_reuse
                    && let Ok(mut cache_guard) = self.search_cache.lock()
                {
                    let tree = cache_guard.get_or_insert_with(PersistentRlTree::new);
                    run_rl_sh_det_worker_persistent_cancel(
                        tree,
                        root_state,
                        spec,
                        neural.as_ref(),
                        &self.config,
                        &eff_sh_det,
                        u_eff,
                        lambda_eff,
                        root_safe_mask,
                        deadline,
                        self.config.seed,
                        cancel,
                        internal_stop,
                    )
                } else {
                    run_rl_sh_det_worker_with_speed_ex_cancel(
                        root_state,
                        spec,
                        neural.as_ref(),
                        &self.config,
                        &eff_sh_det,
                        u_eff,
                        lambda_eff,
                        root_safe_mask,
                        deadline,
                        self.config.seed,
                        0.0,
                        RL_MAX_NODES_SINGLE,
                        cancel,
                        internal_stop,
                    )
                }
            };

        if is_search_cancelled(cancel, None) {
            return self.solve_pure_rl(state, spec, neural.as_ref());
        }

        if num_threads == 1 {
            let res = run_primary(*state, None);
            total_sims = res.sims;
            root_visits_total = res.root_visits;
            root_val_sum = res.root_value_sum;
            root_comp_sum = res.root_completed_sum;
            root_mq_sum = res.root_max_qual_sum;
            root_steps_sum = res.root_steps_sum;
            root_v_pi_sum = f64::from(res.root_v_pi);
            worker_cnt = 1;
            for (act, st) in res.edge_stats {
                merged.insert(act, st);
            }
        } else {
            let needed_workers = num_threads - 1;
            let mut pool_guard = self.par_pool.lock().expect("par_pool lock");
            if pool_guard
                .as_ref()
                .is_some_and(|p| p.num_workers != needed_workers)
            {
                *pool_guard = None;
            }
            let pool = pool_guard.get_or_insert_with(|| PersistentSearchPool::new(needed_workers));
            let all_res = pool.run_rl_sh_det(
                *state,
                spec,
                neural,
                &self.config,
                &eff_sh_det,
                u_eff,
                lambda_eff,
                root_safe_mask.copied(),
                deadline,
                cancel,
                |stop_flag| run_primary(*state, Some(stop_flag)),
            );
            for res in all_res {
                total_sims += res.sims;
                root_visits_total += res.root_visits;
                root_val_sum += res.root_value_sum;
                root_comp_sum += res.root_completed_sum;
                root_mq_sum += res.root_max_qual_sum;
                root_steps_sum += res.root_steps_sum;
                root_v_pi_sum += f64::from(res.root_v_pi);
                worker_cnt += 1;
                for (act, st) in res.edge_stats {
                    let entry = merged.entry(act).or_default();
                    entry.visits += st.visits;
                    entry.prior = st.prior;
                    entry.log_prob = st.log_prob;
                    entry.value_sum += st.value_sum;
                    entry.undisc_sum += st.undisc_sum;
                    entry.undisc_raw_sum += st.undisc_raw_sum;
                    entry.steps_sum += st.steps_sum;
                    entry.terminal_steps_sum += st.terminal_steps_sum;
                    entry.terminal_samples += st.terminal_samples;
                    entry.completed_sum += st.completed_sum;
                    entry.max_qual_sum += st.max_qual_sum;
                }
            }
        }

        if merged.is_empty() {
            return self.solve_pure_rl(state, spec, neural.as_ref());
        }

        // 3. 在合并后的全部根节点边上计算全局 Completed-Q 与 sigma 改进分数，同时叠加低耐与 Auto 安全护栏
        let is_auto_mode = self.config.speed_preference.is_auto();
        let is_universal_v2 = true;
        let legacy_disc_w = f64::from(0.15 + 0.85 * u_eff);

        let mut entries: Vec<(ExpertAction, RlRootActionStats)> = merged
            .into_iter()
            .filter(|(_, st)| st.visits > 0 || st.prior > 0.0)
            .collect();
        entries.sort_by_key(|(act, _)| action_index(*act));

        let n = entries.len();
        let mut log_probs = vec![0.0f32; n];
        let mut priors = vec![0.0f32; n];
        let mut visits_u32 = vec![0u32; n];
        let mut q_vals = vec![0.0f32; n];
        let mut completed_q = vec![0.0f32; n];
        let mut sigma = vec![0.0f32; n];
        let mut improved_probs = vec![0.0f32; n];

        for (i, (_, st)) in entries.iter().enumerate() {
            log_probs[i] = st.log_prob;
            priors[i] = st.prior;
            visits_u32[i] = st.visits.min(u64::from(u32::MAX)) as u32;
            if st.visits > 0 {
                let v = st.visits as f64;
                q_vals[i] = if is_conditioned_v5 {
                    ((st.value_sum + comp_eps * st.completed_sum
                        - f64::from(lambda_eff) * st.steps_sum)
                        / v) as f32
                } else {
                    (((1.0 - legacy_disc_w) * st.undisc_sum + legacy_disc_w * st.value_sum) / v)
                        as f32
                };
            }
        }
        let root_v_pi = if worker_cnt > 0 {
            (root_v_pi_sum / worker_cnt as f64) as f32
        } else {
            0.0
        };
        compute_completed_q_and_policy(
            &log_probs,
            &priors,
            &visits_u32,
            &q_vals,
            root_v_pi,
            eff_sh_det.c_visit,
            eff_sh_det.c_scale,
            eff_sh_det.rescale_q,
            &mut completed_q,
            &mut sigma,
            &mut improved_probs,
        );

        let is_root_unsafe = |act: ExpertAction| -> bool {
            is_rl_guarded_hazard(state, spec, act, has_recovery)
                || root_safe_mask.is_some_and(|m| !m[act.bit_index() as usize])
        };

        let max_safe_visits = entries
            .iter()
            .filter(|&(act, _)| !is_root_unsafe(*act))
            .map(|(_, st)| st.visits)
            .max()
            .unwrap_or(0);
        let min_trusted_visits = (max_safe_visits / 4).max(1);

        let u_best: f64 = entries
            .iter()
            .filter(|&(act, st)| st.visits >= min_trusted_visits && !is_root_unsafe(*act))
            .map(|(_, st)| {
                let v = st.visits.max(1) as f64;
                if is_conditioned_v5 {
                    (st.value_sum / v).clamp(0.0, 1.0)
                } else {
                    (st.undisc_raw_sum / v).clamp(0.0, 1.0)
                }
            })
            .fold(0.0f64, f64::max);
        // SH-Det 终阶段对 Top-2 强制等访（均通过 min_trusted_visits）：
        // 在高访问量下适度放宽低胜率区安全带容差（0.006），防止长步钓球动作凭 0.002 噪声胜率微优否决客观分更高的省步动作。
        let safety_floor = if is_universal_v2 && max_safe_visits >= 64 && u_best < 0.95 {
            (u_best - 0.006).max(0.0)
        } else {
            f64::from(root_safety_floor_for_goal(u_best as f32, quality_met))
        };
        struct ShRootCandidate {
            lethal_or_gamble: bool,
            in_primary_band: bool,
            was_visited: bool,
            sh_score: f64,
            objective_score: f64,
            q_win: f64,
            rec: ActionRecommendation,
        }

        let mut recs: Vec<ShRootCandidate> = entries
            .into_iter()
            .enumerate()
            .map(|(i, (action, st))| {
                let v = st.visits.max(1) as f64;
                let mean_val = if st.visits > 0 {
                    (st.value_sum / v).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let completion_prob = if st.visits > 0 {
                    (st.completed_sum / v).clamp(0.0, 1.0) as f32
                } else {
                    0.0
                };
                let max_quality_prob = if st.visits > 0 {
                    ((st.max_qual_sum / v).clamp(0.0, 1.0) as f32).min(completion_prob)
                } else {
                    0.0
                };
                let q_win = if st.visits > 0 {
                    if is_conditioned_v5 {
                        mean_val
                    } else {
                        (st.undisc_raw_sum / v).clamp(0.0, 1.0)
                    }
                } else {
                    0.0
                };
                let objective_score = if st.visits > 0 {
                    f64::from(q_vals[i])
                } else {
                    f64::NEG_INFINITY
                };
                let sh_score = f64::from(log_probs[i] + sigma[i]);
                let expected_remaining_steps = if st.visits > 0 && is_conditioned_v5 {
                    Some((st.steps_sum / v).max(0.0) as f32)
                } else if st.visits > 0 && st.terminal_samples >= (st.visits / 3).max(2) {
                    Some((st.terminal_steps_sum / st.terminal_samples as f64).max(0.0) as f32)
                } else {
                    None
                };

                let lethal_or_gamble = is_root_unsafe(action);
                let in_primary_band = if lethal_or_gamble || st.visits < min_trusted_visits {
                    false
                } else if is_auto_mode {
                    q_win >= safety_floor - 1e-6
                } else {
                    true
                };
                let (delta_cp, delta_dur) = expected_immediate_deltas(state, spec, action);
                let expected_quality = estimate_expected_quality_from_rl(
                    state,
                    spec,
                    mean_val as f32,
                    max_quality_prob,
                    root_q_ratio,
                );
                ShRootCandidate {
                    lethal_or_gamble,
                    in_primary_band,
                    was_visited: st.visits > 0,
                    sh_score,
                    objective_score,
                    q_win,
                    rec: ActionRecommendation {
                        action,
                        name_cn: action.name_cn().to_string(),
                        expected_quality,
                        max_quality_prob,
                        completion_prob,
                        visits: st.visits,
                        delta_cp,
                        delta_durability: delta_dur,
                        strategy_tag: classify_strategy_tag_with_ctx(
                            state,
                            spec,
                            action,
                            safe_continuation,
                        )
                        .to_string(),
                        policy_prior: Some(st.prior),
                        expected_remaining_steps,
                    },
                }
            })
            .collect();

        // 严格遵循 Gumbel/SH-Det 策略改进原则：主安全带内按 `sh_score = log_prob + sigma(completedQ)` 选招，
        // 既利用对数封顶 `sigma(q)` 让真实更优动作翻盘，又用先验正则屏蔽 1% 低先验动作（如开局空观察）的价值头过拟合噪声。
        // 若当前目标品质几乎不可达（u_best < 0.02）且非 `reqQ > 0` 未达标硬门槛，优先保障完工率而非放弃。
        let prioritize_completion = !unmet_hard_req_q && u_best < 0.02;
        recs.sort_by(|a, b| {
            a.lethal_or_gamble
                .cmp(&b.lethal_or_gamble)
                .then_with(|| b.in_primary_band.cmp(&a.in_primary_band))
                .then_with(|| b.was_visited.cmp(&a.was_visited))
                .then_with(|| {
                    if prioritize_completion {
                        b.rec
                            .completion_prob
                            .total_cmp(&a.rec.completion_prob)
                            .then_with(|| b.sh_score.total_cmp(&a.sh_score))
                    } else {
                        b.sh_score
                            .total_cmp(&a.sh_score)
                            .then_with(|| b.objective_score.total_cmp(&a.objective_score))
                    }
                })
                .then_with(|| b.rec.visits.cmp(&a.rec.visits))
                .then_with(|| b.q_win.total_cmp(&a.q_win))
        });

        let final_recs: Vec<ActionRecommendation> = recs
            .into_iter()
            .take(self.config.top_k.max(1))
            .map(|c| c.rec)
            .collect();

        if final_recs.is_empty() {
            return self.solve_pure_rl(state, spec, neural.as_ref());
        }

        let rv = root_visits_total.max(1) as f64;
        let root_comp = (root_comp_sum / rv).clamp(0.0, 1.0) as f32;
        let root_mq = ((root_mq_sum / rv).clamp(0.0, 1.0) as f32).min(root_comp);
        let root_val = (root_val_sum / rv).clamp(0.0, 1.0) as f32;
        let top1_visits = final_recs[0].visits;
        let top1_comp = final_recs[0].completion_prob;
        let top1_mq = final_recs[0].max_quality_prob;
        let win_prob = if target_q > 0 {
            if top1_visits > 0 {
                top1_mq
            } else {
                root_mq.max(root_val)
            }
        } else if top1_visits > 0 {
            top1_comp
        } else {
            root_comp
        };
        let pred_comp = if top1_visits > 0 {
            top1_comp
        } else {
            root_comp
        };
        let pred_mq = if top1_visits > 0 { top1_mq } else { root_mq };
        let expected_remaining_steps = final_recs[0]
            .expected_remaining_steps
            .or_else(|| is_conditioned_v5.then_some((root_steps_sum / rv).max(0.0) as f32));
        let elapsed_us = start.elapsed().as_micros() as u64;

        ExpertSolveOutput {
            recommendations: final_recs,
            simulations: total_sims,
            elapsed_ms: elapsed_us / 1000,
            in_deterministic_kill_zone: false,
            engine_used: ExpertSolverEngine::RlShDet,
            elapsed_us,
            win_prob,
            predicted_completion_prob: pred_comp,
            predicted_max_quality_prob: pred_mq,
            expected_remaining_steps,
            effective_speed_pref: u_eff,
            effective_lambda: lambda_eff,
            auto_stance_label: stance_label,
        }
    }

    /// 模式 1：RL 策略价值网 + Chance-Node PUCT + 确定性斩杀 + 低耐生存护栏 + 稳健↔省步调度
    fn solve_rl_puct(
        &self,
        state: &ExpertState,
        spec: &ExpertRecipeSpec,
        neural: &Arc<MlpPolicyValueEvaluator>,
        cancel: Option<&AtomicBool>,
    ) -> ExpertSolveOutput {
        let start = Instant::now();
        let legal = ExpertSim::legal_actions(state, spec);
        if legal.is_empty() {
            let elapsed_us = start.elapsed().as_micros() as u64;
            let completed = state.is_completed(spec);
            let term_win = terminal_winrate(state, spec).unwrap_or(0.0);
            let (u_eff, lambda_eff, stance_label) =
                resolve_effective_speed_schedule(self.config.speed_preference, term_win);
            return ExpertSolveOutput {
                recommendations: Vec::new(),
                simulations: 0,
                elapsed_ms: elapsed_us / 1000,
                in_deterministic_kill_zone: false,
                engine_used: ExpertSolverEngine::RlPuct,
                elapsed_us,
                win_prob: term_win,
                predicted_completion_prob: if completed { 1.0 } else { 0.0 },
                predicted_max_quality_prob: term_win,
                expected_remaining_steps: completed.then_some(0.0),
                effective_speed_pref: u_eff,
                effective_lambda: lambda_eff,
                auto_stance_label: stance_label,
            };
        }

        let tiers = spec.effective_quality_tiers();
        let weights = spec.effective_utility_weights();
        let target_q = weights.effective_max_quality_goal(spec, tiers);
        let quality_met = target_q == 0 || state.quality >= target_q;
        let explicit_rem = explicit_remaining_steps(state, self.config.max_steps_limit);
        let horizon = remaining_steps_horizon(state, self.config.max_steps_limit);
        let safe_continuation = target_q > 0 && has_safe_quality_continuation(state, spec);
        let has_recovery = has_safe_durability_recovery(state, spec);
        let is_conditioned_v5 = true;

        // 1. 极速确定性满品斩杀检测器（按统一效用目标 `target_q` 判定，含已满品纯进展最短收尾与防黑球校验）
        let mut kz_spec = spec.clone();
        kz_spec.max_quality = target_q;
        let kill_hit = detect_deterministic_kill_zone_with_horizon(state, &kz_spec, explicit_rem)
            .filter(|&(act, _)| !is_instant_break(state, spec, act));
        if let Some((kill_act, kill_steps)) = kill_hit {
            let (u_eff, lambda_eff, stance_label) =
                resolve_effective_speed_schedule_for_goal(self.config.speed_preference, 1.0, true);
            let kz_legal = legal.clone();
            let eval = neural.evaluate_detailed_with_speed_and_horizon(
                state,
                spec,
                &kz_legal,
                u_eff,
                self.config.max_steps_limit,
            );
            let prior_map: HashMap<ExpertAction, f32> = eval.priors.iter().copied().collect();
            let mut recs = Vec::with_capacity(self.config.top_k.max(1));
            let (dcp, ddur) = expected_immediate_deltas(state, spec, kill_act);
            recs.push(ActionRecommendation {
                action: kill_act,
                name_cn: kill_act.name_cn().to_string(),
                expected_quality: state.quality.max(target_q).min(spec.max_quality),
                max_quality_prob: 1.0,
                completion_prob: 1.0,
                visits: 1,
                delta_cp: dcp,
                delta_durability: ddur,
                strategy_tag: "斩杀收尾".to_string(),
                policy_prior: prior_map.get(&kill_act).copied(),
                expected_remaining_steps: Some(kill_steps as f32),
            });

            // 附带 Top-2/3 神经网络备选动作供界面参考
            let mut alts: Vec<(bool, f32, ExpertAction)> = eval
                .priors
                .into_iter()
                .filter(|(a, _)| *a != kill_act)
                .map(|(a, p)| (is_rl_guarded_hazard(state, spec, a, has_recovery), p, a))
                .collect();
            alts.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.total_cmp(&a.1)));
            let expected_q_base = estimate_expected_quality_from_rl(
                state,
                spec,
                eval.value,
                eval.max_quality_prob,
                eval.q_ratio,
            );
            for (lethal, prior, act) in alts.into_iter().take(self.config.top_k.saturating_sub(1)) {
                let (adcp, addur) = expected_immediate_deltas(state, spec, act);
                recs.push(ActionRecommendation {
                    action: act,
                    name_cn: act.name_cn().to_string(),
                    expected_quality: if lethal { 0 } else { expected_q_base },
                    max_quality_prob: if lethal { 0.0 } else { eval.max_quality_prob },
                    completion_prob: if lethal { 0.0 } else { eval.completion_prob },
                    visits: 0,
                    delta_cp: adcp,
                    delta_durability: addur,
                    strategy_tag: classify_strategy_tag_with_ctx(
                        state,
                        spec,
                        act,
                        safe_continuation,
                    )
                    .to_string(),
                    policy_prior: Some(prior),
                    expected_remaining_steps: eval.expected_steps,
                });
            }

            let elapsed_us = start.elapsed().as_micros() as u64;
            return ExpertSolveOutput {
                recommendations: recs,
                simulations: 1,
                elapsed_ms: elapsed_us / 1000,
                in_deterministic_kill_zone: true,
                engine_used: ExpertSolverEngine::RlPuct,
                elapsed_us,
                win_prob: 1.0,
                predicted_completion_prob: 1.0,
                predicted_max_quality_prob: 1.0,
                expected_remaining_steps: Some(kill_steps as f32),
                effective_speed_pref: u_eff,
                effective_lambda: lambda_eff,
                auto_stance_label: stance_label,
            };
        }

        // 先执行一次保守前向评估（EXPV v5 Auto 在 u=0.38 稳健基准点评估），读取当前局面安全基线 p_cur 并确定 (u_eff, λ, stance_label)
        let probe_u = if is_conditioned_v5 && self.config.speed_preference.is_auto() {
            AUTO_SPEED_PREF_FLOOR
        } else {
            0.0
        };
        let conservative_eval = neural.evaluate_detailed_with_speed_and_horizon(
            state,
            spec,
            &legal,
            probe_u,
            self.config.max_steps_limit,
        );
        let p_cur = if is_conditioned_v5 {
            conservative_eval.value
        } else if target_q > 0 {
            conservative_eval.max_quality_prob
        } else {
            conservative_eval.completion_prob
        };
        let (u_eff, lambda_eff, stance_label) = resolve_effective_speed_schedule_for_goal(
            self.config.speed_preference,
            p_cur,
            quality_met,
        );

        // 若仅剩唯一合法动作，直接由神经网络评估价值返回
        if legal.len() == 1 {
            let act = legal[0];
            let eval = if is_conditioned_v5 && (u_eff - probe_u).abs() > 1e-4 {
                neural.evaluate_detailed_with_speed_and_horizon(
                    state,
                    spec,
                    &legal,
                    u_eff,
                    self.config.max_steps_limit,
                )
            } else {
                conservative_eval
            };
            let (dcp, ddur) = expected_immediate_deltas(state, spec, act);
            let expected_q = estimate_expected_quality_from_rl(
                state,
                spec,
                eval.value,
                eval.max_quality_prob,
                eval.q_ratio,
            );
            let elapsed_us = start.elapsed().as_micros() as u64;
            return ExpertSolveOutput {
                recommendations: vec![ActionRecommendation {
                    action: act,
                    name_cn: act.name_cn().to_string(),
                    expected_quality: expected_q,
                    max_quality_prob: eval.max_quality_prob,
                    completion_prob: eval.completion_prob,
                    visits: 1,
                    delta_cp: dcp,
                    delta_durability: ddur,
                    strategy_tag: classify_strategy_tag_with_ctx(
                        state,
                        spec,
                        act,
                        safe_continuation,
                    )
                    .to_string(),
                    policy_prior: Some(1.0),
                    expected_remaining_steps: eval.expected_steps,
                }],
                simulations: 1,
                elapsed_ms: elapsed_us / 1000,
                in_deterministic_kill_zone: false,
                engine_used: ExpertSolverEngine::RlPuct,
                elapsed_us,
                win_prob: if target_q > 0 {
                    eval.max_quality_prob
                } else {
                    eval.completion_prob
                },
                predicted_completion_prob: eval.completion_prob,
                predicted_max_quality_prob: eval.max_quality_prob,
                expected_remaining_steps: eval.expected_steps,
                effective_speed_pref: u_eff,
                effective_lambda: lambda_eff,
                auto_stance_label: stance_label,
            };
        }

        // 2. 多线程根并行纯神经显式 Chance-Node PUCT + 跨步 DAG 树复用
        // 树搜索自带多步随机球色前瞻：仅在已满品 / 极危耐久（<=10）/ 显式步数截断临近时施加最坏全白球确定性硬掩码，
        // 避免在中盘错误封杀高难必需的比尔格/高速制作/仓促高期望线路。
        // 注意：对 `reqQ > 0 && quality < reqQ` 硬门槛配方，未达标完工效用恒为 0，禁用纯进展白球完工硬掩码。
        let hard_req_q = hard_threshold_required_quality(spec);
        let unmet_hard_req_q = hard_req_q.is_some_and(|req_q| state.quality < req_q);
        let comp_eps = if hard_req_q.is_some() {
            0.0f64
        } else {
            f64::from(HARD_THRESHOLD_COMPLETION_EPS)
        };
        let use_root_oracle = !unmet_hard_req_q
            && (quality_met || state.durability <= 10 || explicit_rem.is_some_and(|r| r <= 8));
        let oracle_safe_stack = use_root_oracle.then(|| {
            with_tls_finish_oracle(|o| {
                let (_, _, mask, has_safe) = o.safe_action_mask_stack(state, spec, horizon);
                (mask, has_safe)
            })
        });
        let root_safe_mask = oracle_safe_stack
            .as_ref()
            .filter(|(_, has_safe)| *has_safe)
            .map(|(mask, _)| mask);
        let root_q_ratio = conservative_eval.q_ratio;
        let effective_budget_ms = self.config.budget_ms.max(1);
        let mut deadline = start + Duration::from_millis(effective_budget_ms);
        let num_threads = self.config.num_threads.clamp(1, 4);

        let mut merged: HashMap<ExpertAction, RlRootActionStats> = HashMap::new();
        let total_sims: u64;
        let root_val_sum: f64;
        let root_comp_sum: f64;
        let root_mq_sum: f64;
        let root_steps_sum: f64;
        let root_visits_total: u64;

        let build_atm_spec = |bank_ms: f64| -> Option<AtmBudgetSpec> {
            if !self.config.enable_adaptive_time {
                return None;
            }
            Some(compute_atm_budget_spec(
                start,
                effective_budget_ms as f64,
                bank_ms,
            ))
        };

        if is_search_cancelled(cancel, None) {
            return self.solve_pure_rl(state, spec, neural.as_ref());
        }

        if num_threads == 1 {
            let bank_ms = if self.config.enable_adaptive_time && self.config.enable_tree_reuse {
                self.search_cache
                    .lock()
                    .ok()
                    .and_then(|g| {
                        g.as_ref()
                            .map(|t| if state.step <= 1 { 0.0 } else { t.time_bank_ms })
                    })
                    .unwrap_or(0.0)
            } else {
                0.0
            };
            let atm_spec = build_atm_spec(bank_ms);
            if let Some(a) = atm_spec {
                deadline = start + Duration::from_micros((a.max_ms * 1000.0) as u64);
            }

            let res = if self.config.enable_tree_reuse
                && let Ok(mut cache_guard) = self.search_cache.lock()
            {
                let tree = cache_guard.get_or_insert_with(PersistentRlTree::new);
                if state.step <= 1 {
                    tree.time_bank_ms = 0.0;
                }
                let step_start = Instant::now();
                let res = run_rl_puct_worker_persistent_ex_cancel(
                    tree,
                    *state,
                    spec,
                    neural.as_ref(),
                    &self.config,
                    u_eff,
                    lambda_eff,
                    root_safe_mask,
                    deadline,
                    self.config.seed,
                    atm_spec,
                    cancel,
                );
                if let Some(a) = atm_spec {
                    let spent_ms = step_start.elapsed().as_secs_f64() * 1000.0;
                    tree.time_bank_ms =
                        (tree.time_bank_ms + (a.base_ms - spent_ms)).clamp(0.0, a.bank_cap_ms);
                }
                res
            } else {
                run_rl_puct_worker_with_speed_ex_cancel(
                    *state,
                    spec,
                    neural.as_ref(),
                    &self.config,
                    u_eff,
                    lambda_eff,
                    root_safe_mask,
                    deadline,
                    self.config.seed,
                    0.0,
                    RL_MAX_NODES_SINGLE,
                    atm_spec,
                    cancel,
                )
            };

            total_sims = res.sims;
            root_visits_total = res.root_visits;
            root_val_sum = res.root_value_sum;
            root_comp_sum = res.root_completed_sum;
            root_mq_sum = res.root_max_qual_sum;
            root_steps_sum = res.root_steps_sum;
            for (act, st) in res.edge_stats {
                merged.insert(act, st);
            }
        } else {
            let needed_workers = num_threads - 1;
            let mut pool_guard = self.par_pool.lock().expect("par_pool lock");
            if pool_guard
                .as_ref()
                .is_some_and(|p| p.num_workers != needed_workers)
            {
                *pool_guard = None;
            }
            let pool = pool_guard.get_or_insert_with(|| PersistentSearchPool::new(needed_workers));
            let bank_ms = if self.config.enable_adaptive_time && self.config.enable_tree_reuse {
                pool.shared_vl_tree
                    .lock()
                    .ok()
                    .map(|t| if state.step <= 1 { 0.0 } else { t.time_bank_ms })
                    .unwrap_or(0.0)
            } else {
                0.0
            };
            let atm_spec = build_atm_spec(bank_ms);
            if let Some(a) = atm_spec {
                deadline = start + Duration::from_micros((a.max_ms * 1000.0) as u64);
            }
            let res = pool.run_tree_vl(
                *state,
                spec,
                neural,
                &self.config,
                u_eff,
                lambda_eff,
                root_safe_mask.copied(),
                deadline,
                self.reset_epoch.load(Ordering::Acquire),
                atm_spec,
                cancel,
            );
            total_sims = res.sims;
            root_visits_total = res.root_visits;
            root_val_sum = res.root_value_sum;
            root_comp_sum = res.root_completed_sum;
            root_mq_sum = res.root_max_qual_sum;
            root_steps_sum = res.root_steps_sum;
            for (act, st) in res.edge_stats {
                merged.insert(act, st);
            }
        }

        // 3. 根节点硬安全线护栏排序：计算安全候选动作最优胜率 u_best，防止为省步把自己贪进逆风
        struct RootCandidate {
            lethal_or_gamble: bool,
            in_primary_band: bool,
            objective_score: f64,
            q_win: f64,
            rec: ActionRecommendation,
        }

        let is_root_unsafe = |act: ExpertAction| -> bool {
            is_rl_guarded_hazard(state, spec, act, has_recovery)
                || root_safe_mask.is_some_and(|m| !m[act.bit_index() as usize])
        };

        let max_safe_visits = merged
            .iter()
            .filter(|&(&act, _)| !is_root_unsafe(act))
            .map(|(_, st)| st.visits)
            .max()
            .unwrap_or(0);
        // 仅允许充分探索的候选（至少达到最大访问量的 25%）参与 u_best 与主安全带，
        // 彻底杜绝 2~3 次随机样本的噪声虚高劫持 Top-1。
        let min_trusted_visits = (max_safe_visits / 4).max(1);

        let u_best: f64 = merged
            .iter()
            .filter(|&(&act, st)| st.visits >= min_trusted_visits && !is_root_unsafe(act))
            .map(|(_, st)| {
                let v = st.visits.max(1) as f64;
                if is_conditioned_v5 {
                    (st.value_sum / v).clamp(0.0, 1.0)
                } else {
                    (st.undisc_raw_sum / v).clamp(0.0, 1.0)
                }
            })
            .fold(0.0f64, f64::max);

        let safety_floor = f64::from(root_safety_floor_for_goal(u_best as f32, quality_met));
        let is_auto_mode = self.config.speed_preference.is_auto();
        let is_universal_v2 = true;
        let legacy_disc_w = f64::from(0.15 + 0.85 * u_eff);

        let mut recs: Vec<RootCandidate> = merged
            .into_iter()
            .filter(|(_, st)| st.visits > 0 || st.prior > 0.0)
            .map(|(action, st)| {
                let v = st.visits.max(1) as f64;
                let mean_val = if st.visits > 0 {
                    (st.value_sum / v).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let completion_prob = if st.visits > 0 {
                    (st.completed_sum / v).clamp(0.0, 1.0) as f32
                } else {
                    0.0
                };
                let max_quality_prob = if st.visits > 0 {
                    ((st.max_qual_sum / v).clamp(0.0, 1.0) as f32).min(completion_prob)
                } else {
                    0.0
                };
                let q_win = if st.visits > 0 {
                    if is_conditioned_v5 {
                        mean_val
                    } else {
                        (st.undisc_raw_sum / v).clamp(0.0, 1.0)
                    }
                } else {
                    0.0
                };
                let objective_score = if st.visits > 0 {
                    if is_conditioned_v5 {
                        let q_steps = st.steps_sum / v;
                        mean_val + comp_eps * (st.completed_sum / v)
                            - f64::from(lambda_eff) * q_steps
                    } else {
                        let q_undisc = st.undisc_sum / v;
                        let q_disc = st.value_sum / v;
                        (1.0 - legacy_disc_w) * q_undisc + legacy_disc_w * q_disc
                    }
                } else {
                    f64::NEG_INFINITY
                };
                let expected_remaining_steps = if st.visits > 0 && is_conditioned_v5 {
                    Some((st.steps_sum / v).max(0.0) as f32)
                } else if st.visits > 0 && st.terminal_samples >= (st.visits / 3).max(2) {
                    Some((st.terminal_steps_sum / st.terminal_samples as f64).max(0.0) as f32)
                } else {
                    None
                };

                let lethal_or_gamble = is_root_unsafe(action);
                let in_primary_band = if lethal_or_gamble || st.visits < min_trusted_visits {
                    false
                } else if is_auto_mode {
                    q_win >= safety_floor - 1e-6
                } else {
                    true
                };
                let (delta_cp, delta_dur) = expected_immediate_deltas(state, spec, action);
                let expected_quality = estimate_expected_quality_from_rl(
                    state,
                    spec,
                    mean_val as f32,
                    max_quality_prob,
                    root_q_ratio,
                );
                RootCandidate {
                    lethal_or_gamble,
                    in_primary_band,
                    objective_score,
                    q_win,
                    rec: ActionRecommendation {
                        action,
                        name_cn: action.name_cn().to_string(),
                        expected_quality,
                        max_quality_prob,
                        completion_prob,
                        visits: st.visits,
                        delta_cp,
                        delta_durability: delta_dur,
                        strategy_tag: classify_strategy_tag_with_ctx(
                            state,
                            spec,
                            action,
                            safe_continuation,
                        )
                        .to_string(),
                        policy_prior: Some(st.prior),
                        expected_remaining_steps,
                    },
                }
            })
            .collect();

        let prioritize_completion = !unmet_hard_req_q && u_best < 0.02;
        recs.sort_by(|a, b| {
            a.lethal_or_gamble
                .cmp(&b.lethal_or_gamble)
                .then_with(|| b.in_primary_band.cmp(&a.in_primary_band))
                .then_with(|| {
                    if prioritize_completion {
                        b.rec
                            .completion_prob
                            .total_cmp(&a.rec.completion_prob)
                            .then_with(|| b.objective_score.total_cmp(&a.objective_score))
                    } else if is_universal_v2 {
                        b.objective_score
                            .total_cmp(&a.objective_score)
                            .then_with(|| b.rec.visits.cmp(&a.rec.visits))
                    } else {
                        b.rec
                            .visits
                            .cmp(&a.rec.visits)
                            .then_with(|| b.objective_score.total_cmp(&a.objective_score))
                    }
                })
                .then_with(|| b.q_win.total_cmp(&a.q_win))
                .then_with(|| {
                    b.rec
                        .policy_prior
                        .unwrap_or(0.0)
                        .total_cmp(&a.rec.policy_prior.unwrap_or(0.0))
                })
        });

        let final_recs: Vec<ActionRecommendation> = recs
            .into_iter()
            .take(self.config.top_k.max(1))
            .map(|c| c.rec)
            .collect();

        if final_recs.is_empty() {
            return self.solve_pure_rl(state, spec, neural.as_ref());
        }

        let rv = root_visits_total.max(1) as f64;
        let root_comp = (root_comp_sum / rv).clamp(0.0, 1.0) as f32;
        let root_mq = ((root_mq_sum / rv).clamp(0.0, 1.0) as f32).min(root_comp);
        let root_val = (root_val_sum / rv).clamp(0.0, 1.0) as f32;
        let top1_visits = final_recs[0].visits;
        let top1_comp = final_recs[0].completion_prob;
        let top1_mq = final_recs[0].max_quality_prob;
        let win_prob = if target_q > 0 {
            if top1_visits > 0 {
                top1_mq
            } else {
                root_mq.max(root_val)
            }
        } else if top1_visits > 0 {
            top1_comp
        } else {
            root_comp
        };
        let pred_comp = if top1_visits > 0 {
            top1_comp
        } else {
            root_comp
        };
        let pred_mq = if top1_visits > 0 { top1_mq } else { root_mq };
        let expected_remaining_steps = final_recs[0]
            .expected_remaining_steps
            .or_else(|| is_conditioned_v5.then_some((root_steps_sum / rv).max(0.0) as f32));
        let elapsed_us = start.elapsed().as_micros() as u64;

        ExpertSolveOutput {
            recommendations: final_recs,
            simulations: total_sims,
            elapsed_ms: elapsed_us / 1000,
            in_deterministic_kill_zone: false,
            engine_used: ExpertSolverEngine::RlPuct,
            elapsed_us,
            win_prob,
            predicted_completion_prob: pred_comp,
            predicted_max_quality_prob: pred_mq,
            expected_remaining_steps,
            effective_speed_pref: u_eff,
            effective_lambda: lambda_eff,
            auto_stance_label: stance_label,
        }
    }

    /// 模式 3：原有启发式 Expecti-MCTS 求解器
    fn solve_heuristic_mcts(
        &self,
        state: &ExpertState,
        spec: &ExpertRecipeSpec,
        cancel: Option<&AtomicBool>,
    ) -> ExpertSolveOutput {
        let start = Instant::now();
        let legal = ExpertSim::legal_actions(state, spec);
        if legal.is_empty() {
            let elapsed_us = start.elapsed().as_micros() as u64;
            let completed = state.is_completed(spec);
            let term_win = terminal_winrate(state, spec).unwrap_or(0.0);
            let (u_eff, lambda_eff, stance_label) =
                resolve_effective_speed_schedule(self.config.speed_preference, term_win);
            return ExpertSolveOutput {
                recommendations: Vec::new(),
                simulations: 0,
                elapsed_ms: elapsed_us / 1000,
                in_deterministic_kill_zone: false,
                engine_used: ExpertSolverEngine::HeuristicMcts,
                elapsed_us,
                win_prob: term_win,
                predicted_completion_prob: if completed { 1.0 } else { 0.0 },
                predicted_max_quality_prob: term_win,
                expected_remaining_steps: completed.then_some(0.0),
                effective_speed_pref: u_eff,
                effective_lambda: lambda_eff,
                auto_stance_label: stance_label,
            };
        }

        // 0. 尊重统一品质目标（如宇宙任务补分炉 `target_quality < max_quality` 或纯完工 `0`）：
        //    当 `target_q == spec.max_quality` 时 `override_spec = None`，与原版位级等价；
        //    当 `target_q < spec.max_quality` 时把搜索/斩杀/终局评估上限收敛到 `target_q`，
        //    避免无模型 MCTS 仍按 100% 满品继续堆品质与步数。
        let tiers = spec.effective_quality_tiers();
        let weights = spec.effective_utility_weights();
        let target_q = weights.effective_max_quality_goal(spec, tiers);
        let override_spec = (target_q < spec.max_quality).then(|| {
            let mut s = spec.clone();
            s.max_quality = target_q;
            s
        });
        let search_spec = override_spec.as_ref().unwrap_or(spec);

        // 1. 先跑极速确定性斩杀检测器
        let kill_hit = detect_deterministic_kill_zone(state, search_spec);
        let in_kill_zone = kill_hit.is_some();

        // 若已在斩杀线内，用较短时间预算（最多 60ms）补充 Top-2/3 备选对比，减少延迟；
        // 当外部显式指定 max_sims 或单线程离线采集时尊重预算/模拟上限而不强拉 25ms。
        let sim_cap = self.sh_det.max_sims;
        let num_threads = if sim_cap.is_some() {
            1
        } else {
            self.config.num_threads.clamp(1, 8)
        };
        let effective_budget_ms = if sim_cap.is_some() {
            self.config.budget_ms.max(1)
        } else if in_kill_zone {
            self.config.budget_ms.clamp(1, 60)
        } else if num_threads == 1 {
            self.config.budget_ms.max(1)
        } else {
            self.config.budget_ms.max(25)
        };
        let deadline = start + Duration::from_millis(effective_budget_ms);

        let mut merged: HashMap<ExpertAction, RootActionStats> = HashMap::new();
        let mut total_sims = 0u64;

        if !is_search_cancelled(cancel, None) {
            if num_threads == 1 {
                let (sims, worker_stats) = run_mcts_worker_with_cancel(
                    *state,
                    search_spec,
                    self.evaluator.as_ref(),
                    &self.config,
                    deadline,
                    self.config.seed,
                    sim_cap,
                    cancel,
                    None,
                );
                total_sims += sims;
                for (act, st) in worker_stats {
                    let entry = merged.entry(act).or_default();
                    entry.visits += st.visits;
                    entry.value_sum += st.value_sum;
                    entry.quality_sum += st.quality_sum;
                    entry.completed_sum += st.completed_sum;
                    entry.max_qual_sum += st.max_qual_sum;
                }
            } else {
                let needed_workers = num_threads - 1;
                let mut pool_guard = self.par_pool.lock().expect("par_pool lock");
                if pool_guard
                    .as_ref()
                    .is_some_and(|p| p.num_workers != needed_workers)
                {
                    *pool_guard = None;
                }
                let pool =
                    pool_guard.get_or_insert_with(|| PersistentSearchPool::new(needed_workers));
                let all_res = pool.run_heuristic_mcts(
                    *state,
                    search_spec,
                    &self.evaluator,
                    &self.config,
                    deadline,
                    cancel,
                );
                for (sims, worker_stats) in all_res {
                    total_sims += sims;
                    for (act, st) in worker_stats {
                        let entry = merged.entry(act).or_default();
                        entry.visits += st.visits;
                        entry.value_sum += st.value_sum;
                        entry.quality_sum += st.quality_sum;
                        entry.completed_sum += st.completed_sum;
                        entry.max_qual_sum += st.max_qual_sum;
                    }
                }
            }
        }

        let safe_continuation = target_q > 0 && has_safe_quality_continuation(state, search_spec);
        let has_recovery = has_safe_durability_recovery(state, spec);
        let mut recs: Vec<(bool, bool, f64, ActionRecommendation)> = legal
            .iter()
            .filter_map(|&action| {
                let st = merged.get(&action).copied().unwrap_or_default();
                let is_kill_act = kill_hit.is_some_and(|(a, _)| a == action);
                if st.visits == 0 && !is_kill_act {
                    return None;
                }
                let v = st.visits.max(1) as f64;
                let (delta_cp, delta_dur) = expected_immediate_deltas(state, spec, action);
                let p_gain = ExpertSim::progress_gain(state, spec, action);
                let q_gain = ExpertSim::quality_gain(state, spec, action);
                let det_finish = state.buffs.final_appraisal == 0
                    && ExpertSim::success_rate(state, action) >= 100
                    && p_gain > 0
                    && state.progress.saturating_add(p_gain) >= spec.max_progress;
                let premature = safe_continuation
                    && det_finish
                    && state.quality.saturating_add(q_gain) < target_q;
                let broken_or_gamble = is_instant_break(state, spec, action)
                    || is_rng_lethal_gamble(state, spec, action)
                    || (has_recovery && is_unsafe_low_dur_gamble(state, spec, action))
                    || is_redundant_buff_refresh(state, action);

                let expected_quality = if is_kill_act {
                    state
                        .quality
                        .saturating_add(q_gain)
                        .max(target_q)
                        .min(spec.max_quality)
                } else {
                    (st.quality_sum / v)
                        .round()
                        .clamp(0.0, spec.max_quality as f64) as u32
                };
                let max_quality_prob = if is_kill_act {
                    1.0
                } else {
                    (st.max_qual_sum / v).clamp(0.0, 1.0) as f32
                };
                let completion_prob = if is_kill_act {
                    1.0
                } else {
                    (st.completed_sum / v).clamp(0.0, 1.0) as f32
                };
                let mean_value = if is_kill_act { 1.0 } else { st.value_sum / v };
                let tag = if is_kill_act {
                    "斩杀收尾"
                } else {
                    classify_strategy_tag_with_ctx(state, search_spec, action, safe_continuation)
                };

                Some((
                    premature || broken_or_gamble,
                    is_kill_act,
                    mean_value,
                    ActionRecommendation {
                        action,
                        name_cn: action.name_cn().to_string(),
                        expected_quality,
                        max_quality_prob,
                        completion_prob,
                        visits: st.visits,
                        delta_cp,
                        delta_durability: delta_dur,
                        strategy_tag: tag.to_string(),
                        policy_prior: None,
                        expected_remaining_steps: is_kill_act
                            .then(|| kill_hit.map(|(_, s)| s as f32))
                            .flatten(),
                    },
                ))
            })
            .collect();

        // 排序：
        // 1. 确定性满品斩杀动作稳居 Top-1；
        // 2. 禁止「过早低品完工 / 即刻炸炉」排在安全可行动作之前（绝不进入 Top-1）；
        // 3. 按访问次数与平均价值综合排序。
        recs.sort_by(|a, b| {
            b.1.cmp(&a.1)
                .then_with(|| a.0.cmp(&b.0))
                .then_with(|| b.3.visits.cmp(&a.3.visits))
                .then_with(|| b.2.total_cmp(&a.2))
                .then_with(|| b.3.expected_quality.cmp(&a.3.expected_quality))
        });

        let mut final_recs: Vec<ActionRecommendation> = recs
            .into_iter()
            .take(self.config.top_k.max(1))
            .map(|(_, _, _, r)| r)
            .collect();

        // 兜底：极端短预算时若 recs 为空，至少按先验返回 Top-K 合法动作
        if final_recs.is_empty() {
            let mut pv = self.evaluator.evaluate(state, search_spec, &legal);
            pv.priors.sort_by(|a, b| {
                let a_bad = is_premature_completion(state, search_spec, a.0)
                    || is_instant_break(state, spec, a.0)
                    || is_unsafe_low_dur_gamble(state, spec, a.0)
                    || is_redundant_buff_refresh(state, a.0);
                let b_bad = is_premature_completion(state, search_spec, b.0)
                    || is_instant_break(state, spec, b.0)
                    || is_unsafe_low_dur_gamble(state, spec, b.0)
                    || is_redundant_buff_refresh(state, b.0);
                a_bad.cmp(&b_bad).then_with(|| b.1.total_cmp(&a.1))
            });
            for (act, _) in pv.priors.into_iter().take(self.config.top_k.max(1)) {
                let (delta_cp, delta_dur) = expected_immediate_deltas(state, spec, act);
                final_recs.push(ActionRecommendation {
                    action: act,
                    name_cn: act.name_cn().to_string(),
                    expected_quality: state.quality,
                    max_quality_prob: 0.0,
                    completion_prob: 0.5,
                    visits: 0,
                    delta_cp,
                    delta_durability: delta_dur,
                    strategy_tag: classify_strategy_tag_with_ctx(
                        state,
                        search_spec,
                        act,
                        safe_continuation,
                    )
                    .to_string(),
                    policy_prior: None,
                    expected_remaining_steps: None,
                });
            }
        }

        let elapsed_us = start.elapsed().as_micros() as u64;
        let (win_prob, pred_comp, pred_mq) = if in_kill_zone {
            (1.0, 1.0, 1.0)
        } else if let Some(top1) = final_recs.first() {
            let wp = if target_q > 0 {
                if top1.max_quality_prob >= 0.01 {
                    top1.max_quality_prob
                } else {
                    (top1.expected_quality as f32 / target_q as f32).clamp(0.0, 1.0)
                        * top1.completion_prob
                }
            } else {
                top1.completion_prob
            };
            (
                wp.clamp(0.0, 1.0),
                top1.completion_prob,
                top1.max_quality_prob,
            )
        } else {
            (0.0, 0.0, 0.0)
        };
        let (u_eff, lambda_eff, stance_label) =
            resolve_effective_speed_schedule(self.config.speed_preference, win_prob);

        ExpertSolveOutput {
            recommendations: final_recs,
            simulations: total_sims,
            elapsed_ms: elapsed_us / 1000,
            in_deterministic_kill_zone: in_kill_zone,
            engine_used: ExpertSolverEngine::HeuristicMcts,
            elapsed_us,
            win_prob,
            predicted_completion_prob: pred_comp,
            predicted_max_quality_prob: pred_mq,
            expected_remaining_steps: kill_hit.map(|(_, s)| s as f32),
            effective_speed_pref: u_eff,
            effective_lambda: lambda_eff,
            auto_stance_label: stance_label,
        }
    }
}

// ═══════════════════════════════════════════════════════════
// 纯神经 Chance-Node PUCT 搜索核心（叶节点纯 MlpPolicyValueEvaluator）
// ═══════════════════════════════════════════════════════════

/// RL 低耐生存与硬门槛安全护栏判定：拦截即刻炸炉、低耐失败即炸炉、未达 `reqQ` 提前完工失败
/// 与可安全修耐时的低耐随机赌命动作（`reqQ > 0 && quality < reqQ` 时放开非致命低耐赌招）
#[inline]
fn is_rl_guarded_hazard(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    action: ExpertAction,
    has_recovery: bool,
) -> bool {
    is_instant_break(state, spec, action)
        || is_rng_lethal_gamble(state, spec, action)
        || is_under_req_q_early_finish(state, spec, action)
        || (has_recovery && is_unsafe_low_dur_gamble(state, spec, action))
}

/// 由 RL 价值头 `V(s)` 与满品率（或 `ICXV` 专用 `q_ratio` 头）计算用于 UI/HUD 展示的期望终局品质
#[inline]
fn estimate_expected_quality_from_rl(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    value: f32,
    max_quality_prob: f32,
    q_ratio: Option<f32>,
) -> u32 {
    let target_q = effective_target_quality(spec);
    if target_q == 0 {
        return state.quality.min(spec.max_quality);
    }
    if let Some(qr) = q_ratio
        && qr.is_finite()
    {
        let est = (qr.clamp(0.0, 1.0) * spec.max_quality as f32).round() as u32;
        return est.clamp(state.quality.min(spec.max_quality), spec.max_quality);
    }
    // EXPV v1..v5 回退反演：`0.02 + 0.68 * q^3 + 0.30 * I[q>=q_target]`
    let q_frac = if max_quality_prob >= 0.995 {
        1.0
    } else {
        let non_hit_v = (value - 0.30 * max_quality_prob - 0.02).max(0.0) / 0.68;
        let q_non_hit = non_hit_v.clamp(0.0, 1.0).cbrt();
        (max_quality_prob + (1.0 - max_quality_prob) * q_non_hit).clamp(0.0, 1.0)
    };
    let est = (target_q as f32 * q_frac).round() as u32;
    est.clamp(state.quality.min(spec.max_quality), spec.max_quality)
}

#[inline]
fn resolve_effective_speed_schedule_for_goal(
    mode: SpeedPreferenceMode,
    p_cur: f32,
    quality_met: bool,
) -> (f32, f32, String) {
    let u_eff = match mode.normalized() {
        SpeedPreferenceMode::Auto => compute_auto_speed_pref_for_state(p_cur, quality_met),
        SpeedPreferenceMode::Manual(u) => u,
    };
    let lambda = speed_pref_to_lambda(u_eff);
    let label = mode.stance_label_cn(u_eff).to_string();
    (u_eff, lambda, label)
}

#[inline]
fn resolve_effective_speed_schedule(mode: SpeedPreferenceMode, p_cur: f32) -> (f32, f32, String) {
    resolve_effective_speed_schedule_for_goal(mode, p_cur, true)
}

#[inline]
fn is_graded_or_hq_recipe(spec: &ExpertRecipeSpec) -> bool {
    let tiers = spec.effective_quality_tiers();
    let weights = spec.effective_utility_weights();
    if weights.w_hq > 1e-5 {
        return true;
    }
    let pos_tiers = weights.w_tiers.iter().filter(|&&w| w > 1e-5).count();
    pos_tiers >= 2 || (tiers[2] > 0 && tiers[0] < tiers[2])
}

#[inline]
fn legacy_undiscounted_leaf_value_with_ctx(
    eval_ctx: &RlStaticEvalContext,
    value: f32,
    completed: f32,
    max_qual: f32,
) -> f32 {
    if eval_ctx.goal_q == 0 {
        completed
    } else if !eval_ctx.is_universal_v2 {
        // 旧版 EXPV v1 的主价值头带有连续 q^3 梯度，混合保留避免中盘停滞
        (0.60 * max_qual + 0.40 * value).clamp(0.0, 1.0)
    } else if eval_ctx.is_graded_or_hq {
        // 对常规 HQ 与多档收藏适当混合连续/多档效用与满品概率，保留银/铜档保底意识
        (0.5 * max_qual + 0.5 * value).clamp(0.0, 1.0)
    } else {
        // 对硬门槛/满品目标优先用不打折满品概率 P_full 回传
        max_qual
    }
}

enum RlEvalBackend {
    Icxv {
        feat_ctx: StaticFeatureContextV1,
        root_ctx: IcxvRootContext,
    },
}

/// 单次 RL-PUCT 搜索入口一次性预计算的静态特征与终局评估上下文，消除叶节点重复计算。
/// 对于 `ICXV abi=1`，同时在根部一次性完成 FiLM 折叠（叶节点推理 0 FiLM FLOPs）。
struct RlStaticEvalContext {
    backend: RlEvalBackend,
    quality_tiers: [u32; 3],
    weights: UtilityWeights,
    goal_q: u32,
    hard_req_q: Option<u32>,
    completion_eps: f32,
    max_steps_limit: Option<u16>,
    is_graded_or_hq: bool,
    is_universal_v2: bool,
    is_conditioned_v5: bool,
    model_num_actions: usize,
}

impl RlStaticEvalContext {
    #[inline]
    fn new(
        spec: &ExpertRecipeSpec,
        neural: &MlpPolicyValueEvaluator,
        u_eff: f32,
        max_steps_limit: Option<u16>,
    ) -> Self {
        let quality_tiers = spec.effective_quality_tiers();
        let weights = spec.effective_utility_weights();
        let goal_q = weights.effective_max_quality_goal(spec, quality_tiers);
        let hard_req_q = hard_threshold_required_quality(spec);
        let completion_eps = if hard_req_q.is_some() {
            0.0
        } else {
            HARD_THRESHOLD_COMPLETION_EPS
        };
        let model = neural.model();
        let icxv = model.as_icxv();
        let feat_ctx = StaticFeatureContextV1::new(
            spec,
            quality_tiers,
            weights,
            u_eff,
            max_steps_limit.is_some(),
        );
        let root_ctx = icxv.prepare_root_from_features(feat_ctx.root_template());
        Self {
            backend: RlEvalBackend::Icxv { feat_ctx, root_ctx },
            quality_tiers,
            weights,
            goal_q,
            hard_req_q,
            completion_eps,
            max_steps_limit,
            is_graded_or_hq: is_graded_or_hq_recipe(spec),
            is_universal_v2: true,
            is_conditioned_v5: true,
            model_num_actions: model.num_actions(),
        }
    }

    #[inline]
    fn max_actions_per_node(&self) -> usize {
        16
    }

    #[inline]
    fn root_prior_temp_and_floor(&self) -> (f32, f32) {
        (1.15f32, 0.005f32)
    }

    #[inline]
    fn eval_leaf(
        &self,
        state: &ExpertState,
        mask: &[bool; RL_NUM_ACTIONS],
        prior_temp: f32,
        neural: &MlpPolicyValueEvaluator,
    ) -> ([f32; RL_NUM_ACTIONS], [f32; RL_NUM_ACTIONS], RlLeafEval) {
        let RlEvalBackend::Icxv { feat_ctx, root_ctx } = &self.backend;
        let RlModel::Icxv(icxv) = neural.model();
        let horizon_rem = self
            .max_steps_limit
            .map(|lim| lim.saturating_sub(state.step.saturating_sub(1)));
        let features =
            feat_ctx.encode(CraftStateExtView::from_state(state).with_horizon(horizon_rem));
        let out = icxv.infer_for_search(root_ctx, &features, mask);
        let (probs, log_probs) = if (prior_temp - 1.0).abs() > 1e-4 && prior_temp > 0.05 {
            let inv_t = 1.0 / prior_temp;
            let mut scaled = [f32::NEG_INFINITY; RL_NUM_ACTIONS];
            for i in 0..RL_NUM_ACTIONS {
                if mask[i] && out.policy_log_probs[i].is_finite() {
                    scaled[i] = out.policy_log_probs[i] * inv_t;
                }
            }
            masked_log_softmax(&scaled, mask)
        } else {
            let mut probs = [0.0f32; RL_NUM_ACTIONS];
            for i in 0..RL_NUM_ACTIONS {
                let lp = out.policy_log_probs[i];
                if mask[i] && lp.is_finite() {
                    probs[i] = lp.exp();
                }
            }
            (probs, out.policy_log_probs)
        };
        let val = out.u_mean.clamp(0.0, 1.0);
        let comp = out.p_comp.clamp(0.0, 1.0);
        let mq = out.p_full.clamp(0.0, 1.0);
        let eval = RlLeafEval {
            value: val,
            undisc_raw: val,
            completed: comp,
            max_qual: mq,
            q_ratio: out.q_ratio.map(|x| x.clamp(0.0, 1.0)),
            expected_steps: Some(out.steps_mean.max(0.0)),
            u_std: out.u_std.unwrap_or(0.0).max(0.0),
        };
        (probs, log_probs, eval)
    }
}

#[derive(Debug, Default, Clone, Copy)]
struct RlRootActionStats {
    visits: u64,
    prior: f32,
    log_prob: f32,
    value_sum: f64,
    undisc_sum: f64,
    undisc_raw_sum: f64,
    steps_sum: f64,
    terminal_steps_sum: f64,
    terminal_samples: u64,
    completed_sum: f64,
    max_qual_sum: f64,
}

struct RlPuctWorkerResult {
    sims: u64,
    root_visits: u64,
    root_value_sum: f64,
    root_completed_sum: f64,
    root_max_qual_sum: f64,
    root_steps_sum: f64,
    root_v_pi: f32,
    edge_stats: Vec<(ExpertAction, RlRootActionStats)>,
}

const NO_RL_CHILD: u32 = u32::MAX;

/// 有界 DAG 置换表槽数（32,768 × 16 B = 512 KiB，按需懒分配，0ms 冷启动）
const RL_TT_SLOTS: usize = 32_768;
const RL_TT_MASK: usize = RL_TT_SLOTS - 1;
const RL_TT_PROBES: usize = 4;

/// 严格内存护栏：固定容量单/多线程有界上限，杜绝 Vec 翻倍扩容峰值，确保 4T ICXV 总进程 RSS 严格 < 19 MiB。
/// 单线程紧凑固定上限：8,192×(64+33)B (0.76 MiB) + 98,304×32B (3.00 MiB) + 98,304×16B (1.50 MiB) + TT (0.50 MiB) = 5.76 MiB。
/// 共享 4T 紧凑固定上限：14,336×(64+33)B (1.33 MiB) + 86,016×32B (2.63 MiB) + 86,016×16B (1.31 MiB) + TT (0.50 MiB) = 5.77 MiB。
const RL_MAX_NODES_SINGLE: usize = 8_192;
const RL_COMPACT_TRIGGER_NODES: usize = 3_072;
const RL_COMPACT_TRIGGER_EDGES: usize = 40_960;
const RL_COMPACT_TRIGGER_BRANCHES: usize = 40_960;
const RL_MAX_NODES_MULTI: usize = 4_096;
const RL_MAX_EDGES: usize = 98_304;
const RL_MAX_BRANCHES: usize = 98_304;

const RL_VL_MAX_NODES: usize = 14_336;
const RL_VL_MAX_EDGES: usize = 86_016;
const RL_VL_MAX_BRANCHES: usize = 86_016;

const INV_VP1: [f32; 256] = {
    let mut tbl = [0.0f32; 256];
    let mut i = 0usize;
    while i < 256 {
        tbl[i] = 1.0 / (1.0 + i as f32);
        i += 1;
    }
    tbl
};

#[inline(always)]
fn inv_one_plus(v: u32) -> f32 {
    if (v as usize) < INV_VP1.len() {
        INV_VP1[v as usize]
    } else {
        1.0 / (1.0 + v as f32)
    }
}

/// 硬门槛配方未达标但顺利完工的极微小保底偏置（绝不压过任何可达标分支，但严格优于炸炉）
const HARD_THRESHOLD_COMPLETION_EPS: f32 = 1e-4;
/// 炸炉失败终局的惩罚步数（杜绝 `value=0, steps=0` 令步数惩罚 λ 反向鼓励尽快炸炉）
const BROKEN_TERMINAL_PENALTY_STEPS: f32 = 64.0;

#[derive(Clone, Copy, Default)]
struct RlTtEntry {
    hash: u64,
    node_idx: u32,
    generation: u32,
}

/// 显式机会节点转移边（16 字节，4 条/缓存行，0 跨行）：
/// 编码「成功/失败 × 下一球色（含 11 态可见 `Robust -> Sturdy` 转移概率）+ 并发虚拟损失计数」
#[derive(Clone, Copy)]
#[repr(C)]
struct RlChanceBranch {
    prob: f32,
    visits: u32,
    child_node: u32,
    vloss: u16,
    next_cond: CraftCondition,
    succeeded: bool,
}

const _: () = assert!(std::mem::size_of::<RlChanceBranch>() == 16);

const EDGE_VISITS_MASK: u32 = 0x00FF_FFFF;
const EDGE_VLOSS_SHIFT: u32 = 24;
const EDGE_CHANCE_START_MASK: u32 = 0x000F_FFFF; // 20 bits: up to 1,048,575 branches
const EDGE_CHANCE_LEN_SHIFT: u32 = 20;
const EDGE_CHANCE_LEN_MASK: u32 = 0x1F; // 5 bits: up to 31 chance branches
const EDGE_ACTION_SHIFT: u32 = 25;
const EDGE_ACTION_MASK: u32 = 0x3F; // 6 bits: up to 63 actions
const EDGE_EXPANDED_BIT: u32 = 1u32 << 31;

/// 紧凑 32 字节动作边（每 64B 缓存行精确容纳 2 条边，0 跨行）：
/// - `visits_and_vl`: 低 24 位为访问次数（最大 16,777,215），高 8 位为并发虚拟损失 `vloss`（最大 255）
/// - `meta`: `chance_start(20b) | chance_len(5b) | action_idx(6b) | chance_expanded(1b)`
#[derive(Clone, Copy)]
#[repr(C, align(32))]
struct RlActionEdge {
    prior: f32,
    log_prob: f32,
    visits_and_vl: u32,
    q_value: f32,
    q_steps: f32,
    q_completed: f32,
    q_max_qual: f32,
    meta: u32,
}

const _: () = assert!(std::mem::size_of::<RlActionEdge>() == 32);

impl RlActionEdge {
    #[inline(always)]
    fn new(action: ExpertAction, prior: f32, log_prob: f32) -> Self {
        let act_idx = (action_index(action) as u32) & EDGE_ACTION_MASK;
        Self {
            prior,
            log_prob,
            visits_and_vl: 0,
            q_value: 0.0,
            q_steps: 0.0,
            q_completed: 0.0,
            q_max_qual: 0.0,
            meta: act_idx << EDGE_ACTION_SHIFT,
        }
    }

    #[inline(always)]
    fn action(self) -> ExpertAction {
        let idx = ((self.meta >> EDGE_ACTION_SHIFT) & EDGE_ACTION_MASK) as usize;
        ExpertAction::ALL[idx]
    }

    #[inline(always)]
    fn chance_expanded(self) -> bool {
        (self.meta & EDGE_EXPANDED_BIT) != 0
    }

    #[inline(always)]
    fn chance_start(self) -> usize {
        (self.meta & EDGE_CHANCE_START_MASK) as usize
    }

    #[inline(always)]
    fn chance_len(self) -> usize {
        ((self.meta >> EDGE_CHANCE_LEN_SHIFT) & EDGE_CHANCE_LEN_MASK) as usize
    }

    #[inline(always)]
    fn set_chance_span(&mut self, start: usize, len: usize) {
        debug_assert!(start <= EDGE_CHANCE_START_MASK as usize);
        debug_assert!(len <= EDGE_CHANCE_LEN_MASK as usize);
        let act_bits = self.meta & (EDGE_ACTION_MASK << EDGE_ACTION_SHIFT);
        self.meta = (start as u32 & EDGE_CHANCE_START_MASK)
            | (((len as u32) & EDGE_CHANCE_LEN_MASK) << EDGE_CHANCE_LEN_SHIFT)
            | act_bits
            | EDGE_EXPANDED_BIT;
    }

    #[inline(always)]
    fn clear_chance(&mut self) {
        let act_bits = self.meta & (EDGE_ACTION_MASK << EDGE_ACTION_SHIFT);
        self.meta = act_bits;
    }

    #[inline(always)]
    fn visits(self) -> u32 {
        self.visits_and_vl & EDGE_VISITS_MASK
    }

    #[inline(always)]
    fn vloss(self) -> u8 {
        (self.visits_and_vl >> EDGE_VLOSS_SHIFT) as u8
    }

    #[inline(always)]
    fn inc_visits(&mut self) {
        let v = self.visits();
        if v < EDGE_VISITS_MASK {
            self.visits_and_vl = (self.visits_and_vl & !EDGE_VISITS_MASK) | (v + 1);
        }
    }

    #[inline(always)]
    fn inc_vloss(&mut self) {
        let vl = self.vloss().saturating_add(1);
        self.visits_and_vl =
            (self.visits_and_vl & EDGE_VISITS_MASK) | (u32::from(vl) << EDGE_VLOSS_SHIFT);
    }

    #[inline(always)]
    fn dec_vloss(&mut self) {
        let vl = self.vloss().saturating_sub(1);
        self.visits_and_vl =
            (self.visits_and_vl & EDGE_VISITS_MASK) | (u32::from(vl) << EDGE_VLOSS_SHIFT);
    }
}

/// 热路径 64 字节对齐决策节点（SoA 拆分：`ExpertState` 移至冷数组 `RlPuctArena::node_states`，
/// 内置 O(1) 增量回传累加器，精准命中单条 64B 缓存行，0 跨行撕裂）。
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct RlDecisionNode {
    visits: u32,
    edge_start: u32,
    q_value: f32,
    q_steps: f32,
    q_completed: f32,
    q_max_qual: f32,
    nn_value: f32,
    nn_completed: f32,
    nn_max_qual: f32,
    /// `f32::NAN` 表示无期望步数预测（旧版 EXPV v1..v4）
    nn_expected_steps: f32,
    /// O(1) 增量节点回传累加器（初始化为 `nn_*`，每次边更新仅做 O(1) 差分）
    v_sum: f32,
    st_sum: f32,
    c_sum: f32,
    mq_sum: f32,
    edge_visits_sum: u32,
    edge_len: u8,
    is_terminal: bool,
    _pad: [u8; 2],
}

const _: () = assert!(std::mem::size_of::<RlDecisionNode>() == 64);

impl RlDecisionNode {
    #[inline]
    fn nn_steps_or_zero(&self) -> f32 {
        if self.nn_expected_steps.is_finite() {
            self.nn_expected_steps
        } else {
            0.0
        }
    }
}

#[inline(always)]
fn wymix(a: u64, b: u64) -> u64 {
    let r = u128::from(a).wrapping_mul(u128::from(b));
    (r as u64) ^ ((r >> 64) as u64)
}

/// 4-word 并行 WyHash (`wymix`) 状态哈希（消除串行 FNV-1a 乘法链，零 64-bit 碰撞）
#[inline]
fn hash_expert_state(s: &ExpertState) -> u64 {
    let w0 = u64::from(s.step)
        | (u64::from(s.durability) << 16)
        | (u64::from(s.cp) << 32)
        | (u64::from(s.condition as u8) << 48);
    let w1 = u64::from(s.progress) | (u64::from(s.quality) << 32);
    let b = &s.buffs;
    let flags: u8 = u8::from(b.expedience)
        | (u8::from(b.trained_perfection_available) << 1)
        | (u8::from(b.trained_perfection_active) << 2)
        | (u8::from(b.heart_and_soul_available) << 3)
        | (u8::from(b.heart_and_soul_active) << 4)
        | (u8::from(b.quick_innovation_available) << 5)
        | (((b.combo as u8) & 0x3) << 6);
    let w2 = u64::from(b.inner_quiet)
        | (u64::from(b.waste_not) << 8)
        | (u64::from(b.innovation) << 16)
        | (u64::from(b.veneration) << 24)
        | (u64::from(b.great_strides) << 32)
        | (u64::from(b.muscle_memory) << 40)
        | (u64::from(b.manipulation) << 48)
        | (u64::from(flags) << 56);
    let w3 = u64::from(b.careful_observation_charges)
        | (u64::from(s.steady_hand_left) << 8)
        | (u64::from(s.steady_hand_charges) << 16)
        | (u64::from(b.final_appraisal) << 24)
        | (u64::from(s.material_miracle_left) << 32)
        | (u64::from(s.material_miracle_charges) << 40);
    let a = wymix(w0 ^ 0xa076_1d64_78bd_642f, w1 ^ 0xe703_7ed1_a0b4_28db);
    let c = wymix(w2 ^ 0x8ebc_6af0_9c88_c6e3, w3 ^ 0x5899_65cc_7537_4cc3);
    wymix(a, c)
}

fn compute_spec_search_fingerprint(
    spec: &ExpertRecipeSpec,
    model_version: u32,
    is_sh_det: bool,
) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mix = |h: &mut u64, v: u64| {
        *h ^= v;
        *h = h.wrapping_mul(0x0100_0000_01b3);
    };
    mix(&mut h, u64::from(spec.recipe_level));
    mix(&mut h, u64::from(spec.max_progress));
    mix(&mut h, u64::from(spec.max_quality));
    mix(&mut h, u64::from(spec.max_durability));
    mix(&mut h, u64::from(spec.base_progress));
    mix(&mut h, u64::from(spec.base_quality));
    mix(&mut h, u64::from(spec.job_level));
    mix(&mut h, u64::from(spec.max_cp));
    mix(&mut h, u64::from(spec.is_expert));
    mix(&mut h, u64::from(spec.is_collectable));
    mix(&mut h, u64::from(spec.manipulation_unlocked));
    mix(&mut h, u64::from(spec.specialist));
    mix(&mut h, u64::from(spec.splendorous_good_bonus));
    mix(&mut h, u64::from(spec.recipe_job_level));
    mix(&mut h, u64::from(spec.stellar_steady_hand_charges));
    mix(&mut h, u64::from(spec.material_miracle_charges));
    mix(&mut h, u64::from(model_version));
    mix(&mut h, u64::from(is_sh_det));
    let tiers = spec.effective_quality_tiers();
    for t in tiers {
        mix(&mut h, u64::from(t));
    }
    for w in spec.effective_utility_weights().as_array() {
        mix(&mut h, u64::from(w.to_bits()));
    }
    for &(cond, prob) in &spec.conditions.fresh_distribution() {
        mix(&mut h, u64::from(cond as u8));
        mix(&mut h, u64::from(prob.to_bits()));
    }
    // 区分 StandardMarkov vs LegacyIid（按 Good 下一球转移分布指纹）
    for &(cond, prob) in &spec.conditions.next_distribution(CraftCondition::Good) {
        mix(&mut h, u64::from(cond as u8) ^ 0xA5);
        mix(&mut h, u64::from(prob.to_bits()));
    }
    h
}

/// 平坦复用的显式 Chance-Node + 有界 DAG 置换表搜索 Arena（SoA 紧凑布局）：
/// - `nodes`: 热路径 64B 对齐决策节点
/// - `node_states`: 冷状态数组（与 `nodes` 等长）
/// - `node_u_std`: 量化 1B 冷数组（每节点 1B，[0, 0.60] 映射到 u8 0..=255），记录 `ICXV` HL-Gauss `U_RAW` 的 `u_std`（`EXPV` 及终局节点为 `0`），供内曼最优机会分支分配使用，绝不膨胀热 64B `RlDecisionNode`
/// - `edges`: 紧凑 32B 动作边（2 条/缓存行）
/// - `branches`: 16B 显式机会分支（4 条/缓存行）
/// - `legacy_*_undisc`: 仅旧版 `EXPV v1..v4` 模型按需分配，`EXPV v5` / `ICXV` 保持 0 字节
struct RlPuctArena {
    nodes: Vec<RlDecisionNode>,
    node_states: Vec<ExpertState>,
    node_u_std: Vec<u8>,
    edges: Vec<RlActionEdge>,
    branches: Vec<RlChanceBranch>,
    /// Legacy EXPV v1..v4 undiscounted edge values `[q_undisc, q_undisc_raw]` (empty for v5/ICXV)
    legacy_edge_undisc: Vec<[f32; 2]>,
    /// Legacy EXPV v1..v4 undiscounted node values `[q_undisc, q_undisc_raw, nn_undisc_raw]` (empty for v5/ICXV)
    legacy_node_undisc: Vec<[f32; 3]>,
    tt: Vec<RlTtEntry>,
    tt_gen: u32,
    /// 树内目标函数完工率微偏置：`reqQ > 0` 硬门槛配方为 `0.0`，其余配方为 `HARD_THRESHOLD_COMPLETION_EPS`
    completion_eps: f32,
    /// 可选宇宙任务技能单次保留代价（默认 `0.0`）
    duty_action_reserve_penalty: f32,
    /// 回溯路径：`(node_idx, edge_idx, branch_idx, step_inc)`
    path: Vec<(u32, u32, u32, f32)>,
}

impl RlPuctArena {
    fn new() -> Self {
        Self {
            nodes: Vec::new(),
            node_states: Vec::new(),
            node_u_std: Vec::new(),
            edges: Vec::new(),
            branches: Vec::new(),
            legacy_edge_undisc: Vec::new(),
            legacy_node_undisc: Vec::new(),
            tt: Vec::new(),
            tt_gen: 1,
            completion_eps: HARD_THRESHOLD_COMPLETION_EPS,
            duty_action_reserve_penalty: 0.0,
            path: Vec::with_capacity(64),
        }
    }

    #[inline]
    fn ensure_tt(&mut self) {
        if self.tt.len() != RL_TT_SLOTS {
            self.tt = vec![RlTtEntry::default(); RL_TT_SLOTS];
            self.tt_gen = 1;
        }
    }

    #[inline]
    fn clear_tt(&mut self) {
        self.ensure_tt();
        self.tt_gen = self.tt_gen.wrapping_add(1);
        if self.tt_gen == 0 {
            for e in &mut self.tt {
                e.generation = 0;
            }
            self.tt_gen = 1;
        }
    }

    #[inline]
    fn ensure_fixed_capacity(&mut self, max_nodes: usize) {
        self.ensure_fixed_capacity_ex(max_nodes, RL_MAX_EDGES, RL_MAX_BRANCHES);
    }

    #[inline]
    fn ensure_fixed_capacity_ex(
        &mut self,
        max_nodes: usize,
        max_edges: usize,
        max_branches: usize,
    ) {
        self.ensure_tt();
        if self.nodes.capacity() < max_nodes {
            self.nodes.reserve_exact(max_nodes - self.nodes.len());
        }
        if self.node_states.capacity() < max_nodes {
            self.node_states
                .reserve_exact(max_nodes - self.node_states.len());
        }
        if self.node_u_std.capacity() < max_nodes {
            self.node_u_std
                .reserve_exact(max_nodes - self.node_u_std.len());
        }
        if self.edges.capacity() < max_edges {
            self.edges.reserve_exact(max_edges - self.edges.len());
        }
        if self.branches.capacity() < max_branches {
            self.branches
                .reserve_exact(max_branches - self.branches.len());
        }
    }

    #[inline]
    fn reset(&mut self, _init_cap: usize, max_depth: usize) {
        self.nodes.clear();
        self.node_states.clear();
        self.node_u_std.clear();
        self.edges.clear();
        self.branches.clear();
        self.legacy_edge_undisc.clear();
        self.legacy_node_undisc.clear();
        self.path.clear();
        self.clear_tt();
        if self.path.capacity() < max_depth + 2 {
            self.path.reserve(max_depth + 2 - self.path.capacity());
        }
    }

    #[inline]
    fn is_at_capacity(&self, max_nodes: usize, max_actions_per_node: usize) -> bool {
        let max_e = self.edges.capacity().max(RL_MAX_EDGES);
        let max_b = self.branches.capacity().max(RL_MAX_BRANCHES);
        self.is_at_capacity_ex(max_nodes, max_actions_per_node, max_e, max_b)
    }

    #[inline]
    fn is_at_capacity_ex(
        &self,
        max_nodes: usize,
        max_actions_per_node: usize,
        max_edges: usize,
        max_branches: usize,
    ) -> bool {
        self.nodes.len() >= max_nodes
            || self.edges.len() + max_actions_per_node + 4 >= max_edges
            || self.branches.len() + 24 >= max_branches
    }

    #[inline]
    fn release_memory(&mut self) {
        self.nodes = Vec::new();
        self.node_states = Vec::new();
        self.node_u_std = Vec::new();
        self.edges = Vec::new();
        self.branches = Vec::new();
        self.legacy_edge_undisc = Vec::new();
        self.legacy_node_undisc = Vec::new();
        self.tt = Vec::new();
        self.path.clear();
        self.tt_gen = 1;
    }

    #[inline]
    fn tt_lookup(&self, state: &ExpertState, hash: u64) -> Option<usize> {
        if self.tt.len() != RL_TT_SLOTS {
            return None;
        }
        let base = (hash as usize) & RL_TT_MASK;
        for probe in 0..RL_TT_PROBES {
            let entry = self.tt[(base + probe) & RL_TT_MASK];
            if entry.generation != self.tt_gen {
                return None;
            }
            if entry.hash == hash {
                let idx = entry.node_idx as usize;
                if idx < self.node_states.len() && self.node_states[idx] == *state {
                    return Some(idx);
                }
            }
        }
        None
    }

    #[inline]
    fn tt_insert(&mut self, hash: u64, node_idx: usize) {
        if self.tt.len() != RL_TT_SLOTS {
            return;
        }
        let base = (hash as usize) & RL_TT_MASK;
        let idx_u32 = node_idx as u32;
        for probe in 0..RL_TT_PROBES {
            let slot = (base + probe) & RL_TT_MASK;
            let entry = &mut self.tt[slot];
            if entry.generation != self.tt_gen || (entry.hash == hash && entry.node_idx == idx_u32)
            {
                *entry = RlTtEntry {
                    hash,
                    node_idx: idx_u32,
                    generation: self.tt_gen,
                };
                return;
            }
        }
        // 4 路探测全满时采用直接映射覆盖首槽，保证严格 O(1) 有界内存
        self.tt[base] = RlTtEntry {
            hash,
            node_idx: idx_u32,
            generation: self.tt_gen,
        };
    }

    /// 以 `root_idx` 为新根执行 BFS 子图压缩，仅保留可达的活跃 DAG 节点/边/机会分支并重建 TT，
    /// 彻底杜绝跨步树复用过程中的死节点累积与内存泄漏。
    fn compact_from_root(&mut self, root_idx: usize) -> usize {
        if root_idx >= self.nodes.len() {
            self.reset(1024, 48);
            return 0;
        }
        let has_legacy = !self.legacy_node_undisc.is_empty();
        let mut remap = vec![NO_RL_CHILD; self.nodes.len()];
        let mut queue: Vec<usize> = Vec::with_capacity(512);
        remap[root_idx] = 0;
        queue.push(root_idx);

        let mut new_nodes: Vec<RlDecisionNode> = Vec::with_capacity(512);
        let mut new_states: Vec<ExpertState> = Vec::with_capacity(512);
        let mut new_u_std: Vec<u8> = Vec::with_capacity(512);
        let mut new_edges: Vec<RlActionEdge> = Vec::with_capacity(3072);
        let mut new_branches: Vec<RlChanceBranch> = Vec::with_capacity(2048);
        let mut new_leg_nodes: Vec<[f32; 3]> = if has_legacy {
            Vec::with_capacity(512)
        } else {
            Vec::new()
        };
        let mut new_leg_edges: Vec<[f32; 2]> = if has_legacy {
            Vec::with_capacity(3072)
        } else {
            Vec::new()
        };

        let mut q_head = 0usize;
        while q_head < queue.len() {
            let old_idx = queue[q_head];
            q_head += 1;
            let mut node = self.nodes[old_idx];
            let state = self.node_states[old_idx];
            let old_e_start = node.edge_start as usize;
            let e_len = usize::from(node.edge_len);
            let new_e_start = new_edges.len() as u32;

            for ei in 0..e_len {
                let mut edge = self.edges[old_e_start + ei];
                if edge.chance_expanded() && edge.chance_len() > 0 {
                    let old_b_start = edge.chance_start();
                    let b_len = edge.chance_len();
                    let new_b_start = new_branches.len();
                    for bi in 0..b_len {
                        let mut br = self.branches[old_b_start + bi];
                        if br.child_node != NO_RL_CHILD {
                            let old_child = br.child_node as usize;
                            let mapped = if remap[old_child] != NO_RL_CHILD {
                                remap[old_child]
                            } else {
                                let next_id = queue.len() as u32;
                                remap[old_child] = next_id;
                                queue.push(old_child);
                                next_id
                            };
                            br.child_node = mapped;
                        }
                        br.vloss = 0;
                        new_branches.push(br);
                    }
                    edge.set_chance_span(new_b_start, b_len);
                } else {
                    edge.clear_chance();
                }
                // Clear any transient vloss bit when compacting between steps
                edge.visits_and_vl &= EDGE_VISITS_MASK;
                new_edges.push(edge);
                if has_legacy {
                    new_leg_edges.push(self.legacy_edge_undisc[old_e_start + ei]);
                }
            }

            node.edge_start = new_e_start;
            new_nodes.push(node);
            new_states.push(state);
            new_u_std.push(self.node_u_std.get(old_idx).copied().unwrap_or(0));
            if has_legacy {
                new_leg_nodes.push(self.legacy_node_undisc[old_idx]);
            }
        }

        // 原地写回已预留的固定容量缓冲，彻底杜绝释放/重建 Vec 带来的 glibc 堆碎片与 RSS 爬升
        self.nodes.clear();
        self.nodes.extend_from_slice(&new_nodes);
        self.node_states.clear();
        self.node_states.extend_from_slice(&new_states);
        self.node_u_std.clear();
        self.node_u_std.extend_from_slice(&new_u_std);
        self.edges.clear();
        self.edges.extend_from_slice(&new_edges);
        self.branches.clear();
        self.branches.extend_from_slice(&new_branches);
        self.legacy_node_undisc.clear();
        if has_legacy {
            self.legacy_node_undisc.extend_from_slice(&new_leg_nodes);
        }
        self.legacy_edge_undisc.clear();
        if has_legacy {
            self.legacy_edge_undisc.extend_from_slice(&new_leg_edges);
        }
        self.path.clear();
        self.clear_tt();
        for idx in 0..self.node_states.len() {
            let h = hash_expert_state(&self.node_states[idx]);
            self.tt_insert(h, idx);
        }
        0
    }
}

/// 单制作会话内持久化 DAG 搜索树（绑定 `ExpertOnlineSolver` 实例，按需懒初始化）
struct PersistentRlTree {
    arena: RlPuctArena,
    spec_fp: u64,
    cached_u_eff: f32,
    cached_backup_mode: DecisionBackupMode,
    cached_max_steps_limit: Option<u16>,
    cached_duty_reserve_penalty_bits: u32,
    cached_seed: u64,
    initialized: bool,
    /// 零负债动态时间银行（每炉重置为 `0.0`，恒保证 `>= 0.0` 且 `mean_ms <= budget_ms`）
    time_bank_ms: f64,
}

impl PersistentRlTree {
    fn new() -> Self {
        Self {
            arena: RlPuctArena::new(),
            spec_fp: 0,
            cached_u_eff: f32::NAN,
            cached_backup_mode: DecisionBackupMode::SampleMean,
            cached_max_steps_limit: None,
            cached_duty_reserve_penalty_bits: 0,
            cached_seed: 0,
            initialized: false,
            time_bank_ms: 0.0,
        }
    }
}

thread_local! {
    static RL_PUCT_ARENA: RefCell<RlPuctArena> = RefCell::new(RlPuctArena::new());
}

/// 清空当前线程本地搜索 Arena 与置换表缓存（供测试或长会话切换释放内存）
pub fn clear_tls_search_cache() {
    RL_PUCT_ARENA.with(|cell| {
        if let Ok(mut arena) = cell.try_borrow_mut() {
            arena.release_memory();
        }
    });
}

#[derive(Clone, Copy)]
struct RlLeafEval {
    value: f32,
    undisc_raw: f32,
    completed: f32,
    max_qual: f32,
    #[allow(dead_code)]
    q_ratio: Option<f32>,
    expected_steps: Option<f32>,
    u_std: f32,
}

/// 物理上严格劣势的满耐久回耐动作（耐久已满时释放精修/掌握以外的回耐纯烧 CP 零收益）。
#[inline]
fn is_dominated_full_dur_mend(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    action: ExpertAction,
) -> bool {
    matches!(
        action,
        ExpertAction::ImmaculateMend | ExpertAction::MasterMend
    ) && state.durability >= spec.max_durability
}

/// 条件感知 100% 无损 `WasteNot` / `WasteNot2` 严格支配剪枝：
/// - `WasteNot`：`w >= 4 + primed_bonus`（常态/高效 `w >= 4`，长持续 `w >= 6`）；
/// - `WasteNot2`：高效 `Pliant` 下 `w >= 7`（保留 `w = 4..6` 的低 CP 高效续层最优线），
///   非 `Pliant` 下 `w >= 6 + primed_bonus`（常态 `w >= 6`，长持续 `w >= 8`）。
#[inline]
pub fn is_dominated_waste_not(state: &ExpertState, action: ExpertAction) -> bool {
    let primed_bonus: u8 = if state.condition == CraftCondition::Primed {
        2
    } else {
        0
    };
    match action {
        ExpertAction::WasteNot => state.buffs.waste_not >= 4 + primed_bonus,
        ExpertAction::WasteNot2 => {
            if state.condition == CraftCondition::Pliant {
                state.buffs.waste_not >= 7
            } else {
                state.buffs.waste_not >= 6 + primed_bonus
            }
        }
        _ => false,
    }
}

/// 物理上严格劣势或冗余的动作（满耐回耐 + 已激活时重复释放最终确认 + 满品/纯进展神速技巧 + 无损俭约重放）
#[inline]
fn is_dominated_rl_action(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    action: ExpertAction,
) -> bool {
    is_dominated_full_dur_mend(state, spec, action)
        || (action == ExpertAction::FinalAppraisal && state.buffs.final_appraisal > 0)
        || (action == ExpertAction::TrainedEye
            && (spec.max_quality == 0 || state.quality >= spec.max_quality))
        || is_dominated_waste_not(state, action)
}

/// 零堆分配栈上合法动作枚举 + 低耐生存护栏过滤（可选叠加 ProgressFinishOracle 安全掩码）：
/// 若存在安全动作则剪除即刻炸炉、低耐赌命、满耐无效回耐及不可确定性完工死路，否则完整保留优雅回退集合。
#[inline]
fn legal_safe_actions_stack(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    oracle_safe_mask: Option<&[bool; RL_NUM_ACTIONS]>,
    model_num_actions: usize,
) -> (
    [ExpertAction; RL_NUM_ACTIONS],
    usize,
    [bool; RL_NUM_ACTIONS],
) {
    let has_recovery = has_safe_durability_recovery(state, spec);
    let action_limit = model_num_actions.clamp(1, RL_NUM_ACTIONS);
    let mut all_legal = [ExpertAction::MuscleMemory; RL_NUM_ACTIONS];
    let mut all_len = 0usize;
    let mut all_mask = [false; RL_NUM_ACTIONS];

    let mut fallback_legal = [ExpertAction::MuscleMemory; RL_NUM_ACTIONS];
    let mut fallback_len = 0usize;
    let mut fallback_mask = [false; RL_NUM_ACTIONS];

    let mut safe_legal = [ExpertAction::MuscleMemory; RL_NUM_ACTIONS];
    let mut safe_len = 0usize;
    let mut safe_mask = [false; RL_NUM_ACTIONS];

    let mut oracle_legal = [ExpertAction::MuscleMemory; RL_NUM_ACTIONS];
    let mut oracle_len = 0usize;
    let mut oracle_mask = [false; RL_NUM_ACTIONS];

    for (i, &act) in ExpertAction::ALL[..action_limit].iter().enumerate() {
        if ExpertSim::is_legal(state, spec, act) {
            all_legal[all_len] = act;
            all_len += 1;
            all_mask[i] = true;
            if act != ExpertAction::FinalAppraisal {
                fallback_legal[fallback_len] = act;
                fallback_len += 1;
                fallback_mask[i] = true;
            }
            let hazard = is_rl_guarded_hazard(state, spec, act, has_recovery)
                || is_dominated_rl_action(state, spec, act);
            if !hazard {
                safe_legal[safe_len] = act;
                safe_len += 1;
                safe_mask[i] = true;
                if oracle_safe_mask.is_none_or(|m| m[i]) {
                    oracle_legal[oracle_len] = act;
                    oracle_len += 1;
                    oracle_mask[i] = true;
                }
            }
        }
    }

    if all_len == 0 && action_limit < RL_NUM_ACTIONS {
        for (offset, &act) in ExpertAction::ALL[action_limit..].iter().enumerate() {
            let i = action_limit + offset;
            if ExpertSim::is_legal(state, spec, act) {
                all_legal[all_len] = act;
                all_len += 1;
                all_mask[i] = true;
            }
        }
    }

    // 0-step FinalAppraisal alone (when every step-advancing action is already a hazard) cannot
    // roll a new orb or recover durability/CP — treat as dead-end so we never loop FinalAppraisal.
    let only_useless_fa = safe_len == 1 && safe_legal[0] == ExpertAction::FinalAppraisal;
    let oracle_only_useless_fa = oracle_len == 1 && oracle_legal[0] == ExpertAction::FinalAppraisal;

    if oracle_safe_mask.is_some() && oracle_len > 0 && !oracle_only_useless_fa {
        (oracle_legal, oracle_len, oracle_mask)
    } else if safe_len > 0 && !only_useless_fa {
        (safe_legal, safe_len, safe_mask)
    } else if fallback_len > 0 {
        (fallback_legal, fallback_len, fallback_mask)
    } else {
        (all_legal, all_len, all_mask)
    }
}

#[inline]
fn create_terminal_rl_node(
    state: ExpertState,
    spec: &ExpertRecipeSpec,
    eval_ctx: &RlStaticEvalContext,
    arena: &mut RlPuctArena,
) -> (usize, RlLeafEval) {
    let eval = rl_terminal_eval(&state, spec, eval_ctx);
    let init_steps = eval.expected_steps.unwrap_or(0.0);
    let idx = arena.nodes.len();
    arena.nodes.push(RlDecisionNode {
        visits: 1,
        edge_start: arena.edges.len() as u32,
        q_value: eval.value,
        q_steps: init_steps,
        q_completed: eval.completed,
        q_max_qual: eval.max_qual,
        nn_value: eval.value,
        nn_completed: eval.completed,
        nn_max_qual: eval.max_qual,
        nn_expected_steps: init_steps,
        v_sum: eval.value,
        st_sum: init_steps,
        c_sum: eval.completed,
        mq_sum: eval.max_qual,
        edge_visits_sum: 0,
        edge_len: 0,
        is_terminal: true,
        _pad: [0; 2],
    });
    arena.node_states.push(state);
    arena.node_u_std.push(0);
    if !eval_ctx.is_conditioned_v5 {
        arena
            .legacy_node_undisc
            .push([eval.undisc_raw, eval.undisc_raw, eval.undisc_raw]);
    }
    let h = hash_expert_state(&state);
    arena.tt_insert(h, idx);
    (idx, eval)
}

#[allow(clippy::too_many_arguments)]
fn expand_rl_node(
    state: ExpertState,
    spec: &ExpertRecipeSpec,
    eval_ctx: &RlStaticEvalContext,
    neural: &MlpPolicyValueEvaluator,
    max_actions: usize,
    prior_temp: f32,
    oracle_safe_mask: Option<&[bool; RL_NUM_ACTIONS]>,
    arena: &mut RlPuctArena,
) -> (usize, RlLeafEval) {
    if state.is_terminal(spec) {
        return create_terminal_rl_node(state, spec, eval_ctx, arena);
    }

    let (candidates, cand_len, mask) =
        legal_safe_actions_stack(&state, spec, oracle_safe_mask, eval_ctx.model_num_actions);
    if cand_len == 0 {
        let idx = arena.nodes.len();
        arena.nodes.push(RlDecisionNode {
            visits: 1,
            edge_start: arena.edges.len() as u32,
            q_value: 0.0,
            q_steps: 0.0,
            q_completed: 0.0,
            q_max_qual: 0.0,
            nn_value: 0.0,
            nn_completed: 0.0,
            nn_max_qual: 0.0,
            nn_expected_steps: 0.0,
            v_sum: 0.0,
            st_sum: 0.0,
            c_sum: 0.0,
            mq_sum: 0.0,
            edge_visits_sum: 0,
            edge_len: 0,
            is_terminal: true,
            _pad: [0; 2],
        });
        arena.node_states.push(state);
        arena.node_u_std.push(0);
        if !eval_ctx.is_conditioned_v5 {
            arena.legacy_node_undisc.push([0.0, 0.0, 0.0]);
        }
        let h = hash_expert_state(&state);
        arena.tt_insert(h, idx);
        return (
            idx,
            RlLeafEval {
                value: 0.0,
                undisc_raw: 0.0,
                completed: 0.0,
                max_qual: 0.0,
                q_ratio: None,
                expected_steps: Some(0.0),
                u_std: 0.0,
            },
        );
    }

    let (probs, log_probs, eval) = eval_ctx.eval_leaf(&state, &mask, prior_temp, neural);

    let edge_start = arena.edges.len() as u32;
    let edge_len = if cand_len > max_actions {
        let mut ranked = [(ExpertAction::MuscleMemory, 0.0f32, f32::NEG_INFINITY); RL_NUM_ACTIONS];
        for i in 0..cand_len {
            let act = candidates[i];
            let ai = action_index(act);
            ranked[i] = (act, probs[ai], log_probs[ai]);
        }
        ranked[..cand_len].sort_by(|a, b| b.1.total_cmp(&a.1));
        let keep = max_actions;
        let mut sum_p = 0.0f32;
        for &(_, p, _) in &ranked[..keep] {
            sum_p += p;
        }
        let (inv_sum, log_norm) = if sum_p > 1e-6 {
            (1.0 / sum_p, sum_p.ln())
        } else {
            (1.0, 0.0)
        };
        for &(act, p, lp) in &ranked[..keep] {
            arena
                .edges
                .push(RlActionEdge::new(act, p * inv_sum, lp - log_norm));
            if !eval_ctx.is_conditioned_v5 {
                arena.legacy_edge_undisc.push([0.0, 0.0]);
            }
        }
        keep
    } else {
        for &act in &candidates[..cand_len] {
            let ai = action_index(act);
            arena
                .edges
                .push(RlActionEdge::new(act, probs[ai], log_probs[ai]));
            if !eval_ctx.is_conditioned_v5 {
                arena.legacy_edge_undisc.push([0.0, 0.0]);
            }
        }
        cand_len
    };

    let init_steps = eval.expected_steps.unwrap_or(0.0);
    let idx = arena.nodes.len();
    arena.nodes.push(RlDecisionNode {
        visits: 1,
        edge_start,
        q_value: eval.value,
        q_steps: init_steps,
        q_completed: eval.completed,
        q_max_qual: eval.max_qual,
        nn_value: eval.value,
        nn_completed: eval.completed,
        nn_max_qual: eval.max_qual,
        nn_expected_steps: eval.expected_steps.unwrap_or(f32::NAN),
        v_sum: eval.value,
        st_sum: init_steps,
        c_sum: eval.completed,
        mq_sum: eval.max_qual,
        edge_visits_sum: 0,
        edge_len: edge_len as u8,
        is_terminal: false,
        _pad: [0; 2],
    });
    arena.node_states.push(state);
    arena.node_u_std.push(encode_u_std_u8(eval.u_std));
    if !eval_ctx.is_conditioned_v5 {
        arena
            .legacy_node_undisc
            .push([eval.undisc_raw, eval.undisc_raw, eval.undisc_raw]);
    }
    let h = hash_expert_state(&state);
    arena.tt_insert(h, idx);
    (idx, eval)
}

/// 零堆分配懒展开动作边对应的全部显式机会节点分支（成功率 × 下一球色条件转移，支持 11 态可见 `Robust -> Sturdy` 确定性单分支展开）。
/// 直接在栈上生成条件分布，仅对成功/失败各做 1 次终局试探，避免展开阶段重复执行多次完整 `apply_step` 与堆分配。
fn ensure_chance_branches_expanded(
    arena: &mut RlPuctArena,
    cur_state: &ExpertState,
    spec: &ExpertRecipeSpec,
    edge_idx: usize,
) -> (usize, usize) {
    if arena.edges[edge_idx].chance_expanded() {
        let e = arena.edges[edge_idx];
        return (e.chance_start(), e.chance_len());
    }
    let action = arena.edges[edge_idx].action();
    let start = arena.branches.len();

    if !ExpertSim::is_legal(cur_state, spec, action) {
        arena.edges[edge_idx].set_chance_span(start, 0);
        return (start, 0);
    }

    let succ_rate = f32::from(ExpertSim::success_rate(cur_state, action)) / 100.0;
    let mut cond_buf = [(CraftCondition::Normal, 0.0f32); 11];
    let cond_len =
        spec.conditions
            .write_action_condition_distribution(cur_state, action, &mut cond_buf);

    let mut prob_sum = 0.0f32;
    let mut count = 0usize;
    for &(succeeded, s_prob) in &[(true, succ_rate), (false, 1.0 - succ_rate)] {
        if s_prob <= 1e-6 {
            continue;
        }
        let Some(probe) =
            ExpertSim::apply_step(cur_state, spec, action, succeeded, CraftCondition::Normal)
        else {
            continue;
        };
        if probe.next_state.is_terminal(spec) {
            arena.branches.push(RlChanceBranch {
                prob: s_prob,
                visits: 0,
                child_node: NO_RL_CHILD,
                vloss: 0,
                next_cond: CraftCondition::Normal,
                succeeded,
            });
            prob_sum += s_prob;
            count += 1;
            continue;
        }
        for &(next_cond, c_prob) in &cond_buf[..cond_len] {
            let p = s_prob * c_prob;
            if p <= 1e-6 {
                continue;
            }
            arena.branches.push(RlChanceBranch {
                prob: p,
                visits: 0,
                child_node: NO_RL_CHILD,
                vloss: 0,
                next_cond,
                succeeded,
            });
            prob_sum += p;
            count += 1;
            if count >= EDGE_CHANCE_LEN_MASK as usize {
                break;
            }
        }
    }

    if prob_sum > 1e-6 && (prob_sum - 1.0).abs() > 1e-5 {
        let inv_sum = 1.0 / prob_sum;
        for b in &mut arena.branches[start..start + count] {
            b.prob *= inv_sum;
        }
    }

    arena.edges[edge_idx].set_chance_span(start, count);
    (start, count)
}

const NEYMAN_STD_MIN: f32 = 0.15;
const NEYMAN_STD_MAX: f32 = 0.55;
const NEYMAN_STD_NEUTRAL: f32 = 0.30;
const NEYMAN_U8_MAX_STD: f32 = 0.60;

#[inline(always)]
fn encode_u_std_u8(s: f32) -> u8 {
    if !s.is_finite() || s <= 1e-6 {
        0
    } else {
        ((s / NEYMAN_U8_MAX_STD).clamp(0.0, 1.0) * 255.0)
            .round()
            .clamp(1.0, 255.0) as u8
    }
}

#[inline(always)]
fn decode_u_std_u8(b: u8) -> f32 {
    (f32::from(b) / 255.0) * NEYMAN_U8_MAX_STD
}

#[inline(always)]
fn chance_branches_have_neyman_std(branches: &[RlChanceBranch], node_u_std: &[u8]) -> bool {
    for b in branches {
        if b.child_node != NO_RL_CHILD
            && node_u_std.get(b.child_node as usize).copied().unwrap_or(0) > 0
        {
            return true;
        }
    }
    false
}

#[inline(always)]
fn neyman_branch_weight(b: &RlChanceBranch, node_u_std: &[u8], fallback_std: f32) -> f32 {
    let safe_fallback = if fallback_std.is_finite() {
        fallback_std.clamp(NEYMAN_STD_MIN, NEYMAN_STD_MAX)
    } else {
        NEYMAN_STD_NEUTRAL
    };
    let sigma = if b.child_node != NO_RL_CHILD {
        let raw_u8 = node_u_std.get(b.child_node as usize).copied().unwrap_or(0);
        decode_u_std_u8(raw_u8).clamp(NEYMAN_STD_MIN, NEYMAN_STD_MAX)
    } else {
        safe_fallback
    };
    b.prob * sigma
}

/// 低方差无偏首访 + 分解式确定性赤字调度（`成败 outcome` × `下一球色 condition`）：
/// - 对随机技能（含成功/失败两类分支），`N=1` 按真实概率 `P(ok)/(P(ok)+P(fail))` 无偏抽样消除恒选成功偏置，`N=2` 必选对立面保成败全覆盖；
/// - 每组首次访问（`group_n == 0`）按精确条件球色分布 `p(cond | outcome)` 无偏抽样；
/// - `group_n >= 1` 后切换确定性赤字调度：
///   * `EXPV` 模型（无有效 `u_std`）：严格保持纯概率目标权重 `p_i`；
///   * `ICXV` 模型（HL-Gauss `U_RAW` 提供有效 `u_std`）：升级为内曼最优目标权重
///     `w_i ∝ p_i * clamp(u_std_i, 0.15, 0.55)`（未展开子节点回退用父节点 `u_std` 或中性 `0.30` 并归一化），
///     回传仍严格按真实 `p_i` 加权，在零偏置下最小化方差。
#[inline]
fn select_chance_branch_deficit(
    branches: &[RlChanceBranch],
    edge_visits: u32,
    node_u_std: &[u8],
    parent_u_std: f32,
    jitter: f32,
    rng: &mut FastRng,
) -> usize {
    let has_neyman = chance_branches_have_neyman_std(branches, node_u_std);
    let fallback_std = if parent_u_std.is_finite() && parent_u_std > 1e-6 {
        parent_u_std
    } else {
        NEYMAN_STD_NEUTRAL
    }
    .clamp(NEYMAN_STD_MIN, NEYMAN_STD_MAX);

    let mut p_ok = 0.0f32;
    let mut p_fail = 0.0f32;
    let mut w_ok = 0.0f32;
    let mut w_fail = 0.0f32;
    let mut n_ok = 0u32;
    let mut n_fail = 0u32;
    for b in branches {
        let w = if has_neyman {
            neyman_branch_weight(b, node_u_std, fallback_std)
        } else {
            b.prob
        };
        if b.succeeded {
            p_ok += b.prob;
            w_ok += w;
            n_ok = n_ok.saturating_add(b.visits);
        } else {
            p_fail += b.prob;
            w_fail += w;
            n_fail = n_fail.saturating_add(b.visits);
        }
    }

    let filter_outcome = if p_ok > 1e-6 && p_fail > 1e-6 {
        let pick_ok = if n_ok == 0 && n_fail == 0 {
            rng.next_f32() < p_ok / (p_ok + p_fail)
        } else if n_ok == 0 {
            true
        } else if n_fail == 0 {
            false
        } else {
            let n_next = edge_visits as f32 + 1.0;
            let (t_ok, t_fail) = if has_neyman {
                let inv = 1.0 / (w_ok + w_fail).max(1e-8);
                (w_ok * inv, w_fail * inv)
            } else {
                (p_ok, p_fail)
            };
            let d_ok = t_ok * n_next - n_ok as f32;
            let d_fail = t_fail * n_next - n_fail as f32;
            d_ok >= d_fail
        };
        Some(pick_ok)
    } else {
        None
    };

    let (group_p, group_w, group_n) = match filter_outcome {
        Some(true) => (p_ok.max(1e-6), w_ok.max(1e-8), n_ok),
        Some(false) => (p_fail.max(1e-6), w_fail.max(1e-8), n_fail),
        None => (1.0f32, (w_ok + w_fail).max(1e-8), edge_visits),
    };

    // 首访按精确条件概率无偏抽样，保证 E[Q_hat(N=1)] == E[Q]，避免 PUCT 因首访恒踩最差白球而过早剪枝好动作
    if group_n == 0 {
        let target = rng.next_f32() * group_p;
        let mut acc = 0.0f32;
        let mut last_match = 0usize;
        for (i, b) in branches.iter().enumerate() {
            if let Some(want_ok) = filter_outcome
                && b.succeeded != want_ok
            {
                continue;
            }
            last_match = i;
            acc += b.prob;
            if acc >= target {
                return i;
            }
        }
        return last_match;
    }

    let n_next = group_n as f32 + 1.0;
    let inv_group_norm = if has_neyman {
        1.0 / group_w
    } else {
        1.0 / group_p
    };

    let mut best_i = 0usize;
    let mut best_score = f32::NEG_INFINITY;
    let mut best_w = 0.0f32;
    let mut found = false;
    for (i, b) in branches.iter().enumerate() {
        if let Some(want_ok) = filter_outcome
            && b.succeeded != want_ok
        {
            continue;
        }
        let w = if has_neyman {
            neyman_branch_weight(b, node_u_std, fallback_std)
        } else {
            b.prob
        };
        let mut score = (w * inv_group_norm) * n_next - b.visits as f32;
        if jitter > 0.0 {
            score += (rng.next_f32() - 0.5) * jitter;
        }
        if !found || score > best_score + 1e-7 || ((score - best_score).abs() <= 1e-7 && w > best_w)
        {
            best_score = score;
            best_w = w;
            best_i = i;
            found = true;
        }
    }
    best_i
}

#[inline(always)]
fn edge_objective_score_at(
    arena: &RlPuctArena,
    edge_idx: usize,
    is_conditioned_v5: bool,
    lambda_eff: f32,
    legacy_disc_w: f32,
) -> f32 {
    let edge = &arena.edges[edge_idx];
    if is_conditioned_v5 {
        edge.q_value + arena.completion_eps * edge.q_completed - lambda_eff * edge.q_steps
    } else {
        let q_undisc = arena
            .legacy_edge_undisc
            .get(edge_idx)
            .map_or(edge.q_value, |u| u[0]);
        (1.0 - legacy_disc_w) * q_undisc + legacy_disc_w * edge.q_value
    }
}

#[inline(always)]
fn node_objective_score_at(
    arena: &RlPuctArena,
    node_idx: usize,
    is_conditioned_v5: bool,
    lambda_eff: f32,
    legacy_disc_w: f32,
) -> f32 {
    let node = &arena.nodes[node_idx];
    if is_conditioned_v5 {
        node.q_value + arena.completion_eps * node.q_completed - lambda_eff * node.q_steps
    } else {
        let q_undisc = arena
            .legacy_node_undisc
            .get(node_idx)
            .map_or(node.q_value, |u| u[0]);
        (1.0 - legacy_disc_w) * q_undisc + legacy_disc_w * node.q_value
    }
}

/// 按已访问机会分支的真实条件转移概率执行分解式加权回传：
/// - 确定性技能：`sum(p_i * Q_i) / sum(p_i)`；
/// - 随机技能（成败两侧均已访问）：`P(ok) * E[Q|ok] + P(fail) * E[Q|fail]`，从第 2 访起即彻底消除成败覆盖不均导致的乐观/悲观偏置。
#[inline]
fn recompute_edge_from_chance_branches(
    arena: &mut RlPuctArena,
    edge_idx: usize,
    step_inc: f32,
    gamma: f32,
    is_conditioned_v5: bool,
) {
    let e_meta = arena.edges[edge_idx];
    let e_action = e_meta.action();
    let c_start = e_meta.chance_start();
    let c_len = e_meta.chance_len();

    let mut p_tot = [0.0f32; 2]; // 0 = fail, 1 = ok
    let mut p_vis = [0.0f32; 2];
    let mut v_acc = [0.0f32; 2];
    let mut u_acc = [0.0f32; 2];
    let mut ur_acc = [0.0f32; 2];
    let mut st_acc = [0.0f32; 2];
    let mut comp_acc = [0.0f32; 2];
    let mut mq_acc = [0.0f32; 2];

    for bi in 0..c_len {
        let br = arena.branches[c_start + bi];
        let g = usize::from(br.succeeded);
        p_tot[g] += br.prob;
        if br.visits == 0 || br.child_node == NO_RL_CHILD {
            continue;
        }
        let child_idx = br.child_node as usize;
        let child = &arena.nodes[child_idx];
        let p = br.prob;
        p_vis[g] += p;
        if is_conditioned_v5 {
            v_acc[g] += p * child.q_value;
            st_acc[g] += p * (child.q_steps + step_inc);
        } else {
            let disc = rl_step_discount(e_action, child.is_terminal, gamma);
            let leg = arena.legacy_node_undisc.get(child_idx).copied().unwrap_or([
                child.q_value,
                child.q_value,
                child.nn_value,
            ]);
            v_acc[g] += p * (child.q_value * disc);
            u_acc[g] += p * (leg[0] - 0.0005 * step_inc).clamp(0.0, 1.0);
            ur_acc[g] += p * leg[1];
            st_acc[g] += p * (child.q_steps + step_inc);
        }
        comp_acc[g] += p * child.q_completed;
        mq_acc[g] += p * child.q_max_qual;
    }

    let duty_pen = if arena.duty_action_reserve_penalty > 0.0 && is_cosmic_duty_action(e_action) {
        arena.duty_action_reserve_penalty
    } else {
        0.0
    };

    if p_vis[0] > 1e-8 && p_vis[1] > 1e-8 {
        let tot = (p_tot[0] + p_tot[1]).max(1e-8);
        let w0 = p_tot[0] / (tot * p_vis[0]);
        let w1 = p_tot[1] / (tot * p_vis[1]);
        let edge = &mut arena.edges[edge_idx];
        let raw_q = w0 * v_acc[0] + w1 * v_acc[1];
        edge.q_value = if duty_pen > 0.0 {
            (raw_q - duty_pen).max(0.0)
        } else {
            raw_q
        };
        edge.q_steps = w0 * st_acc[0] + w1 * st_acc[1];
        edge.q_completed = w0 * comp_acc[0] + w1 * comp_acc[1];
        edge.q_max_qual = w0 * mq_acc[0] + w1 * mq_acc[1];
        if !is_conditioned_v5 && let Some(leg) = arena.legacy_edge_undisc.get_mut(edge_idx) {
            let raw_u = w0 * u_acc[0] + w1 * u_acc[1];
            let raw_ur = w0 * ur_acc[0] + w1 * ur_acc[1];
            if duty_pen > 0.0 {
                leg[0] = (raw_u - duty_pen).max(0.0);
                leg[1] = (raw_ur - duty_pen).max(0.0);
            } else {
                leg[0] = raw_u;
                leg[1] = raw_ur;
            }
        }
    } else {
        let p_sum = p_vis[0] + p_vis[1];
        if p_sum > 1e-8 {
            let inv = 1.0 / p_sum;
            let edge = &mut arena.edges[edge_idx];
            let raw_q = (v_acc[0] + v_acc[1]) * inv;
            edge.q_value = if duty_pen > 0.0 {
                (raw_q - duty_pen).max(0.0)
            } else {
                raw_q
            };
            edge.q_steps = (st_acc[0] + st_acc[1]) * inv;
            edge.q_completed = (comp_acc[0] + comp_acc[1]) * inv;
            edge.q_max_qual = (mq_acc[0] + mq_acc[1]) * inv;
            if !is_conditioned_v5 && let Some(leg) = arena.legacy_edge_undisc.get_mut(edge_idx) {
                let raw_u = (u_acc[0] + u_acc[1]) * inv;
                let raw_ur = (ur_acc[0] + ur_acc[1]) * inv;
                if duty_pen > 0.0 {
                    leg[0] = (raw_u - duty_pen).max(0.0);
                    leg[1] = (raw_ur - duty_pen).max(0.0);
                } else {
                    leg[0] = raw_u;
                    leg[1] = raw_ur;
                }
            }
        }
    }
}

/// 决策节点全量扫描回传（用于 `HybridBellman`、旧版 `EXPV v1..v4` 以及 O(1) 增量累加器周期防漂移校准）
#[inline]
fn recompute_node_from_edges(
    arena: &mut RlPuctArena,
    node_idx: usize,
    is_conditioned_v5: bool,
    lambda_eff: f32,
    legacy_disc_w: f32,
    backup_mode: DecisionBackupMode,
) {
    let (e_start, e_len, nn_v, nn_st, nn_c, nn_mq) = {
        let n = &arena.nodes[node_idx];
        (
            n.edge_start as usize,
            usize::from(n.edge_len),
            n.nn_value,
            n.nn_steps_or_zero(),
            n.nn_completed,
            n.nn_max_qual,
        )
    };
    let nn_u = if is_conditioned_v5 {
        nn_v
    } else {
        arena
            .legacy_node_undisc
            .get(node_idx)
            .map_or(nn_v, |u| u[2])
    };

    let mut w_sum = 1.0f32;
    let mut edge_visits_sum = 0u32;
    let mut v_sum = nn_v;
    let mut u_sum = nn_u;
    let mut ur_sum = nn_u;
    let mut st_sum = nn_st;
    let mut comp_sum = nn_c;
    let mut mq_sum = nn_mq;

    let mut visited_edges = 0u32;
    let mut max_edge_visits = 0u32;
    for ei in 0..e_len {
        let abs_ei = e_start + ei;
        let e = &arena.edges[abs_ei];
        let ev = e.visits();
        if ev > 0 {
            visited_edges += 1;
            edge_visits_sum = edge_visits_sum.saturating_add(ev);
            if ev > max_edge_visits {
                max_edge_visits = ev;
            }
            let w = ev as f32;
            w_sum += w;
            v_sum += w * e.q_value;
            st_sum += w * e.q_steps;
            comp_sum += w * e.q_completed;
            mq_sum += w * e.q_max_qual;
            if !is_conditioned_v5 {
                let leg = arena
                    .legacy_edge_undisc
                    .get(abs_ei)
                    .copied()
                    .unwrap_or([e.q_value, e.q_value]);
                u_sum += w * leg[0];
                ur_sum += w * leg[1];
            }
        }
    }

    let inv_w = 1.0 / w_sum;
    let mut q_v = v_sum * inv_w;
    let mut q_u = u_sum * inv_w;
    let mut q_ur = ur_sum * inv_w;
    let mut q_st = st_sum * inv_w;
    let mut q_c = comp_sum * inv_w;
    let mut q_mq = mq_sum * inv_w;

    if let DecisionBackupMode::HybridBellman(beta_raw) = backup_mode
        && visited_edges >= 1
    {
        let beta = if beta_raw.is_finite() {
            beta_raw.clamp(0.0, 1.0)
        } else {
            0.0
        };
        if beta > 1e-6 {
            let min_v = if max_edge_visits >= 2 { 2 } else { 1 };
            let mut best_ei: Option<usize> = None;
            let mut best_obj = f32::NEG_INFINITY;
            for ei in 0..e_len {
                let abs_ei = e_start + ei;
                if arena.edges[abs_ei].visits() >= min_v {
                    let obj = edge_objective_score_at(
                        arena,
                        abs_ei,
                        is_conditioned_v5,
                        lambda_eff,
                        legacy_disc_w,
                    );
                    if obj > best_obj {
                        best_obj = obj;
                        best_ei = Some(abs_ei);
                    }
                }
            }
            if let Some(bei) = best_ei {
                let be = &arena.edges[bei];
                let one_m = 1.0 - beta;
                q_v = one_m * q_v + beta * be.q_value;
                q_st = one_m * q_st + beta * be.q_steps;
                q_c = one_m * q_c + beta * be.q_completed;
                q_mq = one_m * q_mq + beta * be.q_max_qual;
                if !is_conditioned_v5 {
                    let leg = arena
                        .legacy_edge_undisc
                        .get(bei)
                        .copied()
                        .unwrap_or([be.q_value, be.q_value]);
                    q_u = one_m * q_u + beta * leg[0];
                    q_ur = one_m * q_ur + beta * leg[1];
                }
            }
        }
    }

    let node = &mut arena.nodes[node_idx];
    node.v_sum = v_sum;
    node.st_sum = st_sum;
    node.c_sum = comp_sum;
    node.mq_sum = mq_sum;
    node.edge_visits_sum = edge_visits_sum;
    node.q_value = q_v;
    node.q_steps = q_st;
    node.q_completed = q_c;
    node.q_max_qual = q_mq;
    if !is_conditioned_v5 && let Some(leg) = arena.legacy_node_undisc.get_mut(node_idx) {
        leg[0] = q_u;
        leg[1] = q_ur;
    }
}

/// 单步回传更新：先按机会分支重算动作边，再在 `EXPV v5 + SampleMean` 热路径执行 O(1) 增量节点回传
/// （每 512 访做一次精确重校准以彻底消除浮点漂移）。
#[inline]
#[allow(clippy::too_many_arguments)]
fn backup_single_step(
    arena: &mut RlPuctArena,
    node_idx: usize,
    edge_idx: usize,
    branch_idx: usize,
    step_inc: f32,
    gamma: f32,
    is_conditioned_v5: bool,
    lambda_eff: f32,
    legacy_disc_w: f32,
    backup_mode: DecisionBackupMode,
) {
    let prev_edge = arena.edges[edge_idx];
    let old_v = prev_edge.visits() as f32;
    let old_qv = prev_edge.q_value;
    let old_qs = prev_edge.q_steps;
    let old_qc = prev_edge.q_completed;
    let old_qm = prev_edge.q_max_qual;

    arena.branches[branch_idx].visits = arena.branches[branch_idx].visits.saturating_add(1);
    arena.edges[edge_idx].inc_visits();
    recompute_edge_from_chance_branches(arena, edge_idx, step_inc, gamma, is_conditioned_v5);

    arena.nodes[node_idx].visits = arena.nodes[node_idx].visits.saturating_add(1);
    if is_conditioned_v5 && matches!(backup_mode, DecisionBackupMode::SampleMean) {
        let new_edge = arena.edges[edge_idx];
        let new_v = new_edge.visits() as f32;
        let nm = &mut arena.nodes[node_idx];
        nm.edge_visits_sum = nm.edge_visits_sum.saturating_add(1);
        if (nm.edge_visits_sum & 511) == 0 {
            recompute_node_from_edges(
                arena,
                node_idx,
                is_conditioned_v5,
                lambda_eff,
                legacy_disc_w,
                backup_mode,
            );
            return;
        }
        nm.v_sum += new_v * new_edge.q_value - old_v * old_qv;
        nm.st_sum += new_v * new_edge.q_steps - old_v * old_qs;
        nm.c_sum += new_v * new_edge.q_completed - old_v * old_qc;
        nm.mq_sum += new_v * new_edge.q_max_qual - old_v * old_qm;
        let inv_w = inv_one_plus(nm.edge_visits_sum);
        nm.q_value = nm.v_sum * inv_w;
        nm.q_steps = nm.st_sum * inv_w;
        nm.q_completed = nm.c_sum * inv_w;
        nm.q_max_qual = nm.mq_sum * inv_w;
    } else {
        recompute_node_from_edges(
            arena,
            node_idx,
            is_conditioned_v5,
            lambda_eff,
            legacy_disc_w,
            backup_mode,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn backup_dag_path(
    arena: &mut RlPuctArena,
    gamma: f32,
    is_conditioned_v5: bool,
    lambda_eff: f32,
    legacy_disc_w: f32,
    backup_mode: DecisionBackupMode,
) {
    for p_idx in (0..arena.path.len()).rev() {
        let (node_idx_u32, edge_idx_u32, branch_idx_u32, step_inc) = arena.path[p_idx];
        backup_single_step(
            arena,
            node_idx_u32 as usize,
            edge_idx_u32 as usize,
            branch_idx_u32 as usize,
            step_inc,
            gamma,
            is_conditioned_v5,
            lambda_eff,
            legacy_disc_w,
            backup_mode,
        );
    }
}

/// 沿选定动作边推进显式机会节点：赤字调度选分支 + 32k DAG 置换表查重 + 懒展开叶节点。
/// 返回 `Some(next_node_idx)` 表示继续向深层下行，`None` 表示已到达叶/终局/新链接 TT 节点应立即回传。
#[allow(clippy::too_many_arguments)]
fn step_through_chance_node(
    arena: &mut RlPuctArena,
    cur_idx: usize,
    cur_state: &ExpertState,
    best_edge_idx: usize,
    spec: &ExpertRecipeSpec,
    eval_ctx: &RlStaticEvalContext,
    neural: &MlpPolicyValueEvaluator,
    cfg: &ExpertSolverConfig,
    max_actions_per_node: usize,
    max_nodes: usize,
    jitter: f32,
    rng: &mut FastRng,
) -> Option<usize> {
    let max_b = arena.branches.capacity().max(RL_MAX_BRANCHES);
    if arena.branches.len() + 20 >= max_b {
        return None;
    }
    let (c_start, c_len) = ensure_chance_branches_expanded(arena, cur_state, spec, best_edge_idx);
    if c_len == 0 {
        return None;
    }
    let edge_visits = arena.edges[best_edge_idx].visits();
    let action = arena.edges[best_edge_idx].action();
    let step_inc = if action.advances_step() {
        1.0f32
    } else {
        0.0f32
    };
    let parent_u_std = decode_u_std_u8(arena.node_u_std.get(cur_idx).copied().unwrap_or(0));
    let local_bi = select_chance_branch_deficit(
        &arena.branches[c_start..c_start + c_len],
        edge_visits,
        &arena.node_u_std,
        parent_u_std,
        jitter,
        rng,
    );
    let abs_bi = c_start + local_bi;
    let br = arena.branches[abs_bi];

    arena.path.push((
        cur_idx as u32,
        best_edge_idx as u32,
        abs_bi as u32,
        step_inc,
    ));

    if br.child_node != NO_RL_CHILD {
        let child_idx = br.child_node as usize;
        if arena.nodes[child_idx].is_terminal {
            arena.nodes[child_idx].visits = arena.nodes[child_idx].visits.saturating_add(1);
            return None;
        }
        return Some(child_idx);
    }

    // 首次访问该机会分支：物化精确后继状态并查 32k DAG 置换表
    let Some(step_out) = ExpertSim::apply_step(cur_state, spec, action, br.succeeded, br.next_cond)
    else {
        arena.path.pop();
        return None;
    };
    let next_state = step_out.next_state;
    let h = hash_expert_state(&next_state);
    if let Some(existing_idx) = arena.tt_lookup(&next_state, h) {
        arena.branches[abs_bi].child_node = existing_idx as u32;
        return None;
    }

    let max_e = arena.edges.capacity().max(RL_MAX_EDGES);
    if arena.nodes.len() >= max_nodes || arena.edges.len() + max_actions_per_node >= max_e {
        // 达到有界内存上限时退回终局或浅层保护，不再分配新节点
        arena.path.pop();
        return None;
    }

    // 显式步数截断临近时在内部节点叠加 ProgressFinishOracle 安全掩码（零堆分配栈版本）；
    // 对 `reqQ > 0 && quality < reqQ` 硬门槛未达标节点跳过纯进展完工硬掩码。
    let explicit_rem = explicit_remaining_steps(&next_state, cfg.max_steps_limit);
    let child_idx = if !next_state.is_terminal(spec)
        && !is_unmet_hard_req_q(&next_state, spec)
        && explicit_rem.is_some_and(|r| r <= 6)
    {
        let horizon = remaining_steps_horizon(&next_state, cfg.max_steps_limit);
        let (mask, has_safe) = with_tls_finish_oracle(|o| {
            let (_, _, m, hs) = o.safe_action_mask_stack(&next_state, spec, horizon);
            (m, hs)
        });
        let mask_opt = has_safe.then_some(&mask);
        expand_rl_node(
            next_state,
            spec,
            eval_ctx,
            neural,
            max_actions_per_node,
            1.0,
            mask_opt,
            arena,
        )
        .0
    } else {
        expand_rl_node(
            next_state,
            spec,
            eval_ctx,
            neural,
            max_actions_per_node,
            1.0,
            None,
            arena,
        )
        .0
    };
    arena.branches[abs_bi].child_node = child_idx as u32;
    None
}

fn apply_root_prior_floor(arena: &mut RlPuctArena, root_idx: usize, root_prior_floor: f32) {
    let root_edge_start = arena.nodes[root_idx].edge_start as usize;
    let num_root_edges = usize::from(arena.nodes[root_idx].edge_len);
    if num_root_edges > 1 && root_prior_floor > 0.0 {
        let floor = root_prior_floor.clamp(0.0, 0.5);
        let unif = 1.0 / num_root_edges as f32;
        for edge in &mut arena.edges[root_edge_start..root_edge_start + num_root_edges] {
            edge.prior = (1.0 - floor) * edge.prior + floor * unif;
            edge.log_prob = edge.prior.max(1e-12).ln();
        }
    }
}

fn export_worker_result(
    arena: &RlPuctArena,
    root_idx: usize,
    sims: u64,
    is_conditioned_v5: bool,
    lambda_eff: f32,
    legacy_disc_w: f32,
) -> RlPuctWorkerResult {
    let root_edge_start = arena.nodes[root_idx].edge_start as usize;
    let num_root_edges = usize::from(arena.nodes[root_idx].edge_len);
    let edge_stats = (0..num_root_edges)
        .map(|off| {
            let abs_ei = root_edge_start + off;
            let e = arena.edges[abs_ei];
            let visits = e.visits();
            let v = f64::from(visits);
            let (q_undisc, q_undisc_raw) = if is_conditioned_v5 {
                (e.q_value, e.q_value)
            } else {
                arena
                    .legacy_edge_undisc
                    .get(abs_ei)
                    .map_or((e.q_value, e.q_value), |u| (u[0], u[1]))
            };
            (
                e.action(),
                RlRootActionStats {
                    visits: u64::from(visits),
                    prior: e.prior,
                    log_prob: e.log_prob,
                    value_sum: f64::from(e.q_value) * v,
                    undisc_sum: f64::from(q_undisc) * v,
                    undisc_raw_sum: f64::from(q_undisc_raw) * v,
                    steps_sum: f64::from(e.q_steps) * v,
                    terminal_steps_sum: 0.0,
                    terminal_samples: 0,
                    completed_sum: f64::from(e.q_completed) * v,
                    max_qual_sum: f64::from(e.q_max_qual) * v,
                },
            )
        })
        .collect();

    let root = &arena.nodes[root_idx];
    let rv = f64::from(root.visits);
    let root_nn_undisc = if is_conditioned_v5 {
        root.nn_value
    } else {
        arena
            .legacy_node_undisc
            .get(root_idx)
            .map_or(root.nn_value, |u| u[2])
    };
    let root_v_pi = if is_conditioned_v5 {
        root.nn_value - lambda_eff * root.nn_steps_or_zero()
    } else {
        (1.0 - legacy_disc_w) * root_nn_undisc + legacy_disc_w * root.nn_value
    };
    RlPuctWorkerResult {
        sims,
        root_visits: u64::from(root.visits),
        root_value_sum: f64::from(root.q_value) * rv,
        root_completed_sum: f64::from(root.q_completed) * rv,
        root_max_qual_sum: f64::from(root.q_max_qual) * rv,
        root_steps_sum: f64::from(root.q_steps) * rv,
        root_v_pi,
        edge_stats,
    }
}

/// 检查持久化 DAG 树是否可直接跨步命中 `root_state`，命中且体积超阈值时执行零泄漏子图压缩。
#[allow(clippy::too_many_arguments)]
fn prepare_persistent_root(
    tree: &mut PersistentRlTree,
    root_state: ExpertState,
    spec: &ExpertRecipeSpec,
    eval_ctx: &RlStaticEvalContext,
    neural: &MlpPolicyValueEvaluator,
    cfg: &ExpertSolverConfig,
    is_sh_det: bool,
    u_eff: f32,
    root_max_actions: usize,
    root_prior_temp: f32,
    root_prior_floor: f32,
    root_safe_mask: Option<&[bool; RL_NUM_ACTIONS]>,
) -> usize {
    prepare_persistent_root_with_cap(
        tree,
        root_state,
        spec,
        eval_ctx,
        neural,
        cfg,
        is_sh_det,
        u_eff,
        root_max_actions,
        root_prior_temp,
        root_prior_floor,
        root_safe_mask,
        RL_MAX_NODES_SINGLE,
        RL_MAX_EDGES,
        RL_MAX_BRANCHES,
        cfg.enable_tree_reuse,
    )
}

#[allow(clippy::too_many_arguments)]
fn prepare_persistent_root_with_cap(
    tree: &mut PersistentRlTree,
    root_state: ExpertState,
    spec: &ExpertRecipeSpec,
    eval_ctx: &RlStaticEvalContext,
    neural: &MlpPolicyValueEvaluator,
    cfg: &ExpertSolverConfig,
    is_sh_det: bool,
    u_eff: f32,
    root_max_actions: usize,
    root_prior_temp: f32,
    root_prior_floor: f32,
    root_safe_mask: Option<&[bool; RL_NUM_ACTIONS]>,
    max_nodes: usize,
    max_edges: usize,
    max_branches: usize,
    allow_reuse: bool,
) -> usize {
    let spec_fp = compute_spec_search_fingerprint(spec, neural.model().format_version(), is_sh_det);
    let same_craft = tree.initialized && tree.spec_fp == spec_fp && root_state.step > 1;
    if !same_craft {
        tree.time_bank_ms = 0.0;
    }

    let duty_pen = sanitize_duty_reserve_penalty(cfg.duty_action_reserve_penalty);
    let duty_pen_bits = duty_pen.to_bits();
    let compatible = allow_reuse
        && tree.initialized
        && root_state.step > 1
        && tree.spec_fp == spec_fp
        && tree.cached_seed == cfg.seed
        && (tree.cached_u_eff - u_eff).abs() <= 0.03
        && tree.cached_backup_mode == cfg.decision_backup_mode
        && tree.cached_max_steps_limit == cfg.max_steps_limit
        && tree.cached_duty_reserve_penalty_bits == duty_pen_bits;

    let compact_nodes = if max_nodes == RL_MAX_NODES_SINGLE {
        RL_COMPACT_TRIGGER_NODES
    } else {
        (max_nodes * 3) / 8
    };
    let compact_edges = if max_edges == RL_MAX_EDGES {
        RL_COMPACT_TRIGGER_EDGES
    } else {
        (max_edges * 5) / 12
    };
    let compact_branches = if max_branches == RL_MAX_BRANCHES {
        RL_COMPACT_TRIGGER_BRANCHES
    } else {
        (max_branches * 5) / 12
    };

    if compatible {
        let h = hash_expert_state(&root_state);
        if let Some(hit_idx) = tree.arena.tt_lookup(&root_state, h) {
            let e_start = tree.arena.nodes[hit_idx].edge_start as usize;
            let e_len = usize::from(tree.arena.nodes[hit_idx].edge_len);
            let has_safe_edge = root_safe_mask.is_none_or(|mask| {
                tree.arena.edges[e_start..e_start + e_len]
                    .iter()
                    .any(|e| mask[e.action().bit_index() as usize])
            });
            if e_len > 0 && has_safe_edge {
                if tree.arena.nodes.len() >= compact_nodes
                    || tree.arena.edges.len() >= compact_edges
                    || tree.arena.branches.len() >= compact_branches
                {
                    return tree.arena.compact_from_root(hit_idx);
                }
                return hit_idx;
            }
        }
    }

    tree.arena.reset(0, 48);
    tree.arena
        .ensure_fixed_capacity_ex(max_nodes, max_edges, max_branches);
    tree.arena.completion_eps = eval_ctx.completion_eps;
    tree.arena.duty_action_reserve_penalty = duty_pen;
    tree.spec_fp = spec_fp;
    tree.cached_u_eff = u_eff;
    tree.cached_backup_mode = cfg.decision_backup_mode;
    tree.cached_max_steps_limit = cfg.max_steps_limit;
    tree.cached_duty_reserve_penalty_bits = duty_pen_bits;
    tree.cached_seed = cfg.seed;
    tree.initialized = true;
    let (root_idx, _) = expand_rl_node(
        root_state,
        spec,
        eval_ctx,
        neural,
        root_max_actions,
        root_prior_temp,
        root_safe_mask,
        &mut tree.arena,
    );
    apply_root_prior_floor(&mut tree.arena, root_idx, root_prior_floor);
    root_idx
}

#[inline]
fn rl_terminal_eval(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    eval_ctx: &RlStaticEvalContext,
) -> RlLeafEval {
    if state.is_completed(spec) {
        let value = if eval_ctx.is_universal_v2 {
            unified_terminal_reward(state, spec, eval_ctx.quality_tiers, eval_ctx.weights)
        } else {
            rl_terminal_reward(state, spec)
        };
        let failed_hard_req_q = eval_ctx
            .hard_req_q
            .is_some_and(|req_q| state.quality < req_q);
        let max_qual = if state.quality >= eval_ctx.goal_q {
            1.0
        } else {
            0.0
        };
        let undisc_raw = if eval_ctx.is_conditioned_v5 {
            value
        } else {
            legacy_undiscounted_leaf_value_with_ctx(eval_ctx, value, 1.0, max_qual)
        };
        RlLeafEval {
            value,
            undisc_raw,
            completed: 1.0,
            max_qual,
            q_ratio: None,
            expected_steps: Some(if failed_hard_req_q {
                BROKEN_TERMINAL_PENALTY_STEPS
            } else {
                0.0
            }),
            u_std: 0.0,
        }
    } else {
        RlLeafEval {
            value: 0.0,
            undisc_raw: 0.0,
            completed: 0.0,
            max_qual: 0.0,
            q_ratio: None,
            expected_steps: Some(BROKEN_TERMINAL_PENALTY_STEPS),
            u_std: 0.0,
        }
    }
}

#[inline]
fn effective_rl_discount_gamma_for_model(cfg: &ExpertSolverConfig, _model_version: u32) -> f32 {
    if !cfg.rl_discount_gamma.is_finite() {
        return DEFAULT_RL_DISCOUNT_GAMMA_V2;
    }
    if (cfg.rl_discount_gamma - DEFAULT_RL_DISCOUNT_GAMMA).abs() < 1e-6 {
        return DEFAULT_RL_DISCOUNT_GAMMA_V2;
    }
    cfg.rl_discount_gamma.clamp(0.0, 1.0)
}

#[cfg(test)]
#[inline]
fn effective_rl_discount_gamma(cfg: &ExpertSolverConfig) -> f32 {
    effective_rl_discount_gamma_for_model(cfg, 1)
}

/// 单条转移边的 RL-PUCT Bellman 折扣系数：
/// - 0 工次技能（专心致志/快捷改革/设计变动）不推进工次，不额外折损；
/// - 直接进入终局的转移立即结算终局奖励 `r_t = R(s_{t+1})`，不额外折损；
/// - 其余推进工次的非终局转移按 `gamma` 折损。
#[inline]
fn rl_step_discount(action: ExpertAction, next_is_terminal: bool, gamma: f32) -> f32 {
    if next_is_terminal || !action.advances_step() {
        1.0
    } else {
        gamma
    }
}

#[cfg(test)]
fn run_rl_puct_worker(
    root_state: ExpertState,
    spec: &ExpertRecipeSpec,
    neural: &MlpPolicyValueEvaluator,
    cfg: &ExpertSolverConfig,
    deadline: Instant,
    seed: u64,
) -> RlPuctWorkerResult {
    let u = cfg.speed_preference.manual_u().unwrap_or(1.0);
    run_rl_puct_worker_with_speed(
        root_state,
        spec,
        neural,
        cfg,
        u,
        speed_pref_to_lambda(u),
        deadline,
        seed,
    )
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn run_rl_puct_worker_with_speed(
    root_state: ExpertState,
    spec: &ExpertRecipeSpec,
    neural: &MlpPolicyValueEvaluator,
    cfg: &ExpertSolverConfig,
    u_eff: f32,
    lambda_eff: f32,
    deadline: Instant,
    seed: u64,
) -> RlPuctWorkerResult {
    run_rl_puct_worker_with_speed_ex(
        root_state,
        spec,
        neural,
        cfg,
        u_eff,
        lambda_eff,
        None,
        deadline,
        seed,
        0.0,
        RL_MAX_NODES_SINGLE,
        None,
    )
}

#[derive(Debug, Clone, Copy)]
struct AtmBudgetSpec {
    start: Instant,
    base_ms: f64,
    max_ms: f64,
    bank_cap_ms: f64,
}

#[inline]
fn compute_atm_budget_spec(start: Instant, base_ms: f64, bank_ms: f64) -> AtmBudgetSpec {
    let hard_cap_ms = (base_ms * 2.25).max(45.0);
    let bank_cap_ms = (base_ms * 3.0).max(60.0);
    let max_ms = (base_ms + bank_ms.max(0.0)).min(hard_cap_ms);
    AtmBudgetSpec {
        start,
        base_ms,
        max_ms,
        bank_cap_ms,
    }
}

/// 零负债动态单步时间预算早停/延展判定（Baier & Winands EARLY-C + CLOSE-N）：
/// - 全部早停规则均要求 `best_q_idx == idx1`（或 `q1 >= best_q_val - 1e-4`），防止第 3 候选高 Q 翻盘线被提前截停；
/// - 强迫步（`p1 >= 0.85, share >= 0.80, >= 2.0ms`）
/// - 压倒优势步（`sims_done >= 160, sum_n >= 320, n1 >= 3*n2, share >= 0.72, q_gap >= 0.008, >= 2.5ms`）
/// - 必胜步（`u1 >= 0.988, >= 3.0ms`）
///
/// 超过 `base_ms` 后仅在 Top-2 胶着分叉时继续延展至 `max_ms <= min(hard_cap_ms, base + bank)`。
#[allow(clippy::too_many_arguments)]
fn should_atm_stop_root(
    arena: &RlPuctArena,
    root_idx: usize,
    root_safe_mask: Option<&[bool; RL_NUM_ACTIONS]>,
    is_conditioned_v5: bool,
    lambda_eff: f32,
    legacy_disc_w: f32,
    atm: AtmBudgetSpec,
    sims_done: u64,
) -> bool {
    let elapsed_ms = atm.start.elapsed().as_secs_f64() * 1000.0;
    if elapsed_ms >= atm.max_ms {
        return true;
    }
    if sims_done < 48 {
        return false;
    }

    let edge_start = arena.nodes[root_idx].edge_start as usize;
    let edge_len = usize::from(arena.nodes[root_idx].edge_len);
    if edge_len <= 1 {
        return elapsed_ms >= 1.0;
    }

    let mut sum_n = 0u32;
    let mut n1 = 0u32;
    let mut n2 = 0u32;
    let mut idx1 = 0usize;
    let mut q1 = f32::NEG_INFINITY;
    let mut q2 = f32::NEG_INFINITY;
    let mut u1 = 0.0f32;
    let mut u2 = 0.0f32;
    let mut p1 = 0.0f32;
    let mut has_best_q = false;
    let mut best_q_idx = 0usize;
    let mut best_q_val = f32::NEG_INFINITY;

    for offset in 0..edge_len {
        let abs_ei = edge_start + offset;
        let e = arena.edges[abs_ei];
        if let Some(mask) = root_safe_mask
            && !mask[e.action().bit_index() as usize]
        {
            continue;
        }
        let ev = e.visits();
        sum_n = sum_n.saturating_add(ev);
        let obj = if ev > 0 {
            edge_objective_score_at(arena, abs_ei, is_conditioned_v5, lambda_eff, legacy_disc_w)
        } else {
            f32::NEG_INFINITY
        };
        if ev >= 8 && obj > best_q_val {
            has_best_q = true;
            best_q_val = obj;
            best_q_idx = offset;
        }
        if ev > n1 {
            n2 = n1;
            q2 = q1;
            u2 = u1;
            n1 = ev;
            idx1 = offset;
            q1 = obj;
            u1 = e.q_value;
            p1 = e.prior;
        } else if ev > n2 {
            n2 = ev;
            q2 = obj;
            u2 = e.q_value;
        }
    }

    if sum_n == 0 || n1 == 0 {
        return false;
    }
    let share1 = n1 as f32 / sum_n as f32;
    let q_gap = if n2 > 0 { q1 - q2 } else { 1.0 };
    let u_gap = if n2 > 0 { u1 - u2 } else { 1.0 };
    let top_q_agrees = !has_best_q || best_q_idx == idx1 || q1 >= best_q_val - 1e-4;

    if elapsed_ms < atm.base_ms {
        if !top_q_agrees {
            return false;
        }
        // 1) 强迫步（高先验 + 高访问占比）
        if elapsed_ms >= 2.0 && sum_n >= 80 && p1 >= 0.85 && share1 >= 0.80 && q_gap >= 0.0 {
            return true;
        }
        // 2) 压倒优势步（本步新增 >= 160 访、总访 >= 320、q_gap >= 0.008 防低访噪声误截停）
        if elapsed_ms >= 2.5
            && sims_done >= 160
            && sum_n >= 320
            && n1 >= 3 * n2.max(1)
            && share1 >= 0.72
            && q_gap >= 0.008
            && u_gap >= -0.002
        {
            return true;
        }
        // 3) 必胜终局步
        if elapsed_ms >= 3.0 && sum_n >= 120 && u1 >= 0.988 && n1 >= 2 * n2.max(1) && q_gap >= 0.0 {
            return true;
        }
        return false;
    }

    // 超过名义单步预算 base_ms：仅在胶着分叉步延展至 max_ms
    if atm.max_ms <= atm.base_ms + 0.5 {
        return true;
    }
    let contested = (n2 as f32 >= 0.30 * n1 as f32) || q_gap.abs() < 0.020 || !top_q_agrees;
    !contested
}

#[inline]
fn is_search_cancelled(cancel: Option<&AtomicBool>, internal_stop: Option<&AtomicBool>) -> bool {
    if let Some(ext) = cancel
        && ext.load(Ordering::Relaxed)
    {
        if let Some(stop) = internal_stop {
            stop.store(true, Ordering::Release);
        }
        return true;
    }
    internal_stop.is_some_and(|s| s.load(Ordering::Relaxed))
}

#[cfg_attr(not(test), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
fn run_rl_puct_worker_with_speed_ex(
    root_state: ExpertState,
    spec: &ExpertRecipeSpec,
    neural: &MlpPolicyValueEvaluator,
    cfg: &ExpertSolverConfig,
    u_eff: f32,
    lambda_eff: f32,
    root_safe_mask: Option<&[bool; RL_NUM_ACTIONS]>,
    deadline: Instant,
    seed: u64,
    jitter: f32,
    max_nodes: usize,
    atm_spec: Option<AtmBudgetSpec>,
) -> RlPuctWorkerResult {
    run_rl_puct_worker_with_speed_ex_cancel(
        root_state,
        spec,
        neural,
        cfg,
        u_eff,
        lambda_eff,
        root_safe_mask,
        deadline,
        seed,
        jitter,
        max_nodes,
        atm_spec,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_rl_puct_worker_with_speed_ex_cancel(
    root_state: ExpertState,
    spec: &ExpertRecipeSpec,
    neural: &MlpPolicyValueEvaluator,
    cfg: &ExpertSolverConfig,
    u_eff: f32,
    lambda_eff: f32,
    root_safe_mask: Option<&[bool; RL_NUM_ACTIONS]>,
    deadline: Instant,
    seed: u64,
    jitter: f32,
    max_nodes: usize,
    atm_spec: Option<AtmBudgetSpec>,
    cancel: Option<&AtomicBool>,
) -> RlPuctWorkerResult {
    RL_PUCT_ARENA.with(|cell| {
        if let Ok(mut arena) = cell.try_borrow_mut() {
            run_rl_puct_worker_with_arena_ex(
                &mut arena,
                None,
                root_state,
                spec,
                neural,
                cfg,
                u_eff,
                lambda_eff,
                root_safe_mask,
                deadline,
                seed,
                jitter,
                max_nodes,
                atm_spec,
                cancel,
            )
        } else {
            let mut local = RlPuctArena::new();
            run_rl_puct_worker_with_arena_ex(
                &mut local,
                None,
                root_state,
                spec,
                neural,
                cfg,
                u_eff,
                lambda_eff,
                root_safe_mask,
                deadline,
                seed,
                jitter,
                max_nodes,
                atm_spec,
                cancel,
            )
        }
    })
}

#[cfg_attr(not(test), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
fn run_rl_puct_worker_persistent_ex(
    tree: &mut PersistentRlTree,
    root_state: ExpertState,
    spec: &ExpertRecipeSpec,
    neural: &MlpPolicyValueEvaluator,
    cfg: &ExpertSolverConfig,
    u_eff: f32,
    lambda_eff: f32,
    root_safe_mask: Option<&[bool; RL_NUM_ACTIONS]>,
    deadline: Instant,
    seed: u64,
    atm_spec: Option<AtmBudgetSpec>,
) -> RlPuctWorkerResult {
    run_rl_puct_worker_persistent_ex_cancel(
        tree,
        root_state,
        spec,
        neural,
        cfg,
        u_eff,
        lambda_eff,
        root_safe_mask,
        deadline,
        seed,
        atm_spec,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_rl_puct_worker_persistent_ex_cancel(
    tree: &mut PersistentRlTree,
    root_state: ExpertState,
    spec: &ExpertRecipeSpec,
    neural: &MlpPolicyValueEvaluator,
    cfg: &ExpertSolverConfig,
    u_eff: f32,
    lambda_eff: f32,
    root_safe_mask: Option<&[bool; RL_NUM_ACTIONS]>,
    deadline: Instant,
    seed: u64,
    atm_spec: Option<AtmBudgetSpec>,
    cancel: Option<&AtomicBool>,
) -> RlPuctWorkerResult {
    let eval_ctx = RlStaticEvalContext::new(spec, neural, u_eff, cfg.max_steps_limit);
    let max_actions_per_node = eval_ctx.max_actions_per_node();
    let (root_prior_temp, root_prior_floor) = eval_ctx.root_prior_temp_and_floor();
    let root_idx = prepare_persistent_root(
        tree,
        root_state,
        spec,
        &eval_ctx,
        neural,
        cfg,
        false,
        u_eff,
        max_actions_per_node,
        root_prior_temp,
        root_prior_floor,
        root_safe_mask,
    );
    run_rl_puct_worker_with_arena_ctx(
        &mut tree.arena,
        Some(root_idx),
        root_state,
        spec,
        &eval_ctx,
        neural,
        cfg,
        u_eff,
        lambda_eff,
        root_safe_mask,
        deadline,
        seed,
        0.0,
        RL_MAX_NODES_SINGLE,
        atm_spec,
        cancel,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_rl_puct_worker_with_arena_ex(
    arena: &mut RlPuctArena,
    existing_root_idx: Option<usize>,
    root_state: ExpertState,
    spec: &ExpertRecipeSpec,
    neural: &MlpPolicyValueEvaluator,
    cfg: &ExpertSolverConfig,
    u_eff: f32,
    lambda_eff: f32,
    root_safe_mask: Option<&[bool; RL_NUM_ACTIONS]>,
    deadline: Instant,
    seed: u64,
    jitter: f32,
    max_nodes: usize,
    atm_spec: Option<AtmBudgetSpec>,
    cancel: Option<&AtomicBool>,
) -> RlPuctWorkerResult {
    let eval_ctx = RlStaticEvalContext::new(spec, neural, u_eff, cfg.max_steps_limit);
    run_rl_puct_worker_with_arena_ctx(
        arena,
        existing_root_idx,
        root_state,
        spec,
        &eval_ctx,
        neural,
        cfg,
        u_eff,
        lambda_eff,
        root_safe_mask,
        deadline,
        seed,
        jitter,
        max_nodes,
        atm_spec,
        cancel,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_rl_puct_worker_with_arena_ctx(
    arena: &mut RlPuctArena,
    existing_root_idx: Option<usize>,
    root_state: ExpertState,
    spec: &ExpertRecipeSpec,
    eval_ctx: &RlStaticEvalContext,
    neural: &MlpPolicyValueEvaluator,
    cfg: &ExpertSolverConfig,
    u_eff: f32,
    lambda_eff: f32,
    root_safe_mask: Option<&[bool; RL_NUM_ACTIONS]>,
    deadline: Instant,
    seed: u64,
    jitter: f32,
    max_nodes: usize,
    atm_spec: Option<AtmBudgetSpec>,
    cancel: Option<&AtomicBool>,
) -> RlPuctWorkerResult {
    const MAX_DEPTH: usize = 48;

    let max_actions_per_node = eval_ctx.max_actions_per_node();
    let model_version = neural.model().format_version();
    let is_universal_v2 = eval_ctx.is_universal_v2;
    let is_conditioned_v5 = eval_ctx.is_conditioned_v5;
    let gamma = effective_rl_discount_gamma_for_model(cfg, model_version);
    let (root_prior_temp, root_prior_floor) = eval_ctx.root_prior_temp_and_floor();
    let (fpu_reduction, eff_c_puct) = if is_universal_v2 {
        let c = if (cfg.c_puct - 1.25).abs() < 1e-6 {
            1.35
        } else {
            cfg.c_puct
        };
        (0.08f32, c)
    } else {
        (0.10f32, cfg.c_puct)
    };
    let legacy_disc_w = if is_universal_v2 {
        0.15 + 0.85 * u_eff
    } else if cfg.speed_preference.is_auto() {
        1.0
    } else {
        0.50 + 0.50 * u_eff
    };
    let backup_mode = cfg.decision_backup_mode;

    arena.completion_eps = eval_ctx.completion_eps;
    arena.duty_action_reserve_penalty =
        sanitize_duty_reserve_penalty(cfg.duty_action_reserve_penalty);
    let mut rng = FastRng::new(seed);
    let root_idx = if let Some(idx) = existing_root_idx {
        idx
    } else {
        arena.reset(0, MAX_DEPTH);
        arena.ensure_fixed_capacity(max_nodes);
        let (idx, _) = expand_rl_node(
            root_state,
            spec,
            eval_ctx,
            neural,
            max_actions_per_node,
            root_prior_temp,
            root_safe_mask,
            arena,
        );
        apply_root_prior_floor(arena, idx, root_prior_floor);
        idx
    };

    let mut sims = 0u64;

    loop {
        if is_search_cancelled(cancel, None) {
            break;
        }
        if sims >= 16 && sims.is_multiple_of(16) {
            if let Some(atm) = atm_spec {
                if sims.is_multiple_of(32)
                    && should_atm_stop_root(
                        arena,
                        root_idx,
                        root_safe_mask,
                        is_conditioned_v5,
                        lambda_eff,
                        legacy_disc_w,
                        atm,
                        sims,
                    )
                {
                    break;
                }
            } else if Instant::now() >= deadline {
                break;
            }
        }
        if arena.is_at_capacity(max_nodes, max_actions_per_node) {
            break;
        }

        arena.path.clear();
        let mut cur_idx = root_idx;
        loop {
            if arena.path.len() >= MAX_DEPTH {
                arena.nodes[cur_idx].visits = arena.nodes[cur_idx].visits.saturating_add(1);
                break;
            }
            if arena.nodes[cur_idx].is_terminal {
                arena.nodes[cur_idx].visits = arena.nodes[cur_idx].visits.saturating_add(1);
                break;
            }
            let cur_state = arena.node_states[cur_idx];
            let edge_start = arena.nodes[cur_idx].edge_start as usize;
            let edge_len = usize::from(arena.nodes[cur_idx].edge_len);
            if edge_len == 0 {
                arena.nodes[cur_idx].visits = arena.nodes[cur_idx].visits.saturating_add(1);
                break;
            }

            let parent_visits = arena.nodes[cur_idx].visits.max(1) as f32;
            let parent_q = node_objective_score_at(
                arena,
                cur_idx,
                is_conditioned_v5,
                lambda_eff,
                legacy_disc_w,
            );
            let fpu_q = if is_conditioned_v5 {
                parent_q - fpu_reduction
            } else {
                (parent_q - fpu_reduction).clamp(0.0, 1.0)
            };
            let c_sqrt_n = eff_c_puct * parent_visits.sqrt();
            let enforce_root_safe = cur_idx == root_idx && root_safe_mask.is_some();

            let mut best_edge_idx = edge_start;
            let mut best_score = f32::NEG_INFINITY;
            for offset in 0..edge_len {
                let abs_ei = edge_start + offset;
                let edge = arena.edges[abs_ei];
                if enforce_root_safe
                    && let Some(mask) = root_safe_mask
                    && !mask[edge.action().bit_index() as usize]
                {
                    continue;
                }
                let ev = edge.visits();
                let q = if ev == 0 {
                    fpu_q
                } else {
                    edge_objective_score_at(
                        arena,
                        abs_ei,
                        is_conditioned_v5,
                        lambda_eff,
                        legacy_disc_w,
                    )
                };
                let score = q + c_sqrt_n * edge.prior * inv_one_plus(ev);
                if score > best_score {
                    best_score = score;
                    best_edge_idx = abs_ei;
                }
            }

            match step_through_chance_node(
                arena,
                cur_idx,
                &cur_state,
                best_edge_idx,
                spec,
                eval_ctx,
                neural,
                cfg,
                max_actions_per_node,
                max_nodes,
                jitter,
                &mut rng,
            ) {
                Some(next_idx) => cur_idx = next_idx,
                None => break,
            }
        }

        backup_dag_path(
            arena,
            gamma,
            is_conditioned_v5,
            lambda_eff,
            legacy_disc_w,
            backup_mode,
        );
        sims += 1;
    }

    export_worker_result(
        arena,
        root_idx,
        sims,
        is_conditioned_v5,
        lambda_eff,
        legacy_disc_w,
    )
}

// ═══════════════════════════════════════════════════════════════════════════
// 持久化线程池 + Shared-DAG Soft Virtual Loss (`tree_vl`)
// ═══════════════════════════════════════════════════════════════════════════

struct TreeVlJob {
    shared_tree: Arc<Mutex<PersistentRlTree>>,
    root_idx: usize,
    step_root_visits_start: u64,
    spec: ExpertRecipeSpec,
    eval_ctx: Arc<RlStaticEvalContext>,
    neural: Arc<MlpPolicyValueEvaluator>,
    cfg: ExpertSolverConfig,
    u_eff: f32,
    lambda_eff: f32,
    root_safe_mask: Option<[bool; RL_NUM_ACTIONS]>,
    deadline: Instant,
    atm_spec: Option<AtmBudgetSpec>,
    stop_flag: Arc<AtomicBool>,
}

struct RlShDetJob {
    root_state: ExpertState,
    spec: ExpertRecipeSpec,
    neural: Arc<MlpPolicyValueEvaluator>,
    cfg: ExpertSolverConfig,
    sh_cfg: ShDetConfig,
    u_eff: f32,
    lambda_eff: f32,
    root_safe_mask: Option<[bool; RL_NUM_ACTIONS]>,
    deadline: Instant,
    stop_flag: Arc<AtomicBool>,
}

struct HeuristicMctsJob {
    root_state: ExpertState,
    spec: ExpertRecipeSpec,
    evaluator: Arc<dyn PolicyValueEvaluator>,
    cfg: ExpertSolverConfig,
    deadline: Instant,
    stop_flag: Arc<AtomicBool>,
}

#[derive(Clone)]
enum PoolJob {
    TreeVl(Arc<TreeVlJob>),
    RlShDet(Arc<RlShDetJob>),
    HeuristicMcts(Arc<HeuristicMctsJob>),
}

impl PoolJob {
    fn stop_flag(&self) -> &AtomicBool {
        match self {
            Self::TreeVl(j) => &j.stop_flag,
            Self::RlShDet(j) => &j.stop_flag,
            Self::HeuristicMcts(j) => &j.stop_flag,
        }
    }
}

enum WorkerJobResult {
    None,
    TreeVl(u64),
    RlShDet(RlPuctWorkerResult),
    HeuristicMcts((u64, Vec<(ExpertAction, RootActionStats)>)),
}

struct PoolState {
    job_id: u64,
    shutdown: bool,
    pending: usize,
    job: Option<PoolJob>,
    vl_sims: u64,
    sh_det_results: Vec<RlPuctWorkerResult>,
    mcts_results: Vec<(u64, Vec<(ExpertAction, RootActionStats)>)>,
}

struct PoolShared {
    state: Mutex<PoolState>,
    cv_job: Condvar,
    cv_done: Condvar,
}

fn wait_pool_workers_done<'a>(
    shared: &'a PoolShared,
    stop_flag: &AtomicBool,
    cancel: Option<&AtomicBool>,
) -> std::sync::MutexGuard<'a, PoolState> {
    let mut st = shared.state.lock().unwrap_or_else(|e| e.into_inner());
    while st.pending > 0 {
        if let Some(ext) = cancel {
            if ext.load(Ordering::Relaxed) {
                stop_flag.store(true, Ordering::Release);
            }
            let (next_st, _) = shared
                .cv_done
                .wait_timeout(st, Duration::from_millis(2))
                .unwrap_or_else(|e| e.into_inner());
            st = next_st;
        } else {
            st = shared.cv_done.wait(st).unwrap_or_else(|e| e.into_inner());
        }
    }
    st
}

/// 纯安全 RAII 守卫：无论 worker 正常返回还是发生 panic 展开，均保证置位 `stop_flag`、
/// 精确扣减 `st.pending` 并在清零时唤醒 `cv_done`，彻底杜绝主线程永久挂死。
struct WorkerJobGuard<'a> {
    shared: &'a PoolShared,
    stop_flag: &'a AtomicBool,
    result: WorkerJobResult,
    panicking_on_drop: bool,
}

impl Drop for WorkerJobGuard<'_> {
    fn drop(&mut self) {
        if self.panicking_on_drop {
            self.stop_flag.store(true, Ordering::Release);
        }
        let mut st = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        match std::mem::replace(&mut self.result, WorkerJobResult::None) {
            WorkerJobResult::None => {}
            WorkerJobResult::TreeVl(sims) => {
                st.vl_sims = st.vl_sims.saturating_add(sims);
            }
            WorkerJobResult::RlShDet(res) => {
                st.sh_det_results.push(res);
            }
            WorkerJobResult::HeuristicMcts(res) => {
                st.mcts_results.push(res);
            }
        }
        st.pending = st.pending.saturating_sub(1);
        if st.pending == 0 {
            self.shared.cv_done.notify_one();
        }
    }
}

/// 主线程 RAII 守卫：若主线程在等待期间 panic，立即通知所有 worker 退出避免析构等待。
struct MainStopGuard<'a> {
    stop_flag: &'a AtomicBool,
    active: bool,
}

impl Drop for MainStopGuard<'_> {
    fn drop(&mut self) {
        if self.active {
            self.stop_flag.store(true, Ordering::Release);
        }
    }
}

struct PersistentSearchPool {
    shared: Arc<PoolShared>,
    shared_vl_tree: Arc<Mutex<PersistentRlTree>>,
    vl_last_reset_epoch: u64,
    num_workers: usize,
    handles: Vec<thread::JoinHandle<()>>,
}

impl PersistentSearchPool {
    fn new(num_workers: usize) -> Self {
        let num_workers = num_workers.max(1);
        let shared = Arc::new(PoolShared {
            state: Mutex::new(PoolState {
                job_id: 0,
                shutdown: false,
                pending: 0,
                job: None,
                vl_sims: 0,
                sh_det_results: Vec::new(),
                mcts_results: Vec::new(),
            }),
            cv_job: Condvar::new(),
            cv_done: Condvar::new(),
        });
        let mut handles = Vec::with_capacity(num_workers);
        for widx in 0..num_workers {
            let sh = Arc::clone(&shared);
            let tid = widx + 1;
            let handle =
                thread::Builder::new()
                    .name(format!("icexiv-solver-{tid}"))
                    .spawn(move || {
                        let mut seen_job_id = 0u64;
                        loop {
                            let job = {
                                let mut st = sh.state.lock().unwrap_or_else(|e| e.into_inner());
                                while !st.shutdown && st.job_id == seen_job_id {
                                    st = sh.cv_job.wait(st).unwrap_or_else(|e| e.into_inner());
                                }
                                if st.shutdown {
                                    return;
                                }
                                seen_job_id = st.job_id;
                                match st.job.as_ref() {
                                    Some(j) => j.clone(),
                                    None => continue,
                                }
                            };

                            let mut guard = WorkerJobGuard {
                                shared: &sh,
                                stop_flag: job.stop_flag(),
                                result: WorkerJobResult::None,
                                panicking_on_drop: true,
                            };
                            match &job {
                                PoolJob::TreeVl(j) => {
                                    let seed = j.cfg.seed.wrapping_add(
                                        (tid as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
                                    );
                                    let sims = run_tree_vl_worker(
                                        &j.shared_tree,
                                        j.root_idx,
                                        j.step_root_visits_start,
                                        &j.spec,
                                        j.eval_ctx.as_ref(),
                                        j.neural.as_ref(),
                                        &j.cfg,
                                        j.u_eff,
                                        j.lambda_eff,
                                        j.root_safe_mask.as_ref(),
                                        j.deadline,
                                        seed,
                                        0.04,
                                        j.atm_spec,
                                        &j.stop_flag,
                                        None,
                                    );
                                    guard.result = WorkerJobResult::TreeVl(sims);
                                }
                                PoolJob::RlShDet(j) => {
                                    let seed = j.cfg.seed.wrapping_add(
                                        (tid as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
                                    );
                                    let res = run_rl_sh_det_worker_with_speed_ex_cancel(
                                        j.root_state,
                                        &j.spec,
                                        j.neural.as_ref(),
                                        &j.cfg,
                                        &j.sh_cfg,
                                        j.u_eff,
                                        j.lambda_eff,
                                        j.root_safe_mask.as_ref(),
                                        j.deadline,
                                        seed,
                                        0.05,
                                        RL_MAX_NODES_MULTI,
                                        None,
                                        Some(&j.stop_flag),
                                    );
                                    guard.result = WorkerJobResult::RlShDet(res);
                                }
                                PoolJob::HeuristicMcts(j) => {
                                    let seed = j.cfg.seed.wrapping_add(
                                        (tid as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
                                    );
                                    let res = run_mcts_worker_with_cancel(
                                        j.root_state,
                                        &j.spec,
                                        j.evaluator.as_ref(),
                                        &j.cfg,
                                        j.deadline,
                                        seed,
                                        None,
                                        None,
                                        Some(&j.stop_flag),
                                    );
                                    guard.result = WorkerJobResult::HeuristicMcts(res);
                                }
                            }
                            guard.panicking_on_drop = false;
                        }
                    })
                    .expect("spawn persistent solver worker");
            handles.push(handle);
        }
        Self {
            shared,
            shared_vl_tree: Arc::new(Mutex::new(PersistentRlTree::new())),
            vl_last_reset_epoch: 0,
            num_workers,
            handles,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_tree_vl(
        &mut self,
        root_state: ExpertState,
        spec: &ExpertRecipeSpec,
        neural: &Arc<MlpPolicyValueEvaluator>,
        cfg: &ExpertSolverConfig,
        u_eff: f32,
        lambda_eff: f32,
        root_safe_mask: Option<[bool; RL_NUM_ACTIONS]>,
        deadline: Instant,
        reset_epoch: u64,
        atm_spec: Option<AtmBudgetSpec>,
        cancel: Option<&AtomicBool>,
    ) -> RlPuctWorkerResult {
        let step_start = Instant::now();
        let eval_ctx = Arc::new(RlStaticEvalContext::new(
            spec,
            neural.as_ref(),
            u_eff,
            cfg.max_steps_limit,
        ));
        let max_actions_per_node = eval_ctx.max_actions_per_node();
        let (root_prior_temp, root_prior_floor) = eval_ctx.root_prior_temp_and_floor();
        let (root_idx, step_root_visits_start) = {
            let mut tree = self
                .shared_vl_tree
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if reset_epoch != self.vl_last_reset_epoch {
                tree.initialized = false;
                tree.time_bank_ms = 0.0;
                tree.arena.reset(0, 48);
                self.vl_last_reset_epoch = reset_epoch;
            }
            let ridx = prepare_persistent_root_with_cap(
                &mut tree,
                root_state,
                spec,
                eval_ctx.as_ref(),
                neural.as_ref(),
                cfg,
                false,
                u_eff,
                max_actions_per_node,
                root_prior_temp,
                root_prior_floor,
                root_safe_mask.as_ref(),
                RL_VL_MAX_NODES,
                RL_VL_MAX_EDGES,
                RL_VL_MAX_BRANCHES,
                cfg.enable_tree_reuse,
            );
            let start_v = u64::from(tree.arena.nodes[ridx].visits);
            (ridx, start_v)
        };

        let stop_flag = Arc::new(AtomicBool::new(false));
        let job = Arc::new(TreeVlJob {
            shared_tree: Arc::clone(&self.shared_vl_tree),
            root_idx,
            step_root_visits_start,
            spec: spec.clone(),
            eval_ctx: Arc::clone(&eval_ctx),
            neural: Arc::clone(neural),
            cfg: cfg.clone(),
            u_eff,
            lambda_eff,
            root_safe_mask,
            deadline,
            atm_spec,
            stop_flag: Arc::clone(&stop_flag),
        });
        {
            let mut st = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            st.job = Some(PoolJob::TreeVl(job));
            st.pending = self.num_workers;
            st.vl_sims = 0;
            st.job_id = st.job_id.wrapping_add(1);
            self.shared.cv_job.notify_all();
        }

        let mut main_guard = MainStopGuard {
            stop_flag: &stop_flag,
            active: true,
        };
        let main_sims = run_tree_vl_worker(
            &self.shared_vl_tree,
            root_idx,
            step_root_visits_start,
            spec,
            eval_ctx.as_ref(),
            neural.as_ref(),
            cfg,
            u_eff,
            lambda_eff,
            root_safe_mask.as_ref(),
            deadline,
            cfg.seed,
            0.0,
            atm_spec,
            &stop_flag,
            cancel,
        );

        let worker_sims = {
            let mut st = wait_pool_workers_done(&self.shared, &stop_flag, cancel);
            st.job = None;
            st.vl_sims
        };
        main_guard.active = false;

        let total_sims = main_sims + worker_sims;
        let is_conditioned_v5 = eval_ctx.is_conditioned_v5;
        let is_universal_v2 = eval_ctx.is_universal_v2;
        let legacy_disc_w = if is_universal_v2 {
            0.15 + 0.85 * u_eff
        } else if cfg.speed_preference.is_auto() {
            1.0
        } else {
            0.50 + 0.50 * u_eff
        };
        let mut tree = self
            .shared_vl_tree
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(a) = atm_spec {
            let spent_ms = step_start.elapsed().as_secs_f64() * 1000.0;
            tree.time_bank_ms =
                (tree.time_bank_ms + (a.base_ms - spent_ms)).clamp(0.0, a.bank_cap_ms);
        }
        export_worker_result(
            &tree.arena,
            root_idx,
            total_sims,
            is_conditioned_v5,
            lambda_eff,
            legacy_disc_w,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_rl_sh_det<F>(
        &mut self,
        root_state: ExpertState,
        spec: &ExpertRecipeSpec,
        neural: &Arc<MlpPolicyValueEvaluator>,
        cfg: &ExpertSolverConfig,
        sh_cfg: &ShDetConfig,
        u_eff: f32,
        lambda_eff: f32,
        root_safe_mask: Option<[bool; RL_NUM_ACTIONS]>,
        deadline: Instant,
        cancel: Option<&AtomicBool>,
        run_primary: F,
    ) -> Vec<RlPuctWorkerResult>
    where
        F: FnOnce(&AtomicBool) -> RlPuctWorkerResult,
    {
        let stop_flag = Arc::new(AtomicBool::new(false));
        let job = Arc::new(RlShDetJob {
            root_state,
            spec: spec.clone(),
            neural: Arc::clone(neural),
            cfg: cfg.clone(),
            sh_cfg: *sh_cfg,
            u_eff,
            lambda_eff,
            root_safe_mask,
            deadline,
            stop_flag: Arc::clone(&stop_flag),
        });
        {
            let mut st = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            st.sh_det_results.clear();
            st.job = Some(PoolJob::RlShDet(job));
            st.pending = self.num_workers;
            st.job_id = st.job_id.wrapping_add(1);
            self.shared.cv_job.notify_all();
        }

        let mut main_guard = MainStopGuard {
            stop_flag: &stop_flag,
            active: true,
        };
        let primary_res = run_primary(&stop_flag);
        let mut all_res = {
            let mut st = wait_pool_workers_done(&self.shared, &stop_flag, cancel);
            st.job = None;
            let mut out = Vec::with_capacity(self.num_workers + 1);
            out.push(primary_res);
            out.append(&mut st.sh_det_results);
            out
        };
        main_guard.active = false;
        all_res.shrink_to_fit();
        all_res
    }

    fn run_heuristic_mcts(
        &mut self,
        root_state: ExpertState,
        spec: &ExpertRecipeSpec,
        evaluator: &Arc<dyn PolicyValueEvaluator>,
        cfg: &ExpertSolverConfig,
        deadline: Instant,
        cancel: Option<&AtomicBool>,
    ) -> Vec<(u64, Vec<(ExpertAction, RootActionStats)>)> {
        let stop_flag = Arc::new(AtomicBool::new(false));
        let job = Arc::new(HeuristicMctsJob {
            root_state,
            spec: spec.clone(),
            evaluator: Arc::clone(evaluator),
            cfg: cfg.clone(),
            deadline,
            stop_flag: Arc::clone(&stop_flag),
        });
        {
            let mut st = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            st.mcts_results.clear();
            st.job = Some(PoolJob::HeuristicMcts(job));
            st.pending = self.num_workers;
            st.job_id = st.job_id.wrapping_add(1);
            self.shared.cv_job.notify_all();
        }

        let mut main_guard = MainStopGuard {
            stop_flag: &stop_flag,
            active: true,
        };
        let primary_res = run_mcts_worker_with_cancel(
            root_state,
            spec,
            evaluator.as_ref(),
            cfg,
            deadline,
            cfg.seed,
            None,
            cancel,
            Some(&stop_flag),
        );
        let all_res = {
            let mut st = wait_pool_workers_done(&self.shared, &stop_flag, cancel);
            st.job = None;
            let mut out = Vec::with_capacity(self.num_workers + 1);
            out.push(primary_res);
            out.append(&mut st.mcts_results);
            out
        };
        main_guard.active = false;
        all_res
    }
}

impl Drop for PersistentSearchPool {
    fn drop(&mut self) {
        {
            let mut st = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            st.shutdown = true;
            if let Some(ref j) = st.job {
                j.stop_flag().store(true, Ordering::Release);
            }
            st.job = None;
            self.shared.cv_job.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

/// 机会分支 `vloss` 感知赤字调度（含 `N=1` 无偏成败抽样 + `N=2` 成败全覆盖 + `ICXV` HL-Gauss `u_std` 内曼最优分配）
#[inline]
fn select_chance_branch_deficit_vl(
    branches: &[RlChanceBranch],
    edge_eff_visits: u32,
    node_u_std: &[u8],
    parent_u_std: f32,
    jitter: f32,
    rng: &mut FastRng,
) -> usize {
    let has_neyman = chance_branches_have_neyman_std(branches, node_u_std);
    let fallback_std = if parent_u_std.is_finite() && parent_u_std > 1e-6 {
        parent_u_std
    } else {
        NEYMAN_STD_NEUTRAL
    }
    .clamp(NEYMAN_STD_MIN, NEYMAN_STD_MAX);

    let mut p_ok = 0.0f32;
    let mut p_fail = 0.0f32;
    let mut w_ok = 0.0f32;
    let mut w_fail = 0.0f32;
    let mut n_ok = 0u32;
    let mut n_fail = 0u32;
    for b in branches {
        let bv = b.visits.saturating_add(u32::from(b.vloss));
        let w = if has_neyman {
            neyman_branch_weight(b, node_u_std, fallback_std)
        } else {
            b.prob
        };
        if b.succeeded {
            p_ok += b.prob;
            w_ok += w;
            n_ok = n_ok.saturating_add(bv);
        } else {
            p_fail += b.prob;
            w_fail += w;
            n_fail = n_fail.saturating_add(bv);
        }
    }

    let filter_outcome = if p_ok > 1e-6 && p_fail > 1e-6 {
        let pick_ok = if n_ok == 0 && n_fail == 0 {
            rng.next_f32() < p_ok / (p_ok + p_fail)
        } else if n_ok == 0 {
            true
        } else if n_fail == 0 {
            false
        } else {
            let n_next = edge_eff_visits as f32 + 1.0;
            let (t_ok, t_fail) = if has_neyman {
                let inv = 1.0 / (w_ok + w_fail).max(1e-8);
                (w_ok * inv, w_fail * inv)
            } else {
                (p_ok, p_fail)
            };
            let d_ok = t_ok * n_next - n_ok as f32;
            let d_fail = t_fail * n_next - n_fail as f32;
            d_ok >= d_fail
        };
        Some(pick_ok)
    } else {
        None
    };

    let (group_p, group_w, group_n) = match filter_outcome {
        Some(true) => (p_ok.max(1e-6), w_ok.max(1e-8), n_ok),
        Some(false) => (p_fail.max(1e-6), w_fail.max(1e-8), n_fail),
        None => (1.0f32, (w_ok + w_fail).max(1e-8), edge_eff_visits),
    };

    if group_n == 0 {
        let target = rng.next_f32() * group_p;
        let mut acc = 0.0f32;
        let mut last_match = 0usize;
        for (i, b) in branches.iter().enumerate() {
            if let Some(want_ok) = filter_outcome
                && b.succeeded != want_ok
            {
                continue;
            }
            last_match = i;
            acc += b.prob;
            if acc >= target {
                return i;
            }
        }
        return last_match;
    }

    let n_next = group_n as f32 + 1.0;
    let inv_group_norm = if has_neyman {
        1.0 / group_w
    } else {
        1.0 / group_p
    };
    let mut best_i = 0usize;
    let mut best_score = f32::NEG_INFINITY;
    let mut best_w = 0.0f32;
    let mut found = false;
    for (i, b) in branches.iter().enumerate() {
        if let Some(want_ok) = filter_outcome
            && b.succeeded != want_ok
        {
            continue;
        }
        let bv = b.visits.saturating_add(u32::from(b.vloss)) as f32;
        let w = if has_neyman {
            neyman_branch_weight(b, node_u_std, fallback_std)
        } else {
            b.prob
        };
        let mut score = (w * inv_group_norm) * n_next - bv;
        if jitter > 0.0 {
            score += (rng.next_f32() - 0.5) * jitter;
        }
        if !found || score > best_score + 1e-7 || ((score - best_score).abs() <= 1e-7 && w > best_w)
        {
            best_score = score;
            best_w = w;
            best_i = i;
            found = true;
        }
    }
    best_i
}

const MAX_PRECOMPUTED_LEAF_ACTIONS: usize = 16;

struct PrecomputedLeaf {
    state: ExpertState,
    eval: RlLeafEval,
    actions: [ExpertAction; MAX_PRECOMPUTED_LEAF_ACTIONS],
    priors: [f32; MAX_PRECOMPUTED_LEAF_ACTIONS],
    log_probs: [f32; MAX_PRECOMPUTED_LEAF_ACTIONS],
    edge_len: usize,
}

/// Phase 2：完全在锁外并行执行的 SIMD 神经网络叶节点推理与 Top-K（EXPV=12 / ICXV=16）先验排序
fn evaluate_leaf_lockfree(
    state: ExpertState,
    spec: &ExpertRecipeSpec,
    eval_ctx: &RlStaticEvalContext,
    neural: &MlpPolicyValueEvaluator,
    cfg: &ExpertSolverConfig,
) -> PrecomputedLeaf {
    let max_actions_per_node = eval_ctx
        .max_actions_per_node()
        .min(MAX_PRECOMPUTED_LEAF_ACTIONS);
    let explicit_rem = explicit_remaining_steps(&state, cfg.max_steps_limit);
    let safe_stack = if !is_unmet_hard_req_q(&state, spec) && explicit_rem.is_some_and(|r| r <= 6) {
        let horizon = remaining_steps_horizon(&state, cfg.max_steps_limit);
        Some(with_tls_finish_oracle(|o| {
            let (_, _, m, hs) = o.safe_action_mask_stack(&state, spec, horizon);
            (m, hs)
        }))
    } else {
        None
    };
    let oracle_mask = safe_stack.as_ref().filter(|(_, hs)| *hs).map(|(m, _)| m);
    let (candidates, cand_len, mask) =
        legal_safe_actions_stack(&state, spec, oracle_mask, eval_ctx.model_num_actions);
    if cand_len == 0 {
        return PrecomputedLeaf {
            state,
            eval: RlLeafEval {
                value: 0.0,
                undisc_raw: 0.0,
                completed: 0.0,
                max_qual: 0.0,
                q_ratio: None,
                expected_steps: Some(0.0),
                u_std: 0.0,
            },
            actions: [ExpertAction::MuscleMemory; MAX_PRECOMPUTED_LEAF_ACTIONS],
            priors: [0.0; MAX_PRECOMPUTED_LEAF_ACTIONS],
            log_probs: [f32::NEG_INFINITY; MAX_PRECOMPUTED_LEAF_ACTIONS],
            edge_len: 0,
        };
    }
    let (probs, log_probs, eval) = eval_ctx.eval_leaf(&state, &mask, 1.0, neural);

    let mut out_actions = [ExpertAction::MuscleMemory; MAX_PRECOMPUTED_LEAF_ACTIONS];
    let mut out_priors = [0.0f32; MAX_PRECOMPUTED_LEAF_ACTIONS];
    let mut out_lps = [f32::NEG_INFINITY; MAX_PRECOMPUTED_LEAF_ACTIONS];
    let edge_len = if cand_len > max_actions_per_node {
        let mut ranked = [(ExpertAction::MuscleMemory, 0.0f32, f32::NEG_INFINITY); RL_NUM_ACTIONS];
        for i in 0..cand_len {
            let act = candidates[i];
            let ai = action_index(act);
            ranked[i] = (act, probs[ai], log_probs[ai]);
        }
        ranked[..cand_len].sort_by(|a, b| b.1.total_cmp(&a.1));
        let mut sum_p = 0.0f32;
        for &(_, p, _) in &ranked[..max_actions_per_node] {
            sum_p += p;
        }
        let (inv_sum, log_norm) = if sum_p > 1e-6 {
            (1.0 / sum_p, sum_p.ln())
        } else {
            (1.0, 0.0)
        };
        for (k, &(act, p, lp)) in ranked[..max_actions_per_node].iter().enumerate() {
            out_actions[k] = act;
            out_priors[k] = p * inv_sum;
            out_lps[k] = lp - log_norm;
        }
        max_actions_per_node
    } else {
        for (k, &act) in candidates[..cand_len].iter().enumerate() {
            let ai = action_index(act);
            out_actions[k] = act;
            out_priors[k] = probs[ai];
            out_lps[k] = log_probs[ai];
        }
        cand_len
    };
    PrecomputedLeaf {
        state,
        eval,
        actions: out_actions,
        priors: out_priors,
        log_probs: out_lps,
        edge_len,
    }
}

fn insert_precomputed_leaf(
    arena: &mut RlPuctArena,
    leaf: &PrecomputedLeaf,
    is_conditioned_v5: bool,
) -> usize {
    let h = hash_expert_state(&leaf.state);
    if let Some(existing) = arena.tt_lookup(&leaf.state, h) {
        return existing;
    }
    let edge_start = arena.edges.len() as u32;
    for k in 0..leaf.edge_len {
        arena.edges.push(RlActionEdge::new(
            leaf.actions[k],
            leaf.priors[k],
            leaf.log_probs[k],
        ));
        if !is_conditioned_v5 {
            arena.legacy_edge_undisc.push([0.0, 0.0]);
        }
    }
    let init_steps = leaf.eval.expected_steps.unwrap_or(0.0);
    let idx = arena.nodes.len();
    arena.nodes.push(RlDecisionNode {
        visits: 1,
        edge_start,
        q_value: leaf.eval.value,
        q_steps: init_steps,
        q_completed: leaf.eval.completed,
        q_max_qual: leaf.eval.max_qual,
        nn_value: leaf.eval.value,
        nn_completed: leaf.eval.completed,
        nn_max_qual: leaf.eval.max_qual,
        nn_expected_steps: leaf.eval.expected_steps.unwrap_or(f32::NAN),
        v_sum: leaf.eval.value,
        st_sum: init_steps,
        c_sum: leaf.eval.completed,
        mq_sum: leaf.eval.max_qual,
        edge_visits_sum: 0,
        edge_len: leaf.edge_len as u8,
        is_terminal: leaf.edge_len == 0,
        _pad: [0; 2],
    });
    arena.node_states.push(leaf.state);
    arena.node_u_std.push(encode_u_std_u8(leaf.eval.u_std));
    if !is_conditioned_v5 {
        arena.legacy_node_undisc.push([
            leaf.eval.undisc_raw,
            leaf.eval.undisc_raw,
            leaf.eval.undisc_raw,
        ]);
    }
    arena.tt_insert(h, idx);
    idx
}

#[allow(clippy::too_many_arguments)]
fn run_tree_vl_worker(
    shared_tree: &Arc<Mutex<PersistentRlTree>>,
    root_idx: usize,
    step_root_visits_start: u64,
    spec: &ExpertRecipeSpec,
    eval_ctx: &RlStaticEvalContext,
    neural: &MlpPolicyValueEvaluator,
    cfg: &ExpertSolverConfig,
    u_eff: f32,
    lambda_eff: f32,
    root_safe_mask: Option<&[bool; RL_NUM_ACTIONS]>,
    deadline: Instant,
    seed: u64,
    jitter: f32,
    atm_spec: Option<AtmBudgetSpec>,
    stop_flag: &AtomicBool,
    cancel: Option<&AtomicBool>,
) -> u64 {
    const MAX_DEPTH: usize = 48;

    let max_actions_per_node = eval_ctx.max_actions_per_node();
    let model_version = neural.model().format_version();
    let is_universal_v2 = eval_ctx.is_universal_v2;
    let is_conditioned_v5 = eval_ctx.is_conditioned_v5;
    let gamma = effective_rl_discount_gamma_for_model(cfg, model_version);
    let (fpu_reduction, eff_c_puct) = if is_universal_v2 {
        let c = if (cfg.c_puct - 1.25).abs() < 1e-6 {
            1.35
        } else {
            cfg.c_puct
        };
        (0.08f32, c)
    } else {
        (0.10f32, cfg.c_puct)
    };
    let legacy_disc_w = if is_universal_v2 {
        0.15 + 0.85 * u_eff
    } else if cfg.speed_preference.is_auto() {
        1.0
    } else {
        0.50 + 0.50 * u_eff
    };
    let backup_mode = cfg.decision_backup_mode;

    let mut rng = FastRng::new(seed);
    let mut local_path: Vec<(u32, u32, u32, f32)> = Vec::with_capacity(MAX_DEPTH + 2);
    let mut sims = 0u64;

    loop {
        if is_search_cancelled(cancel, Some(stop_flag)) {
            break;
        }
        if sims >= 8 && sims.is_multiple_of(8) && Instant::now() >= deadline {
            stop_flag.store(true, Ordering::Relaxed);
            break;
        }
        local_path.clear();

        // Phase 1: 短锁下行选择（Soft Virtual Loss + 机会分支 vloss 感知赤字调度）
        let pending_leaf: Option<(ExpertState, usize)> = {
            let mut tree = shared_tree.lock().unwrap_or_else(|e| e.into_inner());
            let arena = &mut tree.arena;
            if is_search_cancelled(cancel, Some(stop_flag)) {
                break;
            }
            if arena.is_at_capacity_ex(
                RL_VL_MAX_NODES,
                max_actions_per_node,
                RL_VL_MAX_EDGES,
                RL_VL_MAX_BRANCHES,
            ) {
                stop_flag.store(true, Ordering::Relaxed);
                break;
            }
            if let Some(atm) = atm_spec
                && sims >= 8
                && sims.is_multiple_of(8)
            {
                let step_sims_done =
                    u64::from(arena.nodes[root_idx].visits).saturating_sub(step_root_visits_start);
                if should_atm_stop_root(
                    arena,
                    root_idx,
                    root_safe_mask,
                    is_conditioned_v5,
                    lambda_eff,
                    legacy_disc_w,
                    atm,
                    step_sims_done,
                ) {
                    stop_flag.store(true, Ordering::Relaxed);
                    break;
                }
            }

            let mut cur_idx = root_idx;
            let mut leaf_to_eval: Option<(ExpertState, usize)> = None;
            loop {
                if local_path.len() >= MAX_DEPTH
                    || arena.nodes[cur_idx].is_terminal
                    || arena.nodes[cur_idx].edge_len == 0
                {
                    arena.nodes[cur_idx].visits = arena.nodes[cur_idx].visits.saturating_add(1);
                    break;
                }
                let cur_state = arena.node_states[cur_idx];
                let edge_start = arena.nodes[cur_idx].edge_start as usize;
                let edge_len = usize::from(arena.nodes[cur_idx].edge_len);
                let mut parent_eff_visits = arena.nodes[cur_idx].visits.max(1);
                for edge in &arena.edges[edge_start..edge_start + edge_len] {
                    parent_eff_visits = parent_eff_visits.saturating_add(u32::from(edge.vloss()));
                }
                let parent_q = node_objective_score_at(
                    arena,
                    cur_idx,
                    is_conditioned_v5,
                    lambda_eff,
                    legacy_disc_w,
                );
                let fpu_q = if is_conditioned_v5 {
                    parent_q - fpu_reduction
                } else {
                    (parent_q - fpu_reduction).clamp(0.0, 1.0)
                };
                // Soft Virtual Loss (vl_q = parent_q - 0.15) 将多线程自然分散到不同潜力分支
                let vl_q = parent_q - 0.15;
                let c_sqrt_n = eff_c_puct * (parent_eff_visits as f32).sqrt();
                let enforce_root_safe = cur_idx == root_idx && root_safe_mask.is_some();

                let mut best_edge_idx = edge_start;
                let mut best_score = f32::NEG_INFINITY;
                for offset in 0..edge_len {
                    let abs_ei = edge_start + offset;
                    let edge = arena.edges[abs_ei];
                    if enforce_root_safe
                        && let Some(mask) = root_safe_mask
                        && !mask[edge.action().bit_index() as usize]
                    {
                        continue;
                    }
                    let ev = edge.visits();
                    let vl = u32::from(edge.vloss());
                    let n_eff = ev.saturating_add(vl);
                    let q = if n_eff == 0 {
                        fpu_q
                    } else if vl == 0 {
                        edge_objective_score_at(
                            arena,
                            abs_ei,
                            is_conditioned_v5,
                            lambda_eff,
                            legacy_disc_w,
                        )
                    } else {
                        let base_q = if ev > 0 {
                            edge_objective_score_at(
                                arena,
                                abs_ei,
                                is_conditioned_v5,
                                lambda_eff,
                                legacy_disc_w,
                            )
                        } else {
                            fpu_q
                        };
                        (base_q * ev as f32 + vl_q * vl as f32) / n_eff as f32
                    };
                    let score = q + c_sqrt_n * edge.prior * inv_one_plus(n_eff);
                    if score > best_score {
                        best_score = score;
                        best_edge_idx = abs_ei;
                    }
                }

                if arena.branches.len() + 20 >= RL_VL_MAX_BRANCHES {
                    break;
                }
                let (c_start, c_len) =
                    ensure_chance_branches_expanded(arena, &cur_state, spec, best_edge_idx);
                if c_len == 0 {
                    break;
                }
                let be = arena.edges[best_edge_idx];
                let edge_eff_visits = be.visits().saturating_add(u32::from(be.vloss()));
                let action = be.action();
                let step_inc = if action.advances_step() {
                    1.0f32
                } else {
                    0.0f32
                };
                let parent_u_std =
                    decode_u_std_u8(arena.node_u_std.get(cur_idx).copied().unwrap_or(0));
                let local_bi = select_chance_branch_deficit_vl(
                    &arena.branches[c_start..c_start + c_len],
                    edge_eff_visits,
                    &arena.node_u_std,
                    parent_u_std,
                    jitter,
                    &mut rng,
                );
                let abs_bi = c_start + local_bi;
                let br = arena.branches[abs_bi];

                arena.edges[best_edge_idx].inc_vloss();
                arena.branches[abs_bi].vloss = arena.branches[abs_bi].vloss.saturating_add(1);
                local_path.push((
                    cur_idx as u32,
                    best_edge_idx as u32,
                    abs_bi as u32,
                    step_inc,
                ));

                if br.child_node != NO_RL_CHILD {
                    let child_idx = br.child_node as usize;
                    if arena.nodes[child_idx].is_terminal {
                        arena.nodes[child_idx].visits =
                            arena.nodes[child_idx].visits.saturating_add(1);
                        break;
                    }
                    cur_idx = child_idx;
                    continue;
                }

                // 首次访问该机会分支：物化状态并查 32k TT
                let Some(step_out) =
                    ExpertSim::apply_step(&cur_state, spec, action, br.succeeded, br.next_cond)
                else {
                    arena.edges[best_edge_idx].dec_vloss();
                    arena.branches[abs_bi].vloss = arena.branches[abs_bi].vloss.saturating_sub(1);
                    local_path.pop();
                    break;
                };
                let next_state = step_out.next_state;
                let h = hash_expert_state(&next_state);
                if let Some(existing_idx) = arena.tt_lookup(&next_state, h) {
                    arena.branches[abs_bi].child_node = existing_idx as u32;
                    break;
                }
                if next_state.is_terminal(spec) {
                    let (tidx, _) = create_terminal_rl_node(next_state, spec, eval_ctx, arena);
                    arena.branches[abs_bi].child_node = tidx as u32;
                    break;
                }
                // 释放锁并在多核上并行执行 SIMD NN 前向推理
                leaf_to_eval = Some((next_state, abs_bi));
                break;
            }

            if leaf_to_eval.is_none() {
                for &(n_u32, e_u32, b_u32, step_inc) in local_path.iter().rev() {
                    let n_idx = n_u32 as usize;
                    let e_idx = e_u32 as usize;
                    let b_idx = b_u32 as usize;
                    arena.edges[e_idx].dec_vloss();
                    arena.branches[b_idx].vloss = arena.branches[b_idx].vloss.saturating_sub(1);
                    backup_single_step(
                        arena,
                        n_idx,
                        e_idx,
                        b_idx,
                        step_inc,
                        gamma,
                        is_conditioned_v5,
                        lambda_eff,
                        legacy_disc_w,
                        backup_mode,
                    );
                }
                sims += 1;
            }
            leaf_to_eval
        };

        // Phase 2: 锁外多线程并行 SIMD 神经网络推理
        if let Some((leaf_state, abs_bi)) = pending_leaf {
            let leaf = evaluate_leaf_lockfree(leaf_state, spec, eval_ctx, neural, cfg);

            // Phase 3: 重获短锁写入叶节点、撤销虚拟损失并 O(1) 增量回传
            let mut tree = shared_tree.lock().unwrap_or_else(|e| e.into_inner());
            let arena = &mut tree.arena;
            let inserted = if !arena.is_at_capacity_ex(
                RL_VL_MAX_NODES,
                max_actions_per_node,
                RL_VL_MAX_EDGES,
                RL_VL_MAX_BRANCHES,
            ) {
                let child_idx = insert_precomputed_leaf(arena, &leaf, is_conditioned_v5);
                if arena.branches[abs_bi].child_node == NO_RL_CHILD {
                    arena.branches[abs_bi].child_node = child_idx as u32;
                }
                true
            } else {
                stop_flag.store(true, Ordering::Relaxed);
                false
            };

            let can_backup = inserted || arena.branches[abs_bi].child_node != NO_RL_CHILD;
            for &(n_u32, e_u32, b_u32, step_inc) in local_path.iter().rev() {
                let n_idx = n_u32 as usize;
                let e_idx = e_u32 as usize;
                let b_idx = b_u32 as usize;
                arena.edges[e_idx].dec_vloss();
                arena.branches[b_idx].vloss = arena.branches[b_idx].vloss.saturating_sub(1);
                if can_backup {
                    backup_single_step(
                        arena,
                        n_idx,
                        e_idx,
                        b_idx,
                        step_inc,
                        gamma,
                        is_conditioned_v5,
                        lambda_eff,
                        legacy_disc_w,
                        backup_mode,
                    );
                }
            }
            if can_backup {
                sims += 1;
            }
        }
    }
    sims
}

#[allow(clippy::too_many_arguments)]
fn run_rl_sh_det_worker_with_speed_ex_cancel(
    root_state: ExpertState,
    spec: &ExpertRecipeSpec,
    neural: &MlpPolicyValueEvaluator,
    cfg: &ExpertSolverConfig,
    sh_cfg: &ShDetConfig,
    u_eff: f32,
    lambda_eff: f32,
    root_safe_mask: Option<&[bool; RL_NUM_ACTIONS]>,
    deadline: Instant,
    seed: u64,
    jitter: f32,
    max_nodes: usize,
    cancel: Option<&AtomicBool>,
    internal_stop: Option<&AtomicBool>,
) -> RlPuctWorkerResult {
    RL_PUCT_ARENA.with(|cell| {
        if let Ok(mut arena) = cell.try_borrow_mut() {
            run_rl_sh_det_worker_with_arena(
                &mut arena,
                None,
                root_state,
                spec,
                neural,
                cfg,
                sh_cfg,
                u_eff,
                lambda_eff,
                root_safe_mask,
                deadline,
                seed,
                jitter,
                max_nodes,
                cancel,
                internal_stop,
            )
        } else {
            let mut local = RlPuctArena::new();
            run_rl_sh_det_worker_with_arena(
                &mut local,
                None,
                root_state,
                spec,
                neural,
                cfg,
                sh_cfg,
                u_eff,
                lambda_eff,
                root_safe_mask,
                deadline,
                seed,
                jitter,
                max_nodes,
                cancel,
                internal_stop,
            )
        }
    })
}

#[allow(clippy::too_many_arguments)]
fn run_rl_sh_det_worker_persistent_cancel(
    tree: &mut PersistentRlTree,
    root_state: ExpertState,
    spec: &ExpertRecipeSpec,
    neural: &MlpPolicyValueEvaluator,
    cfg: &ExpertSolverConfig,
    sh_cfg: &ShDetConfig,
    u_eff: f32,
    lambda_eff: f32,
    root_safe_mask: Option<&[bool; RL_NUM_ACTIONS]>,
    deadline: Instant,
    seed: u64,
    cancel: Option<&AtomicBool>,
    internal_stop: Option<&AtomicBool>,
) -> RlPuctWorkerResult {
    let eval_ctx = RlStaticEvalContext::new(spec, neural, u_eff, cfg.max_steps_limit);
    let (root_prior_temp, root_prior_floor) = eval_ctx.root_prior_temp_and_floor();
    let root_max_actions = sh_cfg.max_considered_actions.clamp(1, RL_NUM_ACTIONS);
    let root_idx = prepare_persistent_root(
        tree,
        root_state,
        spec,
        &eval_ctx,
        neural,
        cfg,
        true,
        u_eff,
        root_max_actions,
        root_prior_temp,
        root_prior_floor,
        root_safe_mask,
    );
    run_rl_sh_det_worker_with_arena_ctx(
        &mut tree.arena,
        Some(root_idx),
        root_state,
        spec,
        &eval_ctx,
        neural,
        cfg,
        sh_cfg,
        u_eff,
        lambda_eff,
        root_safe_mask,
        deadline,
        seed,
        0.0,
        RL_MAX_NODES_SINGLE,
        cancel,
        internal_stop,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_rl_sh_det_simulation_from_root_edge(
    arena: &mut RlPuctArena,
    root_idx: usize,
    forced_root_edge_abs: usize,
    spec: &ExpertRecipeSpec,
    eval_ctx: &RlStaticEvalContext,
    neural: &MlpPolicyValueEvaluator,
    cfg: &ExpertSolverConfig,
    sh_cfg: &ShDetConfig,
    eff_c_puct: f32,
    fpu_reduction: f32,
    lambda_eff: f32,
    legacy_disc_w: f32,
    gamma: f32,
    max_actions_per_node: usize,
    max_depth: usize,
    max_nodes: usize,
    jitter: f32,
    rng: &mut FastRng,
) {
    let is_conditioned_v5 = eval_ctx.is_conditioned_v5;
    arena.path.clear();
    let mut cur_idx = root_idx;
    let mut forced_edge = Some(forced_root_edge_abs);

    // 零堆分配栈上 Completed-Q 缓冲（仅 CompletedQVisitMatch 模式使用）
    let mut int_log_probs = [0.0f32; RL_NUM_ACTIONS];
    let mut int_priors = [0.0f32; RL_NUM_ACTIONS];
    let mut int_visits = [0u32; RL_NUM_ACTIONS];
    let mut int_q_vals = [0.0f32; RL_NUM_ACTIONS];
    let mut int_completed_q = [0.0f32; RL_NUM_ACTIONS];
    let mut int_sigma = [0.0f32; RL_NUM_ACTIONS];
    let mut int_pi = [0.0f32; RL_NUM_ACTIONS];

    loop {
        if arena.path.len() >= max_depth {
            arena.nodes[cur_idx].visits = arena.nodes[cur_idx].visits.saturating_add(1);
            break;
        }
        if arena.nodes[cur_idx].is_terminal {
            arena.nodes[cur_idx].visits = arena.nodes[cur_idx].visits.saturating_add(1);
            break;
        }
        let cur_state = arena.node_states[cur_idx];

        let best_edge_idx = if let Some(forced) = forced_edge.take() {
            forced
        } else {
            let edge_start = arena.nodes[cur_idx].edge_start as usize;
            let edge_len = usize::from(arena.nodes[cur_idx].edge_len);
            if edge_len == 0 {
                arena.nodes[cur_idx].visits = arena.nodes[cur_idx].visits.saturating_add(1);
                break;
            }
            match sh_cfg.interior_selection {
                GumbelInteriorSelection::CompletedQVisitMatch => {
                    let cur_node = &arena.nodes[cur_idx];
                    let nn_undisc = if is_conditioned_v5 {
                        cur_node.nn_value
                    } else {
                        arena
                            .legacy_node_undisc
                            .get(cur_idx)
                            .map_or(cur_node.nn_value, |u| u[2])
                    };
                    let v_pi = if is_conditioned_v5 {
                        cur_node.nn_value - lambda_eff * cur_node.nn_steps_or_zero()
                    } else {
                        (1.0 - legacy_disc_w) * nn_undisc + legacy_disc_w * cur_node.nn_value
                    };
                    let mut sum_visits = 0u32;
                    for ei in 0..edge_len {
                        let abs_ei = edge_start + ei;
                        let edge = arena.edges[abs_ei];
                        let ev = edge.visits();
                        int_log_probs[ei] = edge.log_prob;
                        int_priors[ei] = edge.prior;
                        int_visits[ei] = ev;
                        sum_visits = sum_visits.saturating_add(ev);
                        int_q_vals[ei] = if ev > 0 {
                            edge_objective_score_at(
                                arena,
                                abs_ei,
                                is_conditioned_v5,
                                lambda_eff,
                                legacy_disc_w,
                            )
                        } else {
                            0.0
                        };
                    }
                    compute_completed_q_and_policy(
                        &int_log_probs[..edge_len],
                        &int_priors[..edge_len],
                        &int_visits[..edge_len],
                        &int_q_vals[..edge_len],
                        v_pi,
                        sh_cfg.c_visit,
                        sh_cfg.c_scale,
                        sh_cfg.rescale_q,
                        &mut int_completed_q[..edge_len],
                        &mut int_sigma[..edge_len],
                        &mut int_pi[..edge_len],
                    );
                    let denom = 1.0 + sum_visits as f32;
                    let mut best_abs = edge_start;
                    let mut best_gap = f32::NEG_INFINITY;
                    for ei in 0..edge_len {
                        let gap = int_pi[ei] - (int_visits[ei] as f32) / denom;
                        if gap > best_gap {
                            best_gap = gap;
                            best_abs = edge_start + ei;
                        }
                    }
                    best_abs
                }
                GumbelInteriorSelection::DualPuct => {
                    let parent_visits = arena.nodes[cur_idx].visits.max(1) as f32;
                    let parent_q = node_objective_score_at(
                        arena,
                        cur_idx,
                        is_conditioned_v5,
                        lambda_eff,
                        legacy_disc_w,
                    );
                    let fpu_q = if is_conditioned_v5 {
                        parent_q - fpu_reduction
                    } else {
                        (parent_q - fpu_reduction).clamp(0.0, 1.0)
                    };
                    let c_sqrt_n = eff_c_puct * parent_visits.sqrt();
                    let mut best_abs = edge_start;
                    let mut best_score = f32::NEG_INFINITY;
                    for offset in 0..edge_len {
                        let abs_ei = edge_start + offset;
                        let edge = arena.edges[abs_ei];
                        let ev = edge.visits();
                        let q = if ev == 0 {
                            fpu_q
                        } else {
                            edge_objective_score_at(
                                arena,
                                abs_ei,
                                is_conditioned_v5,
                                lambda_eff,
                                legacy_disc_w,
                            )
                        };
                        let score = q + c_sqrt_n * edge.prior * inv_one_plus(ev);
                        if score > best_score {
                            best_score = score;
                            best_abs = abs_ei;
                        }
                    }
                    best_abs
                }
            }
        };

        match step_through_chance_node(
            arena,
            cur_idx,
            &cur_state,
            best_edge_idx,
            spec,
            eval_ctx,
            neural,
            cfg,
            max_actions_per_node,
            max_nodes,
            jitter,
            rng,
        ) {
            Some(next_idx) => cur_idx = next_idx,
            None => break,
        }
    }

    backup_dag_path(
        arena,
        gamma,
        is_conditioned_v5,
        lambda_eff,
        legacy_disc_w,
        cfg.decision_backup_mode,
    );
}

#[allow(clippy::too_many_arguments)]
fn run_rl_sh_det_worker_with_arena(
    arena: &mut RlPuctArena,
    existing_root_idx: Option<usize>,
    root_state: ExpertState,
    spec: &ExpertRecipeSpec,
    neural: &MlpPolicyValueEvaluator,
    cfg: &ExpertSolverConfig,
    sh_cfg: &ShDetConfig,
    u_eff: f32,
    lambda_eff: f32,
    root_safe_mask: Option<&[bool; RL_NUM_ACTIONS]>,
    deadline: Instant,
    seed: u64,
    jitter: f32,
    max_nodes: usize,
    cancel: Option<&AtomicBool>,
    internal_stop: Option<&AtomicBool>,
) -> RlPuctWorkerResult {
    let eval_ctx = RlStaticEvalContext::new(spec, neural, u_eff, cfg.max_steps_limit);
    run_rl_sh_det_worker_with_arena_ctx(
        arena,
        existing_root_idx,
        root_state,
        spec,
        &eval_ctx,
        neural,
        cfg,
        sh_cfg,
        u_eff,
        lambda_eff,
        root_safe_mask,
        deadline,
        seed,
        jitter,
        max_nodes,
        cancel,
        internal_stop,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_rl_sh_det_worker_with_arena_ctx(
    arena: &mut RlPuctArena,
    existing_root_idx: Option<usize>,
    root_state: ExpertState,
    spec: &ExpertRecipeSpec,
    eval_ctx: &RlStaticEvalContext,
    neural: &MlpPolicyValueEvaluator,
    cfg: &ExpertSolverConfig,
    sh_cfg: &ShDetConfig,
    u_eff: f32,
    lambda_eff: f32,
    root_safe_mask: Option<&[bool; RL_NUM_ACTIONS]>,
    deadline: Instant,
    seed: u64,
    jitter: f32,
    max_nodes: usize,
    cancel: Option<&AtomicBool>,
    internal_stop: Option<&AtomicBool>,
) -> RlPuctWorkerResult {
    const MAX_DEPTH: usize = 48;

    let max_actions_per_node = eval_ctx.max_actions_per_node();
    let model_version = neural.model().format_version();
    let is_universal_v2 = eval_ctx.is_universal_v2;
    let is_conditioned_v5 = eval_ctx.is_conditioned_v5;
    let gamma = effective_rl_discount_gamma_for_model(cfg, model_version);
    // 与 PUCT 一致的温和根先验温度（1.15）+ EXPV 2% / ICXV 0.5% 均匀保底
    let (root_prior_temp, root_prior_floor) = eval_ctx.root_prior_temp_and_floor();
    let (fpu_reduction, eff_c_puct) = if is_universal_v2 {
        let c = if (cfg.c_puct - 1.25).abs() < 1e-6 {
            1.35
        } else {
            cfg.c_puct
        };
        (0.08f32, c)
    } else {
        (0.10f32, cfg.c_puct)
    };
    let legacy_disc_w = if is_universal_v2 {
        0.15 + 0.85 * u_eff
    } else if cfg.speed_preference.is_auto() {
        1.0
    } else {
        0.50 + 0.50 * u_eff
    };

    let root_max_actions = sh_cfg.max_considered_actions.clamp(1, RL_NUM_ACTIONS);
    arena.completion_eps = eval_ctx.completion_eps;
    arena.duty_action_reserve_penalty =
        sanitize_duty_reserve_penalty(cfg.duty_action_reserve_penalty);
    let mut rng = FastRng::new(seed);
    let root_idx = if let Some(idx) = existing_root_idx {
        idx
    } else {
        arena.reset(0, MAX_DEPTH);
        arena.ensure_fixed_capacity(max_nodes);
        let (idx, _) = expand_rl_node(
            root_state,
            spec,
            eval_ctx,
            neural,
            root_max_actions,
            root_prior_temp,
            root_safe_mask,
            arena,
        );
        apply_root_prior_floor(arena, idx, root_prior_floor);
        idx
    };

    let root_edge_start = arena.nodes[root_idx].edge_start as usize;
    let num_root_edges = usize::from(arena.nodes[root_idx].edge_len);
    let root_v_pi = {
        let rn = &arena.nodes[root_idx];
        let nn_undisc = if is_conditioned_v5 {
            rn.nn_value
        } else {
            arena
                .legacy_node_undisc
                .get(root_idx)
                .map_or(rn.nn_value, |u| u[2])
        };
        if is_conditioned_v5 {
            rn.nn_value - lambda_eff * rn.nn_steps_or_zero()
        } else {
            (1.0 - legacy_disc_w) * nn_undisc + legacy_disc_w * rn.nn_value
        }
    };

    let mut root_log_probs = [0.0f32; RL_NUM_ACTIONS];
    let mut root_priors = [0.0f32; RL_NUM_ACTIONS];
    let mut active = [0usize; RL_NUM_ACTIONS];
    let mut eligible_len = 0usize;
    for i in 0..num_root_edges {
        let edge = arena.edges[root_edge_start + i];
        root_log_probs[i] = edge.log_prob;
        root_priors[i] = edge.prior;
        if root_safe_mask.is_none_or(|mask| mask[edge.action().bit_index() as usize]) {
            active[eligible_len] = i;
            eligible_len += 1;
        }
    }
    if eligible_len == 0 {
        for (i, slot) in active.iter_mut().enumerate().take(num_root_edges) {
            *slot = i;
        }
        eligible_len = num_root_edges;
    }

    let mut root_visits = [0u32; RL_NUM_ACTIONS];
    let mut root_q_vals = [0.0f32; RL_NUM_ACTIONS];
    let mut root_completed_q = [0.0f32; RL_NUM_ACTIONS];
    let mut root_sigma = [0.0f32; RL_NUM_ACTIONS];
    let mut root_improved = [0.0f32; RL_NUM_ACTIONS];

    let rank_active_by_completed_q =
        |arena: &RlPuctArena,
         active_slice: &mut [usize],
         root_visits: &mut [u32; RL_NUM_ACTIONS],
         root_q_vals: &mut [f32; RL_NUM_ACTIONS],
         root_completed_q: &mut [f32; RL_NUM_ACTIONS],
         root_sigma: &mut [f32; RL_NUM_ACTIONS],
         root_improved: &mut [f32; RL_NUM_ACTIONS]| {
            for i in 0..num_root_edges {
                let abs_ei = root_edge_start + i;
                let ev = arena.edges[abs_ei].visits();
                root_visits[i] = ev;
                root_q_vals[i] = if ev > 0 {
                    edge_objective_score_at(
                        arena,
                        abs_ei,
                        is_conditioned_v5,
                        lambda_eff,
                        legacy_disc_w,
                    )
                } else {
                    0.0
                };
            }
            compute_completed_q_and_policy(
                &root_log_probs[..num_root_edges],
                &root_priors[..num_root_edges],
                &root_visits[..num_root_edges],
                &root_q_vals[..num_root_edges],
                root_v_pi,
                sh_cfg.c_visit,
                sh_cfg.c_scale,
                sh_cfg.rescale_q,
                &mut root_completed_q[..num_root_edges],
                &mut root_sigma[..num_root_edges],
                &mut root_improved[..num_root_edges],
            );
            active_slice.sort_by(|&a, &b| {
                let sa = root_log_probs[a] + root_sigma[a];
                let sb = root_log_probs[b] + root_sigma[b];
                sb.total_cmp(&sa)
            });
        };

    // 初始 Top-m 排序：若为全新根则等价于先验 log_prob 降序；若为跨步复用根则直接吸收已有 Q 估计！
    if eligible_len > 1 {
        rank_active_by_completed_q(
            arena,
            &mut active[..eligible_len],
            &mut root_visits,
            &mut root_q_vals,
            &mut root_completed_q,
            &mut root_sigma,
            &mut root_improved,
        );
    }

    let mut sims = 0u64;
    if eligible_len > 0 {
        if let Some(total_sims) = sh_cfg.max_sims {
            let schedule = compute_sequential_halving_schedule(
                eligible_len,
                sh_cfg.max_considered_actions,
                total_sims,
            );
            'sim_phases: for &(active_k, phase_sims) in &schedule {
                for s in 0..phase_sims {
                    if is_search_cancelled(cancel, internal_stop)
                        || arena.is_at_capacity(max_nodes, max_actions_per_node)
                    {
                        break 'sim_phases;
                    }
                    let local_edge_idx = active[(s as usize) % active_k];
                    run_rl_sh_det_simulation_from_root_edge(
                        arena,
                        root_idx,
                        root_edge_start + local_edge_idx,
                        spec,
                        eval_ctx,
                        neural,
                        cfg,
                        sh_cfg,
                        eff_c_puct,
                        fpu_reduction,
                        lambda_eff,
                        legacy_disc_w,
                        gamma,
                        max_actions_per_node,
                        MAX_DEPTH,
                        max_nodes,
                        jitter,
                        &mut rng,
                    );
                    sims += 1;
                }
                rank_active_by_completed_q(
                    arena,
                    &mut active[..active_k],
                    &mut root_visits,
                    &mut root_q_vals,
                    &mut root_completed_q,
                    &mut root_sigma,
                    &mut root_improved,
                );
            }
        } else {
            let m = eligible_len.min(sh_cfg.max_considered_actions.max(1));
            let mut ks = [0usize; 8];
            let mut num_phases = 0usize;
            if m <= 1 {
                ks[0] = 1;
                num_phases = 1;
            } else {
                let mut k = m;
                while k > 1 {
                    ks[num_phases] = k;
                    num_phases += 1;
                    k = if k == 2 { 1 } else { k.div_ceil(2) };
                }
            }
            // 前轻后重时间分配（权重 w_p = 1 / active_k）：
            // 首阶段（~8%）快速筛除 Top-12 弱动作，将约 77% 预算集中给终盘 Top-3 / Top-2 深度展开，消除高难浅搜与步数拖沓。
            'time_phases: for (p_idx, &active_k) in ks[..num_phases].iter().enumerate() {
                let now = Instant::now();
                let rem_dur = deadline.saturating_duration_since(now);
                let phase_dl = if p_idx + 1 >= num_phases {
                    deadline
                } else {
                    let cur_w = 1.0 / (active_k as f64);
                    let rem_w: f64 = ks[p_idx..num_phases]
                        .iter()
                        .map(|&k| 1.0 / (k as f64))
                        .sum();
                    let frac = (cur_w / rem_w.max(1e-6)).clamp(0.05, 1.0);
                    now + rem_dur.mul_f64(frac)
                };

                let mut sweep_count = 0u32;
                loop {
                    for &local_edge_idx in &active[..active_k] {
                        if is_search_cancelled(cancel, internal_stop)
                            || arena.is_at_capacity(max_nodes, max_actions_per_node)
                        {
                            break 'time_phases;
                        }
                        run_rl_sh_det_simulation_from_root_edge(
                            arena,
                            root_idx,
                            root_edge_start + local_edge_idx,
                            spec,
                            eval_ctx,
                            neural,
                            cfg,
                            sh_cfg,
                            eff_c_puct,
                            fpu_reduction,
                            lambda_eff,
                            legacy_disc_w,
                            gamma,
                            max_actions_per_node,
                            MAX_DEPTH,
                            max_nodes,
                            jitter,
                            &mut rng,
                        );
                        sims += 1;
                    }
                    sweep_count += 1;
                    if sweep_count >= 1 && Instant::now() >= phase_dl {
                        break;
                    }
                }
                rank_active_by_completed_q(
                    arena,
                    &mut active[..active_k],
                    &mut root_visits,
                    &mut root_q_vals,
                    &mut root_completed_q,
                    &mut root_sigma,
                    &mut root_improved,
                );
                if Instant::now() >= deadline {
                    break;
                }
            }
        }
    }

    export_worker_result(
        arena,
        root_idx,
        sims,
        is_conditioned_v5,
        lambda_eff,
        legacy_disc_w,
    )
}

// ═══════════════════════════════════════════════════════════
// Chance-Node Expecti-MCTS 核心实现（零锁单线程 Arena，多核根并行合并）
// ═══════════════════════════════════════════════════════════

#[derive(Debug, Default, Clone, Copy)]
struct RootActionStats {
    visits: u64,
    value_sum: f64,
    quality_sum: f64,
    completed_sum: f64,
    max_qual_sum: f64,
}

struct DecisionNode {
    state: ExpertState,
    visits: u32,
    value_sum: f32,
    actions: Vec<ActionEdge>,
}

struct ActionEdge {
    action: ExpertAction,
    prior: f32,
    visits: u32,
    value_sum: f32,
    quality_sum: f64,
    completed_sum: f64,
    max_qual_sum: f64,
    /// 机会节点采样到的后继状态 -> DecisionNode 索引
    outcomes: Vec<(ExpertState, usize)>,
}

#[derive(Clone, Copy)]
struct RolloutOutcome {
    value: f32,
    final_quality: u32,
    completed: bool,
    reached_max_quality: bool,
}

#[cfg_attr(not(test), allow(dead_code))]
fn run_mcts_worker(
    root_state: ExpertState,
    spec: &ExpertRecipeSpec,
    evaluator: &dyn PolicyValueEvaluator,
    cfg: &ExpertSolverConfig,
    deadline: Instant,
    seed: u64,
    max_sims: Option<u32>,
) -> (u64, Vec<(ExpertAction, RootActionStats)>) {
    run_mcts_worker_with_cancel(
        root_state, spec, evaluator, cfg, deadline, seed, max_sims, None, None,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_mcts_worker_with_cancel(
    root_state: ExpertState,
    spec: &ExpertRecipeSpec,
    evaluator: &dyn PolicyValueEvaluator,
    cfg: &ExpertSolverConfig,
    deadline: Instant,
    seed: u64,
    max_sims: Option<u32>,
    cancel: Option<&AtomicBool>,
    internal_stop: Option<&AtomicBool>,
) -> (u64, Vec<(ExpertAction, RootActionStats)>) {
    let mut rng = FastRng::new(seed);
    let mut nodes: Vec<DecisionNode> = Vec::with_capacity(4096);

    let root_idx = create_decision_node(root_state, spec, evaluator, &mut nodes);
    let mut sims = 0u64;

    loop {
        if is_search_cancelled(cancel, internal_stop) {
            break;
        }
        if let Some(cap) = max_sims {
            if sims >= u64::from(cap) {
                break;
            }
        } else {
            if sims >= 32 && sims.is_multiple_of(16) && Instant::now() >= deadline {
                break;
            }
            if nodes.len() >= 20_000 && Instant::now() >= deadline {
                break;
            }
        }

        let mut path: Vec<(usize, usize)> = Vec::with_capacity(32);
        let mut cur_idx = root_idx;
        let outcome = loop {
            let cur_state = nodes[cur_idx].state;
            if cur_state.is_terminal(spec) {
                break terminal_outcome(&cur_state, spec);
            }
            if nodes[cur_idx].actions.is_empty() {
                break RolloutOutcome {
                    value: 0.0,
                    final_quality: cur_state.quality,
                    completed: false,
                    reached_max_quality: false,
                };
            }

            // 1. PUCT 选择决策边（采用父节点相对 FPU，避免对冷门低先验边盲目乐观）
            let parent_visits = nodes[cur_idx].visits;
            let parent_visits_sqrt = ((parent_visits.max(1)) as f32).sqrt();
            let fpu_q = if parent_visits > 0 {
                (nodes[cur_idx].value_sum / parent_visits as f32 - 0.08).clamp(0.05, 0.90)
            } else {
                0.50
            };

            let mut best_edge = 0usize;
            let mut best_puct = f32::NEG_INFINITY;
            for (ei, edge) in nodes[cur_idx].actions.iter().enumerate() {
                let q = if edge.visits == 0 {
                    fpu_q
                } else {
                    edge.value_sum / edge.visits as f32
                };
                let u = cfg.c_puct * edge.prior * parent_visits_sqrt / (1.0 + edge.visits as f32);
                let score = q + u;
                if score > best_puct {
                    best_puct = score;
                    best_edge = ei;
                }
            }

            path.push((cur_idx, best_edge));
            let action = nodes[cur_idx].actions[best_edge].action;

            // 2. 机会节点采样（按精确成功率 × 球色概率分布采样后继状态）
            let next_state = sample_next_state(&cur_state, spec, action, &mut rng);

            if next_state.is_terminal(spec) {
                break terminal_outcome(&next_state, spec);
            }

            let existing_child = nodes[cur_idx].actions[best_edge]
                .outcomes
                .iter()
                .find(|(st, _)| *st == next_state)
                .map(|(_, idx)| *idx);

            if let Some(child_idx) = existing_child {
                cur_idx = child_idx;
            } else if nodes.len() < 20_000 {
                let child_idx = create_decision_node(next_state, spec, evaluator, &mut nodes);
                nodes[cur_idx].actions[best_edge]
                    .outcomes
                    .push((next_state, child_idx));
                break guided_rollout(next_state, spec, cfg.rollout_depth, &mut rng);
            } else {
                break guided_rollout(next_state, spec, cfg.rollout_depth, &mut rng);
            }
        };

        // 3. 回传更新路径统计（若配置了宇宙任务技能保留代价，则按路径中消耗的宇宙技能次数扣除搜索价值，
        //    同时保持 completed_sum / max_qual_sum / quality_sum 为纯净物理概率）
        let duty_pen = sanitize_duty_reserve_penalty(cfg.duty_action_reserve_penalty);
        if duty_pen == 0.0 {
            nodes[root_idx].visits += 1;
            nodes[root_idx].value_sum += outcome.value;
            for &(node_idx, edge_idx) in &path {
                if node_idx != root_idx {
                    nodes[node_idx].visits += 1;
                    nodes[node_idx].value_sum += outcome.value;
                }
                let edge = &mut nodes[node_idx].actions[edge_idx];
                edge.visits += 1;
                edge.value_sum += outcome.value;
                edge.quality_sum += f64::from(outcome.final_quality);
                if outcome.completed {
                    edge.completed_sum += 1.0;
                }
                if outcome.reached_max_quality {
                    edge.max_qual_sum += 1.0;
                }
            }
        } else {
            let mut suffix_pen = 0.0f32;
            for &(node_idx, edge_idx) in path.iter().rev() {
                let edge = &mut nodes[node_idx].actions[edge_idx];
                if is_cosmic_duty_action(edge.action) {
                    suffix_pen += duty_pen;
                }
                let adj_val = (outcome.value - suffix_pen).max(0.0);
                edge.visits += 1;
                edge.value_sum += adj_val;
                edge.quality_sum += f64::from(outcome.final_quality);
                if outcome.completed {
                    edge.completed_sum += 1.0;
                }
                if outcome.reached_max_quality {
                    edge.max_qual_sum += 1.0;
                }
                nodes[node_idx].visits += 1;
                nodes[node_idx].value_sum += adj_val;
            }
            if path.is_empty() {
                nodes[root_idx].visits += 1;
                nodes[root_idx].value_sum += outcome.value;
            }
        }

        sims += 1;
    }

    let stats: Vec<(ExpertAction, RootActionStats)> = nodes[root_idx]
        .actions
        .iter()
        .map(|e| {
            (
                e.action,
                RootActionStats {
                    visits: u64::from(e.visits),
                    value_sum: f64::from(e.value_sum),
                    quality_sum: e.quality_sum,
                    completed_sum: e.completed_sum,
                    max_qual_sum: e.max_qual_sum,
                },
            )
        })
        .collect();

    (sims, stats)
}

fn create_decision_node(
    state: ExpertState,
    spec: &ExpertRecipeSpec,
    evaluator: &dyn PolicyValueEvaluator,
    nodes: &mut Vec<DecisionNode>,
) -> usize {
    let legal = ExpertSim::legal_actions(&state, spec);
    let safe_cont = has_safe_quality_continuation(&state, spec);

    // 若存在不炸炉、不赌命、不重复刷新活跃 Buff、不过早低品完工的动作，则直接在搜索树节点中剪除明显退化分支，
    // 让全部 MCTS 算力集中在安全修耐/品质/收尾分支上。
    let filtered: Vec<ExpertAction> = legal
        .iter()
        .copied()
        .filter(|&act| {
            if is_instant_break(&state, spec, act)
                || is_unsafe_low_dur_gamble(&state, spec, act)
                || is_redundant_buff_refresh(&state, act)
            {
                return false;
            }
            if safe_cont && state.buffs.final_appraisal == 0 {
                let p_gain = ExpertSim::progress_gain(&state, spec, act);
                let q_gain = ExpertSim::quality_gain(&state, spec, act);
                if ExpertSim::success_rate(&state, act) >= 100
                    && p_gain > 0
                    && state.progress.saturating_add(p_gain) >= spec.max_progress
                    && state.quality.saturating_add(q_gain) < spec.max_quality
                {
                    return false;
                }
            }
            true
        })
        .collect();

    let candidates = if filtered.is_empty() {
        &legal
    } else {
        &filtered
    };
    let pv = evaluator.evaluate(&state, spec, candidates);

    let mut actions: Vec<ActionEdge> = pv
        .priors
        .into_iter()
        .map(|(action, prior)| ActionEdge {
            action,
            prior,
            visits: 0,
            value_sum: 0.0,
            quality_sum: 0.0,
            completed_sum: 0.0,
            max_qual_sum: 0.0,
            outcomes: Vec::new(),
        })
        .collect();

    // 保留前 10 个高先验分支，显著提升树搜索有效深度
    actions.sort_by(|a, b| b.prior.total_cmp(&a.prior));
    actions.truncate(10);
    let sum_p: f32 = actions.iter().map(|a| a.prior).sum();
    if sum_p > 1e-6 {
        for a in &mut actions {
            a.prior /= sum_p;
        }
    }

    let idx = nodes.len();
    nodes.push(DecisionNode {
        state,
        visits: 0,
        value_sum: 0.0,
        actions,
    });
    idx
}

fn sample_next_state(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    action: ExpertAction,
    rng: &mut FastRng,
) -> ExpertState {
    let succ_rate = ExpertSim::success_rate(state, action);
    let succeeded = succ_rate >= 100 || (rng.next_f32() * 100.0) < f32::from(succ_rate);
    let next_cond = spec
        .conditions
        .sample_next_for_action(state, action, rng.next_f32());
    ExpertSim::apply_step(state, spec, action, succeeded, next_cond)
        .map(|o| o.next_state)
        .unwrap_or(*state)
}

fn guided_rollout(
    mut state: ExpertState,
    spec: &ExpertRecipeSpec,
    max_steps: u8,
    rng: &mut FastRng,
) -> RolloutOutcome {
    for _ in 0..max_steps {
        if state.is_terminal(spec) {
            return terminal_outcome(&state, spec);
        }
        let Some(action) = pick_expert_rollout_action(&state, spec, rng) else {
            break;
        };
        state = sample_next_state(&state, spec, action, rng);
    }

    if state.is_terminal(spec) {
        return terminal_outcome(&state, spec);
    }

    let (est_qual, est_val, likely_complete) = estimate_state_projection(&state, spec);
    RolloutOutcome {
        value: est_val,
        final_quality: est_qual.min(spec.max_quality),
        completed: likely_complete,
        reached_max_quality: likely_complete && est_qual >= spec.max_quality,
    }
}

fn terminal_outcome(state: &ExpertState, spec: &ExpertRecipeSpec) -> RolloutOutcome {
    if state.is_completed(spec) {
        let value = completed_quality_value(state.quality, spec.max_quality, spec.is_expert);
        RolloutOutcome {
            value,
            final_quality: state.quality.min(spec.max_quality),
            completed: true,
            reached_max_quality: state.quality >= spec.max_quality,
        }
    } else {
        RolloutOutcome {
            value: 0.0,
            final_quality: 0,
            completed: false,
            reached_max_quality: false,
        }
    }
}

// ═══════════════════════════════════════════════════════════
// FF14 高难叶评估器（平滑建模内静 + CP/耐久转化品质 + 阔步改革比尔格终结潜力）
// ═══════════════════════════════════════════════════════════

/// 返回 `(预计最终品质, 归一化状态价值 [0..1], 预计能否顺利完工)`
fn estimate_state_projection(state: &ExpertState, spec: &ExpertRecipeSpec) -> (u32, f32, bool) {
    if state.is_completed(spec) {
        let val = completed_quality_value(state.quality, spec.max_quality, spec.is_expert);
        return (state.quality.min(spec.max_quality), val, true);
    }
    if state.is_broken(spec) {
        return (0, 0.0, false);
    }

    if !can_finish_deterministically(state, spec) {
        // 处于高炸炉危险状态
        return (0, 0.03, false);
    }

    let res = compute_finish_reserve(state, spec);
    let qual_rem = spec.max_quality.saturating_sub(state.quality);
    if qual_rem == 0 {
        // 已满品质且可确定性完工
        return (spec.max_quality, 0.99, true);
    }

    // 计算扣除收尾预留后可用于推品质的净 CP 与耐久
    // 注意：耐久 <= 10 时掌握无法在 10 耐久技能扣耐前救活，不计入直接可用耐久
    let manip_usable_dur = if state.durability > 10 {
        f32::from(state.buffs.manipulation) * 5.0
    } else {
        0.0
    };
    let has_tp = spec.job_level >= ExpertAction::TrainedPerfection.level_requirement();
    let has_heart_and_soul = spec.job_level >= ExpertAction::HeartAndSoul.level_requirement();
    let has_quick_inno = spec.job_level >= ExpertAction::QuickInnovation.level_requirement();
    let has_byregot = spec.job_level >= ExpertAction::ByregotsBlessing.level_requirement();
    let has_inno = spec.job_level >= ExpertAction::Innovation.level_requirement();

    let base_eff_dur = f32::from(state.durability)
        + manip_usable_dur
        + f32::from(state.buffs.waste_not) * 4.5
        + if state.buffs.trained_perfection_active
            || (has_tp && state.buffs.trained_perfection_available)
        {
            20.0
        } else {
            0.0
        };
    let mut spare_cp = f32::from(state.cp.saturating_sub(res.min_cp));
    // 专心致志 / 设计变动等专家资源折算少量额外期望收益
    if spec.specialist
        && ((has_heart_and_soul && state.buffs.heart_and_soul_available)
            || state.buffs.heart_and_soul_active)
    {
        spare_cp += 12.0;
    }

    let mut spare_dur = base_eff_dur - f32::from(res.min_dur);
    // 若收尾本身需要消耗当前耐久之外的回耐 CP，先扣除回耐成本（约 2.3 CP / 耐久）
    if spare_dur < 0.0 {
        let mend_cp = (-spare_dur) * 2.35;
        spare_cp = (spare_cp - mend_cp).max(0.0);
        spare_dur = 0.0;
    }

    let iq = f32::from(state.buffs.inner_quiet);
    let bq = spec.base_quality as f32;

    // 1. 预留阔步 + (改革) + 比尔格终结器潜力（仅 Lv50+ 已解锁比尔格时启用）
    let gs_cost = if state.buffs.great_strides > 0 {
        0.0
    } else {
        32.0
    };
    let inno_fin_cost = if state.buffs.innovation > 0
        || (spec.specialist && has_quick_inno && state.buffs.quick_innovation_available)
    {
        0.0
    } else {
        18.0
    };
    let finisher_cp = gs_cost + inno_fin_cost + 24.0;
    let finisher_dur = 10.0;

    // 把剩余 CP 在「回耐 (~2.4 CP/dur)」与「改革+加工 (~22 CP/步 + 10 dur/步)」间做连续均衡分配
    let (touch_cp_pool, touch_dur_pool, use_finisher) = if has_byregot
        && spare_cp >= finisher_cp
        && (spare_dur + (spare_cp - finisher_cp) / 2.4) >= finisher_dur
    {
        (spare_cp - finisher_cp, spare_dur - finisher_dur, true)
    } else {
        (spare_cp, spare_dur, false)
    };

    // 解方程：给回耐分 x CP -> dur = touch_dur_pool + x/2.4，剩余 (touch_cp_pool - x) 打加工 (21 CP / 10 dur)
    // 均衡点：touch_dur_pool + x/2.4 = (touch_cp_pool - x) * (10 / 21)
    // => x * (1/2.4 + 10/21) = touch_cp_pool*(10/21) - touch_dur_pool
    let x_mend = ((touch_cp_pool * (10.0 / 21.0) - touch_dur_pool) / (1.0 / 2.4 + 10.0 / 21.0))
        .clamp(0.0, touch_cp_pool);
    let eff_touch_dur = (touch_dur_pool + x_mend / 2.4).max(0.0);
    let eff_touch_cp = (touch_cp_pool - x_mend).max(0.0);

    // 估算可执行的有效加工步数（含部分 0 CP 仓促/冒进/集中/精炼连击收益）
    let touch_steps = (eff_touch_cp / 21.0).min(eff_touch_dur / 9.0).max(0.0);
    let iq_gain = if spec.job_level >= 11 {
        (touch_steps * 1.35).min(10.0 - iq)
    } else {
        0.0
    };
    let iq_end = (iq + iq_gain).min(10.0);
    let avg_iq = 0.5 * (iq + iq_end);

    // 加工阶段产出（Lv26+ 含改革 1.5x 加成，低等级按无改革估算）
    let inno_factor = if has_inno { 1.42 } else { 1.0 };
    let touch_quality = touch_steps * bq * 1.38 * (1.0 + 0.1 * avg_iq) * inno_factor;

    // 阔步 + 改革 + 比尔格终结产出
    let byregot_quality = if !has_byregot {
        0.0
    } else if use_finisher && iq_end >= 2.0 {
        let mult = if state.buffs.great_strides > 0 || spare_cp >= finisher_cp {
            2.5
        } else {
            1.5
        };
        bq * (1.0 + 0.2 * iq_end) * (1.0 + 0.1 * iq_end) * mult
    } else if iq >= 2.0 && spare_cp >= 24.0 && spare_dur >= 5.0 {
        bq * (1.0 + 0.2 * iq) * (1.0 + 0.1 * iq) * 1.5
    } else {
        0.0
    };

    // 额外小幅平滑增益：奖励已经建立的内静层数与当前有效增益，避免高估未兑现潜力
    let buff_bonus = iq * bq * 0.35
        + if state.buffs.innovation > 0 {
            bq * 0.6
        } else {
            0.0
        }
        + if state.buffs.great_strides > 0 && iq >= 7.0 {
            bq * 1.2
        } else {
            0.0
        };

    let projected_quality = (state.quality as f32 + touch_quality + byregot_quality + buff_bonus)
        .min(spec.max_quality as f32);
    let est_qual_u32 = projected_quality
        .round()
        .clamp(0.0, spec.max_quality as f32) as u32;

    // 对未完工中间态施加轻微风险折扣（0.96），确保确定性满品终局略优于等品质中间态
    let raw_val = completed_quality_value(est_qual_u32, spec.max_quality, spec.is_expert);
    let val = (raw_val * 0.96).clamp(0.03, 0.97);
    (est_qual_u32, val, true)
}

fn estimate_state_value(state: &ExpertState, spec: &ExpertRecipeSpec) -> f32 {
    estimate_state_projection(state, spec).1
}

// ═══════════════════════════════════════════════════════════
// 领域启发式先验（用于 MCTS 树展开指导）
// ═══════════════════════════════════════════════════════════

/// 判断当前是否已进入「阔步 + 改革 + 比尔格」收尾品质窗口
fn should_enter_byregot_finisher(state: &ExpertState, spec: &ExpertRecipeSpec) -> bool {
    if spec.job_level < ExpertAction::ByregotsBlessing.level_requirement() {
        return false;
    }
    let iq = state.buffs.inner_quiet;
    if iq < 7 || state.quality >= spec.max_quality {
        return false;
    }

    // 估算在「阔步 + 改革」下打比尔格的品质收益（若良兆则按红球 1.5x 算，当前红球也按 1.5x 算）
    let mut probe = *state;
    probe.buffs.great_strides = 1;
    probe.buffs.innovation = 1;
    if probe.condition == CraftCondition::GoodOmen {
        probe.condition = CraftCondition::Good;
    }
    let bb_best = ExpertSim::quality_gain(&probe, spec, ExpertAction::ByregotsBlessing);
    if state.quality.saturating_add(bb_best) >= spec.max_quality {
        return true;
    }

    // 只有在内静叠满（>=9）且扣除「阔步+改革+比尔格+收尾进展」后剩余 CP/耐久不足以继续高效推品时，才提前收口
    if iq < 9 {
        return false;
    }
    let has_quick_inno = spec.job_level >= ExpertAction::QuickInnovation.level_requirement();
    let has_tp = spec.job_level >= ExpertAction::TrainedPerfection.level_requirement();
    let res = compute_finish_reserve(state, spec);
    let gs_cp = if state.buffs.great_strides > 0 { 0 } else { 32 };
    let inno_cp = if state.buffs.innovation > 0
        || (spec.specialist && has_quick_inno && state.buffs.quick_innovation_available)
    {
        0
    } else {
        18
    };
    let fin_cp = res
        .min_cp
        .saturating_add(gs_cp)
        .saturating_add(inno_cp)
        .saturating_add(24);
    let spare_cp = state.cp.saturating_sub(fin_cp);
    let eff_dur = state
        .durability
        .saturating_add(u16::from(state.buffs.manipulation) * 5)
        .saturating_add(
            if state.buffs.trained_perfection_active
                || (has_tp && state.buffs.trained_perfection_available)
            {
                20
            } else {
                0
            },
        );
    let spare_dur = eff_dur.saturating_sub(res.min_dur.saturating_add(10));

    // 仅当剩余耐久也不足以继续 0 CP 仓促/冒进提品且剩余 CP 不足时，才提前进入比尔格收官；
    // 若仍有充裕耐久（spare_dur >= 15），应先用 0 CP 仓促/冒进在结实/安定球上免费推高品质再开比尔格！
    (spare_dur < 15 && spare_cp < 38) || (spare_dur <= 5 && spare_cp < 88)
}

fn compute_action_priors(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    legal: &[ExpertAction],
) -> Vec<(ExpertAction, f32)> {
    let prog_rem = spec.max_progress.saturating_sub(state.progress);
    let qual_rem = spec.max_quality.saturating_sub(state.quality);
    let (p_basic, p_careful, p_ground) = base_normal_synth_potencies(spec);
    let p_best_10dur = p_careful.max(p_basic);
    let p_best_det = p_ground.max(p_best_10dur);
    // 当剩余进展已压到 1 个坯料（或当前等级已解锁的最优单步作业）以内且无活跃崇敬/坚信时，直接进入品质/续航阶段，
    // 避免白球无谓浪费耐久再磨小额进展（品质期可用精密制作或收尾 2 步作业干净落袋）。
    let progress_ready = prog_rem <= p_best_10dur
        || (prog_rem <= p_best_det
            && state.buffs.veneration == 0
            && state.buffs.muscle_memory == 0);
    let need_major_prog = prog_rem > p_best_det;
    let missing_dur = spec.max_durability.saturating_sub(state.durability);
    let cond = state.condition;
    let safe_cont = has_safe_quality_continuation(state, spec);
    let in_byregot_window = should_enter_byregot_finisher(state, spec);
    let res = compute_finish_reserve(state, spec);

    let mut raw: Vec<(ExpertAction, f32)> = Vec::with_capacity(legal.len());
    for &act in legal {
        let mut w = 1.0f32;

        // 1. 开炉首手：高难首选坚信，次选闲静（非高难低级配方支持神速技巧）
        if state.step == 1 {
            match act {
                ExpertAction::TrainedEye if qual_rem > 0 => w = 24.0,
                ExpertAction::MuscleMemory => {
                    w = if spec.max_progress >= 5000 { 16.0 } else { 9.0 }
                }
                ExpertAction::Reflect => w = 9.0,
                _ => w = 0.15,
            }
            raw.push((act, w));
            continue;
        }

        let p_gain = ExpertSim::progress_gain(state, spec, act);
        let q_gain = ExpertSim::quality_gain(state, spec, act);
        let is_det = ExpertSim::success_rate(state, act) >= 100;
        let would_finish = state.buffs.final_appraisal == 0
            && is_det
            && p_gain > 0
            && state.progress.saturating_add(p_gain) >= spec.max_progress;
        let d_cost = ExpertSim::durability_cost(state, act);
        let instant_break =
            is_instant_break(state, spec, act) || is_rng_lethal_gamble(state, spec, act);
        let low_dur_gamble = is_unsafe_low_dur_gamble(state, spec, act);

        // 2. 严格抑制即刻炸炉、低耐久随机赌命、无意义重复刷新活跃 Buff 与过早低品质完工
        if instant_break {
            raw.push((act, 0.0002));
            continue;
        }
        if low_dur_gamble || is_redundant_buff_refresh(state, act) {
            raw.push((act, 0.0005));
            continue;
        }
        if would_finish {
            if qual_rem == 0
                || state.quality.saturating_add(q_gain) >= spec.max_quality
                || !safe_cont
            {
                // 品质已满或资源耗尽保底收尾：强力优先完工
                w = 24.0;
                if act == ExpertAction::BasicSynthesis {
                    w *= 1.4;
                }
                raw.push((act, w));
                continue;
            } else {
                // 过早低品质完工：极严惩罚
                raw.push((act, 0.0005));
                continue;
            }
        }

        // 2.5 极低耐久（<= 15）且尚未到一步确定性完工/比尔格收官时，强力拉升安全修耐/续航先验
        let low_dur_emergency = state.durability <= 15
            && !in_byregot_window
            && !has_deterministic_one_step_finish(state, spec);
        let has_recovery = has_safe_durability_recovery(state, spec);

        // 3. 品质已满：全力确定性推满进展收尾
        if qual_rem == 0 {
            match act {
                ExpertAction::Veneration
                    if state.buffs.veneration == 0 && prog_rem > p_best_det =>
                {
                    w = 10.0;
                }
                ExpertAction::Groundwork if d_cost <= state.durability => w = 9.0,
                ExpertAction::RapidSynthesis if state.steady_hand_left > 0 => w = 13.0,
                ExpertAction::StellarSteadyHand
                    if state.steady_hand_left == 0 && prog_rem > p_best_det =>
                {
                    w = 11.0;
                }
                ExpertAction::IntensiveSynthesis => w = 10.0,
                ExpertAction::CarefulSynthesis => w = 7.0,
                ExpertAction::BasicSynthesis => w = 6.0,
                ExpertAction::PrudentSynthesis => w = 5.0,
                ExpertAction::ImmaculateMend if state.durability <= 15 && missing_dur >= 25 => {
                    w = 12.0;
                }
                ExpertAction::MasterMend if state.durability <= 15 => w = 10.0,
                ExpertAction::TrainedPerfection if state.durability <= 20 => w = 8.0,
                _ => w = 0.08,
            }
            raw.push((act, w));
            continue;
        }

        // 4. 避免浪费 Buff、避免掌握/巧夺天工互撞溢出、避免改革期间切回去开崇敬
        match act {
            ExpertAction::StellarSteadyHand => {
                if state.steady_hand_left > 0 {
                    w *= 0.02;
                } else if state.condition == CraftCondition::Primed {
                    w *= 8.5;
                } else if need_major_prog || state.cp < res.min_cp.saturating_add(120) {
                    w *= 6.8;
                } else {
                    w *= 3.8;
                }
            }
            ExpertAction::FinalAppraisal => {
                w *= 0.02;
            }
            ExpertAction::MaterialMiracle => {
                w *= if state.material_miracle_left == 0 {
                    6.0
                } else {
                    0.01
                };
            }
            ExpertAction::RapidSynthesis if state.steady_hand_left > 0 && !progress_ready => {
                w *= 10.5;
            }
            ExpertAction::HastyTouch | ExpertAction::DaringTouch if state.steady_hand_left > 0 => {
                w *= 6.2;
            }
            ExpertAction::Manipulation => {
                if state.buffs.manipulation >= 2 {
                    w *= 0.02;
                } else if state.durability <= 10 {
                    // 耐久 <= 10 时掌握无法在下一击扣耐前救活，应优先精修回满/精修
                    w *= 0.25;
                } else if low_dur_emergency && state.durability > 10 {
                    w *= 7.5;
                } else if state.cp < res.min_cp.saturating_add(130) {
                    w *= 0.25;
                } else {
                    w *= 4.6;
                }
            }
            ExpertAction::WasteNot | ExpertAction::WasteNot2 => {
                if state.buffs.waste_not >= 2 {
                    w *= 0.02;
                } else if state.durability <= 10 && has_recovery {
                    w *= 0.25;
                } else if state.durability >= spec.max_durability.saturating_sub(5)
                    && state.buffs.manipulation >= 4
                {
                    // 满耐久且掌握还很久时开长俭约容易溢出浪费
                    w *= 0.25;
                } else if state.buffs.waste_not == 0 && state.cp >= res.min_cp.saturating_add(160) {
                    w *= 2.2;
                } else {
                    w *= 0.4;
                }
            }
            ExpertAction::ImmaculateMend => {
                if low_dur_emergency && state.durability <= 10 && missing_dur >= 25 {
                    w *= 18.0;
                } else if low_dur_emergency && missing_dur >= 30 && state.buffs.manipulation <= 1 {
                    w *= 14.0;
                } else if missing_dur >= 40 && state.buffs.manipulation <= 1 {
                    w *= 7.5;
                } else if missing_dur >= 30 && state.buffs.manipulation <= 2 {
                    w *= 4.5;
                } else if state.buffs.manipulation >= 3 && state.durability >= 20 {
                    // 避免掌握未走完就满修导致耐久严重溢出
                    w *= 0.05;
                } else if missing_dur <= 20 {
                    w *= 0.03;
                }
            }
            ExpertAction::MasterMend => {
                if low_dur_emergency && state.durability <= 10 && missing_dur >= 20 {
                    w *= 12.0;
                } else if low_dur_emergency && missing_dur >= 25 && state.buffs.manipulation <= 1 {
                    w *= 8.0;
                } else if state.durability <= 15
                    && missing_dur >= 25
                    && state.buffs.manipulation <= 1
                {
                    w *= 5.0;
                } else if missing_dur >= 30 && state.buffs.manipulation == 0 {
                    w *= 3.2;
                } else {
                    w *= 0.06;
                }
            }
            ExpertAction::Veneration => {
                if state.buffs.veneration >= 1 || progress_ready || state.buffs.innovation > 0 {
                    w *= 0.03;
                } else if low_dur_emergency && has_recovery {
                    // 低耐久应先修耐再开 4 回合崇敬，避免白白浪费 1 回合增益
                    w *= 0.20;
                } else if state.buffs.muscle_memory > 0 || need_major_prog {
                    w *= 5.2;
                } else {
                    w *= 0.25;
                }
            }
            ExpertAction::Innovation => {
                if state.buffs.innovation >= 1
                    || state.buffs.veneration > 0
                    || state.buffs.muscle_memory > 0
                {
                    w *= 0.04;
                } else if low_dur_emergency && has_recovery {
                    w *= 0.20;
                } else if progress_ready || state.buffs.inner_quiet >= 2 || in_byregot_window {
                    w *= 5.8;
                } else {
                    w *= 1.6;
                }
            }
            ExpertAction::QuickInnovation => {
                if state.buffs.innovation == 0
                    && (in_byregot_window
                        || (state.buffs.great_strides > 0 && state.buffs.inner_quiet >= 8)
                        || (cond == CraftCondition::Good && state.buffs.inner_quiet >= 6))
                {
                    w *= 8.0;
                } else {
                    w *= 0.15;
                }
            }
            ExpertAction::GreatStrides => {
                if state.buffs.great_strides > 0 {
                    w *= 0.02;
                } else if in_byregot_window {
                    w *= 9.5;
                } else if cond == CraftCondition::GoodOmen
                    && state.buffs.inner_quiet >= 8
                    && state.buffs.innovation >= 2
                {
                    w *= 3.5;
                } else {
                    w *= 0.15;
                }
            }
            ExpertAction::ByregotsBlessing => {
                if in_byregot_window && state.buffs.great_strides > 0 && state.buffs.innovation > 0
                {
                    w *= 18.0;
                } else if in_byregot_window
                    && (state.buffs.great_strides > 0 || state.buffs.innovation > 0)
                {
                    w *= 10.0;
                } else if state.quality.saturating_add(q_gain) >= spec.max_quality {
                    w *= 20.0;
                } else {
                    // 未到收尾窗口严禁提前把 10 层内静清零！
                    w *= 0.03;
                }
            }
            ExpertAction::Groundwork => {
                if !progress_ready
                    && state.buffs.innovation == 0
                    && state.buffs.great_strides == 0
                    && d_cost <= state.durability
                {
                    w *= if state.buffs.muscle_memory > 0 || state.buffs.veneration > 0 {
                        5.8
                    } else if need_major_prog {
                        2.0
                    } else {
                        0.4
                    };
                } else {
                    w *= 0.06;
                }
            }
            ExpertAction::RapidSynthesis => {
                if !progress_ready
                    && state.durability > 15
                    && state.durability.saturating_sub(d_cost) > 5
                    && state.buffs.innovation == 0
                    && state.buffs.great_strides == 0
                    && prog_rem > p_best_det * 2
                {
                    w *= if state.buffs.muscle_memory > 0 || state.buffs.veneration > 0 {
                        4.8
                    } else if matches!(cond, CraftCondition::Centered | CraftCondition::Malleable) {
                        1.5
                    } else {
                        // 无坚信/无崇敬且非安定/大进展球时，不盲目硬赌 50% 高速制作
                        0.30
                    };
                } else {
                    w *= 0.03;
                }
            }
            ExpertAction::CarefulSynthesis => {
                if !progress_ready && state.buffs.innovation == 0 && state.buffs.great_strides == 0
                {
                    w *= if state.buffs.veneration > 0 { 3.6 } else { 0.8 };
                } else {
                    w *= 0.04;
                }
            }
            ExpertAction::BasicSynthesis | ExpertAction::PrudentSynthesis => {
                if !progress_ready
                    && state.buffs.veneration > 0
                    && state.buffs.innovation == 0
                    && state.buffs.great_strides == 0
                {
                    w *= 1.5;
                } else {
                    w *= 0.04;
                }
            }
            ExpertAction::DelicateSynthesis => {
                if prog_rem > p_best_10dur
                    && state.buffs.innovation > 0
                    && state.buffs.inner_quiet >= 4
                {
                    w *= 3.4;
                } else {
                    w *= 0.35;
                }
            }
            ExpertAction::BasicTouch => {
                if progress_ready || state.buffs.innovation > 0 {
                    w *= 3.4;
                } else {
                    w *= 1.4;
                }
            }
            ExpertAction::StandardTouch => {
                let is_combo = state.buffs.combo == ExpertCombo::BasicTouch;
                if is_combo {
                    w *= if state.buffs.inner_quiet >= 9 || state.buffs.innovation > 0 {
                        5.2
                    } else {
                        3.4
                    };
                } else {
                    w *= 0.25;
                }
            }
            ExpertAction::AdvancedTouch => {
                let is_combo = state.buffs.combo == ExpertCombo::StandardTouch;
                w *= if is_combo { 6.2 } else { 0.2 };
            }
            ExpertAction::RefinedTouch => {
                if state.buffs.inner_quiet <= 8 {
                    w *= 5.6;
                } else {
                    w *= 0.15;
                }
            }
            ExpertAction::PrudentTouch => {
                if state.buffs.innovation > 0 || progress_ready {
                    w *= if state.durability <= 25 { 4.2 } else { 3.0 };
                } else {
                    w *= 1.5;
                }
            }
            ExpertAction::PreparatoryTouch => {
                if state.buffs.trained_perfection_active {
                    // 绝技激活 + 坯料加工 = 0 耐久 200% 品质 + 2 内静，顶级收益！
                    w *= if state.buffs.innovation > 0 {
                        11.0
                    } else {
                        6.5
                    };
                } else if state.durability > d_cost.saturating_add(5) {
                    w *= if d_cost <= 10 {
                        4.8
                    } else if state.buffs.inner_quiet <= 6 {
                        2.4
                    } else {
                        1.4
                    };
                } else {
                    w *= 0.05;
                }
            }
            ExpertAction::TrainedFinesse => {
                if state.buffs.inner_quiet >= 10 && !in_byregot_window {
                    w *= if state.durability <= 20 { 5.5 } else { 2.8 };
                } else {
                    w *= 0.15;
                }
            }
            ExpertAction::HastyTouch => {
                if state.buffs.combo == ExpertCombo::None && state.durability > 10 {
                    w *= if state.cp < res.min_cp.saturating_add(120) {
                        3.4
                    } else {
                        1.1
                    };
                } else {
                    w *= 0.2;
                }
            }
            ExpertAction::DaringTouch => {
                // 冒进预备仅持续 1 回合（0 CP / 150% 品质 / +1 内静），安全耐久下给予充分高先验权重
                if state.durability > d_cost.saturating_add(5) && !in_byregot_window {
                    w *= if state.buffs.innovation > 0 {
                        6.8
                    } else if state.cp < res.min_cp.saturating_add(160) {
                        5.6
                    } else {
                        4.0
                    };
                } else {
                    w *= 0.1;
                }
            }
            ExpertAction::TrainedPerfection => {
                if state.buffs.innovation > 0 && state.cp >= res.min_cp.saturating_add(96) {
                    w *= 4.6;
                } else if state.durability <= 25 {
                    w *= 3.8;
                } else {
                    w *= 1.8;
                }
            }
            ExpertAction::HeartAndSoul => {
                if low_dur_emergency && has_recovery {
                    // 低耐久紧急态应先安全修耐再考虑交出一次性专心致志
                    w *= 0.2;
                } else if cond == CraftCondition::Normal
                    && (state.buffs.inner_quiet <= 8 || state.buffs.veneration > 0)
                {
                    w *= 2.4;
                } else {
                    w *= 0.4;
                }
            }
            ExpertAction::Observe => {
                w *= if cond == CraftCondition::GoodOmen && !in_byregot_window {
                    3.0
                } else {
                    0.2
                };
            }
            ExpertAction::CarefulObservation => {
                if cond == CraftCondition::Normal
                    && state.buffs.great_strides > 0
                    && in_byregot_window
                {
                    // 阔步已就绪且白球时用设计变动摸红球打比尔格（+2600 免费品质）
                    w *= 7.5;
                } else if cond == CraftCondition::Normal && state.buffs.inner_quiet >= 8 {
                    w *= 0.6;
                } else {
                    w *= 0.04;
                }
            }
            _ => {}
        }

        // 5. 高难特殊状态球精准加成
        match cond {
            CraftCondition::Pliant => match act {
                ExpertAction::Manipulation
                    if state.buffs.manipulation <= 1
                        && state.cp >= res.min_cp.saturating_add(120) =>
                {
                    w *= 5.5;
                }
                ExpertAction::ImmaculateMend
                    if missing_dur >= 30 && state.buffs.manipulation <= 1 =>
                {
                    w *= 5.5;
                }
                ExpertAction::MasterMend if missing_dur >= 25 && state.buffs.manipulation <= 1 => {
                    w *= 3.2;
                }
                ExpertAction::WasteNot2
                    if state.buffs.waste_not == 0
                        && state.buffs.manipulation <= 2
                        && state.cp >= res.min_cp.saturating_add(180) =>
                {
                    w *= 3.6;
                }
                ExpertAction::PreparatoryTouch
                    if state.durability > d_cost.saturating_add(5) && !in_byregot_window =>
                {
                    w *= 3.0;
                }
                _ => {}
            },
            CraftCondition::Primed => match act {
                ExpertAction::Manipulation
                    if state.buffs.manipulation <= 1
                        && state.durability >= 15
                        && state.cp >= res.min_cp.saturating_add(150) =>
                {
                    w *= 5.0;
                }
                ExpertAction::Innovation
                    if state.buffs.innovation <= 1
                        && state.buffs.veneration == 0
                        && (progress_ready || state.buffs.inner_quiet >= 2) =>
                {
                    w *= 4.5;
                }
                ExpertAction::WasteNot2
                    if state.buffs.waste_not == 0
                        && state.buffs.manipulation <= 2
                        && state.cp >= res.min_cp.saturating_add(200) =>
                {
                    w *= 3.5;
                }
                ExpertAction::Veneration
                    if !progress_ready
                        && need_major_prog
                        && state.buffs.veneration == 0
                        && state.buffs.innovation == 0 =>
                {
                    w *= 3.8;
                }
                _ => {}
            },
            CraftCondition::Centered => match act {
                ExpertAction::RapidSynthesis
                    if !progress_ready
                        && state.durability > 15
                        && prog_rem > p_best_det * 2
                        && state.buffs.innovation == 0 =>
                {
                    w *= 4.5;
                }
                ExpertAction::DaringTouch
                    if state.durability > d_cost.saturating_add(5) && !in_byregot_window =>
                {
                    // 安定 + 冒进预备：0 CP / 85% 成功率 / 150% 品质效率，极高收益
                    w *= 7.5;
                }
                ExpertAction::HastyTouch
                    if state.durability > 15
                        && state.buffs.combo == ExpertCombo::None
                        && !in_byregot_window =>
                {
                    w *= 3.6;
                }
                _ => {}
            },
            CraftCondition::Malleable => match act {
                ExpertAction::RapidSynthesis
                    if !progress_ready && state.durability > 15 && state.buffs.innovation == 0 =>
                {
                    w *= 3.8;
                }
                ExpertAction::Groundwork
                | ExpertAction::IntensiveSynthesis
                | ExpertAction::CarefulSynthesis
                    if !progress_ready
                        && !(low_dur_emergency && has_recovery)
                        && state.buffs.innovation == 0 =>
                {
                    w *= 3.8;
                }
                _ => {}
            },
            CraftCondition::Sturdy | CraftCondition::Robust => match act {
                ExpertAction::DaringTouch
                    if state.durability > d_cost.saturating_add(5) && !in_byregot_window =>
                {
                    // 结实 + 冒进预备：0 CP / 5 耐久 / 150% 品质效率，高结实配方极高性价比
                    w *= 7.0;
                }
                ExpertAction::HastyTouch
                    if state.durability > 15
                        && state.buffs.combo == ExpertCombo::None
                        && !in_byregot_window =>
                {
                    // 结实仓促仅耗 5 耐久且 0 CP，并触发冒进预备，大幅省蓝
                    w *= 4.6;
                }
                ExpertAction::Groundwork
                    if !progress_ready
                        && !(low_dur_emergency && has_recovery)
                        && state.buffs.innovation == 0
                        && (state.buffs.veneration > 0 || state.buffs.muscle_memory > 0) =>
                {
                    w *= 3.0;
                }
                _ => {}
            },
            CraftCondition::Good | CraftCondition::Excellent => match act {
                ExpertAction::ByregotsBlessing
                    if (in_byregot_window
                        || state.quality.saturating_add(q_gain) >= spec.max_quality)
                        && state.buffs.great_strides > 0 =>
                {
                    w *= 8.0;
                }
                ExpertAction::PreciseTouch
                    if state.durability > 10
                        && !in_byregot_window
                        && (state.buffs.inner_quiet < 10 || state.buffs.innovation > 0) =>
                {
                    w *= 6.0;
                }
                ExpertAction::TricksOfTheTrade if state.cp >= spec.max_cp => {
                    // 满蓝状态下秘诀只能回 +0 CP，压低先验杜绝空挥
                    w *= 0.02;
                }
                ExpertAction::TricksOfTheTrade if state.cp.saturating_add(15) <= spec.max_cp => {
                    w *= if state.buffs.inner_quiet >= 10 && state.buffs.innovation == 0 {
                        7.0
                    } else {
                        4.8
                    };
                }
                ExpertAction::IntensiveSynthesis
                    if !progress_ready
                        && state.buffs.innovation == 0
                        && (state.buffs.veneration > 0 || state.buffs.muscle_memory > 0) =>
                {
                    w *= 4.5;
                }
                _ => {}
            },
            CraftCondition::GoodOmen => match act {
                ExpertAction::GreatStrides
                    if in_byregot_window && state.buffs.great_strides == 0 =>
                {
                    w *= 8.5;
                }
                ExpertAction::Innovation
                    if state.buffs.innovation == 0
                        && (progress_ready || state.buffs.inner_quiet >= 2) =>
                {
                    w *= 5.0;
                }
                ExpertAction::TrainedPerfection if !in_byregot_window => w *= 3.5,
                ExpertAction::Observe if !in_byregot_window => w *= 2.6,
                ExpertAction::Veneration
                    if !progress_ready && need_major_prog && state.buffs.veneration == 0 =>
                {
                    w *= 3.0;
                }
                _ => {}
            },
            _ => {}
        }

        // 低耐久应急保护（dur <= 15 且缺失耐久 >= 30 且无持续掌握托底或 dur <= 10）：
        // 压低所有仍会消耗耐久的非收尾动作，确保先修耐/续航再行动，避免落入 dur <= 10 高危区。
        if low_dur_emergency
            && has_recovery
            && missing_dur >= 30
            && (state.durability <= 10 || state.buffs.manipulation <= 1)
            && d_cost > 0
        {
            w *= 0.12;
        }

        raw.push((act, w.max(0.005)));
    }

    let sum: f32 = raw.iter().map(|(_, w)| *w).sum();
    if sum > 0.0 {
        for (_, w) in &mut raw {
            *w /= sum;
        }
    }
    raw
}

// ═══════════════════════════════════════════════════════════
// 零堆分配高速高难专家 Rollout 策略（进展留一线 → 叠满内静 → 续航提品 → 阔步比尔格 → 作业完工）
// ═══════════════════════════════════════════════════════════

/// 检查动作在 rollout 中是否安全合法（合法、不即刻炸炉、且不触发过早低品完工）
#[inline]
fn rollout_action_ok(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    act: ExpertAction,
    allow_finish: bool,
) -> bool {
    if !ExpertSim::is_legal(state, spec, act) {
        return false;
    }
    let p_gain = ExpertSim::progress_gain(state, spec, act);
    let is_det = ExpertSim::success_rate(state, act) >= 100;
    let would_finish = state.buffs.final_appraisal == 0
        && is_det
        && p_gain > 0
        && state.progress.saturating_add(p_gain) >= spec.max_progress;
    let d_cost = ExpertSim::durability_cost(state, act);
    if d_cost > 0 && d_cost >= state.durability && !would_finish {
        return false;
    }
    if would_finish && !allow_finish {
        let q_gain = ExpertSim::quality_gain(state, spec, act);
        if state.quality.saturating_add(q_gain) < spec.max_quality {
            return false;
        }
    }
    true
}

/// 辅助：检查执行该动作（按白球）后是否仍能留足确定性收尾空间
#[inline]
fn rollout_keeps_finishable(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    act: ExpertAction,
) -> bool {
    let Some(out) = ExpertSim::apply_step(state, spec, act, true, CraftCondition::Normal) else {
        return false;
    };
    if out.next_state.is_broken(spec) {
        return false;
    }
    if !can_finish_deterministically(&out.next_state, spec) {
        return false;
    }
    if act.success_rate(state.condition) < 100
        && let Some(fail_out) =
            ExpertSim::apply_step(state, spec, act, false, CraftCondition::Normal)
        && (fail_out.next_state.is_broken(spec)
            || !can_finish_deterministically(&fail_out.next_state, spec))
    {
        return false;
    }
    true
}

fn pick_finish_progress_action(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
) -> Option<ExpertAction> {
    let prog_rem = spec.max_progress.saturating_sub(state.progress);
    let (p_basic, p_careful, p_ground) = base_normal_synth_potencies(spec);
    let p_best_det = p_ground.max(p_careful).max(p_basic);

    // 1. 尝试一步直接完工（优先 0 CP 制作 -> 稳手必中高速 -> 模范 -> 集中 -> 坯料 -> 俭约制作；最终确认激活时无法一步完工）
    if state.buffs.final_appraisal == 0 {
        for act in [
            ExpertAction::BasicSynthesis,
            ExpertAction::RapidSynthesis,
            ExpertAction::CarefulSynthesis,
            ExpertAction::IntensiveSynthesis,
            ExpertAction::PrudentSynthesis,
            ExpertAction::Groundwork,
        ] {
            if ExpertSim::is_legal(state, spec, act)
                && ExpertSim::success_rate(state, act) >= 100
                && state
                    .progress
                    .saturating_add(ExpertSim::progress_gain(state, spec, act))
                    >= spec.max_progress
            {
                return Some(act);
            }
        }
    }

    // 2. 耐久极低（<= 15）且一步确定性完不了工：优先修耐久再推进展，绝不低耐硬赌高速制作！
    if state.durability <= 15 {
        let missing_dur = spec.max_durability.saturating_sub(state.durability);
        if missing_dur >= 30 && ExpertSim::is_legal(state, spec, ExpertAction::ImmaculateMend) {
            return Some(ExpertAction::ImmaculateMend);
        }
        if missing_dur >= 20 && ExpertSim::is_legal(state, spec, ExpertAction::MasterMend) {
            return Some(ExpertAction::MasterMend);
        }
        if state.durability > 10
            && state.buffs.manipulation == 0
            && ExpertSim::is_legal(state, spec, ExpertAction::Manipulation)
        {
            return Some(ExpertAction::Manipulation);
        }
        if ExpertSim::is_legal(state, spec, ExpertAction::TrainedPerfection) {
            return Some(ExpertAction::TrainedPerfection);
        }
    }

    // 3. 剩余进展大时补崇敬再推
    if state.buffs.veneration == 0
        && prog_rem > p_best_det
        && ExpertSim::is_legal(state, spec, ExpertAction::Veneration)
        && state.cp >= 18
    {
        return Some(ExpertAction::Veneration);
    }

    // 3.5 高耐久（>= 25）且 CP 不足以纯靠确定性技能推完大额进展时，在高耐缓冲期安全尝试 0 CP 高速制作
    let max_basic_total = p_basic.saturating_mul(u32::from(state.durability.div_ceil(10)));
    if state.durability >= 25
        && prog_rem > max_basic_total
        && state.cp < 18
        && rollout_action_ok(state, spec, ExpertAction::RapidSynthesis, true)
    {
        return Some(ExpertAction::RapidSynthesis);
    }

    for act in [
        ExpertAction::IntensiveSynthesis,
        ExpertAction::Groundwork,
        ExpertAction::CarefulSynthesis,
        ExpertAction::PrudentSynthesis,
        ExpertAction::BasicSynthesis,
        ExpertAction::RapidSynthesis,
    ] {
        if act == ExpertAction::RapidSynthesis && state.durability <= 15 {
            continue;
        }
        if rollout_action_ok(state, spec, act, true) {
            if act == ExpertAction::Groundwork
                && ExpertSim::durability_cost(state, act) > state.durability
            {
                continue;
            }
            return Some(act);
        }
    }
    // 终极兜底：完全无蓝修耐且无确定性动作可用时才允许最后尝试剩余合法动作
    [
        ExpertAction::CarefulSynthesis,
        ExpertAction::BasicSynthesis,
        ExpertAction::RapidSynthesis,
    ]
    .into_iter()
    .find(|&act| ExpertSim::is_legal(state, spec, act))
}

/// 零堆分配高难专家 Rollout 策略（含轻量随机扰动以平滑期望估计）
fn pick_expert_rollout_action(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    rng: &mut FastRng,
) -> Option<ExpertAction> {
    let prog_rem = spec.max_progress.saturating_sub(state.progress);
    let qual_rem = spec.max_quality.saturating_sub(state.quality);
    let (p_basic, p_careful, p_ground) = base_normal_synth_potencies(spec);
    let p_best_10dur = p_careful.max(p_basic);
    let p_best_det = p_ground.max(p_best_10dur);
    let cond = state.condition;
    let missing_dur = spec.max_durability.saturating_sub(state.durability);

    // 0. 开炉第 1 步
    if state.step == 1 {
        if spec.max_progress >= 5000 && ExpertSim::is_legal(state, spec, ExpertAction::MuscleMemory)
        {
            if rng.next_f32() < 0.85 || !ExpertSim::is_legal(state, spec, ExpertAction::Reflect) {
                return Some(ExpertAction::MuscleMemory);
            }
            return Some(ExpertAction::Reflect);
        }
        if ExpertSim::is_legal(state, spec, ExpertAction::Reflect) {
            return Some(ExpertAction::Reflect);
        }
    }

    // 1. 品质已满 -> 立即收尾完工
    if qual_rem == 0 {
        return pick_finish_progress_action(state, spec);
    }

    // 2. 检查是否还能继续安全推品质；若资源枯竭则保底收尾完工
    if !has_safe_quality_continuation(state, spec) {
        return pick_finish_progress_action(state, spec);
    }

    let res = compute_finish_reserve(state, spec);
    let progress_ready = prog_rem <= p_best_10dur
        || (prog_rem <= p_best_det
            && state.buffs.veneration == 0
            && state.buffs.muscle_memory == 0);
    let in_byregot = should_enter_byregot_finisher(state, spec);

    // 3. 紧急耐久保护（防止后续断耐炸炉：dur <= 10 无视掌握层数立即修耐，dur <= 15 优先回耐）
    if state.durability <= 15 && !in_byregot {
        let urgent_break = state.durability <= 10;
        if missing_dur >= 30
            && (urgent_break || state.buffs.manipulation <= 1)
            && rollout_action_ok(state, spec, ExpertAction::ImmaculateMend, false)
            && (urgent_break
                || state.cp >= ExpertSim::cp_cost(state, ExpertAction::ImmaculateMend) + 20)
        {
            return Some(ExpertAction::ImmaculateMend);
        }
        if (urgent_break || state.buffs.manipulation == 0)
            && missing_dur >= 20
            && rollout_action_ok(state, spec, ExpertAction::MasterMend, false)
            && (urgent_break
                || state.cp >= ExpertSim::cp_cost(state, ExpertAction::MasterMend) + 20)
        {
            return Some(ExpertAction::MasterMend);
        }
        if state.buffs.manipulation == 0
            && state.durability > 10
            && rollout_action_ok(state, spec, ExpertAction::Manipulation, false)
            && state.cp >= ExpertSim::cp_cost(state, ExpertAction::Manipulation) + 40
        {
            return Some(ExpertAction::Manipulation);
        }
        if rollout_action_ok(state, spec, ExpertAction::TrainedPerfection, false) {
            return Some(ExpertAction::TrainedPerfection);
        }
    }

    // 4. 顶级状态球跨阶段优先（高效掌握/巧夺天工、长持续掌握）
    if !in_byregot {
        if cond == CraftCondition::Pliant {
            if state.buffs.manipulation <= 1
                && state.cp >= res.min_cp + 160
                && rollout_action_ok(state, spec, ExpertAction::Manipulation, false)
            {
                return Some(ExpertAction::Manipulation);
            }
            if missing_dur >= 35
                && state.buffs.manipulation <= 1
                && state.cp >= res.min_cp + 140
                && rollout_action_ok(state, spec, ExpertAction::ImmaculateMend, false)
            {
                return Some(ExpertAction::ImmaculateMend);
            }
        }
        if cond == CraftCondition::Primed
            && state.buffs.manipulation <= 1
            && state.durability >= 15
            && state.cp >= res.min_cp + 220
            && rollout_action_ok(state, spec, ExpertAction::Manipulation, false)
        {
            return Some(ExpertAction::Manipulation);
        }
    }

    // 5. 进展留一线阶段（推到 prog_rem <= p_careful 且绝不提前完工）
    if !progress_ready && state.buffs.innovation == 0 && state.buffs.great_strides == 0 {
        // 进展期遇红球：优先秘诀/集中加工/集中制作
        if matches!(cond, CraftCondition::Good | CraftCondition::Excellent) {
            if (state.buffs.muscle_memory > 0 || state.buffs.veneration > 0)
                && rollout_action_ok(state, spec, ExpertAction::IntensiveSynthesis, false)
                && rollout_keeps_finishable(state, spec, ExpertAction::IntensiveSynthesis)
            {
                return Some(ExpertAction::IntensiveSynthesis);
            }
            if state.buffs.inner_quiet < 10
                && state.durability > 15
                && rollout_action_ok(state, spec, ExpertAction::PreciseTouch, false)
                && rollout_keeps_finishable(state, spec, ExpertAction::PreciseTouch)
            {
                return Some(ExpertAction::PreciseTouch);
            }
            if state.cp + 20 <= spec.max_cp
                && rollout_action_ok(state, spec, ExpertAction::TricksOfTheTrade, false)
            {
                return Some(ExpertAction::TricksOfTheTrade);
            }
        }

        // 坚信或大额进展期开崇敬
        if state.buffs.veneration == 0
            && prog_rem > p_best_det
            && state.cp >= res.min_cp + 60
            && rollout_action_ok(state, spec, ExpertAction::Veneration, false)
        {
            return Some(ExpertAction::Veneration);
        }

        // 坚信/崇敬下高效推进展（严格保证不提前完工且绝不低耐久赌高速制作）
        if state.buffs.muscle_memory > 0 || state.buffs.veneration > 0 {
            if state.durability > 15
                && (cond == CraftCondition::Centered
                    || cond == CraftCondition::Malleable
                    || prog_rem > p_best_det * 3)
                && rollout_action_ok(state, spec, ExpertAction::RapidSynthesis, false)
                && rollout_keeps_finishable(state, spec, ExpertAction::RapidSynthesis)
            {
                return Some(ExpertAction::RapidSynthesis);
            }
            if rollout_action_ok(state, spec, ExpertAction::Groundwork, false)
                && ExpertSim::durability_cost(state, ExpertAction::Groundwork) <= state.durability
                && rollout_keeps_finishable(state, spec, ExpertAction::Groundwork)
            {
                return Some(ExpertAction::Groundwork);
            }
            if rollout_action_ok(state, spec, ExpertAction::CarefulSynthesis, false)
                && rollout_keeps_finishable(state, spec, ExpertAction::CarefulSynthesis)
            {
                return Some(ExpertAction::CarefulSynthesis);
            }
            if spec.job_level < ExpertAction::CarefulSynthesis.level_requirement()
                && rollout_action_ok(state, spec, ExpertAction::BasicSynthesis, false)
                && rollout_keeps_finishable(state, spec, ExpertAction::BasicSynthesis)
            {
                return Some(ExpertAction::BasicSynthesis);
            }
        }
    }

    // 6. 阔步 + 改革 + 比尔格收尾品质窗口
    if in_byregot {
        // 先看当前一发比尔格是否已直接满品或阔步+改革均齐备
        if state.buffs.great_strides > 0 {
            if state.buffs.innovation == 0
                && rollout_action_ok(state, spec, ExpertAction::QuickInnovation, false)
            {
                return Some(ExpertAction::QuickInnovation);
            }
            if state.buffs.innovation == 0
                && state.buffs.great_strides >= 2
                && state.cp >= res.min_cp + 42
                && rollout_action_ok(state, spec, ExpertAction::Innovation, false)
            {
                return Some(ExpertAction::Innovation);
            }
            // 白球且有设计变动且当前比尔格未直接满品：0 耗摸红球
            if cond == CraftCondition::Normal
                && state.buffs.careful_observation_charges > 0
                && state.quality.saturating_add(ExpertSim::quality_gain(
                    state,
                    spec,
                    ExpertAction::ByregotsBlessing,
                )) < spec.max_quality
                && rollout_action_ok(state, spec, ExpertAction::CarefulObservation, false)
            {
                return Some(ExpertAction::CarefulObservation);
            }
            if rollout_action_ok(state, spec, ExpertAction::ByregotsBlessing, false)
                && rollout_keeps_finishable(state, spec, ExpertAction::ByregotsBlessing)
            {
                return Some(ExpertAction::ByregotsBlessing);
            }
        } else {
            // 良兆直接开阔步 -> 下回合必红球打比尔格！
            if cond == CraftCondition::GoodOmen
                && state.cp >= res.min_cp + 56
                && rollout_action_ok(state, spec, ExpertAction::GreatStrides, false)
            {
                return Some(ExpertAction::GreatStrides);
            }
            // 先保证有改革再开阔步
            if state.buffs.innovation == 0 {
                if state.cp >= res.min_cp + 74
                    && rollout_action_ok(state, spec, ExpertAction::Innovation, false)
                {
                    return Some(ExpertAction::Innovation);
                }
                if rollout_action_ok(state, spec, ExpertAction::QuickInnovation, false) {
                    return Some(ExpertAction::QuickInnovation);
                }
            }
            if state.cp >= res.min_cp + 56
                && rollout_action_ok(state, spec, ExpertAction::GreatStrides, false)
            {
                return Some(ExpertAction::GreatStrides);
            }
            if rollout_action_ok(state, spec, ExpertAction::ByregotsBlessing, false)
                && rollout_keeps_finishable(state, spec, ExpertAction::ByregotsBlessing)
            {
                return Some(ExpertAction::ByregotsBlessing);
            }
        }
    }

    // 7. 品质推进主循环（续航 + 改革 + 叠内静至 10 + 满内静高性价比提品）
    // 7a. 绝技激活时：先确保改革，再白嫖 0 耐久坯料加工！
    if state.buffs.trained_perfection_active {
        if state.buffs.innovation == 0
            && state.cp >= res.min_cp + 58
            && rollout_action_ok(state, spec, ExpertAction::Innovation, false)
        {
            return Some(ExpertAction::Innovation);
        }
        if rollout_action_ok(state, spec, ExpertAction::PreparatoryTouch, false)
            && rollout_keeps_finishable(state, spec, ExpertAction::PreparatoryTouch)
        {
            return Some(ExpertAction::PreparatoryTouch);
        }
    }

    // 7b. 状态球特化动作
    match cond {
        CraftCondition::Good | CraftCondition::Excellent => {
            if state.buffs.inner_quiet < 10
                && state.durability > 15
                && rollout_action_ok(state, spec, ExpertAction::PreciseTouch, false)
                && rollout_keeps_finishable(state, spec, ExpertAction::PreciseTouch)
            {
                return Some(ExpertAction::PreciseTouch);
            }
            if state.buffs.innovation > 0
                && state.durability > 15
                && state.cp >= res.min_cp + 80
                && rollout_action_ok(state, spec, ExpertAction::PreciseTouch, false)
                && rollout_keeps_finishable(state, spec, ExpertAction::PreciseTouch)
                && rng.next_f32() < 0.70
            {
                return Some(ExpertAction::PreciseTouch);
            }
            if state.cp + 15 <= spec.max_cp
                && rollout_action_ok(state, spec, ExpertAction::TricksOfTheTrade, false)
            {
                return Some(ExpertAction::TricksOfTheTrade);
            }
            if rollout_action_ok(state, spec, ExpertAction::PreciseTouch, false)
                && rollout_keeps_finishable(state, spec, ExpertAction::PreciseTouch)
            {
                return Some(ExpertAction::PreciseTouch);
            }
        }
        CraftCondition::Pliant => {
            if state.buffs.waste_not == 0
                && state.buffs.manipulation == 0
                && state.cp >= res.min_cp + 220
                && rollout_action_ok(state, spec, ExpertAction::WasteNot2, false)
            {
                return Some(ExpertAction::WasteNot2);
            }
            if state.durability
                > ExpertSim::durability_cost(state, ExpertAction::PreparatoryTouch) + 5
                && rollout_action_ok(state, spec, ExpertAction::PreparatoryTouch, false)
                && rollout_keeps_finishable(state, spec, ExpertAction::PreparatoryTouch)
            {
                return Some(ExpertAction::PreparatoryTouch);
            }
        }
        CraftCondition::Primed => {
            if state.buffs.innovation <= 1
                && state.cp >= res.min_cp + 100
                && rollout_action_ok(state, spec, ExpertAction::Innovation, false)
            {
                return Some(ExpertAction::Innovation);
            }
        }
        CraftCondition::Centered => {
            if state.buffs.expedience
                && rollout_action_ok(state, spec, ExpertAction::DaringTouch, false)
                && rollout_keeps_finishable(state, spec, ExpertAction::DaringTouch)
            {
                return Some(ExpertAction::DaringTouch);
            }
            if state.buffs.combo == ExpertCombo::None
                && rollout_action_ok(state, spec, ExpertAction::HastyTouch, false)
                && rollout_keeps_finishable(state, spec, ExpertAction::HastyTouch)
            {
                return Some(ExpertAction::HastyTouch);
            }
        }
        CraftCondition::Sturdy | CraftCondition::Robust => {
            if state.buffs.expedience
                && state.durability
                    > ExpertSim::durability_cost(state, ExpertAction::DaringTouch) + 5
                && rollout_action_ok(state, spec, ExpertAction::DaringTouch, false)
                && rollout_keeps_finishable(state, spec, ExpertAction::DaringTouch)
            {
                return Some(ExpertAction::DaringTouch);
            }
            if state.buffs.combo == ExpertCombo::None
                && state.durability > 15
                && rollout_action_ok(state, spec, ExpertAction::HastyTouch, false)
                && rollout_keeps_finishable(state, spec, ExpertAction::HastyTouch)
            {
                return Some(ExpertAction::HastyTouch);
            }
            if state.buffs.innovation > 0
                && state.cp >= res.min_cp + 220
                && rollout_action_ok(state, spec, ExpertAction::PreparatoryTouch, false)
                && rollout_keeps_finishable(state, spec, ExpertAction::PreparatoryTouch)
            {
                return Some(ExpertAction::PreparatoryTouch);
            }
        }
        CraftCondition::GoodOmen => {
            if state.buffs.innovation == 0
                && state.cp >= res.min_cp + 80
                && rollout_action_ok(state, spec, ExpertAction::Innovation, false)
            {
                return Some(ExpertAction::Innovation);
            }
            if state.buffs.trained_perfection_available
                && state.cp >= res.min_cp + 96
                && rollout_action_ok(state, spec, ExpertAction::TrainedPerfection, false)
            {
                return Some(ExpertAction::TrainedPerfection);
            }
        }
        _ => {}
    }

    // 7c. 常规续航（保持掌握覆盖、在合适耐久用巧夺天工）
    if state.buffs.manipulation == 0
        && state.buffs.innovation == 0
        && state.durability >= 15
        && state.cp >= res.min_cp + 240
        && rollout_action_ok(state, spec, ExpertAction::Manipulation, false)
    {
        return Some(ExpertAction::Manipulation);
    }
    if missing_dur >= 40
        && state.buffs.manipulation <= 1
        && state.cp >= res.min_cp + 220
        && rollout_action_ok(state, spec, ExpertAction::ImmaculateMend, false)
    {
        return Some(ExpertAction::ImmaculateMend);
    }

    // 7d. 保持改革覆盖
    if state.buffs.innovation == 0
        && (state.buffs.inner_quiet >= 2 || state.cp >= res.min_cp + 140)
        && state.cp >= res.min_cp + 80
        && rollout_action_ok(state, spec, ExpertAction::Innovation, false)
    {
        return Some(ExpertAction::Innovation);
    }

    // 7e. 改革下用绝技白嫖一次坯料加工
    if state.buffs.trained_perfection_available
        && state.buffs.innovation >= 2
        && state.cp >= res.min_cp + 96
        && rollout_action_ok(state, spec, ExpertAction::TrainedPerfection, false)
    {
        return Some(ExpertAction::TrainedPerfection);
    }

    // 7e-2. 挂着「冒进预备」且处于改革省蓝/高内静区间时，优先打出 0 CP 150% 品质的「冒进」
    if state.buffs.expedience
        && ((state.buffs.innovation > 0 && state.buffs.inner_quiet >= 8)
            || state.cp < res.min_cp + 160)
        && state.durability > ExpertSim::durability_cost(state, ExpertAction::DaringTouch) + 5
        && rollout_action_ok(state, spec, ExpertAction::DaringTouch, false)
        && rollout_keeps_finishable(state, spec, ExpertAction::DaringTouch)
    {
        return Some(ExpertAction::DaringTouch);
    }

    // 7f. 高性价比连击与加工动作
    if state.buffs.combo == ExpertCombo::StandardTouch
        && rollout_action_ok(state, spec, ExpertAction::AdvancedTouch, false)
        && rollout_keeps_finishable(state, spec, ExpertAction::AdvancedTouch)
    {
        return Some(ExpertAction::AdvancedTouch);
    }
    if state.buffs.combo == ExpertCombo::BasicTouch {
        if state.buffs.inner_quiet <= 8
            && state.cp >= res.min_cp + 80
            && rollout_action_ok(state, spec, ExpertAction::RefinedTouch, false)
            && rollout_keeps_finishable(state, spec, ExpertAction::RefinedTouch)
        {
            return Some(ExpertAction::RefinedTouch);
        }
        if rollout_action_ok(state, spec, ExpertAction::StandardTouch, false)
            && rollout_keeps_finishable(state, spec, ExpertAction::StandardTouch)
        {
            return Some(ExpertAction::StandardTouch);
        }
    }

    // 满内静且耐久紧时用 0 耐久工匠的神技
    if state.buffs.inner_quiet >= 10
        && state.durability <= 15
        && state.cp >= res.min_cp + 88
        && rollout_action_ok(state, spec, ExpertAction::TrainedFinesse, false)
        && rollout_keeps_finishable(state, spec, ExpertAction::TrainedFinesse)
    {
        return Some(ExpertAction::TrainedFinesse);
    }

    // 耐久偏低且无俭约时用 5 耐久俭约加工
    if state.buffs.waste_not == 0
        && state.durability <= 20
        && state.cp >= res.min_cp + 81
        && rollout_action_ok(state, spec, ExpertAction::PrudentTouch, false)
        && rollout_keeps_finishable(state, spec, ExpertAction::PrudentTouch)
    {
        return Some(ExpertAction::PrudentTouch);
    }

    // 改革+高内静下若进展还差 1 个模范以上，可用精密制作一石二鸟同步推品+落入单步作业收尾区
    if prog_rem > p_best_10dur
        && state.buffs.innovation > 0
        && state.buffs.inner_quiet >= 6
        && state.cp >= res.min_cp + 110
        && rollout_action_ok(state, spec, ExpertAction::DelicateSynthesis, false)
        && rollout_keeps_finishable(state, spec, ExpertAction::DelicateSynthesis)
    {
        return Some(ExpertAction::DelicateSynthesis);
    }

    // 标准 1-2-3 连击起手（54 CP 换 375% 品质，极高 CP 效率）
    if state.cp >= res.min_cp + 74
        && rollout_action_ok(state, spec, ExpertAction::BasicTouch, false)
        && rollout_keeps_finishable(state, spec, ExpertAction::BasicTouch)
    {
        return Some(ExpertAction::BasicTouch);
    }

    // 剩余少量 CP / 耐久时继续安全榨干最后品质
    for act in [
        ExpertAction::TrainedFinesse,
        ExpertAction::PrudentTouch,
        ExpertAction::BasicTouch,
        ExpertAction::DaringTouch,
        ExpertAction::HastyTouch,
        ExpertAction::ByregotsBlessing,
    ] {
        if rollout_action_ok(state, spec, act, false) && rollout_keeps_finishable(state, spec, act)
        {
            return Some(act);
        }
    }

    // 实在无安全提品动作，转入确定性收尾
    pick_finish_progress_action(state, spec)
}

fn expected_immediate_deltas(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    action: ExpertAction,
) -> (i32, i32) {
    let Some(out) = ExpertSim::apply_step(state, spec, action, true, CraftCondition::Normal) else {
        return (0, 0);
    };
    let dcp = i32::from(out.next_state.cp) - i32::from(state.cp);
    let ddur = i32::from(out.next_state.durability) - i32::from(state.durability);
    (dcp, ddur)
}

fn classify_strategy_tag_with_ctx(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    action: ExpertAction,
    safe_continuation: bool,
) -> &'static str {
    if state.step == 1 {
        return match action {
            ExpertAction::MuscleMemory => "坚信起手",
            ExpertAction::Reflect => "闲静起手",
            _ => "开炉铺垫",
        };
    }

    if is_instant_break(state, spec, action) {
        return "危险:耐久归零炸炉";
    }
    if is_rng_lethal_gamble(state, spec, action) {
        return "危险:失败即炸炉";
    }
    if is_low_dur_rng_hazard(state, action) {
        return "警告:低耐赌命";
    }

    let p_gain = ExpertSim::progress_gain(state, spec, action);
    let q_gain = ExpertSim::quality_gain(state, spec, action);
    if state.buffs.final_appraisal == 0
        && ExpertSim::success_rate(state, action) >= 100
        && p_gain > 0
        && state.progress.saturating_add(p_gain) >= spec.max_progress
    {
        let final_q = state.quality.saturating_add(q_gain);
        if final_q >= spec.max_quality {
            return "满品收尾";
        }
        if safe_continuation && final_q * 10 < spec.max_quality * 8 {
            return "警告:低品提前完工";
        }
        if safe_continuation {
            return "警告:提前完工";
        }
        return "保底完工";
    }

    match state.condition {
        CraftCondition::Pliant => "高效省蓝",
        CraftCondition::Primed => "长持续续Buff",
        CraftCondition::GoodOmen => "好兆头预铺",
        CraftCondition::Centered if action == ExpertAction::RapidSynthesis => "安定赌高速",
        CraftCondition::Centered
            if matches!(action, ExpertAction::HastyTouch | ExpertAction::DaringTouch) =>
        {
            "安定搏加工"
        }
        CraftCondition::Malleable if action.is_progress_action() => "大进展推进",
        CraftCondition::Sturdy if ExpertSim::base_durability_cost(action) >= 10 => "结实省耐",
        CraftCondition::Robust if ExpertSim::base_durability_cost(action) >= 10 => "强韧省耐",
        CraftCondition::Robust => "强韧连结实",
        CraftCondition::Good | CraftCondition::Excellent => match action {
            ExpertAction::TricksOfTheTrade => "秘诀回蓝",
            ExpertAction::PreciseTouch => "红球集中提品",
            ExpertAction::ByregotsBlessing => "红球比尔格爆发",
            ExpertAction::IntensiveSynthesis => "红球集中推进",
            _ => "抓红球收益",
        },
        _ => match action {
            ExpertAction::ByregotsBlessing => "比尔格爆发",
            ExpertAction::ImmaculateMend
            | ExpertAction::MasterMend
            | ExpertAction::Manipulation => "续航回耐",
            ExpertAction::Veneration | ExpertAction::Innovation | ExpertAction::GreatStrides => {
                "增益铺垫"
            }
            ExpertAction::StellarSteadyHand => "稳手必中",
            ExpertAction::WasteNot | ExpertAction::WasteNot2 | ExpertAction::TrainedPerfection => {
                "省耐保护"
            }
            a if a.is_progress_action() => "稳健推进",
            a if a.is_quality_action() => "稳健提品",
            _ => "节奏调整",
        },
    }
}

/// 零外部依赖极速 SplitMix64 伪随机数生成器（确定性可复现）
struct FastRng {
    state: u64,
}

impl FastRng {
    fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
        }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / ((1u32 << 24) as f32))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::icxv::{
        BackboneId, BlockParams, HeadKind, HeadSpec, HeadSpecEntry, HeadTransform,
        ICXV_ABI_VERSION_V1, ICXV_DEFAULT_FEATURE_MASK_HI, ICXV_DEFAULT_FEATURE_MASK_LO,
        ICXV_FLAG_HAS_HEAD_ACT, ICXV_HEADER_SIZE, IcxvCheckpoint, IcxvHeader, IcxvWeights,
        LayerNormParams, LinearParams, WeightDtype, canonical_action_table_v1,
        canonical_feature_schema_v1,
    };
    use crate::neural::UtilityWeights;
    use craft_sim::{ConditionWeights, RecipeMatchSource};

    fn make_zero_icxv_evaluator(hidden: usize, num_blocks: usize) -> Arc<MlpPolicyValueEvaluator> {
        let f_dim = crate::features_v1::ICXV_FEATURE_DIM_V1;
        let num_actions = RL_NUM_ACTIONS;
        let head_spec = HeadSpec {
            entries: vec![
                HeadSpecEntry {
                    head_kind: HeadKind::URaw,
                    offset: 0,
                    dim: 1,
                    transform: HeadTransform::Sigmoid,
                    flags: 1,
                    range_min: 0.0,
                    range_max: 1.0,
                },
                HeadSpecEntry {
                    head_kind: HeadKind::ESteps,
                    offset: 1,
                    dim: 1,
                    transform: HeadTransform::Sigmoid,
                    flags: 1,
                    range_min: 0.0,
                    range_max: 80.0,
                },
                HeadSpecEntry {
                    head_kind: HeadKind::PComp,
                    offset: 2,
                    dim: 1,
                    transform: HeadTransform::Sigmoid,
                    flags: 1,
                    range_min: 0.0,
                    range_max: 1.0,
                },
                HeadSpecEntry {
                    head_kind: HeadKind::PFull,
                    offset: 3,
                    dim: 1,
                    transform: HeadTransform::Sigmoid,
                    flags: 1,
                    range_min: 0.0,
                    range_max: 1.0,
                },
                HeadSpecEntry {
                    head_kind: HeadKind::EQualityRatio,
                    offset: 4,
                    dim: 1,
                    transform: HeadTransform::Sigmoid,
                    flags: 1,
                    range_min: 0.0,
                    range_max: 1.0,
                },
                HeadSpecEntry {
                    head_kind: HeadKind::PTier1,
                    offset: 5,
                    dim: 1,
                    transform: HeadTransform::Sigmoid,
                    flags: 1,
                    range_min: 0.0,
                    range_max: 1.0,
                },
                HeadSpecEntry {
                    head_kind: HeadKind::PTier2,
                    offset: 6,
                    dim: 1,
                    transform: HeadTransform::Sigmoid,
                    flags: 1,
                    range_min: 0.0,
                    range_max: 1.0,
                },
                HeadSpecEntry {
                    head_kind: HeadKind::PTier3,
                    offset: 7,
                    dim: 1,
                    transform: HeadTransform::Sigmoid,
                    flags: 1,
                    range_min: 0.0,
                    range_max: 1.0,
                },
            ],
        };
        let ckpt = IcxvCheckpoint {
            header: IcxvHeader {
                abi_version: ICXV_ABI_VERSION_V1,
                header_size: ICXV_HEADER_SIZE as u16,
                tlv_count: 3,
                flags: ICXV_FLAG_HAS_HEAD_ACT,
                weight_dtype: WeightDtype::Fp32,
                backbone_id: BackboneId::PreLnSilu,
                reserved0: 0,
                feature_dim: f_dim as u16,
                hidden_dim: hidden as u16,
                ff_dim: hidden as u16,
                num_blocks: num_blocks as u16,
                num_actions: num_actions as u16,
                num_value_logits: 8,
                reserved1: 0,
                feature_mask_lo: ICXV_DEFAULT_FEATURE_MASK_LO,
                feature_mask_hi: ICXV_DEFAULT_FEATURE_MASK_HI,
                tensor_offset: 0,
                tensor_bytes: 0,
            },
            action_table: canonical_action_table_v1(),
            feature_schema: canonical_feature_schema_v1(),
            head_spec,
            film_spec: None,
            metadata_json: None,
            weights: IcxvWeights {
                stem: LinearParams::zeros(hidden, f_dim),
                film: None,
                blocks: (0..num_blocks)
                    .map(|_| BlockParams::PreLnSilu {
                        ln: LayerNormParams::identity(hidden),
                        fc1: LinearParams::zeros(hidden, hidden),
                        fc2: LinearParams::zeros(hidden, hidden),
                    })
                    .collect(),
                head_ln: LayerNormParams::identity(hidden),
                policy: LinearParams::zeros(num_actions, hidden),
                value: LinearParams::zeros(8, hidden),
            },
            fnv1a_64: 0,
            sha256: [0u8; 32],
        };
        let bytes = ckpt.to_bytes().expect("serialize synthetic zero ICXV");
        Arc::new(MlpPolicyValueEvaluator::from_bytes(&bytes).expect("load synthetic zero ICXV"))
    }

    fn test_recipe_spec(max_progress: u32, max_quality: u32) -> ExpertRecipeSpec {
        let (quality_tiers, utility_weights) = if max_quality == 0 {
            ([0, 0, 0], UtilityWeights::pure_completion())
        } else {
            (
                [max_quality, max_quality, max_quality],
                UtilityWeights::hard_threshold(),
            )
        };
        ExpertRecipeSpec {
            name_cn: "BellmanUnitTest".to_string(),
            recipe_level: 776,
            max_progress,
            max_quality,
            max_durability: 60,
            base_progress: 300,
            base_quality: 300,
            req_craftsmanship: 0,
            job_level: 100,
            max_cp: 600,
            is_expert: true,
            is_collectable: false,
            manipulation_unlocked: true,
            specialist: true,
            conditions: ConditionWeights::from_entries(vec![(CraftCondition::Normal, 1.0)]),
            recipe_id: None,
            target_quality: None,
            recipe_job_level: 100,
            stellar_steady_hand_charges: 0,
            material_miracle_charges: 0,
            match_source: RecipeMatchSource::ManualPreset,
            splendorous_good_bonus: false,
            quality_tiers,
            utility_weights,
        }
    }

    fn zero_neural_evaluator() -> Arc<MlpPolicyValueEvaluator> {
        make_zero_icxv_evaluator(16, 0)
    }

    #[test]
    fn expv_v5_unbiased_additive_puct_and_auto_safety_guardrails() {
        // 1. 验证 Auto 调度单调性（0.38 -> 0.65 -> 0.92）、逆风稳健下限与文案阈值
        assert!((compute_auto_speed_pref(0.0) - 0.38).abs() < 1e-6);
        assert!((compute_auto_speed_pref(0.85) - 0.38).abs() < 1e-6);
        assert!((compute_auto_speed_pref(0.9199) - 0.38).abs() < 1e-6);
        assert!((compute_auto_speed_pref(0.92) - 0.38).abs() < 1e-6);
        assert!((compute_auto_speed_pref(0.95) - 0.515).abs() < 1e-5);
        assert!((compute_auto_speed_pref(0.98) - 0.65).abs() < 1e-5);
        assert!((compute_auto_speed_pref(0.99) - 0.785).abs() < 1e-5);
        assert!((compute_auto_speed_pref(1.0) - 0.92).abs() < 1e-6);
        assert!((compute_auto_speed_pref(f32::NAN) - 0.38).abs() < 1e-6);

        assert_eq!(SpeedPreferenceMode::Auto.stance_label_cn(0.38), "自动·求稳");
        assert_eq!(SpeedPreferenceMode::Auto.stance_label_cn(0.42), "自动·求稳");
        assert_eq!(SpeedPreferenceMode::Auto.stance_label_cn(0.55), "自动·均衡");
        assert_eq!(SpeedPreferenceMode::Auto.stance_label_cn(0.72), "自动·均衡");
        assert_eq!(SpeedPreferenceMode::Auto.stance_label_cn(0.73), "自动·提速");
        assert_eq!(SpeedPreferenceMode::Auto.stance_label_cn(0.92), "自动·提速");

        // 2. 验证根节点三段硬安全线护栏
        assert!((root_safety_floor(0.80) - 0.798).abs() < 1e-6);
        assert!((root_safety_floor(0.949) - 0.947).abs() < 1e-6);
        assert!((root_safety_floor(0.951) - 0.95).abs() < 1e-6);
        assert!((root_safety_floor(0.97) - 0.965).abs() < 1e-6);
        assert!((root_safety_floor(0.981) - 0.975).abs() < 1e-6);
        assert!((root_safety_floor(0.995) - 0.987).abs() < 1e-6);

        // 3. 验证 EXPV v5 (4 头) PUCT 回传：U_raw 完全不打折、步数常规+1 / 0工次+0
        let spec = test_recipe_spec(12000, 30000);
        let mut state = ExpertState::initial(&spec);
        state.step = 2;
        state.cp = 7;
        state.durability = 60;
        state.buffs.trained_perfection_available = false;
        state.buffs.heart_and_soul_available = true;
        state.buffs.quick_innovation_available = true;
        state.buffs.careful_observation_charges = 1;

        let v5_net = make_zero_icxv_evaluator(16, 0);
        assert!(v5_net.model().is_icxv());
        let cfg = ExpertSolverConfig {
            c_puct: 6.0,
            rl_discount_gamma: 0.5, // 对 EXPV v5 必须完全无视 gamma，严禁打折 U_raw！
            speed_preference: SpeedPreferenceMode::Manual(0.5),
            ..Default::default()
        };
        let res = run_rl_puct_worker_with_speed(
            state,
            &spec,
            v5_net.as_ref(),
            &cfg,
            0.5,
            speed_pref_to_lambda(0.5),
            Instant::now(),
            2026,
        );
        let map: HashMap<ExpertAction, RlRootActionStats> = res.edge_stats.into_iter().collect();
        // 零权重 v5 网络 sigmoid(0) = 0.5 -> U_raw = 0.5，E_steps = 0.5 * 80 = 40.0
        for zero_step in [ExpertAction::HeartAndSoul, ExpertAction::QuickInnovation] {
            let st = map.get(&zero_step).expect("0工次技能应在根边");
            let mean_u = st.value_sum / st.visits.max(1) as f64;
            let mean_steps = st.steps_sum / st.visits.max(1) as f64;
            assert!(
                (mean_u - 0.5).abs() < 1e-4,
                "v5 U_raw 不得被 gamma 打折，实际 {mean_u}"
            );
            assert!(
                mean_steps >= 40.0 - 1e-3,
                "0 工次技能首步不加步数，后续步数应 >= 40.0，实际 {mean_steps}"
            );
        }
        let obs_st = map.get(&ExpertAction::Observe).expect("Observe 应在根边");
        let obs_u = obs_st.value_sum / obs_st.visits.max(1) as f64;
        let obs_steps = obs_st.steps_sum / obs_st.visits.max(1) as f64;
        assert!(
            (obs_u - 0.5).abs() < 1e-4,
            "v5 推进步 U_raw 不得被 gamma 打折，实际 {obs_u}"
        );
        assert!(
            obs_steps >= 41.0 - 1e-3,
            "推进 1 工次的 Observe 预计剩余步数应 >= 41.0，实际 {obs_steps}"
        );
    }

    #[test]
    fn rl_discount_config_default_clamp_and_serde_compat() {
        let cfg = ExpertSolverConfig::default();
        assert!((cfg.rl_discount_gamma - 0.992).abs() < 1e-6);
        assert!((DEFAULT_RL_DISCOUNT_GAMMA - 0.992).abs() < 1e-6);

        // 旧版 JSON 缺少 rl_discount_gamma 字段时自动回落至默认值 0.992
        let legacy_json = r#"{
            "budget_ms": 120,
            "num_threads": 2,
            "c_puct": 1.25,
            "rollout_depth": 56,
            "top_k": 3,
            "seed": 42
        }"#;
        let parsed: ExpertSolverConfig =
            serde_json::from_str(legacy_json).expect("deserialize legacy config");
        assert!((parsed.rl_discount_gamma - DEFAULT_RL_DISCOUNT_GAMMA).abs() < 1e-6);

        // 自定义折扣可序列化/反序列化往返
        let custom = ExpertSolverConfig {
            rl_discount_gamma: 0.985,
            ..Default::default()
        };
        let encoded = serde_json::to_string(&custom).expect("serialize custom config");
        let decoded: ExpertSolverConfig =
            serde_json::from_str(&encoded).expect("deserialize custom config");
        assert!((decoded.rl_discount_gamma - 0.985).abs() < 1e-6);

        // 边界防御夹紧
        assert_eq!(
            effective_rl_discount_gamma(&ExpertSolverConfig {
                rl_discount_gamma: -0.5,
                ..Default::default()
            }),
            0.0
        );
        assert_eq!(
            effective_rl_discount_gamma(&ExpertSolverConfig {
                rl_discount_gamma: 1.5,
                ..Default::default()
            }),
            1.0
        );
        assert!(
            (effective_rl_discount_gamma(&ExpertSolverConfig {
                rl_discount_gamma: f32::NAN,
                ..Default::default()
            }) - DEFAULT_RL_DISCOUNT_GAMMA_V2)
                .abs()
                < 1e-6
        );

        let solver = ExpertOnlineSolver::rl_puct(zero_neural_evaluator(), Default::default())
            .with_rl_discount_gamma(0.995);
        assert!((solver.config().rl_discount_gamma - 0.995).abs() < 1e-6);
    }

    #[test]
    fn rl_step_discount_exempts_zero_step_skills_and_terminal_transitions() {
        let gamma = 0.992;
        for zero_step in [
            ExpertAction::HeartAndSoul,
            ExpertAction::QuickInnovation,
            ExpertAction::CarefulObservation,
        ] {
            assert!(!zero_step.advances_step());
            assert_eq!(rl_step_discount(zero_step, false, gamma), 1.0);
            assert_eq!(rl_step_discount(zero_step, true, gamma), 1.0);
        }

        for advancing in [
            ExpertAction::BasicSynthesis,
            ExpertAction::BasicTouch,
            ExpertAction::Innovation,
            ExpertAction::Observe,
            ExpertAction::ByregotsBlessing,
        ] {
            assert!(advancing.advances_step());
            assert!((rl_step_discount(advancing, false, gamma) - gamma).abs() < 1e-6);
            assert_eq!(rl_step_discount(advancing, true, gamma), 1.0);
        }
    }

    #[test]
    fn rl_puct_backup_preserves_unbiased_icxv_value_and_probabilities_regardless_of_gamma() {
        let spec = test_recipe_spec(12000, 30000);
        let mut state = ExpertState::initial(&spec);
        state.step = 2;
        state.cp = 7;
        state.durability = 60;
        state.buffs.heart_and_soul_available = false;
        state.buffs.quick_innovation_available = false;
        state.buffs.careful_observation_charges = 0;
        state.buffs.trained_perfection_available = false;

        let neural = zero_neural_evaluator();
        let deadline = Instant::now(); // 恰好执行 16 次确定性模拟

        let cfg_disc = ExpertSolverConfig {
            c_puct: 2.0,
            rl_discount_gamma: 0.8,
            ..Default::default()
        };
        let res_disc =
            run_rl_puct_worker(state, &spec, neural.as_ref(), &cfg_disc, deadline, 12345);
        assert_eq!(res_disc.sims, 16);

        // ICXV 采用无偏 U_raw + 显式步数成本回传：即使传入 gamma=0.8，U_raw、完工率、满品率均保持 0.5 不被折损
        let mut checked_any = false;
        for (_, st) in &res_disc.edge_stats {
            if st.visits > 0 {
                checked_any = true;
                let mean_v = st.value_sum / st.visits as f64;
                let mean_comp = st.completed_sum / st.visits as f64;
                let mean_mq = st.max_qual_sum / st.visits as f64;
                assert!(
                    (mean_v - 0.5).abs() < 1e-5,
                    "ICXV U_raw 不得被 gamma 折损，实际 {mean_v}"
                );
                assert!(
                    (mean_comp - 0.5).abs() < 1e-5,
                    "完工概率不得被 gamma 折损，实际 {mean_comp}"
                );
                assert!(
                    (mean_mq - 0.5).abs() < 1e-5,
                    "满品概率不得被 gamma 折损，实际 {mean_mq}"
                );
            }
        }
        assert!(checked_any);
    }

    #[test]
    fn rl_puct_backup_distinguishes_zero_step_skills_and_terminal_finish_steps() {
        let neural = zero_neural_evaluator();

        // 1. 0 工次技能（专心致志 / 快捷改革 / 设计变动）步数不 +1（均值 ~40.0），
        //    而推进工次技能（观察）步数 +1（均值 >= 41.0）
        let spec_mid = test_recipe_spec(12000, 30000);
        let mut mid_state = ExpertState::initial(&spec_mid);
        mid_state.step = 2;
        mid_state.cp = 7;
        mid_state.durability = 60;
        mid_state.buffs.trained_perfection_available = false;
        mid_state.buffs.heart_and_soul_available = true;
        mid_state.buffs.quick_innovation_available = true;
        mid_state.buffs.careful_observation_charges = 1;

        let cfg = ExpertSolverConfig {
            c_puct: 6.0,
            rl_discount_gamma: 0.5,
            ..Default::default()
        };
        let res_mid = run_rl_puct_worker(
            mid_state,
            &spec_mid,
            neural.as_ref(),
            &cfg,
            Instant::now(),
            99,
        );
        let mid_map: HashMap<ExpertAction, RlRootActionStats> =
            res_mid.edge_stats.into_iter().collect();

        for zero_step in [
            ExpertAction::HeartAndSoul,
            ExpertAction::QuickInnovation,
            ExpertAction::CarefulObservation,
        ] {
            let st = mid_map
                .get(&zero_step)
                .unwrap_or_else(|| panic!("缺少 0 工次技能边 {zero_step:?}"));
            assert!(st.visits >= 1, "{zero_step:?} 至少应被访问 1 次");
            let mean_v = st.value_sum / st.visits as f64;
            let mean_steps = st.steps_sum / st.visits as f64;
            assert!((mean_v - 0.5).abs() < 1e-4);
            assert!(
                mean_steps < 40.9,
                "0 工次技能 {zero_step:?} 不应额外 +1 步，实际均值={mean_steps:.4}"
            );
        }
        let obs_st = mid_map
            .get(&ExpertAction::Observe)
            .expect("Observe 应存在于根边");
        assert!(obs_st.visits >= 1);
        let obs_steps = obs_st.steps_sum / obs_st.visits as f64;
        assert!(
            obs_steps >= 41.0 - 1e-4,
            "推进工次非终局技能 Observe 步数应 >= 41.0，实际={obs_steps:.4}"
        );

        // 2. 一步满品终局转移（BasicSynthesis 直接完工）结算 R = 1.0 且 steps = 1.0；
        //    同期推进工次的拖延动作（Observe）步数远高于直接完工
        let spec_fin = test_recipe_spec(1000, 1000);
        let mut fin_state = ExpertState::initial(&spec_fin);
        fin_state.step = 10;
        fin_state.progress = 900;
        fin_state.quality = 1000;
        fin_state.durability = 20;
        fin_state.cp = 7;
        fin_state.buffs.trained_perfection_available = false;
        fin_state.buffs.heart_and_soul_available = false;
        fin_state.buffs.quick_innovation_available = false;
        fin_state.buffs.careful_observation_charges = 0;

        let res_fin = run_rl_puct_worker(
            fin_state,
            &spec_fin,
            neural.as_ref(),
            &cfg,
            Instant::now(),
            77,
        );
        let fin_map: HashMap<ExpertAction, RlRootActionStats> =
            res_fin.edge_stats.into_iter().collect();
        let basic_st = fin_map
            .get(&ExpertAction::BasicSynthesis)
            .expect("BasicSynthesis 应存在于根边");
        assert!(basic_st.visits >= 1);
        let basic_mean = basic_st.value_sum / basic_st.visits as f64;
        assert!(
            (basic_mean - 1.0).abs() < 1e-5,
            "一步满品终局边价值应严格为 1.0，不得额外折损，实际={basic_mean:.4}"
        );

        let basic_steps = basic_st.steps_sum / basic_st.visits as f64;
        assert!(
            (basic_steps - 1.0).abs() < 1e-5,
            "一步满品终局边预计步数应严格为 1.0，实际={basic_steps:.4}"
        );

        let obs_fin = fin_map
            .get(&ExpertAction::Observe)
            .expect("Observe 应存在于终局前根边");
        assert!(obs_fin.visits >= 1);
        let obs_fin_steps = obs_fin.steps_sum / obs_fin.visits as f64;
        assert!(
            obs_fin_steps > basic_steps + 0.5,
            "拖延一步的 Observe 步数应严格大于一步完工，实际={obs_fin_steps:.4} vs {basic_steps:.4}"
        );

        // 3. solve_rl_puct 命中确定性斩杀路径时直接返回满品 1.0，不折损
        let solver = ExpertOnlineSolver::rl_puct(neural, cfg);
        let out = solver.solve(&fin_state, &spec_fin);
        assert!(out.in_deterministic_kill_zone);
        assert_eq!(out.win_prob, 1.0);
        assert_eq!(out.predicted_completion_prob, 1.0);
        assert_eq!(out.predicted_max_quality_prob, 1.0);
        assert_eq!(
            out.recommendations[0].expected_quality,
            spec_fin.max_quality
        );
        assert_eq!(out.recommendations[0].max_quality_prob, 1.0);
        assert_eq!(out.recommendations[0].completion_prob, 1.0);
    }

    #[test]
    fn heuristic_mcts_worker_is_bit_identical_regardless_of_rl_discount_gamma() {
        let spec = test_recipe_spec(5000, 12000);
        let state = ExpertState::initial(&spec);
        let eval = HeuristicEvaluator;
        let deadline = Instant::now(); // 恰好执行 32 次确定性模拟

        let cfg_a = ExpertSolverConfig {
            rl_discount_gamma: 0.5,
            ..Default::default()
        };
        let cfg_b = ExpertSolverConfig {
            rl_discount_gamma: 1.0,
            ..Default::default()
        };

        let (sims_a, stats_a) = run_mcts_worker(state, &spec, &eval, &cfg_a, deadline, 2026, None);
        let (sims_b, stats_b) = run_mcts_worker(state, &spec, &eval, &cfg_b, deadline, 2026, None);

        assert_eq!(sims_a, 32);
        assert_eq!(sims_a, sims_b);
        assert_eq!(stats_a.len(), stats_b.len());
        for ((act_a, st_a), (act_b, st_b)) in stats_a.iter().zip(stats_b.iter()) {
            assert_eq!(act_a, act_b);
            assert_eq!(st_a.visits, st_b.visits);
            assert_eq!(st_a.value_sum.to_bits(), st_b.value_sum.to_bits());
            assert_eq!(st_a.quality_sum.to_bits(), st_b.quality_sum.to_bits());
            assert_eq!(st_a.completed_sum.to_bits(), st_b.completed_sum.to_bits());
            assert_eq!(st_a.max_qual_sum.to_bits(), st_b.max_qual_sum.to_bits());
        }
    }

    #[test]
    fn rl_puct_icxv_uses_gamma_0993_and_unified_terminal_reward() {
        let default_cfg = ExpertSolverConfig::default();
        assert!(
            (effective_rl_discount_gamma_for_model(&default_cfg, 1) - 0.993).abs() < 1e-6,
            "ICXV v1 默认折扣应自动匹配 0.993"
        );
        let custom_cfg = ExpertSolverConfig {
            rl_discount_gamma: 0.985,
            ..Default::default()
        };
        assert!((effective_rl_discount_gamma_for_model(&custom_cfg, 1) - 0.985).abs() < 1e-6);
        let nan_cfg = ExpertSolverConfig {
            rl_discount_gamma: f32::NAN,
            ..Default::default()
        };
        assert!((effective_rl_discount_gamma_for_model(&nan_cfg, 1) - 0.993).abs() < 1e-6);

        let eval_net = make_zero_icxv_evaluator(32, 1);
        let mut spec_hard = test_recipe_spec(1000, 10000);
        spec_hard.quality_tiers = [10000, 10000, 10000];
        spec_hard.utility_weights = UtilityWeights::hard_threshold();
        let mut half_done = ExpertState::initial(&spec_hard);
        half_done.progress = 1000;
        half_done.quality = 5000;

        let ctx_hard = RlStaticEvalContext::new(&spec_hard, &eval_net, 0.0, None);
        let eval_hard = rl_terminal_eval(&half_done, &spec_hard, &ctx_hard);
        assert_eq!(
            eval_hard.value, 0.0,
            "ICXV 硬门槛未达标终局效用应严格为 0.0"
        );

        // 多档收藏：达二档未达三档应精确返回 w_1 + w_2
        let mut spec_tier = test_recipe_spec(1000, 10000);
        spec_tier.quality_tiers = [5000, 7500, 10000];
        spec_tier.utility_weights = UtilityWeights::multi_tier(0.25, 0.30, 0.45);
        let mut tier2_done = ExpertState::initial(&spec_tier);
        tier2_done.progress = 1000;
        tier2_done.quality = 8000;
        let ctx_tier = RlStaticEvalContext::new(&spec_tier, &eval_net, 0.0, None);
        let eval_tier2 = rl_terminal_eval(&tier2_done, &spec_tier, &ctx_tier);
        assert!((eval_tier2.value - 0.55).abs() < 1e-5);
        assert_eq!(eval_tier2.completed, 1.0);
        assert_eq!(eval_tier2.max_qual, 0.0);

        // 纯完工：0 品质完工即得 1.0
        let mut spec_pure = test_recipe_spec(1000, 10000);
        spec_pure.quality_tiers = [0, 0, 0];
        spec_pure.utility_weights = UtilityWeights::pure_completion();
        let mut pure_done = ExpertState::initial(&spec_pure);
        pure_done.progress = 1000;
        pure_done.quality = 0;
        let ctx_pure = RlStaticEvalContext::new(&spec_pure, &eval_net, 0.0, None);
        let eval_pure = rl_terminal_eval(&pure_done, &spec_pure, &ctx_pure);
        assert_eq!(eval_pure.value, 1.0);
        assert_eq!(eval_pure.max_qual, 1.0);
    }

    #[test]
    fn flat_arena_puct_reuses_capacity_deterministically_for_icxv() {
        let mut spec = test_recipe_spec(5000, 12000);
        spec.stellar_steady_hand_charges = 2;
        let mut state = ExpertState::initial(&spec);
        state.step = 3;
        state.durability = 40;
        state.cp = 500;
        state.condition = CraftCondition::Centered;

        let net_icxv = make_zero_icxv_evaluator(32, 1);

        let cfg_auto = ExpertSolverConfig {
            budget_ms: 20,
            num_threads: 1,
            speed_preference: SpeedPreferenceMode::Auto,
            seed: 4242,
            ..Default::default()
        };

        let deadline = Instant::now(); // 恰好跑满 16 次模拟以校验确定性
        let r1 = run_rl_puct_worker_with_speed(
            state,
            &spec,
            net_icxv.as_ref(),
            &cfg_auto,
            0.38,
            speed_pref_to_lambda(0.38),
            deadline,
            4242,
        );
        let r2 = run_rl_puct_worker_with_speed(
            state,
            &spec,
            net_icxv.as_ref(),
            &cfg_auto,
            0.38,
            speed_pref_to_lambda(0.38),
            deadline,
            4242,
        );
        assert_eq!(r1.sims, 16);
        assert_eq!(r1.sims, r2.sims);
        assert_eq!(r1.root_visits, r2.root_visits);
        assert_eq!(r1.root_value_sum.to_bits(), r2.root_value_sum.to_bits());
        assert_eq!(r1.root_steps_sum.to_bits(), r2.root_steps_sum.to_bits());
        assert_eq!(r1.edge_stats.len(), r2.edge_stats.len());
        for ((a1, s1), (a2, s2)) in r1.edge_stats.iter().zip(r2.edge_stats.iter()) {
            assert_eq!(a1, a2);
            assert_eq!(s1.visits, s2.visits);
            assert_eq!(s1.value_sum.to_bits(), s2.value_sum.to_bits());
            assert_eq!(s1.steps_sum.to_bits(), s2.steps_sum.to_bits());
        }

        // 低耐生存硬护栏在栈上过滤中完整保留
        let mut low_dur = state;
        low_dur.durability = 5;
        low_dur.cp = 200;
        let solver = ExpertOnlineSolver::rl_puct(net_icxv, cfg_auto);
        let out = solver.solve(&low_dur, &spec);
        let top1 = out.recommendations[0].action;
        let next = ExpertSim::apply_step(&low_dur, &spec, top1, true, CraftCondition::Normal)
            .expect("apply low_dur top1");
        assert!(
            !next.next_state.is_broken(&spec),
            "平坦 Arena 栈上护栏不得推荐 dur=5 致死技能: {top1:?}"
        );
    }

    #[test]
    fn phase1a_sh_det_defaults_sigma_cap_and_unlimited_steps() {
        let sh = ShDetConfig::default();
        assert_eq!(sh.max_considered_actions, 12);
        assert_eq!(sh.interior_selection, GumbelInteriorSelection::DualPuct);

        let cfg = ExpertSolverConfig::default();
        assert_eq!(cfg.max_steps_limit, None);
        assert_eq!(cfg.collectible_goal_mode, CollectibleGoalMode::MultiTier);
        assert!(cfg.enable_tree_reuse);

        // High visit count sigma(q) must stay logarithmically capped, not explode linearly.
        let lp = [-0.5f32, -0.7];
        let pr = [0.6f32, 0.4];
        let vis_high = [10_000u32, 5_000];
        let qv = [0.95f32, 0.90];
        let mut cq = [0.0f32; 2];
        let mut sig = [0.0f32; 2];
        let mut pi = [0.0f32; 2];
        compute_completed_q_and_policy(
            &lp, &pr, &vis_high, &qv, 0.9, 50.0, 0.10, false, &mut cq, &mut sig, &mut pi,
        );
        // Max scale = (50 + 6*50) * 0.10 = 35.0 -> sigma[0] <= 35.0 * 0.95 = 33.25
        assert!(
            sig[0] <= 35.0,
            "sigma must be log-capped at high visits, got {}",
            sig[0]
        );
        assert!(sig[0] > sig[1]);
    }

    #[test]
    fn phase1a_explicit_chance_deficit_scheduling_and_dag_tree_reuse_and_compaction() {
        // Verify compact arena struct memory bounds
        assert!(std::mem::size_of::<RlChanceBranch>() <= 16);
        assert!(std::mem::size_of::<RlTtEntry>() <= 16);
        assert_eq!(RL_TT_SLOTS * std::mem::size_of::<RlTtEntry>(), 512 * 1024);

        // Deficit scheduling must visit branches proportional to p_i with O(1) discrepancy
        let mut branches = [
            RlChanceBranch {
                prob: 0.70,
                visits: 0,
                child_node: NO_RL_CHILD,
                vloss: 0,
                next_cond: CraftCondition::Normal,
                succeeded: true,
            },
            RlChanceBranch {
                prob: 0.20,
                visits: 0,
                child_node: NO_RL_CHILD,
                vloss: 0,
                next_cond: CraftCondition::Good,
                succeeded: true,
            },
            RlChanceBranch {
                prob: 0.10,
                visits: 0,
                child_node: NO_RL_CHILD,
                vloss: 0,
                next_cond: CraftCondition::Sturdy,
                succeeded: true,
            },
        ];
        let mut rng = FastRng::new(1);
        for n in 0..100u32 {
            let idx = select_chance_branch_deficit(&branches, n, &[], 0.0, 0.0, &mut rng);
            branches[idx].visits += 1;
        }
        assert_eq!(branches[0].visits, 70);
        assert_eq!(branches[1].visits, 20);
        assert_eq!(branches[2].visits, 10);

        // Cross-step tree reuse + subgraph compaction on a persistent solver instance
        let mut spec = test_recipe_spec(6000, 14000);
        spec.conditions = craft_sim::resolve_condition_weights(1523, 100, true, Some(776));
        let net_v5 = make_zero_icxv_evaluator(32, 1);
        let cfg = ExpertSolverConfig {
            budget_ms: 20,
            num_threads: 1,
            enable_tree_reuse: true,
            seed: 2026,
            ..Default::default()
        };
        let solver = ExpertOnlineSolver::rl_puct(net_v5, cfg);
        let st1 = ExpertState::initial(&spec);
        let out1 = solver.solve(&st1, &spec);
        assert!(!out1.recommendations.is_empty());
        let act1 = out1.recommendations[0].action;
        let st2 = ExpertSim::apply_step(&st1, &spec, act1, true, CraftCondition::Normal)
            .expect("apply step 1")
            .next_state;

        // Verify st2 is already present in the persistent DAG TT before step 2!
        let pre_hit_visits = {
            let guard = solver.search_cache.lock().unwrap();
            let tree = guard.as_ref().expect("persistent tree allocated");
            let h2 = hash_expert_state(&st2);
            let idx2 = tree
                .arena
                .tt_lookup(&st2, h2)
                .expect("st2 must exist in DAG TT for cross-step reuse");
            tree.arena.nodes[idx2].visits
        };
        assert!(
            pre_hit_visits >= 1,
            "reused child must carry visits from step 1"
        );

        let out2 = solver.solve(&st2, &spec);
        assert!(!out2.recommendations.is_empty());

        // Test compaction preserves root state & TT validity
        {
            let mut guard = solver.search_cache.lock().unwrap();
            let tree = guard.as_mut().unwrap();
            let h2 = hash_expert_state(&st2);
            let idx2 = tree.arena.tt_lookup(&st2, h2).unwrap();
            let before_nodes = tree.arena.nodes.len();
            let new_root = tree.arena.compact_from_root(idx2);
            assert_eq!(new_root, 0);
            assert_eq!(tree.arena.node_states[0], st2);
            assert!(tree.arena.nodes.len() <= before_nodes);
            assert_eq!(tree.arena.tt_lookup(&st2, h2), Some(0));
        }

        solver.clear_search_cache();
        clear_tls_search_cache();
    }

    #[test]
    fn phase1a_collectible_goal_mode_and_poor_safe_kill_zone() {
        let mut spec = test_recipe_spec(2000, 10000);
        spec.is_expert = false;
        spec.quality_tiers = [5000, 7500, 10000];
        spec.utility_weights = UtilityWeights::multi_tier(0.25, 0.30, 0.45);
        spec.conditions = craft_sim::ConditionWeights::from_entries(vec![
            (CraftCondition::Normal, 0.76),
            (CraftCondition::Good, 0.20),
            (CraftCondition::Excellent, 0.04),
        ]);

        let multi = CollectibleGoalMode::MultiTier.apply_to_spec(&spec);
        assert_eq!(multi.quality_tiers, [5000, 7500, 10000]);
        let top = CollectibleGoalMode::TopTier.apply_to_spec(&spec);
        assert_eq!(top.quality_tiers, [10000, 10000, 10000]);
        assert_eq!(top.utility_weights, UtilityWeights::hard_threshold());

        // Unmet-quality Auto speed ceiling must be capped at AUTO_UNMET_QUALITY_SPEED_CEIL
        assert!(
            compute_auto_speed_pref_for_state(1.0, false) <= AUTO_UNMET_QUALITY_SPEED_CEIL + 1e-6
        );
        assert!((compute_auto_speed_pref_for_state(1.0, true) - AUTO_SPEED_PREF_CEIL).abs() < 1e-6);

        // Poor-safe kill zone check:
        // Case A: [Innovation -> GreatStrides -> ByregotsBlessing -> BasicSynthesis] at dur=30, IQ=10:
        //   if Excellent hits GreatStrides, pivoting immediately to Byregot gives 7200 >= 2000 -> SAFE!
        let mut st = ExpertState::initial(&spec);
        st.step = 10;
        st.durability = 30;
        st.cp = 100;
        st.progress = 1700;
        st.quality = 8000;
        st.buffs.inner_quiet = 10;
        st.buffs.trained_perfection_available = false;
        let seq_safe = [
            ExpertAction::Innovation,
            ExpertAction::GreatStrides,
            ExpertAction::ByregotsBlessing,
            ExpertAction::BasicSynthesis,
        ];
        assert!(is_kill_zone_poor_safe(&st, &spec, &seq_safe, 20));

        // Case B: [Observe -> MasterMend -> ByregotsBlessing -> BasicSynthesis x2] at Lv60 (no PrudentTouch/TrainedFinesse),
        // dur=10, IQ=6, prog=1500/2000, quality=9450: if Observe rolls Excellent onto MasterMend, Poor hits Byregot and
        // no deterministic quality pivot at dur=10 can reach max_quality while keeping the craft finishable -> UNSAFE.
        let mut spec_lv60 = spec.clone();
        spec_lv60.job_level = 60;
        let mut st_unsafe = ExpertState::initial(&spec_lv60);
        st_unsafe.step = 10;
        st_unsafe.durability = 10;
        st_unsafe.cp = 125;
        st_unsafe.progress = 1500;
        st_unsafe.quality = 9450;
        st_unsafe.buffs.inner_quiet = 6;
        st_unsafe.buffs.trained_perfection_available = false;
        let seq_unsafe = [
            ExpertAction::Observe,
            ExpertAction::MasterMend,
            ExpertAction::ByregotsBlessing,
            ExpertAction::BasicSynthesis,
            ExpertAction::BasicSynthesis,
        ];
        assert!(!is_kill_zone_poor_safe(
            &st_unsafe,
            &spec_lv60,
            &seq_unsafe,
            20
        ));
    }

    #[test]
    fn cross_level_buff_specialist_and_ssh_legality_across_all_engines() {
        let neural = zero_neural_evaluator();
        let levels = [50u8, 65, 80, 86, 90, 96, 100];
        let engines = [
            ExpertSolverEngine::RlPuct,
            ExpertSolverEngine::RlShDet,
            ExpertSolverEngine::PureRl,
            ExpertSolverEngine::HeuristicMcts,
        ];

        for &lv in &levels {
            for &specialist in &[false, true] {
                for &ssh_charges in &[0u8, 2u8] {
                    let mut spec = craft_sim::damaged_waterway_component_preset(
                        &craft_sim::CrafterProfile::default(),
                    );
                    spec.job_level = lv;
                    spec.specialist = specialist;
                    spec.manipulation_unlocked = lv >= 65 && specialist;
                    spec.stellar_steady_hand_charges = ssh_charges;
                    spec.max_progress = 2600;
                    spec.max_quality = 8000;
                    spec.max_durability = 40;
                    spec.max_cp = 450;
                    spec.base_progress = 220;
                    spec.base_quality = 220;
                    spec.is_expert = lv >= 80;

                    let mut st_open = ExpertState::initial(&spec);
                    let mut st_mid = ExpertState::initial(&spec);
                    st_mid.step = 6;
                    st_mid.durability = 15;
                    st_mid.cp = 140;
                    st_mid.progress = 1500;
                    st_mid.quality = 4500;
                    st_mid.condition = CraftCondition::Good;
                    st_mid.buffs.waste_not = 2;
                    st_mid.buffs.innovation = 1;
                    st_mid.buffs.expedience = lv >= 96;
                    st_mid.buffs.inner_quiet = 5;
                    st_mid.buffs.combo = ExpertCombo::BasicTouch;

                    let mut st_finish = st_mid;
                    st_finish.quality = spec.max_quality;
                    st_finish.durability = 10;
                    st_finish.cp = 95;
                    st_finish.condition = CraftCondition::Normal;

                    for st in [&st_open, &st_mid, &st_finish] {
                        if let Some((kz_act, _)) = detect_deterministic_kill_zone(st, &spec) {
                            assert!(
                                ExpertSim::is_legal(st, &spec, kz_act),
                                "kill zone returned illegal action {kz_act:?} at lv={lv} spec={specialist}"
                            );
                        }
                        let mask_res = with_tls_finish_oracle(|o| {
                            o.safe_action_mask(st, &spec, UNLIMITED_FINISH_HORIZON)
                        });
                        for &a in &mask_res.actions {
                            assert!(
                                ExpertSim::is_legal(st, &spec, a),
                                "finish_oracle mask returned illegal action {a:?} at lv={lv}"
                            );
                        }
                        for &eng in &engines {
                            let cfg = ExpertSolverConfig {
                                budget_ms: 5,
                                num_threads: 1,
                                ..Default::default()
                            };
                            let solver = ExpertOnlineSolver::with_engine(
                                eng,
                                Some(Arc::clone(&neural)),
                                cfg,
                            );
                            let out = solver.solve(st, &spec);
                            assert!(
                                !out.recommendations.is_empty(),
                                "empty recs for {eng:?} at lv={lv}"
                            );
                            for rec in &out.recommendations {
                                assert!(
                                    ExpertSim::is_legal(st, &spec, rec.action),
                                    "engine {eng:?} recommended illegal action {:?} at lv={lv} spec={specialist} ssh={ssh_charges}",
                                    rec.action
                                );
                            }
                        }
                    }
                    st_open.step = 2;
                    let _ = st_open;
                }
            }
        }
    }

    #[test]
    fn compact_arena_sizes_wyhash_and_incremental_backup_equivalence() {
        assert_eq!(std::mem::size_of::<RlActionEdge>(), 32);
        assert_eq!(std::mem::align_of::<RlActionEdge>(), 32);
        assert_eq!(std::mem::size_of::<RlDecisionNode>(), 64);
        assert_eq!(std::mem::align_of::<RlDecisionNode>(), 64);
        assert_eq!(std::mem::size_of::<RlChanceBranch>(), 16);
        assert_eq!(RL_MAX_EDGES, 98_304);
        assert_eq!(RL_MAX_NODES_SINGLE, 8_192);
        assert_eq!(RL_VL_MAX_NODES, 14_336);
        assert_eq!(RL_VL_MAX_EDGES, 86_016);
        assert_eq!(RL_VL_MAX_BRANCHES, 86_016);

        for &act in ExpertAction::ALL {
            assert_eq!(ExpertAction::ALL[action_index(act)], act);
            let mut e = RlActionEdge::new(act, 0.25, -1.38);
            assert_eq!(e.action(), act);
            assert_eq!(e.visits(), 0);
            assert_eq!(e.vloss(), 0);
            e.inc_visits();
            e.inc_vloss();
            assert_eq!(e.visits(), 1);
            assert_eq!(e.vloss(), 1);
            e.dec_vloss();
            assert_eq!(e.visits(), 1);
            assert_eq!(e.vloss(), 0);
            e.set_chance_span(123_456, 14);
            assert!(e.chance_expanded());
            assert_eq!(e.chance_start(), 123_456);
            assert_eq!(e.chance_len(), 14);
            assert_eq!(e.action(), act);
        }

        // WyHash 4-word collision sanity across 512 distinct states
        let spec = test_recipe_spec(6000, 14000);
        let mut hashes = std::collections::HashSet::with_capacity(512);
        let mut st = ExpertState::initial(&spec);
        for i in 0..512u32 {
            st.progress = i * 7;
            st.quality = i * 19;
            st.cp = (600u16).saturating_sub((i % 200) as u16);
            st.durability = 10 + (i % 50) as u16;
            st.step = 1 + (i % 60) as u16;
            hashes.insert(hash_expert_state(&st));
        }
        assert_eq!(hashes.len(), 512, "WyHash must produce zero collisions");

        // O(1) incremental backup must match full edge recomputation within 1e-5
        let net = make_zero_icxv_evaluator(32, 1);
        let mut cfg = ExpertSolverConfig {
            budget_ms: 15,
            num_threads: 1,
            enable_tree_reuse: true,
            enable_adaptive_time: false,
            seed: 4242,
            ..Default::default()
        };
        let mut tree = PersistentRlTree::new();
        let deadline = Instant::now() + Duration::from_millis(15);
        let _ = run_rl_puct_worker_persistent_ex(
            &mut tree,
            ExpertState::initial(&spec),
            &spec,
            net.as_ref(),
            &cfg,
            0.5,
            speed_pref_to_lambda(0.5),
            None,
            deadline,
            cfg.seed,
            None,
        );
        // Legacy side tables must remain completely empty (0 bytes) for EXPV v5
        assert!(tree.arena.legacy_edge_undisc.is_empty());
        assert!(tree.arena.legacy_node_undisc.is_empty());

        let inc_qv = tree.arena.nodes[0].q_value;
        let inc_qs = tree.arena.nodes[0].q_steps;
        let inc_qc = tree.arena.nodes[0].q_completed;
        let inc_qm = tree.arena.nodes[0].q_max_qual;
        recompute_node_from_edges(
            &mut tree.arena,
            0,
            true,
            speed_pref_to_lambda(0.5),
            0.0,
            DecisionBackupMode::SampleMean,
        );
        assert!((tree.arena.nodes[0].q_value - inc_qv).abs() < 1e-5);
        assert!((tree.arena.nodes[0].q_steps - inc_qs).abs() < 1e-4);
        assert!((tree.arena.nodes[0].q_completed - inc_qc).abs() < 1e-5);
        assert!((tree.arena.nodes[0].q_max_qual - inc_qm).abs() < 1e-5);
        cfg.enable_adaptive_time = true;
        let _ = cfg;
    }

    #[test]
    fn shared_dag_4t_tree_vl_concurrency_reuse_reset_and_graceful_drop() {
        let mut spec = test_recipe_spec(6000, 14000);
        spec.conditions = craft_sim::resolve_condition_weights(1523, 100, true, Some(776));
        let net = make_zero_icxv_evaluator(64, 2);
        let cfg = ExpertSolverConfig {
            budget_ms: 15,
            num_threads: 4,
            enable_tree_reuse: true,
            enable_adaptive_time: true,
            seed: 20261227,
            ..Default::default()
        };

        {
            let solver = ExpertOnlineSolver::rl_puct(Arc::clone(&net), cfg);
            let mut st = ExpertState::initial(&spec);

            for step_i in 0..4 {
                let out = solver.solve(&st, &spec);
                assert!(!out.recommendations.is_empty());
                assert!(out.simulations > 0);

                // Verify zero leaked virtual loss across entire shared DAG after solve!
                {
                    let pool_g = solver.par_pool.lock().unwrap();
                    let pool = pool_g.as_ref().expect("4T pool lazily initialized");
                    assert_eq!(pool.num_workers, 3);
                    let tree = pool.shared_vl_tree.lock().unwrap();
                    assert!(tree.time_bank_ms >= 0.0);
                    for e in &tree.arena.edges {
                        assert_eq!(e.vloss(), 0, "edge vloss leaked at step {step_i}");
                    }
                    for b in &tree.arena.branches {
                        assert_eq!(b.vloss, 0, "branch vloss leaked at step {step_i}");
                    }
                }

                let act = out.recommendations[0].action;
                if let Some(next) =
                    ExpertSim::apply_step(&st, &spec, act, true, CraftCondition::Normal)
                {
                    st = next.next_state;
                    if st.is_terminal(&spec) {
                        break;
                    }
                } else {
                    break;
                }
            }

            solver.reset_search_cache();
            {
                let pool_g = solver.par_pool.lock().unwrap();
                let pool = pool_g.as_ref().unwrap();
                let tree = pool.shared_vl_tree.lock().unwrap();
                assert!(!tree.initialized);
                assert_eq!(tree.time_bank_ms, 0.0);
            }

            // Solve again after reset, then clear and drop cleanly
            let out_after = solver.solve(&ExpertState::initial(&spec), &spec);
            assert!(!out_after.recommendations.is_empty());
            solver.clear_search_cache();
        }
        // Solver (and its PersistentSearchPool) dropped cleanly without deadlock!
    }

    #[test]
    fn zero_debt_atm_and_sub_20ms_budget_invariants() {
        let default_cfg = ExpertSolverConfig::default();
        assert!(default_cfg.enable_adaptive_time);

        // Legacy JSON missing enable_adaptive_time defaults to true
        let legacy_json = r#"{
            "budget_ms": 20,
            "num_threads": 1,
            "c_puct": 1.25,
            "rollout_depth": 56,
            "top_k": 3,
            "seed": 42
        }"#;
        let parsed: ExpertSolverConfig =
            serde_json::from_str(legacy_json).expect("deserialize legacy config");
        assert!(parsed.enable_adaptive_time);

        // with_budget_ms(5) must NOT clamp to 20ms
        let net = make_zero_icxv_evaluator(32, 1);
        let solver = ExpertOnlineSolver::rl_puct(Arc::clone(&net), ExpertSolverConfig::default())
            .with_budget_ms(5)
            .with_adaptive_time(true);
        assert_eq!(solver.config().budget_ms, 5);

        // Construct synthetic root arena to test all 3 early-stop triggers + contested continuation
        let mut arena = RlPuctArena::new();
        let spec = test_recipe_spec(6000, 14000);
        let init_st = ExpertState::initial(&spec);

        let mut e0 = RlActionEdge::new(ExpertAction::MuscleMemory, 0.90, -0.105);
        e0.visits_and_vl = 100;
        e0.q_value = 0.85;
        e0.q_completed = 0.99;
        e0.q_steps = 40.0;
        let mut e1 = RlActionEdge::new(ExpertAction::Reflect, 0.10, -2.30);
        e1.visits_and_vl = 10;
        e1.q_value = 0.80;
        e1.q_completed = 0.95;
        e1.q_steps = 42.0;
        arena.edges.push(e0);
        arena.edges.push(e1);
        arena.nodes.push(RlDecisionNode {
            visits: 111,
            edge_start: 0,
            q_value: 0.84,
            q_steps: 40.2,
            q_completed: 0.98,
            q_max_qual: 0.84,
            nn_value: 0.84,
            nn_completed: 0.98,
            nn_max_qual: 0.84,
            nn_expected_steps: 40.0,
            v_sum: 93.0,
            st_sum: 4460.0,
            c_sum: 108.0,
            mq_sum: 93.0,
            edge_visits_sum: 110,
            edge_len: 2,
            is_terminal: false,
            _pad: [0; 2],
        });
        arena.node_states.push(init_st);

        // Forced step trigger (p1=0.90>=0.85, share=100/110=0.91>=0.80, elapsed>=2ms)
        let atm_forced = AtmBudgetSpec {
            start: Instant::now() - Duration::from_millis(3),
            base_ms: 20.0,
            max_ms: 45.0,
            bank_cap_ms: 60.0,
        };
        assert!(should_atm_stop_root(
            &arena, 0, None, true, 0.001, 0.0, atm_forced, 110
        ));

        // Contested past base_ms: make n2 close to n1 -> should NOT stop yet
        arena.edges[0].prior = 0.50;
        arena.edges[0].visits_and_vl = 100;
        arena.edges[1].visits_and_vl = 85;
        arena.edges[1].q_value = 0.845;
        let atm_contested = AtmBudgetSpec {
            start: Instant::now() - Duration::from_millis(25),
            base_ms: 20.0,
            max_ms: 45.0,
            bank_cap_ms: 60.0,
        };
        assert!(!should_atm_stop_root(
            &arena,
            0,
            None,
            true,
            0.001,
            0.0,
            atm_contested,
            185
        ));

        // Verify time_bank_ms stays >= 0.0 and resets on step 1
        let solver_1t = ExpertOnlineSolver::rl_puct(
            net,
            ExpertSolverConfig {
                budget_ms: 10,
                num_threads: 1,
                enable_tree_reuse: true,
                enable_adaptive_time: true,
                ..Default::default()
            },
        );
        let _ = solver_1t.solve(&init_st, &spec);
        {
            let guard = solver_1t.search_cache.lock().unwrap();
            let tree = guard.as_ref().unwrap();
            assert!(tree.time_bank_ms >= 0.0 && tree.time_bank_ms <= 60.0);
        }
    }

    #[test]
    fn chance_unbiased_n1_sampling_and_n2_full_outcome_coverage() {
        let template = [
            RlChanceBranch {
                prob: 0.42,
                visits: 0,
                child_node: NO_RL_CHILD,
                vloss: 0,
                next_cond: CraftCondition::Normal,
                succeeded: true,
            },
            RlChanceBranch {
                prob: 0.18,
                visits: 0,
                child_node: NO_RL_CHILD,
                vloss: 0,
                next_cond: CraftCondition::Good,
                succeeded: true,
            },
            RlChanceBranch {
                prob: 0.28,
                visits: 0,
                child_node: NO_RL_CHILD,
                vloss: 0,
                next_cond: CraftCondition::Normal,
                succeeded: false,
            },
            RlChanceBranch {
                prob: 0.12,
                visits: 0,
                child_node: NO_RL_CHILD,
                vloss: 0,
                next_cond: CraftCondition::Good,
                succeeded: false,
            },
        ];

        // 1. Standard select_chance_branch_deficit: N=1 unbiased (~60% ok), N=2 covers opposite outcome
        let mut rng = FastRng::new(0xC4A0_CE01);
        let mut ok_n1 = 0u32;
        let trials = 2_000u32;
        for _ in 0..trials {
            let mut br = template;
            let i1 = select_chance_branch_deficit(&br, 0, &[], 0.0, 0.0, &mut rng);
            let s1 = br[i1].succeeded;
            if s1 {
                ok_n1 += 1;
            }
            br[i1].visits += 1;
            let i2 = select_chance_branch_deficit(&br, 1, &[], 0.0, 0.0, &mut rng);
            assert_ne!(
                br[i2].succeeded, s1,
                "N=2 must always cover the opposite outcome"
            );
        }
        let ok_rate = ok_n1 as f64 / trials as f64;
        assert!(
            (0.55..=0.65).contains(&ok_rate),
            "N=1 ok rate should be unbiased ~0.60, got {ok_rate:.4}"
        );

        // 2. Virtual-loss aware variant: N=1 unbiased, N=2 with vloss=1 on N=1 covers opposite outcome
        let mut ok_vl_n1 = 0u32;
        for _ in 0..trials {
            let mut br = template;
            let i1 = select_chance_branch_deficit_vl(&br, 0, &[], 0.0, 0.0, &mut rng);
            let s1 = br[i1].succeeded;
            if s1 {
                ok_vl_n1 += 1;
            }
            br[i1].vloss += 1;
            let i2 = select_chance_branch_deficit_vl(&br, 1, &[], 0.0, 0.0, &mut rng);
            assert_ne!(
                br[i2].succeeded, s1,
                "N=2 under vloss must always cover the opposite outcome"
            );
        }
        let ok_vl_rate = ok_vl_n1 as f64 / trials as f64;
        assert!(
            (0.55..=0.65).contains(&ok_vl_rate),
            "VL N=1 ok rate should be unbiased ~0.60, got {ok_vl_rate:.4}"
        );
    }

    #[test]
    fn persistent_pool_drop_and_worker_guard_survive_poison_and_panic() {
        // 1. WorkerJobGuard unwinding on panic must set stop_flag, decrement pending, and wake cv_done
        let shared = Arc::new(PoolShared {
            state: Mutex::new(PoolState {
                job_id: 1,
                shutdown: false,
                pending: 1,
                job: None,
                vl_sims: 0,
                sh_det_results: Vec::new(),
                mcts_results: Vec::new(),
            }),
            cv_job: Condvar::new(),
            cv_done: Condvar::new(),
        });
        let stop_flag = Arc::new(AtomicBool::new(false));
        let sh_wait = Arc::clone(&shared);
        let (tx_done, rx_done) = std::sync::mpsc::channel();
        let waiter = thread::spawn(move || {
            let mut st = sh_wait.state.lock().unwrap_or_else(|e| e.into_inner());
            while st.pending > 0 {
                st = sh_wait.cv_done.wait(st).unwrap_or_else(|e| e.into_inner());
            }
            let _ = tx_done.send(());
        });

        let sh_panic = Arc::clone(&shared);
        let sf_panic = Arc::clone(&stop_flag);
        let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            let _guard = WorkerJobGuard {
                shared: &sh_panic,
                stop_flag: &sf_panic,
                result: WorkerJobResult::TreeVl(7),
                panicking_on_drop: true,
            };
            panic!("simulated worker panic");
        }));
        assert!(panic_res.is_err());
        assert!(stop_flag.load(Ordering::Acquire));
        rx_done
            .recv_timeout(Duration::from_secs(3))
            .expect("cv_done must wake after worker guard unwinds");
        waiter.join().expect("waiter thread joins cleanly");
        {
            let st = shared.state.lock().unwrap_or_else(|e| e.into_inner());
            assert_eq!(st.pending, 0);
            assert_eq!(st.vl_sims, 7);
        }

        // 2. Poisoning PersistentSearchPool::shared.state must NOT deadlock Drop
        let pool = PersistentSearchPool::new(3);
        let poison_shared = Arc::clone(&pool.shared);
        let _ = thread::spawn(move || {
            let _guard = poison_shared.state.lock().unwrap();
            panic!("intentional pool mutex poison");
        })
        .join();
        assert!(pool.shared.state.is_poisoned());

        let (tx_drop, rx_drop) = std::sync::mpsc::channel();
        let dropper = thread::spawn(move || {
            drop(pool);
            let _ = tx_drop.send(());
        });
        rx_drop
            .recv_timeout(Duration::from_secs(3))
            .expect("PersistentSearchPool::drop must not deadlock when state mutex is poisoned");
        dropper.join().expect("dropper thread joins cleanly");
    }

    #[test]
    fn proportional_atm_budget_spec_supports_50ms_and_300ms_with_zero_debt() {
        let now = Instant::now();

        // 20ms tier: hard_cap = max(45.0, 45.0) = 45.0, bank_cap = 60.0
        let s20_zero = compute_atm_budget_spec(now, 20.0, 0.0);
        assert!((s20_zero.max_ms - 20.0).abs() < 1e-9);
        assert!((s20_zero.bank_cap_ms - 60.0).abs() < 1e-9);
        let s20_neg = compute_atm_budget_spec(now, 20.0, -10.0);
        assert!((s20_neg.max_ms - 20.0).abs() < 1e-9);
        let s20_bank = compute_atm_budget_spec(now, 20.0, 40.0);
        assert!((s20_bank.max_ms - 45.0).abs() < 1e-9);

        // 50ms tier: hard_cap = 112.5, bank_cap = 150.0, max_ms > base_ms when bank > 0
        let s50_zero = compute_atm_budget_spec(now, 50.0, 0.0);
        assert!((s50_zero.max_ms - 50.0).abs() < 1e-9);
        assert!((s50_zero.bank_cap_ms - 150.0).abs() < 1e-9);
        let s50_mid = compute_atm_budget_spec(now, 50.0, 30.0);
        assert!((s50_mid.max_ms - 80.0).abs() < 1e-9);
        assert!(s50_mid.max_ms > s50_mid.base_ms);
        let s50_cap = compute_atm_budget_spec(now, 50.0, 120.0);
        assert!((s50_cap.max_ms - 112.5).abs() < 1e-9);

        // 300ms default tier: hard_cap = 675.0, bank_cap = 900.0, max_ms > base_ms when bank > 0
        let s300_zero = compute_atm_budget_spec(now, 300.0, 0.0);
        assert!((s300_zero.max_ms - 300.0).abs() < 1e-9);
        assert!((s300_zero.bank_cap_ms - 900.0).abs() < 1e-9);
        let s300_mid = compute_atm_budget_spec(now, 300.0, 200.0);
        assert!((s300_mid.max_ms - 500.0).abs() < 1e-9);
        assert!(s300_mid.max_ms > s300_mid.base_ms);
        let s300_cap = compute_atm_budget_spec(now, 300.0, 800.0);
        assert!((s300_cap.max_ms - 675.0).abs() < 1e-9);
    }

    #[test]
    fn atm_early_stop_blocks_third_candidate_high_q_and_enforces_trigger2_thresholds() {
        let spec = test_recipe_spec(6000, 14000);
        let init_st = ExpertState::initial(&spec);

        let build_arena = |edges: Vec<RlActionEdge>| -> RlPuctArena {
            let mut arena = RlPuctArena::new();
            let sum_n: u32 = edges.iter().map(|e| e.visits()).sum();
            let edge_len = edges.len() as u8;
            arena.edges = edges;
            arena.nodes.push(RlDecisionNode {
                visits: sum_n + 1,
                edge_start: 0,
                q_value: 0.85,
                q_steps: 40.0,
                q_completed: 0.99,
                q_max_qual: 0.85,
                nn_value: 0.85,
                nn_completed: 0.99,
                nn_max_qual: 0.85,
                nn_expected_steps: 40.0,
                v_sum: 0.85 * (sum_n as f32),
                st_sum: 40.0 * (sum_n as f32),
                c_sum: 0.99 * (sum_n as f32),
                mq_sum: 0.85 * (sum_n as f32),
                edge_visits_sum: sum_n,
                edge_len,
                is_terminal: false,
                _pad: [0; 2],
            });
            arena.node_states.push(init_st);
            arena
        };

        // 1. Third candidate (ev=12 >= 8) with strictly higher Q (0.93 > 0.86) must block ALL 3 triggers
        let mut e0 = RlActionEdge::new(ExpertAction::MuscleMemory, 0.90, -0.105);
        e0.visits_and_vl = 400;
        e0.q_value = 0.86;
        e0.q_completed = 0.995;
        e0.q_steps = 40.0;
        let mut e1 = RlActionEdge::new(ExpertAction::Reflect, 0.06, -2.81);
        e1.visits_and_vl = 30;
        e1.q_value = 0.80;
        e1.q_completed = 0.96;
        e1.q_steps = 42.0;
        let mut e2 = RlActionEdge::new(ExpertAction::Veneration, 0.04, -3.22);
        e2.visits_and_vl = 12;
        e2.q_value = 0.93;
        e2.q_completed = 0.99;
        e2.q_steps = 39.0;
        let arena_3rd = build_arena(vec![e0, e1, e2]);

        let atm_5ms = AtmBudgetSpec {
            start: Instant::now() - Duration::from_millis(5),
            base_ms: 20.0,
            max_ms: 45.0,
            bank_cap_ms: 60.0,
        };
        assert!(
            !should_atm_stop_root(&arena_3rd, 0, None, true, 0.001, 0.0, atm_5ms, 300),
            "3rd candidate with higher Q must prevent premature early stop across all triggers"
        );

        // Once 3rd candidate Q drops below e0, early stop is allowed again
        let mut arena_3rd_ok = arena_3rd;
        arena_3rd_ok.edges[2].q_value = 0.81;
        assert!(should_atm_stop_root(
            &arena_3rd_ok,
            0,
            None,
            true,
            0.001,
            0.0,
            atm_5ms,
            300
        ));

        // 2. Trigger 2 thresholds: sims_done >= 160, sum_n >= 320, q_gap >= 0.008 (p1 < 0.85, u1 < 0.988)
        let make_t2_arena = |n1: u32, n2: u32, q1: f32, q2: f32| {
            let mut a0 = RlActionEdge::new(ExpertAction::BasicTouch, 0.60, -0.51);
            a0.visits_and_vl = n1;
            a0.q_value = q1;
            a0.q_completed = 0.92;
            a0.q_steps = 40.0;
            let mut a1 = RlActionEdge::new(ExpertAction::PrudentTouch, 0.40, -0.92);
            a1.visits_and_vl = n2;
            a1.q_value = q2;
            a1.q_completed = 0.90;
            a1.q_steps = 40.0;
            build_arena(vec![a0, a1])
        };

        let atm_3ms = AtmBudgetSpec {
            start: Instant::now() - Duration::from_millis(3),
            base_ms: 20.0,
            max_ms: 45.0,
            bank_cap_ms: 60.0,
        };

        // sims_done < 160 -> blocked (even with reused sum_n = 360)
        let a_ok = make_t2_arena(300, 60, 0.86, 0.84);
        assert!(!should_atm_stop_root(
            &a_ok, 0, None, true, 0.0, 0.0, atm_3ms, 120
        ));

        // sum_n < 320 -> blocked
        let a_low_sum = make_t2_arena(240, 60, 0.86, 0.84);
        assert!(!should_atm_stop_root(
            &a_low_sum, 0, None, true, 0.0, 0.0, atm_3ms, 200
        ));

        // q_gap = 0.004 < 0.008 -> blocked
        let a_low_gap = make_t2_arena(300, 60, 0.860, 0.856);
        assert!(!should_atm_stop_root(
            &a_low_gap, 0, None, true, 0.0, 0.0, atm_3ms, 200
        ));

        // All Trigger 2 conditions satisfied (sims_done=160, sum_n=360, n1>=3*n2, share=0.83, q_gap=0.02) -> triggers!
        assert!(should_atm_stop_root(
            &a_ok, 0, None, true, 0.0, 0.0, atm_3ms, 160
        ));
    }

    #[test]
    fn neyman_optimal_chance_allocation_boosts_high_variance_and_preserves_expv() {
        assert_eq!(std::mem::size_of::<RlDecisionNode>(), 64);

        let base_branches = [
            RlChanceBranch {
                prob: 0.50,
                visits: 1,
                child_node: 0,
                vloss: 0,
                next_cond: CraftCondition::Normal,
                succeeded: true,
            },
            RlChanceBranch {
                prob: 0.50,
                visits: 1,
                child_node: 1,
                vloss: 0,
                next_cond: CraftCondition::Good,
                succeeded: true,
            },
        ];

        // 1. EXPV path (all node_u_std == 0): bit-identical to pure p_i (50/50)
        let expv_stds = [0u8, 0u8];
        let mut br_expv = base_branches;
        let mut br_pure = base_branches;
        let mut rng_a = FastRng::new(0x1111_2222);
        let mut rng_b = FastRng::new(0x1111_2222);
        for n in 2..102u32 {
            let ia = select_chance_branch_deficit(&br_expv, n, &expv_stds, 0.0, 0.0, &mut rng_a);
            let ib = select_chance_branch_deficit(&br_pure, n, &[], 0.0, 0.0, &mut rng_b);
            assert_eq!(ia, ib, "EXPV path must be bit-identical to pure p_i");
            br_expv[ia].visits += 1;
            br_pure[ib].visits += 1;
        }
        assert_eq!(br_expv[0].visits, 51);
        assert_eq!(br_expv[1].visits, 51);

        // 2. ICXV Neyman path (quantized u8): equal prob (0.5/0.5), branch 0 low std (0.15), branch 1 high std (0.55)
        // Target shares: 0.15/0.70 = 21.43% vs 0.55/0.70 = 78.57%
        let icxv_stds = [encode_u_std_u8(0.15), encode_u_std_u8(0.55)];
        let clamped_stds = [encode_u_std_u8(0.01), encode_u_std_u8(2.50)]; // clamps identically to [0.15, 0.55]
        for (label, stds) in [("exact", &icxv_stds), ("clamped", &clamped_stds)] {
            let mut br_std = base_branches;
            let mut br_vl = base_branches;
            let mut rng1 = FastRng::new(0x3333_4444);
            let mut rng2 = FastRng::new(0x3333_4444);
            for n in 2..102u32 {
                let i1 = select_chance_branch_deficit(&br_std, n, stds, 0.30, 0.0, &mut rng1);
                let i2 = select_chance_branch_deficit_vl(&br_vl, n, stds, 0.30, 0.0, &mut rng2);
                assert_eq!(
                    i1, i2,
                    "standard and VL Neyman must match when vloss=0 ({label})"
                );
                br_std[i1].visits += 1;
                br_vl[i2].visits += 1;
            }
            assert!(
                br_std[1].visits >= 75 && br_std[0].visits <= 27,
                "high-variance branch must get ~78.6% share ({label}), got ({}, {})",
                br_std[0].visits,
                br_std[1].visits
            );
        }

        // 3. Unexpanded child fallback: branch 0 expanded (u_std=0.15), branch 1 unexpanded (NO_RL_CHILD)
        let mut br_unexp = base_branches;
        br_unexp[1].child_node = NO_RL_CHILD;
        let mut rng_u = FastRng::new(0x5555_6666);
        let low_u8 = [encode_u_std_u8(0.15)];
        for n in 2..102u32 {
            // parent_u_std = 0.0 -> neutral fallback 0.30 -> target share 0.30/(0.15+0.30) = 66.7%
            let i = select_chance_branch_deficit(&br_unexp, n, &low_u8, 0.0, 0.0, &mut rng_u);
            br_unexp[i].visits += 1;
        }
        assert!(
            br_unexp[1].visits >= 64 && br_unexp[0].visits <= 38,
            "unexpanded branch with neutral 0.30 fallback must get ~66.7% share, got ({}, {})",
            br_unexp[0].visits,
            br_unexp[1].visits
        );

        // 4. Stochastic ok/fail action under Neyman: high-variance fail side gets strictly more visits
        let mut br_rng = [
            RlChanceBranch {
                prob: 0.50,
                visits: 1,
                child_node: 0,
                vloss: 0,
                next_cond: CraftCondition::Normal,
                succeeded: true,
            },
            RlChanceBranch {
                prob: 0.50,
                visits: 1,
                child_node: 1,
                vloss: 0,
                next_cond: CraftCondition::Normal,
                succeeded: false,
            },
        ];
        let mut rng_s = FastRng::new(0x7777_8888);
        for n in 2..102u32 {
            let i = select_chance_branch_deficit_vl(&br_rng, n, &icxv_stds, 0.30, 0.0, &mut rng_s);
            br_rng[i].visits += 1;
        }
        assert!(
            br_rng[1].visits >= 75 && br_rng[0].visits <= 27,
            "high-variance fail outcome must get ~78.6% share under Neyman, got ({}, {})",
            br_rng[0].visits,
            br_rng[1].visits
        );
    }

    #[test]
    fn icxv_v1_expert_online_solver_magic_autoload_and_all_engines_work_with_38_actions() {
        use crate::features_v1::ICXV_FEATURE_DIM_V1;
        use crate::icxv::{
            BackboneId, BlockParams, FilmParams, ICXV_ABI_VERSION_V1, ICXV_DEFAULT_FEATURE_MASK_HI,
            ICXV_DEFAULT_FEATURE_MASK_LO, ICXV_FLAG_HAS_FILM, ICXV_FLAG_HAS_HEAD_ACT,
            ICXV_HEADER_SIZE, IcxvCheckpoint, IcxvHeader, IcxvWeights, LayerNormParams,
            LinearParams, WeightDtype, canonical_action_table_v1, canonical_feature_schema_v1,
            canonical_film_spec_v1, canonical_head_spec_v1,
        };

        let make_lin = |in_d: usize, out_d: usize, seed: u64| -> LinearParams {
            let mut s = seed;
            let mut next = || {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (((s >> 33) as f32) / (u32::MAX as f32) - 0.5) * 0.08
            };
            LinearParams {
                out_dim: out_d,
                in_dim: in_d,
                weight: (0..in_d * out_d).map(|_| next()).collect(),
                bias: (0..out_d).map(|_| next() * 0.1).collect(),
            }
        };
        let make_ln = |h: usize| LayerNormParams {
            gamma: vec![1.0; h],
            beta: vec![0.0; h],
        };

        let d = ICXV_FEATURE_DIM_V1;
        let h = 128usize;
        let num_blocks = 2usize;
        let action_table = canonical_action_table_v1();
        let head_spec = canonical_head_spec_v1();
        let num_actions = action_table.len();
        let num_value_logits: usize = head_spec.entries.iter().map(|e| usize::from(e.dim)).sum();
        let film_spec = canonical_film_spec_v1(num_blocks as u16);
        let film_out = (film_spec.apply_mask.count_ones() as usize) * 2 * h;

        let ckpt = IcxvCheckpoint {
            header: IcxvHeader {
                abi_version: ICXV_ABI_VERSION_V1,
                header_size: ICXV_HEADER_SIZE as u16,
                tlv_count: 0,
                flags: ICXV_FLAG_HAS_FILM | ICXV_FLAG_HAS_HEAD_ACT,
                weight_dtype: WeightDtype::Fp16,
                backbone_id: BackboneId::PreLnSilu,
                reserved0: 0,
                feature_dim: d as u16,
                hidden_dim: h as u16,
                ff_dim: h as u16,
                num_blocks: num_blocks as u16,
                num_actions: num_actions as u16,
                num_value_logits: num_value_logits as u16,
                reserved1: 0,
                feature_mask_lo: ICXV_DEFAULT_FEATURE_MASK_LO,
                feature_mask_hi: ICXV_DEFAULT_FEATURE_MASK_HI,
                tensor_offset: 0,
                tensor_bytes: 0,
            },
            action_table,
            feature_schema: canonical_feature_schema_v1(),
            head_spec,
            film_spec: Some(film_spec.clone()),
            metadata_json: Some("{\"test\":\"solver_icxv_bridge\"}".to_string()),
            weights: IcxvWeights {
                stem: make_lin(d, h, 101),
                film: Some(FilmParams {
                    fc1: make_lin(
                        usize::from(film_spec.cond_dim),
                        usize::from(film_spec.film_hidden),
                        202,
                    ),
                    fc2: make_lin(usize::from(film_spec.film_hidden), film_out, 303),
                }),
                blocks: (0..num_blocks)
                    .map(|i| BlockParams::PreLnSilu {
                        ln: make_ln(h),
                        fc1: make_lin(h, h, 400 + i as u64 * 10),
                        fc2: make_lin(h, h, 405 + i as u64 * 10),
                    })
                    .collect(),
                head_ln: make_ln(h),
                policy: make_lin(h, num_actions, 505),
                value: make_lin(h, num_value_logits, 606),
            },
            fnv1a_64: 0,
            sha256: [0u8; 32],
        };
        let icxv_bytes = ckpt.to_bytes().expect("serialize synthetic ICXV FP16");

        // 1. ICXV loading via from_bytes & from_file; legacy EXPV magic rejected cleanly
        let loaded_icxv = MlpPolicyValueEvaluator::from_bytes(&icxv_bytes).expect("load ICXV");
        assert!(loaded_icxv.model().is_icxv());
        assert_eq!(loaded_icxv.model().num_actions(), 38);
        assert_eq!(loaded_icxv.model().format_version(), 1);
        assert!(MlpPolicyValueEvaluator::from_bytes(b"EXPV\x05\x00\x00\x00").is_err());

        let tmp_path = std::env::temp_dir().join("icexiv_solver_bridge_test_model.icxv");
        std::fs::write(&tmp_path, &icxv_bytes).expect("write temp ICXV");
        let solver_from_file = ExpertOnlineSolver::from_file(
            &tmp_path,
            ExpertSolverEngine::PureRl,
            ExpertSolverConfig::default(),
        )
        .expect("ExpertOnlineSolver::from_file must load ICXV transparently");
        let _ = std::fs::remove_file(&tmp_path);
        assert_eq!(
            solver_from_file.effective_engine(),
            ExpertSolverEngine::PureRl
        );

        // 2. 38-action recipe where FinalAppraisal, TrainedEye (non-expert Lv80 vs Lv100), and MaterialMiracle are legal at step 1
        let mut spec = test_recipe_spec(3500, 9000);
        spec.is_expert = false;
        spec.job_level = 100;
        spec.recipe_job_level = 80;
        spec.material_miracle_charges = 2;
        spec.stellar_steady_hand_charges = 2;
        spec.conditions = craft_sim::ConditionWeights::from_entries(vec![
            (CraftCondition::Normal, 0.70),
            (CraftCondition::Good, 0.20),
            (CraftCondition::Centered, 0.10),
        ]);
        let state = ExpertState::initial(&spec);
        let legal = ExpertSim::legal_actions(&state, &spec);
        assert!(legal.contains(&ExpertAction::FinalAppraisal));
        assert!(legal.contains(&ExpertAction::TrainedEye));
        assert!(legal.contains(&ExpertAction::MaterialMiracle));

        // 3. Test PureRl, 1T RlPuct, 4T RlPuct (tree_vl + ATM), 1T RlShDet, 4T RlShDet
        for (label, engine, threads, budget_ms) in [
            ("PureRl", ExpertSolverEngine::PureRl, 1usize, 10u64),
            ("1T RlPuct", ExpertSolverEngine::RlPuct, 1, 15),
            ("4T RlPuct tree_vl", ExpertSolverEngine::RlPuct, 4, 20),
            ("1T RlShDet", ExpertSolverEngine::RlShDet, 1, 15),
            ("4T RlShDet", ExpertSolverEngine::RlShDet, 4, 20),
        ] {
            let cfg = ExpertSolverConfig {
                budget_ms,
                num_threads: threads,
                enable_tree_reuse: true,
                max_steps_limit: Some(30),
                ..Default::default()
            };
            let solver =
                ExpertOnlineSolver::from_bytes(&icxv_bytes, engine, cfg).expect("from_bytes ICXV");
            assert_eq!(solver.effective_engine(), engine);
            let out = solver.solve(&state, &spec);
            assert_eq!(out.engine_used, engine, "{label}");
            assert!(!out.recommendations.is_empty(), "{label} recs empty");
            assert!(out.win_prob.is_finite(), "{label} non-finite win_prob");
            assert!(
                out.expected_remaining_steps.is_some_and(|s| s.is_finite()),
                "{label} expected_remaining_steps missing/non-finite"
            );

            // Step 2 reuse check (verifies DAG tree reuse + node_u_std compaction stay in sync)
            let act = out.recommendations[0].action;
            if let Some(step_out) =
                ExpertSim::apply_step(&state, &spec, act, true, CraftCondition::Normal)
                && !step_out.next_state.is_terminal(&spec)
            {
                let out2 = solver.solve(&step_out.next_state, &spec);
                assert!(
                    !out2.recommendations.is_empty(),
                    "{label} step 2 recs empty"
                );
                assert!(out2.win_prob.is_finite(), "{label} step 2 win_prob");
            }
        }

        // 4. Verify ShDetConfig defaults for ICXV
        let icxv_sh_solver = ExpertOnlineSolver::from_bytes(
            &icxv_bytes,
            ExpertSolverEngine::RlShDet,
            ExpertSolverConfig::default(),
        )
        .expect("from_bytes ICXV sh_det");
        assert!((icxv_sh_solver.effective_sh_det_config().c_scale - 0.30).abs() < 1e-6);
        let icxv_override = icxv_sh_solver.with_sh_det_config(ShDetConfig {
            c_scale: 0.35,
            ..ShDetConfig::default()
        });
        assert!((icxv_override.effective_sh_det_config().c_scale - 0.35).abs() < 1e-6);

        // 5. P0-5: RlStaticEvalContext ICXV uses max_actions_per_node=16 & root_prior_floor=0.005
        let icxv_ctx = RlStaticEvalContext::new(&spec, &loaded_icxv, 0.0, None);
        assert_eq!(icxv_ctx.max_actions_per_node(), 16);
        assert!((icxv_ctx.root_prior_temp_and_floor().1 - 0.005).abs() < 1e-6);

        // 6. P0-5: estimate_expected_quality_from_rl prefers ICXV q_ratio when Some(qr)
        let eq_qr = estimate_expected_quality_from_rl(&state, &spec, 0.0, 0.0, Some(0.50));
        assert_eq!(eq_qr, 4500);
        let eq_legacy = estimate_expected_quality_from_rl(&state, &spec, 0.0, 0.0, None);
        assert_eq!(eq_legacy, 0);

        // 7. P0-5 & lumpfish P2-3: full-dur Mend and active FinalAppraisal pruned in legal_safe_actions_stack,
        // and PureRl keeps non-zero expected_quality on dominated actions without mislabeling as lethal hazard
        let mut fa_state = state;
        fa_state.buffs.final_appraisal = 5;
        assert!(is_dominated_rl_action(
            &fa_state,
            &spec,
            ExpertAction::FinalAppraisal
        ));
        assert!(is_dominated_rl_action(
            &fa_state,
            &spec,
            ExpertAction::ImmaculateMend
        ));
        let (safe_acts, safe_len, _) = legal_safe_actions_stack(&fa_state, &spec, None, 38);
        assert!(!safe_acts[..safe_len].contains(&ExpertAction::FinalAppraisal));
        assert!(!safe_acts[..safe_len].contains(&ExpertAction::ImmaculateMend));
        assert!(!safe_acts[..safe_len].contains(&ExpertAction::MasterMend));
    }

    #[test]
    fn set_seed_clears_1t_and_4t_caches_and_step1_never_reuses_prior_craft_tt() {
        let spec = test_recipe_spec(3500, 9000);
        let init_state = ExpertState::initial(&spec);
        assert_eq!(init_state.step, 1);

        let net = make_zero_icxv_evaluator(32, 1);

        // 1. Same recipe step 1 on 2nd craft must NOT reuse 1st craft's step-1 TT node
        let mut tree = PersistentRlTree::new();
        let cfg_s1 = ExpertSolverConfig {
            budget_ms: 10,
            num_threads: 1,
            seed: 1001,
            enable_tree_reuse: true,
            ..Default::default()
        };
        let ctx = RlStaticEvalContext::new(&spec, net.as_ref(), 0.0, None);
        let r1 = prepare_persistent_root_with_cap(
            &mut tree,
            init_state,
            &spec,
            &ctx,
            net.as_ref(),
            &cfg_s1,
            false,
            0.0,
            12,
            1.15,
            0.02,
            None,
            RL_MAX_NODES_SINGLE,
            RL_MAX_EDGES,
            RL_MAX_BRANCHES,
            true,
        );
        // Simulate visits accumulated in craft #1 at step 1
        tree.arena.nodes[r1].visits = 555;

        // Calling prepare_persistent_root_with_cap again at step 1 MUST reset the arena
        let r2 = prepare_persistent_root_with_cap(
            &mut tree,
            init_state,
            &spec,
            &ctx,
            net.as_ref(),
            &cfg_s1,
            false,
            0.0,
            12,
            1.15,
            0.02,
            None,
            RL_MAX_NODES_SINGLE,
            RL_MAX_EDGES,
            RL_MAX_BRANCHES,
            true,
        );
        assert_eq!(
            tree.arena.nodes[r2].visits, 1,
            "step 1 of a new craft must never reuse prior craft step-1 TT visits"
        );

        // Step 2 with same seed DOES reuse when present in TT, whereas changed seed MUST NOT reuse
        let mut step2 = init_state;
        step2.step = 2;
        step2.cp = step2.cp.saturating_sub(18);
        let (s2_idx, _) = expand_rl_node(
            step2,
            &spec,
            &ctx,
            net.as_ref(),
            12,
            1.0,
            None,
            &mut tree.arena,
        );
        tree.arena.nodes[s2_idx].visits = 77;
        let hit_same_seed = prepare_persistent_root_with_cap(
            &mut tree,
            step2,
            &spec,
            &ctx,
            net.as_ref(),
            &cfg_s1,
            false,
            0.0,
            12,
            1.15,
            0.02,
            None,
            RL_MAX_NODES_SINGLE,
            RL_MAX_EDGES,
            RL_MAX_BRANCHES,
            true,
        );
        assert_eq!(tree.arena.nodes[hit_same_seed].visits, 77);

        let cfg_s2 = ExpertSolverConfig {
            seed: 2002,
            ..cfg_s1.clone()
        };
        let miss_new_seed = prepare_persistent_root_with_cap(
            &mut tree,
            step2,
            &spec,
            &ctx,
            net.as_ref(),
            &cfg_s2,
            false,
            0.0,
            12,
            1.15,
            0.02,
            None,
            RL_MAX_NODES_SINGLE,
            RL_MAX_EDGES,
            RL_MAX_BRANCHES,
            true,
        );
        assert_eq!(
            tree.arena.nodes[miss_new_seed].visits, 1,
            "changing seed must invalidate persistent TT reuse"
        );

        // 2. ExpertOnlineSolver::set_seed must clear both 1T search_cache and 4T shared_vl_tree
        let mut solver_1t = ExpertOnlineSolver::rl_puct(Arc::clone(&net), cfg_s1);
        let _ = solver_1t.solve(&init_state, &spec);
        assert!(
            solver_1t
                .search_cache
                .lock()
                .unwrap()
                .as_ref()
                .is_some_and(|t| t.initialized)
        );
        solver_1t.set_seed(9999);
        assert!(
            solver_1t
                .search_cache
                .lock()
                .unwrap()
                .as_ref()
                .is_some_and(|t| !t.initialized && t.arena.nodes.is_empty()),
            "set_seed must clear 1T search_cache"
        );

        let mut solver_4t = ExpertOnlineSolver::rl_puct(
            Arc::clone(&net),
            ExpertSolverConfig {
                budget_ms: 15,
                num_threads: 4,
                seed: 1001,
                enable_tree_reuse: true,
                ..Default::default()
            },
        );
        let _ = solver_4t.solve(&init_state, &spec);
        assert!(
            solver_4t
                .par_pool
                .lock()
                .unwrap()
                .as_ref()
                .is_some_and(|p| p.shared_vl_tree.lock().unwrap().initialized)
        );
        solver_4t.set_seed(8888);
        assert!(
            solver_4t
                .par_pool
                .lock()
                .unwrap()
                .as_ref()
                .is_some_and(|p| {
                    let t = p.shared_vl_tree.lock().unwrap();
                    !t.initialized && t.arena.nodes.is_empty()
                }),
            "set_seed must clear 4T shared_vl_tree"
        );

        // 3. A-P2-1 + u8 quantization: NaN/Inf sanitize cleanly to 0, roundtrip precision < 0.003,
        //    and non-finite fallback_std in neyman_branch_weight falls back cleanly to NEYMAN_STD_NEUTRAL
        assert_eq!(encode_u_std_u8(f32::NAN), 0);
        assert_eq!(encode_u_std_u8(f32::INFINITY), 0);
        assert_eq!(encode_u_std_u8(-0.1), 0);
        assert_eq!(encode_u_std_u8(0.0), 0);
        for &v in &[0.15f32, 0.30, 0.45, 0.55] {
            let rt = decode_u_std_u8(encode_u_std_u8(v));
            assert!((rt - v).abs() < 0.003, "u8 roundtrip drift for {v}: {rt}");
        }
        let br_unexp = RlChanceBranch {
            prob: 0.5,
            visits: 1,
            child_node: NO_RL_CHILD,
            vloss: 0,
            next_cond: CraftCondition::Normal,
            succeeded: true,
        };
        let w_nan = neyman_branch_weight(&br_unexp, &[0u8], f32::NAN);
        let w_inf = neyman_branch_weight(&br_unexp, &[0u8], f32::INFINITY);
        assert!(w_nan.is_finite() && (w_nan - 0.5 * NEYMAN_STD_NEUTRAL).abs() < 1e-6);
        assert!(w_inf.is_finite() && (w_inf - 0.5 * NEYMAN_STD_NEUTRAL).abs() < 1e-6);

        // 4. A-P2-2: Unified horizon semantics for step > limit and Some(0)
        let mut late_state = init_state;
        late_state.step = 15;
        assert_eq!(explicit_remaining_steps(&late_state, Some(10)), Some(0));
        assert_eq!(remaining_steps_horizon(&late_state, Some(10)), 0);
        assert_eq!(explicit_remaining_steps(&init_state, Some(0)), Some(0));
        assert_eq!(remaining_steps_horizon(&init_state, Some(0)), 0);
        assert_eq!(explicit_remaining_steps(&init_state, Some(10)), Some(10));
        assert_eq!(explicit_remaining_steps(&init_state, None), None);

        // 5. A-P2-3: RlModelMetadata::compact_summary prints native ICXV v1 prefix
        let icxv_meta = crate::RlModelMetadata {
            path: std::path::PathBuf::from("craft-rl-v1.icxv"),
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
        assert!(
            icxv_meta
                .compact_summary()
                .starts_with("ICXV v1 (128d/38a/8v)")
        );
    }

    #[test]
    fn dominated_waste_not_respects_normal_pliant_and_primed_boundaries() {
        let spec = test_recipe_spec(12000, 30000);
        let mut st = ExpertState::initial(&spec);

        // Normal: WasteNot dominated at w >= 4; WasteNot2 dominated at w >= 6
        st.condition = CraftCondition::Normal;
        for w in 0u8..=10 {
            st.buffs.waste_not = w;
            assert_eq!(
                is_dominated_waste_not(&st, ExpertAction::WasteNot),
                w >= 4,
                "Normal WasteNot w={w}"
            );
            assert_eq!(
                is_dominated_waste_not(&st, ExpertAction::WasteNot2),
                w >= 6,
                "Normal WasteNot2 w={w}"
            );
        }

        // Pliant: WasteNot dominated at w >= 4; WasteNot2 non-dominated through w=6, dominated at w >= 7
        st.condition = CraftCondition::Pliant;
        for w in 0u8..=10 {
            st.buffs.waste_not = w;
            assert_eq!(
                is_dominated_waste_not(&st, ExpertAction::WasteNot),
                w >= 4,
                "Pliant WasteNot w={w}"
            );
            assert_eq!(
                is_dominated_waste_not(&st, ExpertAction::WasteNot2),
                w >= 7,
                "Pliant WasteNot2 w={w}"
            );
        }

        // Primed (+2 turns): WasteNot dominated at w >= 6; WasteNot2 dominated at w >= 8
        st.condition = CraftCondition::Primed;
        for w in 0u8..=10 {
            st.buffs.waste_not = w;
            assert_eq!(
                is_dominated_waste_not(&st, ExpertAction::WasteNot),
                w >= 6,
                "Primed WasteNot w={w}"
            );
            assert_eq!(
                is_dominated_waste_not(&st, ExpertAction::WasteNot2),
                w >= 8,
                "Primed WasteNot2 w={w}"
            );
        }

        // Other actions unaffected
        st.buffs.waste_not = 10;
        assert!(!is_dominated_waste_not(&st, ExpertAction::BasicTouch));
        assert!(!is_dominated_waste_not(&st, ExpertAction::Manipulation));
    }

    #[test]
    fn persistent_pool_reuses_worker_threads_across_heuristic_sh_det_and_puct() {
        let spec = test_recipe_spec(12000, 30000);
        let init_state = ExpertState::initial(&spec);
        let net = make_zero_icxv_evaluator(32, 1);

        // 1. HeuristicMcts (4T): lazily spawns 3 persistent workers and reuses exact same OS thread IDs
        let heuristic_solver = ExpertOnlineSolver::heuristic(ExpertSolverConfig {
            budget_ms: 25,
            num_threads: 4,
            seed: 4242,
            ..Default::default()
        });
        let h1 = heuristic_solver.solve(&init_state, &spec);
        assert!(!h1.recommendations.is_empty());
        assert!(h1.simulations > 0);
        let h_tids_1: Vec<thread::ThreadId> = {
            let g = heuristic_solver.par_pool.lock().unwrap();
            let pool = g.as_ref().expect("heuristic pool initialized");
            assert_eq!(pool.num_workers, 3);
            pool.handles.iter().map(|h| h.thread().id()).collect()
        };
        for _ in 0..3 {
            let hn = heuristic_solver.solve(&init_state, &spec);
            assert!(!hn.recommendations.is_empty());
            assert!(hn.simulations > 0);
        }
        let h_tids_2: Vec<thread::ThreadId> = {
            let g = heuristic_solver.par_pool.lock().unwrap();
            let pool = g.as_ref().unwrap();
            pool.handles.iter().map(|h| h.thread().id()).collect()
        };
        assert_eq!(
            h_tids_1, h_tids_2,
            "HeuristicMcts must reuse persistent worker threads across solves"
        );

        // 2. RlShDet (4T): reuses exact same persistent worker threads across repeated solves
        let sh_solver = ExpertOnlineSolver::rl_sh_det(
            Arc::clone(&net),
            ExpertSolverConfig {
                budget_ms: 15,
                num_threads: 4,
                seed: 5353,
                ..Default::default()
            },
        );
        let s1 = sh_solver.solve(&init_state, &spec);
        assert!(!s1.recommendations.is_empty());
        assert!(s1.simulations > 0);
        let s_tids_1: Vec<thread::ThreadId> = {
            let g = sh_solver.par_pool.lock().unwrap();
            let pool = g.as_ref().expect("sh_det pool initialized");
            assert_eq!(pool.num_workers, 3);
            pool.handles.iter().map(|h| h.thread().id()).collect()
        };
        for _ in 0..3 {
            let sn = sh_solver.solve(&init_state, &spec);
            assert!(!sn.recommendations.is_empty());
        }
        let s_tids_2: Vec<thread::ThreadId> = {
            let g = sh_solver.par_pool.lock().unwrap();
            let pool = g.as_ref().unwrap();
            pool.handles.iter().map(|h| h.thread().id()).collect()
        };
        assert_eq!(
            s_tids_1, s_tids_2,
            "RlShDet must reuse persistent worker threads across solves"
        );

        // 3. RlPuct (4T): reuses exact same persistent worker threads across repeated solves
        let puct_solver = ExpertOnlineSolver::rl_puct(
            Arc::clone(&net),
            ExpertSolverConfig {
                budget_ms: 15,
                num_threads: 4,
                seed: 6464,
                ..Default::default()
            },
        );
        let p1 = puct_solver.solve(&init_state, &spec);
        assert!(!p1.recommendations.is_empty());
        let p_tids_1: Vec<thread::ThreadId> = {
            let g = puct_solver.par_pool.lock().unwrap();
            let pool = g.as_ref().expect("puct pool initialized");
            assert_eq!(pool.num_workers, 3);
            pool.handles.iter().map(|h| h.thread().id()).collect()
        };
        for _ in 0..3 {
            let pn = puct_solver.solve(&init_state, &spec);
            assert!(!pn.recommendations.is_empty());
        }
        let p_tids_2: Vec<thread::ThreadId> = {
            let g = puct_solver.par_pool.lock().unwrap();
            let pool = g.as_ref().unwrap();
            pool.handles.iter().map(|h| h.thread().id()).collect()
        };
        assert_eq!(
            p_tids_1, p_tids_2,
            "RlPuct must reuse persistent worker threads across solves"
        );
    }

    #[test]
    fn default_single_thread_config_never_spawns_background_solver_pool() {
        let default_cfg = ExpertSolverConfig::default();
        assert_eq!(
            default_cfg.num_threads, 1,
            "ExpertSolverConfig::default() must default to single-threaded (1T)"
        );

        let spec = test_recipe_spec(12000, 30000);
        let init_state = ExpertState::initial(&spec);
        let net = make_zero_icxv_evaluator(32, 1);

        let puct_solver = ExpertOnlineSolver::rl_puct(
            Arc::clone(&net),
            ExpertSolverConfig {
                budget_ms: 15,
                seed: 8101,
                ..Default::default()
            },
        );
        let out_puct = puct_solver.solve(&init_state, &spec);
        assert!(!out_puct.recommendations.is_empty());
        assert!(out_puct.simulations > 0);
        assert!(
            puct_solver.par_pool.lock().unwrap().is_none(),
            "1T RlPuct must never initialize PersistentSearchPool / icexiv-solver-* workers"
        );

        let sh_solver = ExpertOnlineSolver::rl_sh_det(
            Arc::clone(&net),
            ExpertSolverConfig {
                budget_ms: 15,
                seed: 8102,
                ..Default::default()
            },
        );
        let out_sh = sh_solver.solve(&init_state, &spec);
        assert!(!out_sh.recommendations.is_empty());
        assert!(out_sh.simulations > 0);
        assert!(
            sh_solver.par_pool.lock().unwrap().is_none(),
            "1T RlShDet must never initialize PersistentSearchPool / icexiv-solver-* workers"
        );

        let heur_solver = ExpertOnlineSolver::heuristic(ExpertSolverConfig {
            budget_ms: 15,
            seed: 8103,
            ..Default::default()
        });
        let out_heur = heur_solver.solve(&init_state, &spec);
        assert!(!out_heur.recommendations.is_empty());
        assert!(out_heur.simulations > 0);
        assert!(
            heur_solver.par_pool.lock().unwrap().is_none(),
            "1T HeuristicMcts must never initialize PersistentSearchPool / icexiv-solver-* workers"
        );
    }

    #[test]
    fn solve_with_cancel_aborts_promptly_and_leaves_zero_leaked_vloss() {
        let spec = test_recipe_spec(12000, 30000);
        let init_state = ExpertState::initial(&spec);
        let net = make_zero_icxv_evaluator(32, 1);

        // 1. Pre-cancelled flag returns almost immediately without waking workers
        let pre_cancel = AtomicBool::new(true);
        let h_pre = ExpertOnlineSolver::heuristic(ExpertSolverConfig {
            budget_ms: 400,
            num_threads: 4,
            seed: 7001,
            ..Default::default()
        });
        let t0 = Instant::now();
        let out_h_pre = h_pre.solve_with_cancel(&init_state, &spec, Some(&pre_cancel));
        assert!(
            t0.elapsed() < Duration::from_millis(80),
            "pre-cancelled heuristic solve took too long: {:?}",
            t0.elapsed()
        );
        assert_eq!(out_h_pre.simulations, 0);
        assert!(!out_h_pre.recommendations.is_empty());
        assert!(
            h_pre.par_pool.lock().unwrap().is_none(),
            "pre-cancelled solve must not even spawn pool workers"
        );

        let p_pre = ExpertOnlineSolver::rl_puct(
            Arc::clone(&net),
            ExpertSolverConfig {
                budget_ms: 400,
                num_threads: 4,
                seed: 7002,
                enable_adaptive_time: false,
                ..Default::default()
            },
        );
        let t1 = Instant::now();
        let out_p_pre = p_pre.solve_with_cancel(&init_state, &spec, Some(&pre_cancel));
        assert!(
            t1.elapsed() < Duration::from_millis(80),
            "pre-cancelled RL-PUCT solve took too long: {:?}",
            t1.elapsed()
        );
        assert!(!out_p_pre.recommendations.is_empty());
        assert!(
            p_pre.par_pool.lock().unwrap().is_none(),
            "pre-cancelled RL-PUCT must not spawn pool workers"
        );

        // 2. Mid-flight cancellation on 400ms HeuristicMcts (4T) aborts well before budget
        let h_mid = ExpertOnlineSolver::heuristic(ExpertSolverConfig {
            budget_ms: 400,
            num_threads: 4,
            seed: 7003,
            ..Default::default()
        });
        let cancel_h = Arc::new(AtomicBool::new(false));
        let cancel_h_bg = Arc::clone(&cancel_h);
        let trigger_h = thread::spawn(move || {
            thread::sleep(Duration::from_millis(20));
            cancel_h_bg.store(true, Ordering::Release);
        });
        let t2 = Instant::now();
        let out_h_mid = h_mid.solve_with_cancel(&init_state, &spec, Some(&cancel_h));
        let elapsed_h = t2.elapsed();
        trigger_h.join().unwrap();
        assert!(
            elapsed_h < Duration::from_millis(200),
            "mid-flight cancel on 400ms HeuristicMcts must abort promptly, got {elapsed_h:?}"
        );
        assert!(!out_h_mid.recommendations.is_empty());

        // 3. Mid-flight cancellation on 400ms RlPuct (4T, ATM off) aborts promptly with 0 leaked vloss
        let p_mid = ExpertOnlineSolver::rl_puct(
            Arc::clone(&net),
            ExpertSolverConfig {
                budget_ms: 400,
                num_threads: 4,
                seed: 7004,
                enable_adaptive_time: false,
                ..Default::default()
            },
        );
        let cancel_p = Arc::new(AtomicBool::new(false));
        let cancel_p_bg = Arc::clone(&cancel_p);
        let trigger_p = thread::spawn(move || {
            thread::sleep(Duration::from_millis(20));
            cancel_p_bg.store(true, Ordering::Release);
        });
        let t3 = Instant::now();
        let out_p_mid = p_mid.solve_with_cancel(&init_state, &spec, Some(&cancel_p));
        let elapsed_p = t3.elapsed();
        trigger_p.join().unwrap();
        assert!(
            elapsed_p < Duration::from_millis(200),
            "mid-flight cancel on 400ms RlPuct must abort promptly, got {elapsed_p:?}"
        );
        assert!(!out_p_mid.recommendations.is_empty());
        {
            let pool_g = p_mid.par_pool.lock().unwrap();
            let pool = pool_g.as_ref().expect("4T pool initialized");
            let tree = pool.shared_vl_tree.lock().unwrap();
            for e in &tree.arena.edges {
                assert_eq!(e.vloss(), 0, "edge vloss leaked after cancel");
            }
            for b in &tree.arena.branches {
                assert_eq!(b.vloss, 0, "branch vloss leaked after cancel");
            }
        }

        // 4. Mid-flight cancellation on 400ms RlShDet (4T) aborts promptly
        let s_mid = ExpertOnlineSolver::rl_sh_det(
            Arc::clone(&net),
            ExpertSolverConfig {
                budget_ms: 400,
                num_threads: 4,
                seed: 7005,
                ..Default::default()
            },
        );
        let cancel_s = Arc::new(AtomicBool::new(false));
        let cancel_s_bg = Arc::clone(&cancel_s);
        let trigger_s = thread::spawn(move || {
            thread::sleep(Duration::from_millis(20));
            cancel_s_bg.store(true, Ordering::Release);
        });
        let t4 = Instant::now();
        let out_s_mid = s_mid.solve_with_cancel(&init_state, &spec, Some(&cancel_s));
        let elapsed_s = t4.elapsed();
        trigger_s.join().unwrap();
        assert!(
            elapsed_s < Duration::from_millis(200),
            "mid-flight cancel on 400ms RlShDet must abort promptly, got {elapsed_s:?}"
        );
        assert!(!out_s_mid.recommendations.is_empty());
    }

    #[test]
    fn req_q_unmet_guards_skip_premature_completion_while_preserving_req_q_zero_controls() {
        // Build a hard-threshold reqQ > 0 expert spec (water_otter-like, reqQ=17000)
        let mut req_spec = test_recipe_spec(7920, 17240);
        req_spec.job_level = 90;
        req_spec.recipe_job_level = 90;
        req_spec.max_cp = 685;
        req_spec.target_quality = Some(17000);
        req_spec.quality_tiers = [17000, 17000, 17000];
        req_spec.utility_weights = UtilityWeights::hard_threshold();
        req_spec.is_collectable = false;
        req_spec.specialist = false;
        req_spec.base_progress = 214;
        req_spec.base_quality = 243;

        // Build reqQ == 0 controls: Normal HQ, Collectable MultiTier, Collectable TopTier, Pure Completion
        let mut normal_hq = req_spec.clone();
        normal_hq.is_expert = false;
        normal_hq.target_quality = None;
        normal_hq.quality_tiers = [17240, 17240, 17240];
        normal_hq.utility_weights = UtilityWeights::hq_with_full_bonus(0.25);

        let mut coll_multi = req_spec.clone();
        coll_multi.is_collectable = true;
        coll_multi.target_quality = Some(16000);
        coll_multi.quality_tiers = [8000, 12000, 16000];
        coll_multi.utility_weights = UtilityWeights::multi_tier(0.25, 0.30, 0.45);

        let coll_top = CollectibleGoalMode::TopTier.apply_to_spec(&coll_multi);

        let mut pure_comp = req_spec.clone();
        pure_comp.max_quality = 0;
        pure_comp.target_quality = None;
        pure_comp.quality_tiers = [0, 0, 0];
        pure_comp.utility_weights = UtilityWeights::pure_completion();

        // 1. Predicate classification: ONLY true reqQ > 0 non-collectable hard-threshold returns Some(reqQ)
        assert_eq!(hard_threshold_required_quality(&req_spec), Some(17000));
        assert_eq!(hard_threshold_required_quality(&normal_hq), None);
        assert_eq!(hard_threshold_required_quality(&coll_multi), None);
        assert_eq!(hard_threshold_required_quality(&coll_top), None);
        assert_eq!(hard_threshold_required_quality(&pure_comp), None);

        // 2. is_unsafe_low_dur_gamble at dur = 15 with MasterMend available:
        //    - reqQ > 0 && quality < reqQ: allows non-lethal HastyTouch / DaringTouch / RapidSynthesis
        //    - reqQ > 0 && quality >= reqQ: keeps blocking low-dur gambles
        //    - reqQ == 0 controls (Normal HQ, Collectable MultiTier & TopTier): keeps blocking low-dur gambles
        let mut low_dur_unmet = ExpertState::initial(&req_spec);
        low_dur_unmet.step = 15;
        low_dur_unmet.durability = 15;
        low_dur_unmet.cp = 100;
        low_dur_unmet.progress = 5000;
        low_dur_unmet.quality = 14000;
        low_dur_unmet.condition = CraftCondition::Centered;
        low_dur_unmet.buffs.expedience = true;
        low_dur_unmet.buffs.trained_perfection_available = false;
        assert!(has_safe_durability_recovery(&low_dur_unmet, &req_spec));
        assert!(!is_unsafe_low_dur_gamble(
            &low_dur_unmet,
            &req_spec,
            ExpertAction::HastyTouch
        ));
        assert!(!is_unsafe_low_dur_gamble(
            &low_dur_unmet,
            &req_spec,
            ExpertAction::DaringTouch
        ));
        assert!(!is_unsafe_low_dur_gamble(
            &low_dur_unmet,
            &req_spec,
            ExpertAction::RapidSynthesis
        ));
        // Still blocks lethal RNG gambles where d_cost >= durability
        let mut lethal_gamble_st = low_dur_unmet;
        lethal_gamble_st.durability = 10;
        assert!(is_unsafe_low_dur_gamble(
            &lethal_gamble_st,
            &req_spec,
            ExpertAction::HastyTouch
        ));
        // Sturdy (d_cost = 5 < dur = 10) is non-lethal -> allowed when reqQ unmet!
        lethal_gamble_st.condition = CraftCondition::Sturdy;
        assert!(!is_unsafe_low_dur_gamble(
            &lethal_gamble_st,
            &req_spec,
            ExpertAction::HastyTouch
        ));

        // Once quality >= reqQ, existing low-dur gamble protection is restored
        let mut low_dur_met = low_dur_unmet;
        low_dur_met.quality = 17000;
        assert!(is_unsafe_low_dur_gamble(
            &low_dur_met,
            &req_spec,
            ExpertAction::HastyTouch
        ));

        // All reqQ == 0 controls preserve existing low-dur gamble protection 100%
        for ctrl in [&normal_hq, &coll_multi, &coll_top] {
            assert!(
                is_unsafe_low_dur_gamble(&low_dur_unmet, ctrl, ExpertAction::HastyTouch),
                "reqQ==0 control {} must keep is_unsafe_low_dur_gamble active",
                ctrl.name_cn
            );
            assert!(is_unsafe_low_dur_gamble(
                &low_dur_unmet,
                ctrl,
                ExpertAction::RapidSynthesis
            ));
        }

        // 3. Under-reqQ early finish detection & terminal evaluation
        let mut near_finish_unmet = ExpertState::initial(&req_spec);
        near_finish_unmet.step = 20;
        near_finish_unmet.durability = 10;
        near_finish_unmet.cp = 40;
        near_finish_unmet.progress = 7800; // 1 BasicSynthesis (256) finishes progress!
        near_finish_unmet.quality = 15500; // < 17000 reqQ
        near_finish_unmet.condition = CraftCondition::Normal;
        near_finish_unmet.buffs.trained_perfection_available = false;

        assert!(is_under_req_q_early_finish(
            &near_finish_unmet,
            &req_spec,
            ExpertAction::BasicSynthesis
        ));
        assert!(is_under_req_q_early_finish(
            &near_finish_unmet,
            &req_spec,
            ExpertAction::CarefulSynthesis
        ));
        assert!(is_under_req_q_early_finish(
            &near_finish_unmet,
            &req_spec,
            ExpertAction::RapidSynthesis
        ));
        assert!(!is_under_req_q_early_finish(
            &near_finish_unmet,
            &req_spec,
            ExpertAction::Observe
        ));
        // FinalAppraisal prevents completion -> not an early finish
        let mut with_fa = near_finish_unmet;
        with_fa.buffs.final_appraisal = 5;
        assert!(!is_under_req_q_early_finish(
            &with_fa,
            &req_spec,
            ExpertAction::BasicSynthesis
        ));
        // DelicateSynthesis that hits reqQ in the same step IS allowed!
        let mut delicate_win = near_finish_unmet;
        delicate_win.quality = 16900;
        delicate_win.buffs.inner_quiet = 10;
        assert!(!is_under_req_q_early_finish(
            &delicate_win,
            &req_spec,
            ExpertAction::DelicateSynthesis
        ));
        // DelicateSynthesis that still falls short of reqQ IS blocked!
        let mut delicate_fail = near_finish_unmet;
        delicate_fail.quality = 15000;
        delicate_fail.buffs.inner_quiet = 0;
        assert!(is_under_req_q_early_finish(
            &delicate_fail,
            &req_spec,
            ExpertAction::DelicateSynthesis
        ));
        // reqQ == 0 controls are NEVER flagged as under-reqQ early finish
        for ctrl in [&normal_hq, &coll_multi, &coll_top, &pure_comp] {
            assert!(!is_under_req_q_early_finish(
                &near_finish_unmet,
                ctrl,
                ExpertAction::BasicSynthesis
            ));
        }

        // Terminal eval for under-reqQ completed state must incur BROKEN_TERMINAL_PENALTY_STEPS
        // and zero completion_eps so -lambda * steps never rewards suicide completion!
        let net = make_zero_icxv_evaluator(16, 0);
        let ctx_req = RlStaticEvalContext::new(&req_spec, &net, 0.38, None);
        assert_eq!(ctx_req.hard_req_q, Some(17000));
        assert_eq!(ctx_req.completion_eps, 0.0);
        let mut failed_done = near_finish_unmet;
        failed_done.progress = req_spec.max_progress;
        let eval_fail = rl_terminal_eval(&failed_done, &req_spec, &ctx_req);
        assert_eq!(eval_fail.value, 0.0);
        assert_eq!(
            eval_fail.expected_steps,
            Some(BROKEN_TERMINAL_PENALTY_STEPS)
        );

        let mut ok_done = failed_done;
        ok_done.quality = 17000;
        let eval_ok = rl_terminal_eval(&ok_done, &req_spec, &ctx_req);
        assert_eq!(eval_ok.value, 1.0);
        assert_eq!(eval_ok.expected_steps, Some(0.0));

        // reqQ == 0 controls keep HARD_THRESHOLD_COMPLETION_EPS and 0.0 terminal steps
        let ctx_ctrl = RlStaticEvalContext::new(&coll_top, &net, 0.38, None);
        assert_eq!(ctx_ctrl.hard_req_q, None);
        assert_eq!(ctx_ctrl.completion_eps, HARD_THRESHOLD_COMPLETION_EPS);
        let eval_ctrl = rl_terminal_eval(&failed_done, &coll_top, &ctx_ctrl);
        assert_eq!(eval_ctrl.expected_steps, Some(0.0));

        // 4. End-to-end RL solver checks at dur = 10, near progress finish, quality < reqQ:
        //    Non-finishing actions (Observe / PrudentTouch) exist, so NO RL engine may pick an
        //    under-reqQ finishing action!
        for engine in [
            ExpertSolverEngine::PureRl,
            ExpertSolverEngine::RlPuct,
            ExpertSolverEngine::RlShDet,
        ] {
            let cfg = ExpertSolverConfig {
                budget_ms: 15,
                num_threads: 1,
                seed: 87801,
                enable_adaptive_time: false,
                ..Default::default()
            };
            let solver = ExpertOnlineSolver::with_engine(engine, Some(Arc::clone(&net)), cfg);
            let out = solver.solve(&near_finish_unmet, &req_spec);
            assert!(
                !out.recommendations.is_empty(),
                "{engine:?} must return recommendations"
            );
            let top = out.recommendations[0].action;
            assert!(
                !is_under_req_q_early_finish(&near_finish_unmet, &req_spec, top),
                "{engine:?} must NOT pick under-reqQ early finish {top:?} when non-finishing actions exist"
            );
        }

        // 5. Once quality >= reqQ at dur = 10, kill-zone / completion oracle finishes cleanly!
        let mut near_finish_met = near_finish_unmet;
        near_finish_met.quality = 17000;
        for engine in [
            ExpertSolverEngine::PureRl,
            ExpertSolverEngine::RlPuct,
            ExpertSolverEngine::RlShDet,
        ] {
            let cfg = ExpertSolverConfig {
                budget_ms: 15,
                num_threads: 1,
                seed: 87802,
                ..Default::default()
            };
            let solver = ExpertOnlineSolver::with_engine(engine, Some(Arc::clone(&net)), cfg);
            let out = solver.solve(&near_finish_met, &req_spec);
            assert!(
                out.in_deterministic_kill_zone,
                "{engine:?} must enter kill zone when quality >= reqQ"
            );
            assert_eq!(out.win_prob, 1.0);
            let top = out.recommendations[0].action;
            assert!(
                near_finish_met
                    .progress
                    .saturating_add(ExpertSim::progress_gain(&near_finish_met, &req_spec, top))
                    >= req_spec.max_progress,
                "{engine:?} must finish progress cleanly once quality >= reqQ, got {top:?}"
            );
        }

        // 6. Dead-end state (reqQ > 0, quality < reqQ, dur = 10, cp = 0: every legal action either
        //    breaks durability or finishes under reqQ): every engine degrades cleanly without panic!
        let mut dead_end = near_finish_unmet;
        dead_end.cp = 0;
        dead_end.buffs.expedience = false;
        let legal_dead = ExpertSim::legal_actions(&dead_end, &req_spec);
        assert!(!legal_dead.is_empty());
        assert!(legal_dead.iter().all(|&a| {
            is_instant_break(&dead_end, &req_spec, a)
                || is_under_req_q_early_finish(&dead_end, &req_spec, a)
        }));
        for engine in [
            ExpertSolverEngine::PureRl,
            ExpertSolverEngine::RlPuct,
            ExpertSolverEngine::RlShDet,
            ExpertSolverEngine::HeuristicMcts,
        ] {
            let cfg = ExpertSolverConfig {
                budget_ms: 10,
                num_threads: 1,
                seed: 87803,
                ..Default::default()
            };
            let solver = ExpertOnlineSolver::with_engine(engine, Some(Arc::clone(&net)), cfg);
            let out = solver.solve(&dead_end, &req_spec);
            assert!(
                !out.recommendations.is_empty(),
                "{engine:?} must degrade cleanly on dead-end state"
            );
            assert!(
                ExpertSim::is_legal(&dead_end, &req_spec, out.recommendations[0].action),
                "{engine:?} dead-end fallback must return a legal action"
            );
        }

        // Dead-end with cp = 5 (only 0-step FinalAppraisal is non-hazard): RL engines must NOT
        // loop FinalAppraisal until cp = 0; they fall back cleanly to step-advancing legal actions.
        let mut dead_end_fa = dead_end;
        dead_end_fa.cp = 5;
        let (fa_cands, fa_len, _) =
            legal_safe_actions_stack(&dead_end_fa, &req_spec, None, RL_NUM_ACTIONS);
        assert!(fa_len > 0);
        assert!(
            !fa_cands[..fa_len].contains(&ExpertAction::FinalAppraisal),
            "dead-end fallback must not loop 0-step FinalAppraisal when no step-advancing recovery exists"
        );

        // 7. reqQ == 0 control at dur = 10, cp = 7, near progress finish (low-dur completion safety):
        //    PureRl / RlPuct / RlShDet MUST retain ProgressFinishOracle completion mask!
        let mut ctrl_salvage = near_finish_unmet;
        ctrl_salvage.cp = 7;
        ctrl_salvage.quality = 10000; // between tier 1 (8000) and tier 2 (12000) on coll_multi
        for engine in [
            ExpertSolverEngine::PureRl,
            ExpertSolverEngine::RlPuct,
            ExpertSolverEngine::RlShDet,
        ] {
            let cfg = ExpertSolverConfig {
                budget_ms: 15,
                num_threads: 1,
                seed: 87804,
                enable_adaptive_time: false,
                ..Default::default()
            };
            let solver = ExpertOnlineSolver::with_engine(engine, Some(Arc::clone(&net)), cfg);
            let out = solver.solve(&ctrl_salvage, &coll_multi);
            assert!(!out.recommendations.is_empty());
            let top = out.recommendations[0].action;
            assert!(
                !is_instant_break(&ctrl_salvage, &coll_multi, top),
                "reqQ==0 control {engine:?} must keep low-dur safety guard and never instant-break"
            );
        }
    }

    #[test]
    fn req_q_low_win_prob_and_dur10_oracle_regression_checks() {
        // Synthetic ICXV evaluator with u_mean ~ sigmoid(-6.0) ~ 0.00247 (< 0.02 -> triggers
        // prioritize_completion on reqQ == 0!), p_comp ~ 0.00247, and strong policy prior on Observe.
        let make_low_u_net = |favored: ExpertAction, boost: f32| -> Arc<MlpPolicyValueEvaluator> {
            let f_dim = crate::features_v1::ICXV_FEATURE_DIM_V1;
            let num_actions = RL_NUM_ACTIONS;
            let hidden = 16usize;
            let head_spec = HeadSpec {
                entries: vec![
                    HeadSpecEntry {
                        head_kind: HeadKind::URaw,
                        offset: 0,
                        dim: 1,
                        transform: HeadTransform::Sigmoid,
                        flags: 1,
                        range_min: 0.0,
                        range_max: 1.0,
                    },
                    HeadSpecEntry {
                        head_kind: HeadKind::ESteps,
                        offset: 1,
                        dim: 1,
                        transform: HeadTransform::Sigmoid,
                        flags: 1,
                        range_min: 0.0,
                        range_max: 80.0,
                    },
                    HeadSpecEntry {
                        head_kind: HeadKind::PComp,
                        offset: 2,
                        dim: 1,
                        transform: HeadTransform::Sigmoid,
                        flags: 1,
                        range_min: 0.0,
                        range_max: 1.0,
                    },
                    HeadSpecEntry {
                        head_kind: HeadKind::PFull,
                        offset: 3,
                        dim: 1,
                        transform: HeadTransform::Sigmoid,
                        flags: 1,
                        range_min: 0.0,
                        range_max: 1.0,
                    },
                    HeadSpecEntry {
                        head_kind: HeadKind::EQualityRatio,
                        offset: 4,
                        dim: 1,
                        transform: HeadTransform::Sigmoid,
                        flags: 1,
                        range_min: 0.0,
                        range_max: 1.0,
                    },
                    HeadSpecEntry {
                        head_kind: HeadKind::PTier1,
                        offset: 5,
                        dim: 1,
                        transform: HeadTransform::Sigmoid,
                        flags: 1,
                        range_min: 0.0,
                        range_max: 1.0,
                    },
                    HeadSpecEntry {
                        head_kind: HeadKind::PTier2,
                        offset: 6,
                        dim: 1,
                        transform: HeadTransform::Sigmoid,
                        flags: 1,
                        range_min: 0.0,
                        range_max: 1.0,
                    },
                    HeadSpecEntry {
                        head_kind: HeadKind::PTier3,
                        offset: 7,
                        dim: 1,
                        transform: HeadTransform::Sigmoid,
                        flags: 1,
                        range_min: 0.0,
                        range_max: 1.0,
                    },
                ],
            };
            let mut policy = LinearParams::zeros(num_actions, hidden);
            policy.bias[action_index(favored)] = boost;
            let mut value = LinearParams::zeros(8, hidden);
            value.bias[0] = -6.0; // URaw ~ 0.00247 (< 0.02!)
            value.bias[1] = -2.0; // ESteps ~ 9.5
            value.bias[2] = -6.0; // PComp ~ 0.00247
            value.bias[3] = -6.0; // PFull ~ 0.00247
            let ckpt = IcxvCheckpoint {
                header: IcxvHeader {
                    abi_version: ICXV_ABI_VERSION_V1,
                    header_size: ICXV_HEADER_SIZE as u16,
                    tlv_count: 3,
                    flags: ICXV_FLAG_HAS_HEAD_ACT,
                    weight_dtype: WeightDtype::Fp32,
                    backbone_id: BackboneId::PreLnSilu,
                    reserved0: 0,
                    feature_dim: f_dim as u16,
                    hidden_dim: hidden as u16,
                    ff_dim: hidden as u16,
                    num_blocks: 0,
                    num_actions: num_actions as u16,
                    num_value_logits: 8,
                    reserved1: 0,
                    feature_mask_lo: ICXV_DEFAULT_FEATURE_MASK_LO,
                    feature_mask_hi: ICXV_DEFAULT_FEATURE_MASK_HI,
                    tensor_offset: 0,
                    tensor_bytes: 0,
                },
                action_table: canonical_action_table_v1(),
                feature_schema: canonical_feature_schema_v1(),
                head_spec,
                film_spec: None,
                metadata_json: None,
                weights: IcxvWeights {
                    stem: LinearParams::zeros(hidden, f_dim),
                    film: None,
                    blocks: Vec::new(),
                    head_ln: LayerNormParams::identity(hidden),
                    policy,
                    value,
                },
                fnv1a_64: 0,
                sha256: [0u8; 32],
            };
            let bytes = ckpt.to_bytes().expect("serialize low-u ICXV");
            Arc::new(MlpPolicyValueEvaluator::from_bytes(&bytes).expect("load low-u ICXV"))
        };

        let mut req_spec = test_recipe_spec(7920, 17240);
        req_spec.job_level = 90;
        req_spec.recipe_job_level = 90;
        req_spec.max_cp = 685;
        req_spec.target_quality = Some(17000);
        req_spec.quality_tiers = [17000, 17000, 17000];
        req_spec.utility_weights = UtilityWeights::hard_threshold();
        req_spec.is_collectable = false;
        req_spec.specialist = false;
        req_spec.base_progress = 214;
        req_spec.base_quality = 243;

        let mut normal_hq = req_spec.clone();
        normal_hq.is_expert = false;
        normal_hq.target_quality = None;
        normal_hq.quality_tiers = [17240, 17240, 17240];
        normal_hq.utility_weights = UtilityWeights::hq_with_full_bonus(0.25);

        // Test A: dur = 10, cp = 106, progress = 6500 (prog_rem = 1420: MasterMend 88 CP -> dur=40,
        //         cp=18 -> Veneration + 4x BasicSynthesis = 1540 >= 1420 finishes deterministically;
        //         Observe drops cp to 99 so neither MasterMend+Veneration (106 CP) nor 10-dur lines
        //         (max 1155) can reach 1420 -> ProgressFinishOracle masks Observe out!)
        let mut dur10_state = ExpertState::initial(&req_spec);
        dur10_state.step = 20;
        dur10_state.durability = 10;
        dur10_state.cp = 106;
        dur10_state.progress = 6500;
        dur10_state.quality = 14000;
        dur10_state.condition = CraftCondition::Normal;
        dur10_state.buffs.trained_perfection_available = false;

        // Confirm ProgressFinishOracle itself considers MasterMend safe and Observe unsafe here
        let (mask, has_safe) = with_tls_finish_oracle(|o| {
            let (_, _, m, hs) =
                o.safe_action_mask_stack(&dur10_state, &req_spec, UNLIMITED_FINISH_HORIZON);
            (m, hs)
        });
        assert!(has_safe);
        assert!(mask[ExpertAction::MasterMend.bit_index() as usize]);
        assert!(!mask[ExpertAction::Observe.bit_index() as usize]);

        let net_obs = make_low_u_net(ExpertAction::Observe, 6.0);
        for engine in [ExpertSolverEngine::RlPuct, ExpertSolverEngine::RlShDet] {
            let cfg = ExpertSolverConfig {
                budget_ms: 15,
                num_threads: 1,
                top_k: 8,
                seed: 87810,
                enable_adaptive_time: false,
                ..Default::default()
            };
            // On reqQ > 0 && quality < reqQ: use_root_oracle MUST be off, so Observe is NOT masked
            // out and receives search visits!
            let solver_req =
                ExpertOnlineSolver::with_engine(engine, Some(Arc::clone(&net_obs)), cfg.clone());
            let out_req = solver_req.solve(&dur10_state, &req_spec);
            assert!(
                out_req
                    .recommendations
                    .iter()
                    .any(|r| r.action == ExpertAction::Observe && r.visits > 0),
                "{engine:?} on unmet reqQ>0 at dur=10 must NOT apply oracle mask that bans Observe, recs={:?}",
                out_req
                    .recommendations
                    .iter()
                    .map(|r| (r.action, r.visits))
                    .collect::<Vec<_>>()
            );

            // On reqQ == 0 control (Normal HQ): use_root_oracle MUST stay ON -> masks Observe (0 visits), picks MasterMend!
            let solver_ctrl =
                ExpertOnlineSolver::with_engine(engine, Some(Arc::clone(&net_obs)), cfg);
            let out_ctrl = solver_ctrl.solve(&dur10_state, &normal_hq);
            assert!(
                !out_ctrl
                    .recommendations
                    .iter()
                    .any(|r| r.action == ExpertAction::Observe && r.visits > 0),
                "{engine:?} on reqQ==0 control at dur=10 must mask Observe via ProgressFinishOracle"
            );
            assert_eq!(
                out_ctrl.recommendations[0].action,
                ExpertAction::MasterMend,
                "{engine:?} on reqQ==0 control at dur=10 must keep ProgressFinishOracle guard intact"
            );
        }

        // Test B: prioritize_completion (u_best < 0.02) at dur = 20 (above dur<=10 oracle threshold):
        //         progress = 7800 (1 BasicSynthesis finishes craft with comp=1.0), quality = 0.
        //         On Normal HQ (reqQ==0): u_best < 0.02 triggers prioritize_completion -> picks BasicSynthesis (comp=1.0)!
        //         On reqQ > 0 && quality < reqQ: BasicSynthesis is blocked & prioritize_completion is OFF -> picks Observe!
        let mut low_u_state = dur10_state;
        low_u_state.durability = 20;
        low_u_state.cp = 7; // Only Observe (7 CP) and 0-CP actions (BasicSynthesis / HastyTouch) are legal!
        low_u_state.progress = 7800;
        low_u_state.quality = 0;

        // Mild Observe preference so both Observe and BasicSynthesis clear min_trusted_visits
        let net_low_u_mild = make_low_u_net(ExpertAction::Observe, 0.3);
        for engine in [ExpertSolverEngine::RlPuct, ExpertSolverEngine::RlShDet] {
            let cfg = ExpertSolverConfig {
                budget_ms: 15,
                num_threads: 1,
                seed: 87811,
                enable_adaptive_time: false,
                ..Default::default()
            };
            let solver_req = ExpertOnlineSolver::with_engine(
                engine,
                Some(Arc::clone(&net_low_u_mild)),
                cfg.clone(),
            );
            let out_req = solver_req.solve(&low_u_state, &req_spec);
            assert!(
                !is_under_req_q_early_finish(
                    &low_u_state,
                    &req_spec,
                    out_req.recommendations[0].action
                ),
                "{engine:?} on unmet reqQ>0 with u_best<0.02 must NOT prioritize early completion, got {:?}",
                out_req.recommendations[0].action
            );

            let solver_ctrl =
                ExpertOnlineSolver::with_engine(engine, Some(Arc::clone(&net_low_u_mild)), cfg);
            let out_ctrl = solver_ctrl.solve(&low_u_state, &normal_hq);
            let top_ctrl = out_ctrl.recommendations[0].action;
            assert!(
                low_u_state
                    .progress
                    .saturating_add(ExpertSim::progress_gain(&low_u_state, &normal_hq, top_ctrl))
                    >= normal_hq.max_progress,
                "{engine:?} on reqQ==0 control with u_best<0.02 must retain prioritize_completion salvage, got {top_ctrl:?}"
            );
        }
    }

    fn make_level_test_spec(
        job_level: u8,
        base_progress: u32,
        max_progress: u32,
    ) -> ExpertRecipeSpec {
        ExpertRecipeSpec {
            name_cn: format!("Lv{job_level} 技能解锁校验配方"),
            recipe_level: u16::from(job_level),
            max_progress,
            max_quality: 1000,
            max_durability: 40,
            base_progress,
            base_quality: 100,
            req_craftsmanship: 0,
            job_level,
            max_cp: 400,
            is_expert: false,
            is_collectable: false,
            manipulation_unlocked: job_level >= 65,
            specialist: false,
            conditions: ConditionWeights::standard_recipe(),
            recipe_id: None,
            target_quality: None,
            recipe_job_level: job_level,
            stellar_steady_hand_charges: 0,
            material_miracle_charges: 0,
            match_source: RecipeMatchSource::ManualPreset,
            splendorous_good_bonus: false,
            quality_tiers: [1000, 1000, 1000],
            utility_weights: UtilityWeights::continuous_hq(),
        }
    }

    #[test]
    fn finish_reserve_and_det_finish_respect_job_level_unlocks() {
        // 0. Potency table gates CarefulSynthesis (Lv62) and Groundwork (Lv72)
        assert_eq!(
            base_normal_synth_potencies(&make_level_test_spec(10, 100, 1000)),
            (100, 0, 0)
        );
        assert_eq!(
            base_normal_synth_potencies(&make_level_test_spec(61, 100, 1000)),
            (120, 0, 0)
        );
        assert_eq!(
            base_normal_synth_potencies(&make_level_test_spec(62, 100, 1000)),
            (120, 150, 0)
        );
        assert_eq!(
            base_normal_synth_potencies(&make_level_test_spec(71, 100, 1000)),
            (120, 150, 0)
        );
        assert_eq!(
            base_normal_synth_potencies(&make_level_test_spec(72, 100, 1000)),
            (120, 150, 300)
        );
        assert_eq!(
            base_normal_synth_potencies(&make_level_test_spec(100, 100, 1000)),
            (120, 180, 360)
        );

        // 1. Lv < 15: Veneration (Lv15), CarefulSynthesis (Lv62), Groundwork (Lv72) are ALL locked
        // 1a. Lv5 also lacks MasterMend (Lv7): dur=10, cp=100, prog_rem=150 cannot finish deterministically
        {
            let mut spec = make_level_test_spec(5, 100, 150);
            spec.manipulation_unlocked = true; // even if flag is stale, Lv5 < Lv65 must block it
            let mut st = ExpertState::initial(&spec);
            st.step = 5;
            st.durability = 10;
            st.cp = 100;
            st.buffs.trained_perfection_available = true; // stale default must be gated by Lv100
            let res = compute_finish_reserve(&st, &spec);
            assert_eq!((res.min_dur, res.min_cp, res.min_steps), (11, 0, 2));
            assert!(
                !can_finish_deterministically(&st, &spec),
                "Lv5 must not assume MasterMend/Veneration/CarefulSynthesis/TrainedPerfection"
            );
            assert!(!with_tls_finish_oracle(|o| {
                o.can_finish(&st, &spec, UNLIMITED_FINISH_HORIZON)
            }));
        }

        // 1b. Lv10 has MasterMend (Lv7) but lacks Veneration (Lv15) and CarefulSynthesis (Lv62)
        {
            let spec = make_level_test_spec(10, 100, 150);
            let mut st = ExpertState::initial(&spec);
            st.step = 5;
            st.durability = 10;
            st.cp = 50; // enough for locked Careful(7)/Vene(18), insufficient for MasterMend(88)
            let res = compute_finish_reserve(&st, &spec);
            assert_eq!((res.min_dur, res.min_cp, res.min_steps), (11, 0, 2));
            assert!(
                !can_finish_deterministically(&st, &spec),
                "Lv10 must not assume Veneration or CarefulSynthesis at dur=10, cp=50"
            );
            assert!(!with_tls_finish_oracle(|o| {
                o.can_finish(&st, &spec, UNLIMITED_FINISH_HORIZON)
            }));

            // With 88 CP, MasterMend (Lv7) + 2x BasicSynthesis IS deterministically finishable
            st.cp = 88;
            assert!(can_finish_deterministically(&st, &spec));
            assert!(with_tls_finish_oracle(|o| {
                o.can_finish(&st, &spec, UNLIMITED_FINISH_HORIZON)
            }));

            // Larger prog_rem=450 at Lv14: 5x BasicSynthesis needs 41 dur; dur=10 + 1x MasterMend(88) -> 40 dur < 41
            let spec14 = make_level_test_spec(14, 100, 450);
            let mut st14 = ExpertState::initial(&spec14);
            st14.step = 5;
            st14.durability = 10;
            st14.cp = 106; // 88 + 18: would finish if Veneration were unlocked, impossible at Lv14!
            let res14 = compute_finish_reserve(&st14, &spec14);
            assert_eq!((res14.min_dur, res14.min_cp, res14.min_steps), (41, 0, 5));
            assert!(
                !can_finish_deterministically(&st14, &spec14),
                "Lv14 must not assume Veneration (Lv15) for large remaining progress"
            );
            assert!(!with_tls_finish_oracle(|o| {
                o.can_finish(&st14, &spec14, UNLIMITED_FINISH_HORIZON)
            }));
        }

        // 2. Lv 15..61: Veneration unlocked, CarefulSynthesis (Lv62) & Groundwork (Lv72) locked
        {
            // Lv15: Veneration + BasicSynthesis finishes prog_rem=150 at dur=10, cp=18, but NOT at cp=7
            let spec15 = make_level_test_spec(15, 100, 150);
            let mut st15 = ExpertState::initial(&spec15);
            st15.step = 5;
            st15.durability = 10;
            st15.cp = 7;
            assert!(
                !can_finish_deterministically(&st15, &spec15),
                "Lv15 must not assume CarefulSynthesis (7 CP)"
            );
            assert!(!with_tls_finish_oracle(|o| {
                o.can_finish(&st15, &spec15, UNLIMITED_FINISH_HORIZON)
            }));
            st15.cp = 18;
            assert!(
                can_finish_deterministically(&st15, &spec15),
                "Lv15 should recognize Veneration(18 CP) + BasicSynthesis"
            );
            assert!(with_tls_finish_oracle(|o| {
                o.can_finish(&st15, &spec15, UNLIMITED_FINISH_HORIZON)
            }));

            // Lv61: still 1 level below CarefulSynthesis (Lv62)
            let spec61 = make_level_test_spec(61, 100, 225);
            let mut st61 = ExpertState::initial(&spec61);
            st61.step = 5;
            st61.durability = 10;
            st61.cp = 25; // enough for locked Veneration+CarefulSynthesis, insufficient for 2x Basic
            assert!(
                !can_finish_deterministically(&st61, &spec61),
                "Lv61 must not assume Veneration+CarefulSynthesis"
            );
            assert!(!with_tls_finish_oracle(|o| {
                o.can_finish(&st61, &spec61, UNLIMITED_FINISH_HORIZON)
            }));

            // Lv61 large progress (prog_rem=450): Veneration + 3x BasicSynthesis needs 21 dur, 18 CP
            let mut spec61_big = make_level_test_spec(61, 100, 450);
            spec61_big.manipulation_unlocked = true; // Lv61 < Lv65 must ignore stale flag
            let mut st61_big = ExpertState::initial(&spec61_big);
            st61_big.step = 5;
            st61_big.durability = 20;
            st61_big.cp = 36;
            let res61 = compute_finish_reserve(&st61_big, &spec61_big);
            assert_eq!((res61.min_dur, res61.min_cp, res61.min_steps), (21, 18, 4));
            assert!(
                !can_finish_deterministically(&st61_big, &spec61_big),
                "Lv61 must not assume Groundwork or CarefulSynthesis at dur=20, cp=36"
            );
            assert!(!with_tls_finish_oracle(|o| {
                o.can_finish(&st61_big, &spec61_big, UNLIMITED_FINISH_HORIZON)
            }));

            // Lv61 with 0 CP and 30 dur on prog_rem=350: pure 0-CP 3x BasicSynthesis (360 >= 350) works
            let spec61_zero = make_level_test_spec(61, 100, 350);
            let mut st61_zero = ExpertState::initial(&spec61_zero);
            st61_zero.step = 5;
            st61_zero.durability = 30;
            st61_zero.cp = 0;
            assert!(can_finish_deterministically(&st61_zero, &spec61_zero));
            assert!(with_tls_finish_oracle(|o| {
                o.can_finish(&st61_zero, &spec61_zero, UNLIMITED_FINISH_HORIZON)
            }));

            // Lv49 must not enter Byregot finisher window (unlocks Lv50)
            let spec49 = make_level_test_spec(49, 100, 500);
            let mut st49 = ExpertState::initial(&spec49);
            st49.step = 10;
            st49.buffs.inner_quiet = 10;
            assert!(!should_enter_byregot_finisher(&st49, &spec49));
        }

        // 3. Lv 62..71: CarefulSynthesis unlocked, Groundwork (Lv72) still locked
        {
            let spec62 = make_level_test_spec(62, 100, 225);
            let mut st62 = ExpertState::initial(&spec62);
            st62.step = 5;
            st62.durability = 10;
            st62.cp = 25;
            assert!(
                can_finish_deterministically(&st62, &spec62),
                "Lv62 should unlock Veneration + CarefulSynthesis (225 prog, 25 CP, 1 dur)"
            );
            assert!(with_tls_finish_oracle(|o| {
                o.can_finish(&st62, &spec62, UNLIMITED_FINISH_HORIZON)
            }));

            // Lv71 with bp=100, prog_rem=450, dur=20, cp=18, veneration=1:
            // Groundwork (Lv72) would finish in 1 step (450 prog, 18 CP, 20 dur),
            // whereas Lv71 only has CarefulSynthesis (225 with vene + 150 without = 375 < 450).
            let spec71 = make_level_test_spec(71, 100, 450);
            let mut st71 = ExpertState::initial(&spec71);
            st71.step = 5;
            st71.durability = 20;
            st71.cp = 18;
            st71.buffs.veneration = 1;
            let res71 = compute_finish_reserve(&st71, &spec71);
            assert_eq!(
                (res71.min_dur, res71.min_cp, res71.min_steps),
                (11, 32, 3),
                "Lv71 must reserve Veneration + 2x CarefulSynthesis, never locked Groundwork"
            );
            assert!(
                !can_finish_deterministically(&st71, &spec71),
                "Lv71 must not assume Groundwork (Lv72) for prog_rem=450 at dur=20, cp=18, vene=1"
            );
            assert!(!with_tls_finish_oracle(|o| {
                o.can_finish(&st71, &spec71, UNLIMITED_FINISH_HORIZON)
            }));

            // Lv71 with stale trained_perfection_available=true must not assume Groundwork + TrainedPerfection
            let spec71_tp = make_level_test_spec(71, 100, 300);
            let mut st71_tp = ExpertState::initial(&spec71_tp);
            st71_tp.step = 5;
            st71_tp.durability = 10;
            st71_tp.cp = 18;
            st71_tp.buffs.trained_perfection_available = true;
            assert!(
                !can_finish_deterministically(&st71_tp, &spec71_tp),
                "Lv71 must not assume locked Groundwork or TrainedPerfection at dur=10, cp=18"
            );
            assert!(!with_tls_finish_oracle(|o| {
                o.can_finish(&st71_tp, &spec71_tp, UNLIMITED_FINISH_HORIZON)
            }));

            // Lv64 large progress (prog_rem=900, bp=100): Veneration + 4x CarefulSynthesis (31 dur, 46 CP)
            // rather than locked Groundwork (40 dur, 54 CP), so dur=35, cp=50 IS deterministically finishable.
            let spec64 = make_level_test_spec(64, 100, 900);
            let mut st64 = ExpertState::initial(&spec64);
            st64.step = 5;
            st64.durability = 35;
            st64.cp = 50;
            let res64 = compute_finish_reserve(&st64, &spec64);
            assert_eq!((res64.min_dur, res64.min_cp, res64.min_steps), (31, 46, 5));
            assert!(
                can_finish_deterministically(&st64, &spec64),
                "Lv64 should finish prog_rem=900 via Veneration + 4x CarefulSynthesis (31 dur, 46 CP)"
            );
            assert!(with_tls_finish_oracle(|o| {
                o.can_finish(&st64, &spec64, UNLIMITED_FINISH_HORIZON)
            }));

            // Lv65 pick_finish_progress_action should open Veneration when prog_rem > p_careful (150)
            // even though prog_rem <= locked p_ground (300).
            let spec65 = make_level_test_spec(65, 100, 260);
            let mut st65 = ExpertState::initial(&spec65);
            st65.step = 5;
            st65.durability = 30;
            st65.cp = 50;
            st65.quality = spec65.max_quality;
            assert_eq!(
                pick_finish_progress_action(&st65, &spec65),
                Some(ExpertAction::Veneration),
                "Lv65 finish progress should compare against unlocked p_careful, not locked p_ground"
            );
        }

        // 4. Lv 72+ and Lv 100: Groundwork unlocked, exact existing behavior preserved
        {
            let spec72 = make_level_test_spec(72, 100, 900);
            let mut st72 = ExpertState::initial(&spec72);
            st72.step = 5;
            st72.durability = 40;
            st72.cp = 54;
            let res72 = compute_finish_reserve(&st72, &spec72);
            assert_eq!(
                (res72.min_dur, res72.min_cp, res72.min_steps),
                (40, 54, 3),
                "Lv72 unlocks Groundwork: Veneration + 2x Groundwork (40 dur, 54 CP, 3 steps)"
            );
            assert!(can_finish_deterministically(&st72, &spec72));
            assert!(with_tls_finish_oracle(|o| {
                o.can_finish(&st72, &spec72, UNLIMITED_FINISH_HORIZON)
            }));

            let spec72_one = make_level_test_spec(72, 100, 300);
            let mut st72_one = ExpertState::initial(&spec72_one);
            st72_one.step = 5;
            st72_one.durability = 20;
            st72_one.cp = 18;
            assert!(can_finish_deterministically(&st72_one, &spec72_one));
            assert!(with_tls_finish_oracle(|o| {
                o.can_finish(&st72_one, &spec72_one, UNLIMITED_FINISH_HORIZON)
            }));

            // Lv100 regression check across every finish-reserve branch
            let spec100 = make_level_test_spec(100, 100, 2000);
            let base_st = ExpertState::initial(&spec100);
            let check_lv100 = |prog_rem: u32, expected: (u16, u16, u8)| {
                let mut st = base_st;
                st.step = 5;
                st.progress = spec100.max_progress - prog_rem;
                let r = compute_finish_reserve(&st, &spec100);
                assert_eq!(
                    (r.min_dur, r.min_cp, r.min_steps),
                    expected,
                    "Lv100 reserve mismatch for prog_rem={prog_rem}"
                );
            };
            check_lv100(120, (1, 0, 1)); // 1x BasicSynthesis
            check_lv100(180, (1, 7, 1)); // 1x CarefulSynthesis
            check_lv100(240, (11, 0, 2)); // 2x BasicSynthesis
            check_lv100(270, (1, 25, 2)); // Veneration + CarefulSynthesis
            check_lv100(360, (11, 14, 2)); // 2x CarefulSynthesis
            check_lv100(540, (11, 32, 3)); // Veneration + 2x CarefulSynthesis
            check_lv100(1000, (40, 54, 3)); // Veneration + 2x Groundwork
        }
    }

    #[test]
    fn duty_action_reserve_penalty_zero_is_bit_exact_and_positive_penalizes_duty_edges() {
        use craft_sim::CrafterProfile;

        let profile = CrafterProfile {
            level: 100,
            craftsmanship: 5600,
            control: 5600,
            cp: 760,
            ..CrafterProfile::default()
        };

        let mut spec = craft_sim::damaged_waterway_component_preset(&profile);
        spec.stellar_steady_hand_charges = 1;
        spec.max_progress = 2000;
        spec.max_quality = 4000;
        spec.max_durability = 60;
        spec.target_quality = Some(4000);

        let mut state = ExpertState::initial(&spec);
        state.step = 3;
        state.progress = 800;
        state.quality = 1500;
        state.durability = 40;
        state.cp = 500;
        state.steady_hand_charges = 1;

        // 1. Default penalty == 0.0 must be bit-identical to explicit 0.0
        let cfg_default = ExpertSolverConfig {
            budget_ms: 40,
            num_threads: 1,
            seed: 0x1234_5678,
            ..Default::default()
        };
        assert_eq!(cfg_default.duty_action_reserve_penalty, 0.0);
        let cfg_zero = ExpertSolverConfig {
            duty_action_reserve_penalty: 0.0,
            ..cfg_default.clone()
        };
        let s_def = ExpertOnlineSolver::with_engine(
            ExpertSolverEngine::HeuristicMcts,
            None,
            cfg_default.clone(),
        );
        let s_zero =
            ExpertOnlineSolver::with_engine(ExpertSolverEngine::HeuristicMcts, None, cfg_zero);
        let out_def = s_def.solve(&state, &spec);
        let out_zero = s_zero.solve(&state, &spec);
        assert_eq!(
            out_def.recommendations.first().map(|r| r.action),
            out_zero.recommendations.first().map(|r| r.action),
            "duty_action_reserve_penalty=0.0 must match default identically"
        );

        // 2. Direct edge-recompute test on RlPuctArena: duty edge incurs exact reserve penalty
        //    while non-duty edge is untouched, and completion_prob / max_qual_prob stay pure.
        let mut arena = RlPuctArena::new();
        arena.duty_action_reserve_penalty = 0.15;
        let child_node = RlDecisionNode {
            visits: 10,
            edge_visits_sum: 9,
            edge_start: 0,
            edge_len: 0,
            nn_value: 0.90,
            nn_completed: 0.95,
            nn_max_qual: 0.90,
            nn_expected_steps: 5.0,
            q_value: 0.90,
            q_completed: 0.95,
            q_max_qual: 0.90,
            q_steps: 5.0,
            v_sum: 9.0,
            st_sum: 50.0,
            c_sum: 9.5,
            mq_sum: 9.0,
            is_terminal: false,
            _pad: [0; 2],
        };
        arena.nodes.push(child_node);
        arena.node_states.push(state);
        arena.node_u_std.push(0);

        arena.branches.push(RlChanceBranch {
            child_node: 0,
            prob: 1.0,
            visits: 10,
            vloss: 0,
            next_cond: CraftCondition::Normal,
            succeeded: true,
        });
        arena.branches.push(RlChanceBranch {
            child_node: 0,
            prob: 1.0,
            visits: 10,
            vloss: 0,
            next_cond: CraftCondition::Normal,
            succeeded: true,
        });

        let mut ssh_edge = RlActionEdge::new(ExpertAction::StellarSteadyHand, 0.5, -0.693);
        ssh_edge.set_chance_span(0, 1);
        let mut basic_edge = RlActionEdge::new(ExpertAction::BasicTouch, 0.5, -0.693);
        basic_edge.set_chance_span(1, 1);
        arena.edges.push(ssh_edge);
        arena.edges.push(basic_edge);

        recompute_edge_from_chance_branches(&mut arena, 0, 0.0, 0.993, true);
        recompute_edge_from_chance_branches(&mut arena, 1, 1.0, 0.993, true);

        // Duty action edge q_value drops by 0.15 (0.90 -> 0.75), while physical probs remain 0.95 / 0.90
        assert!((arena.edges[0].q_value - 0.75).abs() < 1e-5);
        assert!((arena.edges[0].q_completed - 0.95).abs() < 1e-5);
        assert!((arena.edges[0].q_max_qual - 0.90).abs() < 1e-5);
        // Non-duty action edge stays untouched at 0.90
        assert!((arena.edges[1].q_value - 0.90).abs() < 1e-5);

        // High reserve penalty on easy craft avoids spending SSH when standard actions already win
        let mut easy_spec = spec.clone();
        easy_spec.max_progress = 600;
        easy_spec.max_quality = 1000;
        easy_spec.target_quality = Some(1000);
        let mut easy_st = ExpertState::initial(&easy_spec);
        easy_st.steady_hand_charges = 1;
        easy_st.quality = 900;
        easy_st.progress = 300;
        easy_st.durability = 50;
        easy_st.cp = 500;
        let cfg_conserve = ExpertSolverConfig {
            budget_ms: 50,
            num_threads: 1,
            seed: 42,
            duty_action_reserve_penalty: 0.35,
            ..Default::default()
        };
        let solver_conserve =
            ExpertOnlineSolver::with_engine(ExpertSolverEngine::HeuristicMcts, None, cfg_conserve);
        let out_conserve = solver_conserve.solve(&easy_st, &easy_spec);
        assert_ne!(
            out_conserve.recommendations.first().map(|r| r.action),
            Some(ExpertAction::StellarSteadyHand),
            "high reserve penalty on easy craft must save StellarSteadyHand instead of wasting it"
        );
    }

    #[test]
    fn heuristic_mcts_respects_reduced_target_quality_override() {
        let profile = craft_sim::CrafterProfile {
            level: 100,
            craftsmanship: 5634,
            control: 5629,
            cp: 764,
            ..craft_sim::CrafterProfile::default()
        };
        let mut full_spec = craft_sim::damaged_waterway_component_preset(&profile);
        full_spec.max_progress = 9700;
        full_spec.max_quality = 17300;
        full_spec.target_quality = Some(17300);
        full_spec.quality_tiers = [17300, 17300, 17300];
        full_spec.utility_weights = UtilityWeights::hard_threshold();

        let mut makeup_spec = full_spec.clone();
        let tq = 10_899;
        makeup_spec.target_quality = Some(tq);
        makeup_spec.quality_tiers = [tq, tq, tq];
        makeup_spec.utility_weights = UtilityWeights::hard_threshold();

        // Case 1: Quality already reached makeup target (11,000 >= 10,899) with limited CP/durability:
        // makeup_spec can immediately kill-zone finish progress, while full_spec (17,300) cannot.
        let mut st_met = ExpertState::initial(&makeup_spec);
        st_met.step = 14;
        st_met.progress = 9200;
        st_met.quality = 11_000;
        st_met.durability = 20;
        st_met.cp = 60;

        let cfg = ExpertSolverConfig {
            budget_ms: 40,
            num_threads: 1,
            seed: 7,
            ..Default::default()
        };
        let solver = ExpertOnlineSolver::with_engine(ExpertSolverEngine::HeuristicMcts, None, cfg);
        let out_makeup = solver.solve(&st_met, &makeup_spec);
        let out_full = solver.solve(&st_met, &full_spec);

        assert!(
            out_makeup.in_deterministic_kill_zone,
            "once quality >= makeup target (10,899), HeuristicMcts must immediately enter deterministic kill zone"
        );
        assert!(
            (out_makeup.win_prob - 1.0).abs() < 1e-5,
            "makeup target already met must report 100% win_prob"
        );
        assert!(
            out_makeup
                .recommendations
                .first()
                .is_some_and(|r| ExpertSim::progress_gain(&st_met, &makeup_spec, r.action) > 0),
            "makeup craft past target must finish progress immediately instead of pushing quality"
        );
        assert!(
            !out_full.in_deterministic_kill_zone,
            "full 17,300 target must NOT prematurely kill-zone at 11,000 quality"
        );

        // Case 2: Early craft (quality 2,290) targeting 10,899 must reach higher goal probability and
        // cap expected_quality around target rather than chasing 17,300
        let mut st_early = ExpertState::initial(&makeup_spec);
        st_early.step = 6;
        st_early.progress = 0;
        st_early.quality = 2290;
        st_early.durability = 70;
        st_early.cp = 624;
        st_early.buffs.inner_quiet = 4;
        let out_early_makeup = solver.solve(&st_early, &makeup_spec);
        let out_early_full = solver.solve(&st_early, &full_spec);
        assert!(
            out_early_makeup.win_prob >= out_early_full.win_prob,
            "63% makeup target win_prob ({}) should be >= 100% full target ({})",
            out_early_makeup.win_prob,
            out_early_full.win_prob
        );
        if let Some(top1) = out_early_makeup.recommendations.first() {
            assert!(
                top1.expected_quality <= tq,
                "makeup target search should cap expected_quality at target_q={tq}, got {}",
                top1.expected_quality
            );
        }
    }
}
