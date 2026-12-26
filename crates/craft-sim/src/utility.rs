use serde::{Deserialize, Serialize};

use crate::sim::{ExpertRecipeSpec, ExpertState};

/// 统一四维效用权重单纯形 `w = (w_hq, w_1, w_2, w_3) ∈ Δ^3`：
///
/// `U(Q_T) = w_hq * p_HQ(Q_T / Q_max) + sum_{k=1..3} w_k * I[Q_T >= Q_k]`，其中 `w_hq + w_1 + w_2 + w_3 = 1`。
///
/// 统一涵盖四类 FF14 制作目标：
/// 1. 纯完工：`tiers = [0, 0, 0]`, `w = (0, 1, 0, 0)`
/// 2. 常规可 HQ：`tiers = [Q_max; 3]`, `w = (1, 0, 0, 0)` 或 `(1 - α, 0, 0, α)`（连续 HQ 概率 + 满品偏好）
/// 3. 硬门槛高难：`tiers = [Q_req; 3]`, `w = (0, 0, 0, 1)`
/// 4. 多档收藏 / 宇宙探索三档阶梯：`tiers = [Q_1, Q_2, Q_3]`, `w = (0, w_1, w_2, w_3)`
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct UtilityWeights {
    pub w_hq: f32,
    pub w_tiers: [f32; 3],
}

impl Default for UtilityWeights {
    fn default() -> Self {
        Self::hard_threshold()
    }
}

impl UtilityWeights {
    /// 纯完工目标（`tiers = [0, 0, 0]`）：任意完工即得 `U = 1.0`
    #[inline]
    pub const fn pure_completion() -> Self {
        Self {
            w_hq: 0.0,
            w_tiers: [1.0, 0.0, 0.0],
        }
    }

    /// 风险中性连续 HQ 概率曲线（`U = p_HQ(Q_T / Q_max)`）
    #[inline]
    pub const fn continuous_hq() -> Self {
        Self {
            w_hq: 1.0,
            w_tiers: [0.0, 0.0, 0.0],
        }
    }

    /// 连续 HQ 曲线 + 额外 `alpha ∈ [0, 1]` 满品跃升偏好（`w = (1 - α, 0, 0, α)`）
    #[inline]
    pub fn hq_with_full_bonus(alpha: f32) -> Self {
        let a = alpha.clamp(0.0, 1.0);
        Self {
            w_hq: 1.0 - a,
            w_tiers: [0.0, 0.0, a],
        }
    }

    /// 严格硬门槛阶跃目标（`U = I[Q_T >= Q_req]`，用于高难 `RequiredQuality`）
    #[inline]
    pub const fn hard_threshold() -> Self {
        Self {
            w_hq: 0.0,
            w_tiers: [0.0, 0.0, 1.0],
        }
    }

    /// 多档收藏 / 宇宙探索三档阶梯权重 `(w_1, w_2, w_3)`（自动归一化至和为 1）
    #[inline]
    pub fn multi_tier(w1: f32, w2: f32, w3: f32) -> Self {
        Self::from_array([0.0, w1, w2, w3])
    }

    /// 由任意非负四元组 `[w_hq, w_1, w_2, w_3]` 归一化构造单纯形权重
    #[inline]
    pub fn from_array(raw: [f32; 4]) -> Self {
        let a = [
            raw[0].max(0.0),
            raw[1].max(0.0),
            raw[2].max(0.0),
            raw[3].max(0.0),
        ];
        let sum = a[0] + a[1] + a[2] + a[3];
        if sum <= 1e-6 {
            return Self::pure_completion();
        }
        let inv = 1.0 / sum;
        Self {
            w_hq: a[0] * inv,
            w_tiers: [a[1] * inv, a[2] * inv, a[3] * inv],
        }
    }

    #[inline]
    pub const fn as_array(self) -> [f32; 4] {
        [self.w_hq, self.w_tiers[0], self.w_tiers[1], self.w_tiers[2]]
    }

    /// 按独立 `ExpertRecipeSpec` 推断默认效用权重
    #[inline]
    pub fn default_for_spec(spec: &ExpertRecipeSpec) -> Self {
        if spec.max_quality == 0 {
            Self::pure_completion()
        } else if spec.is_expert || spec.target_quality.is_some() {
            Self::hard_threshold()
        } else {
            Self::hq_with_full_bonus(0.25)
        }
    }

    /// 当前效用下具有正权重的最高品质目标（用于斩杀线与满目标达标判定）
    #[inline]
    pub fn effective_max_quality_goal(
        self,
        spec: &ExpertRecipeSpec,
        quality_tiers: [u32; 3],
    ) -> u32 {
        if self.w_hq > 1e-5 {
            return spec.max_quality;
        }
        let mut goal = 0u32;
        for (&w, &tier_q) in self.w_tiers.iter().zip(quality_tiers.iter()) {
            if w > 1e-5 && tier_q > goal {
                goal = tier_q;
            }
        }
        goal
    }

    /// 面向 UI 展示的四类简洁效用模式标签（纯完工 / 常规HQ / 硬门槛高难 / 多档收藏）
    #[inline]
    pub fn mode_label_cn(self, quality_tiers: [u32; 3]) -> &'static str {
        if self.w_hq > 1e-5 {
            return "常规HQ";
        }
        let positive_tiers = self.w_tiers.iter().filter(|&&w| w > 1e-5).count();
        let max_weighted_q = (0..3)
            .filter(|&k| self.w_tiers[k] > 1e-5)
            .map(|k| quality_tiers[k])
            .max()
            .unwrap_or(0);
        if max_weighted_q == 0 {
            "纯完工"
        } else if positive_tiers >= 2 || quality_tiers[0] < quality_tiers[2] {
            "多档收藏"
        } else {
            "硬门槛高难"
        }
    }
}

/// FF14 游戏内品质占比（0%..=100%）对应的精确 HQ 概率查表（单位 %）
const FF14_HQ_LOOKUP: [u8; 101] = [
    1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7, 8, 8, 8,
    9, 9, 9, 10, 10, 10, 11, 11, 11, 12, 12, 12, 13, 13, 13, 14, 14, 14, 15, 15, 15, 16, 16, 17,
    17, 17, 18, 18, 18, 19, 19, 20, 20, 21, 22, 23, 24, 26, 28, 31, 34, 38, 42, 47, 52, 58, 64, 68,
    71, 74, 76, 78, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 94, 96, 98, 100,
];

/// 精确 FF14 游戏内 HQ 概率查表 `p_HQ(Q / Q_max) ∈ [0.01, 1.00]`
#[inline]
pub fn ff14_hq_prob(quality: u32, max_quality: u32) -> f32 {
    if max_quality == 0 {
        return 1.0;
    }
    let ratio = ((u64::from(quality.min(max_quality)) * 100) / u64::from(max_quality)) as usize;
    let pct = FF14_HQ_LOOKUP[ratio.min(100)];
    f32::from(pct) / 100.0
}

/// 统一参数化终局品质效用 `U(Q_T) ∈ [0, 1]`：
/// `U(Q_T) = w_hq * p_HQ(Q_T / Q_max) + sum_{k=1..3} w_k * I[Q_T >= Q_k]`
#[inline]
pub fn unified_quality_utility(
    quality: u32,
    max_quality: u32,
    quality_tiers: [u32; 3],
    weights: UtilityWeights,
) -> f32 {
    let mut u = 0.0f32;
    if weights.w_hq > 0.0 {
        u += weights.w_hq * ff14_hq_prob(quality, max_quality);
    }
    for (&w, &tier_q) in weights.w_tiers.iter().zip(quality_tiers.iter()) {
        if w > 0.0 && quality >= tier_q {
            u += w;
        }
    }
    u.clamp(0.0, 1.0)
}

/// 精确统一终局奖励 `R_T = I[P_T >= P_req] * U(Q_T) ∈ [0, 1]`
#[inline]
pub fn unified_terminal_reward(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    quality_tiers: [u32; 3],
    weights: UtilityWeights,
) -> f32 {
    if !state.is_completed(spec) {
        return 0.0;
    }
    unified_quality_utility(state.quality, spec.max_quality, quality_tiers, weights)
}

/// 计算终局状态（完工或炸炉）的精确胜率 / 终局效用 `[0.0, 1.0]`：
/// - 完工（`max_progress > 0 && progress >= max_progress`）：
///   - 达到目标品质（满品 / `quality >= target_quality` / 收藏品达金档 / 纯完工）→ `Some(1.0)`；
///   - 未达满目标时按实际终局效用 `unified_terminal_reward` 计算；
/// - 炸炉（`durability == 0 && progress < max_progress`）→ `Some(0.0)`；
/// - 非终局状态 → `None`。
#[inline]
pub fn terminal_winrate(state: &ExpertState, spec: &ExpertRecipeSpec) -> Option<f32> {
    if spec.max_progress == 0 {
        return None;
    }
    if state.is_completed(spec) {
        let tiers = spec.effective_quality_tiers();
        let weights = spec.effective_utility_weights();
        let goal_q = weights.effective_max_quality_goal(spec, tiers);
        if goal_q == 0 || state.quality >= goal_q {
            return Some(1.0);
        }
        return Some(unified_terminal_reward(state, spec, tiers, weights).clamp(0.0, 1.0));
    }
    if state.durability == 0 {
        return Some(0.0);
    }
    None
}

/// 配方有效目标品质门槛 `Q_target`
#[inline]
pub fn effective_target_quality(spec: &ExpertRecipeSpec) -> u32 {
    spec.target_quality
        .filter(|&q| q > 0)
        .unwrap_or(spec.max_quality)
        .min(spec.max_quality)
}
