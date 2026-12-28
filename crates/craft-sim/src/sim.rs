use serde::{Deserialize, Serialize};

use crate::types::{CraftCondition, CraftSessionOutcome, DoHJob};
use crate::utility::{UtilityWeights, effective_target_quality};

/// 制作动作总数（35 核心动作 + 3 扩展动作：最终确认 / 工匠的神速技巧 / 材料奇迹）
pub const EXPERT_ACTION_COUNT: usize = 38;

/// 宇宙探索「材料奇迹」生效期 6 球条件分布（与权威 7.55 规则逐项对齐）
pub const MATERIAL_MIRACLE_DIST: [(CraftCondition, f32); 6] = [
    (CraftCondition::Good, 0.15),
    (CraftCondition::Centered, 0.20),
    (CraftCondition::Sturdy, 0.20),
    (CraftCondition::Pliant, 0.15),
    (CraftCondition::Malleable, 0.15),
    (CraftCondition::Primed, 0.15),
];

/// 制作动作全集（严格 Append-Only：0..35 顺序不可变，追加 35=FinalAppraisal / 36=TrainedEye / 37=MaterialMiracle）
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ExpertAction {
    MuscleMemory,
    Reflect,
    BasicSynthesis,
    CarefulSynthesis,
    Groundwork,
    RapidSynthesis,
    IntensiveSynthesis,
    PrudentSynthesis,
    BasicTouch,
    StandardTouch,
    AdvancedTouch,
    PrudentTouch,
    PreparatoryTouch,
    HastyTouch,
    DaringTouch,
    PreciseTouch,
    RefinedTouch,
    ByregotsBlessing,
    TrainedFinesse,
    DelicateSynthesis,
    Veneration,
    Innovation,
    GreatStrides,
    Manipulation,
    WasteNot,
    WasteNot2,
    MasterMend,
    ImmaculateMend,
    Observe,
    TricksOfTheTrade,
    HeartAndSoul,
    CarefulObservation,
    TrainedPerfection,
    QuickInnovation,
    StellarSteadyHand,
    FinalAppraisal,
    TrainedEye,
    MaterialMiracle,
}

impl ExpertAction {
    pub const ALL: &'static [Self] = &[
        Self::MuscleMemory,
        Self::Reflect,
        Self::BasicSynthesis,
        Self::CarefulSynthesis,
        Self::Groundwork,
        Self::RapidSynthesis,
        Self::IntensiveSynthesis,
        Self::PrudentSynthesis,
        Self::BasicTouch,
        Self::StandardTouch,
        Self::AdvancedTouch,
        Self::PrudentTouch,
        Self::PreparatoryTouch,
        Self::HastyTouch,
        Self::DaringTouch,
        Self::PreciseTouch,
        Self::RefinedTouch,
        Self::ByregotsBlessing,
        Self::TrainedFinesse,
        Self::DelicateSynthesis,
        Self::Veneration,
        Self::Innovation,
        Self::GreatStrides,
        Self::Manipulation,
        Self::WasteNot,
        Self::WasteNot2,
        Self::MasterMend,
        Self::ImmaculateMend,
        Self::Observe,
        Self::TricksOfTheTrade,
        Self::HeartAndSoul,
        Self::CarefulObservation,
        Self::TrainedPerfection,
        Self::QuickInnovation,
        Self::StellarSteadyHand,
        Self::FinalAppraisal,
        Self::TrainedEye,
        Self::MaterialMiracle,
    ];

    /// 返回在 [`Self::ALL`] 中的稳定位索引（0..38）
    pub const fn bit_index(self) -> u32 {
        match self {
            Self::MuscleMemory => 0,
            Self::Reflect => 1,
            Self::BasicSynthesis => 2,
            Self::CarefulSynthesis => 3,
            Self::Groundwork => 4,
            Self::RapidSynthesis => 5,
            Self::IntensiveSynthesis => 6,
            Self::PrudentSynthesis => 7,
            Self::BasicTouch => 8,
            Self::StandardTouch => 9,
            Self::AdvancedTouch => 10,
            Self::PrudentTouch => 11,
            Self::PreparatoryTouch => 12,
            Self::HastyTouch => 13,
            Self::DaringTouch => 14,
            Self::PreciseTouch => 15,
            Self::RefinedTouch => 16,
            Self::ByregotsBlessing => 17,
            Self::TrainedFinesse => 18,
            Self::DelicateSynthesis => 19,
            Self::Veneration => 20,
            Self::Innovation => 21,
            Self::GreatStrides => 22,
            Self::Manipulation => 23,
            Self::WasteNot => 24,
            Self::WasteNot2 => 25,
            Self::MasterMend => 26,
            Self::ImmaculateMend => 27,
            Self::Observe => 28,
            Self::TricksOfTheTrade => 29,
            Self::HeartAndSoul => 30,
            Self::CarefulObservation => 31,
            Self::TrainedPerfection => 32,
            Self::QuickInnovation => 33,
            Self::StellarSteadyHand => 34,
            Self::FinalAppraisal => 35,
            Self::TrainedEye => 36,
            Self::MaterialMiracle => 37,
        }
    }

    /// 跨工具/基准协议一致的 PascalCase 规范动作名（覆盖全部 38 动作）
    pub const fn canonical_name(self) -> &'static str {
        match self {
            Self::MuscleMemory => "MuscleMemory",
            Self::Reflect => "Reflect",
            Self::BasicSynthesis => "BasicSynthesis",
            Self::CarefulSynthesis => "CarefulSynthesis",
            Self::Groundwork => "Groundwork",
            Self::RapidSynthesis => "RapidSynthesis",
            Self::IntensiveSynthesis => "IntensiveSynthesis",
            Self::PrudentSynthesis => "PrudentSynthesis",
            Self::BasicTouch => "BasicTouch",
            Self::StandardTouch => "StandardTouch",
            Self::AdvancedTouch => "AdvancedTouch",
            Self::PrudentTouch => "PrudentTouch",
            Self::PreparatoryTouch => "PreparatoryTouch",
            Self::HastyTouch => "HastyTouch",
            Self::DaringTouch => "DaringTouch",
            Self::PreciseTouch => "PreciseTouch",
            Self::RefinedTouch => "RefinedTouch",
            Self::ByregotsBlessing => "ByregotsBlessing",
            Self::TrainedFinesse => "TrainedFinesse",
            Self::DelicateSynthesis => "DelicateSynthesis",
            Self::Veneration => "Veneration",
            Self::Innovation => "Innovation",
            Self::GreatStrides => "GreatStrides",
            Self::Manipulation => "Manipulation",
            Self::WasteNot => "WasteNot",
            Self::WasteNot2 => "WasteNot2",
            Self::MasterMend => "MasterMend",
            Self::ImmaculateMend => "ImmaculateMend",
            Self::Observe => "Observe",
            Self::TricksOfTheTrade => "TricksOfTheTrade",
            Self::HeartAndSoul => "HeartAndSoul",
            Self::CarefulObservation => "CarefulObservation",
            Self::TrainedPerfection => "TrainedPerfection",
            Self::QuickInnovation => "QuickInnovation",
            Self::StellarSteadyHand => "StellarSteadyHand",
            Self::FinalAppraisal => "FinalAppraisal",
            Self::TrainedEye => "TrainedEye",
            Self::MaterialMiracle => "MaterialMiracle",
        }
    }

    /// 由 PascalCase 规范动作名解析对应的 [`ExpertAction`]（覆盖全部 38 动作）
    pub fn from_canonical_name(s: &str) -> Option<Self> {
        match s {
            "MuscleMemory" => Some(Self::MuscleMemory),
            "Reflect" => Some(Self::Reflect),
            "BasicSynthesis" => Some(Self::BasicSynthesis),
            "CarefulSynthesis" => Some(Self::CarefulSynthesis),
            "Groundwork" => Some(Self::Groundwork),
            "RapidSynthesis" => Some(Self::RapidSynthesis),
            "IntensiveSynthesis" => Some(Self::IntensiveSynthesis),
            "PrudentSynthesis" => Some(Self::PrudentSynthesis),
            "BasicTouch" => Some(Self::BasicTouch),
            "StandardTouch" => Some(Self::StandardTouch),
            "AdvancedTouch" => Some(Self::AdvancedTouch),
            "PrudentTouch" => Some(Self::PrudentTouch),
            "PreparatoryTouch" => Some(Self::PreparatoryTouch),
            "HastyTouch" => Some(Self::HastyTouch),
            "DaringTouch" => Some(Self::DaringTouch),
            "PreciseTouch" => Some(Self::PreciseTouch),
            "RefinedTouch" => Some(Self::RefinedTouch),
            "ByregotsBlessing" => Some(Self::ByregotsBlessing),
            "TrainedFinesse" => Some(Self::TrainedFinesse),
            "DelicateSynthesis" => Some(Self::DelicateSynthesis),
            "Veneration" => Some(Self::Veneration),
            "Innovation" => Some(Self::Innovation),
            "GreatStrides" => Some(Self::GreatStrides),
            "Manipulation" => Some(Self::Manipulation),
            "WasteNot" => Some(Self::WasteNot),
            "WasteNot2" => Some(Self::WasteNot2),
            "MasterMend" => Some(Self::MasterMend),
            "ImmaculateMend" => Some(Self::ImmaculateMend),
            "Observe" => Some(Self::Observe),
            "TricksOfTheTrade" => Some(Self::TricksOfTheTrade),
            "HeartAndSoul" => Some(Self::HeartAndSoul),
            "CarefulObservation" => Some(Self::CarefulObservation),
            "TrainedPerfection" => Some(Self::TrainedPerfection),
            "QuickInnovation" => Some(Self::QuickInnovation),
            "StellarSteadyHand" => Some(Self::StellarSteadyHand),
            "FinalAppraisal" => Some(Self::FinalAppraisal),
            "TrainedEye" => Some(Self::TrainedEye),
            "MaterialMiracle" => Some(Self::MaterialMiracle),
            _ => None,
        }
    }

    pub const fn name_cn(self) -> &'static str {
        match self {
            Self::MuscleMemory => "坚信",
            Self::Reflect => "闲静",
            Self::BasicSynthesis => "制作",
            Self::CarefulSynthesis => "模范制作",
            Self::Groundwork => "坯料制作",
            Self::RapidSynthesis => "高速制作",
            Self::IntensiveSynthesis => "集中制作",
            Self::PrudentSynthesis => "俭约制作",
            Self::BasicTouch => "加工",
            Self::StandardTouch => "中级加工",
            Self::AdvancedTouch => "上级加工",
            Self::PrudentTouch => "俭约加工",
            Self::PreparatoryTouch => "坯料加工",
            Self::HastyTouch => "仓促",
            Self::DaringTouch => "冒进",
            Self::PreciseTouch => "集中加工",
            Self::RefinedTouch => "精炼加工",
            Self::ByregotsBlessing => "比尔格的祝福",
            Self::TrainedFinesse => "工匠的神技",
            Self::DelicateSynthesis => "精密制作",
            Self::Veneration => "崇敬",
            Self::Innovation => "改革",
            Self::GreatStrides => "阔步",
            Self::Manipulation => "掌握",
            Self::WasteNot => "俭约",
            Self::WasteNot2 => "长期俭约",
            Self::MasterMend => "精修",
            Self::ImmaculateMend => "巧夺天工",
            Self::Observe => "观察",
            Self::TricksOfTheTrade => "秘诀",
            Self::HeartAndSoul => "专心致志",
            Self::CarefulObservation => "设计变动",
            Self::TrainedPerfection => "工匠的绝技",
            Self::QuickInnovation => "快速改革",
            Self::StellarSteadyHand => "宇宙稳手",
            Self::FinalAppraisal => "最终确认",
            Self::TrainedEye => "工匠的神速技巧",
            Self::MaterialMiracle => "奇迹之材",
        }
    }

    pub const fn level_requirement(self) -> u8 {
        match self {
            Self::BasicSynthesis | Self::MaterialMiracle => 1,
            Self::BasicTouch => 5,
            Self::MasterMend => 7,
            Self::RapidSynthesis | Self::HastyTouch => 9,
            Self::Observe | Self::TricksOfTheTrade => 13,
            Self::WasteNot | Self::Veneration => 15,
            Self::StandardTouch => 18,
            Self::GreatStrides => 21,
            Self::Innovation => 26,
            Self::FinalAppraisal => 42,
            Self::WasteNot2 => 47,
            Self::ByregotsBlessing => 50,
            Self::PreciseTouch => 53,
            Self::MuscleMemory => 54,
            Self::CarefulObservation => 55,
            Self::CarefulSynthesis => 62,
            Self::Manipulation => 65,
            Self::PrudentTouch => 66,
            Self::AdvancedTouch => 68,
            Self::Reflect => 69,
            Self::PreparatoryTouch => 71,
            Self::Groundwork => 72,
            Self::DelicateSynthesis => 76,
            Self::IntensiveSynthesis => 78,
            Self::TrainedEye => 80,
            Self::HeartAndSoul => 86,
            Self::PrudentSynthesis => 88,
            Self::TrainedFinesse | Self::StellarSteadyHand => 90,
            Self::RefinedTouch => 92,
            Self::QuickInnovation | Self::DaringTouch => 96,
            Self::ImmaculateMend => 98,
            Self::TrainedPerfection => 100,
        }
    }

    /// 是否推进工次（消耗回合计数与 Buff 持续时间）
    pub const fn advances_step(self) -> bool {
        !matches!(
            self,
            Self::HeartAndSoul
                | Self::CarefulObservation
                | Self::QuickInnovation
                | Self::FinalAppraisal
                | Self::MaterialMiracle
        )
    }

    /// 是否触发新一轮状态球抽取（不推进工次的技能中仅「设计变动」与「材料奇迹」会刷新状态球）
    pub const fn rolls_condition(self) -> bool {
        self.advances_step() || matches!(self, Self::CarefulObservation | Self::MaterialMiracle)
    }

    /// 游戏内技能动画耗时（秒，严格与权威 `craft-solver-bench/runner` 一致以保证 0 差异对拍）：
    /// Buff/回复/观察/秘诀/任务技为 2s，作业/加工技（含 `TrainedEye`）为 3s（用于扣减「材料奇迹」45s 计时）
    pub const fn animation_seconds(self) -> u8 {
        match self {
            Self::WasteNot
            | Self::WasteNot2
            | Self::Veneration
            | Self::Innovation
            | Self::GreatStrides
            | Self::Manipulation
            | Self::MasterMend
            | Self::ImmaculateMend
            | Self::Observe
            | Self::TricksOfTheTrade
            | Self::FinalAppraisal
            | Self::HeartAndSoul
            | Self::CarefulObservation
            | Self::TrainedPerfection
            | Self::QuickInnovation
            | Self::StellarSteadyHand
            | Self::MaterialMiracle => 2,
            _ => 3,
        }
    }

    /// 是否属于进展类技能
    pub const fn is_progress_action(self) -> bool {
        matches!(
            self,
            Self::MuscleMemory
                | Self::BasicSynthesis
                | Self::CarefulSynthesis
                | Self::Groundwork
                | Self::RapidSynthesis
                | Self::IntensiveSynthesis
                | Self::PrudentSynthesis
                | Self::DelicateSynthesis
        )
    }

    /// 是否属于品质类技能
    pub const fn is_quality_action(self) -> bool {
        matches!(
            self,
            Self::Reflect
                | Self::BasicTouch
                | Self::StandardTouch
                | Self::AdvancedTouch
                | Self::PrudentTouch
                | Self::PreparatoryTouch
                | Self::HastyTouch
                | Self::DaringTouch
                | Self::PreciseTouch
                | Self::RefinedTouch
                | Self::ByregotsBlessing
                | Self::TrainedFinesse
                | Self::DelicateSynthesis
                | Self::TrainedEye
        )
    }

    /// 基础成功率（百分比 0..=100）
    pub const fn base_success_rate(self) -> u8 {
        match self {
            Self::RapidSynthesis => 50,
            Self::HastyTouch | Self::DaringTouch => 60,
            _ => 100,
        }
    }

    /// 结合当前球色计算实际成功率（`Centered` 安定 +25%）
    pub const fn success_rate(self, condition: CraftCondition) -> u8 {
        self.success_rate_with_steady_hand(condition, 0)
    }

    /// 结合当前球色与宇宙稳手 Buff 计算实际成功率（`Centered` 安定 +25%，`steady_hand_left > 0` +50% 封顶 100%）
    pub const fn success_rate_with_steady_hand(
        self,
        condition: CraftCondition,
        steady_hand_left: u8,
    ) -> u8 {
        let base = self.base_success_rate();
        if base >= 100 {
            return 100;
        }
        let cond_bonus = match condition {
            CraftCondition::Centered => 25,
            _ => 0,
        };
        let steady_bonus = if steady_hand_left > 0 { 50 } else { 0 };
        let total = base + cond_bonus + steady_bonus;
        if total > 100 { 100 } else { total }
    }
}

/// 连击前驱状态
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ExpertCombo {
    #[default]
    None,
    /// 刚使用过加工（BasicTouch），允许中级加工 18CP 或精炼加工
    BasicTouch,
    /// 刚完成中级加工连击或观察，允许上级加工 18CP
    StandardTouch,
}

/// 高难制作内部 Buff 与一次性资源状态
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ExpertBuffs {
    pub inner_quiet: u8,
    pub waste_not: u8,
    pub innovation: u8,
    pub veneration: u8,
    pub great_strides: u8,
    pub muscle_memory: u8,
    pub manipulation: u8,
    /// 「最终确认」剩余回合数（0..=7；施放设 5，长持续 Primed 设 7；进展溢出时截断为 max_progress - 1 并立即消耗）
    #[serde(default)]
    pub final_appraisal: u8,
    pub combo: ExpertCombo,
    /// 仓促成功后触发的「冒进预备」标志（允许下回合使用冒进，持续 1 回合）
    pub expedience: bool,
    pub trained_perfection_available: bool,
    pub trained_perfection_active: bool,
    pub heart_and_soul_available: bool,
    pub heart_and_soul_active: bool,
    pub quick_innovation_available: bool,
    /// 专精「设计变动」剩余次数（默认 3，非专精可设 0）
    pub careful_observation_charges: u8,
}

impl Default for ExpertBuffs {
    fn default() -> Self {
        Self {
            inner_quiet: 0,
            waste_not: 0,
            innovation: 0,
            veneration: 0,
            great_strides: 0,
            muscle_memory: 0,
            manipulation: 0,
            final_appraisal: 0,
            combo: ExpertCombo::None,
            expedience: false,
            trained_perfection_available: true,
            trained_perfection_active: false,
            heart_and_soul_available: false,
            heart_and_soul_active: false,
            quick_innovation_available: false,
            careful_observation_charges: 0,
        }
    }
}

impl ExpertBuffs {
    /// 生成用于 HUD 展示的紧凑 Buff 胶囊文本列表（如 `内静x7`、`掌握4`、`改革2`）
    pub fn active_capsules(&self) -> Vec<String> {
        let mut out = Vec::new();
        if self.inner_quiet > 0 {
            out.push(format!("内静×{}", self.inner_quiet));
        }
        if self.muscle_memory > 0 {
            out.push(format!("坚信{}", self.muscle_memory));
        }
        if self.manipulation > 0 {
            out.push(format!("掌握{}", self.manipulation));
        }
        if self.waste_not > 0 {
            out.push(format!("俭约{}", self.waste_not));
        }
        if self.veneration > 0 {
            out.push(format!("崇敬{}", self.veneration));
        }
        if self.innovation > 0 {
            out.push(format!("改革{}", self.innovation));
        }
        if self.great_strides > 0 {
            out.push(format!("阔步{}", self.great_strides));
        }
        if self.final_appraisal > 0 {
            out.push(format!("终确{}", self.final_appraisal));
        }
        if self.trained_perfection_active {
            out.push("绝技激活".to_string());
        }
        if self.heart_and_soul_active {
            out.push("专心激活".to_string());
        }
        if self.expedience {
            out.push("工匠的良机".to_string());
        }
        out
    }
}

/// 实机校准状态球转移动力学模型（可开关，默认 `LegacyIid` 兼容历史序列化）
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub enum OrbTransitionModel {
    /// 原版静态独立同分布球表（仅保留 `Excellent -> Poor` 与 `GoodOmen -> Good` 确定性规则）
    #[default]
    LegacyIid,
    /// 实机校准的常规 4 球 FF14 马尔可夫动力学：
    /// - `Normal` 下按 `from_normal` 抽样 `{Normal, Good, Excellent}`
    /// - `Good -> Normal` (100%)、`Excellent -> Poor` (100%)、`Poor -> Normal` (100%)
    ///
    /// 注：`ConditionWeights::entries` 始终保存对应精确平稳非黑球边际分布（用于神经网络 64 维特征 `p_cond`）。
    StandardMarkov {
        from_normal: Vec<(CraftCondition, f32)>,
    },
    /// 精确 FF14 两回合 `Robust`（强结实 `bit 10`）隐状态马尔可夫模型（2-Turn Robust HMM）：
    /// - 隐状态 `h = 0`（常规重随）以 `p_sturdy_fresh` 抽普通单回合结实（`h' = 0`），
    ///   以 `p_robust_fresh` 抽强结实首回合（显示为 `Sturdy`，`h' = 1`），
    ///   其余非结实球色按 `fresh_non_sturdy` 抽样（`h' = 0`），总和严格归一化为 `1.0`。
    /// - 隐状态 `h = 1`（强结实第二回合）以 `1.0` 概率强制出 `Sturdy` 并重置 `h' = 0`。
    /// - 对外部仅观测 `sturdy_streak = k`（连续结实次数，零作弊、不窥探服务端隐状态）的求解器与模拟器，
    ///   精确贝叶斯滤波后验 `b(k) = P(h_t = 1 | y_{1:t})` 给出与服务端隐状态过程严格同分布的前向转移律：
    ///   `P(Sturdy | k) = b(k) + (1 - b(k)) * (p_S + p_R)`，`P(c | k) = (1 - b(k)) * fresh[c]`。
    ///
    /// 注：`ConditionWeights::entries` 始终保存对应精确平稳边际分布：
    /// `pi(Sturdy) = (p_S + 2 * p_R) / (1 + p_R)`，`pi(c) = fresh[c] / (1 + p_R)`。
    RobustHmm {
        p_sturdy_fresh: f32,
        p_robust_fresh: f32,
        fresh_non_sturdy: Vec<(CraftCondition, f32)>,
    },
}

/// 出球模型经验校准参数配置（Bayesian Dirichlet 收缩拟合）。
///
/// 溯源与适用说明：
/// - 默认参数由作者私有国服 7.55 制作日志（49 份 JSONL、1,140 条有效转移）做 Dirichlet 收缩拟合得到；
///   原始日志未随公开仓库分发，其中 `Flag=1523` 的两回合 `Robust` HMM 属于经验建模假设而非服务端公开公式。
/// - 在独立 56 题 250 步基准及 7.55 水道 200 局「社区无 HMM / 静态球表」敏感性对照中，
///   `RL-PUCT 20ms` 达标率（dataset HMM 97.5% vs community 无 HMM 98.0%）与求解器排序均不依赖该假设。
/// - 任何社区导出的去隐私 JSONL 日志均可通过仓库内 `scripts/verify_orb_calibration.py` 独立复核或重新拟合。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CalibratedOrbModel {
    /// 是否启用经验校准（`false` 时完全回退为静态 EXD 表）
    pub enabled: bool,
    /// Lv90-100 常规 4 球 `Normal -> (Normal, Good, Excellent)` 收缩后验（社区 86/12/2% M=100 先验 + 私有采样 N=307）
    pub std_endgame_from_normal: [f32; 3],
    /// Lv63-89 常规 4 球 `Normal -> (Normal, Good, Excellent)`（保留品质保证特性 + 精确 Good/Poor->Normal）
    pub std_mid_from_normal: [f32; 3],
    /// Lv1-62 常规 4 球 `Normal -> (Normal, Good, Excellent)`
    pub std_low_from_normal: [f32; 3],
    /// `Flag=1523` 水道高难 `Robust` 2-turn HMM 新鲜抽样经验权重（EXD 先验 M=150 + 私有采样 N_fresh≈721 收缩）
    pub flag1523_p_sturdy_fresh: f32,
    pub flag1523_p_robust_fresh: f32,
    /// `[Normal, Good, Centered, Pliant, Malleable, Primed]` 新鲜抽样权重（与 p_S + p_R 总和为 1.0）
    pub flag1523_fresh_non_sturdy: [f32; 6],
}

impl Default for CalibratedOrbModel {
    fn default() -> Self {
        Self::cn_live_755()
    }
}

impl CalibratedOrbModel {
    /// 国服 7.55 经验校准默认参数（Bayesian Dirichlet 收缩后验；复核脚本见 `scripts/verify_orb_calibration.py`）
    pub const fn cn_live_755() -> Self {
        Self {
            enabled: true,
            // Prior: (86, 12, 2) [M=100] + private Lv100 From-Normal counts (264, 37, 6) [N=307] -> /407
            std_endgame_from_normal: [0.85995, 0.12039, 0.01966],
            std_mid_from_normal: [0.71, 0.25, 0.04],
            std_low_from_normal: [0.76, 0.20, 0.04],
            // Flag=1523 Bayesian shrinkage (EXD prior M=150 + private N_fresh≈720.5 transitions):
            // MLE: p_S=0.1069, p_R=0.0909 -> shrunk: p_S=0.1074, p_R=0.0924 (marginal Sturdy = 26.75%)
            // Non-Sturdy fresh (sum = 0.8002): Normal=0.1835, Good=0.1331, Centered=0.1341, Pliant=0.1458, Malleable=0.0945, Primed=0.1092
            // Marginal Pliant = 0.1458 / 1.0924 = 13.35%
            flag1523_p_sturdy_fresh: 0.1074,
            flag1523_p_robust_fresh: 0.0924,
            flag1523_fresh_non_sturdy: [0.1835, 0.1331, 0.1341, 0.1458, 0.0945, 0.1092],
        }
    }

    /// 关闭校准，100% 回退原冻结套件静态物理
    pub const fn legacy() -> Self {
        let mut m = Self::cn_live_755();
        m.enabled = false;
        m
    }
}

/// 高难制作状态球概率权重表（支持按 FF14 `ConditionsFlag` 建模与实机校准马尔可夫/HMM 动力学）
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConditionWeights {
    pub entries: Vec<(CraftCondition, f32)>,
    /// 可选实机校准状态转移动力学（默认 `LegacyIid`，兼容全部历史 JSONL 反序列化）
    #[serde(default)]
    pub transition_model: OrbTransitionModel,
    /// 可选来源 FF14 `RecipeLevelTable.ConditionsFlag` 位掩码
    #[serde(default)]
    pub source_flag: Option<u16>,
}

impl ConditionWeights {
    /// 由静态权重条目构造传统 i.i.d. 概率表（自动归一化）
    pub fn from_entries(entries: Vec<(CraftCondition, f32)>) -> Self {
        let mut table = Self {
            entries,
            transition_model: OrbTransitionModel::LegacyIid,
            source_flag: None,
        };
        table.normalize();
        table
    }

    /// 7.x 宇宙探索 / 100 级 5 星典型高难状态球分布（支持 8 种高难球色）
    pub fn expert_7x_default() -> Self {
        Self {
            entries: vec![
                (CraftCondition::Normal, 0.16),
                (CraftCondition::Good, 0.12),
                (CraftCondition::Centered, 0.14),
                (CraftCondition::Sturdy, 0.14),
                (CraftCondition::Pliant, 0.12),
                (CraftCondition::Malleable, 0.12),
                (CraftCondition::Primed, 0.10),
                (CraftCondition::GoodOmen, 0.10),
            ],
            transition_model: OrbTransitionModel::LegacyIid,
            source_flag: None,
        }
    }

    /// 标准非高难配方球色分布（白/红/彩；彩后必黑由状态机处理）
    pub fn standard_recipe() -> Self {
        Self {
            entries: vec![
                (CraftCondition::Normal, 0.72),
                (CraftCondition::Good, 0.24),
                (CraftCondition::Excellent, 0.04),
            ],
            transition_model: OrbTransitionModel::LegacyIid,
            source_flag: Some(0b0000_0000_1111),
        }
    }

    /// 构造实机校准的常规 4 球概率表（含精确 `Good/Poor -> Normal` 与 `Excellent -> Poor` 转移律）
    pub fn calibrated_standard_for_level(
        job_level: u8,
        recipe_level: u16,
        cal: &CalibratedOrbModel,
    ) -> Self {
        if !cal.enabled {
            let good = if job_level >= 63 { 0.25 } else { 0.20 };
            let exc = 0.04;
            return Self {
                entries: vec![
                    (CraftCondition::Normal, 1.0 - good - exc),
                    (CraftCondition::Good, good),
                    (CraftCondition::Excellent, exc),
                ],
                transition_model: OrbTransitionModel::LegacyIid,
                source_flag: Some(0b0000_0000_1111),
            };
        }
        let raw = if job_level >= 90 || recipe_level >= 560 {
            cal.std_endgame_from_normal
        } else if job_level >= 63 {
            cal.std_mid_from_normal
        } else {
            cal.std_low_from_normal
        };
        let s = (raw[0].max(0.0) + raw[1].max(0.0) + raw[2].max(0.0)).max(1e-6);
        let p_n = raw[0].max(0.0) / s;
        let p_g = raw[1].max(0.0) / s;
        let p_e = raw[2].max(0.0) / s;
        let marg_denom = 1.0 + p_g + p_e;
        Self {
            entries: vec![
                (CraftCondition::Normal, 1.0 / marg_denom),
                (CraftCondition::Good, p_g / marg_denom),
                (CraftCondition::Excellent, p_e / marg_denom),
            ],
            transition_model: OrbTransitionModel::StandardMarkov {
                from_normal: vec![
                    (CraftCondition::Normal, p_n),
                    (CraftCondition::Good, p_g),
                    (CraftCondition::Excellent, p_e),
                ],
            },
            source_flag: Some(0b0000_0000_1111),
        }
    }

    /// 由新鲜抽样参数构造精确 `RobustHmm` 表，并自动填充精确平稳边际权重 `entries`
    pub fn from_robust_hmm(
        p_sturdy_fresh: f32,
        p_robust_fresh: f32,
        fresh_non_sturdy: Vec<(CraftCondition, f32)>,
        source_flag: Option<u16>,
    ) -> Self {
        let ps = p_sturdy_fresh.max(0.0);
        let pr = p_robust_fresh.max(0.0);
        let ns_sum: f32 = fresh_non_sturdy
            .iter()
            .filter(|(c, _)| *c != CraftCondition::Sturdy)
            .map(|(_, w)| w.max(0.0))
            .sum();
        let total = (ps + pr + ns_sum).max(1e-6);
        let ps_n = ps / total;
        let pr_n = pr / total;
        let norm_ns: Vec<(CraftCondition, f32)> = fresh_non_sturdy
            .into_iter()
            .filter(|(c, w)| *c != CraftCondition::Sturdy && *w > 0.0)
            .map(|(c, w)| (c, w.max(0.0) / total))
            .collect();

        let denom = 1.0 + pr_n;
        let mut entries = Vec::with_capacity(norm_ns.len() + 1);
        for &(c, w) in &norm_ns {
            entries.push((c, w / denom));
        }
        let marg_sturdy = (ps_n + 2.0 * pr_n) / denom;
        if marg_sturdy > 1e-6 {
            let pos = entries
                .iter()
                .position(|(c, _)| {
                    matches!(
                        c,
                        CraftCondition::Pliant
                            | CraftCondition::Malleable
                            | CraftCondition::Primed
                            | CraftCondition::GoodOmen
                    )
                })
                .unwrap_or(entries.len());
            entries.insert(pos, (CraftCondition::Sturdy, marg_sturdy));
        }
        let mut table = Self {
            entries,
            transition_model: OrbTransitionModel::RobustHmm {
                p_sturdy_fresh: ps_n,
                p_robust_fresh: pr_n,
                fresh_non_sturdy: norm_ns,
            },
            source_flag,
        };
        table.normalize();
        table
    }

    /// 构造实机校准的 `ConditionsFlag` 概率表（防过拟合原则：仅校准有实机显著证据的 `Flag=1523` 与 Lv90-100 常规 4 球，
    /// 对其余含 `bit 10 Robust` 的高难表仅施加结构性 2-turn HMM 物理，对其余无样本表保持原 EXD 表）
    pub fn calibrated_from_conditions_flag(
        flag: u16,
        job_level: u8,
        recipe_level: u16,
        cal: &CalibratedOrbModel,
    ) -> Self {
        if !cal.enabled {
            return Self::from_conditions_flag(flag);
        }
        if flag == 0b0000_0000_1111 {
            return Self::calibrated_standard_for_level(job_level, recipe_level, cal);
        }
        if flag == crate::presets::WATERWAY_CONDITIONS_FLAG {
            let ns = &cal.flag1523_fresh_non_sturdy;
            return Self::from_robust_hmm(
                cal.flag1523_p_sturdy_fresh,
                cal.flag1523_p_robust_fresh,
                vec![
                    (CraftCondition::Normal, ns[0]),
                    (CraftCondition::Good, ns[1]),
                    (CraftCondition::Centered, ns[2]),
                    (CraftCondition::Pliant, ns[3]),
                    (CraftCondition::Malleable, ns[4]),
                    (CraftCondition::Primed, ns[5]),
                ],
                Some(flag),
            );
        }

        let has_robust = (flag & (1 << 10)) != 0;
        if !has_robust {
            return Self::from_conditions_flag(flag);
        }

        let has_sturdy = (flag & (1 << 5)) != 0;
        let p_s_raw = if has_sturdy { 0.11f32 } else { 0.0f32 };
        let p_r_raw = if has_sturdy { 0.10f32 } else { 0.12f32 };
        let mut non_sturdy: Vec<(CraftCondition, f32)> = Vec::new();
        let mut special_sum = p_s_raw + p_r_raw;
        let specials: &[(u16, CraftCondition, f32)] = &[
            (1 << 1, CraftCondition::Good, 0.12),
            (1 << 2, CraftCondition::Excellent, 0.04),
            (1 << 4, CraftCondition::Centered, 0.14),
            (1 << 6, CraftCondition::Pliant, 0.12),
            (1 << 7, CraftCondition::Malleable, 0.11),
            (1 << 8, CraftCondition::Primed, 0.13),
            (1 << 9, CraftCondition::GoodOmen, 0.10),
        ];
        for &(bit, cond, w) in specials {
            if flag & bit != 0 {
                non_sturdy.push((cond, w));
                special_sum += w;
            }
        }
        let normal_w = (1.0 - special_sum).max(0.18);
        non_sturdy.insert(0, (CraftCondition::Normal, normal_w));
        Self::from_robust_hmm(p_s_raw, p_r_raw, non_sturdy, Some(flag))
    }

    /// 按 FF14 `RecipeLevelTable.ConditionsFlag` 位掩码构造归一化状态球概率表（原版静态 i.i.d.）
    ///
    /// 位定义（与 FF14 `RecipeLevelTable.ConditionsFlag` 严格一致）：
    /// - bit 0 (1): Normal（通常）
    /// - bit 1 (2): Good（高品质）
    /// - bit 2 (4): Excellent（最高品质）
    /// - bit 3 (8): Poor（低品质，仅在 Excellent 后触发，不直接随机抽样）
    /// - bit 4 (16): Centered（安定）
    /// - bit 5 (32): Sturdy（结实）
    /// - bit 6 (64): Pliant（高效）
    /// - bit 7 (128): Malleable（大进展）
    /// - bit 8 (256): Primed（长持续）
    /// - bit 9 (512): GoodOmen（良兆/好兆头）
    /// - bit 10 (1024): Robust（强结实：触发后本步与下一步均为结实，反映为更高的结实静态占比）
    pub fn from_conditions_flag(flag: u16) -> Self {
        if flag == 0b0000_0000_1111 {
            return Self::standard_recipe();
        }

        let mut entries: Vec<(CraftCondition, f32)> = Vec::new();
        let mut special_sum = 0.0f32;
        let has_sturdy = (flag & (1 << 5)) != 0;
        let has_robust = (flag & (1 << 10)) != 0;
        let specials: &[(u16, CraftCondition, f32)] = &[
            (1 << 1, CraftCondition::Good, 0.12),
            (1 << 2, CraftCondition::Excellent, 0.04),
            (1 << 4, CraftCondition::Centered, 0.14),
            (1 << 5, CraftCondition::Sturdy, 0.15),
            (1 << 6, CraftCondition::Pliant, 0.12),
            (1 << 7, CraftCondition::Malleable, 0.11),
            (1 << 8, CraftCondition::Primed, 0.13),
            (1 << 9, CraftCondition::GoodOmen, 0.10),
        ];
        for &(bit, cond, w) in specials {
            if flag & bit != 0 {
                entries.push((cond, w));
                special_sum += w;
            }
        }
        if has_robust {
            let extra_sturdy = if has_sturdy { 0.17 } else { 0.22 };
            if let Some((_, w)) = entries
                .iter_mut()
                .find(|(c, _)| *c == CraftCondition::Sturdy)
            {
                *w += extra_sturdy;
            } else {
                entries.push((CraftCondition::Sturdy, extra_sturdy));
            }
            special_sum += extra_sturdy;
        }

        let normal_w = (1.0 - special_sum).max(0.18);
        entries.insert(0, (CraftCondition::Normal, normal_w));
        let mut table = Self {
            entries,
            transition_model: OrbTransitionModel::LegacyIid,
            source_flag: Some(flag),
        };
        table.normalize();
        table
    }

    /// 是否需要追踪连续结实步数 `sturdy_streak`（仅 `RobustHmm` 模式开启）
    #[inline]
    pub fn tracks_sturdy_streak(&self) -> bool {
        matches!(self.transition_model, OrbTransitionModel::RobustHmm { .. })
    }

    /// 查询指定状态球在当前静态/平稳概率表中的归一化权重（未出现则返回 `0.0`）
    pub fn prob_of(&self, cond: CraftCondition) -> f32 {
        self.entries
            .iter()
            .filter(|(c, _)| *c == cond)
            .map(|(_, w)| *w)
            .sum()
    }

    pub fn normalize(&mut self) {
        let sum: f32 = self.entries.iter().map(|(_, w)| w.max(0.0)).sum();
        if sum <= 1e-6 {
            self.entries = vec![(CraftCondition::Normal, 1.0)];
            return;
        }
        for (_, w) in &mut self.entries {
            *w = (*w).max(0.0) / sum;
        }
    }

    /// 计算 `RobustHmm` 下给定当前球色与连续结实次数 `sturdy_streak` 的精确贝叶斯隐状态后验
    /// `b = P(h_t = 1 | y_{1:t})`（即当前回合为 2-turn Robust 首回合、导致下一回合必出 `Sturdy` 的概率）
    pub fn robust_belief_given_streak(&self, current: CraftCondition, sturdy_streak: u8) -> f32 {
        let OrbTransitionModel::RobustHmm {
            p_sturdy_fresh,
            p_robust_fresh,
            ..
        } = &self.transition_model
        else {
            return 0.0;
        };
        if current != CraftCondition::Sturdy {
            return 0.0;
        }
        let ps = p_sturdy_fresh.max(0.0);
        let pr = p_robust_fresh.max(0.0);
        if pr <= 1e-7 {
            return 0.0;
        }
        if sturdy_streak == 0 {
            let denom = ps + 2.0 * pr;
            return if denom > 1e-7 {
                (pr / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
        }
        let mut b = 0.0f32;
        let k = sturdy_streak.min(16);
        for _ in 0..k {
            let one_minus_b = 1.0 - b;
            let num = one_minus_b * pr;
            let den = one_minus_b * (ps + pr) + b;
            b = if den > 1e-9 {
                (num / den).clamp(0.0, 1.0)
            } else {
                0.0
            };
        }
        b
    }

    /// 零堆分配栈上写入新鲜抽样分布（与 [`Self::fresh_distribution`] 严格一致）
    #[inline]
    pub fn write_fresh_distribution(&self, out: &mut [(CraftCondition, f32); 10]) -> usize {
        let mut len = 0usize;
        let mut push = |c: CraftCondition, p: f32| {
            if len < out.len() {
                out[len] = (c, p);
                len += 1;
            }
        };
        match &self.transition_model {
            OrbTransitionModel::LegacyIid => {
                for &(c, p) in &self.entries {
                    push(c, p);
                }
            }
            OrbTransitionModel::StandardMarkov { from_normal } => {
                for &(c, p) in from_normal {
                    push(c, p);
                }
            }
            OrbTransitionModel::RobustHmm {
                p_sturdy_fresh,
                p_robust_fresh,
                fresh_non_sturdy,
            } => {
                for &(c, p) in fresh_non_sturdy {
                    push(c, p);
                }
                let p_s_tot = (p_sturdy_fresh + p_robust_fresh).clamp(0.0, 1.0);
                if p_s_tot > 1e-7 {
                    push(CraftCondition::Sturdy, p_s_tot);
                }
            }
        }
        len
    }

    /// 零堆分配栈上写入宇宙探索「材料奇迹」6 球固定分布（始终写入 6 项）
    #[inline]
    pub fn write_material_miracle_distribution(out: &mut [(CraftCondition, f32); 10]) -> usize {
        for (dst, &entry) in out.iter_mut().zip(MATERIAL_MIRACLE_DIST.iter()) {
            *dst = entry;
        }
        MATERIAL_MIRACLE_DIST.len()
    }

    /// 零堆分配栈上写入下一步状态球的精确条件转移分布（支持 `MaterialMiracle` 生效期 6 球分布覆盖）
    #[inline]
    pub fn write_next_distribution_with_streak_and_miracle(
        &self,
        current: CraftCondition,
        sturdy_streak: u8,
        material_miracle_active: bool,
        out: &mut [(CraftCondition, f32); 10],
    ) -> usize {
        if material_miracle_active {
            return Self::write_material_miracle_distribution(out);
        }
        match current {
            CraftCondition::Excellent => {
                out[0] = (CraftCondition::Poor, 1.0);
                return 1;
            }
            CraftCondition::GoodOmen => {
                out[0] = (CraftCondition::Good, 1.0);
                return 1;
            }
            _ => {}
        }
        let mut len = 0usize;
        let mut push = |c: CraftCondition, p: f32| {
            if len < out.len() {
                out[len] = (c, p);
                len += 1;
            }
        };
        match &self.transition_model {
            OrbTransitionModel::LegacyIid => {
                for &(c, p) in &self.entries {
                    push(c, p);
                }
            }
            OrbTransitionModel::StandardMarkov { from_normal } => match current {
                CraftCondition::Good | CraftCondition::Poor => {
                    push(CraftCondition::Normal, 1.0);
                }
                _ => {
                    for &(c, p) in from_normal {
                        push(c, p);
                    }
                }
            },
            OrbTransitionModel::RobustHmm {
                p_sturdy_fresh,
                p_robust_fresh,
                fresh_non_sturdy,
            } => {
                let b = self.robust_belief_given_streak(current, sturdy_streak);
                let one_minus_b = (1.0 - b).max(0.0);
                let p_s_next =
                    (b + one_minus_b * (p_sturdy_fresh + p_robust_fresh)).clamp(0.0, 1.0);
                if one_minus_b > 1e-7 {
                    for &(cond, w) in fresh_non_sturdy {
                        let p = one_minus_b * w;
                        if p > 1e-7 {
                            push(cond, p);
                        }
                    }
                }
                if p_s_next > 1e-7 {
                    push(CraftCondition::Sturdy, p_s_next);
                }
            }
        }
        len
    }

    /// 零堆分配栈上写入下一步状态球的精确条件转移分布（与 [`Self::next_distribution_with_streak`] 严格一致）
    #[inline]
    pub fn write_next_distribution_with_streak(
        &self,
        current: CraftCondition,
        sturdy_streak: u8,
        out: &mut [(CraftCondition, f32); 10],
    ) -> usize {
        self.write_next_distribution_with_streak_and_miracle(current, sturdy_streak, false, out)
    }

    /// 零堆分配栈上写入在 `state` 下执行 `action` 后的精确下一状态球分布（自动处理不抽球、材料奇迹 6 球分布、设计变动新鲜重随与常规转移）
    #[inline]
    pub fn write_action_condition_distribution(
        &self,
        state: &ExpertState,
        action: ExpertAction,
        out: &mut [(CraftCondition, f32); 10],
    ) -> usize {
        if !action.rolls_condition() {
            out[0] = (state.condition, 1.0);
            return 1;
        }
        if action == ExpertAction::MaterialMiracle || state.material_miracle_left > 0 {
            return Self::write_material_miracle_distribution(out);
        }
        if action == ExpertAction::CarefulObservation {
            return self.write_fresh_distribution(out);
        }
        self.write_next_distribution_with_streak(state.condition, state.sturdy_streak, out)
    }

    /// 新鲜抽样分布（用于「设计变动」`CarefulObservation` 强制重随球色，等价于 `h = 0`）
    pub fn fresh_distribution(&self) -> Vec<(CraftCondition, f32)> {
        match &self.transition_model {
            OrbTransitionModel::LegacyIid => self.entries.clone(),
            OrbTransitionModel::StandardMarkov { from_normal } => from_normal.clone(),
            OrbTransitionModel::RobustHmm {
                p_sturdy_fresh,
                p_robust_fresh,
                fresh_non_sturdy,
            } => {
                let mut out = Vec::with_capacity(fresh_non_sturdy.len() + 1);
                out.extend(fresh_non_sturdy.iter().copied());
                let p_s_tot = (p_sturdy_fresh + p_robust_fresh).clamp(0.0, 1.0);
                if p_s_tot > 1e-7 {
                    out.push((CraftCondition::Sturdy, p_s_tot));
                }
                out
            }
        }
    }

    /// 依据当前球色与可观测连续结实次数 `sturdy_streak` 返回下一步状态球的精确条件转移分布
    pub fn next_distribution_with_streak(
        &self,
        current: CraftCondition,
        sturdy_streak: u8,
    ) -> Vec<(CraftCondition, f32)> {
        match current {
            CraftCondition::Excellent => return vec![(CraftCondition::Poor, 1.0)],
            CraftCondition::GoodOmen => return vec![(CraftCondition::Good, 1.0)],
            _ => {}
        }
        match &self.transition_model {
            OrbTransitionModel::LegacyIid => self.entries.clone(),
            OrbTransitionModel::StandardMarkov { from_normal } => match current {
                CraftCondition::Good | CraftCondition::Poor => {
                    vec![(CraftCondition::Normal, 1.0)]
                }
                _ => from_normal.clone(),
            },
            OrbTransitionModel::RobustHmm {
                p_sturdy_fresh,
                p_robust_fresh,
                fresh_non_sturdy,
            } => {
                let b = self.robust_belief_given_streak(current, sturdy_streak);
                let one_minus_b = (1.0 - b).max(0.0);
                let p_s_next =
                    (b + one_minus_b * (p_sturdy_fresh + p_robust_fresh)).clamp(0.0, 1.0);
                let mut out = Vec::with_capacity(fresh_non_sturdy.len() + 1);
                if one_minus_b > 1e-7 {
                    for &(cond, w) in fresh_non_sturdy {
                        let p = one_minus_b * w;
                        if p > 1e-7 {
                            out.push((cond, p));
                        }
                    }
                }
                if p_s_next > 1e-7 {
                    out.push((CraftCondition::Sturdy, p_s_next));
                }
                out
            }
        }
    }

    /// 依据当前球色返回下一步状态球的精确条件转移分布
    pub fn next_distribution(&self, current: CraftCondition) -> Vec<(CraftCondition, f32)> {
        self.next_distribution_with_streak(current, 0)
    }

    /// 使用均匀随机数 `u ∈ [0, 1)` 执行一次新鲜重随（用于 `CarefulObservation`）
    #[inline]
    pub fn sample_fresh(&self, u: f32) -> CraftCondition {
        match &self.transition_model {
            OrbTransitionModel::LegacyIid => Self::sample_from_slice(&self.entries, u),
            OrbTransitionModel::StandardMarkov { from_normal } => {
                Self::sample_from_slice(from_normal, u)
            }
            OrbTransitionModel::RobustHmm {
                p_sturdy_fresh,
                p_robust_fresh,
                fresh_non_sturdy,
            } => {
                let p_s_tot = p_sturdy_fresh + p_robust_fresh;
                if u < p_s_tot {
                    return CraftCondition::Sturdy;
                }
                let mut acc = p_s_tot;
                for &(cond, prob) in fresh_non_sturdy {
                    acc += prob;
                    if u <= acc {
                        return cond;
                    }
                }
                fresh_non_sturdy
                    .last()
                    .map(|(c, _)| *c)
                    .unwrap_or(CraftCondition::Normal)
            }
        }
    }

    #[inline]
    fn sample_from_slice(slice: &[(CraftCondition, f32)], u: f32) -> CraftCondition {
        let mut acc = 0.0f32;
        for &(cond, prob) in slice {
            acc += prob;
            if u <= acc {
                return cond;
            }
        }
        slice
            .last()
            .map(|(c, _)| *c)
            .unwrap_or(CraftCondition::Normal)
    }

    /// 使用均匀随机数 `u ∈ [0, 1)` 结合当前球色与 `sturdy_streak` 采样下一步状态球（零堆分配热路径）
    #[inline]
    pub fn sample_next_with_streak(
        &self,
        current: CraftCondition,
        sturdy_streak: u8,
        u: f32,
    ) -> CraftCondition {
        match current {
            CraftCondition::Excellent => return CraftCondition::Poor,
            CraftCondition::GoodOmen => return CraftCondition::Good,
            _ => {}
        }
        match &self.transition_model {
            OrbTransitionModel::LegacyIid => Self::sample_from_slice(&self.entries, u),
            OrbTransitionModel::StandardMarkov { from_normal } => match current {
                CraftCondition::Good | CraftCondition::Poor => CraftCondition::Normal,
                _ => Self::sample_from_slice(from_normal, u),
            },
            OrbTransitionModel::RobustHmm {
                p_sturdy_fresh,
                p_robust_fresh,
                fresh_non_sturdy,
            } => {
                let b = self.robust_belief_given_streak(current, sturdy_streak);
                let one_minus_b = (1.0 - b).max(0.0);
                let p_s_next = b + one_minus_b * (p_sturdy_fresh + p_robust_fresh);
                if u < p_s_next {
                    return CraftCondition::Sturdy;
                }
                let mut acc = p_s_next;
                for &(cond, w) in fresh_non_sturdy {
                    acc += one_minus_b * w;
                    if u <= acc {
                        return cond;
                    }
                }
                fresh_non_sturdy
                    .last()
                    .map(|(c, _)| *c)
                    .unwrap_or(CraftCondition::Normal)
            }
        }
    }

    /// 使用均匀随机数 `u ∈ [0, 1)` 采样一个下一状态球
    #[inline]
    pub fn sample_next(&self, current: CraftCondition, u: f32) -> CraftCondition {
        self.sample_next_with_streak(current, 0, u)
    }

    /// 使用均匀随机数 `u ∈ [0, 1)` 按宇宙探索「材料奇迹」6 球分布采样下一状态球
    #[inline]
    pub fn sample_material_miracle(u: f32) -> CraftCondition {
        let mut acc = 0.0f32;
        for &(cond, prob) in &MATERIAL_MIRACLE_DIST {
            acc += prob;
            if u < acc {
                return cond;
            }
        }
        MATERIAL_MIRACLE_DIST
            .last()
            .map(|(c, _)| *c)
            .unwrap_or(CraftCondition::Good)
    }

    /// 使用均匀随机数 `u ∈ [0, 1)` 采样在 `state` 下执行 `action` 后的下一状态球
    #[inline]
    pub fn sample_next_for_action(
        &self,
        state: &ExpertState,
        action: ExpertAction,
        u: f32,
    ) -> CraftCondition {
        if !action.rolls_condition() {
            return state.condition;
        }
        if action == ExpertAction::MaterialMiracle || state.material_miracle_left > 0 {
            return Self::sample_material_miracle(u);
        }
        if action == ExpertAction::CarefulObservation {
            return self.sample_fresh(u);
        }
        self.sample_next_with_streak(state.condition, state.sturdy_streak, u)
    }
}

/// 配方识别来源元数据（用于 UI/Overlay 来源标签、跨职业提示与兜底校准策略）
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum RecipeMatchSource {
    /// 手动固定的内置预设
    #[default]
    ManualPreset,
    /// 同职业精确命中（含普通、高难、宇宙探索等级同步与内置高难表）
    AutoExactJob {
        recipe_id: Option<u32>,
        matched_count: usize,
        level_synced_to: Option<u8>,
        stellar_steady_hand_charges: u8,
    },
    /// 跨职业精确命中（画面上限与其它职业配方吻合，友好提示可能选错职业）
    AutoCrossJob {
        recipe_id: Option<u32>,
        matched_job: DoHJob,
        matched_count: usize,
        level_synced_to: Option<u8>,
        stellar_steady_hand_charges: u8,
    },
    /// 新版本未收录配方兜底估算（保留实读上限，按最接近同等级段 rLvl 估算并支持在线微调）
    AutoFallbackEstimated { estimated_rlvl: u16 },
}

/// 配方与制作者完整规格（驱动高难模拟与在线求解）
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExpertRecipeSpec {
    pub name_cn: String,
    pub recipe_level: u16,
    pub max_progress: u32,
    pub max_quality: u32,
    pub max_durability: u16,
    pub base_progress: u32,
    pub base_quality: u32,
    pub req_craftsmanship: u16,
    pub job_level: u8,
    pub max_cp: u16,
    pub is_expert: bool,
    /// 是否为真正的收藏品配方（`Item.AlwaysCollectable == true`；绝不把仅带 `RequiredQuality > 0`
    /// 的必达品质配方或共享橙框布局混标为收藏品）
    #[serde(default)]
    pub is_collectable: bool,
    pub manipulation_unlocked: bool,
    pub specialist: bool,
    pub conditions: ConditionWeights,
    /// 反查命中的精确配方 ID（未命中静态表时为 None）
    #[serde(default)]
    pub recipe_id: Option<u32>,
    /// 可选：游戏内「完成所需品质」门槛（如高难「损毁的水道部件」为 `Some(31500)`）
    #[serde(default)]
    pub target_quality: Option<u32>,
    /// 配方对应制作职业等级（来自 `RecipeLevelTable.ClassJobLevel`，默认 `0` 表示未知以兼容历史序列化；
    /// `TrainedEye` 要求 `recipe_job_level > 0 && job_level >= recipe_job_level + 10`，未知等级 `0` 绝不误解锁）
    #[serde(default)]
    pub recipe_job_level: u8,
    /// 宇宙探索稳手次数（普通配方为 0）
    #[serde(default)]
    pub stellar_steady_hand_charges: u8,
    /// 宇宙探索「材料奇迹」任务技可用次数（0..=4，普通配方为 0）
    #[serde(default)]
    pub material_miracle_charges: u8,
    /// 识别来源标签元数据
    #[serde(default)]
    pub match_source: RecipeMatchSource,
    /// 肝武 / 宇宙工具主手被动：高品质 (`Good`) 状态下品质提升倍率由 `1.50×` 提高至 `1.75×`
    #[serde(default)]
    pub splendorous_good_bonus: bool,
    /// 三档品质门槛 `[Q_1, Q_2, Q_3]`（纯完工 `[0, 0, 0]`；单目标 `[Q_target; 3]`；多档收藏/宇宙三档 `[Q_1, Q_2, Q_3]`）
    #[serde(default)]
    pub quality_tiers: [u32; 3],
    /// 统一四维效用权重 `w = (w_hq, w_1, w_2, w_3) ∈ Δ^3`
    #[serde(default)]
    pub utility_weights: UtilityWeights,
}

impl ExpertRecipeSpec {
    /// 是否属于仅高难配方才会出现的特殊状态球
    pub const fn is_expert_only_condition(cond: CraftCondition) -> bool {
        matches!(
            cond,
            CraftCondition::Centered
                | CraftCondition::Sturdy
                | CraftCondition::Pliant
                | CraftCondition::Malleable
                | CraftCondition::Primed
                | CraftCondition::GoodOmen
        )
    }

    /// 面向 UI / Overlay 标题栏的紧凑来源标签（如 `自动识别 · rLvl 776 高难`、`自动识别 · 宇宙同步 Lv.100`）
    pub fn source_badge_cn(&self) -> String {
        let expert_suffix = if self.is_expert { " 高难" } else { "" };
        match &self.match_source {
            RecipeMatchSource::ManualPreset => {
                format!("手动预设 · rLvl {}{expert_suffix}", self.recipe_level)
            }
            RecipeMatchSource::AutoExactJob {
                level_synced_to: Some(lv),
                ..
            } => format!("自动识别 · 宇宙同步 Lv.{lv}{expert_suffix}"),
            RecipeMatchSource::AutoExactJob {
                level_synced_to: None,
                ..
            } => format!("自动识别 · rLvl {}{expert_suffix}", self.recipe_level),
            RecipeMatchSource::AutoCrossJob {
                matched_job,
                level_synced_to: Some(lv),
                ..
            } => format!(
                "自动识别 · 跨职业({}) · 宇宙同步 Lv.{lv}{expert_suffix}",
                matched_job.name_cn()
            ),
            RecipeMatchSource::AutoCrossJob {
                matched_job,
                level_synced_to: None,
                ..
            } => format!(
                "自动识别 · 跨职业({}) · rLvl {}{expert_suffix}",
                matched_job.name_cn(),
                self.recipe_level
            ),
            RecipeMatchSource::AutoFallbackEstimated { estimated_rlvl } => {
                format!("自动兜底 · 估算 rLvl {estimated_rlvl}{expert_suffix}")
            }
        }
    }

    /// 若当前为跨职业命中，返回面向 UI / HUD 的友好核对提示
    pub fn cross_job_hint_cn(&self) -> Option<String> {
        match &self.match_source {
            RecipeMatchSource::AutoCrossJob { matched_job, .. } => Some(format!(
                "画面上限匹配到「{}」配方，请核对当前所选职业",
                matched_job.name_cn()
            )),
            _ => None,
        }
    }

    /// 返回当前配方生效的三档品质门槛 `[Q_1, Q_2, Q_3]`（兼容缺失该字段的旧版 JSON 反序列化）
    #[inline]
    pub fn effective_quality_tiers(&self) -> [u32; 3] {
        if self.quality_tiers != [0, 0, 0] {
            return self.quality_tiers;
        }
        if self.max_quality == 0 {
            return [0, 0, 0];
        }
        if self.utility_weights == UtilityWeights::hard_threshold() {
            let qt = effective_target_quality(self);
            return [qt, qt, qt];
        }
        if self.utility_weights.w_hq > 1e-5 {
            return [self.max_quality, self.max_quality, self.max_quality];
        }
        self.quality_tiers
    }

    /// 返回当前配方生效的四维效用权重（兼容缺失该字段的旧版 JSON 反序列化）
    #[inline]
    pub fn effective_utility_weights(&self) -> UtilityWeights {
        if self.quality_tiers == [0, 0, 0]
            && self.utility_weights == UtilityWeights::hard_threshold()
        {
            return UtilityWeights::default_for_spec(self);
        }
        self.utility_weights
    }

    /// 面向 UI 展示的四类简洁效用模式标签（纯完工 / 常规HQ / 硬门槛高难 / 多档收藏）
    #[inline]
    pub fn utility_mode_label_cn(&self) -> &'static str {
        self.effective_utility_weights()
            .mode_label_cn(self.effective_quality_tiers())
    }

    /// 依据给定 `progress_div / quality_div / progress_mod / quality_mod` 与制作者面板计算基础效率
    #[allow(clippy::too_many_arguments)]
    pub fn compute_base_efficiency(
        craftsmanship: u16,
        control: u16,
        crafter_level: u8,
        recipe_job_level: u8,
        progress_div: u32,
        quality_div: u32,
        progress_mod: u32,
        quality_mod: u32,
    ) -> (u32, u32) {
        let mut base_p = f32::from(craftsmanship) * 10.0 / progress_div.max(1) as f32 + 2.0;
        let mut base_q = f32::from(control) * 10.0 / quality_div.max(1) as f32 + 35.0;
        if crafter_level <= recipe_job_level {
            base_p = base_p * progress_mod as f32 / 100.0;
            base_q = base_q * quality_mod as f32 / 100.0;
        }
        (
            base_p.floor().max(1.0) as u32,
            base_q.floor().max(1.0) as u32,
        )
    }
}

/// 高难制作完整状态快照
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ExpertState {
    /// 工次（1 表示刚开炉尚未执行任何推进工次的技能）
    pub step: u16,
    pub durability: u16,
    pub progress: u32,
    pub quality: u32,
    pub cp: u16,
    pub condition: CraftCondition,
    pub buffs: ExpertBuffs,
    /// 宇宙稳手 Buff 剩余回合数（`0` 表示未激活；常态施放为 `3`，长持续 `Primed` 为 `5`）
    #[serde(default)]
    pub steady_hand_left: u8,
    /// 本炉剩余宇宙稳手充能次数（非宇宙探索配方为 `0`）
    #[serde(default)]
    pub steady_hand_charges: u8,
    /// 可观测连续 `Sturdy`（结实）回合计数（仅在 `RobustHmm` 校准模式下维护；非结实或传统模式下恒为 `0`）
    #[serde(default)]
    pub sturdy_streak: u8,
    /// 宇宙探索「材料奇迹」剩余生效时长（单位：秒，0..=45；激活置 45，后续每动作按动画耗时扣 2s/3s）
    #[serde(default)]
    pub material_miracle_left: u8,
    /// 本炉剩余「材料奇迹」充能次数（0..=4，非宇宙探索配方为 `0`）
    #[serde(default)]
    pub material_miracle_charges: u8,
}

impl ExpertState {
    pub fn initial(spec: &ExpertRecipeSpec) -> Self {
        Self {
            step: 1,
            durability: spec.max_durability,
            progress: 0,
            quality: 0,
            cp: spec.max_cp,
            condition: CraftCondition::Normal,
            buffs: ExpertBuffs {
                trained_perfection_available: spec.job_level >= 100,
                heart_and_soul_available: spec.specialist && spec.job_level >= 86,
                quick_innovation_available: spec.specialist && spec.job_level >= 96,
                careful_observation_charges: if spec.specialist && spec.job_level >= 55 {
                    3
                } else {
                    0
                },
                ..ExpertBuffs::default()
            },
            steady_hand_left: 0,
            steady_hand_charges: spec.stellar_steady_hand_charges,
            sturdy_streak: 0,
            material_miracle_left: 0,
            material_miracle_charges: spec.material_miracle_charges,
        }
    }

    /// 返回面向 HUD / UI 展示的活跃 Buff 胶囊（含激活中的宇宙稳手与材料奇迹）
    pub fn active_buff_capsules(&self) -> Vec<String> {
        let mut out = self.buffs.active_capsules();
        if self.steady_hand_left > 0 {
            out.push(format!("稳手{}", self.steady_hand_left));
        }
        if self.material_miracle_left > 0 {
            out.push(format!("奇迹{}s", self.material_miracle_left));
        }
        out
    }

    pub fn is_completed(&self, spec: &ExpertRecipeSpec) -> bool {
        self.progress >= spec.max_progress
    }

    pub fn is_broken(&self, spec: &ExpertRecipeSpec) -> bool {
        self.durability == 0 && self.progress < spec.max_progress
    }

    /// `is_broken` 语义别名：耐久归零且进展未满即炸炉失败
    pub fn is_failed(&self, spec: &ExpertRecipeSpec) -> bool {
        self.is_broken(spec)
    }

    pub fn is_terminal(&self, spec: &ExpertRecipeSpec) -> bool {
        self.is_completed(spec) || self.durability == 0
    }
}

/// 单步动作执行前的成本/结果明细
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ActionOutcome {
    pub next_state: ExpertState,
    pub succeeded: bool,
    pub cp_cost: u16,
    pub durability_cost: u16,
    pub progress_gain: u32,
    pub quality_gain: u32,
}

/// 单步概率转移分支（用于 Expecti-MCTS 机会节点展开）
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepBranch {
    pub prob: f32,
    pub succeeded: bool,
    pub state: ExpertState,
}

/// 纯 Rust 极速高难制作模拟器
pub struct ExpertSim;

impl ExpertSim {
    /// 结合当前状态球色与宇宙稳手 Buff 计算技能实际成功率（0..=100）
    #[inline]
    pub const fn success_rate(state: &ExpertState, action: ExpertAction) -> u8 {
        action.success_rate_with_steady_hand(state.condition, state.steady_hand_left)
    }

    /// 计算技能在当前状态与球色下的实际 CP 消耗（`Pliant` 高效减半向上取整）
    pub fn cp_cost(state: &ExpertState, action: ExpertAction) -> u16 {
        let base: u16 = match action {
            ExpertAction::BasicSynthesis
            | ExpertAction::RapidSynthesis
            | ExpertAction::HastyTouch
            | ExpertAction::DaringTouch
            | ExpertAction::TricksOfTheTrade
            | ExpertAction::HeartAndSoul
            | ExpertAction::CarefulObservation
            | ExpertAction::TrainedPerfection
            | ExpertAction::QuickInnovation
            | ExpertAction::StellarSteadyHand
            | ExpertAction::MaterialMiracle => 0,
            ExpertAction::FinalAppraisal => 1,
            ExpertAction::MuscleMemory
            | ExpertAction::Reflect
            | ExpertAction::IntensiveSynthesis => 6,
            ExpertAction::CarefulSynthesis | ExpertAction::Observe => 7,
            ExpertAction::BasicTouch
            | ExpertAction::Groundwork
            | ExpertAction::PreciseTouch
            | ExpertAction::Veneration
            | ExpertAction::Innovation
            | ExpertAction::PrudentSynthesis => 18,
            ExpertAction::StandardTouch => {
                if state.buffs.combo == ExpertCombo::BasicTouch {
                    18
                } else {
                    32
                }
            }
            ExpertAction::AdvancedTouch => {
                if state.buffs.combo == ExpertCombo::StandardTouch {
                    18
                } else {
                    46
                }
            }
            ExpertAction::ByregotsBlessing | ExpertAction::RefinedTouch => 24,
            ExpertAction::PrudentTouch => 25,
            ExpertAction::GreatStrides
            | ExpertAction::TrainedFinesse
            | ExpertAction::DelicateSynthesis => 32,
            ExpertAction::PreparatoryTouch => 40,
            ExpertAction::WasteNot => 56,
            ExpertAction::MasterMend => 88,
            ExpertAction::Manipulation => 96,
            ExpertAction::WasteNot2 => 98,
            ExpertAction::ImmaculateMend => 112,
            ExpertAction::TrainedEye => 250,
        };

        if state.condition == CraftCondition::Pliant {
            base.div_ceil(2)
        } else {
            base
        }
    }

    /// 技能基础耐久消耗（未计俭约/结实/绝技）
    pub const fn base_durability_cost(action: ExpertAction) -> u16 {
        match action {
            ExpertAction::MuscleMemory
            | ExpertAction::Reflect
            | ExpertAction::BasicSynthesis
            | ExpertAction::CarefulSynthesis
            | ExpertAction::RapidSynthesis
            | ExpertAction::IntensiveSynthesis
            | ExpertAction::BasicTouch
            | ExpertAction::StandardTouch
            | ExpertAction::AdvancedTouch
            | ExpertAction::HastyTouch
            | ExpertAction::DaringTouch
            | ExpertAction::PreciseTouch
            | ExpertAction::RefinedTouch
            | ExpertAction::ByregotsBlessing
            | ExpertAction::DelicateSynthesis => 10,
            ExpertAction::Groundwork | ExpertAction::PreparatoryTouch => 20,
            ExpertAction::PrudentSynthesis | ExpertAction::PrudentTouch => 5,
            _ => 0,
        }
    }

    /// 计算实际耐久消耗（`TrainedPerfection` 归零；`WasteNot` 减半向上取整；`Sturdy` 结实叠加再减半向上取整）
    pub fn durability_cost(state: &ExpertState, action: ExpertAction) -> u16 {
        let base = Self::base_durability_cost(action);
        if base == 0 {
            return 0;
        }
        if state.buffs.trained_perfection_active {
            return 0;
        }
        let after_wn = if state.buffs.waste_not > 0 {
            base.div_ceil(2)
        } else {
            base
        };
        if state.condition == CraftCondition::Sturdy {
            after_wn.div_ceil(2)
        } else {
            after_wn
        }
    }

    /// 检查动作在当前状态与配方下是否合法可执行
    pub fn is_legal(state: &ExpertState, spec: &ExpertRecipeSpec, action: ExpertAction) -> bool {
        if state.is_terminal(spec) {
            return false;
        }
        if spec.job_level < action.level_requirement() {
            return false;
        }
        if Self::cp_cost(state, action) > state.cp {
            return false;
        }
        let is_good_or_exc = matches!(
            state.condition,
            CraftCondition::Good | CraftCondition::Excellent
        );

        match action {
            ExpertAction::MuscleMemory | ExpertAction::Reflect => state.step == 1,
            ExpertAction::TrainedEye => {
                state.step == 1
                    && !spec.is_expert
                    && spec.recipe_job_level > 0
                    && spec.job_level >= spec.recipe_job_level.saturating_add(10)
            }
            ExpertAction::Manipulation => spec.manipulation_unlocked,
            ExpertAction::PrudentSynthesis | ExpertAction::PrudentTouch => {
                state.buffs.waste_not == 0
            }
            ExpertAction::RefinedTouch => state.buffs.combo == ExpertCombo::BasicTouch,
            ExpertAction::ByregotsBlessing => state.buffs.inner_quiet >= 1,
            ExpertAction::TrainedFinesse => state.buffs.inner_quiet >= 10,
            ExpertAction::HastyTouch => !state.buffs.expedience,
            ExpertAction::DaringTouch => state.buffs.expedience,
            ExpertAction::TricksOfTheTrade
            | ExpertAction::PreciseTouch
            | ExpertAction::IntensiveSynthesis => {
                is_good_or_exc || state.buffs.heart_and_soul_active
            }
            ExpertAction::HeartAndSoul => {
                spec.specialist
                    && state.buffs.heart_and_soul_available
                    && !state.buffs.heart_and_soul_active
            }
            ExpertAction::CarefulObservation => {
                spec.specialist && state.buffs.careful_observation_charges > 0
            }
            ExpertAction::TrainedPerfection => {
                state.buffs.trained_perfection_available && !state.buffs.trained_perfection_active
            }
            ExpertAction::QuickInnovation => {
                spec.specialist
                    && state.buffs.quick_innovation_available
                    && state.buffs.innovation == 0
            }
            ExpertAction::StellarSteadyHand => state.steady_hand_charges > 0,
            ExpertAction::MaterialMiracle => {
                state.material_miracle_charges > 0 && state.material_miracle_left == 0
            }
            _ => true,
        }
    }

    /// 枚举当前状态下所有合法动作
    pub fn legal_actions(state: &ExpertState, spec: &ExpertRecipeSpec) -> Vec<ExpertAction> {
        ExpertAction::ALL
            .iter()
            .copied()
            .filter(|&a| Self::is_legal(state, spec, a))
            .collect()
    }

    /// 计算单步进展增量（未截断至上限，`Malleable` 大进展乘 1.5 倍）
    pub fn progress_gain(
        state: &ExpertState,
        spec: &ExpertRecipeSpec,
        action: ExpertAction,
    ) -> u32 {
        let potency: u32 = match action {
            ExpertAction::BasicSynthesis => {
                if spec.job_level < 31 {
                    100
                } else {
                    120
                }
            }
            ExpertAction::CarefulSynthesis => {
                if spec.job_level < 82 {
                    150
                } else {
                    180
                }
            }
            ExpertAction::PrudentSynthesis => 180,
            ExpertAction::DelicateSynthesis => {
                if spec.job_level < 94 {
                    100
                } else {
                    150
                }
            }
            ExpertAction::MuscleMemory => 300,
            ExpertAction::Groundwork => {
                let base = if spec.job_level < 86 { 300 } else { 360 };
                if Self::durability_cost(state, action) > state.durability {
                    base / 2
                } else {
                    base
                }
            }
            ExpertAction::IntensiveSynthesis => 400,
            ExpertAction::RapidSynthesis => {
                if spec.job_level < 63 {
                    250
                } else {
                    500
                }
            }
            _ => return 0,
        };

        let mm_bonus: u32 = if state.buffs.muscle_memory > 0 {
            100
        } else {
            0
        };
        let vene_bonus: u32 = if state.buffs.veneration > 0 { 50 } else { 0 };
        let eff_pct: u32 = 100 + mm_bonus + vene_bonus;
        let cond_num: u32 = match state.condition {
            CraftCondition::Malleable => 3,
            _ => 2,
        };
        // floor(base_progress * potency / 100 * eff_pct / 100 * cond_num / 2)
        // 保持与 FF14 游戏内整除规则一致（u64 中间计算避免高 base_progress 溢出）
        let base_p =
            u64::from(spec.base_progress) * u64::from(potency) * u64::from(eff_pct) / 10_000;
        (base_p * u64::from(cond_num) / 2) as u32
    }

    /// 计算单步品质增量（未截断至上限）
    pub fn quality_gain(state: &ExpertState, spec: &ExpertRecipeSpec, action: ExpertAction) -> u32 {
        if action == ExpertAction::TrainedEye {
            return spec.max_quality.saturating_sub(state.quality);
        }
        let potency: u32 = match action {
            ExpertAction::BasicTouch
            | ExpertAction::PrudentTouch
            | ExpertAction::HastyTouch
            | ExpertAction::RefinedTouch
            | ExpertAction::TrainedFinesse
            | ExpertAction::DelicateSynthesis => 100,
            ExpertAction::StandardTouch => 125,
            ExpertAction::AdvancedTouch
            | ExpertAction::DaringTouch
            | ExpertAction::PreciseTouch => 150,
            ExpertAction::PreparatoryTouch => 200,
            ExpertAction::Reflect => 300,
            ExpertAction::ByregotsBlessing => 100 + 20 * u32::from(state.buffs.inner_quiet),
            _ => return 0,
        };

        let iq_pct = 100 + 10 * u32::from(state.buffs.inner_quiet);
        let gs_bonus: u32 = if state.buffs.great_strides > 0 {
            100
        } else {
            0
        };
        let inno_bonus: u32 = if state.buffs.innovation > 0 { 50 } else { 0 };
        let buff_pct: u32 = 100 + gs_bonus + inno_bonus;
        let cond_num_x4: u32 = match state.condition {
            CraftCondition::Normal
            | CraftCondition::Centered
            | CraftCondition::Sturdy
            | CraftCondition::Pliant
            | CraftCondition::Malleable
            | CraftCondition::Primed
            | CraftCondition::GoodOmen => 4,
            CraftCondition::Good => {
                if spec.splendorous_good_bonus {
                    7
                } else {
                    6
                }
            }
            CraftCondition::Excellent => 16,
            CraftCondition::Poor => 2,
        };

        // floor(base_quality * potency * iq_pct * buff_pct * cond_num_x4 / 4_000_000)
        // 普通 Good = 6/4 = 1.50×；肝武/宇宙主手 Good = 7/4 = 1.75×
        let num = u64::from(spec.base_quality)
            * u64::from(potency)
            * u64::from(iq_pct)
            * u64::from(buff_pct)
            * u64::from(cond_num_x4);
        (num / 4_000_000) as u32
    }

    /// 在给定成功与否及下一状态球的前提下，执行单步状态转移
    pub fn apply_step(
        state: &ExpertState,
        spec: &ExpertRecipeSpec,
        action: ExpertAction,
        succeeded: bool,
        next_condition: CraftCondition,
    ) -> Option<ActionOutcome> {
        if !Self::is_legal(state, spec, action) {
            return None;
        }

        let cp_cost = Self::cp_cost(state, action);
        let dur_cost = Self::durability_cost(state, action);
        let base_dur = Self::base_durability_cost(action);
        let was_primed = state.condition == CraftCondition::Primed;
        let primed_bonus: u8 = if was_primed { 2 } else { 0 };
        let is_good_or_exc = matches!(
            state.condition,
            CraftCondition::Good | CraftCondition::Excellent
        );

        let mut next = *state;
        next.cp = next.cp.saturating_sub(cp_cost);
        if base_dur > 0 {
            next.durability = next.durability.saturating_sub(dur_cost);
        }

        let mut progress_gain = 0u32;
        let mut quality_gain = 0u32;
        let mut final_appraisal_triggered = false;
        if succeeded {
            progress_gain = Self::progress_gain(state, spec, action);
            quality_gain = Self::quality_gain(state, spec, action);
            if progress_gain > 0 {
                let raw_prog = next.progress.saturating_add(progress_gain);
                if raw_prog >= spec.max_progress && next.buffs.final_appraisal > 0 {
                    next.progress = spec.max_progress.saturating_sub(1);
                    next.buffs.final_appraisal = 0;
                    final_appraisal_triggered = true;
                } else {
                    next.progress = raw_prog.min(spec.max_progress);
                }
            }
            if quality_gain > 0 {
                next.quality = next
                    .quality
                    .saturating_add(quality_gain)
                    .min(spec.max_quality);
            }
        }

        // 1. 进展满或耐久归零立即结束（掌握无法在 0 耐久时救活；最终确认截断进展但同回合 0 耐仍判炸炉）
        if next.is_terminal(spec) {
            if action.advances_step() {
                next.step = next.step.saturating_add(1);
            }
            return Some(ActionOutcome {
                next_state: next,
                succeeded,
                cp_cost,
                durability_cost: dur_cost,
                progress_gain,
                quality_gain,
            });
        }

        // 2. 更新内静（成功品质技能 +1，集中/坯料/精炼/闲静额外 +1，比尔格清零；工匠的神速技巧绝不增加内静）
        if succeeded && action.is_quality_action() && spec.job_level >= 11 {
            if action == ExpertAction::ByregotsBlessing {
                next.buffs.inner_quiet = 0;
            } else if action != ExpertAction::TrainedEye {
                let extra = matches!(
                    action,
                    ExpertAction::Reflect
                        | ExpertAction::PreparatoryTouch
                        | ExpertAction::PreciseTouch
                        | ExpertAction::RefinedTouch
                );
                let gain = if extra { 2 } else { 1 };
                next.buffs.inner_quiet = (next.buffs.inner_quiet + gain).min(10);
            }
        }

        // 3. 消耗被触发的一次性 Buff（高速制作失败不消耗坚信，仓促/冒进失败不消耗阔步，仅在回合末正常 -1）
        if succeeded && action.is_progress_action() {
            next.buffs.muscle_memory = 0;
        }
        if succeeded && action.is_quality_action() {
            next.buffs.great_strides = 0;
        }
        if base_dur > 0 {
            next.buffs.trained_perfection_active = false;
        }
        if matches!(
            action,
            ExpertAction::TricksOfTheTrade
                | ExpertAction::PreciseTouch
                | ExpertAction::IntensiveSynthesis
        ) && !is_good_or_exc
        {
            next.buffs.heart_and_soul_active = false;
        }

        // 4. 更新连击状态（与 FF14 制作规则严格一致：不推进工次的专精技能也会清空加工连击，但不改变工次 1 的开炉限制）
        next.buffs.combo = if action.advances_step() {
            match action {
                ExpertAction::BasicTouch => ExpertCombo::BasicTouch,
                ExpertAction::StandardTouch if state.buffs.combo == ExpertCombo::BasicTouch => {
                    ExpertCombo::StandardTouch
                }
                ExpertAction::Observe => ExpertCombo::StandardTouch,
                _ => ExpertCombo::None,
            }
        } else {
            ExpertCombo::None
        };

        // 5. 若「材料奇迹」在本动作执行前已生效，按本动作动画时长（2s/3s）扣减剩余时间
        if state.material_miracle_left > 0 && action != ExpertAction::MaterialMiracle {
            next.material_miracle_left = next
                .material_miracle_left
                .saturating_sub(action.animation_seconds());
        }

        // 6. 若本动作推进工次：先按 FF14 结算顺序重置将要被覆写的掌握状态，再触发已有掌握回耐久并递减回合 Buff
        //    （重开「掌握」当回合不会触发旧掌握的 +5 回耐）
        if action == ExpertAction::Manipulation {
            next.buffs.manipulation = 0;
        }
        if action.advances_step() {
            next.step = next.step.saturating_add(1);
            if next.buffs.manipulation > 0 {
                next.durability = (next.durability + 5).min(spec.max_durability);
            }
            next.buffs.waste_not = next.buffs.waste_not.saturating_sub(1);
            next.buffs.innovation = next.buffs.innovation.saturating_sub(1);
            next.buffs.veneration = next.buffs.veneration.saturating_sub(1);
            next.buffs.great_strides = next.buffs.great_strides.saturating_sub(1);
            next.buffs.muscle_memory = next.buffs.muscle_memory.saturating_sub(1);
            next.buffs.manipulation = next.buffs.manipulation.saturating_sub(1);
            if !final_appraisal_triggered {
                next.buffs.final_appraisal = next.buffs.final_appraisal.saturating_sub(1);
            }
            next.steady_hand_left = next.steady_hand_left.saturating_sub(1);
            next.buffs.expedience = false;
        }

        // 7. 施加本动作新产生的效果（长持续 Primed 时持续回合 +2）
        match action {
            ExpertAction::MuscleMemory if succeeded => {
                next.buffs.muscle_memory = 5 + primed_bonus;
            }
            ExpertAction::Veneration => {
                next.buffs.veneration = 4 + primed_bonus;
            }
            ExpertAction::Innovation => {
                next.buffs.innovation = 4 + primed_bonus;
            }
            ExpertAction::GreatStrides => {
                next.buffs.great_strides = 3 + primed_bonus;
            }
            ExpertAction::Manipulation => {
                next.buffs.manipulation = 8 + primed_bonus;
            }
            ExpertAction::WasteNot => {
                next.buffs.waste_not = 4 + primed_bonus;
            }
            ExpertAction::WasteNot2 => {
                next.buffs.waste_not = 8 + primed_bonus;
            }
            ExpertAction::FinalAppraisal => {
                next.buffs.final_appraisal = 5 + primed_bonus;
            }
            ExpertAction::MasterMend => {
                next.durability = (next.durability + 30).min(spec.max_durability);
            }
            ExpertAction::ImmaculateMend => {
                next.durability = spec.max_durability;
            }
            ExpertAction::TricksOfTheTrade => {
                next.cp = (next.cp + 20).min(spec.max_cp);
            }
            ExpertAction::HastyTouch if succeeded && spec.job_level >= 96 => {
                next.buffs.expedience = true;
            }
            ExpertAction::HeartAndSoul => {
                next.buffs.heart_and_soul_available = false;
                next.buffs.heart_and_soul_active = true;
            }
            ExpertAction::CarefulObservation => {
                next.buffs.careful_observation_charges =
                    next.buffs.careful_observation_charges.saturating_sub(1);
            }
            ExpertAction::TrainedPerfection => {
                next.buffs.trained_perfection_available = false;
                next.buffs.trained_perfection_active = true;
            }
            ExpertAction::QuickInnovation => {
                next.buffs.quick_innovation_available = false;
                next.buffs.innovation = 1 + primed_bonus;
            }
            ExpertAction::StellarSteadyHand => {
                next.steady_hand_charges = next.steady_hand_charges.saturating_sub(1);
                next.steady_hand_left = 3 + primed_bonus;
            }
            ExpertAction::MaterialMiracle => {
                next.material_miracle_charges = next.material_miracle_charges.saturating_sub(1);
                next.material_miracle_left = 45;
            }
            _ => {}
        }

        // 8. 更新下一状态球及可观测连续结实计数（材料奇迹生效期间与触发当回合 sturdy_streak 恒归 0）
        let miracle_rolled =
            action == ExpertAction::MaterialMiracle || state.material_miracle_left > 0;
        if action == ExpertAction::MaterialMiracle {
            next.condition = next_condition;
            next.sturdy_streak = 0;
        } else if action == ExpertAction::CarefulObservation {
            next.condition = next_condition;
            next.sturdy_streak = if !miracle_rolled
                && spec.conditions.tracks_sturdy_streak()
                && next_condition == CraftCondition::Sturdy
            {
                1
            } else {
                0
            };
        } else if action.advances_step() {
            next.condition = next_condition;
            next.sturdy_streak = if !miracle_rolled
                && spec.conditions.tracks_sturdy_streak()
                && next_condition == CraftCondition::Sturdy
            {
                if state.condition == CraftCondition::Sturdy && state.sturdy_streak == 0 {
                    // Mid-craft attach on Sturdy has unknown prior streak (0 -> stationary belief);
                    // observing a consecutive Sturdy next step transitions to streak=2 (not 1)
                    // to avoid inverting the Robust HMM posterior upward.
                    2
                } else {
                    state.sturdy_streak.saturating_add(1).min(12)
                }
            } else {
                0
            };
        }

        Some(ActionOutcome {
            next_state: next,
            succeeded,
            cp_cost,
            durability_cost: dur_cost,
            progress_gain,
            quality_gain,
        })
    }

    /// 零堆分配版本：将单个动作的完整机会节点概率转移分支写入栈缓冲区 `out`，返回写入条数（`0..=20`）。
    pub fn expand_chance_branches_into(
        state: &ExpertState,
        spec: &ExpertRecipeSpec,
        action: ExpertAction,
        out: &mut [StepBranch; 20],
    ) -> usize {
        if !Self::is_legal(state, spec, action) {
            return 0;
        }
        let succ_rate = f32::from(Self::success_rate(state, action)) / 100.0;
        let mut cond_buf = [(CraftCondition::Normal, 0.0f32); 10];
        let cond_len =
            spec.conditions
                .write_action_condition_distribution(state, action, &mut cond_buf);
        let cond_dist = &cond_buf[..cond_len];

        let mut len = 0usize;
        for &(succeeded, s_prob) in &[(true, succ_rate), (false, 1.0 - succ_rate)] {
            if s_prob <= 1e-6 {
                continue;
            }
            // 先用 Normal 试跑判断是否已终局，终局无需对球色分支展开
            if let Some(probe) =
                Self::apply_step(state, spec, action, succeeded, CraftCondition::Normal)
                    .filter(|p| p.next_state.is_terminal(spec))
            {
                if len < out.len() {
                    out[len] = StepBranch {
                        prob: s_prob,
                        succeeded,
                        state: probe.next_state,
                    };
                    len += 1;
                }
                continue;
            }
            for &(next_cond, c_prob) in cond_dist {
                if c_prob <= 1e-6 {
                    continue;
                }
                if len >= out.len() {
                    break;
                }
                if let Some(step_out) = Self::apply_step(state, spec, action, succeeded, next_cond)
                {
                    out[len] = StepBranch {
                        prob: s_prob * c_prob,
                        succeeded,
                        state: step_out.next_state,
                    };
                    len += 1;
                }
            }
        }
        len
    }

    /// 展开单个动作的完整机会节点概率转移分支（成功率 × 下一球色条件转移分布）
    pub fn expand_chance_branches(
        state: &ExpertState,
        spec: &ExpertRecipeSpec,
        action: ExpertAction,
    ) -> Vec<StepBranch> {
        let mut buf = [StepBranch {
            prob: 0.0,
            succeeded: false,
            state: *state,
        }; 20];
        let len = Self::expand_chance_branches_into(state, spec, action, &mut buf);
        buf[..len].to_vec()
    }
}

/// 制作窗关闭结果推断模式：区分「有实时施法信号立即收口」与「挂起宽容期超时后兜底收口」。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClosedInferMode {
    /// 制作窗关闭前刚观测到明确施法信号（GCD 变暗 / CP 扣减）：可立即推断完工或致死炸炉。
    ImmediateWithCastingSignal,
    /// 无施法信号但已度过 `Suspended` 宽容期（如 0-CP 完工技未抓到 GCD 帧）：
    /// 仅在处于高置信斩杀线（存在 100% 合法单步作业技可推满剩余进展）时判 `Completed`，
    /// 严禁在无施法信号下仅凭 `durability <= 10` 盲判 `Failed`。
    AfterSuspendTimeout,
}

/// 制作窗关闭或终局结算时的结果推断（显式模式版本）：
/// 1. 实读 `progress >= max_progress` → 直接 `Completed`；
/// 2. 实读 `durability == 0` → 直接 `Failed`；
/// 3. `ImmediateWithCastingSignal`：处于合法单步作业技一击推满范围内 → `Completed`；
///    否则仅当 Top-1（或无 Top-1 时残耐 `<= 10`）存在致死扣耐动作时推断 `Failed`；
/// 4. `AfterSuspendTimeout`：无需施法信号，但要求 `step >= 2 && progress > 0` 且存在
///    100% 成功率合法作业技（或 Top-1 推荐的合法作业技）可一击推满剩余进展 → `Completed`；
///    严禁无施法信号盲判 `Failed`；
/// 5. 其余视为 `AbortedOrUnknown`。
pub fn infer_closed_session_outcome_with_mode(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    last_top1: Option<ExpertAction>,
    mode: ClosedInferMode,
) -> (CraftSessionOutcome, Option<ExpertState>) {
    if spec.max_progress > 0 && state.progress >= spec.max_progress {
        return (CraftSessionOutcome::Completed, None);
    }
    if state.durability == 0 {
        return (CraftSessionOutcome::Failed, None);
    }

    let rem_prog = spec.max_progress.saturating_sub(state.progress);
    let can_finish_with = |act: ExpertAction| -> bool {
        state.buffs.final_appraisal == 0
            && ExpertSim::is_legal(state, spec, act)
            && ExpertSim::progress_gain(state, spec, act) >= rem_prog
            && ExpertSim::progress_gain(state, spec, act) > 0
    };

    let build_completed_state = |fin_act: ExpertAction| -> ExpertState {
        ExpertSim::apply_step(state, spec, fin_act, true, state.condition)
            .map(|out| {
                let mut st = out.next_state;
                st.progress = spec.max_progress;
                st
            })
            .unwrap_or_else(|| {
                let mut st = *state;
                st.step = st.step.saturating_add(1);
                st.progress = spec.max_progress;
                st
            })
    };

    match mode {
        ClosedInferMode::ImmediateWithCastingSignal => {
            let chosen_finisher = if state.buffs.final_appraisal > 0 {
                None
            } else {
                last_top1.filter(|&a| can_finish_with(a)).or_else(|| {
                    let mut best: Option<(u8, u32, ExpertAction)> = None;
                    for &act in ExpertAction::ALL {
                        if !ExpertSim::is_legal(state, spec, act) {
                            continue;
                        }
                        let gain = ExpertSim::progress_gain(state, spec, act);
                        if gain >= rem_prog && gain > 0 {
                            let rate = ExpertSim::success_rate(state, act);
                            let cand = (rate, gain, act);
                            if best.is_none_or(|b| cand.0 > b.0 || (cand.0 == b.0 && cand.1 > b.1))
                            {
                                best = Some(cand);
                            }
                        }
                    }
                    best.map(|(_, _, a)| a)
                })
            };

            if let Some(fin_act) = chosen_finisher {
                return (
                    CraftSessionOutcome::Completed,
                    Some(build_completed_state(fin_act)),
                );
            }

            let lethal_by_top1 = last_top1.is_some_and(|act| {
                ExpertSim::is_legal(state, spec, act)
                    && ExpertSim::durability_cost(state, act) >= state.durability
            });
            if lethal_by_top1 || (state.durability <= 10 && last_top1.is_none()) {
                let mut broken_state = *state;
                broken_state.step = broken_state.step.saturating_add(1);
                broken_state.durability = 0;
                return (CraftSessionOutcome::Failed, Some(broken_state));
            }

            (CraftSessionOutcome::AbortedOrUnknown, None)
        }
        ClosedInferMode::AfterSuspendTimeout => {
            // 0-CP 完工技（如 BasicSynthesis / 绝技下的模范制作）关窗兜底：
            // 1) 若求解器 Top-1 本身即为可一击推满剩余进展的合法作业技 → 直接判 Completed；
            // 2) 若无 Top-1 推荐（如未求解场景），则要求进展已过半（排除开局早期中止）
            //    且存在 100% 成功率合法作业技可一击推满剩余进展 → 判 Completed；
            // 3) 若 Top-1 推荐非完工技（如仍在做品质/Buff），则尊重玩家真实中止意图判 Aborted。
            if state.buffs.final_appraisal == 0
                && state.step >= 2
                && state.progress > 0
                && rem_prog > 0
            {
                let chosen = if let Some(top1) = last_top1 {
                    can_finish_with(top1).then_some(top1)
                } else if state.progress.saturating_mul(2) >= spec.max_progress {
                    let mut best: Option<(u32, ExpertAction)> = None;
                    for &act in ExpertAction::ALL {
                        if !ExpertSim::is_legal(state, spec, act) {
                            continue;
                        }
                        if ExpertSim::success_rate(state, act) < 100 {
                            continue;
                        }
                        let gain = ExpertSim::progress_gain(state, spec, act);
                        if gain >= rem_prog && gain > 0 && best.is_none_or(|b| gain < b.0) {
                            best = Some((gain, act));
                        }
                    }
                    best.map(|(_, a)| a)
                } else {
                    None
                };

                if let Some(fin_act) = chosen {
                    return (
                        CraftSessionOutcome::Completed,
                        Some(build_completed_state(fin_act)),
                    );
                }
            }

            // 无施法信号时严禁凭 durability <= 10 盲猜炸炉
            (CraftSessionOutcome::AbortedOrUnknown, None)
        }
    }
}

/// 兼容旧签名的制作窗关闭结果推断包装器。
pub fn infer_closed_session_outcome(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    last_top1: Option<ExpertAction>,
    had_recent_casting_activity: bool,
) -> (CraftSessionOutcome, Option<ExpertState>) {
    if spec.max_progress > 0 && state.progress >= spec.max_progress {
        return (CraftSessionOutcome::Completed, None);
    }
    if state.durability == 0 {
        return (CraftSessionOutcome::Failed, None);
    }
    if !had_recent_casting_activity {
        return (CraftSessionOutcome::AbortedOrUnknown, None);
    }
    infer_closed_session_outcome_with_mode(
        state,
        spec,
        last_top1,
        ClosedInferMode::ImmediateWithCastingSignal,
    )
}
