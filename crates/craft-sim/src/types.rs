use serde::{Deserialize, Serialize};

use crate::sim::ExpertAction;

/// 8 个能工巧匠职业（枚举值与 FF14 `ClassJob` ID 8..=15 一致）
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[repr(u8)]
pub enum DoHJob {
    Crp = 8,
    Bsm = 9,
    Arm = 10,
    Gsm = 11,
    Ltw = 12,
    Wvr = 13,
    Alc = 14,
    Cul = 15,
}

impl DoHJob {
    pub const ALL: [Self; 8] = [
        Self::Crp,
        Self::Bsm,
        Self::Arm,
        Self::Gsm,
        Self::Ltw,
        Self::Wvr,
        Self::Alc,
        Self::Cul,
    ];

    pub const fn from_class_job_id(id: u8) -> Option<Self> {
        match id {
            8 => Some(Self::Crp),
            9 => Some(Self::Bsm),
            10 => Some(Self::Arm),
            11 => Some(Self::Gsm),
            12 => Some(Self::Ltw),
            13 => Some(Self::Wvr),
            14 => Some(Self::Alc),
            15 => Some(Self::Cul),
            _ => None,
        }
    }

    /// 从 0..=7 的生产职业顺序索引转换（CRP=0 .. CUL=7）
    pub const fn from_job_index(id: u8) -> Option<Self> {
        match id {
            0 => Some(Self::Crp),
            1 => Some(Self::Bsm),
            2 => Some(Self::Arm),
            3 => Some(Self::Gsm),
            4 => Some(Self::Ltw),
            5 => Some(Self::Wvr),
            6 => Some(Self::Alc),
            7 => Some(Self::Cul),
            _ => None,
        }
    }

    /// FF14 `ClassJob` ID（8..=15），与 `HOTBAR.DAT` 的 `class_job_id` 字段一致
    pub const fn class_job_id(self) -> u8 {
        self as u8
    }

    /// 0..=7 的生产职业顺序索引（CRP=0 .. CUL=7）
    pub const fn job_index(self) -> u8 {
        (self as u8) - 8
    }

    pub const fn index(self) -> usize {
        self.job_index() as usize
    }

    pub const fn name_cn(self) -> &'static str {
        match self {
            Self::Crp => "刻木",
            Self::Bsm => "锻铁",
            Self::Arm => "铸甲",
            Self::Gsm => "雕金",
            Self::Ltw => "制革",
            Self::Wvr => "裁衣",
            Self::Alc => "炼金",
            Self::Cul => "烹调",
        }
    }

    /// FF14 国服完整职业名（与国服官方 `ClassJob` / `Addon` EXD 文本一致）
    pub const fn full_name_cn(self) -> &'static str {
        match self {
            Self::Crp => "刻木匠",
            Self::Bsm => "锻铁匠",
            Self::Arm => "铸甲匠",
            Self::Gsm => "雕金匠",
            Self::Ltw => "制革匠",
            Self::Wvr => "裁衣匠",
            Self::Alc => "炼金术士",
            Self::Cul => "烹调师",
        }
    }

    pub const fn name_en(self) -> &'static str {
        match self {
            Self::Crp => "CRP",
            Self::Bsm => "BSM",
            Self::Arm => "ARM",
            Self::Gsm => "GSM",
            Self::Ltw => "LTW",
            Self::Wvr => "WVR",
            Self::Alc => "ALC",
            Self::Cul => "CUL",
        }
    }
}

/// 制作状态（覆盖标准 4 种球色 + 高难度/宇宙探索 7 种特殊状态，共 11 种可观测状态）
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CraftCondition {
    Normal,
    Good,
    Excellent,
    Poor,
    Centered,
    Sturdy,
    Pliant,
    Malleable,
    Primed,
    GoodOmen,
    Robust,
}

impl CraftCondition {
    pub const ALL: [Self; 11] = [
        Self::Normal,
        Self::Good,
        Self::Excellent,
        Self::Poor,
        Self::Centered,
        Self::Sturdy,
        Self::Pliant,
        Self::Malleable,
        Self::Primed,
        Self::GoodOmen,
        Self::Robust,
    ];

    /// 对应 FF14 `RecipeLevelTable.ConditionsFlag` 中的位掩码（bit 0..=10）
    pub const fn conditions_flag_bit(self) -> u16 {
        match self {
            Self::Normal => 1 << 0,
            Self::Good => 1 << 1,
            Self::Excellent => 1 << 2,
            Self::Poor => 1 << 3,
            Self::Centered => 1 << 4,
            Self::Sturdy => 1 << 5,
            Self::Pliant => 1 << 6,
            Self::Malleable => 1 << 7,
            Self::Primed => 1 << 8,
            Self::GoodOmen => 1 << 9,
            Self::Robust => 1 << 10,
        }
    }

    /// 在给定 FF14 `RecipeLevelTable.ConditionsFlag` 位掩码下，该状态是否在实机中合法可观测。
    ///
    /// 特别注意确定性后继规则：
    /// - `bit 10 (Robust)` 必定在下一回合触发 `Sturdy`，因此即便 `bit 5 (Sturdy)` 未置位（如 `1363/1491`），`Sturdy` 仍合法可观测；
    /// - `bit 9 (GoodOmen)` 必定在下一回合触发 `Good`；
    /// - `bit 2 (Excellent)` 必定在下一回合触发 `Poor`。
    pub const fn is_observable_under_flag(self, flag: u16) -> bool {
        match self {
            Self::Normal => (flag & (1 << 0)) != 0,
            Self::Good => (flag & ((1 << 1) | (1 << 9))) != 0,
            Self::Excellent => (flag & (1 << 2)) != 0,
            Self::Poor => (flag & ((1 << 3) | (1 << 2))) != 0,
            Self::Centered => (flag & (1 << 4)) != 0,
            Self::Sturdy => (flag & ((1 << 5) | (1 << 10))) != 0,
            Self::Pliant => (flag & (1 << 6)) != 0,
            Self::Malleable => (flag & (1 << 7)) != 0,
            Self::Primed => (flag & (1 << 8)) != 0,
            Self::GoodOmen => (flag & (1 << 9)) != 0,
            Self::Robust => (flag & (1 << 10)) != 0,
        }
    }

    pub const fn name_cn(self) -> &'static str {
        match self {
            Self::Normal => "通常",
            Self::Good => "高品质",
            Self::Excellent => "最高品质",
            Self::Poor => "低品质",
            Self::Centered => "安定",
            Self::Sturdy => "结实",
            Self::Pliant => "高效",
            Self::Malleable => "大进展",
            Self::Primed => "长持续",
            Self::GoodOmen => "好兆头",
            Self::Robust => "强韧",
        }
    }
}

/// 制作技能集合的 64 位位掩码（按 [`ExpertAction::ALL`] 索引位序编码）
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct CraftActionMask(u64);

impl CraftActionMask {
    pub const fn none() -> Self {
        Self(0)
    }

    pub const fn all() -> Self {
        Self((1u64 << ExpertAction::ALL.len()) - 1)
    }

    pub const fn from_bits(bits: u64) -> Self {
        Self(bits)
    }

    pub const fn bits(self) -> u64 {
        self.0
    }

    pub const fn has(self, action: ExpertAction) -> bool {
        (self.0 & (1u64 << action.bit_index())) != 0
    }

    pub const fn add(self, action: ExpertAction) -> Self {
        Self(self.0 | (1u64 << action.bit_index()))
    }

    pub const fn remove(self, action: ExpertAction) -> Self {
        Self(self.0 & !(1u64 << action.bit_index()))
    }

    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub const fn intersection(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    pub const fn count(self) -> u32 {
        self.0.count_ones()
    }
}

/// 制作炉次收尾结果分类
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CraftSessionOutcome {
    Completed,
    Failed,
    AbortedOrUnknown,
}
