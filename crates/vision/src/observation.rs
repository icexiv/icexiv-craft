use craft_sim::CraftCondition;
use serde::{Deserialize, Serialize};

use crate::buff_reader::ObservedCraftingBuffs;

/// 通用 `当前值 / 上限值` 观测对
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ValuePair {
    pub current: u32,
    pub max: u32,
}

impl ValuePair {
    pub const fn new(current: u32, max: u32) -> Self {
        Self { current, max }
    }
}

/// 制作窗口的单帧视觉观测结果
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SynthesisObservation {
    pub window_open: bool,
    pub step: Option<u16>,
    pub durability: Option<ValuePair>,
    pub progress: Option<ValuePair>,
    pub quality: Option<ValuePair>,
    pub cp: Option<ValuePair>,
    pub condition: Option<CraftCondition>,
    /// 可选：从状态栏/升级提示观测到的当前制作职业等级（供宇宙探索升级重算触发）
    pub crafter_level: Option<u8>,
    /// 可选：从 `Synthesis` 制作窗口下半区直接无状态读出的活跃制作 Buff（`None` 表示未检测到窗口或面板不可读；`Some` 且 `is_empty()` 表示确认无任何活跃 Buff）
    #[serde(default)]
    pub observed_buffs: Option<ObservedCraftingBuffs>,
    /// 综合识别置信度（0.0..=1.0）
    pub confidence: f32,
}

impl Default for SynthesisObservation {
    fn default() -> Self {
        Self {
            window_open: false,
            step: None,
            durability: None,
            progress: None,
            quality: None,
            cp: None,
            condition: None,
            crafter_level: None,
            observed_buffs: None,
            confidence: 0.0,
        }
    }
}

impl SynthesisObservation {
    /// 是否已达成进展上限
    pub fn is_progress_complete(&self) -> bool {
        self.progress
            .is_some_and(|p| p.max > 0 && p.current >= p.max)
    }

    /// 是否已炸炉（耐久归零且进展未满）
    pub fn is_broken(&self) -> bool {
        self.durability.is_some_and(|d| d.current == 0) && !self.is_progress_complete()
    }
}

#[derive(Debug, thiserror::Error)]
pub enum VisionError {
    #[error("抓帧失败: {0}")]
    CaptureFailed(String),
    #[error("视觉识别失败: {0}")]
    RecognitionFailed(String),
}

/// 制作窗口视觉观测器抽象（离线测试使用 Mock 实现，实机接入抓帧 + OCR/颜色采样）
pub trait FrameObserver {
    fn observe(&mut self) -> Result<SynthesisObservation, VisionError>;
}
