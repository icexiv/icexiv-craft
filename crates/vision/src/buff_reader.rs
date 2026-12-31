use std::sync::OnceLock;
use std::time::Instant;

use ab_glyph::FontArc;
use image::{Rgba, RgbaImage, imageops};
use serde::{Deserialize, Serialize};

use crate::calibration::{NormalizedRect, WindowCalibration};
use crate::digit_ocr::{
    DigitFontFamily, DigitReadMode, read_uint_italic_regular, read_uint_with_family,
};
use crate::text_match::{rasterize_text_template, resample_bilinear, shared_cjk_font};

/// FF14 `Synthesis` 制作窗口 Buff 面板标准网格维度（3 列 × 4 行，共 12 槽）
pub const BUFF_GRID_COLS: usize = 3;
pub const BUFF_GRID_ROWS: usize = 4;

/// 制作窗口下半区 Buff 面板归一化几何常量（基于实机 476×379 基准分辨率与 150% 实帧精确标定）
const PANEL_X0: f32 = 0.016;
const PANEL_X1: f32 = 0.984;
const PANEL_Y0: f32 = 0.514;
const PANEL_Y1: f32 = 0.842;

const COL_X0: f32 = 0.020;
const COL_PITCH_X: f32 = 0.3235;
const ROW_Y0: f32 = 0.525;
const ROW_PITCH_Y: f32 = 0.080;

const SLOT_WIDTH: f32 = 0.312;
const SLOT_HEIGHT: f32 = 0.074;

const ICON_REL_X: f32 = 0.000;
const ICON_REL_Y: f32 = 0.000;
const ICON_W: f32 = 0.049;
const ICON_H: f32 = 0.070;

/// 「内静」层数（1..=10）叠加在 Buff 图标右上角，需避开紧邻图标右侧的中文首字
const STACK_BADGE_REL_X: f32 = 0.012;
const STACK_BADGE_REL_Y: f32 = -0.002;
const STACK_BADGE_W: f32 = 0.036;
const STACK_BADGE_H: f32 = 0.040;

/// Buff 中文名称区（位于图标右侧上半行，宽至 0.258 以完整覆盖 5 字名称如「工匠的绝技」）
const NAME_REL_X: f32 = 0.048;
const NAME_REL_Y: f32 = 0.001;
const NAME_W: f32 = 0.258;
const NAME_H: f32 = 0.035;

/// Buff 剩余回合数字区（位于 Buff 名称正下方，浅米黄色数字，如 `3`、`6`、`10`）
const DURATION_REL_X: f32 = 0.048;
const DURATION_REL_Y: f32 = 0.036;
const DURATION_W: f32 = 0.078;
const DURATION_H: f32 = 0.038;

/// FF14 国服制作窗口内展示的全部制作 Buff 封闭词表枚举
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CraftingBuffKind {
    InnerQuiet,
    MuscleMemory,
    Manipulation,
    WasteNot,
    WasteNot2,
    Veneration,
    Innovation,
    GreatStrides,
    Observed,
    HeartAndSoul,
    TrainedPerfection,
    Expedience,
    FinalAppraisal,
    CosmicSteadyHand,
    MaterialMiracle,
}

impl CraftingBuffKind {
    pub const fn label_cn(self) -> &'static str {
        match self {
            Self::InnerQuiet => "内静",
            Self::MuscleMemory => "坚信",
            Self::Manipulation => "掌握",
            Self::WasteNot => "俭约",
            Self::WasteNot2 => "长期俭约",
            Self::Veneration => "崇敬",
            Self::Innovation => "改革",
            Self::GreatStrides => "阔步",
            Self::Observed => "观察",
            Self::HeartAndSoul => "专心致志",
            Self::TrainedPerfection => "工匠的绝技",
            Self::Expedience => "工匠的良机",
            Self::FinalAppraisal => "最终确认",
            Self::CosmicSteadyHand => "宇宙稳手",
            Self::MaterialMiracle => "奇迹之材",
        }
    }

    pub const fn max_expected_value(self) -> Option<u8> {
        match self {
            Self::InnerQuiet => Some(10),
            Self::MuscleMemory => Some(7),
            Self::Manipulation => Some(10),
            Self::WasteNot => Some(6),
            Self::WasteNot2 => Some(10),
            Self::Veneration => Some(6),
            Self::Innovation => Some(6),
            Self::GreatStrides => Some(5),
            Self::FinalAppraisal => Some(7),
            Self::CosmicSteadyHand => Some(5),
            Self::MaterialMiracle => Some(45),
            Self::Observed | Self::Expedience => Some(3),
            Self::HeartAndSoul | Self::TrainedPerfection => None,
        }
    }

    pub const fn is_boolean_buff(self) -> bool {
        matches!(
            self,
            Self::HeartAndSoul | Self::TrainedPerfection | Self::Expedience | Self::Observed
        )
    }
}

#[derive(Debug, Clone, Copy)]
struct BuffVocabEntry {
    kind: CraftingBuffKind,
    label: &'static str,
    char_count: u8,
}

const BUFF_VOCAB: &[BuffVocabEntry] = &[
    BuffVocabEntry {
        kind: CraftingBuffKind::InnerQuiet,
        label: "内静",
        char_count: 2,
    },
    BuffVocabEntry {
        kind: CraftingBuffKind::MuscleMemory,
        label: "坚信",
        char_count: 2,
    },
    BuffVocabEntry {
        kind: CraftingBuffKind::Manipulation,
        label: "掌握",
        char_count: 2,
    },
    BuffVocabEntry {
        kind: CraftingBuffKind::WasteNot,
        label: "俭约",
        char_count: 2,
    },
    BuffVocabEntry {
        kind: CraftingBuffKind::Veneration,
        label: "崇敬",
        char_count: 2,
    },
    BuffVocabEntry {
        kind: CraftingBuffKind::Innovation,
        label: "改革",
        char_count: 2,
    },
    BuffVocabEntry {
        kind: CraftingBuffKind::GreatStrides,
        label: "阔步",
        char_count: 2,
    },
    BuffVocabEntry {
        kind: CraftingBuffKind::Observed,
        label: "观察",
        char_count: 2,
    },
    BuffVocabEntry {
        kind: CraftingBuffKind::WasteNot2,
        label: "长期俭约",
        char_count: 4,
    },
    BuffVocabEntry {
        kind: CraftingBuffKind::HeartAndSoul,
        label: "专心致志",
        char_count: 4,
    },
    BuffVocabEntry {
        kind: CraftingBuffKind::FinalAppraisal,
        label: "最终确认",
        char_count: 4,
    },
    BuffVocabEntry {
        kind: CraftingBuffKind::CosmicSteadyHand,
        label: "宇宙稳手",
        char_count: 4,
    },
    BuffVocabEntry {
        kind: CraftingBuffKind::MaterialMiracle,
        label: "奇迹之材",
        char_count: 4,
    },
    BuffVocabEntry {
        kind: CraftingBuffKind::TrainedPerfection,
        label: "工匠的绝技",
        char_count: 5,
    },
    BuffVocabEntry {
        kind: CraftingBuffKind::Expedience,
        label: "工匠的良机",
        char_count: 5,
    },
];

/// 单个 Buff 槽位的归一化子 ROI 几何布局
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BuffSlotLayout {
    pub row: u8,
    pub col: u8,
    pub slot_rect: NormalizedRect,
    pub icon_rect: NormalizedRect,
    pub stack_badge_rect: NormalizedRect,
    pub name_rect: NormalizedRect,
    pub duration_rect: NormalizedRect,
}

impl BuffSlotLayout {
    /// 构造默认网格下第 `(row, col)` 槽的归一化布局
    pub fn default_at(row: u8, col: u8) -> Self {
        let row_y = ROW_Y0 + f32::from(row) * ROW_PITCH_Y;
        Self::at_row_y(row, col, row_y)
    }

    /// 构造指定行起点 `row_y`（窗口归一化纵坐标）下第 `(row, col)` 槽的归一化布局
    pub fn at_row_y(row: u8, col: u8, row_y: f32) -> Self {
        let col_x = COL_X0 + f32::from(col) * COL_PITCH_X;
        let clamp01 = |v: f32| v.clamp(0.0, 1.0);
        Self {
            row,
            col,
            slot_rect: NormalizedRect::new(
                clamp01(col_x),
                clamp01(row_y),
                SLOT_WIDTH.min(1.0 - clamp01(col_x)),
                SLOT_HEIGHT.min(1.0 - clamp01(row_y)),
            ),
            icon_rect: NormalizedRect::new(
                clamp01(col_x + ICON_REL_X),
                clamp01(row_y + ICON_REL_Y),
                ICON_W,
                ICON_H,
            ),
            stack_badge_rect: NormalizedRect::new(
                clamp01(col_x + STACK_BADGE_REL_X),
                clamp01(row_y + STACK_BADGE_REL_Y),
                STACK_BADGE_W,
                STACK_BADGE_H,
            ),
            name_rect: NormalizedRect::new(
                clamp01(col_x + NAME_REL_X),
                clamp01(row_y + NAME_REL_Y),
                NAME_W.min(1.0 - clamp01(col_x + NAME_REL_X)),
                NAME_H,
            ),
            duration_rect: NormalizedRect::new(
                clamp01(col_x + DURATION_REL_X),
                clamp01(row_y + DURATION_REL_Y),
                DURATION_W,
                DURATION_H,
            ),
        }
    }
}

/// 单个被识别出的制作 Buff 槽详情（含匹配得分、数字置信度与归一化框，供诊断与预览图使用）
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ObservedBuffSlot {
    pub row: u8,
    pub col: u8,
    pub kind: CraftingBuffKind,
    pub label_cn: String,
    /// 层数（`内静 1..=10`）或剩余回合数（`1..=10`）；无数字的一次性 Buff 为 `None`
    pub value: Option<u8>,
    /// 中文 Buff 名 ZNCC 匹配得分（`[-1.0, 1.0]`）
    pub name_score: f32,
    /// 数字识别置信度（无数字 Buff 为 `1.0`）
    pub value_confidence: f32,
    pub layout: BuffSlotLayout,
}

impl ObservedBuffSlot {
    /// 单槽综合置信度（`name_score * 0.65 + value_confidence * 0.35`），不受面板上其他槽位影响。
    pub fn slot_confidence(&self) -> f32 {
        (self.name_score * 0.65 + self.value_confidence * 0.35).clamp(0.0, 1.0)
    }

    /// 该槽位是否达到可独立生效的高置信要求（逐槽容错，即使存在其他未识别槽位也允许单独生效）。
    pub fn is_high_confidence(&self) -> bool {
        let value_ready = self.kind.is_boolean_buff()
            || self.value.is_some()
            || (self.kind == CraftingBuffKind::MaterialMiracle && self.name_score >= 0.72);
        value_ready && self.name_score >= 0.55 && self.slot_confidence() >= 0.58
    }
}

/// 从 `Synthesis` 制作窗口 Buff 面板直接无状态读出的全部活跃制作 Buff 真值
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ObservedCraftingBuffs {
    pub inner_quiet: u8,
    pub muscle_memory: u8,
    pub manipulation: u8,
    /// 统一后的俭约剩余回合（覆盖「俭约」与「长期俭约」）
    pub waste_not: u8,
    pub veneration: u8,
    pub innovation: u8,
    pub great_strides: u8,
    pub final_appraisal: u8,
    pub observed: bool,
    pub heart_and_soul_active: bool,
    pub trained_perfection_active: bool,
    pub expedience: bool,
    pub cosmic_steady_hand: u8,
    /// 宇宙探索「材料奇迹」剩余秒数（0 表示未激活，生效时 1..=45）
    #[serde(default)]
    pub material_miracle: u8,
    /// 识别出的所有非空 Buff 槽位明细（按行优先顺序）
    #[serde(default)]
    pub slots: Vec<ObservedBuffSlot>,
    /// 检测到有内容但未能高置信归类的槽位数（用于判断是否存在鼠标遮挡或未知 Buff）
    #[serde(default)]
    pub unrecognized_slots: u8,
    /// 综合置信度（`0.0..=1.0`；确认空面板为 `1.0`）
    #[serde(default)]
    pub confidence: f32,
    /// 本次 Buff 区读取耗时（毫秒）
    #[serde(default)]
    pub elapsed_ms: f32,
}

impl ObservedCraftingBuffs {
    /// 构造「已确认面板为空」的高置信空 Buff 快照
    pub fn confirmed_empty() -> Self {
        Self {
            confidence: 1.0,
            ..Self::default()
        }
    }

    /// 当前是否无任何活跃 Buff
    pub fn is_empty(&self) -> bool {
        self.inner_quiet == 0
            && self.muscle_memory == 0
            && self.manipulation == 0
            && self.waste_not == 0
            && self.veneration == 0
            && self.innovation == 0
            && self.great_strides == 0
            && self.final_appraisal == 0
            && !self.observed
            && !self.heart_and_soul_active
            && !self.trained_perfection_active
            && !self.expedience
            && self.cosmic_steady_hand == 0
            && self.material_miracle == 0
            && self.slots.is_empty()
    }

    /// 是否达到可直接覆写全量追踪器 Buff 的高置信度要求（无未识别占位槽且综合置信度 >= 0.58）
    pub fn is_high_confidence(&self) -> bool {
        self.unrecognized_slots == 0 && self.confidence >= 0.58
    }

    /// 返回指定 Buff 槽自身的单槽识别置信度（`name_score * 0.65 + value_confidence * 0.35`），
    /// 不受其他无关未识别槽位（`unrecognized_slots`）惩罚。
    pub fn slot_confidence(&self, kind: CraftingBuffKind) -> Option<f32> {
        self.slots
            .iter()
            .filter(|s| s.kind == kind)
            .map(ObservedBuffSlot::slot_confidence)
            .max_by(f32::total_cmp)
    }

    /// 迭代所有达到高置信单槽门槛的已识别槽位（用于逐槽容错：即使存在未识别占位槽，
    /// 已清晰识别的槽位依然可在状态打分与增量同步中独立生效）。
    pub fn confident_slots(&self) -> impl Iterator<Item = &ObservedBuffSlot> {
        self.slots.iter().filter(|s| s.is_high_confidence())
    }

    /// 是否至少存在一个高置信识别的槽位。
    pub fn has_any_confident_slot(&self) -> bool {
        self.confident_slots().next().is_some()
    }

    /// 返回指定 Buff 类型得分最高的高置信单槽（不受其他未识别槽位影响）。
    pub fn confident_slot(&self, kind: CraftingBuffKind) -> Option<&ObservedBuffSlot> {
        self.confident_slots()
            .filter(|s| s.kind == kind)
            .max_by(|a, b| a.slot_confidence().total_cmp(&b.slot_confidence()))
    }

    /// 是否存在指定 Buff 类型的高置信单槽读数。
    pub fn has_confident_slot(&self, kind: CraftingBuffKind) -> bool {
        self.confident_slot(kind).is_some()
    }

    /// 返回指定 Buff 类型的高置信单槽数值（层数或剩余回合数）。
    pub fn confident_slot_value(&self, kind: CraftingBuffKind) -> Option<u8> {
        self.confident_slot(kind).and_then(|s| s.value)
    }

    /// 返回「内静」单槽自愈置信度（仅当读出明确层数 `1..=10` 时返回 `Some`），
    /// 绝不因面板上其他无关不确定槽位而被拉低。
    pub fn inner_quiet_self_heal_confidence(&self) -> Option<f32> {
        self.slots
            .iter()
            .filter(|s| s.kind == CraftingBuffKind::InnerQuiet && s.value.is_some())
            .map(ObservedBuffSlot::slot_confidence)
            .max_by(f32::total_cmp)
    }

    /// 「内静」是否具备可直接自愈的高置信单槽读数（不受其他无关未识别槽位影响）
    pub fn has_confident_inner_quiet(&self) -> bool {
        self.inner_quiet_self_heal_confidence()
            .is_some_and(|c| c >= 0.58)
    }

    /// 将一个识别出的槽位写入对应结构化字段
    pub fn apply_slot(&mut self, slot: ObservedBuffSlot) {
        match slot.kind {
            CraftingBuffKind::InnerQuiet => {
                if let Some(v) = slot.value {
                    self.inner_quiet = v.min(10);
                } else if self.inner_quiet == 0 {
                    self.inner_quiet = 1;
                }
            }
            CraftingBuffKind::MuscleMemory => {
                if let Some(v) = slot.value {
                    self.muscle_memory = v;
                }
            }
            CraftingBuffKind::Manipulation => {
                if let Some(v) = slot.value {
                    self.manipulation = v;
                }
            }
            CraftingBuffKind::WasteNot | CraftingBuffKind::WasteNot2 => {
                if let Some(v) = slot.value {
                    self.waste_not = self.waste_not.max(v);
                }
            }
            CraftingBuffKind::Veneration => {
                if let Some(v) = slot.value {
                    self.veneration = v;
                }
            }
            CraftingBuffKind::Innovation => {
                if let Some(v) = slot.value {
                    self.innovation = v;
                }
            }
            CraftingBuffKind::GreatStrides => {
                if let Some(v) = slot.value {
                    self.great_strides = v;
                }
            }
            CraftingBuffKind::FinalAppraisal => {
                if let Some(v) = slot.value {
                    self.final_appraisal = v;
                }
            }
            CraftingBuffKind::Observed => {
                self.observed = true;
            }
            CraftingBuffKind::HeartAndSoul => {
                self.heart_and_soul_active = true;
            }
            CraftingBuffKind::TrainedPerfection => {
                self.trained_perfection_active = true;
            }
            CraftingBuffKind::Expedience => {
                self.expedience = true;
            }
            CraftingBuffKind::CosmicSteadyHand => {
                self.cosmic_steady_hand = slot.value.unwrap_or(1).max(1);
            }
            CraftingBuffKind::MaterialMiracle => {
                self.material_miracle = slot.value.unwrap_or(1).clamp(1, 45);
            }
        }
        self.slots.push(slot);
    }
}

/// FF14 `Synthesis` 制作窗口 Buff 面板多槽无状态读取器（纯 CPU，单帧 `< 3ms`）
#[derive(Debug, Clone, Copy, Default)]
pub struct SynthesisBuffReader;

impl SynthesisBuffReader {
    /// 从已标定的 `Synthesis` 制作窗口中直接读取全部活跃 Buff 及层数/剩余回合。
    ///
    /// - 返回 `None`：窗口尺寸过小或面板区域超出画面无法读取；
    /// - 返回 `Some(buffs)` 且 `buffs.is_empty()`：确认面板无任何活跃 Buff；
    /// - 返回 `Some(buffs)` 且 `!buffs.is_empty()`：返回所有识别出的活跃 Buff 明细与结构化数值。
    pub fn read_calibrated(
        &self,
        frame: &RgbaImage,
        syn_cal: &WindowCalibration,
    ) -> Option<ObservedCraftingBuffs> {
        let start = Instant::now();
        let (fw, fh) = frame.dimensions();
        let win_rect = syn_cal.window_rect();
        if win_rect.width < 120.0 || win_rect.height < 100.0 {
            return None;
        }

        let panel_rect = syn_cal.to_clamped_pixel_rect(
            NormalizedRect::new(PANEL_X0, PANEL_Y0, PANEL_X1 - PANEL_X0, PANEL_Y1 - PANEL_Y0),
            fw,
            fh,
        );
        if panel_rect.width < 80.0 || panel_rect.height < 36.0 {
            return None;
        }

        // 1. 极速行扫描：以 2px 步长定位 Buff 面板内的非空水平带，空面板 < 0.05ms 直接返回
        let active_row_ys = detect_active_row_ys(frame, syn_cal);
        if active_row_ys.is_empty() {
            let mut empty = ObservedCraftingBuffs::confirmed_empty();
            empty.elapsed_ms = start.elapsed().as_secs_f32() * 1000.0;
            return Some(empty);
        }

        let mut out = ObservedCraftingBuffs::default();
        let mut slot_conf_sum = 0.0f32;
        let mut slot_conf_cnt = 0.0f32;

        for (row_idx, &row_y) in active_row_ys.iter().take(BUFF_GRID_ROWS).enumerate() {
            let mut row_has_any = false;
            for col in 0..BUFF_GRID_COLS {
                let layout = BuffSlotLayout::at_row_y(row_idx as u8, col as u8, row_y);
                if !is_slot_occupied(frame, syn_cal, &layout) {
                    continue;
                }
                row_has_any = true;

                let name_px = syn_cal.to_clamped_pixel_rect(layout.name_rect, fw, fh);
                let Some(name_crop) = crop_rect(frame, name_px) else {
                    out.unrecognized_slots = out.unrecognized_slots.saturating_add(1);
                    continue;
                };

                let Some((mut kind, name_score)) = match_buff_name(&name_crop) else {
                    out.unrecognized_slots = out.unrecognized_slots.saturating_add(1);
                    continue;
                };

                // 强安全消歧：「工匠的良机」(Expedience，必带下方回合数 1..=3 且为粉紫手图标)
                // 与「工匠的绝技」(TrainedPerfection，无下方回合数、金/银徽图标) 共享前缀「工匠的」。
                // 绝不允许把带回合数或粉紫手图标的「工匠的良机」误判为「工匠的绝技」导致低耐久炸炉！
                if kind == CraftingBuffKind::TrainedPerfection
                    && (probe_small_duration(frame, syn_cal, &layout).is_some()
                        || has_expedience_magenta_icon(frame, syn_cal, &layout))
                {
                    kind = CraftingBuffKind::Expedience;
                }

                let (value, val_conf, value_ok) =
                    read_slot_value(frame, syn_cal, &layout, kind, name_score);
                if !value_ok {
                    // 定时 Buff 读不出有效回合数时标记降置信，避免写入 0 或错误层数
                    out.unrecognized_slots = out.unrecognized_slots.saturating_add(1);
                    continue;
                }

                let slot_conf = (name_score * 0.65 + val_conf * 0.35).clamp(0.0, 1.0);
                slot_conf_sum += slot_conf;
                slot_conf_cnt += 1.0;

                out.apply_slot(ObservedBuffSlot {
                    row: row_idx as u8,
                    col: col as u8,
                    kind,
                    label_cn: kind.label_cn().to_string(),
                    value,
                    name_score,
                    value_confidence: val_conf,
                    layout,
                });
            }
            if !row_has_any && row_idx > 0 {
                break;
            }
        }

        if slot_conf_cnt > 0.0 {
            let base_conf = slot_conf_sum / slot_conf_cnt;
            // 当面板内已清晰识别出任意高置信 Buff 槽时，不因其他无关未识别槽位过度扣减综合置信度，
            // 让已高置信识别的槽位可稳定参与逐槽容错同步
            // （整面板覆写仍由 `is_high_confidence()` 严格要求 `unrecognized_slots == 0` 守门）。
            let has_clean_slot = out.slots.iter().any(ObservedBuffSlot::is_high_confidence);
            let penalty = if has_clean_slot {
                0.0
            } else {
                f32::from(out.unrecognized_slots) * 0.25
            };
            out.confidence = (base_conf - penalty).clamp(0.0, 1.0);
        } else if out.unrecognized_slots == 0 {
            out.confidence = 1.0;
        } else {
            out.confidence = 0.0;
        }

        out.elapsed_ms = start.elapsed().as_secs_f32() * 1000.0;
        Some(out)
    }
}

/// 扫描制作窗口下半区暗灰面板，返回每一行包含活跃 Buff 的归一化纵坐标起点 `row_y`
fn detect_active_row_ys(frame: &RgbaImage, syn_cal: &WindowCalibration) -> Vec<f32> {
    let (fw, fh) = frame.dimensions();
    let win_h = (syn_cal.base_height * syn_cal.eff_scale).max(1.0);
    let panel = syn_cal.to_clamped_pixel_rect(
        NormalizedRect::new(PANEL_X0, PANEL_Y0, PANEL_X1 - PANEL_X0, PANEL_Y1 - PANEL_Y0),
        fw,
        fh,
    );
    let x0 = panel.x.round().max(0.0) as u32;
    let y0 = panel.y.round().max(0.0) as u32;
    let x1 = (panel.x + panel.width).round().min(fw as f32) as u32;
    let y1 = (panel.y + panel.height).round().min(fh as f32) as u32;
    if x1 <= x0 + 16 || y1 <= y0 + 12 {
        return Vec::new();
    }

    let rows_len = (y1 - y0) as usize;
    let sampled_rows = rows_len.div_ceil(2);
    let cols_len = (x1 - x0) as usize;
    let sampled_cols = cols_len.div_ceil(2);
    let mut col_hits = vec![0usize; sampled_cols];
    let mut active_grid = vec![false; sampled_rows * sampled_cols];

    for r in 0..sampled_rows {
        let py = y0 + (r * 2) as u32;
        let row_off = r * sampled_cols;
        for c in 0..sampled_cols {
            let px_x = x0 + (c * 2) as u32;
            let px = frame.get_pixel(px_x, py);
            let max_c = px[0].max(px[1]).max(px[2]);
            let min_c = px[0].min(px[1]).min(px[2]);
            let chroma = max_c - min_c;
            if max_c >= 125 || (chroma >= 34 && max_c >= 82) {
                active_grid[row_off + c] = true;
                col_hits[c] += 1;
            }
        }
    }

    // 过滤贯穿整个 Buff 面板高度（>= 85% 行均高亮）的细竖线（如叠加 Overlay 边框），不影响正常 Buff 行扫描
    let col_line_thr = (sampled_rows * 85) / 100;
    let mut row_active = vec![0u32; rows_len];
    for r in 0..sampled_rows {
        let row_off = r * sampled_cols;
        let mut cnt = 0u32;
        for c in 0..sampled_cols {
            if active_grid[row_off + c] && (sampled_rows < 20 || col_hits[c] < col_line_thr) {
                cnt += 1;
            }
        }
        let dy = r * 2;
        row_active[dy] = cnt;
        if dy + 1 < rows_len {
            row_active[dy + 1] = cnt;
        }
    }

    // 合并行内微缝（中文名称与下方回合数字之间存在 4~6px 空隙）
    let max_inner_gap = ((win_h * 0.016).round() as usize).max(3);
    let min_band_h = ((win_h * 0.022).round() as usize).max(6);
    let min_row_hits = 4u32;

    let mut raw_bands: Vec<(usize, usize)> = Vec::new();
    let mut in_band = false;
    let mut band_start = 0usize;
    for (idx, &cnt) in row_active.iter().enumerate() {
        if cnt >= min_row_hits {
            if !in_band {
                in_band = true;
                band_start = idx;
            }
        } else if in_band {
            in_band = false;
            raw_bands.push((band_start, idx - 1));
        }
    }
    if in_band {
        raw_bands.push((band_start, rows_len - 1));
    }

    let mut merged: Vec<(usize, usize)> = Vec::new();
    for (s, e) in raw_bands {
        if let Some(last) = merged.last_mut()
            && s.saturating_sub(last.1 + 1) <= max_inner_gap
        {
            last.1 = e;
            continue;
        }
        merged.push((s, e));
    }

    let mut row_ys = Vec::new();
    let single_row_max_h = win_h * 0.092;
    for (s, e) in merged {
        let bh = e - s + 1;
        if bh < min_band_h {
            continue;
        }
        let abs_top = y0 as f32 + s as f32;
        let norm_top = ((abs_top - syn_cal.origin_y) / win_h - 0.002).clamp(PANEL_Y0, 0.775);
        if (bh as f32) <= single_row_max_h {
            row_ys.push(norm_top);
        } else {
            // 若上下两行紧密相连导致合并为高带，则按标准行距拆分
            let sub_rows = ((bh as f32) / (win_h * ROW_PITCH_Y)).round().max(1.0) as usize;
            for k in 0..sub_rows {
                let ry = norm_top + k as f32 * ROW_PITCH_Y;
                if ry <= 0.775 && row_ys.len() < BUFF_GRID_ROWS {
                    row_ys.push(ry);
                }
            }
        }
        if row_ys.len() >= BUFF_GRID_ROWS {
            break;
        }
    }

    row_ys
}

/// 快速判断单个 Buff 槽位是否有可见图标或中文名内容（2px 步长，< 0.005ms）
fn is_slot_occupied(
    frame: &RgbaImage,
    syn_cal: &WindowCalibration,
    layout: &BuffSlotLayout,
) -> bool {
    let (fw, fh) = frame.dimensions();
    let icon_px = syn_cal.to_clamped_pixel_rect(layout.icon_rect, fw, fh);
    let ix0 = icon_px.x.round().max(0.0) as u32;
    let iy0 = icon_px.y.round().max(0.0) as u32;
    let ix1 = (icon_px.x + icon_px.width).round().min(fw as f32) as u32;
    let iy1 = (icon_px.y + icon_px.height).round().min(fh as f32) as u32;
    if ix1 > ix0 + 4 && iy1 > iy0 + 4 {
        let mut total = 0u32;
        let mut active = 0u32;
        for y in (iy0..iy1).step_by(2) {
            for x in (ix0..ix1).step_by(2) {
                let px = frame.get_pixel(x, y);
                let max_c = px[0].max(px[1]).max(px[2]);
                let min_c = px[0].min(px[1]).min(px[2]);
                let chroma = max_c - min_c;
                total += 1;
                if max_c >= 120 || (chroma >= 32 && max_c >= 76) {
                    active += 1;
                }
            }
        }
        if total > 0 && (active as f32 / total as f32) >= 0.06 {
            return true;
        }
    }

    let name_px = syn_cal.to_clamped_pixel_rect(layout.name_rect, fw, fh);
    let nx0 = name_px.x.round().max(0.0) as u32;
    let ny0 = name_px.y.round().max(0.0) as u32;
    let nx1 = (name_px.x + name_px.width).round().min(fw as f32) as u32;
    let ny1 = (name_px.y + name_px.height).round().min(fh as f32) as u32;
    if nx1 > nx0 + 6 && ny1 > ny0 + 4 {
        let mut total = 0u32;
        let mut bright = 0u32;
        for y in (ny0..ny1).step_by(2) {
            for x in (nx0..nx1).step_by(2) {
                let px = frame.get_pixel(x, y);
                let max_c = px[0].max(px[1]).max(px[2]);
                total += 1;
                if max_c >= 140 {
                    bright += 1;
                }
            }
        }
        if total > 0 && (bright as f32 / total as f32) >= 0.025 {
            return true;
        }
    }

    false
}

/// 探测槽位下方是否存在有效的小回合数字（`1..=3`，用于将「工匠的良机」与无回合数的「工匠的绝技」硬隔离）
fn probe_small_duration(
    frame: &RgbaImage,
    syn_cal: &WindowCalibration,
    layout: &BuffSlotLayout,
) -> Option<(u8, f32)> {
    let (fw, fh) = frame.dimensions();
    let dur_px = syn_cal.to_clamped_pixel_rect(layout.duration_rect, fw, fh);
    let dur_crop = crop_rect(frame, dur_px)?;
    let res = read_uint_with_family(
        &dur_crop,
        DigitReadMode::DarkPanel,
        DigitFontFamily::Regular,
    )?;
    let (v, conf) = (res.value, res.confidence);
    if (1..=3).contains(&v) && conf >= 0.60 {
        Some((v as u8, conf))
    } else {
        None
    }
}

/// 探测槽位图标是否呈现「工匠的良机」标志性的粉紫色发光手掌特征
fn has_expedience_magenta_icon(
    frame: &RgbaImage,
    syn_cal: &WindowCalibration,
    layout: &BuffSlotLayout,
) -> bool {
    let (fw, fh) = frame.dimensions();
    let icon_px = syn_cal.to_clamped_pixel_rect(layout.icon_rect, fw, fh);
    let ix0 = icon_px.x.round().max(0.0) as u32;
    let iy0 = icon_px.y.round().max(0.0) as u32;
    let ix1 = (icon_px.x + icon_px.width).round().min(fw as f32) as u32;
    let iy1 = (icon_px.y + icon_px.height).round().min(fh as f32) as u32;
    if ix1 <= ix0 + 4 || iy1 <= iy0 + 4 {
        return false;
    }
    let mut total = 0u32;
    let mut magenta = 0u32;
    for y in (iy0..iy1).step_by(2) {
        for x in (ix0..ix1).step_by(2) {
            let p = frame.get_pixel(x, y);
            let r = i32::from(p[0]);
            let g = i32::from(p[1]);
            let b = i32::from(p[2]);
            total += 1;
            if r >= 145 && b >= 135 && (r - g) >= 35 && (b - g) >= 20 {
                magenta += 1;
            }
        }
    }
    total > 0 && (magenta as f32 / total as f32) >= 0.08
}

/// 读取单个槽位对应的层数或剩余回合数，返回 `(value, confidence, valid)`
fn read_slot_value(
    frame: &RgbaImage,
    syn_cal: &WindowCalibration,
    layout: &BuffSlotLayout,
    kind: CraftingBuffKind,
    name_score: f32,
) -> (Option<u8>, f32, bool) {
    let (fw, fh) = frame.dimensions();
    match kind {
        CraftingBuffKind::InnerQuiet => {
            let badge_px = syn_cal.to_clamped_pixel_rect(layout.stack_badge_rect, fw, fh);
            if let Some(badge_crop) = crop_rect(frame, badge_px)
                && let Some((v, conf)) = read_inner_quiet_stack(&badge_crop)
            {
                return (Some(v), conf, true);
            }
            // 某些简化测试图可能把层数画在名称下方，顺手做一次兜底检查
            let dur_px = syn_cal.to_clamped_pixel_rect(layout.duration_rect, fw, fh);
            if let Some(dur_crop) = crop_rect(frame, dur_px)
                && let Some(res) = read_uint_with_family(
                    &dur_crop,
                    DigitReadMode::DarkPanel,
                    DigitFontFamily::Regular,
                )
                && (1..=10).contains(&res.value)
            {
                return (Some(res.value as u8), res.confidence, true);
            }
            (None, 0.0, false)
        }
        CraftingBuffKind::HeartAndSoul | CraftingBuffKind::TrainedPerfection => {
            // 一次性无数字 Buff：匹配到名称即确认激活
            (None, 1.0, true)
        }
        CraftingBuffKind::Expedience | CraftingBuffKind::Observed => {
            // 可带 1 回合数字也可视作布尔激活态
            let dur_px = syn_cal.to_clamped_pixel_rect(layout.duration_rect, fw, fh);
            if let Some(dur_crop) = crop_rect(frame, dur_px)
                && let Some(res) = read_uint_with_family(
                    &dur_crop,
                    DigitReadMode::DarkPanel,
                    DigitFontFamily::Regular,
                )
                && (1..=3).contains(&res.value)
            {
                return (Some(res.value as u8), res.confidence, true);
            }
            (None, 0.95, true)
        }
        CraftingBuffKind::MaterialMiracle => {
            // 「奇迹之材」在实机中为 45s 实时倒计时，可能显示为纯数字 `"45"` 或带单位 `"45s"` / `"45秒"`。
            // 1) 先直接读标准 duration_rect（兼容纯数字测试图与窄后缀）；
            let dur_px = syn_cal.to_clamped_pixel_rect(layout.duration_rect, fw, fh);
            if let Some(dur_crop) = crop_rect(frame, dur_px) {
                if let Some(res) = read_uint_with_family(
                    &dur_crop,
                    DigitReadMode::DarkPanel,
                    DigitFontFamily::Regular,
                ) && (1..=45).contains(&res.value)
                {
                    return (Some(res.value as u8), res.confidence, true);
                }
                if let Some((val, conf)) = read_seconds_prefix_digits(&dur_crop, 45) {
                    return (Some(val), conf, true);
                }
            }
            // 2) 加宽右侧以容纳两位数 + `"秒"` / `"s"` 后缀，剥离尾字后再识别纯数字前缀
            let wide_rect = NormalizedRect {
                x: layout.duration_rect.x,
                y: layout.duration_rect.y,
                width: (layout.duration_rect.width * 1.45).min(0.125),
                height: layout.duration_rect.height,
            };
            let wide_px = syn_cal.to_clamped_pixel_rect(wide_rect, fw, fh);
            if let Some(wide_crop) = crop_rect(frame, wide_px)
                && let Some((val, conf)) = read_seconds_prefix_digits(&wide_crop, 45)
            {
                return (Some(val), conf, true);
            }
            // 3) 若中文名已高置信命中但秒数读不出来，安全回退为 value=None 且不计 unrecognized_slots，
            //    避免拖低整张 Buff 面板置信度连带破坏其他 Buff 直读（tracker 沿用动画秒数衰减）。
            if name_score >= 0.72 {
                (None, 0.85, true)
            } else {
                (None, 0.0, false)
            }
        }
        _ => {
            let max_v = u32::from(kind.max_expected_value().unwrap_or(12));
            let dur_px = syn_cal.to_clamped_pixel_rect(layout.duration_rect, fw, fh);
            let Some(dur_crop) = crop_rect(frame, dur_px) else {
                return (None, 0.0, false);
            };
            if let Some(res) = read_uint_with_family(
                &dur_crop,
                DigitReadMode::DarkPanel,
                DigitFontFamily::Regular,
            ) && (1..=max_v).contains(&res.value)
            {
                return (Some(res.value as u8), res.confidence, true);
            }
            (None, 0.0, false)
        }
    }
}

/// 从带 `"s"` / `"秒"` 后缀的实时秒数裁剪图（如 `"45s"`、`"45秒"`、`"8秒"`）中剥离尾缀并读取前导整数 `1..=max_val`。
fn read_seconds_prefix_digits(crop: &RgbaImage, max_val: u32) -> Option<(u8, f32)> {
    let (w, h) = crop.dimensions();
    if w < 6 || h < 6 {
        return None;
    }

    // 计算每列是否存在明亮前景像素，识别连续字块 (x_start, x_end)
    let mut col_active = vec![false; w as usize];
    for x in 0..w {
        let mut bright = 0u32;
        for y in 0..h {
            let p = crop.get_pixel(x, y);
            let lum =
                (u32::from(p[0]) * 299 + u32::from(p[1]) * 587 + u32::from(p[2]) * 114) / 1000;
            if lum >= 115 {
                bright += 1;
            }
        }
        col_active[x as usize] = bright >= 2;
    }

    let mut runs: Vec<(u32, u32)> = Vec::new();
    let mut x = 0usize;
    while x < col_active.len() {
        if col_active[x] {
            let start = x as u32;
            while x < col_active.len() && col_active[x] {
                x += 1;
            }
            runs.push((start, x as u32));
        } else {
            x += 1;
        }
    }

    // 若检测到 >= 2 个字块（如 `"45"` + `"s"` / `"4"` + `"5"` + `"秒"` / `"9"` + `"秒"`），
    // 按从右向左逐个剥离最右尾字块（保留前 k 个字块）尝试纯数字 OCR
    if runs.len() >= 2 {
        let mut best: Option<(u8, f32)> = None;
        for keep in (1..runs.len()).rev() {
            let end_x = (runs[keep - 1].1 + 2).min(w);
            if end_x < 4 {
                continue;
            }
            let sub = image::imageops::crop_imm(crop, 0, 0, end_x, h).to_image();
            if let Some(res) =
                read_uint_with_family(&sub, DigitReadMode::DarkPanel, DigitFontFamily::Regular)
                && (1..=max_val).contains(&res.value)
                && res.confidence >= 0.55
                && best.is_none_or(|(_, bc)| res.confidence > bc)
            {
                best = Some((res.value as u8, res.confidence));
                // 优先采纳保留最多有效数字块的合法识别（避免把 "45秒" 误截成 "4"）
                break;
            }
        }
        if best.is_some() {
            return best;
        }
    }

    // 兜底：若数字与 `"s"`/`"秒"` 轻微粘连成单块，按右侧比例渐进裁剪重试
    if let (Some(&(first_x, _)), Some(&(_, last_x))) = (runs.first(), runs.last()) {
        let span = last_x.saturating_sub(first_x);
        if span >= 8 {
            for frac_pct in [68u32, 60, 52, 44] {
                let end_x = (first_x + span * frac_pct / 100 + 1).min(w);
                if end_x <= first_x + 3 {
                    continue;
                }
                let sub = image::imageops::crop_imm(crop, 0, 0, end_x, h).to_image();
                if let Some(res) =
                    read_uint_with_family(&sub, DigitReadMode::DarkPanel, DigitFontFamily::Regular)
                    && (1..=max_val).contains(&res.value)
                    && res.confidence >= 0.62
                {
                    return Some((res.value as u8, res.confidence));
                }
            }
        }
    }

    None
}

/// 从「内静」图标右上角读出堆叠层数 `1..=10`：
/// 1. 自动剥离右侧紧贴 Buff 中文首字（`内`）由暗缝隔开的残边；
/// 2. 在暗描边 + 相对自适应亮白掩码上使用斜体常规字族（右倾 `AXIS` + 直立兜底）识别，
///    保留 1.0×~1.1× 抗锯齿细笔画并滤除暖色/亮白工匠帽底纹；
/// 3. 对单位数（`1..=9`）按左半暗谷智能定位角标左界（避免硬裁 `42%` 切掉右倾 `8` 的左下弧）。
fn read_inner_quiet_stack(badge_crop: &RgbaImage) -> Option<(u8, f32)> {
    let (raw_w, raw_h) = badge_crop.dimensions();
    if raw_w < 6 || raw_h < 6 {
        return None;
    }

    // 1. 剥离右侧可能擦入的 Buff 中文名首字（`内`）残边：仅当右侧 28% 区间内存在完整暗间隙时裁切
    let clean_right_w = trim_disconnected_right_bleed(badge_crop);
    let clean_crop = if clean_right_w < raw_w {
        imageops::crop_imm(badge_crop, 0, 0, clean_right_w, raw_h).to_image()
    } else {
        badge_crop.clone()
    };

    let try_crop = |crop: &RgbaImage, max_val: u32| -> Option<(u8, f32)> {
        let mut best: Option<(u8, f32)> = None;
        let update_best = |best: &mut Option<(u8, f32)>, v: u32, conf: f32| {
            if (1..=max_val).contains(&v) && best.is_none_or(|(_, bc)| conf > bc) {
                *best = Some((v as u8, conf));
            }
        };

        // 通道 A：紧致暗描边白字连续提取 + 右倾 AXIS 斜体/直立模板匹配（保留 1.0× 抗锯齿细笔画）
        if let Some(outlined) = extract_iq_outlined_badge_image(crop)
            && let Some(res) = read_uint_italic_regular(&outlined, DigitReadMode::DarkPanel)
        {
            update_best(&mut best, res.value, res.confidence);
        }

        // 通道 B：原生 HudOverlay 路径 + 右倾 AXIS 斜体/直立模板匹配（兼容高分率与合成图）
        if best.is_none_or(|(_, bc)| bc < 0.86)
            && let Some(res) = read_uint_italic_regular(crop, DigitReadMode::HudOverlay)
        {
            update_best(&mut best, res.value, res.confidence);
        }

        // 通道 C：纯低饱和高亮白字兜底（兼容无暗描边的纯合成/暖棕底图）
        if best.is_none_or(|(_, bc)| bc < 0.72) {
            let (w, h) = crop.dimensions();
            let mut clean = RgbaImage::from_pixel(w, h, Rgba([24, 24, 26, 255]));
            let mut white_cnt = 0u32;
            for y in 0..h {
                for x in 0..w {
                    let p = crop.get_pixel(x, y);
                    let min_c = p[0].min(p[1]).min(p[2]);
                    let max_c = p[0].max(p[1]).max(p[2]);
                    let chroma = max_c - min_c;
                    if min_c >= 180 && chroma <= 42 {
                        clean.put_pixel(x, y, Rgba([245, 245, 248, 255]));
                        white_cnt += 1;
                    }
                }
            }
            if white_cnt >= 8
                && let Some(res) = read_uint_italic_regular(&clean, DigitReadMode::DarkPanel)
            {
                update_best(&mut best, res.value, res.confidence * 0.92);
            }
        }
        best
    };

    let (cw, ch) = clean_crop.dimensions();
    // 检测最左 22% 列是否存在亮白工匠帽高光污染（真实 FF14 内静图标左上亮帽）
    let left_probe_w = ((cw as f32) * 0.22).round().max(2.0) as u32;
    let mut left_bright_pixels = 0u32;
    for y in 0..ch {
        for x in 0..left_probe_w.min(cw) {
            let p = clean_crop.get_pixel(x, y);
            let max_c = p[0].max(p[1]).max(p[2]);
            let min_c = p[0].min(p[1]).min(p[2]);
            let luma = 0.299 * f32::from(p[0]) + 0.587 * f32::from(p[1]) + 0.114 * f32::from(p[2]);
            if luma >= 145.0 && (max_c - min_c) <= 60 {
                left_bright_pixels += 1;
            }
        }
    }
    let left_hat_present = left_bright_pixels >= 6;

    // 2. 先尝试完整去残边角标区（覆盖两位数 `10` 与无帽污染的干净合成图）
    let full_res = try_crop(&clean_crop, 10);
    if let Some((v, conf)) = full_res
        && ((v == 10 && conf >= 0.76) || (!left_hat_present && conf >= 0.80))
    {
        return Some((v, conf));
    }

    // 3. 当存在左帽污染或完整区未高置信命中时，按暗谷裁剪避开左侧亮白工匠帽：
    //    - 先在 [12%..38%] 区间寻暗谷并允许 `1..=10`（同时兼容被亮帽紧贴的 `10` 与右倾单位数 `1..=9`）；
    //    - 再对纯单位数区 [22%..38%] 寻最暗垂直谷底，精准避开左侧亮帽且绝不切掉右倾 `8` 的左下弧。
    let mut best_right: Option<(u8, f32)> = None;
    let try_valley_window =
        |best_right: &mut Option<(u8, f32)>, lo_frac: f32, hi_frac: f32, max_v: u32| {
            let x_lo = ((cw as f32) * lo_frac).floor() as u32;
            let x_hi = ((cw as f32) * hi_frac).round() as u32;
            if cw <= x_lo + 6 || ch < 8 {
                return;
            }
            let y_lo = (ch * 12) / 100;
            let y_hi = ((ch * 88) / 100).max(y_lo + 1).min(ch);
            let mut valley_x = x_lo;
            let mut min_col_energy = f32::INFINITY;
            for x in x_lo..=x_hi.min(cw.saturating_sub(6)) {
                let mut sum = 0.0f32;
                let mut cnt = 0.0f32;
                for y in y_lo..y_hi {
                    let p = clean_crop.get_pixel(x, y);
                    let luma =
                        0.299 * f32::from(p[0]) + 0.587 * f32::from(p[1]) + 0.114 * f32::from(p[2]);
                    sum += luma;
                    cnt += 1.0;
                }
                let mean_l = if cnt > 0.0 { sum / cnt } else { 255.0 };
                if mean_l < min_col_energy {
                    min_col_energy = mean_l;
                    valley_x = x;
                }
            }

            for cand_x in [valley_x, (valley_x + 1).min(x_hi).min(cw.saturating_sub(6))] {
                let sub = imageops::crop_imm(&clean_crop, cand_x, 0, cw - cand_x, ch).to_image();
                if let Some((v, conf)) = try_crop(&sub, max_v)
                    && best_right.is_none_or(|(_, bc)| conf > bc)
                {
                    *best_right = Some((v, conf));
                }
                if best_right.is_some_and(|(_, bc)| bc >= 0.80) {
                    break;
                }
            }
        };

    try_valley_window(&mut best_right, 0.22, 0.38, 10);
    if best_right.is_none_or(|(_, bc)| bc < 0.76) {
        try_valley_window(&mut best_right, 0.12, 0.28, 10);
    }

    match (full_res, best_right) {
        (Some((10, fconf)), Some((_, rconf))) if fconf >= rconf + 0.04 => Some((10, fconf)),
        (Some(_), Some((rv, rconf))) if left_hat_present && rconf >= 0.64 => Some((rv, rconf)),
        (Some((fv, fconf)), Some((rv, rconf))) => {
            if rconf >= fconf {
                Some((rv, rconf))
            } else {
                Some((fv, fconf))
            }
        }
        (None, Some(r)) => Some(r),
        (Some(f), None) => Some(f),
        (None, None) => None,
    }
}

/// 剥离 `stack_badge_rect` 最右侧因紧邻 `NAME_REL_X` 而擦入的中文首字竖画（仅在存在明确暗缝时裁切）
fn trim_disconnected_right_bleed(crop: &RgbaImage) -> u32 {
    let (w, h) = crop.dimensions();
    if w < 12 || h < 6 {
        return w;
    }
    let y0 = (h * 10) / 100;
    let y1 = ((h * 90) / 100).max(y0 + 1).min(h);
    let col_peak = |x: u32| -> f32 {
        let mut mx = 0.0f32;
        for y in y0..y1 {
            let p = crop.get_pixel(x, y);
            let l = 0.299 * f32::from(p[0]) + 0.587 * f32::from(p[1]) + 0.114 * f32::from(p[2]);
            if l > mx {
                mx = l;
            }
        }
        mx
    };

    let search_start = ((w as f32) * 0.72).floor() as u32;
    let right_edge_bright = (w.saturating_sub(2)..w).any(|x| col_peak(x) >= 95.0);
    if !right_edge_bright {
        return w;
    }

    // 从右向左在 [72%..w-2] 寻找暗缝（峰值亮度 < 92），且暗缝左侧确有数字亮像素
    for x in (search_start..w.saturating_sub(1)).rev() {
        if col_peak(x) < 92.0 {
            let has_left_digit =
                (search_start.saturating_sub(6)..x).any(|lx| col_peak(lx) >= 120.0);
            if has_left_digit {
                return (x + 1).min(w);
            }
        }
    }
    w
}

/// 为「内静」右上角小字号白字黑描边角标提取连续灰度的暗底前景图：
/// 相比通用 `HudOverlay`（`luma_floor >= 178`），采用相对峰值自适应阈值（保留 1.0×~1.1× 抗锯齿细弧），
/// 并要求像素周围紧致 `r = 2..3px` 内存在暗描边/暗底对比，彻底压制无描边亮色底纹。
fn extract_iq_outlined_badge_image(crop: &RgbaImage) -> Option<RgbaImage> {
    let (w_u, h_u) = crop.dimensions();
    let w = w_u as usize;
    let h = h_u as usize;
    if w < 6 || h < 6 {
        return None;
    }

    let mut luma = vec![0.0f32; w * h];
    let mut chroma = vec![0u8; w * h];
    for y in 0..h {
        for x in 0..w {
            let p = crop.get_pixel(x as u32, y as u32);
            let idx = y * w + x;
            luma[idx] = 0.299 * f32::from(p[0]) + 0.587 * f32::from(p[1]) + 0.114 * f32::from(p[2]);
            chroma[idx] = p[0].max(p[1]).max(p[2]) - p[0].min(p[1]).min(p[2]);
        }
    }

    let rad = ((h as f32 * 0.14).round() as i32).clamp(2, 3);
    let min_in_dir = |x: usize, y: usize, dx: i32, dy: i32| -> f32 {
        let mut m = 255.0f32;
        for s in 1..=rad {
            let nx = x as i32 + dx * s;
            let ny = y as i32 + dy * s;
            if nx < 0 || nx >= w as i32 || ny < 0 || ny >= h as i32 {
                break;
            }
            let v = luma[ny as usize * w + nx as usize];
            if v < m {
                m = v;
            }
        }
        m
    };

    let mut outlined_lumas = Vec::new();
    let mut has_outline = vec![false; w * h];
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            if chroma[idx] > 58 || luma[idx] < 95.0 {
                continue;
            }
            let l = luma[idx];
            let ml = min_in_dir(x, y, -1, 0);
            let mr = min_in_dir(x, y, 1, 0);
            let mu = min_in_dir(x, y, 0, -1);
            let md = min_in_dir(x, y, 0, 1);
            let min_nb = ml.min(mr).min(mu).min(md);
            let ridge = (l - ml).min(l - mr).max((l - mu).min(l - md));
            if min_nb <= 108.0 && (l - min_nb >= 32.0 || ridge >= 18.0) {
                has_outline[idx] = true;
                outlined_lumas.push(l);
            }
        }
    }
    if outlined_lumas.len() < 8 {
        return None;
    }
    let p95_idx = (outlined_lumas.len() * 95) / 100;
    let peak = *outlined_lumas
        .select_nth_unstable_by(p95_idx, f32::total_cmp)
        .1;
    if peak < 125.0 {
        return None;
    }

    let floor = (peak * 0.44).clamp(78.0, 118.0);
    let denom = (peak - floor).max(20.0);
    let mut out = RgbaImage::from_pixel(w_u, h_u, Rgba([22, 22, 24, 255]));
    let mut fg_cnt = 0u32;
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            if !has_outline[idx] {
                continue;
            }
            let l = luma[idx];
            if l <= floor {
                continue;
            }
            let t = ((l - floor) / denom).clamp(0.0, 1.0);
            let v = (22.0 + 230.0 * t).round().clamp(22.0, 252.0) as u8;
            out.put_pixel(x as u32, y as u32, Rgba([v, v, v, 255]));
            fg_cnt += 1;
        }
    }
    (fg_cnt >= 8).then_some(out)
}

struct BuffNameTemplate {
    kind: CraftingBuffKind,
    char_count: u8,
    width: usize,
    height: usize,
    norm_pixels: Vec<f32>,
}

struct BuffTemplateBank {
    templates: Vec<BuffNameTemplate>,
}

static BUFF_TEMPLATE_BANK: OnceLock<Option<BuffTemplateBank>> = OnceLock::new();

fn get_buff_template_bank() -> Option<&'static BuffTemplateBank> {
    BUFF_TEMPLATE_BANK
        .get_or_init(build_buff_template_bank)
        .as_ref()
}

fn build_buff_template_bank() -> Option<BuffTemplateBank> {
    let font = shared_cjk_font()?;
    let mut templates = Vec::with_capacity(BUFF_VOCAB.len());
    for &entry in BUFF_VOCAB {
        if let Some(t) = rasterize_buff_template(font, entry) {
            templates.push(t);
        }
    }
    if templates.len() >= 10 {
        Some(BuffTemplateBank { templates })
    } else {
        None
    }
}

fn rasterize_buff_template(font: &FontArc, entry: BuffVocabEntry) -> Option<BuffNameTemplate> {
    let target_h = 16usize;
    let target_w = usize::from(entry.char_count) * 16;
    let norm_pixels = rasterize_text_template(font, entry.label, target_w, target_h)?;
    Some(BuffNameTemplate {
        kind: entry.kind,
        char_count: entry.char_count,
        width: target_w,
        height: target_h,
        norm_pixels,
    })
}

/// 封闭词表中文 Buff 名称 ZNCC 匹配（复用 `condition.rs` CJK 字体模板引擎）
pub fn match_buff_name(name_rgba: &RgbaImage) -> Option<(CraftingBuffKind, f32)> {
    let bank = get_buff_template_bank()?;
    let (w, h) = name_rgba.dimensions();
    if w < 12 || h < 8 {
        return None;
    }
    let w_usize = w as usize;
    let h_usize = h as usize;
    let raw = name_rgba.as_raw();

    // 1. 4× 隔点估计面板暗底背景亮度（25% 分位数，零三通道额外分配）
    let mut lums = Vec::with_capacity((w_usize * h_usize) / 4 + 1);
    for y in (0..h_usize).step_by(2) {
        let row_off = y * w_usize * 4;
        for x in (0..w_usize).step_by(2) {
            let off = row_off + x * 4;
            let lum = (77u32 * u32::from(raw[off])
                + 150u32 * u32::from(raw[off + 1])
                + 29u32 * u32::from(raw[off + 2]))
                >> 8;
            lums.push(lum as u8);
        }
    }
    let q25 = lums.len() / 4;
    let (_, bg_lum_ref, _) = lums.select_nth_unstable(q25);
    let bg_lum = f32::from(*bg_lum_ref);

    // 2. 提取亮白前景对比度图
    let mut sig = vec![0.0f32; w_usize * h_usize];
    let mut peak_sig = 0.0f32;
    for y in 0..h_usize {
        let row_off = y * w_usize * 4;
        let sig_row = y * w_usize;
        for x in 0..w_usize {
            let off = row_off + x * 4;
            let lum = ((77u32 * u32::from(raw[off])
                + 150u32 * u32::from(raw[off + 1])
                + 29u32 * u32::from(raw[off + 2]))
                >> 8) as f32;
            let val = (lum - bg_lum).max(0.0);
            sig[sig_row + x] = val;
            if val > peak_sig {
                peak_sig = val;
            }
        }
    }
    if peak_sig < 55.0 {
        return None;
    }

    // 3. 提取紧致主文字行包围盒
    let thr = (peak_sig * 0.34).max(40.0);
    let mut row_counts = vec![0usize; h_usize];
    for y in 0..h_usize {
        let mut cnt = 0usize;
        for x in 0..w_usize {
            if sig[y * w_usize + x] >= thr {
                cnt += 1;
            }
        }
        row_counts[y] = cnt;
    }

    let (best_y0, best_y1) = find_dominant_band(&row_counts)?;
    let line_h = (best_y1 - best_y0 + 1) as f32;
    if line_h < 6.0 {
        return None;
    }

    let mut col_counts = vec![0usize; w_usize];
    for x in 0..w_usize {
        let mut cnt = 0usize;
        for y in best_y0..=best_y1 {
            if sig[y * w_usize + x] >= thr {
                cnt += 1;
            }
        }
        col_counts[x] = cnt;
    }

    let (min_x, max_x) = find_horizontal_text_bounds(&col_counts, line_h)?;
    let bw = max_x - min_x + 1;
    let bh = best_y1 - best_y0 + 1;
    if bw < 8 || bh < 6 {
        return None;
    }

    let aspect_ratio = bw as f32 / bh as f32;

    let mut crop_gray = vec![0.0f32; bw * bh];
    for dy in 0..bh {
        for dx in 0..bw {
            let v = sig[(best_y0 + dy) * w_usize + (min_x + dx)] / peak_sig;
            crop_gray[dy * bw + dx] = if v >= 0.18 { v.clamp(0.0, 1.0) } else { 0.0 };
        }
    }

    // 按字数（2 / 4 / 5）缓存双线性重采样结果，避免重复缩放
    let mut resampled: [Option<Vec<f32>>; 6] = [None, None, None, None, None, None];
    let mut best: Option<(CraftingBuffKind, f32)> = None;

    for tmpl in &bank.templates {
        let cc = tmpl.char_count as usize;
        let expected_ar = f32::from(tmpl.char_count) * 1.04;
        let ar_diff = (aspect_ratio - expected_ar).abs();
        if ar_diff > 1.35 {
            continue;
        }
        let obs_vec = resampled[cc]
            .get_or_insert_with(|| resample_bilinear(&crop_gray, bw, bh, tmpl.width, tmpl.height));
        let full_zncc = fast_cross_shift_zncc_range(
            obs_vec,
            &tmpl.norm_pixels,
            tmpl.width,
            tmpl.height,
            0,
            tmpl.width,
        );
        // 对同前缀 5 字 Buff（「工匠的良机」vs「工匠的绝技」）额外计算后两字区分区（x >= 55%）ZNCC，
        // 避免前 3 字「工匠的」占比过高掩盖尾字差异。
        let raw_zncc = if matches!(
            tmpl.kind,
            CraftingBuffKind::TrainedPerfection | CraftingBuffKind::Expedience
        ) && tmpl.width >= 64
        {
            let tail_x0 = (tmpl.width * 11) / 20;
            let tail_zncc = fast_cross_shift_zncc_range(
                obs_vec,
                &tmpl.norm_pixels,
                tmpl.width,
                tmpl.height,
                tail_x0,
                tmpl.width,
            );
            full_zncc * 0.45 + tail_zncc * 0.55
        } else {
            full_zncc
        };
        let ar_penalty = if ar_diff > 0.55 {
            (ar_diff - 0.55) * 0.25
        } else {
            0.0
        };
        let adj = (raw_zncc - ar_penalty).clamp(-1.0, 1.0);
        if best.is_none_or(|(_, s)| adj > s) {
            best = Some((tmpl.kind, adj));
        }
    }

    best.filter(|&(_, score)| score >= 0.48)
}

/// 单遍五向微移（中心 + 上下左右 ±1px）子区间 ZNCC，保留 16×16 清晰汉字分辨率同时支持尾字局部强化区分
fn fast_cross_shift_zncc_range(
    obs: &[f32],
    tmpl_norm: &[f32],
    w: usize,
    h: usize,
    x_lo: usize,
    x_hi: usize,
) -> f32 {
    const SHIFTS: &[(i32, i32)] = &[(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)];
    let mut best = -1.0f32;
    let x_hi = x_hi.min(w);
    let x_lo = x_lo.min(x_hi);
    for &(sx, sy) in SHIFTS {
        let y_start = (-sy).max(0) as usize;
        let y_end = (h as i32 - sy).min(h as i32).max(0) as usize;
        let x_start = (x_lo as i32).max(-sx) as usize;
        let x_end = (x_hi as i32).min(w as i32 - sx).max(0) as usize;
        if y_start >= y_end || x_start >= x_end {
            continue;
        }
        let mut sum_o = 0.0f32;
        let mut sum_oo = 0.0f32;
        let mut sum_t = 0.0f32;
        let mut sum_tt = 0.0f32;
        let mut sum_ot = 0.0f32;
        let count = ((y_end - y_start) * (x_end - x_start)) as f32;
        for y in y_start..y_end {
            let oy = (y as i32 + sy) as usize;
            let o_row = oy * w;
            let t_row = y * w;
            for x in x_start..x_end {
                let ox = (x as i32 + sx) as usize;
                let ov = obs[o_row + ox];
                let tv = tmpl_norm[t_row + x];
                sum_o += ov;
                sum_oo += ov * ov;
                sum_t += tv;
                sum_tt += tv * tv;
                sum_ot += ov * tv;
            }
        }
        let num = sum_ot - (sum_o * sum_t) / count;
        let var_o = (sum_oo - (sum_o * sum_o) / count).max(0.0);
        let var_t = (sum_tt - (sum_t * sum_t) / count).max(0.0);
        let denom = (var_o * var_t).sqrt();
        if denom > 1e-5 {
            let corr = num / denom;
            if corr > best {
                best = corr;
            }
        }
    }
    best
}

fn find_dominant_band(row_counts: &[usize]) -> Option<(usize, usize)> {
    let mut best_band: Option<(usize, usize, usize)> = None;
    let mut y = 0usize;
    while y < row_counts.len() {
        if row_counts[y] >= 2 {
            let s = y;
            let mut sum = 0usize;
            while y < row_counts.len() && row_counts[y] >= 2 {
                sum += row_counts[y];
                y += 1;
            }
            let e = y - 1;
            if best_band.is_none_or(|(_, _, bs)| sum > bs) {
                best_band = Some((s, e, sum));
            }
        } else {
            y += 1;
        }
    }
    best_band.map(|(s, e, _)| (s, e))
}

fn find_horizontal_text_bounds(col_counts: &[usize], line_h: f32) -> Option<(usize, usize)> {
    let mut segs: Vec<(usize, usize)> = Vec::new();
    let mut x = 0usize;
    while x < col_counts.len() {
        if col_counts[x] >= 1 {
            let s = x;
            while x < col_counts.len() && col_counts[x] >= 1 {
                x += 1;
            }
            segs.push((s, x - 1));
        } else {
            x += 1;
        }
    }
    if segs.is_empty() {
        return None;
    }

    // Buff 名称左对齐紧靠图标右侧：从最左有效字块开始向右合并同一词组，遇到大空白立即停止（防串列）
    let max_char_gap = ((line_h * 0.72).round() as usize).max(5);
    let mut start_x = segs[0].0;
    let mut end_x = segs[0].1;
    let mut started = false;
    for &(s, e) in &segs {
        let seg_mass: usize = col_counts[s..=e].iter().sum();
        if !started {
            // 忽略贴在左边缘（x <= 1）的孤立 1px 图标边框渗色
            if s == 0 && (e - s) <= 1 && seg_mass <= 3 {
                continue;
            }
            start_x = s;
            end_x = e;
            started = true;
            continue;
        }
        if s.saturating_sub(end_x + 1) <= max_char_gap {
            end_x = e;
        } else {
            break;
        }
    }
    started.then_some((start_x, end_x))
}

fn crop_rect(frame: &RgbaImage, rect: ffprofile::PixelRect) -> Option<RgbaImage> {
    let x = rect.x.round().max(0.0) as u32;
    let y = rect.y.round().max(0.0) as u32;
    let w = rect.width.round().max(0.0) as u32;
    let h = rect.height.round().max(0.0) as u32;
    let (fw, fh) = frame.dimensions();
    if x >= fw || y >= fh || w < 2 || h < 2 {
        return None;
    }
    let cw = w.min(fw - x);
    let ch = h.min(fh - y);
    if cw < 2 || ch < 2 {
        return None;
    }
    Some(imageops::crop_imm(frame, x, y, cw, ch).to_image())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn observed_buff_slot_per_slot_fault_tolerance_works_despite_unrecognized_slots() {
        let mut buffs = ObservedCraftingBuffs {
            unrecognized_slots: 1,
            confidence: 0.72,
            ..Default::default()
        };
        // High-confidence Innovation slot
        buffs.apply_slot(ObservedBuffSlot {
            row: 0,
            col: 0,
            kind: CraftingBuffKind::Innovation,
            label_cn: "改革".to_string(),
            value: Some(4),
            name_score: 0.84,
            value_confidence: 0.92,
            layout: BuffSlotLayout::default_at(0, 0),
        });
        // Low-confidence noisy Veneration slot (must NOT pass per-slot confidence gate)
        buffs.apply_slot(ObservedBuffSlot {
            row: 0,
            col: 1,
            kind: CraftingBuffKind::Veneration,
            label_cn: "崇敬".to_string(),
            value: Some(4),
            name_score: 0.49,
            value_confidence: 0.50,
            layout: BuffSlotLayout::default_at(0, 1),
        });

        // Whole-panel overwrite stays conservative while unrecognized_slots > 0
        assert!(!buffs.is_high_confidence());
        // Per-slot API isolates high-confidence Innovation without losing it to the unrecognized slot
        assert!(buffs.has_any_confident_slot());
        assert!(buffs.has_confident_slot(CraftingBuffKind::Innovation));
        assert_eq!(
            buffs.confident_slot_value(CraftingBuffKind::Innovation),
            Some(4)
        );
        assert!(!buffs.has_confident_slot(CraftingBuffKind::Veneration));
        assert_eq!(
            buffs.confident_slot_value(CraftingBuffKind::Veneration),
            None
        );
        assert_eq!(buffs.confident_slots().count(), 1);
    }
}
