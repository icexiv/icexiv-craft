use std::sync::RwLock;

use craft_sim::{CraftActionMask, DoHJob, ExpertAction};
use ffprofile::{
    AddonGeometryProjector, DutyActionLayoutMode, FfxivProfileSnapshot, GeometryCalibration,
    PixelRect, Shortcut, SqPackReader,
};
use icexiv_data::dat::KeybindData;
use image::RgbaImage;
use serde::{Deserialize, Serialize};

use crate::actions::{action_level_requirement, resolve_hotbar_action};
use crate::digit_ocr::{DigitFontFamily, DigitReadMode, read_fraction_with_family};
use crate::icon_availability::{
    IconAvailabilityAssessment, IconAvailabilityConfig, IconAvailabilityState, IconLuminanceChroma,
    IconSampleRegion, IconSampleRegionKind, classify_icon_against_baseline,
    classify_icon_cold_start, sample_icon_luminance_chroma, shipped_icon_reference,
};
use crate::primitives::TextPolarity;

/// 直接从 `KEYBIND.DAT` 的公开 `bindings` 字段读取任务指令 1（左格 / 宇宙稳手）快捷键：
/// 优先 `HOTBAR_CONTENTS_ACT_L`，兼容回退 `CONTENT_ACTION_1` / `CONTENTS_ACTION_1`。
pub fn duty_action_1_shortcut(keybind: &KeybindData) -> Option<Shortcut> {
    for key in [
        "HOTBAR_CONTENTS_ACT_L",
        "CONTENT_ACTION_1",
        "CONTENTS_ACTION_1",
    ] {
        if let Some(s) = keybind
            .bindings
            .get(key)
            .and_then(|b| b.preferred_shortcut())
        {
            return Some(s);
        }
    }
    None
}

/// 约 0.05ms 轻量视觉判别 `_ActionContents` 当前为单槽（`Single`）或双槽（`Dual`）形态：
/// - 在 180×120 逻辑空间的 `y ∈ [26..74]` 上测量左翼 `[38..66]`、中缝 `[87..92]`、
///   右翼 `[118..141]` 以及单槽中心框 `[68..116]` 的边缘梯度能量；
/// - 视觉低置信或区域越界/遮挡时安全回退语义先验 `prior`。
pub fn detect_duty_action_layout_mode(
    frame: &RgbaImage,
    widget_rect: PixelRect,
    prior: DutyActionLayoutMode,
) -> (DutyActionLayoutMode, f32) {
    let (fw, fh) = frame.dimensions();
    if widget_rect.width < 36.0
        || widget_rect.height < 24.0
        || widget_rect.x < 0.0
        || widget_rect.y < 0.0
        || widget_rect.x + widget_rect.width > fw as f32 + 1.0
        || widget_rect.y + widget_rect.height > fh as f32 + 1.0
    {
        return (prior, 0.0);
    }

    let sx = widget_rect.width / DutyActionLayoutMode::WIDGET_BASE_WIDTH;
    let sy = widget_rect.height / DutyActionLayoutMode::WIDGET_BASE_HEIGHT;

    let sample_luma = |lx: f32, ly: f32| -> f32 {
        let px = (widget_rect.x + lx * sx)
            .round()
            .clamp(0.0, (fw.saturating_sub(1)) as f32) as u32;
        let py = (widget_rect.y + ly * sy)
            .round()
            .clamp(0.0, (fh.saturating_sub(1)) as f32) as u32;
        let p = frame.get_pixel(px, py);
        0.299 * f32::from(p[0]) + 0.587 * f32::from(p[1]) + 0.114 * f32::from(p[2])
    };

    let band_edge_energy = |lx0: f32, lx1: f32, ly0: f32, ly1: f32| -> f32 {
        let mut sum = 0.0f32;
        let mut cnt = 0u32;
        let mut ly = ly0;
        while ly <= ly1 {
            let mut lx = lx0;
            while lx <= lx1 {
                let c = sample_luma(lx, ly);
                let rx = sample_luma((lx + 2.0).min(179.0), ly);
                let dy = sample_luma(lx, (ly + 2.0).min(119.0));
                sum += (rx - c).abs() + (dy - c).abs();
                cnt += 1;
                lx += 3.0;
            }
            ly += 3.0;
        }
        if cnt > 0 { sum / cnt as f32 } else { 0.0 }
    };

    // 左右双槽外翼带（仅双槽在此区间有按钮金框与技能图标）
    let left_wing = band_edge_energy(38.0, 65.0, 26.0, 74.0);
    let right_wing = band_edge_energy(118.0, 141.0, 26.0, 74.0);
    // 单槽正中图标与边框带
    let center_box = band_edge_energy(70.0, 114.0, 26.0, 74.0);
    // 双槽两按钮之间的中缝带（双槽为空隙，单槽为唯一图标正中心）
    let center_gap = band_edge_energy(87.0, 92.0, 30.0, 68.0);
    // 顶部与底部空白区取较安静一侧作为背景噪声基线（避免紧邻 _ActionContents 上/下方的其他窗口边框抬高 bg_noise）
    let top_bg = band_edge_energy(30.0, 150.0, 4.0, 16.0);
    let bot_bg = band_edge_energy(30.0, 150.0, 90.0, 108.0);
    let bg_noise = top_bg.min(bot_bg);

    let min_wing = left_wing.min(right_wing);
    let max_wing = left_wing.max(right_wing);
    let wing_excess = (min_wing - bg_noise).max(0.0);
    let center_excess = (center_box - bg_noise).max(0.0);
    let gap_ratio = center_gap / min_wing.max(1.0);

    // 双槽判定：左右两翼同时具有显著高于背景的边缘能量（且中缝能量不压过双翼）
    if wing_excess >= 10.0 && min_wing >= 12.0 && gap_ratio <= 1.25 {
        let conf = ((wing_excess / (wing_excess + 12.0)) * (1.2 - 0.2 * gap_ratio.min(1.0)))
            .clamp(0.55, 0.99);
        return (DutyActionLayoutMode::Dual, conf);
    }

    // 单槽判定：正中区域有清晰按钮边缘，而左右两翼均明显安静
    if center_excess >= 10.0 && center_box >= 12.0 && max_wing < center_box * 0.50 {
        let ratio = (1.0 - max_wing / center_box.max(1.0)).clamp(0.0, 1.0);
        let conf = (0.55 + 0.44 * ratio).clamp(0.55, 0.99);
        return (DutyActionLayoutMode::Single, conf);
    }

    // 遮挡或背景纹理过杂时安全回退语义先验
    (prior, 0.25)
}

/// `_ActionContents` 左格任务制作技能图标分类（宇宙稳手 `001953` vs 奇迹之材 `061277`）
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DutyActionIconKind {
    StellarSteadyHand,
    MaterialMiracle,
    #[default]
    Unknown,
}

impl DutyActionIconKind {
    pub const fn as_expert_action(self) -> Option<ExpertAction> {
        match self {
            Self::StellarSteadyHand => Some(ExpertAction::StellarSteadyHand),
            Self::MaterialMiracle => Some(ExpertAction::MaterialMiracle),
            Self::Unknown => None,
        }
    }

    pub const fn from_expert_action(action: ExpertAction) -> Self {
        match action {
            ExpertAction::StellarSteadyHand => Self::StellarSteadyHand,
            ExpertAction::MaterialMiracle => Self::MaterialMiracle,
            _ => Self::Unknown,
        }
    }
}

/// 左格 4×4 网格中严格避开外金框与右下角 `x/y` 充能角标区 `[0.40.., 0.58..]` 的 10 个干净采样格。
const DUTY_ICON_CLEAN_CELLS: [(usize, usize); 10] = [
    (0, 0),
    (1, 0),
    (2, 0),
    (3, 0),
    (0, 1),
    (1, 1),
    (2, 1),
    (3, 1),
    (0, 2),
    (0, 3),
];

/// 宇宙稳手（Action 46843, icon 1953）在 10 个干净采样格上的离线归一化亮度 + 拮抗色度统计签名（30 维）。
const STELLAR_STEADY_HAND_ICON_DESC: [f32; 30] = [
    -0.4309, 0.0491, 0.1193, -0.0693, 0.2125, 0.2692, -0.0727, 0.1568, 0.2556, -0.5777, 0.0334,
    0.0734, 0.0714, 0.1896, 0.2824, 0.1421, 0.2983, 0.3125, 0.1678, 0.2381, 0.3175, -0.0475,
    0.1508, 0.2438, 0.2067, 0.2180, 0.3196, 0.6100, 0.1027, 0.2591,
];

/// 奇迹之材（Action 41269, icon 61277）在 10 个干净采样格上的离线归一化亮度 + 拮抗色度统计签名（30 维）。
const MATERIAL_MIRACLE_ICON_DESC: [f32; 30] = [
    -0.3482, 0.1491, 0.0605, 0.0349, 0.1647, 0.1833, 0.0052, 0.2495, 0.2733, -0.4141, 0.4513,
    0.4052, -0.2704, 0.1589, 0.1254, 0.4963, 0.0691, 0.1469, 0.5247, 0.0721, 0.2433, 0.1986,
    0.1721, 0.4721, -0.2652, 0.1236, 0.0914, 0.0382, -0.0138, -0.0224,
];

const STELLAR_STEADY_HAND_ICON_ID: u32 = 1953;
const MATERIAL_MIRACLE_ICON_ID: u32 = 61277;

#[derive(Debug, Clone, Copy)]
struct DynamicDutyIconDescriptors {
    stellar_steady_hand: [f32; 30],
    material_miracle: [f32; 30],
}

static DYNAMIC_DUTY_ICON_DESCRIPTORS: RwLock<Option<DynamicDutyIconDescriptors>> =
    RwLock::new(None);

const DUTY_ICON_MIN_SCORE: f32 = 0.72;
const DUTY_ICON_MIN_MARGIN: f32 = 0.10;
const DUTY_ICON_MIN_MEAN_V: f32 = 0.32;
const DUTY_ICON_MIN_MEAN_CHROMA: f32 = 0.08;

/// 计算给定图像槽位区域内 10 个干净采样格的 30 维归一化亮度 + 拮抗色度描述符，
/// 同时返回 `(desc, mean_v, mean_chroma)`。
fn compute_duty_action_icon_descriptor(
    frame: &RgbaImage,
    slot_rect: PixelRect,
) -> Option<([f32; 30], f32, f32)> {
    let (fw, fh) = frame.dimensions();
    if slot_rect.width < 20.0
        || slot_rect.height < 20.0
        || slot_rect.x < 0.0
        || slot_rect.y < 0.0
        || slot_rect.x + slot_rect.width > fw as f32 + 1.0
        || slot_rect.y + slot_rect.height > fh as f32 + 1.0
    {
        return None;
    }

    const X_START: f32 = 0.14;
    const X_SPAN: f32 = 0.72;
    const Y_START: f32 = 0.14;
    const Y_SPAN: f32 = 0.66;

    let mut raw = [0.0f32; 30];
    let mut sum_v = 0.0f32;
    let mut sum_chroma = 0.0f32;
    let mut total_px = 0u32;

    for (ci, &(gx, gy)) in DUTY_ICON_CLEAN_CELLS.iter().enumerate() {
        let fx0 = X_START + (gx as f32) * (X_SPAN * 0.25);
        let fx1 = X_START + ((gx + 1) as f32) * (X_SPAN * 0.25);
        let fy0 = Y_START + (gy as f32) * (Y_SPAN * 0.25);
        let fy1 = Y_START + ((gy + 1) as f32) * (Y_SPAN * 0.25);

        let px0 = (slot_rect.x + fx0 * slot_rect.width)
            .floor()
            .clamp(0.0, fw.saturating_sub(1) as f32) as u32;
        let px1 = (slot_rect.x + fx1 * slot_rect.width)
            .ceil()
            .clamp(0.0, fw as f32) as u32;
        let py0 = (slot_rect.y + fy0 * slot_rect.height)
            .floor()
            .clamp(0.0, fh.saturating_sub(1) as f32) as u32;
        let py1 = (slot_rect.y + fy1 * slot_rect.height)
            .ceil()
            .clamp(0.0, fh as f32) as u32;

        if px0 >= px1 || py0 >= py1 {
            return None;
        }

        let mut sr = 0.0f32;
        let mut sg = 0.0f32;
        let mut sb = 0.0f32;
        let mut n = 0u32;
        for y in py0..py1 {
            for x in px0..px1 {
                let p = frame.get_pixel(x, y);
                let r = f32::from(p[0]) / 255.0;
                let g = f32::from(p[1]) / 255.0;
                let b = f32::from(p[2]) / 255.0;
                let mx = r.max(g).max(b);
                let mn = r.min(g).min(b);
                sum_v += mx;
                sum_chroma += mx - mn;
                sr += r;
                sg += g;
                sb += b;
                n += 1;
            }
        }
        if n == 0 {
            return None;
        }
        total_px += n;
        let inv_n = 1.0 / n as f32;
        let mr = sr * inv_n;
        let mg = sg * inv_n;
        let mb = sb * inv_n;
        raw[ci * 3] = 0.299 * mr + 0.587 * mg + 0.114 * mb;
        raw[ci * 3 + 1] = mr - mg;
        raw[ci * 3 + 2] = 0.5 * (mr + mg) - mb;
    }

    if total_px == 0 {
        return None;
    }
    let mean_v = sum_v / total_px as f32;
    let mean_chroma = sum_chroma / total_px as f32;

    let luma_mean: f32 = (0..10).map(|i| raw[i * 3]).sum::<f32>() / 10.0;
    let luma_norm = (0..10)
        .map(|i| (raw[i * 3] - luma_mean).powi(2))
        .sum::<f32>()
        .sqrt();
    let chroma_norm = (0..10)
        .map(|i| raw[i * 3 + 1].powi(2) + raw[i * 3 + 2].powi(2))
        .sum::<f32>()
        .sqrt();
    if luma_norm < 0.05 || chroma_norm < 0.05 {
        return None;
    }

    let mut desc = [0.0f32; 30];
    for i in 0..10 {
        desc[i * 3] = (raw[i * 3] - luma_mean) / luma_norm;
        desc[i * 3 + 1] = raw[i * 3 + 1] / chroma_norm;
        desc[i * 3 + 2] = raw[i * 3 + 2] / chroma_norm;
    }
    Some((desc, mean_v, mean_chroma))
}

/// 从已打开的 [`SqPackReader`] 运行期动态解码宇宙稳手（`001953`）与奇迹之材（`061277`）
/// 图标并现算 30 维描述符；未调用或读取失败时自动回退离线常量。
///
/// 返回成功从 SqPack 现算的描述符数量（`0..=2`）。
pub fn init_native_duty_icon_descriptors(reader: &SqPackReader) -> usize {
    let decode_desc = |icon_id: u32| -> Option<[f32; 30]> {
        let tex = reader.read_icon_rgba8(icon_id).ok()?;
        let img = RgbaImage::from_raw(tex.width, tex.height, tex.rgba)?;
        let rect = PixelRect::new(0.0, 0.0, img.width() as f32, img.height() as f32);
        compute_duty_action_icon_descriptor(&img, rect).map(|(desc, _, _)| desc)
    };

    let ssh = decode_desc(STELLAR_STEADY_HAND_ICON_ID);
    let mm = decode_desc(MATERIAL_MIRACLE_ICON_ID);
    let loaded = usize::from(ssh.is_some()) + usize::from(mm.is_some());
    if loaded > 0
        && let Ok(mut guard) = DYNAMIC_DUTY_ICON_DESCRIPTORS.write()
    {
        *guard = Some(DynamicDutyIconDescriptors {
            stellar_steady_hand: ssh.unwrap_or(STELLAR_STEADY_HAND_ICON_DESC),
            material_miracle: mm.unwrap_or(MATERIAL_MIRACLE_ICON_DESC),
        });
    }
    loaded
}

fn active_duty_icon_descriptors() -> ([f32; 30], [f32; 30]) {
    if let Ok(guard) = DYNAMIC_DUTY_ICON_DESCRIPTORS.read()
        && let Some(descs) = *guard
    {
        return (descs.stellar_steady_hand, descs.material_miracle);
    }
    (STELLAR_STEADY_HAND_ICON_DESC, MATERIAL_MIRACLE_ICON_DESC)
}

/// 使用 10 格归一化亮度 + 拮抗色度统计签名分类 `_ActionContents` 左格任务制作技能图标
/// （`StellarSteadyHand` vs `MaterialMiracle`，严格排除外金框与右下角 `x/y` 充能角标区）。
///
/// 当图标处于灰暗不可用态（`is_disabled` 或明度/色度过低）、区域越界、得分 `< 0.72` 或
/// 双类边际 `< 0.10` 时，安全返回 `(DutyActionIconKind::Unknown, 0.0)`。
pub fn classify_duty_action_left_slot_icon(
    frame: &RgbaImage,
    slot_rect: PixelRect,
    is_disabled: bool,
) -> (DutyActionIconKind, f32) {
    if is_disabled {
        return (DutyActionIconKind::Unknown, 0.0);
    }
    let Some((desc, mean_v, mean_chroma)) = compute_duty_action_icon_descriptor(frame, slot_rect)
    else {
        return (DutyActionIconKind::Unknown, 0.0);
    };
    if mean_v < DUTY_ICON_MIN_MEAN_V || mean_chroma < DUTY_ICON_MIN_MEAN_CHROMA {
        return (DutyActionIconKind::Unknown, 0.0);
    }

    let score_against = |ref_desc: &[f32; 30]| -> f32 {
        let luma_dot: f32 = (0..10).map(|i| desc[i * 3] * ref_desc[i * 3]).sum();
        let chroma_dot: f32 = (0..10)
            .map(|i| desc[i * 3 + 1] * ref_desc[i * 3 + 1] + desc[i * 3 + 2] * ref_desc[i * 3 + 2])
            .sum();
        0.45 * luma_dot + 0.55 * chroma_dot
    };

    let (ssh_ref, mm_ref) = active_duty_icon_descriptors();
    let ssh_score = score_against(&ssh_ref);
    let mm_score = score_against(&mm_ref);

    let (best_kind, best_score, second_score) = if ssh_score >= mm_score {
        (DutyActionIconKind::StellarSteadyHand, ssh_score, mm_score)
    } else {
        (DutyActionIconKind::MaterialMiracle, mm_score, ssh_score)
    };
    let margin = best_score - second_score;
    if best_score >= DUTY_ICON_MIN_SCORE && margin >= DUTY_ICON_MIN_MARGIN {
        let conf = ((best_score - 0.50) * 1.4)
            .min(0.55 + margin * 2.0)
            .clamp(0.55, 0.99);
        (best_kind, conf)
    } else {
        (DutyActionIconKind::Unknown, 0.0)
    }
}

/// `_ActionContents` 任务指令 1（左格：宇宙稳手 / 奇迹之材）剩余次数与可用性视觉观测来源
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DutySteadyHandObservationSource {
    /// `_ActionContents` 为单槽模式（仅宇宙返回，无左格任务制作技能），剩余次数必为 0
    SingleSlotLayout,
    /// 左格右下角 `x/y` 充能分数 OCR 精确命中（`max` 命中候选上限集合且 `cur <= max`）
    ChargeFractionOcr,
    /// 左格图标主体呈 `0.50×` 乘暗/灰暗不可用态（0 次）
    GreyedOutIcon,
    /// 本帧无法可靠判定（遮挡 / 低置信 / 越界 / 半透明无基线），调用方维持原状态不变
    Unknown,
}

/// `_ActionContents` 任务指令 1（左格：宇宙稳手 / 奇迹之材）实时视觉观测结果
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DutySteadyHandObservation {
    pub layout_mode: DutyActionLayoutMode,
    pub layout_confidence: f32,
    /// 观测到的剩余充能次数（`None` 表示本帧不更新）
    pub observed_charges: Option<u8>,
    /// 若经由 `x/y` 分数 OCR 命中，记录原始 `(cur, max)`
    pub ocr_fraction: Option<(u8, u8)>,
    /// 左格图标主体平均明度（`mean(max(r,g,b)/255)`，排除金框与右下角充能角标）
    pub icon_mean_value: f32,
    /// 左格图标主体 90 分位明度（`p90(max(r,g,b)/255)`）
    pub icon_p90_value: f32,
    /// 左格图标主体平均 RGB 色度（`mean((max-min)/255)`，排除金框与右下角充能角标）
    pub icon_mean_chroma: f32,
    /// 左格图标主体 90 分位 RGB 色度（`p90((max-min)/255)`）
    pub icon_p90_chroma: f32,
    pub source: DutySteadyHandObservationSource,
    pub confidence: f32,
    /// 左格任务技能图标分类结果（`StellarSteadyHand` / `MaterialMiracle` / `Unknown`；
    /// 单槽、灰暗不可用态或低边际时安全返回 `Unknown`）
    #[serde(default)]
    pub detected_icon_kind: DutyActionIconKind,
    /// 左格图标分类置信度（`0.0..=1.0`）
    #[serde(default)]
    pub icon_kind_confidence: f32,
    /// 左格图标主体基于 `0.50× V + Chroma` 判据的亮/暗可用性状态（与 `x/y` 数字 OCR 解耦；
    /// 单槽布局与 `GreyedOutIcon` 下为 `Disabled`）。
    #[serde(default)]
    pub availability_state: IconAvailabilityState,
}

impl DutySteadyHandObservation {
    /// 返回实时 `0.50×` 亮/暗可用性状态（不依赖 `x/y` 数字 OCR 计数）。
    pub const fn effective_availability_state(&self) -> IconAvailabilityState {
        if !matches!(self.availability_state, IconAvailabilityState::Unknown) {
            return self.availability_state;
        }
        match self.source {
            DutySteadyHandObservationSource::SingleSlotLayout
            | DutySteadyHandObservationSource::GreyedOutIcon => IconAvailabilityState::Disabled,
            DutySteadyHandObservationSource::ChargeFractionOcr
            | DutySteadyHandObservationSource::Unknown => IconAvailabilityState::Unknown,
        }
    }
}

/// 检测 `_ActionContents` 宇宙稳手（左格）单/双槽布局、右下角 `x/y` 剩余次数与 `0.50×` 乘暗不可用态（< 0.2ms）。
///
/// 等价于以 [`ExpertAction::StellarSteadyHand`]、`addon_alpha = 255`、无自定义基线/增益调用
/// [`detect_duty_action_charges`]。
pub fn detect_duty_steady_hand_charges(
    frame: &RgbaImage,
    widget_rect: PixelRect,
    expected_max_charges: u8,
    prior_layout: DutyActionLayoutMode,
) -> DutySteadyHandObservation {
    detect_duty_action_charges(
        frame,
        widget_rect,
        ExpertAction::StellarSteadyHand,
        expected_max_charges,
        prior_layout,
        255,
        None,
        None,
    )
}

/// 统一检测 `_ActionContents` 任务指令 1（左格，支持 `StellarSteadyHand 001953` 与 `MaterialMiracle 061277`）
/// 的单/双槽布局、左格图标分类、右下角 `x/y` 充能数字与 `0.50× V + Chroma` 乘暗不可用态（< 0.2ms）。
#[allow(clippy::too_many_arguments)]
pub fn detect_duty_action_charges(
    frame: &RgbaImage,
    widget_rect: PixelRect,
    duty_action: ExpertAction,
    expected_max_charges: u8,
    prior_layout: DutyActionLayoutMode,
    addon_alpha: u8,
    bright_baseline: Option<IconLuminanceChroma>,
    bright_reference_gain: Option<f32>,
) -> DutySteadyHandObservation {
    if expected_max_charges == 0 {
        let (layout_mode, layout_confidence) =
            detect_duty_action_layout_mode(frame, widget_rect, prior_layout);
        return DutySteadyHandObservation {
            layout_mode,
            layout_confidence,
            observed_charges: None,
            ocr_fraction: None,
            icon_mean_value: 0.0,
            icon_p90_value: 0.0,
            icon_mean_chroma: 0.0,
            icon_p90_chroma: 0.0,
            source: DutySteadyHandObservationSource::Unknown,
            confidence: 0.0,
            detected_icon_kind: DutyActionIconKind::Unknown,
            icon_kind_confidence: 0.0,
            availability_state: IconAvailabilityState::Unknown,
        };
    }
    let single = [(duty_action, expected_max_charges)];
    detect_duty_action_charges_for_candidates(
        frame,
        widget_rect,
        &single,
        prior_layout,
        addon_alpha,
        bright_baseline,
        bright_reference_gain,
    )
}

/// 面向同参碰撞候选集合的多候选 `_ActionContents` 检测（< 0.25ms）：
/// - `candidate_actions`: 同 `(job, P, Q, D, layout)` 碰撞组中所有含任务技能候选的 `(ExpertAction, max_charges)` 列表（仅含 `max > 0` 项）；
/// - 区分单槽（无左格任务制作技能 => `SingleSlotLayout`, `observed_charges = Some(0)`）与双槽（有左格任务技能）；
/// - 在双槽下联合执行左格图标分类（`StellarSteadyHand 001953` vs `MaterialMiracle 061277`）、
///   多候选 `max_charges` 集合的 `x/y` 分数 OCR，以及 `0.50× V + Chroma` 乘暗不可用态检测；
/// - 灰暗不可用态或低边际时 `detected_icon_kind` 安全回退 `Unknown`，保持单/双槽与 `max_charges` 识别可靠。
#[allow(clippy::too_many_arguments)]
pub fn detect_duty_action_charges_for_candidates(
    frame: &RgbaImage,
    widget_rect: PixelRect,
    candidate_actions: &[(ExpertAction, u8)],
    prior_layout: DutyActionLayoutMode,
    addon_alpha: u8,
    bright_baseline: Option<IconLuminanceChroma>,
    bright_reference_gain: Option<f32>,
) -> DutySteadyHandObservation {
    let (layout_mode, layout_confidence) =
        detect_duty_action_layout_mode(frame, widget_rect, prior_layout);
    let make_unknown = |mode,
                        lconf,
                        stats: IconLuminanceChroma,
                        icon_kind: DutyActionIconKind,
                        icon_conf: f32,
                        avail_state: IconAvailabilityState| {
        DutySteadyHandObservation {
            layout_mode: mode,
            layout_confidence: lconf,
            observed_charges: None,
            ocr_fraction: None,
            icon_mean_value: stats.mean_v,
            icon_p90_value: stats.p90_v,
            icon_mean_chroma: stats.mean_chroma,
            icon_p90_chroma: stats.p90_chroma,
            source: DutySteadyHandObservationSource::Unknown,
            confidence: 0.0,
            detected_icon_kind: icon_kind,
            icon_kind_confidence: icon_conf,
            availability_state: avail_state,
        }
    };

    let mut allowed_maxes: Vec<u8> = Vec::new();
    let mut distinct_actions: Vec<ExpertAction> = Vec::new();
    for &(act, max_c) in candidate_actions {
        if max_c == 0 {
            continue;
        }
        if !allowed_maxes.contains(&max_c) {
            allowed_maxes.push(max_c);
        }
        if !distinct_actions.contains(&act) {
            distinct_actions.push(act);
        }
    }
    if allowed_maxes.is_empty() {
        return make_unknown(
            layout_mode,
            layout_confidence,
            IconLuminanceChroma::default(),
            DutyActionIconKind::Unknown,
            0.0,
            IconAvailabilityState::Unknown,
        );
    }

    // 1. 明确判出单槽模式（仅宇宙返回，无左格任务制作技能）-> 剩余次数必为 0
    if layout_mode == DutyActionLayoutMode::Single && layout_confidence >= 0.55 {
        return DutySteadyHandObservation {
            layout_mode,
            layout_confidence,
            observed_charges: Some(0),
            ocr_fraction: None,
            icon_mean_value: 0.0,
            icon_p90_value: 0.0,
            icon_mean_chroma: 0.0,
            icon_p90_chroma: 0.0,
            source: DutySteadyHandObservationSource::SingleSlotLayout,
            confidence: layout_confidence,
            detected_icon_kind: DutyActionIconKind::Unknown,
            icon_kind_confidence: 0.0,
            availability_state: IconAvailabilityState::Disabled,
        };
    }

    if layout_mode != DutyActionLayoutMode::Dual {
        return make_unknown(
            layout_mode,
            layout_confidence,
            IconLuminanceChroma::default(),
            DutyActionIconKind::Unknown,
            0.0,
            IconAvailabilityState::Unknown,
        );
    }

    let (fw, fh) = frame.dimensions();
    let Some((lx, ly, lw, lh)) = DutyActionLayoutMode::Dual.slot_local_rect(0) else {
        return make_unknown(
            layout_mode,
            layout_confidence,
            IconLuminanceChroma::default(),
            DutyActionIconKind::Unknown,
            0.0,
            IconAvailabilityState::Unknown,
        );
    };
    let sx = widget_rect.width / DutyActionLayoutMode::WIDGET_BASE_WIDTH;
    let sy = widget_rect.height / DutyActionLayoutMode::WIDGET_BASE_HEIGHT;
    let slot_x = widget_rect.x + lx * sx;
    let slot_y = widget_rect.y + ly * sy;
    let slot_w = lw * sx;
    let slot_h = lh * sy;
    if slot_w < 24.0
        || slot_h < 24.0
        || slot_x < 0.0
        || slot_y < 0.0
        || slot_x + slot_w > fw as f32 + 1.0
        || slot_y + slot_h > fh as f32 + 1.0
    {
        return make_unknown(
            layout_mode,
            layout_confidence,
            IconLuminanceChroma::default(),
            DutyActionIconKind::Unknown,
            0.0,
            IconAvailabilityState::Unknown,
        );
    }

    let rx0 = slot_x.round().clamp(0.0, fw.saturating_sub(1) as f32) as u32;
    let ry0 = slot_y.round().clamp(0.0, fh.saturating_sub(1) as f32) as u32;
    let rw = (slot_w.round() as u32).min(fw.saturating_sub(rx0));
    let rh = (slot_h.round() as u32).min(fh.saturating_sub(ry0));
    if rw < 20 || rh < 20 {
        return make_unknown(
            layout_mode,
            layout_confidence,
            IconLuminanceChroma::default(),
            DutyActionIconKind::Unknown,
            0.0,
            IconAvailabilityState::Unknown,
        );
    }

    // 2. 先提取左格主体明度/色度并尝试亮态图标分类（后续若确认 0.50× 乘暗则安全清回 Unknown）
    let slot_rect = PixelRect::new(rx0 as f32, ry0 as f32, rw as f32, rh as f32);
    let icon_stats =
        sample_icon_luminance_chroma(frame, slot_rect, IconSampleRegion::DUTY_ACTION_BODY)
            .unwrap_or_default();
    let (raw_icon_kind, raw_icon_conf) =
        classify_duty_action_left_slot_icon(frame, slot_rect, false);

    let avail_cfg = IconAvailabilityConfig::default();
    let availability = if let Some(base) = bright_baseline {
        classify_icon_against_baseline(icon_stats, base, None, &avail_cfg)
    } else if let Some(matched_act) = raw_icon_kind
        .as_expert_action()
        .filter(|a| distinct_actions.contains(a))
    {
        shipped_icon_reference(matched_act, IconSampleRegionKind::DutyActionBody)
            .map(|reference| {
                classify_icon_cold_start(
                    icon_stats,
                    reference,
                    addon_alpha,
                    bright_reference_gain,
                    None,
                    &avail_cfg,
                )
            })
            .unwrap_or_default()
    } else if distinct_actions.len() == 1 {
        shipped_icon_reference(distinct_actions[0], IconSampleRegionKind::DutyActionBody)
            .map(|reference| {
                classify_icon_cold_start(
                    icon_stats,
                    reference,
                    addon_alpha,
                    bright_reference_gain,
                    None,
                    &avail_cfg,
                )
            })
            .unwrap_or_default()
    } else {
        // 碰撞组同时包含稳手与奇迹之材且图标分类未决：保守要求所有候选贴图参考一致判暗或一致判亮，防止亮态稳手被奇迹之材参考误判暗
        let mut all_disabled = true;
        let mut all_bright = true;
        let mut min_conf_disabled = 1.0f32;
        let mut min_conf_bright = 1.0f32;
        let mut any_ref = false;
        let mut last_assess = IconAvailabilityAssessment::default();
        for &act in &distinct_actions {
            if let Some(reference) =
                shipped_icon_reference(act, IconSampleRegionKind::DutyActionBody)
            {
                any_ref = true;
                let a = classify_icon_cold_start(
                    icon_stats,
                    reference,
                    addon_alpha,
                    bright_reference_gain,
                    None,
                    &avail_cfg,
                );
                if a.state != IconAvailabilityState::Disabled {
                    all_disabled = false;
                } else {
                    min_conf_disabled = min_conf_disabled.min(a.confidence);
                }
                if a.state != IconAvailabilityState::Bright {
                    all_bright = false;
                } else {
                    min_conf_bright = min_conf_bright.min(a.confidence);
                }
                last_assess = a;
            }
        }
        if any_ref && all_disabled {
            IconAvailabilityAssessment {
                state: IconAvailabilityState::Disabled,
                v_ratio: last_assess.v_ratio,
                chroma_ratio: last_assess.chroma_ratio,
                state_gain: last_assess.state_gain,
                veil_alpha: last_assess.veil_alpha,
                confidence: min_conf_disabled,
            }
        } else if any_ref && all_bright {
            IconAvailabilityAssessment {
                state: IconAvailabilityState::Bright,
                v_ratio: last_assess.v_ratio,
                chroma_ratio: last_assess.chroma_ratio,
                state_gain: last_assess.state_gain,
                veil_alpha: last_assess.veil_alpha,
                confidence: min_conf_bright,
            }
        } else {
            IconAvailabilityAssessment::default()
        }
    };
    let is_disabled = availability.state == IconAvailabilityState::Disabled;
    let (detected_icon_kind, icon_kind_confidence) = if is_disabled {
        (DutyActionIconKind::Unknown, 0.0)
    } else {
        (raw_icon_kind, raw_icon_conf)
    };

    // 3. 裁切左格右下角 `x/y` 充能数字区（支持多候选 `max_charges` 集合）
    let matches_allowed_max =
        |m: u32| -> bool { u8::try_from(m).is_ok_and(|m8| allowed_maxes.contains(&m8)) };
    let matches_detected_kind_max = |m: u32| -> bool {
        let Some(act) = detected_icon_kind.as_expert_action() else {
            return false;
        };
        u8::try_from(m).is_ok_and(|m8| candidate_actions.contains(&(act, m8)))
    };

    // 实机 CN 7.55 DX11 `_ActionContents` 左格右下角 `x/y` 角标底沿延伸至 `y ≈ 0.98`
    // （旧主框止于 `0.93` 会截断 `2` 的底横导致 `2/2` 误读为 `7/2`），优先使用完整覆盖到底沿与底/右描边的窗口。
    let badge_windows: &[(f32, f32, f32, f32)] = &[
        (0.42, 0.68, 0.58, 0.34), // 主框 [0.42..1.00, 0.68..1.02]（保留底/右暗描边）
        (0.36, 0.65, 0.64, 0.35), // 略靠左/上兜底 [0.36..1.00, 0.65..1.00]（兼容低缩放与 ±2px 投影微偏）
    ];
    let mut best_ocr: Option<(u8, u8, f32)> = None;
    for &(xf, yf, wf, hf) in badge_windows {
        let cx = rx0 + (rw as f32 * xf).round() as u32;
        let cy = ry0 + (rh as f32 * yf).round() as u32;
        let cw = ((rw as f32 * wf).round() as u32).min(fw.saturating_sub(cx));
        let ch = ((rh as f32 * hf).round() as u32).min(fh.saturating_sub(cy));
        if cw < 10 || ch < 8 {
            continue;
        }
        let crop = image::imageops::crop_imm(frame, cx, cy, cw, ch).to_image();
        let try_read = |img: &RgbaImage,
                        mode: DigitReadMode,
                        family: DigitFontFamily|
         -> Option<(u8, u8, f32)> {
            let res = read_fraction_with_family(img, mode, family)?;
            if res.confidence < 0.62 {
                return None;
            }
            if matches_allowed_max(res.pair.max) && res.pair.current <= res.pair.max {
                return Some((res.pair.current as u8, res.pair.max as u8, res.confidence));
            }
            // 若主判分母受角标金边微扰（如 `2` 误读 `7`），仅当备选分母唯一命中候选上限集合
            // （或唯一命中已分类左格图标对应的上限）时采用；同时在亮态图标（`!is_disabled`）下
            // 严禁把误读分子（如 `8/4`）通过备选改写成假 `0/y`。
            let matching_alts: Vec<_> = res
                .alternatives
                .iter()
                .filter(|a| {
                    matches_allowed_max(a.max)
                        && a.current <= a.max
                        && (a.current > 0 || is_disabled)
                })
                .collect();
            if matching_alts.len() == 1 && res.confidence >= 0.66 {
                let a = matching_alts[0];
                return Some((a.current as u8, a.max as u8, res.confidence * 0.94));
            }
            if matching_alts.len() > 1 && res.confidence >= 0.66 {
                let kind_alts: Vec<_> = matching_alts
                    .into_iter()
                    .filter(|a| matches_detected_kind_max(a.max))
                    .collect();
                if kind_alts.len() == 1 {
                    let a = kind_alts[0];
                    return Some((a.current as u8, a.max as u8, res.confidence * 0.94));
                }
            }
            None
        };

        // 先走常规字族单通道热路径（~0.08ms），未命中时依次回退：
        // 1) `HudOverlay + Auto`（兼容无 CJK 字体 SDF 与压缩字形）；
        // 2) 白字黑描边相对峰值提取（挽救 1.0×~1.25× 抗锯齿发暗细笔画 `1`/`/`、半透 HUD 与亮色底纹图标）；
        // 3) 暗底或置暗图标的 L1 LightOnDark 面板提取。
        let cand = try_read(&crop, DigitReadMode::HudOverlay, DigitFontFamily::Regular)
            .or_else(|| try_read(&crop, DigitReadMode::HudOverlay, DigitFontFamily::Auto))
            .or_else(|| {
                extract_duty_outlined_badge_image(&crop).and_then(|outlined| {
                    let light_on_dark = DigitReadMode::Panel(TextPolarity::LightOnDark);
                    try_read(&outlined, light_on_dark, DigitFontFamily::Regular)
                        .or_else(|| try_read(&outlined, light_on_dark, DigitFontFamily::Auto))
                })
            })
            .or_else(|| {
                // 仅在置暗或暗底图标上回退 L1 LightOnDark 面板提取，避免亮色背景误触发
                if is_disabled || icon_stats.mean_v < 0.48 {
                    let light_on_dark = DigitReadMode::Panel(TextPolarity::LightOnDark);
                    try_read(&crop, light_on_dark, DigitFontFamily::Regular)
                        .or_else(|| try_read(&crop, light_on_dark, DigitFontFamily::Auto))
                } else {
                    None
                }
            });
        if let Some((cur, max, conf)) = cand {
            if best_ocr.is_none_or(|b| conf > b.2) {
                best_ocr = Some((cur, max, conf));
            }
            if conf >= 0.72 {
                break;
            }
        }
    }

    if let Some((cur, max, conf)) = best_ocr
        && (cur == 0 || !is_disabled)
    {
        return DutySteadyHandObservation {
            layout_mode,
            layout_confidence,
            observed_charges: Some(cur),
            ocr_fraction: Some((cur, max)),
            icon_mean_value: icon_stats.mean_v,
            icon_p90_value: icon_stats.p90_v,
            icon_mean_chroma: icon_stats.mean_chroma,
            icon_p90_chroma: icon_stats.p90_chroma,
            source: DutySteadyHandObservationSource::ChargeFractionOcr,
            confidence: conf,
            detected_icon_kind,
            icon_kind_confidence,
            availability_state: availability.state,
        };
    }

    // 4. 图标主体呈 0.50× 乘暗/灰暗不可用态 -> 判为 0 次（detected_icon_kind 已安全置为 Unknown）
    if is_disabled && layout_confidence >= 0.50 {
        let conf = availability.confidence.clamp(0.65, 0.95);
        return DutySteadyHandObservation {
            layout_mode,
            layout_confidence,
            observed_charges: Some(0),
            ocr_fraction: None,
            icon_mean_value: icon_stats.mean_v,
            icon_p90_value: icon_stats.p90_v,
            icon_mean_chroma: icon_stats.mean_chroma,
            icon_p90_chroma: icon_stats.p90_chroma,
            source: DutySteadyHandObservationSource::GreyedOutIcon,
            confidence: conf,
            detected_icon_kind: DutyActionIconKind::Unknown,
            icon_kind_confidence: 0.0,
            availability_state: IconAvailabilityState::Disabled,
        };
    }

    make_unknown(
        layout_mode,
        layout_confidence,
        icon_stats,
        detected_icon_kind,
        icon_kind_confidence,
        availability.state,
    )
}

/// 为 `_ActionContents` 右下角白字黑描边 `x/y` 充能角标提取连续灰度的暗底前景图：
/// 相比通用 `HudOverlay`（`peak_white >= 188` 且 `luma_floor = (peak_white - 29).max(178)`），
/// 采用相对峰值自适应阈值（保留 1.0×~1.25× 缩放下抗锯齿发暗的细笔画 `1`/`/` 及半透 HUD），
/// 并要求像素周围紧致 `r = 2..3px` 内存在暗描边/暗底对比，避免亮色底纹图标或浅色主题背景误触发。
fn extract_duty_outlined_badge_image(crop: &RgbaImage) -> Option<RgbaImage> {
    let (w_u, h_u) = crop.dimensions();
    let w = w_u as usize;
    let h = h_u as usize;
    if w < 10 || h < 8 {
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
    let mut out = RgbaImage::from_pixel(w_u, h_u, image::Rgba([22, 22, 24, 255]));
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
            out.put_pixel(x as u32, y as u32, image::Rgba([v, v, v, 255]));
            fg_cnt += 1;
        }
    }
    (fg_cnt >= 8).then_some(out)
}

/// 单个制作技能的外部执行通道
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ActionDispatch {
    /// 优先：已绑定快捷键（含可选槽位预测框用于可视化调试）
    Keybind {
        shortcut: Shortcut,
        bar: u8,
        slot: u8,
        projected_rect: Option<PixelRect>,
    },
    /// 兜底：无快捷键但在热键栏可见，使用预测像素框点击
    HotbarClick {
        bar: u8,
        slot: u8,
        projected_rect: PixelRect,
    },
    /// 未出现在该职业生效热键栏中
    Missing,
}

impl ActionDispatch {
    pub fn is_available(&self) -> bool {
        !matches!(self, Self::Missing)
    }

    pub fn is_keybind(&self) -> bool {
        matches!(self, Self::Keybind { .. })
    }

    fn priority_rank(&self) -> u8 {
        match self {
            Self::Keybind { shortcut, .. } if shortcut.key.is_keyboard_key() => 3,
            Self::Keybind { .. } => 2,
            Self::HotbarClick { .. } => 1,
            Self::Missing => 0,
        }
    }
}

/// 某职业在特定窗口分辨率下的完整技能派发表
#[derive(Debug, Clone)]
pub struct SkillDispatchTable {
    pub job: DoHJob,
    pub frame_size: (u32, u32),
    entries: Vec<(ExpertAction, ActionDispatch)>,
    /// 常规热键栏 1..=10（索引 0..10）在 `ADDON.DAT` 中是否 HUD 可见（供 GCD 视觉采样排除隐藏栏）
    hud_visible_bars: [bool; 10],
}

impl SkillDispatchTable {
    /// 从已解码的 FF14 配置快照构建某生产职业的技能派发表（包含全量 35 个 [`ExpertAction`]）
    pub fn build(
        job: DoHJob,
        snapshot: &FfxivProfileSnapshot,
        frame_size: (u32, u32),
        calibration: GeometryCalibration,
    ) -> Self {
        Self::build_with_scale(job, snapshot, frame_size, calibration, 1.0)
    }

    /// 使用显式 `buffer_to_game_scale` 构建某生产职业的技能派发表（默认双槽 `_ActionContents` 先验）
    pub fn build_with_scale(
        job: DoHJob,
        snapshot: &FfxivProfileSnapshot,
        frame_size: (u32, u32),
        calibration: GeometryCalibration,
        buffer_to_game_scale: f32,
    ) -> Self {
        Self::build_with_scale_and_duty_mode(
            job,
            snapshot,
            frame_size,
            calibration,
            buffer_to_game_scale,
            DutyActionLayoutMode::Dual,
        )
    }

    /// 使用显式 `buffer_to_game_scale` 与 `_ActionContents` 单/双槽模式构建某生产职业的技能派发表
    pub fn build_with_scale_and_duty_mode(
        job: DoHJob,
        snapshot: &FfxivProfileSnapshot,
        frame_size: (u32, u32),
        calibration: GeometryCalibration,
        buffer_to_game_scale: f32,
        duty_mode: DutyActionLayoutMode,
    ) -> Self {
        let projector =
            AddonGeometryProjector::new(&snapshot.addon, &snapshot.cfg, frame_size, calibration)
                .with_buffer_to_game_scale(buffer_to_game_scale);
        let effective_slots = snapshot
            .hotbar
            .effective_slots_for_job(job.class_job_id(), &snapshot.common);

        let mut hud_visible_bars = [false; 10];
        for (bar_idx, slot_vis) in hud_visible_bars.iter_mut().enumerate() {
            *slot_vis = snapshot.is_hotbar_visible(bar_idx as u8);
        }

        let mut best: Vec<(ExpertAction, ActionDispatch)> = ExpertAction::ALL
            .iter()
            .copied()
            .map(|action| (action, ActionDispatch::Missing))
            .collect();

        for slot in effective_slots {
            let Some(action) = resolve_hotbar_action(job, slot.cmd_type, slot.cmd_id) else {
                continue;
            };
            let hud_visible = hud_visible_bars
                .get(slot.hotbar_id as usize)
                .copied()
                .unwrap_or(false);
            let rect = projector.project_hotbar_slot(slot.hotbar_id, slot.slot_id);
            let candidate = if let Some(shortcut) = snapshot
                .keybind
                .hotbar_shortcut(slot.hotbar_id, slot.slot_id)
            {
                ActionDispatch::Keybind {
                    shortcut,
                    bar: slot.hotbar_id,
                    slot: slot.slot_id,
                    projected_rect: rect,
                }
            } else if hud_visible && let Some(projected_rect) = rect {
                ActionDispatch::HotbarClick {
                    bar: slot.hotbar_id,
                    slot: slot.slot_id,
                    projected_rect,
                }
            } else {
                continue;
            };

            // 若同一技能同时放在可见栏与隐藏栏且优先级相同，优先选用 HUD 可见热键栏槽位
            let candidate_beats = |existing: &ActionDispatch| -> bool {
                let c_rank = candidate.priority_rank();
                let e_rank = existing.priority_rank();
                if c_rank != e_rank {
                    return c_rank > e_rank;
                }
                let existing_vis = match existing {
                    ActionDispatch::Keybind { bar, .. }
                    | ActionDispatch::HotbarClick { bar, .. } => hud_visible_bars
                        .get(*bar as usize)
                        .copied()
                        .unwrap_or(false),
                    ActionDispatch::Missing => false,
                };
                hud_visible && !existing_vis
            };

            let is_duty_action_1 =
                slot.cmd_type == ffprofile::HotbarCommandType::GeneralAction && slot.cmd_id == 26;
            if is_duty_action_1 {
                // 宇宙探索任务指令 1（GeneralAction 26）在稳手与奇迹之材配方间互斥共用同一槽位
                for target in [
                    ExpertAction::StellarSteadyHand,
                    ExpertAction::MaterialMiracle,
                ] {
                    if let Some((_, existing)) = best.iter_mut().find(|(a, _)| *a == target)
                        && candidate_beats(existing)
                    {
                        *existing = candidate.clone();
                    }
                }
            } else if let Some((_, existing)) = best.iter_mut().find(|(a, _)| *a == action)
                && candidate_beats(existing)
            {
                *existing = candidate;
            }
        }

        // 冒进（DaringTouch）在 FF14 7.0 中不能单独拖上热键栏，由仓促（HastyTouch）在「冒进预备」时原位替换，
        // 因此只要热键栏摆放了仓促，冒进即自动继承其槽位、快捷键与 Overlay 高亮坐标。
        let hasty_dispatch = best
            .iter()
            .find(|(a, _)| *a == ExpertAction::HastyTouch)
            .map(|(_, d)| d.clone())
            .unwrap_or(ActionDispatch::Missing);
        if let Some((_, daring)) = best
            .iter_mut()
            .find(|(a, _)| *a == ExpertAction::DaringTouch)
            && hasty_dispatch.is_available()
            && hasty_dispatch.priority_rank() >= daring.priority_rank()
        {
            *daring = hasty_dispatch;
        }

        // 宇宙探索任务指令 1（StellarSteadyHand / MaterialMiracle，同任务互斥）派发优先级：
        // 1. 常规热键栏已放对应 Action（46843 / 41269）或 `GeneralAction 26` 且绑定了快捷键（保持原状）；
        // 2. `_ActionContents` 任务指令 1（双槽左格 / 单槽居中格）：
        //    - 已绑 `HOTBAR_CONTENTS_ACT_L` -> `Keybind { bar: 255, slot: 0, projected_rect }`；
        //    - 未绑快捷键但 `_ActionContents` 可投影 -> `HotbarClick { bar: 255, slot: 0, projected_rect }`
        //      （绝不误报「未在快捷栏」，且 Overlay 精准高亮按钮）；
        // 3. 常规热键栏未绑快捷键的对应槽位 -> `HotbarClick`（若 `_ActionContents` 不可用）。
        let duty_rect = projector.project_duty_action_slot(duty_mode, 0);
        let duty_shortcut = duty_action_1_shortcut(&snapshot.keybind);
        for target in [
            ExpertAction::StellarSteadyHand,
            ExpertAction::MaterialMiracle,
        ] {
            if let Some((_, entry)) = best.iter_mut().find(|(a, _)| *a == target)
                && !entry.is_keybind()
            {
                if let Some(ref shortcut) = duty_shortcut {
                    *entry = ActionDispatch::Keybind {
                        shortcut: *shortcut,
                        bar: 255,
                        slot: 0,
                        projected_rect: duty_rect,
                    };
                } else if let Some(projected_rect) = duty_rect {
                    *entry = ActionDispatch::HotbarClick {
                        bar: 255,
                        slot: 0,
                        projected_rect,
                    };
                }
            }
        }

        Self {
            job,
            frame_size,
            entries: best,
            hud_visible_bars,
        }
    }

    /// 供测试或自定义构造直接创建派发表（默认 1..=10 常规热键栏均视为 HUD 可见）
    pub fn from_entries(
        job: DoHJob,
        frame_size: (u32, u32),
        entries: Vec<(ExpertAction, ActionDispatch)>,
    ) -> Self {
        Self {
            job,
            frame_size,
            entries,
            hud_visible_bars: [true; 10],
        }
    }

    /// 查询常规热键栏（0-based `0..10`）在 `ADDON.DAT` 中是否 HUD 可见
    pub fn is_hotbar_hud_visible(&self, bar: u8) -> bool {
        self.hud_visible_bars
            .get(bar as usize)
            .copied()
            .unwrap_or(false)
    }

    /// 显式覆写单个常规热键栏的 HUD 可见性（供单元测试与自定义派发表使用）
    pub fn with_hotbar_hud_visibility(mut self, bar: u8, visible: bool) -> Self {
        if let Some(slot) = self.hud_visible_bars.get_mut(bar as usize) {
            *slot = visible;
        }
        self
    }

    pub fn get(&self, action: ExpertAction) -> &ActionDispatch {
        self.entries
            .iter()
            .find(|(a, _)| *a == action)
            .map(|(_, d)| d)
            .unwrap_or(&ActionDispatch::Missing)
    }

    pub fn entries(&self) -> &[(ExpertAction, ActionDispatch)] {
        &self.entries
    }

    /// 定位专精技能「设计变动」在当前职业热键栏中的派发通道
    pub fn find_careful_observation(
        job: DoHJob,
        snapshot: &FfxivProfileSnapshot,
        frame_size: (u32, u32),
        calibration: GeometryCalibration,
    ) -> ActionDispatch {
        Self::build(job, snapshot, frame_size, calibration)
            .get(ExpertAction::CarefulObservation)
            .clone()
    }

    /// 生成 [`CraftActionMask`]（仅包含热键栏实际可派发的技能；
    /// 只要热键栏有 `HastyTouch`，`DaringTouch` 自动原位继承可用）
    pub fn action_mask(&self) -> CraftActionMask {
        let mut mask = CraftActionMask::none();
        for (action, dispatch) in &self.entries {
            if dispatch.is_available() {
                mask = mask.add(*action);
            }
        }
        if mask.has(ExpertAction::HastyTouch) {
            mask = mask.add(ExpertAction::DaringTouch);
        }
        mask
    }

    /// 按职业等级过滤生成 [`CraftActionMask`]（热键栏有 `HastyTouch` 且等级 >= 96 时自动包含 `DaringTouch`）
    pub fn action_mask_for_level(&self, job_level: u8) -> CraftActionMask {
        let mut mask = CraftActionMask::none();
        for (action, dispatch) in &self.entries {
            if dispatch.is_available() && action_level_requirement(*action) <= job_level {
                mask = mask.add(*action);
            }
        }
        if mask.has(ExpertAction::HastyTouch)
            && action_level_requirement(ExpertAction::DaringTouch) <= job_level
        {
            mask = mask.add(ExpertAction::DaringTouch);
        }
        mask
    }

    /// 统计 `(快捷键数, 仅点击数, 缺失数)`
    pub fn summary_counts(&self) -> (usize, usize, usize) {
        let mut keybind = 0;
        let mut click = 0;
        let mut missing = 0;
        for (_, d) in &self.entries {
            match d {
                ActionDispatch::Keybind { .. } => keybind += 1,
                ActionDispatch::HotbarClick { .. } => click += 1,
                ActionDispatch::Missing => missing += 1,
            }
        }
        (keybind, click, missing)
    }

    /// 检查在目标职业等级下缺失的关键常用制作技能
    pub fn missing_core_actions(&self, job_level: u8) -> Vec<ExpertAction> {
        const CORE: &[ExpertAction] = &[
            ExpertAction::BasicSynthesis,
            ExpertAction::BasicTouch,
            ExpertAction::MasterMend,
            ExpertAction::WasteNot,
            ExpertAction::Veneration,
            ExpertAction::StandardTouch,
            ExpertAction::GreatStrides,
            ExpertAction::Innovation,
            ExpertAction::WasteNot2,
            ExpertAction::ByregotsBlessing,
            ExpertAction::MuscleMemory,
            ExpertAction::CarefulSynthesis,
            ExpertAction::Manipulation,
            ExpertAction::PrudentTouch,
            ExpertAction::AdvancedTouch,
            ExpertAction::Reflect,
            ExpertAction::PreparatoryTouch,
            ExpertAction::Groundwork,
            ExpertAction::DelicateSynthesis,
            ExpertAction::PrudentSynthesis,
            ExpertAction::TrainedFinesse,
            ExpertAction::RefinedTouch,
            ExpertAction::ImmaculateMend,
            ExpertAction::TrainedPerfection,
        ];

        CORE.iter()
            .copied()
            .filter(|&a| action_level_requirement(a) <= job_level && !self.get(a).is_available())
            .collect()
    }
}
