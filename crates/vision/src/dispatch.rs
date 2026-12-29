use craft_sim::{CraftActionMask, DoHJob, ExpertAction};
use ffprofile::{
    AddonGeometryProjector, DutyActionLayoutMode, FfxivProfileSnapshot, GeometryCalibration,
    PixelRect, Shortcut,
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
    // 顶部空白区作为背景噪声基线
    let bg_noise = band_edge_energy(30.0, 150.0, 4.0, 16.0);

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

/// `_ActionContents` 任务指令 1（左格：宇宙稳手 / 奇迹之材）剩余次数与可用性视觉观测来源
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DutySteadyHandObservationSource {
    /// `_ActionContents` 为单槽模式（仅宇宙返回，无左格任务制作技能），剩余次数必为 0
    SingleSlotLayout,
    /// 左格右下角 `x/y` 充能分数 OCR 精确命中（`max == expected_max && cur <= max`）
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
/// 的单/双槽布局、右下角 `x/y` 充能数字与 `0.50× V + Chroma` 乘暗不可用态（< 0.2ms）：
/// - `expected_max_charges`: 当前配方静态充能上限（`1..=4`）；为 `0` 时直接返回 `Unknown`。
/// - 单槽高置信（`Single`, `conf >= 0.55`）=> 仅有宇宙返回，无左格任务技能，返回 `Some(0)`。
/// - 双槽（`Dual`）=> 投影左格 48×48 外金框，联合检测：
///   1. 在扣除 14% 外金框与右下角角标区的主体 ROI 上通过公共 `V + Chroma` 模块判别 `0.50×` 乘暗不可用态
///      （优先相对亮态基线，冷启动无基线时按对应贴图实测参考值 + 可选同屏亮态参照增益判定；
///      半透明栏 `addon_alpha < 220` 保守关闭无基线绝对判暗）；
///   2. 左格右下角内框 `[0.42..0.95, 0.65..0.93]`（含偏移兜底 `[0.42..0.96, 0.66..0.96]`）读取 `x/y` 分数，
///      校验 `max == expected_max_charges && cur <= expected_max_charges`。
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
    let (layout_mode, layout_confidence) =
        detect_duty_action_layout_mode(frame, widget_rect, prior_layout);
    let unknown = |mode, lconf, stats: IconLuminanceChroma| DutySteadyHandObservation {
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
    };

    if expected_max_charges == 0 {
        return unknown(
            layout_mode,
            layout_confidence,
            IconLuminanceChroma::default(),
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
        };
    }

    if layout_mode != DutyActionLayoutMode::Dual {
        return unknown(
            layout_mode,
            layout_confidence,
            IconLuminanceChroma::default(),
        );
    }

    let (fw, fh) = frame.dimensions();
    let Some((lx, ly, lw, lh)) = DutyActionLayoutMode::Dual.slot_local_rect(0) else {
        return unknown(
            layout_mode,
            layout_confidence,
            IconLuminanceChroma::default(),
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
        return unknown(
            layout_mode,
            layout_confidence,
            IconLuminanceChroma::default(),
        );
    }

    let rx0 = slot_x.round().clamp(0.0, fw.saturating_sub(1) as f32) as u32;
    let ry0 = slot_y.round().clamp(0.0, fh.saturating_sub(1) as f32) as u32;
    let rw = (slot_w.round() as u32).min(fw.saturating_sub(rx0));
    let rh = (slot_h.round() as u32).min(fh.saturating_sub(ry0));
    if rw < 20 || rh < 20 {
        return unknown(
            layout_mode,
            layout_confidence,
            IconLuminanceChroma::default(),
        );
    }

    // 2. 通过公共 `V + Chroma` 模块提取左格图标主体明度与色度，并判定 0.50× 乘暗不可用态
    let slot_rect = PixelRect::new(rx0 as f32, ry0 as f32, rw as f32, rh as f32);
    let icon_stats =
        sample_icon_luminance_chroma(frame, slot_rect, IconSampleRegion::DUTY_ACTION_BODY)
            .unwrap_or_default();
    let avail_cfg = IconAvailabilityConfig::default();
    let availability = if let Some(base) = bright_baseline {
        classify_icon_against_baseline(icon_stats, base, None, &avail_cfg)
    } else if let Some(reference) =
        shipped_icon_reference(duty_action, IconSampleRegionKind::DutyActionBody)
    {
        classify_icon_cold_start(
            icon_stats,
            reference,
            addon_alpha,
            bright_reference_gain,
            None,
            &avail_cfg,
        )
    } else {
        IconAvailabilityAssessment::default()
    };
    let is_disabled = availability.state == IconAvailabilityState::Disabled;

    // 3. 裁切左格右下角 `x/y` 充能数字区（主框紧贴内框避开金色底边，兜底框兼容 ±2px 垂直偏移）
    let expected_u32 = u32::from(expected_max_charges);
    let badge_windows: &[(f32, f32, f32, f32)] = &[
        (0.42, 0.65, 0.53, 0.28), // 主框 [0.42..0.95, 0.65..0.93]
        (0.42, 0.66, 0.54, 0.30), // 垂直微偏兜底 [0.42..0.96, 0.66..0.96]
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
        let try_read = |mode: DigitReadMode, family: DigitFontFamily| -> Option<(u8, u8, f32)> {
            let res = read_fraction_with_family(&crop, mode, family)?;
            if res.confidence < 0.62 {
                return None;
            }
            if res.pair.max == expected_u32 && res.pair.current <= expected_u32 {
                return Some((res.pair.current as u8, res.pair.max as u8, res.confidence));
            }
            // 若主判分母受角标金边微扰（如 `2` 误读 `7`），仅当唯一备选分母精确吻合配方上限时采用
            let matching_alts: Vec<_> = res
                .alternatives
                .iter()
                .filter(|a| a.max == expected_u32 && a.current <= expected_u32)
                .collect();
            if matching_alts.len() == 1 && res.confidence >= 0.66 {
                let a = matching_alts[0];
                return Some((a.current as u8, a.max as u8, res.confidence * 0.94));
            }
            None
        };

        // 先走常规字族单通道热路径（~0.08ms），未命中时再回退 `Auto`（兼容无 CJK 字体 SDF 与压缩字形）
        let cand = try_read(DigitReadMode::HudOverlay, DigitFontFamily::Regular)
            .or_else(|| try_read(DigitReadMode::HudOverlay, DigitFontFamily::Auto))
            .or_else(|| {
                // 仅在置暗或暗底合成图上回退 DarkPanel，避免亮色背景误触发
                if is_disabled || icon_stats.mean_v < 0.48 {
                    try_read(DigitReadMode::DarkPanel, DigitFontFamily::Regular)
                        .or_else(|| try_read(DigitReadMode::DarkPanel, DigitFontFamily::Auto))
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
        };
    }

    // 4. 图标主体呈 0.50× 乘暗/灰暗不可用态 -> 判为 0 次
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
        };
    }

    unknown(layout_mode, layout_confidence, icon_stats)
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
