use std::sync::Mutex;
use std::time::{Duration, Instant};

use craft_sim::CraftCondition;
use ffprofile::{AddonGeometryProjector, FfxivProfileSnapshot, GeometryCalibration, PixelRect};
use image::{RgbaImage, imageops};
use serde::{Deserialize, Serialize};

use crate::buff_reader::SynthesisBuffReader;
use crate::calibration::{
    AnchorPrior, ParameterWidgetRois, SynthesisWindowRois, WindowCalibration,
};
use crate::condition::{
    ConditionClassification, ConditionTextHint, OrbClassification,
    classify_condition_joint_with_flag,
};
use crate::digit_ocr::{
    DigitFontFamily, DigitReadMode, FractionReadResult, UintReadResult, binarize_roi,
    extract_components, read_fraction_with_family, read_fraction_with_family_and_coverage,
    read_uint_with_family, read_uint_with_family_and_coverage,
};
use crate::{SynthesisObservation, ValuePair};

/// `Synthesis` 窗口底部居中金色双箭头展开钮（`▲▲`）的实机标定归一化质心
const CHEVRON_NORM_CX: f32 = 0.4983;
const CHEVRON_NORM_CY: f32 = 0.9009;

/// `Synthesis` 窗口内 `工次` 正下方横贯全窗的浅灰浮雕水平分割线（实机 0.0px 不变特征，
/// 无论 `ADDON.DAT` 九宫格锚点 `b1=0..8`、真实制作 vs 制作模拟器、收藏品 vs 普通配方、底部面板展开/折叠均恒定）
const DIVIDER_NORM_Y: f32 = 87.9 / 568.5;
const DIVIDER_NORM_CX: f32 = 356.5 / 714.0;
const DIVIDER_NORM_W: f32 = 686.0 / 714.0;

/// 收藏品橙色外框上下横边与品质进度条底缘的归一化纵坐标（用于 100% 区分收藏品 vs 普通 HQ 布局）
const COLLECTABLE_BORDER_TOP_NORM_Y: f32 = (87.9 + 61.0) / 568.5;
const COLLECTABLE_BORDER_BOT_NORM_Y: f32 = (87.9 + 179.0) / 568.5;
const QUALITY_BAR_RIM_COLLECTABLE_NORM_Y: f32 = (87.9 + 108.0) / 568.5;
const QUALITY_BAR_RIM_NORMAL_HQ_NORM_Y: f32 = (87.9 + 120.0) / 568.5;

/// 单帧视觉读取的详细诊断结果（除 `SynthesisObservation` 外包含状态球/文字联合分类详情、自动重定位偏移与耗时）
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FrameReadOutput {
    pub observation: SynthesisObservation,
    pub orb_classification: Option<OrbClassification>,
    pub condition_classification: Option<ConditionClassification>,
    pub elapsed_ms: f32,
    /// 自动重定位/水平分割线 1px 精对准锁定的实时偏移 `(live_dx, live_dy)`（相对 `ADDON.DAT` 先验框像素坐标）
    #[serde(default)]
    pub relocation_offset: (f32, f32),
    /// 制作窗口实际锁定像素矩形（窗口开启时为 `Some`，供 Overlay 实时跟随移动/精对准后的制作窗）
    #[serde(default)]
    pub synthesis_window_rect: Option<PixelRect>,
    /// 本帧实际生效的制作窗口子 ROI（自动适配收藏品 vs 普通 HQ 配方的 `进展`/`品质` 纵向布局，供 Overlay 精确同步）
    #[serde(default)]
    pub effective_rois: SynthesisWindowRois,
    /// 制作窗口下半区 Buff 列表面板是否肉眼可见为空（`Some(true)` 表示确认无任何活跃制作 Buff，防追踪器幻觉）
    #[serde(default)]
    pub buff_panel_empty: Option<bool>,
    /// 工次（`step_count`）OCR 产出的 Top 备选步数（1..=999，不含主值），供上游会话追踪器做步数连续性消歧
    #[serde(default)]
    pub step_alternatives: Vec<u16>,
}

/// `Synthesis` 窗口核心数值字段（进展 / 品质 / 工次 / 耐久）的最低 OCR 余弦置信度门槛
const MIN_CORE_FIELD_OCR_CONFIDENCE: f32 = 0.62;
/// `Synthesis` 窗口核心数值字段的最低前景能量解释率（`coverage`）门槛，用于拦截 3D 场景噪声误拼数字
const MIN_CORE_FIELD_OCR_COVERAGE: f32 = 0.42;

/// 制作窗口暂时失锁（如玩家在游戏内拖动面板）时，保留上次 `live_offset` 的宽容帧数
const LIVE_OFFSET_MISS_LIMIT: u8 = 8;

/// 空闲态整屏自动重定位的默认最小冷却间隔（1.5s），避免非制作待机期每帧构建 3 张整屏积分图与最多 52 次 OCR 探测
pub const DEFAULT_RELOCATE_COOLDOWN: Duration = Duration::from_millis(1500);

/// 极轻量 16×16 网格粗亮度签名（< 1μs），用于在空闲态快速判断连续帧是否画面静止从而跳过整屏扫描
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CoarseFrameSignature {
    width: u32,
    height: u32,
    grid: [u8; 256],
}

impl CoarseFrameSignature {
    pub(crate) fn from_rgba(frame: &RgbaImage) -> Self {
        let (fw, fh) = frame.dimensions();
        let mut grid = [0u8; 256];
        if fw == 0 || fh == 0 {
            return Self {
                width: fw,
                height: fh,
                grid,
            };
        }
        let raw = frame.as_raw();
        let fw_usize = fw as usize;
        let fh_usize = fh as usize;
        let row_bytes = fw_usize * 4;
        for gy in 0..16usize {
            let y = (((gy * 2 + 1) * fh_usize) / 32).min(fh_usize - 1);
            let row_off = y * row_bytes;
            for gx in 0..16usize {
                let x = (((gx * 2 + 1) * fw_usize) / 32).min(fw_usize - 1);
                let off = row_off + x * 4;
                let r = u16::from(raw[off]);
                let g = u16::from(raw[off + 1]);
                let b = u16::from(raw[off + 2]);
                grid[gy * 16 + gx] = ((r * 77 + g * 150 + b * 29) >> 8) as u8;
            }
        }
        Self {
            width: fw,
            height: fh,
            grid,
        }
    }

    #[inline]
    pub(crate) fn dimensions_differ(&self, other: &Self) -> bool {
        self.width != other.width || self.height != other.height
    }

    /// 连续帧画面静止判定：尺寸一致且 256 个网格采样点中亮度变化 ≥ 10 的格点数 ≤ 3（< 1.2% 画面面积）。
    #[inline]
    pub(crate) fn is_visually_static_from(&self, prev: &Self) -> bool {
        if self.dimensions_differ(prev) {
            return false;
        }
        let mut changed = 0usize;
        for (&a, &b) in self.grid.iter().zip(prev.grid.iter()) {
            if a.abs_diff(b) >= 10 {
                changed += 1;
                if changed > 3 {
                    return false;
                }
            }
        }
        true
    }
}

#[derive(Debug, Default, Clone, Copy)]
struct LiveOffsetState {
    offset: Option<(f32, f32)>,
    miss_streak: u8,
    last_window_open: bool,
    last_relocate_miss_at: Option<Instant>,
    last_relocate_miss_sig: Option<CoarseFrameSignature>,
    relocate_scans: u64,
}

/// FF14 制作窗口 + `_ParameterWidget` 无头实时状态读取器
#[derive(Debug)]
pub struct SynthesisFrameReader {
    pub synthesis_rois: SynthesisWindowRois,
    pub parameter_rois: ParameterWidgetRois,
    /// 可选已知最大 CP（用于填充 `ValuePair::max`，未指定时用 CP 进度条比例估算或设为 current）
    pub known_max_cp: Option<u32>,
    /// 可选当前活动配方的有效 `ConditionsFlag`（用于候选状态掩码过滤；`None` 时开放全部 11 种状态）
    pub conditions_flag: Option<u16>,
    /// 先验框读不到制作窗时，是否启用整帧轻量化自动重定位（默认开启）
    pub auto_relocate: bool,
    /// 空闲态整屏重定位最小冷却间隔（默认 1.5s；首帧 / 重置后 / `window_open: true -> false` 跃迁均立即放行）
    relocate_cooldown: Duration,
    /// 最近一次锁定成功的实时窗口偏移 `(live_dx, live_dy)`、宽容失锁计数与空闲重定位节流态
    live_offset: Mutex<LiveOffsetState>,
}

impl Default for SynthesisFrameReader {
    fn default() -> Self {
        Self {
            synthesis_rois: SynthesisWindowRois::default(),
            parameter_rois: ParameterWidgetRois::default(),
            known_max_cp: None,
            conditions_flag: None,
            auto_relocate: true,
            relocate_cooldown: DEFAULT_RELOCATE_COOLDOWN,
            live_offset: Mutex::new(LiveOffsetState::default()),
        }
    }
}

impl Clone for SynthesisFrameReader {
    fn clone(&self) -> Self {
        let cached = self.live_offset.lock().ok().map(|g| *g).unwrap_or_default();
        Self {
            synthesis_rois: self.synthesis_rois,
            parameter_rois: self.parameter_rois,
            known_max_cp: self.known_max_cp,
            conditions_flag: self.conditions_flag,
            auto_relocate: self.auto_relocate,
            relocate_cooldown: self.relocate_cooldown,
            live_offset: Mutex::new(cached),
        }
    }
}

impl SynthesisFrameReader {
    pub fn with_max_cp(mut self, max_cp: u32) -> Self {
        self.known_max_cp = Some(max_cp);
        self
    }

    pub fn with_conditions_flag(mut self, flag: Option<u16>) -> Self {
        self.conditions_flag = flag;
        self
    }

    pub fn with_auto_relocate(mut self, enabled: bool) -> Self {
        self.auto_relocate = enabled;
        self
    }

    /// 自定义空闲态整屏重定位冷却间隔（设为 `Duration::ZERO` 可关闭节流）
    pub fn with_relocate_cooldown(mut self, cooldown: Duration) -> Self {
        self.relocate_cooldown = cooldown;
        self
    }

    pub fn relocate_cooldown(&self) -> Duration {
        self.relocate_cooldown
    }

    /// 累计实际执行全屏 `relocate_synthesis_window()` 的次数（供性能诊断与回归单测观测）
    pub fn relocate_scan_count(&self) -> u64 {
        self.live_offset
            .lock()
            .ok()
            .map(|g| g.relocate_scans)
            .unwrap_or(0)
    }

    /// 读取当前锁定的实时自动重定位偏移（相对 `ADDON.DAT` 先验框）
    pub fn live_offset(&self) -> Option<(f32, f32)> {
        self.live_offset.lock().ok().and_then(|g| g.offset)
    }

    /// 清空已锁定的自动重定位偏移与空闲节流状态（例如切换角色、分辨率变化或手动重置时）
    pub fn reset_live_offset(&self) {
        if let Ok(mut g) = self.live_offset.lock() {
            let scans = g.relocate_scans;
            *g = LiveOffsetState {
                relocate_scans: scans,
                ..LiveOffsetState::default()
            };
        }
    }

    /// 仅清空空闲态整屏重定位冷却与静态帧签名，使下一帧未命中先验框时立即执行全屏重定位
    pub fn reset_relocate_throttle(&self) {
        if let Ok(mut g) = self.live_offset.lock() {
            g.last_window_open = false;
            g.last_relocate_miss_at = None;
            g.last_relocate_miss_sig = None;
        }
    }

    fn set_live_offset_open(&self, offset: Option<(f32, f32)>) {
        if let Ok(mut g) = self.live_offset.lock() {
            g.offset = offset;
            g.miss_streak = 0;
            g.last_window_open = true;
            g.last_relocate_miss_at = None;
            g.last_relocate_miss_sig = None;
        }
    }

    fn record_window_open(&self) {
        if let Ok(mut g) = self.live_offset.lock() {
            g.miss_streak = 0;
            g.last_window_open = true;
            g.last_relocate_miss_at = None;
            g.last_relocate_miss_sig = None;
        }
    }

    fn should_attempt_relocate(&self, now: Instant, sig: CoarseFrameSignature) -> bool {
        if self.relocate_cooldown.is_zero() {
            return true;
        }
        let Ok(g) = self.live_offset.lock() else {
            return true;
        };
        if g.last_window_open {
            return true;
        }
        let Some(last_miss_at) = g.last_relocate_miss_at else {
            return true;
        };
        if g.last_relocate_miss_sig
            .is_some_and(|prev| sig.dimensions_differ(&prev))
        {
            return true;
        }
        if now.saturating_duration_since(last_miss_at) < self.relocate_cooldown {
            return false;
        }
        if g.last_relocate_miss_sig
            .is_some_and(|prev| sig.is_visually_static_from(&prev))
        {
            return false;
        }
        true
    }

    fn record_relocate_scan_started(&self) {
        if let Ok(mut g) = self.live_offset.lock() {
            g.relocate_scans = g.relocate_scans.saturating_add(1);
        }
    }

    fn record_relocate_miss(&self, now: Instant, sig: CoarseFrameSignature) {
        if let Ok(mut g) = self.live_offset.lock() {
            g.last_window_open = false;
            g.last_relocate_miss_at = Some(now);
            g.last_relocate_miss_sig = Some(sig);
        }
    }

    fn record_live_offset_miss(&self) {
        if let Ok(mut g) = self.live_offset.lock() {
            g.last_window_open = false;
            if g.offset.is_some() {
                g.miss_streak = g.miss_streak.saturating_add(1);
                if g.miss_streak >= LIVE_OFFSET_MISS_LIMIT {
                    g.offset = None;
                    g.miss_streak = 0;
                }
            }
        }
    }

    /// 输入抓帧图像 + `FfxivProfileSnapshot` + `GeometryCalibration`，直接读出当前制作状态。
    pub fn read_frame(
        &self,
        frame: &RgbaImage,
        snapshot: &FfxivProfileSnapshot,
        calibration: GeometryCalibration,
        text_hint: Option<&ConditionTextHint>,
    ) -> FrameReadOutput {
        self.read_frame_with_scale(frame, snapshot, calibration, 1.0, text_hint)
    }

    /// 输入抓帧图像 + `FfxivProfileSnapshot` + `GeometryCalibration` + `buffer_to_game_scale`，直接读出当前制作状态。
    pub fn read_frame_with_scale(
        &self,
        frame: &RgbaImage,
        snapshot: &FfxivProfileSnapshot,
        calibration: GeometryCalibration,
        buffer_to_game_scale: f32,
        text_hint: Option<&ConditionTextHint>,
    ) -> FrameReadOutput {
        let frame_size = frame.dimensions();
        let projector =
            AddonGeometryProjector::new(&snapshot.addon, &snapshot.cfg, frame_size, calibration)
                .with_buffer_to_game_scale(buffer_to_game_scale);

        let syn_cal = snapshot.addon.get_by_name("Synthesis").map(|entry| {
            WindowCalibration::from_prior(AnchorPrior {
                projected_window: projector.project_entry(entry),
                base_width: f32::from(entry.width).max(1.0),
                base_height: f32::from(entry.height).max(1.0),
            })
        });

        let param_cal = snapshot.addon.get_by_name("_ParameterWidget").map(|entry| {
            WindowCalibration::from_prior(AnchorPrior {
                projected_window: projector.project_entry(entry),
                base_width: f32::from(entry.width).max(1.0),
                base_height: f32::from(entry.height).max(1.0),
            })
        });

        match syn_cal {
            Some(sc) => self.read_frame_calibrated(frame, &sc, param_cal.as_ref(), text_hint),
            None => FrameReadOutput {
                observation: SynthesisObservation::default(),
                orb_classification: None,
                condition_classification: None,
                elapsed_ms: 0.0,
                relocation_offset: (0.0, 0.0),
                synthesis_window_rect: None,
                effective_rois: self.synthesis_rois,
                buff_panel_empty: None,
                step_alternatives: Vec::new(),
            },
        }
    }

    /// 使用显式 `WindowCalibration` 从一帧画面读取全部制作状态（支持热路径锁定 + 自动重定位）
    pub fn read_frame_calibrated(
        &self,
        frame: &RgbaImage,
        syn_cal: &WindowCalibration,
        param_cal: Option<&WindowCalibration>,
        text_hint: Option<&ConditionTextHint>,
    ) -> FrameReadOutput {
        let start = Instant::now();
        let (fw, fh) = frame.dimensions();

        // 读取 CP（即便制作窗口未开也能从 _ParameterWidget 读到当前 CP）
        let cp_read = param_cal.and_then(|pc| {
            let cp_rect = pc.to_clamped_pixel_rect(self.parameter_rois.cp_value, fw, fh);
            let cp_crop = crop_rect(frame, cp_rect)?;
            let mut read = read_uint_with_family(
                &cp_crop,
                DigitReadMode::HudOverlay,
                DigitFontFamily::Geometric,
            )?;
            let bar_rect = pc.to_clamped_pixel_rect(self.parameter_rois.cp_bar, fw, fh);
            let bar_fill = measure_cp_bar_fill_ratio(frame, bar_rect);
            if let Some(known) = self.known_max_cp {
                read = reconcile_cp_with_bar(read, known, bar_fill)?;
            }
            if read.value > 2000 {
                return None;
            }
            let cur = read.value;
            let max_cp = self
                .known_max_cp
                .unwrap_or_else(|| estimate_max_cp_from_bar_ratio(bar_fill, cur).unwrap_or(cur));
            Some((ValuePair::new(cur, max_cp.max(cur)), read.confidence))
        });

        let scale_ratio = (syn_cal.eff_scale / 1.5).max(0.5);
        // 至少保持 ±40px 纵向局部精对准窗口：兼容 macOS 窗口模式未裁切 28~36px 标题栏时的残余纵向偏移
        let local_search_y = (40.0 * scale_ratio).max(40.0);
        let drag_search_y = (96.0 * scale_ratio).max(76.0);

        // 1. 热路径：若已锁定实时偏移 `(live_dx, live_dy)`，先用 `工次` 下方水平分割线做 1px 精对准再读取
        let cached_offset = self.live_offset();
        if let Some((dx, dy)) = cached_offset {
            let shifted_cal = shift_calibration(syn_cal, dx, dy);
            let divider_aligned = refine_origin_via_divider(frame, &shifted_cal, local_search_y)
                .or_else(|| refine_origin_via_divider(frame, &shifted_cal, drag_search_y));
            let divider_found = divider_aligned.is_some();
            let aligned_cal = divider_aligned.unwrap_or(shifted_cal);
            if let Some(fields) = self.read_core_fields_at(frame, &aligned_cal, divider_found) {
                let live_dx = aligned_cal.origin_x - syn_cal.origin_x;
                let live_dy = aligned_cal.origin_y - syn_cal.origin_y;
                let offset = if live_dx.abs() < 0.5 && live_dy.abs() < 0.5 {
                    self.set_live_offset_open(None);
                    (0.0, 0.0)
                } else {
                    self.set_live_offset_open(Some((live_dx, live_dy)));
                    (live_dx, live_dy)
                };
                return self.finalize_open_output(
                    frame,
                    &aligned_cal,
                    fields,
                    cp_read,
                    text_hint,
                    offset,
                    start,
                );
            }
        }

        // 2. 尝试原始 `ADDON.DAT` 先验位置（先以水平分割线 1px 精对准收束 ±36px 内的锚点/拖动/练习窗偏差）
        let prior_aligned = refine_origin_via_divider(frame, syn_cal, local_search_y);
        if let Some(aligned_cal) = prior_aligned {
            if let Some(fields) = self.read_core_fields_at(frame, &aligned_cal, true) {
                let live_dx = aligned_cal.origin_x - syn_cal.origin_x;
                let live_dy = aligned_cal.origin_y - syn_cal.origin_y;
                let offset = if live_dx.abs() < 0.5 && live_dy.abs() < 0.5 {
                    if cached_offset.is_some() {
                        self.set_live_offset_open(None);
                    } else {
                        self.record_window_open();
                    }
                    (0.0, 0.0)
                } else {
                    self.set_live_offset_open(Some((live_dx, live_dy)));
                    (live_dx, live_dy)
                };
                return self.finalize_open_output(
                    frame,
                    &aligned_cal,
                    fields,
                    cp_read,
                    text_hint,
                    offset,
                    start,
                );
            }
        } else if let Some(fields) = self.read_core_fields_at(frame, syn_cal, false) {
            if cached_offset.is_some() {
                self.set_live_offset_open(None);
            } else {
                self.record_window_open();
            }
            return self.finalize_open_output(
                frame,
                syn_cal,
                fields,
                cp_read,
                text_hint,
                (0.0, 0.0),
                start,
            );
        }

        // 3. 热路径与先验框均未命中 -> 带 1.5s 空闲冷却 + 静态帧粗亮度签名跳过的整帧轻量化自动重定位
        //    （首次调用、显式重置后及 `window_open: true -> false` 跃迁瞬间始终零节流立即执行）
        if self.auto_relocate {
            let cur_sig = CoarseFrameSignature::from_rgba(frame);
            let now = Instant::now();
            if self.should_attempt_relocate(now, cur_sig) {
                self.record_relocate_scan_started();
                if let Some((found_cal, fields)) = self.relocate_synthesis_window(frame, syn_cal) {
                    let live_dx = found_cal.origin_x - syn_cal.origin_x;
                    let live_dy = found_cal.origin_y - syn_cal.origin_y;
                    let offset = if live_dx.abs() < 0.5 && live_dy.abs() < 0.5 {
                        self.set_live_offset_open(None);
                        (0.0, 0.0)
                    } else {
                        self.set_live_offset_open(Some((live_dx, live_dy)));
                        (live_dx, live_dy)
                    };
                    return self.finalize_open_output(
                        frame, &found_cal, fields, cp_read, text_hint, offset, start,
                    );
                }
                self.record_relocate_miss(now, cur_sig);
            }
        }

        // 确认制作窗口当前未开启（拖动/遮挡期间短暂保留上次偏移，避免单帧失锁导致丢失追踪）
        self.record_live_offset_miss();
        FrameReadOutput {
            observation: SynthesisObservation {
                window_open: false,
                cp: cp_read.map(|(v, _)| v),
                ..SynthesisObservation::default()
            },
            orb_classification: None,
            condition_classification: None,
            elapsed_ms: start.elapsed().as_secs_f32() * 1000.0,
            relocation_offset: (0.0, 0.0),
            synthesis_window_rect: None,
            effective_rois: self.synthesis_rois,
            buff_panel_empty: None,
            step_alternatives: Vec::new(),
        }
    }

    fn read_core_fields_at(
        &self,
        frame: &RgbaImage,
        syn_cal: &WindowCalibration,
        divider_found: bool,
    ) -> Option<CoreSynthesisFields> {
        let (fw, fh) = frame.dimensions();
        let effective_rois = resolve_effective_rois(frame, syn_cal, self.synthesis_rois);
        let panel_likely_open = detect_synthesis_panel_signature(frame, syn_cal, &effective_rois);

        let dur_blocks_rect =
            syn_cal.to_clamped_pixel_rect(effective_rois.durability_blocks, fw, fh);
        let dur_read = crop_and_read_fraction_with_coverage(
            frame,
            syn_cal.to_clamped_pixel_rect(effective_rois.durability, fw, fh),
            DigitReadMode::DarkPanel,
            DigitFontFamily::Geometric,
        )
        .filter(|(res, cov)| {
            res.confidence >= MIN_CORE_FIELD_OCR_CONFIDENCE && *cov >= MIN_CORE_FIELD_OCR_COVERAGE
        })
        .and_then(|(res, _)| {
            let block_dur = count_lit_durability_blocks(frame, dur_blocks_rect);
            reconcile_durability_with_blocks(res, block_dur)
        })
        .filter(|(p, _)| p.max > 0 && p.max <= 120 && p.current <= p.max);

        let prog_read = crop_and_read_fraction_with_coverage(
            frame,
            syn_cal.to_clamped_pixel_rect(effective_rois.progress, fw, fh),
            DigitReadMode::DarkPanel,
            DigitFontFamily::Condensed,
        )
        .filter(|(r, cov)| {
            r.confidence >= MIN_CORE_FIELD_OCR_CONFIDENCE
                && *cov >= MIN_CORE_FIELD_OCR_COVERAGE
                && r.pair.max > 0
                && r.pair.max <= 200_000
                && r.pair.current <= r.pair.max
        })
        .map(|(r, _)| (r.pair, r.confidence));

        // 快速剪枝：
        // - 未命中水平分割线时，严格要求同时读出耐久与进展（与整帧重定位保持一致）；
        // - 即使命中水平分割线与暗灰面板，绝不允许 `dur_read == None && prog_read == None` 放行。
        let has_dur_and_prog = dur_read.is_some() && prog_read.is_some();
        if !has_dur_and_prog
            && !(divider_found && panel_likely_open && (dur_read.is_some() || prog_read.is_some()))
        {
            return None;
        }

        let raw_step = crop_and_read_uint_with_coverage(
            frame,
            syn_cal.to_clamped_pixel_rect(effective_rois.step_count, fw, fh),
            DigitReadMode::DarkPanel,
            DigitFontFamily::Geometric,
        )
        .filter(|(r, cov)| {
            r.confidence >= MIN_CORE_FIELD_OCR_CONFIDENCE && *cov >= MIN_CORE_FIELD_OCR_COVERAGE
        })
        .map(|(r, _)| r);
        let step_read = raw_step.as_ref().and_then(|r| {
            (1..=999)
                .contains(&r.value)
                .then_some((r.value as u16, r.confidence))
        });
        let step_alternatives: Vec<u16> = raw_step
            .as_ref()
            .map(|r| {
                let primary_val = step_read.map(|(v, _)| v);
                let mut alts = Vec::new();
                for &v in &r.alternatives {
                    if (1..=999).contains(&v) {
                        let v16 = v as u16;
                        if primary_val != Some(v16) && !alts.contains(&v16) {
                            alts.push(v16);
                        }
                    }
                }
                alts
            })
            .unwrap_or_default();

        let qual_read = crop_and_read_fraction_with_coverage(
            frame,
            syn_cal.to_clamped_pixel_rect(effective_rois.quality, fw, fh),
            DigitReadMode::DarkPanel,
            DigitFontFamily::Condensed,
        )
        .filter(|(r, cov)| {
            let p = r.pair;
            let valid_range = (p.max == 0 && p.current == 0)
                || (p.max >= 50 && p.max <= 200_000 && p.current <= p.max);
            r.confidence >= MIN_CORE_FIELD_OCR_CONFIDENCE
                && *cov >= MIN_CORE_FIELD_OCR_COVERAGE
                && valid_range
        })
        .map(|(r, _)| (r.pair, r.confidence));

        let core_fields_ok = usize::from(dur_read.is_some())
            + usize::from(prog_read.is_some())
            + usize::from(qual_read.is_some())
            + usize::from(step_read.is_some());

        let window_open = if has_dur_and_prog {
            true
        } else if divider_found && panel_likely_open {
            // 耐久受 8 格物理耐久方块交叉验证，缺进展时 `耐久 + 任意1字段` (>=2) 即可靠；
            // 缺耐久时要求 `进展 + 品质 + 工次` 齐备 (>=3)，严禁无耐久且无进展放行。
            (dur_read.is_some() && core_fields_ok >= 2)
                || (prog_read.is_some() && core_fields_ok >= 3)
        } else {
            false
        };
        if !window_open {
            return None;
        }

        Some(CoreSynthesisFields {
            step_read,
            step_alternatives,
            dur_read,
            prog_read,
            qual_read,
            effective_rois,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn finalize_open_output(
        &self,
        frame: &RgbaImage,
        syn_cal: &WindowCalibration,
        fields: CoreSynthesisFields,
        cp_read: Option<(ValuePair, f32)>,
        text_hint: Option<&ConditionTextHint>,
        relocation_offset: (f32, f32),
        start: Instant,
    ) -> FrameReadOutput {
        let (fw, fh) = frame.dimensions();

        // 状态球 HSV + 状态文字（字数/宽长比 + 封闭词表模板）联合分类
        let orb_rect = syn_cal.to_clamped_pixel_rect(self.synthesis_rois.condition_orb, fw, fh);
        let text_rect = syn_cal.to_clamped_pixel_rect(self.synthesis_rois.condition_text, fw, fh);
        let text_crop = crop_rect(frame, text_rect);
        let cond_cls = crop_rect(frame, orb_rect).map(|orb_crop| {
            classify_condition_joint_with_flag(
                &orb_crop,
                text_crop.as_ref(),
                text_hint,
                self.conditions_flag,
            )
        });
        let orb_cls = cond_cls.as_ref().map(|c| c.orb);
        let (condition, cond_conf): (Option<CraftCondition>, f32) = match &cond_cls {
            Some(cls) => (Some(cls.condition), cls.confidence),
            None => (None, 0.0),
        };

        // 直读制作窗口下半区多槽 Buff 面板（空面板返回 Some(empty)，无法读取返回 None）
        let observed_buffs = SynthesisBuffReader.read_calibrated(frame, syn_cal);
        let buff_panel_empty = observed_buffs
            .as_ref()
            .filter(|b| b.is_high_confidence())
            .map(|b| b.is_empty())
            .or_else(|| detect_buff_panel_empty(frame, syn_cal));

        let mut conf_sum = 0.0f32;
        let mut conf_cnt = 0.0f32;
        for c in [
            fields.step_read.map(|(_, c)| c),
            fields.dur_read.map(|(_, c)| c),
            fields.prog_read.map(|(_, c)| c),
            fields.qual_read.map(|(_, c)| c),
            cp_read.map(|(_, c)| c),
            condition.map(|_| cond_conf),
        ]
        .into_iter()
        .flatten()
        {
            conf_sum += c;
            conf_cnt += 1.0;
        }
        let confidence = if conf_cnt > 0.0 {
            (conf_sum / conf_cnt).clamp(0.0, 1.0)
        } else {
            0.0
        };

        let observation = SynthesisObservation {
            window_open: true,
            step: fields.step_read.map(|(s, _)| s),
            durability: fields.dur_read.map(|(d, _)| d),
            progress: fields.prog_read.map(|(p, _)| p),
            quality: fields.qual_read.map(|(q, _)| q),
            cp: cp_read.map(|(c, _)| c),
            condition,
            crafter_level: None,
            observed_buffs,
            confidence,
        };

        FrameReadOutput {
            observation,
            orb_classification: orb_cls,
            condition_classification: cond_cls,
            elapsed_ms: start.elapsed().as_secs_f32() * 1000.0,
            relocation_offset,
            synthesis_window_rect: Some(syn_cal.window_rect().clamp_to_frame(fw, fh)),
            effective_rois: fields.effective_rois,
            buff_panel_empty,
            step_alternatives: fields.step_alternatives,
        }
    }

    /// 轻量化整帧制作窗口自动重定位（< 15ms）：
    /// 1. 4× 降采样构建深灰面板 / 极暗 Buff 区 / 金色双箭头三张积分图（~1ms）；
    /// 2. 在已知 `eff_scale` 窗口尺寸 `(W, H)` 下以 8px 步长滑窗初筛候选点并做 NMS（~0.5ms）；
    /// 3. 对每个候选在全分辨率下用底部居中金色双箭头质心精准对齐 `(origin_x, origin_y)`，
    ///    并用 `digit_ocr` 严格交叉验证耐久 + 进展读数（拒绝任何非制作窗误匹配）。
    fn relocate_synthesis_window(
        &self,
        frame: &RgbaImage,
        prior: &WindowCalibration,
    ) -> Option<(WindowCalibration, CoreSynthesisFields)> {
        let (fw, fh) = frame.dimensions();
        let win_w = prior.base_width * prior.eff_scale;
        let win_h = prior.base_height * prior.eff_scale;
        if win_w < 96.0 || win_h < 72.0 || win_w > fw as f32 * 1.02 || win_h > fh as f32 * 1.02 {
            return None;
        }

        const DS: usize = 6;
        let dw = (fw as usize) / DS;
        let dh = (fh as usize) / DS;
        let win_dw = (win_w / DS as f32).round() as usize;
        let win_dh = (win_h / DS as f32).round() as usize;
        if dw <= win_dw || dh <= win_dh || win_dw < 16 || win_dh < 12 {
            return None;
        }

        // 1. 构建 4× 降采样三通道积分图（O(dw * dh)）
        let stride = dw + 1;
        let mut sat_dark = vec![0u32; (dw + 1) * (dh + 1)];
        let mut sat_vdark = vec![0u32; (dw + 1) * (dh + 1)];
        let mut sat_gold = vec![0u32; (dw + 1) * (dh + 1)];
        let raw = frame.as_raw();
        let row_bytes = (fw as usize) * 4;

        for y in 0..dh {
            let fy = y * DS;
            let row_off = fy * row_bytes;
            let mut acc_d = 0u32;
            let mut acc_vd = 0u32;
            let mut acc_g = 0u32;
            let cur_row = (y + 1) * stride;
            let prev_row = y * stride;
            for x in 0..dw {
                let p_off = row_off + (x * DS) * 4;
                let r = raw[p_off];
                let g = raw[p_off + 1];
                let b = raw[p_off + 2];
                let max_c = r.max(g).max(b);
                let min_c = r.min(g).min(b);
                let chroma = max_c - min_c;

                if chroma <= 28 && (16..=95).contains(&max_c) {
                    acc_d += 1;
                    if chroma <= 24 && max_c <= 64 {
                        acc_vd += 1;
                    }
                }
                if is_gold_chevron_pixel(r, g, b) {
                    acc_g += 1;
                }

                let idx = cur_row + x + 1;
                let up = prev_row + x + 1;
                sat_dark[idx] = sat_dark[up] + acc_d;
                sat_vdark[idx] = sat_vdark[up] + acc_vd;
                sat_gold[idx] = sat_gold[up] + acc_g;
            }
        }

        // 预计算相对子框（4× 坐标）
        let rect_ds =
            |nx0: f32, nx1: f32, ny0: f32, ny1: f32| -> (usize, usize, usize, usize, f32) {
                let x0 = (nx0 * win_dw as f32).round() as usize;
                let x1 = ((nx1 * win_dw as f32).round() as usize)
                    .max(x0 + 1)
                    .min(win_dw);
                let y0 = (ny0 * win_dh as f32).round() as usize;
                let y1 = ((ny1 * win_dh as f32).round() as usize)
                    .max(y0 + 1)
                    .min(win_dh);
                let area = ((x1 - x0) * (y1 - y0)).max(1) as f32;
                (x0, x1, y0, y1, area)
            };

        let r_upper = rect_ds(0.04, 0.96, 0.04, 0.48);
        let r_lower = rect_ds(0.06, 0.94, 0.56, 0.80);
        let r_abort = rect_ds(0.72, 0.98, 0.86, 0.98);
        let r_chev = rect_ds(0.42, 0.58, 0.84, 0.98);
        let r_flank_l = rect_ds(0.30, 0.40, 0.84, 0.98);
        let r_flank_r = rect_ds(0.60, 0.70, 0.84, 0.98);

        let box_ratio =
            |sat: &[u32], ox: usize, oy: usize, r: (usize, usize, usize, usize, f32)| -> f32 {
                let x0 = ox + r.0;
                let x1 = ox + r.1;
                let y0 = oy + r.2;
                let y1 = oy + r.3;
                let sum = sat[y1 * stride + x1] + sat[y0 * stride + x0]
                    - sat[y0 * stride + x1]
                    - sat[y1 * stride + x0];
                sum as f32 / r.4
            };

        // 2. 以 2×DS 步长整帧初筛（允许 100% 缩放下更细的金色双箭头通过初筛）
        let max_ox = dw - win_dw;
        let max_oy = dh - win_dh;
        let mut peaks: Vec<(f32, f32, f32)> = Vec::new();
        let min_chev_ratio = if prior.eff_scale <= 1.15 {
            0.015
        } else {
            0.025
        };

        for oy in (0..=max_oy).step_by(2) {
            for ox in (0..=max_ox).step_by(2) {
                let chev = box_ratio(&sat_gold, ox, oy, r_chev);
                if chev < min_chev_ratio {
                    continue;
                }
                let lower = box_ratio(&sat_vdark, ox, oy, r_lower);
                if lower < 0.42 {
                    continue;
                }
                let upper = box_ratio(&sat_dark, ox, oy, r_upper);
                if upper < 0.38 {
                    continue;
                }
                let abort = box_ratio(&sat_dark, ox, oy, r_abort);
                if abort < 0.35 {
                    continue;
                }
                let flank = 0.5
                    * (box_ratio(&sat_gold, ox, oy, r_flank_l)
                        + box_ratio(&sat_gold, ox, oy, r_flank_r));
                if flank > chev * 0.75 {
                    continue;
                }

                let score = upper + 1.6 * lower + abort + 3.2 * chev.min(0.35) - 2.2 * flank;
                peaks.push((score, (ox * DS) as f32, (oy * DS) as f32));
            }
        }

        if !peaks.is_empty() {
            peaks.sort_by(|a, b| b.0.total_cmp(&a.0));
        }
        let nms_dist_sq = (win_w * 0.22).max(40.0).powi(2);
        let mut selected: Vec<(f32, f32)> = Vec::with_capacity(6);
        for &(_, cx, cy) in &peaks {
            let too_close = selected
                .iter()
                .any(|&(sx, sy)| (cx - sx).powi(2) + (cy - sy).powi(2) < nms_dist_sq);
            if !too_close {
                selected.push((cx, cy));
                if selected.len() >= 6 {
                    break;
                }
            }
        }

        // 3. 逐候选做全分辨率金色双箭头粗对准 + 水平分割线 1px 精对准 + `digit_ocr` 耐久/进展严格交叉验证
        const PROBE_OFFSETS: &[(f32, f32)] = &[
            (0.0, 0.0),
            (0.0, -6.0),
            (0.0, 6.0),
            (-6.0, 0.0),
            (6.0, 0.0),
            (0.0, -12.0),
            (0.0, 12.0),
        ];
        let relocate_divider_search_y = (48.0 * (prior.eff_scale / 1.5).max(0.5)).max(28.0);

        for (cx, cy) in selected {
            let (base_x, base_y) =
                refine_origin_via_chevron(frame, cx, cy, win_w, win_h).unwrap_or((cx, cy));
            let base_cal = WindowCalibration {
                origin_x: base_x.clamp(0.0, (fw as f32 - win_w).max(0.0)),
                origin_y: base_y.clamp(0.0, (fh as f32 - win_h).max(0.0)),
                eff_scale: prior.eff_scale,
                base_width: prior.base_width,
                base_height: prior.base_height,
            };

            // 优先通过横贯全窗的水平分割线将原点直接收束到 ≤ 1px，避免降采样或双箭头偏差导致子 ROI 切字
            if let Some(aligned_cal) =
                refine_origin_via_divider(frame, &base_cal, relocate_divider_search_y)
                && let Some(fields) = self.read_core_fields_at(frame, &aligned_cal, true)
                && detect_synthesis_panel_signature(frame, &aligned_cal, &fields.effective_rois)
                && fields.dur_read.is_some()
                && fields.prog_read.is_some()
            {
                return Some((aligned_cal, fields));
            }

            for &(dx, dy) in PROBE_OFFSETS {
                let ox = (base_x + dx).clamp(0.0, (fw as f32 - win_w).max(0.0));
                let oy = (base_y + dy).clamp(0.0, (fh as f32 - win_h).max(0.0));
                let cand_cal = WindowCalibration {
                    origin_x: ox,
                    origin_y: oy,
                    eff_scale: prior.eff_scale,
                    base_width: prior.base_width,
                    base_height: prior.base_height,
                };
                if let Some(fields) = self.read_core_fields_at(frame, &cand_cal, false) {
                    // 自动重定位必须同时通过面板签名 + 耐久 + 进展 OCR 交叉验证，杜绝任何非制作窗误锁定
                    if detect_synthesis_panel_signature(frame, &cand_cal, &fields.effective_rois)
                        && fields.dur_read.is_some()
                        && fields.prog_read.is_some()
                    {
                        return Some((cand_cal, fields));
                    }
                }
            }
        }

        // 4. 兜底路径：当底部双箭头被鼠标/弹窗遮挡或在 100% 缩放下降采样漏检时，
        //    直接基于暗灰面板双区域（上半区 + 下半极暗 Buff 区）初筛 + 水平分割线 1px 精对准重定位。
        let mut dark_peaks: Vec<(f32, f32, f32)> = Vec::new();
        for oy in (0..=max_oy).step_by(3) {
            for ox in (0..=max_ox).step_by(3) {
                let lower = box_ratio(&sat_vdark, ox, oy, r_lower);
                if lower < 0.58 {
                    continue;
                }
                let upper = box_ratio(&sat_dark, ox, oy, r_upper);
                if upper < 0.52 {
                    continue;
                }
                let abort = box_ratio(&sat_dark, ox, oy, r_abort);
                if abort < 0.42 {
                    continue;
                }
                let score = upper + 1.5 * lower + abort;
                dark_peaks.push((score, (ox * DS) as f32, (oy * DS) as f32));
            }
        }
        dark_peaks.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut dark_selected: Vec<(f32, f32)> = Vec::with_capacity(4);
        for &(_, cx, cy) in &dark_peaks {
            let too_close = dark_selected
                .iter()
                .any(|&(sx, sy)| (cx - sx).powi(2) + (cy - sy).powi(2) < nms_dist_sq);
            if !too_close {
                dark_selected.push((cx, cy));
                if dark_selected.len() >= 4 {
                    break;
                }
            }
        }
        for (cx, cy) in dark_selected {
            let base_cal = WindowCalibration {
                origin_x: cx.clamp(0.0, (fw as f32 - win_w).max(0.0)),
                origin_y: cy.clamp(0.0, (fh as f32 - win_h).max(0.0)),
                eff_scale: prior.eff_scale,
                base_width: prior.base_width,
                base_height: prior.base_height,
            };
            if let Some(aligned_cal) =
                refine_origin_via_divider(frame, &base_cal, relocate_divider_search_y)
                && let Some(fields) = self.read_core_fields_at(frame, &aligned_cal, true)
                && fields.dur_read.is_some()
                && fields.prog_read.is_some()
            {
                return Some((aligned_cal, fields));
            }
        }

        None
    }
}

struct CoreSynthesisFields {
    step_read: Option<(u16, f32)>,
    step_alternatives: Vec<u16>,
    dur_read: Option<(ValuePair, f32)>,
    prog_read: Option<(ValuePair, f32)>,
    qual_read: Option<(ValuePair, f32)>,
    effective_rois: SynthesisWindowRois,
}

#[inline]
fn rgb_luma(r: u8, g: u8, b: u8) -> f32 {
    0.299 * f32::from(r) + 0.587 * f32::from(g) + 0.114 * f32::from(b)
}

#[inline]
fn rgb_chroma(r: u8, g: u8, b: u8) -> u8 {
    r.max(g).max(b) - r.min(g).min(b)
}

/// 基于 `Synthesis` 窗口内部 `工次` 正下方横贯全窗的浅灰浮雕水平分割线做 1px 级纵/横向精对准：
/// - 纵向：搜索暗槽（上）+ 中性浅灰亮脊（中）+ 暗灰面板（下）的浮雕剖面，将 `origin_y` 收束到 ≤ 1px；
/// - 横向：沿已锁定的分割线向左右追踪直至两端暗间隙，按标定线宽核验后将 `origin_x` 收束到 ≤ 1px。
///
/// 对所有九宫格锚点 `b1=0..8`、真实制作与制作模拟器、收藏品与普通配方、底部面板展开/折叠均保持 0px 漂移。
fn refine_origin_via_divider(
    frame: &RgbaImage,
    cal: &WindowCalibration,
    search_y_px: f32,
) -> Option<WindowCalibration> {
    let (fw, fh) = frame.dimensions();
    let win_w = cal.base_width * cal.eff_scale;
    let win_h = cal.base_height * cal.eff_scale;
    if win_w < 120.0 || win_h < 90.0 {
        return None;
    }

    let scale_ratio = (cal.eff_scale / 1.5).max(0.5);
    let groove_dy = (2.0 * scale_ratio).round().max(1.0) as i32;
    let below_dy = (3.0 * scale_ratio).round().max(2.0) as i32;

    let exp_div_y = cal.origin_y + DIVIDER_NORM_Y * win_h;
    let y_min = (exp_div_y - search_y_px).floor().max(groove_dy as f32) as i32;
    let y_max = (exp_div_y + search_y_px)
        .ceil()
        .min((fh as i32 - 1 - below_dy) as f32) as i32;
    if y_max <= y_min {
        return None;
    }

    // 采样窗口中段 [0.16..0.84]，即使水平先验存在 ±30px 偏移仍 100% 落在分割线有效段内
    let sx0 = (cal.origin_x + win_w * 0.16).round().max(0.0) as u32;
    let sx1 = (cal.origin_x + win_w * 0.84)
        .round()
        .min(fw.saturating_sub(1) as f32) as u32;
    if sx1 <= sx0 + 32 {
        return None;
    }
    let sample_step = ((sx1 - sx0) / 64).max(1);

    let mut best_y: Option<u32> = None;
    let mut best_score = 0.0f32;
    let mut best_ridge_luma = 0.0f32;
    let mut best_bg_luma = 0.0f32;

    let is_low_scale = cal.eff_scale <= 1.15;
    let min_l_mid = if is_low_scale { 68.0 } else { 80.0 };
    let max_l_up = if is_low_scale { 68.0 } else { 62.0 };
    let max_l_dn = if is_low_scale { 76.0 } else { 72.0 };
    let min_diff_up = if is_low_scale { 24.0 } else { 40.0 };
    let min_diff_dn = if is_low_scale { 16.0 } else { 26.0 };
    let min_coverage = if is_low_scale { 0.65 } else { 0.72 };

    for y in y_min..=y_max {
        let yu = y as u32;
        let y_up = (y - groove_dy) as u32;
        let y_dn = (y + below_dy) as u32;

        let mut total = 0u32;
        let mut passed = 0u32;
        let mut contrast_sum = 0.0f32;
        let mut ridge_sum = 0.0f32;
        let mut bg_sum = 0.0f32;

        let mut x = sx0;
        while x <= sx1 {
            let p_mid = frame.get_pixel(x, yu);
            let p_up = frame.get_pixel(x, y_up);
            let p_dn = frame.get_pixel(x, y_dn);

            let l_mid = rgb_luma(p_mid[0], p_mid[1], p_mid[2]);
            let l_up = rgb_luma(p_up[0], p_up[1], p_up[2]);
            let l_dn = rgb_luma(p_dn[0], p_dn[1], p_dn[2]);
            let c_mid = rgb_chroma(p_mid[0], p_mid[1], p_mid[2]);
            let c_dn = rgb_chroma(p_dn[0], p_dn[1], p_dn[2]);

            let diff_up = l_mid - l_up;
            let diff_dn = l_mid - l_dn;
            total += 1;
            if l_mid >= min_l_mid
                && c_mid <= 26
                && c_dn <= 28
                && l_up <= max_l_up
                && l_dn <= max_l_dn
                && diff_up >= min_diff_up
                && diff_dn >= min_diff_dn
            {
                passed += 1;
                contrast_sum += diff_up + diff_dn;
                ridge_sum += l_mid;
                bg_sum += l_dn;
            }
            x += sample_step;
        }

        if total == 0 {
            continue;
        }
        let coverage = passed as f32 / total as f32;
        if coverage < min_coverage {
            continue;
        }
        let score = (contrast_sum / passed as f32) * coverage;
        if score > best_score {
            best_score = score;
            best_y = Some(yu);
            best_ridge_luma = ridge_sum / passed as f32;
            best_bg_luma = bg_sum / passed as f32;
        }
    }

    let div_y = best_y?;
    let refined_origin_y = div_y as f32 - DIVIDER_NORM_Y * win_h;

    // 横向精对准：沿已锁定分割线从中心向左右扩展至两端暗间隙（放宽搜索半径，防止横向先验偏移 >90px 时截断分割线端点）
    let mid_x = (cal.origin_x + 0.50 * win_w)
        .round()
        .clamp(0.0, fw.saturating_sub(1) as f32) as i32;
    let max_half = (win_w * 0.95).ceil() as i32;
    let edge_thr = best_bg_luma + 0.45 * (best_ridge_luma - best_bg_luma);

    let is_on_divider = |xi: i32| -> bool {
        if xi < 0 || xi >= fw as i32 {
            return false;
        }
        let px = frame.get_pixel(xi as u32, div_y);
        rgb_luma(px[0], px[1], px[2]) >= edge_thr && rgb_chroma(px[0], px[1], px[2]) <= 28
    };

    let mut x_left = mid_x;
    let mut miss = 0u8;
    let mut cur = mid_x;
    while cur > (mid_x - max_half).max(0) {
        cur -= 1;
        if is_on_divider(cur) {
            x_left = cur;
            miss = 0;
        } else {
            miss += 1;
            if miss >= 2 {
                break;
            }
        }
    }

    let mut x_right = mid_x;
    miss = 0;
    cur = mid_x;
    let x_lim = (mid_x + max_half).min(fw as i32 - 1);
    while cur < x_lim {
        cur += 1;
        if is_on_divider(cur) {
            x_right = cur;
            miss = 0;
        } else {
            miss += 1;
            if miss >= 2 {
                break;
            }
        }
    }

    let measured_w = (x_right - x_left + 1) as f32;
    let expected_w = DIVIDER_NORM_W * win_w;
    let refined_origin_x = if measured_w >= expected_w * 0.86 && measured_w <= expected_w * 1.06 {
        let div_cx = 0.5 * (x_left + x_right) as f32;
        div_cx - DIVIDER_NORM_CX * win_w
    } else {
        cal.origin_x
    };

    Some(WindowCalibration {
        origin_x: refined_origin_x,
        origin_y: refined_origin_y,
        ..*cal
    })
}

/// 自动识别当前制作窗口是「收藏品（带橙色收藏价值外框）」还是「普通 HQ（无外框、`进展`/`品质` 下移 8 逻辑像素）」布局，
/// 返回精确匹配当前布局的子 ROI 集合。
fn resolve_effective_rois(
    frame: &RgbaImage,
    syn_cal: &WindowCalibration,
    base_rois: SynthesisWindowRois,
) -> SynthesisWindowRois {
    let (fw, fh) = frame.dimensions();
    let win_w = syn_cal.base_width * syn_cal.eff_scale;
    let win_h = syn_cal.base_height * syn_cal.eff_scale;
    if win_w < 120.0 || win_h < 90.0 {
        return base_rois;
    }

    let x0 = (syn_cal.origin_x + win_w * 0.32)
        .round()
        .clamp(0.0, fw.saturating_sub(1) as f32) as u32;
    let x1 = (syn_cal.origin_x + win_w * 0.92)
        .round()
        .clamp(0.0, fw.saturating_sub(1) as f32) as u32;
    if x1 <= x0 + 24 {
        return base_rois;
    }
    let step_x = ((x1 - x0) / 48).max(1);

    // 信号 1：收藏品橙色外框上下横边（top ≈ div_y + 61px, bot ≈ div_y + 179px）
    let warm_border_ratio = |norm_y: f32| -> f32 {
        let cy = (syn_cal.origin_y + norm_y * win_h).round() as i32;
        let mut best_ratio = 0.0f32;
        for dy in -2..=2 {
            let yi = cy + dy;
            if yi < 0 || yi >= fh as i32 {
                continue;
            }
            let yu = yi as u32;
            let mut total = 0u32;
            let mut warm = 0u32;
            let mut x = x0;
            while x <= x1 {
                let p = frame.get_pixel(x, yu);
                total += 1;
                if p[0] >= 115
                    && p[0] > p[1].saturating_add(12)
                    && p[1] > p[2].saturating_add(4)
                    && p[0] > p[2].saturating_add(28)
                {
                    warm += 1;
                }
                x += step_x;
            }
            if total > 0 {
                best_ratio = best_ratio.max(warm as f32 / total as f32);
            }
        }
        best_ratio
    };

    let top_warm = warm_border_ratio(COLLECTABLE_BORDER_TOP_NORM_Y);
    let bot_warm = warm_border_ratio(COLLECTABLE_BORDER_BOT_NORM_Y);
    if top_warm >= 0.45 && bot_warm >= 0.45 {
        return base_rois;
    }

    // 信号 2（跨主题/跨填充度无关）：比较品质进度条底缘亮脊落在收藏品位 (+108px) 还是普通 HQ 位 (+120px)
    let bx0 = (syn_cal.origin_x + win_w * 0.32)
        .round()
        .clamp(0.0, fw.saturating_sub(1) as f32) as u32;
    let bx1 = (syn_cal.origin_x + win_w * 0.68)
        .round()
        .clamp(0.0, fw.saturating_sub(1) as f32) as u32;
    if bx1 <= bx0 + 16 {
        return base_rois;
    }
    let bstep = ((bx1 - bx0) / 36).max(1);
    let below_dy = (3.0 * (syn_cal.eff_scale / 1.5).max(0.5)).round().max(2.0) as i32;

    let rim_contrast = |norm_y: f32| -> f32 {
        let cy = (syn_cal.origin_y + norm_y * win_h).round() as i32;
        let mut best = 0.0f32;
        for dy in -2..=2 {
            let yi = cy + dy;
            if yi < 0 || yi + below_dy >= fh as i32 {
                continue;
            }
            let yu = yi as u32;
            let yd = (yi + below_dy) as u32;
            let mut sum = 0.0f32;
            let mut cnt = 0u32;
            let mut x = bx0;
            while x <= bx1 {
                let p_rim = frame.get_pixel(x, yu);
                let p_dn = frame.get_pixel(x, yd);
                let c_rim = rgb_chroma(p_rim[0], p_rim[1], p_rim[2]);
                if c_rim <= 28 {
                    sum += rgb_luma(p_rim[0], p_rim[1], p_rim[2])
                        - rgb_luma(p_dn[0], p_dn[1], p_dn[2]);
                    cnt += 1;
                }
                x += bstep;
            }
            if cnt >= 8 {
                best = best.max(sum / cnt as f32);
            }
        }
        best
    };

    let col_rim = rim_contrast(QUALITY_BAR_RIM_COLLECTABLE_NORM_Y);
    let nor_rim = rim_contrast(QUALITY_BAR_RIM_NORMAL_HQ_NORM_Y);
    let (rim_min, rim_margin) = if syn_cal.eff_scale <= 1.15 {
        (14.0, 6.0)
    } else {
        (20.0, 10.0)
    };
    if nor_rim >= rim_min && nor_rim > col_rim + rim_margin {
        return base_rois.with_normal_hq_offset();
    }
    if col_rim >= rim_min && col_rim > nor_rim + rim_margin {
        return base_rois;
    }

    // 信号 3（100% 缩放 / 满品质蓝条兜底）：直接对比收藏品位与普通 HQ 位下 `进展`/`品质` 数字的
    // 垂直居中度、切边惩罚与 OCR 置信度，杜绝普通 HQ 配方（如宇宙探索「统一规格的强化绳索」）
    // 被误判为收藏品位而把 `0/4500`、`0/10500` 下半截切掉误读为 `2/6522`、`2/12522`！
    let normal_rois = base_rois.with_normal_hq_offset();
    let score_col = score_pq_roi_alignment(frame, syn_cal, &base_rois);
    let score_nor = score_pq_roi_alignment(frame, syn_cal, &normal_rois);
    if score_nor > score_col + 0.15 {
        normal_rois
    } else {
        base_rois
    }
}

/// 评估候选 `SynthesisWindowRois` 在当前帧上对 `进展`/`品质` 数字串的垂直贴合质量
/// （重罚上下边缘触边截断，奖励完整分数识别与垂直居中）。
fn score_pq_roi_alignment(
    frame: &RgbaImage,
    syn_cal: &WindowCalibration,
    rois: &SynthesisWindowRois,
) -> f32 {
    let (fw, fh) = frame.dimensions();
    let mut total = 0.0f32;
    for roi in [rois.progress, rois.quality] {
        let rect = syn_cal.to_clamped_pixel_rect(roi, fw, fh);
        let Some(crop) = crop_rect(frame, rect) else {
            continue;
        };
        let (cw, ch) = crop.dimensions();
        if cw < 8 || ch < 8 {
            continue;
        }
        if let Some(res) =
            read_fraction_with_family(&crop, DigitReadMode::DarkPanel, DigitFontFamily::Condensed)
            && res.pair.max > 0
            && res.pair.max <= 200_000
        {
            total += 1.0 + res.confidence.clamp(0.0, 1.0) * 0.5;
        }
        let Some(mask) = binarize_roi(&crop, DigitReadMode::DarkPanel) else {
            continue;
        };
        let comps = extract_components(&mask, cw as usize, ch as usize);
        if comps.is_empty() {
            continue;
        }
        let mut min_y = ch as usize;
        let mut max_y = 0usize;
        let mut sum_cy = 0.0f32;
        let mut cnt = 0u32;
        for c in &comps {
            if c.height() >= 4 {
                min_y = min_y.min(c.min_y);
                max_y = max_y.max(c.max_y);
                sum_cy += c.center_y();
                cnt += 1;
            }
        }
        if cnt == 0 {
            continue;
        }
        let ch_u = ch as usize;
        // 严厉惩罚数字底边或顶边紧贴裁剪框（切字直接导致 0->2、4->6 误读）
        if max_y + 1 >= ch_u {
            total -= 0.90;
        } else if max_y + 2 >= ch_u {
            total -= 0.30;
        }
        if min_y == 0 {
            total -= 0.90;
        } else if min_y == 1 {
            total -= 0.30;
        }
        let mean_cy_norm = (sum_cy / cnt as f32) / ch as f32;
        let centering = (1.0 - (mean_cy_norm - 0.5).abs() * 2.0).clamp(0.0, 1.0);
        total += centering * 0.45;
    }
    total
}

#[inline]
fn shift_calibration(cal: &WindowCalibration, dx: f32, dy: f32) -> WindowCalibration {
    WindowCalibration {
        origin_x: cal.origin_x + dx,
        origin_y: cal.origin_y + dy,
        ..*cal
    }
}

#[inline]
fn is_gold_chevron_pixel(r: u8, g: u8, b: u8) -> bool {
    r >= 195 && g >= 160 && r >= b.saturating_add(24) && g >= b.saturating_add(12)
}

/// 在候选制作窗底部居中区域搜索金色双箭头质心，精确反推窗口左上角 `(origin_x, origin_y)`
fn refine_origin_via_chevron(
    frame: &RgbaImage,
    cand_x: f32,
    cand_y: f32,
    win_w: f32,
    win_h: f32,
) -> Option<(f32, f32)> {
    let (fw, fh) = frame.dimensions();
    let x0 = (cand_x + win_w * 0.41)
        .floor()
        .clamp(0.0, fw.saturating_sub(1) as f32) as u32;
    let x1 = (cand_x + win_w * 0.59).ceil().clamp(0.0, fw as f32) as u32;
    let y0 = (cand_y + win_h * 0.83)
        .floor()
        .clamp(0.0, fh.saturating_sub(1) as f32) as u32;
    let y1 = (cand_y + win_h * 0.98).ceil().clamp(0.0, fh as f32) as u32;
    if x1 <= x0 + 4 || y1 <= y0 + 4 {
        return None;
    }

    let mut sum_x = 0.0f64;
    let mut sum_y = 0.0f64;
    let mut count = 0u32;
    for y in (y0..y1).step_by(2) {
        for x in (x0..x1).step_by(2) {
            let px = frame.get_pixel(x, y);
            if is_gold_chevron_pixel(px[0], px[1], px[2]) {
                sum_x += f64::from(x);
                sum_y += f64::from(y);
                count += 1;
            }
        }
    }
    if count < 4 {
        return None;
    }

    let gcx = (sum_x / f64::from(count)) as f32;
    let gcy = (sum_y / f64::from(count)) as f32;
    Some((gcx - CHEVRON_NORM_CX * win_w, gcy - CHEVRON_NORM_CY * win_h))
}

/// 检测制作窗口下半区 Buff 列表面板是否肉眼可见为空：
/// - 若存在任意激活制作 Buff（哪怕 1 个图标+名字），彩色/高亮像素占比显著 > 0.4%；
/// - 若面板呈均匀深灰（< 0.15%），返回 `Some(true)`，供状态追踪器安全清零误判的幻觉 Buff。
fn detect_buff_panel_empty(frame: &RgbaImage, syn_cal: &WindowCalibration) -> Option<bool> {
    let (fw, fh) = frame.dimensions();
    let rect =
        syn_cal.to_clamped_pixel_rect(crate::NormalizedRect::new(0.03, 0.51, 0.94, 0.28), fw, fh);
    let x0 = rect.x.round().max(0.0) as u32;
    let y0 = rect.y.round().max(0.0) as u32;
    let x1 = (rect.x + rect.width).round().min(fw as f32) as u32;
    let y1 = (rect.y + rect.height).round().min(fh as f32) as u32;
    if x1 <= x0 + 16 || y1 <= y0 + 12 {
        return None;
    }

    let mut total = 0u32;
    let mut active = 0u32;
    for y in (y0..y1).step_by(2) {
        for x in (x0..x1).step_by(2) {
            let px = frame.get_pixel(x, y);
            let max_c = px[0].max(px[1]).max(px[2]);
            let min_c = px[0].min(px[1]).min(px[2]);
            let chroma = max_c - min_c;
            total += 1;
            if max_c >= 145 || (chroma >= 38 && max_c >= 88) {
                active += 1;
            }
        }
    }
    if total == 0 {
        return None;
    }
    let ratio = active as f32 / total as f32;
    if ratio < 0.0015 {
        Some(true)
    } else if ratio >= 0.004 {
        Some(false)
    } else {
        None
    }
}

fn crop_rect(frame: &RgbaImage, rect: PixelRect) -> Option<RgbaImage> {
    let (fw, fh) = frame.dimensions();
    let x0 = rect.x.floor().max(0.0) as u32;
    let y0 = rect.y.floor().max(0.0) as u32;
    let x1 = (rect.x + rect.width).ceil().clamp(0.0, fw as f32) as u32;
    let y1 = (rect.y + rect.height).ceil().clamp(0.0, fh as f32) as u32;
    if x0 >= fw || y0 >= fh || x1 <= x0 || y1 <= y0 {
        return None;
    }
    let cw = x1 - x0;
    let ch = y1 - y0;
    if cw < 2 || ch < 2 {
        return None;
    }
    Some(imageops::crop_imm(frame, x0, y0, cw, ch).to_image())
}

fn crop_and_read_uint_with_coverage(
    frame: &RgbaImage,
    rect: PixelRect,
    mode: DigitReadMode,
    family: DigitFontFamily,
) -> Option<(UintReadResult, f32)> {
    let crop = crop_rect(frame, rect)?;
    read_uint_with_family_and_coverage(&crop, mode, family)
}

fn crop_and_read_fraction_with_coverage(
    frame: &RgbaImage,
    rect: PixelRect,
    mode: DigitReadMode,
    family: DigitFontFamily,
) -> Option<(FractionReadResult, f32)> {
    let crop = crop_rect(frame, rect)?;
    read_fraction_with_family_and_coverage(&crop, mode, family)
}

/// 采样 `synthesis.uld` id=87..94 的全部 8 个固定等距耐久方块槽位（左右 1/4 双点半格精度），
/// 返回物理耐久估计值 `0, 5, 10, ..., 80`（满格 `+10`，左亮右暗半格 `+5` 并截止，左暗即截止）。
///
/// 采样水平半径按单格宽度动态缩放（`60%..200%` 全缩放下左半采样窗绝不越过 50% 中线、右半绝不擦到左半蓝块），
/// 纵向取 `[30%, 70%]` 中段避开上下暗边框。
pub fn count_lit_durability_blocks(frame: &RgbaImage, bar_rect: PixelRect) -> Option<u16> {
    let crop = crop_rect(frame, bar_rect)?;
    let (w, h) = crop.dimensions();
    if w < 16 || h < 4 {
        return None;
    }

    let y0 = ((h as f32) * 0.30).floor().clamp(0.0, (h - 1) as f32) as u32;
    let y1 = ((h as f32) * 0.70).ceil().clamp((y0 + 1) as f32, h as f32) as u32;
    let slot_w = (w as f32) * (11.0 / 105.0);
    let r_x = (slot_w * 0.14).round().clamp(1.0, 3.0) as i32;

    let sample_half = |cx_logic: f32| -> Option<f32> {
        let cx = ((cx_logic / 105.0) * w as f32).round() as i32;
        if cx < 0 || cx >= w as i32 {
            return None;
        }
        let x0 = (cx - r_x).max(0) as u32;
        let x1 = (cx + r_x).min(w as i32 - 1) as u32;
        let mut luma_sum = 0.0f32;
        let mut cnt = 0.0f32;
        for ny in y0..y1 {
            for nx in x0..=x1 {
                let p = crop.get_pixel(nx, ny);
                luma_sum += f32::from(p[0].max(p[1]).max(p[2]));
                cnt += 1.0;
            }
        }
        (cnt > 0.0).then_some(luma_sum / cnt)
    };

    let mut pairs = [(0.0f32, 0.0f32); 8];
    let mut all_vals = [0.0f32; 16];
    let mut sampled_slots = 0usize;
    for i in 0..8usize {
        let base = i as f32 * 13.0;
        let Some(vl) = sample_half(4.0 + base) else {
            break;
        };
        let Some(vr) = sample_half(10.0 + base) else {
            break;
        };
        pairs[i] = (vl, vr);
        all_vals[i * 2] = vl;
        all_vals[i * 2 + 1] = vr;
        sampled_slots += 1;
    }
    if sampled_slots == 0 {
        return None;
    }

    // 结合暗空槽底噪（若有暗槽）与最低绝对亮度阈值，兼容亮蓝/亮黄/亮红方块与不同游戏主题亮度
    let vals_slice = &mut all_vals[..sampled_slots * 2];
    vals_slice.sort_by(f32::total_cmp);
    let q_low = vals_slice[vals_slice.len().min(2).saturating_sub(1)];
    let thr = if q_low < 110.0 {
        (q_low + 42.0).max(130.0)
    } else {
        130.0
    };

    let mut dur = 0u16;
    for &(vl, vr) in &pairs[..sampled_slots] {
        let l_lit = vl >= thr;
        let r_lit = vr >= thr;
        if l_lit && r_lit {
            dur = dur.saturating_add(10);
        } else if l_lit {
            dur = dur.saturating_add(5);
            break;
        } else {
            break;
        }
    }
    Some(dur)
}

/// 使用耐久方块半格物理耐久 `block_dur`（`0, 5, 10, ..., 80`）交叉校验耐久 OCR 读数与 DP 备选候选：
/// - 第 1 步放行前强制要求 `max > 0 && max <= 120 && current <= max`（杜绝放行 `35/30` 跳过纠偏）；
/// - `block_dur > 0` 时严禁放行 `cur == 0` 假炸炉；
/// - 若主候选非法或与 `block_dur` 偏差 `>= 5`（如 `30/30` 但方块精确亮 `35`），优先从 DP 备选候选中择优最贴近 `block_dur` 的合法候选，否则拒收本帧耐久。
pub fn reconcile_durability_with_blocks(
    res: FractionReadResult,
    block_dur: Option<u16>,
) -> Option<(ValuePair, f32)> {
    // FF14 配方最大耐久均为 5 的倍数且在 [10, 120]（例如 25/35/40/55/60/70/80），绝不放行 `35/30`、`43/49` 等非法分母
    let is_valid_pair =
        |p: ValuePair| p.max >= 10 && p.max <= 120 && p.max.is_multiple_of(5) && p.current <= p.max;

    let Some(bd_u16) = block_dur.filter(|&b| b > 0) else {
        if is_valid_pair(res.pair) {
            return Some((res.pair, res.confidence));
        }
        // 方块全暗（如真实 0/35 炸炉）或不可读时，若主候选非法则尝试合法备选
        for alt in &res.alternatives {
            if is_valid_pair(*alt) && (block_dur != Some(0) || alt.current == 0) {
                return Some((*alt, (res.confidence * 0.90).clamp(0.50, 0.99)));
            }
        }
        return None;
    };
    let bd = u32::from(bd_u16);

    let in_strict_range = |cur: u32| cur > 0 && cur.abs_diff(bd) <= 4;
    let in_tolerant_range = |cur: u32| cur > 0 && cur.abs_diff(bd) <= 5;

    // 1. 主候选必须先满足合法上限与 current <= max，且与半格物理耐久严格吻合（差 <= 4）
    if is_valid_pair(res.pair) && in_strict_range(res.pair.current) {
        return Some((res.pair, res.confidence));
    }

    // 2. 从 DP 备选候选中查找合法且与物理半格耐久严格吻合的最优候选（如 35/30 -> 35/35 或 0/60 -> 30/60）
    let best_strict_alt = res
        .alternatives
        .iter()
        .copied()
        .filter(|&alt| is_valid_pair(alt) && in_strict_range(alt.current))
        .min_by_key(|alt| alt.current.abs_diff(bd));
    if let Some(alt) = best_strict_alt {
        return Some((alt, (res.confidence * 0.94).clamp(0.55, 0.99)));
    }

    // 3. 宽容回退（差 == 5，兼容非 5 倍数耐久在边界处）：先主候选（须合法），再备选候选
    if is_valid_pair(res.pair) && in_tolerant_range(res.pair.current) {
        return Some((res.pair, res.confidence));
    }
    let best_tol_alt = res
        .alternatives
        .iter()
        .copied()
        .filter(|&alt| is_valid_pair(alt) && in_tolerant_range(alt.current))
        .min_by_key(|alt| alt.current.abs_diff(bd));
    if let Some(alt) = best_tol_alt {
        return Some((alt, (res.confidence * 0.90).clamp(0.50, 0.99)));
    }

    // 4. 无匹配候选时拒收本帧耐久，宁缺毋滥杜绝假炸炉污染状态机
    None
}

/// 使用紫色 CP 条全量程比例交叉校验 HUD CP 数值与 DP Top-2 备选候选：
/// - 偏差超阈值时自动从备选候选中纠偏（如 `656 -> 556`）；
/// - 无接近候选时安全拒收（如 `340 -> 90` / `664 -> 12`）。
pub fn reconcile_cp_with_bar(
    mut res: UintReadResult,
    known_max_cp: u32,
    bar_fill: Option<f32>,
) -> Option<UintReadResult> {
    if known_max_cp >= 150 && res.value < 40 && res.confidence < 0.72 {
        return None;
    }
    let Some(ratio) = bar_fill else {
        return Some(res);
    };
    if known_max_cp < 150 {
        return Some(res);
    }

    let bar_est = (ratio * known_max_cp as f32).round() as i32;
    let tol = (known_max_cp as f32 * 0.05).max(28.0);
    let diff = (res.value as i32 - bar_est).abs() as f32;
    if diff <= tol {
        return Some(res);
    }

    // 在 DP Top-2 备选候选中择优最贴近 CP 条估算值且误差 <= 22 CP 的候选
    let mut best_alt: Option<(u32, i32)> = None;
    for &alt in &res.alternatives {
        if alt > 2000 {
            continue;
        }
        let d = (alt as i32 - bar_est).abs();
        if d <= 22 && best_alt.is_none_or(|b| d < b.1) {
            best_alt = Some((alt, d));
        }
    }
    if let Some((corrected, _)) = best_alt {
        res.value = corrected;
        res.confidence = (res.confidence * 0.94).clamp(0.55, 0.99);
        return Some(res);
    }

    None
}

/// 辅助检测右下角 `abort_button` 暗底亮字特征（仅作为展开态辅助信号，绝不单独判为窗口已开）
fn detect_abort_button_signature(
    frame: &RgbaImage,
    syn_cal: &WindowCalibration,
    rois: &SynthesisWindowRois,
) -> bool {
    let (fw, fh) = frame.dimensions();
    let abort_rect = syn_cal.to_clamped_pixel_rect(rois.abort_button, fw, fh);
    let Some(crop) = crop_rect(frame, abort_rect) else {
        return false;
    };

    let mut dark_neutral = 0u32;
    let mut bright_neutral = 0u32;
    let mut total = 0u32;
    for px in crop.pixels() {
        let max_c = px[0].max(px[1]).max(px[2]);
        let min_c = px[0].min(px[1]).min(px[2]);
        let chroma = max_c - min_c;
        total += 1;
        if chroma <= 26 {
            if (24..=125).contains(&max_c) {
                dark_neutral += 1;
            } else if max_c >= 165 {
                bright_neutral += 1;
            }
        }
    }
    if total == 0 {
        return false;
    }
    let dark_ratio = dark_neutral as f32 / total as f32;
    let bright_ratio = bright_neutral as f32 / total as f32;
    dark_ratio >= 0.55 && bright_ratio >= 0.015
}

/// 通过制作窗口上半区（`y ∈ [0.03..0.48]`，避开文字/状态球/数值区）的暗灰中性面板底色与四象限均匀度特征，
/// 判断制作窗口是否打开。该特征在普通 HQ、收藏品、制作模拟器与折叠窗口（`▲▲` 隐藏下半区）下恒定成立，
/// 彻底摆脱旧版仅依赖 1.3% 面积 `abort_button` 导致夜间主城误判与折叠窗漏判的问题。
fn detect_synthesis_panel_signature(
    frame: &RgbaImage,
    syn_cal: &WindowCalibration,
    rois: &SynthesisWindowRois,
) -> bool {
    let (fw, fh) = frame.dimensions();
    let win_w = syn_cal.base_width * syn_cal.eff_scale;
    let win_h = syn_cal.base_height * syn_cal.eff_scale;
    if win_w < 96.0 || win_h < 72.0 {
        return false;
    }

    let exclude_rois = [
        rois.durability,
        rois.durability_blocks,
        rois.progress,
        rois.quality,
        rois.hq_rate,
        rois.condition_orb,
        rois.condition_text,
        rois.step_count,
    ];
    let in_excluded_roi = |nx: f32, ny: f32| -> bool {
        exclude_rois
            .iter()
            .any(|r| nx >= r.x && nx <= r.x + r.width && ny >= r.y && ny <= r.y + r.height)
    };

    const COLS: usize = 24;
    const ROWS: usize = 12;
    let mut candidate_points = 0u32;
    let mut in_frame_points = 0u32;
    let mut dark_count = 0u32;
    let mut luma_sum = 0.0f64;
    let mut luma_sq_sum = 0.0f64;
    let mut quad_total = [0u32; 4];
    let mut quad_dark = [0u32; 4];
    let mut quad_luma_sum = [0.0f64; 4];

    for r in 0..ROWS {
        let ny = 0.03 + ((r as f32 + 0.5) / ROWS as f32) * (0.48 - 0.03);
        let qy = usize::from(ny >= 0.255);
        for c in 0..COLS {
            let nx = 0.04 + ((c as f32 + 0.5) / COLS as f32) * (0.96 - 0.04);
            if in_excluded_roi(nx, ny) {
                continue;
            }
            candidate_points += 1;
            let px_f = syn_cal.origin_x + nx * win_w;
            let py_f = syn_cal.origin_y + ny * win_h;
            if px_f < 0.0 || py_f < 0.0 || px_f >= fw as f32 || py_f >= fh as f32 {
                continue;
            }
            in_frame_points += 1;
            let q_idx = qy * 2 + usize::from(nx >= 0.50);
            quad_total[q_idx] += 1;

            let p = frame.get_pixel(px_f as u32, py_f as u32);
            let max_c = p[0].max(p[1]).max(p[2]);
            let min_c = p[0].min(p[1]).min(p[2]);
            let chroma = max_c - min_c;
            if chroma <= 26 && (18..=95).contains(&max_c) {
                let luma = f64::from(rgb_luma(p[0], p[1], p[2]));
                dark_count += 1;
                luma_sum += luma;
                luma_sq_sum += luma * luma;
                quad_dark[q_idx] += 1;
                quad_luma_sum[q_idx] += luma;
            }
        }
    }

    if candidate_points == 0
        || in_frame_points < 32
        || (in_frame_points as f32 / candidate_points as f32) < 0.75
        || dark_count == 0
    {
        return false;
    }

    let dark_ratio = dark_count as f32 / in_frame_points as f32;
    let mean_luma = (luma_sum / f64::from(dark_count)) as f32;
    let var_luma = ((luma_sq_sum / f64::from(dark_count)) - f64::from(mean_luma).powi(2)).max(0.0);
    let std_luma = (var_luma as f32).sqrt();

    let mut min_quad_ratio = 1.0f32;
    let mut min_quad_mean = f32::INFINITY;
    let mut max_quad_mean = f32::NEG_INFINITY;
    for q in 0..4 {
        if quad_total[q] == 0 {
            return false;
        }
        let qr = quad_dark[q] as f32 / quad_total[q] as f32;
        min_quad_ratio = min_quad_ratio.min(qr);
        if quad_dark[q] > 0 {
            let qm = (quad_luma_sum[q] / f64::from(quad_dark[q])) as f32;
            min_quad_mean = min_quad_mean.min(qm);
            max_quad_mean = max_quad_mean.max(qm);
        } else {
            return false;
        }
    }
    let quad_mean_spread = (max_quad_mean - min_quad_mean).max(0.0);

    if !(18.0..=92.0).contains(&mean_luma) {
        return false;
    }

    // 严格上半区面板签名：独立于下半区（兼容折叠制作窗、普通 HQ、收藏品、制作模拟器）
    let upper_panel_strict = dark_ratio >= 0.55
        && min_quad_ratio >= 0.40
        && std_luma <= 14.0
        && quad_mean_spread <= 18.0;
    if upper_panel_strict {
        return true;
    }

    // 展开态轻度放宽：当上半区存在较大高亮元素（如收藏品橙框/进度条）时，允许结合 `abort_button` 辅助确认，
    // 但 `abort_button` 绝不能在缺乏上半区暗灰均匀底色时单独放行。
    let upper_panel_relaxed = dark_ratio >= 0.46
        && min_quad_ratio >= 0.30
        && std_luma <= 16.0
        && quad_mean_spread <= 22.0;
    upper_panel_relaxed && detect_abort_button_signature(frame, syn_cal, rois)
}

/// 测量 `_ParameterWidget` 紫色 CP 进度条的填充比例（`0.0..=1.0`）。
/// 使用真紫色度阶跃边（`B - G >= 40 && R - G >= 20 && B >= 135`）+ 中段多行中位数，
/// 彻底杜绝亮白 3D 地板透过半透明空槽（`B - G ≈ 26..30`）被误判为满条。
pub fn measure_cp_bar_fill_ratio(frame: &RgbaImage, bar_rect: PixelRect) -> Option<f32> {
    let crop = crop_rect(frame, bar_rect)?;
    let (w, h) = crop.dimensions();
    if w < 16 || h < 3 {
        return None;
    }
    let y_lo = (h / 3).max(1).min(h - 1);
    let y_hi = ((h * 2) / 3).min(h - 1).max(y_lo);
    let usable_w = (w - 4) as f32;
    let mut ratios = Vec::with_capacity((y_hi - y_lo + 1) as usize);

    for y in y_lo..=y_hi {
        let mut first_p: Option<u32> = None;
        let mut fill_end = 0u32;
        let mut gap = 0u32;
        for x in 2..(w - 2) {
            let px = crop.get_pixel(x, y);
            let bg_diff = i32::from(px[2]) - i32::from(px[1]);
            let rg_diff = i32::from(px[0]) - i32::from(px[1]);
            let is_vivid_purple = bg_diff >= 46 && rg_diff >= 22 && px[2] >= 138;
            if is_vivid_purple {
                if first_p.is_none() {
                    first_p = Some(x);
                }
                fill_end = x;
                gap = 0;
            } else if first_p.is_some() {
                gap += 1;
                if gap >= 4 {
                    break;
                }
            }
        }
        if let Some(p0) = first_p
            && p0 <= (w / 4).max(6)
        {
            let filled = (fill_end.saturating_sub(p0) + 1) as f32;
            let denom = usable_w.max(1.0);
            let ratio = (filled / denom).clamp(0.0, 1.0);
            if ratio >= 0.04 {
                ratios.push(ratio);
            }
        }
    }

    if ratios.is_empty() {
        return None;
    }
    ratios.sort_by(f32::total_cmp);
    Some(ratios[ratios.len() / 2])
}

/// 当未提供 `known_max_cp` 时，尝试根据 `_ParameterWidget` 紫色 CP 条的填充比例反推最大 CP
fn estimate_max_cp_from_bar_ratio(ratio: Option<f32>, current_cp: u32) -> Option<u32> {
    if current_cp == 0 {
        return None;
    }
    let ratio = ratio?;
    if ratio >= 0.96 {
        return Some(current_cp);
    }
    let est = (current_cp as f32 / ratio).round() as u32;
    Some(est.max(current_cp))
}
