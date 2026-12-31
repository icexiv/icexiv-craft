use std::sync::{Arc, Mutex};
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
    classify_condition_joint_with_flag_and_polarity,
};
use crate::digit_ocr::{
    DigitFontFamily, DigitReadMode, FractionReadResult, UintReadResult, binarize_roi,
    extract_components, read_fraction_with_family, read_fraction_with_family_and_coverage,
    read_uint_with_family, read_uint_with_family_and_coverage,
};
use crate::primitives::{
    TextPolarity, detect_empty_panel_median_diff, detect_structural_line_1d,
    trace_structural_line_x_span,
};
use crate::text_match::{
    BitmapTextFont, FontGenCache, TextTemplate, best_shift_zncc, extract_panel_text_crop,
    resample_bilinear,
};
use crate::{SynthesisObservation, ValuePair};

/// `Synthesis` 窗口内 `工次` 正下方横贯全窗的水平分割线归一化纵坐标与水平跨度（全 8 主题 ULD 几何不变）
const DIVIDER_NORM_Y: f32 = 87.9 / 568.5;
const DIVIDER_NORM_CX: f32 = 356.5 / 714.0;
const DIVIDER_NORM_W: f32 = 686.0 / 714.0;

/// 共享的 `Synthesis` 正身份门控与布局识别中文模板（原生 `ChnAXIS`，自动随字体代际热重建）
struct SynthesisIdentityTemplates {
    lbl_durability: TextTemplate,
    lbl_condition: TextTemplate,
    lbl_progress: TextTemplate,
    lbl_quality: TextTemplate,
    lbl_step: TextTemplate,
    neg_titles: Vec<TextTemplate>,
}

impl SynthesisIdentityTemplates {
    fn build(font: &dyn BitmapTextFont) -> Option<Self> {
        const H: usize = 16;
        let lbl_durability = TextTemplate::rasterize(font, "耐久", H)?;
        let lbl_condition = TextTemplate::rasterize(font, "状态", H)?;
        let lbl_progress = TextTemplate::rasterize(font, "进展", H)?;
        let lbl_quality = TextTemplate::rasterize(font, "品质", H)?;
        let lbl_step = TextTemplate::rasterize(font, "工次", H)?;
        let mut neg_titles = Vec::new();
        for &neg in &["制作笔记", "宇宙制作笔记", "探索任务", "角色", "采集笔记"]
        {
            if let Some(t) = TextTemplate::rasterize(font, neg, H) {
                neg_titles.push(t);
            }
        }
        Some(Self {
            lbl_durability,
            lbl_condition,
            lbl_progress,
            lbl_quality,
            lbl_step,
            neg_titles,
        })
    }
}

static SHARED_SYNTH_IDENTITY: FontGenCache<SynthesisIdentityTemplates> = FontGenCache::new();

fn shared_synth_identity() -> Option<Arc<SynthesisIdentityTemplates>> {
    SHARED_SYNTH_IDENTITY.get_or_build(SynthesisIdentityTemplates::build)
}

#[derive(Debug, Clone, Copy)]
struct IdentityEvidence {
    identity_score: f32,
    negative_margin: f32,
}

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
    /// `Synthesis` 正身份门控得分（`0.0..=1.0`，由独有中文标签 ZNCC 均值导出，供 `WindowArbiter` 仲裁）
    #[serde(default)]
    pub identity_score: f32,
    /// `Synthesis` 正身份相对负词表窗口标题的安全边际（`0.0..=1.0`，供 `WindowArbiter` 仲裁）
    #[serde(default)]
    pub negative_margin: f32,
    /// 水平分割线结构支持分（`0.0..=1.0`，供 `WindowArbiter` 仲裁）
    #[serde(default)]
    pub structure_score: f32,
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
    /// 可选 1-bit L1 面板文字极性提示（`AutoBlind` 时全盲兼容全部 8 主题；显式或从 `FFXIV.cfg` 透传时启用 `P6` 描边裁切）
    pub text_polarity: TextPolarity,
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
            text_polarity: TextPolarity::AutoBlind,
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
            text_polarity: self.text_polarity,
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

    /// 显式指定可选 L1 1-bit 面板文字极性提示（`AutoBlind` / `LightOnDark` / `DarkOnLight`）
    pub fn with_text_polarity(mut self, polarity: TextPolarity) -> Self {
        self.text_polarity = polarity;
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

        let eff_polarity = if self.text_polarity == TextPolarity::AutoBlind {
            TextPolarity::from_cfg_optional(&snapshot.cfg)
        } else {
            self.text_polarity
        };

        match syn_cal {
            Some(sc) => self.read_frame_calibrated_with_polarity(
                frame,
                &sc,
                param_cal.as_ref(),
                text_hint,
                eff_polarity,
            ),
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
                identity_score: 0.0,
                negative_margin: 0.0,
                structure_score: 0.0,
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
        self.read_frame_calibrated_with_polarity(
            frame,
            syn_cal,
            param_cal,
            text_hint,
            self.text_polarity,
        )
    }

    fn read_frame_calibrated_with_polarity(
        &self,
        frame: &RgbaImage,
        syn_cal: &WindowCalibration,
        param_cal: Option<&WindowCalibration>,
        text_hint: Option<&ConditionTextHint>,
        polarity: TextPolarity,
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
        // Tight local search (±8 logical px) hits steady-state 1px divider without jumping onto
        // neighboring borders or Collectable progress bars (and is ~4× faster than ±40px).
        let tight_search_y = (8.0 * syn_cal.eff_scale).clamp(6.0, 20.0);
        // Wide local search (±40px) covers macOS titlebar drift (~28~36px) when tight search misses.
        let local_search_y = (40.0 * scale_ratio).max(40.0);
        let drag_search_y = (96.0 * scale_ratio).max(76.0);

        // 1. 热路径：若已锁定实时偏移 `(live_dx, live_dy)`，先用 L1 `D4` 水平分割线做 1px 精对准再读取
        let cached_offset = self.live_offset();
        if let Some((dx, dy)) = cached_offset {
            let shifted_cal = shift_calibration(syn_cal, dx, dy);
            let divider_aligned = refine_origin_via_divider(frame, &shifted_cal, tight_search_y)
                .or_else(|| refine_origin_via_divider(frame, &shifted_cal, local_search_y))
                .or_else(|| refine_origin_via_divider(frame, &shifted_cal, drag_search_y));
            let (aligned_cal, divider_score) = match divider_aligned {
                Some((cal, sc)) => (cal, sc),
                None => (shifted_cal, 0.0),
            };
            if let Some(fields) =
                self.read_core_fields_at(frame, &aligned_cal, divider_score, polarity)
            {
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
                    polarity,
                    start,
                );
            }
        }

        // 2. 尝试原始 `ADDON.DAT` 先验位置：优先 ±8 逻辑像素紧搜，失败再扩至 ±40px，最后兜底原始先验
        let try_prior_candidate =
            |cal: &WindowCalibration, div_score: f32| -> Option<FrameReadOutput> {
                let fields = self.read_core_fields_at(frame, cal, div_score, polarity)?;
                let live_dx = cal.origin_x - syn_cal.origin_x;
                let live_dy = cal.origin_y - syn_cal.origin_y;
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
                Some(self.finalize_open_output(
                    frame, cal, fields, cp_read, text_hint, offset, polarity, start,
                ))
            };

        if let Some((aligned_cal, divider_score)) =
            refine_origin_via_divider(frame, syn_cal, tight_search_y)
            && let Some(out) = try_prior_candidate(&aligned_cal, divider_score)
        {
            return out;
        }
        if let Some((aligned_cal, divider_score)) =
            refine_origin_via_divider(frame, syn_cal, local_search_y)
            && let Some(out) = try_prior_candidate(&aligned_cal, divider_score)
        {
            return out;
        }
        if let Some(out) = try_prior_candidate(syn_cal, 0.0) {
            return out;
        }

        // 3. 热路径与先验框均未命中 -> 带 1.5s 空闲冷却 + 静态帧粗亮度签名跳过的整帧边沿梯度重定位
        if self.auto_relocate {
            let cur_sig = CoarseFrameSignature::from_rgba(frame);
            let now = Instant::now();
            if self.should_attempt_relocate(now, cur_sig) {
                self.record_relocate_scan_started();
                if let Some((found_cal, fields)) =
                    self.relocate_synthesis_window(frame, syn_cal, polarity)
                {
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
                        frame, &found_cal, fields, cp_read, text_hint, offset, polarity, start,
                    );
                }
                self.record_relocate_miss(now, cur_sig);
            }
        }

        // 确认制作窗口当前未开启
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
            identity_score: 0.0,
            negative_margin: 0.0,
            structure_score: 0.0,
        }
    }

    fn read_core_fields_at(
        &self,
        frame: &RgbaImage,
        syn_cal: &WindowCalibration,
        divider_score: f32,
        polarity: TextPolarity,
    ) -> Option<CoreSynthesisFields> {
        let (fw, fh) = frame.dimensions();
        let divider_found = divider_score > 0.0;
        let panel_mode = DigitReadMode::Panel(polarity);
        let (effective_rois, precomputed_pq) =
            resolve_effective_rois_with_scores(frame, syn_cal, self.synthesis_rois, polarity);

        // Positive Identity Gate (when native ChnAXIS CJK font is available):
        // Never allow Synthesis window_open purely from "panel + divider + 2 numbers"!
        // Must confirm >= 2 unique Synthesis CJK labels ("工次"/"耐久"/"进展"/"品质"/"状态")
        // AND reject negative notebook/mission titles ("宇宙制作笔记"/"制作笔记"/"探索任务"/"角色").
        let identity_opt = shared_synth_identity();
        let identity_evidence = if let Some(ref tmpls) = identity_opt {
            verify_synthesis_identity(
                frame,
                syn_cal,
                &effective_rois,
                tmpls,
                polarity,
                precomputed_pq,
            )?
        } else {
            IdentityEvidence {
                identity_score: if divider_found { 0.72 } else { 0.55 },
                negative_margin: 0.50,
            }
        };

        let dur_blocks_rect =
            syn_cal.to_clamped_pixel_rect(effective_rois.durability_blocks, fw, fh);
        let dur_read = crop_and_read_fraction_with_coverage(
            frame,
            syn_cal.to_clamped_pixel_rect(effective_rois.durability, fw, fh),
            panel_mode,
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
            panel_mode,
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

        // Fast pruning:
        // - Without divider confirmation, strictly require both durability and progress;
        // - With divider + positive identity (or offline dark-panel signature fallback), require at least one.
        let has_dur_and_prog = dur_read.is_some() && prog_read.is_some();
        let panel_confirmed = if identity_opt.is_some() {
            identity_evidence.identity_score >= 0.52
        } else {
            detect_synthesis_panel_signature(frame, syn_cal, &effective_rois)
        };
        if !has_dur_and_prog
            && !(divider_found && panel_confirmed && (dur_read.is_some() || prog_read.is_some()))
        {
            return None;
        }

        let raw_step = crop_and_read_uint_with_coverage(
            frame,
            syn_cal.to_clamped_pixel_rect(effective_rois.step_count, fw, fh),
            panel_mode,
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
            panel_mode,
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
        } else if divider_found && panel_confirmed {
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
            identity_score: identity_evidence.identity_score,
            negative_margin: identity_evidence.negative_margin,
            structure_score: divider_score.clamp(0.0, 1.0),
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
        polarity: TextPolarity,
        start: Instant,
    ) -> FrameReadOutput {
        let (fw, fh) = frame.dimensions();

        // 状态球不透明内芯 + L1 状态文字（字数/宽长比 + 封闭词表模板）联合分类
        let orb_rect = syn_cal.to_clamped_pixel_rect(self.synthesis_rois.condition_orb, fw, fh);
        let text_rect = syn_cal.to_clamped_pixel_rect(self.synthesis_rois.condition_text, fw, fh);
        let text_crop = crop_rect(frame, text_rect);
        let cond_cls = crop_rect(frame, orb_rect).map(|orb_crop| {
            classify_condition_joint_with_flag_and_polarity(
                &orb_crop,
                text_crop.as_ref(),
                text_hint,
                self.conditions_flag,
                polarity,
            )
        });
        let orb_cls = cond_cls.as_ref().map(|c| c.orb);
        let (condition, cond_conf): (Option<CraftCondition>, f32) = match &cond_cls {
            Some(cls) => (Some(cls.condition), cls.confidence),
            None => (None, 0.0),
        };

        // 直读制作窗口下半区多槽 Buff 面板（全 8 主题 L1 `B1` + `M6` 官方图标 + 双极性中文模板）
        let observed_buffs =
            SynthesisBuffReader.read_calibrated_with_polarity(frame, syn_cal, polarity);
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
            identity_score: fields.identity_score,
            negative_margin: fields.negative_margin,
            structure_score: fields.structure_score,
        }
    }

    /// 主题无关整帧制作窗口自动重定位（< 15ms）：
    /// 1. 6× 降采样构建水平/垂直多通道边缘梯度积分图（全 8 主题外框与分割线均有清晰梯度，完全摆脱暗灰/金色双箭头假设）；
    /// 2. 在已知 `eff_scale` 窗口尺寸 `(W, H)` 下滑窗筛选 Top-6 候选点并做 NMS；
    /// 3. 对每个候选在全分辨率下用 L1 `D4` 水平分割线做 1px 精对准 + 正身份门控 + `dur_read` & `prog_read` 严格交叉验证。
    fn relocate_synthesis_window(
        &self,
        frame: &RgbaImage,
        prior: &WindowCalibration,
        polarity: TextPolarity,
    ) -> Option<(WindowCalibration, CoreSynthesisFields)> {
        let (fw, fh) = frame.dimensions();
        let win_w = prior.base_width * prior.eff_scale;
        let win_h = prior.base_height * prior.eff_scale;
        if win_w < 96.0 || win_h < 72.0 || win_w > fw as f32 * 1.02 || win_h > fh as f32 * 1.02 {
            return None;
        }

        // 1. Build 4x downsampled horizontal-edge (thin-line + step) & vertical-edge integral images
        //    across RGB max-channel difference, capped at 64/cell so noisy 3D foliage/hotbars
        //    cannot drown out clean thin UI window frames & dividers on any of the 8 themes.
        const DS: usize = 4;
        let dw = (fw as usize) / DS;
        let dh = (fh as usize) / DS;
        let win_dw = (win_w / DS as f32).round() as usize;
        let win_dh = (win_h / DS as f32).round() as usize;
        if dw <= win_dw || dh <= win_dh || win_dw < 16 || win_dh < 12 {
            return None;
        }

        let stride = dw + 1;
        let mut sat_h = vec![0u32; (dw + 1) * (dh + 1)];
        let mut sat_v = vec![0u32; (dw + 1) * (dh + 1)];
        let raw = frame.as_raw();
        let row_bytes = (fw as usize) * 4;
        let fw_u = fw as usize;
        let fh_u = fh as usize;

        let max_rgb_diff = |o1: usize, o2: usize| -> u8 {
            raw[o1]
                .abs_diff(raw[o2])
                .max(raw[o1 + 1].abs_diff(raw[o2 + 1]))
                .max(raw[o1 + 2].abs_diff(raw[o2 + 2]))
        };

        for y in 0..dh {
            let fy0 = (y * DS).min(fh_u - 1);
            let fy2 = (y * DS + 2).min(fh_u - 1);
            let row_cur = (y + 1) * stride;
            let row_prev = y * stride;
            let mut acc_h = 0u32;
            let mut acc_v = 0u32;
            for x in 0..dw {
                let fx0 = (x * DS).min(fw_u - 1);
                let fx2 = (x * DS + 2).min(fw_u - 1);

                // Sample 2 sub-rows (stride 2 inside 4px cell) with one-sided diff so 1-2px
                // thin horizontal divider ridges (`dark-bright-dark`) are NEVER missed!
                let mut gh = 0u8;
                for fy in [fy0, fy2] {
                    let o_c = fy * row_bytes + fx0 * 4;
                    let o_up = fy.saturating_sub(2) * row_bytes + fx0 * 4;
                    let o_dn = (fy + 2).min(fh_u - 1) * row_bytes + fx0 * 4;
                    gh = gh.max(max_rgb_diff(o_c, o_up)).max(max_rgb_diff(o_c, o_dn));
                }

                let mut gv = 0u8;
                for fx in [fx0, fx2] {
                    let o_c = fy0 * row_bytes + fx * 4;
                    let o_l = fy0 * row_bytes + fx.saturating_sub(2) * 4;
                    let o_r = fy0 * row_bytes + (fx + 2).min(fw_u - 1) * 4;
                    gv = gv.max(max_rgb_diff(o_c, o_l)).max(max_rgb_diff(o_c, o_r));
                }

                if gh >= 18 {
                    acc_h += u32::from(gh.min(64));
                }
                if gv >= 18 {
                    acc_v += u32::from(gv.min(64));
                }

                let idx = row_cur + x + 1;
                let up = row_prev + x + 1;
                sat_h[idx] = sat_h[up] + acc_h;
                sat_v[idx] = sat_v[up] + acc_v;
            }
        }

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

        let r_top = rect_ds(0.05, 0.95, 0.00, 0.03);
        let r_div = rect_ds(0.08, 0.92, 0.14, 0.17);
        let r_bevel = rect_ds(0.06, 0.94, 0.49, 0.53);
        let r_bot = rect_ds(0.05, 0.95, 0.96, 1.00);
        let r_left = rect_ds(0.00, 0.03, 0.06, 0.94);
        let r_right = rect_ds(0.97, 1.00, 0.06, 0.94);
        let r_quiet_buf = rect_ds(0.10, 0.90, 0.62, 0.84);
        let r_quiet_mid = rect_ds(0.10, 0.90, 0.05, 0.12);

        let box_mean =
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

        let max_ox = dw - win_dw;
        let max_oy = dh - win_dh;
        let mut peaks: Vec<(f32, f32, f32)> = Vec::new();
        for oy in (0..=max_oy).step_by(2) {
            for ox in (0..=max_ox).step_by(2) {
                let h_div = box_mean(&sat_h, ox, oy, r_div);
                if h_div < 8.0 {
                    continue;
                }
                let h_top = box_mean(&sat_h, ox, oy, r_top);
                let h_bev = box_mean(&sat_h, ox, oy, r_bevel);
                let h_bot = box_mean(&sat_h, ox, oy, r_bot);
                let v_lr =
                    0.5 * (box_mean(&sat_v, ox, oy, r_left) + box_mean(&sat_v, ox, oy, r_right));
                let int_h = 0.65 * box_mean(&sat_h, ox, oy, r_quiet_buf)
                    + 0.35 * box_mean(&sat_h, ox, oy, r_quiet_mid);
                let int_v = box_mean(&sat_v, ox, oy, r_quiet_buf);
                // Strongly reward clean rectangular frame + horizontal divider/bevel over quiet
                // panel interior (suppresses noisy 3D grass/trees/hotbars on full 4K frames).
                let border_edge =
                    1.6 * h_div + 1.2 * h_top + 1.0 * h_bev + 0.9 * h_bot + 1.3 * v_lr;
                let score = border_edge - 2.2 * int_h - 1.8 * int_v;
                if score > 16.0 {
                    peaks.push((score, (ox * DS) as f32, (oy * DS) as f32));
                }
            }
        }

        if peaks.is_empty() {
            return None;
        }
        peaks.sort_by(|a, b| b.0.total_cmp(&a.0));
        let nms_dist_sq = (win_w * 0.20).max(36.0).powi(2);
        let mut selected: Vec<(f32, f32)> = Vec::with_capacity(12);
        for &(_, cx, cy) in &peaks {
            let too_close = selected
                .iter()
                .any(|&(sx, sy)| (cx - sx).powi(2) + (cy - sy).powi(2) < nms_dist_sq);
            if !too_close {
                selected.push((cx, cy));
                if selected.len() >= 12 {
                    break;
                }
            }
        }

        let relocate_divider_search_y = (48.0 * (prior.eff_scale / 1.5).max(0.5)).max(28.0);
        for (cx, cy) in selected {
            let base_cal = WindowCalibration {
                origin_x: cx.clamp(0.0, (fw as f32 - win_w).max(0.0)),
                origin_y: cy.clamp(0.0, (fh as f32 - win_h).max(0.0)),
                eff_scale: prior.eff_scale,
                base_width: prior.base_width,
                base_height: prior.base_height,
            };
            if let Some((aligned_cal, div_score)) =
                refine_origin_via_divider(frame, &base_cal, relocate_divider_search_y)
                && let Some(fields) =
                    self.read_core_fields_at(frame, &aligned_cal, div_score, polarity)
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
    identity_score: f32,
    negative_margin: f32,
    structure_score: f32,
}

#[inline]
fn rgb_luma(r: u8, g: u8, b: u8) -> f32 {
    0.299 * f32::from(r) + 0.587 * f32::from(g) + 0.114 * f32::from(b)
}

/// 基于 L1 `D4` 无极性 1D 垂直 Top-Hat + Black-Hat 对 `Synthesis` 水平分割线做 1px 级纵/横向精对准。
/// 统一兼容全部 8 套官方主题（暗浮雕 / 浅底暗线 / 经典白线 / 透明高饱和彩线），无需任何主题分支。
fn refine_origin_via_divider(
    frame: &RgbaImage,
    cal: &WindowCalibration,
    search_y_px: f32,
) -> Option<(WindowCalibration, f32)> {
    let (fw, fh) = frame.dimensions();
    let win_w = cal.base_width * cal.eff_scale;
    let win_h = cal.base_height * cal.eff_scale;
    if win_w < 120.0 || win_h < 90.0 {
        return None;
    }

    let half_k = (2.5 * cal.eff_scale).round().clamp(2.0, 5.0) as usize;
    let pad_y = (half_k as i32) + 1;

    let exp_div_y = cal.origin_y + DIVIDER_NORM_Y * win_h;
    let y_min = (exp_div_y - search_y_px).floor().max(pad_y as f32) as u32;
    let y_max = (exp_div_y + search_y_px)
        .ceil()
        .min((fh as i32 - 1 - pad_y).max(0) as f32) as u32;
    if y_max <= y_min {
        return None;
    }

    // 采样窗口中段 [0.16..0.84]，容忍 ±30px 水平偏差仍落在分割线内
    let sx0 = (cal.origin_x + win_w * 0.16)
        .round()
        .clamp(0.0, fw.saturating_sub(1) as f32) as u32;
    let sx1 = (cal.origin_x + win_w * 0.84)
        .round()
        .clamp(0.0, fw.saturating_sub(1) as f32) as u32;
    if sx1 <= sx0 + 32 {
        return None;
    }

    let min_energy = if cal.eff_scale <= 1.15 { 14.0 } else { 18.0 };
    let min_cov = if cal.eff_scale <= 1.15 { 0.60 } else { 0.65 };
    let line =
        detect_structural_line_1d(frame, sx0, sx1, y_min, y_max, half_k, min_energy, min_cov)?;

    let div_y = line.y;
    let refined_origin_y = div_y as f32 - DIVIDER_NORM_Y * win_h;

    // 横向精对准：用相同的 D4 无极性形态学能量从中心向左右追踪端点
    let mid_x = (cal.origin_x + 0.50 * win_w)
        .round()
        .clamp(0.0, fw.saturating_sub(1) as f32) as i32;
    let max_half = (win_w * 0.95).ceil() as i32;
    let edge_min_e = (line.peak_energy * 0.38).max(10.0);
    let (x_left, x_right) =
        trace_structural_line_x_span(frame, div_y, mid_x, half_k, edge_min_e, max_half);

    let measured_w = (x_right - x_left + 1) as f32;
    let expected_w = DIVIDER_NORM_W * win_w;
    let refined_origin_x = if measured_w >= expected_w * 0.86 && measured_w <= expected_w * 1.06 {
        let div_cx = 0.5 * (x_left + x_right) as f32;
        div_cx - DIVIDER_NORM_CX * win_w
    } else {
        cal.origin_x
    };

    let struct_score = ((line.peak_energy / 42.0).clamp(0.3, 1.0) * 0.45
        + line.coverage * 0.30
        + line.coherence * 0.25)
        .clamp(0.0, 1.0);

    Some((
        WindowCalibration {
            origin_x: refined_origin_x,
            origin_y: refined_origin_y,
            ..*cal
        },
        struct_score,
    ))
}

/// 在给定逻辑矩形 `(lx, ly, lw, lh)` 上提取 L1 面板文字并与原生 `ChnAXIS` 模板计算 ZNCC。
fn score_logical_label_zncc(
    frame: &RgbaImage,
    cal: &WindowCalibration,
    logical: (f32, f32, f32, f32),
    tmpl: &TextTemplate,
    polarity: TextPolarity,
) -> Option<f32> {
    let (fw, fh) = frame.dimensions();
    let (lx, ly, lw, lh) = logical;
    let rect = PixelRect::new(
        cal.origin_x + lx * cal.eff_scale,
        cal.origin_y + ly * cal.eff_scale,
        lw * cal.eff_scale,
        lh * cal.eff_scale,
    )
    .clamp_to_frame(fw, fh);
    let roi = crop_rect(frame, rect)?;
    let crop = extract_panel_text_crop(&roi, polarity)?;
    if crop.height < 5 {
        return None;
    }
    let obs_ar = crop.aspect_ratio();
    let ar_diff = (obs_ar - tmpl.aspect_ratio).abs();
    if ar_diff > (tmpl.aspect_ratio * 0.55).max(1.1) {
        return None;
    }
    let obs_vec = resample_bilinear(
        &crop.pixels,
        crop.width,
        crop.height,
        tmpl.width,
        tmpl.height,
    );
    Some(best_shift_zncc(
        &obs_vec,
        &tmpl.norm_pixels,
        tmpl.width,
        tmpl.height,
    ))
}

/// `Synthesis` 正身份门控：
/// 1. 验证至少 **2 处** `Synthesis` 独有中文字段标签（`"耐久"` / `"状态"` / `"进展"` / `"品质"` / `"工次"`），
///    彻底杜绝制作笔记（如 `WKSRecipeNotebook` 含 `8/20`、`6/44` 分数文本）或任意暗窗被误判成合成窗；
/// 2. 负词表核查顶部左上标题区，命中 `"宇宙制作笔记"` / `"制作笔记"` / `"探索任务"` / `"角色"` / `"采集笔记"` 时直接拒收。
fn verify_synthesis_identity(
    frame: &RgbaImage,
    cal: &WindowCalibration,
    rois: &SynthesisWindowRois,
    tmpls: &SynthesisIdentityTemplates,
    polarity: TextPolarity,
    precomputed_pq: Option<(f32, f32)>,
) -> Option<IdentityEvidence> {
    let is_normal_hq = (rois.progress.y - SynthesisWindowRois::default().progress.y).abs() > 0.010;
    let prog_y = if is_normal_hq { 67.0 } else { 59.0 };
    let qual_y = if is_normal_hq { 107.0 } else { 99.0 };

    let mut matched = 0usize;
    let mut sum_pos = 0.0f32;
    let mut best_pos = 0.0f32;

    if let Some((sp, sq)) = precomputed_pq {
        if sp >= 0.50 {
            matched += 1;
            sum_pos += sp;
            best_pos = best_pos.max(sp);
        }
        if sq >= 0.50 {
            matched += 1;
            sum_pos += sq;
            best_pos = best_pos.max(sq);
        }
    }

    // Fast path: if both "进展" and "品质" already passed with high confidence (>= 0.62),
    // skip extra 2D-median crops for "耐久"/"状态"/"工次" to keep steady-state latency < 6 ms!
    type LabelProbe<'a> = ((f32, f32, f32, f32), &'a TextTemplate);
    let extra_probes: &[LabelProbe<'_>] = if precomputed_pq.is_some() {
        &[
            ((10.0, 65.0, 56.0, 23.0), &tmpls.lbl_durability),
            ((10.0, 134.0, 56.0, 23.0), &tmpls.lbl_condition),
            ((330.0, 36.0, 66.0, 20.0), &tmpls.lbl_step),
        ]
    } else {
        &[
            ((10.0, 65.0, 56.0, 23.0), &tmpls.lbl_durability),
            ((10.0, 134.0, 56.0, 23.0), &tmpls.lbl_condition),
            ((128.0, prog_y - 2.0, 56.0, 23.0), &tmpls.lbl_progress),
            ((128.0, qual_y - 2.0, 56.0, 23.0), &tmpls.lbl_quality),
            ((330.0, 36.0, 66.0, 20.0), &tmpls.lbl_step),
        ]
    };

    if matched < 2 || (sum_pos / matched.max(1) as f32) < 0.62 {
        for &(rect_l, tmpl) in extra_probes {
            if let Some(sc) = score_logical_label_zncc(frame, cal, rect_l, tmpl, polarity)
                && sc >= 0.50
            {
                matched += 1;
                sum_pos += sc;
                best_pos = best_pos.max(sc);
                if matched >= 2 && (sum_pos / matched as f32) >= 0.68 {
                    break;
                }
            }
        }
    }
    if matched < 2 {
        return None;
    }
    let identity_score = (sum_pos / matched as f32).clamp(0.0, 1.0);

    // Check top-left header against negative confusable window titles
    let mut best_neg = 0.0f32;
    let (fw, fh) = frame.dimensions();
    let hdr_rect = PixelRect::new(
        cal.origin_x + 8.0 * cal.eff_scale,
        cal.origin_y + 4.0 * cal.eff_scale,
        165.0 * cal.eff_scale,
        34.0 * cal.eff_scale,
    )
    .clamp_to_frame(fw, fh);
    if let Some(hdr_roi) = crop_rect(frame, hdr_rect)
        && let Some(hdr_crop) = extract_panel_text_crop(&hdr_roi, polarity)
        && hdr_crop.height >= 6
    {
        for neg_tmpl in &tmpls.neg_titles {
            let ar_diff = (hdr_crop.aspect_ratio() - neg_tmpl.aspect_ratio).abs();
            if ar_diff <= (neg_tmpl.aspect_ratio * 0.45).max(1.2) {
                let obs_vec = resample_bilinear(
                    &hdr_crop.pixels,
                    hdr_crop.width,
                    hdr_crop.height,
                    neg_tmpl.width,
                    neg_tmpl.height,
                );
                let s = best_shift_zncc(
                    &obs_vec,
                    &neg_tmpl.norm_pixels,
                    neg_tmpl.width,
                    neg_tmpl.height,
                );
                if s > best_neg {
                    best_neg = s;
                }
            }
        }
    }

    if best_neg >= 0.60 && best_neg > identity_score - 0.05 {
        return None;
    }
    let negative_margin = (identity_score - best_neg).clamp(0.0, 1.0);
    Some(IdentityEvidence {
        identity_score,
        negative_margin,
    })
}

/// 主题无关版式判别（收藏品 vs 普通 HQ），并复用 `"进展"`/`"品质"` 得分供正身份门控零重复开销。
fn resolve_effective_rois_with_scores(
    frame: &RgbaImage,
    syn_cal: &WindowCalibration,
    base_rois: SynthesisWindowRois,
    polarity: TextPolarity,
) -> (SynthesisWindowRois, Option<(f32, f32)>) {
    let win_w = syn_cal.base_width * syn_cal.eff_scale;
    let win_h = syn_cal.base_height * syn_cal.eff_scale;
    if win_w < 120.0 || win_h < 90.0 {
        return (base_rois, None);
    }

    // 信号 1（全 8 主题零分支）：比对 `"进展"` / `"品质"` 中文标签落在普通 HQ 位还是收藏品位
    if let Some(tmpls) = shared_synth_identity() {
        let score_pair = |py: f32, qy: f32| -> (f32, f32) {
            let sp = score_logical_label_zncc(
                frame,
                syn_cal,
                (128.0, py - 1.0, 52.0, 19.0),
                &tmpls.lbl_progress,
                polarity,
            )
            .unwrap_or(0.0)
            .max(0.0);
            let sq = score_logical_label_zncc(
                frame,
                syn_cal,
                (128.0, qy - 1.0, 52.0, 19.0),
                &tmpls.lbl_quality,
                polarity,
            )
            .unwrap_or(0.0)
            .max(0.0);
            (sp, sq)
        };

        let (nor_p, nor_q) = score_pair(67.0, 107.0);
        let nor_label_score = nor_p + nor_q;
        // Fast path: if Normal HQ hits >= 1.38 (both labels >= ~0.69), skip Collectable probe!
        if nor_label_score >= 1.38 && nor_p >= 0.62 && nor_q >= 0.62 {
            return (base_rois.with_normal_hq_offset(), Some((nor_p, nor_q)));
        }

        let (col_p, col_q) = score_pair(59.0, 99.0);
        let col_label_score = col_p + col_q;
        if nor_label_score >= 0.85 && nor_label_score > col_label_score + 0.12 {
            return (base_rois.with_normal_hq_offset(), Some((nor_p, nor_q)));
        }
        if col_label_score >= 0.85 && col_label_score > nor_label_score + 0.12 {
            return (base_rois, Some((col_p, col_q)));
        }
    }

    // 信号 2（离线无字体测试兜底）：对比收藏品位与普通 HQ 位下 `进展`/`品质` 数字的垂直居中与 OCR 置信度
    let normal_rois = base_rois.with_normal_hq_offset();
    let score_col = score_pq_roi_alignment(frame, syn_cal, &base_rois, polarity);
    let score_nor = score_pq_roi_alignment(frame, syn_cal, &normal_rois, polarity);
    if score_nor > score_col + 0.15 {
        (normal_rois, None)
    } else {
        (base_rois, None)
    }
}

/// 评估候选 `SynthesisWindowRois` 在当前帧上对 `进展`/`品质` 数字串的垂直贴合质量
/// （重罚上下边缘触边截断，奖励完整分数识别与垂直居中）。
fn score_pq_roi_alignment(
    frame: &RgbaImage,
    syn_cal: &WindowCalibration,
    rois: &SynthesisWindowRois,
    polarity: TextPolarity,
) -> f32 {
    let (fw, fh) = frame.dimensions();
    let mode = DigitReadMode::Panel(polarity);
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
        if let Some(res) = read_fraction_with_family(&crop, mode, DigitFontFamily::Condensed)
            && res.pair.max > 0
            && res.pair.max <= 200_000
        {
            total += 1.0 + res.confidence.clamp(0.0, 1.0) * 0.5;
        }
        let Some(mask) = binarize_roi(&crop, mode) else {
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

/// 基于 L1 `B1`（2× 降采样 2D 局部中值色差）检测制作窗口下半区 Buff 列表面板是否肉眼可见为空。
fn detect_buff_panel_empty(frame: &RgbaImage, syn_cal: &WindowCalibration) -> Option<bool> {
    let (fw, fh) = frame.dimensions();
    let rect =
        syn_cal.to_clamped_pixel_rect(crate::NormalizedRect::new(0.03, 0.51, 0.94, 0.28), fw, fh);
    let diff = detect_empty_panel_median_diff(frame, rect, 34.0)?;
    if diff.active_ratio < 0.0025 {
        Some(true)
    } else if diff.active_ratio >= 0.006 {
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
/// 全 8 主题统一物理判据：
/// - 采样紧邻方块槽正下方的左栏干净面板底色 `bg_rgb`；
/// - 全部 8 套主题的空槽底（`c1013 N4`）均暗于或等于面板底色且色度/亮度远低于点亮块，
///   而点亮耐久块（`c1013 N3` + 蓝/黄/红 `AddRGB`）具备极高 `max_c` 与相对空槽/底色的显著正向色差。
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

    // Sample clean panel background just below `bar_rect` (above "状态" label) to detect light/colored themes
    let (fw, fh) = frame.dimensions();
    let bg_rgb = {
        let bx0 = bar_rect.x.round().clamp(0.0, fw.saturating_sub(1) as f32) as u32;
        let bx1 = (bar_rect.x + bar_rect.width)
            .round()
            .clamp((bx0 + 1) as f32, fw as f32) as u32;
        let by0 = (bar_rect.y + bar_rect.height + 2.0)
            .round()
            .clamp(0.0, fh.saturating_sub(1) as f32) as u32;
        let by1 = (by0 + 4).min(fh);
        let mut rs = Vec::new();
        let mut gs = Vec::new();
        let mut bs = Vec::new();
        for y in by0..by1 {
            for x in (bx0..bx1).step_by(2) {
                let p = frame.get_pixel(x, y);
                rs.push(p[0]);
                gs.push(p[1]);
                bs.push(p[2]);
            }
        }
        if rs.len() >= 8 {
            let mid = rs.len() / 2;
            Some([
                f32::from(*rs.select_nth_unstable(mid).1),
                f32::from(*gs.select_nth_unstable(mid).1),
                f32::from(*bs.select_nth_unstable(mid).1),
            ])
        } else {
            None
        }
    };

    let sample_half = |cx_logic: f32| -> Option<[f32; 3]> {
        let cx = ((cx_logic / 105.0) * w as f32).round() as i32;
        if cx < 0 || cx >= w as i32 {
            return None;
        }
        let x0 = (cx - r_x).max(0) as u32;
        let x1 = (cx + r_x).min(w as i32 - 1) as u32;
        let mut r_sum = 0.0f32;
        let mut g_sum = 0.0f32;
        let mut b_sum = 0.0f32;
        let mut cnt = 0.0f32;
        for ny in y0..y1 {
            for nx in x0..=x1 {
                let p = crop.get_pixel(nx, ny);
                r_sum += f32::from(p[0]);
                g_sum += f32::from(p[1]);
                b_sum += f32::from(p[2]);
                cnt += 1.0;
            }
        }
        (cnt > 0.0).then_some([r_sum / cnt, g_sum / cnt, b_sum / cnt])
    };

    let mut pairs = [([0.0f32; 3], [0.0f32; 3]); 8];
    let mut sampled_slots = 0usize;
    for (i, slot) in pairs.iter_mut().enumerate() {
        let base = i as f32 * 13.0;
        let Some(vl) = sample_half(4.0 + base) else {
            break;
        };
        let Some(vr) = sample_half(10.0 + base) else {
            break;
        };
        *slot = (vl, vr);
        sampled_slots += 1;
    }
    if sampled_slots == 0 {
        return None;
    }

    let is_half_lit = |rgb: [f32; 3]| -> bool {
        let max_c = rgb[0].max(rgb[1]).max(rgb[2]);
        let min_c = rgb[0].min(rgb[1]).min(rgb[2]);
        let chroma = max_c - min_c;
        if max_c < 130.0 {
            return false;
        }
        // Standard FFXIV lit blocks (Blue [118,218,255], Amber [255,218,118], Red [255,168,168])
        // always have max_c >= 210, G >= 135, chroma >= 65; dark-theme synthetic blocks may have lower max_c (~140..200).
        if let Some(bg) = bg_rgb {
            let bg_max = bg[0].max(bg[1]).max(bg[2]);
            let pos_above_bg = (rgb[0] - bg[0])
                .max(rgb[1] - bg[1])
                .max(rgb[2] - bg[2])
                .max(0.0);
            let l_inf_bg = (rgb[0] - bg[0])
                .abs()
                .max((rgb[1] - bg[1]).abs())
                .max((rgb[2] - bg[2]).abs());
            if bg_max >= 135.0 {
                // Light / bright colored panel (T1, T4, T7): empty recessed slots are darker than panel bg
                // and lack the vivid cyan/amber/red fill (`max_c >= 210 && chroma >= 55 && G >= 135`).
                let is_vivid_fill = max_c >= 205.0 && chroma >= 52.0 && rgb[1] >= 130.0;
                is_vivid_fill && (pos_above_bg >= 12.0 || l_inf_bg >= 55.0)
            } else {
                // Dark or classic blue panel (T0, T2, T3, T5, T6): lit block rises sharply above panel bg
                max_c >= 130.0 && pos_above_bg >= 42.0
            }
        } else {
            max_c >= 130.0 && (chroma >= 45.0 || max_c >= 195.0)
        }
    };

    let mut dur = 0u16;
    for &(vl, vr) in &pairs[..sampled_slots] {
        let l_lit = is_half_lit(vl);
        let r_lit = is_half_lit(vr);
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
