use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use ffprofile::{AddonGeometryProjector, FfxivProfileSnapshot, GeometryCalibration, PixelRect};
use image::{RgbaImage, imageops};
use serde::{Deserialize, Serialize};

use crate::calibration::{AnchorPrior, CharacterWindowRois, NormalizedRect, WindowCalibration};
use crate::digit_ocr::{DigitFontFamily, DigitReadMode, read_uint_with_family};
use crate::reader::{CoarseFrameSignature, DEFAULT_RELOCATE_COOLDOWN};
use crate::text_match::{
    best_shift_zncc, rasterize_text_template, resample_bilinear, shared_cjk_font,
};

/// `Character`（角色「状态参数」页）单帧三围读取结果
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CharacterStatsReading {
    /// 是否确认角色窗口处于开启状态且位于「状态参数」页（生产职业三围可见）
    pub window_open: bool,
    /// 作业精度（如 `5634`）
    pub craftsmanship: Option<u16>,
    /// 加工精度（如 `5629`）
    pub control: Option<u16>,
    /// 最大制作力 CP（如 `764`，取自「制作力」条下方上限数字）
    pub max_cp: Option<u16>,
    /// 综合 OCR 置信度
    pub confidence: f32,
    /// 若角色页被拖动未落盘，自动定位到的偏移 `(dx, dy)`
    pub relocation_offset: (f32, f32),
    /// 读取耗时（毫秒）
    pub elapsed_ms: f32,
}

impl Default for CharacterStatsReading {
    fn default() -> Self {
        Self {
            window_open: false,
            craftsmanship: None,
            control: None,
            max_cp: None,
            confidence: 0.0,
            relocation_offset: (0.0, 0.0),
            elapsed_ms: 0.0,
        }
    }
}

#[derive(Debug, Default, Clone, Copy)]
struct CharRelocateThrottleState {
    last_window_open: bool,
    last_relocate_miss_at: Option<Instant>,
    last_relocate_miss_sig: Option<CoarseFrameSignature>,
    relocate_scans: u64,
}

/// FF14 `Character` 角色窗口「状态参数」页无头三围读取器
#[derive(Debug)]
pub struct CharacterStatsReader {
    pub rois: CharacterWindowRois,
    /// 若先验框未命中（如刚拖动角色窗未落盘 `ADDON.DAT`），是否尝试轻量重定位（默认开启）
    pub auto_relocate: bool,
    /// 角色窗未打开时全屏重定位的最小冷却间隔（默认 1.5s）
    relocate_cooldown: Duration,
    /// 空闲态全屏重定位节流态（与 `SynthesisFrameReader` 对称）
    relocate_throttle: Mutex<CharRelocateThrottleState>,
}

impl Default for CharacterStatsReader {
    fn default() -> Self {
        Self {
            rois: CharacterWindowRois::default(),
            auto_relocate: true,
            relocate_cooldown: DEFAULT_RELOCATE_COOLDOWN,
            relocate_throttle: Mutex::new(CharRelocateThrottleState::default()),
        }
    }
}

impl Clone for CharacterStatsReader {
    fn clone(&self) -> Self {
        let cached = self
            .relocate_throttle
            .lock()
            .ok()
            .map(|g| *g)
            .unwrap_or_default();
        Self {
            rois: self.rois,
            auto_relocate: self.auto_relocate,
            relocate_cooldown: self.relocate_cooldown,
            relocate_throttle: Mutex::new(cached),
        }
    }
}

impl CharacterStatsReader {
    pub fn with_auto_relocate(mut self, enabled: bool) -> Self {
        self.auto_relocate = enabled;
        self
    }

    /// 自定义空闲态全屏重定位冷却间隔（设为 `Duration::ZERO` 可关闭节流）
    pub fn with_relocate_cooldown(mut self, cooldown: Duration) -> Self {
        self.relocate_cooldown = cooldown;
        self
    }

    pub fn relocate_cooldown(&self) -> Duration {
        self.relocate_cooldown
    }

    /// 清空空闲态重定位冷却与静态帧签名，使下一帧未命中先验框时立即执行全屏扫描
    pub fn reset_relocate_throttle(&self) {
        if let Ok(mut g) = self.relocate_throttle.lock() {
            g.last_window_open = false;
            g.last_relocate_miss_at = None;
            g.last_relocate_miss_sig = None;
        }
    }

    /// 累计实际执行全屏 `relocate_and_read()` 的次数（供性能诊断与回归单测观测）
    pub fn relocate_scan_count(&self) -> u64 {
        self.relocate_throttle
            .lock()
            .ok()
            .map(|g| g.relocate_scans)
            .unwrap_or(0)
    }

    fn record_window_open(&self) {
        if let Ok(mut g) = self.relocate_throttle.lock() {
            g.last_window_open = true;
            g.last_relocate_miss_at = None;
            g.last_relocate_miss_sig = None;
        }
    }

    fn should_attempt_relocate(&self, now: Instant, sig: CoarseFrameSignature) -> bool {
        if self.relocate_cooldown.is_zero() {
            return true;
        }
        let Ok(g) = self.relocate_throttle.lock() else {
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
        if let Ok(mut g) = self.relocate_throttle.lock() {
            g.relocate_scans = g.relocate_scans.saturating_add(1);
        }
    }

    fn record_relocate_miss(&self, now: Instant, sig: CoarseFrameSignature) {
        if let Ok(mut g) = self.relocate_throttle.lock() {
            g.last_window_open = false;
            g.last_relocate_miss_at = Some(now);
            g.last_relocate_miss_sig = Some(sig);
        }
    }

    fn record_window_closed(&self) {
        if let Ok(mut g) = self.relocate_throttle.lock() {
            g.last_window_open = false;
        }
    }
    /// 从抓帧图像与 `ADDON.DAT` 快照投影 `Character` 并读取生产三围
    pub fn read_frame(
        &self,
        frame: &RgbaImage,
        snapshot: &FfxivProfileSnapshot,
        calibration: GeometryCalibration,
    ) -> CharacterStatsReading {
        self.read_frame_with_scale(frame, snapshot, calibration, 1.0)
    }

    /// 使用显式 `buffer_to_game_scale` 投影 `Character` 并读取生产三围
    pub fn read_frame_with_scale(
        &self,
        frame: &RgbaImage,
        snapshot: &FfxivProfileSnapshot,
        calibration: GeometryCalibration,
        buffer_to_game_scale: f32,
    ) -> CharacterStatsReading {
        let Some(entry) = snapshot.addon.character_window() else {
            return CharacterStatsReading::default();
        };
        let projector = AddonGeometryProjector::new(
            &snapshot.addon,
            &snapshot.cfg,
            frame.dimensions(),
            calibration,
        )
        .with_buffer_to_game_scale(buffer_to_game_scale);
        let char_cal = WindowCalibration::from_prior(AnchorPrior {
            projected_window: projector.project_entry(entry),
            base_width: f32::from(entry.width).max(1.0),
            base_height: f32::from(entry.height).max(1.0),
        });
        self.read_calibrated(frame, &char_cal)
    }

    /// 使用显式 `Character` 窗口标定读取三围（支持轻量容错微移与全帧兜底重定位）
    pub fn read_calibrated(
        &self,
        frame: &RgbaImage,
        char_cal: &WindowCalibration,
    ) -> CharacterStatsReading {
        let start = Instant::now();

        // 1. 优先在 `ADDON.DAT` 先验框及 ±6px 微移处直接校验读取
        const LOCAL_PROBES: &[(f32, f32)] =
            &[(0.0, 0.0), (0.0, -4.0), (0.0, 4.0), (-4.0, 0.0), (4.0, 0.0)];
        for &(dx, dy) in LOCAL_PROBES {
            let shifted = shift_cal(char_cal, dx, dy);
            if let Some(mut res) = self.try_read_at(frame, &shifted, (dx, dy)) {
                self.record_window_open();
                res.elapsed_ms = start.elapsed().as_secs_f32() * 1000.0;
                return res;
            }
        }

        // 2. 若用户刚拖动角色窗未落盘 `ADDON.DAT`，带 1.5s 冷却 + 静态帧粗亮度签名跳过执行全屏重定位
        //    （首次调用、显式重置后及 `window_open: true -> false` 跃迁瞬间立即放行）
        if self.auto_relocate {
            let cur_sig = CoarseFrameSignature::from_rgba(frame);
            let now = Instant::now();
            if self.should_attempt_relocate(now, cur_sig) {
                self.record_relocate_scan_started();
                if let Some(mut res) = self.relocate_and_read(frame, char_cal) {
                    self.record_window_open();
                    res.elapsed_ms = start.elapsed().as_secs_f32() * 1000.0;
                    return res;
                }
                self.record_relocate_miss(now, cur_sig);
            } else {
                self.record_window_closed();
            }
        } else {
            self.record_window_closed();
        }

        CharacterStatsReading {
            elapsed_ms: start.elapsed().as_secs_f32() * 1000.0,
            ..CharacterStatsReading::default()
        }
    }

    fn try_read_at(
        &self,
        frame: &RgbaImage,
        cal: &WindowCalibration,
        offset: (f32, f32),
    ) -> Option<CharacterStatsReading> {
        let (fw, fh) = frame.dimensions();
        // 1. 校验左侧「状态参数」深灰底色面板特征
        if !verify_dark_panel(frame, cal, self.rois.panel_body) {
            return None;
        }
        // 2. 校验「状态参数」标签页金色激活指示角标（拒绝停留在「个人信息 / 职业&特职」页）
        if !verify_stats_tab_gold_indicator(frame, cal, self.rois.stats_tab_indicator) {
            return None;
        }
        // 3. 校验「制作力」紫色进度条存在（拒绝非生产职业或其它窗口）
        if !verify_purple_cp_bar(frame, cal, self.rois.cp_bar) {
            return None;
        }
        // 4. 校验「作业精度」「加工精度」中文标签（有 CJK 字体时强校验，拒绝战斗/采集职业）
        if !verify_craft_stat_labels(frame, cal, &self.rois) {
            return None;
        }

        // 5. 分别用 `digit_ocr` 读出 `craftsmanship`、`control`、`max_cp`
        let craft_crop = crop_rect(
            frame,
            cal.to_clamped_pixel_rect(self.rois.craftsmanship, fw, fh),
        )?;
        let ctrl_crop = crop_rect(frame, cal.to_clamped_pixel_rect(self.rois.control, fw, fh))?;
        let cp_crop = crop_rect(frame, cal.to_clamped_pixel_rect(self.rois.max_cp, fw, fh))?;

        let craft = read_uint_with_family(
            &craft_crop,
            DigitReadMode::DarkPanel,
            DigitFontFamily::Regular,
        )?;
        let ctrl = read_uint_with_family(
            &ctrl_crop,
            DigitReadMode::DarkPanel,
            DigitFontFamily::Regular,
        )?;
        let cp =
            read_uint_with_family(&cp_crop, DigitReadMode::DarkPanel, DigitFontFamily::Regular)?;
        let (craft_val, craft_conf) = (craft.value, craft.confidence);
        let (ctrl_val, ctrl_conf) = (ctrl.value, ctrl.confidence);
        let (cp_val, cp_conf) = (cp.value, cp.confidence);

        if !(1..=15_000).contains(&craft_val)
            || !(1..=15_000).contains(&ctrl_val)
            || !(100..=2_000).contains(&cp_val)
        {
            return None;
        }

        let confidence = ((craft_conf + ctrl_conf + cp_conf) / 3.0).clamp(0.0, 1.0);
        Some(CharacterStatsReading {
            window_open: true,
            craftsmanship: Some(craft_val as u16),
            control: Some(ctrl_val as u16),
            max_cp: Some(cp_val as u16),
            confidence,
            relocation_offset: offset,
            elapsed_ms: 0.0,
        })
    }

    fn relocate_and_read(
        &self,
        frame: &RgbaImage,
        prior: &WindowCalibration,
    ) -> Option<CharacterStatsReading> {
        let (fw, fh) = frame.dimensions();
        let win_w = prior.base_width * prior.eff_scale;
        let win_h = prior.base_height * prior.eff_scale;
        if win_w < 200.0 || win_h < 200.0 || win_w > fw as f32 * 1.05 || win_h > fh as f32 * 1.05 {
            return None;
        }

        // 搜索紫色 CP 条的水平高亮线段（制作力条在全屏中极稀少且颜色非常独特），反推 Character 左上角
        let step_x = 4usize;
        let step_y = 2usize;
        let bar_cx_norm = self.rois.cp_bar.x + self.rois.cp_bar.width * 0.5;
        let bar_cy_norm = self.rois.cp_bar.y + self.rois.cp_bar.height * 0.5;
        let min_purple_run =
            ((self.rois.cp_bar.width * win_w) * 0.30 / step_x as f32).max(4.0) as usize;

        let mut candidates: Vec<(f32, f32)> = Vec::new();
        for y in (0..fh as usize).step_by(step_y) {
            let mut run = 0usize;
            let mut run_start = 0usize;
            for x in (0..fw as usize).step_by(step_x) {
                let px = frame.get_pixel(x as u32, y as u32);
                if is_purple_cp_bar_pixel(px[0], px[1], px[2]) {
                    if run == 0 {
                        run_start = x;
                    }
                    run += 1;
                } else {
                    if run >= min_purple_run {
                        let run_end = x.saturating_sub(step_x);
                        let mid_x = (run_start + run_end) as f32 * 0.5;
                        let est_oy = y as f32 - bar_cy_norm * win_h;
                        // 同时尝试左端对齐（兼容非满 CP 条）与中心对齐
                        for est_ox in [
                            run_start as f32 - self.rois.cp_bar.x * win_w,
                            mid_x - bar_cx_norm * win_w,
                        ] {
                            if est_ox >= -20.0
                                && est_oy >= -20.0
                                && est_ox + win_w * 0.54 <= fw as f32 + 20.0
                                && est_oy + win_h * 0.70 <= fh as f32 + 20.0
                            {
                                let ox = est_ox.max(0.0);
                                let oy = est_oy.max(0.0);
                                let duplicate = candidates.iter().any(|&(cx, cy)| {
                                    (cx - ox).abs() < 24.0 && (cy - oy).abs() < 24.0
                                });
                                if !duplicate {
                                    let probe_cal = WindowCalibration {
                                        origin_x: ox,
                                        origin_y: oy,
                                        ..*prior
                                    };
                                    if verify_dark_panel(frame, &probe_cal, self.rois.panel_body) {
                                        candidates.push((ox, oy));
                                        if candidates.len() >= 12 {
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    run = 0;
                }
            }
            if candidates.len() >= 12 {
                break;
            }
        }

        const FINE_PROBES: &[(f32, f32)] = &[
            (0.0, 0.0),
            (0.0, -4.0),
            (0.0, 4.0),
            (-6.0, 0.0),
            (6.0, 0.0),
            (-12.0, 0.0),
            (12.0, 0.0),
            (0.0, -8.0),
            (0.0, 8.0),
        ];
        for (cx, cy) in candidates {
            for &(fx, fy) in FINE_PROBES {
                let ox = (cx + fx).max(0.0);
                let oy = (cy + fy).max(0.0);
                let cand_cal = WindowCalibration {
                    origin_x: ox,
                    origin_y: oy,
                    ..*prior
                };
                let off = (ox - prior.origin_x, oy - prior.origin_y);
                if let Some(res) = self.try_read_at(frame, &cand_cal, off) {
                    return Some(res);
                }
            }
        }
        None
    }
}

struct StatLabelTemplates {
    craftsmanship: Vec<f32>,
    control: Vec<f32>,
    width: usize,
    height: usize,
}

static STAT_LABEL_TEMPLATES: OnceLock<Option<StatLabelTemplates>> = OnceLock::new();

fn get_stat_label_templates() -> Option<&'static StatLabelTemplates> {
    STAT_LABEL_TEMPLATES
        .get_or_init(|| {
            let font = shared_cjk_font()?;
            let width = 64usize;
            let height = 16usize;
            let craftsmanship = rasterize_text_template(font, "作业精度", width, height)?;
            let control = rasterize_text_template(font, "加工精度", width, height)?;
            Some(StatLabelTemplates {
                craftsmanship,
                control,
                width,
                height,
            })
        })
        .as_ref()
}

fn verify_craft_stat_labels(
    frame: &RgbaImage,
    cal: &WindowCalibration,
    rois: &CharacterWindowRois,
) -> bool {
    let Some(tmpls) = get_stat_label_templates() else {
        // 无系统 CJK 字体时平滑降级，依赖暗灰面板 + 金色激活点 + 紫色制作力条 + 数字读数校验
        return true;
    };
    let (fw, fh) = frame.dimensions();
    let Some(c_crop) = crop_rect(
        frame,
        cal.to_clamped_pixel_rect(rois.craftsmanship_label, fw, fh),
    ) else {
        return false;
    };
    let Some(q_crop) = crop_rect(frame, cal.to_clamped_pixel_rect(rois.control_label, fw, fh))
    else {
        return false;
    };

    let s1 = match_dark_panel_cjk_label(&c_crop, &tmpls.craftsmanship, tmpls.width, tmpls.height);
    let s2 = match_dark_panel_cjk_label(&q_crop, &tmpls.control, tmpls.width, tmpls.height);
    s1 >= 0.42 && s2 >= 0.42
}

fn match_dark_panel_cjk_label(crop: &RgbaImage, tmpl_norm: &[f32], tw: usize, th: usize) -> f32 {
    let (w, h) = crop.dimensions();
    if w < 12 || h < 6 {
        return -1.0;
    }
    let wu = w as usize;
    let hu = h as usize;

    let mut lums = Vec::with_capacity(wu * hu);
    for px in crop.pixels() {
        lums.push(px[0].max(px[1]).max(px[2]));
    }
    let mut sorted = lums.clone();
    sorted.sort_unstable();
    let bg = f32::from(sorted[sorted.len() / 4]);
    let peak = f32::from(sorted[(sorted.len() * 98) / 100]);
    if peak - bg < 40.0 {
        return -1.0;
    }

    let thr = bg + (peak - bg) * 0.35;
    let mut min_x = wu;
    let mut max_x = 0usize;
    let mut min_y = hu;
    let mut max_y = 0usize;
    for y in 0..hu {
        for x in 0..wu {
            if f32::from(lums[y * wu + x]) >= thr {
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                min_y = min_y.min(y);
                max_y = max_y.max(y);
            }
        }
    }
    if min_x >= max_x || min_y >= max_y {
        return -1.0;
    }
    let bw = max_x - min_x + 1;
    let bh = max_y - min_y + 1;
    let ar = bw as f32 / bh.max(1) as f32;
    if !(2.6..=6.0).contains(&ar) {
        return -1.0;
    }

    let mut tight = vec![0.0f32; bw * bh];
    let denom = (peak - bg).max(1.0);
    for dy in 0..bh {
        for dx in 0..bw {
            let v =
                ((f32::from(lums[(min_y + dy) * wu + (min_x + dx)]) - bg) / denom).clamp(0.0, 1.0);
            tight[dy * bw + dx] = if v >= 0.20 { v } else { 0.0 };
        }
    }

    let resampled = resample_bilinear(&tight, bw, bh, tw, th);
    best_shift_zncc(&resampled, tmpl_norm, tw, th)
}

fn verify_dark_panel(frame: &RgbaImage, cal: &WindowCalibration, roi: NormalizedRect) -> bool {
    let (fw, fh) = frame.dimensions();
    let r = cal.to_clamped_pixel_rect(roi, fw, fh);
    let x0 = r.x.round().max(0.0) as u32;
    let y0 = r.y.round().max(0.0) as u32;
    let x1 = (r.x + r.width).round().min(fw as f32) as u32;
    let y1 = (r.y + r.height).round().min(fh as f32) as u32;
    if x1 <= x0 + 20 || y1 <= y0 + 20 {
        return false;
    }
    let mut total = 0u32;
    let mut dark_neutral = 0u32;
    for y in (y0..y1).step_by(4) {
        for x in (x0..x1).step_by(4) {
            let px = frame.get_pixel(x, y);
            let max_c = px[0].max(px[1]).max(px[2]);
            let min_c = px[0].min(px[1]).min(px[2]);
            total += 1;
            if (max_c - min_c) <= 24 && (18..=95).contains(&max_c) {
                dark_neutral += 1;
            }
        }
    }
    total > 0 && (dark_neutral as f32 / total as f32) >= 0.62
}

fn verify_stats_tab_gold_indicator(
    frame: &RgbaImage,
    cal: &WindowCalibration,
    roi: NormalizedRect,
) -> bool {
    let (fw, fh) = frame.dimensions();
    let Some(crop) = crop_rect(frame, cal.to_clamped_pixel_rect(roi, fw, fh)) else {
        return false;
    };
    let mut gold = 0u32;
    for px in crop.pixels() {
        if px[0] >= 165 && px[1] >= 110 && px[0] >= px[2].saturating_add(45) {
            gold += 1;
        }
    }
    gold >= 6
}

#[inline]
fn is_purple_cp_bar_pixel(r: u8, g: u8, b: u8) -> bool {
    r >= 100 && b >= 145 && b >= g.saturating_add(28) && r >= g.saturating_add(12)
}

fn verify_purple_cp_bar(frame: &RgbaImage, cal: &WindowCalibration, roi: NormalizedRect) -> bool {
    let (fw, fh) = frame.dimensions();
    let Some(crop) = crop_rect(frame, cal.to_clamped_pixel_rect(roi, fw, fh)) else {
        return false;
    };
    let mut total = 0u32;
    let mut purple = 0u32;
    for px in crop.pixels() {
        total += 1;
        if is_purple_cp_bar_pixel(px[0], px[1], px[2]) {
            purple += 1;
        }
    }
    total > 0 && (purple as f32 / total as f32) >= 0.12
}

#[inline]
fn shift_cal(cal: &WindowCalibration, dx: f32, dy: f32) -> WindowCalibration {
    WindowCalibration {
        origin_x: cal.origin_x + dx,
        origin_y: cal.origin_y + dy,
        ..*cal
    }
}

fn crop_rect(frame: &RgbaImage, rect: PixelRect) -> Option<RgbaImage> {
    let x = rect.x.round().max(0.0) as u32;
    let y = rect.y.round().max(0.0) as u32;
    let w = rect.width.round().max(0.0) as u32;
    let h = rect.height.round().max(0.0) as u32;
    let (fw, fh) = frame.dimensions();
    if x >= fw || y >= fh || w < 4 || h < 4 {
        return None;
    }
    let cw = w.min(fw - x);
    let ch = h.min(fh - y);
    if cw < 4 || ch < 4 {
        return None;
    }
    Some(imageops::crop_imm(frame, x, y, cw, ch).to_image())
}
