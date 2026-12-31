use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use craft_sim::DoHJob;
use ffprofile::{AddonGeometryProjector, FfxivProfileSnapshot, GeometryCalibration, PixelRect};
use image::{RgbaImage, imageops};
use serde::{Deserialize, Serialize};

use crate::calibration::{AnchorPrior, CharacterWindowRois, NormalizedRect, WindowCalibration};
use crate::digit_ocr::{DigitFontFamily, DigitReadMode, read_uint_with_family};
use crate::primitives::{
    PanelBgMode, TextPolarity, detect_structural_line_1d, extract_panel_text_foreground,
};
use crate::reader::{CoarseFrameSignature, DEFAULT_RELOCATE_COOLDOWN};
use crate::text_match::{
    FontGenCache, best_shift_zncc, rasterize_text_template, resample_bilinear,
};

/// `Character`（角色「状态参数」页）单帧职业、等级与三围读取结果
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CharacterStatsReading {
    /// 是否确认角色窗口处于开启状态且位于「状态参数」页（生产职业三围可见）
    pub window_open: bool,
    /// 从右侧角色区识别出的能工巧匠职业（非生产职业或区域不可见时为 `None`）
    #[serde(default)]
    pub job: Option<DoHJob>,
    /// 从右侧角色区识别出的当前职业等级（`1..=100`）
    #[serde(default)]
    pub level: Option<u8>,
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
            job: None,
            level: None,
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

/// FF14 `Character` 角色窗口「状态参数」页无头三围读取器（全 8 套官方主题兼容）
#[derive(Debug)]
pub struct CharacterStatsReader {
    pub rois: CharacterWindowRois,
    /// 若先验框未命中（如刚拖动角色窗未落盘 `ADDON.DAT`），是否尝试轻量重定位（默认开启）
    pub auto_relocate: bool,
    /// 可选 L1 1-bit 文字极性提示（默认 `AutoBlind` 全主题盲识别，`read_frame_with_scale` 自动从 `FFXIV.cfg` 推导）
    pub text_polarity: TextPolarity,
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
            text_polarity: TextPolarity::AutoBlind,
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
            text_polarity: self.text_polarity,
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

    pub fn with_text_polarity(mut self, polarity: TextPolarity) -> Self {
        self.text_polarity = polarity;
        self
    }

    pub fn set_text_polarity(&mut self, polarity: TextPolarity) {
        self.text_polarity = polarity;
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
        let eff_polarity = if self.text_polarity == TextPolarity::AutoBlind {
            TextPolarity::from_cfg_optional(&snapshot.cfg)
        } else {
            self.text_polarity
        };
        self.read_calibrated_with_polarity(frame, &char_cal, eff_polarity)
    }

    /// 使用显式 `Character` 窗口标定读取三围（支持轻量容错微移与全帧兜底重定位）
    pub fn read_calibrated(
        &self,
        frame: &RgbaImage,
        char_cal: &WindowCalibration,
    ) -> CharacterStatsReading {
        self.read_calibrated_with_polarity(frame, char_cal, self.text_polarity)
    }

    /// 使用显式 `Character` 窗口标定与 L1 1-bit 极性提示 [`TextPolarity`] 读取职业、等级与三围
    pub fn read_calibrated_with_polarity(
        &self,
        frame: &RgbaImage,
        char_cal: &WindowCalibration,
        polarity: TextPolarity,
    ) -> CharacterStatsReading {
        let start = Instant::now();

        // 1. 优先在 `ADDON.DAT` 先验框及 ±6px 微移处直接校验读取
        const LOCAL_PROBES: &[(f32, f32)] =
            &[(0.0, 0.0), (0.0, -4.0), (0.0, 4.0), (-4.0, 0.0), (4.0, 0.0)];
        for &(dx, dy) in LOCAL_PROBES {
            let shifted = shift_cal(char_cal, dx, dy);
            if let Some(mut res) = self.try_read_at(frame, &shifted, (dx, dy), polarity) {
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
                if let Some(mut res) = self.relocate_and_read(frame, char_cal, polarity) {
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
        polarity: TextPolarity,
    ) -> Option<CharacterStatsReading> {
        let (fw, fh) = frame.dimensions();
        // 1. 校验 `Character.uld` N8 顶部分割线 + `CharacterStatus.uld` N77/N30 横向分割线
        //    （纯 L1 `D4` 极性/主题无关结构门控，零主题分支，全 8 套深/浅/经典/透明主题统一）
        if !verify_character_structural_dividers(frame, cal, 4.5) {
            return None;
        }
        // 2. 校验「制作力」紫色进度条存在（`Character.tex part=45` 跨 8 主题逐像素恒定不透明紫，
        //    天然拒绝非生产职业或其它非属性页窗口）
        if !verify_purple_cp_bar(frame, cal, self.rois.cp_bar) {
            return None;
        }
        // 3. 校验「作业精度」「加工精度」中文标签（基于 L1 前景提取，严格 fail-closed，
        //    同时拒绝「个人信息 / 职业&特职」页与战斗/采集职业）
        if !verify_craft_stat_labels(frame, cal, &self.rois, polarity) {
            return None;
        }

        // 4. 分别用 `digit_ocr`（全 8 主题 L1 管线）读出 `craftsmanship`、`control`、`max_cp`
        let craft_crop = crop_rect(
            frame,
            cal.to_clamped_pixel_rect(self.rois.craftsmanship, fw, fh),
        )?;
        let ctrl_crop = crop_rect(frame, cal.to_clamped_pixel_rect(self.rois.control, fw, fh))?;
        let cp_crop = crop_rect(frame, cal.to_clamped_pixel_rect(self.rois.max_cp, fw, fh))?;

        let digit_mode = DigitReadMode::Panel(polarity);
        let craft = read_uint_with_family(&craft_crop, digit_mode, DigitFontFamily::Regular)?;
        let ctrl = read_uint_with_family(&ctrl_crop, digit_mode, DigitFontFamily::Regular)?;
        let cp = read_uint_with_family(&cp_crop, digit_mode, DigitFontFamily::Regular)?;
        let (craft_val, craft_conf) = (craft.value, craft.confidence);
        let (ctrl_val, ctrl_conf) = (ctrl.value, ctrl.confidence);
        let (cp_val, cp_conf) = (cp.value, cp.confidence);

        if !(1..=15_000).contains(&craft_val)
            || !(1..=15_000).contains(&ctrl_val)
            || !(100..=2_000).contains(&cp_val)
        {
            return None;
        }

        // 6. 读取右侧角色预览上方的当前职业名（N65）与当前职业等级（N64：`1..=100级`）
        let job = crop_rect(frame, cal.to_clamped_pixel_rect(self.rois.job_name, fw, fh))
            .and_then(|crop| read_character_job_name_with_polarity(&crop, polarity));
        let level = crop_rect(
            frame,
            cal.to_clamped_pixel_rect(self.rois.job_level, fw, fh),
        )
        .and_then(|crop| read_character_level_with_polarity(&crop, polarity));

        let confidence = ((craft_conf + ctrl_conf + cp_conf) / 3.0).clamp(0.0, 1.0);
        Some(CharacterStatsReading {
            window_open: true,
            job,
            level,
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
        polarity: TextPolarity,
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
                                    if verify_character_structural_dividers(frame, &probe_cal, 8.0)
                                    {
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
                if let Some(res) = self.try_read_at(frame, &cand_cal, off, polarity) {
                    return Some(res);
                }
            }
        }
        None
    }
}

struct JobNameTemplate {
    job: DoHJob,
    char_count: u8,
    width: usize,
    height: usize,
    norm_pixels: Vec<f32>,
}

struct JobNameTemplateBank {
    templates: Vec<JobNameTemplate>,
}

static JOB_NAME_TEMPLATE_BANK: FontGenCache<JobNameTemplateBank> = FontGenCache::new();

fn get_job_name_template_bank() -> Option<Arc<JobNameTemplateBank>> {
    JOB_NAME_TEMPLATE_BANK.get_or_build(|font| {
        let mut templates = Vec::with_capacity(DoHJob::ALL.len());
        for job in DoHJob::ALL {
            let label = job.full_name_cn();
            let char_count = label.chars().count() as u8;
            let target_h = 16usize;
            let target_w = usize::from(char_count) * 16;
            if let Some(norm_pixels) = rasterize_text_template(font, label, target_w, target_h) {
                templates.push(JobNameTemplate {
                    job,
                    char_count,
                    width: target_w,
                    height: target_h,
                    norm_pixels,
                });
            }
        }
        (templates.len() == DoHJob::ALL.len()).then_some(JobNameTemplateBank { templates })
    })
}

/// 从裁剪后的角色面板右侧职业名区域（`character.uld` N65，如 `裁衣匠` / `炼金术士`）识别 8 个能工巧匠职业
/// （默认 `TextPolarity::AutoBlind`，兼容全部 8 套官方深/浅/经典/透明主题）
pub fn read_character_job_name(crop: &RgbaImage) -> Option<DoHJob> {
    read_character_job_name_with_polarity(crop, TextPolarity::AutoBlind)
}

/// 同 [`read_character_job_name`]，显式传入 L1 1-bit 极性提示 [`TextPolarity`]
pub fn read_character_job_name_with_polarity(
    crop: &RgbaImage,
    polarity: TextPolarity,
) -> Option<DoHJob> {
    let bank = get_job_name_template_bank()?;
    let (w, h) = crop.dimensions();
    if w < 16 || h < 8 {
        return None;
    }
    let fg = extract_panel_text_foreground(crop, PanelBgMode::LocalMedian2D, polarity)?;
    let wu = fg.width;
    let hu = fg.height;
    let peak = fg.peak;
    if peak < 42.0 {
        return None;
    }

    let mut fg_mask = vec![0u8; wu * hu];
    for (dst, &val) in fg_mask.iter_mut().zip(fg.data.iter()) {
        let v = (val / peak).clamp(0.0, 1.0);
        if v >= 0.34 {
            *dst = 1;
        }
    }

    let mut row_counts = vec![0usize; hu];
    for y in 0..hu {
        let mut cnt = 0usize;
        for x in 0..wu {
            if fg_mask[y * wu + x] != 0 {
                cnt += 1;
            }
        }
        row_counts[y] = cnt;
    }
    let (y0, y1) = find_dominant_row_band(&row_counts)?;
    let line_h = (y1 - y0 + 1) as f32;
    if line_h < 6.0 {
        return None;
    }

    let mut col_counts = vec![0usize; wu];
    for x in 0..wu {
        let mut cnt = 0usize;
        for y in y0..=y1 {
            if fg_mask[y * wu + x] != 0 {
                cnt += 1;
            }
        }
        col_counts[x] = cnt;
    }
    let runs = extract_x_runs(&col_counts);
    if runs.is_empty() {
        return None;
    }
    let word_gap = (line_h * 0.55).round().max(4.0) as usize;
    let tokens = group_runs_into_tokens(&runs, word_gap);
    // 选取前景像素最多的主词段（防止左侧职业图标边缘 1~2px 意外渗入）
    let main_tok = tokens.into_iter().max_by_key(|t| t.mass)?;

    let mut ty0 = y1;
    let mut ty1 = y0;
    for y in y0..=y1 {
        for x in main_tok.start..=main_tok.end {
            if fg_mask[y * wu + x] != 0 {
                ty0 = ty0.min(y);
                ty1 = ty1.max(y);
            }
        }
    }
    if ty0 > ty1 || main_tok.start >= main_tok.end {
        return None;
    }
    let bw = main_tok.end - main_tok.start + 1;
    let bh = ty1 - ty0 + 1;
    if bw < 12 || bh < 6 {
        return None;
    }
    let aspect_ratio = bw as f32 / bh as f32;
    if !(2.0..=5.5).contains(&aspect_ratio) {
        return None;
    }

    let mut tight = vec![0.0f32; bw * bh];
    for dy in 0..bh {
        for dx in 0..bw {
            let v = (fg.data[(ty0 + dy) * wu + (main_tok.start + dx)] / peak).clamp(0.0, 1.0);
            tight[dy * bw + dx] = if v >= 0.20 { v } else { 0.0 };
        }
    }

    let mut resampled_3: Option<Vec<f32>> = None;
    let mut resampled_4: Option<Vec<f32>> = None;
    let mut scored: Vec<(DoHJob, f32)> = Vec::with_capacity(bank.templates.len());
    for tmpl in &bank.templates {
        let expected_ar = f32::from(tmpl.char_count) * 1.08;
        let ar_diff = (aspect_ratio - expected_ar).abs();
        if ar_diff > 1.20 {
            continue;
        }
        let obs_vec = if tmpl.char_count == 3 {
            resampled_3
                .get_or_insert_with(|| resample_bilinear(&tight, bw, bh, tmpl.width, tmpl.height))
        } else {
            resampled_4
                .get_or_insert_with(|| resample_bilinear(&tight, bw, bh, tmpl.width, tmpl.height))
        };
        let raw_zncc = best_shift_zncc(obs_vec, &tmpl.norm_pixels, tmpl.width, tmpl.height);
        let ar_penalty = if ar_diff > 0.48 {
            (ar_diff - 0.48) * 0.25
        } else {
            0.0
        };
        scored.push((tmpl.job, (raw_zncc - ar_penalty).clamp(-1.0, 1.0)));
    }

    scored.sort_by(|a, b| b.1.total_cmp(&a.1));
    let &(best_job, best_score) = scored.first()?;
    let second_score = scored.get(1).map(|&(_, s)| s).unwrap_or(0.0);
    let margin = best_score - second_score;
    // 严格门控：确保非生产职业（如 暗黑骑士/白魔法师/占星术士 等同字数后缀重叠职业）绝不误匹配为生产职业
    (best_score >= 0.52 && margin >= 0.07).then_some(best_job)
}

/// 从裁剪后的角色面板右侧职业等级区域（`character.uld` N64，如 `100级` / `86级`）读出 `1..=100`
/// （默认 `TextPolarity::AutoBlind`，兼容全部 8 套官方深/浅/经典/透明主题）
pub fn read_character_level(crop: &RgbaImage) -> Option<u8> {
    read_character_level_with_polarity(crop, TextPolarity::AutoBlind)
}

/// 同 [`read_character_level`]，显式传入 L1 1-bit 极性提示 [`TextPolarity`]
pub fn read_character_level_with_polarity(crop: &RgbaImage, polarity: TextPolarity) -> Option<u8> {
    let (w, h) = crop.dimensions();
    if w < 14 || h < 8 {
        return None;
    }
    // Use `LocalMedian2D` for segmentation so the `N69` top border line inside `job_level`
    // cannot perturb border-anchored 1D quantiles under `AutoBlind` on light/translucent themes.
    let fg = extract_panel_text_foreground(crop, PanelBgMode::LocalMedian2D, polarity)?;
    let wu = fg.width;
    let hu = fg.height;
    let peak = fg.peak;
    if peak < 36.0 {
        return None;
    }

    let thr = (peak * 0.35).max(24.0);
    let mut fg_mask = vec![0u8; wu * hu];
    for (dst, &val) in fg_mask.iter_mut().zip(fg.data.iter()) {
        if val >= thr {
            *dst = 1;
        }
    }

    let mut row_counts = vec![0usize; hu];
    for y in 0..hu {
        let mut cnt = 0usize;
        for x in 0..wu {
            if fg_mask[y * wu + x] != 0 {
                cnt += 1;
            }
        }
        row_counts[y] = cnt;
    }
    let (y0, y1) = find_dominant_row_band(&row_counts)?;
    let line_h = (y1 - y0 + 1) as f32;
    if line_h < 6.0 {
        return None;
    }

    let mut col_counts = vec![0usize; wu];
    for x in 0..wu {
        let mut cnt = 0usize;
        for y in y0..=y1 {
            if fg_mask[y * wu + x] != 0 {
                cnt += 1;
            }
        }
        col_counts[x] = cnt;
    }
    let runs = extract_x_runs(&col_counts);
    if runs.is_empty() {
        return None;
    }
    let word_gap = (line_h * 0.55).round().max(4.0) as usize;
    let tokens = group_runs_into_tokens(&runs, word_gap);
    // 等级同步时左侧可能出现同步图标，取右侧主词段 `<digits>级`
    let lvl_tok = tokens
        .iter()
        .rev()
        .find(|t| (t.end - t.start + 1) as f32 >= line_h * 1.10)
        .or_else(|| tokens.last())?;

    // 剥离末尾 `级` 字：汉字 `级` 由 `纟` + `及` 构成，总宽约 `0.95..1.35 * line_h`；
    // 在 `[end-1.45h .. end-0.88h]` 找最小列谷底（避开 `0.65..0.80h` 处的 `纟|及` 字内裂谷）。
    let find_best_valley = |lo_mult: f32, hi_mult: f32, target_mult: f32| -> Option<usize> {
        let search_lo = lvl_tok
            .end
            .saturating_sub((line_h * lo_mult).ceil() as usize)
            .max(lvl_tok.start + 2);
        let search_hi = lvl_tok
            .end
            .saturating_sub((line_h * hi_mult).floor() as usize)
            .max(search_lo);
        let target_cut = lvl_tok
            .end
            .saturating_sub((line_h * target_mult).round() as usize);
        let mut best_cut: Option<(usize, usize, usize)> = None;
        for (x, &cnt) in col_counts
            .iter()
            .enumerate()
            .take(search_hi.min(col_counts.len().saturating_sub(1)) + 1)
            .skip(search_lo)
        {
            let dist = x.abs_diff(target_cut);
            let cand = (cnt, dist, x);
            if best_cut.is_none_or(|b| cand < b) {
                best_cut = Some(cand);
            }
        }
        let cut_x = best_cut.map(|(_, _, x)| x).unwrap_or(target_cut);
        (cut_x > lvl_tok.start + 1).then_some(cut_x)
    };

    let try_read_cut = |cut_x: usize| -> Option<u8> {
        let pad_x = 3usize;
        let pad_y_top = 3usize;
        let pad_y_bot = 6usize;
        let cx0 = lvl_tok.start.saturating_sub(pad_x) as u32;
        let cx1 = (cut_x + 1).min(wu) as u32;
        let cy0 = y0.saturating_sub(pad_y_top) as u32;
        let cy1 = (y1 + pad_y_bot + 1).min(hu) as u32;
        if cx1 <= cx0 + 3 || cy1 <= cy0 + 5 {
            return None;
        }
        let sub = imageops::crop_imm(crop, cx0, cy0, cx1 - cx0, cy1 - cy0).to_image();
        let mode = DigitReadMode::Panel(polarity);
        // `Character.uld` N64 uses `ft=1` (`MiedingerMid` = Geometric) for digits while some client
        // builds use `AXIS` (`Regular`). Try `Geometric` and `Regular` directly (excluding narrow
        // `Condensed` which can over-split wide `8`/`6` Miedinger glyphs into `> 100` 3-digit strings).
        let geo = read_uint_with_family(&sub, mode, DigitFontFamily::Geometric)
            .filter(|r| (1..=100).contains(&r.value));
        let reg = read_uint_with_family(&sub, mode, DigitFontFamily::Regular)
            .filter(|r| (1..=100).contains(&r.value));
        let best = match (geo, reg) {
            (Some(g), Some(r)) => {
                if g.confidence >= r.confidence {
                    Some(g)
                } else {
                    Some(r)
                }
            }
            (Some(g), None) => Some(g),
            (None, Some(r)) => Some(r),
            (None, None) => None,
        }?;
        Some(best.value as u8)
    };

    if let Some(cut_x) = find_best_valley(1.45, 0.88, 1.08)
        && let Some(val) = try_read_cut(cut_x)
    {
        return Some(val);
    }
    if let Some(cut_x) = find_best_valley(1.20, 0.72, 0.98)
        && let Some(val) = try_read_cut(cut_x)
    {
        return Some(val);
    }
    None
}

#[derive(Debug, Clone, Copy)]
struct TokenSpan {
    start: usize,
    end: usize,
    mass: usize,
}

fn find_dominant_row_band(row_counts: &[usize]) -> Option<(usize, usize)> {
    let mut best: Option<(usize, usize, usize)> = None;
    let mut y = 0usize;
    while y < row_counts.len() {
        if row_counts[y] >= 3 {
            let start = y;
            let mut sum = 0usize;
            while y < row_counts.len() && row_counts[y] >= 3 {
                sum += row_counts[y];
                y += 1;
            }
            let end = y - 1;
            if end - start + 1 >= 6 && best.is_none_or(|(bs, _, _)| sum > bs) {
                best = Some((sum, start, end));
            }
        } else {
            y += 1;
        }
    }
    best.map(|(_, s, e)| (s, e))
}

fn extract_x_runs(col_counts: &[usize]) -> Vec<(usize, usize, usize)> {
    let mut runs = Vec::new();
    let mut x = 0usize;
    while x < col_counts.len() {
        if col_counts[x] > 0 {
            let s = x;
            let mut sum = 0usize;
            while x < col_counts.len() && col_counts[x] > 0 {
                sum += col_counts[x];
                x += 1;
            }
            let e = x - 1;
            if e - s + 1 >= 2 || sum >= 3 {
                runs.push((s, e, sum));
            }
        } else {
            x += 1;
        }
    }
    runs
}

fn group_runs_into_tokens(runs: &[(usize, usize, usize)], word_gap: usize) -> Vec<TokenSpan> {
    let mut tokens: Vec<TokenSpan> = Vec::new();
    for &(s, e, mass) in runs {
        if let Some(last) = tokens.last_mut()
            && s.saturating_sub(last.end + 1) < word_gap
        {
            last.end = e;
            last.mass += mass;
            continue;
        }
        tokens.push(TokenSpan {
            start: s,
            end: e,
            mass,
        });
    }
    tokens
}

struct StatLabelTemplates {
    craftsmanship: Vec<f32>,
    control: Vec<f32>,
    width: usize,
    height: usize,
}

static STAT_LABEL_TEMPLATES: FontGenCache<StatLabelTemplates> = FontGenCache::new();

fn get_stat_label_templates() -> Option<Arc<StatLabelTemplates>> {
    STAT_LABEL_TEMPLATES.get_or_build(|font| {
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
}

fn verify_craft_stat_labels(
    frame: &RgbaImage,
    cal: &WindowCalibration,
    rois: &CharacterWindowRois,
    polarity: TextPolarity,
) -> bool {
    let Some(tmpls) = get_stat_label_templates() else {
        // 未加载游戏原生中文字体时严格 fail-closed，绝不跳过中文标签校验
        return false;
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

    let s1 = match_panel_cjk_label(
        &c_crop,
        &tmpls.craftsmanship,
        tmpls.width,
        tmpls.height,
        polarity,
    );
    let s2 = match_panel_cjk_label(&q_crop, &tmpls.control, tmpls.width, tmpls.height, polarity);
    s1 >= 0.42 && s2 >= 0.42
}

fn match_panel_cjk_label(
    crop: &RgbaImage,
    tmpl_norm: &[f32],
    tw: usize,
    th: usize,
    polarity: TextPolarity,
) -> f32 {
    let (w, h) = crop.dimensions();
    if w < 12 || h < 6 {
        return -1.0;
    }
    let Some(fg) = extract_panel_text_foreground(crop, PanelBgMode::LocalMedian2D, polarity) else {
        return -1.0;
    };
    let wu = fg.width;
    let hu = fg.height;
    let peak = fg.peak;
    if peak < 40.0 {
        return -1.0;
    }

    let thr = (peak * 0.35).max(26.0);
    let mut min_x = wu;
    let mut max_x = 0usize;
    let mut min_y = hu;
    let mut max_y = 0usize;
    for y in 0..hu {
        for x in 0..wu {
            if fg.data[y * wu + x] >= thr {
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
    for dy in 0..bh {
        for dx in 0..bw {
            let v = (fg.data[(min_y + dy) * wu + (min_x + dx)] / peak).clamp(0.0, 1.0);
            tight[dy * bw + dx] = if v >= 0.20 { v } else { 0.0 };
        }
    }

    let resampled = resample_bilinear(&tight, bw, bh, tw, th);
    best_shift_zncc(&resampled, tmpl_norm, tw, th)
}

/// 校验 `Character.uld` `Comp 1004 N8` 顶部全宽水平分割线（`y = 33.0`, `x = 120..680`）
/// 以及 `CharacterStatus.uld` 内部横向分组分割线 `N77`（`y = 329.0`, `x = 210..382`）或
/// `N30`（`y = 149.0`, `x = 30..380`）。
///
/// 全程基于 L1 `D4` 1D 形态学 Top-Hat + Black-Hat，零主题/极性分支，覆盖全部 8 套官方主题及
/// 透明透底高对比背景（`SharpSplitBW`）。
fn verify_character_structural_dividers(
    frame: &RgbaImage,
    cal: &WindowCalibration,
    y_tol_logical: f32,
) -> bool {
    let (fw, fh) = frame.dimensions();
    if fw < 32 || fh < 32 || cal.eff_scale < 0.35 {
        return false;
    }
    let scale = cal.eff_scale;
    let half_k = (2.5 * scale).round().clamp(2.0, 5.0) as usize;
    let max_x = fw.saturating_sub(1) as f32;
    let max_y = fh.saturating_sub(1) as f32;

    let check_line = |lx0: f32, lx1: f32, ly: f32| -> bool {
        let x0 = (cal.origin_x + lx0 * scale).round().clamp(0.0, max_x) as u32;
        let x1 = (cal.origin_x + lx1 * scale).round().clamp(0.0, max_x) as u32;
        let y0 = (cal.origin_y + (ly - y_tol_logical) * scale)
            .floor()
            .clamp(0.0, max_y) as u32;
        let y1 = (cal.origin_y + (ly + y_tol_logical) * scale)
            .ceil()
            .clamp(0.0, max_y) as u32;
        if x1 <= x0 + 24 || y1 < y0 {
            return false;
        }
        detect_structural_line_1d(frame, x0, x1, y0, y1, half_k, 12.0, 0.55).is_some()
    };

    // 1. `Character.uld` `Comp 1004 N8` 顶部全宽水平分割线（避开左侧「角色」标题与右侧关闭按钮）
    if !check_line(120.0, 680.0, 33.0) {
        return false;
    }
    // 2. `CharacterStatus.uld` `N77`（制作属性组顶线）或 `N30`（体力/制作力底部分割线）
    check_line(210.0, 382.0, 329.0) || check_line(30.0, 380.0, 149.0)
}

#[inline]
fn is_purple_cp_bar_pixel(r: u8, g: u8, b: u8) -> bool {
    // `Character.tex part=45` CP bar is opaque blue-violet `(165, 130, 220)` across all 8 themes:
    // `b >= r + 18` cleanly separates true purple CP bar from `T7 ClearPink` (`r > b`) panels.
    r >= 100
        && b >= 145
        && b >= g.saturating_add(28)
        && r >= g.saturating_add(12)
        && b >= r.saturating_add(18)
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
