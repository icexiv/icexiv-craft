use std::sync::OnceLock;
use std::time::Instant;

use craft_sim::DoHJob;
use ffprofile::{AddonGeometryProjector, FfxivProfileSnapshot, GeometryCalibration};
use image::{RgbaImage, imageops};
use serde::{Deserialize, Serialize};

use crate::calibration::{AnchorPrior, ExpBarRois, WindowCalibration};
use crate::digit_ocr::{DigitFontFamily, DigitReadMode, read_uint_with_family};
use crate::text_match::{
    best_shift_zncc, rasterize_text_template, resample_bilinear, shared_cjk_font,
};

/// `_Exp` 经验条单帧读取结果
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExpBarReading {
    /// 识别出的能工巧匠职业（非生产职业或未检出时返回 `None`，绝不误切）
    pub job: Option<DoHJob>,
    /// 识别出的当前职业等级（`1..=100`）
    pub level: Option<u8>,
    /// 最佳封闭词表中文 ZNCC 匹配分数（`[-1.0, 1.0]`）
    pub job_score: f32,
    /// 次佳候选 ZNCC 分数（用于边际校验）
    pub second_score: f32,
    /// 等级数字 OCR 置信度
    pub level_confidence: f32,
    /// 读取耗时（毫秒）
    pub elapsed_ms: f32,
}

impl Default for ExpBarReading {
    fn default() -> Self {
        Self {
            job: None,
            level: None,
            job_score: 0.0,
            second_score: 0.0,
            level_confidence: 0.0,
            elapsed_ms: 0.0,
        }
    }
}

/// FF14 `_Exp` 经验条无头职业名 & 等级读取器
#[derive(Debug, Clone, Default)]
pub struct ExpBarReader {
    pub rois: ExpBarRois,
}

impl ExpBarReader {
    /// 从抓帧图像与 `ADDON.DAT` 快照投影 `_Exp` 并读取生产职业与等级
    pub fn read_frame(
        &self,
        frame: &RgbaImage,
        snapshot: &FfxivProfileSnapshot,
        calibration: GeometryCalibration,
    ) -> ExpBarReading {
        self.read_frame_with_scale(frame, snapshot, calibration, 1.0)
    }

    /// 使用显式 `buffer_to_game_scale` 投影 `_Exp` 并读取生产职业与等级
    pub fn read_frame_with_scale(
        &self,
        frame: &RgbaImage,
        snapshot: &FfxivProfileSnapshot,
        calibration: GeometryCalibration,
        buffer_to_game_scale: f32,
    ) -> ExpBarReading {
        let Some(entry) = snapshot.addon.exp_bar() else {
            return ExpBarReading::default();
        };
        let projector = AddonGeometryProjector::new(
            &snapshot.addon,
            &snapshot.cfg,
            frame.dimensions(),
            calibration,
        )
        .with_buffer_to_game_scale(buffer_to_game_scale);
        let exp_cal = WindowCalibration::from_prior(AnchorPrior {
            projected_window: projector.project_entry(entry),
            base_width: f32::from(entry.width).max(1.0),
            base_height: f32::from(entry.height).max(1.0),
        });
        self.read_calibrated(frame, &exp_cal)
    }

    /// 使用显式 `_Exp` 窗口标定从抓帧图像中读取职业名与等级
    pub fn read_calibrated(&self, frame: &RgbaImage, exp_cal: &WindowCalibration) -> ExpBarReading {
        let start = Instant::now();
        let (fw, fh) = frame.dimensions();
        let row_rect = exp_cal.to_clamped_pixel_rect(self.rois.job_level_row, fw, fh);
        let Some(row_crop) = crop_rect(frame, row_rect) else {
            return ExpBarReading {
                elapsed_ms: start.elapsed().as_secs_f32() * 1000.0,
                ..ExpBarReading::default()
            };
        };

        let mut out = read_exp_text_row(&row_crop);
        out.elapsed_ms = start.elapsed().as_secs_f32() * 1000.0;
        out
    }
}

struct JobTemplate {
    job: DoHJob,
    char_count: u8,
    width: usize,
    height: usize,
    norm_pixels: Vec<f32>,
}

struct JobTemplateBank {
    templates: Vec<JobTemplate>,
}

static JOB_TEMPLATE_BANK: OnceLock<Option<JobTemplateBank>> = OnceLock::new();

fn get_job_template_bank() -> Option<&'static JobTemplateBank> {
    JOB_TEMPLATE_BANK
        .get_or_init(build_job_template_bank)
        .as_ref()
}

fn build_job_template_bank() -> Option<JobTemplateBank> {
    let font = shared_cjk_font()?;
    let mut templates = Vec::with_capacity(DoHJob::ALL.len());
    for job in DoHJob::ALL {
        let label = job.full_name_cn();
        let char_count = label.chars().count() as u8;
        let target_h = 16usize;
        let target_w = usize::from(char_count) * 16;
        if let Some(norm_pixels) = rasterize_text_template(font, label, target_w, target_h) {
            templates.push(JobTemplate {
                job,
                char_count,
                width: target_w,
                height: target_h,
                norm_pixels,
            });
        }
    }
    (templates.len() == DoHJob::ALL.len()).then_some(JobTemplateBank { templates })
}

/// 从裁剪后的 `_Exp` 下半行图像（如 `裁衣匠 100级  经验值 --/--`）识别职业与等级
pub fn read_exp_text_row(row_rgba: &RgbaImage) -> ExpBarReading {
    let (w, h) = row_rgba.dimensions();
    if w < 32 || h < 8 {
        return ExpBarReading::default();
    }
    let w_usize = w as usize;
    let h_usize = h as usize;

    // 1. 自适应估计背景亮度中位数（兼容亮石地面与暗色背景/100% 细笔画缩放）
    let mut bg_samples = Vec::with_capacity((w_usize * h_usize) / 4 + 1);
    for y in (0..h_usize).step_by(2) {
        for x in (0..w_usize).step_by(2) {
            let px = row_rgba.get_pixel(x as u32, y as u32);
            bg_samples.push(px[0].max(px[1]).max(px[2]));
        }
    }
    bg_samples.sort_unstable();
    let bg_median = bg_samples.get(bg_samples.len() / 2).copied().unwrap_or(80);
    let min_max_c: u8 = if bg_median > 110 { 208 } else { 172 };
    let min_r: u8 = min_max_c.saturating_sub(6);
    let min_g: u8 = min_max_c.saturating_sub(14);
    let val_floor = f32::from(min_max_c.saturating_sub(35));
    let val_span = (255.0 - val_floor).max(32.0);

    // 提取暖白 HUD 前景强度图（同时排除 3D 亮灰石地/彩色背景，兼顾暗底合成与 100% 细体缩放）
    let mut fg_mask = vec![0u8; w_usize * h_usize];
    let mut fg_val = vec![0.0f32; w_usize * h_usize];
    for y in 0..h_usize {
        for x in 0..w_usize {
            let px = row_rgba.get_pixel(x as u32, y as u32);
            let r = px[0];
            let g = px[1];
            let b = px[2];
            let max_c = r.max(g).max(b);
            let min_c = r.min(g).min(b);
            let chroma = max_c - min_c;
            if max_c >= min_max_c && r >= min_r && g >= min_g && chroma <= 72 {
                // 校验 3px 邻域内存在暗描边/背景像素，防止纯白天空或雪地大面积反光混入
                if has_dark_outline_neighbor(row_rgba, x as u32, y as u32, 3) {
                    let idx = y * w_usize + x;
                    fg_mask[idx] = 1;
                    fg_val[idx] = ((f32::from(max_c) - val_floor) / val_span).clamp(0.20, 1.0);
                }
            }
        }
    }

    // 2. 提取主水平文字带
    let mut row_counts = vec![0usize; h_usize];
    for y in 0..h_usize {
        let mut cnt = 0usize;
        for x in 0..w_usize {
            if fg_mask[y * w_usize + x] != 0 {
                cnt += 1;
            }
        }
        row_counts[y] = cnt;
    }
    let Some((y0, y1)) = find_dominant_row_band(&row_counts) else {
        return ExpBarReading::default();
    };
    let line_h = (y1 - y0 + 1) as f32;
    if line_h < 6.0 {
        return ExpBarReading::default();
    }

    // 3. 列投影并按词间空白分组为 Token 序列（Token 0 = 职业名，Token 1 = "<等级>级"）
    let mut col_counts = vec![0usize; w_usize];
    for x in 0..w_usize {
        let mut cnt = 0usize;
        for y in y0..=y1 {
            if fg_mask[y * w_usize + x] != 0 {
                cnt += 1;
            }
        }
        col_counts[x] = cnt;
    }

    let runs = extract_x_runs(&col_counts);
    if runs.is_empty() {
        return ExpBarReading::default();
    }

    let word_gap = (line_h * 0.50).round().max(4.0) as usize;
    let tokens = group_runs_into_tokens(&runs, word_gap);
    let Some(job_token) = tokens.first() else {
        return ExpBarReading::default();
    };
    // 职业名紧靠 `_Exp` 左端开始；若首词离左边界过远说明区域异常
    if (job_token.start as f32) > (w as f32 * 0.25).max(line_h * 2.0) {
        return ExpBarReading::default();
    }

    // 4. 用封闭词表中文 ZNCC 识别 8 个生产职业（非生产职业拒绝返回 None）
    let (job, job_score, second_score) = recognize_doh_job(
        &fg_val,
        &fg_mask,
        w_usize,
        job_token.start,
        job_token.end,
        y0,
        y1,
    );

    // 5. 从 Token 1 (`<digits>级`) 剥离末尾 `级` 字并调用 `digit_ocr` 读出 `1..=100`
    let (level, level_confidence) = if let Some(lvl_token) = tokens.get(1) {
        read_level_from_token(row_rgba, &col_counts, lvl_token, y0, y1, line_h)
    } else {
        (None, 0.0)
    };

    ExpBarReading {
        job,
        level,
        job_score,
        second_score,
        level_confidence,
        elapsed_ms: 0.0,
    }
}

fn recognize_doh_job(
    fg_val: &[f32],
    fg_mask: &[u8],
    img_w: usize,
    tok_x0: usize,
    tok_x1: usize,
    y0: usize,
    y1: usize,
) -> (Option<DoHJob>, f32, f32) {
    let Some(bank) = get_job_template_bank() else {
        return (None, 0.0, 0.0);
    };

    // 紧致裁剪垂直上下边界
    let mut ty0 = y1;
    let mut ty1 = y0;
    for y in y0..=y1 {
        for x in tok_x0..=tok_x1 {
            if fg_mask[y * img_w + x] != 0 {
                ty0 = ty0.min(y);
                ty1 = ty1.max(y);
            }
        }
    }
    if ty0 > ty1 || tok_x0 >= tok_x1 {
        return (None, 0.0, 0.0);
    }

    let bw = tok_x1 - tok_x0 + 1;
    let bh = ty1 - ty0 + 1;
    if bw < 12 || bh < 6 {
        return (None, 0.0, 0.0);
    }
    let aspect_ratio = bw as f32 / bh as f32;
    // 8 个生产职业为 3 字（宽长比 ~3.0..3.4）或 4 字「炼金术士」（宽长比 ~4.0..4.6）
    if !(2.1..=5.4).contains(&aspect_ratio) {
        return (None, 0.0, 0.0);
    }

    let mut crop_gray = vec![0.0f32; bw * bh];
    for dy in 0..bh {
        for dx in 0..bw {
            crop_gray[dy * bw + dx] = fg_val[(ty0 + dy) * img_w + (tok_x0 + dx)];
        }
    }

    let mut resampled_3: Option<Vec<f32>> = None;
    let mut resampled_4: Option<Vec<f32>> = None;
    let mut scored: Vec<(DoHJob, f32)> = Vec::with_capacity(bank.templates.len());

    for tmpl in &bank.templates {
        let expected_ar = f32::from(tmpl.char_count) * 1.08;
        let ar_diff = (aspect_ratio - expected_ar).abs();
        if ar_diff > 1.15 {
            continue;
        }
        let obs_vec = if tmpl.char_count == 3 {
            resampled_3.get_or_insert_with(|| {
                resample_bilinear(&crop_gray, bw, bh, tmpl.width, tmpl.height)
            })
        } else {
            resampled_4.get_or_insert_with(|| {
                resample_bilinear(&crop_gray, bw, bh, tmpl.width, tmpl.height)
            })
        };
        let raw_zncc = best_shift_zncc(obs_vec, &tmpl.norm_pixels, tmpl.width, tmpl.height);
        let ar_penalty = if ar_diff > 0.45 {
            (ar_diff - 0.45) * 0.25
        } else {
            0.0
        };
        let adj = (raw_zncc - ar_penalty).clamp(-1.0, 1.0);
        scored.push((tmpl.job, adj));
    }

    scored.sort_by(|a, b| b.1.total_cmp(&a.1));
    let Some(&(best_job, best_score)) = scored.first() else {
        return (None, 0.0, 0.0);
    };
    let second_score = scored.get(1).map(|&(_, s)| s).unwrap_or(0.0);
    let margin = best_score - second_score;

    // 严格门控：确保非生产职业（如 采矿工/园艺工/武士/白魔法师）不会误匹配为生产职业
    if best_score >= 0.48 && margin >= 0.07 {
        (Some(best_job), best_score, second_score)
    } else {
        (None, best_score, second_score)
    }
}

fn read_level_from_token(
    row_rgba: &RgbaImage,
    col_counts: &[usize],
    lvl_token: &TokenSpan,
    y0: usize,
    y1: usize,
    line_h: f32,
) -> (Option<u8>, f32) {
    let (w, h) = row_rgba.dimensions();
    // 剥离末尾的 `级` 字：单个汉字 `级` 的宽度约等于 `0.85..1.12 * line_h`，
    // 在该窗口内寻找最小列投影（优先零列谷底）作为数字与 `级` 的边界。
    let ji_est = (line_h * 0.98).round() as usize;
    let search_lo = lvl_token
        .end
        .saturating_sub((line_h * 1.16).ceil() as usize)
        .max(lvl_token.start + 2);
    let search_hi = lvl_token
        .end
        .saturating_sub((line_h * 0.72).floor() as usize)
        .max(search_lo);

    let target_cut = lvl_token.end.saturating_sub(ji_est);
    let mut best_cut: Option<(usize, usize, usize)> = None; // (col_count, dist_to_target, x)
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

    if cut_x <= lvl_token.start + 1 {
        return (None, 0.0);
    }

    let pad_x = 3usize;
    let pad_y = 4usize;
    let cx0 = lvl_token.start.saturating_sub(pad_x) as u32;
    let cx1 = (cut_x + 1).min(w as usize) as u32;
    let cy0 = y0.saturating_sub(pad_y) as u32;
    let cy1 = (y1 + pad_y + 1).min(h as usize) as u32;
    if cx1 <= cx0 + 3 || cy1 <= cy0 + 5 {
        return (None, 0.0);
    }

    let sub = imageops::crop_imm(row_rgba, cx0, cy0, cx1 - cx0, cy1 - cy0).to_image();
    // 优先使用 HudOverlay 模式（带描边过滤）；若在合成暗底图上失败再兜底 DarkPanel
    let read = read_uint_with_family(&sub, DigitReadMode::HudOverlay, DigitFontFamily::Regular)
        .or_else(|| {
            read_uint_with_family(&sub, DigitReadMode::DarkPanel, DigitFontFamily::Regular)
        });
    match read {
        Some(res) if (1..=100).contains(&res.value) => (Some(res.value as u8), res.confidence),
        _ => (None, 0.0),
    }
}

fn has_dark_outline_neighbor(img: &RgbaImage, cx: u32, cy: u32, radius: u32) -> bool {
    let (w, h) = img.dimensions();
    let x0 = cx.saturating_sub(radius);
    let x1 = (cx + radius).min(w - 1);
    let y0 = cy.saturating_sub(radius);
    let y1 = (cy + radius).min(h - 1);
    for y in y0..=y1 {
        for x in x0..=x1 {
            if x != x0 && x != x1 && y != y0 && y != y1 {
                continue;
            }
            let px = img.get_pixel(x, y);
            let min_c = px[0].min(px[1]).min(px[2]);
            let max_c = px[0].max(px[1]).max(px[2]);
            if min_c <= 155 || max_c <= 175 {
                return true;
            }
        }
    }
    false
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

#[derive(Debug, Clone, Copy)]
struct TokenSpan {
    start: usize,
    end: usize,
}

fn group_runs_into_tokens(runs: &[(usize, usize, usize)], word_gap: usize) -> Vec<TokenSpan> {
    let mut tokens: Vec<TokenSpan> = Vec::new();
    for &(s, e, _) in runs {
        if let Some(last) = tokens.last_mut()
            && s.saturating_sub(last.end + 1) < word_gap
        {
            last.end = e;
            continue;
        }
        tokens.push(TokenSpan { start: s, end: e });
    }
    tokens
}

fn crop_rect(frame: &RgbaImage, rect: ffprofile::PixelRect) -> Option<RgbaImage> {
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
