use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::OnceLock;

pub use ab_glyph::FontArc;
use ab_glyph::{Font, PxScale, ScaleFont, point};
use image::RgbaImage;
use serde::{Deserialize, Serialize};

static SHARED_CJK_FONT: OnceLock<Option<FontArc>> = OnceLock::new();

/// 获取进程内单次加载缓存的通用 CJK 无衬线字体（优先复用仓库/运行目录旁 `assets/HarmonyOS_Sans_SC_Regular.ttf`，
/// 其次探测常见系统与用户字体目录；无可用中文字体时返回 `None`）。
pub fn shared_cjk_font() -> Option<&'static FontArc> {
    SHARED_CJK_FONT.get_or_init(load_cjk_font).as_ref()
}

fn load_cjk_font() -> Option<FontArc> {
    let mut candidates: Vec<PathBuf> = Vec::new();

    // 1. 优先复用仓库自带 / 运行目录旁的 HarmonyOS Sans SC
    if let Ok(exe) = std::env::current_exe() {
        for ancestor in exe.ancestors().take(4) {
            candidates.push(ancestor.join("assets/HarmonyOS_Sans_SC_Regular.ttf"));
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("assets/HarmonyOS_Sans_SC_Regular.ttf"));
    }
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    if let Some(ws_root) = manifest_dir.parent().and_then(|p| p.parent()) {
        candidates.push(ws_root.join("assets/HarmonyOS_Sans_SC_Regular.ttf"));
    }

    // 2. 本机用户与系统常见 CJK 无衬线字体（Linux / NixOS / Windows / macOS）
    if let Ok(home) = std::env::var("HOME") {
        let h = PathBuf::from(home);
        candidates.push(h.join(".local/share/fonts/HarmonyOS_Sans_SC_Regular.ttf"));
        candidates.push(h.join(".local/share/fonts/NotoSansCJKsc-Regular.otf"));
        candidates.push(h.join(".local/share/fonts/SourceHanSansSC-Regular.otf"));
    }
    if let Ok(user) = std::env::var("USER") {
        let p = PathBuf::from(format!(
            "/etc/profiles/per-user/{user}/share/fonts/truetype"
        ));
        candidates.push(p.join("HarmonyOS_Sans_SC_Regular.ttf"));
        candidates.push(p.join("HarmonyOS_Sans_SC_Medium.ttf"));
    }
    if let Some(sys_root) = std::env::var_os("SystemRoot")
        .or_else(|| std::env::var_os("WINDIR"))
        .map(PathBuf::from)
        .or_else(|| cfg!(target_os = "windows").then(|| PathBuf::from(r"C:\Windows")))
    {
        let fonts_dir = sys_root.join("Fonts");
        candidates.push(fonts_dir.join("msyh.ttc"));
        candidates.push(fonts_dir.join("simhei.ttf"));
    }
    for sys_path in [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/System/Library/Fonts/PingFang.ttc",
    ] {
        candidates.push(PathBuf::from(sys_path));
    }

    for path in candidates {
        if !path.is_file() {
            continue;
        }
        if let Ok(bytes) = std::fs::read(&path)
            && let Ok(font) = FontArc::try_from_vec(bytes)
        {
            // 确认该字体确实包含中文字符字形（避免命中仅含 ASCII 的字体）
            if font.glyph_id('结').0 != 0 && font.glyph_id('实').0 != 0 {
                return Some(font);
            }
        }
    }
    None
}

/// 将给定文本用 `font` 光栅化为紧致裁剪后的灰度覆盖图（值域 `[0.0, 1.0]`），返回 `(pixels, width, height)`。
fn rasterize_tight_glyph_bitmap(font: &FontArc, label: &str) -> Option<(Vec<f32>, usize, usize)> {
    let px_size = 36.0f32;
    let scale = PxScale::from(px_size);
    let scaled = font.as_scaled(scale);
    let baseline = scaled.ascent().ceil() + 4.0;
    let letter_spacing = px_size * 0.04;

    let mut glyphs = Vec::new();
    let mut pen_x = 4.0f32;
    for ch in label.chars() {
        let gid = font.glyph_id(ch);
        if gid.0 == 0 {
            if ch.is_whitespace() {
                pen_x += px_size * 0.30 + letter_spacing;
                continue;
            }
            return None;
        }
        let g = gid.with_scale_and_position(scale, point(pen_x, baseline));
        pen_x += scaled.h_advance(gid) + letter_spacing;
        if let Some(outlined) = font.outline_glyph(g) {
            glyphs.push(outlined);
        }
    }
    if glyphs.is_empty() {
        return None;
    }

    let canvas_w = (pen_x.ceil() as usize + 8).max(16);
    let canvas_h = ((baseline - scaled.descent()).ceil() as usize + 8).max(16);
    let mut buf = vec![0.0f32; canvas_w * canvas_h];

    for outlined in glyphs {
        let bounds = outlined.px_bounds();
        let ox = bounds.min.x.floor() as i32;
        let oy = bounds.min.y.floor() as i32;
        outlined.draw(|gx, gy, cov| {
            let px = ox + gx as i32;
            let py = oy + gy as i32;
            if px >= 0 && py >= 0 && (px as usize) < canvas_w && (py as usize) < canvas_h {
                let idx = py as usize * canvas_w + px as usize;
                buf[idx] = buf[idx].max(cov);
            }
        });
    }

    // 紧致裁剪至非零字形包围盒，确保缩放与留白完全无关
    let mut min_x = canvas_w;
    let mut max_x = 0usize;
    let mut min_y = canvas_h;
    let mut max_y = 0usize;
    for y in 0..canvas_h {
        for x in 0..canvas_w {
            if buf[y * canvas_w + x] >= 0.15 {
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                min_y = min_y.min(y);
                max_y = max_y.max(y);
            }
        }
    }
    if min_x > max_x || min_y > max_y {
        return None;
    }

    let cw = max_x - min_x + 1;
    let ch = max_y - min_y + 1;
    let mut tight = vec![0.0f32; cw * ch];
    for y in 0..ch {
        for x in 0..cw {
            tight[y * cw + x] = buf[(min_y + y) * canvas_w + (min_x + x)];
        }
    }

    Some((tight, cw, ch))
}

/// 将给定文本光栅化为紧致包围盒，双线性重采样至 `(target_w, target_h)`，
/// 并执行零均值单位 L2 范数归一化，可直接传入 [`best_shift_zncc`]。
pub fn rasterize_text_template(
    font: &FontArc,
    label: &str,
    target_w: usize,
    target_h: usize,
) -> Option<Vec<f32>> {
    if target_w == 0 || target_h == 0 {
        return None;
    }
    let (tight, cw, ch) = rasterize_tight_glyph_bitmap(font, label)?;
    let resized = resample_bilinear(&tight, cw, ch, target_w, target_h);
    normalize_zero_mean_unit(&resized)
}

/// 2D 灰度缓冲双线性重采样（`sw × sh` -> `dw × dh`）。
pub fn resample_bilinear(src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; dw.saturating_mul(dh)];
    if sw == 0 || sh == 0 || dw == 0 || dh == 0 || src.len() < sw.saturating_mul(sh) {
        return dst;
    }
    let sx_scale = sw as f32 / dw as f32;
    let sy_scale = sh as f32 / dh as f32;
    for dy in 0..dh {
        let fy = ((dy as f32 + 0.5) * sy_scale - 0.5).clamp(0.0, (sh - 1) as f32);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let wy = fy - y0 as f32;
        for dx in 0..dw {
            let fx = ((dx as f32 + 0.5) * sx_scale - 0.5).clamp(0.0, (sw - 1) as f32);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let wx = fx - x0 as f32;
            let v00 = src[y0 * sw + x0];
            let v10 = src[y0 * sw + x1];
            let v01 = src[y1 * sw + x0];
            let v11 = src[y1 * sw + x1];
            let top = v00 * (1.0 - wx) + v10 * wx;
            let bot = v01 * (1.0 - wx) + v11 * wx;
            dst[dy * dw + dx] = top * (1.0 - wy) + bot * wy;
        }
    }
    dst
}

/// 将一维浮点向量执行零均值单位 L2 范数归一化（方差过小时返回 `None`）。
pub fn normalize_zero_mean_unit(vec: &[f32]) -> Option<Vec<f32>> {
    if vec.is_empty() {
        return None;
    }
    let mean = vec.iter().copied().sum::<f32>() / vec.len() as f32;
    let mut norm_sq = 0.0f32;
    let mut out = Vec::with_capacity(vec.len());
    for &v in vec {
        let d = v - mean;
        norm_sq += d * d;
        out.push(d);
    }
    let norm = norm_sq.sqrt();
    if norm < 1e-5 {
        return None;
    }
    for v in &mut out {
        *v /= norm;
    }
    Some(out)
}

/// 在 `[-1, 0, +1]` 像素微移范围内计算最佳零均值归一化互相关（ZNCC，`[-1.0, 1.0]`），
/// 吸收字体风格差异与紧致裁剪 ±1px 抖动。
pub fn best_shift_zncc(obs: &[f32], tmpl_norm: &[f32], w: usize, h: usize) -> f32 {
    best_shift_zncc_range(obs, tmpl_norm, w, h, 0, w)
}

/// 在 `[-1, 0, +1]` 像素微移范围内、仅对水平列区间 `[x0, x1)` 计算最佳 ZNCC（用于前缀相同的长词尾字消歧）。
pub fn best_shift_zncc_range(
    obs: &[f32],
    tmpl_norm: &[f32],
    w: usize,
    h: usize,
    x0: usize,
    x1: usize,
) -> f32 {
    let needed = w.saturating_mul(h);
    if w == 0 || h == 0 || obs.len() < needed || tmpl_norm.len() < needed {
        return -1.0;
    }
    let x0 = x0.min(w);
    let x1 = x1.min(w);
    if x0 >= x1 {
        return -1.0;
    }

    let mut best = -1.0f32;
    for sy in -1i32..=1 {
        for sx in -1i32..=1 {
            let mut sum = 0.0f32;
            let mut count = 0usize;
            for y in 0..h {
                let oy = y as i32 + sy;
                if oy < 0 || oy >= h as i32 {
                    continue;
                }
                for x in x0..x1 {
                    let ox = x as i32 + sx;
                    if ox < 0 || ox >= w as i32 {
                        continue;
                    }
                    sum += obs[oy as usize * w + ox as usize];
                    count += 1;
                }
            }
            if count == 0 {
                continue;
            }
            let mean = sum / count as f32;
            let mut dot = 0.0f32;
            let mut obs_sq = 0.0f32;
            let mut tmpl_sq = 0.0f32;
            for y in 0..h {
                let oy = y as i32 + sy;
                if oy < 0 || oy >= h as i32 {
                    continue;
                }
                for x in x0..x1 {
                    let ox = x as i32 + sx;
                    if ox < 0 || ox >= w as i32 {
                        continue;
                    }
                    let ov = obs[oy as usize * w + ox as usize] - mean;
                    let tv = tmpl_norm[y * w + x];
                    dot += ov * tv;
                    obs_sq += ov * ov;
                    tmpl_sq += tv * tv;
                }
            }
            let denom = (obs_sq * tmpl_sq).sqrt();
            if denom > 1e-5 {
                let corr = dot / denom;
                if corr > best {
                    best = corr;
                }
            }
        }
    }
    best
}

/// 从暗底面板 ROI 提取出的紧致前景文字灰度裁剪图（值域 `[0.0, 1.0]`）。
#[derive(Debug, Clone, PartialEq)]
pub struct TextForegroundCrop {
    pub pixels: Vec<f32>,
    pub width: usize,
    pub height: usize,
}

impl TextForegroundCrop {
    /// 紧致文字包围盒宽高比（`width / height`）。
    pub fn aspect_ratio(&self) -> f32 {
        self.width as f32 / self.height.max(1) as f32
    }
}

/// 从暗底面板 ROI 提取单行亮色（白/金/红/青/绿）前景文字的紧致归一化灰度图，
/// 可直接送入 [`ClosedVocabMatcher::match_crop`] 或 [`resample_bilinear`] + [`best_shift_zncc`]。
pub fn extract_dark_panel_text_crop(roi: &RgbaImage) -> Option<TextForegroundCrop> {
    let (w, h) = roi.dimensions();
    if w < 8 || h < 6 {
        return None;
    }
    let w_usize = w as usize;
    let h_usize = h as usize;
    let len = w_usize * h_usize;

    // 1. 分通道 25% 分位数估计面板背景色（兼容中性深灰及深蓝/青灰等带色暗底面板）
    let mut rs = Vec::with_capacity(len);
    let mut gs = Vec::with_capacity(len);
    let mut bs = Vec::with_capacity(len);
    for px in roi.pixels() {
        rs.push(px[0]);
        gs.push(px[1]);
        bs.push(px[2]);
    }
    let q25 = len / 4;
    let (_, bg_r_ref, _) = rs.select_nth_unstable(q25);
    let (_, bg_g_ref, _) = gs.select_nth_unstable(q25);
    let (_, bg_b_ref, _) = bs.select_nth_unstable(q25);
    let bg_r = f32::from(*bg_r_ref);
    let bg_g = f32::from(*bg_g_ref);
    let bg_b = f32::from(*bg_b_ref);
    let bg_lum = 0.299 * bg_r + 0.587 * bg_g + 0.114 * bg_b;

    // 2. 前景对比度图（同时覆盖高亮白字与高饱和彩色字）
    let mut sig = vec![0.0f32; len];
    let mut peak_sig = 0.0f32;
    for y in 0..h_usize {
        for x in 0..w_usize {
            let px = roi.get_pixel(x as u32, y as u32);
            let r = f32::from(px[0]);
            let g = f32::from(px[1]);
            let b = f32::from(px[2]);
            let lum = 0.299 * r + 0.587 * g + 0.114 * b;
            let lum_diff = (lum - bg_lum).max(0.0);
            let ch_diff = (r - bg_r).max(g - bg_g).max(b - bg_b).max(0.0);
            let val = lum_diff.max(ch_diff);
            sig[y * w_usize + x] = val;
            if val > peak_sig {
                peak_sig = val;
            }
        }
    }
    if peak_sig < 42.0 {
        return None;
    }

    // 3. 主水平文字带
    let thr = (peak_sig * 0.34).max(36.0);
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
    let (band_y0, band_y1) = find_dominant_row_band(&row_counts)?;
    let line_h = (band_y1 - band_y0 + 1) as f32;
    if line_h < 5.0 {
        return None;
    }

    // 4. 列投影聚类，选择像素质量最大的连续水平文字团块（同时忽略左右边缘边框碎片）
    let mut col_counts = vec![0usize; w_usize];
    for x in 0..w_usize {
        let mut cnt = 0usize;
        for y in band_y0..=band_y1 {
            if sig[y * w_usize + x] >= thr {
                cnt += 1;
            }
        }
        col_counts[x] = cnt;
    }
    let (min_x, max_x) = find_dominant_horizontal_cluster(&col_counts, line_h)?;

    // 5. 紧致裁剪主文字团块的垂直边界
    let mut min_y = band_y1;
    let mut max_y = band_y0;
    for y in band_y0..=band_y1 {
        for x in min_x..=max_x {
            if sig[y * w_usize + x] >= thr {
                min_y = min_y.min(y);
                max_y = max_y.max(y);
            }
        }
    }
    if min_y > max_y || min_x > max_x {
        return None;
    }

    let bw = max_x - min_x + 1;
    let bh = max_y - min_y + 1;
    if bw < 6 || bh < 5 {
        return None;
    }

    let mut pixels = vec![0.0f32; bw * bh];
    for dy in 0..bh {
        for dx in 0..bw {
            let v = sig[(min_y + dy) * w_usize + (min_x + dx)] / peak_sig;
            pixels[dy * bw + dx] = if v >= 0.18 { v.clamp(0.0, 1.0) } else { 0.0 };
        }
    }

    Some(TextForegroundCrop {
        pixels,
        width: bw,
        height: bh,
    })
}

fn find_dominant_row_band(row_counts: &[usize]) -> Option<(usize, usize)> {
    let mut best: Option<(usize, usize, usize)> = None;
    let mut y = 0usize;
    while y < row_counts.len() {
        if row_counts[y] >= 2 {
            let start = y;
            let mut sum = 0usize;
            while y < row_counts.len() && row_counts[y] >= 2 {
                sum += row_counts[y];
                y += 1;
            }
            let end = y - 1;
            if end - start + 1 >= 5 && best.is_none_or(|(bs, _, _)| sum > bs) {
                best = Some((sum, start, end));
            }
        } else {
            y += 1;
        }
    }
    best.map(|(_, s, e)| (s, e))
}

fn find_dominant_horizontal_cluster(col_counts: &[usize], line_h: f32) -> Option<(usize, usize)> {
    let mut runs: Vec<(usize, usize, usize)> = Vec::new();
    let mut x = 0usize;
    while x < col_counts.len() {
        if col_counts[x] > 0 {
            let start = x;
            let mut sum = 0usize;
            while x < col_counts.len() && col_counts[x] > 0 {
                sum += col_counts[x];
                x += 1;
            }
            let end = x - 1;
            if end - start + 1 >= 2 || sum >= 3 {
                runs.push((start, end, sum));
            }
        } else {
            x += 1;
        }
    }
    if runs.is_empty() {
        return None;
    }

    let max_inter_gap = (line_h * 0.95).ceil() as usize;
    let mut best_cluster: Option<(usize, usize, usize)> = None; // (mass, start, end)
    let mut cur_start = runs[0].0;
    let mut cur_end = runs[0].1;
    let mut cur_mass = runs[0].2;

    for &(rs, re, rm) in runs.iter().skip(1) {
        if rs.saturating_sub(cur_end) <= max_inter_gap {
            cur_end = re;
            cur_mass += rm;
        } else {
            if best_cluster.is_none_or(|(bm, _, _)| cur_mass > bm) {
                best_cluster = Some((cur_mass, cur_start, cur_end));
            }
            cur_start = rs;
            cur_end = re;
            cur_mass = rm;
        }
    }
    if best_cluster.is_none_or(|(bm, _, _)| cur_mass > bm) {
        best_cluster = Some((cur_mass, cur_start, cur_end));
    }
    best_cluster.map(|(_, s, e)| (s, e))
}

/// 单个封闭词表条目的预光栅化 ZNCC 模板。
#[derive(Debug, Clone, PartialEq)]
pub struct TextTemplate {
    pub label: String,
    pub char_count: usize,
    pub width: usize,
    pub height: usize,
    /// 该文本自然光栅化后的紧致包围盒宽高比（用于匹配时的物理宽长比门控与惩罚）
    pub aspect_ratio: f32,
    /// 已做零均值单位 L2 范数归一化的灰度模板（长度 `width * height`）
    pub norm_pixels: Vec<f32>,
}

impl TextTemplate {
    /// 按文本自身自然宽高比光栅化为高度 `target_h` 的归一化模板（兼容纯中文及中英数混排文本）。
    pub fn rasterize(font: &FontArc, label: impl Into<String>, target_h: usize) -> Option<Self> {
        if target_h < 4 {
            return None;
        }
        let label = label.into();
        let (tight, cw, ch) = rasterize_tight_glyph_bitmap(font, &label)?;
        let natural_ar = cw as f32 / ch.max(1) as f32;
        let target_w = (natural_ar * target_h as f32)
            .round()
            .clamp((target_h as f32 * 0.5).max(4.0), target_h as f32 * 24.0)
            as usize;
        let resized = resample_bilinear(&tight, cw, ch, target_w, target_h);
        let norm_pixels = normalize_zero_mean_unit(&resized)?;
        Some(Self {
            char_count: label.chars().count(),
            label,
            width: target_w,
            height: target_h,
            aspect_ratio: natural_ar,
            norm_pixels,
        })
    }

    /// 按显式指定尺寸 `(target_w, target_h)` 光栅化归一化模板。
    pub fn rasterize_sized(
        font: &FontArc,
        label: impl Into<String>,
        target_w: usize,
        target_h: usize,
    ) -> Option<Self> {
        if target_w == 0 || target_h == 0 {
            return None;
        }
        let label = label.into();
        let (tight, cw, ch) = rasterize_tight_glyph_bitmap(font, &label)?;
        let natural_ar = cw as f32 / ch.max(1) as f32;
        let resized = resample_bilinear(&tight, cw, ch, target_w, target_h);
        let norm_pixels = normalize_zero_mean_unit(&resized)?;
        Some(Self {
            char_count: label.chars().count(),
            label,
            width: target_w,
            height: target_h,
            aspect_ratio: natural_ar,
            norm_pixels,
        })
    }
}

/// 封闭词表 ZNCC 单条候选匹配结果。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TextMatchCandidate {
    /// 命中条目在构建词表时的下标
    pub index: usize,
    pub label: String,
    /// 经宽长比一致性惩罚后的综合 ZNCC 分数（`[-1.0, 1.0]`）
    pub score: f32,
    /// 未加宽长比惩罚的原始 `best_shift_zncc` 分数（`[-1.0, 1.0]`）
    pub raw_zncc: f32,
}

/// 封闭词表 ZNCC 匹配结果（包含 Top-1、Top-2 及观测字块几何特征）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TextMatchResult {
    pub best: TextMatchCandidate,
    pub second: Option<TextMatchCandidate>,
    pub aspect_ratio: f32,
    pub bbox_size: (u32, u32),
}

impl TextMatchResult {
    /// Top-1 与 Top-2 的分数边际（无次佳候选时返回 `best.score.max(0.0)`）。
    pub fn margin(&self) -> f32 {
        match &self.second {
            Some(sec) => (self.best.score - sec.score).max(0.0),
            None => self.best.score.max(0.0),
        }
    }
}

/// 通用封闭词表中文/混排文本 ZNCC 匹配器。
///
/// 适合已知候选集合（如制作状态、Buff 名称、职业名、面板标题、任务名、阶段名等）的零训练离线识别。
#[derive(Debug, Clone)]
pub struct ClosedVocabMatcher {
    templates: Vec<(usize, TextTemplate)>,
}

impl ClosedVocabMatcher {
    /// 使用进程共享 CJK 字体（[`shared_cjk_font`]）和默认模板高度 `16px` 构建封闭词表匹配器。
    pub fn from_labels<S: AsRef<str>>(labels: &[S]) -> Option<Self> {
        let font = shared_cjk_font()?;
        Self::from_labels_with_font(font, labels, 16)
    }

    /// 使用显式指定的 `font` 与模板高度 `target_h` 构建封闭词表匹配器。
    pub fn from_labels_with_font<S: AsRef<str>>(
        font: &FontArc,
        labels: &[S],
        target_h: usize,
    ) -> Option<Self> {
        let mut templates = Vec::with_capacity(labels.len());
        for (index, label) in labels.iter().enumerate() {
            if let Some(tmpl) = TextTemplate::rasterize(font, label.as_ref(), target_h) {
                templates.push((index, tmpl));
            }
        }
        (!templates.is_empty()).then_some(Self { templates })
    }

    /// 返回已构建模板列表（每项为 `(原始词表下标, 模板)`）。
    pub fn templates(&self) -> &[(usize, TextTemplate)] {
        &self.templates
    }

    /// 对已提取的前景文字裁剪图执行封闭词表 ZNCC 匹配。
    pub fn match_crop(&self, crop: &TextForegroundCrop) -> Option<TextMatchResult> {
        if crop.width < 4 || crop.height < 4 || crop.pixels.len() < crop.width * crop.height {
            return None;
        }
        let obs_ar = crop.aspect_ratio();
        let mut resampled_cache: HashMap<(usize, usize), Vec<f32>> = HashMap::new();
        let mut scored: Vec<TextMatchCandidate> = Vec::with_capacity(self.templates.len());

        for (index, tmpl) in &self.templates {
            let ar_diff = (obs_ar - tmpl.aspect_ratio).abs();
            let max_ar_diff = (tmpl.aspect_ratio * 0.45).max(1.35);
            if ar_diff > max_ar_diff {
                continue;
            }
            let obs_vec = resampled_cache
                .entry((tmpl.width, tmpl.height))
                .or_insert_with(|| {
                    resample_bilinear(
                        &crop.pixels,
                        crop.width,
                        crop.height,
                        tmpl.width,
                        tmpl.height,
                    )
                });
            let raw_zncc = best_shift_zncc(obs_vec, &tmpl.norm_pixels, tmpl.width, tmpl.height);
            let penalty_grace = (tmpl.aspect_ratio * 0.20).max(0.45);
            let ar_penalty = if ar_diff > penalty_grace {
                ((ar_diff - penalty_grace) / tmpl.aspect_ratio.max(1.0)) * 0.45
            } else {
                0.0
            };
            let score = (raw_zncc - ar_penalty).clamp(-1.0, 1.0);
            scored.push(TextMatchCandidate {
                index: *index,
                label: tmpl.label.clone(),
                score,
                raw_zncc,
            });
        }

        scored.sort_by(|a, b| b.score.total_cmp(&a.score));
        let best = scored.first()?.clone();
        let second = scored.get(1).cloned();
        Some(TextMatchResult {
            best,
            second,
            aspect_ratio: obs_ar,
            bbox_size: (crop.width as u32, crop.height as u32),
        })
    }

    /// 直接从暗底面板 ROI 图像提取前景文字并执行封闭词表 ZNCC 匹配。
    pub fn match_dark_panel_roi(&self, roi: &RgbaImage) -> Option<TextMatchResult> {
        let crop = extract_dark_panel_text_crop(roi)?;
        self.match_crop(&crop)
    }
}

#[cfg(test)]
mod tests {
    use ab_glyph::{Font, PxScale, ScaleFont, point};
    use image::{Rgba, RgbaImage};

    use super::*;

    fn render_label_on_panel(
        font: &FontArc,
        label: &str,
        px_size: f32,
        bg: Rgba<u8>,
        fg: Rgba<u8>,
    ) -> RgbaImage {
        let scale = PxScale::from(px_size);
        let scaled = font.as_scaled(scale);
        let baseline = scaled.ascent().ceil() + 8.0;
        let letter_spacing = px_size * 0.04;

        let mut pen_x = 10.0f32;
        let mut glyphs = Vec::new();
        for ch in label.chars() {
            let gid = font.glyph_id(ch);
            let g = gid.with_scale_and_position(scale, point(pen_x, baseline));
            pen_x += scaled.h_advance(gid) + letter_spacing;
            if let Some(outlined) = font.outline_glyph(g) {
                glyphs.push(outlined);
            }
        }
        let w = (pen_x.ceil() as u32 + 12).max(24);
        let h = ((baseline - scaled.descent()).ceil() as u32 + 10).max(20);
        let mut img = RgbaImage::from_pixel(w, h, bg);
        for outlined in glyphs {
            let bounds = outlined.px_bounds();
            let ox = bounds.min.x.floor() as i32;
            let oy = bounds.min.y.floor() as i32;
            outlined.draw(|gx, gy, cov| {
                let x = ox + gx as i32;
                let y = oy + gy as i32;
                if x >= 0 && y >= 0 && (x as u32) < w && (y as u32) < h {
                    let px = img.get_pixel_mut(x as u32, y as u32);
                    let a = cov.clamp(0.0, 1.0);
                    for c in 0..3 {
                        let blended = f32::from(px[c]) * (1.0 - a) + f32::from(fg[c]) * a;
                        px[c] = blended.round().clamp(0.0, 255.0) as u8;
                    }
                }
            });
        }
        img
    }

    #[test]
    fn zncc_exact_shifted_and_mismatched_templates() {
        let Some(font) = shared_cjk_font() else {
            return;
        };
        let t_a =
            rasterize_text_template(font, "星际合金加工", 96, 16).expect("rasterize template A");
        let t_b =
            rasterize_text_template(font, "精密零件组装", 96, 16).expect("rasterize template B");

        let exact = best_shift_zncc(&t_a, &t_a, 96, 16);
        assert!(exact > 0.99, "self ZNCC should be ~1.0, got {exact}");

        // 构造向右平移 1px 的观测图，验证 ±1px 平移不变性
        let mut shifted = vec![0.0f32; 96 * 16];
        for y in 0..16 {
            for x in 1..96 {
                shifted[y * 96 + x] = t_a[y * 96 + (x - 1)];
            }
        }
        let shifted_score = best_shift_zncc(&shifted, &t_a, 96, 16);
        assert!(
            shifted_score > 0.95,
            "1px-shifted ZNCC should remain high, got {shifted_score}"
        );

        let mismatch = best_shift_zncc(&t_a, &t_b, 96, 16);
        assert!(
            mismatch < 0.55,
            "different labels should have much lower ZNCC, got {mismatch}"
        );
    }

    #[test]
    fn closed_vocab_matcher_identifies_cjk_and_mixed_labels_on_tinted_dark_panels() {
        let Some(font) = shared_cjk_font() else {
            return;
        };
        let vocab = [
            "精密零件加工",
            "耐热合金精炼",
            "高纯度能源封装",
            "工具阶段 1",
            "工具阶段 2",
            "研究数据达标",
        ];
        let matcher = ClosedVocabMatcher::from_labels(&vocab).expect("build matcher");
        assert_eq!(matcher.templates().len(), vocab.len());

        // 测试中性暗灰白字、深蓝底亮红字、深灰底亮金字
        let cases = [
            (
                0,
                22.0f32,
                Rgba([38, 38, 42, 255]),
                Rgba([238, 240, 244, 255]),
            ),
            (
                2,
                18.0f32,
                Rgba([26, 40, 66, 255]),
                Rgba([248, 72, 72, 255]),
            ),
            (
                3,
                24.0f32,
                Rgba([34, 38, 46, 255]),
                Rgba([252, 218, 74, 255]),
            ),
            (
                4,
                24.0f32,
                Rgba([34, 38, 46, 255]),
                Rgba([88, 236, 128, 255]),
            ),
            (
                5,
                20.0f32,
                Rgba([30, 44, 70, 255]),
                Rgba([240, 244, 248, 255]),
            ),
        ];

        for (expected_idx, px_size, bg, fg) in cases {
            let roi = render_label_on_panel(font, vocab[expected_idx], px_size, bg, fg);
            let res = matcher
                .match_dark_panel_roi(&roi)
                .unwrap_or_else(|| panic!("match failed for {}", vocab[expected_idx]));
            assert_eq!(
                res.best.index,
                expected_idx,
                "expected {}, got {} (score={:.3}, margin={:.3})",
                vocab[expected_idx],
                res.best.label,
                res.best.score,
                res.margin()
            );
            assert!(
                res.best.score >= 0.72,
                "score too low for {}: {:.3}",
                vocab[expected_idx],
                res.best.score
            );
            assert!(
                res.margin() >= 0.08,
                "margin too small for {}: {:.3}",
                vocab[expected_idx],
                res.margin()
            );
        }

        // 空白暗底面板应安全返回 None
        let blank = RgbaImage::from_pixel(120, 28, Rgba([36, 36, 40, 255]));
        assert!(matcher.match_dark_panel_roi(&blank).is_none());
    }
}
