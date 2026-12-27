use image::RgbaImage;
use serde::{Deserialize, Serialize};

use crate::ValuePair;
use crate::condition::rgb_to_hsv;

/// 数值读取模式：区分面板内部暗底数字与叠加在 3D 画面上的 HUD 数字
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DigitReadMode {
    /// 面板内深灰/带色暗底上的亮色数字（白/浅青/亮红/亮黄/亮绿，支持工次、耐久、进展、品质及通用面板数值）
    DarkPanel,
    /// `_ParameterWidget` 等叠加在 3D 场景上的带暗描边高亮白字（如 CP 数值）
    HudOverlay,
}

/// 单 ROI 数字串识别输出
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DigitReadResult {
    pub text: String,
    pub confidence: f32,
    pub glyph_count: usize,
}

/// 从 ROI 裁剪图像中识别单个无符号整数（自动忽略千分位逗号 `,`，如 `2`、`758`、`2,400`、`8,000`）
pub fn read_uint(roi: &RgbaImage, mode: DigitReadMode) -> Option<(u32, f32)> {
    let res = read_digit_string(roi, mode, false)?;
    let digits: String = res.text.chars().filter(char::is_ascii_digit).collect();
    if digits.is_empty() {
        return None;
    }
    let val = digits.parse::<u32>().ok()?;
    Some((val, res.confidence))
}

/// 从 ROI 裁剪图像中识别 `当前 / 上限` 分数对（自动忽略千分位逗号 `,`，如 `25 / 35`、`900/5622`、`3,313 / 30,000`、`8,000 / 7,900`）
pub fn read_fraction(roi: &RgbaImage, mode: DigitReadMode) -> Option<(ValuePair, f32)> {
    let res = read_digit_string(roi, mode, true)?;
    let pair = parse_fraction_text(&res.text)?;
    Some((pair, res.confidence))
}

/// 从 ROI 裁剪图像中识别 `MM:SS` 倒计时（如 `04:30`、`00:45`、`12:00`），返回 `(总秒数, 置信度)`。
/// 要求存在有效冒号分隔符且秒数位于 `0..60`。
pub fn read_mmss(roi: &RgbaImage, mode: DigitReadMode) -> Option<(u32, f32)> {
    let res = read_digit_string_with_delimiters(roi, mode, false, true)?;
    let total_secs = parse_mmss_text(&res.text)?;
    Some((total_secs, res.confidence))
}

/// 从 ROI 裁剪图像中识别由 `0-9`（及可选 `/`）组成的紧凑文本（自动忽略底部千分位逗号 `,`）
pub fn read_digit_string(
    roi: &RgbaImage,
    mode: DigitReadMode,
    allow_slash: bool,
) -> Option<DigitReadResult> {
    read_digit_string_with_delimiters(roi, mode, allow_slash, false)
}

/// 从 ROI 裁剪图像中识别由 `0-9`（及可选 `/`、`:`）组成的紧凑文本（自动忽略底部千分位逗号 `,`）
pub fn read_digit_string_with_delimiters(
    roi: &RgbaImage,
    mode: DigitReadMode,
    allow_slash: bool,
    allow_colon: bool,
) -> Option<DigitReadResult> {
    let (w, h) = roi.dimensions();
    if w < 4 || h < 6 {
        return None;
    }

    let mask = binarize_roi(roi, mode)?;
    let mut components = extract_components(&mask, w as usize, h as usize);
    if components.is_empty() {
        return None;
    }

    // 针对 HUD 叠加数字（如 CP 数值）：过滤掉上方紫色进度条残留与背景高光噪点
    if mode == DigitReadMode::HudOverlay {
        filter_hud_components(roi, &mut components, h as usize);
        if components.is_empty() {
            return None;
        }
    }

    // 选择占主导地位的水平文本行，剔除边框碎片/噪点
    let mut line_comps = select_dominant_line(&components, h as usize);
    if line_comps.is_empty() {
        return None;
    }

    // 过滤可能混入主行的底部低矮标点碎片（如高缩放下的千分位逗号 `,`）
    line_comps = filter_bottom_punctuation(line_comps);
    if line_comps.is_empty() {
        return None;
    }

    // 检测并切分可能粘连的双字符连通域
    line_comps = split_wide_components(&mask, w as usize, line_comps);
    line_comps.sort_by_key(|c| c.min_x);

    // 估算当前行典型数字宽度与高度（用于区分窄字符 `1` 和 `/`）
    let mut widths: Vec<usize> = line_comps.iter().map(ConnectedComponent::width).collect();
    widths.sort_unstable();
    let ref_width = if widths.len() >= 3 {
        // 用上四分位避免多个 `1` 或 `/` 拉低参考宽
        widths[(widths.len() * 2) / 3] as f32
    } else {
        widths[widths.len() - 1] as f32
    };

    let mut heights: Vec<usize> = line_comps.iter().map(ConnectedComponent::height).collect();
    heights.sort_unstable();
    let ref_height = heights[heights.len() / 2] as f32;

    let colon_gaps = if allow_colon {
        detect_colon_gaps(&mask, w as usize, h as usize, &line_comps, ref_height)
    } else {
        Vec::new()
    };

    let mut text = String::with_capacity(line_comps.len() + 2);
    let mut conf_sum = 0.0f32;
    let multiple_glyphs = line_comps.len() >= 2;

    for (idx, comp) in line_comps.iter().enumerate() {
        let (ch, score) = classify_component(
            &mask,
            w as usize,
            comp,
            ref_width,
            ref_height,
            multiple_glyphs,
            allow_slash,
        );
        text.push(ch);
        conf_sum += score;
        if allow_colon && colon_gaps.get(idx).copied().unwrap_or(false) {
            text.push(':');
        }
    }

    let avg_conf = (conf_sum / line_comps.len() as f32).clamp(0.0, 1.0);
    Some(DigitReadResult {
        glyph_count: text.chars().count(),
        text,
        confidence: avg_conf,
    })
}

fn parse_fraction_text(text: &str) -> Option<ValuePair> {
    if let Some((left, right)) = text.split_once('/') {
        let l: String = left.chars().filter(char::is_ascii_digit).collect();
        let r: String = right.chars().filter(char::is_ascii_digit).collect();
        if !l.is_empty() && !r.is_empty() {
            let cur = l.parse::<u32>().ok()?;
            let max = r.parse::<u32>().ok()?;
            if max > 0 {
                return Some(ValuePair::new(cur, max));
            }
        }
    }
    None
}

fn parse_mmss_text(text: &str) -> Option<u32> {
    let (left, right) = text.split_once(':')?;
    if right.contains(':') {
        return None;
    }
    let m_digits: String = left.chars().filter(char::is_ascii_digit).collect();
    let s_digits: String = right.chars().filter(char::is_ascii_digit).collect();
    if m_digits.is_empty() || m_digits.len() > 3 || s_digits.len() != 2 {
        return None;
    }
    let mins = m_digits.parse::<u32>().ok()?;
    let secs = s_digits.parse::<u32>().ok()?;
    if secs >= 60 {
        return None;
    }
    mins.checked_mul(60)?.checked_add(secs)
}

// ═══════════════════════════════════════════════════════════
// 二值化与连通域提取
// ═══════════════════════════════════════════════════════════

/// 将数字 ROI 二值化为长度为 `width * height` 的前景掩码（`1` 为前景、`0` 为背景）。
///
/// - [`DigitReadMode::DarkPanel`]：按分通道 25% 分位数估计暗底背景色，基于 `max((R-bg_r)+, (G-bg_g)+, (B-bg_b)+)`
///   做自适应阈值分割，同时稳定兼容白字、浅青字及暗底上的高饱和亮红/亮黄/亮绿字。
/// - [`DigitReadMode::HudOverlay`]：提取 3D 场景上带暗描边的高亮低饱和白字。
pub fn binarize_roi(roi: &RgbaImage, mode: DigitReadMode) -> Option<Vec<u8>> {
    let (w, h) = roi.dimensions();
    if w == 0 || h == 0 {
        return None;
    }
    let len = (w as usize) * (h as usize);
    let mut mask = vec![0u8; len];

    match mode {
        DigitReadMode::DarkPanel => {
            // 分通道 25% 分位数估计面板背景色，再取 max((R-bg_r)+, (G-bg_g)+, (B-bg_b)+)：
            // - 中性深灰底上与原 `max(R, G, B) - bg` 完全等价；
            // - 带色暗底（如深蓝/青灰面板）上对高饱和亮红（如上限红字 `8,000`）、亮黄、亮绿与浅青字保持高对比度。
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
            let bg_r = *bg_r_ref;
            let bg_g = *bg_g_ref;
            let bg_b = *bg_b_ref;
            let bg_max = bg_r.max(bg_g).max(bg_b);

            let mut diffs = Vec::with_capacity(len);
            for px in roi.pixels() {
                let dr = px[0].saturating_sub(bg_r);
                let dg = px[1].saturating_sub(bg_g);
                let db = px[2].saturating_sub(bg_b);
                diffs.push(dr.max(dg).max(db));
            }
            let mut sorted = diffs.clone();
            sorted.sort_unstable();
            // 单位数低耐久（如 `5 / 60`）或窄字形 `1` 的亮像素占比较少，取 99% 分位避免峰值被压低
            let peak_diff = sorted[(len * 99) / 100].max(sorted[(len * 98) / 100]);
            if peak_diff < 42 {
                return None;
            }
            // 同时兼容左侧亮青/亮红/亮黄/亮绿字与右侧灰白 `/ 60`：采用略保守系数 0.40 避免低对比度上限数字断裂
            let abs_thresh = (f32::from(bg_max) + (f32::from(peak_diff) * 0.40).max(34.0))
                .round()
                .clamp(58.0, 238.0) as u8;
            let diff_thresh = abs_thresh.saturating_sub(bg_max).max(1);

            let mut fg_count = 0usize;
            for (i, &val) in diffs.iter().enumerate() {
                if val >= diff_thresh {
                    mask[i] = 1;
                    fg_count += 1;
                }
            }
            if fg_count < 4 {
                return None;
            }
            Some(mask)
        }
        DigitReadMode::HudOverlay => {
            // HUD 数值：高亮低饱和白字（排除紫色 CP 条 S>0.35 与浅灰亮石地面背景 V<0.78）
            // 顶部极少数像素可能落在紫色进度条边框内，仍保留全图由色饱和度与组件几何筛选
            let mut fg_count = 0usize;
            for y in 0..h {
                for x in 0..w {
                    let px = roi.get_pixel(x, y);
                    let (_hue, sat, val) = rgb_to_hsv(px[0], px[1], px[2]);
                    if val >= 0.78 && sat <= 0.24 {
                        mask[(y as usize) * (w as usize) + (x as usize)] = 1;
                        fg_count += 1;
                    }
                }
            }
            if fg_count < 6 {
                return None;
            }
            Some(mask)
        }
    }
}

/// 二值掩码中的 8-邻域前景连通域
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConnectedComponent {
    pub min_x: usize,
    pub max_x: usize,
    pub min_y: usize,
    pub max_y: usize,
    pub area: usize,
    pub pixels: Vec<(usize, usize)>,
}

impl ConnectedComponent {
    pub fn width(&self) -> usize {
        self.max_x - self.min_x + 1
    }

    pub fn height(&self) -> usize {
        self.max_y - self.min_y + 1
    }

    pub fn center_x(&self) -> f32 {
        (self.min_x + self.max_x) as f32 * 0.5
    }

    pub fn center_y(&self) -> f32 {
        (self.min_y + self.max_y) as f32 * 0.5
    }
}

/// 从二值掩码提取 8-邻域前景连通域（默认字形门槛：`area >= 5, width >= 2, height >= 5`）。
pub fn extract_components(mask: &[u8], w: usize, h: usize) -> Vec<ConnectedComponent> {
    extract_components_min(mask, w, h, 5, 2, 5)
}

/// 从二值掩码提取满足最小面积与最小包围盒尺寸的 8-邻域前景连通域（可用于标点、指示点或小图标检测）。
pub fn extract_components_min(
    mask: &[u8],
    w: usize,
    h: usize,
    min_area: usize,
    min_w: usize,
    min_h: usize,
) -> Vec<ConnectedComponent> {
    let needed = w.saturating_mul(h);
    if w == 0 || h == 0 || mask.len() < needed {
        return Vec::new();
    }
    let mut visited = vec![false; needed];
    let mut comps = Vec::new();
    let mut stack = Vec::new();

    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            if mask[idx] == 0 || visited[idx] {
                continue;
            }
            visited[idx] = true;
            stack.push((x, y));

            let mut min_x = x;
            let mut max_x = x;
            let mut min_y = y;
            let mut max_y = y;
            let mut pixels = Vec::new();

            while let Some((cx, cy)) = stack.pop() {
                pixels.push((cx, cy));
                min_x = min_x.min(cx);
                max_x = max_x.max(cx);
                min_y = min_y.min(cy);
                max_y = max_y.max(cy);

                let y0 = cy.saturating_sub(1);
                let y1 = (cy + 1).min(h - 1);
                let x0 = cx.saturating_sub(1);
                let x1 = (cx + 1).min(w - 1);
                for ny in y0..=y1 {
                    for nx in x0..=x1 {
                        let nidx = ny * w + nx;
                        if mask[nidx] != 0 && !visited[nidx] {
                            visited[nidx] = true;
                            stack.push((nx, ny));
                        }
                    }
                }
            }

            let ch = max_y - min_y + 1;
            let cw = max_x - min_x + 1;
            if pixels.len() >= min_area && ch >= min_h && cw >= min_w {
                comps.push(ConnectedComponent {
                    min_x,
                    max_x,
                    min_y,
                    max_y,
                    area: pixels.len(),
                    pixels,
                });
            }
        }
    }

    comps
}

fn filter_hud_components(roi: &RgbaImage, comps: &mut Vec<ConnectedComponent>, roi_h: usize) {
    let (w, h) = roi.dimensions();
    let min_h = ((roi_h as f32) * 0.34).round().max(6.0) as usize;
    let max_h = ((roi_h as f32) * 0.94).round() as usize;

    comps.retain(|c| {
        let ch = c.height();
        let cw = c.width();
        if ch < min_h || ch > max_h || cw > roi_h * 3 {
            return false;
        }
        // FF14 参数数字外圈自带暗色描边/阴影，检查 2px 外环中存在暗像素以排除大块白色天空/地面反光
        let x0 = c.min_x.saturating_sub(2) as u32;
        let x1 = (c.max_x + 2).min(w as usize - 1) as u32;
        let y0 = c.min_y.saturating_sub(2) as u32;
        let y1 = (c.max_y + 2).min(h as usize - 1) as u32;
        let mut ring_total = 0u32;
        let mut ring_dark = 0u32;
        for y in y0..=y1 {
            for x in x0..=x1 {
                let on_border = x == x0 || x == x1 || y == y0 || y == y1;
                if !on_border {
                    continue;
                }
                let px = roi.get_pixel(x, y);
                let luma = px[0].max(px[1]).max(px[2]);
                ring_total += 1;
                if luma < 170 {
                    ring_dark += 1;
                }
            }
        }
        ring_total == 0 || (ring_dark as f32 / ring_total as f32) >= 0.18
    });
}

/// 从连通域集合中选出累计前景面积最大的主水平文本行（自动剔除上下边框与孤立噪点）。
pub fn select_dominant_line(comps: &[ConnectedComponent], roi_h: usize) -> Vec<ConnectedComponent> {
    if comps.len() <= 1 {
        return comps.to_vec();
    }

    // 过滤极端矮小噪点与细长水平边框/进度条残片（同时兼容含较大上下留白的高 ROI 内的小字号数字，
    // 例如 Windows 微软雅黑 18px 渲染时 `12px` 平顶数字位于 `43px` 高画布中，占高约 27.9%）
    let min_h = ((roi_h as f32) * 0.16).max(5.0);
    let bar_max_h = (roi_h as f32) * 0.30;
    let candidates: Vec<&ConnectedComponent> = comps
        .iter()
        .filter(|c| {
            let ch = c.height() as f32;
            let is_thin_wide_bar = c.width() > c.height().saturating_mul(4) && ch < bar_max_h;
            ch >= min_h && !is_thin_wide_bar
        })
        .collect();
    if candidates.is_empty() {
        return Vec::new();
    }

    // 找到累计前景像素面积最大的垂直水平带
    let mut best_group: Vec<ConnectedComponent> = Vec::new();
    let mut best_mass = 0usize;

    for anchor in &candidates {
        let ay = anchor.center_y();
        let ah = anchor.height() as f32;
        let tol_y = (ah * 0.42).max(4.0);
        let mut group = Vec::new();
        let mut mass = 0usize;
        for &c in &candidates {
            let cy = c.center_y();
            let ch = c.height() as f32;
            let height_ok = ch >= ah * 0.55 && ch <= ah * 1.65;
            if (cy - ay).abs() <= tol_y && height_ok {
                mass += c.area;
                group.push(c.clone());
            }
        }
        if mass > best_mass {
            best_mass = mass;
            best_group = group;
        }
    }

    best_group
}

/// 过滤混入主文本行的底部低矮标点（如高缩放下的千分位逗号 `,` 或小数点 `.`），
/// 保证不影响任意正常高度数字 `0-9` 或斜杠 `/`。
fn filter_bottom_punctuation(comps: Vec<ConnectedComponent>) -> Vec<ConnectedComponent> {
    if comps.len() < 2 {
        return comps;
    }
    let max_h = comps
        .iter()
        .map(ConnectedComponent::height)
        .max()
        .unwrap_or(0);
    if max_h < 6 {
        return comps;
    }

    let tall: Vec<&ConnectedComponent> = comps
        .iter()
        .filter(|c| (c.height() as f32) >= (max_h as f32 * 0.72))
        .collect();
    if tall.is_empty() {
        return comps;
    }

    let mut tall_hs: Vec<usize> = tall.iter().map(|c| c.height()).collect();
    tall_hs.sort_unstable();
    let ref_h = tall_hs[tall_hs.len() / 2] as f32;

    let mut tall_tops: Vec<usize> = tall.iter().map(|c| c.min_y).collect();
    tall_tops.sort_unstable();
    let ref_top = tall_tops[tall_tops.len() / 2] as f32;

    let mut tall_ws: Vec<usize> = tall.iter().map(|c| c.width()).collect();
    tall_ws.sort_unstable();
    let ref_w = tall_ws[(tall_ws.len() * 2) / 3] as f32;

    comps
        .into_iter()
        .filter(|c| {
            let ch = c.height() as f32;
            let cw = c.width() as f32;
            let is_low_punct = ch <= ref_h * 0.70
                && (c.min_y as f32) >= ref_top + ref_h * 0.42
                && cw <= ref_w * 0.80
                && cw <= ref_h * 0.60;
            !is_low_punct
        })
        .collect()
}

/// 检测相邻数字连通域之间的水平间隙内是否存在冒号 `:`（上下对齐的一对小圆点）
fn detect_colon_gaps(
    mask: &[u8],
    img_w: usize,
    img_h: usize,
    line_comps: &[ConnectedComponent],
    ref_height: f32,
) -> Vec<bool> {
    if line_comps.len() < 2 || ref_height < 6.0 {
        return vec![false; line_comps.len().saturating_sub(1)];
    }

    let mut non_line_mask = mask.to_vec();
    for comp in line_comps {
        for &(x, y) in &comp.pixels {
            let idx = y * img_w + x;
            if idx < non_line_mask.len() {
                non_line_mask[idx] = 0;
            }
        }
    }

    let min_dot_area = if ref_height < 11.0 { 1 } else { 2 };
    let max_dot_h = (ref_height * 0.44).max(3.0);
    let max_dot_w = (ref_height * 0.48).max(4.0);
    let small_comps = extract_components_min(&non_line_mask, img_w, img_h, min_dot_area, 1, 1);

    let line_y0 = line_comps.iter().map(|c| c.min_y).min().unwrap_or(0);
    let line_y1 = line_comps.iter().map(|c| c.max_y).max().unwrap_or(0);
    let line_h = (line_y1.saturating_sub(line_y0) + 1).max(1) as f32;

    let dots: Vec<&ConnectedComponent> = small_comps
        .iter()
        .filter(|c| {
            let ch = c.height() as f32;
            let cw = c.width() as f32;
            ch <= max_dot_h
                && cw <= max_dot_w
                && c.min_y >= line_y0.saturating_sub(1)
                && c.max_y <= line_y1 + 2
        })
        .collect();

    let mut has_colon = vec![false; line_comps.len() - 1];
    for (idx, pair) in line_comps.windows(2).enumerate() {
        let left = &pair[0];
        let right = &pair[1];
        let lo_x = left.max_x.saturating_sub(1) as f32;
        let hi_x = (right.min_x + 1) as f32;
        if lo_x >= hi_x {
            continue;
        }

        let gap_dots: Vec<&ConnectedComponent> = dots
            .iter()
            .copied()
            .filter(|d| {
                let cx = d.center_x();
                cx > left.center_x() && cx < right.center_x() && cx >= lo_x && cx <= hi_x
            })
            .collect();

        if gap_dots.len() < 2 {
            continue;
        }

        let max_dx = (line_h * 0.25).max(2.0);
        'pair_search: for i in 0..gap_dots.len() {
            for j in (i + 1)..gap_dots.len() {
                let (upper, lower) = if gap_dots[i].center_y() <= gap_dots[j].center_y() {
                    (gap_dots[i], gap_dots[j])
                } else {
                    (gap_dots[j], gap_dots[i])
                };
                if upper.max_y >= lower.min_y {
                    continue;
                }
                if (upper.center_x() - lower.center_x()).abs() > max_dx {
                    continue;
                }
                let u_cy = (upper.center_y() - line_y0 as f32) / line_h;
                let l_cy = (lower.center_y() - line_y0 as f32) / line_h;
                let dy = l_cy - u_cy;
                let area_ok = upper.area.max(lower.area) <= upper.area.min(lower.area) * 4 + 2;
                if (0.10..=0.56).contains(&u_cy)
                    && (0.48..=0.96).contains(&l_cy)
                    && dy >= 0.22
                    && area_ok
                {
                    has_colon[idx] = true;
                    break 'pair_search;
                }
            }
        }
    }
    has_colon
}

/// 检测并按列投影谷底切分可能粘连的多数字连通域（兼容紧凑细高体、常规中宽体与耐久宽方体）。
pub fn split_wide_components(
    mask: &[u8],
    img_w: usize,
    comps: Vec<ConnectedComponent>,
) -> Vec<ConnectedComponent> {
    if comps.is_empty() || img_w == 0 {
        return comps;
    }

    let mut heights: Vec<usize> = comps.iter().map(ConnectedComponent::height).collect();
    heights.sort_unstable();
    let med_h = heights[heights.len() / 2].max(1);

    // 区分两类 FF14 数字字体：
    // 1. 进展/品质栏细高紧凑字体：正常单字宽长比约 0.35~0.48（如 10x27），双字粘连（如 `44` in `4410/5130`）
    //    宽长比约 0.72~0.98；若沿用耐久宽方体的 `0.45` 过滤与 `aspect >= 1.05` 门槛会完全漏切！
    // 2. 耐久/工次栏宽方体：正常单字宽长比约 1.1~1.65，需保留严格门槛防把单个 `0`/`5`/`6` 误切开。
    let mut condensed_peers: Vec<usize> = comps
        .iter()
        .filter(|c| {
            let a = c.width() as f32 / c.height().max(1) as f32;
            (0.30..=0.58).contains(&a)
        })
        .map(ConnectedComponent::width)
        .collect();
    let wide_peer_count = comps
        .iter()
        .filter(|c| (c.width() as f32 / c.height().max(1) as f32) >= 0.95)
        .count();
    let is_condensed_line =
        condensed_peers.len() >= 2 && wide_peer_count <= condensed_peers.len() / 2;

    let ref_w = if is_condensed_line {
        condensed_peers.sort_unstable();
        condensed_peers[condensed_peers.len() / 2].max(1)
    } else {
        // 非细高行（角色面板常规体 0.60~0.78 与耐久宽方体 1.1~1.65）：
        // 过滤偏窄的 `1` / `/`（aspect < 0.55，兼容工次栏 `41` 中的 `1`）后取中位数，
        // 防止 4 位数粘连成 3 块（如 `[9, 9, 19]`）时把粘连块本身选作 `ref_w`！
        let mut normal_widths: Vec<usize> = comps
            .iter()
            .filter(|c| (c.width() as f32) >= (c.height() as f32 * 0.55))
            .map(ConnectedComponent::width)
            .collect();
        if normal_widths.is_empty() {
            normal_widths = comps.iter().map(ConnectedComponent::width).collect();
        }
        normal_widths.sort_unstable();
        if normal_widths.len() >= 3 {
            normal_widths[normal_widths.len() / 2].max(1)
        } else if normal_widths.len() == 2 {
            // 若 2 块中较宽者已明显超过较窄者的 1.65×，说明较宽者是双字粘连，取较窄单字为参考宽
            if normal_widths[1] as f32 > normal_widths[0] as f32 * 1.65 {
                normal_widths[0].max(1)
            } else {
                normal_widths[1].max(1)
            }
        } else {
            normal_widths[0].max(1)
        }
    };
    let is_medium_line = !is_condensed_line && (ref_w as f32 / med_h as f32) <= 0.85;
    let peer_count = if is_condensed_line {
        condensed_peers.len()
    } else {
        comps
            .iter()
            .filter(|c| (c.width() as f32) >= (c.height() as f32 * 0.55))
            .count()
            .max(1)
    };

    let mut out = Vec::with_capacity(comps.len() + 2);
    let mut worklist: Vec<(ConnectedComponent, u8)> = comps.into_iter().map(|c| (c, 0)).collect();
    // 保持原始从左到右处理顺序
    worklist.reverse();
    while let Some((comp, depth)) = worklist.pop() {
        let cw = comp.width();
        let ch = comp.height();
        let aspect = cw as f32 / ch.max(1) as f32;
        let should_split = if depth >= 3 || cw < 10 {
            false
        } else if is_condensed_line {
            let too_wide_condensed = cw as f32 > ref_w as f32 * 1.58 && aspect >= 0.62;
            let too_wide_absolute = cw as f32 > (med_h as f32 * 1.15).max(ch as f32 * 1.15);
            too_wide_condensed || too_wide_absolute
        } else if is_medium_line {
            // 角色面板等常规中宽数字（单字 aspect ≈ 0.60~0.78）：双字粘连如 `55`/`99`/`94` 宽约 1.25~1.65×h
            // 要求 aspect >= 1.15 彻底杜绝工次栏单个宽 `4`（如 `41`）被误切
            let too_wide_vs_peers =
                peer_count >= 2 && cw as f32 > ref_w as f32 * 1.62 && aspect >= 1.15;
            let too_wide_absolute = cw as f32 > (med_h as f32 * 1.38).max(ch as f32 * 1.38);
            too_wide_vs_peers || too_wide_absolute
        } else {
            let too_wide_vs_peers = peer_count >= 2 && cw as f32 > ref_w as f32 * 1.72;
            let too_wide_absolute = cw as f32 > (med_h as f32 * 2.15).max(ch as f32 * 2.15);
            (too_wide_vs_peers || too_wide_absolute) && aspect >= 1.05
        };

        if should_split {
            let allow_double_run = (is_condensed_line && cw as f32 >= ref_w as f32 * 1.78)
                || (is_medium_line && cw as f32 >= ref_w as f32 * 1.72);
            if let Some((left, right)) = try_split_component(
                mask,
                img_w,
                &comp,
                is_condensed_line || is_medium_line,
                allow_double_run,
            ) {
                worklist.push((right, depth + 1));
                worklist.push((left, depth + 1));
                continue;
            }
        }
        out.push(comp);
    }
    out
}

fn try_split_component(
    mask: &[u8],
    img_w: usize,
    comp: &ConnectedComponent,
    is_condensed_line: bool,
    allow_condensed_double_run: bool,
) -> Option<(ConnectedComponent, ConnectedComponent)> {
    let cw = comp.width();
    let ch = comp.height();
    let mut col_counts = vec![0usize; cw];
    for &(x, _y) in &comp.pixels {
        col_counts[x - comp.min_x] += 1;
    }

    let search_l = cw / 4;
    let search_r = (cw * 3) / 4;
    let mid_offset = cw / 2;
    let mut best_col: Option<(usize, usize, usize, usize)> = None; // (runs, count, dist_mid, offset)
    for (offset, &cnt) in col_counts.iter().enumerate().take(search_r).skip(search_l) {
        let split_x = comp.min_x + offset;
        let mut col_runs = 0usize;
        let mut in_run = false;
        for y in comp.min_y..=comp.max_y {
            let on = mask[y * img_w + split_x] != 0;
            if on && !in_run {
                col_runs += 1;
                in_run = true;
            } else if !on {
                in_run = false;
            }
        }
        let dist_mid = offset.abs_diff(mid_offset);
        let key = (col_runs, cnt, dist_mid, offset);
        if best_col.is_none_or(|b| key < b) {
            best_col = Some(key);
        }
    }

    let (col_runs, best_val, _dist_mid, split_offset) = best_col?;
    // 关键保护：
    // - 宽方体行仅在谷底明显较薄（<= ch/4）且最多 1 段竖向连通段时切分，防止误切单个 `0`/`4`/`5`/`6`/`8`；
    // - 细高紧凑行（进展/品质）中两字粘连（如 `44` 仅横杠相连，`col_runs == 1`）放宽谷底到 ch/3；
    //   若宽度已达单字参考宽的 >= 1.78×（绝不可能是单字），允许最多 2 段极薄抗锯齿粘连切分。
    let max_runs = if allow_condensed_double_run { 2 } else { 1 };
    if col_runs > max_runs {
        return None;
    }
    let max_val = if col_runs >= 2 {
        (ch * 2 / 5).max(4)
    } else if is_condensed_line {
        (ch / 3).max(3)
    } else {
        (ch / 4).max(2)
    };
    if best_val > max_val {
        return None;
    }

    let split_x = comp.min_x + split_offset;

    let mut left_px = Vec::new();
    let mut right_px = Vec::new();
    for &(x, y) in &comp.pixels {
        if x < split_x {
            left_px.push((x, y));
        } else if x > split_x || mask[y * img_w + x] != 0 {
            right_px.push((x, y));
        }
    }

    let left = build_component_from_pixels(left_px)?;
    let right = build_component_from_pixels(right_px)?;
    Some((left, right))
}

fn build_component_from_pixels(pixels: Vec<(usize, usize)>) -> Option<ConnectedComponent> {
    if pixels.len() < 4 {
        return None;
    }
    let mut min_x = usize::MAX;
    let mut max_x = 0;
    let mut min_y = usize::MAX;
    let mut max_y = 0;
    for &(x, y) in &pixels {
        min_x = min_x.min(x);
        max_x = max_x.max(x);
        min_y = min_y.min(y);
        max_y = max_y.max(y);
    }
    Some(ConnectedComponent {
        min_x,
        max_x,
        min_y,
        max_y,
        area: pixels.len(),
        pixels,
    })
}

// ═══════════════════════════════════════════════════════════
// 缩放无关字形归一化、孔洞拓扑与多风格模板分类
// ═══════════════════════════════════════════════════════════

const NORM_W: usize = 12;
const NORM_H: usize = 16;

#[derive(Debug, Clone)]
struct HoleInfo {
    cy_norm: f32,
    h_span_norm: f32,
    area_ratio: f32,
}

fn analyze_holes(comp: &ConnectedComponent) -> Vec<HoleInfo> {
    let bw = comp.width();
    let bh = comp.height();
    let pw = bw + 2;
    let ph = bh + 2;
    let mut grid = vec![0u8; pw * ph];
    for &(x, y) in &comp.pixels {
        let gx = x - comp.min_x + 1;
        let gy = y - comp.min_y + 1;
        grid[gy * pw + gx] = 1;
    }

    // 从外围 1px 背景框泛洪，标记所有连通到外部的背景像素
    let mut visited = vec![false; pw * ph];
    let mut stack = vec![(0usize, 0usize)];
    visited[0] = true;
    while let Some((x, y)) = stack.pop() {
        for (nx, ny) in [
            (x.wrapping_sub(1), y),
            (x + 1, y),
            (x, y.wrapping_sub(1)),
            (x, y + 1),
        ] {
            if nx < pw && ny < ph {
                let idx = ny * pw + nx;
                if grid[idx] == 0 && !visited[idx] {
                    visited[idx] = true;
                    stack.push((nx, ny));
                }
            }
        }
    }

    let min_hole_area = if bw * bh <= 120 {
        1
    } else {
        ((bw * bh) / 90).max(2)
    };
    let mut holes = Vec::new();
    for y in 1..=bh {
        for x in 1..=bw {
            let idx = y * pw + x;
            if grid[idx] != 0 || visited[idx] {
                continue;
            }
            visited[idx] = true;
            stack.push((x, y));
            let mut area = 0usize;
            let mut sum_y = 0usize;
            let mut min_y = y;
            let mut max_y = y;
            while let Some((cx, cy)) = stack.pop() {
                area += 1;
                sum_y += cy - 1;
                min_y = min_y.min(cy);
                max_y = max_y.max(cy);
                for (nx, ny) in [
                    (cx.wrapping_sub(1), cy),
                    (cx + 1, cy),
                    (cx, cy.wrapping_sub(1)),
                    (cx, cy + 1),
                ] {
                    if nx < pw && ny < ph {
                        let nidx = ny * pw + nx;
                        if grid[nidx] == 0 && !visited[nidx] {
                            visited[nidx] = true;
                            stack.push((nx, ny));
                        }
                    }
                }
            }
            if area >= min_hole_area {
                holes.push(HoleInfo {
                    cy_norm: (sum_y as f32 / area as f32) / bh.max(1) as f32,
                    h_span_norm: (max_y - min_y + 1) as f32 / bh.max(1) as f32,
                    area_ratio: area as f32 / (bw * bh).max(1) as f32,
                });
            }
        }
    }
    holes
}

fn normalize_glyph(comp: &ConnectedComponent) -> [f32; NORM_W * NORM_H] {
    let bw = comp.width();
    let bh = comp.height();
    let mut raw = vec![0.0f32; bw * bh];
    for &(x, y) in &comp.pixels {
        raw[(y - comp.min_y) * bw + (x - comp.min_x)] = 1.0;
    }

    let mut norm = [0.0f32; NORM_W * NORM_H];
    for ny in 0..NORM_H {
        let sy0 = (ny as f32 / NORM_H as f32) * bh as f32;
        let sy1 = ((ny + 1) as f32 / NORM_H as f32) * bh as f32;
        for nx in 0..NORM_W {
            let sx0 = (nx as f32 / NORM_W as f32) * bw as f32;
            let sx1 = ((nx + 1) as f32 / NORM_W as f32) * bw as f32;

            let y_start = sy0.floor() as usize;
            let y_end = (sy1.ceil() as usize).min(bh).max(y_start + 1);
            let x_start = sx0.floor() as usize;
            let x_end = (sx1.ceil() as usize).min(bw).max(x_start + 1);

            let mut acc = 0.0f32;
            let mut w_acc = 0.0f32;
            for iy in y_start..y_end {
                let oy = ((iy + 1) as f32).min(sy1) - (iy as f32).max(sy0);
                let oy = oy.max(0.05);
                for ix in x_start..x_end {
                    let ox = ((ix + 1) as f32).min(sx1) - (ix as f32).max(sx0);
                    let ox = ox.max(0.05);
                    let w = ox * oy;
                    acc += raw[iy * bw + ix] * w;
                    w_acc += w;
                }
            }
            norm[ny * NORM_W + nx] = if w_acc > 0.0 { acc / w_acc } else { 0.0 };
        }
    }
    norm
}

fn smooth_grid(src: &[f32; NORM_W * NORM_H]) -> [f32; NORM_W * NORM_H] {
    let mut tmp = [0.0f32; NORM_W * NORM_H];
    for y in 0..NORM_H {
        for x in 0..NORM_W {
            let l = src[y * NORM_W + x.saturating_sub(1)];
            let c = src[y * NORM_W + x];
            let r = src[y * NORM_W + (x + 1).min(NORM_W - 1)];
            tmp[y * NORM_W + x] = 0.25 * l + 0.50 * c + 0.25 * r;
        }
    }
    let mut out = [0.0f32; NORM_W * NORM_H];
    for y in 0..NORM_H {
        let yu = y.saturating_sub(1);
        let yd = (y + 1).min(NORM_H - 1);
        for x in 0..NORM_W {
            out[y * NORM_W + x] = 0.25 * tmp[yu * NORM_W + x]
                + 0.50 * tmp[y * NORM_W + x]
                + 0.25 * tmp[yd * NORM_W + x];
        }
    }
    out
}

fn cosine_sim(a: &[f32; NORM_W * NORM_H], b: &[f32; NORM_W * NORM_H]) -> f32 {
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for i in 0..(NORM_W * NORM_H) {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    if na <= 1e-6 || nb <= 1e-6 {
        return 0.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

fn zone_mean(grid: &[f32; NORM_W * NORM_H], x0: usize, x1: usize, y0: usize, y1: usize) -> f32 {
    let mut sum = 0.0f32;
    let mut cnt = 0usize;
    for y in y0..y1 {
        for x in x0..x1 {
            sum += grid[y * NORM_W + x];
            cnt += 1;
        }
    }
    if cnt == 0 { 0.0 } else { sum / cnt as f32 }
}

/// 检查字符是否为明显右上→左下斜杠 `/`
fn slash_score(norm: &[f32; NORM_W * NORM_H], holes: &[HoleInfo]) -> f32 {
    if !holes.is_empty() {
        return 0.0;
    }
    let tl = zone_mean(norm, 0, 4, 0, 5);
    let br = zone_mean(norm, 8, 12, 11, 16);
    let tr = zone_mean(norm, 7, 12, 0, 5);
    let bl = zone_mean(norm, 0, 5, 11, 16);

    // 每行质心应从右上单调移向左下
    let mut top_x = 0.0f32;
    let mut top_w = 0.0f32;
    let mut bot_x = 0.0f32;
    let mut bot_w = 0.0f32;
    let mut row_fill_sum = 0.0f32;
    for y in 0..NORM_H {
        let mut rsum = 0.0f32;
        for x in 0..NORM_W {
            let v = norm[y * NORM_W + x];
            rsum += v;
            if y < 4 {
                top_x += x as f32 * v;
                top_w += v;
            } else if y >= NORM_H - 4 {
                bot_x += x as f32 * v;
                bot_w += v;
            }
        }
        row_fill_sum += rsum / NORM_W as f32;
    }
    let avg_row_fill = row_fill_sum / NORM_H as f32;
    let top_cx = if top_w > 1e-4 {
        top_x / top_w / (NORM_W - 1) as f32
    } else {
        0.5
    };
    let bot_cx = if bot_w > 1e-4 {
        bot_x / bot_w / (NORM_W - 1) as f32
    } else {
        0.5
    };
    let slant = top_cx - bot_cx; // 正值表示右上到左下

    if tl < 0.14 && br < 0.14 && tr > 0.25 && bl > 0.25 && slant > 0.42 && avg_row_fill < 0.45 {
        let diag_tpl = smooth_grid(&template_grid(SLASH_TEMPLATE));
        let sim = cosine_sim(&smooth_grid(norm), &diag_tpl);
        (sim * 0.65 + (slant * 0.45).min(0.35)).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

fn classify_component(
    _mask: &[u8],
    _img_w: usize,
    comp: &ConnectedComponent,
    ref_width: f32,
    ref_height: f32,
    multiple_glyphs: bool,
    allow_slash: bool,
) -> (char, f32) {
    let holes = analyze_holes(comp);
    let norm = normalize_glyph(comp);
    let smooth = smooth_grid(&norm);

    // 1. 优先检测斜杠 `/`（仅在分数模式下允许）
    if allow_slash {
        let s_score = slash_score(&norm, &holes);
        if s_score >= 0.72 {
            return ('/', s_score);
        }
    }

    let cw = comp.width() as f32;
    let ch = comp.height() as f32;
    let rel_w = cw / ref_width.max(1.0);
    let aspect = cw / ch.max(1.0);
    let _rel_h = ch / ref_height.max(1.0);

    // 结构区域均值（12x16 网格）
    let top_bar = zone_mean(&norm, 1, 11, 0, 3);
    let bot_bar = zone_mean(&norm, 1, 11, 13, 16);
    let mid_bar = zone_mean(&norm, 3, 9, 6, 10);
    let ul = zone_mean(&norm, 0, 4, 2, 7);
    let ul_gap = zone_mean(&norm, 0, 4, 4, 7);
    let ur = zone_mean(&norm, 8, 12, 2, 7);
    let ur_gap = zone_mean(&norm, 8, 12, 3, 6);
    let ll = zone_mean(&norm, 0, 4, 9, 14);
    let ll_gap = zone_mean(&norm, 0, 4, 9, 12);
    let ll_diag = zone_mean(&norm, 0, 5, 10, 15);
    let lr = zone_mean(&norm, 8, 12, 9, 14);
    let lr_wall = zone_mean(&norm, 8, 12, 10, 14);
    let bot_left = zone_mean(&norm, 0, 6, 13, 16);
    let mid_left = zone_mean(&norm, 0, 5, 5, 13);
    let crossbar_4 = zone_mean(&norm, 0, 9, 7, 12);
    let left_crossbar_4 = zone_mean(&norm, 0, 5, 7, 12);
    let top_left_corner = zone_mean(&norm, 0, 4, 0, 3);
    // `1` vs `7` 关键拓扑判别区：
    // - 真实与合成 `7` 的顶横杠均在最顶行贯通至左上角（`top_left_row0` 接近 1.0），且无底横脚；
    // - FF14 大/中号斜衬线 `1`（工次 `1`/`11`、`11250`、`掌握 1`）顶左角为空、右侧为直贯底部的竖干；
    // - FF14「内静」角标斜体衬线 `1`（`内静 1`/`10`）顶左角为空且底部带水平横脚。
    let top_left_row0 = zone_mean(&norm, 0, 4, 0, 1);
    let top_left_top = zone_mean(&norm, 0, 4, 0, 2);
    let bot_right = zone_mean(&norm, 7, 12, 11, 16);
    let bot_foot = zone_mean(&norm, 1, 11, 14, 16);

    // 检查各孔洞分布特征
    let hole_count = holes.len();
    let has_two_stacked_holes = hole_count >= 2
        && holes.iter().any(|h| h.cy_norm < 0.50)
        && holes.iter().any(|h| h.cy_norm > 0.50);
    let has_big_center_hole = hole_count == 1
        && (0.36..=0.64).contains(&holes[0].cy_norm)
        && holes[0].h_span_norm >= 0.42
        && holes[0].area_ratio >= 0.12;
    let has_upper_hole = hole_count == 1 && holes[0].cy_norm < 0.49;
    let has_lower_hole = hole_count == 1 && holes[0].cy_norm > 0.49;

    // 检查窄垂直杆与两类 FF14 衬线 `1` 特征：
    // 1. FF14 100% (HD) 缩放下的进展/品质细高紧凑数字（如 `0/12300`、`903/2500`）单字约 5~6×17~19
    //    （aspect ≈ 0.29~0.333），而同行真实 `1` 更窄（约 2~3×18，aspect ≈ 0.11~0.20 且 rel_w < 0.65）。
    //    旧逻辑无条件用 `aspect < 0.34` 判定 `is_narrow`，会恰好在 100% 缩放处把无孔洞的紧凑 `2`/`3`
    //    系统性误判为 `1`（60%/150%/200% 缩放下宽高比 ≥ 0.36 未触及该悬崖）。
    // 2. 全为 `1` 的多字行（如 `11`）里 `rel_w == 1.0`，其真竖杆宽高比 `< 0.25` 或缺乏上下双横杠结构。
    let has_two_or_three_bars = top_bar > 0.24 && bot_bar > 0.24;
    let has_seven_top = top_left_row0 >= 0.55 && top_bar >= 0.55 && bot_foot < 0.42;
    let is_narrow = (multiple_glyphs && rel_w < 0.65)
        || aspect < 0.25
        || (!multiple_glyphs && aspect < 0.34 && !has_two_or_three_bars && !has_seven_top)
        || (multiple_glyphs
            && rel_w < 0.72
            && aspect < 0.34
            && !has_two_or_three_bars
            && !has_seven_top);
    let upper_center_stem = zone_mean(&norm, 4, 9, 3, 8);
    let ur_far_edge = zone_mean(&norm, 10, 12, 3, 7);
    let looks_like_serif_one = hole_count == 0
        && aspect < 0.60
        && top_left_row0 < 0.32
        && mid_left < 0.15
        && bot_left < 0.16
        && left_crossbar_4 < 0.18
        && bot_right > 0.40
        && zone_mean(&norm, 5, 12, 2, 15) > 0.38
        && bot_bar < 0.48
        && !(top_bar > 0.38 && mid_bar > 0.25 && bot_bar > 0.32);
    // 斜体带底脚 `1`（内静角标）：中上竖干位于中心（upper_center_stem 高）且右上极边缘无 `2` 字外拱（ur_far_edge 低），
    // 彻底避免把细高圆体 `2` 误匹配为带底脚 `1`，同时 100% 保留 FF14 实机「内静 1」识别。
    let looks_like_foot_one = hole_count == 0
        && aspect < 0.52
        && top_left_row0 < 0.30
        && top_left_top < 0.35
        && ul < 0.22
        && lr < 0.28
        && bot_foot > 0.52
        && upper_center_stem > 0.32
        && ur_far_edge < 0.45;
    let looks_like_any_one = looks_like_serif_one || looks_like_foot_one;

    let mut best_char = '0';
    let mut best_score = f32::NEG_INFINITY;

    for &(digit, templates) in DIGIT_TEMPLATES {
        let mut tpl_sim = 0.0f32;
        for &tpl in templates {
            // `SEVEN_RIGHT` 仅用于宽体平顶七段合成 `7`，绝不允许匹配左上无平顶横杠的斜衬线 `1`
            if digit == '7'
                && std::ptr::eq(tpl, SEVEN_RIGHT)
                && (top_left_row0 < 0.55 || aspect < 0.55)
            {
                continue;
            }
            let tg = smooth_grid(&template_grid(tpl));
            let s = cosine_sim(&smooth, &tg);
            if s > tpl_sim {
                tpl_sim = s;
            }
        }

        let mut bonus = 0.0f32;
        match digit {
            '0' => {
                if has_big_center_hole && bot_left >= 0.22 {
                    bonus += 0.30;
                } else if hole_count == 0 || has_two_stacked_holes {
                    bonus -= 0.28;
                }
                if bot_left < 0.16 || bot_bar < 0.28 {
                    bonus -= 0.34;
                }
                if mid_bar < 0.18 {
                    bonus += 0.14;
                } else if mid_bar > 0.45 {
                    bonus -= 0.18;
                }
                if is_narrow {
                    bonus -= 0.25;
                }
            }
            '1' => {
                if (is_narrow || looks_like_any_one) && hole_count == 0 {
                    bonus += 0.38;
                } else {
                    bonus -= 0.28;
                }
                if top_left_row0 >= 0.72 && top_bar >= 0.65 && !is_narrow && bot_foot < 0.42 {
                    // 顶横杠贯通至左上角且无底横脚的非窄体字形为 `7`，压低 `1` 避免误伤真 `7`
                    bonus -= 0.32;
                }
                if hole_count > 0 {
                    bonus -= 0.35;
                }
            }
            '2' => {
                if hole_count == 0 {
                    bonus += 0.10;
                } else {
                    bonus -= 0.22;
                }
                if (ul < 0.26 || ul_gap < 0.18)
                    && (ll > 0.22 || ll_diag > 0.20)
                    && lr_wall < 0.22
                    && (bot_bar > 0.26 || bot_foot > 0.45)
                {
                    bonus += 0.18;
                }
                if lr_wall > 0.35 {
                    bonus -= 0.12;
                }
                if is_narrow {
                    bonus -= 0.25;
                }
            }
            '3' => {
                if hole_count == 0 {
                    bonus += 0.10;
                } else {
                    bonus -= 0.20;
                }
                if (ul < 0.22 || ul_gap < 0.16)
                    && (ll < 0.24 || ll_gap < 0.18)
                    && ur > 0.30
                    && lr > 0.30
                    && lr_wall > 0.25
                    && bot_bar > 0.28
                    && mid_bar > 0.22
                {
                    bonus += 0.18;
                }
                if bot_bar < 0.18 {
                    bonus -= 0.22;
                }
                if is_narrow {
                    bonus -= 0.25;
                }
            }
            '4' => {
                // `4` 显著特征：左下底边为空（无底横）且中部存在横向横杠
                if bot_left < 0.18 && crossbar_4 >= 0.22 {
                    bonus += 0.28;
                } else if bot_left >= 0.26 || crossbar_4 < 0.18 {
                    bonus -= 0.26;
                }
                if top_left_corner < 0.25 {
                    bonus += 0.10;
                }
                if has_two_stacked_holes {
                    bonus -= 0.30;
                }
                if is_narrow && !looks_like_any_one {
                    bonus -= 0.20;
                } else if looks_like_any_one {
                    bonus -= 0.30;
                }
            }
            '5' => {
                if hole_count == 0 {
                    bonus += 0.14;
                } else {
                    bonus -= 0.22;
                }
                if ul > 0.26 && ur_gap < 0.22 && lr > 0.26 && top_bar > 0.35 {
                    bonus += 0.24;
                } else if ur_gap > 0.40 {
                    bonus -= 0.20;
                }
                if is_narrow {
                    bonus -= 0.25;
                }
            }
            '6' => {
                if has_lower_hole {
                    bonus += 0.28;
                } else if has_two_stacked_holes || (has_big_center_hole && ur_gap > 0.25) {
                    bonus -= 0.25;
                }
                if ur_gap < 0.20 && ll > 0.28 && bot_bar > 0.28 {
                    bonus += 0.22;
                } else if ur_gap > 0.42 {
                    bonus -= 0.20;
                }
                if is_narrow {
                    bonus -= 0.25;
                }
            }
            '7' => {
                if hole_count == 0 {
                    bonus += 0.10;
                } else {
                    bonus -= 0.28;
                }
                if (top_bar > 0.42 || (top_bar > 0.28 && top_left_row0 >= 0.70))
                    && top_left_row0 >= 0.45
                    && bot_bar < 0.28
                    && ul < 0.30
                    && mid_bar < 0.30
                {
                    bonus += 0.26;
                }
                if top_left_row0 < 0.30 {
                    // `7` 顶横杠必然贯通至左上角；顶左角为空则更可能是斜衬线 `1`
                    bonus -= 0.30;
                }
                if bot_foot > 0.52 {
                    // `7` 底部无水平横脚，避免把带底脚的「内静 1」角标误判为 `7`
                    bonus -= 0.26;
                }
                if looks_like_any_one {
                    bonus -= 0.32;
                } else if is_narrow && top_left_row0 < 0.55 {
                    bonus -= 0.22;
                }
            }
            '8' => {
                if has_two_stacked_holes {
                    bonus += 0.34;
                } else {
                    bonus -= 0.24;
                }
                if ul > 0.26 && ur_gap > 0.24 && ll_gap > 0.24 && lr > 0.26 && mid_bar > 0.32 {
                    bonus += 0.14;
                }
                if is_narrow {
                    bonus -= 0.25;
                }
            }
            '9' => {
                if has_upper_hole {
                    bonus += 0.28;
                } else if hole_count == 0 && (ur_gap < 0.24 || ul_gap < 0.20) {
                    bonus -= 0.28;
                } else if has_two_stacked_holes || (has_big_center_hole && ll_gap > 0.25) {
                    bonus -= 0.25;
                }
                if ll_gap < 0.20 && ul > 0.26 && ul_gap > 0.22 && ur_gap > 0.24 && top_bar > 0.30 {
                    bonus += 0.22;
                } else if ll_gap > 0.42 || ur_gap < 0.18 {
                    bonus -= 0.22;
                }
                if bot_left < 0.15 && top_left_corner < 0.20 {
                    // 更像 `4`
                    bonus -= 0.20;
                }
                if is_narrow {
                    bonus -= 0.25;
                }
            }
            _ => {}
        }

        let total = tpl_sim + bonus;
        if total > best_score {
            best_score = total;
            best_char = digit;
        }
    }

    let conf = (best_score / 1.15).clamp(0.15, 0.99);
    (best_char, conf)
}

fn template_grid(rows: &[&str; NORM_H]) -> [f32; NORM_W * NORM_H] {
    let mut out = [0.0f32; NORM_W * NORM_H];
    for (y, row) in rows.iter().enumerate() {
        for (x, b) in row.bytes().take(NORM_W).enumerate() {
            out[y * NORM_W + x] = if b == b'#' { 1.0 } else { 0.0 };
        }
    }
    out
}

// ═══════════════════════════════════════════════════════════
// 多风格 12×16 规范化字形模板（覆盖 FF14 宽方体、紧缩高体与标准无衬线体）
// ═══════════════════════════════════════════════════════════

const SLASH_TEMPLATE: &[&str; NORM_H] = &[
    "..........##",
    ".........##.",
    ".........##.",
    "........##..",
    ".......##...",
    ".......##...",
    "......##....",
    ".....##.....",
    ".....##.....",
    "....##......",
    "...##.......",
    "...##.......",
    "..##........",
    ".##.........",
    ".##.........",
    "##..........",
];

const ZERO_SQ: &[&str; NORM_H] = &[
    ".##########.",
    "############",
    "###......###",
    "##........##",
    "##........##",
    "##........##",
    "##........##",
    "##........##",
    "##........##",
    "##........##",
    "##........##",
    "##........##",
    "##........##",
    "###......###",
    "############",
    ".##########.",
];

const ZERO_RD: &[&str; NORM_H] = &[
    "...######...",
    ".##########.",
    "###......###",
    "##........##",
    "##........##",
    "##........##",
    "##........##",
    "##........##",
    "##........##",
    "##........##",
    "##........##",
    "##........##",
    "##........##",
    "###......###",
    ".##########.",
    "...######...",
];

const ONE_A: &[&str; NORM_H] = &[
    ".....#####..",
    "...#######..",
    ".#########..",
    "####..####..",
    "......####..",
    "......####..",
    "......####..",
    "......####..",
    "......####..",
    "......####..",
    "......####..",
    "......####..",
    "......####..",
    "......####..",
    "......####..",
    "......####..",
];

const ONE_B: &[&str; NORM_H] = &[
    "....####....",
    "....####....",
    "....####....",
    "....####....",
    "....####....",
    "....####....",
    "....####....",
    "....####....",
    "....####....",
    "....####....",
    "....####....",
    "....####....",
    "....####....",
    "....####....",
    "....####....",
    "....####....",
];

/// FF14 制作窗大字工次 `1`（左上斜衬线 + 靠右垂直竖干，无底横脚）
const ONE_FF14_HOOK: &[&str; NORM_H] = &[
    ".........###",
    ".......#####",
    ".....#######",
    "..##########",
    "############",
    "#####....###",
    ".........###",
    ".........###",
    ".........###",
    ".........###",
    ".........###",
    ".........###",
    ".........###",
    ".........###",
    ".........###",
    ".........###",
];

/// FF14「内静」角标斜体衬线 `1`（右上顶钩 + 微斜竖干 + 底部水平横脚）
const ONE_ITALIC_FOOT: &[&str; NORM_H] = &[
    "......####..",
    "....######..",
    "......####..",
    "......###...",
    "......###...",
    ".....####...",
    ".....####...",
    ".....####...",
    ".....####...",
    "....###.....",
    "....###.....",
    "...####.....",
    "...####.....",
    "...####.....",
    "..########..",
    "##########..",
];

const TWO_SQ: &[&str; NORM_H] = &[
    ".##########.",
    "############",
    "##.......###",
    "..........##",
    "..........##",
    "..........##",
    ".........###",
    ".##########.",
    "###########.",
    "###.........",
    "##..........",
    "##..........",
    "##..........",
    "##..........",
    "############",
    "############",
];

const TWO_RD: &[&str; NORM_H] = &[
    "..########..",
    ".##########.",
    "##.......###",
    "..........##",
    "..........##",
    ".........##.",
    "........##..",
    "......###...",
    ".....###....",
    "...###......",
    "..##........",
    ".##.........",
    "##..........",
    "##..........",
    "############",
    "############",
];

const THREE_SQ: &[&str; NORM_H] = &[
    ".##########.",
    "############",
    "##.......###",
    "..........##",
    "..........##",
    "..........##",
    "....########",
    "....########",
    "..........##",
    "..........##",
    "..........##",
    "..........##",
    "..........##",
    "##.......###",
    "############",
    ".##########.",
];

const THREE_RD: &[&str; NORM_H] = &[
    "..########..",
    ".##########.",
    "##.......###",
    "..........##",
    "..........##",
    ".........###",
    "....#######.",
    "....#######.",
    ".........###",
    "..........##",
    "..........##",
    "..........##",
    "..........##",
    "##.......###",
    ".##########.",
    "..########..",
];

const FOUR_SQ: &[&str; NORM_H] = &[
    "......#####.",
    ".....######.",
    "....###..##.",
    "...###...##.",
    "..###....##.",
    ".###.....##.",
    "###......##.",
    "##.......##.",
    "##.......##.",
    "############",
    "############",
    ".........##.",
    ".........##.",
    ".........##.",
    ".........##.",
    ".........##.",
];

const FOUR_OPEN: &[&str; NORM_H] = &[
    "##.......##.",
    "##.......##.",
    "##.......##.",
    "##.......##.",
    "##.......##.",
    "##.......##.",
    "##.......##.",
    "##.......##.",
    "############",
    "############",
    ".........##.",
    ".........##.",
    ".........##.",
    ".........##.",
    ".........##.",
    ".........##.",
];

const FIVE_SQ: &[&str; NORM_H] = &[
    "############",
    "############",
    "##..........",
    "##..........",
    "##..........",
    "##..........",
    "###########.",
    "############",
    "..........##",
    "..........##",
    "..........##",
    "..........##",
    "..........##",
    "##.......###",
    "############",
    ".##########.",
];

const FIVE_RD: &[&str; NORM_H] = &[
    "###########.",
    "###########.",
    "##..........",
    "##..........",
    "##..........",
    "##########..",
    "###########.",
    ".........###",
    "..........##",
    "..........##",
    "..........##",
    "..........##",
    "..........##",
    "##.......###",
    ".##########.",
    "..########..",
];

const SIX_SQ: &[&str; NORM_H] = &[
    ".##########.",
    "############",
    "###.........",
    "##..........",
    "##..........",
    "##..........",
    "###########.",
    "############",
    "##........##",
    "##........##",
    "##........##",
    "##........##",
    "##........##",
    "###......###",
    "############",
    ".##########.",
];

const SIX_RD: &[&str; NORM_H] = &[
    "...#######..",
    ".#########..",
    "###.........",
    "##..........",
    "##..........",
    "##..........",
    "##########..",
    "###########.",
    "##.......###",
    "##........##",
    "##........##",
    "##........##",
    "##........##",
    "###......###",
    ".##########.",
    "..########..",
];

const SEVEN_SQ: &[&str; NORM_H] = &[
    "############",
    "############",
    ".........###",
    "........###.",
    "........##..",
    ".......##...",
    "......###...",
    "......##....",
    ".....###....",
    ".....##.....",
    "....###.....",
    "....##......",
    "...###......",
    "...##.......",
    "..###.......",
    "..##........",
];

const SEVEN_STRAIGHT: &[&str; NORM_H] = &[
    "############",
    "############",
    "..........##",
    ".........###",
    ".........##.",
    "........##..",
    "........##..",
    ".......##...",
    ".......##...",
    "......##....",
    "......##....",
    ".....##.....",
    ".....##.....",
    ".....##.....",
    "....##......",
    "....##......",
];

const EIGHT_SQ: &[&str; NORM_H] = &[
    ".##########.",
    "############",
    "##........##",
    "##........##",
    "##........##",
    "##........##",
    ".##########.",
    ".##########.",
    "##........##",
    "##........##",
    "##........##",
    "##........##",
    "##........##",
    "##........##",
    "############",
    ".##########.",
];

const EIGHT_RD: &[&str; NORM_H] = &[
    "..########..",
    ".##########.",
    "##........##",
    "##........##",
    "##........##",
    "###......###",
    "..########..",
    "..########..",
    "###......###",
    "##........##",
    "##........##",
    "##........##",
    "##........##",
    "###......###",
    ".##########.",
    "..########..",
];

const NINE_SQ: &[&str; NORM_H] = &[
    ".##########.",
    "############",
    "##........##",
    "##........##",
    "##........##",
    "##........##",
    "##........##",
    "############",
    ".###########",
    "..........##",
    "..........##",
    "..........##",
    "..........##",
    "###......###",
    "############",
    ".##########.",
];

const NINE_RD: &[&str; NORM_H] = &[
    "..########..",
    ".##########.",
    "##........##",
    "##........##",
    "##........##",
    "##........##",
    "###......###",
    ".###########",
    "..#########.",
    "..........##",
    "..........##",
    "..........##",
    "..........##",
    "........###.",
    "..########..",
    "..#######...",
];

const SEVEN_RIGHT: &[&str; NORM_H] = &[
    "############",
    "############",
    "..........##",
    "..........##",
    "..........##",
    "..........##",
    "..........##",
    "..........##",
    "..........##",
    "..........##",
    "..........##",
    "..........##",
    "..........##",
    "..........##",
    "..........##",
    "..........##",
];

const DIGIT_TEMPLATES: &[(char, &[&[&str; NORM_H]])] = &[
    ('0', &[ZERO_SQ, ZERO_RD]),
    ('1', &[ONE_A, ONE_B, ONE_FF14_HOOK, ONE_ITALIC_FOOT]),
    ('2', &[TWO_SQ, TWO_RD]),
    ('3', &[THREE_SQ, THREE_RD]),
    ('4', &[FOUR_SQ, FOUR_OPEN]),
    ('5', &[FIVE_SQ, FIVE_RD]),
    ('6', &[SIX_SQ, SIX_RD]),
    ('7', &[SEVEN_SQ, SEVEN_STRAIGHT, SEVEN_RIGHT]),
    ('8', &[EIGHT_SQ, EIGHT_RD]),
    ('9', &[NINE_SQ, NINE_RD]),
];

#[cfg(test)]
mod tests {
    use ab_glyph::{Font, PxScale, ScaleFont, point};
    use image::Rgba;

    use super::*;
    use crate::text_match::shared_cjk_font;

    #[allow(clippy::too_many_arguments)]
    fn draw_glyph(
        img: &mut RgbaImage,
        ch: char,
        x0: u32,
        y0: u32,
        gw: u32,
        gh: u32,
        thickness: u32,
        fg: Rgba<u8>,
    ) {
        let mut fill_rect = |rx: u32, ry: u32, rw: u32, rh: u32| {
            for y in ry..(ry + rh).min(img.height()) {
                for x in rx..(rx + rw).min(img.width()) {
                    img.put_pixel(x, y, fg);
                }
            }
        };
        let t = thickness.max(1);
        let mid_y = y0 + gh / 2;
        let bot_y = y0 + gh.saturating_sub(t);
        let right_x = x0 + gw.saturating_sub(t);
        let half_h = (gh / 2) + t / 2;

        match ch {
            '0' => {
                fill_rect(x0, y0, gw, t);
                fill_rect(x0, bot_y, gw, t);
                fill_rect(x0, y0, t, gh);
                fill_rect(right_x, y0, t, gh);
            }
            '1' => {
                let cx = x0 + gw / 2;
                fill_rect(cx.saturating_sub(t / 2), y0, t, gh);
            }
            '2' => {
                fill_rect(x0, y0, gw, t);
                fill_rect(right_x, y0, t, half_h);
                fill_rect(x0, mid_y.saturating_sub(t / 2), gw, t);
                fill_rect(x0, mid_y, t, gh.saturating_sub(gh / 2));
                fill_rect(x0, bot_y, gw, t);
            }
            '3' => {
                fill_rect(x0, y0, gw, t);
                fill_rect(right_x, y0, t, gh);
                fill_rect(x0 + gw / 5, mid_y.saturating_sub(t / 2), gw - gw / 5, t);
                fill_rect(x0, bot_y, gw, t);
            }
            '4' => {
                fill_rect(x0, y0, t, half_h);
                fill_rect(x0, mid_y, gw, t);
                fill_rect(right_x, y0, t, gh);
            }
            '5' => {
                fill_rect(x0, y0, gw, t);
                fill_rect(x0, y0, t, half_h);
                fill_rect(x0, mid_y.saturating_sub(t / 2), gw, t);
                fill_rect(right_x, mid_y, t, gh.saturating_sub(gh / 2));
                fill_rect(x0, bot_y, gw, t);
            }
            '6' => {
                fill_rect(x0, y0, gw, t);
                fill_rect(x0, y0, t, gh);
                fill_rect(x0, mid_y.saturating_sub(t / 2), gw, t);
                fill_rect(right_x, mid_y, t, gh.saturating_sub(gh / 2));
                fill_rect(x0, bot_y, gw, t);
            }
            '7' => {
                fill_rect(x0, y0, gw, t);
                fill_rect(right_x, y0, t, gh);
            }
            '8' => {
                fill_rect(x0, y0, gw, t);
                fill_rect(x0, bot_y, gw, t);
                fill_rect(x0, mid_y.saturating_sub(t / 2), gw, t);
                fill_rect(x0, y0, t, gh);
                fill_rect(right_x, y0, t, gh);
            }
            '9' => {
                fill_rect(x0, y0, gw, t);
                fill_rect(x0, y0, t, half_h);
                fill_rect(x0, mid_y.saturating_sub(t / 2), gw, t);
                fill_rect(right_x, y0, t, gh);
                fill_rect(x0, bot_y, gw, t);
            }
            '/' => {
                for dy in 0..gh {
                    let frac = dy as f32 / gh.max(1) as f32;
                    let px = x0 + ((1.0 - frac) * (gw.saturating_sub(t)) as f32).round() as u32;
                    fill_rect(px, y0 + dy, t, 1);
                }
            }
            ',' => {
                // 底部带轻微下伸的千分位逗号（高度约占字高 35%~58%）
                let head_h = (gh / 5).max(t);
                let tail_h = (gh / 5).max(t);
                let cy = y0 + gh.saturating_sub(head_h);
                fill_rect(x0 + 1, cy, t.max(2), head_h);
                fill_rect(x0, cy + head_h.saturating_sub(1), t.max(2), tail_h);
            }
            ':' => {
                let dot = t.max(2);
                let cx = x0 + gw / 2;
                let u_y = y0 + gh / 4;
                let l_y = y0 + (gh * 3) / 4 - dot / 2;
                fill_rect(cx.saturating_sub(dot / 2), u_y, dot, dot);
                fill_rect(cx.saturating_sub(dot / 2), l_y, dot, dot);
            }
            _ => {}
        }
    }

    fn render_colored_segments(
        segments: &[(&str, Rgba<u8>)],
        bg: Rgba<u8>,
        scale_pct: u32,
    ) -> RgbaImage {
        let gw = (12 * scale_pct / 100).max(8);
        let gh = (18 * scale_pct / 100).max(12);
        let gap = (4 * scale_pct / 100).max(3);
        let pad = (8 * scale_pct / 100).max(6);
        let thick = (2 * scale_pct / 100).max(2);

        let glyph_w = |ch: char| -> u32 {
            match ch {
                '1' => (gw / 3).max(thick + 1),
                ',' => (gw / 3).max(thick + 2),
                ':' => (gw / 2).max(thick + 2),
                ' ' => gap * 2,
                _ => gw,
            }
        };

        let mut total_w = pad * 2;
        for (text, _) in segments {
            for ch in text.chars() {
                total_w += glyph_w(ch) + gap;
            }
        }
        let mut img = RgbaImage::from_pixel(total_w, gh + pad * 2 + 4, bg);
        let mut cur_x = pad;
        for (text, fg) in segments {
            for ch in text.chars() {
                if ch == ' ' {
                    cur_x += gap * 2;
                    continue;
                }
                let cw = glyph_w(ch);
                draw_glyph(&mut img, ch, cur_x, pad, cw, gh, thick, *fg);
                cur_x += cw + gap;
            }
        }
        img
    }

    fn render_ttf_segments(
        segments: &[(&str, Rgba<u8>)],
        px_size: f32,
        bg: Rgba<u8>,
    ) -> Option<RgbaImage> {
        let font = shared_cjk_font()?;
        let scale = PxScale::from(px_size);
        let scaled = font.as_scaled(scale);
        let baseline = scaled.ascent().ceil() + 8.0;
        let letter_spacing = px_size * 0.04;

        let mut pen_x = 10.0f32;
        let mut glyphs = Vec::new();
        for (text, fg) in segments {
            for ch in text.chars() {
                let gid = font.glyph_id(ch);
                let g = gid.with_scale_and_position(scale, point(pen_x, baseline));
                pen_x += scaled.h_advance(gid) + letter_spacing;
                if let Some(outlined) = font.outline_glyph(g) {
                    glyphs.push((outlined, *fg));
                }
            }
        }
        let w = (pen_x.ceil() as u32 + 12).max(24);
        let h = ((baseline - scaled.descent()).ceil() as u32 + 10).max(20);
        let mut img = RgbaImage::from_pixel(w, h, bg);
        for (outlined, fg) in glyphs {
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
        Some(img)
    }

    #[test]
    fn reads_thousand_commas_and_high_saturation_colored_numbers() {
        let dark_gray = Rgba([38, 38, 42, 255]);
        let dark_navy = Rgba([26, 40, 66, 255]);
        let white = Rgba([238, 240, 244, 255]);
        let bright_red = Rgba([248, 62, 62, 255]);
        let deep_red = Rgba([205, 48, 48, 255]);
        let bright_yellow = Rgba([252, 218, 68, 255]);
        let bright_green = Rgba([78, 236, 118, 255]);

        for scale in [100u32, 150, 200] {
            // 1. 亮红上限数字 `8,000`（深灰底 & 深蓝底）
            for (bg, fg) in [
                (dark_gray, bright_red),
                (dark_navy, bright_red),
                (dark_navy, deep_red),
            ] {
                let img = render_colored_segments(&[("8,000", fg)], bg, scale);
                let (val, conf) = read_uint(&img, DigitReadMode::DarkPanel)
                    .unwrap_or_else(|| panic!("red 8,000 failed at scale={scale}%"));
                assert_eq!(val, 8000, "scale={scale}%");
                assert!(conf > 0.55);
            }

            // 2. 亮黄 `2,400` 与亮绿 `3,313`
            let yellow_img = render_colored_segments(&[("2,400", bright_yellow)], dark_navy, scale);
            assert_eq!(
                read_uint(&yellow_img, DigitReadMode::DarkPanel).map(|(v, _)| v),
                Some(2400)
            );
            let green_img = render_colored_segments(&[("3,313", bright_green)], dark_gray, scale);
            assert_eq!(
                read_uint(&green_img, DigitReadMode::DarkPanel).map(|(v, _)| v),
                Some(3313)
            );

            // 3. 带千分位逗号分数：`3,313 / 30,000`、`7,323 / 7,900`
            let credit_img =
                render_colored_segments(&[("3,313 / 30,000", white)], dark_gray, scale);
            let (credit_pair, _) = read_fraction(&credit_img, DigitReadMode::DarkPanel)
                .unwrap_or_else(|| panic!("3,313 / 30,000 failed at scale={scale}%"));
            assert_eq!(credit_pair, ValuePair::new(3313, 30000));

            let research_img =
                render_colored_segments(&[("7,323 / 7,900", white)], dark_navy, scale);
            let (research_pair, _) = read_fraction(&research_img, DigitReadMode::DarkPanel)
                .unwrap_or_else(|| panic!("7,323 / 7,900 failed at scale={scale}%"));
            assert_eq!(research_pair, ValuePair::new(7323, 7900));

            // 4. 混色达上限分数：亮红 `8,000` + 灰白 `/ 7,900`
            let capped_img = render_colored_segments(
                &[("8,000", bright_red), (" / 7,900", white)],
                dark_navy,
                scale,
            );
            let (capped_pair, _) = read_fraction(&capped_img, DigitReadMode::DarkPanel)
                .unwrap_or_else(|| {
                    panic!("mixed red/white 8,000 / 7,900 failed at scale={scale}%")
                });
            assert_eq!(capped_pair, ValuePair::new(8000, 7900));
        }

        // 5. 真实 TTF 字体渲染回归（HarmonyOS Sans SC，覆盖抗锯齿与真实逗号/斜杠字形）
        for px_size in [18.0f32, 24.0, 30.0] {
            if let Some(img) = render_ttf_segments(
                &[("8,000", bright_red), (" / 7,900", white)],
                px_size,
                dark_navy,
            ) {
                let (pair, _) = read_fraction(&img, DigitReadMode::DarkPanel)
                    .unwrap_or_else(|| panic!("TTF red 8,000 / 7,900 failed at {px_size}px"));
                assert_eq!(pair, ValuePair::new(8000, 7900), "px_size={px_size}");
            }
            if let Some(img) = render_ttf_segments(&[("3,313 / 30,000", white)], px_size, dark_gray)
            {
                let (pair, _) = read_fraction(&img, DigitReadMode::DarkPanel)
                    .unwrap_or_else(|| panic!("TTF 3,313 / 30,000 failed at {px_size}px"));
                assert_eq!(pair, ValuePair::new(3313, 30000), "px_size={px_size}");
            }
            if let Some(img) = render_ttf_segments(&[("2,400", bright_yellow)], px_size, dark_navy)
            {
                let (val, _) = read_uint(&img, DigitReadMode::DarkPanel)
                    .unwrap_or_else(|| panic!("TTF 2,400 failed at {px_size}px"));
                assert_eq!(val, 2400, "px_size={px_size}");
            }
        }
    }

    #[test]
    fn reads_mmss_countdown_with_colon_and_rejects_invalid_inputs() {
        let dark_gray = Rgba([38, 38, 42, 255]);
        let dark_navy = Rgba([26, 40, 66, 255]);
        let white = Rgba([238, 240, 244, 255]);
        let bright_red = Rgba([248, 66, 66, 255]);
        let bright_yellow = Rgba([252, 218, 68, 255]);

        for scale in [100u32, 150, 200] {
            for (text, fg, bg, expected_secs) in [
                ("04:30", white, dark_gray, 270u32),
                ("00:00", bright_red, dark_navy, 0u32),
                ("12:59", bright_yellow, dark_navy, 779u32),
                ("5:07", white, dark_gray, 307u32),
            ] {
                let img = render_colored_segments(&[(text, fg)], bg, scale);
                let raw =
                    read_digit_string_with_delimiters(&img, DigitReadMode::DarkPanel, false, true)
                        .unwrap_or_else(|| {
                            panic!("raw colon string failed for {text} at scale={scale}%")
                        });
                assert_eq!(raw.text, text, "scale={scale}%");

                let (secs, conf) = read_mmss(&img, DigitReadMode::DarkPanel)
                    .unwrap_or_else(|| panic!("read_mmss failed for {text} at scale={scale}%"));
                assert_eq!(secs, expected_secs, "text={text}, scale={scale}%");
                assert!(conf > 0.55);
            }

            // 无冒号整数 `2400` 绝不误判为倒计时
            let plain_num = render_colored_segments(&[("2400", white)], dark_gray, scale);
            assert!(read_mmss(&plain_num, DigitReadMode::DarkPanel).is_none());

            // 非法秒数 `04:75` 必须拒绝
            let invalid_sec = render_colored_segments(&[("04:75", white)], dark_gray, scale);
            assert!(read_mmss(&invalid_sec, DigitReadMode::DarkPanel).is_none());
        }

        // 真实 TTF 字体倒计时测试
        for px_size in [18.0f32, 24.0, 30.0] {
            if let Some(img) = render_ttf_segments(&[("04:30", bright_yellow)], px_size, dark_navy)
            {
                let raw =
                    read_digit_string_with_delimiters(&img, DigitReadMode::DarkPanel, false, true)
                        .unwrap_or_else(|| panic!("TTF raw 04:30 failed at {px_size}px"));
                assert_eq!(raw.text, "04:30", "TTF raw text mismatch at {px_size}px");
                let (secs, _) = read_mmss(&img, DigitReadMode::DarkPanel)
                    .unwrap_or_else(|| panic!("TTF 04:30 failed at {px_size}px"));
                assert_eq!(secs, 270, "px_size={px_size}");
            }
        }
    }

    #[test]
    fn public_binarize_and_component_helpers_work_consistently() {
        let img = render_colored_segments(
            &[("04:30", Rgba([248, 62, 62, 255]))],
            Rgba([26, 40, 66, 255]),
            150,
        );
        let (w, h) = img.dimensions();
        let mask = binarize_roi(&img, DigitReadMode::DarkPanel).expect("binarize_roi");
        assert_eq!(mask.len(), (w * h) as usize);

        let comps = extract_components(&mask, w as usize, h as usize);
        let line = select_dominant_line(&comps, h as usize);
        let split = split_wide_components(&mask, w as usize, line);
        assert_eq!(split.len(), 4, "04:30 has 4 digit components");

        // extract_components_min 能提取更小的冒号圆点
        let all_small = extract_components_min(&mask, w as usize, h as usize, 2, 1, 1);
        assert!(
            all_small.len() >= 6,
            "4 digits + 2 colon dots expected, got {}",
            all_small.len()
        );
    }

    #[test]
    fn reads_small_digits_inside_tall_padded_roi_and_ignores_thin_bars() {
        let dark_navy = Rgba([26, 40, 66, 255]);
        let white = Rgba([238, 240, 244, 255]);
        let bright_red = Rgba([248, 62, 62, 255]);
        let bright_yellow = Rgba([252, 218, 68, 255]);

        let pad_vertical = |src: &RgbaImage, extra_top: u32, extra_bot: u32, bg: Rgba<u8>| {
            let (w, h) = src.dimensions();
            let mut out = RgbaImage::from_pixel(w, h + extra_top + extra_bot, bg);
            for y in 0..h {
                for x in 0..w {
                    out.put_pixel(x, y + extra_top, *src.get_pixel(x, y));
                }
            }
            out
        };

        // 1. 100% 合成字形（字高 12px）放入 46px 高画布（占比 26% < 原 28% 门槛），同时顶部加入细长水平进度条残片
        let raw_frac = render_colored_segments(
            &[("8,000", bright_red), (" / 7,900", white)],
            dark_navy,
            100,
        );
        let mut padded_frac = pad_vertical(&raw_frac, 16, 14, dark_navy);
        for y in 2..8 {
            for x in 6..padded_frac.width().saturating_sub(6) {
                padded_frac.put_pixel(x, y, white);
            }
        }
        let (pair, _) = read_fraction(&padded_frac, DigitReadMode::DarkPanel)
            .expect("padded fraction with top bar must parse");
        assert_eq!(pair, ValuePair::new(8000, 7900));

        let raw_mmss = render_colored_segments(&[("04:30", bright_yellow)], dark_navy, 100);
        let padded_mmss = pad_vertical(&raw_mmss, 16, 14, dark_navy);
        let raw =
            read_digit_string_with_delimiters(&padded_mmss, DigitReadMode::DarkPanel, false, true)
                .expect("padded mmss raw text");
        assert_eq!(raw.text, "04:30");
        assert_eq!(
            read_mmss(&padded_mmss, DigitReadMode::DarkPanel).map(|(s, _)| s),
            Some(270)
        );

        // 2. TTF 16px / 18px 叠加额外上下留白（模拟 Windows msyh.ttc 1.32× 行高导致平顶数字占比 < 28%）
        for px_size in [16.0f32, 18.0] {
            if let Some(img) = render_ttf_segments(
                &[("8,000", bright_red), (" / 7,900", white)],
                px_size,
                dark_navy,
            ) {
                let tall = pad_vertical(&img, 8, 8, dark_navy);
                let (pair, _) = read_fraction(&tall, DigitReadMode::DarkPanel)
                    .unwrap_or_else(|| panic!("tall padded TTF fraction failed at {px_size}px"));
                assert_eq!(pair, ValuePair::new(8000, 7900), "px_size={px_size}");
            }
            if let Some(img) = render_ttf_segments(&[("04:30", bright_yellow)], px_size, dark_navy)
            {
                let tall = pad_vertical(&img, 8, 8, dark_navy);
                let raw =
                    read_digit_string_with_delimiters(&tall, DigitReadMode::DarkPanel, false, true)
                        .unwrap_or_else(|| panic!("tall padded TTF 04:30 failed at {px_size}px"));
                assert_eq!(raw.text, "04:30", "px_size={px_size}");
            }
        }
    }

    #[test]
    fn condensed_100pct_and_all_scales_distinguish_2_and_3_from_1() {
        // 复现 Windows 100% (HD) 缩放实拍（图 5）：进展/品质细高紧凑字体单字约 5~6×17~19（aspect ≈ 0.29~0.333），
        // 修复前 `0/12300` 误读 `0/11100`、`903/2500` 误读 `901/1500`、`903/10500` 误读 `901/10500`，
        // 原因是 `aspect < 0.34` 触发 `is_narrow` 且 `looks_like_foot_one`/`looks_like_serif_one` 误命中圆体 `2`/`3`。
        let bg = Rgba([44, 44, 48, 255]);
        let fg = Rgba([228, 228, 224, 255]);

        let draw_condensed_digit =
            |img: &mut RgbaImage, ch: char, x0: u32, y0: u32, gw: u32, gh: u32, thick: u32| {
                // 使用带圆弧顶角（模仿 FF14 进展/品质细高字体）绘制 `2` / `3`，其余沿用标准绘制
                let mut px = |x: u32, y: u32| {
                    if x < img.width() && y < img.height() {
                        img.put_pixel(x, y, fg);
                    }
                };
                match ch {
                    '2' => {
                        // 顶部圆弧：最顶行左上角留空（易误触发 looks_like_foot_one），右上弯至约 40% 高度后斜下至左下角 + 完整底横
                        let t = thick.max(1);
                        for dy in 0..t {
                            for dx in 1..gw.saturating_sub(1).max(2) {
                                px(x0 + dx, y0 + dy);
                            }
                        }
                        let arc_end = y0 + (gh * 2) / 5;
                        for y in (y0 + 1)..=arc_end {
                            for dt in 0..t {
                                px(x0 + gw.saturating_sub(1 + dt), y);
                            }
                        }
                        let diag_end = y0 + gh.saturating_sub(t);
                        let diag_span = diag_end.saturating_sub(arc_end).max(1);
                        for y in arc_end..diag_end {
                            let frac = (y - arc_end) as f32 / diag_span as f32;
                            let diag_x =
                                x0 + ((1.0 - frac) * gw.saturating_sub(t) as f32).round() as u32;
                            for dt in 0..t {
                                px(diag_x + dt, y);
                            }
                        }
                        for dy in 0..t {
                            for dx in 0..gw {
                                px(x0 + dx, y0 + gh.saturating_sub(t) + dy);
                            }
                        }
                    }
                    '3' => {
                        // 圆角 `3`：左上与左下微收（模拟 100% 缩放二值化后的窄体 `3`）
                        let t = thick.max(1);
                        let mid_y = y0 + gh / 2;
                        for dy in 0..t {
                            for dx in 1..gw.saturating_sub(1).max(2) {
                                px(x0 + dx, y0 + dy);
                                px(x0 + dx, y0 + gh.saturating_sub(t) + dy);
                            }
                        }
                        for dy in 0..t {
                            for dx in (gw / 3)..gw {
                                px(x0 + dx, mid_y.saturating_sub(t / 2) + dy);
                            }
                        }
                        for y in (y0 + 1)..(y0 + gh.saturating_sub(1)) {
                            for dt in 0..t {
                                px(x0 + gw.saturating_sub(1 + dt), y);
                            }
                        }
                    }
                    '1' => draw_glyph(img, '1', x0, y0, gw, gh, thick.max(2), fg),
                    _ => draw_glyph(img, ch, x0, y0, gw, gh, thick, fg),
                }
            };

        // 1. 精确覆盖 60% / 80% / 100% / 120% / 150% / 200% 六档细高紧凑字体（含 100% 关键窄比 5x16=0.3125、6x18=0.333、7x22=0.318）
        for &(label, normal_w, one_w, slash_w, gh, thick) in &[
            ("60%", 5u32, 2u32, 4u32, 12u32, 1u32),
            ("80%", 5, 2, 4, 14, 1),
            ("100%-5x16", 5, 2, 5, 16, 1),
            ("100%-6x18", 6, 3, 5, 18, 1),
            ("100%-6x19", 6, 3, 5, 19, 1),
            ("100%-7x22", 7, 3, 6, 22, 1),
            ("120%", 7, 3, 6, 21, 2),
            ("150%", 10, 4, 8, 27, 2),
            ("200%", 13, 6, 10, 36, 2),
        ] {
            let render_line = |text: &str| -> RgbaImage {
                let gap = if gh >= 24 { 3 } else { 2 };
                let pad = 6u32;
                let total_w = pad * 2
                    + text
                        .chars()
                        .map(|c| {
                            let cw = match c {
                                '1' => one_w,
                                '/' => slash_w,
                                _ => normal_w,
                            };
                            cw + gap
                        })
                        .sum::<u32>();
                let mut img = RgbaImage::from_pixel(total_w, gh + pad * 2, bg);
                let mut cur_x = pad;
                for ch in text.chars() {
                    let gw = match ch {
                        '1' => one_w,
                        '/' => slash_w,
                        _ => normal_w,
                    };
                    draw_condensed_digit(&mut img, ch, cur_x, pad, gw, gh, thick);
                    cur_x += gw + gap;
                }
                img
            };

            for (text, expected_cur, expected_max) in [
                ("0/12300", 0u32, 12300u32),
                ("903/2500", 903, 2500),
                ("903/10500", 903, 10500),
                ("1234/56789", 1234, 56789),
                ("23/32", 23, 32),
                ("11/11", 11, 11),
            ] {
                let roi = render_line(text);
                let (pair, _) = read_fraction(&roi, DigitReadMode::DarkPanel)
                    .unwrap_or_else(|| panic!("{label} `{text}` returned None"));
                assert_eq!(
                    pair,
                    ValuePair::new(expected_cur, expected_max),
                    "{label}: `{text}` misread as {}/{}",
                    pair.current,
                    pair.max
                );
            }

            // 覆盖 0..9 全数字单行识别
            let all_digits = render_line("0123456789");
            let res = read_digit_string(&all_digits, DigitReadMode::DarkPanel, false)
                .unwrap_or_else(|| panic!("{label} 0123456789 returned None"));
            assert_eq!(res.text, "0123456789", "{label}: 0..9 mismatch");
        }

        // 2. 反向保护：全 `1` 行 `"11"` 与带斜体底脚的「内静 1」仍精准识别为 `1`
        let render_template = |tpl: &[&str; NORM_H], scale_x: usize, scale_y: usize| -> RgbaImage {
            let w = (NORM_W * scale_x + 12) as u32;
            let h = (NORM_H * scale_y + 12) as u32;
            let mut img = RgbaImage::from_pixel(w, h, bg);
            for (y, row) in tpl.iter().enumerate() {
                for (x, b) in row.bytes().enumerate() {
                    if b == b'#' {
                        for dy in 0..scale_y {
                            for dx in 0..scale_x {
                                img.put_pixel(
                                    (6 + x * scale_x + dx) as u32,
                                    (6 + y * scale_y + dy) as u32,
                                    fg,
                                );
                            }
                        }
                    }
                }
            }
            img
        };
        let foot_one_img = render_template(ONE_ITALIC_FOOT, 1, 2);
        assert_eq!(
            read_uint(&foot_one_img, DigitReadMode::DarkPanel).map(|(v, _)| v),
            Some(1),
            "ONE_ITALIC_FOOT must still read as 1"
        );
        let hook_one_img = render_template(ONE_FF14_HOOK, 1, 2);
        assert_eq!(
            read_uint(&hook_one_img, DigitReadMode::DarkPanel).map(|(v, _)| v),
            Some(1),
            "ONE_FF14_HOOK must still read as 1"
        );
    }
}
