//! L1 Theme-Agnostic Vision Primitives (zero theme branches).
//!
//! Unifies all 8 official FFXIV CN 7.55 UI themes (`T0..=T7`, including 3 light-background
//! inverted-polarity themes and 5 translucent themes) into a single canonical signal space:
//!
//! 1. [`extract_panel_text_foreground`] (`P6` / `P1b`):
//!    - Narrow digit strings: 1D block-column median background subtraction (`PanelBgMode::BlockColMedian1D`);
//!    - Wide titles / CJK labels: 2D local median background subtraction (`PanelBgMode::LocalMedian2D`);
//!    - Optional 1-bit [`TextPolarity`] (`P6`: clips opposite-polarity 12-tap outlines) with
//!      zero-config [`TextPolarity::AutoBlind`] (`P1b`: `max_c |RGB - bg|`) fallback.
//! 2. [`unsigned_gradient_orientation_score`] (Steger `P4 + M4b`):
//!    - Resizes RGB ROI to canonical template dimensions **before** computing max-channel Sobel
//!      orientations, scored via polarity-invariant unsigned dot product `|u · t|`.
//! 3. [`detect_structural_line_1d`] & [`detect_structural_line_vertical_1d`] (`D4`):
//!    - Polarity-invariant 1D vertical/horizontal Top-Hat + Black-Hat across RGB channels + cross-axis
//!      median + along-line coherence check (100% `<= 1` logical px across all 8 themes).
//! 4. [`detect_empty_panel_median_diff`] (`B1`):
//!    - 2× downsampled 2D local median color deviation (`‖RGB - med15‖_∞ >= 34`), 0% empty FPR
//!      across light beige, cobalt blue, bright pink, and sharp B/W translucent backdrops.
//! 5. [`MaskedIconTemplate`] & [`masked_icon_rgb_grad_zncc`] (`M6`):
//!    - Alpha-masked (`alpha >= 128`) RGB + gradient magnitude joint ZNCC for official SqPack icons.

use std::sync::RwLock;

use ffprofile::{PixelRect, SqPackReader, color_theme_type_from_cfg};
use icexiv_data::dat::FfxivCfg;
use image::RgbaImage;
use serde::{Deserialize, Serialize};

/// Optional 1-bit panel text polarity hint for L1 normalization.
///
/// This is the **only** theme-derived parameter in the entire vision pipeline.
/// Downstream L2/L3 operators never branch on theme or polarity; they strictly consume
/// the unified bright-on-black foreground maps emitted by L1.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TextPolarity {
    /// Zero-config blind mode (`P1b`: `max_c |RGB - bg|`), works across all 8 themes.
    #[default]
    AutoBlind,
    /// Bright text on dark panel (`P6`, `s = +1`: `max(0, max_c(RGB - bg))`).
    LightOnDark,
    /// Dark text on light panel (`P6`, `s = -1`: `max(0, max_c(bg - RGB))`).
    DarkOnLight,
}

/// Default CN 7.55 `UIColor[1]` primary text polarities for `ColorThemeType` `0..=7`.
/// Overwritten dynamically from `exd/uicolor_0.exd` when [`init_native_ui_color_polarities`] runs.
static THEME_POLARITIES: RwLock<[TextPolarity; 8]> = RwLock::new([
    TextPolarity::LightOnDark, // T0 Dark
    TextPolarity::DarkOnLight, // T1 Light
    TextPolarity::LightOnDark, // T2 Classic
    TextPolarity::LightOnDark, // T3 ClearBlue
    TextPolarity::DarkOnLight, // T4 ClearWhite
    TextPolarity::LightOnDark, // T5 ClearGreen
    TextPolarity::LightOnDark, // T6 ClearBlack
    TextPolarity::DarkOnLight, // T7 ClearPink
]);

impl TextPolarity {
    /// Derive the 1-bit panel text polarity for `ColorThemeType` (`0..=7`) from `UIColor[1]`.
    pub fn from_color_theme_type(theme_id: u8) -> Self {
        if theme_id > 7 {
            return Self::AutoBlind;
        }
        THEME_POLARITIES
            .read()
            .ok()
            .map(|arr| arr[theme_id as usize])
            .unwrap_or(Self::AutoBlind)
    }

    /// Derive optional 1-bit polarity from `FFXIV.cfg` (`ColorThemeType`).
    /// Returns [`Self::AutoBlind`] when `ColorThemeType` is absent from `cfg`.
    pub fn from_cfg_optional(cfg: &FfxivCfg) -> Self {
        match cfg
            .get("ColorThemeType")
            .and_then(|v| v.parse::<u8>().ok())
            .filter(|&t| t <= 7)
        {
            Some(tid) => Self::from_color_theme_type(tid),
            None => Self::AutoBlind,
        }
    }

    /// Derive polarity from `FFXIV.cfg` using FFXIV's default (`0 = Dark`) when omitted.
    pub fn from_cfg_or_default_dark(cfg: &FfxivCfg) -> Self {
        Self::from_color_theme_type(color_theme_type_from_cfg(cfg))
    }
}

/// Load `exd/uicolor.exh` + `exd/uicolor_0.exd` row 1 (`UIColor[1]`) from SqPack and update
/// the 8-entry 1-bit text polarity lookup table (`luma(UIColor[1]) < 128 => DarkOnLight`).
pub fn init_native_ui_color_polarities(reader: &SqPackReader) -> bool {
    let Ok(exh) = reader.read_bytes("exd/uicolor.exh") else {
        return false;
    };
    let Ok(exd) = reader.read_bytes("exd/uicolor_0.exd") else {
        return false;
    };
    let Some(polarities) = parse_uicolor_row1_polarities(&exh, &exd) else {
        return false;
    };
    if let Ok(mut guard) = THEME_POLARITIES.write() {
        *guard = polarities;
    }
    true
}

fn parse_uicolor_row1_polarities(exh: &[u8], exd: &[u8]) -> Option<[TextPolarity; 8]> {
    if exh.len() < 32 || &exh[0..4] != b"EXHF" || exd.len() < 32 || &exd[0..4] != b"EXDF" {
        return None;
    }
    let col_cnt = usize::from(u16::from_be_bytes([exh[8], exh[9]]));
    if exh.len() < 32 + col_cnt * 4 {
        return None;
    }
    let mut u32_offs = Vec::new();
    for i in 0..col_cnt {
        let off = 32 + i * 4;
        let ctype = u16::from_be_bytes([exh[off], exh[off + 1]]);
        let coff = usize::from(u16::from_be_bytes([exh[off + 2], exh[off + 3]]));
        if ctype == 7 {
            u32_offs.push(coff);
        }
    }
    if u32_offs.is_empty() {
        return None;
    }
    let index_size = u32::from_be_bytes([exd[8], exd[9], exd[10], exd[11]]) as usize;
    if exd.len() < 32 + index_size {
        return None;
    }
    for i in 0..(index_size / 8) {
        let eoff = 32 + i * 8;
        let rid = u32::from_be_bytes([exd[eoff], exd[eoff + 1], exd[eoff + 2], exd[eoff + 3]]);
        if rid != 1 {
            continue;
        }
        let roff = u32::from_be_bytes([exd[eoff + 4], exd[eoff + 5], exd[eoff + 6], exd[eoff + 7]])
            as usize;
        let payload = roff.checked_add(6)?;
        let mut out = [TextPolarity::LightOnDark; 8];
        for (ti, &coff) in u32_offs.iter().take(8).enumerate() {
            let p = payload.checked_add(coff)?;
            if p + 4 > exd.len() {
                return None;
            }
            let r = f32::from(exd[p]);
            let g = f32::from(exd[p + 1]);
            let b = f32::from(exd[p + 2]);
            let luma = 0.299 * r + 0.587 * g + 0.114 * b;
            out[ti] = if luma < 128.0 {
                TextPolarity::DarkOnLight
            } else {
                TextPolarity::LightOnDark
            };
        }
        return Some(out);
    }
    None
}

// ═══════════════════════════════════════════════════════════════════════════
// L1-A: Unified Panel Text / Digit Foreground Extraction (P6 / P1b)
// ═══════════════════════════════════════════════════════════════════════════

/// Spatial background estimation strategy for [`extract_panel_text_foreground`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PanelBgMode {
    /// 1D block-column median (`BlockColMedian1D`): tracks horizontal 3D transitions without
    /// eroding dense hollow digit interiors (`0`, `8`, `6`, `9`). Optimal for narrow digit strings.
    BlockColMedian1D,
    /// 2D local median (`LocalMedian2D`): tracks arbitrary 2D gradients & translucent 3D backdrops.
    /// Optimal for wide titles, Chinese labels, condition names, and buff names.
    LocalMedian2D,
}

/// Unified bright-on-black foreground intensity map (`0.0..=255.0` contrast scale).
#[derive(Debug, Clone)]
pub struct PanelTextForeground {
    pub width: usize,
    pub height: usize,
    /// Per-pixel foreground contrast `0.0..=255.0` (always bright strokes on 0 background).
    pub data: Vec<f32>,
    /// Maximum foreground contrast across the ROI.
    pub peak: f32,
}

#[inline]
fn channel_polarity_contrast(
    r: f32,
    g: f32,
    b: f32,
    bg_r: f32,
    bg_g: f32,
    bg_b: f32,
    polarity: TextPolarity,
) -> f32 {
    match polarity {
        TextPolarity::LightOnDark => (r - bg_r).max(g - bg_g).max(b - bg_b).max(0.0),
        TextPolarity::DarkOnLight => (bg_r - r).max(bg_g - g).max(bg_b - b).max(0.0),
        TextPolarity::AutoBlind => (r - bg_r).abs().max((g - bg_g).abs()).max((b - bg_b).abs()),
    }
}

/// Extract a unified bright-on-black foreground contrast map (`0..=255`) from any of the
/// 8 FFXIV UI themes (dark, light, classic blue, or translucent over any 3D backdrop).
pub fn extract_panel_text_foreground(
    roi: &RgbaImage,
    bg_mode: PanelBgMode,
    polarity: TextPolarity,
) -> Option<PanelTextForeground> {
    let (w_u, h_u) = roi.dimensions();
    let w = w_u as usize;
    let h = h_u as usize;
    if w < 4 || h < 4 {
        return None;
    }

    let raw = roi.as_raw();
    let mut data = vec![0.0f32; w * h];
    let mut peak = 0.0f32;

    match bg_mode {
        PanelBgMode::BlockColMedian1D => {
            // Divide columns into horizontal blocks of width `block_w` and compute per-channel
            // median across full ROI height `0..h` (preserves dense digit cavities while tracking
            // sharp left/right 3D transitions like SharpSplitBW).
            let block_w = (h / 2).clamp(8, 20);
            let n_blocks = w.div_ceil(block_w).max(1);
            let mut blk_r = Vec::with_capacity(n_blocks);
            let mut blk_g = Vec::with_capacity(n_blocks);
            let mut blk_b = Vec::with_capacity(n_blocks);
            let mut blk_cx = Vec::with_capacity(n_blocks);

            let mut rs = Vec::with_capacity(block_w * h);
            let mut gs = Vec::with_capacity(block_w * h);
            let mut bs = Vec::with_capacity(block_w * h);

            for bi in 0..n_blocks {
                let x0 = bi * block_w;
                let x1 = ((bi + 1) * block_w).min(w);
                // If last sliver is very narrow, expand left slightly so median is well-populated.
                let sx0 = if x1 - x0 < 4 {
                    x1.saturating_sub(block_w.min(w))
                } else {
                    x0
                };
                rs.clear();
                gs.clear();
                bs.clear();
                let mut edge_lumas = Vec::with_capacity((x1 - sx0) * 4);
                let border_rows = (h / 6).clamp(1, 2);
                for y in 0..h {
                    let row_off = y * w * 4;
                    let is_edge = y < border_rows || y >= h.saturating_sub(border_rows);
                    for x in sx0..x1 {
                        let off = row_off + x * 4;
                        let r = raw[off];
                        let g = raw[off + 1];
                        let b = raw[off + 2];
                        rs.push(r);
                        gs.push(g);
                        bs.push(b);
                        if is_edge {
                            edge_lumas.push(
                                0.299 * f32::from(r) + 0.587 * f32::from(g) + 0.114 * f32::from(b),
                            );
                        }
                    }
                }
                let n = rs.len();
                let q_idx = match polarity {
                    TextPolarity::LightOnDark => (n / 4).min(n.saturating_sub(1)),
                    TextPolarity::DarkOnLight => ((n * 3) / 4).min(n.saturating_sub(1)),
                    TextPolarity::AutoBlind => {
                        // In blind mode, pick q25 vs q75 anchored to top/bottom border rows of the block
                        // so dense blocky digits covering >50% of block pixels never hijack the median.
                        let q25_i = (n / 4).min(n.saturating_sub(1));
                        let q75_i = ((n * 3) / 4).min(n.saturating_sub(1));
                        let mut rs_c = rs.clone();
                        let mut gs_c = gs.clone();
                        let mut bs_c = bs.clone();
                        let l25 = 0.299 * f32::from(*rs_c.select_nth_unstable(q25_i).1)
                            + 0.587 * f32::from(*gs_c.select_nth_unstable(q25_i).1)
                            + 0.114 * f32::from(*bs_c.select_nth_unstable(q25_i).1);
                        let l75 = 0.299 * f32::from(*rs_c.select_nth_unstable(q75_i).1)
                            + 0.587 * f32::from(*gs_c.select_nth_unstable(q75_i).1)
                            + 0.114 * f32::from(*bs_c.select_nth_unstable(q75_i).1);
                        let edge_med = if !edge_lumas.is_empty() {
                            let em = edge_lumas.len() / 2;
                            *edge_lumas.select_nth_unstable_by(em, f32::total_cmp).1
                        } else {
                            0.5 * (l25 + l75)
                        };
                        if (edge_med - l25).abs() <= (edge_med - l75).abs() {
                            q25_i
                        } else {
                            q75_i
                        }
                    }
                };
                let mr = f32::from(*rs.select_nth_unstable(q_idx).1);
                let mg = f32::from(*gs.select_nth_unstable(q_idx).1);
                let mb = f32::from(*bs.select_nth_unstable(q_idx).1);
                blk_r.push(mr);
                blk_g.push(mg);
                blk_b.push(mb);
                blk_cx.push((x0 + x1) as f32 * 0.5);
            }

            // Precompute per-column background via piecewise-linear interpolation between block centers
            // (with sharp-step preservation: if adjacent block medians jump > 22, use nearest block
            // so a vertical SharpSplitBW edge doesn't create a false smeared gradient across 10px).
            let mut col_bg = vec![[0.0f32; 3]; w];
            for (x, bg_slot) in col_bg.iter_mut().enumerate() {
                let xf = x as f32 + 0.5;
                if n_blocks == 1 || xf <= blk_cx[0] {
                    *bg_slot = [blk_r[0], blk_g[0], blk_b[0]];
                } else if xf >= blk_cx[n_blocks - 1] {
                    let last = n_blocks - 1;
                    *bg_slot = [blk_r[last], blk_g[last], blk_b[last]];
                } else {
                    let mut idx = 0usize;
                    while idx + 1 < n_blocks && blk_cx[idx + 1] < xf {
                        idx += 1;
                    }
                    let jump = (blk_r[idx] - blk_r[idx + 1])
                        .abs()
                        .max((blk_g[idx] - blk_g[idx + 1]).abs())
                        .max((blk_b[idx] - blk_b[idx + 1]).abs());
                    let t = ((xf - blk_cx[idx]) / (blk_cx[idx + 1] - blk_cx[idx]).max(1.0))
                        .clamp(0.0, 1.0);
                    if jump >= 22.0 {
                        let pick = if t < 0.5 { idx } else { idx + 1 };
                        *bg_slot = [blk_r[pick], blk_g[pick], blk_b[pick]];
                    } else {
                        *bg_slot = [
                            blk_r[idx] * (1.0 - t) + blk_r[idx + 1] * t,
                            blk_g[idx] * (1.0 - t) + blk_g[idx + 1] * t,
                            blk_b[idx] * (1.0 - t) + blk_b[idx + 1] * t,
                        ];
                    }
                }
            }

            for y in 0..h {
                let row_off = y * w * 4;
                let dst_row = y * w;
                for x in 0..w {
                    let off = row_off + x * 4;
                    let [br, bg, bb] = col_bg[x];
                    let v = channel_polarity_contrast(
                        f32::from(raw[off]),
                        f32::from(raw[off + 1]),
                        f32::from(raw[off + 2]),
                        br,
                        bg,
                        bb,
                        polarity,
                    );
                    data[dst_row + x] = v;
                    if v > peak {
                        peak = v;
                    }
                }
            }
        }
        PanelBgMode::LocalMedian2D => {
            // Fast scale-invariant 2D local median on a stride-2 grid with stack-allocated buffers
            // (zero inner alloc): radius scales with crop height up to 48px (4K 48px CJK glyphs),
            // while sample_step keeps <= 100 sample points per grid cell.
            let rad = ((h as f32) * 0.42).round().clamp(5.0, 26.0) as isize;
            let sample_step = ((rad * 2) / 9).max(2);
            let grid_step = 2usize;
            let gw = w.div_ceil(grid_step);
            let gh = h.div_ceil(grid_step);
            let mut bg_grid = vec![[0.0f32; 3]; gw * gh];

            let mut rs = [0u8; 128];
            let mut gs = [0u8; 128];
            let mut bs = [0u8; 128];

            for gy in 0..gh {
                let cy = (gy * grid_step).min(h - 1) as isize;
                let y0 = (cy - rad).max(0);
                let y1 = (cy + rad).min(h as isize - 1);
                for gx in 0..gw {
                    let cx = (gx * grid_step).min(w - 1) as isize;
                    let x0 = (cx - rad).max(0);
                    let x1 = (cx + rad).min(w as isize - 1);
                    let mut n = 0usize;
                    let mut sy = y0;
                    while sy <= y1 {
                        let row_off = (sy as usize) * w * 4;
                        let mut sx = x0;
                        while sx <= x1 && n < 128 {
                            let off = row_off + (sx as usize) * 4;
                            rs[n] = raw[off];
                            gs[n] = raw[off + 1];
                            bs[n] = raw[off + 2];
                            n += 1;
                            sx += sample_step;
                        }
                        sy += sample_step;
                    }
                    if n == 0 {
                        continue;
                    }
                    let mid = n / 2;
                    let mr = f32::from(*rs[..n].select_nth_unstable(mid).1);
                    let mg = f32::from(*gs[..n].select_nth_unstable(mid).1);
                    let mb = f32::from(*bs[..n].select_nth_unstable(mid).1);
                    bg_grid[gy * gw + gx] = [mr, mg, mb];
                }
            }

            for y in 0..h {
                let gy = (y / grid_step).min(gh - 1);
                let row_off = y * w * 4;
                let dst_row = y * w;
                let grid_row = gy * gw;
                for x in 0..w {
                    let gx = (x / grid_step).min(gw - 1);
                    let [br, bg, bb] = bg_grid[grid_row + gx];
                    let off = row_off + x * 4;
                    let v = channel_polarity_contrast(
                        f32::from(raw[off]),
                        f32::from(raw[off + 1]),
                        f32::from(raw[off + 2]),
                        br,
                        bg,
                        bb,
                        polarity,
                    );
                    data[dst_row + x] = v;
                    if v > peak {
                        peak = v;
                    }
                }
            }
        }
    }

    Some(PanelTextForeground {
        width: w,
        height: h,
        data,
        peak,
    })
}

// ═══════════════════════════════════════════════════════════════════════════
// L1-B: Same-Scale Unsigned Gradient Orientation Cross-Correlation (P4 + M4b)
// ═══════════════════════════════════════════════════════════════════════════

/// Precomputed Sobel gradient orientation template for Steger-style polarity-invariant matching.
#[derive(Debug, Clone)]
pub struct UnsignedGradTemplate {
    pub width: usize,
    pub height: usize,
    /// Unit Sobel gradient `(ux, uy)` and gradient magnitude `mag` per pixel.
    pub ux: Vec<f32>,
    pub uy: Vec<f32>,
    pub mag: Vec<f32>,
    pub mag_sum: f32,
}

impl UnsignedGradTemplate {
    /// Build a gradient orientation template from a single-channel `[0..1]` glyph bitmap.
    pub fn from_gray(gray: &[f32], width: usize, height: usize) -> Option<Self> {
        if width < 3 || height < 3 || gray.len() < width * height {
            return None;
        }
        let n = width * height;
        let mut ux = vec![0.0f32; n];
        let mut uy = vec![0.0f32; n];
        let mut mag = vec![0.0f32; n];
        let mut mag_sum = 0.0f32;

        for y in 1..(height - 1) {
            for x in 1..(width - 1) {
                let g = |xx: usize, yy: usize| gray[yy * width + xx];
                let gx = -g(x - 1, y - 1) + g(x + 1, y - 1) - 2.0 * g(x - 1, y) + 2.0 * g(x + 1, y)
                    - g(x - 1, y + 1)
                    + g(x + 1, y + 1);
                let gy = -g(x - 1, y - 1) - 2.0 * g(x, y - 1) - g(x + 1, y - 1)
                    + g(x - 1, y + 1)
                    + 2.0 * g(x, y + 1)
                    + g(x + 1, y + 1);
                let m = (gx * gx + gy * gy).sqrt();
                let idx = y * width + x;
                if m > 1e-4 {
                    ux[idx] = gx / m;
                    uy[idx] = gy / m;
                    mag[idx] = m;
                    mag_sum += m;
                }
            }
        }
        if mag_sum < 1e-4 {
            return None;
        }
        Some(Self {
            width,
            height,
            ux,
            uy,
            mag,
            mag_sum,
        })
    }
}

/// Resize an RGBA ROI to `(tw, th)` **first**, then compute max-gradient-channel Sobel
/// unit orientations `(ux, uy)` and magnitudes `mag`.
///
/// Resizing before Sobel is mandatory: computing Sobel before downsampling cancels
/// opposite-sign thin-stroke edges (dropping accuracy by ~12 percentage points).
pub fn compute_scaled_rgb_sobel(
    roi: &RgbaImage,
    tw: usize,
    th: usize,
) -> Option<(Vec<f32>, Vec<f32>, Vec<f32>)> {
    let (sw_u, sh_u) = roi.dimensions();
    let sw = sw_u as usize;
    let sh = sh_u as usize;
    if sw < 2 || sh < 2 || tw < 3 || th < 3 {
        return None;
    }

    // 1. Bilinearly resize R, G, B to canonical (tw, th) FIRST.
    let raw = roi.as_raw();
    let n = tw * th;
    let mut r_buf = vec![0.0f32; n];
    let mut g_buf = vec![0.0f32; n];
    let mut b_buf = vec![0.0f32; n];
    let sx_scale = sw as f32 / tw as f32;
    let sy_scale = sh as f32 / th as f32;
    let max_sx = (sw - 1) as f32;
    let max_sy = (sh - 1) as f32;

    for dy in 0..th {
        let fy = ((dy as f32 + 0.5) * sy_scale - 0.5).clamp(0.0, max_sy);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let wy = fy - y0 as f32;
        let iwy = 1.0 - wy;
        for dx in 0..tw {
            let fx = ((dx as f32 + 0.5) * sx_scale - 0.5).clamp(0.0, max_sx);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let wx = fx - x0 as f32;
            let iwx = 1.0 - wx;
            let i00 = (y0 * sw + x0) * 4;
            let i01 = (y0 * sw + x1) * 4;
            let i10 = (y1 * sw + x0) * 4;
            let i11 = (y1 * sw + x1) * 4;
            let dst = dy * tw + dx;
            let interp = |c: usize| -> f32 {
                let top = f32::from(raw[i00 + c]) * iwx + f32::from(raw[i01 + c]) * wx;
                let bot = f32::from(raw[i10 + c]) * iwx + f32::from(raw[i11 + c]) * wx;
                top * iwy + bot * wy
            };
            r_buf[dst] = interp(0);
            g_buf[dst] = interp(1);
            b_buf[dst] = interp(2);
        }
    }

    // 2. Compute Sobel on each channel and select the channel with maximum gradient energy.
    let mut ux = vec![0.0f32; n];
    let mut uy = vec![0.0f32; n];
    let mut mag = vec![0.0f32; n];
    let sobel_at = |buf: &[f32], x: usize, y: usize| -> (f32, f32, f32) {
        let g = |xx: usize, yy: usize| buf[yy * tw + xx];
        let gx = -g(x - 1, y - 1) + g(x + 1, y - 1) - 2.0 * g(x - 1, y) + 2.0 * g(x + 1, y)
            - g(x - 1, y + 1)
            + g(x + 1, y + 1);
        let gy = -g(x - 1, y - 1) - 2.0 * g(x, y - 1) - g(x + 1, y - 1)
            + g(x - 1, y + 1)
            + 2.0 * g(x, y + 1)
            + g(x + 1, y + 1);
        (gx, gy, gx * gx + gy * gy)
    };

    for y in 1..(th - 1) {
        for x in 1..(tw - 1) {
            let (rx, ry, r2) = sobel_at(&r_buf, x, y);
            let (gx, gy, g2) = sobel_at(&g_buf, x, y);
            let (bx, by, b2) = sobel_at(&b_buf, x, y);
            let (best_x, best_y, best_2) = if r2 >= g2 && r2 >= b2 {
                (rx, ry, r2)
            } else if g2 >= b2 {
                (gx, gy, g2)
            } else {
                (bx, by, b2)
            };
            let m = best_2.sqrt();
            let idx = y * tw + x;
            if m > 1e-3 {
                ux[idx] = best_x / m;
                uy[idx] = best_y / m;
                mag[idx] = m;
            }
        }
    }

    Some((ux, uy, mag))
}

/// Steger-style polarity- & color-invariant unsigned gradient orientation score (`[0.0, 1.0]`)
/// with `±1px` micro-shift search.
pub fn unsigned_gradient_orientation_score(roi: &RgbaImage, tmpl: &UnsignedGradTemplate) -> f32 {
    let Some((oux, ouy, omag)) = compute_scaled_rgb_sobel(roi, tmpl.width, tmpl.height) else {
        return 0.0;
    };
    score_unsigned_grad_vectors(&oux, &ouy, &omag, tmpl)
}

/// Score precomputed scaled Sobel vectors `(oux, ouy, omag)` against `tmpl` over `±1px` shifts.
pub fn score_unsigned_grad_vectors(
    oux: &[f32],
    ouy: &[f32],
    omag: &[f32],
    tmpl: &UnsignedGradTemplate,
) -> f32 {
    let w = tmpl.width;
    let h = tmpl.height;
    let n = w * h;
    if oux.len() < n || ouy.len() < n || omag.len() < n || tmpl.mag_sum <= 1e-5 {
        return 0.0;
    }

    // Soft-normalize observed magnitude to damp flat-background noise
    let mut max_om = 0.0f32;
    for &m in &omag[..n] {
        if m > max_om {
            max_om = m;
        }
    }
    if max_om < 12.0 {
        return 0.0;
    }
    let min_om = max_om * 0.10;

    let mut best = 0.0f32;
    for sy in -1i32..=1 {
        for sx in -1i32..=1 {
            let mut dot_sum = 0.0f32;
            let mut o_norm_sq = 0.0f32;
            let mut t_norm_sq = 0.0f32;
            for y in 1..(h - 1) {
                let oy = y as i32 + sy;
                if oy < 1 || oy >= (h - 1) as i32 {
                    continue;
                }
                let o_row = (oy as usize) * w;
                let t_row = y * w;
                for x in 1..(w - 1) {
                    let ox = x as i32 + sx;
                    if ox < 1 || ox >= (w - 1) as i32 {
                        continue;
                    }
                    let oi = o_row + ox as usize;
                    let ti = t_row + x;
                    let om = if omag[oi] >= min_om { omag[oi] } else { 0.0 };
                    let tm = tmpl.mag[ti];
                    o_norm_sq += om * om;
                    t_norm_sq += tm * tm;
                    if om > 0.0 && tm > 0.0 {
                        let cos_abs = (oux[oi] * tmpl.ux[ti] + ouy[oi] * tmpl.uy[ti]).abs();
                        dot_sum += cos_abs * om * tm;
                    }
                }
            }
            let denom = (o_norm_sq * t_norm_sq).sqrt();
            if denom > 1e-5 {
                let sc = (dot_sum / denom).clamp(0.0, 1.0);
                if sc > best {
                    best = sc;
                }
            }
        }
    }
    best
}

// ═══════════════════════════════════════════════════════════════════════════
// L1-C: Polarity-Invariant 1D Structural Line Detector (D4)
// ═══════════════════════════════════════════════════════════════════════════

/// Output of [`detect_structural_line_1d`] (`D4` morphological Top-Hat + Black-Hat).
#[derive(Debug, Clone)]
pub struct StructuralLine1D {
    /// Absolute frame row coordinate of the strongest structural line peak.
    pub y: u32,
    /// Cross-column median morphological line energy at `y` (`0.0..=255.0`).
    pub peak_energy: f32,
    /// Fraction of sampled columns exceeding the contrast threshold at `y` (`0.0..=1.0`).
    pub coverage: f32,
    /// Fraction of adjacent sampled column pairs along `y` that are color-coherent (`0.0..=1.0`).
    pub coherence: f32,
}

/// Compute 1D vertical morphological Top-Hat + Black-Hat (`max_c max(I - open, close - I)`)
/// along column `x` for rows `[y0..=y1]`, writing results into `out`.
fn column_morph_line_response(
    frame: &RgbaImage,
    x: u32,
    y0: u32,
    y1: u32,
    half_k: usize,
    out: &mut [f32],
) {
    let fh = frame.height();
    let pad = half_k as i32;
    let ext_y0 = (y0 as i32 - pad).max(0) as u32;
    let ext_y1 = (y1 as i32 + pad).min(fh.saturating_sub(1) as i32) as u32;
    let ext_len = (ext_y1 - ext_y0 + 1) as usize;
    let out_len = (y1 - y0 + 1) as usize;
    debug_assert!(out.len() >= out_len);

    // Fetch single column RGB values once
    let mut cols = [[0u8; 3]; 512];
    let mut dyn_cols: Vec<[u8; 3]>;
    let col_slice: &mut [[u8; 3]] = if ext_len <= cols.len() {
        &mut cols[..ext_len]
    } else {
        dyn_cols = vec![[0u8; 3]; ext_len];
        &mut dyn_cols[..]
    };
    for (i, slot) in col_slice.iter_mut().enumerate() {
        let p = frame.get_pixel(x, ext_y0 + i as u32);
        *slot = [p[0], p[1], p[2]];
    }

    // For each channel: compute eroded (min over window) and dilated (max over window),
    // then open = dilate(erode), close = erode(dilate).
    let mut buf_min = vec![0u8; ext_len];
    let mut buf_max = vec![0u8; ext_len];
    for v in out.iter_mut().take(out_len) {
        *v = 0.0;
    }

    let base_off = (y0 - ext_y0) as usize;
    for c in 0..3 {
        for i in 0..ext_len {
            let lo = i.saturating_sub(half_k);
            let hi = (i + half_k).min(ext_len - 1);
            let mut mn = 255u8;
            let mut mx = 0u8;
            for item in &col_slice[lo..=hi] {
                let v = item[c];
                if v < mn {
                    mn = v;
                }
                if v > mx {
                    mx = v;
                }
            }
            buf_min[i] = mn;
            buf_max[i] = mx;
        }

        for (r, slot) in out.iter_mut().enumerate().take(out_len) {
            let i = base_off + r;
            let lo = i.saturating_sub(half_k);
            let hi = (i + half_k).min(ext_len - 1);
            let mut open_v = 0u8;
            let mut close_v = 255u8;
            for k in lo..=hi {
                if buf_min[k] > open_v {
                    open_v = buf_min[k];
                }
                if buf_max[k] < close_v {
                    close_v = buf_max[k];
                }
            }
            let val = col_slice[i][c];
            let tophat = f32::from(val.saturating_sub(open_v));
            let blackhat = f32::from(close_v.saturating_sub(val));
            let resp = tophat.max(blackhat);
            if resp > *slot {
                *slot = resp;
            }
        }
    }
}

/// Polarity- and theme-invariant 1D horizontal structural line detector (`D4`).
///
/// Maps embossed lines (`T0`), dark thin lines (`T1/T4/T7`), pure white lines (`T2`),
/// and high-chroma colored lines (`T3/T5/T7`) onto a single positive-peak 1D energy profile.
#[allow(clippy::too_many_arguments)]
pub fn detect_structural_line_1d(
    frame: &RgbaImage,
    x0: u32,
    x1: u32,
    y0: u32,
    y1: u32,
    half_kernel: usize,
    min_peak_energy: f32,
    min_coverage: f32,
) -> Option<StructuralLine1D> {
    let (fw, fh) = frame.dimensions();
    if fw < 8 || fh < 8 {
        return None;
    }
    let x0 = x0.min(fw - 1);
    let x1 = x1.min(fw - 1);
    let y0 = y0.min(fh - 1);
    let y1 = y1.min(fh - 1);
    if x1 <= x0 + 16 || y1 < y0 {
        return None;
    }

    let half_k = half_kernel.clamp(2, 6);
    let rows = (y1 - y0 + 1) as usize;
    let span = (x1 - x0 + 1) as usize;
    let step_x = (span / 48).max(1) as u32;
    let mut xs = Vec::with_capacity(64);
    let mut cx = x0;
    while cx <= x1 {
        xs.push(cx);
        cx = cx.saturating_add(step_x);
    }
    let n_cols = xs.len();
    if n_cols < 8 {
        return None;
    }

    // Store column responses transposed as [row][col] for fast per-row median.
    let mut grid = vec![0.0f32; rows * n_cols];
    let mut col_buf = vec![0.0f32; rows];
    for (ci, &x) in xs.iter().enumerate() {
        column_morph_line_response(frame, x, y0, y1, half_k, &mut col_buf);
        for r in 0..rows {
            grid[r * n_cols + ci] = col_buf[r];
        }
    }

    let mut scratch = vec![0.0f32; n_cols];
    let mut best: Option<(f32, usize, f32, f32, f32)> = None; // (score, row_idx, peak_e, cov, coh)

    for r in 0..rows {
        let row_slice = &grid[r * n_cols..(r + 1) * n_cols];
        scratch.copy_from_slice(row_slice);
        let med = *scratch.select_nth_unstable_by(n_cols / 2, f32::total_cmp).1;
        if med < min_peak_energy {
            continue;
        }
        let col_thr = (med * 0.45).max(min_peak_energy * 0.60);
        let passed = row_slice.iter().filter(|&&v| v >= col_thr).count();
        let coverage = passed as f32 / n_cols as f32;
        if coverage < min_coverage {
            continue;
        }

        // Along-line horizontal coherence: consecutive sampled columns on the divider have smooth color
        // (even over SharpSplitBW translucent themes, only 1 of ~48 adjacent pairs crosses the split!).
        let y_abs = y0 + r as u32;
        let mut coh_ok = 0usize;
        for ci in 0..(n_cols - 1) {
            let p0 = frame.get_pixel(xs[ci], y_abs);
            let p1 = frame.get_pixel(xs[ci + 1], y_abs);
            let diff = p0[0]
                .abs_diff(p1[0])
                .max(p0[1].abs_diff(p1[1]))
                .max(p0[2].abs_diff(p1[2]));
            if diff <= 36 {
                coh_ok += 1;
            }
        }
        let coherence = coh_ok as f32 / (n_cols - 1).max(1) as f32;
        if coherence < 0.68 {
            continue;
        }

        let score = med * coverage * (0.5 + 0.5 * coherence);
        if best.is_none_or(|(bs, _, _, _, _)| score > bs) {
            best = Some((score, r, med, coverage, coherence));
        }
    }

    let (_, r_idx, peak_energy, coverage, coherence) = best?;
    Some(StructuralLine1D {
        y: y0 + r_idx as u32,
        peak_energy,
        coverage,
        coherence,
    })
}

/// Output of [`detect_structural_line_vertical_1d`] (vertical `D4` morphological Top-Hat + Black-Hat).
#[derive(Debug, Clone)]
pub struct StructuralLineVertical1D {
    /// Absolute frame column coordinate of the strongest vertical structural line peak.
    pub x: u32,
    /// Cross-row median morphological line energy at `x` (`0.0..=255.0`).
    pub peak_energy: f32,
    /// Fraction of sampled rows exceeding the contrast threshold at `x` (`0.0..=1.0`).
    pub coverage: f32,
    /// Fraction of adjacent sampled row pairs along `x` that are color-coherent (`0.0..=1.0`).
    pub coherence: f32,
}

/// Compute 1D horizontal morphological Top-Hat + Black-Hat (`max_c max(I - open, close - I)`)
/// along row `y` for columns `[x0..=x1]`, writing results into `out`.
fn row_morph_line_response(
    frame: &RgbaImage,
    y: u32,
    x0: u32,
    x1: u32,
    half_k: usize,
    out: &mut [f32],
) {
    let fw = frame.width();
    let pad = half_k as i32;
    let ext_x0 = (x0 as i32 - pad).max(0) as u32;
    let ext_x1 = (x1 as i32 + pad).min(fw.saturating_sub(1) as i32) as u32;
    let ext_len = (ext_x1 - ext_x0 + 1) as usize;
    let out_len = (x1 - x0 + 1) as usize;
    debug_assert!(out.len() >= out_len);

    // Fetch single row RGB values once
    let mut rows_stack = [[0u8; 3]; 512];
    let mut dyn_rows: Vec<[u8; 3]>;
    let row_slice: &mut [[u8; 3]] = if ext_len <= rows_stack.len() {
        &mut rows_stack[..ext_len]
    } else {
        dyn_rows = vec![[0u8; 3]; ext_len];
        &mut dyn_rows[..]
    };
    for (i, slot) in row_slice.iter_mut().enumerate() {
        let p = frame.get_pixel(ext_x0 + i as u32, y);
        *slot = [p[0], p[1], p[2]];
    }

    let mut buf_min = vec![0u8; ext_len];
    let mut buf_max = vec![0u8; ext_len];
    for v in out.iter_mut().take(out_len) {
        *v = 0.0;
    }

    let base_off = (x0 - ext_x0) as usize;
    for c in 0..3 {
        for i in 0..ext_len {
            let lo = i.saturating_sub(half_k);
            let hi = (i + half_k).min(ext_len - 1);
            let mut mn = 255u8;
            let mut mx = 0u8;
            for item in &row_slice[lo..=hi] {
                let v = item[c];
                if v < mn {
                    mn = v;
                }
                if v > mx {
                    mx = v;
                }
            }
            buf_min[i] = mn;
            buf_max[i] = mx;
        }

        for (col, slot) in out.iter_mut().enumerate().take(out_len) {
            let i = base_off + col;
            let lo = i.saturating_sub(half_k);
            let hi = (i + half_k).min(ext_len - 1);
            let mut open_v = 0u8;
            let mut close_v = 255u8;
            for k in lo..=hi {
                if buf_min[k] > open_v {
                    open_v = buf_min[k];
                }
                if buf_max[k] < close_v {
                    close_v = buf_max[k];
                }
            }
            let val = row_slice[i][c];
            let tophat = f32::from(val.saturating_sub(open_v));
            let blackhat = f32::from(close_v.saturating_sub(val));
            let resp = tophat.max(blackhat);
            if resp > *slot {
                *slot = resp;
            }
        }
    }
}

/// Polarity- and theme-invariant 1D vertical structural line detector (vertical `D4`).
///
/// Exact vertical counterpart of [`detect_structural_line_1d`]: maps embossed vertical dividers
/// (`T0`), dark thin dividers (`T1/T4/T7`), pure white dividers (`T2`), and high-chroma colored
/// dividers (`T3/T5/T7`) onto a single positive-peak 1D energy profile while rejecting flat regions
/// and translucent background steps (`SharpSplitBW`).
#[allow(clippy::too_many_arguments)]
pub fn detect_structural_line_vertical_1d(
    frame: &RgbaImage,
    x0: u32,
    x1: u32,
    y0: u32,
    y1: u32,
    half_kernel: usize,
    min_peak_energy: f32,
    min_coverage: f32,
) -> Option<StructuralLineVertical1D> {
    let (fw, fh) = frame.dimensions();
    if fw < 8 || fh < 8 {
        return None;
    }
    let x0 = x0.min(fw - 1);
    let x1 = x1.min(fw - 1);
    let y0 = y0.min(fh - 1);
    let y1 = y1.min(fh - 1);
    if y1 <= y0 + 16 || x1 < x0 {
        return None;
    }

    let half_k = half_kernel.clamp(2, 6);
    let cols = (x1 - x0 + 1) as usize;
    let span = (y1 - y0 + 1) as usize;
    let step_y = (span / 48).max(1) as u32;
    let mut ys = Vec::with_capacity(64);
    let mut cy = y0;
    while cy <= y1 {
        ys.push(cy);
        cy = cy.saturating_add(step_y);
    }
    let n_rows = ys.len();
    if n_rows < 8 {
        return None;
    }

    // Store row responses transposed as [col][row] for fast per-column median.
    let mut grid = vec![0.0f32; cols * n_rows];
    let mut row_buf = vec![0.0f32; cols];
    for (ri, &y) in ys.iter().enumerate() {
        row_morph_line_response(frame, y, x0, x1, half_k, &mut row_buf);
        for c in 0..cols {
            grid[c * n_rows + ri] = row_buf[c];
        }
    }

    let mut scratch = vec![0.0f32; n_rows];
    let mut best: Option<(f32, usize, f32, f32, f32)> = None; // (score, col_idx, peak_e, cov, coh)

    for c in 0..cols {
        let col_slice = &grid[c * n_rows..(c + 1) * n_rows];
        scratch.copy_from_slice(col_slice);
        let med = *scratch.select_nth_unstable_by(n_rows / 2, f32::total_cmp).1;
        if med < min_peak_energy {
            continue;
        }
        let row_thr = (med * 0.45).max(min_peak_energy * 0.60);
        let passed = col_slice.iter().filter(|&&v| v >= row_thr).count();
        let coverage = passed as f32 / n_rows as f32;
        if coverage < min_coverage {
            continue;
        }

        // Along-line vertical coherence: consecutive sampled rows on the divider have smooth color
        // (even over horizontal SharpSplitBW translucent themes, only 1 of ~48 adjacent pairs jumps).
        let x_abs = x0 + c as u32;
        let mut coh_ok = 0usize;
        for ri in 0..(n_rows - 1) {
            let p0 = frame.get_pixel(x_abs, ys[ri]);
            let p1 = frame.get_pixel(x_abs, ys[ri + 1]);
            let diff = p0[0]
                .abs_diff(p1[0])
                .max(p0[1].abs_diff(p1[1]))
                .max(p0[2].abs_diff(p1[2]));
            if diff <= 36 {
                coh_ok += 1;
            }
        }
        let coherence = coh_ok as f32 / (n_rows - 1).max(1) as f32;
        if coherence < 0.68 {
            continue;
        }

        let score = med * coverage * (0.5 + 0.5 * coherence);
        if best.is_none_or(|(bs, _, _, _, _)| score > bs) {
            best = Some((score, c, med, coverage, coherence));
        }
    }

    let (_, c_idx, peak_energy, coverage, coherence) = best?;
    Some(StructuralLineVertical1D {
        x: x0 + c_idx as u32,
        peak_energy,
        coverage,
        coherence,
    })
}

/// Trace the horizontal extent `[x_left, x_right]` of a structural line previously locked at row `div_y`
/// by walking outward from `mid_x` using the same polarity-invariant vertical morphological energy.
pub fn trace_structural_line_x_span(
    frame: &RgbaImage,
    div_y: u32,
    mid_x: i32,
    half_kernel: usize,
    min_energy: f32,
    max_half_width: i32,
) -> (i32, i32) {
    let (fw, fh) = frame.dimensions();
    if fw == 0 || fh == 0 || div_y >= fh {
        return (mid_x, mid_x);
    }
    let half_k = half_kernel.clamp(2, 6);
    let mut single = [0.0f32; 1];

    let mut is_on_line = |xi: i32| -> bool {
        if xi < 0 || xi >= fw as i32 {
            return false;
        }
        column_morph_line_response(frame, xi as u32, div_y, div_y, half_k, &mut single);
        single[0] >= min_energy
    };

    let mut x_left = mid_x;
    let mut miss = 0u8;
    let mut cur = mid_x;
    let min_x = (mid_x - max_half_width).max(0);
    while cur > min_x {
        cur -= 1;
        if is_on_line(cur) {
            x_left = cur;
            miss = 0;
        } else {
            miss += 1;
            if miss >= 3 {
                break;
            }
        }
    }

    let mut x_right = mid_x;
    miss = 0;
    cur = mid_x;
    let max_x = (mid_x + max_half_width).min(fw as i32 - 1);
    while cur < max_x {
        cur += 1;
        if is_on_line(cur) {
            x_right = cur;
            miss = 0;
        } else {
            miss += 1;
            if miss >= 3 {
                break;
            }
        }
    }

    (x_left, x_right)
}

// ═══════════════════════════════════════════════════════════════════════════
// L1-D: 2D Local-Median Color Deviation Empty-Panel Filter (B1)
// ═══════════════════════════════════════════════════════════════════════════

/// Result of [`detect_empty_panel_median_diff`] (`B1`).
#[derive(Debug, Clone)]
pub struct EmptyPanelMedianDiff {
    /// Width of the scale-normalized downsampled grid.
    pub ds_w: usize,
    /// Height of the scale-normalized downsampled grid.
    pub ds_h: usize,
    /// Pixel stride per downsampled cell (`2..=5`, scaled with panel height).
    pub ds_step: usize,
    /// Frame origin `(x0, y0)` corresponding to downsampled `(0, 0)`.
    pub origin_x: u32,
    pub origin_y: u32,
    /// Per-pixel `‖RGB - med(RGB)‖_∞` on the downsampled grid (`ds_w * ds_h`).
    pub diff_map: Vec<f32>,
    /// Fraction of interior pixels with `diff >= diff_threshold` (after vertical-line filtering).
    pub active_ratio: f32,
}

/// 2× downsampled 2D local-median color deviation filter (`B1`: `‖RGB - med15‖_∞ >= thr`).
///
/// Immune to bright beige (`T1`), deep cobalt (`T2`), silver-white (`T4`), bright pink (`T7`),
/// and translucent sharp B/W or textured 3D backdrops.
pub fn detect_empty_panel_median_diff(
    frame: &RgbaImage,
    rect: PixelRect,
    diff_threshold: f32,
) -> Option<EmptyPanelMedianDiff> {
    let (fw, fh) = frame.dimensions();
    let x0 = rect.x.round().max(0.0) as u32;
    let y0 = rect.y.round().max(0.0) as u32;
    let x1 = (rect.x + rect.width).round().min(fw as f32) as u32;
    let y1 = (rect.y + rect.height).round().min(fh as f32) as u32;
    if x1 <= x0 + 16 || y1 <= y0 + 12 {
        return None;
    }

    // Scale-invariant downsampling: target ~60 rows so 100% / 150% / 200% UI scales all get
    // the exact same relative median neighborhood (~40×40 logical px > buff icon 24×32 logical px)
    // and 200% runs 4× faster!
    let rect_h = (y1 - y0) as usize;
    let ds_step = ((rect_h as f32 / 60.0).round() as usize).clamp(2, 5);
    let ds_w = ((x1 - x0) as usize).div_ceil(ds_step);
    let ds_h = rect_h.div_ceil(ds_step);
    if ds_w < 8 || ds_h < 6 {
        return None;
    }

    let raw = frame.as_raw();
    let fw_usize = fw as usize;
    let mut ds_rgb = vec![[0u8; 3]; ds_w * ds_h];
    for r in 0..ds_h {
        let py = (y0 as usize + r * ds_step).min(fh as usize - 1);
        let row_off = py * fw_usize * 4;
        let dst_row = r * ds_w;
        for c in 0..ds_w {
            let px = (x0 as usize + c * ds_step).min(fw_usize - 1);
            let off = row_off + px * 4;
            ds_rgb[dst_row + c] = [raw[off], raw[off + 1], raw[off + 2]];
        }
    }

    // Scale-normalized neighborhood in downsampled space (radius 9..=12, fixed full span clamped
    // to panel bounds so corner buff icons at (row=0, col=0) never exceed 50% of the median window).
    // Computed on a stride-2 coarse grid with stride-3 inner sampling (<= 81 pts, < 150 μs).
    let rad = ((ds_h as isize) / 5).clamp(9, 12);
    let win_span = rad * 2;
    let sample_step = 3isize;
    let m_step = 2usize;
    let mw = ds_w.div_ceil(m_step);
    let mh = ds_h.div_ceil(m_step);
    let mut med_grid = vec![[0u8; 3]; mw * mh];

    let mut rs = [0u8; 81];
    let mut gs = [0u8; 81];
    let mut bs = [0u8; 81];

    let max_r0 = (ds_h as isize - 1 - win_span).max(0);
    let max_c0 = (ds_w as isize - 1 - win_span).max(0);

    for gy in 0..mh {
        let cy = (gy * m_step).min(ds_h - 1) as isize;
        let r0 = (cy - rad).clamp(0, max_r0);
        let r1 = (r0 + win_span).min(ds_h as isize - 1);
        for gx in 0..mw {
            let cx = (gx * m_step).min(ds_w - 1) as isize;
            let c0 = (cx - rad).clamp(0, max_c0);
            let c1 = (c0 + win_span).min(ds_w as isize - 1);
            let mut n = 0usize;
            let mut sy = r0;
            while sy <= r1 {
                let row = (sy as usize) * ds_w;
                let mut sx = c0;
                while sx <= c1 && n < 81 {
                    let p = ds_rgb[row + sx as usize];
                    rs[n] = p[0];
                    gs[n] = p[1];
                    bs[n] = p[2];
                    n += 1;
                    sx += sample_step;
                }
                sy += sample_step;
            }
            if n == 0 {
                continue;
            }
            let mid = n / 2;
            med_grid[gy * mw + gx] = [
                *rs[..n].select_nth_unstable(mid).1,
                *gs[..n].select_nth_unstable(mid).1,
                *bs[..n].select_nth_unstable(mid).1,
            ];
        }
    }

    let mut diff_map = vec![0.0f32; ds_w * ds_h];
    let mut col_hits = vec![0usize; ds_w];
    for r in 0..ds_h {
        let gy = (r / m_step).min(mh - 1);
        let row = r * ds_w;
        let mrow = gy * mw;
        for c in 0..ds_w {
            let gx = (c / m_step).min(mw - 1);
            let p = ds_rgb[row + c];
            let m = med_grid[mrow + gx];
            let d = p[0]
                .abs_diff(m[0])
                .max(p[1].abs_diff(m[1]))
                .max(p[2].abs_diff(m[2])) as f32;
            diff_map[row + c] = d;
            if d >= diff_threshold {
                col_hits[c] += 1;
            }
        }
    }

    // Filter out full-height vertical overlay lines (>= 80% rows active in a column)
    let col_line_thr = (ds_h * 80) / 100;
    let margin_x = (ds_w / 40).min(2);
    let margin_y = (ds_h / 20).min(2);
    let mut total = 0usize;
    let mut active = 0usize;
    for r in margin_y..(ds_h.saturating_sub(margin_y)) {
        let row = r * ds_w;
        for c in margin_x..(ds_w.saturating_sub(margin_x)) {
            total += 1;
            if diff_map[row + c] >= diff_threshold && (ds_h < 16 || col_hits[c] < col_line_thr) {
                active += 1;
            }
        }
    }

    let active_ratio = if total > 0 {
        active as f32 / total as f32
    } else {
        0.0
    };

    Some(EmptyPanelMedianDiff {
        ds_w,
        ds_h,
        ds_step,
        origin_x: x0,
        origin_y: y0,
        diff_map,
        active_ratio,
    })
}

// ═══════════════════════════════════════════════════════════════════════════
// L1-E: Alpha-Masked Official Icon RGB + Gradient Joint ZNCC (M6)
// ═══════════════════════════════════════════════════════════════════════════

/// Precomputed alpha-masked RGB + gradient magnitude template for an official SqPack icon (`M6`).
#[derive(Debug, Clone)]
pub struct MaskedIconTemplate {
    pub width: usize,
    pub height: usize,
    /// Indices `(x, y)` of opaque icon pixels (`alpha >= 128`).
    pub mask_coords: Vec<(usize, usize)>,
    /// Zero-mean unit-norm flattened RGB values over `mask_coords` (len = `mask_coords.len() * 3`).
    pub norm_rgb: Vec<f32>,
    /// Zero-mean unit-norm Sobel gradient magnitude over `mask_coords` (len = `mask_coords.len()`).
    pub norm_grad: Vec<f32>,
}

impl MaskedIconTemplate {
    /// Build a masked icon template from an RGBA8 SqPack icon image resized to `(tw, th)`.
    /// Optional `exclude_pixel(x, y)` skips pixels (e.g. stack badge corner if desired).
    pub fn from_rgba(
        icon: &RgbaImage,
        tw: usize,
        th: usize,
        mut exclude_pixel: impl FnMut(usize, usize) -> bool,
    ) -> Option<Self> {
        let (sw_u, sh_u) = icon.dimensions();
        let sw = sw_u as usize;
        let sh = sh_u as usize;
        if sw < 4 || sh < 4 || tw < 6 || th < 6 {
            return None;
        }
        let raw = icon.as_raw();
        let n = tw * th;
        let mut rgba = vec![[0.0f32; 4]; n];
        let sx_scale = sw as f32 / tw as f32;
        let sy_scale = sh as f32 / th as f32;
        let max_sx = (sw - 1) as f32;
        let max_sy = (sh - 1) as f32;

        for dy in 0..th {
            let fy = ((dy as f32 + 0.5) * sy_scale - 0.5).clamp(0.0, max_sy);
            let y0 = fy.floor() as usize;
            let y1 = (y0 + 1).min(sh - 1);
            let wy = fy - y0 as f32;
            let iwy = 1.0 - wy;
            for dx in 0..tw {
                let fx = ((dx as f32 + 0.5) * sx_scale - 0.5).clamp(0.0, max_sx);
                let x0 = fx.floor() as usize;
                let x1 = (x0 + 1).min(sw - 1);
                let wx = fx - x0 as f32;
                let iwx = 1.0 - wx;
                let i00 = (y0 * sw + x0) * 4;
                let i01 = (y0 * sw + x1) * 4;
                let i10 = (y1 * sw + x0) * 4;
                let i11 = (y1 * sw + x1) * 4;
                let w00 = iwx * iwy;
                let w01 = wx * iwy;
                let w10 = iwx * wy;
                let w11 = wx * wy;
                let a = f32::from(raw[i00 + 3]) * w00
                    + f32::from(raw[i01 + 3]) * w01
                    + f32::from(raw[i10 + 3]) * w10
                    + f32::from(raw[i11 + 3]) * w11;
                if a > 1e-3 {
                    let inv_a = 1.0 / a;
                    let ch = |c: usize| {
                        (f32::from(raw[i00 + c]) * f32::from(raw[i00 + 3]) * w00
                            + f32::from(raw[i01 + c]) * f32::from(raw[i01 + 3]) * w01
                            + f32::from(raw[i10 + c]) * f32::from(raw[i10 + 3]) * w10
                            + f32::from(raw[i11 + c]) * f32::from(raw[i11 + 3]) * w11)
                            * inv_a
                    };
                    rgba[dy * tw + dx] = [ch(0), ch(1), ch(2), a];
                }
            }
        }

        // Compute luma + Sobel gradient magnitude on resized icon
        let mut luma = vec![0.0f32; n];
        for i in 0..n {
            luma[i] = 0.299 * rgba[i][0] + 0.587 * rgba[i][1] + 0.114 * rgba[i][2];
        }
        let grad = compute_luma_sobel_mag(&luma, tw, th);

        // Select strictly interior opaque pixels (3x3 neighborhood all alpha >= 128) so neither
        // bilinear edge blending nor 3x3 Sobel gradients touch transparent background pixels.
        // Fall back to direct `alpha >= 128` if the icon is very thin (< 16 interior pixels).
        let is_interior_opaque = |x: usize, y: usize| -> bool {
            for ny in (y - 1)..=(y + 1) {
                for nx in (x - 1)..=(x + 1) {
                    if rgba[ny * tw + nx][3] < 128.0 {
                        return false;
                    }
                }
            }
            true
        };
        let mut mask_coords = Vec::with_capacity(n);
        let mut rgb_vals = Vec::with_capacity(n * 3);
        let mut grad_vals = Vec::with_capacity(n);
        for y in 1..(th - 1) {
            for x in 1..(tw - 1) {
                let idx = y * tw + x;
                if is_interior_opaque(x, y) && !exclude_pixel(x, y) {
                    mask_coords.push((x, y));
                    rgb_vals.push(rgba[idx][0]);
                    rgb_vals.push(rgba[idx][1]);
                    rgb_vals.push(rgba[idx][2]);
                    grad_vals.push(grad[idx]);
                }
            }
        }
        if mask_coords.len() < 16 {
            mask_coords.clear();
            rgb_vals.clear();
            grad_vals.clear();
            for y in 1..(th - 1) {
                for x in 1..(tw - 1) {
                    let idx = y * tw + x;
                    if rgba[idx][3] >= 128.0 && !exclude_pixel(x, y) {
                        mask_coords.push((x, y));
                        rgb_vals.push(rgba[idx][0]);
                        rgb_vals.push(rgba[idx][1]);
                        rgb_vals.push(rgba[idx][2]);
                        grad_vals.push(grad[idx]);
                    }
                }
            }
        }
        if mask_coords.len() < 16 {
            return None;
        }
        let norm_rgb = crate::text_match::normalize_zero_mean_unit(&rgb_vals)?;
        let norm_grad = crate::text_match::normalize_zero_mean_unit(&grad_vals)?;

        Some(Self {
            width: tw,
            height: th,
            mask_coords,
            norm_rgb,
            norm_grad,
        })
    }
}

fn compute_luma_sobel_mag(luma: &[f32], w: usize, h: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; w * h];
    if w < 3 || h < 3 {
        return out;
    }
    for y in 1..(h - 1) {
        for x in 1..(w - 1) {
            let g = |xx: usize, yy: usize| luma[yy * w + xx];
            let gx = -g(x - 1, y - 1) + g(x + 1, y - 1) - 2.0 * g(x - 1, y) + 2.0 * g(x + 1, y)
                - g(x - 1, y + 1)
                + g(x + 1, y + 1);
            let gy = -g(x - 1, y - 1) - 2.0 * g(x, y - 1) - g(x + 1, y - 1)
                + g(x - 1, y + 1)
                + 2.0 * g(x, y + 1)
                + g(x + 1, y + 1);
            out[y * w + x] = (gx * gx + gy * gy).sqrt();
        }
    }
    out
}

/// Pre-resized observed icon buffers (RGB + Sobel gradient magnitude) so matching against
/// all 15+ buff icon templates resizes the ROI only ONCE per slot.
#[derive(Debug, Clone)]
pub struct PreparedIconRoi {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<[f32; 3]>,
    pub grad: Vec<f32>,
}

impl PreparedIconRoi {
    pub fn from_rgba(obs: &RgbaImage, tw: usize, th: usize) -> Option<Self> {
        let (sw_u, sh_u) = obs.dimensions();
        let sw = sw_u as usize;
        let sh = sh_u as usize;
        if sw < 4 || sh < 4 || tw < 6 || th < 6 {
            return None;
        }
        let raw = obs.as_raw();
        let n = tw * th;
        let mut rgb = vec![[0.0f32; 3]; n];
        let mut luma = vec![0.0f32; n];
        let sx_scale = sw as f32 / tw as f32;
        let sy_scale = sh as f32 / th as f32;
        let max_sx = (sw - 1) as f32;
        let max_sy = (sh - 1) as f32;

        for dy in 0..th {
            let fy = ((dy as f32 + 0.5) * sy_scale - 0.5).clamp(0.0, max_sy);
            let y0 = fy.floor() as usize;
            let y1 = (y0 + 1).min(sh - 1);
            let wy = fy - y0 as f32;
            let iwy = 1.0 - wy;
            for dx in 0..tw {
                let fx = ((dx as f32 + 0.5) * sx_scale - 0.5).clamp(0.0, max_sx);
                let x0 = fx.floor() as usize;
                let x1 = (x0 + 1).min(sw - 1);
                let wx = fx - x0 as f32;
                let iwx = 1.0 - wx;
                let i00 = (y0 * sw + x0) * 4;
                let i01 = (y0 * sw + x1) * 4;
                let i10 = (y1 * sw + x0) * 4;
                let i11 = (y1 * sw + x1) * 4;
                let interp = |c: usize| -> f32 {
                    let top = f32::from(raw[i00 + c]) * iwx + f32::from(raw[i01 + c]) * wx;
                    let bot = f32::from(raw[i10 + c]) * iwx + f32::from(raw[i11 + c]) * wx;
                    top * iwy + bot * wy
                };
                let r = interp(0);
                let g = interp(1);
                let b = interp(2);
                let idx = dy * tw + dx;
                rgb[idx] = [r, g, b];
                luma[idx] = 0.299 * r + 0.587 * g + 0.114 * b;
            }
        }
        let grad = compute_luma_sobel_mag(&luma, tw, th);
        Some(Self {
            width: tw,
            height: th,
            rgb,
            grad,
        })
    }

    /// Score this prepared icon ROI against `tmpl` (`0.65 * zncc_rgb + 0.35 * zncc_grad`, `±1px` shift).
    pub fn score_template(&self, tmpl: &MaskedIconTemplate) -> f32 {
        if self.width != tmpl.width || self.height != tmpl.height || tmpl.mask_coords.is_empty() {
            return -1.0;
        }
        let w = self.width as i32;
        let h = self.height as i32;
        let m_len = tmpl.mask_coords.len();
        let mut best = -1.0f32;

        for sy in -1i32..=1 {
            for sx in -1i32..=1 {
                let mut sum_rgb = 0.0f32;
                let mut sum_g = 0.0f32;
                let mut dot_rgb = 0.0f32;
                let mut dot_g = 0.0f32;
                let mut sq_rgb = 0.0f32;
                let mut sq_g = 0.0f32;
                let mut cnt = 0usize;

                for (mi, &(tx, ty)) in tmpl.mask_coords.iter().enumerate() {
                    let ox = (tx as i32 + sx).clamp(0, w - 1) as usize;
                    let oy = (ty as i32 + sy).clamp(0, h - 1) as usize;
                    let oi = oy * self.width + ox;
                    let p = self.rgb[oi];
                    let g = self.grad[oi];
                    sum_rgb += p[0] + p[1] + p[2];
                    sum_g += g;
                    sq_rgb += p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
                    sq_g += g * g;
                    let ti = mi * 3;
                    dot_rgb += p[0] * tmpl.norm_rgb[ti]
                        + p[1] * tmpl.norm_rgb[ti + 1]
                        + p[2] * tmpl.norm_rgb[ti + 2];
                    dot_g += g * tmpl.norm_grad[mi];
                    cnt += 1;
                }
                if cnt != m_len {
                    continue;
                }
                let n3 = (m_len * 3) as f32;
                let nf = m_len as f32;
                // Since tmpl.norm_* is zero-mean unit-norm: sum((o - mean_o) * t) == sum(o * t)
                let var_rgb = (sq_rgb - (sum_rgb * sum_rgb) / n3).max(0.0);
                let var_g = (sq_g - (sum_g * sum_g) / nf).max(0.0);
                let z_rgb = if var_rgb > 1e-4 {
                    (dot_rgb / var_rgb.sqrt()).clamp(-1.0, 1.0)
                } else {
                    0.0
                };
                let z_g = if var_g > 1e-4 {
                    (dot_g / var_g.sqrt()).clamp(-1.0, 1.0)
                } else {
                    0.0
                };
                let sc = 0.65 * z_rgb + 0.35 * z_g;
                if sc > best {
                    best = sc;
                }
            }
        }
        best
    }
}

/// Convenience one-shot Alpha-masked RGB + Gradient ZNCC (`M6`) for a single icon ROI.
pub fn masked_icon_rgb_grad_zncc(obs_rgba: &RgbaImage, tmpl: &MaskedIconTemplate) -> f32 {
    PreparedIconRoi::from_rgba(obs_rgba, tmpl.width, tmpl.height)
        .map_or(-1.0, |p| p.score_template(tmpl))
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgba;

    #[test]
    fn panel_text_foreground_extracts_dark_light_classic_and_red_on_green() {
        // Test across Dark, Light (T4 black+white outline!), Classic Blue, and T5 Red-on-Green
        type ThemeCase = (
            &'static str,
            [u8; 3],
            [u8; 3],
            Option<[u8; 3]>,
            TextPolarity,
        );
        let cases: &[ThemeCase] = &[
            (
                "T0_Dark",
                [49, 48, 49],
                [255, 255, 255],
                None,
                TextPolarity::LightOnDark,
            ),
            (
                "T4_ClearWhite_WhiteHalo",
                [182, 182, 189],
                [0, 0, 0],
                Some([255, 255, 255]),
                TextPolarity::DarkOnLight,
            ),
            (
                "T2_Classic",
                [32, 0, 156],
                [255, 255, 255],
                None,
                TextPolarity::LightOnDark,
            ),
            (
                "T5_RedOnGreen",
                [32, 72, 24],
                [133, 0, 0],
                None,
                TextPolarity::LightOnDark,
            ),
            (
                "T7_ClearPink_Blind",
                [255, 178, 230],
                [76, 40, 76],
                None,
                TextPolarity::AutoBlind,
            ),
        ];

        for &(name, bg, fg, halo, pol) in cases {
            let mut img = RgbaImage::from_pixel(48, 24, Rgba([bg[0], bg[1], bg[2], 255]));
            // Optional anti-polarity halo around vertical stroke
            if let Some(h) = halo {
                for y in 4..20 {
                    for x in [18u32, 23u32] {
                        img.put_pixel(x, y, Rgba([h[0], h[1], h[2], 255]));
                    }
                }
            }
            for y in 5..19 {
                for x in 19..23 {
                    img.put_pixel(x, y, Rgba([fg[0], fg[1], fg[2], 255]));
                }
            }
            for mode in [PanelBgMode::BlockColMedian1D, PanelBgMode::LocalMedian2D] {
                let res = extract_panel_text_foreground(&img, mode, pol)
                    .unwrap_or_else(|| panic!("{name}/{mode:?} failed"));
                let stroke = res.data[12 * res.width + 20];
                let bg_px = res.data[12 * res.width + 4];
                assert!(
                    stroke >= 90.0 && bg_px <= 12.0,
                    "{name}/{mode:?}: stroke={stroke} bg={bg_px}"
                );
                if halo.is_some() && pol == TextPolarity::DarkOnLight {
                    // P6 must clip the opposite-polarity white halo to 0!
                    let halo_px = res.data[12 * res.width + 18];
                    assert!(
                        halo_px <= 1.0,
                        "{name}/{mode:?}: P6 should clip white halo, got {halo_px}"
                    );
                }
            }
        }
    }

    #[test]
    fn structural_line_1d_detects_bright_dark_colored_and_rejects_flat() {
        let themes: &[([u8; 3], [u8; 3])] = &[
            ([49, 48, 49], [86, 86, 86]),       // T0 bright ridge
            ([246, 218, 182], [170, 140, 110]), // T1 dark line
            ([32, 0, 156], [255, 255, 255]),    // T2 pure white line
            ([32, 72, 24], [80, 196, 68]),      // T5 saturated green line
            ([255, 178, 230], [180, 60, 150]),  // T7 saturated pink line
        ];
        for &(bg, line) in themes {
            let mut img = RgbaImage::from_pixel(120, 40, Rgba([bg[0], bg[1], bg[2], 255]));
            for x in 10..110 {
                img.put_pixel(x, 20, Rgba([line[0], line[1], line[2], 255]));
                img.put_pixel(x, 21, Rgba([line[0], line[1], line[2], 255]));
            }
            let det = detect_structural_line_1d(&img, 12, 108, 10, 30, 3, 18.0, 0.65)
                .expect("should detect structural line");
            assert!(
                det.y == 20 || det.y == 21,
                "expected y=20..21, got {}",
                det.y
            );
        }

        // Flat uniform panel -> None
        let flat = RgbaImage::from_pixel(120, 40, Rgba([246, 218, 182, 255]));
        assert!(detect_structural_line_1d(&flat, 12, 108, 10, 30, 3, 18.0, 0.65).is_none());
    }

    #[test]
    fn structural_line_vertical_1d_detects_all_themes_and_sharp_split_bw_and_rejects_flat() {
        // 1. All 8-theme representative divider styles (single & embossed bevel)
        type DividerThemeCase = (&'static str, [u8; 3], [u8; 3], Option<[u8; 3]>);
        let themes: &[DividerThemeCase] = &[
            (
                "T0_Dark_Embossed",
                [49, 48, 49],
                [22, 22, 22],
                Some([92, 92, 92]),
            ),
            ("T1_Light_ThinDark", [246, 218, 182], [170, 140, 110], None),
            ("T2_Classic_White", [32, 0, 156], [255, 255, 255], None),
            ("T3_ClearBlue_Cyan", [36, 72, 130], [135, 198, 250], None),
            ("T4_ClearWhite_Gray", [220, 222, 226], [130, 132, 138], None),
            ("T5_ClearGreen_Green", [32, 72, 24], [80, 196, 68], None),
            (
                "T6_ClearBlack_Bevel",
                [28, 30, 34],
                [10, 10, 12],
                Some([82, 86, 94]),
            ),
            (
                "T7_ClearPink_Magenta",
                [255, 178, 230],
                [180, 60, 150],
                None,
            ),
        ];
        for &(name, bg, line1, line2) in themes {
            let mut img = RgbaImage::from_pixel(40, 120, Rgba([bg[0], bg[1], bg[2], 255]));
            for y in 10..110 {
                img.put_pixel(20, y, Rgba([line1[0], line1[1], line1[2], 255]));
                if let Some(l2) = line2 {
                    img.put_pixel(21, y, Rgba([l2[0], l2[1], l2[2], 255]));
                } else {
                    img.put_pixel(21, y, Rgba([line1[0], line1[1], line1[2], 255]));
                }
            }
            let det = detect_structural_line_vertical_1d(&img, 10, 30, 12, 108, 3, 14.0, 0.65)
                .unwrap_or_else(|| panic!("{name}: should detect vertical structural line"));
            assert!(
                det.x == 20 || det.x == 21,
                "{name}: expected x=20..=21, got {}",
                det.x
            );
            assert!(det.coherence >= 0.90, "{name}: coherence={}", det.coherence);
        }

        // 2. Translucent SharpSplitBW: top half over pure black, bottom half over pure white,
        //    plus a vertical structural line at x=20..=21 -> must lock onto x=20..=21.
        let mut split_with_line = RgbaImage::new(40, 120);
        for y in 0..120 {
            let bg = if y < 60 {
                [150u8, 152, 156] // translucent ClearWhite over black
            } else {
                [238u8, 240, 244] // translucent ClearWhite over white
            };
            let line = if y < 60 {
                [92u8, 94, 98]
            } else {
                [176u8, 178, 182]
            };
            for x in 0..40 {
                let col = if x == 20 || x == 21 { line } else { bg };
                split_with_line.put_pixel(x, y, Rgba([col[0], col[1], col[2], 255]));
            }
        }
        let det_split =
            detect_structural_line_vertical_1d(&split_with_line, 10, 30, 12, 108, 3, 14.0, 0.65)
                .expect("SharpSplitBW vertical line must be detected");
        assert!(
            det_split.x == 20 || det_split.x == 21,
            "SharpSplitBW expected x=20..=21, got {}",
            det_split.x
        );

        // 3. Sharp vertical background step (left dark, right bright, NO thin structural line)
        //    must be rejected by morphological Top-Hat + Black-Hat (step edge has 0 open/close residue)!
        let mut step_only = RgbaImage::new(40, 120);
        for y in 0..120 {
            for x in 0..40 {
                let col = if x < 20 {
                    [20u8, 20, 20]
                } else {
                    [235u8, 235, 235]
                };
                step_only.put_pixel(x, y, Rgba([col[0], col[1], col[2], 255]));
            }
        }
        assert!(
            detect_structural_line_vertical_1d(&step_only, 10, 30, 12, 108, 3, 14.0, 0.65)
                .is_none(),
            "pure background step edge must NOT trigger vertical D4 line"
        );

        // 4. Flat uniform panel -> None
        let flat = RgbaImage::from_pixel(40, 120, Rgba([246, 218, 182, 255]));
        assert!(
            detect_structural_line_vertical_1d(&flat, 10, 30, 12, 108, 3, 14.0, 0.65).is_none()
        );
    }

    #[test]
    fn empty_panel_median_diff_has_zero_fpr_on_colored_and_split_panels_and_detects_buff_icon() {
        // Bright pink empty panel with a translucent vertical SplitBW jump across the middle
        let mut empty = RgbaImage::new(200, 80);
        for y in 0..80 {
            for x in 0..200 {
                let p = if x < 100 {
                    Rgba([224, 156, 202, 255])
                } else {
                    Rgba([252, 186, 232, 255])
                };
                empty.put_pixel(x, y, p);
            }
        }
        let rect = PixelRect::new(0.0, 0.0, 200.0, 80.0);
        let res_empty = detect_empty_panel_median_diff(&empty, rect, 34.0).expect("empty scan");
        assert!(
            res_empty.active_ratio < 0.005,
            "empty pink+split panel active_ratio={} too high",
            res_empty.active_ratio
        );

        // Add a single 24x32 buff icon -> clearly active
        let mut active = empty;
        for y in 12..44 {
            for x in 14..38 {
                let col = if (x + y) % 3 == 0 {
                    Rgba([40, 210, 80, 255])
                } else {
                    Rgba([20, 30, 40, 255])
                };
                active.put_pixel(x, y, col);
            }
        }
        let res_active = detect_empty_panel_median_diff(&active, rect, 34.0).expect("active scan");
        assert!(
            res_active.active_ratio >= 0.015,
            "active panel active_ratio={} too low",
            res_active.active_ratio
        );
    }

    #[test]
    fn unsigned_gradient_orientation_is_invariant_to_polarity_inversion() {
        let mut tmpl_gray = vec![0.0f32; 16 * 16];
        let mut dark_on_light = RgbaImage::from_pixel(32, 32, Rgba([240, 230, 220, 255]));
        let mut light_on_dark = RgbaImage::from_pixel(32, 32, Rgba([30, 32, 36, 255]));
        for y in 3..13 {
            for x in 6..10 {
                tmpl_gray[y * 16 + x] = 1.0;
            }
        }
        for y in 6..26 {
            for x in 12..20 {
                dark_on_light.put_pixel(x, y, Rgba([20, 15, 10, 255]));
                light_on_dark.put_pixel(x, y, Rgba([245, 245, 250, 255]));
            }
        }
        let tmpl = UnsignedGradTemplate::from_gray(&tmpl_gray, 16, 16).expect("grad tmpl");
        let s_light = unsigned_gradient_orientation_score(&dark_on_light, &tmpl);
        let s_dark = unsigned_gradient_orientation_score(&light_on_dark, &tmpl);
        assert!(s_light >= 0.85, "dark_on_light score={s_light}");
        assert!(s_dark >= 0.85, "light_on_dark score={s_dark}");
        assert!((s_light - s_dark).abs() < 0.05);
    }

    #[test]
    fn masked_icon_rgb_grad_zncc_ignores_transparent_background_color() {
        // 16x16 icon with circular opaque badge (red top, green bottom)
        let mut icon = RgbaImage::from_pixel(16, 16, Rgba([0, 0, 0, 0]));
        for y in 2..14 {
            for x in 2..14 {
                let col = if y < 8 {
                    Rgba([220, 50, 40, 255])
                } else {
                    Rgba([40, 200, 70, 255])
                };
                icon.put_pixel(x, y, col);
            }
        }
        let tmpl = MaskedIconTemplate::from_rgba(&icon, 16, 16, |_, _| false).expect("icon tmpl");

        // Composite onto both Dark gray and Bright Pink backgrounds
        for bg in [[26u8, 26, 26], [244, 130, 212]] {
            let mut obs = RgbaImage::from_pixel(16, 16, Rgba([bg[0], bg[1], bg[2], 255]));
            for y in 2..14 {
                for x in 2..14 {
                    obs.put_pixel(x, y, *icon.get_pixel(x, y));
                }
            }
            let sc = masked_icon_rgb_grad_zncc(&obs, &tmpl);
            assert!(sc >= 0.95, "bg={bg:?} masked icon score={sc}");
        }
    }
}
