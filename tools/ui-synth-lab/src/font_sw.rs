//! Native FFXIV CN High-Res 41-slot Font Table (`T4 @0x1428ae5d0`) and exact DX11
//! `FontEdgePS.shcd` 12-tap dual-ring bilinear outline engine.
//!
//! Built directly on `ffprofile::LazyFontAtlas` (`icexiv_data::fdt::Fdt` + lazy `font*.tex` /
//! `font_chn_*.tex` decoding).
//!
//! Verified via REA:
//! - Pass 1 (`FontEdgePS.shcd`): 12-tap dual-ring bilinear kernel
//!   `{(±0.5,0),(0,±0.5),(±1.4,±0.5),(±0.5,±1.4)}` with per-glyph UV clamp,
//!   `edgeAlpha = min(sum * 0.2, 1.0) * EdgeColor.a`.
//! - Pass 2 (`FontPS.shcd`): core glyph composited OVER Pass 1 in straight alpha.
//! - Vertex snapping (`FontVS.shcd`): `round_ni` = `floor()`.

use std::collections::HashMap;
use std::sync::{Arc, RwLock};

use ffprofile::{LazyFontAtlas, SqPackError, SqPackReader};

use crate::shader_sw::{BlendMode, CanvasF32, ShadedSurface};

/// Exact 12-tap dual-ring kernel extracted from `FontEdgePS.shcd` (`ps_5_0`, 1051 dwords):
/// - Inner ring (4 taps, radius 0.5 texel)
/// - Outer octagon ring (8 taps, radius ~1.487 texel)
pub const FONT_EDGE_12_TAPS: [(f32, f32); 12] = [
    (-0.5, 0.0),
    (0.5, 0.0),
    (0.0, -0.5),
    (0.0, 0.5),
    (-1.4, -0.5),
    (-0.5, -1.4),
    (0.5, -1.4),
    (1.4, -0.5),
    (1.4, 0.5),
    (0.5, 1.4),
    (-0.5, 1.4),
    (-1.4, 0.5),
];

/// Exact DX11 bilinear sample with per-glyph UV bounds check (`FontEdgePS.shcd`):
/// samples outside `[0, w-1] x [0, h-1]` return `0.0` (eliminates cross-glyph atlas bleed).
#[inline]
pub fn bilinear_sample_clamped_zero(alpha: &[f32], w: usize, h: usize, x: f32, y: f32) -> f32 {
    if w == 0 || h == 0 {
        return 0.0;
    }
    let max_x = (w - 1) as f32;
    let max_y = (h - 1) as f32;
    if x < 0.0 || x > max_x || y < 0.0 || y > max_y {
        return 0.0;
    }
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;
    let v00 = alpha[y0 * w + x0];
    let v01 = alpha[y0 * w + x1];
    let v10 = alpha[y1 * w + x0];
    let v11 = alpha[y1 * w + x1];
    (v00 * (1.0 - fx) + v01 * fx) * (1.0 - fy) + (v10 * (1.0 - fx) + v11 * fx) * fy
}

/// Exact 2-pass DX11 `FontEdgePS.shcd` + `FontPS.shcd` simulation for a single glyph quad.
///
/// - `has_edge` (`text_flags & 0x04`): full 12-tap dual-ring `FontEdgePS` outline.
/// - `!has_edge && has_shadow` (`text_flags & 0x80`): 1 logical px downward drop shadow (`Emboss`),
///   matching real DX11 `N44/N45/N53..N63/N72..N74/N82..N85` without washing out light themes (`T4`).
/// - Neither: pure core glyph alpha (`Comp 1007` buff names & remaining turns).
///
/// Returns `(shaded_straight_rgba, pad_px)` where `pad_px` is the left/top margin added for the
/// outline/shadow ring.
#[allow(clippy::too_many_arguments)]
pub fn render_glyph_with_fontedge_ps(
    glyph_alpha: &[f32],
    gw: usize,
    gh: usize,
    scale: f32,
    fg_rgba: [u8; 4],
    edge_rgba: [u8; 4],
    has_edge: bool,
    has_shadow: bool,
    ui_scale: f32,
) -> (ShadedSurface, i32) {
    let do_edge = has_edge && edge_rgba[3] > 0;
    let do_shadow = !do_edge && has_shadow && edge_rgba[3] > 0;
    let pad: i32 = if do_edge || do_shadow { 2 } else { 0 };
    let pad_f = pad as f32;
    let out_w = (((gw as f32 + 2.0 * pad_f) * scale).round() as usize).max(1);
    let out_h = (((gh as f32 + 2.0 * pad_f) * scale).round() as usize).max(1);
    let mut out = ShadedSurface::new_zero(out_w as u32, out_h as u32);

    let fg = [
        f32::from(fg_rgba[0]) / 255.0,
        f32::from(fg_rgba[1]) / 255.0,
        f32::from(fg_rgba[2]) / 255.0,
        f32::from(fg_rgba[3]) / 255.0,
    ];
    let ed = [
        f32::from(edge_rgba[0]) / 255.0,
        f32::from(edge_rgba[1]) / 255.0,
        f32::from(edge_rgba[2]) / 255.0,
        f32::from(edge_rgba[3]) / 255.0,
    ];
    let inv_scale = 1.0 / scale.max(1e-6);
    // Drop shadow offset: +1 logical pixel downward in glyph texel space
    let shadow_dy_texel = ui_scale * inv_scale;

    for py in 0..out_h {
        let sy = (py as f32 + 0.5) * inv_scale - pad_f - 0.5;
        let row_off = py * out_w;
        for px in 0..out_w {
            let sx = (px as f32 + 0.5) * inv_scale - pad_f - 0.5;
            let fa = bilinear_sample_clamped_zero(glyph_alpha, gw, gh, sx, sy) * fg[3];
            let di = (row_off + px) * 4;

            if !do_edge && !do_shadow {
                out.rgba[di] = fg[0];
                out.rgba[di + 1] = fg[1];
                out.rgba[di + 2] = fg[2];
                out.rgba[di + 3] = fa.clamp(0.0, 1.0);
                continue;
            }

            let ea = if do_edge {
                // Pass 1: exact FontEdgePS.shcd 12-tap ring sum * 0.2, clamped to 1.0
                let mut sum = 0.0f32;
                for &(du, dv) in &FONT_EDGE_12_TAPS {
                    sum += bilinear_sample_clamped_zero(glyph_alpha, gw, gh, sx + du, sy + dv);
                }
                (sum * 0.2).min(1.0) * ed[3]
            } else {
                // Subtle downward 1-logical-px drop shadow (text_flags & 0x80)
                bilinear_sample_clamped_zero(glyph_alpha, gw, gh, sx, sy - shadow_dy_texel)
                    * ed[3]
                    * 0.55
            };

            // Pass 2 (core fg) OVER Pass 1 (edge/shadow) in straight alpha
            let out_a = fa + ea * (1.0 - fa);
            if out_a > 1e-6 {
                let inv_a = 1.0 / out_a;
                let ea_rem = ea * (1.0 - fa);
                out.rgba[di] = (fg[0] * fa + ed[0] * ea_rem) * inv_a;
                out.rgba[di + 1] = (fg[1] * fa + ed[1] * ea_rem) * inv_a;
                out.rgba[di + 2] = (fg[2] * fa + ed[2] * ea_rem) * inv_a;
                out.rgba[di + 3] = out_a.clamp(0.0, 1.0);
            }
        }
    }

    let pad_px = (pad_f * scale).round() as i32;
    (out, pad_px)
}

/// Cached glyph bitmap (`f32` `[0..1]`) + metrics for fast repeated text rendering.
#[derive(Debug, Clone)]
struct CachedGlyph {
    width: usize,
    height: usize,
    advance_x: i32,
    y_offset: i8,
    alpha: Vec<f32>,
}

struct FontSlot {
    atlas: LazyFontAtlas,
    glyph_cache: RwLock<HashMap<char, Option<Arc<CachedGlyph>>>>,
}

impl FontSlot {
    fn open(reader: Arc<SqPackReader>, fdt_path: &str) -> Result<Self, SqPackError> {
        let atlas = LazyFontAtlas::open(reader, fdt_path)?;
        Ok(Self {
            atlas,
            glyph_cache: RwLock::new(HashMap::new()),
        })
    }

    fn size_pt(&self) -> f32 {
        self.atlas.size_pt()
    }

    fn line_height(&self) -> u32 {
        self.atlas.line_height()
    }

    fn has_char(&self, ch: char) -> bool {
        self.atlas.glyph(ch).is_some()
    }

    fn kerning(&self, left: char, right: char) -> i16 {
        self.atlas.kerning(left, right)
    }

    fn glyph(&self, ch: char) -> Option<Arc<CachedGlyph>> {
        if let Ok(g) = self.glyph_cache.read()
            && let Some(cached) = g.get(&ch)
        {
            return cached.clone();
        }
        let extracted = self.atlas.extract_glyph_bitmap(ch).map(|bm| {
            Arc::new(CachedGlyph {
                width: bm.width,
                height: bm.height,
                advance_x: bm.advance_x,
                y_offset: bm.y_offset,
                alpha: bm.alpha.into_iter().map(|v| f32::from(v) / 255.0).collect(),
            })
        });
        if let Ok(mut g) = self.glyph_cache.write() {
            g.insert(ch, extracted.clone());
        }
        extracted
    }
}

/// CN High-Res 41-slot Font Table (`T4 @0x1428ae5d0`) backed by [`ffprofile::LazyFontAtlas`].
pub struct NativeFontEngine {
    chn120: FontSlot,
    chn140: FontSlot,
    chn180: FontSlot,
    chn360: FontSlot,
    mied10: FontSlot,
    mied12: FontSlot,
    mied14: FontSlot,
    mied18: FontSlot,
    mied36: FontSlot,
    meid16: FontSlot,
    meid20: FontSlot,
    meid40: FontSlot,
    tg184: FontSlot,
    tg23: FontSlot,
    tg34: FontSlot,
    tg68: FontSlot,
    jup16: Option<FontSlot>,
    jup20: Option<FontSlot>,
    jup23: Option<FontSlot>,
    jup46: Option<FontSlot>,
}

/// Text layout & styling parameters matching `AtkTextNode`.
#[derive(Debug, Clone, Copy)]
pub struct TextDrawParams {
    pub x_log: f32,
    pub y_log: f32,
    pub w_log: f32,
    pub h_log: f32,
    pub font_type: u8,
    pub font_size: u8,
    pub alignment: u8,
    pub fg_rgba: [u8; 4],
    pub edge_rgba: [u8; 4],
    pub has_edge: bool,
    pub has_shadow: bool,
    pub ui_scale: f32,
    pub char_spacing: i8,
}

impl NativeFontEngine {
    /// Open all CN High-Res `T4` `.fdt` indices lazily (texture sheets are only decoded on demand).
    pub fn open(reader: &Arc<SqPackReader>) -> Result<Self, SqPackError> {
        Ok(Self {
            chn120: FontSlot::open(reader.clone(), "common/font/ChnAXIS_120.fdt")?,
            chn140: FontSlot::open(reader.clone(), "common/font/ChnAXIS_140.fdt")?,
            chn180: FontSlot::open(reader.clone(), "common/font/ChnAXIS_180.fdt")?,
            chn360: FontSlot::open(reader.clone(), "common/font/ChnAXIS_360.fdt")?,
            mied10: FontSlot::open(reader.clone(), "common/font/MiedingerMid_10.fdt")?,
            mied12: FontSlot::open(reader.clone(), "common/font/MiedingerMid_12.fdt")?,
            mied14: FontSlot::open(reader.clone(), "common/font/MiedingerMid_14.fdt")?,
            mied18: FontSlot::open(reader.clone(), "common/font/MiedingerMid_18.fdt")?,
            mied36: FontSlot::open(reader.clone(), "common/font/MiedingerMid_36.fdt")?,
            meid16: FontSlot::open(reader.clone(), "common/font/Meidinger_16.fdt")?,
            meid20: FontSlot::open(reader.clone(), "common/font/Meidinger_20.fdt")?,
            meid40: FontSlot::open(reader.clone(), "common/font/Meidinger_40.fdt")?,
            tg184: FontSlot::open(reader.clone(), "common/font/TrumpGothic_184.fdt")?,
            tg23: FontSlot::open(reader.clone(), "common/font/TrumpGothic_23.fdt")?,
            tg34: FontSlot::open(reader.clone(), "common/font/TrumpGothic_34.fdt")?,
            tg68: FontSlot::open(reader.clone(), "common/font/TrumpGothic_68.fdt")?,
            jup16: FontSlot::open(reader.clone(), "common/font/Jupiter_16.fdt").ok(),
            jup20: FontSlot::open(reader.clone(), "common/font/Jupiter_20.fdt").ok(),
            jup23: FontSlot::open(reader.clone(), "common/font/Jupiter_23.fdt").ok(),
            jup46: FontSlot::open(reader.clone(), "common/font/Jupiter_46.fdt").ok(),
        })
    }

    /// Exact CN High-Res `T4` font selection for `eff_pt = font_size * ui_scale`:
    /// picks the smallest FDT `>= eff_pt` (downsample rather than upsample), with CJK fallback.
    fn pick_fonts(&self, font_type: u8, eff_pt: f32) -> (&FontSlot, &FontSlot) {
        let cjk = if eff_pt <= 12.5 {
            &self.chn120
        } else if eff_pt <= 14.5 {
            &self.chn140
        } else if eff_pt <= 18.5 {
            &self.chn180
        } else {
            &self.chn360
        };

        let prim = match font_type {
            0 => cjk,
            1 => {
                if eff_pt <= 10.5 {
                    &self.mied10
                } else if eff_pt <= 12.5 {
                    &self.mied12
                } else if eff_pt <= 14.5 {
                    &self.mied14
                } else if eff_pt <= 18.5 {
                    &self.mied18
                } else {
                    &self.mied36
                }
            }
            2 => {
                if eff_pt <= 16.5 {
                    &self.meid16
                } else if eff_pt <= 20.5 {
                    &self.meid20
                } else {
                    &self.meid40
                }
            }
            3 => {
                if eff_pt <= 19.0 {
                    &self.tg184
                } else if eff_pt <= 24.0 {
                    &self.tg23
                } else if eff_pt <= 35.0 {
                    &self.tg34
                } else {
                    &self.tg68
                }
            }
            4 => {
                let opt = if eff_pt <= 16.5 {
                    self.jup16.as_ref()
                } else if eff_pt <= 20.5 {
                    self.jup20.as_ref()
                } else if eff_pt <= 24.0 {
                    self.jup23.as_ref()
                } else {
                    self.jup46.as_ref()
                };
                opt.unwrap_or(cjk)
            }
            _ => cjk,
        };
        (prim, cjk)
    }

    /// Measure rendered pixel width & line height of `text` under `params`.
    pub fn measure_text(
        &self,
        text: &str,
        font_type: u8,
        font_size: u8,
        ui_scale: f32,
        char_spacing: i8,
    ) -> (f32, f32) {
        let eff = f32::from(font_size) * ui_scale;
        let (prim, cjk) = self.pick_fonts(font_type, eff);
        let mut cursor_x = 0.0f32;
        let mut line_h = 0.0f32;
        let mut prev_ch: Option<char> = None;
        let mut prev_ptr: usize = 0;

        for ch in text.chars() {
            if ch == ' ' {
                cursor_x += eff * 0.30;
                prev_ch = None;
                continue;
            }
            let fnt = if prim.has_char(ch) { prim } else { cjk };
            let Some(g) = fnt.glyph(ch) else {
                continue;
            };
            let sc = eff / fnt.size_pt();
            let fnt_ptr = fnt as *const FontSlot as usize;
            if let Some(prev) = prev_ch
                && prev_ptr == fnt_ptr
            {
                cursor_x += f32::from(fnt.kerning(prev, ch)) * sc;
            }
            cursor_x += (g.advance_x as f32) * sc + f32::from(char_spacing) * ui_scale;
            line_h = line_h.max((fnt.line_height() as f32) * sc);
            prev_ch = Some(ch);
            prev_ptr = fnt_ptr;
        }
        (cursor_x, line_h)
    }

    /// Render `text` onto `canvas` with exact `FontEdgePS` 12-tap outline + `FontVS` `floor()` alignment.
    pub fn draw_text(&self, canvas: &mut CanvasF32, text: &str, params: TextDrawParams) {
        if text.is_empty() {
            return;
        }
        let eff = f32::from(params.font_size) * params.ui_scale;
        let (prim, cjk) = self.pick_fonts(params.font_type, eff);

        let mut items: Vec<(f32, f32, ShadedSurface)> = Vec::with_capacity(text.chars().count());
        let mut cursor_x = 0.0f32;
        let mut line_h_px = 0.0f32;
        let mut prev_ch: Option<char> = None;
        let mut prev_ptr: usize = 0;

        for ch in text.chars() {
            if ch == ' ' {
                cursor_x += eff * 0.30;
                prev_ch = None;
                continue;
            }
            let fnt = if prim.has_char(ch) { prim } else { cjk };
            let Some(g) = fnt.glyph(ch) else {
                continue;
            };
            let sc = eff / fnt.size_pt();
            let fnt_ptr = fnt as *const FontSlot as usize;
            if let Some(prev) = prev_ch
                && prev_ptr == fnt_ptr
            {
                cursor_x += f32::from(fnt.kerning(prev, ch)) * sc;
            }

            let (rgba_g, pad_px) = render_glyph_with_fontedge_ps(
                &g.alpha,
                g.width,
                g.height,
                sc,
                params.fg_rgba,
                params.edge_rgba,
                params.has_edge,
                params.has_shadow,
                params.ui_scale,
            );
            let gx = cursor_x - pad_px as f32;
            let gy = f32::from(g.y_offset) * sc - pad_px as f32;
            items.push((gx, gy, rgba_g));

            cursor_x +=
                (g.advance_x as f32) * sc + f32::from(params.char_spacing) * params.ui_scale;
            line_h_px = line_h_px.max((fnt.line_height() as f32) * sc);
            prev_ch = Some(ch);
            prev_ptr = fnt_ptr;
        }

        if items.is_empty() {
            return;
        }

        let total_w = cursor_x;
        let box_x = params.x_log * params.ui_scale;
        let box_y = params.y_log * params.ui_scale;
        let box_w = params.w_log * params.ui_scale;
        let box_h = params.h_log * params.ui_scale;

        let h_al = params.alignment % 3;
        let v_al = params.alignment / 3;
        let ox = match h_al {
            0 => box_x,
            1 => box_x + (box_w - total_w) * 0.5,
            _ => box_x + (box_w - total_w),
        };
        let oy = match v_al {
            0 => box_y,
            1 => box_y + ((box_h - line_h_px) * 0.5).floor(),
            _ => box_y + (box_h - line_h_px),
        };

        // Exact FontVS.shcd pixel snapping: round_ni = floor(pos)
        for (gx, gy, rgba_g) in items {
            let px = (ox + gx).floor() as i32;
            let py = (oy + gy).floor() as i32;
            canvas.blend_surface(&rgba_g, px, py, BlendMode::Normal);
        }
    }

    /// Convenience helper for crisp ASCII + CJK banner labels on debug/preview contact sheets
    /// (zero missing-glyph `□□` boxes).
    pub fn draw_banner_label(
        &self,
        canvas: &mut CanvasF32,
        text: &str,
        x_px: i32,
        y_px: i32,
        font_size_px: u8,
        fg_rgb: [u8; 3],
    ) {
        self.draw_text(
            canvas,
            text,
            TextDrawParams {
                x_log: x_px as f32,
                y_log: y_px as f32,
                w_log: (canvas.width as f32 - x_px as f32).max(1.0),
                h_log: f32::from(font_size_px) + 8.0,
                font_type: 0,
                font_size: font_size_px,
                alignment: 0, // TopLeft
                fg_rgba: [fg_rgb[0], fg_rgb[1], fg_rgb[2], 255],
                edge_rgba: [0, 0, 0, 220],
                has_edge: true,
                has_shadow: false,
                ui_scale: 1.0,
                char_spacing: 0,
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bilinear_sample_clamped_zero_respects_glyph_bounds() {
        // 2x2 unit block of 1.0
        let a = [1.0f32; 4];
        assert!((bilinear_sample_clamped_zero(&a, 2, 2, 0.5, 0.5) - 1.0).abs() < 1e-6);
        // Outside [0, 1] x [0, 1] must return strictly 0.0 (no cross-glyph bleed)
        assert_eq!(bilinear_sample_clamped_zero(&a, 2, 2, -0.01, 0.5), 0.0);
        assert_eq!(bilinear_sample_clamped_zero(&a, 2, 2, 1.01, 0.5), 0.0);
        assert_eq!(bilinear_sample_clamped_zero(&a, 2, 2, 0.5, -0.1), 0.0);
        assert_eq!(bilinear_sample_clamped_zero(&a, 2, 2, 0.5, 1.1), 0.0);
    }

    #[test]
    fn fontedge_ps_12_tap_kernel_creates_saturated_ring_and_composites_core_over_edge() {
        // 7x7 glyph with a solid 3x3 white core at center (2..5, 2..5)
        let mut glyph = vec![0.0f32; 49];
        for y in 2..5 {
            for x in 2..5 {
                glyph[y * 7 + x] = 1.0;
            }
        }
        let (surf, pad_px) = render_glyph_with_fontedge_ps(
            &glyph,
            7,
            7,
            1.0,
            [255, 255, 255, 255],
            [0, 0, 255, 255],
            true,
            false,
            1.0,
        );
        assert_eq!(pad_px, 2);
        assert_eq!((surf.width, surf.height), (11, 11));

        // Center pixel (5, 5) has full white foreground over blue outline -> pure white!
        let ci = (5 * 11 + 5) * 4;
        assert!((surf.rgba[ci] - 1.0).abs() < 1e-4);
        assert!((surf.rgba[ci + 1] - 1.0).abs() < 1e-4);
        assert!((surf.rgba[ci + 2] - 1.0).abs() < 1e-4);
        assert!((surf.rgba[ci + 3] - 1.0).abs() < 1e-4);

        // Adjacent outline pixel at (3, 5) (1 texel left of 3x3 core): core_a == 0, edge_a > 0, pure blue!
        let ei = (5 * 11 + 3) * 4;
        assert!(surf.rgba[ei] < 1e-4);
        assert!(surf.rgba[ei + 1] < 1e-4);
        assert!((surf.rgba[ei + 2] - 1.0).abs() < 1e-4);
        assert!(surf.rgba[ei + 3] > 0.4 && surf.rgba[ei + 3] <= 1.0);

        // Far corner (0, 0) outside 1.4-texel ring -> alpha == 0
        assert_eq!(surf.rgba[3], 0.0);

        // Without edge: no halo at (3, 5)
        let (no_edge, pad0) = render_glyph_with_fontedge_ps(
            &glyph,
            7,
            7,
            1.0,
            [255, 255, 255, 255],
            [0, 0, 255, 255],
            false,
            false,
            1.0,
        );
        assert_eq!(pad0, 0);
        assert_eq!((no_edge.width, no_edge.height), (7, 7));
        assert_eq!(no_edge.rgba[(3 * 7 + 1) * 4 + 3], 0.0);
    }
}
