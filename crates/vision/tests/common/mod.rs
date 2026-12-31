#![allow(dead_code)]

use std::sync::Arc;

use ffprofile::GlyphBitmap;
use image::{Rgba, RgbaImage};
use vision::{BitmapTextFont, offline_font_bank, resample_bilinear};

/// Pure in-memory deterministic bitmap font for `vision` integration tests
/// (zero external system font / `ab_glyph` / `fontdb` dependency).
#[derive(Debug, Clone, Copy, Default)]
pub struct SyntheticBitmapFont;

impl SyntheticBitmapFont {
    const CELL_SIZE: usize = 20;

    fn is_supported(ch: char) -> bool {
        let code = ch as u32;
        !ch.is_control() && !(0xE000..=0xF8FF).contains(&code)
    }

    fn hash64(mut x: u64) -> u64 {
        x ^= x >> 33;
        x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
        x ^= x >> 33;
        x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
        x ^ (x >> 33)
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_seg(buf: &mut [f32], w: usize, h: usize, x0: f32, y0: f32, x1: f32, y1: f32, rad: f32) {
        let dx = x1 - x0;
        let dy = y1 - y0;
        let len2 = (dx * dx + dy * dy).max(1e-5);
        for y in 0..h {
            let py = y as f32 + 0.5;
            for x in 0..w {
                let px = x as f32 + 0.5;
                let t = (((px - x0) * dx + (py - y0) * dy) / len2).clamp(0.0, 1.0);
                let dist = ((px - (x0 + t * dx)).powi(2) + (py - (y0 + t * dy)).powi(2)).sqrt();
                let cov = (rad + 0.6 - dist).clamp(0.0, 1.0);
                let idx = y * w + x;
                if cov > buf[idx] {
                    buf[idx] = cov;
                }
            }
        }
    }
}

impl BitmapTextFont for SyntheticBitmapFont {
    fn source_label(&self) -> &str {
        "synthetic-integration-font"
    }

    fn line_height(&self) -> u32 {
        24
    }

    fn has_glyph(&self, ch: char) -> bool {
        Self::is_supported(ch)
    }

    fn glyph_bitmap(&self, ch: char) -> Option<GlyphBitmap> {
        if !Self::is_supported(ch) || ch.is_whitespace() {
            return None;
        }
        if ch.is_ascii_digit() {
            let bank = offline_font_bank();
            if let Some(tmpl) = bank.regular.base_digits.iter().find(|t| t.ch == ch) {
                let h = Self::CELL_SIZE;
                let w = ((tmpl.w as f32 / vision::font_bank::CANON_H as f32) * h as f32)
                    .round()
                    .max(5.0) as usize;
                let resized =
                    resample_bilinear(&tmpl.raw, tmpl.w, vision::font_bank::CANON_H, w, h);
                let alpha = resized
                    .into_iter()
                    .map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
                    .collect();
                return Some(GlyphBitmap {
                    codepoint: ch,
                    width: w,
                    height: h,
                    advance_x: (w as i32) + 2,
                    y_offset: 1,
                    alpha,
                });
            }
        }

        let is_narrow = ch.is_ascii();
        let w = if is_narrow { 12 } else { Self::CELL_SIZE };
        let h = Self::CELL_SIZE;
        let mut buf = vec![0.0f32; w * h];
        let mut seed =
            Self::hash64((ch as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x517c_c1b7_2722_0a95);

        for stroke in 0..5 {
            seed = Self::hash64(
                seed.wrapping_add((stroke as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)),
            );
            let x0 = 1.5 + ((seed & 0xFF) as f32 / 255.0) * (w as f32 - 3.0);
            let y0 = 1.5 + (((seed >> 8) & 0xFF) as f32 / 255.0) * (h as f32 - 3.0);
            let x1 = 1.5 + (((seed >> 16) & 0xFF) as f32 / 255.0) * (w as f32 - 3.0);
            let y1 = 1.5 + (((seed >> 24) & 0xFF) as f32 / 255.0) * (h as f32 - 3.0);
            Self::draw_seg(&mut buf, w, h, x0, y0, x1, y1, 1.15);
        }
        Self::draw_seg(&mut buf, w, h, 2.0, 2.0, 3.5, 2.0, 0.9);
        Self::draw_seg(
            &mut buf,
            w,
            h,
            w as f32 - 3.5,
            h as f32 - 2.0,
            w as f32 - 2.0,
            h as f32 - 2.0,
            0.9,
        );

        let alpha = buf
            .into_iter()
            .map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
            .collect();
        Some(GlyphBitmap {
            codepoint: ch,
            width: w,
            height: h,
            advance_x: (w as i32) + 1,
            y_offset: 1,
            alpha,
        })
    }
}

pub fn synthetic_font_arc() -> Arc<dyn BitmapTextFont> {
    Arc::new(SyntheticBitmapFont)
}

/// Draw text using any [`BitmapTextFont`] onto an existing `RgbaImage` with alpha blending.
pub fn draw_bitmap_text(
    img: &mut RgbaImage,
    font: &dyn BitmapTextFont,
    text: &str,
    x0: f32,
    y0: f32,
    px_size: f32,
    fg: Rgba<u8>,
) {
    let base_line_h = font.line_height().max(8) as f32;
    let scale = (px_size / base_line_h).clamp(0.35, 3.0);
    let (fw, fh) = img.dimensions();
    let mut pen_x = x0;
    let mut prev_ch: Option<char> = None;

    for ch in text.chars() {
        if ch.is_whitespace() {
            pen_x += if ch == '\u{3000}' {
                px_size * 0.85
            } else {
                px_size * 0.35
            };
            prev_ch = Some(ch);
            continue;
        }
        if let Some(prev) = prev_ch {
            pen_x += f32::from(font.kerning(prev, ch)) * scale;
        }
        let Some(bm) = font.glyph_bitmap(ch) else {
            continue;
        };
        let dw = ((bm.width as f32) * scale).round().max(2.0) as usize;
        let dh = ((bm.height as f32) * scale).round().max(2.0) as usize;
        let src: Vec<f32> = bm.alpha.iter().map(|&a| f32::from(a) / 255.0).collect();
        let resized = resample_bilinear(&src, bm.width, bm.height, dw, dh);
        let ox = pen_x.round() as i32;
        let oy = (y0 + f32::from(bm.y_offset) * scale).round() as i32;
        for gy in 0..dh {
            let py = oy + gy as i32;
            if py < 0 || (py as u32) >= fh {
                continue;
            }
            for gx in 0..dw {
                let px = ox + gx as i32;
                if px < 0 || (px as u32) >= fw {
                    continue;
                }
                let a = resized[gy * dw + gx].clamp(0.0, 1.0);
                if a <= 0.01 {
                    continue;
                }
                let dst = img.get_pixel_mut(px as u32, py as u32);
                for c in 0..3 {
                    let blended = f32::from(dst[c]) * (1.0 - a) + f32::from(fg[c]) * a;
                    dst[c] = blended.round().clamp(0.0, 255.0) as u8;
                }
                dst[3] = dst[3].max((a * 255.0).round() as u8);
            }
        }
        pen_x += (bm.advance_x.max(1) as f32) * scale;
        prev_ch = Some(ch);
    }
}

/// Render text onto a transparent RGBA image using `font`.
pub fn render_transparent_text(
    font: &dyn BitmapTextFont,
    text: &str,
    px_size: f32,
    fg: Rgba<u8>,
) -> RgbaImage {
    let base_line_h = font.line_height().max(8) as f32;
    let scale = (px_size / base_line_h).clamp(0.35, 3.0);
    let mut pen_x = 2.0f32;
    let mut max_h = (px_size.ceil() as usize).max(10);
    for ch in text.chars() {
        if ch.is_whitespace() {
            pen_x += px_size * 0.35;
            continue;
        }
        if let Some(bm) = font.glyph_bitmap(ch) {
            let dh = ((bm.height as f32) * scale).round().max(2.0) as usize;
            let y_off = (f32::from(bm.y_offset) * scale).round().max(0.0) as usize;
            max_h = max_h.max(y_off + dh);
            pen_x += (bm.advance_x.max(1) as f32) * scale;
        }
    }
    let w = (pen_x.ceil() as u32 + 4).max(8);
    let h = (max_h as u32 + 4).max(8);
    let mut img = RgbaImage::from_pixel(w, h, Rgba([0, 0, 0, 0]));
    draw_bitmap_text(&mut img, font, text, 2.0, 2.0, px_size, fg);
    img
}
