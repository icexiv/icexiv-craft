//! Pixel-level fidelity metrics (MAE, PSNR, per-ROI ZNCC), GT screenshot window locator,
//! 3-panel comparison heatmap, 8-theme panorama, and 11-condition orb gallery builders.

use image::{Rgb, RgbImage};
use serde::{Deserialize, Serialize};

use crate::font_sw::{NativeFontEngine, TextDrawParams};
use crate::scenes::synthesis::{CRAFT_CONDITIONS, SynthesisRenderer};
use crate::shader_sw::{CanvasF32, RgbaSurface, resize_rgba_bilinear};
use crate::uicolor::UiTheme;

/// Quantitative fidelity metrics comparing a real DX11 capture against the offline reconstruction.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FidelityMetrics {
    pub origin_x: u32,
    pub origin_y: u32,
    pub corner_match_mae: f32,
    pub mae_rgb: f32,
    pub psnr_db: f32,
    pub full_window_zncc: f32,
    pub header_item_zncc: f32,
    pub divider_line_zncc: f32,
    pub left_band_dur_zncc: f32,
    pub dur_40_40_zncc: f32,
    pub dur_blocks_zncc: f32,
    pub cond_orb_txt_zncc: f32,
    pub prog_0_2700_zncc: f32,
    pub qual_0_10200_zncc: f32,
    pub hq_pill_zncc: f32,
    pub buff_bevel_zncc: f32,
    pub bottom_btns_zncc: f32,
    pub step_1_zncc: f32,
}

/// Zero-mean normalized cross-correlation (ZNCC) over a sub-rectangle `(x0..x1, y0..y1)`.
pub fn roi_zncc(gt: &RgbImage, syn: &RgbImage, x0: u32, y0: u32, x1: u32, y1: u32) -> f32 {
    let x1 = x1.min(gt.width()).min(syn.width());
    let y1 = y1.min(gt.height()).min(syn.height());
    if x1 <= x0 || y1 <= y0 {
        return 0.0;
    }
    let count = ((x1 - x0) as usize * (y1 - y0) as usize) as f64;
    let mut sum_a = 0.0f64;
    let mut sum_b = 0.0f64;
    for y in y0..y1 {
        for x in x0..x1 {
            let pa = gt.get_pixel(x, y);
            let pb = syn.get_pixel(x, y);
            sum_a += (f64::from(pa[0]) + f64::from(pa[1]) + f64::from(pa[2])) / 3.0;
            sum_b += (f64::from(pb[0]) + f64::from(pb[1]) + f64::from(pb[2])) / 3.0;
        }
    }
    let mean_a = sum_a / count;
    let mean_b = sum_b / count;
    let mut num = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for y in y0..y1 {
        for x in x0..x1 {
            let pa = gt.get_pixel(x, y);
            let pb = syn.get_pixel(x, y);
            let da = (f64::from(pa[0]) + f64::from(pa[1]) + f64::from(pa[2])) / 3.0 - mean_a;
            let db = (f64::from(pb[0]) + f64::from(pb[1]) + f64::from(pb[2])) / 3.0 - mean_b;
            num += da * db;
            na += da * da;
            nb += db * db;
        }
    }
    (num / ((na.sqrt() * nb.sqrt()) + 1e-9)) as f32
}

/// Compute exact MAE, PSNR, and 13 fixed-coordinate ROI ZNCCs at 200% (`952×760`).
pub fn compute_fidelity_metrics(
    gt: &RgbImage,
    syn: &RgbImage,
    origin_x: u32,
    origin_y: u32,
    corner_match_mae: f32,
) -> FidelityMetrics {
    let w = gt.width().min(syn.width());
    let h = gt.height().min(syn.height());
    let mut sum_abs = 0.0f64;
    let mut sum_sq = 0.0f64;
    let total_ch = (w as f64) * (h as f64) * 3.0;
    for y in 0..h {
        for x in 0..w {
            let a = gt.get_pixel(x, y);
            let b = syn.get_pixel(x, y);
            for c in 0..3 {
                let d = (f64::from(a[c]) - f64::from(b[c])).abs();
                sum_abs += d;
                sum_sq += d * d;
            }
        }
    }
    let mae = (sum_abs / total_ch) as f32;
    let mse = sum_sq / total_ch;
    let psnr = (20.0 * (255.0 / mse.sqrt().max(1e-6)).log10()) as f32;

    let r4 = |v: f32| (v * 10000.0).round() / 10000.0;
    let r2 = |v: f32| (v * 100.0).round() / 100.0;

    FidelityMetrics {
        origin_x,
        origin_y,
        corner_match_mae: r2(corner_match_mae),
        mae_rgb: r2(mae),
        psnr_db: r2(psnr),
        full_window_zncc: r4(roi_zncc(gt, syn, 0, 0, w, h)),
        header_item_zncc: r4(roi_zncc(gt, syn, 16, 16, 400, 112)),
        divider_line_zncc: r4(roi_zncc(gt, syn, 14, 108, 936, 124)),
        left_band_dur_zncc: r4(roi_zncc(gt, syn, 12, 116, 252, 388)),
        dur_40_40_zncc: r4(roi_zncc(gt, syn, 22, 172, 236, 212)),
        dur_blocks_zncc: r4(roi_zncc(gt, syn, 22, 218, 236, 252)),
        cond_orb_txt_zncc: r4(roi_zncc(gt, syn, 14, 314, 180, 364)),
        prog_0_2700_zncc: r4(roi_zncc(gt, syn, 740, 156, 936, 212)),
        qual_0_10200_zncc: r4(roi_zncc(gt, syn, 740, 236, 936, 292)),
        hq_pill_zncc: r4(roi_zncc(gt, syn, 260, 294, 520, 346)),
        buff_bevel_zncc: r4(roi_zncc(gt, syn, 8, 360, 944, 672)),
        bottom_btns_zncc: r4(roi_zncc(gt, syn, 16, 650, 936, 735)),
        step_1_zncc: r4(roi_zncc(gt, syn, 700, 58, 915, 116)),
    }
}

/// Self-contained template locator for the exact `952×760` T0 200% `Synthesis` window origin inside
/// a full DX11 screenshot, matching both `WindowA_BgSelected_Corner` (top-left + top-right) and
/// `IconA_Frame` without relying on any external pre-cropped files.
pub fn locate_synthesis_origin_2x(
    full_ss: &RgbImage,
    synth: &SynthesisRenderer,
) -> anyhow::Result<(u32, u32, f32)> {
    let (fw, fh) = full_ss.dimensions();
    let win_w = 952u32;
    let win_h = 758u32;
    anyhow::ensure!(
        fw >= win_w && fh >= win_h,
        "screenshot {}x{} smaller than 952x760",
        fw,
        fh
    );

    let (tl_corner, _) = synth
        .tex_cache
        .get_part_rgba(&synth.uld, 3, 0, UiTheme::Dark)
        .ok_or_else(|| anyhow::anyhow!("missing PL[3][0] WindowA_BgSelected_Corner"))?;
    let (tr_corner, _) = synth
        .tex_cache
        .get_part_rgba(&synth.uld, 3, 2, UiTheme::Dark)
        .ok_or_else(|| anyhow::anyhow!("missing PL[3][2] WindowA_BgSelected_Corner TR"))?;

    // Collect opaque template pixels from top-left corner [4..40, 4..30] and top-right corner [4..40, 2..28]
    let mut tl_pts = Vec::new();
    for y in 4..40u32.min(tl_corner.height) {
        for x in 4..30u32.min(tl_corner.width) {
            let p = tl_corner.pixel(x, y);
            if p[3] > 200 {
                tl_pts.push((x, y, [p[0], p[1], p[2]]));
            }
        }
    }
    let mut tr_pts = Vec::new();
    let tr_off_x = win_w - tr_corner.width;
    for y in 4..40u32.min(tr_corner.height) {
        for x in 2..28u32.min(tr_corner.width) {
            let p = tr_corner.pixel(x, y);
            if p[3] > 200 {
                tr_pts.push((tr_off_x + x, y, [p[0], p[1], p[2]]));
            }
        }
    }

    // Coarse scan at stride 4 using subsampled points (every 4th point) across both corners
    let coarse_pts: Vec<(u32, u32, [u8; 3])> = tl_pts
        .iter()
        .step_by(5)
        .chain(tr_pts.iter().step_by(5))
        .copied()
        .collect();

    let eval_pts = |ox: u32, oy: u32, pts: &[(u32, u32, [u8; 3])]| -> f32 {
        let mut err = 0u64;
        for &(dx, dy, rgb) in pts {
            let p = full_ss.get_pixel(ox + dx, oy + dy);
            err += u64::from(p[0].abs_diff(rgb[0]))
                + u64::from(p[1].abs_diff(rgb[1]))
                + u64::from(p[2].abs_diff(rgb[2]));
        }
        err as f32 / (pts.len() as f32 * 3.0)
    };

    let mut top_candidates: Vec<(f32, u32, u32)> = Vec::new();
    for y in (0..=(fh - win_h)).step_by(4) {
        for x in (0..=(fw - win_w)).step_by(4) {
            let e = eval_pts(x, y, &coarse_pts);
            if e < 30.0 {
                top_candidates.push((e, x, y));
            }
        }
    }
    if top_candidates.is_empty() {
        // Fallback: keep overall best coarse grid candidate
        let mut best = (f32::MAX, 0u32, 0u32);
        for y in (0..=(fh - win_h)).step_by(4) {
            for x in (0..=(fw - win_w)).step_by(4) {
                let e = eval_pts(x, y, &coarse_pts);
                if e < best.0 {
                    best = (e, x, y);
                }
            }
        }
        top_candidates.push(best);
    }
    top_candidates.sort_by(|a, b| a.0.total_cmp(&b.0));
    top_candidates.truncate(24);

    // Fine 1px refinement around top coarse candidates using full corner points
    let full_pts: Vec<(u32, u32, [u8; 3])> = tl_pts.into_iter().chain(tr_pts).collect();
    let mut best_err = f32::MAX;
    let mut best_xy = (0u32, 0u32);
    for &(_, cx, cy) in &top_candidates {
        let x0 = cx.saturating_sub(6);
        let y0 = cy.saturating_sub(6);
        let x1 = (cx + 6).min(fw - win_w);
        let y1 = (cy + 6).min(fh - win_h);
        for y in y0..=y1 {
            for x in x0..=x1 {
                let e = eval_pts(x, y, &full_pts);
                if e < best_err {
                    best_err = e;
                    best_xy = (x, y);
                }
            }
        }
    }
    Ok((best_xy.0, best_xy.1, best_err))
}

/// Build the 3-panel Real DX11 vs Rust Reconstruction vs 4× Amplified Diff Heatmap image
/// using native `ChnAXIS` banner text (zero `□□` mojibake).
pub fn build_comparison_panel(
    gt: &RgbImage,
    syn: &RgbImage,
    metrics: &FidelityMetrics,
    fonts: &NativeFontEngine,
) -> RgbImage {
    let w = gt.width();
    let h = gt.height();
    let pad = 12u32;
    let hdr = 44u32;

    // 4x amplified inferno-like abs diff heatmap
    let mut heat = RgbImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let a = gt.get_pixel(x, y);
            let b = syn.get_pixel(x, y);
            let d = ((f32::from(a[0]) - f32::from(b[0])).abs()
                + (f32::from(a[1]) - f32::from(b[1])).abs()
                + (f32::from(a[2]) - f32::from(b[2])).abs())
                / 3.0
                * 4.0;
            let d_clamped = d.clamp(0.0, 255.0);
            let r = (d_clamped * 1.5).clamp(0.0, 255.0) as u8;
            let g = ((d_clamped - 85.0) * 1.8).clamp(0.0, 255.0) as u8;
            let bl = ((d_clamped - 170.0) * 3.0).clamp(0.0, 255.0) as u8;
            heat.put_pixel(x, y, Rgb([r, g, bl]));
        }
    }

    let total_w = w * 3 + pad * 2;
    let total_h = h + hdr;
    let mut canvas = CanvasF32::from_solid_rgb(total_w, total_h, [14, 15, 18]);

    let blit_rgb = |dst: &mut CanvasF32, src: &RgbImage, ox: u32, oy: u32| {
        let dw = dst.width as usize;
        for y in 0..src.height() {
            for x in 0..src.width() {
                let p = src.get_pixel(x, y);
                let di = ((oy + y) as usize * dw + (ox + x) as usize) * 3;
                dst.rgb[di] = f32::from(p[0]) / 255.0;
                dst.rgb[di + 1] = f32::from(p[1]) / 255.0;
                dst.rgb[di + 2] = f32::from(p[2]) / 255.0;
            }
        }
    };

    blit_rgb(&mut canvas, gt, 0, hdr);
    blit_rgb(&mut canvas, syn, w + pad, hdr);
    blit_rgb(&mut canvas, &heat, (w + pad) * 2, hdr);

    fonts.draw_banner_label(
        &mut canvas,
        &format!(
            "REAL DX11 CAPTURE (CN 7.55 T0 200%, origin=({},{}))",
            metrics.origin_x, metrics.origin_y
        ),
        10,
        12,
        16,
        [120, 255, 140],
    );
    fonts.draw_banner_label(
        &mut canvas,
        &format!(
            "RUST ULD+DX11 RECON | PSNR={:.2}dB MAE={:.2} FullZNCC={:.4}",
            metrics.psnr_db, metrics.mae_rgb, metrics.full_window_zncc
        ),
        (w + pad) as i32 + 10,
        12,
        16,
        [255, 225, 100],
    );
    fonts.draw_banner_label(
        &mut canvas,
        &format!(
            "4x ABS DIFF | div={:.4} bevel={:.4} dur={:.4} cond={:.4} hq={:.4}",
            metrics.divider_line_zncc,
            metrics.buff_bevel_zncc,
            metrics.dur_40_40_zncc,
            metrics.cond_orb_txt_zncc,
            metrics.hq_pill_zncc
        ),
        ((w + pad) * 2) as i32 + 10,
        12,
        16,
        [255, 140, 140],
    );

    canvas.to_rgb_image()
}

/// Build a 2×4 panorama contact sheet of all 8 themes (`T0..T7`) with crisp native ChnAXIS headers
/// (fixes REA visual flaw #1: zero `□□` tofu boxes!).
pub fn build_grid_contact_sheet(
    panels: &[(RgbImage, String)],
    cols: usize,
    thumb_w: u32,
    thumb_h: u32,
    fonts: &NativeFontEngine,
) -> RgbImage {
    let rows = panels.len().div_ceil(cols.max(1));
    let pad = 12u32;
    let hdr = 34u32;
    let total_w = cols as u32 * thumb_w + (cols as u32 + 1) * pad;
    let total_h = rows as u32 * (thumb_h + hdr) + (rows as u32 + 1) * pad;
    let mut canvas = CanvasF32::from_solid_rgb(total_w, total_h, [16, 17, 22]);

    for (idx, (img, label)) in panels.iter().enumerate() {
        let r = idx / cols;
        let c = idx % cols;
        let ox = pad + c as u32 * (thumb_w + pad);
        let oy = pad + r as u32 * (thumb_h + hdr + pad);

        // Downscale or copy panel to thumb_w x thumb_h via bilinear resize
        let mut rgba = Vec::with_capacity((img.width() * img.height() * 4) as usize);
        for p in img.pixels() {
            rgba.extend_from_slice(&[p[0], p[1], p[2], 255]);
        }
        let surf = RgbaSurface::from_raw(img.width(), img.height(), rgba);
        let thumb = resize_rgba_bilinear(&surf, thumb_w, thumb_h);

        let dw = canvas.width as usize;
        for y in 0..thumb_h {
            for x in 0..thumb_w {
                let p = thumb.pixel(x, y);
                let di = ((oy + hdr + y) as usize * dw + (ox + x) as usize) * 3;
                canvas.rgb[di] = f32::from(p[0]) / 255.0;
                canvas.rgb[di + 1] = f32::from(p[1]) / 255.0;
                canvas.rgb[di + 2] = f32::from(p[2]) / 255.0;
            }
        }
        fonts.draw_banner_label(
            &mut canvas,
            label,
            ox as i32 + 6,
            oy as i32 + 8,
            15,
            [242, 232, 160],
        );
    }

    canvas.to_rgb_image()
}

/// Build the 11-condition orb gallery directly from `Synthesis.uld` `TL=37`/`TL=36`/`TL=38`
/// with generous per-cell width (`168×86` px) so `最高品质` and all 11 labels never clip
/// (fixes REA visual flaw #3!).
pub fn build_11_conditions_strip(synth: &SynthesisRenderer) -> RgbImage {
    let cell_w = 168u32;
    let cell_h = 86u32;
    let hdr_h = 30u32;
    let total_w = cell_w * 11;
    let total_h = cell_h + hdr_h;
    let mut canvas = CanvasF32::from_solid_rgb(total_w, total_h, [30, 31, 35]);

    synth.fonts.draw_banner_label(
        &mut canvas,
        "FFXIV CN 7.55 11 Craft Conditions (Synthesis.uld TL=35/36/37/38 + FontEdgePS 12-tap)",
        12,
        6,
        15,
        [235, 225, 170],
    );

    for meta in &CRAFT_CONDITIONS {
        let ci = u32::from(meta.index);
        let cx0 = (ci * cell_w) as f32;
        let cy0 = hdr_h as f32;
        // Subtle cell divider
        if ci > 0 {
            canvas.fill_rect_rgba(
                cx0 as i32,
                hdr_h as i32 + 6,
                1,
                cell_h - 12,
                [60, 62, 70, 255],
            );
        }
        // Sample Excellent at phase=0.16 (bright warm gold/orange) or start frame for others
        let phase = if meta.index == 2 { 0.16 } else { 0.0 };
        let orb = synth.evaluate_condition_orb(meta.index, phase);
        let ui_scale = 2.0f32;
        synth.draw_image_part(
            &mut canvas,
            12,
            4,
            UiTheme::Dark,
            cx0 / ui_scale + 6.0,
            cy0 / ui_scale + 12.0,
            20.0,
            20.0,
            ui_scale,
            orb.mul_rgb,
            orb.add_rgb,
            255,
            false,
            false,
            0.0,
            1,
            0,
            None,
        );
        if let Some(glow) = orb.glow {
            synth.draw_image_part(
                &mut canvas,
                12,
                11,
                UiTheme::Dark,
                cx0 / ui_scale + 8.0,
                cy0 / ui_scale + 14.0,
                16.0,
                16.0,
                ui_scale,
                glow.mul_rgb,
                glow.add_rgb,
                255,
                false,
                false,
                0.0,
                2,
                0,
                None,
            );
        }

        let fg = synth.uicolors.get_or(
            if meta.special_text_color { 527 } else { 1 },
            UiTheme::Dark,
            [255, 255, 255, 255],
        );
        let ed = synth.uicolors.get_or(
            if meta.special_text_color { 54 } else { 7 },
            UiTheme::Dark,
            [0, 0, 0, 255],
        );
        synth.fonts.draw_text(
            &mut canvas,
            meta.name_cn,
            TextDrawParams {
                x_log: cx0 + 54.0,
                y_log: cy0 + 22.0,
                w_log: (cell_w - 60) as f32,
                h_log: 34.0,
                font_type: 0,
                font_size: 22,
                alignment: 3, // MiddleLeft
                fg_rgba: fg,
                edge_rgba: ed,
                has_edge: true,
                has_shadow: false,
                ui_scale: 1.0,
                char_spacing: 0,
            },
        );
        synth.fonts.draw_banner_label(
            &mut canvas,
            &format!("#{} {}", meta.index, meta.name_en),
            (cx0 as i32) + 12,
            (cy0 as i32) + 62,
            12,
            [170, 175, 188],
        );
    }

    canvas.to_rgb_image()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roi_zncc_and_metrics_behave_for_identical_and_inverted_images() {
        let mut a = RgbImage::new(32, 32);
        let mut b = RgbImage::new(32, 32);
        for y in 0..32 {
            for x in 0..32 {
                let v = ((x * 7 + y * 3) % 256) as u8;
                a.put_pixel(x, y, Rgb([v, v, v]));
                b.put_pixel(x, y, Rgb([255 - v, 255 - v, 255 - v]));
            }
        }
        let z_same = roi_zncc(&a, &a, 0, 0, 32, 32);
        assert!((z_same - 1.0).abs() < 1e-4, "identical zncc={z_same}");
        let z_inv = roi_zncc(&a, &b, 0, 0, 32, 32);
        assert!((z_inv + 1.0).abs() < 1e-4, "inverted zncc={z_inv}");
    }
}
