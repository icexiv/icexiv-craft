use craft_sim::{DoHJob, ExpertAction as Action};
use ffprofile::{
    ControlDat, ControlMode, FfxivProfileSnapshot, FileTimestamps, GeometryCalibration, PixelRect,
};
use icexiv_data::dat::{
    AddonAnchor, AddonData, CommonDat, FfxivCfg, HotbarCommandType, HotbarData, KeybindData,
    addon_name_crc,
};
use image::{Rgba, RgbaImage, imageops};
use vision::font_bank::{CANON_H, FamilyBank, GlyphTemplate};
use vision::{
    ActionDispatch, BuffSlotLayout, CraftingBuffKind, DigitFontFamily, DigitReadMode,
    HotbarGcdConfig, HotbarGcdDetector, HotbarGcdSlot, ObservedBuffSlot, ObservedCraftingBuffs,
    SkillDispatchTable, SynthesisBuffReader, SynthesisFrameReader, SynthesisWindowRois,
    WindowCalibration, action_binding_id, measure_slot_inner_mean_v, offline_font_bank,
    read_uint_with_bank, read_uint_with_family, resample_bilinear, shared_cjk_font,
};

fn find_glyph(bank: &FamilyBank, ch: char) -> &GlyphTemplate {
    bank.base_with_slash
        .iter()
        .find(|t| t.ch == ch)
        .unwrap_or_else(|| panic!("missing offline glyph '{ch}'"))
}

#[allow(clippy::too_many_arguments)]
fn render_wide_geometric_digits(
    text: &str,
    glyph_h: usize,
    pad_l: usize,
    pad_r: usize,
    pad_y: usize,
    spacing: i32,
    fg_rgb: [u8; 3],
    bg_rgb: [u8; 3],
) -> RgbaImage {
    let bank = &offline_font_bank().geometric;
    let mut rendered = Vec::new();
    let mut total_w = 0i32;
    for (idx, ch) in text.chars().enumerate() {
        let g = find_glyph(bank, ch);
        let tw = ((g.w as f32 / CANON_H as f32) * glyph_h as f32)
            .round()
            .max(3.0) as usize;
        let bmp = resample_bilinear(&g.raw, g.w, CANON_H, tw, glyph_h);
        if idx > 0 {
            total_w += spacing;
        }
        total_w += tw as i32;
        rendered.push((tw, bmp));
    }
    let img_w = (total_w.max(8) as usize) + pad_l + pad_r;
    let img_h = glyph_h + pad_y * 2;
    let mut img = RgbaImage::from_pixel(
        img_w as u32,
        img_h as u32,
        Rgba([bg_rgb[0], bg_rgb[1], bg_rgb[2], 255]),
    );

    let mut cursor = pad_l as i32;
    for (idx, (tw, bmp)) in rendered.iter().enumerate() {
        if idx > 0 {
            cursor += spacing;
        }
        for gy in 0..glyph_h {
            for gx in 0..*tw {
                let a = bmp[gy * tw + gx].clamp(0.0, 1.0);
                if a < 0.02 {
                    continue;
                }
                let px = cursor + gx as i32;
                let py = pad_y as i32 + gy as i32;
                if px >= 0 && px < img_w as i32 && py >= 0 && py < img_h as i32 {
                    let bg = img.get_pixel(px as u32, py as u32);
                    let blend = |f: u8, b: u8| -> u8 {
                        (f32::from(f) * a + f32::from(b) * (1.0 - a)).round() as u8
                    };
                    img.put_pixel(
                        px as u32,
                        py as u32,
                        Rgba([
                            blend(fg_rgb[0], bg[0]),
                            blend(fg_rgb[1], bg[1]),
                            blend(fg_rgb[2], bg[2]),
                            255,
                        ]),
                    );
                }
            }
        }
        cursor += *tw as i32;
    }
    img
}

/// 验证 `DigitFontFamily::Geometric` 低置信度兜底使用 `blocky_wide`（严禁窄体 `blocky_regular` 将宽体 `55` 切碎成 4 位数如 `4545`/`5851`）
#[test]
fn geometric_fallback_uses_blocky_wide_without_splitting_55_into_four_digits() {
    let bank = offline_font_bank();

    // 构造略带降噪/低对比/挤压的宽体 `55`（触发 Geometric 主解码低置信 < 0.72 路径）
    for &(glyph_h, spacing, fg) in &[
        (14usize, 1i32, [195u8, 195, 198]),
        (16, 0, [185, 185, 188]),
        (18, -1, [210, 210, 212]),
        (20, 1, [232, 232, 235]),
    ] {
        let mut img =
            render_wide_geometric_digits("55", glyph_h, 4, 4, 4, spacing, fg, [40, 40, 44]);
        // 模拟 JPEG 量化与轻度垂直模糊，故意压低主 Geometric 余弦置信度
        let (w, h) = img.dimensions();
        for y in 0..h {
            for x in 0..w {
                let p = img.get_pixel(x, y);
                let delta: i16 = if (x + y) % 2 == 0 { 6 } else { -6 };
                let jitter = |c: u8| (i16::from(c) + delta).clamp(0, 255) as u8;
                img.put_pixel(x, y, Rgba([jitter(p[0]), jitter(p[1]), jitter(p[2]), 255]));
            }
        }
        let res = read_uint_with_bank(
            &img,
            DigitReadMode::DarkPanel,
            DigitFontFamily::Geometric,
            bank,
        )
        .expect("wide Meidinger 55 must decode");
        assert_eq!(
            res.value, 55,
            "Geometric fallback must read 55 cleanly without 4-digit narrow split (h={glyph_h}, spacing={spacing}): {res:?}"
        );
        assert!(
            res.value <= 999,
            "Geometric fallback must never emit 4-digit narrow split: {res:?}"
        );
    }

    // 显式测试宽方体 `blocky_wide` 风格的 `55` 与 `100`：即使与 Meidinger 圆角存在差异，也走 `blocky_wide` 正确解码
    let wide_bank = &bank.blocky_wide;
    for &(txt, expected) in &[("55", 55u32), ("100", 100)] {
        let mut rendered = Vec::new();
        let glyph_h = 18usize;
        let mut total_w = 0usize;
        for (idx, ch) in txt.chars().enumerate() {
            let g = find_glyph(wide_bank, ch);
            let tw = ((g.w as f32 / CANON_H as f32) * glyph_h as f32).round() as usize;
            let bmp = resample_bilinear(&g.raw, g.w, CANON_H, tw, glyph_h);
            if idx > 0 {
                total_w += 2;
            }
            total_w += tw;
            rendered.push((tw, bmp));
        }
        let mut img = RgbaImage::from_pixel(
            (total_w + 10) as u32,
            (glyph_h + 10) as u32,
            Rgba([38, 38, 42, 255]),
        );
        let mut cx = 5usize;
        for (idx, (tw, bmp)) in rendered.iter().enumerate() {
            if idx > 0 {
                cx += 2;
            }
            for gy in 0..glyph_h {
                for gx in 0..*tw {
                    let a = bmp[gy * tw + gx].clamp(0.0, 1.0);
                    let v = (38.0 + 198.0 * a).round() as u8;
                    img.put_pixel((cx + gx) as u32, (5 + gy) as u32, Rgba([v, v, v, 255]));
                }
            }
            cx += *tw;
        }
        let res = read_uint_with_bank(
            &img,
            DigitReadMode::DarkPanel,
            DigitFontFamily::Geometric,
            bank,
        )
        .unwrap_or_else(|| panic!("blocky_wide fallback must decode {txt}"));
        assert_eq!(
            res.value, expected,
            "blocky_wide fallback misread {txt}: {res:?}"
        );
    }
}

/// 验证加宽后的 `step_count` ROI (`x: 0.838, width: 0.114`) 在 0.75×..1.40× 全缩放下稳定读取左贴边 `55`/`100` 且暴露 `step_alternatives`
#[test]
fn widened_step_count_roi_reads_55_and_exposes_step_alternatives() {
    let rois = SynthesisWindowRois::default();
    assert!((rois.step_count.x - 0.838).abs() < 1e-5);
    assert!((rois.step_count.width - 0.114).abs() < 1e-5);
    assert!((rois.step_count.x + rois.step_count.width - 0.952).abs() < 1e-5);

    // 在制作窗口坐标内将 `55` 渲染在紧贴旧左边界 (x_norm ≈ 0.846) 的真实位置，验证新 ROI 不再左切
    let base_w = 476.0f32;
    let base_h = 379.0f32;
    for scale in [0.75f32, 0.90, 1.00, 1.10, 1.25, 1.38, 1.40] {
        let w = (base_w * scale).round() as u32;
        let h = (base_h * scale).round() as u32;
        let mut frame = RgbaImage::from_pixel(w, h, Rgba([40, 40, 44, 255]));
        let cal = WindowCalibration {
            origin_x: 0.0,
            origin_y: 0.0,
            eff_scale: scale,
            base_width: base_w,
            base_height: base_h,
        };
        let glyph_h = (16.0 * scale).round().max(10.0) as usize;
        let patch =
            render_wide_geometric_digits("55", glyph_h, 0, 0, 0, 1, [232, 232, 234], [40, 40, 44]);
        // 左起 x_norm = 0.844（在旧 0.848 ROI 中会被直接切掉左侧竖画，在新 0.838 ROI 中完整留白）
        let dst_x = (0.844 * w as f32).round() as u32;
        let dst_y = (0.092 * h as f32).round() as u32;
        imageops::overlay(&mut frame, &patch, i64::from(dst_x), i64::from(dst_y));

        let step_px = cal.to_clamped_pixel_rect(rois.step_count, w, h);
        let crop = imageops::crop_imm(
            &frame,
            step_px.x.floor() as u32,
            step_px.y.floor() as u32,
            step_px.width.ceil() as u32,
            step_px.height.ceil() as u32,
        )
        .to_image();
        let res =
            read_uint_with_family(&crop, DigitReadMode::DarkPanel, DigitFontFamily::Geometric)
                .unwrap_or_else(|| panic!("widened step_count ROI failed at scale={scale}"));
        assert_eq!(
            res.value, 55,
            "widened step_count ROI must read 55 at scale={scale}: {res:?}"
        );
    }

    // 验证 FrameReadOutput::step_alternatives 字段存在且可正常反序列化（serde default 兼容）
    let reader = SynthesisFrameReader::default();
    let closed = RgbaImage::from_pixel(640, 480, Rgba([20, 20, 24, 255]));
    let cal = WindowCalibration {
        origin_x: 100.0,
        origin_y: 60.0,
        eff_scale: 1.0,
        base_width: 476.0,
        base_height: 379.0,
    };
    let out = reader.read_frame_calibrated(&closed, &cal, None, None);
    assert!(out.step_alternatives.is_empty());
    let json = serde_json::to_string(&out).expect("serialize FrameReadOutput");
    let decoded: vision::FrameReadOutput =
        serde_json::from_str(&json).expect("deserialize FrameReadOutput");
    assert_eq!(decoded.step_alternatives, out.step_alternatives);
}

fn render_cjk_label(text: &str, px_size: f32, fg: Rgba<u8>) -> Option<RgbaImage> {
    use ab_glyph::{Font, PxScale, ScaleFont, point};
    let font = shared_cjk_font()?;
    let scale = PxScale::from(px_size);
    let scaled = font.as_scaled(scale);
    let mut glyphs = Vec::new();
    let mut pen_x = 2.0f32;
    let baseline = scaled.ascent().ceil() + 2.0;
    for ch in text.chars() {
        let gid = font.glyph_id(ch);
        let g = gid.with_scale_and_position(scale, point(pen_x, baseline));
        pen_x += scaled.h_advance(gid);
        glyphs.push(g);
    }
    let w = (pen_x.ceil() as u32 + 4).max(8);
    let h = ((scaled.ascent() - scaled.descent()).ceil() as u32 + 4).max(8);
    let mut img = RgbaImage::from_pixel(w, h, Rgba([0, 0, 0, 0]));
    for g in glyphs {
        if let Some(outlined) = font.outline_glyph(g) {
            let b = outlined.px_bounds();
            outlined.draw(|gx, gy, cov| {
                let x = (b.min.x as i32) + (gx as i32);
                let y = (b.min.y as i32) + (gy as i32);
                if x >= 0 && y >= 0 && (x as u32) < w && (y as u32) < h {
                    let a = (cov.clamp(0.0, 1.0) * 255.0).round() as u8;
                    let cur = img.get_pixel(x as u32, y as u32);
                    if a > cur[3] {
                        img.put_pixel(x as u32, y as u32, Rgba([fg[0], fg[1], fg[2], a]));
                    }
                }
            });
        }
    }
    Some(img)
}

/// 在合成 `Synthesis` Buff 面板中渲染「内静」图标（左侧亮白工匠帽 + 右上右倾斜体白字黑描边层数 + 右侧中文「内静」）
fn render_synthetic_inner_quiet_panel(
    scale: f32,
    stack: u8,
    add_uncertain_slot: bool,
) -> (RgbaImage, WindowCalibration) {
    let cal = WindowCalibration {
        origin_x: 0.0,
        origin_y: 0.0,
        eff_scale: scale,
        base_width: 476.0,
        base_height: 379.0,
    };
    let w = (476.0 * scale).round() as u32;
    let h = (379.0 * scale).round() as u32;
    let mut img = RgbaImage::from_pixel(w, h, Rgba([28, 28, 30, 255]));

    let layout = BuffSlotLayout::default_at(0, 0);
    let icon_px = cal.to_clamped_pixel_rect(layout.icon_rect, w, h);
    let ix0 = icon_px.x.round() as u32;
    let iy0 = icon_px.y.round() as u32;
    let iw = icon_px.width.round() as u32;
    let ih = icon_px.height.round() as u32;

    // 1. 绘制暖棕底色内静图标 + 左侧明亮白色工匠帽高光（精确复现污染 stack_badge_rect 左侧的亮帽）
    for dy in 0..ih {
        for dx in 0..iw {
            let px = (ix0 + dx).min(w - 1);
            let py = (iy0 + dy).min(h - 1);
            // 图标内部左侧 (dx < 52% iw) 有一块高亮白/浅灰工匠帽
            let in_hat = dx >= 2 && dx < (iw * 50) / 100 && dy >= 2 && dy < (ih * 72) / 100;
            let color = if in_hat {
                Rgba([224, 224, 228, 255])
            } else {
                Rgba([72, 58, 46, 255])
            };
            img.put_pixel(px, py, color);
        }
    }

    // 2. 在 stack_badge_rect 右侧绘制右倾斜体黑描边白字层数（1..=10）
    let badge_px = cal.to_clamped_pixel_rect(layout.stack_badge_rect, w, h);
    let bx = badge_px.x.round() as u32;
    let by = badge_px.y.round() as u32;
    let bw = badge_px.width.round() as u32;
    let bh = badge_px.height.round() as u32;

    let italic_bank = &offline_font_bank().regular_italic;
    let text = stack.to_string();
    let glyph_h = ((bh as f32) * 0.68).round().max(8.0) as usize;
    let mut rendered = Vec::new();
    let mut total_w = 0usize;
    for ch in text.chars() {
        let g = find_glyph(italic_bank, ch);
        let tw = ((g.w as f32 / CANON_H as f32) * glyph_h as f32)
            .round()
            .max(4.0) as usize;
        let bmp = resample_bilinear(&g.raw, g.w, CANON_H, tw, glyph_h);
        total_w += tw;
        rendered.push((tw, bmp));
    }
    let start_x = bx + bw.saturating_sub(total_w as u32 + 2);
    let start_y = by + bh.saturating_sub(glyph_h as u32) / 2;

    // 先铺 1.5px 暗黑描边
    let mut cx = start_x;
    for (tw, bmp) in &rendered {
        for gy in 0..glyph_h {
            for gx in 0..*tw {
                if bmp[gy * tw + gx] < 0.28 {
                    continue;
                }
                for oy in -1i32..=1 {
                    for ox in -1i32..=1 {
                        let px = (cx as i32 + gx as i32 + ox).clamp(0, w as i32 - 1) as u32;
                        let py = (start_y as i32 + gy as i32 + oy).clamp(0, h as i32 - 1) as u32;
                        img.put_pixel(px, py, Rgba([22, 22, 24, 255]));
                    }
                }
            }
        }
        cx += *tw as u32;
    }
    // 再覆盖抗锯齿白字前景
    cx = start_x;
    for (tw, bmp) in &rendered {
        for gy in 0..glyph_h {
            for gx in 0..*tw {
                let a = bmp[gy * tw + gx].clamp(0.0, 1.0);
                if a < 0.12 {
                    continue;
                }
                let px = (cx + gx as u32).min(w - 1);
                let py = (start_y + gy as u32).min(h - 1);
                let bg = img.get_pixel(px, py);
                let blend = |f: u8, b: u8| -> u8 {
                    (f32::from(f) * a + f32::from(b) * (1.0 - a)).round() as u8
                };
                img.put_pixel(
                    px,
                    py,
                    Rgba([blend(242, bg[0]), blend(242, bg[1]), blend(245, bg[2]), 255]),
                );
            }
        }
        cx += *tw as u32;
    }

    // 3. 绘制右侧中文名「内静」
    if let Some(patch) = render_cjk_label("内静", 11.5 * scale, Rgba([238, 238, 240, 255])) {
        let name_px = cal.to_clamped_pixel_rect(layout.name_rect, w, h);
        let nx = name_px.x.round() as i64;
        let ny = name_px.y.round() as i64;
        imageops::overlay(&mut img, &patch, nx, ny);
    }

    // 4. 可选：在同排第 2 槽 (0, 1) 绘制一个无法识别的噪声占位槽（模拟鼠标遮挡或未知 Buff）
    if add_uncertain_slot {
        let bad_layout = BuffSlotLayout::default_at(0, 1);
        let bad_icon = cal.to_clamped_pixel_rect(bad_layout.icon_rect, w, h);
        for y in (bad_icon.y.round() as u32)..((bad_icon.y + bad_icon.height).round() as u32).min(h)
        {
            for x in
                (bad_icon.x.round() as u32)..((bad_icon.x + bad_icon.width).round() as u32).min(w)
            {
                img.put_pixel(x, y, Rgba([180, 120, 210, 255]));
            }
        }
        let bad_name = cal.to_clamped_pixel_rect(bad_layout.name_rect, w, h);
        for y in (bad_name.y.round() as u32 + 2)
            ..((bad_name.y + bad_name.height).round() as u32 - 2).min(h)
        {
            for x in (bad_name.x.round() as u32 + 2)
                ..((bad_name.x + bad_name.width * 0.4).round() as u32).min(w)
            {
                if (x + y) % 3 == 0 {
                    img.put_pixel(x, y, Rgba([220, 220, 225, 255]));
                }
            }
        }
    }

    (img, cal)
}

/// 验证斜体「内静 8」（及 1..=10）在亮白工匠帽背景上于 1.0×/1.1×/1.38× 稳定准确识别，
/// 且其他无关不确定槽位绝不惩罚干净「内静」读数的自愈置信度。
#[test]
fn italic_inner_quiet_8_ocr_over_bright_hat_and_unpenalized_self_heal_confidence() {
    if shared_cjk_font().is_none() {
        // 无系统 CJK 字体时直接验证 `ObservedCraftingBuffs` 自愈置信度语义不变量
        let mut buffs = ObservedCraftingBuffs {
            unrecognized_slots: 2,
            confidence: 0.78,
            ..Default::default()
        };
        buffs.apply_slot(ObservedBuffSlot {
            row: 0,
            col: 0,
            kind: CraftingBuffKind::InnerQuiet,
            label_cn: "内静".to_string(),
            value: Some(8),
            name_score: 0.80,
            value_confidence: 0.86,
            layout: BuffSlotLayout::default_at(0, 0),
        });
        assert!(
            !buffs.is_high_confidence(),
            "存在未识别槽时整面板覆写仍须保守返回 false"
        );
        assert!(buffs.has_confident_inner_quiet());
        let iq_conf = buffs.inner_quiet_self_heal_confidence().unwrap();
        assert!(
            iq_conf >= 0.80,
            "内静单槽自愈置信度不应受其他槽惩罚: {iq_conf}"
        );
        return;
    }

    for scale in [1.00f32, 1.10, 1.38] {
        let (img, cal) = render_synthetic_inner_quiet_panel(scale, 8, false);
        let buffs = SynthesisBuffReader
            .read_calibrated(&img, &cal)
            .expect("must read synthetic IQ 8 panel");
        assert_eq!(
            buffs.inner_quiet, 8,
            "italic InnerQuiet 8 over bright hat failed at scale={scale}: {buffs:?}"
        );
        assert!(
            buffs.is_high_confidence(),
            "clean IQ 8 panel must be high confidence at scale={scale}: {buffs:?}"
        );
        assert!(
            buffs.has_confident_inner_quiet(),
            "clean IQ 8 must satisfy has_confident_inner_quiet at scale={scale}"
        );
        let iq_slot = buffs
            .slots
            .iter()
            .find(|s| s.kind == CraftingBuffKind::InnerQuiet)
            .expect("IQ slot present");
        assert!(
            iq_slot.value_confidence >= 0.72,
            "IQ 8 value_confidence too low at scale={scale}: {:.3}",
            iq_slot.value_confidence
        );
    }

    // 确认两位数 `10` 与其他代表层数（`1`, `5`, `9`, `10`）在亮帽背景下同样零回归
    for stack in [1u8, 5, 8, 9, 10] {
        let (img, cal) = render_synthetic_inner_quiet_panel(1.38, stack, false);
        let buffs = SynthesisBuffReader
            .read_calibrated(&img, &cal)
            .unwrap_or_else(|| panic!("must read synthetic IQ {stack} panel"));
        assert_eq!(
            buffs.inner_quiet, stack,
            "italic InnerQuiet {stack} over bright hat failed: {buffs:?}"
        );
    }

    // 同时存在一个无关未识别噪声槽：整面板 `is_high_confidence()` 保持 false（防盲清其余 Buff），
    // 但干净读出的 `InnerQuiet 8` 自愈置信度绝不被拉低！
    let (img_noisy, cal_noisy) = render_synthetic_inner_quiet_panel(1.38, 8, true);
    let noisy_buffs = SynthesisBuffReader
        .read_calibrated(&img_noisy, &cal_noisy)
        .expect("must read IQ 8 panel with unrelated uncertain slot");
    assert_eq!(noisy_buffs.inner_quiet, 8);
    assert!(noisy_buffs.unrecognized_slots >= 1);
    assert!(
        !noisy_buffs.is_high_confidence(),
        "presence of unrecognized slot must still gate full-panel overwrite"
    );
    assert!(
        noisy_buffs.has_confident_inner_quiet(),
        "clean InnerQuiet 8 must remain confident for self-heal despite unrelated uncertain slot: {noisy_buffs:?}"
    );
    assert!(
        noisy_buffs.confidence >= 0.65,
        "clean InnerQuiet confidence must not be penalized by unrelated uncertain slot: {noisy_buffs:?}"
    );
}

fn build_synthetic_hotbar(entries: &[(u32, u8, u8, u8, HotbarCommandType)]) -> Vec<u8> {
    let payload_len = entries.len() * 8;
    let mut raw = Vec::with_capacity(16 + payload_len);
    raw.extend_from_slice(&0x0004_0002u32.to_le_bytes());
    raw.extend_from_slice(&(payload_len as u32).to_le_bytes());
    raw.extend_from_slice(&(payload_len as u32).to_le_bytes());
    raw.extend_from_slice(&0u32.to_le_bytes());
    for &(cmd_id, job_id, bar_id, slot_id, cmd_type) in entries {
        let mut slot = [0u8; 8];
        slot[0..4].copy_from_slice(&cmd_id.to_le_bytes());
        slot[4] = job_id;
        slot[5] = bar_id;
        slot[6] = slot_id;
        slot[7] = cmd_type.to_raw();
        for b in &mut slot {
            *b ^= 0x31;
        }
        raw.extend_from_slice(&slot);
    }
    raw
}

fn build_synthetic_keybind(entries: &[(&str, &str)]) -> Vec<u8> {
    let mut plain = Vec::new();
    for &(name, val) in entries {
        plain.push(b'T');
        let name_len = (name.len() + 1) as u16;
        plain.extend_from_slice(&name_len.to_le_bytes());
        plain.extend_from_slice(name.as_bytes());
        plain.push(0);

        plain.push(b'C');
        let val_len = (val.len() + 1) as u16;
        plain.extend_from_slice(&val_len.to_le_bytes());
        plain.extend_from_slice(val.as_bytes());
        plain.push(0);
    }

    let mut raw = Vec::with_capacity(17 + plain.len());
    raw.extend_from_slice(&0x0065_0003u32.to_le_bytes());
    raw.extend_from_slice(&0x6000u32.to_le_bytes());
    raw.extend_from_slice(&(plain.len() as u32).to_le_bytes());
    raw.extend_from_slice(&0u32.to_le_bytes());
    raw.push(0xFF);
    for b in plain {
        raw.push(b ^ 0x73);
    }
    raw
}

#[allow(clippy::too_many_arguments)]
fn encode_addon_entry(
    name: &str,
    x_pct: f32,
    y_pct: f32,
    scale: f32,
    flags: u32,
    width: u16,
    height: u16,
    anchor: AddonAnchor,
    vis: u8,
) -> [u8; 32] {
    let mut buf = [0u8; 32];
    buf[0..4].copy_from_slice(&addon_name_crc(name).to_le_bytes());
    buf[4..8].copy_from_slice(&x_pct.to_le_bytes());
    buf[8..12].copy_from_slice(&y_pct.to_le_bytes());
    buf[12..16].copy_from_slice(&scale.to_le_bytes());
    buf[16..20].copy_from_slice(&flags.to_le_bytes());
    buf[20..22].copy_from_slice(&width.to_le_bytes());
    buf[22..24].copy_from_slice(&height.to_le_bytes());
    buf[24] = anchor as u8;
    buf[25] = vis;
    buf[27] = 255;
    buf
}

fn build_synthetic_addon(entries: &[[u8; 32]]) -> Vec<u8> {
    let mut raw = vec![0u8; 0x70];
    raw[16..20].copy_from_slice(b"ADDN");
    raw[0x60..0x64].copy_from_slice(&(entries.len() as u32).to_le_bytes());
    for entry in entries {
        raw.extend_from_slice(entry);
    }
    raw.extend_from_slice(&16u32.to_le_bytes());
    raw.extend_from_slice(&1u32.to_le_bytes());
    raw.extend_from_slice(&2u16.to_le_bytes());
    raw.extend_from_slice(&4u16.to_le_bytes());
    raw.extend_from_slice(&0u32.to_le_bytes());
    for _ in 0..4 {
        raw.extend_from_slice(&[0u8; 0x40]);
        raw.extend_from_slice(&entries[0]);
    }
    raw
}

/// 验证由 `CONTROL0.DAT` (`HotbarDisp`) 隐藏的热键栏绝不会进入 `HotbarGcdDetector`，
/// 同时保留其快捷键派发并拒绝无快捷键隐藏栏的 `HotbarClick`（且即使 `ADDON.DAT` 的
/// `default_entries.visibility` 为 0 或过期为 1，也以 `CONTROL0.DAT` 为唯一真值）。
#[test]
fn hidden_hotbars_are_excluded_from_gcd_sampling() {
    let cfg = FfxivCfg::parse("UiBaseScale\t2\nUiHighScale\t0\n").expect("cfg");
    let common = CommonDat::parse("HotbarCommon01\t0\nHotbarCommon02\t0\n").expect("common");

    let (t_syn, id_syn) = action_binding_id(DoHJob::Wvr, Action::BasicSynthesis).unwrap();
    let (t_hasty, id_hasty) = action_binding_id(DoHJob::Wvr, Action::HastyTouch).unwrap();
    let (t_careful, id_careful) = action_binding_id(DoHJob::Wvr, Action::CarefulSynthesis).unwrap();
    let (t_touch, id_touch) = action_binding_id(DoHJob::Wvr, Action::BasicTouch).unwrap();
    let (t_ven, id_ven) = action_binding_id(DoHJob::Wvr, Action::Veneration).unwrap();

    // Bar 0 可见（放 BasicSynthesis / CarefulSynthesis）；
    // Bar 1 隐藏（放 HastyTouch 有快捷键、BasicTouch 无快捷键、Veneration 有快捷键）
    let hotbar_bytes = build_synthetic_hotbar(&[
        (id_syn, DoHJob::Wvr.class_job_id(), 0, 0, t_syn),
        (id_careful, DoHJob::Wvr.class_job_id(), 0, 1, t_careful),
        (id_hasty, DoHJob::Wvr.class_job_id(), 1, 0, t_hasty),
        (id_touch, DoHJob::Wvr.class_job_id(), 1, 1, t_touch),
        (id_ven, DoHJob::Wvr.class_job_id(), 1, 2, t_ven),
    ]);
    let hotbar = HotbarData::parse(&hotbar_bytes).expect("hotbar");

    let keybind_bytes = build_synthetic_keybind(&[
        ("HOTBAR_1_1", "31.00,00.00,"),
        ("HOTBAR_2_1", "32.00,00.00,"),
        ("HOTBAR_2_3", "33.00,00.00,"),
    ]);
    let keybind = KeybindData::parse(&keybind_bytes).expect("keybind");

    // 刻意令 ADDON.DAT 的 visibility 与真实状态相反（bar 0 为 0，bar 1 为 1），
    // 验证可见性完全由 CONTROL0.DAT HotbarDisp = 0b01 决定，不再信任 ADDON.DAT visibility。
    let addon_bytes = build_synthetic_addon(&[
        encode_addon_entry(
            "_ActionBar",
            50.0,
            80.0,
            1.0,
            0x0100,
            624,
            72,
            AddonAnchor::BottomCenter,
            0, // stale/zero in ADDON.DAT default_entries
        ),
        encode_addon_entry(
            "_ActionBar01",
            50.0,
            60.0,
            1.0,
            0x0100,
            624,
            72,
            AddonAnchor::BottomCenter,
            1, // stale nonzero in ADDON.DAT, but hidden in CONTROL0.DAT!
        ),
    ]);
    let addon = AddonData::parse(&addon_bytes).expect("addon");

    let snapshot = FfxivProfileSnapshot {
        config_dir: Default::default(),
        character_id: "SYNTHETIC_HIDDEN".to_string(),
        character_dir: Default::default(),
        cfg,
        common,
        hotbar,
        keybind,
        addon,
        control_mode: ControlMode::KeyboardMouse,
        control0: Some(ControlDat::with_hotbar_disp(0b01)),
        control1: None,
        gearset: None,
        file_timestamps: FileTimestamps::default(),
        loaded_at: std::time::SystemTime::now(),
    };
    assert!(snapshot.is_hotbar_visible(0));
    assert!(!snapshot.is_hotbar_visible(1));

    let table = SkillDispatchTable::build(
        DoHJob::Wvr,
        &snapshot,
        (1920, 1080),
        GeometryCalibration::default(),
    );
    assert!(table.is_hotbar_hud_visible(0));
    assert!(!table.is_hotbar_hud_visible(1));
    // 隐藏栏有快捷键的技能仍保留快捷键派发
    assert!(table.get(Action::HastyTouch).is_keybind());
    assert!(table.get(Action::Veneration).is_keybind());
    // 隐藏栏无快捷键的技能不能生成 HotbarClick
    assert!(!table.get(Action::BasicTouch).is_available());

    // GCD 检测器仅收录可见栏（bar 0）槽位，绝不收录隐藏栏（bar 1）槽位
    let det = HotbarGcdDetector::from_dispatch_table(&table);
    assert!(
        det.slots().all(|s| s.bar == 0),
        "hidden bar 1 must never enter HotbarGcdDetector"
    );
    let acts: Vec<Action> = det.slots().map(|s| s.action).collect();
    assert_eq!(acts, vec![Action::BasicSynthesis, Action::CarefulSynthesis]);
}

/// 验证从未切换过 HUD 布局（`ADDON.DAT` `default_entries` 全部 `visibility == 0`）+
/// `CONTROL0.DAT` (`HotbarDisp`) + `COMMON.DAT` (`PadMode`) 时：
/// 1. `HotbarDisp` 置位的热键栏被正确判定为可见，恢复 `HotbarClick`、高亮坐标与 `HotbarGcdDetector` 选槽；
/// 2. `ADDON.DAT` 中残留过期 `visibility == 1` 但 `HotbarDisp` 隐藏的栏位被正确判为不可见；
/// 3. 切换 `PadMode`（`0` 键鼠 vs `1` 手柄）正确在 `CONTROL0.DAT` 与 `CONTROL1.DAT` 间切换。
#[test]
fn never_switched_hud_layout_and_pad_mode_use_control_dat_as_sole_visibility_truth() {
    let cfg = FfxivCfg::parse("UiBaseScale\t2\nUiHighScale\t0\n").expect("cfg");
    let common = CommonDat::parse("HotbarCommon01\t0\nHotbarCommon02\t0\nHotbarCommon03\t0\n")
        .expect("common");

    let (t_syn, id_syn) = action_binding_id(DoHJob::Wvr, Action::BasicSynthesis).unwrap();
    let (t_touch, id_touch) = action_binding_id(DoHJob::Wvr, Action::BasicTouch).unwrap();
    let (t_careful, id_careful) = action_binding_id(DoHJob::Wvr, Action::CarefulSynthesis).unwrap();
    let (t_hasty, id_hasty) = action_binding_id(DoHJob::Wvr, Action::HastyTouch).unwrap();

    // Bar 0: BasicSynthesis (keybind), BasicTouch (no keybind -> expects HotbarClick when bar 0 visible)
    // Bar 2: CarefulSynthesis (keybind)
    // Bar 7: HastyTouch (no keybind -> expects Missing when bar 7 hidden in CONTROL0.DAT even if ADDON vis=1)
    let hotbar_bytes = build_synthetic_hotbar(&[
        (id_syn, DoHJob::Wvr.class_job_id(), 0, 0, t_syn),
        (id_touch, DoHJob::Wvr.class_job_id(), 0, 1, t_touch),
        (id_careful, DoHJob::Wvr.class_job_id(), 2, 0, t_careful),
        (id_hasty, DoHJob::Wvr.class_job_id(), 7, 0, t_hasty),
    ]);
    let hotbar = HotbarData::parse(&hotbar_bytes).expect("hotbar");
    let keybind_bytes = build_synthetic_keybind(&[
        ("HOTBAR_1_1", "31.00,00.00,"),
        ("HOTBAR_3_1", "32.00,00.00,"),
    ]);
    let keybind = KeybindData::parse(&keybind_bytes).expect("keybind");

    let addon_bytes = build_synthetic_addon(&[
        encode_addon_entry(
            "_ActionBar",
            50.0,
            85.0,
            1.0,
            0x0100,
            624,
            72,
            AddonAnchor::BottomCenter,
            0, // never switched HUD layout -> 0 in default_entries!
        ),
        encode_addon_entry(
            "_ActionBar01",
            50.0,
            77.0,
            1.0,
            0x0100,
            624,
            72,
            AddonAnchor::BottomCenter,
            0,
        ),
        encode_addon_entry(
            "_ActionBar02",
            50.0,
            69.0,
            1.0,
            0x0100,
            624,
            72,
            AddonAnchor::BottomCenter,
            0,
        ),
        encode_addon_entry(
            "_ActionBar07",
            50.0,
            61.0,
            1.0,
            0x0100,
            624,
            72,
            AddonAnchor::BottomCenter,
            1, // stale vis=1 in ADDON.DAT, hidden in CONTROL0.DAT HotbarDisp=3
        ),
    ]);
    let addon = AddonData::parse(&addon_bytes).expect("addon");

    // 1. PadMode = 0 (KeyboardMouse) -> reads CONTROL0.DAT (HotbarDisp = 3 -> bars 0 & 1 visible)
    let mut snapshot = FfxivProfileSnapshot {
        config_dir: Default::default(),
        character_id: "NEVER_SWITCHED".to_string(),
        character_dir: Default::default(),
        cfg,
        common,
        hotbar,
        keybind,
        addon,
        control_mode: ControlMode::KeyboardMouse,
        control0: Some(ControlDat::with_hotbar_disp(0b00_0000_0011)),
        control1: Some(ControlDat::with_hotbar_disp(0b00_0000_0100)), // bar 2 only
        gearset: None,
        file_timestamps: FileTimestamps::default(),
        loaded_at: std::time::SystemTime::now(),
    };

    let kb_table = SkillDispatchTable::build(
        DoHJob::Wvr,
        &snapshot,
        (1920, 1080),
        GeometryCalibration::default(),
    );
    assert!(kb_table.is_hotbar_hud_visible(0));
    assert!(kb_table.is_hotbar_hud_visible(1));
    assert!(!kb_table.is_hotbar_hud_visible(2));
    assert!(
        !kb_table.is_hotbar_hud_visible(7),
        "CONTROL0.DAT must override stale ADDON.DAT visibility=1 on bar 7"
    );
    assert!(matches!(
        kb_table.get(Action::BasicSynthesis),
        ActionDispatch::Keybind {
            bar: 0,
            projected_rect: Some(_),
            ..
        }
    ));
    assert!(
        matches!(
            kb_table.get(Action::BasicTouch),
            ActionDispatch::HotbarClick {
                bar: 0,
                slot: 1,
                ..
            }
        ),
        "unbound skill on visible bar 0 must produce HotbarClick, not Missing"
    );
    assert!(
        matches!(kb_table.get(Action::HastyTouch), ActionDispatch::Missing),
        "unbound skill on bar 7 hidden by CONTROL0.DAT must remain Missing"
    );
    let kb_gcd = HotbarGcdDetector::from_dispatch_table(&kb_table);
    assert_eq!(kb_gcd.slot_count(), 2);
    assert!(kb_gcd.slots().all(|s| s.bar == 0));

    // 2. PadMode = 1 (Gamepad) -> switches to CONTROL1.DAT (HotbarDisp = 0b100 -> bar 2 only)
    snapshot.control_mode = ControlMode::Gamepad;
    let pad_table = SkillDispatchTable::build(
        DoHJob::Wvr,
        &snapshot,
        (1920, 1080),
        GeometryCalibration::default(),
    );
    assert!(!pad_table.is_hotbar_hud_visible(0));
    assert!(!pad_table.is_hotbar_hud_visible(1));
    assert!(pad_table.is_hotbar_hud_visible(2));
    assert!(matches!(
        pad_table.get(Action::BasicTouch),
        ActionDispatch::Missing
    ));
    let pad_gcd = HotbarGcdDetector::from_dispatch_table(&pad_table);
    assert_eq!(pad_gcd.slot_count(), 1);
    assert!(pad_gcd.slots().all(|s| s.bar == 2));
}

/// 验证窗口边缘部分裁切的热键栏槽位在选槽与采样两层均被严格拒绝（不钳位采到亮白快捷键残片），
/// 以及 `HotbarGcdDetector::force_demote()` 永久降级语义。
#[test]
fn partially_clipped_gcd_slots_rejected_and_force_demote_locks_step_only() {
    let fw = 1371u32;
    let fh = 1000u32;
    let cfg = HotbarGcdConfig::default();

    // 底部被 1371×1000 窗口裁切的槽位：y=978, h=48 => inner_y1 = 978 + 48*0.72 = 1012.56 > 1000
    let clipped_bottom = PixelRect::new(400.0, 978.0, 48.0, 48.0);
    // 左边缘裁切：x=-14, w=48 => inner_x0 = -14 + 48*0.22 = -3.44 < 0
    let clipped_left = PixelRect::new(-14.0, 500.0, 48.0, 48.0);
    // 右边缘裁切：x=1345, w=48 => inner_x1 = 1345 + 48*0.78 = 1382.44 > 1371
    let clipped_right = PixelRect::new(1345.0, 500.0, 48.0, 48.0);
    // 顶部裁切：y=-16, h=48 => inner_y0 = -16 + 48*0.28 = -2.56 < 0
    let clipped_top = PixelRect::new(500.0, -16.0, 48.0, 48.0);
    // 完全在帧内的合法槽位
    let valid_1 = PixelRect::new(200.0, 800.0, 48.0, 48.0);
    let valid_2 = PixelRect::new(260.0, 800.0, 48.0, 48.0);
    let valid_3 = PixelRect::new(320.0, 800.0, 48.0, 48.0);

    let table = SkillDispatchTable::from_entries(
        DoHJob::Wvr,
        (fw, fh),
        vec![
            (
                Action::BasicSynthesis,
                ActionDispatch::HotbarClick {
                    bar: 0,
                    slot: 0,
                    projected_rect: clipped_bottom,
                },
            ),
            (
                Action::HastyTouch,
                ActionDispatch::HotbarClick {
                    bar: 0,
                    slot: 1,
                    projected_rect: clipped_left,
                },
            ),
            (
                Action::RapidSynthesis,
                ActionDispatch::HotbarClick {
                    bar: 0,
                    slot: 2,
                    projected_rect: clipped_right,
                },
            ),
            (
                Action::CarefulSynthesis,
                ActionDispatch::HotbarClick {
                    bar: 0,
                    slot: 3,
                    projected_rect: clipped_top,
                },
            ),
            (
                Action::Observe,
                ActionDispatch::HotbarClick {
                    bar: 0,
                    slot: 4,
                    projected_rect: valid_1,
                },
            ),
            (
                Action::BasicTouch,
                ActionDispatch::HotbarClick {
                    bar: 0,
                    slot: 5,
                    projected_rect: valid_2,
                },
            ),
            (
                Action::Veneration,
                ActionDispatch::HotbarClick {
                    bar: 0,
                    slot: 6,
                    projected_rect: valid_3,
                },
            ),
        ],
    );

    let mut det = HotbarGcdDetector::from_dispatch_table_with_config(&table, cfg);
    let kept: Vec<Action> = det.slots().map(|s| s.action).collect();
    assert_eq!(
        kept,
        vec![Action::Observe, Action::BasicTouch, Action::Veneration],
        "all 4 partially clipped edge slots must be rejected"
    );

    // 直接调用 measure_slot_inner_mean_v 也必须对部分裁切槽位返回 None（绝不钳位到亮白顶边快捷键文字）
    let bright_frame = RgbaImage::from_pixel(fw, fh, Rgba([210, 210, 210, 255]));
    assert_eq!(
        measure_slot_inner_mean_v(&bright_frame, clipped_bottom, &cfg),
        None
    );
    assert_eq!(
        measure_slot_inner_mean_v(&bright_frame, clipped_left, &cfg),
        None
    );
    assert_eq!(
        measure_slot_inner_mean_v(&bright_frame, clipped_right, &cfg),
        None
    );
    assert_eq!(
        measure_slot_inner_mean_v(&bright_frame, clipped_top, &cfg),
        None
    );
    assert!(measure_slot_inner_mean_v(&bright_frame, valid_1, &cfg).is_some());

    // 正常两帧热身后 baseline_ready == true；调用 force_demote() 后永久保持 baseline_ready == false
    let _ = det.observe_frame(&bright_frame, Some(600));
    let ready = det.observe_frame(&bright_frame, Some(600));
    assert!(ready.baseline_ready);
    assert!(!det.is_demoted());

    det.force_demote();
    assert!(det.is_demoted());
    for _ in 0..4 {
        let r = det.observe_frame(&bright_frame, Some(600));
        assert!(
            !r.baseline_ready,
            "demoted detector must never re-arm baseline_ready"
        );
        assert!(!r.gcd_active, "demoted detector must never fire gcd_active");
        assert_eq!(r.eligible_slots, 0);
    }

    // 即便手动传入含部分裁切槽位的 HotbarGcdDetector::new，observe_frame 也不会采到裁切槽位
    let mut direct_clipped = HotbarGcdDetector::new(
        vec![
            HotbarGcdSlot {
                action: Action::BasicSynthesis,
                bar: 0,
                slot: 0,
                rect: clipped_bottom,
                cp_cost: 0,
            },
            HotbarGcdSlot {
                action: Action::HastyTouch,
                bar: 0,
                slot: 1,
                rect: clipped_left,
                cp_cost: 0,
            },
            HotbarGcdSlot {
                action: Action::RapidSynthesis,
                bar: 0,
                slot: 2,
                rect: clipped_right,
                cp_cost: 0,
            },
        ],
        cfg,
    );
    let _ = direct_clipped.observe_frame(&bright_frame, Some(600));
    let r_clip = direct_clipped.observe_frame(&bright_frame, Some(600));
    assert!(!r_clip.baseline_ready);
    assert_eq!(r_clip.eligible_slots, 0);
}

/// 可选实机截图回归：通过 `ICEXIV_TEST_ITEM841_SCREENSHOT` 指向 Item 841 实机截图时，
/// 直接验证 `工次 55` 在 `0.75x..1.40x` 全缩放以及 `内静 8` 在 `1.0x/1.1x/1.38x` 全缩放下 100% 精准识别。
#[test]
fn optional_real_item841_screenshot_step55_and_inner_quiet8_regression() {
    let Some(path) = std::env::var_os("ICEXIV_TEST_ITEM841_SCREENSHOT") else {
        return;
    };
    let path = std::path::PathBuf::from(path);
    if !path.is_file() {
        return;
    }

    let img = image::open(&path)
        .expect("open item841 screenshot")
        .to_rgba8();
    let (fw, fh) = img.dimensions();
    let prior = WindowCalibration {
        origin_x: 1256.0,
        origin_y: 247.0,
        eff_scale: 1.3775,
        base_width: 476.0,
        base_height: 379.0,
    };
    let reader = SynthesisFrameReader::default();
    let out = reader.read_frame_calibrated(&img, &prior, None, None);
    assert!(out.observation.window_open);
    assert_eq!(out.observation.step, Some(55));
    let native_buffs = out
        .observation
        .observed_buffs
        .as_ref()
        .expect("observed_buffs");
    assert_eq!(native_buffs.inner_quiet, 8);
    assert!(native_buffs.is_high_confidence());

    let wr = out.synthesis_window_rect.expect("synthesis_window_rect");
    let cal = WindowCalibration {
        origin_x: wr.x,
        origin_y: wr.y,
        eff_scale: wr.width / 476.0,
        base_width: 476.0,
        base_height: 379.0,
    };
    let rois = SynthesisWindowRois::default();
    let step_px = cal.to_clamped_pixel_rect(rois.step_count, fw, fh);
    let step_crop = imageops::crop_imm(
        &img,
        step_px.x.round() as u32,
        step_px.y.round() as u32,
        step_px.width.round() as u32,
        step_px.height.round() as u32,
    )
    .to_image();

    for target_scale in [0.75f32, 0.85, 0.90, 0.95, 1.00, 1.10, 1.25, 1.38, 1.40] {
        let ratio = target_scale / cal.eff_scale;
        let nw = ((step_crop.width() as f32) * ratio).round().max(4.0) as u32;
        let nh = ((step_crop.height() as f32) * ratio).round().max(6.0) as u32;
        let resized = imageops::resize(&step_crop, nw, nh, imageops::FilterType::CatmullRom);
        let res = read_uint_with_family(
            &resized,
            DigitReadMode::DarkPanel,
            DigitFontFamily::Geometric,
        )
        .unwrap_or_else(|| panic!("real step 55 failed at scale={target_scale}"));
        assert_eq!(
            res.value, 55,
            "real step 55 mismatch at scale={target_scale}: {res:?}"
        );
    }

    let syn_crop = imageops::crop_imm(
        &img,
        wr.x.round() as u32,
        wr.y.round() as u32,
        wr.width.round() as u32,
        wr.height.round() as u32,
    )
    .to_image();
    for target_scale in [1.00f32, 1.10, 1.38] {
        let nw = (476.0 * target_scale).round() as u32;
        let nh = (379.0 * target_scale).round() as u32;
        let scaled_syn = imageops::resize(&syn_crop, nw, nh, imageops::FilterType::CatmullRom);
        let scaled_cal = WindowCalibration {
            origin_x: 0.0,
            origin_y: 0.0,
            eff_scale: target_scale,
            base_width: 476.0,
            base_height: 379.0,
        };
        let buffs = SynthesisBuffReader
            .read_calibrated(&scaled_syn, &scaled_cal)
            .unwrap_or_else(|| panic!("real IQ 8 failed at scale={target_scale}"));
        assert_eq!(
            buffs.inner_quiet, 8,
            "real IQ 8 mismatch at scale={target_scale}: {buffs:?}"
        );
        assert!(
            buffs.is_high_confidence(),
            "real IQ 8 must be high confidence at scale={target_scale}: {buffs:?}"
        );
    }
}
