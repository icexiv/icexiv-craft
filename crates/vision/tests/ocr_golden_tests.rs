use ffprofile::PixelRect;
use image::{Rgba, RgbaImage};
use vision::font_bank::{CANON_H, FamilyBank, GlyphTemplate};
use vision::{
    DigitFontFamily, DigitReadMode, FontBankError, FractionReadResult, UintReadResult, ValuePair,
    count_lit_durability_blocks, load_native_font_bank_from_dir, measure_cp_bar_fill_ratio,
    offline_font_bank, read_fraction_with_bank, read_mmss, read_uint_with_bank,
    reconcile_cp_with_bar, reconcile_durability_with_blocks, resample_bilinear,
};

fn find_glyph(bank: &FamilyBank, ch: char) -> &GlyphTemplate {
    bank.base_with_slash
        .iter()
        .chain(bank.base_with_colon.iter())
        .find(|t| t.ch == ch)
        .unwrap_or_else(|| panic!("missing offline glyph '{ch}'"))
}

fn render_dark_panel_text(
    bank: &FamilyBank,
    text: &str,
    scale_pct: u32,
    fg_rgb: [u8; 3],
    spacing_px: i32,
) -> RgbaImage {
    let scale = scale_pct as f32 / 100.0;
    let glyph_h = (22.0 * scale).round().max(10.0) as usize;
    let pad_x = (10.0 * scale).round().max(5.0) as usize;
    let pad_y = (8.0 * scale).round().max(4.0) as usize;

    let mut rendered: Vec<(usize, Vec<f32>)> = Vec::new();
    let mut total_w = 0i32;
    for (idx, ch) in text.chars().enumerate() {
        let g = find_glyph(bank, ch);
        let tw = ((g.w as f32 / CANON_H as f32) * glyph_h as f32)
            .round()
            .max(2.0) as usize;
        let bmp = resample_bilinear(&g.raw, g.w, CANON_H, tw, glyph_h);
        if idx > 0 {
            total_w += spacing_px;
        }
        total_w += tw as i32;
        rendered.push((tw, bmp));
    }

    let img_w = (total_w.max(8) as usize) + pad_x * 2;
    let img_h = glyph_h + pad_y * 2;
    let mut img = RgbaImage::new(img_w as u32, img_h as u32);
    for y in 0..img_h {
        let bg = (40.0 + (y as f32 / img_h.max(1) as f32) * 8.0) as u8;
        for x in 0..img_w {
            img.put_pixel(x as u32, y as u32, Rgba([bg, bg, bg + 2, 255]));
        }
    }

    let mut cursor = pad_x as i32;
    for (idx, (tw, bmp)) in rendered.iter().enumerate() {
        if idx > 0 {
            cursor += spacing_px;
        }
        // Subtle 1px drop shadow like FF14 dark panel UI
        for gy in 0..glyph_h {
            for gx in 0..*tw {
                let a = bmp[gy * tw + gx].clamp(0.0, 1.0);
                if a < 0.05 {
                    continue;
                }
                let sx = cursor + gx as i32 + 1;
                let sy = pad_y as i32 + gy as i32 + 1;
                if sx >= 0 && sx < img_w as i32 && sy >= 0 && sy < img_h as i32 {
                    let p = img.get_pixel(sx as u32, sy as u32);
                    let darken = 1.0 - 0.55 * a;
                    img.put_pixel(
                        sx as u32,
                        sy as u32,
                        Rgba([
                            (f32::from(p[0]) * darken) as u8,
                            (f32::from(p[1]) * darken) as u8,
                            (f32::from(p[2]) * darken) as u8,
                            255,
                        ]),
                    );
                }
            }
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

fn render_white_floor_hud_text(bank: &FamilyBank, text: &str, scale_pct: u32) -> RgbaImage {
    let scale = scale_pct as f32 / 100.0;
    let glyph_h = (22.0 * scale).round().max(11.0) as usize;
    let pad_x = (12.0 * scale).round().max(6.0) as usize;
    let pad_y = (10.0 * scale).round().max(5.0) as usize;
    let spacing = (2.5 * scale).round().max(2.0) as i32;

    let mut rendered: Vec<(usize, Vec<f32>)> = Vec::new();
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

    let img_w = (total_w.max(8) as usize) + pad_x * 2;
    let img_h = glyph_h + pad_y * 2;

    // Mask of glyph interior alpha across the full ROI
    let mut fg_mask = vec![0.0f32; img_w * img_h];
    let mut cursor = pad_x as i32;
    for (idx, (tw, bmp)) in rendered.iter().enumerate() {
        if idx > 0 {
            cursor += spacing;
        }
        for gy in 0..glyph_h {
            for gx in 0..*tw {
                let px = cursor + gx as i32;
                let py = pad_y as i32 + gy as i32;
                if px >= 0 && px < img_w as i32 && py >= 0 && py < img_h as i32 {
                    let v = bmp[gy * tw + gx].clamp(0.0, 1.0);
                    let cell = &mut fg_mask[py as usize * img_w + px as usize];
                    if v > *cell {
                        *cell = v;
                    }
                }
            }
        }
        cursor += *tw as i32;
    }

    // Dilated 1.5~2px dark purple-brown HUD outline over a bright white-floor 3D background
    let outline_r = if scale < 1.0 {
        1
    } else {
        (1.8 * scale).round().clamp(1.0, 3.0) as i32
    };
    let mut img = RgbaImage::new(img_w as u32, img_h as u32);
    for y in 0..img_h {
        for x in 0..img_w {
            // Bright 3D floor background (high luminance ~215, slight gradient)
            let bg_r = (212 + ((x + y) % 10) as u8).min(230);
            let bg_g = (216 + ((x * 2 + y) % 8) as u8).min(232);
            let bg_b = (224 + (y % 6) as u8).min(238);

            let mut max_nb = 0.0f32;
            for dy in -outline_r..=outline_r {
                let ny = y as i32 + dy;
                if ny < 0 || ny >= img_h as i32 {
                    continue;
                }
                for dx in -outline_r..=outline_r {
                    let nx = x as i32 + dx;
                    if nx < 0 || nx >= img_w as i32 {
                        continue;
                    }
                    if dx * dx + dy * dy <= outline_r * outline_r + 1 {
                        let v = fg_mask[ny as usize * img_w + nx as usize];
                        if v > max_nb {
                            max_nb = v;
                        }
                    }
                }
            }

            let fg_a = fg_mask[y * img_w + x];
            let outline_a = (max_nb * 0.92).clamp(0.0, 1.0);
            // Composite dark outline RGB(38, 22, 48) over bright floor, then white glyph over outline
            let or = 38.0 * outline_a + f32::from(bg_r) * (1.0 - outline_a);
            let og = 22.0 * outline_a + f32::from(bg_g) * (1.0 - outline_a);
            let ob = 48.0 * outline_a + f32::from(bg_b) * (1.0 - outline_a);

            let fr = (252.0 * fg_a + or * (1.0 - fg_a)).round() as u8;
            let fg = (250.0 * fg_a + og * (1.0 - fg_a)).round() as u8;
            let fb = (255.0 * fg_a + ob * (1.0 - fg_a)).round() as u8;
            img.put_pixel(x as u32, y as u32, Rgba([fr, fg, fb, 255]));
        }
    }
    img
}

#[test]
fn offline_font_bank_is_complete_and_missing_sqpack_errors_cleanly() {
    let bank = offline_font_bank();
    assert!(!bank.is_native);
    for family in [
        &bank.condensed,
        &bank.geometric,
        &bank.geometric_italic,
        &bank.regular,
    ] {
        for d in '0'..='9' {
            assert!(
                family.base_digits.iter().any(|t| t.ch == d),
                "missing digit '{d}' in offline font bank"
            );
        }
    }

    let err = load_native_font_bank_from_dir(std::path::Path::new(
        "nonexistent-ffxiv-game-dir-for-unit-test",
    ))
    .expect_err("missing sqpack directory must return MissingSqpackDir");
    assert!(matches!(err, FontBankError::MissingSqpackDir(_)));
}

#[test]
fn multiscale_60_to_200_dark_panel_condensed_and_regular() {
    let bank = offline_font_bank();
    let scales = [60, 70, 80, 90, 100, 120, 140, 160, 200];

    for scale in scales {
        let spacing = ((1.5 * scale as f32) / 100.0).round() as i32;

        let prog_img = render_dark_panel_text(
            &bank.condensed,
            "2250/12300",
            scale,
            [244, 244, 240],
            spacing,
        );
        let prog = read_fraction_with_bank(
            &prog_img,
            DigitReadMode::DarkPanel,
            DigitFontFamily::Condensed,
            bank,
        )
        .unwrap_or_else(|| panic!("condensed progress failed at {scale}%"));
        assert_eq!(
            prog.pair,
            ValuePair::new(2250, 12300),
            "condensed progress mismatch at {scale}%"
        );

        let qual_img =
            render_dark_panel_text(&bank.condensed, "903/2500", scale, [244, 244, 240], spacing);
        let qual = read_fraction_with_bank(
            &qual_img,
            DigitReadMode::DarkPanel,
            DigitFontFamily::Condensed,
            bank,
        )
        .unwrap_or_else(|| panic!("condensed quality failed at {scale}%"));
        assert_eq!(
            qual.pair,
            ValuePair::new(903, 2500),
            "condensed quality mismatch at {scale}%"
        );

        let stat_img =
            render_dark_panel_text(&bank.regular, "5420", scale, [242, 240, 232], spacing);
        let stat = read_uint_with_bank(
            &stat_img,
            DigitReadMode::DarkPanel,
            DigitFontFamily::Regular,
            bank,
        )
        .unwrap_or_else(|| panic!("regular stat failed at {scale}%"));
        assert_eq!(stat.value, 5420, "regular stat mismatch at {scale}%");
    }
}

#[test]
fn touching_yellow_durability_30_of_60_and_block_cross_validation() {
    let bank = offline_font_bank();
    // Yellow low-durability text with zero/tight spacing (touching glyphs) across scales
    for scale in [80, 100, 120, 150] {
        let img = render_dark_panel_text(&bank.geometric, "30/60", scale, [252, 218, 86], 0);
        let read = read_fraction_with_bank(
            &img,
            DigitReadMode::DarkPanel,
            DigitFontFamily::Geometric,
            bank,
        )
        .unwrap_or_else(|| panic!("yellow 30/60 failed at {scale}%"));
        assert_eq!(
            read.pair,
            ValuePair::new(30, 60),
            "yellow touching durability mismatch at {scale}%"
        );
    }

    // Synthesize 8-slot durability bar (width 210, height 28) with 3 lit golden blocks out of 6
    let mut bar = RgbaImage::from_pixel(210, 28, Rgba([36, 36, 40, 255]));
    for slot in 0..6u32 {
        let cx = ((7.0 + slot as f32 * 13.0) / 105.0 * 210.0).round() as u32;
        let color = if slot < 3 {
            Rgba([235, 198, 88, 255])
        } else {
            Rgba([54, 52, 56, 255])
        };
        for dy in 7..21 {
            for dx in cx.saturating_sub(8)..=(cx + 8).min(209) {
                bar.put_pixel(dx, dy, color);
            }
        }
    }
    let rect = PixelRect::new(0.0, 0.0, 210.0, 28.0);
    let lit = count_lit_durability_blocks(&bar, rect, 6);
    assert_eq!(lit, Some(3));

    // Fake-break 0/60 with 3 lit blocks MUST be forbidden; DP alternative 30/60 rescues it
    let fake_break_with_alt = FractionReadResult {
        pair: ValuePair::new(0, 60),
        confidence: 0.78,
        alternatives: vec![ValuePair::new(30, 60)],
    };
    let rescued = reconcile_durability_with_blocks(fake_break_with_alt, lit)
        .expect("DP alternative 30/60 should rescue fake 0/60");
    assert_eq!(rescued.0, ValuePair::new(30, 60));

    // Fake-break 0/60 with no matching alternative MUST be rejected (None)
    let fake_break_no_alt = FractionReadResult {
        pair: ValuePair::new(0, 60),
        confidence: 0.90,
        alternatives: vec![ValuePair::new(8, 60)],
    };
    assert!(
        reconcile_durability_with_blocks(fake_break_no_alt, lit).is_none(),
        "lit_blocks > 0 must never pass cur == 0 fake break"
    );

    // Out-of-range misread 9/60 when 3 blocks are lit must also be rejected without matching alt
    let out_of_range = FractionReadResult {
        pair: ValuePair::new(9, 60),
        confidence: 0.82,
        alternatives: vec![],
    };
    assert!(reconcile_durability_with_blocks(out_of_range, lit).is_none());
}

#[test]
fn bright_white_floor_hud_cp_and_purple_bar_cross_validation() {
    let bank = offline_font_bank();
    for (text, expected) in [("556", 556u32), ("340", 340u32)] {
        for scale in [90, 100, 120, 140] {
            let img = render_white_floor_hud_text(&bank.geometric_italic, text, scale);
            let read = read_uint_with_bank(
                &img,
                DigitReadMode::HudOverlay,
                DigitFontFamily::Geometric,
                bank,
            )
            .unwrap_or_else(|| panic!("white-floor HUD '{text}' failed at {scale}%"));
            assert_eq!(
                read.value, expected,
                "white-floor HUD '{text}' mismatch at {scale}%"
            );
        }
    }

    // Build a 160×12 purple CP bar filled to ~51.4% (340/664) with semi-transparent bright-floor
    // empty trough RGB(122, 96, 126) (B-G = 30, R-G = 26 — MUST NOT be counted as filled purple!)
    let w = 160u32;
    let h = 12u32;
    let mut bar = RgbaImage::from_pixel(w, h, Rgba([122, 96, 126, 255]));
    let fill_end = 2 + ((w - 4) as f32 * 0.514).round() as u32;
    for y in 2..(h - 2) {
        for x in 2..fill_end {
            bar.put_pixel(x, y, Rgba([188, 76, 224, 255]));
        }
    }
    let ratio = measure_cp_bar_fill_ratio(&bar, PixelRect::new(0.0, 0.0, w as f32, h as f32))
        .expect("purple CP bar must yield fill ratio");
    assert!(
        (ratio - 0.514).abs() < 0.03,
        "semi-transparent empty trough leaked into purple bar fill ratio: got {ratio:.3}"
    );

    // Full-range correction: 656 misread when bar is 84% of 664 (est 558), DP alt 556 corrects it
    let misread_656 = UintReadResult {
        value: 656,
        confidence: 0.79,
        alternatives: vec![556, 658],
    };
    let corrected = reconcile_cp_with_bar(misread_656, 664, Some(0.84))
        .expect("DP alternative 556 should correct 656 against 84% purple CP bar");
    assert_eq!(corrected.value, 556);

    // Large discrepancy without valid alternative (340 misread as 90) MUST be rejected
    let misread_90 = UintReadResult {
        value: 90,
        confidence: 0.81,
        alternatives: vec![98],
    };
    assert!(
        reconcile_cp_with_bar(misread_90, 664, Some(ratio)).is_none(),
        "90 vs 341 CP bar estimate must be rejected"
    );
}

#[test]
fn thousand_commas_and_mmss_countdown_compatibility() {
    let bank = offline_font_bank();

    let comma_frac =
        render_dark_panel_text(&bank.condensed, "3,313/30,000", 120, [244, 244, 240], 2);
    let parsed = read_fraction_with_bank(
        &comma_frac,
        DigitReadMode::DarkPanel,
        DigitFontFamily::Condensed,
        bank,
    )
    .expect("comma fraction 3,313/30,000 must parse");
    assert_eq!(parsed.pair, ValuePair::new(3313, 30000));

    let comma_frac2 = render_dark_panel_text(&bank.regular, "8,000/7,900", 120, [242, 242, 242], 2);
    let parsed2 = read_fraction_with_bank(
        &comma_frac2,
        DigitReadMode::DarkPanel,
        DigitFontFamily::Regular,
        bank,
    )
    .expect("comma fraction 8,000/7,900 must parse");
    assert_eq!(parsed2.pair, ValuePair::new(8000, 7900));

    let mmss_valid = render_dark_panel_text(&bank.regular, "04:30", 120, [244, 244, 244], 2);
    let (secs, conf) = read_mmss(&mmss_valid, DigitReadMode::DarkPanel).expect("04:30 must parse");
    assert_eq!(secs, 270);
    assert!(conf > 0.5);

    let mmss_zero = render_dark_panel_text(&bank.regular, "00:00", 120, [244, 244, 244], 2);
    let (secs0, _) = read_mmss(&mmss_zero, DigitReadMode::DarkPanel).expect("00:00 must parse");
    assert_eq!(secs0, 0);

    let mmss_invalid = render_dark_panel_text(&bank.regular, "04:75", 120, [244, 244, 244], 2);
    assert!(
        read_mmss(&mmss_invalid, DigitReadMode::DarkPanel).is_none(),
        "04:75 must be rejected by read_mmss"
    );
}
