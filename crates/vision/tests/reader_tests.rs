use std::path::{Path, PathBuf};

use craft_sim::{CraftCondition, DoHJob};
use ffprofile::{FfxivProfileSnapshot, GeometryCalibration};
use image::{Rgba, RgbaImage};
use vision::{
    BuffSlotLayout, CharacterStatsReader, ConditionTextHint, CraftingBuffKind, DigitReadMode,
    ExpBarReader, ParameterWidgetRois, SynthesisBuffReader, SynthesisFrameReader,
    SynthesisWindowRois, ValuePair, WindowCalibration, analyze_condition_text,
    analyze_condition_text_without_templates, classify_condition_joint,
    classify_condition_joint_with_flag, classify_condition_orb, fuse_condition_signals,
    observable_condition_mask, parse_condition_text, read_exp_text_row, read_fraction, read_uint,
    verify_condition_with_text,
};

fn discover_local_config_dir() -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os("ICEXIV_TEST_FFXIV_CONFIG_DIR").map(PathBuf::from)
        && dir.join("FFXIV.cfg").is_file()
    {
        return Some(dir);
    }
    let home = std::env::var_os("HOME").map(PathBuf::from)?;
    [
        home.join(".xlcore/ffxivConfig"),
        home.join("Documents/My Games/FINAL FANTASY XIV - A Realm Reborn"),
        home.join("Games/ffxiv/My Games/FINAL FANTASY XIV - A Realm Reborn"),
    ]
    .into_iter()
    .find(|dir| dir.join("FFXIV.cfg").is_file())
}

fn pick_local_character_id(chars: &[String]) -> Option<&str> {
    if let Ok(preferred) = std::env::var("ICEXIV_TEST_CHAR_ID")
        && let Some(found) = chars.iter().find(|c| c.as_str() == preferred)
    {
        return Some(found.as_str());
    }
    chars.first().map(String::as_str)
}

fn discover_local_character_ids(config_dir: &Path) -> Option<Vec<String>> {
    let mut ids: Vec<String> = std::fs::read_dir(config_dir)
        .ok()?
        .flatten()
        .filter(|e| e.path().is_dir())
        .filter_map(|e| e.file_name().to_str().map(str::to_string))
        .filter(|n| n.starts_with("FFXIV_CHR"))
        .collect();
    ids.sort();
    Some(ids)
}

fn live_calib_frame(name: &str) -> PathBuf {
    match std::env::var_os("ICEXIV_TEST_LIVE_CALIB_DIR") {
        Some(dir) => PathBuf::from(dir).join(name),
        None => PathBuf::new(),
    }
}

fn uploaded_low_cp_frame() -> PathBuf {
    std::env::var_os("ICEXIV_TEST_LOW_CP_FRAME")
        .map(PathBuf::from)
        .unwrap_or_default()
}

const RAW_FRAME_1: &str = "raw_frame.png";
const RAW_FRAME_2: &str = "raw_frame_2.png";
const STURDY_FRAME: &str = "sturdy_frame.png";
const LOW_DUR_FRAME: &str = "low_dur_frame.png";
const DIAG_FRAME: &str = "diag_ffxiv.png";
const VENERATION_LOOP_FRAME: &str = "veneration_loop_ffxiv.png";
const TRIAL_SYNTH_FRAME: &str = "trial_synth_frame.png";

/// 辅助函数：构造纯色带亮核的合成状态球图像
fn make_synthetic_orb(outer_rgb: [u8; 3], core_rgb: [u8; 3], size: u32) -> RgbaImage {
    let mut img = RgbaImage::from_pixel(size, size, Rgba([40, 40, 44, 255]));
    let c = (size as f32 - 1.0) * 0.5;
    let r_max = size as f32 * 0.44;
    for y in 0..size {
        for x in 0..size {
            let dx = x as f32 - c;
            let dy = y as f32 - c;
            let dist = (dx * dx + dy * dy).sqrt() / r_max;
            if dist <= 1.0 {
                let t = (1.0 - dist).clamp(0.0, 1.0);
                let core_w = (t * t).clamp(0.0, 1.0);
                let mix = |a: u8, b: u8| -> u8 {
                    let v = f32::from(a) * (1.0 - core_w) + f32::from(b) * core_w;
                    let fade = 0.55 + 0.45 * t;
                    (v * fade).round().clamp(0.0, 255.0) as u8
                };
                img.put_pixel(
                    x,
                    y,
                    Rgba([
                        mix(outer_rgb[0], core_rgb[0]),
                        mix(outer_rgb[1], core_rgb[1]),
                        mix(outer_rgb[2], core_rgb[2]),
                        255,
                    ]),
                );
            }
        }
    }
    img
}

/// 辅助函数：在画布上用清晰七段/几何笔画绘制数字与斜杠，用于跨缩放合成测试
#[allow(clippy::too_many_arguments)]
fn draw_stroke_glyph(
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
        _ => {}
    }
}

fn render_synthetic_text(text: &str, scale_pct: u32) -> RgbaImage {
    let gw = (12 * scale_pct / 100).max(8);
    let gh = (18 * scale_pct / 100).max(12);
    let gap = (4 * scale_pct / 100).max(3);
    let pad = (6 * scale_pct / 100).max(4);
    let thick = (2 * scale_pct / 100).max(2);

    let mut total_w = pad * 2;
    for ch in text.chars() {
        let cw = match ch {
            '1' => (gw / 3).max(thick + 1),
            ' ' => gap * 2,
            _ => gw,
        };
        total_w += cw + gap;
    }
    let mut img = RgbaImage::from_pixel(total_w, gh + pad * 2, Rgba([44, 44, 46, 255]));
    let fg = Rgba([238, 240, 244, 255]);

    let mut cur_x = pad;
    for ch in text.chars() {
        if ch == ' ' {
            cur_x += gap * 2;
            continue;
        }
        let cw = if ch == '1' {
            (gw / 3).max(thick + 1)
        } else {
            gw
        };
        draw_stroke_glyph(&mut img, ch, cur_x, pad, cw, gh, thick, fg);
        cur_x += cw + gap;
    }
    img
}

#[test]
fn synthetic_digits_across_100_150_200_scales() {
    for scale in [100u32, 150, 200] {
        let img = render_synthetic_text("900/5622", scale);
        let (pair, conf) = read_fraction(&img, DigitReadMode::DarkPanel)
            .unwrap_or_else(|| panic!("failed to read 900/5622 at scale {scale}%"));
        assert_eq!(pair, ValuePair::new(900, 5622), "scale={scale}%");
        assert!(conf > 0.55);

        let img2 = render_synthetic_text("0/14204", scale);
        let (pair2, _) = read_fraction(&img2, DigitReadMode::DarkPanel)
            .unwrap_or_else(|| panic!("failed to read 0/14204 at scale {scale}%"));
        assert_eq!(pair2, ValuePair::new(0, 14204), "scale={scale}%");

        let img3 = render_synthetic_text("758", scale);
        let (cp, _) = read_uint(&img3, DigitReadMode::DarkPanel)
            .unwrap_or_else(|| panic!("failed to read 758 at scale {scale}%"));
        assert_eq!(cp, 758, "scale={scale}%");

        let img4 = render_synthetic_text("30 / 35", scale);
        let (dur, _) = read_fraction(&img4, DigitReadMode::DarkPanel)
            .unwrap_or_else(|| panic!("failed to read 30/35 at scale {scale}%"));
        assert_eq!(dur, ValuePair::new(30, 35), "scale={scale}%");
    }
}

#[test]
fn classify_all_ten_condition_orbs_and_text_fusion() {
    let cases = [
        (CraftCondition::Normal, [215, 232, 240], [250, 255, 255]),
        (CraftCondition::Good, [240, 48, 62], [255, 190, 195]),
        (CraftCondition::GoodOmen, [248, 128, 36], [255, 215, 165]),
        (CraftCondition::Centered, [242, 224, 42], [255, 252, 190]),
        (CraftCondition::Pliant, [45, 230, 110], [180, 255, 200]),
        // 实机校准：结实（Sturdy）为天蓝/青蓝球（外晕 ~205°..214°，亮核过曝至 180°）
        (CraftCondition::Sturdy, [50, 156, 209], [137, 255, 255]),
        // 大进展（Malleable）为更深的钴蓝/靛蓝球（~230°..245°）
        (CraftCondition::Malleable, [45, 72, 245], [165, 185, 255]),
        (CraftCondition::Primed, [188, 62, 240], [238, 185, 255]),
        (CraftCondition::Poor, [54, 42, 72], [86, 70, 110]),
    ];

    for (expected, outer, core) in cases {
        let orb = make_synthetic_orb(outer, core, 24);
        let cls = classify_condition_orb(&orb);
        assert_eq!(
            cls.condition, expected,
            "mismatch for {expected:?}: got {:?} stats={:?}",
            cls.condition, cls.stats
        );
        assert!(cls.confidence >= 0.50);
    }

    // 合成彩虹 Excellent 球（覆盖 4 个色相扇区）
    let mut rainbow = RgbaImage::from_pixel(24, 24, Rgba([40, 40, 44, 255]));
    let palette = [
        Rgba([250, 50, 60, 255]),
        Rgba([245, 230, 40, 255]),
        Rgba([40, 235, 115, 255]),
        Rgba([55, 125, 250, 255]),
        Rgba([210, 60, 245, 255]),
    ];
    for y in 4..20 {
        for x in 4..20 {
            let idx = ((x - 4) / 3 + (y - 4) / 4) as usize % palette.len();
            rainbow.put_pixel(x, y, palette[idx]);
        }
    }
    let exc_cls = classify_condition_orb(&rainbow);
    assert_eq!(exc_cls.condition, CraftCondition::Excellent);

    // 验证状态文字双校验融合
    let normal_orb = make_synthetic_orb([215, 232, 240], [250, 255, 255], 24);
    let cls = classify_condition_orb(&normal_orb);
    let hint = ConditionTextHint::from_text("通常", 0.90);
    let (fused_cond, fused_conf) = verify_condition_with_text(cls, Some(&hint));
    assert_eq!(fused_cond, CraftCondition::Normal);
    assert!(fused_conf >= cls.confidence);
}

/// 辅助函数：构造固定字数的合成方块字形（不依赖系统字体），验证 2/3/4 字宽长比 + 字块数结构特征
fn make_synthetic_cjk_blocks(char_count: u32, char_h: u32, fg: Rgba<u8>) -> RgbaImage {
    let gap = (char_h / 7).max(2);
    let pad_x = 4u32;
    let pad_y = 5u32;
    let total_w = (pad_x * 2 + char_count * (char_h + gap) + 28).max(110);
    let total_h = (char_h + pad_y * 2).max(30);
    let mut img = RgbaImage::from_pixel(total_w, total_h, Rgba([34, 34, 36, 255]));
    for idx in 0..char_count {
        let x0 = pad_x + idx * (char_h + gap);
        let y0 = pad_y;
        // 绘制带十字笔画的汉字方块轮廓
        for y in y0..(y0 + char_h).min(total_h) {
            for x in x0..(x0 + char_h).min(total_w) {
                let lx = x - x0;
                let ly = y - y0;
                let on_stroke = lx < 2
                    || lx + 2 >= char_h
                    || ly < 2
                    || ly + 2 >= char_h
                    || (lx >= char_h / 2 - 1 && lx <= char_h / 2 + 1)
                    || (ly >= char_h / 2 - 1 && ly <= char_h / 2 + 1);
                if on_stroke {
                    img.put_pixel(x, y, fg);
                }
            }
        }
    }
    img
}

/// 辅助函数：使用仓库/本机 CJK 字体在暗底上渲染指定中文状态文本（验证封闭词表模板 ZNCC）
fn render_cjk_condition_text(label: &str, px_size: f32, fg: Rgba<u8>) -> Option<RgbaImage> {
    use ab_glyph::{Font, PxScale, ScaleFont, point};
    let font = vision::text_match::shared_cjk_font()?;
    let scale = PxScale::from(px_size);
    let scaled = font.as_scaled(scale);
    let baseline = scaled.ascent().ceil() + 5.0;

    let mut img = RgbaImage::from_pixel(140, 38, Rgba([34, 34, 36, 255]));
    let mut pen_x = 4.0f32;
    for ch in label.chars() {
        let gid = font.glyph_id(ch);
        let g = gid.with_scale_and_position(scale, point(pen_x, baseline));
        pen_x += scaled.h_advance(gid) + px_size * 0.06;
        if let Some(outlined) = font.outline_glyph(g) {
            let b = outlined.px_bounds();
            let ox = b.min.x.floor() as i32;
            let oy = b.min.y.floor() as i32;
            outlined.draw(|gx, gy, cov| {
                let x = ox + gx as i32;
                let y = oy + gy as i32;
                if x >= 0 && y >= 0 && (x as u32) < img.width() && (y as u32) < img.height() {
                    let dst = img.get_pixel(x as u32, y as u32);
                    let blend = |bg: u8, f: u8| -> u8 {
                        (f32::from(bg) * (1.0 - cov) + f32::from(f) * cov)
                            .round()
                            .clamp(0.0, 255.0) as u8
                    };
                    img.put_pixel(
                        x as u32,
                        y as u32,
                        Rgba([
                            blend(dst[0], fg[0]),
                            blend(dst[1], fg[1]),
                            blend(dst[2], fg[2]),
                            255,
                        ]),
                    );
                }
            });
        }
    }
    Some(img)
}

/// 辅助函数：为暗底文字叠加 FF14 风格外发光光晕（模拟实机金字「高品质」发光扩散）
fn add_outer_glow(img: &RgbaImage, glow_rgb: [u8; 3], strength: f32) -> RgbaImage {
    let (w, h) = img.dimensions();
    let bg = *img.get_pixel(w.saturating_sub(1), h.saturating_sub(1));
    let mut fg_mask = vec![0.0f32; (w * h) as usize];
    for y in 0..h {
        for x in 0..w {
            let p = img.get_pixel(x, y);
            let d = (f32::from(p[0]) - f32::from(bg[0]))
                .abs()
                .max((f32::from(p[1]) - f32::from(bg[1])).abs())
                .max((f32::from(p[2]) - f32::from(bg[2])).abs());
            fg_mask[(y * w + x) as usize] = (d / 180.0).clamp(0.0, 1.0);
        }
    }
    let mut out = img.clone();
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0f32;
            let mut wsum = 0.0f32;
            for dy in -2i32..=2 {
                let ny = y as i32 + dy;
                if ny < 0 || ny >= h as i32 {
                    continue;
                }
                for dx in -2i32..=2 {
                    let nx = x as i32 + dx;
                    if nx < 0 || nx >= w as i32 {
                        continue;
                    }
                    let dist = ((dx * dx + dy * dy) as f32).sqrt();
                    let wt = (-dist * 0.75).exp();
                    acc += fg_mask[(ny as u32 * w + nx as u32) as usize] * wt;
                    wsum += wt;
                }
            }
            let glow = (acc / wsum.max(1e-4) * strength).clamp(0.0, 0.75);
            let orig = img.get_pixel(x, y);
            let mut px = *orig;
            for c in 0..3 {
                let g_val = f32::from(bg[c]) * (1.0 - glow) + f32::from(glow_rgb[c]) * glow;
                px[c] = px[c].max(g_val.round().clamp(0.0, 255.0) as u8);
            }
            out.put_pixel(x, y, px);
        }
    }
    out
}

#[test]
fn joint_classifier_disambiguates_overlapping_hues_by_char_count_and_templates() {
    // 1. 即使状态球落入蓝色重叠边界（H≈218°..222°），纯字数 + 宽长比降级路径也必须 100% 区分「结实」(2字) 与「大进展」(3字)
    let ambiguous_blue_orb = make_synthetic_orb([45, 118, 240], [160, 215, 255], 24);
    let orb_cls = classify_condition_orb(&ambiguous_blue_orb);

    let two_char_gold = make_synthetic_cjk_blocks(2, 20, Rgba([225, 160, 10, 255]));
    let three_char_blue = make_synthetic_cjk_blocks(3, 20, Rgba([180, 225, 255, 255]));

    let t2_degraded =
        analyze_condition_text_without_templates(&two_char_gold).expect("2-char degraded text");
    assert_eq!(t2_degraded.estimated_char_count, 2);
    assert!(!t2_degraded.used_template_matching);
    let fused_sturdy = fuse_condition_signals(orb_cls, Some(t2_degraded), None);
    assert_eq!(
        fused_sturdy.condition,
        CraftCondition::Sturdy,
        "2字块 + 模糊蓝球应稳定识别为结实: {fused_sturdy:?}"
    );

    let t3_degraded =
        analyze_condition_text_without_templates(&three_char_blue).expect("3-char degraded text");
    assert_eq!(t3_degraded.estimated_char_count, 3);
    let fused_malleable = fuse_condition_signals(orb_cls, Some(t3_degraded), None);
    assert_eq!(
        fused_malleable.condition,
        CraftCondition::Malleable,
        "3字块 + 模糊蓝球应稳定识别为大进展: {fused_malleable:?}"
    );

    // 2. 使用真实 CJK 字体渲染全部关键混淆对，验证模板匹配 + 联合分类全对
    struct JointCase {
        label: &'static str,
        expected: CraftCondition,
        outer: [u8; 3],
        core: [u8; 3],
        fg: Rgba<u8>,
    }
    let pairs = [
        // 同一模糊蓝球色下区分 结实 vs 大进展
        JointCase {
            label: "结实",
            expected: CraftCondition::Sturdy,
            outer: [45, 118, 240],
            core: [160, 215, 255],
            fg: Rgba([225, 160, 10, 255]),
        },
        JointCase {
            label: "大进展",
            expected: CraftCondition::Malleable,
            outer: [45, 118, 240],
            core: [160, 215, 255],
            fg: Rgba([225, 160, 10, 255]),
        },
        // 结实实机偏青蓝球（H≈199°）
        JointCase {
            label: "结实",
            expected: CraftCondition::Sturdy,
            outer: [50, 156, 209],
            core: [137, 255, 255],
            fg: Rgba([223, 155, 4, 255]),
        },
        // 强韧实机共享天蓝/青蓝球，靠中文模板 ZNCC 精准区分结实 vs 强韧
        JointCase {
            label: "强韧",
            expected: CraftCondition::Robust,
            outer: [50, 156, 209],
            core: [137, 255, 255],
            fg: Rgba([223, 155, 4, 255]),
        },
        // 通常 vs 高品质 vs 最高品质 vs 低品质
        JointCase {
            label: "通常",
            expected: CraftCondition::Normal,
            outer: [215, 232, 240],
            core: [250, 255, 255],
            fg: Rgba([235, 238, 242, 255]),
        },
        JointCase {
            label: "高品质",
            expected: CraftCondition::Good,
            outer: [240, 48, 62],
            core: [255, 190, 195],
            fg: Rgba([255, 175, 175, 255]),
        },
        JointCase {
            label: "低品质",
            expected: CraftCondition::Poor,
            outer: [54, 42, 72],
            core: [86, 70, 110],
            fg: Rgba([160, 150, 180, 255]),
        },
        // 安定(2字) vs 良兆(2字) vs 好兆头(3字) —— 即使黄橙球色接近也能准确区分
        JointCase {
            label: "安定",
            expected: CraftCondition::Centered,
            outer: [245, 178, 40],
            core: [255, 235, 165],
            fg: Rgba([230, 195, 40, 255]),
        },
        JointCase {
            label: "良兆",
            expected: CraftCondition::GoodOmen,
            outer: [245, 150, 38],
            core: [255, 225, 160],
            fg: Rgba([245, 165, 60, 255]),
        },
        JointCase {
            label: "好兆头",
            expected: CraftCondition::GoodOmen,
            outer: [245, 150, 38],
            core: [255, 225, 160],
            fg: Rgba([245, 165, 60, 255]),
        },
        // 高效 vs 长持续
        JointCase {
            label: "高效",
            expected: CraftCondition::Pliant,
            outer: [45, 230, 110],
            core: [180, 255, 200],
            fg: Rgba([120, 240, 160, 255]),
        },
        JointCase {
            label: "长持续",
            expected: CraftCondition::Primed,
            outer: [188, 62, 240],
            core: [238, 185, 255],
            fg: Rgba([210, 160, 255, 255]),
        },
    ];

    for case in pairs {
        let Some(txt_img) = render_cjk_condition_text(case.label, 22.0, case.fg) else {
            continue;
        };
        let orb_img = make_synthetic_orb(case.outer, case.core, 24);
        let text_analysis = analyze_condition_text(&txt_img).expect("analyze rendered CJK text");
        assert!(text_analysis.used_template_matching);
        assert_eq!(
            text_analysis.estimated_char_count as usize,
            case.label.chars().count(),
            "char count mismatch for {}: {text_analysis:?}",
            case.label
        );
        let joint = classify_condition_joint(&orb_img, Some(&txt_img), None);
        assert_eq!(
            joint.condition,
            case.expected,
            "joint mismatch for {}: got {:?}, summary={}",
            case.label,
            joint.condition,
            joint.diagnostic_summary()
        );
    }

    // 最高品质（4字 + 彩虹球）
    if let Some(exc_txt) = render_cjk_condition_text("最高品质", 20.0, Rgba([245, 210, 255, 255]))
    {
        let mut rainbow = RgbaImage::from_pixel(24, 24, Rgba([40, 40, 44, 255]));
        let palette = [
            Rgba([250, 50, 60, 255]),
            Rgba([245, 230, 40, 255]),
            Rgba([40, 235, 115, 255]),
            Rgba([55, 125, 250, 255]),
            Rgba([210, 60, 245, 255]),
        ];
        for y in 4..20 {
            for x in 4..20 {
                let idx = ((x - 4) / 3 + (y - 4) / 4) as usize % palette.len();
                rainbow.put_pixel(x, y, palette[idx]);
            }
        }
        let joint = classify_condition_joint(&rainbow, Some(&exc_txt), None);
        assert_eq!(joint.condition, CraftCondition::Excellent);
        assert_eq!(joint.text.as_ref().unwrap().estimated_char_count, 4);
    }
}

#[test]
fn robust_vs_sturdy_classification_and_conditions_flag_masking() {
    assert_eq!(vision::ALL_CONDITIONS.len(), 11);
    assert_eq!(parse_condition_text("强韧"), Some(CraftCondition::Robust));
    assert_eq!(parse_condition_text("robust"), Some(CraftCondition::Robust));
    assert_eq!(parse_condition_text("Robust"), Some(CraftCondition::Robust));
    assert_eq!(parse_condition_text("结实"), Some(CraftCondition::Sturdy));

    // Verify observable_condition_mask rules:
    // 1) Flags 1363 & 1491 have bit 10 (Robust) WITHOUT bit 5 (Sturdy) -> Sturdy MUST STILL be allowed!
    for flag in [1363u16, 1491u16] {
        let mask = observable_condition_mask(Some(flag));
        assert!(mask[10], "flag {flag} must allow Robust");
        assert!(
            mask[5],
            "flag {flag} has bit 10 Robust so Sturdy (next turn) must also be observable"
        );
        assert!(!mask[9], "flag {flag} must exclude GoodOmen");
        assert!(!mask[2], "flag {flag} must exclude Excellent");
    }
    // 2) Flag 1523 (Waterway) allows Robust & Sturdy, excludes GoodOmen / Excellent / Poor
    let mask_1523 = observable_condition_mask(Some(1523));
    assert!(mask_1523[5] && mask_1523[10]);
    assert!(!mask_1523[9] && !mask_1523[2] && !mask_1523[3]);
    // 3) Flag 499 (Sturdy without Robust) allows Sturdy, excludes Robust
    let mask_499 = observable_condition_mask(Some(499));
    assert!(mask_499[5] && !mask_499[10]);
    // 4) Standard flag 15 allows only Normal/Good/Excellent/Poor
    let mask_15 = observable_condition_mask(Some(15));
    assert!(mask_15[0] && mask_15[1] && mask_15[2] && mask_15[3]);
    assert!(!mask_15[5] && !mask_15[9] && !mask_15[10]);

    // Same sky-blue orb (H≈207°), separated strictly by glowing gold Chinese text ZNCC
    let sky_blue_orb = make_synthetic_orb([50, 156, 209], [160, 245, 255], 24);
    if let (Some(raw_robust), Some(raw_sturdy)) = (
        render_cjk_condition_text("强韧", 20.0, Rgba([223, 155, 4, 255])),
        render_cjk_condition_text("结实", 20.0, Rgba([223, 155, 4, 255])),
    ) {
        let glow_robust = add_outer_glow(&raw_robust, [205, 145, 32], 0.65);
        let glow_sturdy = add_outer_glow(&raw_sturdy, [205, 145, 32], 0.65);

        let r_unmasked = classify_condition_joint(&sky_blue_orb, Some(&glow_robust), None);
        let s_unmasked = classify_condition_joint(&sky_blue_orb, Some(&glow_sturdy), None);
        assert_eq!(r_unmasked.condition, CraftCondition::Robust);
        assert_eq!(s_unmasked.condition, CraftCondition::Sturdy);

        // Under flag=1491 (bit 10 without bit 5): BOTH Robust and Sturdy must classify accurately
        let r_1491 =
            classify_condition_joint_with_flag(&sky_blue_orb, Some(&glow_robust), None, Some(1491));
        let s_1491 =
            classify_condition_joint_with_flag(&sky_blue_orb, Some(&glow_sturdy), None, Some(1491));
        assert_eq!(r_1491.condition, CraftCondition::Robust);
        assert_eq!(s_1491.condition, CraftCondition::Sturdy);

        // Under flag=499 (no Robust bit 10): Robust candidate is masked out -> falls back to Sturdy
        let r_499 =
            classify_condition_joint_with_flag(&sky_blue_orb, Some(&glow_robust), None, Some(499));
        assert_eq!(r_499.condition, CraftCondition::Sturdy);
    }

    // Under flag=1523 (no GoodOmen): GoodOmen cannot be emitted even with orange orb + 好兆头 text
    if let Some(go_txt) = render_cjk_condition_text("好兆头", 20.0, Rgba([245, 165, 60, 255])) {
        let orange_orb = make_synthetic_orb([245, 150, 38], [255, 225, 160], 24);
        let masked =
            classify_condition_joint_with_flag(&orange_orb, Some(&go_txt), None, Some(1523));
        assert_ne!(
            masked.condition,
            CraftCondition::GoodOmen,
            "flag=1523 must mask out GoodOmen"
        );
    }
}

#[test]
fn flashing_orb_and_glowing_gold_condition_text_fusion_regression() {
    // 1. 复现实机闪动红球泛粉紫帧：
    //    外环仍为深绯红 (RGB≈195,82,110, H≈344°, R>B)，球心脉冲瞬间泛粉紫 (RGB≈213,160,239, H≈280°, B>R)。
    let flashing_good_orb = make_synthetic_orb([195, 82, 110], [213, 160, 239], 20);
    let orb_cls = classify_condition_orb(&flashing_good_orb);
    assert_eq!(
        orb_cls.condition,
        CraftCondition::Good,
        "闪动红球外环仍为红系，绝不能因中心泛粉紫误判为长持续: stats={:?}",
        orb_cls.stats
    );

    // 无字体降级路径（纯 3 字金字方块 + 闪动红球）也必须稳定判为 Good
    let gold_3char_blocks = add_outer_glow(
        &make_synthetic_cjk_blocks(3, 18, Rgba([225, 185, 65, 255])),
        [200, 140, 35],
        0.65,
    );
    let degraded_txt =
        analyze_condition_text_without_templates(&gold_3char_blocks).expect("3-char glow blocks");
    assert_eq!(degraded_txt.estimated_char_count, 3);
    let degraded_joint = fuse_condition_signals(orb_cls, Some(degraded_txt), None);
    assert_eq!(
        degraded_joint.condition,
        CraftCondition::Good,
        "无模板降级路径下闪动红球 + 3字发光金字应稳定判为 Good: {degraded_joint:?}"
    );

    // 2. 全部彩色状态球在脉冲高亮核心（白/粉/青偏色）下外环色相均不得跨区误判
    let pulsing_cases: &[(CraftCondition, [u8; 3], [u8; 3])] = &[
        // 高品质：绯红外环 + 粉紫闪动核心
        (CraftCondition::Good, [195, 76, 104], [213, 160, 239]),
        // 良兆：暖橙外环 + 泛白黄闪动核心
        (CraftCondition::GoodOmen, [242, 122, 34], [255, 240, 200]),
        // 安定：明黄外环 + 泛白闪动核心
        (CraftCondition::Centered, [238, 218, 36], [255, 254, 218]),
        // 高效：翠绿外环 + 泛白青闪动核心
        (CraftCondition::Pliant, [42, 224, 108], [215, 255, 235]),
        // 结实：天蓝外环 + 过曝纯青核心 (137,255,255)
        (CraftCondition::Sturdy, [48, 152, 212], [137, 255, 255]),
        // 大进展：深钴蓝外环 + 泛浅青蓝核心
        (CraftCondition::Malleable, [46, 76, 242], [180, 212, 255]),
        // 长持续：纯紫/蓝紫外环 + 泛粉白核心（真正紫球外环也保持紫色！）
        (CraftCondition::Primed, [168, 60, 242], [238, 198, 255]),
    ];
    for &(expected, outer, flash_core) in pulsing_cases {
        let orb = make_synthetic_orb(outer, flash_core, 22);
        let cls = classify_condition_orb(&orb);
        assert_eq!(
            cls.condition, expected,
            "pulsing orb mismatch for {expected:?}: got {:?} stats={:?}",
            cls.condition, cls.stats
        );
    }

    // 3. 发光金字「高品质」联合融合验证（若本机存在 CJK 字体，完整验证去光晕 ZNCC + 压制误判紫球）
    if let Some(raw_gold_good) =
        render_cjk_condition_text("高品质", 20.0, Rgba([220, 182, 62, 255]))
    {
        let glowing_gold_good = add_outer_glow(&raw_gold_good, [205, 145, 32], 0.72);
        let text_analysis =
            analyze_condition_text(&glowing_gold_good).expect("analyze glowing gold 高品质");
        assert_eq!(text_analysis.estimated_char_count, 3);
        let top = text_analysis
            .top_candidate
            .as_ref()
            .expect("top CJK candidate");
        assert_eq!(
            top.condition,
            CraftCondition::Good,
            "去光晕后发光金字「高品质」模板 Top-1 必须命中 Good: {text_analysis:?}"
        );
        assert!(
            top.score >= 0.50,
            "去光晕后发光金字「高品质」ZNCC 应 >= 0.50, got {:.3}",
            top.score
        );

        // 3a. 闪动红球 + 发光金字「高品质」 => 极高置信 Good
        let joint = classify_condition_joint(&flashing_good_orb, Some(&glowing_gold_good), None);
        assert_eq!(
            joint.condition,
            CraftCondition::Good,
            "闪动红球 + 发光金字「高品质」必须判为 Good: {}",
            joint.diagnostic_summary()
        );
        assert!(joint.confidence >= 0.85);

        // 3b. 极端压力测试：哪怕球色极端偏紫（完全被当成紫球），清晰的「高品质」中文大字也必须压回去！
        let extreme_purple_orb = make_synthetic_orb([180, 62, 240], [238, 188, 255], 20);
        let override_joint =
            classify_condition_joint(&extreme_purple_orb, Some(&glowing_gold_good), None);
        assert_eq!(
            override_joint.condition,
            CraftCondition::Good,
            "极端闪动偏色球绝不能盖过清晰的「高品质」中文大字: {}",
            override_joint.diagnostic_summary()
        );
    }
}

#[test]
fn closed_window_returns_safe_closed_observation() {
    let blank = RgbaImage::from_pixel(1920, 1080, Rgba([32, 36, 44, 255]));
    let syn_cal = WindowCalibration {
        origin_x: 600.0,
        origin_y: 120.0,
        eff_scale: 1.5,
        base_width: 476.0,
        base_height: 379.0,
    };
    let reader = SynthesisFrameReader::default();
    let out = reader.read_frame_calibrated(&blank, &syn_cal, None, None);
    assert!(!out.observation.window_open);
    assert!(out.observation.durability.is_none());
    assert!(out.observation.progress.is_none());
}

#[test]
fn real_live_capture_frames_regression() {
    let p1 = live_calib_frame(RAW_FRAME_1);
    let p2 = live_calib_frame(RAW_FRAME_2);
    if !p1.is_file() || !p2.is_file() {
        eprintln!("跳过实机抓帧回归：样本文件不存在");
        return;
    }

    let img1 = image::open(&p1).expect("open raw_frame.png").to_rgba8();
    let img2 = image::open(&p2).expect("open raw_frame_2.png").to_rgba8();

    // 使用与 raw_frame.png / raw_frame_2.png 同步采集的标定先验（避免后续游戏中手动拖动窗口导致本机 ADDON.DAT 偏移）
    let reader = SynthesisFrameReader::default().with_max_cp(764);
    // 预热字体模板缓存（首次加载约几毫秒），确保下方测得稳态单帧耗时 < 15ms
    let _ = read_with_recorded_calibration(&reader, &img1, &img2);
    let (out1, out2) = read_with_recorded_calibration(&reader, &img1, &img2);

    println!(
        "[LIVE-F1] elapsed={:.2}ms obs={:?} cond={}",
        out1.elapsed_ms,
        out1.observation,
        out1.condition_classification
            .as_ref()
            .map(|c| c.diagnostic_summary())
            .unwrap_or_default()
    );
    println!(
        "[LIVE-F2] elapsed={:.2}ms obs={:?} cond={}",
        out2.elapsed_ms,
        out2.observation,
        out2.condition_classification
            .as_ref()
            .map(|c| c.diagnostic_summary())
            .unwrap_or_default()
    );

    // 若本机存在 FF14 配置目录，也顺带验证 `_ParameterWidget` 的直接投影读数（CP 758 / 644）
    if let Some(cfg_dir) = discover_local_config_dir()
        && let Some(chars) = discover_local_character_ids(&cfg_dir)
        && let Some(ch_id) = pick_local_character_id(&chars)
        && let Ok(snap) = FfxivProfileSnapshot::load(&cfg_dir, ch_id)
    {
        let live_out1 = reader.read_frame(&img1, &snap, GeometryCalibration::default(), None);
        let live_out2 = reader.read_frame(&img2, &snap, GeometryCalibration::default(), None);
        assert_eq!(live_out1.observation.cp, Some(ValuePair::new(758, 764)));
        assert_eq!(live_out2.observation.cp, Some(ValuePair::new(644, 764)));
    }

    // Frame 1 真值: step=2, dur=25/35, prog=900/5622, qual=0/14204, cp=758, cond=Normal
    assert!(out1.observation.window_open);
    assert_eq!(out1.observation.step, Some(2));
    assert_eq!(out1.observation.durability, Some(ValuePair::new(25, 35)));
    assert_eq!(out1.observation.progress, Some(ValuePair::new(900, 5622)));
    assert_eq!(out1.observation.quality, Some(ValuePair::new(0, 14204)));
    assert_eq!(out1.observation.cp, Some(ValuePair::new(758, 764)));
    assert_eq!(out1.observation.condition, Some(CraftCondition::Normal));
    assert!(
        out1.elapsed_ms < 15.0,
        "单帧耗时 {:.2}ms 超出 15ms 预算",
        out1.elapsed_ms
    );

    // Frame 2 真值: step=4, dur=30/35, prog=900/5622, qual=0/14204, cp=644, cond=Normal
    assert!(out2.observation.window_open);
    assert_eq!(out2.observation.step, Some(4));
    assert_eq!(out2.observation.durability, Some(ValuePair::new(30, 35)));
    assert_eq!(out2.observation.progress, Some(ValuePair::new(900, 5622)));
    assert_eq!(out2.observation.quality, Some(ValuePair::new(0, 14204)));
    assert_eq!(out2.observation.cp, Some(ValuePair::new(644, 764)));
    assert_eq!(out2.observation.condition, Some(CraftCondition::Normal));
    assert!(
        out2.elapsed_ms < 15.0,
        "单帧耗时 {:.2}ms 超出 15ms 预算",
        out2.elapsed_ms
    );

    // Frame 3 实机高难「结实 (Sturdy)」回归：损毁的水道部件 step=4, dur=40/60, prog=3465/11250, qual=0/31520, cp=634, cond=Sturdy
    let p3 = live_calib_frame(STURDY_FRAME);
    if p3.is_file() {
        let img3 = image::open(&p3).expect("open sturdy_frame.png").to_rgba8();
        let syn_cal_3 = WindowCalibration {
            origin_x: 791.4,
            origin_y: 445.9,
            eff_scale: 1.5,
            base_width: 476.0,
            base_height: 379.0,
        };
        let param_cal_3 = WindowCalibration {
            origin_x: 548.0,
            origin_y: 1181.2,
            eff_scale: 1.5,
            base_width: 512.0,
            base_height: 44.0,
        };
        let out3 = reader.read_frame_calibrated(&img3, &syn_cal_3, Some(&param_cal_3), None);
        println!(
            "[LIVE-STURDY] elapsed={:.2}ms obs={:?} cond={}",
            out3.elapsed_ms,
            out3.observation,
            out3.condition_classification
                .as_ref()
                .map(|c| c.diagnostic_summary())
                .unwrap_or_default()
        );
        assert!(out3.observation.window_open);
        assert_eq!(out3.observation.step, Some(4));
        assert_eq!(out3.observation.durability, Some(ValuePair::new(40, 60)));
        assert_eq!(out3.observation.progress, Some(ValuePair::new(3465, 11250)));
        assert_eq!(out3.observation.quality, Some(ValuePair::new(0, 31520)));
        assert_eq!(out3.observation.cp, Some(ValuePair::new(634, 764)));
        assert_eq!(
            out3.observation.condition,
            Some(CraftCondition::Sturdy),
            "sturdy_frame.png 必须识别为结实 (Sturdy)"
        );
        assert!(
            out3.elapsed_ms < 15.0,
            "sturdy_frame 单帧耗时 {:.2}ms 超出 15ms 预算",
            out3.elapsed_ms
        );
        // 同步验证当前本机 ADDON.DAT 投影（若存在）
        if let Some(cfg_dir) = discover_local_config_dir()
            && let Some(chars) = discover_local_character_ids(&cfg_dir)
            && let Some(ch_id) = pick_local_character_id(&chars)
            && let Ok(snap) = FfxivProfileSnapshot::load(&cfg_dir, ch_id)
        {
            let live_out3 = reader.read_frame(&img3, &snap, GeometryCalibration::default(), None);
            println!(
                "[LIVE-STURDY-ADDON] elapsed={:.2}ms window_open={} obs={:?}",
                live_out3.elapsed_ms, live_out3.observation.window_open, live_out3.observation
            );
        }
    }

    // 确认 ROI 默认值合法
    let _ = SynthesisWindowRois::default();
    let _ = ParameterWidgetRois::default();
}

fn read_with_recorded_calibration(
    reader: &SynthesisFrameReader,
    img1: &RgbaImage,
    img2: &RgbaImage,
) -> (vision::FrameReadOutput, vision::FrameReadOutput) {
    let syn_cal = WindowCalibration {
        origin_x: 1193.5,
        origin_y: 69.1,
        eff_scale: 1.5,
        base_width: 476.0,
        base_height: 379.0,
    };
    let param_cal = WindowCalibration {
        origin_x: 548.0,
        origin_y: 1181.2,
        eff_scale: 1.5,
        base_width: 512.0,
        base_height: 44.0,
    };
    (
        reader.read_frame_calibrated(img1, &syn_cal, Some(&param_cal), None),
        reader.read_frame_calibrated(img2, &syn_cal, Some(&param_cal), None),
    )
}

/// 渲染贴近 FF14 宽方体耐久数字（宽长比 ~1.5，支持左侧青/红色低耐久 + 右侧灰白上限）
fn render_ff14_wide_durability(cur: u32, max: u32, cur_fg: Rgba<u8>, scale_pct: u32) -> RgbaImage {
    let gw = (22 * scale_pct / 100).max(12);
    let gh = (15 * scale_pct / 100).max(10);
    let slash_w = (7 * scale_pct / 100).max(5);
    let gap = (4 * scale_pct / 100).max(3);
    let pad = (8 * scale_pct / 100).max(5);
    let thick = (2 * scale_pct / 100).max(2);

    let left = cur.to_string();
    let right = max.to_string();
    let max_fg = Rgba([198, 204, 210, 255]);
    let width_of = |ch: char| -> u32 {
        match ch {
            '1' => (gw * 4 / 10).max(thick + 2),
            '/' => slash_w,
            _ => gw,
        }
    };

    let mut total_w = pad * 2 + gap * 4 + slash_w;
    for ch in left.chars().chain(right.chars()) {
        total_w += width_of(ch) + gap;
    }
    let mut img = RgbaImage::from_pixel(total_w.max(120), gh + pad * 2, Rgba([40, 42, 46, 255]));
    let mut x = pad + gap;
    for ch in left.chars() {
        let cw = width_of(ch);
        draw_stroke_glyph(&mut img, ch, x, pad, cw, gh, thick, cur_fg);
        x += cw + gap;
    }
    x += gap;
    draw_stroke_glyph(&mut img, '/', x, pad, slash_w, gh, thick, max_fg);
    x += slash_w + gap * 2;
    for ch in right.chars() {
        let cw = width_of(ch);
        draw_stroke_glyph(&mut img, ch, x, pad, cw, gh, thick, max_fg);
        x += cw + gap;
    }
    img
}

#[test]
fn low_and_single_digit_durability_ocr_regression() {
    let cyan = Rgba([150, 232, 245, 255]);
    let warn_red = Rgba([242, 92, 82, 255]);

    for scale in [100u32, 150, 200] {
        for (cur, max, color) in [
            (5, 60, warn_red),
            (5, 60, cyan),
            (10, 60, warn_red),
            (10, 60, cyan),
            (15, 60, cyan),
            (11, 60, warn_red),
            (1, 60, warn_red),
            (0, 60, warn_red),
            (5, 35, warn_red),
            (10, 35, cyan),
        ] {
            let img = render_ff14_wide_durability(cur, max, color, scale);
            let (pair, conf) = read_fraction(&img, DigitReadMode::DarkPanel)
                .unwrap_or_else(|| panic!("wide durability {cur}/{max} failed at scale={scale}%"));
            assert_eq!(
                pair,
                ValuePair::new(cur, max),
                "wide durability mismatch for {cur}/{max} at scale={scale}%"
            );
            assert!(conf > 0.50);
        }

        // 标准合成字体同样验证低耐久、含多个 `1` 的进展、低 CP
        for (txt, expected) in [
            ("5 / 60", ValuePair::new(5, 60)),
            ("10 / 60", ValuePair::new(10, 60)),
            ("15 / 60", ValuePair::new(15, 60)),
            ("11 / 60", ValuePair::new(11, 60)),
            ("1115/11250", ValuePair::new(1115, 11250)),
            ("315/11250", ValuePair::new(315, 11250)),
        ] {
            let img = render_synthetic_text(txt, scale);
            let (pair, _) = read_fraction(&img, DigitReadMode::DarkPanel)
                .unwrap_or_else(|| panic!("failed to read {txt} at scale={scale}%"));
            assert_eq!(pair, expected, "text={txt} scale={scale}%");
        }

        for cp in [0u32, 5, 8, 56, 112] {
            let img = render_synthetic_text(&cp.to_string(), scale);
            let (val, _) = read_uint(&img, DigitReadMode::DarkPanel)
                .unwrap_or_else(|| panic!("failed to read CP {cp} at scale={scale}%"));
            assert_eq!(val, cp, "cp={cp} scale={scale}%");
        }
    }
}

/// 辅助函数：把帧内指定矩形区域（模拟拖动游戏内 Synthesis 窗口）整体平移 `(dx, dy)`，原位置填充深色背景
fn shift_window_in_frame(
    src: &RgbaImage,
    orig_x: f32,
    orig_y: f32,
    w: f32,
    h: f32,
    dx: i32,
    dy: i32,
) -> RgbaImage {
    let mut dst = src.clone();
    let (fw, fh) = src.dimensions();
    let sx0 = orig_x.floor().max(0.0) as u32;
    let sy0 = orig_y.floor().max(0.0) as u32;
    let sw = (w.ceil() as u32).min(fw.saturating_sub(sx0));
    let sh = (h.ceil() as u32).min(fh.saturating_sub(sy0));

    // 先将原窗口区域涂抹为暗绿室外背景，防止原位仍被旧先验读到
    for y in sy0..(sy0 + sh) {
        for x in sx0..(sx0 + sw) {
            dst.put_pixel(x, y, Rgba([62, 74, 58, 255]));
        }
    }
    // 再将原制作窗完整贴到平移后的新位置
    for ly in 0..sh {
        for lx in 0..sw {
            let nx = (sx0 + lx) as i32 + dx;
            let ny = (sy0 + ly) as i32 + dy;
            if nx >= 0 && ny >= 0 && (nx as u32) < fw && (ny as u32) < fh {
                let px = *src.get_pixel(sx0 + lx, sy0 + ly);
                dst.put_pixel(nx as u32, ny as u32, px);
            }
        }
    }
    dst
}

#[test]
fn auto_relocation_recovers_shifted_synthesis_window_and_rejects_closed_frame() {
    let p_raw = live_calib_frame(RAW_FRAME_1);
    let p_sturdy = live_calib_frame(STURDY_FRAME);
    if !p_raw.is_file() || !p_sturdy.is_file() {
        eprintln!("跳过自动重定位回归：实机样本帧不存在");
        return;
    }

    let img_raw = image::open(&p_raw).expect("open raw_frame.png").to_rgba8();
    let img_sturdy = image::open(&p_sturdy)
        .expect("open sturdy_frame.png")
        .to_rgba8();

    let syn_cal_raw = WindowCalibration {
        origin_x: 1193.5,
        origin_y: 69.1,
        eff_scale: 1.5,
        base_width: 476.0,
        base_height: 379.0,
    };
    let syn_cal_sturdy = WindowCalibration {
        origin_x: 791.4,
        origin_y: 445.9,
        eff_scale: 1.5,
        base_width: 476.0,
        base_height: 379.0,
    };
    let param_cal = WindowCalibration {
        origin_x: 548.0,
        origin_y: 1181.2,
        eff_scale: 1.5,
        base_width: 512.0,
        base_height: 44.0,
    };

    // 1. 将 raw_frame.png 的制作窗整体平移 (+280, +140)，仍传入旧先验（模拟 ADDON.DAT 尚未落盘）
    let shifted_raw = shift_window_in_frame(
        &img_raw,
        syn_cal_raw.origin_x,
        syn_cal_raw.origin_y,
        476.0 * 1.5,
        379.0 * 1.5,
        280,
        140,
    );
    let reader = SynthesisFrameReader::default().with_max_cp(764);
    // 预热字体缓存后计时
    let _ = reader.read_frame_calibrated(&img_raw, &syn_cal_raw, Some(&param_cal), None);
    reader.reset_live_offset();

    let out_shifted =
        reader.read_frame_calibrated(&shifted_raw, &syn_cal_raw, Some(&param_cal), None);
    println!(
        "[AUTO-RELOCATE raw +280,+140] elapsed={:.2}ms offset=({:+.1},{:+.1}) obs={:?} buff_empty={:?}",
        out_shifted.elapsed_ms,
        out_shifted.relocation_offset.0,
        out_shifted.relocation_offset.1,
        out_shifted.observation,
        out_shifted.buff_panel_empty,
    );
    assert!(out_shifted.observation.window_open);
    assert_eq!(out_shifted.observation.step, Some(2));
    assert_eq!(
        out_shifted.observation.durability,
        Some(ValuePair::new(25, 35))
    );
    assert_eq!(
        out_shifted.observation.progress,
        Some(ValuePair::new(900, 5622))
    );
    assert_eq!(
        out_shifted.observation.quality,
        Some(ValuePair::new(0, 14204))
    );
    assert_eq!(out_shifted.observation.cp, Some(ValuePair::new(758, 764)));
    assert_eq!(
        out_shifted.observation.condition,
        Some(CraftCondition::Normal)
    );
    assert!(
        (out_shifted.relocation_offset.0 - 280.0).abs() <= 14.0
            && (out_shifted.relocation_offset.1 - 140.0).abs() <= 14.0,
        "重定位偏移应接近 (+280, +140)，实际 {:?}",
        out_shifted.relocation_offset
    );
    assert!(out_shifted.synthesis_window_rect.is_some());
    assert_eq!(
        out_shifted.buff_panel_empty,
        Some(false),
        "raw_frame 含有「坚信 5」Buff，面板不应判为空"
    );

    // 下一帧热路径直接命中缓存偏移，无需重搜且极快
    let out_hot = reader.read_frame_calibrated(&shifted_raw, &syn_cal_raw, Some(&param_cal), None);
    println!(
        "[AUTO-RELOCATE hot-path] elapsed={:.2}ms offset=({:+.1},{:+.1})",
        out_hot.elapsed_ms, out_hot.relocation_offset.0, out_hot.relocation_offset.1
    );
    assert!(out_hot.observation.window_open);
    assert_eq!(out_hot.observation.durability, Some(ValuePair::new(25, 35)));
    assert!(out_hot.elapsed_ms < 15.0);

    // 2. 将 sturdy_frame.png 制作窗平移 (+280, +140) 同样 100% 找回并准确读出全部字段 + 结实球态
    let shifted_sturdy = shift_window_in_frame(
        &img_sturdy,
        syn_cal_sturdy.origin_x,
        syn_cal_sturdy.origin_y,
        476.0 * 1.5,
        379.0 * 1.5,
        280,
        140,
    );
    reader.reset_live_offset();
    let out_s =
        reader.read_frame_calibrated(&shifted_sturdy, &syn_cal_sturdy, Some(&param_cal), None);
    println!(
        "[AUTO-RELOCATE sturdy +280,+140] elapsed={:.2}ms offset=({:+.1},{:+.1}) obs={:?}",
        out_s.elapsed_ms, out_s.relocation_offset.0, out_s.relocation_offset.1, out_s.observation
    );
    assert!(out_s.observation.window_open);
    assert_eq!(out_s.observation.step, Some(4));
    assert_eq!(out_s.observation.durability, Some(ValuePair::new(40, 60)));
    assert_eq!(
        out_s.observation.progress,
        Some(ValuePair::new(3465, 11250))
    );
    assert_eq!(out_s.observation.quality, Some(ValuePair::new(0, 31520)));
    assert_eq!(out_s.observation.cp, Some(ValuePair::new(634, 764)));
    assert_eq!(out_s.observation.condition, Some(CraftCondition::Sturdy));

    // 3. 验证刚抓取的实机非制作画面（制作笔记打开、制作窗关闭）不会误触发重定位，且能正确读到 CP=764
    let p_low = live_calib_frame(LOW_DUR_FRAME);
    if p_low.is_file() {
        let img_low = image::open(&p_low)
            .expect("open low_dur_frame.png")
            .to_rgba8();
        reader.reset_live_offset();
        let out_low =
            reader.read_frame_calibrated(&img_low, &syn_cal_sturdy, Some(&param_cal), None);
        println!(
            "[LIVE-CLOSED low_dur_frame] elapsed={:.2}ms window_open={} cp={:?}",
            out_low.elapsed_ms, out_low.observation.window_open, out_low.observation.cp
        );
        assert!(
            !out_low.observation.window_open,
            "仅打开制作笔记时绝不能误把制作笔记当成制作窗"
        );
        assert_eq!(out_low.observation.cp, Some(ValuePair::new(764, 764)));
    }
}

/// 辅助函数：用仓库 CJK 字体渲染中文 + 清晰等宽笔画绘制 FF14 HUD 数字，构造 `_Exp` 下半行测试图
fn render_synthetic_exp_row(text: &str, px_size: f32) -> Option<RgbaImage> {
    use ab_glyph::{Font, FontArc, PxScale, ScaleFont, point};
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let font_path = manifest_dir
        .parent()?
        .parent()?
        .join("assets/HarmonyOS_Sans_SC_Regular.ttf");
    let bytes = std::fs::read(font_path).ok()?;
    let font = FontArc::try_from_vec(bytes).ok()?;
    let scale = PxScale::from(px_size);
    let scaled = font.as_scaled(scale);
    let baseline = scaled.ascent().ceil() + 5.0;

    let mut img = RgbaImage::from_pixel(320, 34, Rgba([52, 48, 44, 255]));
    let fg = Rgba([248, 240, 224, 255]);
    let digit_h = (px_size * 0.78).round() as u32;
    let digit_w = (px_size * 0.62).round() as u32;
    let digit_y = (baseline - digit_h as f32).round().max(2.0) as u32;
    let mut pen_x = 3.0f32;
    for ch in text.chars() {
        if ch == ' ' {
            pen_x += px_size * 0.85;
            continue;
        }
        if ch.is_ascii_digit() {
            let cw = if ch == '1' {
                (digit_w / 3).max(3)
            } else {
                digit_w
            };
            draw_stroke_glyph(
                &mut img,
                ch,
                pen_x.round() as u32,
                digit_y,
                cw,
                digit_h,
                2,
                fg,
            );
            pen_x += cw as f32 + 3.0;
            continue;
        }
        let gid = font.glyph_id(ch);
        let g = gid.with_scale_and_position(scale, point(pen_x, baseline));
        pen_x += scaled.h_advance(gid) + px_size * 0.04;
        if let Some(outlined) = font.outline_glyph(g) {
            let b = outlined.px_bounds();
            let ox = b.min.x.floor() as i32;
            let oy = b.min.y.floor() as i32;
            outlined.draw(|gx, gy, cov| {
                let x = ox + gx as i32;
                let y = oy + gy as i32;
                if x >= 0 && y >= 0 && (x as u32) < img.width() && (y as u32) < img.height() {
                    let dst = img.get_pixel(x as u32, y as u32);
                    let blend = |bg: u8, f: u8| -> u8 {
                        (f32::from(bg) * (1.0 - cov) + f32::from(f) * cov)
                            .round()
                            .clamp(0.0, 255.0) as u8
                    };
                    img.put_pixel(
                        x as u32,
                        y as u32,
                        Rgba([
                            blend(dst[0], fg[0]),
                            blend(dst[1], fg[1]),
                            blend(dst[2], fg[2]),
                            255,
                        ]),
                    );
                }
            });
        }
    }
    Some(img)
}

#[test]
fn exp_bar_reader_recognizes_all_eight_doh_jobs_and_rejects_non_doh() {
    for (idx, job) in DoHJob::ALL.iter().enumerate() {
        let lvl = [1u8, 15, 50, 72, 86, 90, 96, 100][idx];
        let text = format!("{} {}级  经验值 --/--", job.full_name_cn(), lvl);
        let Some(img) = render_synthetic_exp_row(&text, 18.0) else {
            return;
        };
        let res = read_exp_text_row(&img);
        assert_eq!(
            res.job,
            Some(*job),
            "未能准确识别 {} (got {:?}, score={:.3}, second={:.3})",
            job.full_name_cn(),
            res.job,
            res.job_score,
            res.second_score
        );
        assert_eq!(
            res.level,
            Some(lvl),
            "未能准确读出 {} 等级 {} (got {:?})",
            job.full_name_cn(),
            lvl,
            res.level
        );
    }

    // 非生产职业（采集/战斗）必须返回 None，绝不误切生产职业
    for non_doh in [
        "采矿工 100级",
        "园艺工 100级",
        "捕鱼人 100级",
        "白魔法师 100级",
        "暗黑骑士 100级",
        "武士 100级",
    ] {
        if let Some(img) = render_synthetic_exp_row(non_doh, 16.0) {
            let res = read_exp_text_row(&img);
            assert_eq!(
                res.job, None,
                "非生产职业 '{non_doh}' 不应误识别为生产职业: got {:?} (score={:.3}, second={:.3})",
                res.job, res.job_score, res.second_score
            );
        }
    }
}

#[test]
fn exp_bar_reader_real_frames_regression_100_percent_wvr_lv100() {
    let reader = ExpBarReader::default();
    let exp_cal_recorded = WindowCalibration {
        origin_x: 633.1,
        origin_y: 1259.6,
        eff_scale: 1.35, // 0.9 * 1.5 (UiHighScale=1)
        base_width: 486.0,
        base_height: 44.0,
    };

    let local_snap = discover_local_config_dir().and_then(|cfg_dir| {
        let chars = discover_local_character_ids(&cfg_dir)?;
        let ch_id = pick_local_character_id(&chars)?;
        FfxivProfileSnapshot::load(&cfg_dir, ch_id).ok()
    });

    for (name, path) in [
        ("raw_frame.png", RAW_FRAME_1),
        ("sturdy_frame.png", STURDY_FRAME),
        ("diag_ffxiv.png", DIAG_FRAME),
    ] {
        let p = live_calib_frame(path);
        if !p.is_file() {
            eprintln!("跳过 _Exp 真帧回归：样本 {name} 不存在");
            continue;
        }
        let img = image::open(&p).expect("open real frame").to_rgba8();
        let res = reader.read_calibrated(&img, &exp_cal_recorded);
        println!(
            "[EXP-REAL {name}] job={:?} level={:?} score={:.3} (2nd={:.3}) lvl_conf={:.2} elapsed={:.2}ms",
            res.job,
            res.level,
            res.job_score,
            res.second_score,
            res.level_confidence,
            res.elapsed_ms
        );
        assert_eq!(
            res.job,
            Some(DoHJob::Wvr),
            "{name} 必须识别为裁衣匠 (Wvr)，实际 {res:?}"
        );
        assert_eq!(
            res.level,
            Some(100),
            "{name} 必须识别出等级 100，实际 {res:?}"
        );

        if let Some(ref snap) = local_snap {
            let live_res = reader.read_frame(&img, snap, GeometryCalibration::default());
            assert_eq!(live_res.job, Some(DoHJob::Wvr), "{name} via ADDON.DAT");
            assert_eq!(live_res.level, Some(100), "{name} via ADDON.DAT");
        }
    }
}

#[test]
fn character_stats_reader_real_frames_regression() {
    let reader = CharacterStatsReader::default();
    let char_cal_recorded = WindowCalibration {
        origin_x: 484.1,
        origin_y: 53.4,
        eff_scale: 1.5,
        base_width: 736.0,
        base_height: 622.0,
    };

    let local_snap = discover_local_config_dir().and_then(|cfg_dir| {
        let chars = discover_local_character_ids(&cfg_dir)?;
        let ch_id = pick_local_character_id(&chars)?;
        FfxivProfileSnapshot::load(&cfg_dir, ch_id).ok()
    });

    // 1. raw_frame.png（角色「状态参数」页完整开启）：必须 100% 精准读出 5634 / 5629 / 764
    let p_raw = live_calib_frame(RAW_FRAME_1);
    if p_raw.is_file() {
        let img_raw = image::open(&p_raw).expect("open raw_frame.png").to_rgba8();
        let res = reader.read_calibrated(&img_raw, &char_cal_recorded);
        println!(
            "[CHAR-REAL raw_frame.png] open={} craft={:?} ctrl={:?} cp={:?} conf={:.2} elapsed={:.2}ms",
            res.window_open,
            res.craftsmanship,
            res.control,
            res.max_cp,
            res.confidence,
            res.elapsed_ms
        );
        assert!(
            res.window_open,
            "raw_frame.png 角色状态参数页已打开，必须返回 window_open=true"
        );
        assert_eq!(res.craftsmanship, Some(5634));
        assert_eq!(res.control, Some(5629));
        assert_eq!(res.max_cp, Some(764));

        if let Some(ref snap) = local_snap {
            let live_res = reader.read_frame(&img_raw, snap, GeometryCalibration::default());
            assert!(live_res.window_open);
            assert_eq!(live_res.craftsmanship, Some(5634));
            assert_eq!(live_res.control, Some(5629));
            assert_eq!(live_res.max_cp, Some(764));
        }
    }

    // 2. diag_ffxiv.png（角色页未打开，仅打开制作笔记）：必须安全返回 window_open=false 且不输出假三围
    let p_diag = live_calib_frame(DIAG_FRAME);
    if p_diag.is_file() {
        let img_diag = image::open(&p_diag)
            .expect("open diag_ffxiv.png")
            .to_rgba8();
        let res_diag = reader.read_calibrated(&img_diag, &char_cal_recorded);
        println!(
            "[CHAR-REAL diag_ffxiv.png] open={} craft={:?} ctrl={:?} cp={:?} elapsed={:.2}ms",
            res_diag.window_open,
            res_diag.craftsmanship,
            res_diag.control,
            res_diag.max_cp,
            res_diag.elapsed_ms
        );
        assert!(
            !res_diag.window_open,
            "diag_ffxiv.png 未打开角色页，必须安全返回 window_open=false: {res_diag:?}"
        );
        assert!(res_diag.craftsmanship.is_none());
        assert!(res_diag.control.is_none());
        assert!(res_diag.max_cp.is_none());
    }
}

#[test]
fn buff_reader_real_frames_regression_and_latency() {
    let reader = SynthesisFrameReader::default()
        .with_max_cp(764)
        .with_auto_relocate(true);
    let param_cal = WindowCalibration {
        origin_x: 548.0,
        origin_y: 1181.2,
        eff_scale: 1.5,
        base_width: 512.0,
        base_height: 44.0,
    };
    let mk_syn_cal = |ox: f32, oy: f32| WindowCalibration {
        origin_x: ox,
        origin_y: oy,
        eff_scale: 1.5,
        base_width: 476.0,
        base_height: 379.0,
    };

    // 预热模板库（OnceLock 首次构建字体光栅模板后稳态每帧 < 3ms）
    let raw1_path = live_calib_frame(RAW_FRAME_1);
    if raw1_path.is_file() {
        let warm = image::open(&raw1_path).expect("open raw_frame").to_rgba8();
        let _ =
            reader.read_frame_calibrated(&warm, &mk_syn_cal(1193.5, 69.1), Some(&param_cal), None);
    }

    // 1. veneration_loop_ffxiv.png：内静 10 + 崇敬 3 + 掌握 6（安定球、工次 41）
    //    故意传入偏移 (+75, -46) 的旧先验验证 auto_relocate=true + 分割线精对准全程稳定，不依赖宿主机实时 ADDON.DAT
    let ven_path = live_calib_frame(VENERATION_LOOP_FRAME);
    if ven_path.is_file() {
        reader.reset_live_offset();
        let img = image::open(&ven_path)
            .expect("open veneration_loop_ffxiv.png")
            .to_rgba8();
        let out =
            reader.read_frame_calibrated(&img, &mk_syn_cal(1478.5, 246.1), Some(&param_cal), None);
        assert!(out.observation.window_open);
        assert_eq!(out.observation.step, Some(41));
        assert_eq!(out.observation.durability, Some(ValuePair::new(55, 60)));
        assert_eq!(out.observation.progress, Some(ValuePair::new(3937, 11250)));
        assert_eq!(out.observation.quality, Some(ValuePair::new(10596, 31520)));
        assert_eq!(out.observation.condition, Some(CraftCondition::Centered));
        let buffs = out
            .observation
            .observed_buffs
            .as_ref()
            .expect("veneration_loop_ffxiv must read observed_buffs");
        assert!(buffs.is_high_confidence(), "buffs={buffs:?}");
        assert_eq!(buffs.inner_quiet, 10, "应精确读出内静 10 层");
        assert_eq!(buffs.veneration, 3, "应精确读出崇敬 3 回合");
        assert_eq!(buffs.manipulation, 6, "应精确读出掌握 6 回合");
        assert_eq!(buffs.innovation, 0);
        assert_eq!(buffs.waste_not, 0);
        assert_eq!(buffs.muscle_memory, 0);
        assert_eq!(buffs.slots.len(), 3);
        assert!(
            buffs.elapsed_ms < 5.0,
            "单帧 3 槽 Buff 直读耗时过高: {:.2}ms",
            buffs.elapsed_ms
        );
    }

    // 2. raw_frame.png：坚信 5
    if raw1_path.is_file() {
        reader.reset_live_offset();
        let img = image::open(&raw1_path)
            .expect("open raw_frame.png")
            .to_rgba8();
        let out =
            reader.read_frame_calibrated(&img, &mk_syn_cal(1193.5, 69.1), Some(&param_cal), None);
        let buffs = out
            .observation
            .observed_buffs
            .as_ref()
            .expect("raw_frame must read observed_buffs");
        assert!(buffs.is_high_confidence(), "buffs={buffs:?}");
        assert_eq!(buffs.muscle_memory, 5, "raw_frame 应精确读出坚信 5");
        assert_eq!(buffs.veneration, 0);
        assert_eq!(buffs.manipulation, 0);
        assert_eq!(buffs.slots.len(), 1);
    }

    // 3. raw_frame_2.png：坚信 3 + 掌握 7 + 崇敬 4
    let raw2_path = live_calib_frame(RAW_FRAME_2);
    if raw2_path.is_file() {
        reader.reset_live_offset();
        let img = image::open(&raw2_path)
            .expect("open raw_frame_2.png")
            .to_rgba8();
        let out =
            reader.read_frame_calibrated(&img, &mk_syn_cal(1193.5, 69.1), Some(&param_cal), None);
        let buffs = out
            .observation
            .observed_buffs
            .as_ref()
            .expect("raw_frame_2 must read observed_buffs");
        assert!(buffs.is_high_confidence(), "buffs={buffs:?}");
        assert_eq!(buffs.muscle_memory, 3);
        assert_eq!(buffs.manipulation, 7);
        assert_eq!(buffs.veneration, 4);
        assert_eq!(buffs.slots.len(), 3);
    }

    // 4. sturdy_frame.png：崇敬 4
    let sturdy_path = live_calib_frame(STURDY_FRAME);
    if sturdy_path.is_file() {
        reader.reset_live_offset();
        let img = image::open(&sturdy_path)
            .expect("open sturdy_frame.png")
            .to_rgba8();
        let out =
            reader.read_frame_calibrated(&img, &mk_syn_cal(795.5, 446.1), Some(&param_cal), None);
        let buffs = out
            .observation
            .observed_buffs
            .as_ref()
            .expect("sturdy_frame must read observed_buffs");
        assert!(buffs.is_high_confidence(), "buffs={buffs:?}");
        assert_eq!(buffs.veneration, 4, "sturdy_frame 应精确读出崇敬 4");
        assert_eq!(buffs.slots.len(), 1);
    }
}

#[test]
fn buff_reader_synthetic_empty_panel_and_multi_row_oneshot_buffs() {
    let syn_cal = WindowCalibration {
        origin_x: 0.0,
        origin_y: 0.0,
        eff_scale: 1.5,
        base_width: 476.0,
        base_height: 379.0,
    };
    let w = (syn_cal.base_width * syn_cal.eff_scale).round() as u32;
    let h = (syn_cal.base_height * syn_cal.eff_scale).round() as u32;
    let buff_reader = SynthesisBuffReader;

    // 1. 纯深灰空 Buff 面板：必须返回高置信空 Buff 快照（与 window_open=false 的 None 严格区分）
    let empty_img = RgbaImage::from_pixel(w, h, Rgba([28, 28, 30, 255]));
    let empty_res = buff_reader
        .read_calibrated(&empty_img, &syn_cal)
        .expect("empty panel must return Some(empty)");
    assert!(empty_res.is_empty());
    assert!(empty_res.is_high_confidence());

    // 2. 多行合成 Buff 面板（覆盖 4/5 字一次性无数字 Buff 与多行排布）
    let mut img = RgbaImage::from_pixel(w, h, Rgba([28, 28, 30, 255]));
    let test_slots: &[(u8, u8, CraftingBuffKind, Option<&str>)] = &[
        (0, 0, CraftingBuffKind::Innovation, Some("4")),
        (0, 1, CraftingBuffKind::WasteNot2, Some("8")),
        (0, 2, CraftingBuffKind::GreatStrides, Some("3")),
        (1, 0, CraftingBuffKind::HeartAndSoul, None),
        (1, 1, CraftingBuffKind::TrainedPerfection, None),
        (1, 2, CraftingBuffKind::Expedience, None),
    ];

    let mut rendered_any = false;
    for &(row, col, kind, digit_opt) in test_slots {
        let Some(name_patch) =
            render_cjk_condition_text(kind.label_cn(), 16.0, Rgba([238, 238, 240, 255]))
        else {
            // 无系统 CJK 字体环境下跳过模板渲染断言
            return;
        };
        rendered_any = true;
        let layout = BuffSlotLayout::default_at(row, col);

        // 画模拟彩色 Buff 图标块
        let ir = syn_cal.to_clamped_pixel_rect(layout.icon_rect, w, h);
        for y in (ir.y as u32 + 2)..((ir.y + ir.height) as u32).saturating_sub(2) {
            for x in (ir.x as u32 + 2)..((ir.x + ir.width) as u32).saturating_sub(2) {
                img.put_pixel(x, y, Rgba([60, 165, 210, 255]));
            }
        }

        // 紧致裁剪字形包围盒后贴到中文 Buff 名称区，避免 padding 导致底部被裁切
        let mut p_min_x = name_patch.width();
        let mut p_max_x = 0u32;
        let mut p_min_y = name_patch.height();
        let mut p_max_y = 0u32;
        for py in 0..name_patch.height() {
            for px in 0..name_patch.width() {
                if name_patch.get_pixel(px, py)[0] > 60 {
                    p_min_x = p_min_x.min(px);
                    p_max_x = p_max_x.max(px);
                    p_min_y = p_min_y.min(py);
                    p_max_y = p_max_y.max(py);
                }
            }
        }
        let nr = syn_cal.to_clamped_pixel_rect(layout.name_rect, w, h);
        if p_min_x <= p_max_x && p_min_y <= p_max_y {
            let cw = (p_max_x - p_min_x + 1).min((nr.width as u32).saturating_sub(2));
            let ch = (p_max_y - p_min_y + 1).min((nr.height as u32).saturating_sub(2));
            for dy in 0..ch {
                for dx in 0..cw {
                    let p = *name_patch.get_pixel(p_min_x + dx, p_min_y + dy);
                    if p[0] > 60 {
                        img.put_pixel(nr.x as u32 + 2 + dx, nr.y as u32 + 2 + dy, p);
                    }
                }
            }
        }

        // 若有数字，贴在下方 duration_rect
        if let Some(d_str) = digit_opt {
            let dr = syn_cal.to_clamped_pixel_rect(layout.duration_rect, w, h);
            let d_img = render_synthetic_text(d_str, 80);
            for py in 0..d_img.height().min(dr.height as u32) {
                for px in 0..d_img.width().min(dr.width as u32) {
                    let p = *d_img.get_pixel(px, py);
                    if p[0] > 80 {
                        img.put_pixel(
                            dr.x as u32 + px,
                            dr.y as u32 + py,
                            Rgba([218, 198, 148, 255]),
                        );
                    }
                }
            }
        }
    }

    if rendered_any {
        let read = buff_reader
            .read_calibrated(&img, &syn_cal)
            .expect("synthetic multi-row buffs");
        assert!(read.is_high_confidence(), "read={read:?}");
        assert_eq!(read.innovation, 4);
        assert_eq!(read.waste_not, 8);
        assert_eq!(read.great_strides, 3);
        assert!(read.heart_and_soul_active);
        assert!(read.trained_perfection_active);
        assert!(read.expedience);
        assert_eq!(read.slots.len(), 6);
    }

    // 3. 专家 0 步技专测：「快速改革」赋予的「改革 1」+「专心致志」无数字 Buff 不得被过滤或丢弃
    let mut img_qi = RgbaImage::from_pixel(w, h, Rgba([28, 28, 30, 255]));
    let qi_slots: &[(u8, u8, CraftingBuffKind, Option<&str>)] = &[
        (0, 0, CraftingBuffKind::Innovation, Some("1")),
        (0, 1, CraftingBuffKind::HeartAndSoul, None),
    ];
    for &(row, col, kind, digit_opt) in qi_slots {
        let Some(name_patch) =
            render_cjk_condition_text(kind.label_cn(), 16.0, Rgba([238, 238, 240, 255]))
        else {
            return;
        };
        let layout = BuffSlotLayout::default_at(row, col);
        let ir = syn_cal.to_clamped_pixel_rect(layout.icon_rect, w, h);
        for y in (ir.y as u32 + 2)..((ir.y + ir.height) as u32).saturating_sub(2) {
            for x in (ir.x as u32 + 2)..((ir.x + ir.width) as u32).saturating_sub(2) {
                img_qi.put_pixel(x, y, Rgba([60, 165, 210, 255]));
            }
        }
        let mut p_min_x = name_patch.width();
        let mut p_max_x = 0u32;
        let mut p_min_y = name_patch.height();
        let mut p_max_y = 0u32;
        for py in 0..name_patch.height() {
            for px in 0..name_patch.width() {
                if name_patch.get_pixel(px, py)[0] > 60 {
                    p_min_x = p_min_x.min(px);
                    p_max_x = p_max_x.max(px);
                    p_min_y = p_min_y.min(py);
                    p_max_y = p_max_y.max(py);
                }
            }
        }
        let nr = syn_cal.to_clamped_pixel_rect(layout.name_rect, w, h);
        if p_min_x <= p_max_x && p_min_y <= p_max_y {
            let cw = (p_max_x - p_min_x + 1).min((nr.width as u32).saturating_sub(2));
            let ch = (p_max_y - p_min_y + 1).min((nr.height as u32).saturating_sub(2));
            for dy in 0..ch {
                for dx in 0..cw {
                    let p = *name_patch.get_pixel(p_min_x + dx, p_min_y + dy);
                    if p[0] > 60 {
                        img_qi.put_pixel(nr.x as u32 + 2 + dx, nr.y as u32 + 2 + dy, p);
                    }
                }
            }
        }
        if let Some(d_str) = digit_opt {
            let dr = syn_cal.to_clamped_pixel_rect(layout.duration_rect, w, h);
            let d_img = render_synthetic_text(d_str, 80);
            for py in 0..d_img.height().min(dr.height as u32) {
                for px in 0..d_img.width().min(dr.width as u32) {
                    let p = *d_img.get_pixel(px, py);
                    if p[0] > 80 {
                        img_qi.put_pixel(
                            dr.x as u32 + px,
                            dr.y as u32 + py,
                            Rgba([218, 198, 148, 255]),
                        );
                    }
                }
            }
        }
    }
    if rendered_any {
        let read_qi = buff_reader
            .read_calibrated(&img_qi, &syn_cal)
            .expect("synthetic QuickInnovation=1 + HeartAndSoul");
        assert!(read_qi.is_high_confidence(), "read_qi={read_qi:?}");
        assert_eq!(read_qi.innovation, 1, "改革 1 必须精确读出且不被过滤");
        assert!(
            read_qi.heart_and_soul_active,
            "专心致志无数字 Buff 必须精确识别"
        );
    }
}

#[test]
fn divider_fine_alignment_and_normal_hq_layout_regression() {
    let p_raw = live_calib_frame(RAW_FRAME_1);
    let p_raw2 = live_calib_frame(RAW_FRAME_2);
    let p_sturdy = live_calib_frame(STURDY_FRAME);
    let p_ven = live_calib_frame(VENERATION_LOOP_FRAME);
    let p_normal = live_calib_frame(TRIAL_SYNTH_FRAME);
    if !p_raw.is_file() || !p_sturdy.is_file() || !p_ven.is_file() {
        eprintln!("跳过水平分割线 1px 精对准回归：实机样本帧缺失");
        return;
    }

    let img_raw = image::open(&p_raw).expect("open raw_frame.png").to_rgba8();
    let img_raw2 = image::open(&p_raw2)
        .expect("open raw_frame_2.png")
        .to_rgba8();
    let img_sturdy = image::open(&p_sturdy)
        .expect("open sturdy_frame.png")
        .to_rgba8();
    let img_ven = image::open(&p_ven)
        .expect("open veneration_loop_ffxiv.png")
        .to_rgba8();

    let param_cal = WindowCalibration {
        origin_x: 548.0,
        origin_y: 1181.2,
        eff_scale: 1.5,
        base_width: 512.0,
        base_height: 44.0,
    };

    // 1. 针对所有真实样本（含 b1=1 TopCenter 收藏品、b1=4 Center 普通 HQ、制作模拟器）做 ±15px 8方向人为偏移测试
    let perturbations: &[(f32, f32)] = &[
        (0.0, 0.0),
        (0.0, -15.0),
        (0.0, 15.0),
        (-15.0, 0.0),
        (15.0, 0.0),
        (-15.0, -15.0),
        (15.0, -15.0),
        (-15.0, 15.0),
        (15.0, 15.0),
    ];

    struct FrameTruth<'a> {
        name: &'static str,
        img: &'a RgbaImage,
        true_ox: f32,
        true_oy: f32,
        step: u16,
        dur: ValuePair,
        prog: ValuePair,
        qual: ValuePair,
        cond: CraftCondition,
        expect_normal_hq_offset: bool,
        expected_buff_slots: usize,
    }

    let img_normal_opt = p_normal.is_file().then(|| {
        image::open(p_normal)
            .expect("open trial_synth_frame.png")
            .to_rgba8()
    });

    let mut cases = vec![
        FrameTruth {
            name: "raw_frame (b1=1 collectable)",
            img: &img_raw,
            true_ox: 1193.5,
            true_oy: 69.1,
            step: 2,
            dur: ValuePair::new(25, 35),
            prog: ValuePair::new(900, 5622),
            qual: ValuePair::new(0, 14204),
            cond: CraftCondition::Normal,
            expect_normal_hq_offset: false,
            expected_buff_slots: 1,
        },
        FrameTruth {
            name: "raw_frame_2 (b1=1 collectable)",
            img: &img_raw2,
            true_ox: 1193.5,
            true_oy: 69.1,
            step: 4,
            dur: ValuePair::new(30, 35),
            prog: ValuePair::new(900, 5622),
            qual: ValuePair::new(0, 14204),
            cond: CraftCondition::Normal,
            expect_normal_hq_offset: false,
            expected_buff_slots: 3,
        },
        FrameTruth {
            name: "sturdy_frame (moved collectable)",
            img: &img_sturdy,
            true_ox: 795.5,
            true_oy: 446.1,
            step: 4,
            dur: ValuePair::new(40, 60),
            prog: ValuePair::new(3465, 11250),
            qual: ValuePair::new(0, 31520),
            cond: CraftCondition::Sturdy,
            expect_normal_hq_offset: false,
            expected_buff_slots: 1,
        },
        FrameTruth {
            name: "veneration_loop (trial collectable)",
            img: &img_ven,
            true_ox: 1403.5,
            true_oy: 292.1,
            step: 41,
            dur: ValuePair::new(55, 60),
            prog: ValuePair::new(3937, 11250),
            qual: ValuePair::new(10596, 31520),
            cond: CraftCondition::Centered,
            expect_normal_hq_offset: false,
            expected_buff_slots: 3,
        },
    ];
    if let Some(ref img_normal) = img_normal_opt {
        cases.push(FrameTruth {
            name: "trial_synth_frame (b1=4 normal HQ)",
            img: img_normal,
            true_ox: 1478.5,
            true_oy: 246.1,
            step: 10,
            dur: ValuePair::new(20, 35),
            prog: ValuePair::new(4842, 5622),
            qual: ValuePair::new(2006, 14204),
            cond: CraftCondition::Normal,
            expect_normal_hq_offset: true,
            expected_buff_slots: 4,
        });
    }

    let default_rois = SynthesisWindowRois::default();
    let normal_hq_rois = default_rois.with_normal_hq_offset();

    for case in &cases {
        for &(dx, dy) in perturbations {
            let reader = SynthesisFrameReader::default().with_max_cp(764);
            let perturbed_cal = WindowCalibration {
                origin_x: case.true_ox + dx,
                origin_y: case.true_oy + dy,
                eff_scale: 1.5,
                base_width: 476.0,
                base_height: 379.0,
            };
            let out =
                reader.read_frame_calibrated(case.img, &perturbed_cal, Some(&param_cal), None);
            assert!(
                out.observation.window_open,
                "{} perturb=({dx:+.0},{dy:+.0}): window_open=false",
                case.name
            );
            let locked = out
                .synthesis_window_rect
                .expect("locked synthesis_window_rect");
            assert!(
                (locked.x - case.true_ox).abs() <= 1.5 && (locked.y - case.true_oy).abs() <= 1.5,
                "{} perturb=({dx:+.0},{dy:+.0}): 精对准残差超标 locked=({:.2},{:.2}) expected=({:.2},{:.2})",
                case.name,
                locked.x,
                locked.y,
                case.true_ox,
                case.true_oy
            );
            assert_eq!(
                out.observation.step,
                Some(case.step),
                "{} perturb=({dx:+.0},{dy:+.0}) step",
                case.name
            );
            assert_eq!(
                out.observation.durability,
                Some(case.dur),
                "{} perturb=({dx:+.0},{dy:+.0}) durability",
                case.name
            );
            assert_eq!(
                out.observation.progress,
                Some(case.prog),
                "{} perturb=({dx:+.0},{dy:+.0}) progress",
                case.name
            );
            assert_eq!(
                out.observation.quality,
                Some(case.qual),
                "{} perturb=({dx:+.0},{dy:+.0}) quality",
                case.name
            );
            assert_eq!(
                out.observation.condition,
                Some(case.cond),
                "{} perturb=({dx:+.0},{dy:+.0}) condition",
                case.name
            );
            let expected_rois = if case.expect_normal_hq_offset {
                normal_hq_rois
            } else {
                default_rois
            };
            assert_eq!(
                out.effective_rois, expected_rois,
                "{} perturb=({dx:+.0},{dy:+.0}) effective_rois",
                case.name
            );
            let buffs = out
                .observation
                .observed_buffs
                .as_ref()
                .expect("observed_buffs must be present");
            assert!(
                buffs.is_high_confidence(),
                "{} perturb=({dx:+.0},{dy:+.0}) buffs={buffs:?}",
                case.name
            );
            assert_eq!(
                buffs.slots.len(),
                case.expected_buff_slots,
                "{} perturb=({dx:+.0},{dy:+.0}) buffs={buffs:?}",
                case.name
            );
        }
        println!(
            "[ALIGN-OK] {} passed all 9 ±15px perturbations (<=1.5px lock)",
            case.name
        );
    }

    // 2. 验证普通 HQ 配方（乳齿象革）大位移 (+280, +140) 整帧重定位同样 ≤ 1.5px 锁定且 100% 读准
    if let Some(ref img_normal) = img_normal_opt {
        let base_cal = WindowCalibration {
            origin_x: 1478.5,
            origin_y: 246.1,
            eff_scale: 1.5,
            base_width: 476.0,
            base_height: 379.0,
        };
        let shifted = shift_window_in_frame(
            img_normal,
            base_cal.origin_x,
            base_cal.origin_y,
            476.0 * 1.5,
            379.0 * 1.5,
            280,
            140,
        );
        let reader = SynthesisFrameReader::default().with_max_cp(764);
        let out = reader.read_frame_calibrated(&shifted, &base_cal, Some(&param_cal), None);
        println!(
            "[RELOCATE NORMAL-HQ +280,+140] elapsed={:.2}ms offset=({:+.2},{:+.2}) obs={:?}",
            out.elapsed_ms, out.relocation_offset.0, out.relocation_offset.1, out.observation
        );
        assert!(out.observation.window_open);
        assert!(
            (out.relocation_offset.0 - 280.0).abs() <= 1.5
                && (out.relocation_offset.1 - 140.0).abs() <= 1.5,
            "重定位+分割线精对准后误差应 <= 1.5px，实际 {:?}",
            out.relocation_offset
        );
        assert_eq!(out.observation.step, Some(10));
        assert_eq!(out.observation.durability, Some(ValuePair::new(20, 35)));
        assert_eq!(out.observation.progress, Some(ValuePair::new(4842, 5622)));
        assert_eq!(out.observation.quality, Some(ValuePair::new(2006, 14204)));
        assert_eq!(out.observation.condition, Some(CraftCondition::Normal));
        assert_eq!(out.effective_rois, normal_hq_rois);
        let buffs = out.observation.observed_buffs.as_ref().expect("buffs");
        assert_eq!(buffs.inner_quiet, 4);
        assert_eq!(buffs.manipulation, 1);
        assert_eq!(buffs.innovation, 3);
        assert_eq!(buffs.waste_not, 3);
    }

    // 3. 验证跨窗位/大位移先验（模拟 b1=4 旧先验 (1478.5, 246.1) 与横向拖动 111px 先验 (1292.5, 306.2)）
    //    在 auto_relocate=true 下对 veneration_loop_ffxiv.png 与 trial_synth_frame.png 均 ≤ 1.5px 锁定，
    //    不依赖宿主机实时可变的 ADDON.DAT 窗口位置。
    for &(label, prior_ox, prior_oy) in &[
        ("b1=4 prior (-75,+46)", 1478.5_f32, 246.1_f32),
        ("dragged-X prior (+111,-14)", 1292.5_f32, 306.2_f32),
    ] {
        let prior_cal = WindowCalibration {
            origin_x: prior_ox,
            origin_y: prior_oy,
            eff_scale: 1.5,
            base_width: 476.0,
            base_height: 379.0,
        };
        let reader = SynthesisFrameReader::default()
            .with_max_cp(764)
            .with_auto_relocate(true);
        let out_ven = reader.read_frame_calibrated(&img_ven, &prior_cal, Some(&param_cal), None);
        let locked_ven = out_ven
            .synthesis_window_rect
            .expect("veneration locked rect");
        println!(
            "[{label} -> veneration_loop] locked=({:.2},{:.2}) offset=({:+.2},{:+.2}) obs={:?}",
            locked_ven.x,
            locked_ven.y,
            out_ven.relocation_offset.0,
            out_ven.relocation_offset.1,
            out_ven.observation
        );
        assert!(
            (locked_ven.x - 1403.5).abs() <= 1.5 && (locked_ven.y - 292.1).abs() <= 1.5,
            "{label}: locked=({:.2},{:.2}) expected=(1403.5,292.1)",
            locked_ven.x,
            locked_ven.y
        );
        assert_eq!(out_ven.observation.step, Some(41));
        assert_eq!(out_ven.observation.durability, Some(ValuePair::new(55, 60)));
        assert_eq!(
            out_ven.observation.progress,
            Some(ValuePair::new(3937, 11250))
        );
        assert_eq!(
            out_ven.observation.quality,
            Some(ValuePair::new(10596, 31520))
        );
        assert_eq!(
            out_ven.observation.condition,
            Some(CraftCondition::Centered)
        );
        let ven_buffs = out_ven
            .observation
            .observed_buffs
            .as_ref()
            .expect("veneration buffs");
        assert!(ven_buffs.is_high_confidence(), "ven_buffs={ven_buffs:?}");
        assert_eq!(ven_buffs.inner_quiet, 10);
        assert_eq!(ven_buffs.veneration, 3);
        assert_eq!(ven_buffs.manipulation, 6);

        if let Some(ref img_normal) = img_normal_opt {
            reader.reset_live_offset();
            let out_nor =
                reader.read_frame_calibrated(img_normal, &prior_cal, Some(&param_cal), None);
            let locked_nor = out_nor
                .synthesis_window_rect
                .expect("normal hq locked rect");
            println!(
                "[{label} -> trial_synth_frame] locked=({:.2},{:.2}) offset=({:+.2},{:+.2}) obs={:?}",
                locked_nor.x,
                locked_nor.y,
                out_nor.relocation_offset.0,
                out_nor.relocation_offset.1,
                out_nor.observation
            );
            assert!(
                (locked_nor.x - 1478.5).abs() <= 1.5 && (locked_nor.y - 246.1).abs() <= 1.5,
                "{label}: locked=({:.2},{:.2}) expected=(1478.5,246.1)",
                locked_nor.x,
                locked_nor.y
            );
            assert_eq!(out_nor.observation.step, Some(10));
            assert_eq!(out_nor.observation.durability, Some(ValuePair::new(20, 35)));
            assert_eq!(
                out_nor.observation.progress,
                Some(ValuePair::new(4842, 5622))
            );
            assert_eq!(
                out_nor.observation.quality,
                Some(ValuePair::new(2006, 14204))
            );
            assert_eq!(out_nor.effective_rois, normal_hq_rois);
        }
    }
}

#[test]
fn hotbar_gcd_detector_real_frames_and_low_cp_regression() {
    use craft_sim::{DoHJob, ExpertAction as Action};
    use ffprofile::PixelRect;
    use vision::{HotbarGcdConfig, HotbarGcdDetector, HotbarGcdSlot, SkillDispatchTable};

    // 1. 优先尝试使用本机配置生成的真实热键栏投影检验 3 张全尺寸真帧（raw_frame / sturdy_frame / veneration_loop_ffxiv）
    let local_snap = discover_local_config_dir().and_then(|cfg_dir| {
        let chars = discover_local_character_ids(&cfg_dir)?;
        let ch_id = pick_local_character_id(&chars)?;
        FfxivProfileSnapshot::load(&cfg_dir, ch_id).ok()
    });

    if let Some(ref snap) = local_snap {
        let frames: &[(&str, &str, u32)] = &[
            ("raw_frame.png", RAW_FRAME_1, 758),
            ("sturdy_frame.png", STURDY_FRAME, 616),
            ("veneration_loop_ffxiv.png", VENERATION_LOOP_FRAME, 337),
        ];
        for &(name, path_str, cp) in frames {
            let p = live_calib_frame(path_str);
            if !p.is_file() {
                continue;
            }
            let img = image::open(&p).expect("open real frame").to_rgba8();
            let table = SkillDispatchTable::build(
                DoHJob::Wvr,
                snap,
                img.dimensions(),
                GeometryCalibration::default(),
            );
            let mut detector = HotbarGcdDetector::from_dispatch_table(&table);
            if detector.slot_count() < 3 {
                continue;
            }

            // 亮态空闲帧：首帧采样基线、次帧确认空闲 gcd_active = false
            let r0 = detector.observe_frame(&img, Some(cp));
            assert!(!r0.gcd_active, "{name} 首帧不得误判 GCD: {r0:?}");
            let r1 = detector.observe_frame(&img, Some(cp));
            assert!(r1.baseline_ready, "{name} 应具备足够基线槽位: {r1:?}");
            assert!(!r1.gcd_active, "{name} 正常亮态必须判为空闲: {r1:?}");
            assert!(
                r1.elapsed_ms < 2.0,
                "{name} 热键栏 GCD 检测耗时过高: {:.2}ms",
                r1.elapsed_ms
            );

            // 模拟 GCD 压暗 45%（将监控热键栏槽位亮度乘 0.55）-> 必须触发 gcd_active = true
            let mut dimmed = img.clone();
            let (fw, fh) = dimmed.dimensions();
            for slot in detector.slots() {
                let x0 = slot.rect.x.floor().clamp(0.0, fw as f32) as u32;
                let x1 = (slot.rect.x + slot.rect.width).ceil().clamp(0.0, fw as f32) as u32;
                let y0 = slot.rect.y.floor().clamp(0.0, fh as f32) as u32;
                let y1 = (slot.rect.y + slot.rect.height)
                    .ceil()
                    .clamp(0.0, fh as f32) as u32;
                for y in y0..y1 {
                    for x in x0..x1 {
                        let px = dimmed.get_pixel_mut(x, y);
                        px[0] = (f32::from(px[0]) * 0.55).round() as u8;
                        px[1] = (f32::from(px[1]) * 0.55).round() as u8;
                        px[2] = (f32::from(px[2]) * 0.55).round() as u8;
                    }
                }
            }
            let r_dim = detector.observe_frame(&dimmed, Some(cp));
            assert!(
                r_dim.gcd_active,
                "{name} 模拟 GCD 压暗 45% 必须触发 gcd_active=true: {r_dim:?}"
            );
            assert!(
                r_dim.dimmed_ratio >= 0.60,
                "{name} dimmed_ratio={}",
                r_dim.dimmed_ratio
            );
            assert!(
                r_dim.median_v_ratio < 0.72,
                "{name} median_v_ratio={}",
                r_dim.median_v_ratio
            );

            // 模拟低 CP (cp=2)：将所有 cp_cost > 2 的技能格压暗 50%（缺蓝置灰），0 CP 技能保持原亮态 -> 绝不能误判 GCD
            let mut low_cp_img = img.clone();
            for slot in detector.slots() {
                if slot.cp_cost <= 2 {
                    continue;
                }
                let x0 = slot.rect.x.floor().clamp(0.0, fw as f32) as u32;
                let x1 = (slot.rect.x + slot.rect.width).ceil().clamp(0.0, fw as f32) as u32;
                let y0 = slot.rect.y.floor().clamp(0.0, fh as f32) as u32;
                let y1 = (slot.rect.y + slot.rect.height)
                    .ceil()
                    .clamp(0.0, fh as f32) as u32;
                for y in y0..y1 {
                    for x in x0..x1 {
                        let px = low_cp_img.get_pixel_mut(x, y);
                        px[0] = (f32::from(px[0]) * 0.45).round() as u8;
                        px[1] = (f32::from(px[1]) * 0.45).round() as u8;
                        px[2] = (f32::from(px[2]) * 0.45).round() as u8;
                    }
                }
            }
            let r_low = detector.observe_frame(&low_cp_img, Some(2));
            assert!(
                !r_low.gcd_active,
                "{name} 低 CP=2 时缺蓝技能变灰绝不能误触发 GCD: {r_low:?}"
            );
            println!(
                "[HOTBAR-GCD {name}] idle=({}/{}, v={:.2}) dim45=({}/{}, v={:.2}) low_cp2=({}/{}, gcd={})",
                r1.dimmed_slots,
                r1.eligible_slots,
                r1.median_v_ratio,
                r_dim.dimmed_slots,
                r_dim.eligible_slots,
                r_dim.median_v_ratio,
                r_low.dimmed_slots,
                r_low.eligible_slots,
                r_low.gcd_active
            );
        }
    }

    // 2. 真实低 CP 现场截帧 uploaded_media_0_1798042930518.jpg（实机 CP 2/764，所有 >2 CP 技能均自然变暗，
    //    仅 0 CP 技能「制作」「仓促/冒进」保持高亮）：验证在 cp=2 过滤下绝不误触发 GCD！
    let low_cp_path = uploaded_low_cp_frame();
    if low_cp_path.is_file() {
        let img = image::open(&low_cp_path)
            .expect("open uploaded_media_0_1798042930518.jpg")
            .to_rgba8();
        // 截图中底部三排热键栏的可见常驻技能槽位（HB3 / HB1 / HB2，单格约 66×66px）
        let slots = vec![
            HotbarGcdSlot {
                action: Action::BasicSynthesis,
                bar: 0,
                slot: 0,
                rect: PixelRect::new(128.0, 1143.0, 66.0, 66.0),
                cp_cost: 0,
            },
            HotbarGcdSlot {
                action: Action::HastyTouch,
                bar: 1,
                slot: 11,
                rect: PixelRect::new(912.0, 1218.0, 66.0, 66.0),
                cp_cost: 0,
            },
            HotbarGcdSlot {
                action: Action::Observe,
                bar: 0,
                slot: 8,
                rect: PixelRect::new(698.0, 1143.0, 66.0, 66.0),
                cp_cost: 7,
            },
            HotbarGcdSlot {
                action: Action::CarefulSynthesis,
                bar: 0,
                slot: 7,
                rect: PixelRect::new(627.0, 1143.0, 66.0, 66.0),
                cp_cost: 7,
            },
            HotbarGcdSlot {
                action: Action::BasicTouch,
                bar: 1,
                slot: 0,
                rect: PixelRect::new(128.0, 1218.0, 66.0, 66.0),
                cp_cost: 18,
            },
            HotbarGcdSlot {
                action: Action::WasteNot,
                bar: 2,
                slot: 7,
                rect: PixelRect::new(627.0, 1068.0, 66.0, 66.0),
                cp_cost: 56,
            },
            HotbarGcdSlot {
                action: Action::Manipulation,
                bar: 2,
                slot: 10,
                rect: PixelRect::new(841.0, 1068.0, 66.0, 66.0),
                cp_cost: 96,
            },
        ];

        // 先用抬亮 1.8× 后的「满蓝亮态合成基线帧」教会检测器每个槽位的正常亮态基线，
        // 再喂入原汁原味的 CP=2 真帧：若没有 CP 过滤，5 个缺蓝变灰槽位会立刻误报 GCD；
        // 有了 cp=2 过滤后仅保留 0 CP 槽位，实机真帧稳稳判为 gcd_active=false！
        let mut bright_ref = img.clone();
        for s in &slots {
            if s.cp_cost == 0 {
                continue;
            }
            let x0 = s.rect.x as u32;
            let x1 = (s.rect.x + s.rect.width) as u32;
            let y0 = s.rect.y as u32;
            let y1 = (s.rect.y + s.rect.height) as u32;
            for y in y0..y1.min(bright_ref.height()) {
                for x in x0..x1.min(bright_ref.width()) {
                    let px = bright_ref.get_pixel_mut(x, y);
                    px[0] = (f32::from(px[0]) * 1.85).min(255.0) as u8;
                    px[1] = (f32::from(px[1]) * 1.85).min(255.0) as u8;
                    px[2] = (f32::from(px[2]) * 1.85).min(255.0) as u8;
                }
            }
        }
        let mut detector = HotbarGcdDetector::new(slots, HotbarGcdConfig::default());
        let _ = detector.observe_frame(&bright_ref, Some(764));
        let r_real_low_cp = detector.observe_frame(&img, Some(2));
        assert!(
            !r_real_low_cp.gcd_active,
            "真实 CP=2 截帧 uploaded_media_0 在 cp=2 过滤下绝不能误触发 GCD: {r_real_low_cp:?}"
        );
    }
}

#[test]
fn real_live_frame_reads_expedience_not_trained_perfection() {
    let path = uploaded_low_cp_frame();
    if !path.is_file() {
        eprintln!("跳过工匠的良机真帧回归测试：样本图不存在");
        return;
    }

    let img = image::open(&path)
        .expect("open uploaded_media_0_1798042930518.jpg")
        .to_rgba8();
    let syn_cal = WindowCalibration {
        origin_x: 86.0,
        origin_y: 124.0,
        eff_scale: 1.7605,
        base_width: 476.0,
        base_height: 379.0,
    };
    let buffs = SynthesisBuffReader
        .read_calibrated(&img, &syn_cal)
        .expect("read buffs from real expedience frame");
    assert_eq!(buffs.inner_quiet, 5, "应精准读出内静 5，实际: {buffs:?}");
    assert_eq!(buffs.innovation, 2, "应精准读出改革 2，实际: {buffs:?}");
    assert!(
        buffs.expedience,
        "必须识别出「工匠的良机 1」(expedience=true)，实际: {buffs:?}"
    );
    assert!(
        !buffs.trained_perfection_active,
        "绝不能将「工匠的良机 1」误判为「工匠的绝技」(trained_perfection_active=true)，实际: {buffs:?}"
    );
    let exp_slot = buffs
        .slots
        .iter()
        .find(|s| s.kind == CraftingBuffKind::Expedience)
        .expect("slots 中必须包含 CraftingBuffKind::Expedience");
    assert_eq!(exp_slot.label_cn, "工匠的良机");
    assert_eq!(exp_slot.value, Some(1));
}

/// 辅助函数：将 ASCII 位图列表渲染为测试图像（支持暗底与带黑描边 HUD 白字两种风格）
fn render_ascii_bitmap(rows: &[&str], fg: Rgba<u8>, bg: Rgba<u8>, pad: u32) -> RgbaImage {
    let h = rows.len() as u32;
    let w = rows.iter().map(|r| r.len() as u32).max().unwrap_or(1);
    let mut img = RgbaImage::from_pixel(w + pad * 2, h + pad * 2, bg);
    for (y, row) in rows.iter().enumerate() {
        for (x, b) in row.bytes().enumerate() {
            if b == b'#' {
                img.put_pixel(pad + x as u32, pad + y as u32, fg);
            }
        }
    }
    img
}

/// 辅助函数：并排拼接多个 ASCII 位图以构造多位数测试样本（如 `11`、`77`、`17`、`764`、`7242`）
fn render_ascii_sequence(
    glyphs: &[&[&str]],
    gap: u32,
    fg: Rgba<u8>,
    bg: Rgba<u8>,
    pad: u32,
) -> RgbaImage {
    let h = glyphs.iter().map(|g| g.len() as u32).max().unwrap_or(1);
    let total_w: u32 = glyphs
        .iter()
        .map(|g| g.iter().map(|r| r.len() as u32).max().unwrap_or(1))
        .sum::<u32>()
        + gap * (glyphs.len().saturating_sub(1) as u32);
    let mut img = RgbaImage::from_pixel(total_w + pad * 2, h + pad * 2, bg);
    let mut cur_x = pad;
    for g in glyphs {
        let gw = g.iter().map(|r| r.len() as u32).max().unwrap_or(1);
        let y_off = pad + (h - g.len() as u32) / 2;
        for (y, row) in g.iter().enumerate() {
            for (x, b) in row.bytes().enumerate() {
                if b == b'#' {
                    img.put_pixel(cur_x + x as u32, y_off + y as u32, fg);
                }
            }
        }
        cur_x += gw + gap;
    }
    img
}

#[test]
fn one_vs_seven_synthetic_and_real_frame_discrimination_regression() {
    // FF14 实机提取的精确像素字形：
    // 1) 工次大字 `1`（11×21，aspect=0.524，左上斜衬线 + 靠右垂直竖干）
    const FF14_STEP_ONE: &[&str] = &[
        "........###",
        ".......####",
        ".....######",
        "...########",
        "###########",
        "######..###",
        "........###",
        "........###",
        "........###",
        "........###",
        "........###",
        "........###",
        "........###",
        "........###",
        "........###",
        "........###",
        "........###",
        "........###",
        "........###",
        "........###",
        "........###",
    ];
    // 2) FF14 实机斜杠 `7`（13×21，实机 764/3937 同款：顶部贯通平横杠 + 向左下斜折、无底脚）
    const FF14_SEVEN: &[&str] = &[
        "#############",
        "#############",
        "..........##.",
        ".........###.",
        ".........##..",
        "........###..",
        "........##...",
        ".......###...",
        "......###....",
        "......##.....",
        ".....###.....",
        ".....##......",
        "....###......",
        "....##.......",
        "...###.......",
        "...###.......",
        "..###........",
        "..###........",
        "..###........",
        "..##.........",
        "..##.........",
    ];
    // 3) FF14 实机「内静 1」角标（6×15，aspect=0.40，微斜竖干 + 底部水平横脚）
    const FF14_IQ_ONE: &[&str] = &[
        "....##", "..###.", "...##.", "...#..", "...#..", "..##..", "..##..", "..##..", "..##..",
        "..#...", "..#...", ".##...", ".##...", ".##...", "####..",
    ];
    // 4) FF14 实机「内静 7」/ Buff「掌握 7」（9×14，顶部全宽平横杠 + 向左下斜折、无底横脚）
    const FF14_BADGE_SEVEN: &[&str] = &[
        "#########",
        "#########",
        "......##.",
        "......##.",
        ".....##..",
        ".....##..",
        "....##...",
        "....##...",
        "...##....",
        "...##....",
        "..###....",
        "..##.....",
        ".###.....",
        ".##......",
    ];

    let dark_bg = Rgba([38, 38, 42, 255]);
    let fg_light = Rgba([238, 240, 244, 255]);
    let hud_bg = Rgba([18, 18, 22, 255]);
    let fg_white = Rgba([248, 248, 250, 255]);

    // 1. FF14 大字工次单字 `1`、双字 `11`、单字 `7`、双字 `77`、`17`、`71`
    let img_1 = render_ascii_bitmap(FF14_STEP_ONE, fg_light, dark_bg, 6);
    let (v1, c1) = read_uint(&img_1, DigitReadMode::DarkPanel).expect("read FF14 step 1");
    assert_eq!(
        v1, 1,
        "FF14 大字工次 `1` 绝不能误读为 7 (got {v1}, conf={c1:.3})"
    );
    assert!(c1 >= 0.80, "FF14 大字 `1` 置信度应高: {c1:.3}");

    let img_11 = render_ascii_sequence(&[FF14_STEP_ONE, FF14_STEP_ONE], 4, fg_light, dark_bg, 6);
    let (v11, c11) = read_uint(&img_11, DigitReadMode::DarkPanel).expect("read FF14 step 11");
    assert_eq!(
        v11, 11,
        "FF14 大字工次 `11` 绝不能误读为 77 (got {v11}, conf={c11:.3})"
    );

    let img_7 = render_ascii_bitmap(FF14_SEVEN, fg_light, dark_bg, 6);
    let (v7, _) = read_uint(&img_7, DigitReadMode::DarkPanel).expect("read FF14 7");
    assert_eq!(v7, 7, "真实 `7` 必须保持识别为 7");

    let img_77 = render_ascii_sequence(&[FF14_SEVEN, FF14_SEVEN], 4, fg_light, dark_bg, 6);
    let (v77, _) = read_uint(&img_77, DigitReadMode::DarkPanel).expect("read FF14 77");
    assert_eq!(v77, 77, "真实 `77` 必须保持识别为 77");

    let img_17 = render_ascii_sequence(&[FF14_STEP_ONE, FF14_SEVEN], 4, fg_light, dark_bg, 6);
    let (v17, _) = read_uint(&img_17, DigitReadMode::DarkPanel).expect("read FF14 17");
    assert_eq!(v17, 17, "混合串 `17` 必须精确识别");

    let img_71 = render_ascii_sequence(&[FF14_SEVEN, FF14_STEP_ONE], 4, fg_light, dark_bg, 6);
    let (v71, _) = read_uint(&img_71, DigitReadMode::DarkPanel).expect("read FF14 71");
    assert_eq!(v71, 71, "混合串 `71` 必须精确识别");

    // 2. 合成常规多缩放测试：`1`, `11`, `7`, `77`, `764`, `7242`, `17`
    for scale in [100u32, 150, 200] {
        for expected in [1u32, 11, 7, 77, 764, 7242, 17] {
            let img = render_synthetic_text(&expected.to_string(), scale);
            let (val, _) = read_uint(&img, DigitReadMode::DarkPanel)
                .unwrap_or_else(|| panic!("read synthetic {expected} at scale={scale}%"));
            assert_eq!(
                val, expected,
                "synthetic {expected} mismatch at scale={scale}%"
            );
        }
    }

    // 3. 「内静 1」vs「内静 7」角标测试（HudOverlay 与 DarkPanel 双路径）
    let iq1_img = render_ascii_bitmap(FF14_IQ_ONE, fg_white, hud_bg, 5);
    let (iq1_v, iq1_c) = read_uint(&iq1_img, DigitReadMode::HudOverlay).expect("read IQ 1 badge");
    assert_eq!(
        iq1_v, 1,
        "内静角标 `1` 绝不能误读为 7 (got {iq1_v}, conf={iq1_c:.3})"
    );
    assert!(iq1_c >= 0.80, "内静角标 `1` 置信度应 >= 0.80: {iq1_c:.3}");

    let iq7_img = render_ascii_bitmap(FF14_BADGE_SEVEN, fg_white, hud_bg, 5);
    let (iq7_v, iq7_c) = read_uint(&iq7_img, DigitReadMode::HudOverlay).expect("read IQ 7 badge");
    assert_eq!(
        iq7_v, 7,
        "内静角标 `7` 必须保持识别为 7 (got {iq7_v}, conf={iq7_c:.3})"
    );

    // 4. 真实 FF14 截图实帧裁剪测试：
    //    从 `trial_synth_frame.png`（工次 10）与 `veneration_loop_ffxiv.png`（工次 41 + 内静 10）
    //    直接扣出真实 FF14 `1` 像素块验证单字 `1`、双字 `11` 与单字 `内静 1`！
    let trial_path = live_calib_frame(TRIAL_SYNTH_FRAME);
    if trial_path.is_file() {
        let img_tri = image::open(&trial_path)
            .expect("open trial_synth_frame.png")
            .to_rgba8();
        let syn_cal = WindowCalibration {
            origin_x: 1478.5,
            origin_y: 246.1,
            eff_scale: 1.5,
            base_width: 476.0,
            base_height: 379.0,
        };
        let step_rect = syn_cal.to_clamped_pixel_rect(
            SynthesisWindowRois::default().step_count,
            img_tri.width(),
            img_tri.height(),
        );
        let step_crop = image::imageops::crop_imm(
            &img_tri,
            step_rect.x.round() as u32,
            step_rect.y.round() as u32,
            step_rect.width.round() as u32,
            step_rect.height.round() as u32,
        )
        .to_image();
        // `trial_synth_frame` 工次为 `10`，左半区仅包含真实 FF14 大字 `1`
        let split_x = (step_crop.width() * 44) / 100;
        let real_step_one =
            image::imageops::crop_imm(&step_crop, 0, 0, split_x, step_crop.height()).to_image();
        let (v_one, c_one) =
            read_uint(&real_step_one, DigitReadMode::DarkPanel).expect("read real cropped step 1");
        assert_eq!(
            v_one, 1,
            "真实 FF14 截图扣出的单字工次 `1` 必须识别为 1 (got {v_one}, conf={c_one:.3})"
        );
        // 拼成两枚真实 FF14 `1` -> `11`
        let mut real_step_11 = RgbaImage::from_pixel(
            real_step_one.width() * 2 + 4,
            real_step_one.height(),
            *real_step_one.get_pixel(0, 0),
        );
        image::imageops::overlay(&mut real_step_11, &real_step_one, 0, 0);
        image::imageops::overlay(
            &mut real_step_11,
            &real_step_one,
            (real_step_one.width() + 4) as i64,
            0,
        );
        let (v_11, _) =
            read_uint(&real_step_11, DigitReadMode::DarkPanel).expect("read real cropped step 11");
        assert_eq!(v_11, 11, "真实 FF14 截图拼出的 `11` 必须识别为 11");
    }

    let ven_path = live_calib_frame(VENERATION_LOOP_FRAME);
    if ven_path.is_file() {
        let img_ven = image::open(&ven_path)
            .expect("open veneration_loop_ffxiv.png")
            .to_rgba8();
        let syn_cal = WindowCalibration {
            origin_x: 1403.5,
            origin_y: 292.1,
            eff_scale: 1.5,
            base_width: 476.0,
            base_height: 379.0,
        };
        // 将 `内静 10` 角标右侧的 `0` 用深底遮盖，保留真实 FF14 `内静 1` 像素，整图喂给 `SynthesisBuffReader`
        let mut img_iq1 = img_ven.clone();
        let slot0 = BuffSlotLayout::at_row_y(0, 0, 0.5255);
        let badge_px = syn_cal.to_clamped_pixel_rect(
            slot0.stack_badge_rect,
            img_iq1.width(),
            img_iq1.height(),
        );
        let mask_x0 = (badge_px.x + badge_px.width * 0.56).round() as u32;
        let mask_x1 = (badge_px.x + badge_px.width).ceil() as u32;
        let mask_y0 = badge_px.y.floor() as u32;
        let mask_y1 = (badge_px.y + badge_px.height).ceil() as u32;
        for y in mask_y0..mask_y1.min(img_iq1.height()) {
            for x in mask_x0..mask_x1.min(img_iq1.width()) {
                img_iq1.put_pixel(x, y, Rgba([28, 28, 30, 255]));
            }
        }
        let buffs = SynthesisBuffReader
            .read_calibrated(&img_iq1, &syn_cal)
            .expect("read real-frame masked IQ 1");
        assert_eq!(
            buffs.inner_quiet, 1,
            "真实 FF14 内静角标单字 `1` 必须由 SynthesisBuffReader 识别为 1 而非 7: {buffs:?}"
        );
    }
}

#[test]
fn cosmic_steady_hand_buff_template_recognition_and_zero_false_positive_regression() {
    use ab_glyph::{Font, FontRef, PxScale, ScaleFont};
    use vision::{BuffSlotLayout, CraftingBuffKind, SynthesisBuffReader, WindowCalibration};

    // 1. 现有真实非宇宙制作截图必须 0 误报 `cosmic_steady_hand == 0`
    for (frame_name, ox, oy) in [
        (TRIAL_SYNTH_FRAME, 1478.5f32, 246.1f32),
        (VENERATION_LOOP_FRAME, 1403.5f32, 292.1f32),
    ] {
        let frame_path = live_calib_frame(frame_name);
        if !frame_path.is_file() {
            continue;
        }
        let img = image::open(&frame_path)
            .expect("open real frame")
            .to_rgba8();
        let cal = WindowCalibration {
            origin_x: ox,
            origin_y: oy,
            eff_scale: 1.5,
            base_width: 476.0,
            base_height: 379.0,
        };
        let buffs = SynthesisBuffReader
            .read_calibrated(&img, &cal)
            .expect("read buffs on real frame");
        assert_eq!(
            buffs.cosmic_steady_hand, 0,
            "真实非宇宙制作截图 {frame_name} 绝不能误报宇宙稳手: {buffs:?}"
        );
    }

    // 2. 在合成 1.5x 制作窗 Buff 栏中绘制「宇宙稳手」+ 剩余回合「3」，验证封闭词表 ZNCC 精确命中
    let ws_font = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .map(|r| r.join("assets/HarmonyOS_Sans_SC_Regular.ttf"));
    let font_bytes = ws_font.and_then(|p| std::fs::read(p).ok()).or_else(|| {
        [
            "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        ]
        .into_iter()
        .find_map(|p| std::fs::read(p).ok())
    });
    let Some(font_bytes) = font_bytes else {
        eprintln!("[COSMIC-BUFF] 跳过合成渲染验证：系统无 CJK 字体");
        return;
    };
    let font = FontRef::try_from_slice(&font_bytes).expect("parse cjk font");

    let cal = WindowCalibration {
        origin_x: 100.0,
        origin_y: 80.0,
        eff_scale: 1.5,
        base_width: 476.0,
        base_height: 379.0,
    };
    let mut canvas = RgbaImage::from_pixel(960, 720, Rgba([28, 28, 30, 255]));
    let slot0 = BuffSlotLayout::at_row_y(0, 0, 0.5255);
    let icon_px = cal.to_clamped_pixel_rect(slot0.icon_rect, canvas.width(), canvas.height());
    let name_px = cal.to_clamped_pixel_rect(slot0.name_rect, canvas.width(), canvas.height());
    let dur_px = cal.to_clamped_pixel_rect(slot0.duration_rect, canvas.width(), canvas.height());

    // 画一枚高饱和青金色 Buff 图标以激活槽位检测
    for y in (icon_px.y as u32 + 4)..((icon_px.y + icon_px.height) as u32 - 4) {
        for x in (icon_px.x as u32 + 4)..((icon_px.x + icon_px.width) as u32 - 4) {
            canvas.put_pixel(x, y, Rgba([74, 178, 232, 255]));
        }
    }

    let draw_text = |img: &mut RgbaImage, text: &str, x0: f32, y0: f32, px_h: f32, col: [u8; 3]| {
        let scale = PxScale::from(px_h);
        let scaled = font.as_scaled(scale);
        let mut cursor_x = x0;
        let baseline_y = y0 + scaled.ascent();
        for ch in text.chars() {
            let gid = font.glyph_id(ch);
            let glyph = gid.with_scale_and_position(scale, ab_glyph::point(cursor_x, baseline_y));
            if let Some(outline) = font.outline_glyph(glyph) {
                let bb = outline.px_bounds();
                outline.draw(|gx, gy, cov| {
                    let px = bb.min.x as i32 + gx as i32;
                    let py = bb.min.y as i32 + gy as i32;
                    if px >= 0 && py >= 0 && (px as u32) < img.width() && (py as u32) < img.height()
                    {
                        let a = cov.clamp(0.0, 1.0);
                        let p = img.get_pixel_mut(px as u32, py as u32);
                        for c in 0..3 {
                            p[c] =
                                ((1.0 - a) * f32::from(p[c]) + a * f32::from(col[c])).round() as u8;
                        }
                    }
                });
            }
            cursor_x += scaled.h_advance(gid);
        }
    };

    draw_text(
        &mut canvas,
        "宇宙稳手",
        name_px.x + 2.0,
        name_px.y + 3.0,
        18.0,
        [242, 240, 232],
    );
    draw_text(
        &mut canvas,
        "3",
        dur_px.x + 4.0,
        dur_px.y + 2.0,
        17.0,
        [244, 244, 244],
    );

    let obs_buffs = SynthesisBuffReader
        .read_calibrated(&canvas, &cal)
        .expect("read synthetic cosmic steady hand");
    assert!(
        obs_buffs
            .slots
            .iter()
            .any(|s| s.kind == CraftingBuffKind::CosmicSteadyHand),
        "应识别出「宇宙稳手」槽位: {obs_buffs:?}"
    );
    assert_eq!(
        obs_buffs.cosmic_steady_hand, 3,
        "合成「宇宙稳手 3」应精确读出剩余回合 3: {obs_buffs:?}"
    );
}

#[test]
fn material_miracle_buff_template_recognition_and_zero_false_positive_regression() {
    use ab_glyph::{Font, FontRef, PxScale, ScaleFont};
    use vision::{BuffSlotLayout, CraftingBuffKind, SynthesisBuffReader, WindowCalibration};

    assert_eq!(CraftingBuffKind::MaterialMiracle.label_cn(), "奇迹之材");
    assert_eq!(
        CraftingBuffKind::MaterialMiracle.max_expected_value(),
        Some(45)
    );

    // 1. 现有真实非宇宙制作截图必须 0 误报 `material_miracle == 0`
    for (frame_name, ox, oy) in [
        (TRIAL_SYNTH_FRAME, 1478.5f32, 246.1f32),
        (VENERATION_LOOP_FRAME, 1403.5f32, 292.1f32),
    ] {
        let frame_path = live_calib_frame(frame_name);
        if !frame_path.is_file() {
            continue;
        }
        let img = image::open(&frame_path)
            .expect("open real frame")
            .to_rgba8();
        let cal = WindowCalibration {
            origin_x: ox,
            origin_y: oy,
            eff_scale: 1.5,
            base_width: 476.0,
            base_height: 379.0,
        };
        let buffs = SynthesisBuffReader
            .read_calibrated(&img, &cal)
            .expect("read buffs on real frame");
        assert_eq!(
            buffs.material_miracle, 0,
            "真实非宇宙制作截图 {frame_name} 绝不能误报材料奇迹: {buffs:?}"
        );
    }

    // 2. 在合成 1.5x 制作窗 Buff 栏中绘制「奇迹之材」+ `"45"` / `"45s"` / `"45秒"`，验证封闭词表 ZNCC 与后缀剥离精确命中
    let ws_font = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .map(|r| r.join("assets/HarmonyOS_Sans_SC_Regular.ttf"));
    let font_bytes = ws_font.and_then(|p| std::fs::read(p).ok()).or_else(|| {
        [
            "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        ]
        .into_iter()
        .find_map(|p| std::fs::read(p).ok())
    });
    let Some(font_bytes) = font_bytes else {
        eprintln!("[MIRACLE-BUFF] 跳过合成渲染验证：系统无 CJK 字体");
        return;
    };
    let font = FontRef::try_from_slice(&font_bytes).expect("parse cjk font");

    let cal = WindowCalibration {
        origin_x: 100.0,
        origin_y: 80.0,
        eff_scale: 1.5,
        base_width: 476.0,
        base_height: 379.0,
    };
    let mut canvas = RgbaImage::from_pixel(960, 720, Rgba([28, 28, 30, 255]));
    let slot0 = BuffSlotLayout::at_row_y(0, 0, 0.5255);
    let icon_px = cal.to_clamped_pixel_rect(slot0.icon_rect, canvas.width(), canvas.height());
    let name_px = cal.to_clamped_pixel_rect(slot0.name_rect, canvas.width(), canvas.height());
    let dur_px = cal.to_clamped_pixel_rect(slot0.duration_rect, canvas.width(), canvas.height());

    for y in (icon_px.y as u32 + 4)..((icon_px.y + icon_px.height) as u32 - 4) {
        for x in (icon_px.x as u32 + 4)..((icon_px.x + icon_px.width) as u32 - 4) {
            canvas.put_pixel(x, y, Rgba([218, 168, 72, 255]));
        }
    }

    let draw_text = |img: &mut RgbaImage, text: &str, x0: f32, y0: f32, px_h: f32, col: [u8; 3]| {
        let scale = PxScale::from(px_h);
        let scaled = font.as_scaled(scale);
        let mut cursor_x = x0;
        let baseline_y = y0 + scaled.ascent();
        for ch in text.chars() {
            let gid = font.glyph_id(ch);
            let glyph = gid.with_scale_and_position(scale, ab_glyph::point(cursor_x, baseline_y));
            if let Some(outline) = font.outline_glyph(glyph) {
                let bb = outline.px_bounds();
                outline.draw(|gx, gy, cov| {
                    let px = bb.min.x as i32 + gx as i32;
                    let py = bb.min.y as i32 + gy as i32;
                    if px >= 0 && py >= 0 && (px as u32) < img.width() && (py as u32) < img.height()
                    {
                        let a = cov.clamp(0.0, 1.0);
                        let p = img.get_pixel_mut(px as u32, py as u32);
                        for c in 0..3 {
                            p[c] =
                                ((1.0 - a) * f32::from(p[c]) + a * f32::from(col[c])).round() as u8;
                        }
                    }
                });
            }
            cursor_x += scaled.h_advance(gid);
        }
    };

    for (dur_label, expected_secs) in [("45", 45u8), ("45s", 45u8), ("45秒", 45u8)] {
        let mut img_case = canvas.clone();
        draw_text(
            &mut img_case,
            "奇迹之材",
            name_px.x + 2.0,
            name_px.y + 3.0,
            18.0,
            [242, 240, 232],
        );
        draw_text(
            &mut img_case,
            dur_label,
            dur_px.x + 4.0,
            dur_px.y + 2.0,
            17.0,
            [244, 244, 244],
        );

        let obs_buffs = SynthesisBuffReader
            .read_calibrated(&img_case, &cal)
            .expect("read synthetic material miracle");
        assert!(
            obs_buffs
                .slots
                .iter()
                .any(|s| s.kind == CraftingBuffKind::MaterialMiracle),
            "应识别出「奇迹之材」槽位 ({dur_label}): {obs_buffs:?}"
        );
        assert_eq!(
            obs_buffs.material_miracle, expected_secs,
            "合成「奇迹之材 {dur_label}」应精确读出剩余秒数 {expected_secs}: {obs_buffs:?}"
        );
        assert_eq!(
            obs_buffs.unrecognized_slots, 0,
            "「奇迹之材 {dur_label}」不得计入 unrecognized_slots: {obs_buffs:?}"
        );
    }
}

#[test]
fn condensed_touching_double_four_and_progress_fractions_regression() {
    // 复现 2026-12-24 实机「人造暗物质β」Step 8 翻车场景：
    // FF14 进展/品质栏为细高紧凑字体（单字约 10~12x27，aspect≈0.37~0.44），
    // `4410/5130` 中相邻两个 `4` 在横杠处 0px 粘连成单个 24x27（aspect≈0.89）连通域，
    // 旧切分器因 `aspect >= 1.05` 与 `0.45` 过滤拒绝切分导致 `4410` 被稳定读成 `410`。
    let fg = Rgba([228, 228, 224, 255]);
    let bg = Rgba([44, 44, 48, 255]);

    let render_condensed = |text: &str, touch_double_four: bool| -> RgbaImage {
        let mut img = RgbaImage::from_pixel(170, 44, bg);
        let gh = 27u32;
        let y0 = 8u32;
        let mut x = 14u32;
        let chars: Vec<char> = text.chars().collect();
        for (idx, &ch) in chars.iter().enumerate() {
            let gw = match ch {
                '1' => 7,
                '/' => 9,
                '4' => 12,
                _ => 10,
            };
            if ch == '4' {
                // 模拟 FF14 紧凑斜边 `4`（含突出横杠，相邻 `44` 在横杠处紧密接触）
                let cross_y = y0 + 17;
                let stem_x = x + gw - 3;
                for dy in 0..=17u32 {
                    let diag_x = x + ((17 - dy) * (gw - 4)) / 17;
                    for dx in 0..2 {
                        img.put_pixel((diag_x + dx).min(img.width() - 1), y0 + dy, fg);
                    }
                }
                for dx in 0..gw {
                    for dy in 0..3 {
                        img.put_pixel((x + dx).min(img.width() - 1), cross_y + dy, fg);
                    }
                }
                for dy in 0..gh {
                    for dx in 0..2 {
                        img.put_pixel((stem_x + dx).min(img.width() - 1), y0 + dy, fg);
                    }
                }
            } else {
                draw_stroke_glyph(&mut img, ch, x, y0, gw, gh, 2, fg);
            }
            let next_is_four = chars.get(idx + 1) == Some(&'4');
            let gap = if touch_double_four && ch == '4' && next_is_four {
                0
            } else {
                2
            };
            x += gw + gap;
        }
        img
    };

    for (label, text, touch, expected_cur, expected_max) in [
        ("4410/5130 紧贴粘连双4", "4410/5130", true, 4410, 5130),
        ("4410/5130 正常间距", "4410/5130", false, 4410, 5130),
        ("4440/5130 连续三4粘连", "4440/5130", true, 4440, 5130),
        ("14410/31520 中段双4粘连", "14410/31520", true, 14410, 31520),
        ("3735/5130 无粘连", "3735/5130", false, 3735, 5130),
        ("410/5130 真3位数", "410/5130", false, 410, 5130),
    ] {
        let roi = render_condensed(text, touch);
        let (pair, _conf) = read_fraction(&roi, DigitReadMode::DarkPanel)
            .unwrap_or_else(|| panic!("{label}: read_fraction 返回 None"));
        assert_eq!(
            pair,
            ValuePair::new(expected_cur, expected_max),
            "{label}: 期望 {expected_cur}/{expected_max}，实际读出 {}/{}",
            pair.current,
            pair.max
        );
    }

    // 反向保护：宽方体耐久栏（`11 / 60`、`55 / 60`）绝不能被紧凑切分器误切
    let render_wide_dur = |text: &str| -> RgbaImage {
        let mut img = RgbaImage::from_pixel(220, 44, bg);
        let gh = 24u32;
        let y0 = 10u32;
        let mut x = 14u32;
        for ch in text.chars() {
            if ch == ' ' {
                x += 8;
                continue;
            }
            let gw = match ch {
                '1' => 14,
                '/' => 16,
                _ => 32,
            };
            draw_stroke_glyph(&mut img, ch, x, y0, gw, gh, 3, fg);
            x += gw + 5;
        }
        img
    };
    for (text, cur, max) in [
        ("11 / 60", 11, 60),
        ("55 / 60", 55, 60),
        ("10 / 35", 10, 35),
    ] {
        let roi = render_wide_dur(text);
        let (pair, _) = read_fraction(&roi, DigitReadMode::DarkPanel)
            .unwrap_or_else(|| panic!("wide durability {text} failed"));
        assert_eq!(pair, ValuePair::new(cur, max), "宽方体耐久 {text} 被误切");
    }
}

#[test]
fn digit_ocr_splits_touching_character_panel_four_digit_stats() {
    // 复现角色「状态参数」页中宽数字（~9x14, aspect≈0.64）中双数字粘连（如 `5594` / `5599`）
    // 修复前：`normal_widths = [9, 9, 19]` 时取 `(3*2)/3 = 2` 把粘连块本身当作 ref_w 导致漏切丢位成 `559`！
    let bg = Rgba([44, 44, 48, 255]);
    let fg = Rgba([228, 228, 224, 255]);

    let render_char_stat = |text: &str, touch_pair_idx: Option<usize>| -> RgbaImage {
        let mut img = RgbaImage::from_pixel(110, 32, bg);
        let gh = 18u32;
        let gw = 12u32;
        let y0 = 7u32;
        let mut x = 22u32;
        let chars: Vec<char> = text.chars().collect();
        for (idx, &ch) in chars.iter().enumerate() {
            let cur_w = if ch == '1' { 6 } else { gw };
            draw_stroke_glyph(&mut img, ch, x, y0, cur_w, gh, 2, fg);
            if touch_pair_idx == Some(idx) {
                // 在 1px 间距列补 1~2px 抗锯齿桥接像素，精确模拟角色页双字抗锯齿粘连形成单连通域
                let bridge_x = (x + cur_w).min(img.width() - 1);
                img.put_pixel(bridge_x, y0 + gh / 2, fg);
                img.put_pixel(bridge_x, y0 + gh / 2 + 1, fg);
                x += cur_w + 1;
            } else {
                x += cur_w + 3;
            }
        }
        img
    };

    for (label, text, touch_idx, expected) in [
        ("5594 前两位 55 粘连", "5594", Some(0), 5594),
        ("5599 后两位 99 粘连", "5599", Some(2), 5599),
        ("5633 后两位 33 粘连", "5633", Some(2), 5633),
        ("5629 正常无粘连", "5629", None, 5629),
    ] {
        let roi = render_char_stat(text, touch_idx);
        let (val, _conf) = read_uint(&roi, DigitReadMode::DarkPanel)
            .unwrap_or_else(|| panic!("{label}: read_uint 返回 None"));
        assert_eq!(
            val, expected,
            "{label}: 期望完整 4 位数 {expected}（绝不丢位成 3 位数），实际读出 {val}"
        );
    }
}

/// 构造贴近 Windows 11 100% UI 缩放（476×379）的合成普通 HQ 制作作业窗口（含分隔线、耐久、步数、
/// 位于 `with_normal_hq_offset()` 纵向位置的 `0/4500` 进展与 `0/10500` 品质，以及独立 `_ParameterWidget` CP 满条）
fn draw_synthetic_normal_hq_100pct_frame(
    frame_w: u32,
    frame_h: u32,
    syn_origin: (u32, u32),
    param_origin: (u32, u32),
    corrupt_cp_text: Option<&str>,
) -> RgbaImage {
    let mut img = RgbaImage::from_pixel(frame_w, frame_h, Rgba([54, 62, 70, 255]));
    let (ox, oy) = syn_origin;
    let sw = 476u32;
    let sh = 379u32;

    // 暗灰面板主体（典型 FF14 制作窗 luma ~42）
    for y in oy..(oy + sh).min(frame_h) {
        for x in ox..(ox + sw).min(frame_w) {
            img.put_pixel(x, y, Rgba([42, 42, 46, 255]));
        }
    }

    // 100% 缩放水平金色分隔线（位于 y = 0.289 * 379 ≈ 109.5，luma ~92，抗锯齿后比 150% 稍暗）
    let div_y = oy + (0.289 * sh as f32).round() as u32;
    let x0 = ox + (0.04 * sw as f32).round() as u32;
    let x1 = ox + (0.96 * sw as f32).round() as u32;
    for x in x0..x1.min(frame_w) {
        if div_y < frame_h {
            img.put_pixel(x, div_y, Rgba([98, 92, 82, 255]));
        }
        if div_y + 1 < frame_h {
            img.put_pixel(x, div_y + 1, Rgba([78, 74, 68, 255]));
        }
    }

    let cal = WindowCalibration {
        origin_x: ox as f32,
        origin_y: oy as f32,
        eff_scale: 1.0,
        base_width: 476.0,
        base_height: 379.0,
    };
    let normal_rois = SynthesisWindowRois::default().with_normal_hq_offset();
    let fg = Rgba([234, 234, 232, 255]);

    let draw_text_centered_in_roi =
        |dst: &mut RgbaImage, roi: vision::NormalizedRect, txt: &str| {
            let r = cal.to_pixel_rect(roi);
            let rx = r.x.round() as u32;
            let ry = r.y.round() as u32;
            let rw = r.width.round() as u32;
            let rh = r.height.round() as u32;
            let gh = (rh as f32 * 0.56).round().clamp(10.0, 15.0) as u32;
            let gw = (gh as f32 * 0.62).round().max(6.0) as u32;
            let gap = 2u32;
            let total_w: u32 = txt
            .chars()
            .map(|c| match c {
                '1' => (gw / 2).max(4),
                '/' => (gw * 2 / 3).max(5),
                ' ' => 4,
                _ => gw,
            } + gap)
            .sum();
            let start_x = rx + rw.saturating_sub(total_w) / 2;
            let start_y = ry + rh.saturating_sub(gh) / 2;
            let mut cx = start_x;
            for ch in txt.chars() {
                if ch == ' ' {
                    cx += 4;
                    continue;
                }
                let cw = match ch {
                    '1' => (gw / 2).max(4),
                    '/' => (gw * 2 / 3).max(5),
                    _ => gw,
                };
                draw_stroke_glyph(dst, ch, cx, start_y, cw, gh, 2, fg);
                cx += cw + gap;
            }
        };

    // 绘制耐久 `80 / 80`、步数 `1`、进展 `0/4500`、品质 `0/10500`（严格位于普通 HQ 位置）
    draw_text_centered_in_roi(&mut img, normal_rois.durability, "80/80");
    draw_text_centered_in_roi(&mut img, normal_rois.step_count, "1");
    draw_text_centered_in_roi(&mut img, normal_rois.progress, "0/4500");
    draw_text_centered_in_roi(&mut img, normal_rois.quality, "0/10500");

    // 绘制状态球（白色通常态）
    let orb = cal.to_pixel_rect(normal_rois.condition_orb);
    let ocx = (orb.x + orb.width * 0.5) as i32;
    let ocy = (orb.y + orb.height * 0.5) as i32;
    for dy in -5..=5 {
        for dx in -5..=5 {
            if dx * dx + dy * dy <= 25 {
                let px = (ocx + dx).clamp(0, frame_w as i32 - 1) as u32;
                let py = (ocy + dy).clamp(0, frame_h as i32 - 1) as u32;
                img.put_pixel(px, py, Rgba([228, 232, 238, 255]));
            }
        }
    }

    // 绘制底部「作业中止」按钮暗色块
    let ab = cal.to_pixel_rect(normal_rois.abort_button);
    for y in (ab.y as u32)..((ab.y + ab.height) as u32).min(frame_h) {
        for x in (ab.x as u32)..((ab.x + ab.width) as u32).min(frame_w) {
            img.put_pixel(x, y, Rgba([66, 68, 74, 255]));
        }
    }

    // 绘制独立 `_ParameterWidget`（512×44 @ 1.0x）：满紫 CP 条 + 可选故障 CP 文本
    let (px0, py0) = param_origin;
    for y in py0..(py0 + 44).min(frame_h) {
        for x in px0..(px0 + 512).min(frame_w) {
            img.put_pixel(x, y, Rgba([34, 34, 38, 255]));
        }
    }
    let pcal = WindowCalibration {
        origin_x: px0 as f32,
        origin_y: py0 as f32,
        eff_scale: 1.0,
        base_width: 512.0,
        base_height: 44.0,
    };
    let prois = ParameterWidgetRois::default();
    let bar = pcal.to_pixel_rect(prois.cp_bar);
    for y in (bar.y as u32)..((bar.y + bar.height) as u32).min(frame_h) {
        for x in (bar.x as u32)..((bar.x + bar.width) as u32).min(frame_w) {
            img.put_pixel(x, y, Rgba([185, 84, 235, 255]));
        }
    }
    if let Some(cp_txt) = corrupt_cp_text {
        let r = pcal.to_pixel_rect(prois.cp_value);
        let mut cx = r.x.round() as u32 + 12;
        let cy = r.y.round() as u32 + 3;
        for ch in cp_txt.chars() {
            let cw = if ch == '1' { 4 } else { 7 };
            draw_stroke_glyph(&mut img, ch, cx, cy, cw, 11, 2, fg);
            cx += cw + 2;
        }
    }

    img
}

#[test]
fn normal_hq_100pct_layout_aligns_progress_quality_and_guards_full_bar_cp12() {
    let img = draw_synthetic_normal_hq_100pct_frame(1626, 828, (540, 220), (550, 740), Some("12"));
    let syn_cal = WindowCalibration {
        origin_x: 540.0,
        origin_y: 220.0,
        eff_scale: 1.0,
        base_width: 476.0,
        base_height: 379.0,
    };
    let param_cal = WindowCalibration {
        origin_x: 550.0,
        origin_y: 740.0,
        eff_scale: 1.0,
        base_width: 512.0,
        base_height: 44.0,
    };
    let reader = SynthesisFrameReader::default().with_max_cp(664);
    let out = reader.read_frame_calibrated(&img, &syn_cal, Some(&param_cal), None);

    assert!(out.observation.window_open);
    assert!(
        (out.effective_rois.progress.y - SynthesisWindowRois::default().progress.y).abs()
            >= SynthesisWindowRois::NORMAL_HQ_PQ_DY * 0.5,
        "100% 缩放普通 HQ 配方必须选中 Normal HQ ROI 偏移，而不是误回退到收藏品偏移: {:?}",
        out.effective_rois.progress
    );
    assert_eq!(
        out.observation.progress,
        Some(ValuePair::new(0, 4500)),
        "进展不得被切底误读为 2/6522"
    );
    assert_eq!(
        out.observation.quality,
        Some(ValuePair::new(0, 10500)),
        "品质不得被切底误读为 2/12522"
    );
    assert_eq!(out.observation.durability, Some(ValuePair::new(80, 80)));
    assert_eq!(
        out.observation.cp, None,
        "紫色满条 CP (bar_fill>=0.70) 下绝不能接受 OCR 噪声 12/664"
    );
}

#[test]
fn synthesis_reader_relocate_cooldown_static_skip_and_immediate_first_frame_and_reset() {
    use std::time::Duration;

    let syn_cal = WindowCalibration {
        origin_x: 100.0,
        origin_y: 80.0,
        eff_scale: 1.0,
        base_width: 476.0,
        base_height: 379.0,
    };
    let idle_dark = RgbaImage::from_pixel(1280, 720, image::Rgba([28, 30, 34, 255]));
    let mut idle_changed = idle_dark.clone();
    for y in 120..520 {
        for x in 200..900 {
            idle_changed.put_pixel(x, y, image::Rgba([140, 145, 155, 255]));
        }
    }

    let reader = SynthesisFrameReader::default().with_relocate_cooldown(Duration::from_millis(40));
    assert_eq!(reader.relocate_scan_count(), 0);

    // 1. Fresh reader: first call MUST run relocate immediately (zero throttling)
    let out1 = reader.read_frame_calibrated(&idle_dark, &syn_cal, None, None);
    assert!(!out1.observation.window_open);
    assert_eq!(reader.relocate_scan_count(), 1);

    // 2. Immediate follow-up frames within cooldown (even with changed pixels) MUST skip relocate
    for _ in 0..4 {
        let out = reader.read_frame_calibrated(&idle_changed, &syn_cal, None, None);
        assert!(!out.observation.window_open);
    }
    assert_eq!(
        reader.relocate_scan_count(),
        1,
        "frames within relocate cooldown must skip full-screen SAT scan"
    );

    // 3. After cooldown elapses, visually static frame MUST STILL skip relocate
    std::thread::sleep(Duration::from_millis(50));
    let out_static = reader.read_frame_calibrated(&idle_dark, &syn_cal, None, None);
    assert!(!out_static.observation.window_open);
    assert_eq!(
        reader.relocate_scan_count(),
        1,
        "visually static frame must skip relocate even after cooldown"
    );

    // 4. After cooldown elapses AND frame visually changes -> relocate runs once
    let out_changed = reader.read_frame_calibrated(&idle_changed, &syn_cal, None, None);
    assert!(!out_changed.observation.window_open);
    assert_eq!(
        reader.relocate_scan_count(),
        2,
        "visually changed frame after cooldown must run relocate"
    );

    // 5. Explicit reset bypasses cooldown immediately
    reader.reset_live_offset();
    let out_reset = reader.read_frame_calibrated(&idle_changed, &syn_cal, None, None);
    assert!(!out_reset.observation.window_open);
    assert_eq!(
        reader.relocate_scan_count(),
        3,
        "reset_live_offset must allow immediate relocate on next frame"
    );

    // 6. Frame resolution change bypasses cooldown immediately
    let resized = RgbaImage::from_pixel(1600, 900, image::Rgba([28, 30, 34, 255]));
    let out_resized = reader.read_frame_calibrated(&resized, &syn_cal, None, None);
    assert!(!out_resized.observation.window_open);
    assert_eq!(
        reader.relocate_scan_count(),
        4,
        "frame dimension change must allow immediate relocate"
    );

    // 7. Transition `window_open: true -> false` MUST run relocate immediately (zero throttling)
    let open_img = draw_synthetic_normal_hq_100pct_frame(1626, 828, (540, 220), (550, 740), None);
    let open_cal = WindowCalibration {
        origin_x: 540.0,
        origin_y: 220.0,
        eff_scale: 1.0,
        base_width: 476.0,
        base_height: 379.0,
    };
    let out_open = reader.read_frame_calibrated(&open_img, &open_cal, None, None);
    assert!(out_open.observation.window_open);
    let scans_while_open = reader.relocate_scan_count();

    let closed_same_size = RgbaImage::from_pixel(1626, 828, image::Rgba([28, 30, 34, 255]));
    let out_transition = reader.read_frame_calibrated(&closed_same_size, &open_cal, None, None);
    assert!(!out_transition.observation.window_open);
    assert_eq!(
        reader.relocate_scan_count(),
        scans_while_open + 1,
        "window_open true->false transition must immediately run relocate"
    );
    // Subsequent identical closed frame is throttled
    let _ = reader.read_frame_calibrated(&closed_same_size, &open_cal, None, None);
    assert_eq!(reader.relocate_scan_count(), scans_while_open + 1);
}

#[test]
fn character_stats_reader_relocate_cooldown_static_skip_and_immediate_first_frame() {
    use std::time::Duration;

    let char_cal = WindowCalibration {
        origin_x: 120.0,
        origin_y: 60.0,
        eff_scale: 1.0,
        base_width: 736.0,
        base_height: 622.0,
    };
    let idle_dark = RgbaImage::from_pixel(1280, 720, image::Rgba([24, 26, 30, 255]));
    let mut idle_changed = idle_dark.clone();
    for y in 80..540 {
        for x in 150..850 {
            idle_changed.put_pixel(x, y, image::Rgba([130, 120, 150, 255]));
        }
    }

    let reader = CharacterStatsReader::default().with_relocate_cooldown(Duration::from_millis(40));
    assert_eq!(reader.relocate_scan_count(), 0);

    // 1. Fresh reader: first call runs relocate_and_read immediately
    let res1 = reader.read_calibrated(&idle_dark, &char_cal);
    assert!(!res1.window_open);
    assert_eq!(reader.relocate_scan_count(), 1);

    // 2. Immediate follow-up frames within cooldown are throttled
    for _ in 0..4 {
        let res = reader.read_calibrated(&idle_changed, &char_cal);
        assert!(!res.window_open);
    }
    assert_eq!(reader.relocate_scan_count(), 1);

    // 3. After cooldown elapses, visually static frame stays throttled
    std::thread::sleep(Duration::from_millis(50));
    let res_static = reader.read_calibrated(&idle_dark, &char_cal);
    assert!(!res_static.window_open);
    assert_eq!(reader.relocate_scan_count(), 1);

    // 4. After cooldown elapses AND frame visually changes -> relocate runs once
    let res_changed = reader.read_calibrated(&idle_changed, &char_cal);
    assert!(!res_changed.window_open);
    assert_eq!(reader.relocate_scan_count(), 2);

    // 5. Explicit reset allows immediate relocate even within cooldown
    reader.reset_relocate_throttle();
    let res_reset = reader.read_calibrated(&idle_changed, &char_cal);
    assert!(!res_reset.window_open);
    assert_eq!(reader.relocate_scan_count(), 3);
}

/// 辅助函数：使用离线模板库字形在合成制作窗 ROI 中渲染清晰抗锯齿数字/分数（支持测试直接验证数值与窗口守卫）
fn draw_bank_text_in_roi(
    img: &mut RgbaImage,
    cal: &WindowCalibration,
    roi: vision::NormalizedRect,
    bank: &vision::font_bank::FamilyBank,
    text: &str,
    fg_rgb: [u8; 3],
) {
    use vision::font_bank::CANON_H;
    let r = cal.to_pixel_rect(roi);
    let rx = r.x.round() as i32;
    let ry = r.y.round() as i32;
    let rw = r.width.round() as usize;
    let rh = r.height.round() as usize;
    if rw < 8 || rh < 8 {
        return;
    }

    let glyph_h = ((rh as f32) * 0.62).round().clamp(10.0, 26.0) as usize;
    let spacing = ((1.5 * cal.eff_scale).round() as i32).max(1);
    let mut rendered: Vec<(usize, Vec<f32>)> = Vec::new();
    let mut total_w = 0i32;
    for (idx, ch) in text.chars().enumerate() {
        let g = bank
            .base_with_slash
            .iter()
            .find(|t| t.ch == ch)
            .unwrap_or_else(|| panic!("missing offline glyph '{ch}'"));
        let tw = ((g.w as f32 / CANON_H as f32) * glyph_h as f32)
            .round()
            .max(2.0) as usize;
        let bmp = vision::resample_bilinear(&g.raw, g.w, CANON_H, tw, glyph_h);
        if idx > 0 {
            total_w += spacing;
        }
        total_w += tw as i32;
        rendered.push((tw, bmp));
    }

    let start_x = rx + ((rw as i32 - total_w) / 2).max(2);
    let start_y = ry + ((rh as i32 - glyph_h as i32) / 2).max(1);
    let (fw, fh) = img.dimensions();
    let mut cursor = start_x;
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
                let py = start_y + gy as i32;
                if px >= 0 && py >= 0 && (px as u32) < fw && (py as u32) < fh {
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
}

/// 辅助函数：在合成帧上绘制 FF14 制作窗上半区（含精确横贯水平分割线、`durability_blocks` 与指定核心字段）
#[allow(clippy::too_many_arguments)]
fn draw_synthetic_synthesis_panel_frame(
    frame_w: u32,
    frame_h: u32,
    cal: &WindowCalibration,
    collapsed: bool,
    with_divider: bool,
    durability: Option<(&str, u16)>,
    progress: Option<&str>,
    quality: Option<&str>,
    step: Option<&str>,
) -> RgbaImage {
    // 亮色多样 3D 场景背景（折叠窗测试下半区 `y >= 0.50` 保持此背景，无任何 `abort_button`）
    let mut img = RgbaImage::from_fn(frame_w, frame_h, |x, y| {
        let r = (195 + ((x / 17 + y / 23) % 35) as u8).min(245);
        let g = (205 + ((x / 13 + y / 19) % 30) as u8).min(248);
        let b = (218 + ((x / 29 + y / 11) % 28) as u8).min(252);
        Rgba([r, g, b, 255])
    });

    let win_w = (cal.base_width * cal.eff_scale).round() as u32;
    let win_h = (cal.base_height * cal.eff_scale).round() as u32;
    let ox = cal.origin_x.round() as u32;
    let oy = cal.origin_y.round() as u32;
    let panel_h = if collapsed {
        (win_h as f32 * 0.49).round() as u32
    } else {
        win_h
    };

    // 暗灰中性面板主体（模拟真实 FF14 轻微纵向渐变 luma 38..46）
    for dy in 0..panel_h {
        let y = oy + dy;
        if y >= frame_h {
            break;
        }
        let v = (40.0 + (dy as f32 / win_h.max(1) as f32) * 6.0).round() as u8;
        for dx in 0..win_w {
            let x = ox + dx;
            if x >= frame_w {
                break;
            }
            img.put_pixel(x, y, Rgba([v, v, v + 2, 255]));
        }
    }

    // 精确横贯全窗水平分割线（`DIVIDER_NORM_Y = 87.9 / 568.5`）
    if with_divider {
        let scale_ratio = (cal.eff_scale / 1.5).max(0.5);
        let groove_dy = (2.0 * scale_ratio).round().max(1.0) as u32;
        let div_y = oy + ((87.9 / 568.5) * win_h as f32).round() as u32;
        let div_cx = cal.origin_x + (356.5 / 714.0) * win_w as f32;
        let div_half_w = 0.5 * (686.0 / 714.0) * win_w as f32;
        let x0 = (div_cx - div_half_w).round().max(0.0) as u32;
        let x1 = (div_cx + div_half_w).round().min((frame_w - 1) as f32) as u32;
        for x in x0..=x1 {
            if div_y >= groove_dy {
                img.put_pixel(x, div_y - groove_dy, Rgba([22, 22, 24, 255]));
            }
            if div_y < frame_h {
                img.put_pixel(x, div_y, Rgba([126, 126, 130, 255]));
            }
        }
    }

    let rois = SynthesisWindowRois::default().with_normal_hq_offset();
    let bank = vision::offline_font_bank();

    // 耐久文字 + 8 格物理耐久方块
    if let Some((dur_txt, lit_dur)) = durability {
        draw_bank_text_in_roi(
            &mut img,
            cal,
            rois.durability,
            &bank.geometric,
            dur_txt,
            [236, 238, 242],
        );
        let bar = cal.to_clamped_pixel_rect(rois.durability_blocks, frame_w, frame_h);
        let bx0 = bar.x.floor() as u32;
        let by0 = bar.y.floor() as u32;
        let bw = bar.width.round() as u32;
        let bh = bar.height.round() as u32;
        // 先填充暗空槽
        for y in by0..(by0 + bh).min(frame_h) {
            for x in bx0..(bx0 + bw).min(frame_w) {
                img.put_pixel(x, y, Rgba([28, 28, 32, 255]));
            }
        }
        // 点亮对应半格/满格耐久方块（对齐 `synthesis.uld` 槽位中心 `7.0 + i * 13.0`，宽 `11.5` 逻辑像素覆盖 `4.0`/`10.0` 双采样点）
        let mut rem = lit_dur;
        for i in 0..8u32 {
            let slot_x0 = bx0 + (((1.0 + i as f32 * 13.0) / 105.0) * bw as f32).round() as u32;
            let slot_w = ((11.5 / 105.0) * bw as f32).round().max(2.0) as u32;
            let lit_w = if rem >= 10 {
                rem -= 10;
                slot_w
            } else if rem >= 5 {
                rem = 0;
                (slot_w / 2).max(1)
            } else {
                0
            };
            if lit_w > 0 {
                for y in (by0 + 1)..(by0 + bh.saturating_sub(1)).min(frame_h) {
                    for x in slot_x0..(slot_x0 + lit_w).min(frame_w) {
                        img.put_pixel(x, y, Rgba([120, 224, 246, 255]));
                    }
                }
            }
        }
    }

    if let Some(prog_txt) = progress {
        draw_bank_text_in_roi(
            &mut img,
            cal,
            rois.progress,
            &bank.condensed,
            prog_txt,
            [236, 238, 240],
        );
    }
    if let Some(qual_txt) = quality {
        draw_bank_text_in_roi(
            &mut img,
            cal,
            rois.quality,
            &bank.condensed,
            qual_txt,
            [236, 238, 240],
        );
    }
    if let Some(step_txt) = step {
        draw_bank_text_in_roi(
            &mut img,
            cal,
            rois.step_count,
            &bank.geometric,
            step_txt,
            [236, 238, 242],
        );
    }

    // 状态球（通常白球）
    let orb = cal.to_pixel_rect(rois.condition_orb);
    let ocx = (orb.x + orb.width * 0.5) as i32;
    let ocy = (orb.y + orb.height * 0.5) as i32;
    let rad = (orb.width.min(orb.height) * 0.38).round().max(4.0) as i32;
    for dy in -rad..=rad {
        for dx in -rad..=rad {
            if dx * dx + dy * dy <= rad * rad {
                let px = (ocx + dx).clamp(0, frame_w as i32 - 1) as u32;
                let py = (ocy + dy).clamp(0, frame_h as i32 - 1) as u32;
                img.put_pixel(px, py, Rgba([228, 234, 240, 255]));
            }
        }
    }

    img
}

#[test]
fn dark_night_town_false_abort_button_and_bogus_step_quality_rejected() {
    let syn_cal = WindowCalibration {
        origin_x: 600.0,
        origin_y: 200.0,
        eff_scale: 1.5,
        base_width: 476.0,
        base_height: 379.0,
    };
    let rois = SynthesisWindowRois::default();
    let bank = vision::offline_font_bank();

    // 构造两类夜间主城误检场景：
    // 1. 真实夜间主城 3D 场景（暗石板地 + 暗夜蓝天 + 以太之光青蓝辉光 + 路灯暖光）；
    // 2. 极端纯暗灰场景（即便上半区碰巧接近暗灰底色，也必须因无分割线 + 无耐久/进展 + 非法品质 86/9 被拦截）。
    let make_night_town_frame = |uniform_dark: bool| -> RgbaImage {
        let mut img = if uniform_dark {
            RgbaImage::from_pixel(1920, 1080, Rgba([40, 40, 44, 255]))
        } else {
            RgbaImage::from_fn(1920, 1080, |x, y| {
                if y < 380 {
                    // 暗夜蓝紫天空 + 以太之光青色光柱
                    let in_crystal = (760..=920).contains(&x) && y > 180;
                    if in_crystal {
                        Rgba([62, 165, 220, 255])
                    } else {
                        Rgba([24, 34, 62, 255])
                    }
                } else {
                    // 暗夜石板地 + 不均匀灯光斑驳
                    let wave = ((x / 19 + y / 13) % 40) as u8;
                    Rgba([26 + wave, 28 + wave, 34 + wave, 255])
                }
            })
        };

        // 在 `abort_button` ROI 内制造暗底 + ~3% 白色玩家铭牌噪点（旧版 signature 会直接误过）
        let ab = syn_cal.to_clamped_pixel_rect(rois.abort_button, 1920, 1080);
        let ax0 = ab.x.floor() as u32;
        let ay0 = ab.y.floor() as u32;
        let ax1 = (ab.x + ab.width).ceil() as u32;
        let ay1 = (ab.y + ab.height).ceil() as u32;
        let mut idx = 0u32;
        for y in ay0..ay1.min(1080) {
            for x in ax0..ax1.min(1920) {
                idx += 1;
                if idx.is_multiple_of(30) {
                    img.put_pixel(x, y, Rgba([235, 238, 242, 255]));
                } else {
                    img.put_pixel(x, y, Rgba([44, 44, 48, 255]));
                }
            }
        }

        // 在 `step_count` 与 `quality` 填入清晰伪数字 `16` 与 `86/9`，但不画水平分割线、耐久与进展
        draw_bank_text_in_roi(
            &mut img,
            &syn_cal,
            rois.step_count,
            &bank.geometric,
            "16",
            [236, 238, 242],
        );
        draw_bank_text_in_roi(
            &mut img,
            &syn_cal,
            rois.quality,
            &bank.condensed,
            "86/9",
            [236, 238, 240],
        );
        img
    };

    for uniform_dark in [false, true] {
        let night_img = make_night_town_frame(uniform_dark);

        // 1. 冷启动先验路径（无 live_offset）
        let reader = SynthesisFrameReader::default().with_auto_relocate(false);
        let out = reader.read_frame_calibrated(&night_img, &syn_cal, None, None);
        assert!(
            !out.observation.window_open,
            "night town scene (uniform_dark={uniform_dark}) must NEVER trigger window_open=true: {:?}",
            out.observation
        );
        assert!(out.observation.durability.is_none());
        assert!(out.observation.progress.is_none());
        assert!(out.observation.quality.is_none());

        // 2. 热路径（先用真制作窗缓存 live_offset，再切到夜间主城画面）
        let open_cal = WindowCalibration {
            origin_x: syn_cal.origin_x + 12.0,
            origin_y: syn_cal.origin_y + 8.0,
            ..syn_cal
        };
        let open_img = draw_synthetic_synthesis_panel_frame(
            1920,
            1080,
            &open_cal,
            false,
            true,
            Some(("60/60", 60)),
            Some("1200/5622"),
            Some("3400/14204"),
            Some("7"),
        );
        let out_open = reader.read_frame_calibrated(&open_img, &syn_cal, None, None);
        assert!(out_open.observation.window_open);

        let out_hot = reader.read_frame_calibrated(&night_img, &syn_cal, None, None);
        assert!(
            !out_hot.observation.window_open,
            "warm live_offset hot path must NEVER keep window_open=true on night town scene (uniform_dark={uniform_dark}): {:?}",
            out_hot.observation
        );
    }
}

#[test]
fn invalid_quality_progress_and_step_values_rejected_by_reader() {
    let syn_cal = WindowCalibration {
        origin_x: 560.0,
        origin_y: 180.0,
        eff_scale: 1.5,
        base_width: 476.0,
        base_height: 379.0,
    };
    let reader = SynthesisFrameReader::default().with_auto_relocate(false);

    // 1. 非法品质读数：86/9 (current > max 且 max < 50)、100/50 (current > max)、10/0 (max == 0 && current > 0) 均必须被拒收
    for bogus_qual in ["86/9", "100/50", "10/0"] {
        let img = draw_synthetic_synthesis_panel_frame(
            1920,
            1080,
            &syn_cal,
            false,
            true,
            Some(("80/80", 80)),
            Some("0/4500"),
            Some(bogus_qual),
            Some("1"),
        );
        let out = reader.read_frame_calibrated(&img, &syn_cal, None, None);
        assert!(out.observation.window_open);
        assert_eq!(
            out.observation.quality, None,
            "invalid quality '{bogus_qual}' must be rejected, got {:?}",
            out.observation.quality
        );
    }

    // 2. 合法品质边界：0/0（不可 HQ 配方）与 50/60（全库最小非零上限 60）必须正常放行
    for (valid_qual, expected) in [
        ("0/0", ValuePair::new(0, 0)),
        ("50/60", ValuePair::new(50, 60)),
    ] {
        let img = draw_synthetic_synthesis_panel_frame(
            1920,
            1080,
            &syn_cal,
            false,
            true,
            Some(("80/80", 80)),
            Some("0/4500"),
            Some(valid_qual),
            Some("1"),
        );
        let out = reader.read_frame_calibrated(&img, &syn_cal, None, None);
        assert!(out.observation.window_open);
        assert_eq!(
            out.observation.quality,
            Some(expected),
            "valid quality '{valid_qual}' must pass"
        );
    }

    // 3. 非法工次 step = 0 必须被拒收
    let img_step0 = draw_synthetic_synthesis_panel_frame(
        1920,
        1080,
        &syn_cal,
        false,
        true,
        Some(("80/80", 80)),
        Some("0/4500"),
        Some("0/10500"),
        Some("0"),
    );
    let out_step0 = reader.read_frame_calibrated(&img_step0, &syn_cal, None, None);
    assert!(out_step0.observation.window_open);
    assert_eq!(
        out_step0.observation.step, None,
        "invalid step = 0 must be rejected"
    );

    // 4. 非法进展 current > max（5000/4500）必须被拒收（移除 +50_000 宽容后不再放行）
    let img_bad_prog = draw_synthetic_synthesis_panel_frame(
        1920,
        1080,
        &syn_cal,
        false,
        true,
        Some(("80/80", 80)),
        Some("5000/4500"),
        Some("0/10500"),
        Some("3"),
    );
    let out_bad_prog = reader.read_frame_calibrated(&img_bad_prog, &syn_cal, None, None);
    assert!(out_bad_prog.observation.window_open);
    assert_eq!(
        out_bad_prog.observation.progress, None,
        "invalid progress 5000/4500 (current > max) must be rejected"
    );
}

#[test]
fn collapsed_synthesis_window_without_abort_button_stays_open_and_accurate() {
    for scale in [1.0f32, 1.5f32] {
        let syn_cal = WindowCalibration {
            origin_x: 540.0,
            origin_y: 180.0,
            eff_scale: scale,
            base_width: 476.0,
            base_height: 379.0,
        };
        let reader = SynthesisFrameReader::default().with_auto_relocate(false);

        // 折叠制作窗：上半区 y < 0.48 完整保留（含水平分割线与核心读数），下半区 y >= 0.50 为亮色 3D 背景且无 abort_button
        let collapsed_img = draw_synthetic_synthesis_panel_frame(
            1920,
            1080,
            &syn_cal,
            true,
            true,
            Some(("60/60", 60)),
            Some("1200/5622"),
            Some("3400/14204"),
            Some("7"),
        );
        let out = reader.read_frame_calibrated(&collapsed_img, &syn_cal, None, None);
        assert!(
            out.observation.window_open,
            "collapsed window at scale={scale} must stay window_open=true without abort_button"
        );
        assert_eq!(
            out.observation.durability,
            Some(ValuePair::new(60, 60)),
            "scale={scale}"
        );
        assert_eq!(
            out.observation.progress,
            Some(ValuePair::new(1200, 5622)),
            "scale={scale}"
        );
        assert_eq!(
            out.observation.quality,
            Some(ValuePair::new(3400, 14204)),
            "scale={scale}"
        );
        assert_eq!(out.observation.step, Some(7), "scale={scale}");

        // 折叠窗下即使耐久瞬间被遮挡（durability = None），只要水平分割线 + 上半区暗灰面板签名 + 进展/品质/工次在线仍保持 window_open=true
        let collapsed_no_dur = draw_synthetic_synthesis_panel_frame(
            1920,
            1080,
            &syn_cal,
            true,
            true,
            None,
            Some("1200/5622"),
            Some("3400/14204"),
            Some("7"),
        );
        let out_no_dur = reader.read_frame_calibrated(&collapsed_no_dur, &syn_cal, None, None);
        assert!(
            out_no_dur.observation.window_open,
            "collapsed window with upper-panel signature + divider + prog/qual/step must stay open at scale={scale}"
        );
        assert_eq!(
            out_no_dur.observation.progress,
            Some(ValuePair::new(1200, 5622))
        );
        assert_eq!(
            out_no_dur.observation.quality,
            Some(ValuePair::new(3400, 14204))
        );
        assert_eq!(out_no_dur.observation.step, Some(7));
    }
}
