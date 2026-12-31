use overlay::{
    Color, CoordSpace, DirtyRect, HudAnchor, HudRow, HudRowStyle, HudSparkline, LayerMask,
    MonitorGeometry, OverlayLayer, OverlayPrimitive, OverlayRenderer, OverlayScene,
    OverlayViewport, SparklineSeries, StrokeStyle, WindowGeometry,
};

const LAYER_0: OverlayLayer = OverlayLayer::new(0);
const LAYER_1: OverlayLayer = OverlayLayer::new(1);
const LAYER_2: OverlayLayer = OverlayLayer::new(2);
const LAYER_3: OverlayLayer = OverlayLayer::new(3);

#[test]
fn viewport_dp4_fractional_scale_1_0667_mapping() {
    let mon = MonitorGeometry {
        id: 2,
        name: "DP-4".to_string(),
        x: 0,
        y: 0,
        phys_width: 3440,
        phys_height: 1440,
        scale: 1.066_666_7,
        transform: 0,
        active_workspace_id: Some(6),
        special_workspace_id: None,
    };
    let win = WindowGeometry {
        x: 34,
        y: 78,
        width: 3155,
        height: 1236,
        monitor_id: 2,
        workspace_id: 6,
        mapped: true,
        hidden: false,
    };

    let (mw, mh) = mon.logical_size();
    assert!((mw - 3225.0).abs() < 0.1);
    assert!((mh - 1350.0).abs() < 0.1);

    let vp_auto = OverlayViewport::from_hyprland(&win, &mon, None);
    assert_eq!((vp_auto.frame_w, vp_auto.frame_h), (3366, 1319));

    let frame_size = (3366, 1319);
    let vp = OverlayViewport::from_hyprland(&win, &mon, Some(frame_size));
    assert!(vp.visible);
    assert_eq!(vp.logical_canvas_size(), (3225, 1350));

    let (x0, y0) = vp.map_normalized_to_logical(0.0, 0.0);
    assert!((x0 - 34.0).abs() < 1e-4);
    assert!((y0 - 78.0).abs() < 1e-4);

    let (x1, y1) = vp.map_normalized_to_logical(1.0, 1.0);
    assert!((x1 - (34.0 + 3155.0)).abs() < 1e-3);
    assert!((y1 - (78.0 + 1236.0)).abs() < 1e-3);

    let (cx, cy) =
        vp.map_frame_pixel_to_logical(frame_size.0 as f32 * 0.5, frame_size.1 as f32 * 0.5);
    assert!((cx - (34.0 + 3155.0 * 0.5)).abs() < 0.1);
    assert!((cy - (78.0 + 1236.0 * 0.5)).abs() < 0.1);

    let (px, py) = vp.map_normalized_to_physical(0.5, 0.5);
    assert!((px as f64 - (34.0 + 3155.0 * 0.5) * 1.066_666_7).abs() < 0.5);
    assert!((py as f64 - (78.0 + 1236.0 * 0.5) * 1.066_666_7).abs() < 0.5);
}

#[test]
fn viewport_multimonitor_offsets_and_scales_1_5_and_2_0() {
    let mon_1_5 = MonitorGeometry {
        id: 1,
        name: "DP-3".to_string(),
        x: -1707,
        y: -120,
        phys_width: 2560,
        phys_height: 1440,
        scale: 1.5,
        transform: 0,
        active_workspace_id: Some(2),
        special_workspace_id: None,
    };
    let win_a = WindowGeometry {
        x: -1607,
        y: -20,
        width: 1200,
        height: 700,
        monitor_id: 1,
        workspace_id: 2,
        mapped: true,
        hidden: false,
    };
    let vp_a = OverlayViewport::from_hyprland(&win_a, &mon_1_5, None);
    assert!(vp_a.visible);
    assert_eq!((vp_a.frame_w, vp_a.frame_h), (1800, 1050));
    let (ax, ay) = vp_a.map_frame_pixel_to_logical(900.0, 525.0);
    assert!((ax - 700.0).abs() < 0.1);
    assert!((ay - 450.0).abs() < 0.1);

    let mon_2_0 = MonitorGeometry {
        id: 3,
        name: "HDMI-A-1".to_string(),
        x: 3225,
        y: 0,
        phys_width: 3840,
        phys_height: 2160,
        scale: 2.0,
        transform: 0,
        active_workspace_id: Some(9),
        special_workspace_id: None,
    };
    let win_b = WindowGeometry {
        x: 3325,
        y: 50,
        width: 1600,
        height: 900,
        monitor_id: 3,
        workspace_id: 9,
        mapped: true,
        hidden: false,
    };
    let vp_b = OverlayViewport::from_hyprland(&win_b, &mon_2_0, Some((3200, 1800)));
    assert!(vp_b.visible);
    assert_eq!(vp_b.logical_canvas_size(), (1920, 1080));
    let (bx, by, bw, bh) = vp_b.map_frame_rect_to_logical(1600.0, 900.0, 400.0, 200.0);
    assert!((bx - 900.0).abs() < 1e-3);
    assert!((by - 500.0).abs() < 1e-3);
    assert!((bw - 200.0).abs() < 1e-3);
    assert!((bh - 100.0).abs() < 1e-3);

    let mon_rot = MonitorGeometry {
        id: 0,
        name: "HDMI-A-2".to_string(),
        x: -1152,
        y: -200,
        phys_width: 2560,
        phys_height: 1440,
        scale: 1.25,
        transform: 1,
        active_workspace_id: Some(1),
        special_workspace_id: None,
    };
    let (rw, rh) = mon_rot.logical_size();
    assert!((rw - 1152.0).abs() < 1e-3);
    assert!((rh - 2048.0).abs() < 1e-3);
}

#[test]
fn viewport_visibility_clipping_on_workspace_switch_hidden_and_offscreen() {
    let mut mon = MonitorGeometry {
        id: 2,
        name: "DP-4".to_string(),
        x: 0,
        y: 0,
        phys_width: 3440,
        phys_height: 1440,
        scale: 1.066_666_7,
        transform: 0,
        active_workspace_id: Some(6),
        special_workspace_id: None,
    };
    let base_win = WindowGeometry {
        x: 34,
        y: 78,
        width: 3155,
        height: 1236,
        monitor_id: 2,
        workspace_id: 6,
        mapped: true,
        hidden: false,
    };

    assert!(OverlayViewport::from_hyprland(&base_win, &mon, None).visible);

    mon.active_workspace_id = Some(1);
    assert!(!OverlayViewport::from_hyprland(&base_win, &mon, None).visible);
    mon.active_workspace_id = Some(6);

    let hidden_win = WindowGeometry {
        hidden: true,
        ..base_win
    };
    assert!(!OverlayViewport::from_hyprland(&hidden_win, &mon, None).visible);

    let unmapped_win = WindowGeometry {
        mapped: false,
        ..base_win
    };
    assert!(!OverlayViewport::from_hyprland(&unmapped_win, &mon, None).visible);

    let special_win = WindowGeometry {
        workspace_id: -98,
        ..base_win
    };
    assert!(!OverlayViewport::from_hyprland(&special_win, &mon, None).visible);
    mon.special_workspace_id = Some(-98);
    assert!(OverlayViewport::from_hyprland(&special_win, &mon, None).visible);

    let offscreen_win = WindowGeometry {
        x: 5000,
        y: 5000,
        ..base_win
    };
    assert!(!OverlayViewport::from_hyprland(&offscreen_win, &mon, None).visible);
}

#[test]
fn generic_layer_bitmask_filtering() {
    let mut scene = OverlayScene::new();
    scene.push(
        LAYER_0,
        OverlayPrimitive::Crosshair {
            space: CoordSpace::WindowFramePixel,
            x: 10.0,
            y: 10.0,
            radius: 5.0,
            color: Color::CYAN,
            stroke_width: 1.5,
        },
    );
    scene.push(
        LAYER_2,
        OverlayPrimitive::HudCard {
            anchor: HudAnchor::TopRight,
            margin: (12.0, 12.0),
            title: "Status".to_string(),
            rows: vec![HudRow::new("Key", "Val")],
            bg_color: Color::CARD_BG,
            border_color: Color::GREEN,
            title_color: Color::WHITE,
            width: 240.0,
            sparkline: None,
        },
    );

    let only_2 = scene.filter_by_mask(LayerMask::only(LAYER_2));
    assert_eq!(only_2.len(), 1);
    assert_eq!(only_2.count_in_layer(LAYER_2), 1);
    assert_eq!(only_2.count_in_layer(LAYER_0), 0);

    let mut mask = LayerMask::none();
    mask.set(LAYER_0, true);
    mask.set(LAYER_2, true);
    assert!(mask.is_enabled(LAYER_0));
    assert!(!mask.is_enabled(LAYER_1));
    assert_eq!(scene.filter_by_mask(mask).len(), 2);

    assert!(scene.filter_by_mask(LayerMask::none()).is_empty());
}

#[test]
fn renderer_transparent_empty_and_premultiplied_pixels_and_bounds_safety() {
    let renderer = OverlayRenderer::new_bitmap_only();
    let vp = OverlayViewport::for_offline_preview(320, 200, 320, 200);

    let empty_frame = renderer.render(&OverlayScene::new(), LayerMask::all(), &vp);
    assert!(empty_frame.is_fully_transparent);
    assert_eq!(empty_frame.rgba_premul.len(), 320 * 200 * 4);
    assert!(empty_frame.rgba_premul.iter().all(|&b| b == 0));

    let mut scene = OverlayScene::new().with_opacity(0.8);
    scene.push(
        LAYER_3,
        OverlayPrimitive::Rect {
            space: CoordSpace::WindowFramePixel,
            x: 20.0,
            y: 20.0,
            width: 80.0,
            height: 60.0,
            fill: Some(Color::rgba(200, 100, 40, 200)),
            stroke: Some((
                Color::GREEN,
                2.0,
                StrokeStyle::Dashed {
                    dash: 4.0,
                    gap: 2.0,
                },
            )),
            radius: 4.0,
        },
    );
    scene.push(
        LAYER_3,
        OverlayPrimitive::Crosshair {
            space: CoordSpace::WindowFramePixel,
            x: 160.0,
            y: 100.0,
            radius: 10.0,
            color: Color::AMBER,
            stroke_width: 2.0,
        },
    );
    scene.push(
        LAYER_3,
        OverlayPrimitive::Line {
            space: CoordSpace::WindowFramePixel,
            x0: 10.0,
            y0: 150.0,
            x1: 300.0,
            y1: 150.0,
            color: Color::CYAN,
            stroke_width: 2.0,
            style: StrokeStyle::Solid,
        },
    );
    scene.push(
        LAYER_3,
        OverlayPrimitive::Label {
            space: CoordSpace::WindowFramePixel,
            x: 24.0,
            y: 24.0,
            text: "HB1 C+1".to_string(),
            text_color: Color::WHITE,
            bg_color: Color::LABEL_BG,
            font_size: 12.0,
            padding: (4.0, 2.0),
            radius: 3.0,
            border_color: None,
            bold: false,
        },
    );
    scene.push(
        LAYER_0,
        OverlayPrimitive::Grid {
            space: CoordSpace::WindowFramePixel,
            x: 20.0,
            y: 160.0,
            width: 240.0,
            height: 28.0,
            rows: 1,
            cols: 12,
            stroke_color: Color::CYAN,
            stroke_width: 1.0,
            fill: Some(Color::CYAN.with_alpha(30)),
            cell_labels: (1..=12).map(|i| i.to_string()).collect(),
            cell_highlights: vec![(0, Color::GREEN.with_alpha(80))],
        },
    );
    scene.push(
        LAYER_2,
        OverlayPrimitive::HudCard {
            anchor: HudAnchor::TopRight,
            margin: (8.0, 8.0),
            title: "HUD".to_string(),
            rows: vec![HudRow::new("Step", "1/10")],
            bg_color: Color::CARD_BG,
            border_color: Color::GREEN,
            title_color: Color::WHITE,
            width: 120.0,
            sparkline: Some(
                HudSparkline::new(vec![
                    SparklineSeries::new("A", vec![0.1, 0.4, 0.9], Color::GREEN),
                    SparklineSeries::new("B", vec![0.2, 0.5, 0.8], Color::AMBER)
                        .with_fill(Color::AMBER.with_alpha(40)),
                ])
                .with_summary("3 pts"),
            ),
        },
    );
    scene.push(
        LAYER_3,
        OverlayPrimitive::Rect {
            space: CoordSpace::WindowFramePixel,
            x: -500.0,
            y: 9000.0,
            width: 100.0,
            height: 50.0,
            fill: Some(Color::CORAL),
            stroke: None,
            radius: 0.0,
        },
    );
    scene.push(
        LAYER_3,
        OverlayPrimitive::Rect {
            space: CoordSpace::WindowFramePixel,
            x: f32::NAN,
            y: f32::INFINITY,
            width: 10.0,
            height: 10.0,
            fill: Some(Color::CORAL),
            stroke: None,
            radius: 0.0,
        },
    );

    let frame = renderer.render(&scene, LayerMask::all(), &vp);
    assert!(!frame.is_fully_transparent);

    for px in frame.rgba_premul.as_chunks::<4>().0 {
        assert!(px[0] <= px[3], "premul invariant R<=A violated: {px:?}");
        assert!(px[1] <= px[3], "premul invariant G<=A violated: {px:?}");
        assert!(px[2] <= px[3], "premul invariant B<=A violated: {px:?}");
    }

    let inside = frame.pixel(60, 60).unwrap();
    assert!(inside[3] > 100);
    assert!(inside[0] > inside[2]);
    assert_eq!(frame.pixel(5, 5), Some([0, 0, 0, 0]));

    let bgra = frame.to_bgra_premul();
    let idx = (60 * 320 + 60) * 4;
    assert_eq!(bgra[idx], inside[2]);
    assert_eq!(bgra[idx + 1], inside[1]);
    assert_eq!(bgra[idx + 2], inside[0]);
    assert_eq!(bgra[idx + 3], inside[3]);

    let mut hidden_vp = vp;
    hidden_vp.visible = false;
    let hidden_frame = renderer.render(&scene, LayerMask::all(), &hidden_vp);
    assert!(hidden_frame.is_fully_transparent);
    assert!(hidden_frame.rgba_premul.iter().all(|&b| b == 0));
}

#[test]
fn viewport_from_target_and_frame_mapping_and_64px_resize_lag_guard() {
    // 1. Standard 1.5x HiDPI mapping within 64px tolerance accepts exact captured frame size
    let vp = OverlayViewport::from_target_and_frame(120, 60, 1280, 720, 1.5, 1924, 1082);
    assert!(vp.visible);
    assert_eq!(
        (vp.win_x, vp.win_y, vp.win_w, vp.win_h),
        (120.0, 60.0, 1280.0, 720.0)
    );
    assert_eq!((vp.frame_w, vp.frame_h), (1924, 1082));
}

#[test]
fn hud_card_wrap_grows_height_keeps_bottom_padding_and_avoids_bottom_border_clip() {
    let renderer = OverlayRenderer::new_with_system_fonts();
    let vp = OverlayViewport::for_offline_preview(1280, 720, 1280, 720);

    let make_scene = |eval_val: &str, width: f32| {
        let mut s = OverlayScene::new();
        s.push(
            LAYER_2,
            OverlayPrimitive::HudCard {
                anchor: HudAnchor::TopRight,
                margin: (14.0, 14.0),
                title: "统一规格的强化绳索".to_string(),
                rows: vec![
                    HudRow::new("推荐", "高速制作").with_style(HudRowStyle::HeroAction {
                        action_name: "高速制作".to_string(),
                        keycap: Some("Mouse4".to_string()),
                        strategy_tag: Some("稳健推进".to_string()),
                        kill_zone: false,
                        accent_override: None,
                    }),
                    HudRow::new("预估", eval_val)
                        .with_color(Color::AMBER)
                        .with_style(HudRowStyle::Muted),
                ],
                bg_color: Color::rgba(11, 15, 23, 246),
                border_color: Color::rgba(148, 166, 198, 128),
                title_color: Color::WHITE,
                width,
                sparkline: None,
            },
        );
        s
    };

    // 1. Compact tightened estimate line at compact width 424 must stay single-line across Linux/Windows/macOS fonts (including full-width U+00B7 in macOS STHeiti/PingFang)
    let short_scene = make_scene("满品100%", 424.0);
    let compact_scene = make_scene(
        "满品100% · 均品10500 · 完工100% · CP+0 耐-5 · 剩14步",
        424.0,
    );
    let m_short = renderer
        .measure_hud_card_layout(&short_scene, LayerMask::all(), &vp, (1280, 720))
        .expect("short layout");
    let m_compact = renderer
        .measure_hud_card_layout(&compact_scene, LayerMask::all(), &vp, (1280, 720))
        .expect("compact layout");
    assert!(
        (m_compact.card_h - m_short.card_h).abs() < 1.0,
        "compact tightened estimate must fit on 1 line at width=424 (short_h={}, compact_h={})",
        m_short.card_h,
        m_compact.card_h
    );

    // 2. When a very long line genuinely wraps to 2 lines, card_h must grow cleanly and keep >= 10px bottom clearance
    let wrapped_scene = make_scene(
        "【炸炉风险】满品100% · 均品31500 · 完工100% · CP-32 耐-10 · 剩14步 · 额外提示说明",
        300.0,
    );
    let m_wrapped = renderer
        .measure_hud_card_layout(&wrapped_scene, LayerMask::all(), &vp, (1280, 720))
        .expect("wrapped layout");
    assert!(
        m_wrapped.card_h >= m_short.card_h + 12.0,
        "wrapped 2-line HUD card must grow height cleanly: short={}, wrapped={}",
        m_short.card_h,
        m_wrapped.card_h
    );

    // Render and verify no bright amber text pixels bleed into the bottom 4px border zone of the wrapped card
    let frame = renderer.render_to_size(&wrapped_scene, LayerMask::all(), &vp, (1280, 720));
    let x0 = (m_wrapped.card_x + 12.0).round() as u32;
    let x1 = (m_wrapped.card_x + m_wrapped.card_w - 12.0).round() as u32;
    let y_bot = (m_wrapped.card_y + m_wrapped.card_h).round() as u32;
    for y in (y_bot.saturating_sub(6))..y_bot.saturating_sub(1) {
        for x in x0..x1 {
            let px = frame.pixel(x, y).unwrap_or([0; 4]);
            let is_amber_text = px[0] > 180 && px[1] > 120 && px[2] < 80;
            assert!(
                !is_amber_text,
                "wrapped text must not press against bottom border at ({x},{y}), card_bottom={y_bot}, px={px:?}"
            );
        }
    }
}

#[test]
fn viewport_from_target_and_frame_mapping_and_64px_resize_lag_guard_extra() {
    // Kept separate to preserve full assertions below.
    let vp = OverlayViewport::from_target_and_frame(120, 60, 1280, 720, 1.5, 1924, 1082);
    assert!(vp.visible);
    assert!((vp.mon_scale - 1.5).abs() < 1e-5);
    // Window-local logical canvas origin aligns with (0, 0)
    let (x0, y0) = vp.map_frame_pixel_to_logical(0.0, 0.0);
    assert!((x0 - 0.0).abs() < 1e-4);
    assert!((y0 - 0.0).abs() < 1e-4);
    let (cx, cy) = vp.map_frame_pixel_to_logical(1924.0 * 0.5, 1082.0 * 0.5);
    assert!((cx - 640.0).abs() < 0.05);
    assert!((cy - 360.0).abs() < 0.05);

    // 2. Stale frame size differing by >64px triggers shared lag guard -> falls back to ceil(win * scale)
    let vp_stale = OverlayViewport::from_target_and_frame(0, 0, 1280, 720, 1.5, 2560, 1440);
    assert_eq!((vp_stale.frame_w, vp_stale.frame_h), (1920, 1080));

    // Boundary check: exactly 64px diff is accepted, 65px diff falls back
    let vp_64 = OverlayViewport::from_target_and_frame(0, 0, 1000, 500, 1.0, 1064, 564);
    assert_eq!((vp_64.frame_w, vp_64.frame_h), (1064, 564));
    let vp_65 = OverlayViewport::from_target_and_frame(0, 0, 1000, 500, 1.0, 1065, 500);
    assert_eq!((vp_65.frame_w, vp_65.frame_h), (1000, 500));

    // Zero frame size falls back to estimated frame dimensions
    let vp_zero = OverlayViewport::from_target_and_frame(0, 0, 1600, 900, 2.0, 0, 0);
    assert_eq!((vp_zero.frame_w, vp_zero.frame_h), (3200, 1800));

    // Zero window dimensions mark viewport invisible
    let vp_empty = OverlayViewport::from_target_and_frame(0, 0, 0, 900, 1.0, 1920, 1080);
    assert!(!vp_empty.visible);
}

#[test]
fn renderer_reuses_pixmap_computes_dirty_rect_and_clears_union_without_ghosting() {
    let renderer = OverlayRenderer::new_bitmap_only();
    let vp = OverlayViewport::for_offline_preview(320, 200, 320, 200);

    let mut scene1 = OverlayScene::new();
    scene1.push(
        LAYER_0,
        OverlayPrimitive::Rect {
            space: CoordSpace::WindowFramePixel,
            x: 20.0,
            y: 20.0,
            width: 40.0,
            height: 30.0,
            fill: Some(Color::rgba(220, 60, 40, 255)),
            stroke: None,
            radius: 0.0,
        },
    );

    // 1. First frame allocates Pixmap once; damage is full canvas, last_dirty_rect is tight.
    let (frame1, dmg1) =
        renderer.render_to_size_with_damage(&scene1, LayerMask::all(), &vp, (320, 200));
    assert!(!frame1.is_fully_transparent);
    assert_eq!(renderer.pixmap_alloc_count(), 1);
    assert_eq!(dmg1, Some(DirtyRect::full(320, 200)));
    let dirty1 = renderer.last_dirty_rect().expect("frame1 dirty rect");
    assert!(dirty1.x <= 20 && dirty1.right() >= 60);
    assert!(dirty1.y <= 20 && dirty1.bottom() >= 50);
    assert!(dirty1.width < 80 && dirty1.height < 60);

    // 2. Second frame moves the rect -> Pixmap is reused (alloc count stays 1), old pixels are
    //    completely cleared, damage == union(dirty1, dirty2), and output is byte-identical to fresh render.
    let mut scene2 = OverlayScene::new();
    scene2.push(
        LAYER_0,
        OverlayPrimitive::Rect {
            space: CoordSpace::WindowFramePixel,
            x: 200.0,
            y: 120.0,
            width: 40.0,
            height: 30.0,
            fill: Some(Color::rgba(40, 200, 90, 255)),
            stroke: None,
            radius: 0.0,
        },
    );
    let (frame2, dmg2) =
        renderer.render_to_size_with_damage(&scene2, LayerMask::all(), &vp, (320, 200));
    assert!(!frame2.is_fully_transparent);
    assert_eq!(renderer.pixmap_alloc_count(), 1);
    let dirty2 = renderer.last_dirty_rect().expect("frame2 dirty rect");
    assert_eq!(dmg2, Some(dirty1.union(dirty2)));
    assert_eq!(frame2.pixel(35, 35), Some([0, 0, 0, 0])); // old rect fully cleared
    assert_eq!(frame2.pixel(215, 135), Some([40, 200, 90, 255]));

    let fresh = OverlayRenderer::new_bitmap_only().render_to_size(
        &scene2,
        LayerMask::all(),
        &vp,
        (320, 200),
    );
    assert_eq!(frame2.rgba_premul, fresh.rgba_premul);

    // Verify dirty-rect BGRA conversion matches full conversion inside rect and leaves outside untouched.
    let mut partial_bgra = vec![0x5Au8; 320 * 200 * 4];
    frame2.write_bgra_premul_rect_into(&mut partial_bgra, dirty2);
    let full_bgra = frame2.to_bgra_premul();
    let inside_idx = (135 * 320 + 215) * 4;
    assert_eq!(
        &partial_bgra[inside_idx..inside_idx + 4],
        &full_bgra[inside_idx..inside_idx + 4]
    );
    let outside_idx = (5 * 320 + 5) * 4;
    assert_eq!(&partial_bgra[outside_idx..outside_idx + 4], &[0x5A; 4]);

    // 3. Empty third frame reuses Pixmap, clears dirty2, reports damage == dirty2, last_dirty == None.
    let (frame3, dmg3) = renderer.render_to_size_with_damage(
        &OverlayScene::new(),
        LayerMask::all(),
        &vp,
        (320, 200),
    );
    assert!(frame3.is_fully_transparent);
    assert_eq!(renderer.pixmap_alloc_count(), 1);
    assert_eq!(renderer.last_dirty_rect(), None);
    assert_eq!(dmg3, Some(dirty2));
    assert!(frame3.rgba_premul.iter().all(|&b| b == 0));

    // 4. Resize allocates a new Pixmap and reports full damage.
    let vp_resized = OverlayViewport::for_offline_preview(400, 240, 400, 240);
    let (_frame4, dmg4) =
        renderer.render_to_size_with_damage(&scene1, LayerMask::all(), &vp_resized, (400, 240));
    assert_eq!(renderer.pixmap_alloc_count(), 2);
    assert_eq!(dmg4, Some(DirtyRect::full(400, 240)));
}

#[test]
fn hud_strip_dirty_rect_caching_zero_ghosting_and_pixmap_reuse() {
    let renderer = OverlayRenderer::new_bitmap_only();
    let vp = OverlayViewport::for_offline_preview(1280, 720, 1280, 720);

    let spark = HudSparkline::new(vec![
        SparklineSeries::new("WR", vec![0.60, 0.78, 0.94], Color::AMBER)
            .with_fill(Color::AMBER.with_alpha(38)),
        SparklineSeries::new("P", vec![0.10, 0.45, 0.80], Color::GREEN),
    ]);

    let make_active_strip = |x: f32, y: f32, action: &str| {
        let mut scene = OverlayScene::new();
        scene.push(
            LAYER_0,
            OverlayPrimitive::HudStrip {
                space: CoordSpace::WindowFramePixel,
                x,
                y,
                width: 440.0,
                height: 78.0,
                bg_color: Color::CARD_BG,
                border_color: Color::AMBER.with_alpha(180),
                accent_color: Color::AMBER,
                action_name: action.to_string(),
                keycap: Some("3".to_string()),
                reason_tag: Some("BEST".to_string()),
                metrics_line: "HQ 96% | FIN 100% | 12S".to_string(),
                metrics_color: Some(Color::WHITE),
                winrate_label: Some("96%".to_string()),
                winrate_color: Some(Color::AMBER),
                sparkline: Some(spark.clone()),
            },
        );
        scene
    };

    // 1. Frame 1 renders active HudStrip at top dock position; tight DirtyRect and 1 Pixmap alloc.
    let scene1 = make_active_strip(120.0, 90.0, "MUSCLE");
    let (frame1, dmg1) =
        renderer.render_to_size_with_damage(&scene1, LayerMask::all(), &vp, (1280, 720));
    assert!(!frame1.is_fully_transparent);
    assert_eq!(renderer.pixmap_alloc_count(), 1);
    assert_eq!(dmg1, Some(DirtyRect::full(1280, 720)));
    let dirty1 = renderer.last_dirty_rect().expect("hud strip frame1 dirty");
    assert!(dirty1.x <= 120 && dirty1.right() >= 560);
    assert!(dirty1.y <= 90 && dirty1.bottom() >= 168);
    assert!(dirty1.width <= 460 && dirty1.height <= 96);

    // 2. Frame 2 moves HudStrip (simulating Synthesis move / auto-dock flip) with zero ghosting.
    let scene2 = make_active_strip(680.0, 520.0, "BYREGOT");
    let (frame2, dmg2) =
        renderer.render_to_size_with_damage(&scene2, LayerMask::all(), &vp, (1280, 720));
    assert!(!frame2.is_fully_transparent);
    assert_eq!(renderer.pixmap_alloc_count(), 1);
    let dirty2 = renderer.last_dirty_rect().expect("hud strip frame2 dirty");
    assert!(dirty2.x <= 680 && dirty2.right() >= 1120);
    assert!(dirty2.y <= 520 && dirty2.bottom() >= 598);
    assert_eq!(dmg2, Some(dirty1.union(dirty2)));
    // Old strip interior must be completely transparent (zero ghosting).
    assert_eq!(frame2.pixel(200, 120), Some([0, 0, 0, 0]));
    assert_ne!(frame2.pixel(720, 555).unwrap()[3], 0);
    let fresh2 = OverlayRenderer::new_bitmap_only().render_to_size(
        &scene2,
        LayerMask::all(),
        &vp,
        (1280, 720),
    );
    assert_eq!(frame2.rgba_premul, fresh2.rgba_premul);

    // 3. Frame 3 renders compact single-line idle pill near canvas edge (clamped to canvas).
    let mut scene3 = OverlayScene::new();
    scene3.push(
        LAYER_0,
        OverlayPrimitive::HudStrip {
            space: CoordSpace::WindowFramePixel,
            x: 1180.0,
            y: 700.0,
            width: 280.0,
            height: 36.0,
            bg_color: Color::CARD_BG,
            border_color: Color::CYAN.with_alpha(150),
            accent_color: Color::CYAN,
            action_name: "IDLE".to_string(),
            keycap: None,
            reason_tag: Some("READY".to_string()),
            metrics_line: String::new(),
            metrics_color: None,
            winrate_label: None,
            winrate_color: None,
            sparkline: None,
        },
    );
    let (frame3, dmg3) =
        renderer.render_to_size_with_damage(&scene3, LayerMask::all(), &vp, (1280, 720));
    assert!(!frame3.is_fully_transparent);
    assert_eq!(renderer.pixmap_alloc_count(), 1);
    let dirty3 = renderer.last_dirty_rect().expect("idle pill dirty");
    assert!(dirty3.right() <= 1280 && dirty3.bottom() <= 720);
    assert!(dirty3.width <= 300 && dirty3.height <= 52);
    assert_eq!(dmg3, Some(dirty2.union(dirty3)));
    let fresh3 = OverlayRenderer::new_bitmap_only().render_to_size(
        &scene3,
        LayerMask::all(),
        &vp,
        (1280, 720),
    );
    assert_eq!(frame3.rgba_premul, fresh3.rgba_premul);

    // 4. Frame 4 clears to empty scene -> damage equals dirty3, entire frame is zeroed.
    let (frame4, dmg4) = renderer.render_to_size_with_damage(
        &OverlayScene::new(),
        LayerMask::all(),
        &vp,
        (1280, 720),
    );
    assert!(frame4.is_fully_transparent);
    assert_eq!(renderer.pixmap_alloc_count(), 1);
    assert_eq!(renderer.last_dirty_rect(), None);
    assert_eq!(dmg4, Some(dirty3));
    assert!(frame4.rgba_premul.iter().all(|&b| b == 0));
}

#[test]
fn label_decouples_text_opacity_from_bg_and_renders_border_and_outline() {
    let renderer = OverlayRenderer::new_with_system_fonts();
    let vp = OverlayViewport::for_offline_preview(320, 120, 320, 120);

    let mut scene = OverlayScene::new();
    scene.push(
        LAYER_0,
        OverlayPrimitive::Label {
            space: CoordSpace::WindowFramePixel,
            x: 20.0,
            y: 20.0,
            text: "掌握  [Alt+2]".to_string(),
            text_color: Color::rgb(255, 253, 245),
            bg_color: Color::rgba(11, 15, 23, 248),
            font_size: 15.0,
            padding: (9.5, 4.5),
            radius: 5.0,
            border_color: Some(Color::rgb(248, 198, 76).with_alpha(236)),
            bold: true,
        },
    );

    let mut frame = overlay::RenderedFrame::transparent(320, 120);
    let (dirty, _) = renderer.render_to_size_with_opacity_into(
        &scene,
        0.50,
        LayerMask::all(),
        &vp,
        (320, 120),
        &mut frame,
    );
    assert!(!frame.is_fully_transparent);
    let dirty = dirty.expect("label dirty rect");

    // 1. Strict premultiplied RGBA invariant across entire canvas
    for px in frame.rgba_premul.as_chunks::<4>().0 {
        assert!(px[0] <= px[3], "premul R<=A violated: {px:?}");
        assert!(px[1] <= px[3], "premul G<=A violated: {px:?}");
        assert!(px[2] <= px[3], "premul B<=A violated: {px:?}");
    }

    // 2. Background pixels inside pill scale with opacity=0.50 (alpha ~ 124),
    //    while bright warm-white text pixels retain high opacity floor (>= 240)!
    let mut bg_alpha_samples = 0usize;
    let mut high_opacity_text_pixels = 0usize;
    let mut amber_border_pixels = 0usize;
    for y in dirty.y..dirty.bottom() {
        for x in dirty.x..dirty.right() {
            let px = frame.pixel(x, y).unwrap();
            if px[3] == 0 {
                continue;
            }
            if px[3] >= 105 && px[3] <= 140 && px[0] < 30 && px[1] < 30 && px[2] < 35 {
                bg_alpha_samples += 1;
            }
            if px[3] >= 235 && px[0] >= 210 && px[1] >= 205 && px[2] >= 195 {
                high_opacity_text_pixels += 1;
            }
            if px[0] > px[2].saturating_add(40) && px[1] > px[2].saturating_add(20) {
                amber_border_pixels += 1;
            }
        }
    }
    assert!(
        bg_alpha_samples > 40,
        "expected semi-transparent pill background at opacity=0.50, found {bg_alpha_samples} samples"
    );
    assert!(
        high_opacity_text_pixels > 20,
        "expected high-opacity text pixels (>= 0.95) even when pill opacity=0.50, found {high_opacity_text_pixels}"
    );
    assert!(
        amber_border_pixels > 20,
        "expected dedicated amber border pixels on recommended label, found {amber_border_pixels}"
    );
}
