use std::sync::{Arc, Mutex};
use std::time::Duration;

use overlay::{
    Color, CoordSpace, LayerMask, OverlayLayer, OverlayPrimitive, OverlayRenderer, OverlayScene,
    RenderedFrame,
};
use platform::{
    CaptureBackendPreference, CapturePipeline, CropRect, FramePostProcessor, FrameSource,
    NoopOverlayBackend, OverlayBackend, OverlayCoordinatorCore, OverlayCoordinatorInput,
    OverlaySurface, OverlaySurfaceStatus, PixelFormat, PlatformError, PlatformHostConfig, RawFrame,
    TargetWindowGeometry, WindowCapturer, WindowInfo, WindowInspector, WindowSelector,
    WindowSnapshot, available_capture_backends, compute_client_crop,
    default_overlay_backend_with_config, is_browser_window, matches_window_selector,
    resolve_windows_client_crop, score_window_candidate, select_best_window,
};

const LAYER_A: OverlayLayer = OverlayLayer::new(0);
const LAYER_B: OverlayLayer = OverlayLayer::new(1);

fn mk_window(
    native_id: &str,
    class: &str,
    process_name: Option<&str>,
    title: &str,
    w: u32,
    h: u32,
    visible: bool,
) -> WindowInfo {
    WindowInfo {
        native_id: native_id.to_string(),
        class: class.to_string(),
        title: title.to_string(),
        process_name: process_name.map(ToOwned::to_owned),
        process_path: None,
        width: w,
        height: h,
        visible,
    }
}

#[test]
fn window_selector_matches_class_title_and_any_rules() {
    let multi = WindowSelector::Any {
        classes: vec!["ffxiv_dx11.exe".to_string(), "FFXIVGAME".to_string()],
        titles: vec!["最终幻想XIV".to_string(), "FINAL FANTASY XIV".to_string()],
    };
    assert!(matches_window_selector(
        &multi,
        "ffxiv_dx11.exe",
        "FINAL FANTASY XIV"
    ));
    assert!(matches_window_selector(&multi, "FFXIVGAME", "最终幻想XIV"));
    assert!(matches_window_selector(
        &WindowSelector::Title("最终幻想XIV".to_string()),
        "Other",
        "最终幻想XIV - 陆行鸟"
    ));
    assert!(!matches_window_selector(
        &multi,
        "firefox",
        "Mozilla Firefox"
    ));
}

#[test]
fn window_priority_matching_and_browser_filtering() {
    let ffxiv_sel = WindowSelector::Any {
        classes: vec!["ffxiv_dx11.exe".to_string(), "FFXIVGAME".to_string()],
        titles: vec!["最终幻想XIV".to_string(), "FINAL FANTASY XIV".to_string()],
    };

    // 1. Browser guide tabs containing the exact game title must be rejected on title-only match
    let chrome_guide = mk_window(
        "0x101",
        "Chrome_WidgetWin_1",
        Some("chrome.exe"),
        "最终幻想XIV 生产攻略 - Google Chrome",
        1920,
        1080,
        true,
    );
    let edge_guide = mk_window(
        "0x102",
        "Chrome_WidgetWin_1",
        Some("msedge.exe"),
        "FINAL FANTASY XIV Wiki - Microsoft Edge",
        1920,
        1080,
        true,
    );
    let firefox_guide = mk_window(
        "0x103",
        "MozillaWindowClass",
        Some("firefox.exe"),
        "最终幻想XIV - Mozilla Firefox",
        1920,
        1080,
        true,
    );
    assert!(is_browser_window("Chrome_WidgetWin_1", Some("chrome.exe")));
    assert!(is_browser_window("MozillaWindowClass", Some("firefox.exe")));
    assert!(!is_browser_window("FFXIVGAME", Some("ffxiv_dx11.exe")));

    assert!(
        select_best_window(
            &[
                chrome_guide.clone(),
                edge_guide.clone(),
                firefox_guide.clone(),
            ],
            &ffxiv_sel
        )
        .is_none(),
        "browser tabs with game titles must never be selected when game is not running"
    );
    assert!(
        score_window_candidate(&chrome_guide, &WindowSelector::Title("最终幻想XIV".into()))
            .is_none()
    );

    // 2. Process/class match beats title-only non-browser window
    let notepad = mk_window(
        "0x201",
        "Notepad",
        Some("notepad.exe"),
        "最终幻想XIV 笔记.txt",
        1200,
        800,
        true,
    );
    let ffxiv_main = mk_window(
        "0x301",
        "FFXIVGAME",
        Some("ffxiv_dx11.exe"),
        "最终幻想XIV",
        1920,
        1080,
        true,
    );
    let ffxiv_dummy = mk_window(
        "0x302",
        "FFXIVGAME",
        Some("ffxiv_dx11.exe"),
        "",
        0,
        0,
        false,
    );
    let candidates = [
        chrome_guide.clone(),
        notepad.clone(),
        ffxiv_dummy.clone(),
        ffxiv_main.clone(),
    ];
    let best = select_best_window(&candidates, &ffxiv_sel).expect("select ffxiv main");
    assert_eq!(best.native_id, "0x301");

    // 3. Exact NativeId has highest priority and works even for a specific window
    let pair = [chrome_guide.clone(), ffxiv_main.clone()];
    let by_id = select_best_window(&pair, &WindowSelector::NativeId("0X101".to_string()))
        .expect("exact native_id");
    assert_eq!(by_id.native_id, "0x101");
    assert!(
        score_window_candidate(&ffxiv_main, &WindowSelector::NativeId("0x301".into())).unwrap()
            > score_window_candidate(&ffxiv_main, &ffxiv_sel).unwrap()
    );
    assert!(
        score_window_candidate(&ffxiv_main, &ffxiv_sel).unwrap()
            > score_window_candidate(&notepad, &ffxiv_sel).unwrap()
    );
}

#[test]
fn raw_frame_client_crop_bgra_to_rgba_and_buffer_reuse() {
    // Build a 4x4 BGRA8 frame with padded stride = 20 bytes (4 extra padding bytes per row)
    let width = 4u32;
    let height = 4u32;
    let stride = 20u32;
    let mut bytes = vec![0u8; (stride * height) as usize];
    for y in 0..height {
        for x in 0..width {
            let off = (y * stride + x * 4) as usize;
            let r = (x * 40 + 10) as u8;
            let g = (y * 50 + 20) as u8;
            let b = ((x + y) * 30) as u8;
            // BGRA memory order with zero alpha (typical GDI XRGB/DIB behavior)
            bytes[off] = b;
            bytes[off + 1] = g;
            bytes[off + 2] = r;
            bytes[off + 3] = 0;
        }
    }

    let raw = RawFrame {
        width,
        height,
        stride,
        format: PixelFormat::Bgra8,
        bytes,
        client_crop: Some(CropRect {
            x: 1,
            y: 1,
            width: 2,
            height: 2,
        }),
        buffer_to_game_scale: 1.0,
    };

    let mut proc = FramePostProcessor::new();
    let (cw, ch, first_slice) = proc.process_into_scratch(&raw).expect("first process");
    assert_eq!((cw, ch), (2, 2));
    // Pixel (0,0) in crop corresponds to source (1,1): R=50, G=70, B=60, A=255
    assert_eq!(&first_slice[0..4], &[50, 70, 60, 255]);
    // Pixel (1,1) in crop corresponds to source (2,2): R=90, G=120, B=120, A=255
    assert_eq!(&first_slice[12..16], &[90, 120, 120, 255]);

    let ptr_after_first = proc.scratch_ptr();
    let cap_after_first = proc.scratch_capacity();

    // Second frame of same size must reuse the exact scratch buffer allocation
    let (cw2, ch2, _) = proc.process_into_scratch(&raw).expect("second process");
    assert_eq!((cw2, ch2), (2, 2));
    assert_eq!(proc.scratch_ptr(), ptr_after_first);
    assert_eq!(proc.scratch_capacity(), cap_after_first);

    // Owned RgbaImage conversion preserves exact cropped RGBA pixels
    let img = proc.process(raw).expect("owned image");
    assert_eq!(img.dimensions(), (2, 2));
    assert_eq!(img.get_pixel(0, 0).0, [50, 70, 60, 255]);
    assert_eq!(img.get_pixel(1, 0).0, [90, 70, 90, 255]);
    assert_eq!(img.get_pixel(0, 1).0, [50, 120, 90, 255]);
    assert_eq!(img.get_pixel(1, 1).0, [90, 120, 120, 255]);
}

#[test]
fn compute_client_crop_handles_windowed_dwm_frame_and_borderless() {
    // Windowed mode: DWM extended frame includes 8px border and 31px title bar
    assert_eq!(
        compute_client_crop((100, 50), (1936, 1119), (108, 81), (1920, 1080)),
        Some(CropRect {
            x: 8,
            y: 31,
            width: 1920,
            height: 1080,
        })
    );

    // Borderless fullscreen: client rect matches full captured buffer -> None (no crop needed)
    assert_eq!(
        compute_client_crop((0, 0), (2560, 1440), (0, 0), (2560, 1440)),
        None
    );

    // Clamping when client rect slightly exceeds captured texture
    assert_eq!(
        compute_client_crop((0, 0), (1000, 800), (10, 20), (1200, 900)),
        Some(CropRect {
            x: 10,
            y: 20,
            width: 990,
            height: 780,
        })
    );
}

struct MockInspector {
    state: Arc<Mutex<(Vec<WindowInfo>, Vec<WindowSnapshot>)>>,
}

impl WindowInspector for MockInspector {
    fn list_windows(&self) -> Result<Vec<WindowInfo>, PlatformError> {
        Ok(self.state.lock().unwrap().0.clone())
    }

    fn query_window(&self, native_id: &str) -> Result<WindowSnapshot, PlatformError> {
        self.state
            .lock()
            .unwrap()
            .1
            .iter()
            .find(|s| s.native_id.eq_ignore_ascii_case(native_id))
            .cloned()
            .ok_or_else(|| PlatformError::WindowNotFound(native_id.to_string()))
    }
}

struct MockFrameSource {
    id: &'static str,
    name: &'static str,
    fail_open: bool,
    fail_grab_after: Option<u32>,
    grab_count: u32,
    scale: f32,
    opened: bool,
    pixel_bgra: [u8; 4],
}

impl FrameSource for MockFrameSource {
    fn backend_id(&self) -> &'static str {
        self.id
    }

    fn display_name(&self) -> &'static str {
        self.name
    }

    fn open(&mut self, _native_id: &str) -> Result<(), PlatformError> {
        if self.fail_open {
            return Err(PlatformError::CaptureFailed(format!(
                "{} open failed",
                self.id
            )));
        }
        self.opened = true;
        Ok(())
    }

    fn grab(&mut self) -> Result<RawFrame, PlatformError> {
        if !self.opened {
            return Err(PlatformError::CaptureFailed("not open".to_string()));
        }
        if let Some(limit) = self.fail_grab_after
            && self.grab_count >= limit
        {
            return Err(PlatformError::CaptureFailed(format!(
                "{} grab failed",
                self.id
            )));
        }
        self.grab_count += 1;
        Ok(RawFrame {
            width: 2,
            height: 2,
            stride: 8,
            format: PixelFormat::Bgra8,
            bytes: self.pixel_bgra.repeat(4),
            client_crop: None,
            buffer_to_game_scale: self.scale,
        })
    }

    fn close(&mut self) {
        self.opened = false;
    }
}

#[test]
fn capture_pipeline_fallback_chain_tracks_backend_and_scale() {
    let win = mk_window(
        "0x42",
        "FFXIVGAME",
        Some("ffxiv_dx11.exe"),
        "FINAL FANTASY XIV",
        1920,
        1080,
        true,
    );
    let snap = WindowSnapshot {
        native_id: "0x42".to_string(),
        client_rect: TargetWindowGeometry {
            x: 10,
            y: 20,
            width: 1920,
            height: 1080,
            visible: true,
            dpi_scale: 1.5,
            is_foreground: true,
        },
        dpi_scale: 1.5,
        is_foreground: true,
        is_minimized: false,
        process_name: Some("ffxiv_dx11.exe".to_string()),
        process_path: None,
        class_name: "FFXIVGAME".to_string(),
        title: "FINAL FANTASY XIV".to_string(),
        monitor: None,
    };
    let inspector = MockInspector {
        state: Arc::new(Mutex::new((vec![win], vec![snap]))),
    };

    // Priority chain:
    // 1. primary fails on open
    // 2. secondary opens and succeeds once, then fails on 2nd grab
    // 3. tertiary takes over automatically with buffer_to_game_scale = 1.5
    let sources: Vec<Box<dyn FrameSource>> = vec![
        Box::new(MockFrameSource {
            id: "mock-wgc",
            name: "Mock WGC",
            fail_open: true,
            fail_grab_after: None,
            grab_count: 0,
            scale: 1.0,
            opened: false,
            pixel_bgra: [0, 0, 255, 255],
        }),
        Box::new(MockFrameSource {
            id: "mock-printwindow",
            name: "Mock PrintWindow",
            fail_open: false,
            fail_grab_after: Some(1),
            grab_count: 0,
            scale: 1.0,
            opened: false,
            pixel_bgra: [0, 255, 0, 255],
        }),
        Box::new(MockFrameSource {
            id: "mock-bitblt",
            name: "Mock BitBlt",
            fail_open: false,
            fail_grab_after: None,
            grab_count: 0,
            scale: 1.5,
            opened: false,
            pixel_bgra: [255, 0, 0, 255],
        }),
    ];

    let mut pipeline = CapturePipeline::new("mock-pipeline", inspector, sources);
    let info = pipeline
        .connect(&WindowSelector::Class("ffxiv_dx11.exe".to_string()))
        .expect("connect via fallback");
    assert_eq!(info.native_id, "0x42");
    assert_eq!(pipeline.backend_name(), "mock-printwindow");

    // 1st grab succeeds via secondary
    let f1 = pipeline.capture_frame().expect("first grab");
    assert_eq!(f1.backend, "mock-printwindow");
    assert_eq!(f1.backend_name.as_ref(), "Mock PrintWindow");
    assert_eq!(f1.buffer_to_game_scale, 1.0);
    assert_eq!(f1.image.get_pixel(0, 0).0, [0, 255, 0, 255]);

    // 2nd grab fails on secondary -> automatically degrades to tertiary
    let f2 = pipeline.capture_frame().expect("fallback grab");
    assert_eq!(f2.backend, "mock-bitblt");
    assert_eq!(f2.backend_name.as_ref(), "Mock BitBlt");
    assert_eq!(f2.buffer_to_game_scale, 1.5);
    assert_eq!(f2.image.get_pixel(0, 0).0, [0, 0, 255, 255]);
    assert_eq!(pipeline.last_buffer_to_game_scale(), 1.5);
    assert!(pipeline.last_elapsed().is_some());

    let geo = pipeline.target_geometry().expect("geo").expect("some geo");
    assert_eq!(geo.dpi_scale, 1.5);
    assert!(geo.is_foreground);
}

#[derive(Default)]
struct MockOverlaySurface {
    visible: bool,
    last_rect: Option<TargetWindowGeometry>,
    present_count: usize,
    set_visible_calls: Vec<bool>,
    last_frame_size: Option<(u32, u32)>,
}

impl OverlaySurface for MockOverlaySurface {
    fn backend_name(&self) -> &'static str {
        "mock-surface"
    }

    fn set_rect(&mut self, rect: TargetWindowGeometry) -> Result<(), PlatformError> {
        self.last_rect = Some(rect);
        Ok(())
    }

    fn set_visible(&mut self, visible: bool) -> Result<(), PlatformError> {
        self.visible = visible;
        self.set_visible_calls.push(visible);
        Ok(())
    }

    fn present(&mut self, frame: &RenderedFrame) -> Result<(), PlatformError> {
        self.present_count += 1;
        self.last_frame_size = Some((frame.width, frame.height));
        Ok(())
    }

    fn shutdown(&mut self) {
        self.visible = false;
    }

    fn status(&self) -> OverlaySurfaceStatus {
        OverlaySurfaceStatus {
            connected: true,
            surface_active: self.visible,
            visible: self.visible,
            bound_output: None,
            canvas_size: self.last_rect.map(|r| (r.width.max(1), r.height.max(1))),
            last_error: None,
        }
    }
}

#[test]
fn overlay_coordinator_hides_on_unfocus_and_minimize_and_deduplicates_present() {
    let win = mk_window(
        "0x99",
        "FFXIVGAME",
        Some("ffxiv_dx11.exe"),
        "FINAL FANTASY XIV",
        1280,
        720,
        true,
    );
    let snap = WindowSnapshot {
        native_id: "0x99".to_string(),
        client_rect: TargetWindowGeometry {
            x: 100,
            y: 50,
            width: 1280,
            height: 720,
            visible: true,
            dpi_scale: 1.0,
            is_foreground: true,
        },
        dpi_scale: 1.0,
        is_foreground: true,
        is_minimized: false,
        process_name: Some("ffxiv_dx11.exe".to_string()),
        process_path: None,
        class_name: "FFXIVGAME".to_string(),
        title: "FINAL FANTASY XIV".to_string(),
        monitor: None,
    };
    let shared = Arc::new(Mutex::new((vec![win], vec![snap])));
    let inspector = MockInspector {
        state: Arc::clone(&shared),
    };
    let mut surface = MockOverlaySurface::default();
    let mut core = OverlayCoordinatorCore::new(OverlayRenderer::new_bitmap_only());

    let mut scene = OverlayScene::new();
    scene.push(
        LAYER_A,
        OverlayPrimitive::Rect {
            space: CoordSpace::WindowFramePixel,
            x: 10.0,
            y: 10.0,
            width: 40.0,
            height: 40.0,
            fill: Some(Color::GREEN),
            stroke: None,
            radius: 2.0,
        },
    );

    let mut input = OverlayCoordinatorInput {
        enabled: true,
        target_selector: WindowSelector::Class("FFXIVGAME".to_string()),
        scene,
        scene_generation: 1,
        opacity: 0.9,
        layer_mask: LayerMask::only(LAYER_A),
        frame_size_hint: Some((1280, 720)),
        target_foreground_hint: None,
        font_bytes: None,
        font_generation: 0,
    };

    // 1. Focused & non-minimized -> shows and presents once
    let st1 = core.step(&inspector, &mut surface, &input, Duration::ZERO);
    assert!(st1.target_visible);
    assert!(st1.surface_active);
    assert!(surface.visible);
    assert_eq!(surface.present_count, 1);

    // 2. Identical scene & rect -> dirty check skips redundant present
    let st2 = core.step(&inspector, &mut surface, &input, Duration::ZERO);
    assert!(st2.target_visible);
    assert_eq!(surface.present_count, 1);

    // 3. Target loses foreground (!is_foreground) -> automatically hides
    shared.lock().unwrap().1[0].is_foreground = false;
    let st3 = core.step(&inspector, &mut surface, &input, Duration::ZERO);
    assert!(st3.target_found);
    assert!(!st3.target_visible);
    assert!(!surface.visible);
    assert_eq!(surface.present_count, 1);

    // 4. Target regains focus -> re-shows and re-presents
    shared.lock().unwrap().1[0].is_foreground = true;
    let st4 = core.step(&inspector, &mut surface, &input, Duration::ZERO);
    assert!(st4.target_visible);
    assert!(surface.visible);
    assert_eq!(surface.present_count, 2);

    // 5. Target minimizes (is_minimized = true) -> automatically hides
    shared.lock().unwrap().1[0].is_minimized = true;
    let st5 = core.step(&inspector, &mut surface, &input, Duration::ZERO);
    assert!(!st5.target_visible);
    assert!(!surface.visible);

    // 6. Restore from minimize, then hide via app-pushed target_foreground_hint = Some(false)
    shared.lock().unwrap().1[0].is_minimized = false;
    let _ = core.step(&inspector, &mut surface, &input, Duration::ZERO);
    assert!(surface.visible);

    input.target_foreground_hint = Some(false);
    let st6 = core.step(&inspector, &mut surface, &input, Duration::ZERO);
    assert!(!st6.target_visible);
    assert!(!surface.visible);

    // 7. Layer mask change triggers re-render when visible again
    input.target_foreground_hint = Some(true);
    input.layer_mask = LayerMask::only(LAYER_B);
    input.scene_generation += 1;
    let st7 = core.step(&inspector, &mut surface, &input, Duration::ZERO);
    assert!(st7.target_visible);
    assert!(surface.visible);
    assert_eq!(surface.present_count, 4);
}

#[test]
fn noop_overlay_backend_tracks_state_without_os_calls() {
    let backend = NoopOverlayBackend::new();
    assert!(!backend.is_enabled());
    backend.set_opacity(0.65);
    backend.set_layer_mask(LayerMask::only(LAYER_A));
    backend.set_target(WindowSelector::Title("TestWindow".to_string()));
    backend.update_scene(OverlayScene::new());
    backend.set_target_foreground(false);
    assert_eq!(backend.status().backend, "noop");
    assert!(!backend.status().surface_active);
    backend.shutdown();
}

#[test]
fn default_overlay_backend_starts_disabled_without_connecting() {
    let cfg = PlatformHostConfig {
        app_name: "test-app".to_string(),
        overlay_namespace: "test-app-overlay".to_string(),
        screen_capture_permission_hint: None,
        initial_target: Some(WindowSelector::Class("target_window".to_string())),
    };
    let backend = default_overlay_backend_with_config(cfg);
    assert!(!backend.is_enabled());
    let status = backend.status();
    assert!(!status.enabled);
    assert!(!status.connected);
    assert!(!status.surface_active);
    assert_eq!(status.target_window_class, "target_window");
    assert_eq!(status.frame_count, 0);
    backend.set_layer_mask(LayerMask::only(LAYER_A));
    backend.set_opacity(0.75);
    backend.update_scene(OverlayScene::new());
    backend.set_target_foreground(true);
    assert!(!backend.status().connected);
    backend.shutdown();
}

#[cfg(target_os = "linux")]
#[test]
fn hyprland_json_parsing_and_target_resolution_offline() {
    use platform::linux::{
        is_geometry_relevant_event, parse_clients_json, parse_monitors_json,
        resolve_target_viewport,
    };

    let monitors_json = r#"[
        {
            "id": 2,
            "name": "DP-4",
            "width": 3440,
            "height": 1440,
            "x": 0,
            "y": 0,
            "scale": 1.0666667,
            "transform": 0,
            "disabled": false,
            "focused": true,
            "activeWorkspace": { "id": 6, "name": "G" },
            "specialWorkspace": { "id": 0, "name": "" }
        }
    ]"#;
    let clients_json = r#"[
        {
            "address": "0x5bfffd766aa0",
            "mapped": true,
            "hidden": false,
            "at": [34, 78],
            "size": [3155, 1236],
            "workspace": { "id": 6, "name": "G" },
            "floating": false,
            "monitor": 2,
            "class": "sample_game.exe",
            "title": "Sample Window",
            "initialClass": "sample_game.exe",
            "initialTitle": "Sample Window"
        }
    ]"#;

    let monitors = parse_monitors_json(monitors_json).expect("parse monitors");
    let clients = parse_clients_json(clients_json).expect("parse clients");
    let target =
        resolve_target_viewport(&clients, &monitors, "sample_game.exe", Some((3357, 1284)))
            .expect("resolve target");

    assert_eq!(target.monitor_name, "DP-4");
    assert_eq!(target.window_address, "0x5bfffd766aa0");
    assert!(target.viewport.visible);
    assert_eq!(
        (target.viewport.frame_w, target.viewport.frame_h),
        (3357, 1284)
    );

    assert!(is_geometry_relevant_event("workspace>>6"));
    assert!(is_geometry_relevant_event("movewindow>>5bfffd766aa0,G"));
    assert!(!is_geometry_relevant_event("bell>>"));
}

#[test]
fn capture_backend_preference_serde_and_pipeline_selection_and_hotswitch() {
    // 1. Serde roundtrip and default compatibility
    #[derive(serde::Serialize, serde::Deserialize)]
    struct Wrapper {
        #[serde(default)]
        pref: CaptureBackendPreference,
    }
    let legacy: Wrapper = serde_json::from_str("{}").expect("legacy default");
    assert_eq!(legacy.pref, CaptureBackendPreference::Auto);
    for pref in [
        CaptureBackendPreference::Auto,
        CaptureBackendPreference::Wgc,
        CaptureBackendPreference::PrintWindow,
        CaptureBackendPreference::BitBlt,
        CaptureBackendPreference::WaylandCopyCapture,
        CaptureBackendPreference::HyprlandToplevelExport,
        CaptureBackendPreference::CgWindowList,
    ] {
        let json = serde_json::to_string(&pref).expect("serialize");
        let back: CaptureBackendPreference = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back, pref);
    }

    let opts = available_capture_backends();
    assert!(!opts.is_empty());
    assert_eq!(opts[0].preference, CaptureBackendPreference::Auto);

    // 2. CapturePipeline honors locked preference and hot-switches cleanly at runtime
    let win = mk_window(
        "0x77",
        "FFXIVGAME",
        Some("ffxiv_dx11.exe"),
        "最终幻想XIV",
        1920,
        1080,
        true,
    );
    let snap = WindowSnapshot {
        native_id: "0x77".to_string(),
        client_rect: TargetWindowGeometry {
            x: 0,
            y: 0,
            width: 1920,
            height: 1080,
            visible: true,
            dpi_scale: 1.0,
            is_foreground: true,
        },
        dpi_scale: 1.0,
        is_foreground: true,
        is_minimized: false,
        process_name: Some("ffxiv_dx11.exe".to_string()),
        process_path: Some(std::path::PathBuf::from(
            r"D:\最终幻想XIV\game\ffxiv_dx11.exe",
        )),
        class_name: "FFXIVGAME".to_string(),
        title: "最终幻想XIV".to_string(),
        monitor: None,
    };
    let inspector = MockInspector {
        state: Arc::new(Mutex::new((vec![win], vec![snap]))),
    };
    let sources: Vec<Box<dyn FrameSource>> = vec![
        Box::new(MockFrameSource {
            id: "windows-wgc",
            name: "Windows.Graphics.Capture (WGC)",
            fail_open: false,
            fail_grab_after: Some(0), // simulates WGC grab failure
            grab_count: 0,
            scale: 1.0,
            opened: false,
            pixel_bgra: [0, 0, 255, 255],
        }),
        Box::new(MockFrameSource {
            id: "windows-printwindow",
            name: "PrintWindow (GDI)",
            fail_open: false,
            fail_grab_after: None,
            grab_count: 0,
            scale: 1.0,
            opened: false,
            pixel_bgra: [0, 255, 0, 255],
        }),
        Box::new(MockFrameSource {
            id: "windows-bitblt",
            name: "BitBlt (GDI)",
            fail_open: false,
            fail_grab_after: None,
            grab_count: 0,
            scale: 1.0,
            opened: false,
            pixel_bgra: [255, 0, 0, 255],
        }),
    ];

    let mut pipeline = CapturePipeline::new("mock-win", inspector, sources)
        .with_preference(CaptureBackendPreference::PrintWindow);
    pipeline
        .connect(&WindowSelector::Class("ffxiv_dx11.exe".to_string()))
        .expect("connect with locked PrintWindow");
    let f1 = pipeline.capture_frame().expect("grab printwindow");
    assert_eq!(f1.backend, "windows-printwindow");
    assert_eq!(f1.image.get_pixel(0, 0).0, [0, 255, 0, 255]);

    // Hot-switch to BitBlt without recreating pipeline
    pipeline.set_capture_preference(CaptureBackendPreference::BitBlt);
    assert_eq!(
        pipeline.capture_preference(),
        CaptureBackendPreference::BitBlt
    );
    let f2 = pipeline
        .capture_frame()
        .expect("grab bitblt after hot switch");
    assert_eq!(f2.backend, "windows-bitblt");
    assert_eq!(f2.image.get_pixel(0, 0).0, [0, 0, 255, 255]);

    // Hot-switch to locked failing WGC -> returns explicit error (no silent fallback)
    pipeline.set_capture_preference(CaptureBackendPreference::Wgc);
    let err = pipeline
        .capture_frame()
        .expect_err("locked failing WGC must return explicit diagnostic error");
    assert!(
        err.to_string().contains("WGC"),
        "expected diagnostic mentioning WGC, got: {err}"
    );

    // Hot-switch back to Auto -> WGC fails grab and auto-falls back to PrintWindow
    pipeline.set_capture_preference(CaptureBackendPreference::Auto);
    let f3 = pipeline
        .capture_frame()
        .expect("auto fallback to printwindow");
    assert_eq!(f3.backend, "windows-printwindow");
}

#[test]
fn resolve_windows_client_crop_handles_windowed_titlebar_dpi_and_fallbacks() {
    // DWM outer rect: left=100, top=50, right=1742, bottom=917 (size 1642x867)
    // GetWindowRect (with 7px invisible shadow): left=93, top=50, right=1749, bottom=924 (size 1656x874)
    // Client rect: origin=(108, 81), size=1626x828 (8px left/right/bottom border + 31px titlebar)
    let dwm = Some((100, 50, 100 + 1642, 50 + 867));
    let win = Some((93, 50, 93 + 1656, 50 + 874));

    // 1. Classic Windows 11 windowed FFXIV (WGC matches DWM frame 1642x867)
    assert_eq!(
        resolve_windows_client_crop((1642, 867), dwm, win, (108, 81), (1626, 828)),
        Some(CropRect {
            x: 8,
            y: 31,
            width: 1626,
            height: 828,
        })
    );

    // 2. When WGC captures GetWindowRect bounds (including 7px invisible shadow), pick GetWindowRect over DWM
    assert_eq!(
        resolve_windows_client_crop((1656, 874), dwm, win, (108, 81), (1626, 828)),
        Some(CropRect {
            x: 15,
            y: 31,
            width: 1626,
            height: 828,
        })
    );

    // 3. Client-only capture (borderless or already cropped) -> None
    assert_eq!(
        resolve_windows_client_crop((1626, 828), dwm, win, (108, 81), (1626, 828)),
        None
    );

    // 4. Mixed-DPI proportional mapping (WGC captures 1.25x physical texture while Win32 reports logical coords)
    let dpi_crop = resolve_windows_client_crop((2052, 1084), dwm, None, (108, 81), (1626, 828))
        .expect("mixed-DPI crop must be computed");
    assert!((dpi_crop.x as i32 - 10).abs() <= 1);
    assert!((dpi_crop.y as i32 - 39).abs() <= 1);
    assert!((dpi_crop.width as i32 - 2032).abs() <= 2);
    assert!((dpi_crop.height as i32 - 1035).abs() <= 2);

    // 5. Fallback when both DWM and GetWindowRect fail: derives centered horizontal border & top titlebar offset
    assert_eq!(
        resolve_windows_client_crop((1642, 867), None, None, (108, 81), (1626, 828)),
        Some(CropRect {
            x: 8,
            y: 31,
            width: 1626,
            height: 828,
        })
    );
}

#[test]
fn resolve_windows_client_crop_handles_maximized_window_all_wgc_surface_variants() {
    // Classic Windows 10/11 maximized WS_OVERLAPPEDWINDOW on 1920x1080 (40px taskbar -> workarea 1920x1040):
    // - GetWindowRect overhangs 8px off-screen on all 4 sides: (-8, -8, 1928, 1048) -> 1936x1056
    // - DWMWA_EXTENDED_FRAME_BOUNDS aligns to monitor workarea: (0, 0, 1920, 1040) -> 1920x1040
    // - ClientToScreen + GetClientRect: origin=(0, 31), bottom=1040 -> size 1920x1009
    let win = Some((-8, -8, 1928, 1048));
    let dwm = Some((0, 0, 1920, 1040));
    let client_origin = (0, 31);
    let client_size = (1920, 1009);

    // 1. WGC captures full GetWindowRect surface (1936x1056): strip 8px left + 39px top (8px overhang + 31px titlebar)
    assert_eq!(
        resolve_windows_client_crop((1936, 1056), dwm, win, client_origin, client_size),
        Some(CropRect {
            x: 8,
            y: 39,
            width: 1920,
            height: 1009,
        })
    );

    // 2. WGC strips left/right/bottom 8px invisible borders but retains the top 8px off-screen overhang (1920x1048):
    //    must NOT trigger mixed-DPI proportional scaling (which previously yielded y=31, h=1017 -> +8px shift!).
    assert_eq!(
        resolve_windows_client_crop((1920, 1048), dwm, win, client_origin, client_size),
        Some(CropRect {
            x: 0,
            y: 39,
            width: 1920,
            height: 1009,
        })
    );

    // 3. WGC captures DWM visible workarea bounds (1920x1040): strip 31px titlebar only
    assert_eq!(
        resolve_windows_client_crop((1920, 1040), dwm, win, client_origin, client_size),
        Some(CropRect {
            x: 0,
            y: 31,
            width: 1920,
            height: 1009,
        })
    );

    // 4. Windows 11 DWM returning unclipped maximized bounds (-8,-8,1928,1048) while WGC clamps to 1920x1040:
    //    must keep exact 1920x1009 client size and y=31 (not proportional-scaled 1904x994!).
    assert_eq!(
        resolve_windows_client_crop((1920, 1040), win, win, client_origin, client_size),
        Some(CropRect {
            x: 0,
            y: 31,
            width: 1920,
            height: 1009,
        })
    );

    // 5. Win11 48px taskbar (workarea 1920x1032, visible maximized titlebar 23px: client=(0,23,1920,1009)):
    //    WGC captures 1920x1040 (retaining top 8px overhang) -> must strip 31px (8 + 23), exact 1920x1009
    let win11 = Some((-8, -8, 1928, 1040));
    let dwm11 = Some((0, 0, 1920, 1032));
    assert_eq!(
        resolve_windows_client_crop((1920, 1040), dwm11, win11, (0, 23), (1920, 1009)),
        Some(CropRect {
            x: 0,
            y: 31,
            width: 1920,
            height: 1009,
        })
    );

    // 6. Borderless fullscreen (1920x1080 client == captured): no crop
    assert_eq!(
        resolve_windows_client_crop(
            (1920, 1080),
            Some((0, 0, 1920, 1080)),
            Some((0, 0, 1920, 1080)),
            (0, 0),
            (1920, 1080)
        ),
        None
    );
}

struct MockPhysicalOverlaySurface {
    last_frame_dims: Arc<Mutex<Option<(u32, u32)>>>,
    last_frame: Arc<Mutex<Option<RenderedFrame>>>,
    visible: bool,
}

impl OverlaySurface for MockPhysicalOverlaySurface {
    fn backend_name(&self) -> &'static str {
        "mock-windows-physical"
    }

    fn uses_physical_pixels(&self) -> bool {
        true
    }

    fn set_rect(&mut self, _geom: TargetWindowGeometry) -> Result<(), PlatformError> {
        Ok(())
    }

    fn set_visible(&mut self, visible: bool) -> Result<(), PlatformError> {
        self.visible = visible;
        Ok(())
    }

    fn present(&mut self, frame: &RenderedFrame) -> Result<(), PlatformError> {
        *self.last_frame_dims.lock().unwrap() = Some((frame.width, frame.height));
        *self.last_frame.lock().unwrap() = Some(frame.clone());
        Ok(())
    }

    fn shutdown(&mut self) {
        self.visible = false;
    }

    fn status(&self) -> OverlaySurfaceStatus {
        OverlaySurfaceStatus {
            connected: true,
            surface_active: self.visible,
            visible: self.visible,
            bound_output: None,
            canvas_size: *self.last_frame_dims.lock().unwrap(),
            last_error: None,
        }
    }
}

#[test]
fn overlay_coordinator_physical_pixel_surface_keeps_exact_1to1_mapping_across_dpi() {
    for dpi in [1.0f32, 1.25, 1.5] {
        let dims_slot = Arc::new(Mutex::new(None));
        let frame_slot = Arc::new(Mutex::new(None));
        let mut surface = MockPhysicalOverlaySurface {
            last_frame_dims: Arc::clone(&dims_slot),
            last_frame: Arc::clone(&frame_slot),
            visible: false,
        };
        let win = mk_window(
            "0x77",
            "FFXIVGAME",
            Some("ffxiv_dx11.exe"),
            "最终幻想XIV",
            1626,
            828,
            true,
        );
        let snap = WindowSnapshot {
            native_id: "0x77".to_string(),
            client_rect: TargetWindowGeometry {
                x: 108,
                y: 81,
                width: 1626,
                height: 828,
                dpi_scale: dpi,
                is_foreground: true,
                visible: true,
            },
            dpi_scale: dpi,
            is_foreground: true,
            is_minimized: false,
            process_name: Some("ffxiv_dx11.exe".to_string()),
            process_path: None,
            class_name: "FFXIVGAME".to_string(),
            title: "最终幻想XIV".to_string(),
            monitor: None,
        };
        let inspector = MockInspector {
            state: Arc::new(Mutex::new((vec![win], vec![snap]))),
        };
        let mut core = OverlayCoordinatorCore::new(OverlayRenderer::new_bitmap_only());

        // Place a solid red dot at WindowFramePixel (800, 600) in a 1626x828 client frame.
        let mut scene = OverlayScene::new();
        scene.push(
            LAYER_A,
            OverlayPrimitive::Rect {
                space: CoordSpace::WindowFramePixel,
                x: 800.0,
                y: 600.0,
                width: 24.0,
                height: 24.0,
                fill: Some(Color::rgba(255, 0, 0, 255)),
                stroke: None,
                radius: 0.0,
            },
        );
        let input = OverlayCoordinatorInput {
            enabled: true,
            target_selector: WindowSelector::Class("FFXIVGAME".to_string()),
            scene,
            scene_generation: 1,
            opacity: 1.0,
            layer_mask: LayerMask::only(LAYER_A),
            frame_size_hint: Some((1626, 828)),
            target_foreground_hint: Some(true),
            font_bytes: None,
            font_generation: 0,
        };
        let st = core.step(&inspector, &mut surface, &input, Duration::ZERO);
        assert!(st.surface_active);
        assert_eq!(*dims_slot.lock().unwrap(), Some((1626, 828)));
        let rendered = frame_slot.lock().unwrap().clone().expect("rendered frame");
        let idx = ((612 * 1626 + 812) * 4) as usize;
        assert!(
            rendered.rgba_premul[idx] > 200 && rendered.rgba_premul[idx + 3] > 200,
            "dpi={dpi}: pixel at (812,612) must hit exact 1:1 WindowFramePixel rect without DPI drift, got {:?}",
            &rendered.rgba_premul[idx..idx + 4]
        );
    }
}
