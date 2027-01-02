use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use overlay::{
    Color, CoordSpace, LayerMask, OverlayLayer, OverlayPrimitive, OverlayRenderer, OverlayScene,
    RenderedFrame,
};
use platform::{
    CaptureBackendPreference, CapturePipeline, ClientSizeHint, CropRect, FramePostProcessor,
    FrameSource, MacosClientCropResult, NoopOverlayBackend, OverlayBackend, OverlayCoordinator,
    OverlayCoordinatorCore, OverlayCoordinatorInput, OverlaySurface, OverlaySurfaceStatus,
    PixelFormat, PlatformError, PlatformHostConfig, RawFrame, TargetWindowGeometry,
    WIN32_OVERLAY_PRESENT_FAILURE_THRESHOLD, WgcStaleFrameDecision, Win32OverlayPresentHealth,
    Win32OverlayZOrderState, Win32VisibilityAction, WindowCapturer, WindowInfo, WindowInspector,
    WindowSelector, WindowSnapshot, available_capture_backends, compute_client_crop,
    default_overlay_backend_with_config, evaluate_wgc_stale_frame, is_browser_window,
    is_windows_target_overlay_foreground, matches_window_selector, resolve_macos_client_crop,
    resolve_windows_client_crop, score_window_candidate, select_best_window,
    should_skip_window_pid, snapshot_matches_selector,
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
        title_guarded_classes: vec!["wine*".to_string()],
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
    assert!(!matches_window_selector(&multi, "kitty", "最终幻想XIV"));
}

#[test]
fn window_priority_matching_and_browser_filtering() {
    let ffxiv_sel = WindowSelector::Any {
        classes: vec![
            "ffxiv_dx11.exe".to_string(),
            "ffxiv.exe".to_string(),
            "FFXIVGAME".to_string(),
        ],
        title_guarded_classes: Vec::new(),
        titles: vec!["最终幻想XIV".to_string(), "FINAL FANTASY XIV".to_string()],
    };

    // 1. Browser guide tabs containing the exact game title must be rejected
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

    // 2. Non-game window with matching title substring is strictly rejected by `WindowSelector::Any`,
    //    while `WindowSelector::Title` still works for explicit title-only queries.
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
    assert!(score_window_candidate(&notepad, &ffxiv_sel).is_none());
    assert!(
        score_window_candidate(&notepad, &WindowSelector::Title("最终幻想XIV".into())).is_some()
    );

    // 3. Exact NativeId has highest priority and works even for a specific window
    let pair = [chrome_guide.clone(), ffxiv_main.clone()];
    let by_id = select_best_window(&pair, &WindowSelector::NativeId("0X101".to_string()))
        .expect("exact native_id");
    assert_eq!(by_id.native_id, "0x101");
    assert!(
        score_window_candidate(&ffxiv_main, &WindowSelector::NativeId("0x301".into())).unwrap()
            > score_window_candidate(&ffxiv_main, &ffxiv_sel).unwrap()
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
        font_set: None,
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
            font_set: None,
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

fn mk_window_with_path(
    native_id: &str,
    class: &str,
    process_name: Option<&str>,
    process_path: Option<&str>,
    title: &str,
) -> WindowInfo {
    WindowInfo {
        native_id: native_id.to_string(),
        class: class.to_string(),
        title: title.to_string(),
        process_name: process_name.map(ToOwned::to_owned),
        process_path: process_path.map(PathBuf::from),
        width: 1920,
        height: 1080,
        visible: true,
    }
}

fn mk_snapshot(
    native_id: &str,
    class_name: &str,
    process_name: Option<&str>,
    process_path: Option<&str>,
    title: &str,
) -> WindowSnapshot {
    WindowSnapshot {
        native_id: native_id.to_string(),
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
        process_name: process_name.map(ToOwned::to_owned),
        process_path: process_path.map(PathBuf::from),
        class_name: class_name.to_string(),
        title: title.to_string(),
        monitor: None,
    }
}

#[test]
fn positive_identity_whitelist_covers_windows_linux_macos_and_rejects_terminals_and_launchers() {
    // 1. Windows selector: requires FFXIVGAME or ffxiv_dx11.exe / ffxiv.exe
    let win_sel = WindowSelector::Any {
        classes: vec![
            "FFXIVGAME".to_string(),
            "ffxiv_dx11.exe".to_string(),
            "ffxiv.exe".to_string(),
        ],
        title_guarded_classes: Vec::new(),
        titles: vec!["最终幻想XIV".to_string(), "FINAL FANTASY XIV".to_string()],
    };
    let win_native = mk_window_with_path(
        "0x10",
        "FFXIVGAME",
        Some("ffxiv_dx11.exe"),
        Some(r"D:\最终幻想XIV\game\ffxiv_dx11.exe"),
        "最终幻想XIV",
    );
    let win_dx9 = mk_window_with_path(
        "0x11",
        "ffxivgame",
        Some("ffxiv.exe"),
        None,
        "FINAL FANTASY XIV",
    );
    assert!(score_window_candidate(&win_native, &win_sel).is_some());
    assert!(score_window_candidate(&win_dx9, &win_sel).is_some());

    for win_negative in [
        mk_window_with_path(
            "0x12",
            "CabinetWClass",
            Some("explorer.exe"),
            Some(r"C:\Windows\explorer.exe"),
            "My Games\\FINAL FANTASY XIV - A Realm Reborn",
        ),
        mk_window_with_path(
            "0x13",
            "CASCADIA_HOSTING_WINDOW_CLASS",
            Some("WindowsTerminal.exe"),
            None,
            "最终幻想XIV",
        ),
        mk_window_with_path(
            "0x14",
            "Chrome_WidgetWin_1",
            Some("Code.exe"),
            None,
            "FINAL FANTASY XIV - Visual Studio Code",
        ),
        mk_window_with_path(
            "0x15",
            "TWINCONTROL",
            Some("wegame.exe"),
            None,
            "最终幻想XIV - WeGame",
        ),
        mk_window_with_path(
            "0x16",
            "TXGuiFoundation",
            Some("QQ.exe"),
            None,
            "最终幻想XIV",
        ),
    ] {
        assert!(
            score_window_candidate(&win_negative, &win_sel).is_none(),
            "Windows selector must reject: {win_negative:?}"
        );
    }

    // 2. Linux Hyprland/Wayland selector
    let linux_sel = WindowSelector::Any {
        classes: vec![
            "ffxiv_dx11.exe".to_string(),
            "ffxiv.exe".to_string(),
            "FFXIVGAME".to_string(),
            "steam_app_39210".to_string(),
            "steam_app_312060".to_string(),
        ],
        title_guarded_classes: vec!["wine*".to_string()],
        titles: vec!["最终幻想XIV".to_string(), "FINAL FANTASY XIV".to_string()],
    };
    let linux_wine_class = mk_window_with_path(
        "0x20",
        "ffxiv_dx11.exe",
        Some("ffxiv_dx11.exe"),
        None,
        "FINAL FANTASY XIV",
    );
    let linux_steam = mk_window_with_path(
        "0x21",
        "steam_app_39210",
        Some("steam_app_39210"),
        None,
        "FINAL FANTASY XIV",
    );
    let linux_cmdline_only = mk_window_with_path(
        "0x22",
        "wine64-preloader",
        Some("wine64-preloader"),
        Some("/home/user/LinuxGames/ffxiv/game/ffxiv_dx11.exe"),
        "",
    );
    let linux_preloader_exact = mk_window_with_path(
        "0x23",
        "wine64-preloader",
        Some("wine64-preloader"),
        None,
        "FINAL FANTASY XIV",
    );
    let linux_preloader_cn =
        mk_window_with_path("0x24", "wine64-preloader", None, None, " 最终幻想XIV ");
    assert!(score_window_candidate(&linux_wine_class, &linux_sel).is_some());
    assert!(score_window_candidate(&linux_steam, &linux_sel).is_some());
    assert!(score_window_candidate(&linux_cmdline_only, &linux_sel).is_some());
    assert!(score_window_candidate(&linux_preloader_exact, &linux_sel).is_some());
    assert!(score_window_candidate(&linux_preloader_cn, &linux_sel).is_some());
    // process_path proof has higher priority than class-only and guarded wine* fallback
    assert!(
        score_window_candidate(&linux_cmdline_only, &linux_sel).unwrap()
            > score_window_candidate(&linux_wine_class, &linux_sel).unwrap()
    );
    assert!(
        score_window_candidate(&linux_wine_class, &linux_sel).unwrap()
            > score_window_candidate(&linux_preloader_exact, &linux_sel).unwrap()
    );

    for linux_negative in [
        mk_window_with_path(
            "0x30",
            "kitty",
            Some("kitty"),
            None,
            "~/LinuxGames/ffxiv/game/sqpack (find: Linux)",
        ),
        mk_window_with_path(
            "0x31",
            "com.mitchellh.ghostty",
            Some("ghostty"),
            None,
            "My Games/FINAL FANTASY XIV - A Realm Reborn",
        ),
        mk_window_with_path(
            "0x32",
            "Alacritty",
            Some("alacritty"),
            None,
            "FINAL FANTASY XIV",
        ),
        mk_window_with_path(
            "0x33",
            "org.wezfurlong.wezterm",
            Some("wezterm"),
            None,
            "最终幻想XIV",
        ),
        mk_window_with_path("0x34", "foot", Some("foot"), None, "FINAL FANTASY XIV"),
        mk_window_with_path(
            "0x35",
            "wine64-preloader",
            Some("wine64-preloader"),
            None,
            "My Games/FINAL FANTASY XIV - A Realm Reborn",
        ),
        mk_window_with_path(
            "0x36",
            "wine64-preloader",
            Some("wine64-preloader"),
            None,
            "Wine configuration",
        ),
    ] {
        assert!(
            score_window_candidate(&linux_negative, &linux_sel).is_none(),
            "Linux selector must reject: {linux_negative:?}"
        );
    }

    // 3. macOS selector
    let macos_sel = WindowSelector::Any {
        classes: vec![
            "FINAL FANTASY XIV ONLINE".to_string(),
            "ffxiv_dx11.exe".to_string(),
            "ffxiv.exe".to_string(),
        ],
        title_guarded_classes: vec!["XIV on Mac".to_string(), "wine*".to_string()],
        titles: vec!["最终幻想XIV".to_string(), "FINAL FANTASY XIV".to_string()],
    };
    assert!(
        score_window_candidate(
            &mk_window_with_path(
                "100",
                "FINAL FANTASY XIV ONLINE",
                Some("FINAL FANTASY XIV ONLINE"),
                None,
                "FINAL FANTASY XIV",
            ),
            &macos_sel
        )
        .is_some()
    );
    assert!(
        score_window_candidate(
            &mk_window_with_path(
                "101",
                "XIV on Mac",
                Some("XIV on Mac"),
                None,
                "FINAL FANTASY XIV",
            ),
            &macos_sel
        )
        .is_some()
    );
    assert!(
        score_window_candidate(
            &mk_window_with_path(
                "102",
                "wine64-preloader",
                Some("wine64-preloader"),
                None,
                "最终幻想XIV",
            ),
            &macos_sel
        )
        .is_some()
    );

    for mac_negative in [
        mk_window_with_path(
            "110",
            "XIV on Mac",
            Some("XIV on Mac"),
            None,
            "XIV on Mac Settings",
        ),
        mk_window_with_path("111", "XIV on Mac", Some("XIV on Mac"), None, "XIV on Mac"),
        mk_window_with_path("112", "XIV on Mac", Some("XIV on Mac"), None, ""),
        mk_window_with_path(
            "113",
            "Finder",
            Some("Finder"),
            None,
            "FINAL FANTASY XIV - A Realm Reborn",
        ),
        mk_window_with_path("114", "iTerm2", Some("iTerm2"), None, "FINAL FANTASY XIV"),
        mk_window_with_path("115", "Terminal", Some("Terminal"), None, "最终幻想XIV"),
        mk_window_with_path(
            "116",
            "Code",
            Some("Code"),
            None,
            "FINAL FANTASY XIV - Visual Studio Code",
        ),
    ] {
        assert!(
            score_window_candidate(&mac_negative, &macos_sel).is_none(),
            "macOS selector must reject: {mac_negative:?}"
        );
    }

    // 4. Serde backwards compatibility when `title_guarded_classes` is omitted in legacy JSON
    let legacy_json = r#"{"Any":{"classes":["FFXIVGAME"],"titles":["FINAL FANTASY XIV"]}}"#;
    let parsed: WindowSelector = serde_json::from_str(legacy_json).expect("legacy Any serde");
    assert_eq!(
        parsed,
        WindowSelector::Any {
            classes: vec!["FFXIVGAME".to_string()],
            title_guarded_classes: Vec::new(),
            titles: vec!["FINAL FANTASY XIV".to_string()],
        }
    );
}

#[cfg(target_os = "linux")]
#[test]
fn hyprland_client_matches_selector_honors_process_path_and_rejects_terminals() {
    use platform::linux::{
        parse_clients_json, parse_monitors_json, resolve_target_viewport_by_selector,
    };

    let linux_sel = WindowSelector::Any {
        classes: vec![
            "ffxiv_dx11.exe".to_string(),
            "ffxiv.exe".to_string(),
            "FFXIVGAME".to_string(),
            "steam_app_39210".to_string(),
            "steam_app_312060".to_string(),
        ],
        title_guarded_classes: vec!["wine*".to_string()],
        titles: vec!["最终幻想XIV".to_string(), "FINAL FANTASY XIV".to_string()],
    };

    let monitors = parse_monitors_json(
        r#"[{"id":1,"name":"DP-1","width":2560,"height":1440,"x":0,"y":0,"scale":1.0,"activeWorkspace":{"id":1,"name":"1"}}]"#,
    )
    .expect("monitors");
    let clients = parse_clients_json(
        r#"[
            {
                "address": "0xaaa1",
                "mapped": true,
                "hidden": false,
                "at": [0, 0],
                "size": [1920, 1080],
                "workspace": {"id": 1, "name": "1"},
                "monitor": 1,
                "class": "kitty",
                "title": "~/LinuxGames/ffxiv/game/sqpack (find: Linux)",
                "initialClass": "kitty",
                "initialTitle": "My Games/FINAL FANTASY XIV - A Realm Reborn"
            },
            {
                "address": "0xaaa2",
                "mapped": true,
                "hidden": false,
                "at": [0, 0],
                "size": [1920, 1080],
                "workspace": {"id": 1, "name": "1"},
                "monitor": 1,
                "class": "wine64-preloader",
                "title": "My Games/FINAL FANTASY XIV - A Realm Reborn",
                "initialClass": "wine64-preloader",
                "initialTitle": "FINAL FANTASY XIV"
            },
            {
                "address": "0xaaa3",
                "mapped": true,
                "hidden": false,
                "at": [0, 0],
                "size": [1920, 1080],
                "workspace": {"id": 1, "name": "1"},
                "monitor": 1,
                "class": "steam_app_39210",
                "title": "FINAL FANTASY XIV",
                "initialClass": "steam_app_39210",
                "initialTitle": ""
            }
        ]"#,
    )
    .expect("clients");

    // Terminal with directory title is rejected
    assert!(!clients[0].matches_selector(&linux_sel));
    // Wine wrapper whose current title is a substring (not exact) is rejected without process_path
    assert!(!clients[1].matches_selector(&linux_sel));
    // Same Wine wrapper IS accepted when `/proc/<pid>/cmdline` proves `ffxiv_dx11.exe`
    assert!(clients[1].matches_selector_with_process_path(
        &linux_sel,
        Some(std::path::Path::new(
            "/home/user/LinuxGames/ffxiv/game/ffxiv_dx11.exe"
        )),
    ));
    // Steam Proton client is accepted and chosen over terminal + unverified wrapper
    let resolved = resolve_target_viewport_by_selector(&clients, &monitors, &linux_sel, None)
        .expect("must select steam_app_39210");
    assert_eq!(resolved.window_address, "0xaaa3");
}

#[test]
fn overlay_coordinator_and_capture_pipeline_unbind_when_bound_window_no_longer_matches() {
    let linux_sel = WindowSelector::Any {
        classes: vec!["ffxiv_dx11.exe".to_string(), "FFXIVGAME".to_string()],
        title_guarded_classes: vec!["wine*".to_string()],
        titles: vec!["最终幻想XIV".to_string(), "FINAL FANTASY XIV".to_string()],
    };

    // Start with a `wine64-preloader` window matching via exact title.
    let wine_win = mk_window_with_path(
        "0x501",
        "wine64-preloader",
        Some("wine64-preloader"),
        None,
        "FINAL FANTASY XIV",
    );
    let wine_snap = mk_snapshot(
        "0x501",
        "wine64-preloader",
        Some("wine64-preloader"),
        None,
        "FINAL FANTASY XIV",
    );

    let shared = Arc::new(Mutex::new((vec![wine_win], vec![wine_snap])));
    let overlay_inspector = MockInspector {
        state: Arc::clone(&shared),
    };
    let capture_inspector = MockInspector {
        state: Arc::clone(&shared),
    };

    let mut surface = MockOverlaySurface::default();
    let mut core = OverlayCoordinatorCore::new(OverlayRenderer::new_bitmap_only());
    let mut scene = OverlayScene::new();
    scene.push(
        LAYER_A,
        OverlayPrimitive::Rect {
            space: CoordSpace::WindowFramePixel,
            x: 0.0,
            y: 0.0,
            width: 32.0,
            height: 32.0,
            fill: Some(Color::GREEN),
            stroke: None,
            radius: 0.0,
        },
    );
    let input = OverlayCoordinatorInput {
        enabled: true,
        target_selector: linux_sel.clone(),
        scene,
        scene_generation: 1,
        opacity: 0.9,
        layer_mask: LayerMask::only(LAYER_A),
        frame_size_hint: Some((1920, 1080)),
        target_foreground_hint: None,
        font_bytes: None,
        font_set: None,
        font_generation: 0,
    };

    let sources: Vec<Box<dyn FrameSource>> = vec![Box::new(MockFrameSource {
        id: "mock-src",
        name: "Mock",
        fail_open: false,
        fail_grab_after: None,
        grab_count: 0,
        scale: 1.0,
        opened: false,
        pixel_bgra: [10, 20, 30, 255],
    })];
    let mut pipeline = CapturePipeline::new("mock", capture_inspector, sources)
        .with_geometry_cache_ttl(Duration::ZERO);

    // 1. Initial bind succeeds on both overlay and capture pipeline
    let st1 = core.step(
        &overlay_inspector,
        &mut surface,
        &input,
        Duration::from_secs(60),
    );
    assert!(st1.target_found);
    assert!(st1.target_visible);
    assert!(surface.visible);

    let bound_info = pipeline.connect(&linux_sel).expect("initial connect");
    assert_eq!(bound_info.native_id, "0x501");
    assert!(pipeline.target_geometry().expect("geo").is_some());
    assert!(pipeline.capture_frame().is_ok());

    // 2. Window title changes to non-game title -> must immediately unbind (no sticky binding!)
    {
        let mut guard = shared.lock().unwrap();
        guard.0[0].title = "~/LinuxGames/ffxiv/game/sqpack".to_string();
        guard.1[0].title = "~/LinuxGames/ffxiv/game/sqpack".to_string();
    }
    let st2 = core.step(
        &overlay_inspector,
        &mut surface,
        &input,
        Duration::from_secs(60),
    );
    assert!(
        !st2.target_found,
        "overlay must unbind immediately after title drift"
    );
    assert!(!st2.target_visible);
    assert!(!surface.visible);

    assert!(
        pipeline
            .target_geometry()
            .expect("geo after drift")
            .is_none(),
        "capture target_geometry must reject stale bound window"
    );
    assert!(
        matches!(
            pipeline.capture_frame(),
            Err(PlatformError::WindowNotFound(_))
        ),
        "capture_frame must unbind and report WindowNotFound when bound window no longer matches"
    );

    // 3. When a genuine FF14 window (identified via process_path) appears, rescan binds to it
    //    and fast-path revalidation keeps it bound via `process_path`.
    let real_win = mk_window_with_path(
        "0x602",
        "wine64-preloader",
        Some("wine64-preloader"),
        Some("/home/user/LinuxGames/ffxiv/game/ffxiv_dx11.exe"),
        "",
    );
    let real_snap = mk_snapshot(
        "0x602",
        "wine64-preloader",
        Some("wine64-preloader"),
        Some("/home/user/LinuxGames/ffxiv/game/ffxiv_dx11.exe"),
        "",
    );
    assert!(snapshot_matches_selector(&real_snap, &linux_sel));
    {
        let mut guard = shared.lock().unwrap();
        guard.0.push(real_win);
        guard.1.push(real_snap);
    }

    let st3 = core.step(&overlay_inspector, &mut surface, &input, Duration::ZERO);
    assert!(st3.target_found);
    assert!(st3.target_visible);
    // Next tick hits fast path and remains bound because `real_snap.process_path` proves identity
    let st4 = core.step(
        &overlay_inspector,
        &mut surface,
        &input,
        Duration::from_secs(60),
    );
    assert!(st4.target_found);
    assert!(st4.target_visible);

    let reconnected = pipeline.connect(&linux_sel).expect("connect to real ffxiv");
    assert_eq!(reconnected.native_id, "0x602");
    assert!(pipeline.capture_frame().is_ok());

    // 4. If an active bound window drifts while another valid FF14 window exists, `capture_frame`
    //    seamlessly unbinds and rebinds to the valid window on the same call.
    {
        let mut guard = shared.lock().unwrap();
        guard.0[0].title = "FINAL FANTASY XIV".to_string();
        guard.1[0].title = "FINAL FANTASY XIV".to_string();
    }
    // Bind explicitly to 0x501 via a Wine title-only selector, then drift 0x501 while 0x602 stays valid
    let mut guard = shared.lock().unwrap();
    guard.0.retain(|w| w.native_id == "0x501");
    drop(guard);
    let b = pipeline.connect(&linux_sel).expect("bind 0x501");
    assert_eq!(b.native_id, "0x501");
    {
        let mut guard = shared.lock().unwrap();
        guard.0[0].title = "Wine Settings".to_string();
        guard.1[0].title = "Wine Settings".to_string();
        guard.0.push(mk_window_with_path(
            "0x602",
            "wine64-preloader",
            Some("wine64-preloader"),
            Some("/home/user/LinuxGames/ffxiv/game/ffxiv_dx11.exe"),
            "FINAL FANTASY XIV",
        ));
    }
    assert!(
        pipeline.capture_frame().is_ok(),
        "capture_frame must seamlessly rebind from drifted 0x501 to valid 0x602"
    );
    assert!(pipeline.target_geometry().expect("rebound geo").is_some());
}

struct CountingInspector {
    state: Arc<Mutex<(Vec<WindowInfo>, Vec<WindowSnapshot>)>>,
    query_calls: Arc<AtomicUsize>,
}

impl WindowInspector for CountingInspector {
    fn list_windows(&self) -> Result<Vec<WindowInfo>, PlatformError> {
        Ok(self.state.lock().unwrap().0.clone())
    }

    fn query_window(&self, native_id: &str) -> Result<WindowSnapshot, PlatformError> {
        self.query_calls.fetch_add(1, Ordering::Relaxed);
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

struct StopAwareFrameSource {
    stop_seen: Arc<AtomicBool>,
    stop: Option<Arc<AtomicBool>>,
    opened: bool,
}

impl FrameSource for StopAwareFrameSource {
    fn backend_id(&self) -> &'static str {
        "mock-stop-aware"
    }

    fn display_name(&self) -> &'static str {
        "Mock Stop-Aware"
    }

    fn open(&mut self, _native_id: &str) -> Result<(), PlatformError> {
        self.opened = true;
        Ok(())
    }

    fn grab(&mut self) -> Result<RawFrame, PlatformError> {
        if self
            .stop
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Relaxed))
        {
            return Err(PlatformError::CaptureFailed("cancelled".to_string()));
        }
        Ok(RawFrame::packed(2, 2, PixelFormat::Rgba8, vec![255; 16]))
    }

    fn close(&mut self) {
        self.opened = false;
    }

    fn set_stop_flag(&mut self, stop: Option<Arc<AtomicBool>>) {
        self.stop_seen.store(stop.is_some(), Ordering::Relaxed);
        self.stop = stop;
    }
}

#[test]
fn capture_pipeline_stop_flag_and_geometry_cache_avoid_duplicate_queries() {
    let win = mk_window(
        "0x88",
        "FFXIVGAME",
        Some("ffxiv_dx11.exe"),
        "FINAL FANTASY XIV",
        1920,
        1080,
        true,
    );
    let snap = WindowSnapshot {
        native_id: "0x88".to_string(),
        client_rect: TargetWindowGeometry {
            x: 12,
            y: 34,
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
        process_path: None,
        class_name: "FFXIVGAME".to_string(),
        title: "FINAL FANTASY XIV".to_string(),
        monitor: None,
    };
    let query_calls = Arc::new(AtomicUsize::new(0));
    let inspector = CountingInspector {
        state: Arc::new(Mutex::new((vec![win], vec![snap]))),
        query_calls: Arc::clone(&query_calls),
    };
    let stop_seen = Arc::new(AtomicBool::new(false));
    let sources: Vec<Box<dyn FrameSource>> = vec![Box::new(StopAwareFrameSource {
        stop_seen: Arc::clone(&stop_seen),
        stop: None,
        opened: false,
    })];

    let mut pipeline = CapturePipeline::new("mock-cache", inspector, sources)
        .with_geometry_cache_ttl(Duration::from_millis(40));
    let stop = Arc::new(AtomicBool::new(false));
    pipeline.set_stop_flag(Some(Arc::clone(&stop)));
    assert!(stop_seen.load(Ordering::Relaxed));

    pipeline
        .connect(&WindowSelector::Class("FFXIVGAME".to_string()))
        .expect("connect");
    assert_eq!(query_calls.load(Ordering::Relaxed), 0);

    // 1. capture_frame queries inspector once and populates the short geometry cache.
    pipeline.capture_frame().expect("capture frame");
    assert_eq!(query_calls.load(Ordering::Relaxed), 1);
    assert_eq!(
        pipeline.last_target_geometry().map(|g| (g.x, g.y)),
        Some((12, 34))
    );

    // 2. Same-frame target_geometry() hits cache with ZERO additional query_window() calls.
    let geo = pipeline
        .target_geometry()
        .expect("cached geo")
        .expect("some geo");
    assert_eq!((geo.x, geo.y, geo.width, geo.height), (12, 34, 1920, 1080));
    assert_eq!(
        query_calls.load(Ordering::Relaxed),
        1,
        "same-frame target_geometry() must reuse capture_frame()'s cached geometry"
    );

    // 3. After TTL expires, target_geometry() queries live OS state again.
    std::thread::sleep(Duration::from_millis(55));
    let _ = pipeline.target_geometry().expect("refreshed geo");
    assert_eq!(query_calls.load(Ordering::Relaxed), 2);

    // 4. Setting stop flag cancels capture_frame() immediately without querying inspector.
    stop.store(true, Ordering::Relaxed);
    let err = pipeline
        .capture_frame()
        .expect_err("stopped pipeline must abort capture immediately");
    assert!(err.to_string().contains("取消"));
    assert_eq!(query_calls.load(Ordering::Relaxed), 2);
}

#[derive(Default)]
struct CountingSurfaceCounters {
    created: AtomicUsize,
    shutdowns: AtomicUsize,
    presents: AtomicUsize,
    polls: AtomicUsize,
}

struct CountingOverlaySurface {
    counters: Arc<CountingSurfaceCounters>,
    visible: bool,
    last_rect: Option<TargetWindowGeometry>,
}

impl OverlaySurface for CountingOverlaySurface {
    fn backend_name(&self) -> &'static str {
        "mock-counting-surface"
    }

    fn set_rect(&mut self, rect: TargetWindowGeometry) -> Result<(), PlatformError> {
        self.last_rect = Some(rect);
        Ok(())
    }

    fn set_visible(&mut self, visible: bool) -> Result<(), PlatformError> {
        self.visible = visible;
        Ok(())
    }

    fn present(&mut self, _frame: &RenderedFrame) -> Result<(), PlatformError> {
        self.counters.presents.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn poll_events(&mut self) -> Result<(), PlatformError> {
        self.counters.polls.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn shutdown(&mut self) {
        self.visible = false;
        self.counters.shutdowns.fetch_add(1, Ordering::Relaxed);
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
fn overlay_coordinator_set_paused_destroys_surface_and_condvar_sleeps_without_polling() {
    let win = mk_window(
        "0xaa",
        "FFXIVGAME",
        Some("ffxiv_dx11.exe"),
        "FINAL FANTASY XIV",
        1280,
        720,
        true,
    );
    let snap = WindowSnapshot {
        native_id: "0xaa".to_string(),
        client_rect: TargetWindowGeometry {
            x: 0,
            y: 0,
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
    let inspector_state = Arc::new(Mutex::new((vec![win], vec![snap])));
    let query_calls = Arc::new(AtomicUsize::new(0));
    let surface_counters = Arc::new(CountingSurfaceCounters::default());

    let insp_state_fac = Arc::clone(&inspector_state);
    let query_calls_fac = Arc::clone(&query_calls);
    let surf_counters_fac = Arc::clone(&surface_counters);

    let cfg = PlatformHostConfig {
        app_name: "test-overlay".to_string(),
        overlay_namespace: "test-overlay-condvar".to_string(),
        screen_capture_permission_hint: None,
        initial_target: Some(WindowSelector::Class("FFXIVGAME".to_string())),
    };
    let coordinator = OverlayCoordinator::new(
        "mock-counting-surface",
        cfg,
        Box::new(move || {
            Box::new(CountingInspector {
                state: Arc::clone(&insp_state_fac),
                query_calls: Arc::clone(&query_calls_fac),
            })
        }),
        Box::new(move |_| {
            surf_counters_fac.created.fetch_add(1, Ordering::Relaxed);
            Ok(Box::new(CountingOverlaySurface {
                counters: Arc::clone(&surf_counters_fac),
                visible: false,
                last_rect: None,
            }))
        }),
    )
    .with_tick_interval(Duration::from_millis(20))
    .with_discovery_backoff(Duration::from_millis(50));

    let mut scene = OverlayScene::new();
    scene.push(
        LAYER_A,
        OverlayPrimitive::Rect {
            space: CoordSpace::WindowFramePixel,
            x: 10.0,
            y: 10.0,
            width: 50.0,
            height: 50.0,
            fill: Some(Color::GREEN),
            stroke: None,
            radius: 0.0,
        },
    );
    coordinator.update_scene(scene);
    coordinator.set_enabled(true);

    // 1. Wait for active surface + initial present.
    let start = Instant::now();
    while !coordinator.status().surface_active && start.elapsed() < Duration::from_secs(2) {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(coordinator.status().surface_active);
    assert_eq!(surface_counters.created.load(Ordering::Relaxed), 1);
    assert!(surface_counters.presents.load(Ordering::Relaxed) >= 1);

    // 2. Pause: enabled remains true, surface shuts down cleanly, worker sleeps on Condvar with 0 polls.
    coordinator.set_paused(true);
    assert!(coordinator.is_enabled());
    assert!(coordinator.is_paused());
    let wait_shutdown = Instant::now();
    while surface_counters.shutdowns.load(Ordering::Relaxed) < 1
        && wait_shutdown.elapsed() < Duration::from_secs(1)
    {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(surface_counters.shutdowns.load(Ordering::Relaxed), 1);
    assert!(!coordinator.status().surface_active);

    // Record counters and push a scene update while paused; worker must remain completely asleep.
    std::thread::sleep(Duration::from_millis(15));
    let q_paused = query_calls.load(Ordering::Relaxed);
    let p_paused = surface_counters.polls.load(Ordering::Relaxed);
    let mut scene2 = OverlayScene::new();
    scene2.push(
        LAYER_A,
        OverlayPrimitive::Rect {
            space: CoordSpace::WindowFramePixel,
            x: 60.0,
            y: 60.0,
            width: 40.0,
            height: 40.0,
            fill: Some(Color::AMBER),
            stroke: None,
            radius: 0.0,
        },
    );
    coordinator.update_scene(scene2);
    std::thread::sleep(Duration::from_millis(120));
    assert_eq!(
        query_calls.load(Ordering::Relaxed),
        q_paused,
        "paused OverlayCoordinator must perform zero inspector queries while sleeping on Condvar"
    );
    assert_eq!(
        surface_counters.polls.load(Ordering::Relaxed),
        p_paused,
        "paused OverlayCoordinator must perform zero surface polls while sleeping on Condvar"
    );
    assert_eq!(surface_counters.created.load(Ordering::Relaxed), 1);

    // 3. Unpause: Condvar wakes worker immediately, recreates surface, and presents scene2.
    let presents_before_resume = surface_counters.presents.load(Ordering::Relaxed);
    coordinator.set_paused(false);
    assert!(!coordinator.is_paused());
    let wait_resume = Instant::now();
    while surface_counters.presents.load(Ordering::Relaxed) <= presents_before_resume
        && wait_resume.elapsed() < Duration::from_secs(2)
    {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(surface_counters.created.load(Ordering::Relaxed), 2);
    assert!(surface_counters.presents.load(Ordering::Relaxed) > presents_before_resume);
    assert!(coordinator.status().surface_active);

    // 4. Shutdown wakes and joins promptly.
    let shutdown_start = Instant::now();
    coordinator.shutdown();
    assert!(
        shutdown_start.elapsed() < Duration::from_millis(500),
        "shutdown should wake Condvar and join immediately"
    );
}

#[test]
fn overlay_coordinator_clears_target_foreground_hint_and_recreates_surface_reliably() {
    let win = mk_window(
        "0xbb",
        "FFXIVGAME",
        Some("ffxiv_dx11.exe"),
        "FINAL FANTASY XIV",
        1920,
        1080,
        true,
    );
    let snap = WindowSnapshot {
        native_id: "0xbb".to_string(),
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
        process_path: None,
        class_name: "FFXIVGAME".to_string(),
        title: "FINAL FANTASY XIV".to_string(),
        monitor: None,
    };
    let inspector_state = Arc::new(Mutex::new((vec![win], vec![snap])));
    let query_calls = Arc::new(AtomicUsize::new(0));
    let surface_counters = Arc::new(CountingSurfaceCounters::default());
    let fail_next_create = Arc::new(AtomicBool::new(false));

    let insp_state_fac = Arc::clone(&inspector_state);
    let query_calls_fac = Arc::clone(&query_calls);
    let surf_counters_fac = Arc::clone(&surface_counters);
    let fail_create_fac = Arc::clone(&fail_next_create);

    let cfg = PlatformHostConfig {
        app_name: "test-overlay".to_string(),
        overlay_namespace: "test-overlay-recreate".to_string(),
        screen_capture_permission_hint: None,
        initial_target: Some(WindowSelector::Class("FFXIVGAME".to_string())),
    };
    let coordinator = OverlayCoordinator::new(
        "mock-counting-surface",
        cfg,
        Box::new(move || {
            Box::new(CountingInspector {
                state: Arc::clone(&insp_state_fac),
                query_calls: Arc::clone(&query_calls_fac),
            })
        }),
        Box::new(move |_| {
            if fail_create_fac.swap(false, Ordering::AcqRel) {
                return Err(PlatformError::OverlayUnavailable(
                    "simulated transient create failure".to_string(),
                ));
            }
            surf_counters_fac.created.fetch_add(1, Ordering::Relaxed);
            Ok(Box::new(CountingOverlaySurface {
                counters: Arc::clone(&surf_counters_fac),
                visible: false,
                last_rect: None,
            }))
        }),
    )
    .with_tick_interval(Duration::from_millis(20))
    .with_discovery_backoff(Duration::from_millis(50));

    let mut scene = OverlayScene::new();
    scene.push(
        LAYER_A,
        OverlayPrimitive::Rect {
            space: CoordSpace::WindowFramePixel,
            x: 16.0,
            y: 16.0,
            width: 64.0,
            height: 64.0,
            fill: Some(Color::GREEN),
            stroke: None,
            radius: 0.0,
        },
    );
    coordinator.update_scene(scene);
    coordinator.set_enabled(true);

    let wait_until = |pred: &dyn Fn() -> bool, msg: &str| {
        let start = Instant::now();
        while !pred() && start.elapsed() < Duration::from_secs(2) {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(pred(), "{msg}");
    };

    // 1. Surface activates initially.
    wait_until(
        &|| coordinator.status().surface_active && coordinator.status().target_visible,
        "initial surface must become active",
    );
    assert_eq!(surface_counters.created.load(Ordering::Relaxed), 1);

    // 2. Latching target_foreground_hint = Some(false) suppresses overlay even though inspector says foreground.
    coordinator.set_target_foreground(false);
    wait_until(
        &|| !coordinator.status().surface_active && !coordinator.status().target_visible,
        "Some(false) foreground hint must hide overlay",
    );

    // 3. Clearing the hint via clear_target_foreground_hint() immediately restores visibility from live inspector.
    coordinator.clear_target_foreground_hint();
    wait_until(
        &|| coordinator.status().surface_active && coordinator.status().target_visible,
        "clear_target_foreground_hint() must restore overlay visibility",
    );

    // 4. set_target_foreground_hint(Some(false)) -> set_target_foreground_hint(None) works identically.
    coordinator.set_target_foreground_hint(Some(false));
    wait_until(
        &|| !coordinator.status().surface_active,
        "set_target_foreground_hint(Some(false)) must hide overlay",
    );
    coordinator.set_target_foreground_hint(None);
    wait_until(
        &|| coordinator.status().surface_active && coordinator.status().target_visible,
        "set_target_foreground_hint(None) must restore overlay visibility",
    );

    // 5. request_surface_recreate() tears down the live surface and immediately creates a new one.
    let presents_before = surface_counters.presents.load(Ordering::Relaxed);
    coordinator.request_surface_recreate();
    wait_until(
        &|| {
            surface_counters.shutdowns.load(Ordering::Relaxed) >= 1
                && surface_counters.created.load(Ordering::Relaxed) >= 2
                && surface_counters.presents.load(Ordering::Relaxed) > presents_before
                && coordinator.status().surface_active
        },
        "request_surface_recreate() must tear down and recreate surface cleanly",
    );
    assert_eq!(surface_counters.shutdowns.load(Ordering::Relaxed), 1);
    assert_eq!(surface_counters.created.load(Ordering::Relaxed), 2);

    // 6. If recreate hits a transient create failure (entering reconnect backoff), a second
    //    request_surface_recreate() bypasses the 2s backoff and immediately recovers.
    fail_next_create.store(true, Ordering::Release);
    coordinator.request_surface_recreate();
    wait_until(
        &|| {
            surface_counters.shutdowns.load(Ordering::Relaxed) >= 2
                && coordinator.status().last_error.is_some()
        },
        "simulated create failure must be observed after teardown",
    );

    let retry_start = Instant::now();
    coordinator.request_surface_recreate();
    wait_until(
        &|| {
            surface_counters.created.load(Ordering::Relaxed) >= 3
                && coordinator.status().surface_active
        },
        "RetryOverlay recreate must bypass reconnect backoff immediately",
    );
    assert!(
        retry_start.elapsed() < Duration::from_millis(800),
        "request_surface_recreate() should bypass 2s reconnect backoff (took {:?})",
        retry_start.elapsed()
    );

    coordinator.shutdown();
}

#[test]
fn win32_overlay_zorder_state_reasserts_topmost_on_every_hide_show_and_post_present() {
    let rect_a = TargetWindowGeometry {
        x: 0,
        y: 0,
        width: 2560,
        height: 1440,
        visible: true,
        dpi_scale: 1.5,
        is_foreground: true,
    };
    let rect_b = TargetWindowGeometry {
        x: 100,
        y: 80,
        width: 1920,
        height: 1080,
        visible: true,
        dpi_scale: 1.0,
        is_foreground: true,
    };

    let mut state = Win32OverlayZOrderState::new();
    assert!(!state.is_visible());
    assert!(!state.is_topmost_asserted());
    assert_eq!(state.rect(), None);

    // 1. Initial set_rect while hidden records geometry without calling SetWindowPos prematurely.
    assert_eq!(state.on_set_rect(rect_a), Win32VisibilityAction::None);
    assert_eq!(state.rect(), Some(rect_a));
    assert!(!state.is_topmost_asserted());

    // 2. Hidden -> visible transition MUST promote HWND_TOPMOST | SWP_SHOWWINDOW.
    assert_eq!(
        state.on_set_visible(true),
        Win32VisibilityAction::PromoteTopmost {
            x: 0,
            y: 0,
            width: 2560,
            height: 1440,
        }
    );
    assert!(state.is_visible());
    state.record_promote_result(true, false);
    assert!(state.is_topmost_asserted());

    // 3. First present after hidden -> visible transition re-promotes once after pixels commit.
    assert_eq!(
        state.on_post_present(2560, 1440),
        Win32VisibilityAction::PromoteTopmost {
            x: 0,
            y: 0,
            width: 2560,
            height: 1440,
        }
    );
    state.record_promote_result(true, true);

    // 4. Steady-state subsequent frames with identical rect emit zero redundant SetWindowPos calls.
    assert_eq!(state.on_set_rect(rect_a), Win32VisibilityAction::None);
    assert_eq!(state.on_set_visible(true), Win32VisibilityAction::None);
    assert_eq!(
        state.on_post_present(2560, 1440),
        Win32VisibilityAction::None
    );

    // 5. set_visible(false) hides and invalidates topmost state while preserving rect origin/size.
    assert_eq!(state.on_set_visible(false), Win32VisibilityAction::Hide);
    assert!(!state.is_visible());
    assert!(!state.is_topmost_asserted());
    assert_eq!(state.rect(), Some(rect_a));
    assert_eq!(state.on_set_visible(false), Win32VisibilityAction::None);

    // 6. Hide -> show with IDENTICAL rect MUST re-assert HWND_TOPMOST (never skipped by rect cache!).
    assert_eq!(state.on_set_rect(rect_a), Win32VisibilityAction::None);
    assert_eq!(
        state.on_set_visible(true),
        Win32VisibilityAction::PromoteTopmost {
            x: 0,
            y: 0,
            width: 2560,
            height: 1440,
        }
    );
    state.record_promote_result(true, false);
    assert_eq!(
        state.on_post_present(2560, 1440),
        Win32VisibilityAction::PromoteTopmost {
            x: 0,
            y: 0,
            width: 2560,
            height: 1440,
        }
    );
    state.record_promote_result(true, true);

    // 7. Hide -> show WITHOUT calling set_rect still re-promotes using preserved rect.
    assert_eq!(state.on_set_visible(false), Win32VisibilityAction::Hide);
    assert_eq!(
        state.on_set_visible(true),
        Win32VisibilityAction::PromoteTopmost {
            x: 0,
            y: 0,
            width: 2560,
            height: 1440,
        }
    );
    // Simulate SetWindowPos failure: topmost_asserted remains false so post_present retries.
    state.record_promote_result(false, false);
    assert!(!state.is_topmost_asserted());
    assert_eq!(
        state.on_post_present(2560, 1440),
        Win32VisibilityAction::PromoteTopmost {
            x: 0,
            y: 0,
            width: 2560,
            height: 1440,
        }
    );
    state.record_promote_result(true, true);
    assert!(state.is_topmost_asserted());

    // 8. Geometry move/resize while visible immediately promotes to new rect.
    assert_eq!(
        state.on_set_rect(rect_b),
        Win32VisibilityAction::PromoteTopmost {
            x: 100,
            y: 80,
            width: 1920,
            height: 1080,
        }
    );
    state.record_promote_result(true, false);

    // 9. Reset clears all state; set_visible(true) before set_rect falls back to ShowNoRect,
    //    then set_rect promotes immediately.
    state.reset();
    assert_eq!(state.rect(), None);
    assert!(!state.is_visible());
    assert_eq!(
        state.on_set_visible(true),
        Win32VisibilityAction::ShowNoRect
    );
    assert_eq!(
        state.on_set_rect(rect_b),
        Win32VisibilityAction::PromoteTopmost {
            x: 100,
            y: 80,
            width: 1920,
            height: 1080,
        }
    );
}

#[test]
fn win32_overlay_foreground_rule_allows_target_and_own_process_unless_minimized() {
    let ffxiv_hwnd = 0x1001;
    let dalamud_hwnd = 0x1002;
    let helper_hwnd = 0x2002;
    let browser_hwnd = 0x3003;
    let ffxiv_pid = 1111;
    let helper_pid = 4242;
    let other_pid = 9999;

    // FFXIV itself is foreground and not minimized -> visible.
    assert!(is_windows_target_overlay_foreground(
        ffxiv_hwnd, ffxiv_pid, ffxiv_hwnd, ffxiv_pid, helper_pid, false
    ));
    // Dalamud independent multi-viewport window in the same ffxiv_dx11.exe PID -> stays visible!
    assert!(is_windows_target_overlay_foreground(
        ffxiv_hwnd,
        ffxiv_pid,
        dalamud_hwnd,
        ffxiv_pid,
        helper_pid,
        false
    ));
    // Helper app (same PID) is foreground side-by-side while FFXIV is not minimized -> visible.
    assert!(is_windows_target_overlay_foreground(
        ffxiv_hwnd,
        ffxiv_pid,
        helper_hwnd,
        helper_pid,
        helper_pid,
        false
    ));
    // Unrelated third-party window is foreground -> hidden.
    assert!(!is_windows_target_overlay_foreground(
        ffxiv_hwnd,
        ffxiv_pid,
        browser_hwnd,
        other_pid,
        helper_pid,
        false
    ));
    // Target is minimized -> ALWAYS hidden even when helper, Dalamud, or target HWND is foreground.
    assert!(!is_windows_target_overlay_foreground(
        ffxiv_hwnd,
        ffxiv_pid,
        helper_hwnd,
        helper_pid,
        helper_pid,
        true
    ));
    assert!(!is_windows_target_overlay_foreground(
        ffxiv_hwnd,
        ffxiv_pid,
        dalamud_hwnd,
        ffxiv_pid,
        helper_pid,
        true
    ));
    assert!(!is_windows_target_overlay_foreground(
        ffxiv_hwnd, ffxiv_pid, ffxiv_hwnd, ffxiv_pid, helper_pid, true
    ));
    // Null HWNDs -> hidden.
    assert!(!is_windows_target_overlay_foreground(
        ffxiv_hwnd, ffxiv_pid, 0, helper_pid, helper_pid, false
    ));
    assert!(!is_windows_target_overlay_foreground(
        0,
        ffxiv_pid,
        helper_hwnd,
        helper_pid,
        helper_pid,
        false
    ));
}

#[test]
fn win32_should_skip_window_pid_filters_zero_and_self_pid() {
    assert!(should_skip_window_pid(0, 4242));
    assert!(should_skip_window_pid(4242, 4242));
    assert!(should_skip_window_pid(0, 0));
    assert!(!should_skip_window_pid(1001, 4242));
    assert!(!should_skip_window_pid(u32::MAX, 4242));
}

#[test]
fn overlay_coordinator_shutdown_returns_within_bounded_grace_when_worker_is_blocked() {
    struct BlockingInspector {
        entered: Arc<AtomicBool>,
        release: Arc<(Mutex<bool>, std::sync::Condvar)>,
    }

    impl WindowInspector for BlockingInspector {
        fn list_windows(&self) -> Result<Vec<WindowInfo>, PlatformError> {
            self.entered.store(true, Ordering::Release);
            let (lock, cvar) = &*self.release;
            let mut guard = lock.lock().expect("lock release");
            while !*guard {
                let (next, _) = cvar
                    .wait_timeout(guard, Duration::from_secs(5))
                    .expect("wait release");
                guard = next;
                if *guard {
                    break;
                }
            }
            Ok(Vec::new())
        }

        fn query_window(&self, native_id: &str) -> Result<WindowSnapshot, PlatformError> {
            Err(PlatformError::WindowNotFound(native_id.to_string()))
        }
    }

    let entered = Arc::new(AtomicBool::new(false));
    let release = Arc::new((Mutex::new(false), std::sync::Condvar::new()));
    let surface_counters = Arc::new(CountingSurfaceCounters::default());

    let entered_fac = Arc::clone(&entered);
    let release_fac = Arc::clone(&release);
    let surf_counters_fac = Arc::clone(&surface_counters);

    let cfg = PlatformHostConfig {
        app_name: "test-overlay".to_string(),
        overlay_namespace: "test-overlay-bounded-shutdown".to_string(),
        screen_capture_permission_hint: None,
        initial_target: Some(WindowSelector::Class("FFXIVGAME".to_string())),
    };
    let coordinator = OverlayCoordinator::new(
        "mock-blocking-surface",
        cfg,
        Box::new(move || {
            Box::new(BlockingInspector {
                entered: Arc::clone(&entered_fac),
                release: Arc::clone(&release_fac),
            })
        }),
        Box::new(move |_| {
            surf_counters_fac.created.fetch_add(1, Ordering::Relaxed);
            Ok(Box::new(CountingOverlaySurface {
                counters: Arc::clone(&surf_counters_fac),
                visible: false,
                last_rect: None,
            }))
        }),
    )
    .with_tick_interval(Duration::from_millis(10))
    .with_discovery_backoff(Duration::from_millis(10));

    coordinator.set_enabled(true);

    // Wait until the worker is genuinely stuck inside list_windows().
    let wait_enter = Instant::now();
    while !entered.load(Ordering::Acquire) && wait_enter.elapsed() < Duration::from_secs(2) {
        std::thread::sleep(Duration::from_millis(2));
    }
    assert!(
        entered.load(Ordering::Acquire),
        "overlay worker should have entered blocking list_windows()"
    );

    // Shutdown (and subsequent Drop) must return within bounded grace (~75ms) without deadlocking.
    let shutdown_start = Instant::now();
    coordinator.shutdown();
    let shutdown_elapsed = shutdown_start.elapsed();
    assert!(
        shutdown_elapsed < Duration::from_millis(500),
        "OverlayCoordinator::shutdown() blocked for {shutdown_elapsed:?} instead of returning after bounded grace"
    );

    let drop_start = Instant::now();
    drop(coordinator);
    assert!(
        drop_start.elapsed() < Duration::from_millis(100),
        "Drop after shutdown must be a fast no-op"
    );

    // Release the background worker so the detached reaper thread exits cleanly.
    let (lock, cvar) = &*release;
    *lock.lock().expect("lock release") = true;
    cvar.notify_all();
}

#[test]
fn resolve_macos_client_crop_handles_windowed_titlebar_retina_hidpi_and_fullscreen() {
    // 1. Issue #9 exact scenario: ScreenMode=0, 1366x768, 1x capture 1366x800 (32px macOS title bar)
    let hint_1366 = ClientSizeHint {
        screen_mode: 0,
        width: 1366,
        height: 768,
    };
    let r1 = resolve_macos_client_crop((1366, 800), Some((1366, 800)), Some(hint_1366));
    assert_eq!(
        r1,
        MacosClientCropResult {
            client_crop: Some(CropRect {
                x: 0,
                y: 32,
                width: 1366,
                height: 768,
            }),
            buffer_to_game_scale: 1.0,
        }
    );

    // 2. Retina 2x display with 1x Wine logical resolution: CGImage 2732x1600, logical 1366x800
    let r2 = resolve_macos_client_crop((2732, 1600), Some((1366, 800)), Some(hint_1366));
    assert_eq!(
        r2.client_crop,
        Some(CropRect {
            x: 0,
            y: 64,
            width: 2732,
            height: 1536,
        })
    );
    assert!((r2.buffer_to_game_scale - 2.0).abs() < 1e-4);

    // 3. Non-integer HiDPI scaling (1.5x): CGImage 2049x1200, logical 1366x800
    let r3 = resolve_macos_client_crop((2049, 1200), Some((1366, 800)), Some(hint_1366));
    assert_eq!(
        r3.client_crop,
        Some(CropRect {
            x: 0,
            y: 48,
            width: 2049,
            height: 1152,
        })
    );
    assert!((r3.buffer_to_game_scale - 1.5).abs() < 1e-4);

    // 4. Wine Retina native mode: FFXIV.cfg already 2732x1536, CGImage 2732x1600, logical 1366x800
    let hint_retina_native = ClientSizeHint {
        screen_mode: 0,
        width: 2732,
        height: 1536,
    };
    let r4 = resolve_macos_client_crop((2732, 1600), Some((1366, 800)), Some(hint_retina_native));
    assert_eq!(
        r4,
        MacosClientCropResult {
            client_crop: Some(CropRect {
                x: 0,
                y: 64,
                width: 2732,
                height: 1536,
            }),
            buffer_to_game_scale: 1.0,
        }
    );

    // 5. macOS 14/15 28pt title bar on 1280x720 Retina 2x -> 2560x1496
    let hint_720p = ClientSizeHint {
        screen_mode: 0,
        width: 1280,
        height: 720,
    };
    let r5 = resolve_macos_client_crop((2560, 1496), Some((1280, 748)), Some(hint_720p));
    assert_eq!(
        r5.client_crop,
        Some(CropRect {
            x: 0,
            y: 56,
            width: 2560,
            height: 1440,
        })
    );
    assert!((r5.buffer_to_game_scale - 2.0).abs() < 1e-4);

    // 6. Borderless windowed (ScreenMode=2) & Exclusive fullscreen (ScreenMode=1): never crop
    for mode in [1u32, 2] {
        let fs_hint = ClientSizeHint {
            screen_mode: mode,
            width: 1366,
            height: 768,
        };
        let rf = resolve_macos_client_crop((1366, 800), Some((1366, 800)), Some(fs_hint));
        assert_eq!(rf.client_crop, None);
    }

    // 7. Already pure client-area frame (no title bar even though ScreenMode=0): no crop
    let r_exact = resolve_macos_client_crop((1366, 768), Some((1366, 768)), Some(hint_1366));
    assert_eq!(r_exact.client_crop, None);
    assert!((r_exact.buffer_to_game_scale - 1.0).abs() < 1e-4);

    // 8. Resized window whose width diverges from FFXIV.cfg: do not blindly guess crop
    let r_resized = resolve_macos_client_crop((1600, 932), Some((1600, 932)), Some(hint_1366));
    assert_eq!(r_resized.client_crop, None);
    assert!((r_resized.buffer_to_game_scale - 1.0).abs() < 1e-4);

    // 9. Missing hint: preserve backing scale with no crop
    let r_no_hint = resolve_macos_client_crop((2732, 1600), Some((1366, 800)), None);
    assert_eq!(r_no_hint.client_crop, None);
    assert!((r_no_hint.buffer_to_game_scale - 2.0).abs() < 1e-4);
}

#[test]
fn capture_pipeline_propagates_client_size_hint_and_records_raw_frame_size_and_crop() {
    struct StaticInspector;
    impl WindowInspector for StaticInspector {
        fn list_windows(&self) -> Result<Vec<WindowInfo>, PlatformError> {
            Ok(vec![mk_window(
                "42",
                "XIV on Mac",
                Some("XIV on Mac"),
                "最终幻想XIV",
                1366,
                800,
                true,
            )])
        }

        fn query_window(&self, native_id: &str) -> Result<WindowSnapshot, PlatformError> {
            Ok(WindowSnapshot {
                native_id: native_id.to_string(),
                client_rect: TargetWindowGeometry {
                    x: 10,
                    y: 20,
                    width: 1366,
                    height: 800,
                    visible: true,
                    dpi_scale: 1.0,
                    is_foreground: true,
                },
                dpi_scale: 1.0,
                is_foreground: true,
                is_minimized: false,
                process_name: Some("XIV on Mac".to_string()),
                process_path: None,
                class_name: "XIV on Mac".to_string(),
                title: "最终幻想XIV".to_string(),
                monitor: None,
            })
        }
    }

    struct HintAwareSource {
        hint: Option<ClientSizeHint>,
    }
    impl FrameSource for HintAwareSource {
        fn backend_id(&self) -> &'static str {
            "mock-macos"
        }

        fn display_name(&self) -> &'static str {
            "Mock macOS"
        }

        fn open(&mut self, _native_id: &str) -> Result<(), PlatformError> {
            Ok(())
        }

        fn set_client_size_hint(&mut self, hint: Option<ClientSizeHint>) {
            self.hint = hint;
        }

        fn grab(&mut self) -> Result<RawFrame, PlatformError> {
            let (w, h) = (1366u32, 800u32);
            let mut bytes = vec![0u8; (w * h * 4) as usize];
            // Mark first client pixel (y = 32, x = 0) with a distinct BGRA signature
            let off = (32 * w * 4) as usize;
            bytes[off] = 11; // B
            bytes[off + 1] = 22; // G
            bytes[off + 2] = 33; // R
            bytes[off + 3] = 255;

            let resolved = resolve_macos_client_crop((w, h), Some((w, h)), self.hint);
            Ok(RawFrame {
                width: w,
                height: h,
                stride: w * 4,
                format: PixelFormat::Bgra8,
                bytes,
                client_crop: resolved.client_crop,
                buffer_to_game_scale: resolved.buffer_to_game_scale,
            })
        }
    }

    let mut pipeline = CapturePipeline::new(
        "mock-macos",
        StaticInspector,
        vec![Box::new(HintAwareSource { hint: None })],
    );
    pipeline.set_client_size_hint(Some(ClientSizeHint {
        screen_mode: 0,
        width: 1366,
        height: 768,
    }));
    pipeline
        .connect(&WindowSelector::NativeId("42".to_string()))
        .expect("connect mock window");
    let captured = pipeline.capture_frame().expect("capture cropped frame");

    assert_eq!(captured.image.dimensions(), (1366, 768));
    assert_eq!(captured.raw_frame_size, (1366, 800));
    assert_eq!(
        captured.client_crop,
        Some(CropRect {
            x: 0,
            y: 32,
            width: 1366,
            height: 768,
        })
    );
    assert_eq!(captured.image.get_pixel(0, 0).0, [33, 22, 11, 255]);
}

#[test]
fn capture_pipeline_recovers_to_wgc_after_temporary_degradation_and_skips_unsupported() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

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
            x: 0,
            y: 0,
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
    let inspector = MockInspector {
        state: Arc::new(Mutex::new((vec![win], vec![snap]))),
    };

    struct FlakyPrimary {
        should_fail: Arc<AtomicBool>,
        open_calls: Arc<AtomicUsize>,
    }

    impl FrameSource for FlakyPrimary {
        fn backend_id(&self) -> &'static str {
            "windows-wgc"
        }
        fn display_name(&self) -> &'static str {
            "Windows.Graphics.Capture (WGC)"
        }
        fn open(&mut self, _native_id: &str) -> Result<(), PlatformError> {
            self.open_calls.fetch_add(1, Ordering::Relaxed);
            if self.should_fail.load(Ordering::Relaxed) {
                return Err(PlatformError::CaptureFailed(
                    "transient timeout".to_string(),
                ));
            }
            Ok(())
        }
        fn grab(&mut self) -> Result<RawFrame, PlatformError> {
            if self.should_fail.load(Ordering::Relaxed) {
                return Err(PlatformError::CaptureFailed(
                    "transient grab timeout".to_string(),
                ));
            }
            Ok(RawFrame::packed(
                1,
                1,
                PixelFormat::Bgra8,
                vec![10, 20, 30, 255],
            ))
        }
    }

    struct StableFallback;
    impl FrameSource for StableFallback {
        fn backend_id(&self) -> &'static str {
            "windows-printwindow"
        }
        fn display_name(&self) -> &'static str {
            "PrintWindow (GDI)"
        }
        fn open(&mut self, _native_id: &str) -> Result<(), PlatformError> {
            Ok(())
        }
        fn grab(&mut self) -> Result<RawFrame, PlatformError> {
            Ok(RawFrame::packed(
                1,
                1,
                PixelFormat::Bgra8,
                vec![99, 88, 77, 255],
            ))
        }
    }

    let primary_fail = Arc::new(AtomicBool::new(false));
    let primary_opens = Arc::new(AtomicUsize::new(0));
    let sources: Vec<Box<dyn FrameSource>> = vec![
        Box::new(FlakyPrimary {
            should_fail: Arc::clone(&primary_fail),
            open_calls: Arc::clone(&primary_opens),
        }),
        Box::new(StableFallback),
    ];

    let mut pipeline = CapturePipeline::new("mock-auto-recover", inspector, sources)
        .with_recovery_probe_interval(Duration::from_millis(15));
    pipeline
        .connect(&WindowSelector::Class("ffxiv_dx11.exe".to_string()))
        .expect("connect");

    // 1. Healthy primary WGC capture.
    let f1 = pipeline.capture_frame().expect("initial WGC capture");
    assert_eq!(f1.backend, "windows-wgc");
    assert!(f1.degraded.is_none());

    // 2. Primary temporarily fails -> degrades to PrintWindow with degraded metadata.
    primary_fail.store(true, Ordering::Relaxed);
    let f2 = pipeline
        .capture_frame()
        .expect("degraded PrintWindow capture");
    assert_eq!(f2.backend, "windows-printwindow");
    let degraded = f2.degraded.expect("must report temporary degradation");
    assert_eq!(degraded.primary_backend_id, "windows-wgc");
    assert!(degraded.reason.contains("transient"));

    // 3. Before probe interval elapses, stays on PrintWindow without probing WGC.
    let opens_before = primary_opens.load(Ordering::Relaxed);
    let f3 = pipeline
        .capture_frame()
        .expect("still PrintWindow before probe");
    assert_eq!(f3.backend, "windows-printwindow");
    assert_eq!(primary_opens.load(Ordering::Relaxed), opens_before);

    // 4. Primary recovers + probe interval elapses -> automatically switches back to WGC!
    primary_fail.store(false, Ordering::Relaxed);
    std::thread::sleep(Duration::from_millis(25));
    let f4 = pipeline.capture_frame().expect("recovered WGC capture");
    assert_eq!(f4.backend, "windows-wgc");
    assert!(f4.degraded.is_none(), "recovery must clear degraded status");
    assert_eq!(f4.image.get_pixel(0, 0).0, [30, 20, 10, 255]);
}

#[test]
fn capture_pipeline_marks_unsupported_permanently_and_never_swallows_permission_denied() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let win = mk_window(
        "0x77",
        "FFXIVGAME",
        Some("ffxiv_dx11.exe"),
        "FINAL FANTASY XIV",
        1280,
        720,
        true,
    );
    let snap = WindowSnapshot {
        native_id: "0x77".to_string(),
        client_rect: TargetWindowGeometry {
            x: 0,
            y: 0,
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
    let inspector = MockInspector {
        state: Arc::new(Mutex::new((vec![win.clone()], vec![snap.clone()]))),
    };

    struct UnsupportedPrimary(Arc<AtomicUsize>);
    impl FrameSource for UnsupportedPrimary {
        fn backend_id(&self) -> &'static str {
            "windows-wgc"
        }
        fn display_name(&self) -> &'static str {
            "Windows.Graphics.Capture (WGC)"
        }
        fn open(&mut self, _native_id: &str) -> Result<(), PlatformError> {
            self.0.fetch_add(1, Ordering::Relaxed);
            Err(PlatformError::Unsupported("old Windows".to_string()))
        }
        fn grab(&mut self) -> Result<RawFrame, PlatformError> {
            unreachable!()
        }
    }

    struct StableFallback;
    impl FrameSource for StableFallback {
        fn backend_id(&self) -> &'static str {
            "windows-printwindow"
        }
        fn display_name(&self) -> &'static str {
            "PrintWindow (GDI)"
        }
        fn open(&mut self, _native_id: &str) -> Result<(), PlatformError> {
            Ok(())
        }
        fn grab(&mut self) -> Result<RawFrame, PlatformError> {
            Ok(RawFrame::packed(
                1,
                1,
                PixelFormat::Rgba8,
                vec![1, 2, 3, 255],
            ))
        }
    }

    let unsupported_opens = Arc::new(AtomicUsize::new(0));
    let mut pipeline = CapturePipeline::new(
        "mock-unsupported",
        inspector,
        vec![
            Box::new(UnsupportedPrimary(Arc::clone(&unsupported_opens))),
            Box::new(StableFallback),
        ],
    )
    .with_recovery_probe_interval(Duration::from_millis(1));
    pipeline
        .connect(&WindowSelector::Class("ffxiv_dx11.exe".to_string()))
        .expect("connect fallback");
    assert_eq!(unsupported_opens.load(Ordering::Relaxed), 1);

    std::thread::sleep(Duration::from_millis(5));
    let frame = pipeline.capture_frame().expect("fallback frame");
    assert_eq!(frame.backend, "windows-printwindow");
    assert!(
        frame.degraded.is_none(),
        "permanent Unsupported promotes fallback to effective primary without degraded warning"
    );
    assert_eq!(
        unsupported_opens.load(Ordering::Relaxed),
        1,
        "permanently Unsupported source must not be re-probed"
    );

    // UIPI PermissionDenied must surface immediately without silently falling back to PrintWindow.
    struct PermissionDeniedPrimary;
    impl FrameSource for PermissionDeniedPrimary {
        fn backend_id(&self) -> &'static str {
            "windows-wgc"
        }
        fn display_name(&self) -> &'static str {
            "Windows.Graphics.Capture (WGC)"
        }
        fn open(&mut self, _native_id: &str) -> Result<(), PlatformError> {
            Err(PlatformError::PermissionDenied(
                "UIPI E_ACCESSDENIED".to_string(),
            ))
        }
        fn grab(&mut self) -> Result<RawFrame, PlatformError> {
            unreachable!()
        }
    }

    let inspector2 = MockInspector {
        state: Arc::new(Mutex::new((vec![win], vec![snap]))),
    };
    let mut uipi_pipeline = CapturePipeline::new(
        "mock-uipi",
        inspector2,
        vec![Box::new(PermissionDeniedPrimary), Box::new(StableFallback)],
    );
    let err = uipi_pipeline
        .connect(&WindowSelector::Class("ffxiv_dx11.exe".to_string()))
        .expect_err("PermissionDenied must not silently fall back to PrintWindow");
    assert!(matches!(err, PlatformError::PermissionDenied(_)));
}

#[test]
fn window_selector_rejects_imgui_platform_and_prefers_ffxivgame_over_same_process_windows() {
    let selector = WindowSelector::Any {
        classes: vec![
            "FFXIVGAME".to_string(),
            "ffxiv_dx11.exe".to_string(),
            "ffxiv.exe".to_string(),
        ],
        title_guarded_classes: Vec::new(),
        titles: vec!["最终幻想XIV".to_string(), "FINAL FANTASY XIV".to_string()],
    };

    let dalamud_imgui = WindowInfo {
        native_id: "0x201".to_string(),
        class: "ImGui Platform".to_string(),
        title: "最终幻想XIV".to_string(),
        process_name: Some("ffxiv_dx11.exe".to_string()),
        process_path: Some(std::path::PathBuf::from(r"D:\FFXIV\game\ffxiv_dx11.exe")),
        width: 1920,
        height: 1080,
        visible: true,
    };
    assert!(
        score_window_candidate(&dalamud_imgui, &selector).is_none(),
        "ImGui Platform multi-viewport popup must be rejected even inside ffxiv_dx11.exe"
    );

    let same_pid_aux = WindowInfo {
        native_id: "0x202".to_string(),
        class: "SomeAuxPopupClass".to_string(),
        title: "最终幻想XIV".to_string(),
        process_name: Some("ffxiv_dx11.exe".to_string()),
        process_path: Some(std::path::PathBuf::from(r"D:\FFXIV\game\ffxiv_dx11.exe")),
        width: 1920,
        height: 1080,
        visible: true,
    };
    let renamed_game = WindowInfo {
        native_id: "0x203".to_string(),
        class: "FFXIVGAME".to_string(),
        title: "FF14 [TitleEdit Plugin]".to_string(),
        process_name: Some("ffxiv_dx11.exe".to_string()),
        process_path: Some(std::path::PathBuf::from(r"D:\FFXIV\game\ffxiv_dx11.exe")),
        width: 1920,
        height: 1080,
        visible: true,
    };
    let candidates = [dalamud_imgui, same_pid_aux, renamed_game];
    let best = select_best_window(&candidates, &selector).expect("must select main game window");
    assert_eq!(best.native_id, "0x203");
    assert_eq!(best.class, "FFXIVGAME");

    // snapshot_matches_selector must also reject ImGui Platform on re-validation.
    let imgui_snap = WindowSnapshot {
        native_id: "0x201".to_string(),
        client_rect: TargetWindowGeometry {
            x: 0,
            y: 0,
            width: 800,
            height: 600,
            visible: true,
            dpi_scale: 1.0,
            is_foreground: true,
        },
        dpi_scale: 1.0,
        is_foreground: true,
        is_minimized: false,
        process_name: Some("ffxiv_dx11.exe".to_string()),
        process_path: Some(std::path::PathBuf::from(r"D:\FFXIV\game\ffxiv_dx11.exe")),
        class_name: "ImGui Platform".to_string(),
        title: "最终幻想XIV".to_string(),
        monitor: None,
    };
    assert!(!snapshot_matches_selector(&imgui_snap, &selector));
}

#[test]
fn overlay_coordinator_core_passes_union_damage_rect_to_present_with_damage() {
    use overlay::DirtyRect;

    #[derive(Default)]
    struct DamageRecordingSurface {
        visible: bool,
        damages: Vec<Option<DirtyRect>>,
    }

    impl OverlaySurface for DamageRecordingSurface {
        fn backend_name(&self) -> &'static str {
            "damage-recorder"
        }
        fn uses_physical_pixels(&self) -> bool {
            true
        }
        fn set_rect(&mut self, _rect: TargetWindowGeometry) -> Result<(), PlatformError> {
            Ok(())
        }
        fn set_visible(&mut self, visible: bool) -> Result<(), PlatformError> {
            self.visible = visible;
            Ok(())
        }
        fn present(&mut self, _frame: &RenderedFrame) -> Result<(), PlatformError> {
            self.damages.push(None);
            Ok(())
        }
        fn present_with_damage(
            &mut self,
            _frame: &RenderedFrame,
            dirty_rect: Option<DirtyRect>,
        ) -> Result<(), PlatformError> {
            self.damages.push(dirty_rect);
            Ok(())
        }
        fn shutdown(&mut self) {}
        fn status(&self) -> OverlaySurfaceStatus {
            OverlaySurfaceStatus {
                connected: true,
                surface_active: self.visible,
                visible: self.visible,
                bound_output: None,
                canvas_size: Some((400, 300)),
                last_error: None,
            }
        }
    }

    let win = mk_window(
        "0x55",
        "FFXIVGAME",
        Some("ffxiv_dx11.exe"),
        "FINAL FANTASY XIV",
        400,
        300,
        true,
    );
    let snap = WindowSnapshot {
        native_id: "0x55".to_string(),
        client_rect: TargetWindowGeometry {
            x: 0,
            y: 0,
            width: 400,
            height: 300,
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
    let inspector = MockInspector {
        state: Arc::new(Mutex::new((vec![win], vec![snap]))),
    };
    let mut surface = DamageRecordingSurface::default();
    let mut core = OverlayCoordinatorCore::new(OverlayRenderer::new_bitmap_only());

    let mut scene1 = OverlayScene::new();
    scene1.push(
        LAYER_A,
        OverlayPrimitive::Rect {
            space: CoordSpace::WindowFramePixel,
            x: 10.0,
            y: 10.0,
            width: 40.0,
            height: 40.0,
            fill: Some(Color::rgba(255, 0, 0, 255)),
            stroke: None,
            radius: 0.0,
        },
    );
    let mut input = OverlayCoordinatorInput {
        enabled: true,
        target_selector: WindowSelector::Class("ffxiv_dx11.exe".to_string()),
        scene: scene1,
        scene_generation: 1,
        opacity: 1.0,
        frame_size_hint: Some((400, 300)),
        ..OverlayCoordinatorInput::default()
    };

    // Frame 1 (first frame -> full canvas damage).
    core.step(&inspector, &mut surface, &input, Duration::from_secs(1));
    assert_eq!(surface.damages.len(), 1);
    assert_eq!(surface.damages[0], Some(DirtyRect::full(400, 300)));

    // Frame 2: primitive moves to (200, 150) -> damage MUST cover BOTH old (10..50) and new (200..240)!
    let mut scene2 = OverlayScene::new();
    scene2.push(
        LAYER_A,
        OverlayPrimitive::Rect {
            space: CoordSpace::WindowFramePixel,
            x: 200.0,
            y: 150.0,
            width: 40.0,
            height: 40.0,
            fill: Some(Color::rgba(0, 255, 0, 255)),
            stroke: None,
            radius: 0.0,
        },
    );
    input.scene = scene2;
    input.scene_generation = 2;
    core.step(&inspector, &mut surface, &input, Duration::from_secs(1));
    assert_eq!(surface.damages.len(), 2);
    let dmg2 = surface.damages[1].expect("frame 2 must report union damage");
    assert!(
        dmg2.x <= 10 && dmg2.y <= 10,
        "damage must cover previous rect: {dmg2:?}"
    );
    assert!(
        dmg2.right() >= 240 && dmg2.bottom() >= 190,
        "damage must cover new rect: {dmg2:?}"
    );
    assert!(
        dmg2.width < 400 || dmg2.height < 300,
        "damage should remain tighter than full canvas: {dmg2:?}"
    );

    // Frame 3: cleared to empty scene -> damage MUST still cover frame 2's old rect so Win32 clears it!
    input.scene = OverlayScene::new();
    input.scene_generation = 3;
    core.step(&inspector, &mut surface, &input, Duration::from_secs(1));
    assert_eq!(surface.damages.len(), 3);
    let dmg3 = surface.damages[2].expect("clearing scene must report previous rect as damage");
    assert!(dmg3.x <= 200 && dmg3.right() >= 240);
    assert!(dmg3.y <= 150 && dmg3.bottom() >= 190);
}

#[test]
fn wgc_stale_frame_policy_rebuilds_only_when_wedged_not_on_background_static() {
    let resize_timeout = Duration::from_secs(2);
    let fg_timeout = Duration::from_secs(8);

    // Normal brief static frame while foreground: reuse cached frame.
    assert_eq!(
        evaluate_wgc_stale_frame(
            Duration::from_millis(500),
            false,
            false,
            true,
            resize_timeout,
            fg_timeout,
        ),
        WgcStaleFrameDecision::ReuseCachedFrame
    );

    // Background static window (even for minutes without resize): keep cached frame, never thrash.
    assert_eq!(
        evaluate_wgc_stale_frame(
            Duration::from_secs(120),
            false,
            false,
            false,
            resize_timeout,
            fg_timeout,
        ),
        WgcStaleFrameDecision::ReuseCachedFrame
    );

    // Client size changed but still inside resize grace window: wait before rebuilding.
    assert_eq!(
        evaluate_wgc_stale_frame(
            Duration::from_millis(1_500),
            true,
            false,
            true,
            resize_timeout,
            fg_timeout,
        ),
        WgcStaleFrameDecision::ReuseCachedFrame
    );

    // Client size changed (or WGC item size diverged) and stalled >= resize_timeout: rebuild!
    assert!(matches!(
        evaluate_wgc_stale_frame(
            Duration::from_secs(2),
            true,
            false,
            false,
            resize_timeout,
            fg_timeout,
        ),
        WgcStaleFrameDecision::RebuildSession(_)
    ));
    assert!(matches!(
        evaluate_wgc_stale_frame(
            Duration::from_secs(2),
            false,
            true,
            true,
            resize_timeout,
            fg_timeout,
        ),
        WgcStaleFrameDecision::RebuildSession(_)
    ));

    // Foreground window with zero new frames for >= fg_timeout (e.g. external overlay stalled FrameArrived): rebuild!
    assert!(matches!(
        evaluate_wgc_stale_frame(
            Duration::from_secs(8),
            false,
            false,
            true,
            resize_timeout,
            fg_timeout,
        ),
        WgcStaleFrameDecision::RebuildSession(_)
    ));
}

#[test]
fn win32_overlay_present_health_tracks_failures_forces_full_retry_and_resets() {
    let mut health = Win32OverlayPresentHealth::default();
    assert_eq!(health.consecutive_failures(), 0);
    assert!(!health.should_force_full_commit());
    assert!(!health.needs_recreate());

    // First two failures keep connected=true but force full commits on retry.
    assert!(!health.record_failure());
    assert_eq!(health.consecutive_failures(), 1);
    assert!(health.should_force_full_commit());
    assert!(!health.needs_recreate());

    assert!(!health.record_failure());
    assert_eq!(health.consecutive_failures(), 2);
    assert!(health.should_force_full_commit());
    assert!(!health.needs_recreate());

    // A single success resets the failure streak back to zero.
    health.record_success();
    assert_eq!(health.consecutive_failures(), 0);
    assert!(!health.should_force_full_commit());
    assert!(!health.needs_recreate());

    // Hitting the threshold (3 consecutive failures) signals surface recreation.
    for expected in 1..WIN32_OVERLAY_PRESENT_FAILURE_THRESHOLD {
        assert!(!health.record_failure());
        assert_eq!(health.consecutive_failures(), expected);
    }
    assert!(health.record_failure());
    assert!(health.needs_recreate());

    // Shutdown/reset restores clean initial state.
    health.reset();
    assert_eq!(health.consecutive_failures(), 0);
    assert!(!health.needs_recreate());
    assert!(!health.should_force_full_commit());
}

#[test]
fn overlay_coordinator_recreates_surface_after_consecutive_present_failures() {
    struct FailFirstSurfaceState {
        created: AtomicUsize,
        shutdowns: AtomicUsize,
        failed_presents: AtomicUsize,
        succeeded_presents: AtomicUsize,
        recreated_rect_calls: AtomicUsize,
    }

    struct FailingThenHealthySurface {
        instance_id: usize,
        state: Arc<FailFirstSurfaceState>,
        health: Win32OverlayPresentHealth,
        visible: bool,
        last_error: Option<String>,
    }

    impl OverlaySurface for FailingThenHealthySurface {
        fn backend_name(&self) -> &'static str {
            "mock-win32-self-heal"
        }

        fn uses_physical_pixels(&self) -> bool {
            true
        }

        fn set_rect(&mut self, _rect: TargetWindowGeometry) -> Result<(), PlatformError> {
            if self.instance_id >= 2 {
                self.state
                    .recreated_rect_calls
                    .fetch_add(1, Ordering::Relaxed);
            }
            Ok(())
        }

        fn set_visible(&mut self, visible: bool) -> Result<(), PlatformError> {
            self.visible = visible;
            Ok(())
        }

        fn present(&mut self, _frame: &RenderedFrame) -> Result<(), PlatformError> {
            if self.instance_id == 1 {
                self.state.failed_presents.fetch_add(1, Ordering::Relaxed);
                let msg = "UpdateLayeredWindow 失败: simulated DWM surface error".to_string();
                self.last_error = Some(msg.clone());
                self.health.record_failure();
                return Err(PlatformError::OverlayUnavailable(msg));
            }
            self.health.record_success();
            self.last_error = None;
            self.state
                .succeeded_presents
                .fetch_add(1, Ordering::Relaxed);
            Ok(())
        }

        fn poll_events(&mut self) -> Result<(), PlatformError> {
            Ok(())
        }

        fn shutdown(&mut self) {
            self.state.shutdowns.fetch_add(1, Ordering::Relaxed);
            self.visible = false;
            self.health.reset();
            self.last_error = None;
        }

        fn status(&self) -> OverlaySurfaceStatus {
            let connected = !self.health.needs_recreate();
            OverlaySurfaceStatus {
                connected,
                surface_active: connected && self.visible,
                visible: connected && self.visible,
                bound_output: None,
                canvas_size: Some((400, 300)),
                last_error: self.last_error.clone(),
            }
        }
    }

    let win = mk_window(
        "0x4242",
        "FFXIVGAME",
        Some("ffxiv_dx11.exe"),
        "FINAL FANTASY XIV",
        400,
        300,
        true,
    );
    let snap = WindowSnapshot {
        native_id: "0x4242".to_string(),
        client_rect: TargetWindowGeometry {
            x: 0,
            y: 0,
            width: 400,
            height: 300,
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
    let insp_state = Arc::new(Mutex::new((vec![win], vec![snap])));
    let insp_state_fac = Arc::clone(&insp_state);

    let surf_state = Arc::new(FailFirstSurfaceState {
        created: AtomicUsize::new(0),
        shutdowns: AtomicUsize::new(0),
        failed_presents: AtomicUsize::new(0),
        succeeded_presents: AtomicUsize::new(0),
        recreated_rect_calls: AtomicUsize::new(0),
    });
    let surf_state_fac = Arc::clone(&surf_state);

    let cfg = PlatformHostConfig {
        app_name: "test-overlay".to_string(),
        overlay_namespace: "test-overlay-self-heal".to_string(),
        screen_capture_permission_hint: None,
        initial_target: Some(WindowSelector::Class("FFXIVGAME".to_string())),
    };
    let coordinator = OverlayCoordinator::new(
        "mock-win32-self-heal",
        cfg,
        Box::new(move || {
            Box::new(MockInspector {
                state: Arc::clone(&insp_state_fac),
            })
        }),
        Box::new(move |_| {
            let instance_id = surf_state_fac.created.fetch_add(1, Ordering::Relaxed) + 1;
            Ok(Box::new(FailingThenHealthySurface {
                instance_id,
                state: Arc::clone(&surf_state_fac),
                health: Win32OverlayPresentHealth::default(),
                visible: false,
                last_error: None,
            }))
        }),
    )
    .with_tick_interval(Duration::from_millis(20))
    .with_discovery_backoff(Duration::from_millis(50));

    let mut scene = OverlayScene::new();
    scene.push(
        LAYER_A,
        OverlayPrimitive::Rect {
            space: CoordSpace::WindowFramePixel,
            x: 16.0,
            y: 16.0,
            width: 80.0,
            height: 40.0,
            fill: Some(Color::GREEN),
            stroke: None,
            radius: 0.0,
        },
    );
    coordinator.update_scene(scene);
    coordinator.set_enabled(true);

    // Wait for instance #1 to hit 3 consecutive failures, shut down, and instance #2 to recover
    // (includes the coordinator's 2s RECONNECT_BACKOFF after initial creation).
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let st = coordinator.status();
        if surf_state.created.load(Ordering::Relaxed) >= 2
            && surf_state.succeeded_presents.load(Ordering::Relaxed) >= 1
            && st.connected
            && st.surface_active
            && st.last_error.is_none()
        {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "coordinator did not recreate and heal surface in time: created={}, shutdowns={}, failed={}, succeeded={}, status={st:?}",
            surf_state.created.load(Ordering::Relaxed),
            surf_state.shutdowns.load(Ordering::Relaxed),
            surf_state.failed_presents.load(Ordering::Relaxed),
            surf_state.succeeded_presents.load(Ordering::Relaxed),
        );
        std::thread::sleep(Duration::from_millis(25));
    }

    assert_eq!(
        surf_state.failed_presents.load(Ordering::Relaxed),
        WIN32_OVERLAY_PRESENT_FAILURE_THRESHOLD as usize,
        "broken surface must fail exactly the threshold count before triggering teardown"
    );
    assert!(
        surf_state.shutdowns.load(Ordering::Relaxed) >= 1,
        "broken surface must be shut down before recreating"
    );
    assert!(
        surf_state.recreated_rect_calls.load(Ordering::Relaxed) >= 1,
        "recreated surface must receive fresh rect/z-order promotion"
    );

    coordinator.shutdown();
}
