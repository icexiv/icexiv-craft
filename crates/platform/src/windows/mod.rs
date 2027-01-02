//! Strictly read-only Windows platform backend (Win32 + Windows.Graphics.Capture).
//!
//! - Per-Monitor V2 DPI awareness via [`ensure_per_monitor_v2_dpi_awareness`].
//! - Window discovery and pure client-area inspection via [`WindowsInspector`].
//! - Pluggable capture chain via [`CapturePipeline`]:
//!   1. [`WgcFrameSource`] (`Windows.Graphics.Capture` + D3D11 staging texture + DWM client crop)
//!   2. [`PrintWindowFrameSource`] (`PW_CLIENTONLY | PW_RENDERFULLCONTENT`, cached GDI resources)
//!   3. [`BitBltFrameSource`] (cached GDI resources)
//! - Dumb click-through transparent layered window via [`WindowsOverlaySurface`] driven by
//!   the shared [`OverlayCoordinator`].
//! - ZERO keyboard/mouse input APIs.

pub mod capture;
pub mod inspector;
pub mod overlay;

use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Once};
use std::time::Duration;

use ::overlay::{LayerMask, OverlayFontSet, OverlayHostStatus, OverlayScene};
use windows::Win32::System::Threading::{
    GetCurrentProcess, PROCESS_POWER_THROTTLING_CURRENT_VERSION,
    PROCESS_POWER_THROTTLING_EXECUTION_SPEED, PROCESS_POWER_THROTTLING_STATE,
    ProcessPowerThrottling, SetProcessInformation,
};
use windows::Win32::UI::HiDpi::{
    DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, SetProcessDpiAwarenessContext,
};

pub use capture::{BitBltFrameSource, PrintWindowFrameSource, WgcFrameSource};
pub use inspector::WindowsInspector;
pub use overlay::WindowsOverlaySurface;

use crate::pipeline::{CapturePipeline, OverlayCoordinator};
use crate::primitives::FrameSource;
use crate::{
    CaptureBackendPreference, CapturedFrame, OverlayBackend, PlatformError, PlatformHostConfig,
    TargetWindowGeometry, WindowCapturer, WindowInfo, WindowSelector,
};

static DPI_AWARENESS_INIT: Once = Once::new();
static ECO_QOS_EXEMPT_INIT: Once = Once::new();

/// Idempotently enable Per-Monitor V2 DPI awareness for the current Windows process.
///
/// Safe to invoke multiple times (from `main()`, inspector creation, or capturer initialization);
/// if DPI awareness was already configured by a manifest or UI framework, the OS return error
/// is ignored cleanly.
pub fn ensure_per_monitor_v2_dpi_awareness() {
    DPI_AWARENESS_INIT.call_once(|| unsafe {
        let _ = SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    });
}

/// Idempotently exempt the current Windows process from Windows 11 EcoQoS / Efficiency Mode
/// (`PROCESS_POWER_THROTTLING_EXECUTION_SPEED`) so background capture, vision, solver, and
/// overlay threads are not throttled onto low-power E-cores while the main window is minimized
/// or occluded behind the target game.
pub fn disable_process_eco_qos() {
    ECO_QOS_EXEMPT_INIT.call_once(|| {
        let state = PROCESS_POWER_THROTTLING_STATE {
            Version: PROCESS_POWER_THROTTLING_CURRENT_VERSION,
            ControlMask: PROCESS_POWER_THROTTLING_EXECUTION_SPEED,
            StateMask: 0,
        };
        unsafe {
            if let Err(err) = SetProcessInformation(
                GetCurrentProcess(),
                ProcessPowerThrottling,
                (&state as *const PROCESS_POWER_THROTTLING_STATE).cast(),
                std::mem::size_of::<PROCESS_POWER_THROTTLING_STATE>() as u32,
            ) {
                tracing::debug!(
                    error = %err,
                    "SetProcessInformation(ProcessPowerThrottling) unsupported or declined"
                );
            }
        }
    });
}

/// Strictly read-only Windows capturer backed by [`CapturePipeline`].
///
/// Fallback priority chain: WGC -> PrintWindow (client-only full content) -> BitBlt.
pub struct WindowsCapturer {
    pipeline: CapturePipeline<WindowsInspector>,
}

impl Default for WindowsCapturer {
    fn default() -> Self {
        Self::new()
    }
}

impl WindowsCapturer {
    pub fn new() -> Self {
        Self::with_preference(CaptureBackendPreference::Auto)
    }

    pub fn with_preference(preference: CaptureBackendPreference) -> Self {
        ensure_per_monitor_v2_dpi_awareness();
        disable_process_eco_qos();
        let sources: Vec<Box<dyn FrameSource>> = vec![
            Box::new(WgcFrameSource::new()),
            Box::new(PrintWindowFrameSource::new()),
            Box::new(BitBltFrameSource::new()),
        ];
        Self {
            pipeline: CapturePipeline::new(
                "windows-capture-pipeline",
                WindowsInspector::new(),
                sources,
            )
            .with_preference(preference),
        }
    }
}

impl WindowCapturer for WindowsCapturer {
    fn backend_name(&self) -> &'static str {
        self.pipeline.backend_name()
    }

    fn list_candidate_windows(&self) -> Result<Vec<WindowInfo>, PlatformError> {
        self.pipeline.list_candidate_windows()
    }

    fn connect(&mut self, selector: &WindowSelector) -> Result<WindowInfo, PlatformError> {
        self.pipeline.connect(selector)
    }

    fn capture_frame(&mut self) -> Result<CapturedFrame, PlatformError> {
        self.pipeline.capture_frame()
    }

    fn target_geometry(&self) -> Result<Option<TargetWindowGeometry>, PlatformError> {
        self.pipeline.target_geometry()
    }

    fn disconnect(&mut self) {
        self.pipeline.disconnect();
    }

    fn set_capture_preference(&mut self, preference: CaptureBackendPreference) {
        self.pipeline.set_capture_preference(preference);
    }

    fn capture_preference(&self) -> CaptureBackendPreference {
        self.pipeline.capture_preference()
    }

    fn set_stop_flag(&mut self, stop: Option<Arc<AtomicBool>>) {
        self.pipeline.set_stop_flag(stop);
    }

    fn last_target_geometry(&self) -> Option<TargetWindowGeometry> {
        self.pipeline.last_target_geometry()
    }
}

/// Win32 click-through transparent layered window overlay backend backed by [`OverlayCoordinator`].
///
/// Lazy worker: never creates an OS window or background thread until `set_enabled(true)`.
pub struct WindowsOverlayBackend {
    coordinator: OverlayCoordinator,
}

impl Default for WindowsOverlayBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl WindowsOverlayBackend {
    pub fn new() -> Self {
        Self::with_config(PlatformHostConfig::default())
    }

    pub fn with_config(config: PlatformHostConfig) -> Self {
        ensure_per_monitor_v2_dpi_awareness();
        disable_process_eco_qos();
        let coordinator = OverlayCoordinator::new(
            "win32-layered-window",
            config,
            Box::new(|| Box::new(WindowsInspector::new())),
            Box::new(|cfg| {
                let surface = WindowsOverlaySurface::create(&cfg.overlay_namespace)?;
                Ok(Box::new(surface))
            }),
        )
        .with_tick_interval(Duration::from_millis(60))
        .with_discovery_backoff(Duration::from_millis(1000));

        Self { coordinator }
    }
}

impl OverlayBackend for WindowsOverlayBackend {
    fn backend_name(&self) -> &'static str {
        self.coordinator.backend_name()
    }

    fn set_enabled(&self, enabled: bool) {
        self.coordinator.set_enabled(enabled);
    }

    fn is_enabled(&self) -> bool {
        self.coordinator.is_enabled()
    }

    fn set_paused(&self, paused: bool) {
        self.coordinator.set_paused(paused);
    }

    fn is_paused(&self) -> bool {
        self.coordinator.is_paused()
    }

    fn set_target(&self, selector: WindowSelector) {
        self.coordinator.set_target(selector);
    }

    fn update_scene(&self, scene: OverlayScene) {
        self.coordinator.update_scene(scene);
    }

    fn set_opacity(&self, opacity: f32) {
        self.coordinator.set_opacity(opacity);
    }

    fn set_layer_mask(&self, mask: LayerMask) {
        self.coordinator.set_layer_mask(mask);
    }

    fn set_frame_size_hint(&self, frame_size: Option<(u32, u32)>) {
        self.coordinator.set_frame_size_hint(frame_size);
    }

    fn set_font_bytes(&self, bytes: Option<Arc<[u8]>>) {
        self.coordinator.set_font_bytes(bytes);
    }

    fn set_font_set(&self, fonts: OverlayFontSet) {
        self.coordinator.set_font_set(fonts);
    }

    fn set_target_foreground(&self, is_foreground: bool) {
        self.coordinator.set_target_foreground(is_foreground);
    }

    fn set_target_foreground_hint(&self, is_foreground: Option<bool>) {
        self.coordinator.set_target_foreground_hint(is_foreground);
    }

    fn clear_target_foreground_hint(&self) {
        self.coordinator.clear_target_foreground_hint();
    }

    fn request_surface_recreate(&self) {
        self.coordinator.request_surface_recreate();
    }

    fn status(&self) -> OverlayHostStatus {
        self.coordinator.status()
    }

    fn shutdown(&self) {
        self.coordinator.shutdown();
    }
}
