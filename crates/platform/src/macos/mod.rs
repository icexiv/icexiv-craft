//! Strictly read-only macOS platform primitives (CoreGraphics + placeholder OverlaySurface).
//!
//! - Window discovery via `CGWindowListCopyWindowInfo` ([`MacosWindowInspector`]).
//! - Read-only frame capture via `CGWindowListCreateImage` ([`CoreGraphicsFrameSource`]),
//!   reporting Retina backing scale via `buffer_to_game_scale`.
//! - Placeholder click-through [`OverlaySurface`] integrated with [`OverlayCoordinator`].
//! - ZERO keyboard/mouse input APIs.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use core_foundation::array::CFArray;
use core_foundation::base::{CFType, TCFType};
use core_foundation::dictionary::CFDictionary;
use core_foundation::number::CFNumber;
use core_foundation::string::CFString;
use core_graphics::display::{
    CGPoint, CGRect, CGSize, kCGNullWindowID, kCGWindowImageBoundsIgnoreFraming,
    kCGWindowListExcludeDesktopElements, kCGWindowListOptionIncludingWindow,
    kCGWindowListOptionOnScreenOnly,
};
use core_graphics::window::{CGWindowID, copy_window_info, create_image};
use overlay::{LayerMask, OverlayFontSet, OverlayHostStatus, OverlayScene, RenderedFrame};

use crate::pipeline::{CapturePipeline, OverlayCoordinator, resolve_macos_client_crop};
use crate::primitives::{
    ClientSizeHint, FrameSource, OverlaySurface, OverlaySurfaceStatus, PixelFormat, RawFrame,
    WindowInspector, WindowSnapshot,
};
use crate::{
    CaptureBackendPreference, CapturedFrame, OverlayBackend, PlatformError, PlatformHostConfig,
    TargetWindowGeometry, WindowCapturer, WindowInfo, WindowSelector,
};

#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {
    fn CGPreflightScreenCaptureAccess() -> bool;
}

fn dict_string(dict: &CFDictionary<CFString, CFType>, key: &str) -> Option<String> {
    let k = CFString::new(key);
    let val = dict.find(&k)?;
    val.downcast::<CFString>().map(|s| s.to_string())
}

fn dict_i64(dict: &CFDictionary<CFString, CFType>, key: &str) -> Option<i64> {
    let k = CFString::new(key);
    let val = dict.find(&k)?;
    val.downcast::<CFNumber>().and_then(|n| n.to_i64())
}

fn dict_bounds(dict: &CFDictionary<CFString, CFType>) -> Option<(i32, i32, u32, u32)> {
    let k = CFString::new("kCGWindowBounds");
    let val = dict.find(&k)?;
    let bounds = val.downcast::<CFDictionary>()?;
    let typed: CFDictionary<CFString, CFType> =
        unsafe { CFDictionary::wrap_under_get_rule(bounds.as_concrete_TypeRef()) };
    let x = dict_i64(&typed, "X").unwrap_or(0) as i32;
    let y = dict_i64(&typed, "Y").unwrap_or(0) as i32;
    let w = dict_i64(&typed, "Width").unwrap_or(0).max(0) as u32;
    let h = dict_i64(&typed, "Height").unwrap_or(0).max(0) as u32;
    Some((x, y, w, h))
}

fn enumerate_cg_windows() -> Vec<(CGWindowID, WindowInfo, TargetWindowGeometry)> {
    let mut out = Vec::new();
    let Some(array) = copy_window_info(
        kCGWindowListOptionOnScreenOnly | kCGWindowListExcludeDesktopElements,
        kCGNullWindowID,
    ) else {
        return out;
    };
    let typed: CFArray<CFDictionary<CFString, CFType>> =
        unsafe { CFArray::wrap_under_get_rule(array.as_concrete_TypeRef()) };

    for idx in 0..typed.len() {
        let Some(dict) = typed.get(idx) else {
            continue;
        };
        let Some(wid) = dict_i64(&dict, "kCGWindowNumber") else {
            continue;
        };
        let owner = dict_string(&dict, "kCGWindowOwnerName").unwrap_or_default();
        let title = dict_string(&dict, "kCGWindowName").unwrap_or_default();
        let (x, y, width, height) = dict_bounds(&dict).unwrap_or((0, 0, 0, 0));
        if width == 0 || height == 0 {
            continue;
        }
        let process_name = (!owner.is_empty()).then(|| owner.clone());
        let info = WindowInfo {
            native_id: wid.to_string(),
            class: owner,
            title,
            process_name,
            process_path: None,
            width,
            height,
            visible: true,
        };
        let geo = TargetWindowGeometry {
            x,
            y,
            width,
            height,
            visible: true,
            dpi_scale: 1.0,
            is_foreground: true,
        };
        out.push((wid as CGWindowID, info, geo));
    }
    out
}

/// CoreGraphics implementation of [`WindowInspector`].
#[derive(Debug, Default, Clone, Copy)]
pub struct MacosWindowInspector;

impl MacosWindowInspector {
    pub fn new() -> Self {
        Self
    }
}

impl WindowInspector for MacosWindowInspector {
    fn list_windows(&self) -> Result<Vec<WindowInfo>, PlatformError> {
        Ok(enumerate_cg_windows()
            .into_iter()
            .map(|(_, info, _)| info)
            .collect())
    }

    fn query_window(&self, native_id: &str) -> Result<WindowSnapshot, PlatformError> {
        let target_id = native_id
            .trim()
            .parse::<CGWindowID>()
            .map_err(|_| PlatformError::WindowNotFound(native_id.to_string()))?;
        let (_, info, geo) = enumerate_cg_windows()
            .into_iter()
            .find(|(id, _, _)| *id == target_id)
            .ok_or_else(|| PlatformError::WindowNotFound(native_id.to_string()))?;

        Ok(WindowSnapshot {
            native_id: info.native_id,
            client_rect: geo,
            dpi_scale: geo.dpi_scale,
            is_foreground: geo.is_foreground,
            is_minimized: !geo.visible,
            process_name: info.process_name,
            process_path: info.process_path,
            class_name: info.class,
            title: info.title,
            monitor: None,
        })
    }
}

/// CoreGraphics implementation of [`FrameSource`].
pub struct CoreGraphicsFrameSource {
    config: PlatformHostConfig,
    bound_id: Option<CGWindowID>,
    client_hint: Option<ClientSizeHint>,
}

impl CoreGraphicsFrameSource {
    pub fn new(config: PlatformHostConfig) -> Self {
        Self {
            config,
            bound_id: None,
            client_hint: None,
        }
    }
}

impl FrameSource for CoreGraphicsFrameSource {
    fn backend_id(&self) -> &'static str {
        "macos-coregraphics"
    }

    fn display_name(&self) -> &'static str {
        "CoreGraphics"
    }

    fn open(&mut self, native_id: &str) -> Result<(), PlatformError> {
        let wid = native_id
            .trim()
            .parse::<CGWindowID>()
            .map_err(|_| PlatformError::WindowNotFound(native_id.to_string()))?;
        self.bound_id = Some(wid);
        Ok(())
    }

    fn grab(&mut self) -> Result<RawFrame, PlatformError> {
        if !unsafe { CGPreflightScreenCaptureAccess() } {
            return Err(PlatformError::PermissionDenied(
                self.config.permission_denied_message(),
            ));
        }
        let wid = self
            .bound_id
            .ok_or_else(|| PlatformError::WindowNotFound("尚未连接目标窗口".to_string()))?;
        let rect = CGRect::new(&CGPoint::new(0.0, 0.0), &CGSize::new(0.0, 0.0));
        let cg_img = create_image(
            rect,
            kCGWindowListOptionIncludingWindow,
            wid,
            kCGWindowImageBoundsIgnoreFraming,
        )
        .ok_or_else(|| PlatformError::CaptureFailed("CGWindowListCreateImage 失败".to_string()))?;

        let width = cg_img.width() as u32;
        let height = cg_img.height() as u32;
        let stride = cg_img.bytes_per_row() as u32;
        let data = cg_img.data();
        let bytes = data.bytes().to_vec();

        // Derive backing-to-logical ratio (e.g. 2.0 on Retina displays) and windowed title-bar crop
        // from CGWindow logical bounds + optional FFXIV.cfg client-area hint.
        let logical_size = enumerate_cg_windows()
            .into_iter()
            .find(|(id, _, _)| *id == wid)
            .map(|(_, _, geo)| (geo.width, geo.height));
        let resolved = resolve_macos_client_crop((width, height), logical_size, self.client_hint);

        Ok(RawFrame {
            width,
            height,
            stride,
            format: PixelFormat::Bgra8,
            bytes,
            client_crop: resolved.client_crop,
            buffer_to_game_scale: resolved.buffer_to_game_scale,
        })
    }

    fn close(&mut self) {
        self.bound_id = None;
    }

    fn set_client_size_hint(&mut self, hint: Option<ClientSizeHint>) {
        self.client_hint = hint;
    }
}

/// Strictly read-only macOS CoreGraphics capturer backed by [`CapturePipeline`].
pub struct MacosCapturer {
    pipeline: CapturePipeline<MacosWindowInspector>,
}

impl Default for MacosCapturer {
    fn default() -> Self {
        Self::new()
    }
}

impl MacosCapturer {
    pub fn new() -> Self {
        Self::with_config(PlatformHostConfig::default())
    }

    pub fn with_config(config: PlatformHostConfig) -> Self {
        Self::with_config_and_preference(config, CaptureBackendPreference::Auto)
    }

    pub fn with_config_and_preference(
        config: PlatformHostConfig,
        preference: CaptureBackendPreference,
    ) -> Self {
        let sources: Vec<Box<dyn FrameSource>> =
            vec![Box::new(CoreGraphicsFrameSource::new(config))];
        Self {
            pipeline: CapturePipeline::new(
                "macos-coregraphics",
                MacosWindowInspector::new(),
                sources,
            )
            .with_preference(preference),
        }
    }
}

impl WindowCapturer for MacosCapturer {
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

    fn set_client_size_hint(&mut self, hint: Option<ClientSizeHint>) {
        self.pipeline.set_client_size_hint(hint);
    }

    fn last_target_geometry(&self) -> Option<TargetWindowGeometry> {
        self.pipeline.last_target_geometry()
    }
}

/// Placeholder macOS [`OverlaySurface`] (safe off-main-thread; native AppKit `NSWindow`
/// integration requires main-thread dispatch).
struct MacosPlaceholderOverlaySurface {
    visible: bool,
    rect: Option<TargetWindowGeometry>,
}

impl MacosPlaceholderOverlaySurface {
    fn new() -> Self {
        Self {
            visible: false,
            rect: None,
        }
    }
}

impl OverlaySurface for MacosPlaceholderOverlaySurface {
    fn backend_name(&self) -> &'static str {
        "macos-nswindow-floating"
    }

    fn set_rect(&mut self, rect: TargetWindowGeometry) -> Result<(), PlatformError> {
        self.rect = Some(rect);
        Ok(())
    }

    fn set_visible(&mut self, visible: bool) -> Result<(), PlatformError> {
        self.visible = visible;
        Ok(())
    }

    fn present(&mut self, _frame: &RenderedFrame) -> Result<(), PlatformError> {
        Ok(())
    }

    fn shutdown(&mut self) {
        self.visible = false;
        self.rect = None;
    }

    fn status(&self) -> OverlaySurfaceStatus {
        OverlaySurfaceStatus {
            connected: false,
            surface_active: false,
            visible: false,
            bound_output: None,
            canvas_size: self.rect.map(|r| (r.width.max(1), r.height.max(1))),
            last_error: Some("macOS 原生浮层需主线程 AppKit 窗口集成（当前占位状态）".to_string()),
        }
    }
}

/// macOS transparent click-through floating `NSWindow` overlay backend backed by [`OverlayCoordinator`].
pub struct MacosOverlayBackend {
    coordinator: OverlayCoordinator,
}

impl Default for MacosOverlayBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl MacosOverlayBackend {
    pub fn new() -> Self {
        Self::with_config(PlatformHostConfig::default())
    }

    pub fn with_config(config: PlatformHostConfig) -> Self {
        let coordinator = OverlayCoordinator::new(
            "macos-nswindow-floating",
            config,
            Box::new(|| Box::new(MacosWindowInspector::new())),
            Box::new(|_| Ok(Box::new(MacosPlaceholderOverlaySurface::new()))),
        );
        Self { coordinator }
    }
}

impl OverlayBackend for MacosOverlayBackend {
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
