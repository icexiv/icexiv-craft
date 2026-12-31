//! Minimal cross-platform OS primitives for read-only window inspection, frame capture,
//! and transparent click-through overlay presentation.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use overlay::{DirtyRect, RenderedFrame};
use serde::{Deserialize, Serialize};

use crate::{PlatformError, TargetWindowGeometry, WindowInfo};

/// Pixel memory layout of a raw captured frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PixelFormat {
    /// 4 bytes per pixel: `[R, G, B, A]`.
    Rgba8,
    /// 4 bytes per pixel: `[B, G, R, A]` (or `[B, G, R, X]`; converted to opaque RGBA8 in post-processing).
    Bgra8,
}

/// Crop rectangle within a raw captured buffer (in buffer pixels).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CropRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

/// Optional game client-area dimension hint (e.g. from `FFXIV.cfg` `ScreenMode` / `ScreenWidth` / `ScreenHeight`),
/// used on platforms whose window capture API includes non-client chrome such as the macOS title bar.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClientSizeHint {
    /// Display mode (`0` = windowed with OS title bar, `1` = exclusive fullscreen, `2` = borderless windowed).
    pub screen_mode: u32,
    /// Configured logical client width in game pixels.
    pub width: u32,
    /// Configured logical client height in game pixels.
    pub height: u32,
}

/// Raw frame returned by a platform [`FrameSource`] before shared cropping and pixel conversion.
#[derive(Debug, Clone)]
pub struct RawFrame {
    pub width: u32,
    pub height: u32,
    /// Row stride in bytes (must be at least `width * 4`).
    pub stride: u32,
    pub format: PixelFormat,
    pub bytes: Vec<u8>,
    /// Optional pure client-area crop rectangle inside this raw buffer.
    pub client_crop: Option<CropRect>,
    /// Scale ratio between captured buffer pixels and game logical coordinates (default `1.0`).
    pub buffer_to_game_scale: f32,
}

impl RawFrame {
    /// Build a tightly packed `RawFrame` with `stride = width * 4`, no crop, and `buffer_to_game_scale = 1.0`.
    pub fn packed(width: u32, height: u32, format: PixelFormat, bytes: Vec<u8>) -> Self {
        Self {
            width,
            height,
            stride: width.saturating_mul(4),
            format,
            bytes,
            client_crop: None,
            buffer_to_game_scale: 1.0,
        }
    }
}

/// Optional monitor metadata for output-bound overlay surfaces (such as Wayland layer-shell).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MonitorSnapshot {
    pub name: String,
    pub x: i32,
    pub y: i32,
    pub logical_width: f64,
    pub logical_height: f64,
    pub scale: f64,
}

/// Instantaneous read-only metadata snapshot for a single window.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WindowSnapshot {
    pub native_id: String,
    /// Pure client-area geometry in screen coordinates.
    pub client_rect: TargetWindowGeometry,
    pub dpi_scale: f32,
    pub is_foreground: bool,
    pub is_minimized: bool,
    pub process_name: Option<String>,
    #[serde(default)]
    pub process_path: Option<PathBuf>,
    pub class_name: String,
    pub title: String,
    /// Optional monitor bounds when the platform overlay surface binds to an entire output.
    #[serde(default)]
    pub monitor: Option<MonitorSnapshot>,
}

impl WindowSnapshot {
    /// Convert this single-window snapshot into a [`WindowInfo`] for selector validation/scoring.
    pub fn to_window_info(&self) -> WindowInfo {
        WindowInfo {
            native_id: self.native_id.clone(),
            class: self.class_name.clone(),
            title: self.title.clone(),
            process_name: self.process_name.clone(),
            process_path: self.process_path.clone(),
            width: self.client_rect.width,
            height: self.client_rect.height,
            visible: self.client_rect.visible && !self.is_minimized,
        }
    }
}

/// Read-only runtime status reported by an [`OverlaySurface`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OverlaySurfaceStatus {
    pub connected: bool,
    pub surface_active: bool,
    pub visible: bool,
    pub bound_output: Option<String>,
    pub canvas_size: Option<(u32, u32)>,
    pub last_error: Option<String>,
}

/// OS primitive 1: strictly read-only window enumerator and single-window geometry inspector.
pub trait WindowInspector: Send + Sync {
    /// Enumerate candidate top-level desktop windows.
    fn list_windows(&self) -> Result<Vec<WindowInfo>, PlatformError>;

    /// Query pure client-area rect, DPI scale, foreground/minimized state, and identity for `native_id`.
    fn query_window(&self, native_id: &str) -> Result<WindowSnapshot, PlatformError>;
}

/// OS primitive 2: pluggable single-backend read-only frame source.
pub trait FrameSource: Send {
    /// Stable machine identifier (e.g. `"windows-wgc"`, `"ext-image-copy-capture-v1"`).
    fn backend_id(&self) -> &'static str;

    /// Human-readable backend display name for diagnostics and UI.
    fn display_name(&self) -> &'static str;

    /// Bind or open capture resources for the given platform window identifier.
    fn open(&mut self, native_id: &str) -> Result<(), PlatformError>;

    /// Grab one raw frame from the opened target window.
    fn grab(&mut self) -> Result<RawFrame, PlatformError>;

    /// Release any opened capture handles (default no-op).
    fn close(&mut self) {}

    /// Install an optional cooperative cancellation flag checked during blocking waits.
    fn set_stop_flag(&mut self, _stop: Option<Arc<AtomicBool>>) {}

    /// Provide an optional expected game client-area hint (used by macOS windowed capture to crop the title bar).
    fn set_client_size_hint(&mut self, _hint: Option<ClientSizeHint>) {}
}

/// OS primitive 3: dumb transparent click-through overlay surface host.
///
/// Rendering, dirty detection, opacity, layer masks, and focus/minimize visibility policies
/// live in the shared cross-platform coordinator; implementations only manage native surface
/// placement, visibility, and presenting premultiplied RGBA frames.
pub trait OverlaySurface: Send {
    /// Stable backend identifier (e.g. `"wayland-layer-shell"`, `"win32-layered-window"`).
    fn backend_name(&self) -> &'static str;

    /// Update the target rectangle (in screen coordinates) where the overlay should sit.
    fn set_rect(&mut self, rect: TargetWindowGeometry) -> Result<(), PlatformError>;

    /// Show or hide the overlay surface (when hidden, no stale frame should remain visible).
    fn set_visible(&mut self, visible: bool) -> Result<(), PlatformError>;

    /// Present a rendered premultiplied RGBA8888 frame to the native surface.
    fn present(&mut self, frame: &RenderedFrame) -> Result<(), PlatformError>;

    /// Present a rendered premultiplied RGBA8888 frame along with an optional dirty bounding box
    /// of drawn pixels in `frame` (`None` when `frame.is_fully_transparent` or unknown).
    ///
    /// Default implementation delegates to [`OverlaySurface::present`].
    fn present_with_damage(
        &mut self,
        frame: &RenderedFrame,
        _dirty_rect: Option<DirtyRect>,
    ) -> Result<(), PlatformError> {
        self.present(frame)
    }

    /// Destroy native window/surface handles cleanly.
    fn shutdown(&mut self);

    /// Current native surface connection and visibility status.
    fn status(&self) -> OverlaySurfaceStatus;

    /// Optional output binding hook for compositors where surfaces attach to a monitor output
    /// (such as Wayland `zwlr_layer_shell_v1`). Default is a no-op.
    fn set_output(
        &mut self,
        _output_name: Option<&str>,
        _fallback_size: (u32, u32),
    ) -> Result<(), PlatformError> {
        Ok(())
    }

    /// Optional non-blocking native event pump (e.g. Wayland `dispatch_pending` or Win32 `PeekMessageW`).
    fn poll_events(&mut self) -> Result<(), PlatformError> {
        Ok(())
    }

    /// Returns `true` when this surface covers an entire monitor output rather than just the target client rect.
    fn is_output_bound(&self) -> bool {
        false
    }

    /// Returns `true` when `client_rect` width/height and native presentation use physical pixels directly
    /// (e.g. Win32 Per-Monitor V2) while viewport UI sizing still respects `dpi_scale`.
    fn uses_physical_pixels(&self) -> bool {
        false
    }
}
