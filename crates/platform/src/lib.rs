//! Cross-platform strictly read-only window capture and click-through overlay host layer.
//!
//! Security & compliance invariant:
//! - Provides ONLY read-only window discovery/capture (`WindowCapturer`) and
//!   click-through transparent HUD display (`OverlayBackend`).
//! - Contains ZERO keyboard/mouse input injection code or crates on every OS.
//! - Contains ZERO application-specific hardcoding: app names, overlay namespaces,
//!   target window selectors, and OS permission prompts are injected via [`PlatformHostConfig`].

use std::borrow::Cow;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use image::RgbaImage;
use overlay::{LayerMask, OverlayFontSet, OverlayHostStatus, OverlayScene, OverlayViewport};
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub mod pipeline;
pub mod primitives;

#[cfg(target_os = "linux")]
pub mod linux;
#[cfg(target_os = "macos")]
pub mod macos;
#[cfg(target_os = "windows")]
pub mod windows;

pub use pipeline::{
    CapturePipeline, FramePostProcessor, MacosClientCropResult, OverlayCoordinator,
    OverlayCoordinatorCore, OverlayCoordinatorInput, OverlayEventWatcher,
    WIN32_OVERLAY_PRESENT_FAILURE_THRESHOLD, WgcStaleFrameDecision, Win32OverlayPresentHealth,
    Win32OverlayZOrderState, Win32VisibilityAction, compute_client_crop, evaluate_wgc_stale_frame,
    is_browser_window, is_imgui_auxiliary_window, is_windows_target_overlay_foreground,
    matches_window_selector, resolve_macos_client_crop, resolve_windows_client_crop,
    score_window_candidate, select_best_window, should_skip_window_pid, snapshot_matches_selector,
};
pub use primitives::{
    ClientSizeHint, CropRect, FrameSource, MonitorSnapshot, OverlaySurface, OverlaySurfaceStatus,
    PixelFormat, RawFrame, WindowInspector, WindowSnapshot,
};

fn default_dpi_scale() -> f32 {
    1.0
}

fn default_is_foreground() -> bool {
    true
}

/// Application-injected platform host configuration (zero hardcoded app identity in `platform`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlatformHostConfig {
    /// Human-readable application display name (used in OS permission prompts if no custom hint is given).
    pub app_name: String,
    /// Overlay namespace / Win32 window class / background thread name prefix.
    pub overlay_namespace: String,
    /// Optional custom permission hint returned when OS screen-capture access is denied (e.g. macOS).
    pub screen_capture_permission_hint: Option<String>,
    /// Optional initial target window selector for overlay hosts.
    pub initial_target: Option<WindowSelector>,
}

impl Default for PlatformHostConfig {
    fn default() -> Self {
        Self {
            app_name: "desktop-overlay".to_string(),
            overlay_namespace: "desktop-overlay".to_string(),
            screen_capture_permission_hint: None,
            initial_target: None,
        }
    }
}

impl PlatformHostConfig {
    pub fn permission_denied_message(&self) -> String {
        if let Some(hint) = self
            .screen_capture_permission_hint
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return hint.to_string();
        }
        format!("请在系统屏幕录制权限设置中授权 {}", self.app_name.trim())
    }
}

#[derive(Debug, Error)]
pub enum PlatformError {
    #[error("未找到匹配的目标窗口: {0}")]
    WindowNotFound(String),
    #[error("窗口抓帧失败: {0}")]
    CaptureFailed(String),
    #[error("平台浮层不可用: {0}")]
    OverlayUnavailable(String),
    #[error("缺少系统权限: {0}")]
    PermissionDenied(String),
    #[error("当前平台或编译特性不支持该能力: {0}")]
    Unsupported(String),
    #[error("底层平台 I/O 错误: {0}")]
    Io(String),
}

/// Target window matching rule (read-only, application-defined).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum WindowSelector {
    /// Match by window class, process name, or executable filename from `process_path`.
    Class(String),
    /// Match by window title substring or exact title (filters out known browser windows).
    Title(String),
    /// Match by platform-specific window identifier (Hyprland hex address / Win32 HWND / macOS CGWindowID).
    NativeId(String),
    /// Strict positive-identity multi-rule matcher.
    ///
    /// A candidate window must satisfy at least one positive identity rule:
    /// - `classes`: strong window class, `process_name`, or `process_path` executable filename
    ///   match (`titles` only provide an exact-match tie-breaking bonus).
    /// - `title_guarded_classes`: wrapper/launcher class or process-name match (supports exact
    ///   names such as `"XIV on Mac"` or trailing `*` prefix wildcards such as `"wine*"`) that
    ///   is only accepted when the window title **exactly** matches one of `titles` (trimmed,
    ///   ASCII case-insensitive; never substring `contains`).
    ///
    /// Any window matching neither `classes` nor `title_guarded_classes` is unconditionally
    /// rejected regardless of its title.
    Any {
        classes: Vec<String>,
        #[serde(default)]
        title_guarded_classes: Vec<String>,
        titles: Vec<String>,
    },
}

impl Default for WindowSelector {
    fn default() -> Self {
        Self::Class(String::new())
    }
}

impl WindowSelector {
    pub fn display_label(&self) -> String {
        match self {
            Self::Class(c) => c.clone(),
            Self::Title(t) => t.clone(),
            Self::NativeId(id) => id.clone(),
            Self::Any {
                classes,
                title_guarded_classes,
                titles,
            } => classes
                .first()
                .or_else(|| title_guarded_classes.first())
                .or_else(|| titles.first())
                .cloned()
                .unwrap_or_default(),
        }
    }
}

/// User-selectable read-only window capture backend preference.
///
/// `Auto` preserves the platform's default priority chain with automatic fallback.
/// Selecting a concrete backend locks the capture pipeline to that backend (and reports
/// an explicit diagnostic error if it cannot capture, instead of silently falling back).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CaptureBackendPreference {
    #[default]
    Auto,
    /// Windows: Windows.Graphics.Capture (D3D11)
    Wgc,
    /// Windows: PrintWindow(PW_CLIENTONLY | PW_RENDERFULLCONTENT)
    PrintWindow,
    /// Windows: BitBlt(SRCCOPY)
    BitBlt,
    /// Linux Wayland: ext-image-copy-capture-v1
    WaylandCopyCapture,
    /// Linux Hyprland: hyprland-toplevel-export-v1
    HyprlandToplevelExport,
    /// macOS: CGWindowListCreateImage
    CgWindowList,
}

/// Platform-available capture backend option for UI selectors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CaptureBackendOption {
    pub preference: CaptureBackendPreference,
    pub label: &'static str,
    pub description: &'static str,
}

impl CaptureBackendPreference {
    /// Stable backend identifier matching [`FrameSource::backend_id`] (`None` for `Auto`).
    pub fn backend_id(self) -> Option<&'static str> {
        match self {
            Self::Auto => None,
            Self::Wgc => Some("windows-wgc"),
            Self::PrintWindow => Some("windows-printwindow"),
            Self::BitBlt => Some("windows-bitblt"),
            Self::WaylandCopyCapture => Some("ext-image-copy-capture-v1"),
            Self::HyprlandToplevelExport => Some("hyprland-toplevel-export-v1"),
            Self::CgWindowList => Some("macos-coregraphics"),
        }
    }

    /// Friendly UI display label for this backend preference on the current OS.
    pub fn display_label(self) -> &'static str {
        match self {
            Self::Auto => {
                #[cfg(target_os = "windows")]
                {
                    "自动（WGC 优先）"
                }
                #[cfg(target_os = "linux")]
                {
                    "自动（Wayland 优先）"
                }
                #[cfg(target_os = "macos")]
                {
                    "自动（CoreGraphics）"
                }
            }
            Self::Wgc => "Windows.Graphics.Capture (WGC)",
            Self::PrintWindow => "PrintWindow (GDI)",
            Self::BitBlt => "BitBlt (GDI)",
            Self::WaylandCopyCapture => "Wayland 副本捕获 (ext-image-copy-capture)",
            Self::HyprlandToplevelExport => "Hyprland 顶层导出 (toplevel-export)",
            Self::CgWindowList => "CoreGraphics (CGWindowList)",
        }
    }

    /// Whether this preference is applicable on the currently compiled target OS.
    pub fn is_supported_on_current_platform(self) -> bool {
        match self {
            Self::Auto => true,
            Self::Wgc | Self::PrintWindow | Self::BitBlt => cfg!(target_os = "windows"),
            Self::WaylandCopyCapture | Self::HyprlandToplevelExport => cfg!(target_os = "linux"),
            Self::CgWindowList => cfg!(target_os = "macos"),
        }
    }
}

/// Return the ordered list of selectable capture backend options for the current platform.
pub fn available_capture_backends() -> Vec<CaptureBackendOption> {
    #[cfg(target_os = "windows")]
    {
        vec![
            CaptureBackendOption {
                preference: CaptureBackendPreference::Auto,
                label: CaptureBackendPreference::Auto.display_label(),
                description: "优先 WGC，异常时自动降级至 PrintWindow / BitBlt",
            },
            CaptureBackendOption {
                preference: CaptureBackendPreference::Wgc,
                label: CaptureBackendPreference::Wgc.display_label(),
                description: "现代 GPU 低开销抓帧，支持后台遮挡窗口",
            },
            CaptureBackendOption {
                preference: CaptureBackendPreference::PrintWindow,
                label: CaptureBackendPreference::PrintWindow.display_label(),
                description: "GDI 客户区渲染抓取，适合 WGC 黑屏或兼容场景",
            },
            CaptureBackendOption {
                preference: CaptureBackendPreference::BitBlt,
                label: CaptureBackendPreference::BitBlt.display_label(),
                description: "传统 GDI 位块拷贝，仅支持前台可见窗口",
            },
        ]
    }
    #[cfg(target_os = "linux")]
    {
        vec![
            CaptureBackendOption {
                preference: CaptureBackendPreference::Auto,
                label: CaptureBackendPreference::Auto.display_label(),
                description: "优先 ext-image-copy-capture-v1，自动回退至 hyprland-toplevel-export-v1",
            },
            CaptureBackendOption {
                preference: CaptureBackendPreference::WaylandCopyCapture,
                label: CaptureBackendPreference::WaylandCopyCapture.display_label(),
                description: "标准 Wayland 协议单窗口后台抓帧",
            },
            CaptureBackendOption {
                preference: CaptureBackendPreference::HyprlandToplevelExport,
                label: CaptureBackendPreference::HyprlandToplevelExport.display_label(),
                description: "Hyprland 专属顶层窗口导出协议",
            },
        ]
    }
    #[cfg(target_os = "macos")]
    {
        vec![
            CaptureBackendOption {
                preference: CaptureBackendPreference::Auto,
                label: CaptureBackendPreference::Auto.display_label(),
                description: "使用系统 CoreGraphics 窗口抓帧",
            },
            CaptureBackendOption {
                preference: CaptureBackendPreference::CgWindowList,
                label: CaptureBackendPreference::CgWindowList.display_label(),
                description: "CGWindowListCreateImage 窗口抓帧（需屏幕录制权限）",
            },
        ]
    }
}

/// Metadata for a discovered desktop window.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WindowInfo {
    pub native_id: String,
    pub class: String,
    pub title: String,
    #[serde(default)]
    pub process_name: Option<String>,
    #[serde(default)]
    pub process_path: Option<PathBuf>,
    pub width: u32,
    pub height: u32,
    pub visible: bool,
}

/// Target window pure client-area geometry in screen coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TargetWindowGeometry {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
    pub visible: bool,
    #[serde(default = "default_dpi_scale")]
    pub dpi_scale: f32,
    #[serde(default = "default_is_foreground")]
    pub is_foreground: bool,
}

impl Default for TargetWindowGeometry {
    fn default() -> Self {
        Self {
            x: 0,
            y: 0,
            width: 0,
            height: 0,
            visible: false,
            dpi_scale: 1.0,
            is_foreground: true,
        }
    }
}

/// Diagnostic metadata attached when `Auto` capture mode is temporarily degraded to a
/// lower-priority backend (e.g. `PrintWindow` / `BitBlt`) while periodically probing recovery
/// back to a higher-priority backend (e.g. `Windows.Graphics.Capture`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CaptureDegradedInfo {
    pub primary_backend_id: &'static str,
    pub primary_backend_name: &'static str,
    pub reason: String,
}

/// Read-only captured RGBA8 frame from a target window.
#[derive(Debug, Clone)]
pub struct CapturedFrame {
    pub image: RgbaImage,
    pub backend: &'static str,
    pub backend_name: Cow<'static, str>,
    pub elapsed: Duration,
    pub buffer_to_game_scale: f32,
    /// Raw buffer dimensions `(width, height)` before any client-area cropping.
    pub raw_frame_size: (u32, u32),
    /// Applied client-area crop inside `raw_frame_size` (`None` when captured frame was already client-only).
    pub client_crop: Option<CropRect>,
    /// Populated when `Auto` mode temporarily fell back to a lower-priority capture backend.
    pub degraded: Option<CaptureDegradedInfo>,
}

/// Strictly read-only desktop window capturer trait.
pub trait WindowCapturer: Send {
    fn backend_name(&self) -> &'static str;
    fn list_candidate_windows(&self) -> Result<Vec<WindowInfo>, PlatformError>;
    fn connect(&mut self, selector: &WindowSelector) -> Result<WindowInfo, PlatformError>;
    fn capture_frame(&mut self) -> Result<CapturedFrame, PlatformError>;
    fn target_geometry(&self) -> Result<Option<TargetWindowGeometry>, PlatformError>;
    fn disconnect(&mut self);

    /// Dynamically switch the preferred capture backend at runtime without restarting.
    fn set_capture_preference(&mut self, _preference: CaptureBackendPreference) {}

    /// Current active capture backend preference.
    fn capture_preference(&self) -> CaptureBackendPreference {
        CaptureBackendPreference::Auto
    }

    /// Install an optional cooperative stop flag so blocking capture waits exit promptly on stop.
    fn set_stop_flag(&mut self, _stop: Option<Arc<AtomicBool>>) {}

    /// Provide an optional expected game client-area hint (e.g. from `FFXIV.cfg`) for platforms
    /// whose capture API includes outer window chrome such as the macOS title bar.
    fn set_client_size_hint(&mut self, _hint: Option<ClientSizeHint>) {}

    /// Return the most recently cached target window geometry captured during `capture_frame()`, if any.
    fn last_target_geometry(&self) -> Option<TargetWindowGeometry> {
        None
    }
}

/// Click-through transparent overlay host trait consuming `overlay` scenes.
pub trait OverlayBackend: Send + Sync {
    fn backend_name(&self) -> &'static str;
    fn set_enabled(&self, enabled: bool);
    fn is_enabled(&self) -> bool;
    /// Temporarily pause or resume overlay presentation without changing `enabled`.
    fn set_paused(&self, _paused: bool) {}
    /// Whether overlay presentation is currently paused.
    fn is_paused(&self) -> bool {
        false
    }
    fn set_target(&self, selector: WindowSelector);
    fn update_scene(&self, scene: OverlayScene);
    fn set_opacity(&self, opacity: f32);
    fn set_layer_mask(&self, mask: LayerMask);
    fn set_frame_size_hint(&self, frame_size: Option<(u32, u32)>);
    fn set_font_bytes(&self, bytes: Option<Arc<[u8]>>);
    /// Replace Regular + optional Bold overlay fonts (preserving `.ttc` `face_index`).
    fn set_font_set(&self, fonts: OverlayFontSet) {
        self.set_font_bytes(fonts.regular.map(|f| f.bytes));
    }
    /// Optionally push foreground state observed from [`TargetWindowGeometry::is_foreground`].
    fn set_target_foreground(&self, is_foreground: bool) {
        self.set_target_foreground_hint(Some(is_foreground));
    }
    /// Set or clear (`None`) an external foreground hint for the target window.
    fn set_target_foreground_hint(&self, _is_foreground: Option<bool>) {}
    /// Clear any latched external foreground hint so live inspector state drives visibility.
    fn clear_target_foreground_hint(&self) {
        self.set_target_foreground_hint(None);
    }
    /// Request an asynchronous teardown and fresh recreation of the native overlay surface.
    fn request_surface_recreate(&self) {}
    fn status(&self) -> OverlayHostStatus;
    fn shutdown(&self);
}

/// Platform-neutral no-op overlay backend (used in headless tests or unsupported compositors).
pub struct NoopOverlayBackend {
    state: Mutex<NoopOverlayState>,
}

#[derive(Default)]
struct NoopOverlayState {
    enabled: bool,
    paused: bool,
    selector: WindowSelector,
    opacity: f32,
    layer_mask: LayerMask,
    frame_size_hint: Option<(u32, u32)>,
    target_foreground_hint: Option<bool>,
    recreate_generation: u64,
    viewport: Option<OverlayViewport>,
}

impl Default for NoopOverlayBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl NoopOverlayBackend {
    pub fn new() -> Self {
        Self {
            state: Mutex::new(NoopOverlayState {
                enabled: false,
                paused: false,
                selector: WindowSelector::default(),
                opacity: 0.88,
                layer_mask: LayerMask::all(),
                frame_size_hint: None,
                target_foreground_hint: None,
                recreate_generation: 0,
                viewport: None,
            }),
        }
    }
}

impl OverlayBackend for NoopOverlayBackend {
    fn backend_name(&self) -> &'static str {
        "noop"
    }

    fn set_enabled(&self, enabled: bool) {
        if let Ok(mut guard) = self.state.lock() {
            guard.enabled = enabled;
        }
    }

    fn is_enabled(&self) -> bool {
        self.state.lock().map(|g| g.enabled).unwrap_or(false)
    }

    fn set_paused(&self, paused: bool) {
        if let Ok(mut guard) = self.state.lock() {
            guard.paused = paused;
        }
    }

    fn is_paused(&self) -> bool {
        self.state.lock().map(|g| g.paused).unwrap_or(false)
    }

    fn set_target(&self, selector: WindowSelector) {
        if let Ok(mut guard) = self.state.lock() {
            guard.selector = selector;
        }
    }

    fn update_scene(&self, _scene: OverlayScene) {}

    fn set_opacity(&self, opacity: f32) {
        if let Ok(mut guard) = self.state.lock() {
            guard.opacity = opacity.clamp(0.0, 1.0);
        }
    }

    fn set_layer_mask(&self, mask: LayerMask) {
        if let Ok(mut guard) = self.state.lock() {
            guard.layer_mask = mask;
        }
    }

    fn set_frame_size_hint(&self, frame_size: Option<(u32, u32)>) {
        if let Ok(mut guard) = self.state.lock() {
            guard.frame_size_hint = frame_size;
        }
    }

    fn set_font_bytes(&self, _bytes: Option<Arc<[u8]>>) {}
    fn set_font_set(&self, _fonts: OverlayFontSet) {}

    fn set_target_foreground(&self, is_foreground: bool) {
        self.set_target_foreground_hint(Some(is_foreground));
    }

    fn set_target_foreground_hint(&self, is_foreground: Option<bool>) {
        if let Ok(mut guard) = self.state.lock() {
            guard.target_foreground_hint = is_foreground;
        }
    }

    fn request_surface_recreate(&self) {
        if let Ok(mut guard) = self.state.lock() {
            guard.recreate_generation = guard.recreate_generation.wrapping_add(1);
        }
    }

    fn status(&self) -> OverlayHostStatus {
        let guard = self.state.lock().ok();
        OverlayHostStatus {
            enabled: guard.as_ref().is_some_and(|g| g.enabled),
            backend: self.backend_name(),
            connected: false,
            surface_active: false,
            target_window_class: guard
                .as_ref()
                .map(|g| g.selector.display_label())
                .unwrap_or_default(),
            target_found: false,
            target_visible: false,
            bound_output: None,
            viewport: guard.and_then(|g| g.viewport),
            last_error: None,
            frame_count: 0,
        }
    }

    fn shutdown(&self) {
        self.set_enabled(false);
    }
}

/// Construct the default platform-native read-only window capturer using default host configuration.
pub fn default_window_capturer() -> Box<dyn WindowCapturer> {
    default_window_capturer_with_config(PlatformHostConfig::default())
}

/// Construct the platform-native read-only window capturer with explicit [`PlatformHostConfig`].
pub fn default_window_capturer_with_config(config: PlatformHostConfig) -> Box<dyn WindowCapturer> {
    default_window_capturer_with_preference(config, CaptureBackendPreference::Auto)
}

/// Construct the platform-native read-only window capturer with explicit [`PlatformHostConfig`]
/// and [`CaptureBackendPreference`].
pub fn default_window_capturer_with_preference(
    config: PlatformHostConfig,
    preference: CaptureBackendPreference,
) -> Box<dyn WindowCapturer> {
    #[cfg(target_os = "linux")]
    {
        let _ = config;
        Box::new(linux::LinuxWindowCapturer::with_preference(preference))
    }
    #[cfg(target_os = "windows")]
    {
        let _ = config;
        Box::new(windows::WindowsCapturer::with_preference(preference))
    }
    #[cfg(target_os = "macos")]
    {
        Box::new(macos::MacosCapturer::with_config_and_preference(
            config, preference,
        ))
    }
}

/// Construct the default platform-native click-through overlay backend (defaults disabled).
pub fn default_overlay_backend() -> Box<dyn OverlayBackend> {
    default_overlay_backend_with_config(PlatformHostConfig::default())
}

/// Construct the platform-native click-through overlay backend with explicit [`PlatformHostConfig`].
pub fn default_overlay_backend_with_config(config: PlatformHostConfig) -> Box<dyn OverlayBackend> {
    #[cfg(target_os = "linux")]
    {
        Box::new(linux::LinuxOverlayBackend::with_config(config))
    }
    #[cfg(target_os = "windows")]
    {
        Box::new(windows::WindowsOverlayBackend::with_config(config))
    }
    #[cfg(target_os = "macos")]
    {
        Box::new(macos::MacosOverlayBackend::with_config(config))
    }
}
