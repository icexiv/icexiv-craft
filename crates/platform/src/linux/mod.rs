pub mod capture;
pub mod overlay_host;
pub mod overlay_hyprland;
#[cfg(feature = "wayland")]
pub mod overlay_wayland;
#[cfg(feature = "wayland")]
pub mod wayland_capture;

use std::sync::Arc;

use overlay::{LayerMask, OverlayFontSet, OverlayHostStatus, OverlayScene};

pub use capture::{HyprlandWindowInspector, LinuxWindowCapturer};
pub use overlay_host::OverlayHost;
pub use overlay_hyprland::{
    HyprlandClient, HyprlandMonitor, HyprlandWorkspaceRef, ResolvedTarget,
    is_geometry_relevant_event, parse_clients_json, parse_monitors_json, resolve_target_viewport,
    resolve_target_viewport_by_selector,
};

use crate::{OverlayBackend, PlatformHostConfig, WindowSelector};

/// Linux Wayland Layer-Shell (`zwlr_layer_shell_v1`) transparent click-through overlay backend.
///
/// Safe by default: starts disabled and never connects to Wayland until `set_enabled(true)`.
pub struct LinuxOverlayBackend {
    inner: OverlayHost,
}

impl Default for LinuxOverlayBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl LinuxOverlayBackend {
    pub fn new() -> Self {
        Self::with_config(PlatformHostConfig::default())
    }

    pub fn with_config(config: PlatformHostConfig) -> Self {
        Self {
            inner: OverlayHost::with_config(config),
        }
    }
}

impl OverlayBackend for LinuxOverlayBackend {
    fn backend_name(&self) -> &'static str {
        #[cfg(feature = "wayland")]
        {
            "wayland-layer-shell"
        }
        #[cfg(not(feature = "wayland"))]
        {
            "noop"
        }
    }

    fn set_enabled(&self, enabled: bool) {
        self.inner.set_enabled(enabled);
    }

    fn is_enabled(&self) -> bool {
        self.inner.is_enabled()
    }

    fn set_paused(&self, paused: bool) {
        self.inner.set_paused(paused);
    }

    fn is_paused(&self) -> bool {
        self.inner.is_paused()
    }

    fn set_target(&self, selector: WindowSelector) {
        self.inner.set_target_selector(selector);
    }

    fn update_scene(&self, scene: OverlayScene) {
        self.inner.update_scene(scene);
    }

    fn set_opacity(&self, opacity: f32) {
        self.inner.set_opacity(opacity);
    }

    fn set_layer_mask(&self, mask: LayerMask) {
        self.inner.set_layer_mask(mask);
    }

    fn set_frame_size_hint(&self, frame_size: Option<(u32, u32)>) {
        self.inner.set_frame_size_hint(frame_size);
    }

    fn set_font_bytes(&self, bytes: Option<Arc<[u8]>>) {
        if let Some(b) = bytes {
            self.inner.set_font_bytes(b);
        }
    }

    fn set_font_set(&self, fonts: OverlayFontSet) {
        self.inner.set_font_set(fonts);
    }

    fn set_target_foreground(&self, is_foreground: bool) {
        self.inner.set_target_foreground(is_foreground);
    }

    fn set_target_foreground_hint(&self, is_foreground: Option<bool>) {
        self.inner.set_target_foreground_hint(is_foreground);
    }

    fn clear_target_foreground_hint(&self) {
        self.inner.clear_target_foreground_hint();
    }

    fn request_surface_recreate(&self) {
        self.inner.request_surface_recreate();
    }

    fn status(&self) -> OverlayHostStatus {
        self.inner.status()
    }

    fn shutdown(&self) {
        self.inner.shutdown();
    }
}
