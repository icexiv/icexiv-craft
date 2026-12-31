use std::sync::Arc;
use std::time::Duration;

use overlay::{
    DirtyRect, LayerMask, OverlayFontSet, OverlayHostStatus, OverlayScene, RenderedFrame,
};

use crate::linux::capture::HyprlandWindowInspector;
#[cfg(all(target_os = "linux", feature = "wayland"))]
use crate::linux::overlay_hyprland::ipc as hypr_ipc;
#[cfg(all(target_os = "linux", feature = "wayland"))]
use crate::linux::overlay_wayland::WaylandLayerSession;
use crate::pipeline::{OverlayCoordinator, OverlayEventWatcher};
use crate::primitives::{OverlaySurface, OverlaySurfaceStatus};
use crate::{
    OverlayBackend, PlatformError, PlatformHostConfig, TargetWindowGeometry, WindowSelector,
};

fn backend_name() -> &'static str {
    #[cfg(all(target_os = "linux", feature = "wayland"))]
    {
        "wayland-layer-shell"
    }
    #[cfg(not(all(target_os = "linux", feature = "wayland")))]
    {
        "noop"
    }
}

#[cfg(all(target_os = "linux", feature = "wayland"))]
struct WaylandLayerOverlaySurface {
    session: WaylandLayerSession,
    visible: bool,
    surface_is_clear: bool,
    last_error: Option<String>,
}

#[cfg(all(target_os = "linux", feature = "wayland"))]
impl WaylandLayerOverlaySurface {
    fn connect(namespace: &str) -> Result<Self, PlatformError> {
        let session = WaylandLayerSession::connect(namespace)
            .map_err(|e| PlatformError::OverlayUnavailable(e.to_string()))?;
        Ok(Self {
            session,
            visible: false,
            surface_is_clear: true,
            last_error: None,
        })
    }
}

#[cfg(all(target_os = "linux", feature = "wayland"))]
impl OverlaySurface for WaylandLayerOverlaySurface {
    fn backend_name(&self) -> &'static str {
        "wayland-layer-shell"
    }

    fn is_output_bound(&self) -> bool {
        true
    }

    fn set_output(
        &mut self,
        output_name: Option<&str>,
        fallback_size: (u32, u32),
    ) -> Result<(), PlatformError> {
        let name = output_name.unwrap_or_default();
        self.session
            .ensure_surface_for_output(name, fallback_size)
            .map(|_| {
                self.last_error = None;
            })
            .map_err(|e| {
                let msg = e.to_string();
                self.last_error = Some(msg.clone());
                PlatformError::OverlayUnavailable(msg)
            })
    }

    fn set_rect(&mut self, _rect: TargetWindowGeometry) -> Result<(), PlatformError> {
        // Wayland layer-shell surface is output-anchored; per-window placement is rendered in the output buffer.
        Ok(())
    }

    fn set_visible(&mut self, visible: bool) -> Result<(), PlatformError> {
        self.visible = visible;
        if !visible && self.session.has_active_surface() && !self.surface_is_clear {
            self.session
                .clear_surface()
                .map_err(|e| PlatformError::OverlayUnavailable(e.to_string()))?;
            self.surface_is_clear = true;
        }
        Ok(())
    }

    fn present(&mut self, frame: &RenderedFrame) -> Result<(), PlatformError> {
        self.present_with_damage(frame, None)
    }

    fn present_with_damage(
        &mut self,
        frame: &RenderedFrame,
        dirty_rect: Option<DirtyRect>,
    ) -> Result<(), PlatformError> {
        self.session
            .commit_frame_with_damage(frame, dirty_rect)
            .map(|()| {
                self.surface_is_clear = frame.is_fully_transparent;
                self.last_error = None;
            })
            .map_err(|e| {
                let msg = e.to_string();
                self.last_error = Some(msg.clone());
                PlatformError::OverlayUnavailable(msg)
            })
    }

    fn poll_events(&mut self) -> Result<(), PlatformError> {
        self.session.poll_events().map_err(|e| {
            let msg = e.to_string();
            self.last_error = Some(msg.clone());
            PlatformError::OverlayUnavailable(msg)
        })
    }

    fn shutdown(&mut self) {
        self.session.destroy_surface();
        self.visible = false;
        self.surface_is_clear = true;
    }

    fn status(&self) -> OverlaySurfaceStatus {
        OverlaySurfaceStatus {
            connected: true,
            surface_active: self.session.has_active_surface(),
            visible: self.visible,
            bound_output: self.session.bound_output_name().map(ToOwned::to_owned),
            canvas_size: self.session.configured_size(),
            last_error: self.last_error.clone(),
        }
    }
}

#[cfg(all(target_os = "linux", feature = "wayland"))]
struct HyprlandSocket2Watcher {
    inner: hypr_ipc::HyprlandEventWatcher,
}

#[cfg(all(target_os = "linux", feature = "wayland"))]
impl OverlayEventWatcher for HyprlandSocket2Watcher {
    fn poll_geometry_changed(&mut self) -> Result<bool, PlatformError> {
        self.inner
            .poll_relevant_change()
            .map_err(|e| PlatformError::Io(e.to_string()))
    }
}

#[cfg(not(all(target_os = "linux", feature = "wayland")))]
struct DisabledWaylandSurface;

#[cfg(not(all(target_os = "linux", feature = "wayland")))]
impl OverlaySurface for DisabledWaylandSurface {
    fn backend_name(&self) -> &'static str {
        "noop"
    }

    fn set_rect(&mut self, _rect: TargetWindowGeometry) -> Result<(), PlatformError> {
        Ok(())
    }

    fn set_visible(&mut self, _visible: bool) -> Result<(), PlatformError> {
        Ok(())
    }

    fn present(&mut self, _frame: &RenderedFrame) -> Result<(), PlatformError> {
        Ok(())
    }

    fn shutdown(&mut self) {}

    fn status(&self) -> OverlaySurfaceStatus {
        OverlaySurfaceStatus {
            connected: false,
            surface_active: false,
            visible: false,
            bound_output: None,
            canvas_size: None,
            last_error: Some("当前平台未启用 Wayland Layer-Shell 后端，仅支持离线预览".to_string()),
        }
    }
}

/// 后台 Wayland / Hyprland 浮层宿主（基于跨平台 [`OverlayCoordinator`]）。
///
/// 默认处于关闭状态（`enabled = false`），构造时不会连接 Wayland 或启动后台线程；
/// 仅在显式调用 `set_enabled(true)` 后才按需建立连接并在关闭或 `Drop` 时立即销毁表面。
pub struct OverlayHost {
    coordinator: OverlayCoordinator,
}

impl Default for OverlayHost {
    fn default() -> Self {
        Self::new()
    }
}

impl OverlayHost {
    pub fn new() -> Self {
        Self::with_config(PlatformHostConfig::default())
    }

    pub fn with_config(config: PlatformHostConfig) -> Self {
        let coordinator = OverlayCoordinator::new(
            backend_name(),
            config,
            Box::new(|| Box::new(HyprlandWindowInspector::new())),
            Box::new(|cfg| {
                #[cfg(all(target_os = "linux", feature = "wayland"))]
                {
                    let surf = WaylandLayerOverlaySurface::connect(&cfg.overlay_namespace)?;
                    Ok(Box::new(surf))
                }
                #[cfg(not(all(target_os = "linux", feature = "wayland")))]
                {
                    let _ = cfg;
                    Ok(Box::new(DisabledWaylandSurface))
                }
            }),
        )
        .with_tick_interval(Duration::from_millis(60))
        .with_discovery_backoff(Duration::from_millis(1000));

        #[cfg(all(target_os = "linux", feature = "wayland"))]
        let coordinator = coordinator.with_event_watcher(Box::new(|| {
            hypr_ipc::HyprlandEventWatcher::connect()
                .map(|inner| {
                    Box::new(HyprlandSocket2Watcher { inner }) as Box<dyn OverlayEventWatcher>
                })
                .map_err(|e| PlatformError::Io(e.to_string()))
        }));

        Self { coordinator }
    }

    pub fn set_enabled(&self, enabled: bool) {
        self.coordinator.set_enabled(enabled);
    }

    pub fn is_enabled(&self) -> bool {
        self.coordinator.is_enabled()
    }

    pub fn set_paused(&self, paused: bool) {
        self.coordinator.set_paused(paused);
    }

    pub fn is_paused(&self) -> bool {
        self.coordinator.is_paused()
    }

    pub fn update_scene(&self, scene: OverlayScene) {
        self.coordinator.update_scene(scene);
    }

    pub fn set_target_window_class(&self, class: String) {
        self.set_target_selector(WindowSelector::Class(class.trim().to_string()));
    }

    pub fn set_target_selector(&self, selector: WindowSelector) {
        self.coordinator.set_target(selector);
    }

    pub fn set_layer_mask(&self, mask: LayerMask) {
        self.coordinator.set_layer_mask(mask);
    }

    pub fn set_opacity(&self, opacity: f32) {
        self.coordinator.set_opacity(opacity);
    }

    pub fn set_frame_size_hint(&self, frame_size: Option<(u32, u32)>) {
        self.coordinator.set_frame_size_hint(frame_size);
    }

    pub fn set_font_bytes(&self, font_bytes: Arc<[u8]>) {
        self.coordinator.set_font_bytes(Some(font_bytes));
    }

    pub fn set_font_set(&self, fonts: OverlayFontSet) {
        self.coordinator.set_font_set(fonts);
    }

    pub fn set_target_foreground(&self, is_foreground: bool) {
        self.coordinator.set_target_foreground(is_foreground);
    }

    pub fn set_target_foreground_hint(&self, is_foreground: Option<bool>) {
        self.coordinator.set_target_foreground_hint(is_foreground);
    }

    pub fn clear_target_foreground_hint(&self) {
        self.coordinator.clear_target_foreground_hint();
    }

    pub fn request_surface_recreate(&self) {
        self.coordinator.request_surface_recreate();
    }

    pub fn status(&self) -> OverlayHostStatus {
        self.coordinator.status()
    }

    pub fn shutdown(&self) {
        self.coordinator.shutdown();
    }
}
