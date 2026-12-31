#![forbid(unsafe_code)]

//! Pure-CPU `tiny-skia` 2D overlay scene IR, viewport transform, and offscreen premultiplied
//! `RGBA8888` rasterizer. Zero application or game-domain dependencies.

pub mod renderer;
pub mod scene;
pub mod viewport;

pub use renderer::{
    DirtyRect, HudCardLayoutMetrics, OverlayFontFace, OverlayFontSet, OverlayRenderer,
    RenderedFrame,
};
pub use scene::{
    Color, CoordSpace, HudAnchor, HudRow, HudRowStyle, HudSparkline, LayerMask, OverlayItem,
    OverlayLayer, OverlayPrimitive, OverlayScene, SparklineSeries, StrokeStyle,
};
pub use viewport::{MonitorGeometry, OverlayViewport, WindowGeometry};

/// Overlay 宿主运行状态快照（跨平台共享，供上层展示与诊断）。
#[derive(Debug, Clone, PartialEq)]
pub struct OverlayHostStatus {
    pub enabled: bool,
    pub backend: &'static str,
    pub connected: bool,
    pub surface_active: bool,
    pub target_window_class: String,
    pub target_found: bool,
    pub target_visible: bool,
    pub bound_output: Option<String>,
    pub viewport: Option<OverlayViewport>,
    pub last_error: Option<String>,
    pub frame_count: u64,
}

impl Default for OverlayHostStatus {
    fn default() -> Self {
        Self {
            enabled: false,
            backend: "noop",
            connected: false,
            surface_active: false,
            target_window_class: String::new(),
            target_found: false,
            target_visible: false,
            bound_output: None,
            viewport: None,
            last_error: None,
            frame_count: 0,
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum OverlayError {
    #[error("Hyprland IPC 错误: {0}")]
    HyprlandIpc(String),
    #[error("Wayland Layer-Shell 错误: {0}")]
    Wayland(String),
    #[error("平台浮层后端错误: {0}")]
    Platform(String),
}
