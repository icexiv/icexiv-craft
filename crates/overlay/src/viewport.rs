use serde::{Deserialize, Serialize};

use crate::scene::CoordSpace;

/// 显示器拓扑与缩放信息（与 Hyprland `j/monitors` 语义一致）
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MonitorGeometry {
    pub id: i32,
    pub name: String,
    /// 显示器在 Hyprland 全局逻辑空间中的左上角原点
    pub x: i32,
    pub y: i32,
    /// 物理像素分辨率（未旋转）
    pub phys_width: u32,
    pub phys_height: u32,
    /// 显示器分数/整数缩放倍率（如 `1.0666667`, `1.25`, `1.5`, `2.0`）
    pub scale: f64,
    /// 旋转变换（奇数表示 90°/270° 旋转，宽高互换）
    pub transform: u32,
    /// 该显示器当前激活的常规工作区 ID
    pub active_workspace_id: Option<i32>,
    /// 该显示器当前展开的特殊工作区 ID（0 或 None 表示未展开）
    pub special_workspace_id: Option<i32>,
}

impl MonitorGeometry {
    /// 计算该显示器在 Hyprland 全局逻辑空间中的宽高（自动处理旋转与分数缩放）
    pub fn logical_size(&self) -> (f64, f64) {
        let (pw, ph) = if self.transform % 2 == 1 {
            (self.phys_height, self.phys_width)
        } else {
            (self.phys_width, self.phys_height)
        };
        let scale = sanitize_scale(self.scale);
        (f64::from(pw) / scale, f64::from(ph) / scale)
    }

    /// 检查给定窗口所在工作区是否在该显示器当前可见
    pub fn is_workspace_visible(&self, workspace_id: i32) -> bool {
        if workspace_id < 0 {
            // Hyprland 特殊工作区（special:*）使用负数 ID
            self.special_workspace_id == Some(workspace_id)
        } else {
            match self.active_workspace_id {
                Some(active) => active == workspace_id,
                None => true,
            }
        }
    }
}

/// 目标窗口在 Hyprland 全局逻辑空间中的几何与可见状态
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct WindowGeometry {
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
    pub monitor_id: i32,
    pub workspace_id: i32,
    pub mapped: bool,
    pub hidden: bool,
}

/// Overlay 核心坐标变换器：负责多屏偏移、分数缩放与窗口可见性裁剪
///
/// 坐标约定：
/// - `win_*` 与 `mon_*` 均为 Hyprland 全局逻辑坐标（与 `zwlr_layer_shell_v1` `exclusive_zone = -1` 对齐）；
/// - `frame_w × frame_h` 为目标窗口的实际抓帧像素尺寸（在分数缩放如 `1.0667` 下约等于 `win_size × mon_scale`）；
/// - 将抓帧像素映射到 Overlay 逻辑画布时按 `win_size / frame_size` 比例缩放，彻底消除分数缩放舍入漂移。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OverlayViewport {
    pub win_x: f64,
    pub win_y: f64,
    pub win_w: f64,
    pub win_h: f64,
    pub mon_x: f64,
    pub mon_y: f64,
    pub mon_w: f64,
    pub mon_h: f64,
    pub mon_scale: f64,
    pub frame_w: u32,
    pub frame_h: u32,
    pub visible: bool,
}

impl OverlayViewport {
    /// 直接构造视口（适用于显式测试或自定义后端）
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        win_rect: (f64, f64, f64, f64),
        mon_rect: (f64, f64, f64, f64),
        mon_scale: f64,
        frame_size: (u32, u32),
        visible: bool,
    ) -> Self {
        let (win_x, win_y, win_w, win_h) = win_rect;
        let (mon_x, mon_y, mon_w, mon_h) = mon_rect;
        let scale = sanitize_scale(mon_scale);
        let has_valid_dims = win_w > 0.0 && win_h > 0.0 && mon_w > 0.0 && mon_h > 0.0;
        let mut vp = Self {
            win_x,
            win_y,
            win_w: win_w.max(0.0),
            win_h: win_h.max(0.0),
            mon_x,
            mon_y,
            mon_w: mon_w.max(0.0),
            mon_h: mon_h.max(0.0),
            mon_scale: scale,
            frame_w: frame_size.0.max(1),
            frame_h: frame_size.1.max(1),
            visible: visible && has_valid_dims,
        };
        if vp.visible && vp.clipped_window_rect_logical().is_none() {
            vp.visible = false;
        }
        vp
    }

    /// 按 64px 改窗滞后保护解析最终用于映射的抓帧尺寸。
    ///
    /// 当外部传入的 `frame_size` 为空、含 0 维度，或与当前窗口按 `dpi_scale` 推算出的
    /// 预期抓帧尺寸在宽或高上相差超过 64px 时（例如窗口刚缩放而抓帧仍是旧尺寸），
    /// 自动回退到实时推算尺寸，避免过渡期间浮层坐标拉伸漂移。
    pub fn resolve_frame_size_with_lag_guard(
        win_w: f64,
        win_h: f64,
        dpi_scale: f64,
        frame_size: Option<(u32, u32)>,
    ) -> (u32, u32) {
        let scale = sanitize_scale(dpi_scale);
        // Wayland `wp_fractional_scale_v1` / Hyprland 抓帧缓冲区尺寸按 `ceil(logical * scale)` 对齐；
        // 减去 1e-3 避免 `3225 * 1.0666667 = 3440.0001` 因十进制截断误差多进 1 像素。
        let est_frame = (
            (win_w.max(0.0) * scale - 1e-3).ceil().max(1.0) as u32,
            (win_h.max(0.0) * scale - 1e-3).ceil().max(1.0) as u32,
        );
        match frame_size {
            Some((fw, fh))
                if fw > 0
                    && fh > 0
                    && fw.abs_diff(est_frame.0) <= 64
                    && fh.abs_diff(est_frame.1) <= 64 =>
            {
                (fw, fh)
            }
            _ => est_frame,
        }
    }

    /// 跨平台通用视口构造器：根据目标窗口客户区矩形、DPI 缩放与抓帧像素尺寸构造视口，
    /// 并内置超过 64px 的改窗滞后保护。
    ///
    /// 默认将画布原点与宽高设为目标窗口自身矩形（适用于直接贴附目标客户区的浮层窗口）；
    /// 若浮层宿主覆盖整块显示器（如 Wayland layer-shell），可继续调用 [`Self::with_monitor_bounds`]。
    pub fn from_target_and_frame(
        win_x: i32,
        win_y: i32,
        win_w: u32,
        win_h: u32,
        dpi_scale: f32,
        frame_w: u32,
        frame_h: u32,
    ) -> Self {
        let scale = sanitize_scale(f64::from(dpi_scale));
        let w = f64::from(win_w);
        let h = f64::from(win_h);
        let frame_hint = (frame_w > 0 && frame_h > 0).then_some((frame_w, frame_h));
        let resolved_frame = Self::resolve_frame_size_with_lag_guard(w, h, scale, frame_hint);
        Self::new(
            (f64::from(win_x), f64::from(win_y), w, h),
            (f64::from(win_x), f64::from(win_y), w, h),
            scale,
            resolved_frame,
            win_w > 0 && win_h > 0,
        )
    }

    /// 在已解析好的窗口/抓帧视口上绑定整屏显示器边界与可见性（用于 Wayland layer-shell 等整屏宿主）。
    pub fn with_monitor_bounds(
        self,
        mon_x: f64,
        mon_y: f64,
        mon_w: f64,
        mon_h: f64,
        mon_scale: f64,
        visible: bool,
    ) -> Self {
        Self::new(
            (self.win_x, self.win_y, self.win_w, self.win_h),
            (mon_x, mon_y, mon_w, mon_h),
            mon_scale,
            (self.frame_w, self.frame_h),
            visible && self.visible,
        )
    }

    /// 由 Hyprland 窗口与显示器快照构造视口（复用 [`Self::from_target_and_frame`] 与 64px 滞后保护）
    pub fn from_hyprland(
        window: &WindowGeometry,
        monitor: &MonitorGeometry,
        frame_size: Option<(u32, u32)>,
    ) -> Self {
        let (mon_w, mon_h) = monitor.logical_size();
        let scale = sanitize_scale(monitor.scale);
        let win_w = u32::try_from(window.width).unwrap_or(0);
        let win_h = u32::try_from(window.height).unwrap_or(0);
        let (fw, fh) = frame_size.unwrap_or((0, 0));

        let base =
            Self::from_target_and_frame(window.x, window.y, win_w, win_h, scale as f32, fw, fh);

        let workspace_visible = monitor.is_workspace_visible(window.workspace_id);
        let visible = window.mapped
            && !window.hidden
            && window.width > 0
            && window.height > 0
            && workspace_visible;

        base.with_monitor_bounds(
            f64::from(monitor.x),
            f64::from(monitor.y),
            mon_w,
            mon_h,
            scale,
            visible,
        )
    }

    /// 构造离线预览用 1:1 视口（画布即为目标窗口，原点 `(0, 0)`，支持任意模拟抓帧分辨率）
    pub fn for_offline_preview(canvas_w: u32, canvas_h: u32, frame_w: u32, frame_h: u32) -> Self {
        let cw = f64::from(canvas_w.max(1));
        let ch = f64::from(canvas_h.max(1));
        Self::new(
            (0.0, 0.0, cw, ch),
            (0.0, 0.0, cw, ch),
            1.0,
            (frame_w.max(1), frame_h.max(1)),
            true,
        )
    }

    /// 目标窗口在当前绑定显示器逻辑坐标系下的矩形 `(x, y, w, h)`
    pub fn window_rect_in_monitor_logical(&self) -> (f64, f64, f64, f64) {
        (
            self.win_x - self.mon_x,
            self.win_y - self.mon_y,
            self.win_w,
            self.win_h,
        )
    }

    /// 目标窗口在当前显示器物理像素坐标系下的矩形 `(x, y, w, h)`（已乘以 `mon_scale`）
    pub fn window_rect_in_monitor_physical(&self) -> (f64, f64, f64, f64) {
        let (lx, ly, lw, lh) = self.window_rect_in_monitor_logical();
        (
            lx * self.mon_scale,
            ly * self.mon_scale,
            lw * self.mon_scale,
            lh * self.mon_scale,
        )
    }

    /// 将目标窗口矩形裁剪到当前显示器逻辑边界 `[0..mon_w, 0..mon_h]` 内；无交集返回 `None`
    pub fn clipped_window_rect_logical(&self) -> Option<(f32, f32, f32, f32)> {
        let (wx, wy, ww, wh) = self.window_rect_in_monitor_logical();
        let x0 = wx.max(0.0);
        let y0 = wy.max(0.0);
        let x1 = (wx + ww).min(self.mon_w);
        let y1 = (wy + wh).min(self.mon_h);
        if x1 <= x0 || y1 <= y0 {
            return None;
        }
        Some((x0 as f32, y0 as f32, (x1 - x0) as f32, (y1 - y0) as f32))
    }

    /// 将窗口归一化坐标 `(nx, ny) ∈ [0, 1]` 映射到当前显示器 Overlay 逻辑画布坐标
    pub fn map_normalized_to_logical(&self, nx: f32, ny: f32) -> (f32, f32) {
        let x = (self.win_x - self.mon_x) + f64::from(nx) * self.win_w;
        let y = (self.win_y - self.mon_y) + f64::from(ny) * self.win_h;
        (x as f32, y as f32)
    }

    /// 将窗口归一化矩形 `(nx, ny, nw, nh)` 映射到当前显示器 Overlay 逻辑画布矩形
    pub fn map_normalized_rect_to_logical(
        &self,
        nx: f32,
        ny: f32,
        nw: f32,
        nh: f32,
    ) -> (f32, f32, f32, f32) {
        let (x, y) = self.map_normalized_to_logical(nx, ny);
        (
            x,
            y,
            (f64::from(nw) * self.win_w) as f32,
            (f64::from(nh) * self.win_h) as f32,
        )
    }

    /// 将目标窗口抓帧像素坐标 `(px, py)` 映射到当前显示器 Overlay 逻辑画布坐标
    pub fn map_frame_pixel_to_logical(&self, px: f32, py: f32) -> (f32, f32) {
        let sx = self.win_w / f64::from(self.frame_w.max(1));
        let sy = self.win_h / f64::from(self.frame_h.max(1));
        let x = (self.win_x - self.mon_x) + f64::from(px) * sx;
        let y = (self.win_y - self.mon_y) + f64::from(py) * sy;
        (x as f32, y as f32)
    }

    /// 将目标窗口抓帧像素矩形 `(px, py, pw, ph)` 映射到当前显示器 Overlay 逻辑画布矩形
    pub fn map_frame_rect_to_logical(
        &self,
        px: f32,
        py: f32,
        pw: f32,
        ph: f32,
    ) -> (f32, f32, f32, f32) {
        let sx = self.win_w / f64::from(self.frame_w.max(1));
        let sy = self.win_h / f64::from(self.frame_h.max(1));
        let x = (self.win_x - self.mon_x) + f64::from(px) * sx;
        let y = (self.win_y - self.mon_y) + f64::from(py) * sy;
        (
            x as f32,
            y as f32,
            (f64::from(pw) * sx) as f32,
            (f64::from(ph) * sy) as f32,
        )
    }

    /// 将目标窗口抓帧像素坐标 `(px, py)` 映射到当前显示器物理缓冲区坐标（按 `mon_scale` 放大）
    pub fn map_frame_pixel_to_physical(&self, px: f32, py: f32) -> (f32, f32) {
        let (lx, ly) = self.map_frame_pixel_to_logical(px, py);
        (
            (f64::from(lx) * self.mon_scale) as f32,
            (f64::from(ly) * self.mon_scale) as f32,
        )
    }

    /// 将窗口归一化坐标 `(nx, ny)` 映射到当前显示器物理缓冲区坐标（按 `mon_scale` 放大）
    pub fn map_normalized_to_physical(&self, nx: f32, ny: f32) -> (f32, f32) {
        let (lx, ly) = self.map_normalized_to_logical(nx, ny);
        (
            (f64::from(lx) * self.mon_scale) as f32,
            (f64::from(ly) * self.mon_scale) as f32,
        )
    }

    /// 按指定坐标空间将点映射到 Overlay 逻辑画布坐标，再乘以渲染缓冲区缩放 `render_scale`
    pub fn map_point(&self, space: CoordSpace, x: f32, y: f32, render_scale: f64) -> (f32, f32) {
        let (lx, ly) = match space {
            CoordSpace::WindowFramePixel => self.map_frame_pixel_to_logical(x, y),
            CoordSpace::WindowNormalized => self.map_normalized_to_logical(x, y),
            CoordSpace::OverlayLogical => (x, y),
        };
        let rs = sanitize_scale(render_scale);
        ((f64::from(lx) * rs) as f32, (f64::from(ly) * rs) as f32)
    }

    /// 按指定坐标空间将矩形映射到渲染缓冲区像素坐标
    pub fn map_rect(
        &self,
        space: CoordSpace,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        render_scale: f64,
    ) -> (f32, f32, f32, f32) {
        let (lx, ly, lw, lh) = match space {
            CoordSpace::WindowFramePixel => self.map_frame_rect_to_logical(x, y, w, h),
            CoordSpace::WindowNormalized => self.map_normalized_rect_to_logical(x, y, w, h),
            CoordSpace::OverlayLogical => (x, y, w, h),
        };
        let rs = sanitize_scale(render_scale);
        (
            (f64::from(lx) * rs) as f32,
            (f64::from(ly) * rs) as f32,
            (f64::from(lw) * rs) as f32,
            (f64::from(lh) * rs) as f32,
        )
    }

    /// 返回绑定显示器的整数逻辑画布尺寸（用于 `zwlr_layer_shell_v1` 1× 逻辑 `wl_shm` 缓冲）
    pub fn logical_canvas_size(&self) -> (u32, u32) {
        (
            self.mon_w.round().max(1.0) as u32,
            self.mon_h.round().max(1.0) as u32,
        )
    }
}

fn sanitize_scale(scale: f64) -> f64 {
    if scale.is_finite() && scale > 0.0 {
        scale
    } else {
        1.0
    }
}
