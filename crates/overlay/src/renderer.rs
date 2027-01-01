use std::path::Path as FsPath;
use std::sync::{Arc, Mutex};

use ab_glyph::{Font, FontArc, FontVec, PxScale, ScaleFont, point};
use tiny_skia::{
    Color as SkiaColor, FillRule, LineCap, LineJoin, Paint, Path, PathBuilder, Pixmap, Stroke,
    StrokeDash, Transform,
};

use crate::scene::{
    Color, HudAnchor, HudRowStyle, LayerMask, OverlayPrimitive, OverlayScene, SparklineSeries,
    StrokeStyle,
};
use crate::viewport::OverlayViewport;

/// HUD 卡片实测几何布局（用于无头回归断言卡片高度与底部 Sparkline 垂直坐标零跳动）
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HudCardLayoutMetrics {
    pub card_x: f32,
    pub card_y: f32,
    pub card_w: f32,
    pub card_h: f32,
    pub sparkline_plot_y: Option<f32>,
    pub sparkline_plot_h: Option<f32>,
}

/// 像素坐标下的非空脏矩形（左上角 `(x, y)`，宽高 `(width, height)`，均 `> 0`）
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DirtyRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl DirtyRect {
    /// 构造覆盖整张画布的脏矩形（宽高至少为 1）
    pub fn full(width: u32, height: u32) -> Self {
        Self {
            x: 0,
            y: 0,
            width: width.max(1),
            height: height.max(1),
        }
    }

    pub const fn right(self) -> u32 {
        self.x.saturating_add(self.width)
    }

    pub const fn bottom(self) -> u32 {
        self.y.saturating_add(self.height)
    }

    /// 将矩形裁剪到 `(canvas_w, canvas_h)` 范围内；若无交集则返回 `None`
    pub fn clamp(self, canvas_w: u32, canvas_h: u32) -> Option<Self> {
        if canvas_w == 0 || canvas_h == 0 || self.width == 0 || self.height == 0 {
            return None;
        }
        if self.x >= canvas_w || self.y >= canvas_h {
            return None;
        }
        let max_w = canvas_w - self.x;
        let max_h = canvas_h - self.y;
        let width = self.width.min(max_w);
        let height = self.height.min(max_h);
        if width == 0 || height == 0 {
            return None;
        }
        Some(Self {
            x: self.x,
            y: self.y,
            width,
            height,
        })
    }

    /// 由浮点包围盒 `[min_x, max_x] × [min_y, max_y]` 向外扩展 `pad` 像素并裁剪到画布范围
    pub fn from_bounds_clamped(
        min_x: f32,
        min_y: f32,
        max_x: f32,
        max_y: f32,
        pad: f32,
        canvas_w: u32,
        canvas_h: u32,
    ) -> Option<Self> {
        if canvas_w == 0
            || canvas_h == 0
            || !min_x.is_finite()
            || !min_y.is_finite()
            || !max_x.is_finite()
            || !max_y.is_finite()
        {
            return None;
        }
        let pad = if pad.is_finite() { pad.max(0.0) } else { 0.0 };
        let x0 = (min_x.min(max_x) - pad).floor().max(0.0);
        let y0 = (min_y.min(max_y) - pad).floor().max(0.0);
        let x1 = (min_x.max(max_x) + pad).ceil().min(canvas_w as f32);
        let y1 = (min_y.max(max_y) + pad).ceil().min(canvas_h as f32);
        if x1 <= x0 || y1 <= y0 {
            return None;
        }
        let x = x0 as u32;
        let y = y0 as u32;
        let width = (x1 as u32).saturating_sub(x);
        let height = (y1 as u32).saturating_sub(y);
        if width == 0 || height == 0 {
            return None;
        }
        Some(Self {
            x,
            y,
            width,
            height,
        })
    }

    /// 计算两个非空脏矩形的最小包围并集
    pub fn union(self, other: Self) -> Self {
        let x0 = self.x.min(other.x);
        let y0 = self.y.min(other.y);
        let x1 = self.right().max(other.right());
        let y1 = self.bottom().max(other.bottom());
        Self {
            x: x0,
            y: y0,
            width: x1.saturating_sub(x0),
            height: y1.saturating_sub(y0),
        }
    }

    /// 计算两个可选脏矩形的并集
    pub fn union_opt(a: Option<Self>, b: Option<Self>) -> Option<Self> {
        match (a, b) {
            (Some(a), Some(b)) => Some(a.union(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        }
    }
}

/// 软件光栅化输出帧（Premultiplied RGBA8888，天然适配 egui 与 Wayland `wl_shm`）
#[derive(Debug, Clone)]
pub struct RenderedFrame {
    pub width: u32,
    pub height: u32,
    /// Premultiplied RGBA8888 字节缓冲，长度恒为 `width * height * 4`
    pub rgba_premul: Vec<u8>,
    /// 本帧是否全透明（可用于宿主快速判断或统计）
    pub is_fully_transparent: bool,
}

impl RenderedFrame {
    /// 构造全透明空帧（所有像素 `[0, 0, 0, 0]`）
    pub fn transparent(width: u32, height: u32) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        Self {
            width: w,
            height: h,
            rgba_premul: vec![0u8; (w as usize) * (h as usize) * 4],
            is_fully_transparent: true,
        }
    }

    /// 转换为小端 `wl_shm::Format::Argb8888`（内存字节序 Premultiplied BGRA8888）
    pub fn to_bgra_premul(&self) -> Vec<u8> {
        let mut out = vec![0u8; self.rgba_premul.len()];
        self.write_bgra_premul_into(&mut out);
        out
    }

    /// 将当前帧以 Premultiplied BGRA8888 写入目标缓冲（供双缓冲 `wl_shm` 复用，避免额外分配）
    pub fn write_bgra_premul_into(&self, dst: &mut [u8]) {
        let len = self.rgba_premul.len().min(dst.len());
        let (src_chunks, _) = self.rgba_premul[..len].as_chunks::<4>();
        let (dst_chunks, _) = dst[..len].as_chunks_mut::<4>();
        for (s, d) in src_chunks.iter().zip(dst_chunks.iter_mut()) {
            d[0] = s[2]; // B
            d[1] = s[1]; // G
            d[2] = s[0]; // R
            d[3] = s[3]; // A
        }
    }

    /// 仅将指定脏矩形区域从 Premultiplied RGBA8888 转码写入同尺寸 BGRA8888 目标缓冲（如持久化 `MmapMut`）
    pub fn write_bgra_premul_rect_into(&self, dst: &mut [u8], rect: DirtyRect) {
        let Some(r) = rect.clamp(self.width, self.height) else {
            return;
        };
        let row_bytes = (self.width as usize).saturating_mul(4);
        let needed = row_bytes.saturating_mul(self.height as usize);
        if self.rgba_premul.len() < needed || dst.len() < needed {
            self.write_bgra_premul_into(dst);
            return;
        }
        let x_start = (r.x as usize) * 4;
        let x_end = (r.right() as usize) * 4;
        for y in (r.y as usize)..(r.bottom() as usize) {
            let row_off = y * row_bytes;
            let src_slice = &self.rgba_premul[row_off + x_start..row_off + x_end];
            let dst_slice = &mut dst[row_off + x_start..row_off + x_end];
            let (src_chunks, _) = src_slice.as_chunks::<4>();
            let (dst_chunks, _) = dst_slice.as_chunks_mut::<4>();
            for (s, d) in src_chunks.iter().zip(dst_chunks.iter_mut()) {
                d[0] = s[2]; // B
                d[1] = s[1]; // G
                d[2] = s[0]; // R
                d[3] = s[3]; // A
            }
        }
    }

    /// 读取 `(x, y)` 处像素的 Premultiplied `[R, G, B, A]`
    pub fn pixel(&self, x: u32, y: u32) -> Option<[u8; 4]> {
        if x >= self.width || y >= self.height {
            return None;
        }
        let idx = ((y as usize) * (self.width as usize) + (x as usize)) * 4;
        Some([
            self.rgba_premul[idx],
            self.rgba_premul[idx + 1],
            self.rgba_premul[idx + 2],
            self.rgba_premul[idx + 3],
        ])
    }
}

#[derive(Default)]
struct RendererCache {
    pixmap: Option<Pixmap>,
    prev_dirty: Option<DirtyRect>,
    last_dirty: Option<DirtyRect>,
    last_damage: Option<DirtyRect>,
    pixmap_alloc_count: u64,
}

fn clear_pixmap_rect(pixmap: &mut Pixmap, rect: DirtyRect) {
    let w = pixmap.width();
    let h = pixmap.height();
    let Some(r) = rect.clamp(w, h) else {
        return;
    };
    let row_bytes = (w as usize) * 4;
    let x_start = (r.x as usize) * 4;
    let x_end = (r.right() as usize) * 4;
    let data = pixmap.data_mut();
    for y in (r.y as usize)..(r.bottom() as usize) {
        let row_off = y * row_bytes;
        data[row_off + x_start..row_off + x_end].fill(0);
    }
}

fn copy_pixmap_rect_to_rgba(pixmap: &Pixmap, dst: &mut [u8], rect: DirtyRect) {
    let w = pixmap.width();
    let h = pixmap.height();
    let Some(r) = rect.clamp(w, h) else {
        return;
    };
    let row_bytes = (w as usize) * 4;
    let x_start = (r.x as usize) * 4;
    let x_end = (r.right() as usize) * 4;
    let src = pixmap.data();
    for y in (r.y as usize)..(r.bottom() as usize) {
        let row_off = y * row_bytes;
        dst[row_off + x_start..row_off + x_end]
            .copy_from_slice(&src[row_off + x_start..row_off + x_end]);
    }
}

fn is_rect_fully_transparent(pixmap: &Pixmap, rect: DirtyRect) -> bool {
    let w = pixmap.width();
    let h = pixmap.height();
    let Some(r) = rect.clamp(w, h) else {
        return true;
    };
    let row_bytes = (w as usize) * 4;
    let x_start = (r.x as usize) * 4;
    let x_end = (r.right() as usize) * 4;
    let data = pixmap.data();
    for y in (r.y as usize)..(r.bottom() as usize) {
        let row_off = y * row_bytes;
        let (chunks, _) = data[row_off + x_start..row_off + x_end].as_chunks::<4>();
        if chunks.iter().any(|px| px[3] != 0) {
            return false;
        }
    }
    true
}

/// 单个字体面的原始字节与 `.ttc` 集合索引（避免丢弃多面字体索引）
#[derive(Debug, Clone)]
pub struct OverlayFontFace {
    pub bytes: Arc<[u8]>,
    pub face_index: u32,
}

impl OverlayFontFace {
    pub fn new(bytes: Arc<[u8]>, face_index: u32) -> Self {
        Self { bytes, face_index }
    }
}

/// 浮层渲染器使用的双字重字体配置（主字体 Regular/Bold + 可选缺字回退 Regular/Bold）
#[derive(Debug, Clone, Default)]
pub struct OverlayFontSet {
    pub regular: Option<OverlayFontFace>,
    pub bold: Option<OverlayFontFace>,
    pub fallback_regular: Option<OverlayFontFace>,
    pub fallback_bold: Option<OverlayFontFace>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TextWeight {
    Regular,
    Bold,
}

/// 后端无关软件渲染器（基于 `tiny-skia` + `ab_glyph` + 内置 5×7 位图 ASCII 回退）
pub struct OverlayRenderer {
    font: Option<FontArc>,
    font_bold: Option<FontArc>,
    fallback_font: Option<FontArc>,
    fallback_font_bold: Option<FontArc>,
    cache: Mutex<RendererCache>,
}

impl Clone for OverlayRenderer {
    fn clone(&self) -> Self {
        Self {
            font: self.font.clone(),
            font_bold: self.font_bold.clone(),
            fallback_font: self.fallback_font.clone(),
            fallback_font_bold: self.fallback_font_bold.clone(),
            cache: Mutex::new(RendererCache::default()),
        }
    }
}

impl Default for OverlayRenderer {
    fn default() -> Self {
        Self::new_with_system_fonts()
    }
}

impl OverlayRenderer {
    /// 创建渲染器并尝试自动探测本机常见无衬线 / CJK 字体（含常规与粗体面）；未找到时静默回退至内置位图字体
    pub fn new_with_system_fonts() -> Self {
        let (font, font_bold) = discover_system_fonts();
        Self {
            font,
            font_bold,
            fallback_font: None,
            fallback_font_bold: None,
            cache: Mutex::new(RendererCache::default()),
        }
    }

    /// 创建仅使用内置 5×7 位图 ASCII 字体的零外部依赖渲染器（适合确定性离线单测）
    pub fn new_bitmap_only() -> Self {
        Self {
            font: None,
            font_bold: None,
            fallback_font: None,
            fallback_font_bold: None,
            cache: Mutex::new(RendererCache::default()),
        }
    }

    /// 使用调用方提供的 TTF/OTF/TTC 字体字节构造渲染器（默认 `face_index = 0`）
    pub fn with_font_bytes(bytes: Arc<[u8]>) -> Self {
        let font = parse_font_face(&bytes, 0);
        Self {
            font,
            font_bold: None,
            fallback_font: None,
            fallback_font_bold: None,
            cache: Mutex::new(RendererCache::default()),
        }
    }

    /// 使用调用方提供的 Regular / Bold 双字重字体集与回退链构造渲染器（保留 `.ttc` `face_index`）
    pub fn with_font_set(fonts: &OverlayFontSet) -> Self {
        let font = fonts
            .regular
            .as_ref()
            .and_then(|f| parse_font_face(&f.bytes, f.face_index));
        let font_bold = fonts
            .bold
            .as_ref()
            .and_then(|f| parse_font_face(&f.bytes, f.face_index));
        let fallback_font = fonts
            .fallback_regular
            .as_ref()
            .and_then(|f| parse_font_face(&f.bytes, f.face_index));
        let fallback_font_bold = fonts
            .fallback_bold
            .as_ref()
            .and_then(|f| parse_font_face(&f.bytes, f.face_index));
        Self {
            font,
            font_bold,
            fallback_font,
            fallback_font_bold,
            cache: Mutex::new(RendererCache::default()),
        }
    }

    /// 运行时替换常规字体数据（默认 `face_index = 0`）
    pub fn set_font_bytes(&mut self, bytes: &[u8]) -> bool {
        self.set_font_face(bytes, 0)
    }

    /// 运行时替换常规字体数据并保留 `.ttc` `face_index`
    pub fn set_font_face(&mut self, bytes: &[u8], face_index: u32) -> bool {
        match parse_font_face(bytes, face_index) {
            Some(f) => {
                self.font = Some(f);
                true
            }
            None => false,
        }
    }

    /// 运行时替换粗体/中等字重字体数据并保留 `.ttc` `face_index`
    pub fn set_bold_font_face(&mut self, bytes: &[u8], face_index: u32) -> bool {
        match parse_font_face(bytes, face_index) {
            Some(f) => {
                self.font_bold = Some(f);
                true
            }
            None => false,
        }
    }

    /// 运行时一次性替换 Regular / Bold 双字重字体集与回退链（保留 `.ttc` `face_index`）
    pub fn set_font_set(&mut self, fonts: &OverlayFontSet) -> bool {
        let mut applied = false;
        if let Some(ref reg) = fonts.regular
            && let Some(f) = parse_font_face(&reg.bytes, reg.face_index)
        {
            self.font = Some(f);
            applied = true;
        }
        if let Some(ref bold) = fonts.bold {
            if let Some(f) = parse_font_face(&bold.bytes, bold.face_index) {
                self.font_bold = Some(f);
                applied = true;
            }
        } else if applied {
            self.font_bold = None;
        }
        if let Some(ref fb_reg) = fonts.fallback_regular {
            if let Some(f) = parse_font_face(&fb_reg.bytes, fb_reg.face_index) {
                self.fallback_font = Some(f);
                applied = true;
            }
        } else if applied {
            self.fallback_font = None;
        }
        if let Some(ref fb_bold) = fonts.fallback_bold {
            if let Some(f) = parse_font_face(&fb_bold.bytes, fb_bold.face_index) {
                self.fallback_font_bold = Some(f);
                applied = true;
            }
        } else if applied {
            self.fallback_font_bold = None;
        }
        applied
    }

    pub fn has_vector_font(&self) -> bool {
        self.font.is_some() || self.fallback_font.is_some()
    }

    pub fn has_bold_font(&self) -> bool {
        self.font_bold.is_some()
    }

    pub fn has_fallback_font(&self) -> bool {
        self.fallback_font.is_some() || self.fallback_font_bold.is_some()
    }

    /// 最近一次渲染中非空图元的紧致像素包围盒（若上一帧全透明则为 `None`）
    pub fn last_dirty_rect(&self) -> Option<DirtyRect> {
        self.cache.lock().ok().and_then(|c| c.last_dirty)
    }

    /// 最近一次渲染的屏幕损伤区域（`union(prev_dirty, cur_dirty)`，尺寸变更或首帧为全画布）
    pub fn last_damage_rect(&self) -> Option<DirtyRect> {
        self.cache.lock().ok().and_then(|c| c.last_damage)
    }

    /// 内部复用的 `tiny_skia::Pixmap` 累计分配次数（用于测试尺寸不变时零重分配）
    pub fn pixmap_alloc_count(&self) -> u64 {
        self.cache
            .lock()
            .ok()
            .map(|c| c.pixmap_alloc_count)
            .unwrap_or(0)
    }

    /// 释放内部复用的 `Pixmap` 与脏矩形缓存（如暂停/隐藏浮层时释放大画布内存）
    pub fn reset_cache(&self) {
        if let Ok(mut cache) = self.cache.lock() {
            cache.pixmap = None;
            cache.prev_dirty = None;
            cache.last_dirty = None;
            cache.last_damage = None;
        }
    }

    /// 使用视口默认的逻辑画布尺寸渲染场景
    pub fn render(
        &self,
        scene: &OverlayScene,
        mask: LayerMask,
        viewport: &OverlayViewport,
    ) -> RenderedFrame {
        let canvas_size = viewport.logical_canvas_size();
        self.render_to_size(scene, mask, viewport, canvas_size)
    }

    /// 将场景光栅化到指定像素尺寸 `(canvas_w, canvas_h)`（供 Wayland `configure` 与 egui 预览共用）
    pub fn render_to_size(
        &self,
        scene: &OverlayScene,
        mask: LayerMask,
        viewport: &OverlayViewport,
        canvas_size: (u32, u32),
    ) -> RenderedFrame {
        self.render_to_size_with_damage(scene, mask, viewport, canvas_size)
            .0
    }

    /// 复用内部 `Pixmap` 并仅清空脏矩形区域进行渲染，同时返回本次屏幕损伤区域 `union(prev_dirty, cur_dirty)`。
    pub fn render_to_size_with_damage(
        &self,
        scene: &OverlayScene,
        mask: LayerMask,
        viewport: &OverlayViewport,
        canvas_size: (u32, u32),
    ) -> (RenderedFrame, Option<DirtyRect>) {
        let w = canvas_size.0.max(1);
        let h = canvas_size.1.max(1);
        let mut frame = RenderedFrame {
            width: 0,
            height: 0,
            rgba_premul: Vec::new(),
            is_fully_transparent: true,
        };
        let (_cur_dirty, damage) =
            self.render_internal(scene, 1.0, mask, viewport, (w, h), &mut frame);
        (frame, damage)
    }

    /// 零拷贝复用调用方 `RenderedFrame` 缓冲与内部 `Pixmap` 渲染，支持额外全局透明度倍率（无需克隆 `OverlayScene`）。
    ///
    /// 返回 `(cur_dirty, damage)`：
    /// - `cur_dirty`：本帧非透明绘制内容的紧致像素包围盒（全透明时为 `None`）
    /// - `damage`：相对上一帧发生变化的像素区域 `union(prev_dirty, cur_dirty)`（首帧或尺寸变化时为整画布）
    pub fn render_to_size_with_opacity_into(
        &self,
        scene: &OverlayScene,
        opacity_mul: f32,
        mask: LayerMask,
        viewport: &OverlayViewport,
        canvas_size: (u32, u32),
        out: &mut RenderedFrame,
    ) -> (Option<DirtyRect>, Option<DirtyRect>) {
        self.render_internal(scene, opacity_mul, mask, viewport, canvas_size, out)
    }

    fn render_internal(
        &self,
        scene: &OverlayScene,
        opacity_mul: f32,
        mask: LayerMask,
        viewport: &OverlayViewport,
        canvas_size: (u32, u32),
        out: &mut RenderedFrame,
    ) -> (Option<DirtyRect>, Option<DirtyRect>) {
        let w = canvas_size.0.max(1);
        let h = canvas_size.1.max(1);
        let opacity = (scene.opacity * opacity_mul).clamp(0.0, 1.0);
        let byte_len = (w as usize).saturating_mul(h as usize).saturating_mul(4);

        let visible_items: Vec<&OverlayPrimitive> =
            if viewport.visible && opacity > 0.0 && mask.any() {
                scene
                    .items
                    .iter()
                    .filter(|item| mask.is_enabled(item.layer))
                    .map(|item| &item.primitive)
                    .collect()
            } else {
                Vec::new()
            };

        let mut cache = self
            .cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        let size_matches = cache
            .pixmap
            .as_ref()
            .is_some_and(|pm| pm.width() == w && pm.height() == h);
        let prev_dirty = if size_matches { cache.prev_dirty } else { None };

        let out_matches =
            out.width == w && out.height == h && out.rgba_premul.len() == byte_len && size_matches;

        // Fast empty/hidden frame path: clear only `prev_dirty` in cached pixmap & output buffer.
        if visible_items.is_empty() {
            if let Some(prev) = prev_dirty {
                if let Some(ref mut pm) = cache.pixmap {
                    clear_pixmap_rect(pm, prev);
                }
                if out_matches && let Some(ref pm) = cache.pixmap {
                    copy_pixmap_rect_to_rgba(pm, &mut out.rgba_premul, prev);
                }
            }
            if !out_matches {
                out.width = w;
                out.height = h;
                if out.rgba_premul.len() == byte_len {
                    out.rgba_premul.fill(0);
                } else {
                    out.rgba_premul = vec![0u8; byte_len];
                }
            }
            out.is_fully_transparent = true;
            let damage = if size_matches {
                prev_dirty
            } else {
                Some(DirtyRect::full(w, h))
            };
            cache.prev_dirty = None;
            cache.last_dirty = None;
            cache.last_damage = damage;
            return (None, damage);
        }

        let resized = !size_matches;
        if resized {
            let Some(pm) = Pixmap::new(w, h) else {
                out.width = w;
                out.height = h;
                out.rgba_premul = vec![0u8; byte_len];
                out.is_fully_transparent = true;
                cache.pixmap = None;
                cache.prev_dirty = None;
                cache.last_dirty = None;
                cache.last_damage = Some(DirtyRect::full(w, h));
                return (None, Some(DirtyRect::full(w, h)));
            };
            cache.pixmap = Some(pm);
            cache.pixmap_alloc_count = cache.pixmap_alloc_count.saturating_add(1);
        } else if let Some(prev) = prev_dirty
            && let Some(ref mut pm) = cache.pixmap
        {
            clear_pixmap_rect(pm, prev);
        }

        let Some(ref mut pixmap) = cache.pixmap else {
            out.width = w;
            out.height = h;
            out.rgba_premul = vec![0u8; byte_len];
            out.is_fully_transparent = true;
            return (None, Some(DirtyRect::full(w, h)));
        };

        let render_scale = if viewport.mon_w > 0.0 {
            f64::from(w) / viewport.mon_w
        } else {
            1.0
        };
        let ui_scale = (render_scale as f32).clamp(0.45, 2.5);

        let mut cur_dirty: Option<DirtyRect> = None;
        for prim in visible_items {
            let prim_dirty =
                self.draw_primitive(pixmap, prim, viewport, render_scale, ui_scale, opacity);
            cur_dirty = DirtyRect::union_opt(cur_dirty, prim_dirty);
        }

        let is_fully_transparent =
            cur_dirty.is_none_or(|rect| is_rect_fully_transparent(pixmap, rect));
        let effective_cur_dirty = if is_fully_transparent {
            None
        } else {
            cur_dirty
        };
        let region_changed = DirtyRect::union_opt(prev_dirty, cur_dirty);
        let damage = if resized {
            Some(DirtyRect::full(w, h))
        } else {
            region_changed
        };

        if out_matches {
            if let Some(copy_rect) = region_changed {
                copy_pixmap_rect_to_rgba(pixmap, &mut out.rgba_premul, copy_rect);
            }
        } else {
            out.width = w;
            out.height = h;
            if out.rgba_premul.len() == byte_len {
                out.rgba_premul.copy_from_slice(pixmap.data());
            } else {
                out.rgba_premul = pixmap.data().to_vec();
            }
        }
        out.is_fully_transparent = is_fully_transparent;

        cache.prev_dirty = cur_dirty;
        cache.last_dirty = effective_cur_dirty;
        cache.last_damage = damage;
        (effective_cur_dirty, damage)
    }

    /// 精确测量场景中首个 `HudCard` 的卡片外框与底部 Sparkline 绘图区垂直位置（与实际渲染共用完全一致的几何公式）
    pub fn measure_hud_card_layout(
        &self,
        scene: &OverlayScene,
        mask: LayerMask,
        viewport: &OverlayViewport,
        target_size: (u32, u32),
    ) -> Option<HudCardLayoutMetrics> {
        let (w, h) = target_size;
        if w == 0 || h == 0 {
            return None;
        }
        let render_scale = if viewport.mon_w > 0.0 {
            f64::from(w) / viewport.mon_w
        } else {
            1.0
        };
        let ui_scale = (render_scale as f32).clamp(0.45, 2.5);
        let (wx, wy, ww, wh) = viewport.clipped_window_rect_logical()?;
        let rs = render_scale as f32;
        let vx = wx * rs;
        let vy = wy * rs;
        let vw = ww * rs;
        let vh = wh * rs;

        for item in &scene.items {
            if !mask.is_enabled(item.layer) {
                continue;
            }
            if let OverlayPrimitive::HudCard {
                anchor,
                margin,
                title,
                rows,
                width,
                sparkline,
                ..
            } = &item.primitive
            {
                let title_sz = (16.5 * ui_scale).clamp(12.0, 26.0);
                let hero_sz = (21.5 * ui_scale).clamp(15.0, 32.0);
                let keycap_sz = (13.5 * ui_scale).clamp(10.0, 20.0);
                let row_sz = (14.0 * ui_scale).clamp(10.5, 22.0);
                let muted_sz = (12.0 * ui_scale).clamp(9.5, 19.0);
                let legend_sz = (11.5 * ui_scale).clamp(9.0, 18.0);
                let pad_x = 14.0 * ui_scale;
                let pad_y = 14.0 * ui_scale;
                let row_gap = 7.0 * ui_scale;

                let (_, title_h) = self.measure_text_weighted(title, title_sz, TextWeight::Bold);
                let (_, hero_h) = self.measure_text_weighted("Ag", hero_sz, TextWeight::Bold);
                let (_, keycap_h) = self.measure_text_weighted("Ag", keycap_sz, TextWeight::Bold);
                let (_, row_h) = self.measure_text("Ag", row_sz);
                let (_, muted_h) = self.measure_text("Ag", muted_sz);
                let (_, legend_h) = self.measure_text("Ag", legend_sz);

                let card_w = (*width * ui_scale).clamp(200.0, (vw - 24.0).max(200.0));
                let inner_w = (card_w - pad_x * 2.0).max(80.0);
                let line_gap = 2.0 * ui_scale;
                let mut row_heights = Vec::with_capacity(rows.len());
                for row in rows {
                    let rh = match &row.style {
                        HudRowStyle::HeroAction { .. } => {
                            hero_h.max(keycap_h + 8.0 * ui_scale) + 16.0 * ui_scale
                        }
                        HudRowStyle::ProgressBar { .. } => muted_h + 11.0 * ui_scale,
                        HudRowStyle::Banner => {
                            let lines = self.wrap_text_lines(
                                &row.value,
                                muted_sz,
                                (inner_w - 16.0 * ui_scale).max(40.0),
                                2,
                            );
                            let n = lines.len().max(1) as f32;
                            n * muted_h + (n - 1.0) * line_gap + 10.0 * ui_scale
                        }
                        HudRowStyle::Muted => {
                            let key_w = if row.label.is_empty() {
                                0.0
                            } else {
                                self.measure_text(&row.label, muted_sz).0 + 8.0 * ui_scale
                            };
                            let val_max_w = (inner_w - key_w).max(40.0);
                            let lines = self.wrap_text_lines(&row.value, muted_sz, val_max_w, 2);
                            let n = lines.len().max(1) as f32;
                            n * muted_h + (n - 1.0) * line_gap
                        }
                        HudRowStyle::Standard => {
                            let key_text = format!("{}:", row.label);
                            let key_w = self.measure_text(&key_text, row_sz).0 + 8.0 * ui_scale;
                            let val_max_w = (inner_w - key_w).max(40.0);
                            let lines = self.wrap_text_lines(&row.value, row_sz, val_max_w, 2);
                            let n = lines.len().max(1) as f32;
                            n * row_h + (n - 1.0) * line_gap
                        }
                    };
                    row_heights.push(rh);
                }
                let header_h = title_h + 15.0 * ui_scale;
                let body_h: f32 = if row_heights.is_empty() {
                    0.0
                } else {
                    row_heights.iter().sum::<f32>()
                        + (row_heights.len().saturating_sub(1) as f32) * row_gap
                        + 4.0 * ui_scale
                };
                let active_spark = sparkline
                    .as_ref()
                    .filter(|sp| sp.series.iter().any(|s| !s.values.is_empty()));
                let spark_plot_h = active_spark
                    .map(|sp| (sp.height * ui_scale).clamp(32.0, 96.0))
                    .unwrap_or(0.0);
                let spark_section_h = if active_spark.is_some() {
                    12.0 * ui_scale + legend_h + 7.0 * ui_scale + spark_plot_h + 4.0 * ui_scale
                } else {
                    0.0
                };
                let card_h =
                    (pad_y * 2.0 + header_h + body_h + spark_section_h).min((vh - 20.0).max(56.0));
                let mx = margin.0 * ui_scale;
                let my = margin.1 * ui_scale;
                let (cx, cy) = match anchor {
                    HudAnchor::TopLeft => (vx + mx, vy + my),
                    HudAnchor::TopRight => (vx + vw - card_w - mx, vy + my),
                    HudAnchor::BottomLeft => (vx + mx, vy + vh - card_h - my),
                    HudAnchor::BottomRight => (vx + vw - card_w - mx, vy + vh - card_h - my),
                };
                let card_x = cx.clamp(6.0, (w as f32 - card_w - 6.0).max(6.0));
                let card_y = cy.clamp(6.0, (h as f32 - card_h - 6.0).max(6.0));

                let sep_y = card_y + pad_y + title_h + 7.0 * ui_scale;
                let rows_limit_y = card_y + card_h - pad_y * 0.65 - spark_section_h;
                let mut cur_y = sep_y + 8.0 * ui_scale;
                for &rh in &row_heights {
                    if cur_y + rh > rows_limit_y + 1.0 {
                        break;
                    }
                    cur_y += rh + row_gap;
                }
                let (sparkline_plot_y, sparkline_plot_h) = if active_spark.is_some() {
                    let spark_sep_y = cur_y + 3.0 * ui_scale;
                    let leg_y = spark_sep_y + 7.0 * ui_scale;
                    let plot_y = leg_y + legend_h + 6.0 * ui_scale;
                    (Some(plot_y), Some(spark_plot_h))
                } else {
                    (None, None)
                };
                return Some(HudCardLayoutMetrics {
                    card_x,
                    card_y,
                    card_w,
                    card_h,
                    sparkline_plot_y,
                    sparkline_plot_h,
                });
            }
        }
        None
    }

    fn draw_primitive(
        &self,
        pixmap: &mut Pixmap,
        prim: &OverlayPrimitive,
        viewport: &OverlayViewport,
        render_scale: f64,
        ui_scale: f32,
        opacity: f32,
    ) -> Option<DirtyRect> {
        let cw_u = pixmap.width();
        let ch_u = pixmap.height();
        match prim {
            OverlayPrimitive::Rect {
                space,
                x,
                y,
                width,
                height,
                fill,
                stroke,
                radius,
            } => {
                let (rx, ry, rw, rh) =
                    viewport.map_rect(*space, *x, *y, *width, *height, render_scale);
                if !is_finite_rect(rx, ry, rw, rh) || rw <= 0.0 || rh <= 0.0 {
                    return None;
                }
                let r = (*radius * ui_scale).max(0.0);
                if let Some(fill_col) = fill {
                    fill_rounded_rect(pixmap, rx, ry, rw, rh, r, fill_col.scale_alpha(opacity));
                }
                let mut extra_pad = 2.0f32;
                if let Some((stroke_col, stroke_w, style)) = stroke {
                    let sw = (*stroke_w * ui_scale).max(1.0);
                    extra_pad = extra_pad.max(sw * 0.5 + 2.0);
                    stroke_rounded_rect(
                        pixmap,
                        rx,
                        ry,
                        rw,
                        rh,
                        r,
                        stroke_col.scale_alpha(opacity),
                        sw,
                        *style,
                    );
                }
                if fill.is_none() && stroke.is_none() {
                    return None;
                }
                DirtyRect::from_bounds_clamped(rx, ry, rx + rw, ry + rh, extra_pad, cw_u, ch_u)
            }

            OverlayPrimitive::Crosshair {
                space,
                x,
                y,
                radius,
                color,
                stroke_width,
            } => {
                let (cx, cy) = viewport.map_point(*space, *x, *y, render_scale);
                if !cx.is_finite() || !cy.is_finite() {
                    return None;
                }
                let r = (*radius * ui_scale).max(3.0);
                let sw = (*stroke_width * ui_scale).max(1.0);
                let col = color.scale_alpha(opacity);
                draw_line(pixmap, cx - r, cy, cx + r, cy, col, sw, StrokeStyle::Solid);
                draw_line(pixmap, cx, cy - r, cx, cy + r, col, sw, StrokeStyle::Solid);
                // 中心小方框增强锚点可读性
                let dot = (r * 0.25).clamp(2.0, 5.0);
                stroke_rounded_rect(
                    pixmap,
                    cx - dot,
                    cy - dot,
                    dot * 2.0,
                    dot * 2.0,
                    dot,
                    col,
                    sw,
                    StrokeStyle::Solid,
                );
                let reach = r.max(dot);
                DirtyRect::from_bounds_clamped(
                    cx - reach,
                    cy - reach,
                    cx + reach,
                    cy + reach,
                    sw + 2.0,
                    cw_u,
                    ch_u,
                )
            }

            OverlayPrimitive::Line {
                space,
                x0,
                y0,
                x1,
                y1,
                color,
                stroke_width,
                style,
            } => {
                let (ax, ay) = viewport.map_point(*space, *x0, *y0, render_scale);
                let (bx, by) = viewport.map_point(*space, *x1, *y1, render_scale);
                if !ax.is_finite() || !ay.is_finite() || !bx.is_finite() || !by.is_finite() {
                    return None;
                }
                let sw = (*stroke_width * ui_scale).max(1.0);
                draw_line(
                    pixmap,
                    ax,
                    ay,
                    bx,
                    by,
                    color.scale_alpha(opacity),
                    sw,
                    *style,
                );
                DirtyRect::from_bounds_clamped(
                    ax.min(bx),
                    ay.min(by),
                    ax.max(bx),
                    ay.max(by),
                    sw + 2.0,
                    cw_u,
                    ch_u,
                )
            }

            OverlayPrimitive::Polyline {
                space,
                points,
                color,
                stroke_width,
                fill_bottom,
            } => {
                if points.is_empty() {
                    return None;
                }
                let mapped: Vec<(f32, f32)> = points
                    .iter()
                    .filter_map(|&(px, py)| {
                        let (mx, my) = viewport.map_point(*space, px, py, render_scale);
                        (mx.is_finite() && my.is_finite()).then_some((mx, my))
                    })
                    .collect();
                if mapped.is_empty() {
                    return None;
                }
                let mapped_fill = fill_bottom.and_then(|(by, fc)| {
                    let (_, my) = viewport.map_point(*space, 0.0, by, render_scale);
                    my.is_finite().then_some((my, fc.scale_alpha(opacity)))
                });
                let sw = (*stroke_width * ui_scale).max(1.0);
                draw_polyline(pixmap, &mapped, color.scale_alpha(opacity), sw, mapped_fill);
                let mut min_x = f32::INFINITY;
                let mut min_y = f32::INFINITY;
                let mut max_x = f32::NEG_INFINITY;
                let mut max_y = f32::NEG_INFINITY;
                for &(px, py) in &mapped {
                    min_x = min_x.min(px);
                    min_y = min_y.min(py);
                    max_x = max_x.max(px);
                    max_y = max_y.max(py);
                }
                if let Some((by, _)) = mapped_fill {
                    min_y = min_y.min(by);
                    max_y = max_y.max(by);
                }
                DirtyRect::from_bounds_clamped(min_x, min_y, max_x, max_y, sw + 3.0, cw_u, ch_u)
            }

            OverlayPrimitive::Sparkline {
                space,
                x,
                y,
                width,
                height,
                bg_color,
                border_color,
                series,
            } => {
                let (sx, sy, sw, sh) =
                    viewport.map_rect(*space, *x, *y, *width, *height, render_scale);
                if !is_finite_rect(sx, sy, sw, sh) || sw <= 4.0 || sh <= 4.0 {
                    return None;
                }
                draw_sparkline_box(
                    pixmap,
                    sx,
                    sy,
                    sw,
                    sh,
                    bg_color.map(|c| c.scale_alpha(opacity)),
                    border_color.map(|c| c.scale_alpha(opacity)),
                    series,
                    ui_scale,
                    opacity,
                );
                DirtyRect::from_bounds_clamped(sx, sy, sx + sw, sy + sh, 4.0, cw_u, ch_u)
            }

            OverlayPrimitive::Label {
                space,
                x,
                y,
                text,
                text_color,
                bg_color,
                font_size,
                padding,
                radius,
                border_color,
                bold,
            } => {
                if text.is_empty() {
                    return None;
                }
                let (lx, ly) = viewport.map_point(*space, *x, *y, render_scale);
                if !lx.is_finite() || !ly.is_finite() {
                    return None;
                }
                let weight = if *bold {
                    TextWeight::Bold
                } else {
                    TextWeight::Regular
                };
                let px_size = (*font_size * ui_scale).clamp(8.0, 48.0);
                let pad_x = (padding.0 * ui_scale).max(2.0);
                let pad_y = (padding.1 * ui_scale).max(1.0);
                let (tw, th) = self.measure_text_weighted(text, px_size, weight);
                let box_w = tw + pad_x * 2.0;
                let box_h = th + pad_y * 2.0;

                // 贴边时自动向画布内部留安全边距，避免文字被屏幕任意边缘裁切
                let cw = pixmap.width() as f32;
                let ch = pixmap.height() as f32;
                let edge_pad = (6.0 * ui_scale).max(4.0);
                let bx = lx.clamp(edge_pad, (cw - box_w - edge_pad).max(edge_pad));
                let by = ly.clamp(edge_pad, (ch - box_h - edge_pad).max(edge_pad));

                let r = (*radius * ui_scale).max(0.0);
                let stroke_w = (1.3 * ui_scale).max(1.0);
                let resolved_border = border_color.unwrap_or_else(|| text_color.with_alpha(175));
                let text_op = text_opacity(opacity);
                fill_rounded_rect(
                    pixmap,
                    bx,
                    by,
                    box_w,
                    box_h,
                    r,
                    bg_color.scale_alpha(opacity),
                );
                stroke_rounded_rect(
                    pixmap,
                    bx,
                    by,
                    box_w,
                    box_h,
                    r,
                    resolved_border.scale_alpha(opacity),
                    stroke_w,
                    StrokeStyle::Solid,
                );
                let tx = (bx + pad_x).round();
                // Optically center CJK/Latin glyphs inside the pill when font ascent includes
                // extra internal leading (e.g. Microsoft YaHei height_unscaled / upem ≈ 1.32).
                let optical_dy = -((th - px_size).max(0.0) * 0.25);
                let ty = (by + pad_y + optical_dy).round();
                self.draw_text_outlined(
                    pixmap,
                    text,
                    tx,
                    ty,
                    px_size,
                    text_color.scale_alpha(text_op),
                    weight,
                    ui_scale,
                    text_op,
                );
                DirtyRect::from_bounds_clamped(
                    bx,
                    by,
                    bx + box_w,
                    by + box_h,
                    stroke_w + 4.0,
                    cw_u,
                    ch_u,
                )
            }

            OverlayPrimitive::Grid {
                space,
                x,
                y,
                width,
                height,
                rows,
                cols,
                stroke_color,
                stroke_width,
                fill,
                cell_labels,
                cell_highlights,
            } => {
                let rows = (*rows).max(1);
                let cols = (*cols).max(1);
                let (gx, gy, gw, gh) =
                    viewport.map_rect(*space, *x, *y, *width, *height, render_scale);
                if !is_finite_rect(gx, gy, gw, gh) || gw <= 1.0 || gh <= 1.0 {
                    return None;
                }
                let sw = (*stroke_width * ui_scale).max(1.0);
                if let Some(fill_col) = fill {
                    fill_rounded_rect(
                        pixmap,
                        gx,
                        gy,
                        gw,
                        gh,
                        2.0 * ui_scale,
                        fill_col.scale_alpha(opacity),
                    );
                }

                let cell_w = gw / f32::from(cols);
                let cell_h = gh / f32::from(rows);

                // 先画高亮单元格背景
                for &(idx, hl_col) in cell_highlights {
                    let total = rows.saturating_mul(cols);
                    if idx >= total {
                        continue;
                    }
                    let r = idx / cols;
                    let c = idx % cols;
                    let cx = gx + f32::from(c) * cell_w;
                    let cy = gy + f32::from(r) * cell_h;
                    fill_rounded_rect(
                        pixmap,
                        cx + 1.0,
                        cy + 1.0,
                        (cell_w - 2.0).max(1.0),
                        (cell_h - 2.0).max(1.0),
                        1.5 * ui_scale,
                        hl_col.scale_alpha(opacity),
                    );
                }

                // 网格分割线与外框
                let line_col = stroke_color.scale_alpha(opacity);
                for c in 1..cols {
                    let lx = gx + f32::from(c) * cell_w;
                    draw_line(
                        pixmap,
                        lx,
                        gy,
                        lx,
                        gy + gh,
                        line_col,
                        sw,
                        StrokeStyle::Solid,
                    );
                }
                for r in 1..rows {
                    let ly = gy + f32::from(r) * cell_h;
                    draw_line(
                        pixmap,
                        gx,
                        ly,
                        gx + gw,
                        ly,
                        line_col,
                        sw,
                        StrokeStyle::Solid,
                    );
                }
                stroke_rounded_rect(
                    pixmap,
                    gx,
                    gy,
                    gw,
                    gh,
                    2.0 * ui_scale,
                    line_col,
                    sw,
                    StrokeStyle::Solid,
                );

                // 单元格角标（仅当单元格足够容纳时绘制，保持简洁）
                if cell_w >= 14.0 && cell_h >= 12.0 {
                    let font_sz = (cell_h * 0.28).clamp(8.5, 13.0);
                    let label_fg = Color::WHITE.scale_alpha(text_opacity(opacity));
                    let label_bg = Color::rgba(10, 14, 20, 196).scale_alpha(opacity);
                    let total = usize::from(rows) * usize::from(cols);
                    for (idx, text) in cell_labels.iter().take(total).enumerate() {
                        if text.is_empty() {
                            continue;
                        }
                        let r = (idx / usize::from(cols)) as f32;
                        let c = (idx % usize::from(cols)) as f32;
                        let cx = gx + c * cell_w + 2.0;
                        let cy = gy + r * cell_h + 2.0;
                        let (tw, th) = self.measure_text(text, font_sz);
                        let pill_w = (tw + 4.0).min((cell_w - 4.0).max(4.0));
                        let pill_h = (th + 2.0).min((cell_h - 4.0).max(4.0));
                        fill_rounded_rect(pixmap, cx, cy, pill_w, pill_h, 2.0, label_bg);
                        self.draw_text(pixmap, text, cx + 2.0, cy + 1.0, font_sz, label_fg);
                    }
                }
                DirtyRect::from_bounds_clamped(gx, gy, gx + gw, gy + gh, sw + 4.0, cw_u, ch_u)
            }

            OverlayPrimitive::HudCard {
                anchor,
                margin,
                title,
                rows,
                bg_color,
                border_color,
                title_color,
                width,
                sparkline,
            } => {
                let (wx, wy, ww, wh) = viewport.clipped_window_rect_logical()?;
                let rs = render_scale as f32;
                let vx = wx * rs;
                let vy = wy * rs;
                let vw = ww * rs;
                let vh = wh * rs;

                let title_sz = (16.5 * ui_scale).clamp(12.0, 26.0);
                let hero_sz = (21.5 * ui_scale).clamp(15.0, 32.0);
                let keycap_sz = (13.5 * ui_scale).clamp(10.0, 20.0);
                let row_sz = (14.0 * ui_scale).clamp(10.5, 22.0);
                let muted_sz = (12.0 * ui_scale).clamp(9.5, 19.0);
                let legend_sz = (11.5 * ui_scale).clamp(9.0, 18.0);
                let pad_x = 14.0 * ui_scale;
                let pad_y = 14.0 * ui_scale;
                let row_gap = 7.0 * ui_scale;

                let (_, title_h) = self.measure_text_weighted(title, title_sz, TextWeight::Bold);
                let (_, hero_h) = self.measure_text_weighted("Ag", hero_sz, TextWeight::Bold);
                let (_, keycap_h) = self.measure_text_weighted("Ag", keycap_sz, TextWeight::Bold);
                let (_, row_h) = self.measure_text("Ag", row_sz);
                let (_, muted_h) = self.measure_text("Ag", muted_sz);
                let (_, legend_h) = self.measure_text("Ag", legend_sz);

                // 固定最大卡片宽度（绝不因长告警撑爆横向跳动），超宽文本自动折行/省略
                let card_w = (*width * ui_scale).clamp(200.0, (vw - 24.0).max(200.0));
                let inner_w_pre = (card_w - pad_x * 2.0).max(80.0);
                let line_gap = 2.0 * ui_scale;
                let mut row_heights = Vec::with_capacity(rows.len());
                for row in rows {
                    let h = match &row.style {
                        HudRowStyle::HeroAction { .. } => {
                            hero_h.max(keycap_h + 8.0 * ui_scale) + 16.0 * ui_scale
                        }
                        HudRowStyle::ProgressBar { .. } => muted_h + 11.0 * ui_scale,
                        HudRowStyle::Banner => {
                            let lines = self.wrap_text_lines(
                                &row.value,
                                muted_sz,
                                (inner_w_pre - 16.0 * ui_scale).max(40.0),
                                2,
                            );
                            let n = lines.len().max(1) as f32;
                            n * muted_h + (n - 1.0) * line_gap + 10.0 * ui_scale
                        }
                        HudRowStyle::Muted => {
                            let key_w = if row.label.is_empty() {
                                0.0
                            } else {
                                self.measure_text(&row.label, muted_sz).0 + 8.0 * ui_scale
                            };
                            let val_max_w = (inner_w_pre - key_w).max(40.0);
                            let lines = self.wrap_text_lines(&row.value, muted_sz, val_max_w, 2);
                            let n = lines.len().max(1) as f32;
                            n * muted_h + (n - 1.0) * line_gap
                        }
                        HudRowStyle::Standard => {
                            let key_text = format!("{}:", row.label);
                            let key_w = self.measure_text(&key_text, row_sz).0 + 8.0 * ui_scale;
                            let val_max_w = (inner_w_pre - key_w).max(40.0);
                            let lines = self.wrap_text_lines(&row.value, row_sz, val_max_w, 2);
                            let n = lines.len().max(1) as f32;
                            n * row_h + (n - 1.0) * line_gap
                        }
                    };
                    row_heights.push(h);
                }
                let header_h = title_h + 15.0 * ui_scale;
                let body_h: f32 = if row_heights.is_empty() {
                    0.0
                } else {
                    row_heights.iter().sum::<f32>()
                        + (row_heights.len().saturating_sub(1) as f32) * row_gap
                        + 4.0 * ui_scale
                };
                let active_spark = sparkline
                    .as_ref()
                    .filter(|sp| sp.series.iter().any(|s| !s.values.is_empty()));
                let spark_plot_h = active_spark
                    .map(|sp| (sp.height * ui_scale).clamp(32.0, 96.0))
                    .unwrap_or(0.0);
                let spark_section_h = if active_spark.is_some() {
                    12.0 * ui_scale + legend_h + 7.0 * ui_scale + spark_plot_h + 4.0 * ui_scale
                } else {
                    0.0
                };
                let card_h =
                    (pad_y * 2.0 + header_h + body_h + spark_section_h).min((vh - 20.0).max(56.0));

                let mx = margin.0 * ui_scale;
                let my = margin.1 * ui_scale;
                let (cx, cy) = match anchor {
                    HudAnchor::TopLeft => (vx + mx, vy + my),
                    HudAnchor::TopRight => (vx + vw - card_w - mx, vy + my),
                    HudAnchor::BottomLeft => (vx + mx, vy + vh - card_h - my),
                    HudAnchor::BottomRight => (vx + vw - card_w - mx, vy + vh - card_h - my),
                };

                let cw = pixmap.width() as f32;
                let ch = pixmap.height() as f32;
                let x = cx.clamp(6.0, (cw - card_w - 6.0).max(6.0));
                let y = cy.clamp(6.0, (ch - card_h - 6.0).max(6.0));
                let radius = 9.0 * ui_scale;

                // 柔和暗玻璃底板 + 极细 1px 外边框 + 顶部柔和 1px 高光描边
                fill_rounded_rect(
                    pixmap,
                    x,
                    y,
                    card_w,
                    card_h,
                    radius,
                    bg_color.scale_alpha(opacity),
                );
                stroke_rounded_rect(
                    pixmap,
                    x,
                    y,
                    card_w,
                    card_h,
                    radius,
                    border_color.scale_alpha(opacity),
                    (1.1 * ui_scale).max(1.0),
                    StrokeStyle::Solid,
                );
                draw_line(
                    pixmap,
                    x + radius,
                    y + (1.0 * ui_scale).max(1.0),
                    x + card_w - radius,
                    y + (1.0 * ui_scale).max(1.0),
                    Color::rgba(255, 255, 255, 34).scale_alpha(opacity),
                    (1.0 * ui_scale).max(1.0),
                    StrokeStyle::Solid,
                );

                // 标题与极细分隔线（超宽时省略号截断防溢出）
                let text_op = text_opacity(opacity);
                let title_fit = self.truncate_text_to_width_weighted(
                    title,
                    title_sz,
                    inner_w_pre,
                    TextWeight::Bold,
                );
                self.draw_text_weighted(
                    pixmap,
                    &title_fit,
                    x + pad_x,
                    y + pad_y,
                    title_sz,
                    title_color.scale_alpha(text_op),
                    TextWeight::Bold,
                );
                let sep_y = y + pad_y + title_h + 7.0 * ui_scale;
                draw_line(
                    pixmap,
                    x + pad_x,
                    sep_y,
                    x + card_w - pad_x,
                    sep_y,
                    Color::rgba(255, 255, 255, 26).scale_alpha(opacity),
                    (1.0 * ui_scale).max(1.0),
                    StrokeStyle::Solid,
                );

                // 渲染各样式行（为底部 Sparkline 预留专属空间，绝不重叠贴死）
                let rows_limit_y = y + card_h - pad_y * 0.65 - spark_section_h;
                let mut cur_y = sep_y + 8.0 * ui_scale;
                let key_col = Color::rgba(164, 176, 196, 238).scale_alpha(text_op);
                let default_val_col = Color::rgb(240, 244, 252).scale_alpha(text_op);
                let inner_w = card_w - pad_x * 2.0;

                for (row, &rh) in rows.iter().zip(row_heights.iter()) {
                    if cur_y + rh > rows_limit_y + 1.0 {
                        break;
                    }
                    match &row.style {
                        HudRowStyle::HeroAction {
                            action_name,
                            keycap,
                            strategy_tag,
                            kill_zone,
                            accent_override,
                        } => {
                            let accent = accent_override.unwrap_or(if *kill_zone {
                                Color::GREEN
                            } else {
                                Color::rgb(248, 198, 76)
                            });
                            let box_r = 6.0 * ui_scale;
                            fill_rounded_rect(
                                pixmap,
                                x + pad_x,
                                cur_y,
                                inner_w,
                                rh,
                                box_r,
                                Color::rgba(255, 255, 255, 14).scale_alpha(opacity),
                            );
                            stroke_rounded_rect(
                                pixmap,
                                x + pad_x,
                                cur_y,
                                inner_w,
                                rh,
                                box_r,
                                accent.with_alpha(128).scale_alpha(opacity),
                                (1.1 * ui_scale).max(1.0),
                                StrokeStyle::Solid,
                            );
                            // 左侧精致强调色细条
                            fill_rounded_rect(
                                pixmap,
                                x + pad_x + 2.0 * ui_scale,
                                cur_y + 5.0 * ui_scale,
                                (3.0 * ui_scale).max(2.0),
                                (rh - 10.0 * ui_scale).max(4.0),
                                1.5 * ui_scale,
                                accent.scale_alpha(opacity),
                            );

                            let text_x = x + pad_x + 11.0 * ui_scale;
                            let name_y = cur_y + (rh - hero_h) * 0.5;
                            let name_col = Color::rgb(254, 254, 255).scale_alpha(text_op);
                            self.draw_text_weighted(
                                pixmap,
                                action_name,
                                text_x,
                                name_y,
                                hero_sz,
                                name_col,
                                TextWeight::Bold,
                            );

                            // 右侧独立高对比键帽 + 策略标签
                            let mut right_cursor = x + card_w - pad_x - 8.0 * ui_scale;
                            if let Some(kc) = keycap.as_deref().filter(|s| !s.is_empty()) {
                                let (kw, _) =
                                    self.measure_text_weighted(kc, keycap_sz, TextWeight::Bold);
                                let kc_pad_x = 8.0 * ui_scale;
                                let kc_w = kw + kc_pad_x * 2.0;
                                let kc_h = keycap_h + 7.0 * ui_scale;
                                let kc_x = right_cursor - kc_w;
                                let kc_y = cur_y + (rh - kc_h) * 0.5;
                                fill_rounded_rect(
                                    pixmap,
                                    kc_x,
                                    kc_y,
                                    kc_w,
                                    kc_h,
                                    4.0 * ui_scale,
                                    Color::rgba(32, 40, 56, 248).scale_alpha(opacity),
                                );
                                stroke_rounded_rect(
                                    pixmap,
                                    kc_x,
                                    kc_y,
                                    kc_w,
                                    kc_h,
                                    4.0 * ui_scale,
                                    accent.with_alpha(220).scale_alpha(opacity),
                                    (1.2 * ui_scale).max(1.0),
                                    StrokeStyle::Solid,
                                );
                                self.draw_text_weighted(
                                    pixmap,
                                    kc,
                                    kc_x + kc_pad_x,
                                    kc_y + 3.5 * ui_scale,
                                    keycap_sz,
                                    accent.scale_alpha(text_op),
                                    TextWeight::Bold,
                                );
                                right_cursor = kc_x - 6.0 * ui_scale;
                            }

                            if let Some(tag) = strategy_tag.as_deref().filter(|s| !s.is_empty()) {
                                let (tw, _) = self.measure_text(tag, legend_sz);
                                let (aw, _) = self.measure_text_weighted(
                                    action_name,
                                    hero_sz,
                                    TextWeight::Bold,
                                );
                                let tag_pad_x = 6.0 * ui_scale;
                                let tag_w = tw + tag_pad_x * 2.0;
                                let tag_x = right_cursor - tag_w;
                                if tag_x > text_x + aw + 6.0 * ui_scale {
                                    let tag_h = legend_h + 5.0 * ui_scale;
                                    let tag_y = cur_y + (rh - tag_h) * 0.5;
                                    fill_rounded_rect(
                                        pixmap,
                                        tag_x,
                                        tag_y,
                                        tag_w,
                                        tag_h,
                                        3.5 * ui_scale,
                                        accent.with_alpha(34).scale_alpha(opacity),
                                    );
                                    self.draw_text(
                                        pixmap,
                                        tag,
                                        tag_x + tag_pad_x,
                                        tag_y + 2.5 * ui_scale,
                                        legend_sz,
                                        accent.scale_alpha(text_op),
                                    );
                                }
                            }
                        }

                        HudRowStyle::ProgressBar {
                            ratio,
                            bar_color,
                            target_ratio,
                        } => {
                            self.draw_text(pixmap, &row.label, x + pad_x, cur_y, muted_sz, key_col);
                            let (vw_txt, _) = self.measure_text(&row.value, muted_sz);
                            let val_x =
                                (x + card_w - pad_x - vw_txt).max(x + pad_x + 42.0 * ui_scale);
                            self.draw_text(
                                pixmap,
                                &row.value,
                                val_x,
                                cur_y,
                                muted_sz,
                                Color::rgb(230, 236, 246).scale_alpha(text_op),
                            );

                            let bar_y = cur_y + muted_h + 4.0 * ui_scale;
                            let bar_h = (5.0 * ui_scale).max(4.0);
                            let bar_r = bar_h * 0.5;
                            fill_rounded_rect(
                                pixmap,
                                x + pad_x,
                                bar_y,
                                inner_w,
                                bar_h,
                                bar_r,
                                Color::rgba(255, 255, 255, 24).scale_alpha(opacity),
                            );
                            let f = ratio.clamp(0.0, 1.0);
                            if f > 0.002 {
                                let fw = (inner_w * f).max(bar_h).min(inner_w);
                                fill_rounded_rect(
                                    pixmap,
                                    x + pad_x,
                                    bar_y,
                                    fw,
                                    bar_h,
                                    bar_r,
                                    bar_color.scale_alpha(opacity),
                                );
                            }
                            if let Some(tr) = target_ratio.filter(|&r| r > 0.0 && r < 0.999) {
                                let tx = x + pad_x + inner_w * tr.clamp(0.0, 1.0);
                                draw_line(
                                    pixmap,
                                    tx,
                                    bar_y - 1.5 * ui_scale,
                                    tx,
                                    bar_y + bar_h + 1.5 * ui_scale,
                                    Color::AMBER.scale_alpha(opacity),
                                    (1.5 * ui_scale).max(1.2),
                                    StrokeStyle::Solid,
                                );
                            }
                        }

                        HudRowStyle::Banner => {
                            let col = row.value_color.unwrap_or(Color::AMBER);
                            fill_rounded_rect(
                                pixmap,
                                x + pad_x,
                                cur_y,
                                inner_w,
                                rh,
                                5.0 * ui_scale,
                                col.with_alpha(30).scale_alpha(opacity),
                            );
                            stroke_rounded_rect(
                                pixmap,
                                x + pad_x,
                                cur_y,
                                inner_w,
                                rh,
                                5.0 * ui_scale,
                                col.with_alpha(120).scale_alpha(opacity),
                                (1.0 * ui_scale).max(1.0),
                                StrokeStyle::Solid,
                            );
                            let lines = self.wrap_text_lines(
                                &row.value,
                                muted_sz,
                                (inner_w - 16.0 * ui_scale).max(40.0),
                                2,
                            );
                            for (li, line) in lines.iter().enumerate() {
                                self.draw_text(
                                    pixmap,
                                    line,
                                    x + pad_x + 8.0 * ui_scale,
                                    cur_y + 5.0 * ui_scale + (li as f32) * (muted_h + line_gap),
                                    muted_sz,
                                    col.scale_alpha(text_op),
                                );
                            }
                        }

                        HudRowStyle::Muted => {
                            let key_text = row.label.as_str();
                            let val_x = if key_text.is_empty() {
                                x + pad_x
                            } else {
                                self.draw_text(
                                    pixmap,
                                    key_text,
                                    x + pad_x,
                                    cur_y,
                                    muted_sz,
                                    Color::rgba(146, 158, 178, 232).scale_alpha(text_op),
                                );
                                let (kw, _) = self.measure_text(key_text, muted_sz);
                                x + pad_x + kw + 8.0 * ui_scale
                            };
                            let val_col = row
                                .value_color
                                .unwrap_or(Color::rgb(184, 194, 210))
                                .scale_alpha(text_op);
                            let val_max_w = (x + card_w - pad_x - val_x).max(40.0);
                            let lines = self.wrap_text_lines(&row.value, muted_sz, val_max_w, 2);
                            for (li, line) in lines.iter().enumerate() {
                                self.draw_text(
                                    pixmap,
                                    line,
                                    val_x,
                                    cur_y + (li as f32) * (muted_h + line_gap),
                                    muted_sz,
                                    val_col,
                                );
                            }
                        }

                        HudRowStyle::Standard => {
                            let key_text = format!("{}:", row.label);
                            self.draw_text(pixmap, &key_text, x + pad_x, cur_y, row_sz, key_col);
                            let (kw, _) = self.measure_text(&key_text, row_sz);
                            let val_x = x + pad_x + kw + 8.0 * ui_scale;
                            let val_col = row
                                .value_color
                                .map(|c| c.scale_alpha(text_op))
                                .unwrap_or(default_val_col);
                            let val_max_w = (x + card_w - pad_x - val_x).max(40.0);
                            let lines = self.wrap_text_lines(&row.value, row_sz, val_max_w, 2);
                            for (li, line) in lines.iter().enumerate() {
                                self.draw_text(
                                    pixmap,
                                    line,
                                    val_x,
                                    cur_y + (li as f32) * (row_h + line_gap),
                                    row_sz,
                                    val_col,
                                );
                            }
                        }
                    }
                    cur_y += rh + row_gap;
                }

                // 底部迷你走势图（Sparkline：舒适留白，绝不与上方文字或卡片底边贴死）
                if let Some(sp) = active_spark {
                    let spark_sep_y = cur_y + 3.0 * ui_scale;
                    if spark_sep_y + legend_h + spark_plot_h <= y + card_h - pad_y * 0.4 {
                        draw_line(
                            pixmap,
                            x + pad_x,
                            spark_sep_y,
                            x + card_w - pad_x,
                            spark_sep_y,
                            Color::rgba(255, 255, 255, 24).scale_alpha(opacity),
                            (1.0 * ui_scale).max(1.0),
                            StrokeStyle::Solid,
                        );

                        // 图例行（左：颜色小短线 + 序列名；右：步数与胜率摘要）
                        let leg_y = spark_sep_y + 7.0 * ui_scale;
                        let mut leg_x = x + pad_x;
                        let swatch_w = 10.0 * ui_scale;
                        let line_mid_y = leg_y + legend_h * 0.52;
                        for s in &sp.series {
                            if s.label.is_empty() {
                                continue;
                            }
                            draw_line(
                                pixmap,
                                leg_x,
                                line_mid_y,
                                leg_x + swatch_w,
                                line_mid_y,
                                s.color.scale_alpha(opacity),
                                (2.2 * ui_scale).max(1.6),
                                StrokeStyle::Solid,
                            );
                            leg_x += swatch_w + 4.0 * ui_scale;
                            self.draw_text(
                                pixmap,
                                &s.label,
                                leg_x,
                                leg_y,
                                legend_sz,
                                Color::rgba(204, 214, 230, 238).scale_alpha(text_op),
                            );
                            let (lw, _) = self.measure_text(&s.label, legend_sz);
                            leg_x += lw + 10.0 * ui_scale;
                        }

                        if let Some(ref summary) = sp.summary_label {
                            let (sw_txt, _) = self.measure_text(summary, legend_sz);
                            let right_x = (x + card_w - pad_x - sw_txt).max(leg_x + 4.0 * ui_scale);
                            if right_x + sw_txt <= x + card_w - pad_x + 1.0 {
                                self.draw_text(
                                    pixmap,
                                    summary,
                                    right_x,
                                    leg_y,
                                    legend_sz,
                                    Color::AMBER.scale_alpha(text_op),
                                );
                            }
                        }

                        let plot_y = leg_y + legend_h + 6.0 * ui_scale;
                        let plot_w = inner_w.max(40.0);
                        draw_sparkline_box(
                            pixmap,
                            x + pad_x,
                            plot_y,
                            plot_w,
                            spark_plot_h,
                            Some(Color::rgba(6, 9, 15, 218).scale_alpha(opacity)),
                            Some(Color::rgba(255, 255, 255, 28).scale_alpha(opacity)),
                            &sp.series,
                            ui_scale,
                            opacity,
                        );
                    }
                }
                DirtyRect::from_bounds_clamped(x, y, x + card_w, y + card_h, 4.0, cw_u, ch_u)
            }

            OverlayPrimitive::HudStrip {
                space,
                x,
                y,
                width,
                height,
                bg_color,
                border_color,
                accent_color,
                action_name,
                keycap,
                reason_tag,
                metrics_line,
                metrics_color,
                winrate_label,
                winrate_color,
                sparkline,
            } => {
                let (rx, ry, rw, rh) =
                    viewport.map_rect(*space, *x, *y, *width, *height, render_scale);
                if !is_finite_rect(rx, ry, rw, rh) || rw <= 12.0 || rh <= 12.0 {
                    return None;
                }
                let cw = pixmap.width() as f32;
                let ch = pixmap.height() as f32;
                let edge_pad = (4.0 * ui_scale).max(4.0);
                let sw = rw.min((cw - edge_pad * 2.0).max(24.0));
                let sh = rh.min((ch - edge_pad * 2.0).max(16.0));
                let sx = rx.clamp(edge_pad, (cw - sw - edge_pad).max(edge_pad));
                let sy = ry.clamp(edge_pad, (ch - sh - edge_pad).max(edge_pad));
                self.draw_hud_strip(
                    pixmap,
                    (sx, sy, sw, sh),
                    *bg_color,
                    *border_color,
                    *accent_color,
                    action_name,
                    keycap.as_deref(),
                    reason_tag.as_deref(),
                    metrics_line,
                    *metrics_color,
                    winrate_label.as_deref(),
                    *winrate_color,
                    sparkline.as_ref(),
                    opacity,
                )
            }
        }
    }

    /// 在显式外框 `(sx, sy, sw, sh)` 内渲染紧凑横条式 HUD（或单行待机胶囊），零嵌套重边框，并返回紧致像素脏矩形。
    #[allow(clippy::too_many_arguments)]
    fn draw_hud_strip(
        &self,
        pixmap: &mut Pixmap,
        bounds: (f32, f32, f32, f32),
        bg_color: Color,
        border_color: Color,
        accent_color: Color,
        action_name: &str,
        keycap: Option<&str>,
        reason_tag: Option<&str>,
        metrics_line: &str,
        metrics_color: Option<Color>,
        winrate_label: Option<&str>,
        winrate_color: Option<Color>,
        sparkline: Option<&crate::scene::HudSparkline>,
        opacity: f32,
    ) -> Option<DirtyRect> {
        let (sx, sy, sw, sh) = bounds;
        let cw_u = pixmap.width();
        let ch_u = pixmap.height();
        let active_spark = sparkline.filter(|sp| sp.series.iter().any(|sr| !sr.values.is_empty()));
        let is_idle_pill = metrics_line.is_empty() && active_spark.is_none();

        let s = if is_idle_pill {
            (sh / 36.0).clamp(0.75, 2.2)
        } else {
            (sh / 78.0).clamp(0.72, 2.2)
        };
        let stroke_w = (1.15 * s).max(1.0);
        let dirty_pad = (stroke_w * 0.5 + 2.5).max(4.0);
        let radius = if is_idle_pill { 8.0 * s } else { 9.0 * s };

        // 1. 暗玻璃外框 + 1px 克制描边 + 顶部 1px 柔和高光 + 左侧强调色竖条
        fill_rounded_rect(
            pixmap,
            sx,
            sy,
            sw,
            sh,
            radius,
            bg_color.scale_alpha(opacity),
        );
        stroke_rounded_rect(
            pixmap,
            sx,
            sy,
            sw,
            sh,
            radius,
            border_color.scale_alpha(opacity),
            stroke_w,
            StrokeStyle::Solid,
        );
        draw_line(
            pixmap,
            sx + radius,
            sy + (1.0 * s).max(1.0),
            sx + sw - radius,
            sy + (1.0 * s).max(1.0),
            Color::rgba(255, 255, 255, 28).scale_alpha(opacity),
            (1.0 * s).max(1.0),
            StrokeStyle::Solid,
        );
        let bar_inset_y = if is_idle_pill { 8.0 * s } else { 12.0 * s };
        fill_rounded_rect(
            pixmap,
            sx + 4.0 * s,
            sy + bar_inset_y,
            (3.0 * s).max(2.0),
            (sh - bar_inset_y * 2.0).max(6.0),
            1.5 * s,
            accent_color.scale_alpha(opacity),
        );

        let text_op = text_opacity(opacity);

        // 2. 待机单行极简胶囊模式（~36px 高）
        if is_idle_pill {
            let left_x = sx + 13.0 * s;
            let right_limit = sx + sw - 12.0 * s;
            let title_sz = (13.0 * s).clamp(10.0, 22.0);
            let tag_sz = (11.5 * s).clamp(9.0, 19.0);
            let (_, title_h) = self.measure_text_weighted("Ag", title_sz, TextWeight::Bold);
            let (_, tag_h) = self.measure_text("Ag", tag_sz);

            let mut reserved_right = 0.0f32;
            if let Some(tag) = reason_tag.filter(|t| !t.is_empty()) {
                let (tw, _) = self.measure_text(tag, tag_sz);
                let max_tag_w = (sw * 0.48).max(40.0 * s);
                let tag_fit = self.truncate_text_to_width(tag, tag_sz, max_tag_w);
                let (fit_w, _) = self.measure_text(&tag_fit, tag_sz);
                let tx = (right_limit - fit_w).max(left_x + 48.0 * s);
                if tx + fit_w <= right_limit + 1.0 {
                    self.draw_text(
                        pixmap,
                        &tag_fit,
                        tx,
                        sy + (sh - tag_h) * 0.5,
                        tag_sz,
                        Color::rgb(176, 188, 208).scale_alpha(text_op),
                    );
                    reserved_right = (right_limit - tx) + 10.0 * s;
                } else {
                    let _ = tw;
                }
            }

            let title_avail = (right_limit - left_x - reserved_right).max(36.0 * s);
            let title_fit = self.truncate_text_to_width_weighted(
                action_name,
                title_sz,
                title_avail,
                TextWeight::Bold,
            );
            self.draw_text_weighted(
                pixmap,
                &title_fit,
                left_x,
                sy + (sh - title_h) * 0.5,
                title_sz,
                Color::rgb(244, 248, 255).scale_alpha(text_op),
                TextWeight::Bold,
            );
            return DirtyRect::from_bounds_clamped(sx, sy, sx + sw, sy + sh, dirty_pad, cw_u, ch_u);
        }

        // 3. 活跃横向双栏 HUD 条（左 ~52% 推荐动作/键帽/单行核心指标 + 右 ~48% 走势图与胜率）
        let has_right = active_spark.is_some();
        let split_x = sx + sw * 0.52;
        if has_right {
            draw_line(
                pixmap,
                split_x,
                sy + 11.0 * s,
                split_x,
                sy + sh - 11.0 * s,
                Color::rgba(255, 255, 255, 22).scale_alpha(opacity),
                (1.0 * s).max(1.0),
                StrokeStyle::Solid,
            );
        }

        let left_x = sx + 14.0 * s;
        let left_right = if has_right {
            split_x - 10.0 * s
        } else {
            sx + sw - 14.0 * s
        };
        let left_w = (left_right - left_x).max(60.0 * s);

        let action_sz = (18.0 * s).clamp(13.0, 30.0);
        let keycap_sz = (12.0 * s).clamp(9.5, 19.0);
        let tag_sz = (10.5 * s).clamp(8.5, 17.0);
        let metrics_sz = (11.5 * s).clamp(9.0, 18.5);

        let (_, action_h) = self.measure_text_weighted("坚信Ag", action_sz, TextWeight::Bold);
        let (_, kc_h) = self.measure_text_weighted("Ag", keycap_sz, TextWeight::Bold);
        let (_, tag_h) = self.measure_text("Ag", tag_sz);
        let (_, met_h) = self.measure_text("Ag", metrics_sz);

        let kc_pad_x = 6.5 * s;
        let kc_pad_y = 2.5 * s;
        let kc_box_h = kc_h + kc_pad_y * 2.0;
        let top_row_h = action_h.max(kc_box_h);
        let block_gap = 6.5 * s;
        let total_content_h = if metrics_line.is_empty() {
            top_row_h
        } else {
            top_row_h + block_gap + met_h
        };
        let top_row_y = sy + ((sh - total_content_h) * 0.5).max(7.0 * s);

        // 若无右侧走势图但有胜率读数，将其精致右对齐在顶部行最右侧
        let mut top_row_right = left_right;
        if !has_right && let Some(win_txt) = winrate_label.filter(|t| !t.is_empty()) {
            let win_sz = (15.0 * s).clamp(11.0, 25.0);
            let (ww, wh) = self.measure_text_weighted(win_txt, win_sz, TextWeight::Bold);
            let wx = (top_row_right - ww).max(left_x + 80.0 * s);
            let wy = top_row_y + (top_row_h - wh) * 0.5;
            let wcol = winrate_color.unwrap_or(Color::AMBER).scale_alpha(text_op);
            self.draw_text_weighted(pixmap, win_txt, wx, wy, win_sz, wcol, TextWeight::Bold);
            top_row_right = wx - 10.0 * s;
        }

        // 左上：推荐技能名 + 高对比键帽 + 可选短原因标签（自动省略绝不越界）
        let kc_clean = keycap.filter(|k| !k.is_empty());
        let kc_gap = 7.0 * s;
        let kc_w = kc_clean
            .map(|kc| {
                self.measure_text_weighted(kc, keycap_sz, TextWeight::Bold)
                    .0
                    + kc_pad_x * 2.0
            })
            .unwrap_or(0.0);
        let kc_reserved = if kc_clean.is_some() {
            kc_gap + kc_w
        } else {
            0.0
        };
        let action_avail = ((top_row_right - left_x) - kc_reserved).max(40.0 * s);
        let action_fit = self.truncate_text_to_width_weighted(
            action_name,
            action_sz,
            action_avail,
            TextWeight::Bold,
        );
        let (action_w, _) = self.measure_text_weighted(&action_fit, action_sz, TextWeight::Bold);
        let action_y = top_row_y + (top_row_h - action_h) * 0.5;
        let name_col = Color::rgb(254, 254, 255).scale_alpha(text_op);
        self.draw_text_weighted(
            pixmap,
            &action_fit,
            left_x,
            action_y,
            action_sz,
            name_col,
            TextWeight::Bold,
        );

        let mut cursor_x = left_x + action_w;
        if let Some(kc) = kc_clean {
            let kc_x = cursor_x + kc_gap;
            let kc_y = top_row_y + (top_row_h - kc_box_h) * 0.5;
            fill_rounded_rect(
                pixmap,
                kc_x,
                kc_y,
                kc_w,
                kc_box_h,
                4.0 * s,
                Color::rgba(30, 39, 56, 245).scale_alpha(opacity),
            );
            stroke_rounded_rect(
                pixmap,
                kc_x,
                kc_y,
                kc_w,
                kc_box_h,
                4.0 * s,
                accent_color.with_alpha(210).scale_alpha(opacity),
                (1.1 * s).max(1.0),
                StrokeStyle::Solid,
            );
            self.draw_text_weighted(
                pixmap,
                kc,
                kc_x + kc_pad_x,
                kc_y + kc_pad_y,
                keycap_sz,
                accent_color.scale_alpha(text_op),
                TextWeight::Bold,
            );
            cursor_x = kc_x + kc_w;
        }

        if let Some(tag) = reason_tag.filter(|t| !t.is_empty()) {
            let tag_gap = 7.0 * s;
            let rem_w = top_row_right - (cursor_x + tag_gap);
            if rem_w >= 34.0 * s {
                let tag_pad_x = 5.5 * s;
                let tag_pad_y = 2.0 * s;
                let tag_fit = self.truncate_text_to_width(
                    tag,
                    tag_sz,
                    (rem_w - tag_pad_x * 2.0).max(14.0 * s),
                );
                let (tw, _) = self.measure_text(&tag_fit, tag_sz);
                let tag_box_w = tw + tag_pad_x * 2.0;
                let tag_box_h = tag_h + tag_pad_y * 2.0;
                let tag_x = cursor_x + tag_gap;
                let tag_y = top_row_y + (top_row_h - tag_box_h) * 0.5;
                fill_rounded_rect(
                    pixmap,
                    tag_x,
                    tag_y,
                    tag_box_w,
                    tag_box_h,
                    3.5 * s,
                    accent_color.with_alpha(24).scale_alpha(opacity),
                );
                self.draw_text(
                    pixmap,
                    &tag_fit,
                    tag_x + tag_pad_x,
                    tag_y + tag_pad_y,
                    tag_sz,
                    accent_color.with_alpha(238).scale_alpha(text_op),
                );
            }
        }

        let mut drawn_max_y = sy + sh;

        // 左下：紧凑单行核心预估指标（无外框，清晰高可读）
        if !metrics_line.is_empty() {
            let metrics_y = top_row_y + top_row_h + block_gap;
            let metrics_fit = self.truncate_text_to_width(metrics_line, metrics_sz, left_w);
            let met_col = metrics_color
                .unwrap_or(Color::rgb(214, 222, 236))
                .scale_alpha(text_op);
            self.draw_text(pixmap, &metrics_fit, left_x, metrics_y, metrics_sz, met_col);
            drawn_max_y = drawn_max_y.max(metrics_y + met_h);
        }

        // 右半：极简图例 + 右上角当前胜率读数 + 无内边框迷你走势图
        if let Some(sp) = active_spark {
            let right_x = split_x + 11.0 * s;
            let right_right = sx + sw - 12.0 * s;
            let right_w = (right_right - right_x).max(60.0 * s);

            let hdr_y = sy + 8.0 * s;
            let win_sz = (14.0 * s).clamp(10.5, 23.0);
            let leg_sz = (10.0 * s).clamp(8.5, 16.0);
            let (_, win_h) = self.measure_text_weighted("94%", win_sz, TextWeight::Bold);
            let (_, leg_h) = self.measure_text("胜率", leg_sz);

            let mut max_leg_x = right_right;
            if let Some(win_txt) = winrate_label.filter(|t| !t.is_empty()) {
                let (ww, _) = self.measure_text_weighted(win_txt, win_sz, TextWeight::Bold);
                let wx = (right_right - ww).max(right_x + 40.0 * s);
                let wcol = winrate_color.unwrap_or(Color::AMBER).scale_alpha(text_op);
                self.draw_text_weighted(pixmap, win_txt, wx, hdr_y, win_sz, wcol, TextWeight::Bold);
                max_leg_x = wx - 7.0 * s;
            }

            let leg_y = hdr_y + (win_h - leg_h) * 0.5;
            let line_mid_y = leg_y + leg_h * 0.52;
            let swatch_w = 7.0 * s;
            let mut leg_x = right_x;
            for sr in &sp.series {
                if sr.label.is_empty() {
                    continue;
                }
                let (lw, _) = self.measure_text(&sr.label, leg_sz);
                let item_w = swatch_w + 3.0 * s + lw;
                if leg_x + item_w > max_leg_x + 0.5 {
                    break;
                }
                draw_line(
                    pixmap,
                    leg_x,
                    line_mid_y,
                    leg_x + swatch_w,
                    line_mid_y,
                    sr.color.scale_alpha(opacity),
                    (2.0 * s).max(1.4),
                    StrokeStyle::Solid,
                );
                leg_x += swatch_w + 3.0 * s;
                self.draw_text(
                    pixmap,
                    &sr.label,
                    leg_x,
                    leg_y,
                    leg_sz,
                    Color::rgba(190, 202, 220, 232).scale_alpha(text_op),
                );
                leg_x += lw + 8.0 * s;
            }

            let plot_y = hdr_y + win_h + 4.0 * s;
            let plot_h = (sy + sh - 8.0 * s - plot_y).max(20.0 * s);
            draw_sparkline_box(
                pixmap,
                right_x,
                plot_y,
                right_w,
                plot_h,
                Some(Color::rgba(255, 255, 255, 8).scale_alpha(opacity)),
                None,
                &sp.series,
                s,
                opacity,
            );
            drawn_max_y = drawn_max_y.max(plot_y + plot_h);
        }
        DirtyRect::from_bounds_clamped(sx, sy, sx + sw, drawn_max_y, dirty_pad, cw_u, ch_u)
    }

    fn font_for_weight(&self, weight: TextWeight) -> Option<&FontArc> {
        match weight {
            TextWeight::Bold => self
                .font_bold
                .as_ref()
                .or(self.font.as_ref())
                .or(self.fallback_font_bold.as_ref())
                .or(self.fallback_font.as_ref()),
            TextWeight::Regular => self.font.as_ref().or(self.fallback_font.as_ref()),
        }
    }

    /// 为单个字符按优先级解析首个包含该字形的字体面（主字体 -> 同字重回退 -> 常规字体 -> 常规回退），
    /// 避免内嵌子集字体遇到极生僻字时渲染出豆腐块 `□`。
    fn resolve_glyph_font(
        &self,
        ch: char,
        weight: TextWeight,
    ) -> Option<(&FontArc, ab_glyph::GlyphId)> {
        let candidates: [Option<&FontArc>; 4] = match weight {
            TextWeight::Bold if self.font_bold.is_some() => [
                self.font_bold.as_ref(),
                self.fallback_font_bold.as_ref(),
                self.font.as_ref(),
                self.fallback_font.as_ref(),
            ],
            TextWeight::Bold => [
                self.font.as_ref(),
                self.fallback_font.as_ref(),
                self.fallback_font_bold.as_ref(),
                None,
            ],
            TextWeight::Regular => [self.font.as_ref(), self.fallback_font.as_ref(), None, None],
        };
        for cand in candidates.into_iter().flatten() {
            let gid = cand.glyph_id(ch);
            if gid.0 != 0 {
                return Some((cand, gid));
            }
        }
        self.font_for_weight(weight)
            .map(|primary| (primary, primary.glyph_id(ch)))
    }

    fn truncate_text_to_width(&self, text: &str, px_size: f32, max_width: f32) -> String {
        self.truncate_text_to_width_weighted(text, px_size, max_width, TextWeight::Regular)
    }

    fn truncate_text_to_width_weighted(
        &self,
        text: &str,
        px_size: f32,
        max_width: f32,
        weight: TextWeight,
    ) -> String {
        if self.measure_text_weighted(text, px_size, weight).0 <= max_width || max_width <= 12.0 {
            return text.to_string();
        }
        let chars: Vec<char> = text.chars().collect();
        let mut lo = 0usize;
        let mut hi = chars.len();
        while lo < hi {
            let mid = (lo + hi).div_ceil(2);
            let cand: String = chars[..mid].iter().chain(std::iter::once(&'…')).collect();
            if self.measure_text_weighted(&cand, px_size, weight).0 <= max_width {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        chars[..lo].iter().chain(std::iter::once(&'…')).collect()
    }

    fn wrap_text_lines(
        &self,
        text: &str,
        px_size: f32,
        max_width: f32,
        max_lines: usize,
    ) -> Vec<String> {
        let max_lines = max_lines.max(1);
        if text.is_empty() || self.measure_text(text, px_size).0 <= max_width || max_width <= 16.0 {
            return vec![text.to_string()];
        }
        let mut lines = Vec::new();
        let mut rest = text;
        while !rest.is_empty() && lines.len() + 1 < max_lines {
            if self.measure_text(rest, px_size).0 <= max_width {
                lines.push(rest.to_string());
                return lines;
            }
            let chars: Vec<(usize, char)> = rest.char_indices().collect();
            let mut lo = 1usize;
            let mut hi = chars.len();
            while lo < hi {
                let mid = (lo + hi).div_ceil(2);
                let end_byte = if mid < chars.len() {
                    chars[mid].0
                } else {
                    rest.len()
                };
                if self.measure_text(&rest[..end_byte], px_size).0 <= max_width {
                    lo = mid;
                } else {
                    hi = mid - 1;
                }
            }
            let mut split_byte = if lo < chars.len() {
                chars[lo].0
            } else {
                rest.len()
            };
            // 优先在 ` · ` 或空格边界自然换行，避免孤立单字（如「步」）掉到下一行
            let prefix = &rest[..split_byte];
            let remainder = rest[split_byte..].trim_start();
            let orphan_tail = remainder.chars().count() <= 2;
            if let Some(dot_pos) = prefix.rfind(" · ") {
                let after_dot = dot_pos + " · ".len();
                if dot_pos >= split_byte / 2 && (orphan_tail || after_dot < split_byte) {
                    split_byte = dot_pos;
                }
            } else if orphan_tail
                && let Some(sp_pos) = prefix.rfind(' ')
                && sp_pos >= split_byte / 2
            {
                split_byte = sp_pos;
            }
            let head = rest[..split_byte].trim_end();
            let tail = rest[split_byte..]
                .trim_start()
                .trim_start_matches('·')
                .trim_start();
            lines.push(head.to_string());
            rest = tail;
        }
        if !rest.is_empty() {
            lines.push(self.truncate_text_to_width(rest, px_size, max_width));
        }
        lines
    }

    fn measure_text(&self, text: &str, px_size: f32) -> (f32, f32) {
        self.measure_text_weighted(text, px_size, TextWeight::Regular)
    }

    fn measure_text_weighted(&self, text: &str, px_size: f32, weight: TextWeight) -> (f32, f32) {
        if let Some(primary) = self.font_for_weight(weight) {
            let primary_scale = em_px_scale(primary, px_size);
            let primary_scaled = primary.as_scaled(primary_scale);
            let mut width = 0.0f32;
            let mut prev: Option<(*const FontArc, ab_glyph::GlyphId)> = None;
            for ch in text.chars() {
                if let Some((font, gid)) = self.resolve_glyph_font(ch, weight) {
                    let scale = if std::ptr::eq(font, primary) {
                        primary_scale
                    } else {
                        em_px_scale(font, px_size)
                    };
                    let scaled = font.as_scaled(scale);
                    if let Some((prev_font, prev_gid)) = prev
                        && std::ptr::eq(prev_font, font)
                    {
                        width += scaled.kern(prev_gid, gid);
                    }
                    width += scaled.h_advance(gid);
                    prev = Some((font as *const FontArc, gid));
                }
            }
            let height = (primary_scaled.ascent() - primary_scaled.descent()).max(px_size);
            (width.max(1.0), height)
        } else {
            let scale = bitmap_scale(px_size);
            let char_w = 6.0 * scale;
            let char_h = 7.0 * scale;
            let count = text.chars().count().max(1) as f32;
            (count * char_w, char_h)
        }
    }

    fn draw_text(
        &self,
        pixmap: &mut Pixmap,
        text: &str,
        x: f32,
        y: f32,
        px_size: f32,
        color: Color,
    ) {
        self.draw_text_weighted(pixmap, text, x, y, px_size, color, TextWeight::Regular);
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_text_weighted(
        &self,
        pixmap: &mut Pixmap,
        text: &str,
        x: f32,
        y: f32,
        px_size: f32,
        color: Color,
        weight: TextWeight,
    ) {
        if color.a == 0 || text.is_empty() {
            return;
        }
        let use_synthetic_bold = weight == TextWeight::Bold && self.font_bold.is_none();
        self.draw_text_raw(pixmap, text, x, y, px_size, color, weight, true);
        if use_synthetic_bold {
            // 无系统粗体面时的轻度半像素双描兜底
            let ghost_a = (f32::from(color.a) * 0.58).round().clamp(0.0, 255.0) as u8;
            self.draw_text_raw(
                pixmap,
                text,
                x + 0.45,
                y,
                px_size,
                color.with_alpha(ghost_a),
                TextWeight::Regular,
                true,
            );
        }
    }

    /// 带 1px 深色描边 + 轻投影的高可读文字绘制（用于贴在复杂游戏背景上的浮层推荐标签）
    #[allow(clippy::too_many_arguments)]
    fn draw_text_outlined(
        &self,
        pixmap: &mut Pixmap,
        text: &str,
        x: f32,
        y: f32,
        px_size: f32,
        color: Color,
        weight: TextWeight,
        ui_scale: f32,
        text_op: f32,
    ) {
        if color.a == 0 || text.is_empty() {
            return;
        }
        // 整像素偏移的 4 向 1px 深色描边 + 下方轻投影，清晰不糊边
        let d = (1.0 * ui_scale).round().clamp(1.0, 2.0);
        let outline_col = Color::rgba(4, 6, 12, 195).scale_alpha(text_op);
        let shadow_col = Color::rgba(2, 4, 8, 225).scale_alpha(text_op);
        for (ox, oy, col) in [
            (-d, 0.0, outline_col),
            (d, 0.0, outline_col),
            (0.0, -d, outline_col),
            (0.0, d, shadow_col),
        ] {
            self.draw_text_raw(pixmap, text, x + ox, y + oy, px_size, col, weight, false);
        }
        self.draw_text_weighted(pixmap, text, x, y, px_size, color, weight);
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_text_raw(
        &self,
        pixmap: &mut Pixmap,
        text: &str,
        x: f32,
        y: f32,
        px_size: f32,
        color: Color,
        weight: TextWeight,
        allow_gamma_brighten: bool,
    ) {
        if color.a == 0 || text.is_empty() {
            return;
        }
        if let Some(primary) = self.font_for_weight(weight) {
            let primary_scale = em_px_scale(primary, px_size);
            let primary_scaled = primary.as_scaled(primary_scale);
            let baseline = y + primary_scaled.ascent();
            let mut caret_x = x;
            let mut prev: Option<(*const FontArc, ab_glyph::GlyphId)> = None;
            let pw = pixmap.width() as i32;
            let ph = pixmap.height() as i32;
            let buf = pixmap.data_mut();
            let brighten = allow_gamma_brighten && is_light_text_color(color);

            for ch in text.chars() {
                let Some((font, gid)) = self.resolve_glyph_font(ch, weight) else {
                    continue;
                };
                let scale = if std::ptr::eq(font, primary) {
                    primary_scale
                } else {
                    em_px_scale(font, px_size)
                };
                let scaled = font.as_scaled(scale);
                if let Some((prev_font, prev_gid)) = prev
                    && std::ptr::eq(prev_font, font)
                {
                    caret_x += scaled.kern(prev_gid, gid);
                }
                let glyph = gid.with_scale_and_position(scale, point(caret_x, baseline));
                if let Some(outlined) = font.outline_glyph(glyph) {
                    let bounds = outlined.px_bounds();
                    let min_x = bounds.min.x.floor() as i32;
                    let min_y = bounds.min.y.floor() as i32;
                    outlined.draw(|gx, gy, cov| {
                        if cov <= 0.01 {
                            return;
                        }
                        let px = min_x + gx as i32;
                        let py = min_y + gy as i32;
                        if px >= 0 && py >= 0 && px < pw && py < ph {
                            let c = cov.clamp(0.0, 1.0);
                            // 暗底浅色文字覆盖率提亮（对齐 epaint TwoCoverageMinusCoverageSq: 2c - c²），
                            // 抵消 sRGB 空间直接混合在 γ=2.2 显示器上半覆盖细笔画亮度腰斩问题。
                            let eff_cov = if brighten { 2.0 * c - c * c } else { c };
                            let idx = ((py as usize) * (pw as usize) + (px as usize)) * 4;
                            blend_premul_pixel(&mut buf[idx..idx + 4], color, eff_cov);
                        }
                    });
                }
                caret_x += scaled.h_advance(gid);
                prev = Some((font as *const FontArc, gid));
            }
        } else {
            draw_bitmap_text(pixmap, text, x, y, px_size, color);
        }
    }
}

/// 按 `units_per_em` 换算 `ab_glyph::PxScale`（对齐 `epaint` / CSS em 口径），
/// 避免微软雅黑等高行距字体在 `PxScale::from(px_size)` 下缩水约 24%。
#[inline]
fn em_px_scale(font: &FontArc, px_size: f32) -> PxScale {
    if let Some(upem) = font.units_per_em()
        && upem > 0.0
    {
        let height_unscaled = font.height_unscaled();
        if height_unscaled > 0.0 {
            return PxScale::from(px_size * (height_unscaled / upem));
        }
    }
    PxScale::from(px_size)
}

/// 全局不透明度主要控制底板与边框，文字在 `opacity > 0` 时保留高不透明度下限（`>= 0.95`），
/// 防止半透底板下文字本身发透发灰。
#[inline]
fn text_opacity(opacity: f32) -> f32 {
    if opacity <= 0.0 {
        0.0
    } else {
        opacity.sqrt().clamp(0.95, 1.0)
    }
}

/// 判断前景色是否为暗底浅色/彩色文字（排除深色描边与投影），用于决定是否启用暗底覆盖率提亮
#[inline]
fn is_light_text_color(color: Color) -> bool {
    let luma =
        0.2126 * f32::from(color.r) + 0.7152 * f32::from(color.g) + 0.0722 * f32::from(color.b);
    luma >= 64.0
}

fn parse_font_face(bytes: &[u8], face_index: u32) -> Option<FontArc> {
    FontVec::try_from_vec_and_index(bytes.to_vec(), face_index)
        .ok()
        .map(FontArc::new)
}

fn is_finite_rect(x: f32, y: f32, w: f32, h: f32) -> bool {
    x.is_finite() && y.is_finite() && w.is_finite() && h.is_finite()
}

fn to_skia_paint(color: Color) -> Paint<'static> {
    let mut paint = Paint {
        anti_alias: true,
        ..Paint::default()
    };
    paint.set_color(SkiaColor::from_rgba8(color.r, color.g, color.b, color.a));
    paint
}

fn build_rounded_rect_path(x: f32, y: f32, w: f32, h: f32, radius: f32) -> Option<Path> {
    if w <= 0.0 || h <= 0.0 {
        return None;
    }
    let r = radius.clamp(0.0, (w.min(h) * 0.5).max(0.0));
    let mut pb = PathBuilder::new();
    if r <= 0.25 {
        pb.move_to(x, y);
        pb.line_to(x + w, y);
        pb.line_to(x + w, y + h);
        pb.line_to(x, y + h);
        pb.close();
    } else {
        // 标准四分之一圆三次贝塞尔控制点比例
        let k = 0.552_284_8 * r;
        let x0 = x;
        let y0 = y;
        let x1 = x + w;
        let y1 = y + h;

        pb.move_to(x0 + r, y0);
        pb.line_to(x1 - r, y0);
        pb.cubic_to(x1 - r + k, y0, x1, y0 + r - k, x1, y0 + r);
        pb.line_to(x1, y1 - r);
        pb.cubic_to(x1, y1 - r + k, x1 - r + k, y1, x1 - r, y1);
        pb.line_to(x0 + r, y1);
        pb.cubic_to(x0 + r - k, y1, x0, y1 - r + k, x0, y1 - r);
        pb.line_to(x0, y0 + r);
        pb.cubic_to(x0, y0 + r - k, x0 + r - k, y0, x0 + r, y0);
        pb.close();
    }
    pb.finish()
}

fn fill_rounded_rect(
    pixmap: &mut Pixmap,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    radius: f32,
    color: Color,
) {
    if color.a == 0 {
        return;
    }
    let Some(path) = build_rounded_rect_path(x, y, w, h, radius) else {
        return;
    };
    let paint = to_skia_paint(color);
    pixmap.fill_path(
        &path,
        &paint,
        FillRule::Winding,
        Transform::identity(),
        None,
    );
}

#[allow(clippy::too_many_arguments)]
fn stroke_rounded_rect(
    pixmap: &mut Pixmap,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    radius: f32,
    color: Color,
    width: f32,
    style: StrokeStyle,
) {
    if color.a == 0 || width <= 0.0 {
        return;
    }
    let Some(path) = build_rounded_rect_path(x, y, w, h, radius) else {
        return;
    };
    let paint = to_skia_paint(color);
    let mut stroke = Stroke {
        width,
        line_cap: LineCap::Round,
        line_join: LineJoin::Round,
        ..Stroke::default()
    };
    if let StrokeStyle::Dashed { dash, gap } = style {
        stroke.dash = StrokeDash::new(vec![dash.max(1.0), gap.max(1.0)], 0.0);
    }
    pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
}

#[allow(clippy::too_many_arguments)]
fn draw_line(
    pixmap: &mut Pixmap,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    color: Color,
    width: f32,
    style: StrokeStyle,
) {
    if color.a == 0 || width <= 0.0 {
        return;
    }
    let mut pb = PathBuilder::new();
    pb.move_to(x0, y0);
    pb.line_to(x1, y1);
    let Some(path) = pb.finish() else {
        return;
    };
    let paint = to_skia_paint(color);
    let mut stroke = Stroke {
        width,
        line_cap: LineCap::Square,
        ..Stroke::default()
    };
    if let StrokeStyle::Dashed { dash, gap } = style {
        stroke.dash = StrokeDash::new(vec![dash.max(1.0), gap.max(1.0)], 0.0);
    }
    pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
}

fn draw_polyline(
    pixmap: &mut Pixmap,
    points: &[(f32, f32)],
    color: Color,
    width: f32,
    fill_bottom: Option<(f32, Color)>,
) {
    if points.is_empty() || (color.a == 0 && fill_bottom.is_none_or(|(_, c)| c.a == 0)) {
        return;
    }

    if let Some((bottom_y, fill_col)) = fill_bottom
        && fill_col.a > 0
        && points.len() >= 2
    {
        let mut fpb = PathBuilder::new();
        fpb.move_to(points[0].0, bottom_y);
        for &(px, py) in points {
            fpb.line_to(px, py);
        }
        if let Some(&(last_x, _)) = points.last() {
            fpb.line_to(last_x, bottom_y);
        }
        fpb.close();
        if let Some(fill_path) = fpb.finish() {
            let paint = to_skia_paint(fill_col);
            pixmap.fill_path(
                &fill_path,
                &paint,
                FillRule::Winding,
                Transform::identity(),
                None,
            );
        }
    }

    if color.a == 0 || width <= 0.0 {
        return;
    }
    if points.len() == 1 {
        let (px, py) = points[0];
        let r = (width * 1.1).clamp(1.5, 4.0);
        fill_rounded_rect(pixmap, px - r, py - r, r * 2.0, r * 2.0, r, color);
        return;
    }

    let mut pb = PathBuilder::new();
    pb.move_to(points[0].0, points[0].1);
    for &(px, py) in &points[1..] {
        pb.line_to(px, py);
    }
    let Some(path) = pb.finish() else {
        return;
    };
    let paint = to_skia_paint(color);
    let stroke = Stroke {
        width,
        line_cap: LineCap::Round,
        line_join: LineJoin::Round,
        ..Stroke::default()
    };
    pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
}

#[allow(clippy::too_many_arguments)]
fn draw_sparkline_box(
    pixmap: &mut Pixmap,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    bg_color: Option<Color>,
    border_color: Option<Color>,
    series: &[SparklineSeries],
    ui_scale: f32,
    opacity: f32,
) {
    let radius = 5.0 * ui_scale;
    if let Some(bg) = bg_color {
        fill_rounded_rect(pixmap, x, y, w, h, radius, bg);
    }

    let pad_x = 6.0 * ui_scale;
    let pad_y = 6.0 * ui_scale;
    let inner_x = x + pad_x;
    let inner_y = y + pad_y;
    let inner_w = (w - pad_x * 2.0).max(2.0);
    let inner_h = (h - pad_y * 2.0).max(2.0);
    let bottom_y = inner_y + inner_h;

    // 淡色 50% 中线与 25%/75% 辅助微线
    let grid_50 = Color::rgba(148, 164, 188, 62).scale_alpha(opacity);
    let grid_25 = Color::rgba(148, 164, 188, 30).scale_alpha(opacity);
    draw_line(
        pixmap,
        inner_x,
        inner_y + inner_h * 0.5,
        inner_x + inner_w,
        inner_y + inner_h * 0.5,
        grid_50,
        (1.0 * ui_scale).max(0.8),
        StrokeStyle::Dashed {
            dash: 4.0 * ui_scale,
            gap: 3.0 * ui_scale,
        },
    );
    for frac in [0.25f32, 0.75] {
        let gy = inner_y + inner_h * frac;
        draw_line(
            pixmap,
            inner_x,
            gy,
            inner_x + inner_w,
            gy,
            grid_25,
            (0.8 * ui_scale).max(0.7),
            StrokeStyle::Solid,
        );
    }

    let max_len = series.iter().map(|s| s.values.len()).max().unwrap_or(0);
    if max_len == 0 {
        if let Some(border) = border_color {
            stroke_rounded_rect(
                pixmap,
                x,
                y,
                w,
                h,
                radius,
                border,
                (1.0 * ui_scale).max(1.0),
                StrokeStyle::Solid,
            );
        }
        return;
    }

    // 先绘制带柔和面积填充的底曲线（如琥珀金胜率面积），再绘制清晰折线与末点高亮
    for s in series {
        if s.values.is_empty() {
            continue;
        }
        let n = s.values.len();
        let denom = max_len.saturating_sub(1).max(1) as f32;
        let pts: Vec<(f32, f32)> = if n == 1 {
            let v = s.values[0].clamp(0.0, 1.0);
            let py = bottom_y - v * inner_h;
            vec![(inner_x, py), (inner_x + inner_w * 0.12, py)]
        } else {
            s.values
                .iter()
                .enumerate()
                .map(|(i, &raw)| {
                    let t = (i as f32 / denom).clamp(0.0, 1.0);
                    let v = raw.clamp(0.0, 1.0);
                    (inner_x + t * inner_w, bottom_y - v * inner_h)
                })
                .collect()
        };

        let fill_opt = s.fill_color.map(|fc| (bottom_y, fc.scale_alpha(opacity)));
        let stroke_col = s.color.scale_alpha(opacity);
        let sw = (s.stroke_width * ui_scale).max(1.2);
        draw_polyline(pixmap, &pts, stroke_col, sw, fill_opt);

        if let Some(&(lx, ly)) = pts.last() {
            let dot_r = (2.2 * ui_scale).clamp(1.8, 3.8);
            fill_rounded_rect(
                pixmap,
                lx - dot_r,
                ly - dot_r,
                dot_r * 2.0,
                dot_r * 2.0,
                dot_r,
                stroke_col,
            );
        }
    }

    if let Some(border) = border_color {
        stroke_rounded_rect(
            pixmap,
            x,
            y,
            w,
            h,
            radius,
            border,
            (1.0 * ui_scale).max(1.0),
            StrokeStyle::Solid,
        );
    }
}

/// Premultiplied RGBA8888 Source-Over 像素混合（严格维持 `r,g,b <= a` 预乘不变量）
fn blend_premul_pixel(dst: &mut [u8], src: Color, coverage: f32) {
    let sa = (f32::from(src.a) / 255.0) * coverage;
    if sa <= 0.0 {
        return;
    }
    let sr = (f32::from(src.r) / 255.0) * sa;
    let sg = (f32::from(src.g) / 255.0) * sa;
    let sb = (f32::from(src.b) / 255.0) * sa;

    let inv_sa = 1.0 - sa;
    let dr = f32::from(dst[0]) / 255.0;
    let dg = f32::from(dst[1]) / 255.0;
    let db = f32::from(dst[2]) / 255.0;
    let da = f32::from(dst[3]) / 255.0;

    let out_a = (sa + da * inv_sa).clamp(0.0, 1.0);
    let out_a_u8 = (out_a * 255.0).round().clamp(0.0, 255.0) as u8;
    let out_r_u8 = ((sr + dr * inv_sa) * 255.0)
        .round()
        .clamp(0.0, f32::from(out_a_u8)) as u8;
    let out_g_u8 = ((sg + dg * inv_sa) * 255.0)
        .round()
        .clamp(0.0, f32::from(out_a_u8)) as u8;
    let out_b_u8 = ((sb + db * inv_sa) * 255.0)
        .round()
        .clamp(0.0, f32::from(out_a_u8)) as u8;

    dst[0] = out_r_u8;
    dst[1] = out_g_u8;
    dst[2] = out_b_u8;
    dst[3] = out_a_u8;
}

/// 探测本机常见无衬线 / CJK TrueType 字体路径（Regular + Bold 双字重，纯文件只读，无外部进程调用）
fn discover_system_fonts() -> (Option<FontArc>, Option<FontArc>) {
    let mut regular_dynamic: Vec<std::path::PathBuf> = Vec::new();
    let mut bold_dynamic: Vec<std::path::PathBuf> = Vec::new();
    if let Ok(home) = std::env::var("HOME") {
        let h = std::path::PathBuf::from(&home);
        regular_dynamic.push(h.join(".local/share/fonts/HarmonyOS_Sans_SC_Regular.ttf"));
        regular_dynamic
            .push(h.join(".nix-profile/share/fonts/truetype/HarmonyOS_Sans_SC_Regular.ttf"));
        bold_dynamic.push(h.join(".local/share/fonts/HarmonyOS_Sans_SC_Bold.ttf"));
        bold_dynamic.push(h.join(".local/share/fonts/HarmonyOS_Sans_SC_Medium.ttf"));
        bold_dynamic.push(h.join(".nix-profile/share/fonts/truetype/HarmonyOS_Sans_SC_Bold.ttf"));
        bold_dynamic.push(h.join(".nix-profile/share/fonts/truetype/HarmonyOS_Sans_SC_Medium.ttf"));
    }
    if let Ok(user) = std::env::var("USER") {
        let per_user = std::path::PathBuf::from("/etc/profiles/per-user")
            .join(user)
            .join("share/fonts/truetype");
        regular_dynamic.push(per_user.join("HarmonyOS_Sans_SC_Regular.ttf"));
        bold_dynamic.push(per_user.join("HarmonyOS_Sans_SC_Bold.ttf"));
        bold_dynamic.push(per_user.join("HarmonyOS_Sans_SC_Medium.ttf"));
    }
    if let Some(sys_root) = std::env::var_os("SystemRoot")
        .or_else(|| std::env::var_os("WINDIR"))
        .map(std::path::PathBuf::from)
        .or_else(|| cfg!(target_os = "windows").then(|| std::path::PathBuf::from(r"C:\Windows")))
    {
        let fonts_dir = sys_root.join("Fonts");
        regular_dynamic.push(fonts_dir.join("msyh.ttc"));
        regular_dynamic.push(fonts_dir.join("simhei.ttf"));
        regular_dynamic.push(fonts_dir.join("msyhbd.ttc"));
        bold_dynamic.push(fonts_dir.join("msyhbd.ttc"));
        bold_dynamic.push(fonts_dir.join("simhei.ttf"));
    }

    const REGULAR_CANDIDATES: &[&str] = &[
        // NixOS / Linux 常见 CJK 与无衬线单面 TTF 字体路径
        "/run/current-system/sw/share/X11/fonts/HarmonyOS_Sans_SC_Regular.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansCJKsc-Regular.otf",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
        "/usr/share/fonts/liberation/LiberationSans-Regular.ttf",
        // macOS 常见回退路径（优先现代 PingFang，其次 STHeiti / Arial Unicode）
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "/Library/Fonts/Arial Unicode.ttf",
    ];
    const BOLD_CANDIDATES: &[&str] = &[
        "/run/current-system/sw/share/X11/fonts/HarmonyOS_Sans_SC_Bold.ttf",
        "/run/current-system/sw/share/X11/fonts/HarmonyOS_Sans_SC_Medium.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansCJKsc-Bold.otf",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/noto-cjk/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/liberation/LiberationSans-Bold.ttf",
        "/System/Library/Fonts/STHeiti Medium.ttc",
    ];

    let regular = regular_dynamic
        .iter()
        .find_map(|p| try_load_font_path(p))
        .or_else(|| {
            REGULAR_CANDIDATES
                .iter()
                .find_map(|p| try_load_font_path(FsPath::new(p)))
        });
    let bold = bold_dynamic
        .iter()
        .find_map(|p| try_load_font_path(p))
        .or_else(|| {
            BOLD_CANDIDATES
                .iter()
                .find_map(|p| try_load_font_path(FsPath::new(p)))
        });
    (regular, bold)
}

fn try_load_font_path(path: &FsPath) -> Option<FontArc> {
    if !path.is_file() {
        return None;
    }
    let bytes = std::fs::read(path).ok()?;
    parse_font_face(&bytes, 0)
}

// ═══════════════════════════════════════════════════════════
// 内置微型 5×7 位图 ASCII 回退字体（零外部依赖，确保任意环境下单测与显示可用）
// ═══════════════════════════════════════════════════════════

fn bitmap_scale(px_size: f32) -> f32 {
    (px_size / 8.0).clamp(1.0, 5.0).round()
}

fn draw_bitmap_text(pixmap: &mut Pixmap, text: &str, x: f32, y: f32, px_size: f32, color: Color) {
    let scale = bitmap_scale(px_size) as i32;
    let pw = pixmap.width() as i32;
    let ph = pixmap.height() as i32;
    let buf = pixmap.data_mut();
    let base_y = y.round() as i32;
    let mut cur_x = x.round() as i32;

    for ch in text.chars() {
        let rows = bitmap_glyph_5x7(ch);
        for (ry, &bits) in rows.iter().enumerate() {
            for rx in 0..5 {
                if (bits & (1 << (4 - rx))) == 0 {
                    continue;
                }
                for sy in 0..scale {
                    let py = base_y + (ry as i32) * scale + sy;
                    if py < 0 || py >= ph {
                        continue;
                    }
                    for sx in 0..scale {
                        let px = cur_x + rx * scale + sx;
                        if px < 0 || px >= pw {
                            continue;
                        }
                        let idx = ((py as usize) * (pw as usize) + (px as usize)) * 4;
                        blend_premul_pixel(&mut buf[idx..idx + 4], color, 1.0);
                    }
                }
            }
        }
        cur_x += 6 * scale;
    }
}

fn bitmap_glyph_5x7(ch: char) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        ' ' => [0, 0, 0, 0, 0, 0, 0],
        '0' => [
            0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110,
        ],
        '1' => [
            0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110,
        ],
        '2' => [
            0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111,
        ],
        '3' => [
            0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110,
        ],
        '4' => [
            0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010,
        ],
        '5' => [
            0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110,
        ],
        '6' => [
            0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110,
        ],
        '7' => [
            0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000,
        ],
        '8' => [
            0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110,
        ],
        '9' => [
            0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100,
        ],
        'A' => [
            0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001,
        ],
        'B' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110,
        ],
        'C' => [
            0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110,
        ],
        'D' => [
            0b11100, 0b10010, 0b10001, 0b10001, 0b10001, 0b10010, 0b11100,
        ],
        'E' => [
            0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111,
        ],
        'F' => [
            0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000,
        ],
        'G' => [
            0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110,
        ],
        'H' => [
            0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001,
        ],
        'I' => [
            0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110,
        ],
        'J' => [
            0b00111, 0b00010, 0b00010, 0b00010, 0b10010, 0b10010, 0b01100,
        ],
        'K' => [
            0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001,
        ],
        'L' => [
            0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111,
        ],
        'M' => [
            0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001,
        ],
        'N' => [
            0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001,
        ],
        'O' => [
            0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110,
        ],
        'P' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000,
        ],
        'Q' => [
            0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101,
        ],
        'R' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001,
        ],
        'S' => [
            0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110,
        ],
        'T' => [
            0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100,
        ],
        'U' => [
            0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110,
        ],
        'V' => [
            0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100,
        ],
        'W' => [
            0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001,
        ],
        'X' => [
            0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001,
        ],
        'Y' => [
            0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100,
        ],
        'Z' => [
            0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111,
        ],
        '+' => [
            0b00000, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0b00000,
        ],
        '-' => [
            0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000,
        ],
        ':' => [
            0b00000, 0b00100, 0b00100, 0b00000, 0b00100, 0b00100, 0b00000,
        ],
        '.' => [
            0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100,
        ],
        '/' => [
            0b00001, 0b00010, 0b00100, 0b00100, 0b01000, 0b10000, 0b00000,
        ],
        '%' => [
            0b11001, 0b11010, 0b00100, 0b00100, 0b01011, 0b10011, 0b00000,
        ],
        '[' => [
            0b01110, 0b01000, 0b01000, 0b01000, 0b01000, 0b01000, 0b01110,
        ],
        ']' => [
            0b01110, 0b00010, 0b00010, 0b00010, 0b00010, 0b00010, 0b01110,
        ],
        '(' => [
            0b00010, 0b00100, 0b01000, 0b01000, 0b01000, 0b00100, 0b00010,
        ],
        ')' => [
            0b01000, 0b00100, 0b00010, 0b00010, 0b00010, 0b00100, 0b01000,
        ],
        '#' => [
            0b01010, 0b11111, 0b01010, 0b01010, 0b11111, 0b01010, 0b00000,
        ],
        '|' => [
            0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100,
        ],
        '_' => [
            0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b11111,
        ],
        '=' => [
            0b00000, 0b00000, 0b11111, 0b00000, 0b11111, 0b00000, 0b00000,
        ],
        _ => [
            0b11111, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11111,
        ],
    }
}

#[cfg(test)]
mod fallback_font_tests {
    use super::*;

    #[test]
    fn overlay_renderer_tracks_fallback_fonts_on_set_font_set() {
        let mut renderer = OverlayRenderer::new_bitmap_only();
        assert!(!renderer.has_vector_font());
        assert!(!renderer.has_fallback_font());

        let empty = OverlayFontSet::default();
        assert!(!renderer.set_font_set(&empty));

        // When system fonts exist on host, verify attaching a fallback face marks has_fallback_font
        // and renders mixed ASCII + CJK text cleanly.
        let sys = OverlayRenderer::new_with_system_fonts();
        if let Some(sys_font) = sys.font.clone() {
            let mut with_fb = OverlayRenderer::new_bitmap_only();
            with_fb.fallback_font = Some(sys_font);
            assert!(with_fb.has_vector_font());
            assert!(with_fb.has_fallback_font());

            let (w, h) = with_fb.measure_text("掌握 · Alt+2", 16.0);
            assert!(w > 20.0 && h >= 16.0);
        }
    }
}
