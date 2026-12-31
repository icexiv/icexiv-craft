use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use ffprofile::{GlyphBitmap, LazyFontAtlas, PixelRect, SqPackError, SqPackReader};
use image::{RgbaImage, imageops};
use serde::{Deserialize, Serialize};

use crate::calibration::NormalizedRect;
use crate::primitives::{PanelBgMode, TextPolarity, extract_panel_text_foreground};

/// 暗底面板文字提取的默认水平字块合并最大间距倍率（相对行高 `line_h`），
/// 保持状态/Buff/角色面板等既有调用方行为完全不变。
pub const DEFAULT_TEXT_INTER_GAP_RATIO: f32 = 0.95;

/// `Synthesis` 顶部 N47 配方标题的水平字块合并最大间距倍率（相对行高 `line_h`）：
/// 足以桥接全角空格 `\u{3000}` 与 ASCII 空格，同时继续拒绝右侧 `> 4 * line_h` 的「工次」/`#step` 噪声。
pub const RECIPE_TITLE_INTER_GAP_RATIO: f32 = 1.8;

/// N47 配方标题匹配允许的最小前景字高（像素），过小时安全返回 `None`。
pub const RECIPE_TITLE_MIN_CROP_HEIGHT: usize = 6;

/// N47 配方标题封闭词表匹配的最低安全得分门槛（低于此值回退原有参数消歧，防跨语言或遮挡误判）。
pub const RECIPE_TITLE_MIN_SCORE: f32 = 0.45;

/// N47 配方标题封闭词表匹配的最低 Top-1 / Top-2 边际门槛。
pub const RECIPE_TITLE_MIN_MARGIN: f32 = 0.020;

/// N47 配方标题单帧直接确认锁定的高置信得分门槛。
pub const RECIPE_TITLE_HIGH_CONF_SCORE: f32 = 0.60;

/// N47 配方标题单帧直接确认锁定的高置信边际门槛。
pub const RECIPE_TITLE_HIGH_CONF_MARGIN: f32 = 0.12;

/// 进程内有界配方标题模板缓存上限（LRU 淘汰，重复开炉 < 0.5 ms）。
const RECIPE_TITLE_MATCHER_CACHE_CAPACITY: usize = 32;

/// Pass 2 差分列 ZNCC 重排的近邻窗口（相对 Top-1 全局分差在此范围内进入局部字列消歧）。
const HYBRID_DIFF_SPAN_WINDOW: f32 = 0.12;
const HYBRID_DIFF_SPAN_MAX_SHORTLIST: usize = 8;
const HYBRID_GLOBAL_WEIGHT: f32 = 0.40;
const HYBRID_DIFF_SPAN_WEIGHT: f32 = 0.60;

/// 进程共享原生游戏 CJK 字体加载状态（用于日志告警与 UI 明确提示，杜绝未激活时静默失效）。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CjkFontStatus {
    pub available: bool,
    /// 成功加载时的字体来源描述（如 `ChnAXIS_180.fdt`）
    pub source: Option<String>,
    /// 字体未激活时的中文提示信息（可用时为 `None`）
    pub warning: Option<String>,
}

/// 游戏原生中文字体未激活时的标准中文提示文案。
pub const MISSING_CJK_FONT_WARNING_CN: &str = "未激活游戏原生字体（请配置游戏安装目录），制作窗口 Buff 名称、状态文字、配方标题、制作笔记与职业/属性标签识别已停用";

/// 供 `text_match`、`buff_reader` 与 `condition` 校验 CJK 字体覆盖度的代表性汉字集合。
const REQUIRED_CJK_PROBE_CHARS: &[char] = &['结', '实', '改', '革', '崇', '敬', '内', '静'];

/// 默认优先加载的国服原生 `ChnAXIS` 字库路径：
/// 实测 `ChnAXIS_180.fdt`（18pt，单字约 20×20，总计 7 页）与 16px ZNCC 模板高度接近 1:1，
/// 解码全量视觉词表仅需 3 页（对比 `ChnAXIS_360.fdt` 需 11/20 页、耗时 4.6×、内存 3.7×），
/// 并在 100%~200% UI 缩放下保持高自相关与高区分边际；缺失时自动回退 `ChnAXIS_360.fdt`。
pub const PREFERRED_CHN_FDT_PATHS: &[&str] =
    &["common/font/ChnAXIS_180.fdt", "common/font/ChnAXIS_360.fdt"];

/// 面向封闭词表 ZNCC 模板光栅化的位图字体抽象。
///
/// 生产路径为本机 SqPack 原生 [`NativeCjkFont`]（`ChnAXIS_*.fdt` + `font_chn_*.tex` 懒解码）；
/// 单测路径可使用纯内存确定性 `SyntheticBitmapFont`，彻底消除系统字体与 `ab_glyph`/`fontdb` 依赖。
pub trait BitmapTextFont: Send + Sync {
    /// 来源描述（如 `ChnAXIS_180.fdt` 或 `synthetic`），供诊断状态与日志展示。
    fn source_label(&self) -> &str;
    /// 字体行高（像素）。
    fn line_height(&self) -> u32;
    /// 是否包含该字符的有效字形。
    fn has_glyph(&self, ch: char) -> bool;
    /// 提取单个字符的 8-bit 覆盖率位图及排版度量（缺失或空白时返回 `None`）。
    fn glyph_bitmap(&self, ch: char) -> Option<GlyphBitmap>;
    /// 返回 `(left, right)` 字符对的字距微调（像素，无字距表时返回 `0`）。
    fn kerning(&self, _left: char, _right: char) -> i16 {
        0
    }
}

/// 基于本机游戏 SqPack `ChnAXIS_*.fdt` + `font_chn_{n}.tex` 懒解码的原生中文字体。
#[derive(Debug)]
pub struct NativeCjkFont {
    atlas: LazyFontAtlas,
    source_label: String,
}

impl NativeCjkFont {
    /// 按 [`PREFERRED_CHN_FDT_PATHS`] 顺序从 `reader` 打开国服原生 `ChnAXIS` 字库。
    pub fn open(reader: &Arc<SqPackReader>) -> Result<Self, SqPackError> {
        let mut last_err = None;
        for &path in PREFERRED_CHN_FDT_PATHS {
            match Self::open_fdt(reader, path) {
                Ok(font) if has_required_cjk_glyphs(&font) => return Ok(font),
                Ok(_) => {
                    last_err = Some(SqPackError::Fdt {
                        resource: path.to_string(),
                        message: "missing required CJK probe glyphs".to_string(),
                    });
                }
                Err(err) => last_err = Some(err),
            }
        }
        Err(last_err.unwrap_or_else(|| SqPackError::Fdt {
            resource: PREFERRED_CHN_FDT_PATHS[0].to_string(),
            message: "no ChnAXIS font available".to_string(),
        }))
    }

    /// 打开指定 `.fdt` 路径的原生位图字库（不立即解码纹理页，按需懒解码）。
    pub fn open_fdt(reader: &Arc<SqPackReader>, fdt_path: &str) -> Result<Self, SqPackError> {
        let atlas = LazyFontAtlas::open(reader.clone(), fdt_path)?;
        let file_name = fdt_path.rsplit('/').next().unwrap_or(fdt_path).to_string();
        Ok(Self {
            atlas,
            source_label: file_name,
        })
    }

    /// 访问底层懒加载 [`LazyFontAtlas`]。
    pub fn atlas(&self) -> &LazyFontAtlas {
        &self.atlas
    }
}

impl BitmapTextFont for NativeCjkFont {
    fn source_label(&self) -> &str {
        &self.source_label
    }

    fn line_height(&self) -> u32 {
        self.atlas.line_height()
    }

    fn has_glyph(&self, ch: char) -> bool {
        self.atlas.glyph(ch).is_some()
    }

    fn glyph_bitmap(&self, ch: char) -> Option<GlyphBitmap> {
        self.atlas.extract_glyph_bitmap(ch)
    }

    fn kerning(&self, left: char, right: char) -> i16 {
        self.atlas.kerning(left, right)
    }
}

struct ActiveCjkFontState {
    generation: u64,
    font: Option<Arc<dyn BitmapTextFont>>,
}

static ACTIVE_CJK_FONT: RwLock<ActiveCjkFontState> = RwLock::new(ActiveCjkFontState {
    generation: 0,
    font: None,
});

/// 从已打开的统一 [`SqPackReader`] 激活进程共享原生 `ChnAXIS` 中文字体，并递增字体代际号，
/// 使所有下游 [`FontGenCache`] 模板库在下一次查询时自动重建。
pub fn init_native_cjk_font_from_reader(
    reader: &Arc<SqPackReader>,
) -> Result<CjkFontStatus, SqPackError> {
    match NativeCjkFont::open(reader) {
        Ok(font) => {
            let source = font.source_label().to_string();
            let font_arc: Arc<dyn BitmapTextFont> = Arc::new(font);
            if let Ok(mut guard) = ACTIVE_CJK_FONT.write() {
                guard.generation = guard.generation.wrapping_add(1).max(1);
                guard.font = Some(font_arc);
            }
            tracing::info!(
                font_source = %source,
                "activated native FFXIV ChnAXIS bitmap font for vision text matching"
            );
            Ok(CjkFontStatus {
                available: true,
                source: Some(source),
                warning: None,
            })
        }
        Err(err) => {
            tracing::warn!(
                error = %err,
                "{}",
                MISSING_CJK_FONT_WARNING_CN
            );
            Err(err)
        }
    }
}

const THREAD_SCOPED_GEN_BASE: u64 = 1u64 << 60;
static NEXT_THREAD_SCOPED_GEN: AtomicU64 = AtomicU64::new(THREAD_SCOPED_GEN_BASE);

type ScopedFontSlot = Option<(u64, Option<Arc<dyn BitmapTextFont>>)>;

thread_local! {
    static SCOPED_CJK_FONT: RefCell<ScopedFontSlot> = const { RefCell::new(None) };
}

/// 返回当前进程生效的原生 CJK 位图字体（未激活时返回 `None`，严格 fail-closed）。
pub fn active_cjk_font() -> Option<Arc<dyn BitmapTextFont>> {
    if let Some(opt) = SCOPED_CJK_FONT.with(|cell| cell.borrow().as_ref().map(|(_, f)| f.clone())) {
        return opt;
    }
    ACTIVE_CJK_FONT
        .read()
        .ok()
        .and_then(|guard| guard.font.clone())
}

/// 返回当前进程生效的原生 CJK 字体及其单调代际号；未激活时返回 `None`。
pub fn active_cjk_font_with_gen() -> Option<(u64, Arc<dyn BitmapTextFont>)> {
    if let Some(opt) = SCOPED_CJK_FONT.with(|cell| {
        cell.borrow()
            .as_ref()
            .map(|(g, f)| f.as_ref().map(|font| (*g, Arc::clone(font))))
    }) {
        return opt;
    }
    ACTIVE_CJK_FONT.read().ok().and_then(|guard| {
        guard
            .font
            .as_ref()
            .map(|font| (guard.generation, Arc::clone(font)))
    })
}

/// 返回当前 CJK 字体代际号（每次激活、热替换或测试切换均单调递增）。
pub fn cjk_font_generation() -> u64 {
    if let Some(g) = SCOPED_CJK_FONT.with(|cell| cell.borrow().as_ref().map(|(g, _)| *g)) {
        return g;
    }
    ACTIVE_CJK_FONT
        .read()
        .map(|guard| guard.generation)
        .unwrap_or(0)
}

/// 返回进程内原生 CJK 字体的加载状态（含来源或未激活告警文案），供 UI 与诊断面板展示。
pub fn cjk_font_status() -> CjkFontStatus {
    if let Some(font) = active_cjk_font() {
        return CjkFontStatus {
            available: true,
            source: Some(font.source_label().to_string()),
            warning: None,
        };
    }
    CjkFontStatus {
        available: false,
        source: None,
        warning: Some(MISSING_CJK_FONT_WARNING_CN.to_string()),
    }
}

/// 进程内是否已激活可用原生 CJK 字体。
pub fn is_cjk_font_available() -> bool {
    active_cjk_font().is_some()
}

/// 校验给定字体是否包含制作窗口 Buff / 状态识别所需的基础简体中文字形。
pub fn has_required_cjk_glyphs(font: &dyn BitmapTextFont) -> bool {
    REQUIRED_CJK_PROBE_CHARS
        .iter()
        .all(|&ch| font.has_glyph(ch))
}

/// 跟随全局原生 CJK 字体代际号自动失效/重建的并发缓存容器（`RwLock`）。
///
/// - 当原生中文字体未激活时，[`Self::get_or_build`] 严格返回 `None`（fail-closed）；
/// - 当后台线程完成游戏目录激活或用户切换游戏目录时，字体代际号递增，下次读取自动重建模板，
///   彻底避免 `OnceLock` 永久锁死在 `None` 的问题。
pub struct FontGenCache<T> {
    inner: RwLock<Option<(u64, Arc<T>)>>,
}

impl<T> Default for FontGenCache<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> FontGenCache<T> {
    pub const fn new() -> Self {
        Self {
            inner: RwLock::new(None),
        }
    }

    /// 获取与当前全局 CJK 字体代际匹配的缓存值；若字体未激活则严格返回 `None`。
    pub fn get_or_build(
        &self,
        build: impl FnOnce(&dyn BitmapTextFont) -> Option<T>,
    ) -> Option<Arc<T>> {
        let (font_gen, font) = active_cjk_font_with_gen()?;
        if font_gen >= THREAD_SCOPED_GEN_BASE {
            // Thread-local test override: never overwrite or race with global production cache.
            return Some(Arc::new(build(font.as_ref())?));
        }
        if let Ok(guard) = self.inner.read()
            && let Some((cached_gen, ref cached)) = *guard
            && cached_gen == font_gen
        {
            return Some(Arc::clone(cached));
        }
        let built = Arc::new(build(font.as_ref())?);
        if let Ok(mut guard) = self.inner.write() {
            *guard = Some((font_gen, Arc::clone(&built)));
        }
        Some(built)
    }
}

/// 测试辅助：线程隔离地临时替换当前线程 CJK 字体（`Some(font)` 绝不污染并发测试线程），
/// 当传入 `None` 时串行化保存并恢复进程全局 CJK 字体状态。
#[doc(hidden)]
pub fn with_scoped_cjk_font<R>(font: Option<Arc<dyn BitmapTextFont>>, f: impl FnOnce() -> R) -> R {
    if let Some(local_font) = font {
        struct LocalRestoreGuard {
            prev: ScopedFontSlot,
        }
        impl Drop for LocalRestoreGuard {
            fn drop(&mut self) {
                SCOPED_CJK_FONT.with(|cell| {
                    *cell.borrow_mut() = self.prev.take();
                });
            }
        }
        let font_gen = NEXT_THREAD_SCOPED_GEN.fetch_add(1, Ordering::Relaxed);
        let prev =
            SCOPED_CJK_FONT.with(|cell| cell.borrow_mut().replace((font_gen, Some(local_font))));
        let _guard = LocalRestoreGuard { prev };
        return f();
    }

    static TEST_LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    let _serial = TEST_LOCK
        .get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(|e| e.into_inner());

    struct RestoreGuard {
        prev: Option<Arc<dyn BitmapTextFont>>,
        prev_local: ScopedFontSlot,
    }
    impl Drop for RestoreGuard {
        fn drop(&mut self) {
            SCOPED_CJK_FONT.with(|cell| {
                *cell.borrow_mut() = self.prev_local.take();
            });
            if let Ok(mut guard) = ACTIVE_CJK_FONT.write() {
                guard.generation = guard.generation.wrapping_add(1).max(1);
                guard.font = self.prev.take();
            }
        }
    }

    let prev_local = SCOPED_CJK_FONT.with(|cell| cell.borrow_mut().take());
    let prev = if let Ok(mut guard) = ACTIVE_CJK_FONT.write() {
        guard.generation = guard.generation.wrapping_add(1).max(1);
        guard.font.take()
    } else {
        None
    };
    let _restore = RestoreGuard { prev, prev_local };
    f()
}

type TightGlyphBitmap = (Vec<f32>, usize, usize, Vec<(f32, f32)>);

/// 将给定文本用位图字体 `font` 光栅化为紧致裁剪后的灰度覆盖图（值域 `[0.0, 1.0]`），
/// 返回 `(pixels, width, height, char_x_spans_in_tight_crop)`。
fn rasterize_tight_glyph_bitmap(
    font: &dyn BitmapTextFont,
    label: &str,
) -> Option<TightGlyphBitmap> {
    let line_h = font.line_height().max(8) as f32;
    let mut placed: Vec<(i32, i32, GlyphBitmap)> = Vec::new();
    let mut raw_char_bounds: Vec<(f32, f32)> = Vec::with_capacity(label.chars().count());
    let mut pen_x = 4.0f32;
    let mut prev_ch: Option<char> = None;

    for ch in label.chars() {
        if ch.is_whitespace() {
            let start_x = pen_x;
            let advance = if ch == '\u{3000}' {
                line_h * 0.75
            } else {
                line_h * 0.33
            };
            pen_x += advance;
            raw_char_bounds.push((start_x, pen_x));
            prev_ch = Some(ch);
            continue;
        }
        if let Some(prev) = prev_ch {
            pen_x += f32::from(font.kerning(prev, ch));
        }
        let bm = font.glyph_bitmap(ch)?;
        let gx0 = pen_x.round() as i32;
        let gy0 = 4 + i32::from(bm.y_offset);
        let draw_w = bm.width as f32;
        let advance = bm.advance_x.max(1) as f32;
        raw_char_bounds.push((pen_x, pen_x + draw_w.max(advance)));
        pen_x += advance;
        placed.push((gx0, gy0, bm));
        prev_ch = Some(ch);
    }
    if placed.is_empty() {
        return None;
    }

    let mut box_min_x = i32::MAX;
    let mut box_min_y = i32::MAX;
    let mut box_max_x = i32::MIN;
    let mut box_max_y = i32::MIN;
    for (gx0, gy0, bm) in &placed {
        box_min_x = box_min_x.min(*gx0);
        box_min_y = box_min_y.min(*gy0);
        box_max_x = box_max_x.max(*gx0 + bm.width as i32);
        box_max_y = box_max_y.max(*gy0 + bm.height as i32);
    }
    let origin_x = box_min_x.min(0);
    let origin_y = box_min_y.min(0);
    let canvas_w = ((box_max_x - origin_x).max(1) as usize) + 4;
    let canvas_h = ((box_max_y - origin_y).max(1) as usize) + 4;
    let mut buf = vec![0.0f32; canvas_w * canvas_h];

    for (gx0, gy0, bm) in placed {
        let ox = gx0 - origin_x;
        let oy = gy0 - origin_y;
        for gy in 0..bm.height {
            let py = oy + gy as i32;
            if py < 0 || (py as usize) >= canvas_h {
                continue;
            }
            let dst_row = py as usize * canvas_w;
            let src_row = gy * bm.width;
            for gx in 0..bm.width {
                let px = ox + gx as i32;
                if px < 0 || (px as usize) >= canvas_w {
                    continue;
                }
                let cov = f32::from(bm.alpha[src_row + gx]) / 255.0;
                let idx = dst_row + px as usize;
                if cov > buf[idx] {
                    buf[idx] = cov;
                }
            }
        }
    }

    // 紧致裁剪至非零字形包围盒，确保缩放与留白完全无关
    let mut min_x = canvas_w;
    let mut max_x = 0usize;
    let mut min_y = canvas_h;
    let mut max_y = 0usize;
    for y in 0..canvas_h {
        for x in 0..canvas_w {
            if buf[y * canvas_w + x] >= 0.15 {
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                min_y = min_y.min(y);
                max_y = max_y.max(y);
            }
        }
    }
    if min_x > max_x || min_y > max_y {
        return None;
    }

    let cw = max_x - min_x + 1;
    let ch = max_y - min_y + 1;
    let mut tight = vec![0.0f32; cw * ch];
    for y in 0..ch {
        for x in 0..cw {
            tight[y * cw + x] = buf[(min_y + y) * canvas_w + (min_x + x)];
        }
    }

    let shift_x = origin_x as f32 + min_x as f32;
    let char_spans: Vec<(f32, f32)> = raw_char_bounds
        .into_iter()
        .map(|(bx0, bx1)| {
            let rel0 = (bx0 - shift_x).clamp(0.0, cw as f32);
            let rel1 = (bx1 - shift_x).clamp(rel0, cw as f32);
            (rel0, rel1)
        })
        .collect();

    Some((tight, cw, ch, char_spans))
}

/// 将给定文本光栅化为紧致包围盒，双线性重采样至 `(target_w, target_h)`，
/// 并执行零均值单位 L2 范数归一化，可直接传入 [`best_shift_zncc`]。
pub fn rasterize_text_template(
    font: &dyn BitmapTextFont,
    label: &str,
    target_w: usize,
    target_h: usize,
) -> Option<Vec<f32>> {
    if target_w == 0 || target_h == 0 {
        return None;
    }
    let (tight, cw, ch, _) = rasterize_tight_glyph_bitmap(font, label)?;
    let resized = resample_bilinear(&tight, cw, ch, target_w, target_h);
    normalize_zero_mean_unit(&resized)
}

/// 2D 灰度缓冲双线性重采样（`sw × sh` -> `dw × dh`）。
pub fn resample_bilinear(src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; dw.saturating_mul(dh)];
    if sw == 0 || sh == 0 || dw == 0 || dh == 0 || src.len() < sw.saturating_mul(sh) {
        return dst;
    }
    let sx_scale = sw as f32 / dw as f32;
    let sy_scale = sh as f32 / dh as f32;
    for dy in 0..dh {
        let fy = ((dy as f32 + 0.5) * sy_scale - 0.5).clamp(0.0, (sh - 1) as f32);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let wy = fy - y0 as f32;
        for dx in 0..dw {
            let fx = ((dx as f32 + 0.5) * sx_scale - 0.5).clamp(0.0, (sw - 1) as f32);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let wx = fx - x0 as f32;
            let v00 = src[y0 * sw + x0];
            let v10 = src[y0 * sw + x1];
            let v01 = src[y1 * sw + x0];
            let v11 = src[y1 * sw + x1];
            let top = v00 * (1.0 - wx) + v10 * wx;
            let bot = v01 * (1.0 - wx) + v11 * wx;
            dst[dy * dw + dx] = top * (1.0 - wy) + bot * wy;
        }
    }
    dst
}

/// 将一维浮点向量执行零均值单位 L2 范数归一化（方差过小时返回 `None`）。
pub fn normalize_zero_mean_unit(vec: &[f32]) -> Option<Vec<f32>> {
    if vec.is_empty() {
        return None;
    }
    let mean = vec.iter().copied().sum::<f32>() / vec.len() as f32;
    let mut norm_sq = 0.0f32;
    let mut out = Vec::with_capacity(vec.len());
    for &v in vec {
        let d = v - mean;
        norm_sq += d * d;
        out.push(d);
    }
    let norm = norm_sq.sqrt();
    if norm < 1e-5 {
        return None;
    }
    for v in &mut out {
        *v /= norm;
    }
    Some(out)
}

/// 在 `[-1, 0, +1]` 像素微移范围内计算最佳零均值归一化互相关（ZNCC，`[-1.0, 1.0]`），
/// 吸收字体风格差异与紧致裁剪 ±1px 抖动。
pub fn best_shift_zncc(obs: &[f32], tmpl_norm: &[f32], w: usize, h: usize) -> f32 {
    best_shift_zncc_range(obs, tmpl_norm, w, h, 0, w)
}

/// 在 `[-1, 0, +1]` 像素微移范围内、仅对水平列区间 `[x0, x1)` 计算最佳 ZNCC（用于前缀相同的长词尾字消歧）。
pub fn best_shift_zncc_range(
    obs: &[f32],
    tmpl_norm: &[f32],
    w: usize,
    h: usize,
    x0: usize,
    x1: usize,
) -> f32 {
    best_shift_zncc_range_with_max_shift(obs, tmpl_norm, w, h, x0, x1, 1, 1)
}

/// 在 `[-max_sx..=+max_sx]` × `[-max_sy..=+max_sy]` 微移范围内、仅对水平列区间 `[x0, x1)` 计算最佳 ZNCC
/// （Pass 2 差分字符列重排使用 `max_sx = 2, max_sy = 1`，吸收长标题跨字体累积的 ±2px 水平相位漂移）。
#[allow(clippy::too_many_arguments)]
pub fn best_shift_zncc_range_with_max_shift(
    obs: &[f32],
    tmpl_norm: &[f32],
    w: usize,
    h: usize,
    x0: usize,
    x1: usize,
    max_sx: i32,
    max_sy: i32,
) -> f32 {
    let needed = w.saturating_mul(h);
    if w == 0 || h == 0 || obs.len() < needed || tmpl_norm.len() < needed {
        return -1.0;
    }
    let x0 = x0.min(w);
    let x1 = x1.min(w);
    if x0 >= x1 {
        return -1.0;
    }
    let max_sx = max_sx.clamp(0, 4);
    let max_sy = max_sy.clamp(0, 2);

    let mut best = -1.0f32;
    for sy in -max_sy..=max_sy {
        for sx in -max_sx..=max_sx {
            let mut sum_o = 0.0f32;
            let mut sum_t = 0.0f32;
            let mut count = 0usize;
            for y in 0..h {
                let oy = y as i32 + sy;
                if oy < 0 || oy >= h as i32 {
                    continue;
                }
                for x in x0..x1 {
                    let ox = x as i32 + sx;
                    if ox < 0 || ox >= w as i32 {
                        continue;
                    }
                    sum_o += obs[oy as usize * w + ox as usize];
                    sum_t += tmpl_norm[y * w + x];
                    count += 1;
                }
            }
            if count == 0 {
                continue;
            }
            let mean_o = sum_o / count as f32;
            let mean_t = sum_t / count as f32;
            let mut dot = 0.0f32;
            let mut obs_sq = 0.0f32;
            let mut tmpl_sq = 0.0f32;
            for y in 0..h {
                let oy = y as i32 + sy;
                if oy < 0 || oy >= h as i32 {
                    continue;
                }
                for x in x0..x1 {
                    let ox = x as i32 + sx;
                    if ox < 0 || ox >= w as i32 {
                        continue;
                    }
                    let ov = obs[oy as usize * w + ox as usize] - mean_o;
                    let tv = tmpl_norm[y * w + x] - mean_t;
                    dot += ov * tv;
                    obs_sq += ov * ov;
                    tmpl_sq += tv * tv;
                }
            }
            let denom = (obs_sq * tmpl_sq).sqrt();
            if denom > 1e-5 {
                let corr = dot / denom;
                if corr > best {
                    best = corr;
                }
            }
        }
    }
    best
}

/// 从面板 ROI 提取出的紧致前景文字灰度裁剪图（值域 `[0.0, 1.0]`）。
#[derive(Debug, Clone, PartialEq)]
pub struct TextForegroundCrop {
    pub pixels: Vec<f32>,
    pub width: usize,
    pub height: usize,
}

impl TextForegroundCrop {
    /// 紧致文字包围盒宽高比（`width / height`）。
    pub fn aspect_ratio(&self) -> f32 {
        self.width as f32 / self.height.max(1) as f32
    }
}

/// 从全 8 主题面板 ROI 提取单行前景文字的紧致归一化灰度图（默认 `AutoBlind` 兼容旧调用方），
/// 可直接送入 [`ClosedVocabMatcher::match_crop`] 或 [`resample_bilinear`] + [`best_shift_zncc`]。
#[deprecated(note = "use extract_panel_text_crop(roi, polarity)")]
pub fn extract_dark_panel_text_crop(roi: &RgbaImage) -> Option<TextForegroundCrop> {
    extract_panel_text_crop_with_gap(roi, DEFAULT_TEXT_INTER_GAP_RATIO, TextPolarity::AutoBlind)
}

/// 从全 8 主题面板 ROI 提取单行前景文字的紧致归一化灰度图，允许显式传入 L1 1-bit 极性位 [`TextPolarity`]。
pub fn extract_panel_text_crop(
    roi: &RgbaImage,
    polarity: TextPolarity,
) -> Option<TextForegroundCrop> {
    extract_panel_text_crop_with_gap(roi, DEFAULT_TEXT_INTER_GAP_RATIO, polarity)
}

/// 同 [`extract_panel_text_crop_with_gap`]（默认 `AutoBlind` 兼容旧调用方）。
#[deprecated(note = "use extract_panel_text_crop_with_gap(roi, max_inter_gap_ratio, polarity)")]
pub fn extract_dark_panel_text_crop_with_gap(
    roi: &RgbaImage,
    max_inter_gap_ratio: f32,
) -> Option<TextForegroundCrop> {
    extract_panel_text_crop_with_gap(roi, max_inter_gap_ratio, TextPolarity::AutoBlind)
}

/// 基于 L1 2D 局部中值去底（`P6` / `P1b`）的全 8 主题面板文字提取。
pub fn extract_panel_text_crop_with_gap(
    roi: &RgbaImage,
    max_inter_gap_ratio: f32,
    polarity: TextPolarity,
) -> Option<TextForegroundCrop> {
    let (w, h) = roi.dimensions();
    if w < 8 || h < 6 {
        return None;
    }
    let fg = extract_panel_text_foreground(roi, PanelBgMode::LocalMedian2D, polarity)?;
    let w_usize = fg.width;
    let h_usize = fg.height;
    let sig = fg.data;
    let peak_sig = fg.peak;
    if peak_sig < 38.0 {
        return None;
    }

    // 3. 主水平文字带
    let thr = (peak_sig * 0.34).max(32.0);
    let mut row_counts = vec![0usize; h_usize];
    for y in 0..h_usize {
        let mut cnt = 0usize;
        for x in 0..w_usize {
            if sig[y * w_usize + x] >= thr {
                cnt += 1;
            }
        }
        row_counts[y] = cnt;
    }
    let (band_y0, band_y1) = find_dominant_row_band(&row_counts)?;
    let line_h = (band_y1 - band_y0 + 1) as f32;
    if line_h < 5.0 {
        return None;
    }

    // 4. 列投影聚类，选择像素质量最大的连续水平文字团块（同时忽略左右边缘边框碎片）
    let mut col_counts = vec![0usize; w_usize];
    for x in 0..w_usize {
        let mut cnt = 0usize;
        for y in band_y0..=band_y1 {
            if sig[y * w_usize + x] >= thr {
                cnt += 1;
            }
        }
        col_counts[x] = cnt;
    }
    let (min_x, max_x) =
        find_dominant_horizontal_cluster(&col_counts, line_h, max_inter_gap_ratio)?;

    // 5. 紧致裁剪主文字团块的垂直边界
    let mut min_y = band_y1;
    let mut max_y = band_y0;
    for y in band_y0..=band_y1 {
        for x in min_x..=max_x {
            if sig[y * w_usize + x] >= thr {
                min_y = min_y.min(y);
                max_y = max_y.max(y);
            }
        }
    }
    if min_y > max_y || min_x > max_x {
        return None;
    }

    let bw = max_x - min_x + 1;
    let bh = max_y - min_y + 1;
    if bw < 6 || bh < 5 {
        return None;
    }

    let mut pixels = vec![0.0f32; bw * bh];
    for dy in 0..bh {
        for dx in 0..bw {
            let v = sig[(min_y + dy) * w_usize + (min_x + dx)] / peak_sig;
            pixels[dy * bw + dx] = if v >= 0.18 { v.clamp(0.0, 1.0) } else { 0.0 };
        }
    }

    Some(TextForegroundCrop {
        pixels,
        width: bw,
        height: bh,
    })
}

fn find_dominant_row_band(row_counts: &[usize]) -> Option<(usize, usize)> {
    let mut best: Option<(usize, usize, usize)> = None;
    let mut y = 0usize;
    while y < row_counts.len() {
        if row_counts[y] >= 2 {
            let start = y;
            let mut sum = 0usize;
            while y < row_counts.len() && row_counts[y] >= 2 {
                sum += row_counts[y];
                y += 1;
            }
            let end = y - 1;
            if end - start + 1 >= 5 && best.is_none_or(|(bs, _, _)| sum > bs) {
                best = Some((sum, start, end));
            }
        } else {
            y += 1;
        }
    }
    best.map(|(_, s, e)| (s, e))
}

fn find_dominant_horizontal_cluster(
    col_counts: &[usize],
    line_h: f32,
    max_inter_gap_ratio: f32,
) -> Option<(usize, usize)> {
    let mut runs: Vec<(usize, usize, usize)> = Vec::new();
    let mut x = 0usize;
    while x < col_counts.len() {
        if col_counts[x] > 0 {
            let start = x;
            let mut sum = 0usize;
            while x < col_counts.len() && col_counts[x] > 0 {
                sum += col_counts[x];
                x += 1;
            }
            let end = x - 1;
            if end - start + 1 >= 2 || sum >= 3 {
                runs.push((start, end, sum));
            }
        } else {
            x += 1;
        }
    }
    if runs.is_empty() {
        return None;
    }

    let max_inter_gap = (line_h * max_inter_gap_ratio.max(0.5)).ceil() as usize;
    let mut best_cluster: Option<(usize, usize, usize)> = None; // (mass, start, end)
    let mut cur_start = runs[0].0;
    let mut cur_end = runs[0].1;
    let mut cur_mass = runs[0].2;

    for &(rs, re, rm) in runs.iter().skip(1) {
        if rs.saturating_sub(cur_end) <= max_inter_gap {
            cur_end = re;
            cur_mass += rm;
        } else {
            if best_cluster.is_none_or(|(bm, _, _)| cur_mass > bm) {
                best_cluster = Some((cur_mass, cur_start, cur_end));
            }
            cur_start = rs;
            cur_end = re;
            cur_mass = rm;
        }
    }
    if best_cluster.is_none_or(|(bm, _, _)| cur_mass > bm) {
        best_cluster = Some((cur_mass, cur_start, cur_end));
    }
    best_cluster.map(|(_, s, e)| (s, e))
}

/// 单个封闭词表条目的预光栅化 ZNCC 模板。
#[derive(Debug, Clone, PartialEq)]
pub struct TextTemplate {
    pub label: String,
    pub char_count: usize,
    pub width: usize,
    pub height: usize,
    /// 该文本自然光栅化后的紧致包围盒宽高比（用于匹配时的物理宽长比门控与惩罚）
    pub aspect_ratio: f32,
    /// 已做零均值单位 L2 范数归一化的灰度模板（长度 `width * height`）
    pub norm_pixels: Vec<f32>,
    /// 每个字符在模板坐标 `0..=width` 中对应的水平列区间 `[x0, x1)`（用于 Pass 2 差分列 ZNCC 重排）
    pub char_x_spans: Vec<(usize, usize)>,
}

fn scale_char_x_spans(raw_spans: &[(f32, f32)], cw: usize, target_w: usize) -> Vec<(usize, usize)> {
    let scale_x = target_w as f32 / cw.max(1) as f32;
    raw_spans
        .iter()
        .map(|&(rel0, rel1)| {
            let tx0 = (rel0 * scale_x).floor() as usize;
            let tx1 = (rel1 * scale_x).ceil() as usize;
            let tx0 = tx0.min(target_w.saturating_sub(1));
            let tx1 = tx1.max(tx0 + 1).min(target_w);
            (tx0, tx1)
        })
        .collect()
}

impl TextTemplate {
    /// 按文本自身自然宽高比光栅化为高度 `target_h` 的归一化模板（兼容纯中文及中英数混排文本）。
    pub fn rasterize(
        font: &dyn BitmapTextFont,
        label: impl Into<String>,
        target_h: usize,
    ) -> Option<Self> {
        if target_h < 4 {
            return None;
        }
        let label = label.into();
        let (tight, cw, ch, raw_spans) = rasterize_tight_glyph_bitmap(font, &label)?;
        let natural_ar = cw as f32 / ch.max(1) as f32;
        let target_w = (natural_ar * target_h as f32)
            .round()
            .clamp((target_h as f32 * 0.5).max(4.0), target_h as f32 * 32.0)
            as usize;
        let resized = resample_bilinear(&tight, cw, ch, target_w, target_h);
        let norm_pixels = normalize_zero_mean_unit(&resized)?;
        let char_x_spans = scale_char_x_spans(&raw_spans, cw, target_w);
        Some(Self {
            char_count: label.chars().count(),
            label,
            width: target_w,
            height: target_h,
            aspect_ratio: natural_ar,
            norm_pixels,
            char_x_spans,
        })
    }

    /// 按显式指定尺寸 `(target_w, target_h)` 光栅化归一化模板。
    pub fn rasterize_sized(
        font: &dyn BitmapTextFont,
        label: impl Into<String>,
        target_w: usize,
        target_h: usize,
    ) -> Option<Self> {
        if target_w == 0 || target_h == 0 {
            return None;
        }
        let label = label.into();
        let (tight, cw, ch, raw_spans) = rasterize_tight_glyph_bitmap(font, &label)?;
        let natural_ar = cw as f32 / ch.max(1) as f32;
        let resized = resample_bilinear(&tight, cw, ch, target_w, target_h);
        let norm_pixels = normalize_zero_mean_unit(&resized)?;
        let char_x_spans = scale_char_x_spans(&raw_spans, cw, target_w);
        Some(Self {
            char_count: label.chars().count(),
            label,
            width: target_w,
            height: target_h,
            aspect_ratio: natural_ar,
            norm_pixels,
            char_x_spans,
        })
    }
}

/// 封闭词表 ZNCC 单条候选匹配结果。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TextMatchCandidate {
    /// 命中条目在构建词表时的下标
    pub index: usize,
    pub label: String,
    /// 经宽长比一致性惩罚后的综合 ZNCC 分数（`[-1.0, 1.0]`）
    pub score: f32,
    /// 未加宽长比惩罚的原始 `best_shift_zncc` 分数（`[-1.0, 1.0]`）
    pub raw_zncc: f32,
}

/// 封闭词表 ZNCC 匹配结果（包含 Top-1、Top-2 及观测字块几何特征）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TextMatchResult {
    pub best: TextMatchCandidate,
    pub second: Option<TextMatchCandidate>,
    pub aspect_ratio: f32,
    pub bbox_size: (u32, u32),
}

impl TextMatchResult {
    /// Top-1 与 Top-2 的分数边际（无次佳候选时返回 `best.score.max(0.0)`）。
    pub fn margin(&self) -> f32 {
        match &self.second {
            Some(sec) => (self.best.score - sec.score).max(0.0),
            None => self.best.score.max(0.0),
        }
    }
}

/// 通用封闭词表中文/混排文本 ZNCC 匹配器。
///
/// 适合已知候选集合（如制作状态、Buff 名称、职业名、面板标题、任务名、阶段名等）的零训练离线识别。
#[derive(Debug, Clone)]
pub struct ClosedVocabMatcher {
    templates: Vec<(usize, TextTemplate)>,
}

impl ClosedVocabMatcher {
    /// 使用当前生效的原生 CJK 字体（[`active_cjk_font`]）和默认模板高度 `16px` 构建封闭词表匹配器。
    pub fn from_labels<S: AsRef<str>>(labels: &[S]) -> Option<Self> {
        let font = active_cjk_font()?;
        Self::from_labels_with_font(font.as_ref(), labels, 16)
    }

    /// 使用显式指定的位图字体 `font` 与模板高度 `target_h` 构建封闭词表匹配器。
    pub fn from_labels_with_font<S: AsRef<str>>(
        font: &dyn BitmapTextFont,
        labels: &[S],
        target_h: usize,
    ) -> Option<Self> {
        let mut templates = Vec::with_capacity(labels.len());
        for (index, label) in labels.iter().enumerate() {
            if let Some(tmpl) = TextTemplate::rasterize(font, label.as_ref(), target_h) {
                templates.push((index, tmpl));
            }
        }
        (!templates.is_empty()).then_some(Self { templates })
    }

    /// 返回已构建模板列表（每项为 `(原始词表下标, 模板)`）。
    pub fn templates(&self) -> &[(usize, TextTemplate)] {
        &self.templates
    }

    /// 对已提取的前景文字裁剪图执行封闭词表 ZNCC 匹配。
    pub fn match_crop(&self, crop: &TextForegroundCrop) -> Option<TextMatchResult> {
        if crop.width < 4 || crop.height < 4 || crop.pixels.len() < crop.width * crop.height {
            return None;
        }
        let obs_ar = crop.aspect_ratio();
        let mut resampled_cache: HashMap<(usize, usize), Vec<f32>> = HashMap::new();
        let mut scored: Vec<TextMatchCandidate> = Vec::with_capacity(self.templates.len());

        for (index, tmpl) in &self.templates {
            let ar_diff = (obs_ar - tmpl.aspect_ratio).abs();
            let max_ar_diff = (tmpl.aspect_ratio * 0.45).max(1.35);
            if ar_diff > max_ar_diff {
                continue;
            }
            let obs_vec = resampled_cache
                .entry((tmpl.width, tmpl.height))
                .or_insert_with(|| {
                    resample_bilinear(
                        &crop.pixels,
                        crop.width,
                        crop.height,
                        tmpl.width,
                        tmpl.height,
                    )
                });
            let raw_zncc = best_shift_zncc(obs_vec, &tmpl.norm_pixels, tmpl.width, tmpl.height);
            let penalty_grace = (tmpl.aspect_ratio * 0.20).max(0.45);
            let ar_penalty = if ar_diff > penalty_grace {
                ((ar_diff - penalty_grace) / tmpl.aspect_ratio.max(1.0)) * 0.45
            } else {
                0.0
            };
            let score = (raw_zncc - ar_penalty).clamp(-1.0, 1.0);
            scored.push(TextMatchCandidate {
                index: *index,
                label: tmpl.label.clone(),
                score,
                raw_zncc,
            });
        }

        scored.sort_by(|a, b| b.score.total_cmp(&a.score));
        let best = scored.first()?.clone();
        let second = scored.get(1).cloned();
        Some(TextMatchResult {
            best,
            second,
            aspect_ratio: obs_ar,
            bbox_size: (crop.width as u32, crop.height as u32),
        })
    }

    /// 对已提取的前景文字裁剪图执行 2-Pass Hybrid Diff-Span ZNCC 封闭词表匹配：
    /// - Pass 1：全局 `[-1..+1]` 移位 ZNCC + 物理宽长比门控；
    /// - Pass 2：当 Top 候选在 `0.12` 分差内接近且存在局部字符差异（如 1 字之差「名/巨/魔匠药」、
    ///   「合金块/板/锭」等）时，对每个差异字符列区间以 `[-2..+2]` 水平移位计算局部 ZNCC，
    ///   并以 `0.40 * global + 0.60 * mean_diff_span_zncc` 混合重排。
    pub fn match_crop_hybrid(&self, crop: &TextForegroundCrop) -> Option<TextMatchResult> {
        if crop.width < 6
            || crop.height < RECIPE_TITLE_MIN_CROP_HEIGHT
            || crop.pixels.len() < crop.width * crop.height
        {
            return None;
        }
        let obs_ar = crop.aspect_ratio();
        let mut resampled_cache: HashMap<(usize, usize), Vec<f32>> = HashMap::new();
        let mut scored: Vec<(usize, TextMatchCandidate)> = Vec::with_capacity(self.templates.len());

        for (tmpl_idx, (index, tmpl)) in self.templates.iter().enumerate() {
            let ar_diff = (obs_ar - tmpl.aspect_ratio).abs();
            let max_ar_diff = (tmpl.aspect_ratio * 0.45).max(1.35);
            if ar_diff > max_ar_diff {
                continue;
            }
            let obs_vec = resampled_cache
                .entry((tmpl.width, tmpl.height))
                .or_insert_with(|| {
                    resample_bilinear(
                        &crop.pixels,
                        crop.width,
                        crop.height,
                        tmpl.width,
                        tmpl.height,
                    )
                });
            let raw_zncc = best_shift_zncc(obs_vec, &tmpl.norm_pixels, tmpl.width, tmpl.height);
            let penalty_grace = (tmpl.aspect_ratio * 0.20).max(0.45);
            let ar_penalty = if ar_diff > penalty_grace {
                ((ar_diff - penalty_grace) / tmpl.aspect_ratio.max(1.0)) * 0.45
            } else {
                0.0
            };
            let score = (raw_zncc - ar_penalty).clamp(-1.0, 1.0);
            scored.push((
                tmpl_idx,
                TextMatchCandidate {
                    index: *index,
                    label: tmpl.label.clone(),
                    score,
                    raw_zncc,
                },
            ));
        }

        scored.sort_by(|a, b| b.1.score.total_cmp(&a.1.score));
        if scored.is_empty() {
            return None;
        }

        if scored.len() >= 2 {
            let top1_score = scored[0].1.score;
            let shortlist_len = scored
                .iter()
                .take(HYBRID_DIFF_SPAN_MAX_SHORTLIST)
                .take_while(|(_, c)| c.score >= top1_score - HYBRID_DIFF_SPAN_WINDOW)
                .count();
            if shortlist_len >= 2 {
                let shortlist_chars: Vec<Vec<char>> = scored[..shortlist_len]
                    .iter()
                    .map(|(ti, _)| self.templates[*ti].1.label.chars().collect())
                    .collect();

                if let Some(per_cand_spans) = compute_localized_diff_char_spans(&shortlist_chars) {
                    let mut reranked: Vec<(usize, TextMatchCandidate)> =
                        Vec::with_capacity(shortlist_len);
                    for (slot, (tmpl_idx, cand)) in
                        scored[..shortlist_len].iter().cloned().enumerate()
                    {
                        let (_, tmpl) = &self.templates[tmpl_idx];
                        let char_ranges = &per_cand_spans[slot];
                        if char_ranges.is_empty() || tmpl.char_x_spans.len() != tmpl.char_count {
                            reranked.push((tmpl_idx, cand));
                            continue;
                        }
                        let obs_vec = resampled_cache
                            .entry((tmpl.width, tmpl.height))
                            .or_insert_with(|| {
                                resample_bilinear(
                                    &crop.pixels,
                                    crop.width,
                                    crop.height,
                                    tmpl.width,
                                    tmpl.height,
                                )
                            });
                        let mut sum_local = 0.0f32;
                        let mut span_cnt = 0usize;
                        for &(c0, c1) in char_ranges {
                            let Some((mut x0, mut x1)) =
                                merge_char_x_span(&tmpl.char_x_spans, c0, c1)
                            else {
                                continue;
                            };
                            x0 = x0.saturating_sub(1);
                            x1 = (x1 + 1).min(tmpl.width);
                            // 对极窄字符（如 ASCII 数字 `1`）对称扩窗至至少 6 列，保证局部方差稳定
                            if x1.saturating_sub(x0) < 6 && tmpl.width >= 6 {
                                let mid = (x0 + x1) / 2;
                                x0 = mid.saturating_sub(3);
                                x1 = (x0 + 6).min(tmpl.width);
                                x0 = x1.saturating_sub(6);
                            }
                            let local = best_shift_zncc_range_with_max_shift(
                                obs_vec,
                                &tmpl.norm_pixels,
                                tmpl.width,
                                tmpl.height,
                                x0,
                                x1,
                                2,
                                1,
                            );
                            if local > -0.99 {
                                sum_local += local;
                                span_cnt += 1;
                            }
                        }
                        let mut updated = cand;
                        if span_cnt > 0 {
                            let mean_local = sum_local / span_cnt as f32;
                            updated.score = (HYBRID_GLOBAL_WEIGHT * updated.score
                                + HYBRID_DIFF_SPAN_WEIGHT * mean_local)
                                .clamp(-1.0, 1.0);
                        }
                        reranked.push((tmpl_idx, updated));
                    }
                    reranked.sort_by(|a, b| b.1.score.total_cmp(&a.1.score));
                    for (slot, item) in reranked.into_iter().enumerate() {
                        scored[slot] = item;
                    }
                    // Pass 2 可能拉低错误近邻的综合分；整体重排确保 `best` / `second` 严格单调且不虚增 `margin()`
                    scored.sort_by(|a, b| b.1.score.total_cmp(&a.1.score));
                }
            }
        }

        let best = scored.first()?.1.clone();
        let second = scored.get(1).map(|(_, c)| c.clone());
        Some(TextMatchResult {
            best,
            second,
            aspect_ratio: obs_ar,
            bbox_size: (crop.width as u32, crop.height as u32),
        })
    }

    /// 直接从全 8 主题面板 ROI 图像提取前景文字并执行封闭词表 ZNCC 匹配。
    pub fn match_panel_roi(
        &self,
        roi: &RgbaImage,
        polarity: TextPolarity,
    ) -> Option<TextMatchResult> {
        let crop = extract_panel_text_crop(roi, polarity)?;
        self.match_crop(&crop)
    }

    /// 直接从全 8 主题面板 ROI 图像（使用指定 `max_inter_gap_ratio`）提取前景文字并执行 2-Pass Hybrid Diff-Span 匹配。
    pub fn match_panel_roi_hybrid(
        &self,
        roi: &RgbaImage,
        max_inter_gap_ratio: f32,
        polarity: TextPolarity,
    ) -> Option<TextMatchResult> {
        let crop = extract_panel_text_crop_with_gap(roi, max_inter_gap_ratio, polarity)?;
        self.match_crop_hybrid(&crop)
    }

    /// 直接从面板 ROI 图像提取前景文字并执行封闭词表 ZNCC 匹配（兼容旧调用方，等价于 `AutoBlind`）。
    #[deprecated(note = "use ClosedVocabMatcher::match_panel_roi(roi, polarity)")]
    pub fn match_dark_panel_roi(&self, roi: &RgbaImage) -> Option<TextMatchResult> {
        self.match_panel_roi(roi, TextPolarity::AutoBlind)
    }

    /// 直接从面板 ROI 图像（使用指定 `max_inter_gap_ratio`）提取前景文字并执行 2-Pass Hybrid Diff-Span 匹配（兼容旧调用方）。
    #[deprecated(
        note = "use ClosedVocabMatcher::match_panel_roi_hybrid(roi, max_inter_gap_ratio, polarity)"
    )]
    pub fn match_dark_panel_roi_hybrid(
        &self,
        roi: &RgbaImage,
        max_inter_gap_ratio: f32,
    ) -> Option<TextMatchResult> {
        self.match_panel_roi_hybrid(roi, max_inter_gap_ratio, TextPolarity::AutoBlind)
    }
}

/// 找出近邻候选集合中的局部差异字符区间（每项为该候选的 `Vec<(char_start, char_end_exclusive)>`）。
/// 若候选间不存在可局部化的共享前后缀/同长局部差异则返回 `None`（保持 Pass 1 全局分排序）。
fn compute_localized_diff_char_spans(shortlist: &[Vec<char>]) -> Option<Vec<Vec<(usize, usize)>>> {
    if shortlist.len() < 2 {
        return None;
    }
    let first_len = shortlist[0].len();
    if first_len < 2 {
        return None;
    }

    // 情形 1：所有近邻候选字符数完全相同（覆盖全部 1~k 字替换碰撞，如名/巨/魔匠药、合金块/板/锭）
    if shortlist.iter().all(|s| s.len() == first_len) {
        let mut diff_positions: Vec<usize> = Vec::new();
        for pos in 0..first_len {
            let ch0 = shortlist[0][pos];
            if shortlist[1..].iter().any(|s| s[pos] != ch0) {
                diff_positions.push(pos);
            }
        }
        let max_localized = (first_len / 2).max(2).min(first_len.saturating_sub(1));
        if diff_positions.is_empty() || diff_positions.len() > max_localized {
            return None;
        }
        // 将相邻差异位合并为连续闭开区间 `[start, end)`
        let mut spans: Vec<(usize, usize)> = Vec::new();
        let mut cur_s = diff_positions[0];
        let mut cur_e = cur_s + 1;
        for &p in diff_positions.iter().skip(1) {
            if p == cur_e {
                cur_e = p + 1;
            } else {
                spans.push((cur_s, cur_e));
                cur_s = p;
                cur_e = p + 1;
            }
        }
        spans.push((cur_s, cur_e));
        return Some(vec![spans; shortlist.len()]);
    }

    // 情形 2：不等长但共享公共前缀/后缀
    let min_len = shortlist.iter().map(Vec::len).min()?;
    let mut prefix = 0usize;
    while prefix < min_len {
        let ch0 = shortlist[0][prefix];
        if shortlist[1..].iter().all(|s| s[prefix] == ch0) {
            prefix += 1;
        } else {
            break;
        }
    }
    let mut suffix = 0usize;
    while prefix + suffix < min_len {
        let ch0 = shortlist[0][shortlist[0].len() - 1 - suffix];
        if shortlist[1..]
            .iter()
            .all(|s| s[s.len() - 1 - suffix] == ch0)
        {
            suffix += 1;
        } else {
            break;
        }
    }
    if prefix + suffix == 0 {
        return None;
    }

    let mut per_cand = Vec::with_capacity(shortlist.len());
    for s in shortlist {
        let end = s.len().saturating_sub(suffix);
        if prefix < end && (end - prefix) < s.len() {
            per_cand.push(vec![(prefix, end)]);
        } else {
            return None;
        }
    }
    Some(per_cand)
}

fn merge_char_x_span(
    char_x_spans: &[(usize, usize)],
    c0: usize,
    c1: usize,
) -> Option<(usize, usize)> {
    if c0 >= c1 || c1 > char_x_spans.len() {
        return None;
    }
    let mut min_x = usize::MAX;
    let mut max_x = 0usize;
    for &(sx0, sx1) in &char_x_spans[c0..c1] {
        min_x = min_x.min(sx0);
        max_x = max_x.max(sx1);
    }
    (min_x < max_x).then_some((min_x, max_x))
}

type RecipeTitleMatcherCacheEntry = (Vec<String>, Arc<ClosedVocabMatcher>);

struct RecipeTitleLruCache {
    entries: Mutex<VecDeque<RecipeTitleMatcherCacheEntry>>,
}

static RECIPE_TITLE_MATCHER_CACHE: FontGenCache<RecipeTitleLruCache> = FontGenCache::new();

fn cached_recipe_title_matcher(candidate_names: &[String]) -> Option<Arc<ClosedVocabMatcher>> {
    if candidate_names.len() <= 1 {
        return None;
    }
    let font = active_cjk_font()?;
    let cache = RECIPE_TITLE_MATCHER_CACHE.get_or_build(|_| {
        Some(RecipeTitleLruCache {
            entries: Mutex::new(VecDeque::with_capacity(RECIPE_TITLE_MATCHER_CACHE_CAPACITY)),
        })
    })?;
    if let Ok(mut guard) = cache.entries.lock()
        && let Some(pos) = guard
            .iter()
            .position(|(k, _)| k.as_slice() == candidate_names)
        && let Some(entry) = guard.remove(pos)
    {
        let matcher = Arc::clone(&entry.1);
        guard.push_front(entry);
        return Some(matcher);
    }

    let built = ClosedVocabMatcher::from_labels_with_font(font.as_ref(), candidate_names, 16)?;
    // 严格要求封闭词表中全部候选名均可光栅化，防止缺字导致只剩部分候选（甚至单候选 second=None）而误锁错配方
    if built.templates().len() != candidate_names.len() {
        return None;
    }
    let built = Arc::new(built);
    if let Ok(mut guard) = cache.entries.lock() {
        if let Some(pos) = guard
            .iter()
            .position(|(k, _)| k.as_slice() == candidate_names)
        {
            guard.remove(pos);
        }
        guard.push_front((candidate_names.to_vec(), Arc::clone(&built)));
        while guard.len() > RECIPE_TITLE_MATCHER_CACHE_CAPACITY {
            guard.pop_back();
        }
    }
    Some(built)
}

/// 从整帧画面与已锁定的 `Synthesis` 窗口像素框按 `recipe_title_roi` 裁剪并提取 N47 配方标题前景图
/// （使用 `1.8 * line_h` 间距桥接 `\u{3000}` / ASCII 空格并拒绝右侧「工次」/`#step` 噪声）。
pub fn extract_recipe_title_crop(
    frame: &RgbaImage,
    synthesis_window_rect: PixelRect,
    recipe_title_roi: NormalizedRect,
) -> Option<TextForegroundCrop> {
    extract_recipe_title_crop_with_polarity(
        frame,
        synthesis_window_rect,
        recipe_title_roi,
        TextPolarity::AutoBlind,
    )
}

pub fn extract_recipe_title_crop_with_polarity(
    frame: &RgbaImage,
    synthesis_window_rect: PixelRect,
    recipe_title_roi: NormalizedRect,
    polarity: TextPolarity,
) -> Option<TextForegroundCrop> {
    if synthesis_window_rect.width < 64.0 || synthesis_window_rect.height < 48.0 {
        return None;
    }
    let (fw, fh) = frame.dimensions();
    if fw < 16 || fh < 16 {
        return None;
    }
    let x = (synthesis_window_rect.x + recipe_title_roi.x * synthesis_window_rect.width)
        .round()
        .clamp(0.0, fw.saturating_sub(1) as f32) as u32;
    let y = (synthesis_window_rect.y + recipe_title_roi.y * synthesis_window_rect.height)
        .round()
        .clamp(0.0, fh.saturating_sub(1) as f32) as u32;
    let w = (recipe_title_roi.width * synthesis_window_rect.width)
        .round()
        .max(0.0) as u32;
    let h = (recipe_title_roi.height * synthesis_window_rect.height)
        .round()
        .max(0.0) as u32;
    let w = w.min(fw.saturating_sub(x));
    let h = h.min(fh.saturating_sub(y));
    if w < 12 || h < RECIPE_TITLE_MIN_CROP_HEIGHT as u32 {
        return None;
    }
    let sub = imageops::crop_imm(frame, x, y, w, h).to_image();
    let crop = extract_panel_text_crop_with_gap(&sub, RECIPE_TITLE_INTER_GAP_RATIO, polarity)?;
    (crop.height >= RECIPE_TITLE_MIN_CROP_HEIGHT).then_some(crop)
}

/// 在给定碰撞候选配方名集合上对已提取的 N47 标题裁剪图执行有界缓存 + 2-Pass Hybrid Diff-Span 匹配。
///
/// 安全门控：当 `candidate_names.len() <= 1`、共享 CJK 字体不可用、裁剪字高 `< 6px`，
/// 或匹配得分 / Top-1 边际低于安全门槛（`score < 0.45 || margin < 0.020`）时安全返回 `None`。
pub fn match_recipe_title_candidates(
    crop: &TextForegroundCrop,
    candidate_names: &[String],
) -> Option<TextMatchResult> {
    if candidate_names.len() <= 1 || crop.height < RECIPE_TITLE_MIN_CROP_HEIGHT {
        return None;
    }
    let matcher = cached_recipe_title_matcher(candidate_names)?;
    let res = matcher.match_crop_hybrid(crop)?;
    if res.best.score >= RECIPE_TITLE_MIN_SCORE && res.margin() >= RECIPE_TITLE_MIN_MARGIN {
        Some(res)
    } else {
        None
    }
}

/// 按需从整帧画面执行 `Synthesis` N47 配方标题封闭词表消歧：
/// 仅在 `candidate_names.len() > 1` 时裁剪并匹配（单配方调用零开销直接返回 `None`）。
pub fn match_recipe_title_in_frame(
    frame: &RgbaImage,
    synthesis_window_rect: PixelRect,
    recipe_title_roi: NormalizedRect,
    candidate_names: &[String],
) -> Option<TextMatchResult> {
    match_recipe_title_in_frame_with_polarity(
        frame,
        synthesis_window_rect,
        recipe_title_roi,
        candidate_names,
        TextPolarity::AutoBlind,
    )
}

/// 同 [`match_recipe_title_in_frame`]，显式透传 L1 1-bit 极性提示 [`TextPolarity`]。
pub fn match_recipe_title_in_frame_with_polarity(
    frame: &RgbaImage,
    synthesis_window_rect: PixelRect,
    recipe_title_roi: NormalizedRect,
    candidate_names: &[String],
    polarity: TextPolarity,
) -> Option<TextMatchResult> {
    if candidate_names.len() <= 1 || !is_cjk_font_available() {
        return None;
    }
    let crop = extract_recipe_title_crop_with_polarity(
        frame,
        synthesis_window_rect,
        recipe_title_roi,
        polarity,
    )?;
    match_recipe_title_candidates(&crop, candidate_names)
}

#[cfg(test)]
pub(crate) mod test_font {
    use ffprofile::GlyphBitmap;
    use image::{Rgba, RgbaImage};

    use super::{BitmapTextFont, resample_bilinear};

    /// 纯内存确定性程序化位图字体（零外部字体文件依赖）：
    /// 按 Unicode 标量值生成高区分度 20×20 抗锯齿多笔画图案，用于离线/CI 单元测试。
    /// 私有区字符（`U+E000..=U+F8FF`）刻意返回缺失以支持缺字 fail-closed 测试。
    #[derive(Debug, Clone, Copy, Default)]
    pub struct SyntheticBitmapFont;

    impl SyntheticBitmapFont {
        const CELL_SIZE: usize = 20;

        fn is_supported(ch: char) -> bool {
            let code = ch as u32;
            !ch.is_control() && !(0xE000..=0xF8FF).contains(&code)
        }

        fn hash64(mut x: u64) -> u64 {
            x ^= x >> 33;
            x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
            x ^= x >> 33;
            x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
            x ^ (x >> 33)
        }

        #[allow(clippy::too_many_arguments)]
        fn draw_seg(
            buf: &mut [f32],
            w: usize,
            h: usize,
            x0: f32,
            y0: f32,
            x1: f32,
            y1: f32,
            rad: f32,
        ) {
            let dx = x1 - x0;
            let dy = y1 - y0;
            let len2 = (dx * dx + dy * dy).max(1e-5);
            for y in 0..h {
                let py = y as f32 + 0.5;
                for x in 0..w {
                    let px = x as f32 + 0.5;
                    let t = (((px - x0) * dx + (py - y0) * dy) / len2).clamp(0.0, 1.0);
                    let dist = ((px - (x0 + t * dx)).powi(2) + (py - (y0 + t * dy)).powi(2)).sqrt();
                    let cov = (rad + 0.6 - dist).clamp(0.0, 1.0);
                    let idx = y * w + x;
                    if cov > buf[idx] {
                        buf[idx] = cov;
                    }
                }
            }
        }
    }

    impl BitmapTextFont for SyntheticBitmapFont {
        fn source_label(&self) -> &str {
            "synthetic-bitmap-font"
        }

        fn line_height(&self) -> u32 {
            24
        }

        fn has_glyph(&self, ch: char) -> bool {
            Self::is_supported(ch)
        }

        fn glyph_bitmap(&self, ch: char) -> Option<GlyphBitmap> {
            if !Self::is_supported(ch) || ch.is_whitespace() {
                return None;
            }
            if ch.is_ascii_digit() {
                let bank = crate::font_bank::offline_font_bank();
                if let Some(tmpl) = bank.regular.base_digits.iter().find(|t| t.ch == ch) {
                    let h = Self::CELL_SIZE;
                    let w = ((tmpl.w as f32 / crate::font_bank::CANON_H as f32) * h as f32)
                        .round()
                        .max(5.0) as usize;
                    let resized =
                        resample_bilinear(&tmpl.raw, tmpl.w, crate::font_bank::CANON_H, w, h);
                    let alpha = resized
                        .into_iter()
                        .map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
                        .collect();
                    return Some(GlyphBitmap {
                        codepoint: ch,
                        width: w,
                        height: h,
                        advance_x: (w as i32) + 2,
                        y_offset: 1,
                        alpha,
                    });
                }
            }

            let is_narrow = ch.is_ascii();
            let w = if is_narrow { 12 } else { Self::CELL_SIZE };
            let h = Self::CELL_SIZE;
            let mut buf = vec![0.0f32; w * h];
            let mut seed = Self::hash64(
                (ch as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x517c_c1b7_2722_0a95,
            );

            // 每个非数字字符绘制 5 条确定性独立笔画，确保互相关性低且自相关性 ~1.0
            for stroke in 0..5 {
                seed = Self::hash64(
                    seed.wrapping_add((stroke as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)),
                );
                let x0 = 1.5 + ((seed & 0xFF) as f32 / 255.0) * (w as f32 - 3.0);
                let y0 = 1.5 + (((seed >> 8) & 0xFF) as f32 / 255.0) * (h as f32 - 3.0);
                let x1 = 1.5 + (((seed >> 16) & 0xFF) as f32 / 255.0) * (w as f32 - 3.0);
                let y1 = 1.5 + (((seed >> 24) & 0xFF) as f32 / 255.0) * (h as f32 - 3.0);
                Self::draw_seg(&mut buf, w, h, x0, y0, x1, y1, 1.15);
            }
            // 保证字符上下左右都有清晰支点，避免紧致裁剪尺寸漂移
            Self::draw_seg(&mut buf, w, h, 2.0, 2.0, 3.5, 2.0, 0.9);
            Self::draw_seg(
                &mut buf,
                w,
                h,
                w as f32 - 3.5,
                h as f32 - 2.0,
                w as f32 - 2.0,
                h as f32 - 2.0,
                0.9,
            );

            let alpha = buf
                .into_iter()
                .map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
                .collect();
            Some(GlyphBitmap {
                codepoint: ch,
                width: w,
                height: h,
                advance_x: (w as i32) + 1,
                y_offset: 1,
                alpha,
            })
        }
    }

    /// 用任意 [`BitmapTextFont`] 在暗底面板上渲染文本（用于单测合成截图，完全无外部字体依赖）。
    pub fn render_label_on_panel(
        font: &dyn BitmapTextFont,
        label: &str,
        px_size: f32,
        bg: Rgba<u8>,
        fg: Rgba<u8>,
    ) -> RgbaImage {
        let base_line_h = font.line_height().max(8) as f32;
        let scale = (px_size / base_line_h).clamp(0.35, 3.0);
        let pad_x = 10usize;
        let pad_y = 8usize;

        let mut items: Vec<(usize, usize, i32, Vec<f32>)> = Vec::new();
        let mut pen_x = 0.0f32;
        let mut max_h = (px_size.ceil() as usize).max(12);
        let mut prev_ch: Option<char> = None;

        for ch in label.chars() {
            if ch.is_whitespace() {
                let adv = if ch == '\u{3000}' {
                    px_size * 0.85
                } else {
                    px_size * 0.35
                };
                pen_x += adv;
                prev_ch = Some(ch);
                continue;
            }
            if let Some(prev) = prev_ch {
                pen_x += f32::from(font.kerning(prev, ch)) * scale;
            }
            let Some(bm) = font.glyph_bitmap(ch) else {
                continue;
            };
            let dw = ((bm.width as f32) * scale).round().max(2.0) as usize;
            let dh = ((bm.height as f32) * scale).round().max(2.0) as usize;
            let src: Vec<f32> = bm.alpha.iter().map(|&a| f32::from(a) / 255.0).collect();
            let resized = resample_bilinear(&src, bm.width, bm.height, dw, dh);
            let y_off = (f32::from(bm.y_offset) * scale).round() as i32;
            max_h = max_h.max((y_off.max(0) as usize) + dh);
            items.push((pen_x.round().max(0.0) as usize, dw, y_off, resized));
            pen_x += (bm.advance_x.max(1) as f32) * scale;
            prev_ch = Some(ch);
        }

        let w = (pen_x.ceil() as usize + pad_x * 2).max(24) as u32;
        let h = (max_h + pad_y * 2).max(20) as u32;
        let mut img = RgbaImage::from_pixel(w, h, bg);
        for (gx0, dw, y_off, buf) in items {
            let dh = buf.len() / dw.max(1);
            for dy in 0..dh {
                let py = pad_y as i32 + y_off + dy as i32;
                if py < 0 || (py as u32) >= h {
                    continue;
                }
                for dx in 0..dw {
                    let px = pad_x + gx0 + dx;
                    if (px as u32) >= w {
                        continue;
                    }
                    let a = buf[dy * dw + dx].clamp(0.0, 1.0);
                    if a <= 0.01 {
                        continue;
                    }
                    let dst = img.get_pixel_mut(px as u32, py as u32);
                    for c in 0..3 {
                        let blended = f32::from(dst[c]) * (1.0 - a) + f32::from(fg[c]) * a;
                        dst[c] = blended.round().clamp(0.0, 255.0) as u8;
                    }
                }
            }
        }
        img
    }
}

#[cfg(test)]
mod tests {
    use image::{Rgba, RgbaImage};

    use super::test_font::{SyntheticBitmapFont, render_label_on_panel};
    use super::*;

    #[test]
    fn zncc_exact_shifted_and_mismatched_templates() {
        let font = SyntheticBitmapFont;
        let t_a =
            rasterize_text_template(&font, "星际合金加工", 96, 16).expect("rasterize template A");
        let t_b =
            rasterize_text_template(&font, "精密零件组装", 96, 16).expect("rasterize template B");

        let exact = best_shift_zncc(&t_a, &t_a, 96, 16);
        assert!(exact > 0.99, "self ZNCC should be ~1.0, got {exact}");

        // 构造向右平移 1px 的观测图，验证 ±1px 平移不变性
        let mut shifted = vec![0.0f32; 96 * 16];
        for y in 0..16 {
            for x in 1..96 {
                shifted[y * 96 + x] = t_a[y * 96 + (x - 1)];
            }
        }
        let shifted_score = best_shift_zncc(&shifted, &t_a, 96, 16);
        assert!(
            shifted_score > 0.95,
            "1px-shifted ZNCC should remain high, got {shifted_score}"
        );

        let mismatch = best_shift_zncc(&t_a, &t_b, 96, 16);
        assert!(
            mismatch < 0.55,
            "different labels should have much lower ZNCC, got {mismatch}"
        );
    }

    #[test]
    fn closed_vocab_matcher_identifies_cjk_and_mixed_labels_on_tinted_dark_panels() {
        let font: Arc<dyn BitmapTextFont> = Arc::new(SyntheticBitmapFont);
        with_scoped_cjk_font(Some(Arc::clone(&font)), || {
            let vocab = [
                "精密零件加工",
                "耐热合金精炼",
                "高纯度能源封装",
                "工具阶段 1",
                "工具阶段 2",
                "研究数据达标",
            ];
            let matcher = ClosedVocabMatcher::from_labels(&vocab).expect("build matcher");
            assert_eq!(matcher.templates().len(), vocab.len());

            // 测试中性暗灰白字、深蓝底亮红字、深灰底亮金字
            let cases = [
                (
                    0,
                    22.0f32,
                    Rgba([38, 38, 42, 255]),
                    Rgba([238, 240, 244, 255]),
                ),
                (
                    2,
                    18.0f32,
                    Rgba([26, 40, 66, 255]),
                    Rgba([248, 72, 72, 255]),
                ),
                (
                    3,
                    24.0f32,
                    Rgba([34, 38, 46, 255]),
                    Rgba([252, 218, 74, 255]),
                ),
                (
                    4,
                    24.0f32,
                    Rgba([34, 38, 46, 255]),
                    Rgba([88, 236, 128, 255]),
                ),
                (
                    5,
                    20.0f32,
                    Rgba([30, 44, 70, 255]),
                    Rgba([240, 244, 248, 255]),
                ),
            ];

            for (expected_idx, px_size, bg, fg) in cases {
                let roi =
                    render_label_on_panel(font.as_ref(), vocab[expected_idx], px_size, bg, fg);
                let res = matcher
                    .match_panel_roi(&roi, TextPolarity::AutoBlind)
                    .unwrap_or_else(|| panic!("match failed for {}", vocab[expected_idx]));
                assert_eq!(
                    res.best.index,
                    expected_idx,
                    "expected {}, got {} (score={:.3}, margin={:.3})",
                    vocab[expected_idx],
                    res.best.label,
                    res.best.score,
                    res.margin()
                );
                assert!(
                    res.best.score >= 0.72,
                    "score too low for {}: {:.3}",
                    vocab[expected_idx],
                    res.best.score
                );
                assert!(
                    res.margin() >= 0.08,
                    "margin too small for {}: {:.3}",
                    vocab[expected_idx],
                    res.margin()
                );
            }

            // 空白暗底面板应安全返回 None
            let blank = RgbaImage::from_pixel(120, 28, Rgba([36, 36, 40, 255]));
            assert!(
                matcher
                    .match_panel_roi(&blank, TextPolarity::AutoBlind)
                    .is_none()
            );
        });
    }

    #[test]
    fn recipe_title_cropper_bridges_fullwidth_space_and_rejects_far_right_step_badge() {
        let font = SyntheticBitmapFont;
        let bg = Rgba([48, 48, 50, 255]);
        let fg = Rgba([238, 225, 197, 255]);

        // 1. 全角空格 `\u{3000}` 桥接测试：默认 0.95*line_h 会截断，而 1.8*line_h 完整保留全串
        let spaced_title = "管弦乐琴乐谱：高贝扎四天王之战\u{3000}～禁断的记忆～";
        let roi = render_label_on_panel(&font, spaced_title, 20.0, bg, fg);
        let default_crop =
            extract_panel_text_crop(&roi, TextPolarity::AutoBlind).expect("default crop");
        let bridged_crop = extract_panel_text_crop_with_gap(
            &roi,
            RECIPE_TITLE_INTER_GAP_RATIO,
            TextPolarity::AutoBlind,
        )
        .expect("bridged crop");
        assert!(
            bridged_crop.width > default_crop.width + 40,
            "1.8*line_h must bridge full-width space (bridged_w={} vs default_w={})",
            bridged_crop.width,
            default_crop.width
        );

        // 2. 右侧远端「工次」/ `#54` 角标（间距 > 4 * line_h）必须被拒绝，不污染标题裁剪宽度
        let title_img = render_label_on_panel(&font, "损毁的水道部件", 20.0, bg, fg);
        let badge_img = render_label_on_panel(&font, "#54", 18.0, bg, Rgba([248, 220, 120, 255]));
        let gap_px = 110u32; // > 5 * line_h
        let combined_w = title_img.width() + gap_px + badge_img.width();
        let combined_h = title_img.height().max(badge_img.height());
        let mut combined = RgbaImage::from_pixel(combined_w, combined_h, bg);
        imageops::overlay(&mut combined, &title_img, 0, 0);
        imageops::overlay(
            &mut combined,
            &badge_img,
            i64::from(title_img.width() + gap_px),
            0,
        );

        let clean_ref = extract_panel_text_crop_with_gap(
            &title_img,
            RECIPE_TITLE_INTER_GAP_RATIO,
            TextPolarity::AutoBlind,
        )
        .expect("clean title crop");
        let cropped = extract_panel_text_crop_with_gap(
            &combined,
            RECIPE_TITLE_INTER_GAP_RATIO,
            TextPolarity::AutoBlind,
        )
        .expect("combined crop");
        assert!(
            cropped.width.abs_diff(clean_ref.width) <= 2,
            "far-right badge must be rejected: cropped_w={} vs clean_w={}",
            cropped.width,
            clean_ref.width
        );
    }

    #[test]
    fn hybrid_diff_span_zncc_resolves_cosmic_one_char_diff_triples_and_respects_gates() {
        let font: Arc<dyn BitmapTextFont> = Arc::new(SyntheticBitmapFont);
        with_scoped_cjk_font(Some(Arc::clone(&font)), || {
            let bg = Rgba([48, 48, 50, 255]);
            let fg = Rgba([238, 225, 197, 255]);

            let triples: [&[&str]; 3] = [
                &[
                    "宇宙探索用的名匠药",
                    "宇宙探索用的巨匠药",
                    "宇宙探索用的魔匠药",
                ],
                &["特定用途的合金块", "特定用途的合金板", "特定用途的合金锭"],
                &[
                    "宇宙探索用的红滴糖",
                    "宇宙探索用的绿滴糖",
                    "宇宙探索用的黄滴糖",
                ],
            ];

            for triple in triples {
                let candidates: Vec<String> = triple.iter().map(|s| (*s).to_string()).collect();
                let matcher = ClosedVocabMatcher::from_labels(&candidates).expect("build matcher");
                for px_size in [16.0f32, 22.0f32] {
                    for (expected_idx, &label) in triple.iter().enumerate() {
                        let roi = render_label_on_panel(font.as_ref(), label, px_size, bg, fg);
                        let crop = extract_panel_text_crop_with_gap(
                            &roi,
                            RECIPE_TITLE_INTER_GAP_RATIO,
                            TextPolarity::AutoBlind,
                        )
                        .expect("extract crop");
                        let res = matcher.match_crop_hybrid(&crop).unwrap_or_else(|| {
                            panic!("hybrid match failed for {label} @ {px_size}px")
                        });
                        assert_eq!(
                            res.best.index,
                            expected_idx,
                            "expected {label} @ {px_size}px, got {} (score={:.3}, margin={:.3})",
                            res.best.label,
                            res.best.score,
                            res.margin()
                        );
                        assert!(
                            res.best.score >= 0.70 && res.margin() >= 0.08,
                            "weak hybrid separation for {label} @ {px_size}px: score={:.3}, margin={:.3}",
                            res.best.score,
                            res.margin()
                        );

                        // 走有界 LRU 缓存入口同样精确命中（且单候选直接返回 None）
                        let cached_res = match_recipe_title_candidates(&crop, &candidates)
                            .expect("cached recipe title match");
                        assert_eq!(cached_res.best.label, label);
                        assert!(match_recipe_title_candidates(&crop, &candidates[..1]).is_none());
                    }
                }
            }

            // 过矮裁剪图（height < 6px）必须安全返回 None
            let tiny_crop = TextForegroundCrop {
                pixels: vec![1.0; 40 * 5],
                width: 40,
                height: 5,
            };
            let cands = vec![
                "宇宙探索用的名匠药".to_string(),
                "宇宙探索用的巨匠药".to_string(),
            ];
            assert!(match_recipe_title_candidates(&tiny_crop, &cands).is_none());

            // 若封闭词表中有候选包含字体缺失字形（如 PUA 字符），绝不可构建残缺单候选词表并误锁另一候选
            let valid_roi =
                render_label_on_panel(font.as_ref(), "宇宙探索用的名匠药", 20.0, bg, fg);
            let valid_crop = extract_panel_text_crop_with_gap(
                &valid_roi,
                RECIPE_TITLE_INTER_GAP_RATIO,
                TextPolarity::AutoBlind,
            )
            .expect("extract valid crop");
            let incomplete_cands = vec![
                "宇宙探索用的名匠药".to_string(),
                "缺失字形\u{E000}配方".to_string(),
            ];
            assert!(
                match_recipe_title_candidates(&valid_crop, &incomplete_cands).is_none(),
                "incomplete closed vocab with unrasterizable glyph must safely return None"
            );
        });
    }

    #[test]
    fn font_gen_cache_is_fail_closed_when_unloaded_and_rebuilds_on_activation() {
        let cache: FontGenCache<String> = FontGenCache::new();
        with_scoped_cjk_font(None, || {
            let status = cjk_font_status();
            assert!(!status.available);
            assert!(!is_cjk_font_available());
            assert_eq!(status.warning.as_deref(), Some(MISSING_CJK_FONT_WARNING_CN));
            assert!(
                cache
                    .get_or_build(|f| Some(f.source_label().to_string()))
                    .is_none()
            );
            assert!(ClosedVocabMatcher::from_labels(&["改革", "崇敬"]).is_none());
        });

        let synth: Arc<dyn BitmapTextFont> = Arc::new(SyntheticBitmapFont);
        with_scoped_cjk_font(Some(synth), || {
            let status = cjk_font_status();
            assert!(status.available);
            assert!(is_cjk_font_available());
            assert!(status.warning.is_none());
            let built = cache
                .get_or_build(|f| Some(f.source_label().to_string()))
                .expect("cache rebuilds once font activates");
            assert_eq!(built.as_str(), "synthetic-bitmap-font");
        });

        // 卸载后立即重新 fail-closed，绝不返回旧代际缓存
        with_scoped_cjk_font(None, || {
            assert!(
                cache
                    .get_or_build(|f| Some(f.source_label().to_string()))
                    .is_none()
            );
        });
    }

    #[test]
    fn real_cn_chn_axis_180_vs_360_zncc_regression_when_env_set() {
        let Some(dir) = std::env::var_os("ICEXIV_FFXIV_SQPACK_DIR")
            .filter(|v| !v.is_empty())
            .map(std::path::PathBuf::from)
        else {
            return;
        };
        let reader = Arc::new(SqPackReader::open(&dir).expect("open real SqPack"));
        let font_180 = NativeCjkFont::open_fdt(&reader, "common/font/ChnAXIS_180.fdt")
            .expect("open ChnAXIS_180.fdt");
        let font_360 = NativeCjkFont::open_fdt(&reader, "common/font/ChnAXIS_360.fdt")
            .expect("open ChnAXIS_360.fdt");
        assert!(has_required_cjk_glyphs(&font_180));
        assert!(has_required_cjk_glyphs(&font_360));

        let bg = Rgba([38, 38, 42, 255]);
        let fg = Rgba([238, 240, 244, 255]);
        let buff_vocab = [
            "改革",
            "崇敬",
            "阔步",
            "俭约",
            "长期俭约",
            "内静",
            "掌握",
            "最终确认",
            "宇宙稳手",
        ];
        let recipe_triple = [
            "宇宙探索用的名匠药",
            "宇宙探索用的巨匠药",
            "宇宙探索用的魔匠药",
        ];

        // 跨字号对照测试：分别用 180 模板与 360 模板匹配 18pt(100%/150%) 与 36pt(200%) 渲染文本
        for (tmpl_name, tmpl_font) in [("ChnAXIS_180", &font_180), ("ChnAXIS_360", &font_360)] {
            let buff_matcher =
                ClosedVocabMatcher::from_labels_with_font(tmpl_font, &buff_vocab, 16)
                    .expect("build buff matcher");
            let recipe_matcher =
                ClosedVocabMatcher::from_labels_with_font(tmpl_font, &recipe_triple, 16)
                    .expect("build recipe matcher");

            let mut min_buff_score = 1.0f32;
            let mut min_buff_margin = 1.0f32;
            let mut worst_buff = String::new();
            let mut min_recipe_score = 1.0f32;
            let mut min_recipe_margin = 1.0f32;
            for (src_name, src_font, px) in [
                ("180@24", &font_180, 24.0f32),
                ("180@18", &font_180, 18.0f32),
                ("360@48", &font_360, 48.0f32),
                ("360@36", &font_360, 36.0f32),
            ] {
                for (idx, &label) in buff_vocab.iter().enumerate() {
                    let roi = render_label_on_panel(src_font, label, px, bg, fg);
                    let res = buff_matcher
                        .match_panel_roi(&roi, TextPolarity::AutoBlind)
                        .unwrap_or_else(|| {
                            panic!("{tmpl_name} failed on buff {label} @ {src_name}")
                        });
                    assert_eq!(
                        res.best.index, idx,
                        "{tmpl_name} misclassified {label} @ {src_name} as {}",
                        res.best.label
                    );
                    if res.best.score < min_buff_score {
                        min_buff_score = res.best.score;
                        worst_buff = format!("{label}@{src_name}");
                    }
                    min_buff_margin = min_buff_margin.min(res.margin());
                }
                for (idx, &label) in recipe_triple.iter().enumerate() {
                    let roi = render_label_on_panel(src_font, label, px, bg, fg);
                    let res = recipe_matcher
                        .match_panel_roi_hybrid(
                            &roi,
                            RECIPE_TITLE_INTER_GAP_RATIO,
                            TextPolarity::AutoBlind,
                        )
                        .unwrap_or_else(|| {
                            panic!("{tmpl_name} failed on recipe {label} @ {src_name}")
                        });
                    assert_eq!(
                        res.best.index, idx,
                        "{tmpl_name} misclassified recipe {label} @ {src_name} as {}",
                        res.best.label
                    );
                    min_recipe_score = min_recipe_score.min(res.best.score);
                    min_recipe_margin = min_recipe_margin.min(res.margin());
                }
            }
            eprintln!(
                "{tmpl_name}: min_buff_score={min_buff_score:.4} ({worst_buff}), min_buff_margin={min_buff_margin:.4}, min_recipe_score={min_recipe_score:.4}, min_recipe_margin={min_recipe_margin:.4}, loaded_sheets={}/{}",
                tmpl_font.atlas().loaded_sheet_count(),
                tmpl_font.atlas().fdt().sheet_count(),
            );
            assert!(
                min_buff_score >= 0.58 && min_buff_margin >= 0.15,
                "{tmpl_name} weak buff match: score={min_buff_score:.4}, margin={min_buff_margin:.4}"
            );
        }
    }
}
